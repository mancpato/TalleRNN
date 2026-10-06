"""
experimentos/verificar_sonda.py — TalleRNN
Arnés de la subtarea §1.4: comprueba que la sonda mide de verdad el gradiente
respecto a cada estado intermedio, y que recorrer la secuencia paso a paso
calcula lo mismo que la capa completa.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/verificar_sonda.py

Es el fallo silencioso más caro del proyecto: la sonda corre limpio y devuelve
números con la pinta correcta aunque midan otra cosa, y el mapa de calor es la
visualización central de la herramienta. De ahí las dos rutas independientes.

1. La ruta de la autodiferenciación contra diferencias finitas centradas, que no
   comparten nada: una deriva el grafo hacia atrás, la otra perturba el estado
   en el paso t y vuelve a recorrer el resto de la secuencia hacia adelante. En
   doble precisión, con la perturbación de 1e-5 que esta prueba usa, el error de
   las diferencias centradas queda del orden de 1e-10, así que exigir 1e-6 es
   holgado y aun así delata cualquier error real.

   El control negativo es el gancho sobre la salida de la capa completa, que es
   justo lo que la especificación dice que no sirve (§5.1): tiene que discrepar
   de las diferencias finitas en los pasos anteriores al último.

2. El recorrido paso a paso contra la capa completa, para que no haya duda de
   que la sonda mide la misma red que entrena. El control negativo es el mismo
   recorrido sin pasar el estado de un paso al siguiente.

Al final, la medición de tiempos para §2.5. Solo se reporta: decidir si la sonda
se calcula en cada época o cada N es cosa de esa subtarea.
"""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import datos
import entrenamiento as ent
import modelos
import sonda

SEMILLA = 1234

# Criterios, fijados antes de correr.
PASOS_PRUEBA = 10
MUESTRAS_PRUEBA = 8
PERTURBACION = 1e-5
TOLERANCIA_RELATIVA = 1e-6
MARGEN_CONTROL_NEGATIVO = 0.5
TOLERANCIA_RECORRIDO = 1e-5


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    marca = "ok  " if veredicto else "FALLA"
    print(f"  [{marca}] {etiqueta}{(' — ' + detalle) if detalle else ''}")
    return veredicto


def _error_relativo(aproximado: torch.Tensor, exacto: torch.Tensor,
                    comparables: torch.Tensor = None) -> float:
    """Error relativo entre dos vectores, sobre las componentes comparables. Si
    los dos son cero, el error es cero: es el caso de la celda del último paso,
    donde las dos rutas coinciden en que no llega gradiente.

    La escala es el máximo del gradiente exacto en el paso completo, no por
    componente: dividir componente a componente haría que una componente con
    gradiente casi nulo dominara el error relativo sin que eso signifique
    nada."""
    escala = float(exacto.abs().max())
    diferencia = (aproximado - exacto).abs()
    if comparables is not None:
        diferencia = diferencia[comparables]
        if diferencia.numel() == 0:
            return 0.0
    if escala == 0.0:
        return float(diferencia.max())
    return float(diferencia.max()) / escala


# ── Los casos que se prueban ─────────────────────────────────────────────────

def _caso(problema: str, tipo: str) -> tuple:
    """Devuelve (red en doble precisión, entrada, objetivo) con la secuencia
    corta y el lote pequeño que las diferencias finitas pueden permitirse."""
    if problema == "suma":
        d = datos.cargar_suma(SEMILLA, PASOS_PRUEBA)
        vocabulario = 0
    elif problema == "texto":
        d = datos.cargar_texto(SEMILLA, PASOS_PRUEBA)
        vocabulario = len(d.vocabulario)
    else:
        raise ValueError(f"caso no previsto: {problema!r}")

    torch.manual_seed(SEMILLA)
    red = modelos.construir(problema, tipo, vocabulario).double()
    entrada = d.entrada_prueba[:MUESTRAS_PRUEBA]
    objetivo = d.objetivo_prueba[:MUESTRAS_PRUEBA]
    if problema != "texto":
        entrada = entrada.double()
        objetivo = objetivo.double()
    return red, entrada, objetivo


def _estados_base(red, entrada: torch.Tensor) -> tuple:
    """Los estados de cada paso, desprendidos del grafo, que las diferencias
    finitas van a perturbar."""
    with torch.no_grad():
        estados_h, estados_c, _ = sonda.recorrer(red, entrada)
    return ([h.clone() for h in estados_h], [c.clone() for c in estados_c])


def _perdida_desde(red, x: torch.Tensor, t: int, estado,
                   problema: str, objetivo: torch.Tensor) -> tuple:
    """Pérdidas por muestra continuando desde el paso siguiente a `t`, con el
    estado que se le pase, y el patrón de unidades activas de los pasos
    recorridos.

    Con t igual al último paso no hay nada que recorrer y la pérdida sale del
    estado dado: por eso perturbar la celda del último paso no cambia nada —el
    estado oculto con que se calcula la salida ya está hecho— y perturbar el
    estado oculto sí.

    El patrón hace falta solo con ReLU, y es lo que permite saber si una
    perturbación cruzó un codo: ver `_gradiente_numerico`."""
    patron = []
    with torch.no_grad():
        for s in range(t + 1, x.shape[1]):
            _, estado = red.paso(x[:, s:s + 1, :], estado)
            h = estado[0] if isinstance(estado, tuple) else estado
            patron.append(h[0] > 0)
        h = estado[0] if isinstance(estado, tuple) else estado
        perdidas = sonda.perdida_por_muestra(problema, red.salida(h[0]), objetivo)
    activas = (torch.cat(patron, dim=1) if patron
               else torch.zeros(perdidas.shape[0], 0, dtype=torch.bool))
    return perdidas, activas


def _gradiente_numerico(red, entrada: torch.Tensor, objetivo: torch.Tensor,
                        problema: str, t: int, cual: str,
                        base_h: list, base_c: list) -> torch.Tensor:
    """Gradiente de la pérdida respecto al estado del paso `t` por diferencias
    finitas centradas. `cual` es "h" o "c". Devuelve (gradiente, comparables).

    Se perturba la misma componente en todas las muestras a la vez y se miran
    las pérdidas sin reducir: como las muestras no interactúan, una sola pasada
    da la derivada de esa componente para todas. Eso baja el costo de
    (muestras × unidades) pasadas a solo (unidades).

    `comparables` marca las componentes en que la diferencia finita es una
    referencia válida, y con ReLU no siempre lo es: la función tiene un codo en
    cero, así que si la perturbación hace que una unidad de un paso posterior
    pase de apagada a encendida, las dos evaluaciones caen en ramas distintas y
    la diferencia centrada promedia dos derivadas que no son la misma. No es un
    error de la sonda: en ese punto la derivada no existe. Se detecta
    comparando el patrón de unidades activas de las dos evaluaciones y esas
    componentes quedan fuera de la comparación, contadas y reportadas.

    Con tanh y con la LSTM no se excluye nada: son funciones suaves y no hay
    codo que cruzar."""
    with torch.no_grad():
        x = red.entrada_recurrente(entrada)
    unidades = base_h[t].shape[2]
    muestras = base_h[t].shape[1]
    numerico = torch.zeros(muestras, unidades, dtype=torch.float64)
    comparables = torch.ones(muestras, unidades, dtype=torch.bool)
    hay_codo = red.tipo == modelos.TIPO_IRNN

    for j in range(unidades):
        perdidas, patrones = [], []
        for signo in (+1.0, -1.0):
            h = base_h[t].clone()
            c = base_c[t].clone() if base_c else None
            objetivo_perturbado = h if cual == "h" else c
            objetivo_perturbado[0, :, j] += signo * PERTURBACION
            estado = (h, c) if base_c else h
            perdida, activas = _perdida_desde(red, x, t, estado, problema,
                                              objetivo)
            perdidas.append(perdida)
            patrones.append(activas)
        numerico[:, j] = (perdidas[0] - perdidas[1]) / (2.0 * PERTURBACION)
        if hay_codo and patrones[0].shape[1]:
            comparables[:, j] = ~(patrones[0] != patrones[1]).any(dim=1)
    return numerico, comparables


def _gradiente_del_gancho(red, entrada: torch.Tensor, objetivo: torch.Tensor,
                          problema: str) -> torch.Tensor:
    """El control negativo: un gancho sobre la salida de la capa recurrente
    completa. Devuelve (muestras, pasos, unidades).

    Es lo que la especificación dice que no sirve, y aquí se comprueba que no
    sirve: la capa completa es una sola operación para la autodiferenciación, así
    que si la pérdida depende solo de la última salida, el gradiente respecto a
    las salidas intermedias es exactamente cero."""
    x = red.entrada_recurrente(entrada)
    salidas, _ = red.recurrente(x)
    salidas.retain_grad()
    perdida = sonda.perdida_por_muestra(
        problema, red.salida(salidas[:, -1, :]), objetivo).sum()
    perdida.backward()
    return salidas.grad


def verificar_contra_diferencias_finitas() -> bool:
    print("\nAutodiferenciación contra diferencias finitas centradas")
    print(f"  (T={PASOS_PRUEBA}, {MUESTRAS_PRUEBA} muestras, doble precisión, "
          f"perturbación {PERTURBACION:g})")
    bien = True
    casos = (("suma", modelos.TIPO_RNN), ("suma", modelos.TIPO_LSTM),
             ("suma", modelos.TIPO_IRNN), ("texto", modelos.TIPO_LSTM))

    for problema, tipo in casos:
        red, entrada, objetivo = _caso(problema, tipo)
        grad_h, grad_c = sonda.gradientes(red, entrada, objetivo, problema)
        base_h, base_c = _estados_base(red, entrada)
        gancho = _gradiente_del_gancho(red, entrada, objetivo, problema)

        peor_h, peor_c, peor_gancho = 0.0, 0.0, 1e9
        excluidas, totales = 0, 0
        for t in range(PASOS_PRUEBA):
            numerico, comparables = _gradiente_numerico(
                red, entrada, objetivo, problema, t, "h", base_h, base_c)
            exacto = (grad_h[t][0] if grad_h[t] is not None
                      else torch.zeros_like(numerico))
            peor_h = max(peor_h, _error_relativo(numerico, exacto, comparables))
            excluidas += int((~comparables).sum())
            totales += comparables.numel()

            # El control negativo solo tiene sentido antes del último paso: en el
            # último, el gancho coincide porque la pérdida sale de ahí.
            if t < PASOS_PRUEBA - 1:
                peor_gancho = min(peor_gancho,
                                  _error_relativo(gancho[:, t, :], numerico,
                                                  comparables))

            if base_c:
                numerico_c, comparables_c = _gradiente_numerico(
                    red, entrada, objetivo, problema, t, "c", base_h, base_c)
                exacto_c = (grad_c[t][0] if grad_c[t] is not None
                            else torch.zeros_like(numerico_c))
                peor_c = max(peor_c, _error_relativo(numerico_c, exacto_c,
                                                     comparables_c))

        etiqueta = f"{problema}, {tipo}"
        nota = ""
        if excluidas:
            nota = (f"; {excluidas} de {totales} componentes fuera de la "
                    f"comparación por caer en el codo de la ReLU")
        bien &= _linea(f"{etiqueta}: el gradiente respecto a h_t coincide",
                       peor_h < TOLERANCIA_RELATIVA,
                       f"peor error relativo {peor_h:.2e}{nota}")
        if base_c:
            bien &= _linea(f"{etiqueta}: el gradiente respecto a c_t coincide",
                           peor_c < TOLERANCIA_RELATIVA,
                           f"peor error relativo {peor_c:.2e}")
        bien &= _linea(
            f"{etiqueta}: control negativo, el gancho sobre la capa completa "
            f"discrepa en t < T",
            peor_gancho > MARGEN_CONTROL_NEGATIVO,
            f"mejor error relativo del gancho {peor_gancho:.2f}; el gancho da "
            f"{float(gancho[:, :-1, :].abs().max()):.1e} de máximo en esos pasos")
    return bien


# ── 2. El recorrido paso a paso contra la capa completa ──────────────────────

def _recorrido_suelto(red, x: torch.Tensor) -> torch.Tensor:
    """El control negativo del recorrido: cada paso con el estado inicial en
    cero, sin pasarle el del paso anterior. Es la recurrencia rota."""
    salidas = []
    with torch.no_grad():
        for t in range(x.shape[1]):
            salida, _ = red.paso(x[:, t:t + 1, :], None)
            salidas.append(salida[:, 0, :])
    return torch.stack(salidas, dim=1)


def verificar_recorrido() -> bool:
    print("\nEl recorrido paso a paso calcula lo mismo que la capa completa")
    print(f"  (precisión simple, tolerancia {TOLERANCIA_RECORRIDO:g})")
    bien = True
    for problema, perilla, tipo in (("suma", 50, modelos.TIPO_RNN),
                                    ("suma", 50, modelos.TIPO_LSTM),
                                    ("suma", 50, modelos.TIPO_IRNN),
                                    ("texto", 25, modelos.TIPO_LSTM)):
        if problema == "suma":
            d = datos.cargar_suma(SEMILLA, perilla)
            vocabulario = 0
        else:
            d = datos.cargar_texto(SEMILLA, perilla)
            vocabulario = len(d.vocabulario)
        torch.manual_seed(SEMILLA)
        red = modelos.construir(problema, tipo, vocabulario)
        entrada = d.entrada_prueba[:64]

        with torch.no_grad():
            x = red.entrada_recurrente(entrada)
            completa, _ = red.recurrente(x)
            estados_h, _, _ = sonda.recorrer(red, entrada)
            paso_a_paso = torch.stack([h[0] for h in estados_h], dim=1)
            suelto = _recorrido_suelto(red, x)

        diferencia = float((paso_a_paso - completa).abs().max())
        diferencia_suelta = float((suelto - completa).abs().max())
        etiqueta = f"{problema} {tipo}, T={entrada.shape[1]}"
        bien &= _linea(f"{etiqueta}: coinciden",
                       diferencia < TOLERANCIA_RECORRIDO,
                       f"diferencia máxima {diferencia:.2e}")
        bien &= _linea(
            f"{etiqueta}: control negativo, sin pasar el estado difieren",
            diferencia_suelta > TOLERANCIA_RECORRIDO,
            f"diferencia máxima {diferencia_suelta:.2e}")
    return bien


# ── Medición de tiempos, para §2.5 ──────────────────────────────────────────

def medir_tiempos() -> None:
    print("\nTiempos en CPU, módulo Celda (solo se reportan, para §2.5)")
    for problema, perilla in (("suma", 200), ("texto", 100)):
        par = ent.crear_par(problema, perilla, config.MODULO_CELDA, SEMILLA,
                            epocas=1)
        inicio = time.perf_counter()
        sonda.sondear_par(par, 0)
        tiempo_sonda = time.perf_counter() - inicio

        inicio = time.perf_counter()
        ent.avanzar_epoca(par)
        tiempo_epoca = time.perf_counter() - inicio

        print(f"  {problema}, perilla {perilla}: sonda de las dos redes "
              f"{tiempo_sonda:.3f} s, una época {tiempo_epoca:.3f} s "
              f"({100 * tiempo_sonda / tiempo_epoca:.1f} % de la época)")


def main() -> int:
    print("=" * 72)
    print("verificar_sonda.py — la sonda del gradiente de §1.4")
    print("=" * 72)
    bien = verificar_contra_diferencias_finitas()
    bien &= verificar_recorrido()
    medir_tiempos()
    print("\n" + "=" * 72)
    print("SONDA: " + ("todo pasa" if bien else "HAY FALLAS"))
    print("=" * 72)
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
