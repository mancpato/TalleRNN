"""
experimentos/verificar_sonda.py — TalleRNN
Arnés de la sonda del gradiente: comprueba que mide de verdad el gradiente
respecto a cada estado intermedio en las tres celdas —RNN simple, GRU y LSTM—
y en las dos activaciones de la RNN simple, que el paso de la LSTM escrito con
las compuertas a la vista calcula lo mismo que `nn.LSTM`, y que recorrer la
secuencia paso a paso coincide con la capa completa.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/verificar_sonda.py

Es el fallo silencioso más caro del proyecto: la sonda corre limpio y devuelve
números con la pinta correcta aunque midan otra cosa, y el mapa de calor es la
visualización central de la herramienta.

Lo que una versión anterior de este arnés no detectó, y por qué. Las diferencias
finitas perturbaban la celda sin rehacer el estado oculto de ese mismo paso, así
que medían la misma derivada parcial que la sonda calculaba, y las dos
coincidían en algo que no era la derivada que el mapa debe mostrar. Dos rutas
que comparten el error no lo delatan. Ahora, al perturbar c_t se rehace
h_t = o_t · tanh(c_t) con la compuerta de salida de ese paso y se sigue desde
ahí, que es la derivada total, y el control negativo es precisamente la versión
anterior: tiene que dar cero en el último paso donde las diferencias finitas dan
un número.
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
    """Error relativo entre dos vectores, sobre las componentes comparables.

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


def _caso(problema: str, tipo: str,
          activacion: str = modelos.ACTIVACION_TANH) -> tuple:
    """Devuelve (red en doble precisión, entrada, objetivo) con la secuencia
    corta y el lote pequeño que las diferencias finitas pueden permitirse.

    `activacion` solo la tiene la RNN simple, y es lo que el módulo Activación
    varía (spec §4.4): con ReLU la sonda recorre el mismo camino, pero la
    referencia no vale en las componentes que caen en el codo, y de eso se
    ocupa `_gradiente_numerico`."""
    if problema == "suma":
        d = datos.cargar_suma(SEMILLA, PASOS_PRUEBA)
        vocabulario = 0
    elif problema == "texto":
        d = datos.cargar_texto(SEMILLA, PASOS_PRUEBA)
        vocabulario = len(d.vocabulario)
    else:
        raise ValueError(f"caso no previsto: {problema!r}")

    torch.manual_seed(SEMILLA)
    red = modelos.construir(problema, tipo, vocabulario,
                            activacion=activacion).double()
    entrada = d.entrada_prueba[:MUESTRAS_PRUEBA]
    objetivo = d.objetivo_prueba[:MUESTRAS_PRUEBA]
    if problema != "texto":
        entrada = entrada.double()
        objetivo = objetivo.double()
    return red, entrada, objetivo


# ── 1. Autodiferenciación contra diferencias finitas ─────────────────────────

def _continuar(red, x: torch.Tensor, t: int, h: torch.Tensor, c: torch.Tensor,
               problema: str, objetivo: torch.Tensor) -> tuple:
    """Pérdidas por muestra siguiendo desde el paso posterior a `t` con los
    estados que se le pasen, y el patrón de unidades activas de los pasos
    recorridos.

    Con t igual al último paso no hay nada que recorrer y la pérdida sale del
    estado oculto dado. El patrón hace falta solo con ReLU: ver
    `_gradiente_numerico`."""
    patron = []
    with torch.no_grad():
        for s in range(t + 1, x.shape[1]):
            if red.tipo == modelos.TIPO_LSTM:
                h, c, _ = sonda.paso_lstm(red.recurrente, x[:, s, :], h, c)
            else:
                _, estado = red.paso(x[:, s:s + 1, :], h.unsqueeze(0))
                h = estado[0]
            patron.append(h > 0)
        perdidas = sonda.perdida_por_muestra(problema, red.salida(h), objetivo)
    activas = (torch.cat(patron, dim=1) if patron
               else torch.zeros(perdidas.shape[0], 0, dtype=torch.bool))
    return perdidas, activas


def _gradiente_numerico(red, entrada, objetivo, problema: str, t: int,
                        cual: str, base) -> tuple:
    """Gradiente de la pérdida respecto al estado del paso `t` por diferencias
    finitas centradas. `cual` es "oculto" o "celda". Devuelve (gradiente,
    comparables).

    Al perturbar la celda se rehace el estado oculto del mismo paso con la
    compuerta de salida guardada, h_t = o_t · tanh(c_t), antes de seguir. Sin
    ese paso se mediría la derivada parcial, que es justo el error que esta
    prueba existe para detectar.

    Se perturba la misma componente en todas las muestras a la vez y se miran
    las pérdidas sin reducir: como las muestras no interactúan, una sola pasada
    da la derivada de esa componente para todas.

    `comparables` marca las componentes en que la diferencia finita es una
    referencia válida, y con ReLU no siempre lo es: la función tiene un codo en
    cero, así que si la perturbación hace que una unidad de un paso posterior
    pase de apagada a encendida, las dos evaluaciones caen en ramas distintas y
    la diferencia centrada promedia dos derivadas que no son la misma. No es un
    error de la sonda: en ese punto la derivada no existe. Esas componentes
    quedan fuera, contadas y reportadas. Con tanh y con la LSTM no se excluye
    nada: son funciones suaves."""
    with torch.no_grad():
        x = red.entrada_recurrente(entrada)
    muestras, unidades = base.oculto[t].shape
    numerico = torch.zeros(muestras, unidades, dtype=torch.float64)
    comparables = torch.ones(muestras, unidades, dtype=torch.bool)
    # Se pregunta por la activación de la capa y no por el tipo de celda: con
    # el módulo Activación habrá RNN simples con ReLU, y entonces esto tiene que
    # seguir valiendo. Hoy ninguna celda del programa la lleva, así que no se
    # excluye ninguna componente.
    hay_codo = getattr(red.recurrente, "nonlinearity", "") == "relu"

    for j in range(unidades):
        perdidas, patrones = [], []
        for signo in (+1.0, -1.0):
            h = base.oculto[t].clone()
            c = base.celda[t].clone() if base.celda else None
            if cual == "celda":
                c[:, j] += signo * PERTURBACION
                h = base.compuerta_salida[t] * torch.tanh(c)
            else:
                h[:, j] += signo * PERTURBACION
            perdida, activas = _continuar(red, x, t, h, c, problema, objetivo)
            perdidas.append(perdida)
            patrones.append(activas)
        numerico[:, j] = (perdidas[0] - perdidas[1]) / (2.0 * PERTURBACION)
        if hay_codo and patrones[0].shape[1]:
            comparables[:, j] = ~(patrones[0] != patrones[1]).any(dim=1)
    return numerico, comparables


def _gradiente_del_gancho(red, entrada, objetivo, problema: str) -> torch.Tensor:
    """Un gancho sobre la salida de la capa recurrente completa, que es lo que
    la especificación dice que no sirve (§5.1): si la pérdida depende solo de la
    última salida, el gradiente respecto a las salidas intermedias es
    exactamente cero."""
    x = red.entrada_recurrente(entrada)
    salidas, _ = red.recurrente(x)
    salidas.retain_grad()
    perdida = sonda.perdida_por_muestra(
        problema, red.salida(salidas[:, -1, :]), objetivo).sum()
    perdida.backward()
    return salidas.grad


def _gradiente_parcial_de_la_celda(red, entrada, objetivo, problema: str) -> list:
    """La ruta anterior a esta corrección: pedirle a la autodiferenciación el
    gradiente respecto al c_t que `nn.LSTM` devuelve.

    `nn.LSTM` entrega h_t y c_t como dos salidas de la misma operación, no una
    derivada de la otra, así que ese gradiente omite el camino de c_t a h_t
    dentro del mismo paso. En el último paso ese camino es el único que hay, de
    modo que el gradiente sale cero. Es el control negativo."""
    x = red.entrada_recurrente(entrada)
    estado, celdas = None, []
    for t in range(x.shape[1]):
        _, estado = red.recurrente(x[:, t:t + 1, :], estado)
        celdas.append(estado[1])
    perdida = sonda.perdida_por_muestra(
        problema, red.salida(estado[0][0]), objetivo).sum()
    return torch.autograd.grad(perdida, celdas, allow_unused=True)


def verificar_contra_diferencias_finitas() -> bool:
    print("\nAutodiferenciación contra diferencias finitas centradas")
    print(f"  (T={PASOS_PRUEBA}, {MUESTRAS_PRUEBA} muestras, doble precisión, "
          f"perturbación {PERTURBACION:g})")
    bien = True
    # La RNN simple va dos veces, una por activación: son las dos redes del
    # módulo Activación, y la de ReLU es la única que mete componentes en el
    # codo, que es lo que la referencia tiene que saber excluir.
    casos = (("suma", modelos.TIPO_RNN, modelos.ACTIVACION_TANH),
             ("suma", modelos.TIPO_RNN, modelos.ACTIVACION_RELU),
             ("suma", modelos.TIPO_GRU, modelos.ACTIVACION_TANH),
             ("suma", modelos.TIPO_LSTM, modelos.ACTIVACION_TANH),
             ("texto", modelos.TIPO_GRU, modelos.ACTIVACION_TANH),
             ("texto", modelos.TIPO_LSTM, modelos.ACTIVACION_TANH))

    for problema, tipo, activacion in casos:
        red, entrada, objetivo = _caso(problema, tipo, activacion)
        grad_h, grad_c = sonda.gradientes(red, entrada, objetivo, problema)
        with torch.no_grad():
            recorrido = sonda.recorrer(red, entrada)
        base = sonda.Recorrido([h.clone() for h in recorrido.oculto],
                               [c.clone() for c in recorrido.celda],
                               [o.clone() for o in recorrido.compuerta_salida],
                               None)
        gancho = _gradiente_del_gancho(red, entrada, objetivo, problema)
        es_lstm = tipo == modelos.TIPO_LSTM
        if es_lstm:
            parcial = _gradiente_parcial_de_la_celda(red, entrada, objetivo,
                                                     problema)

        peor_h, peor_c, peor_gancho = 0.0, 0.0, 1e9
        numerico_ultima_celda = None
        excluidas, totales = 0, 0

        for t in range(PASOS_PRUEBA):
            numerico, comparables = _gradiente_numerico(
                red, entrada, objetivo, problema, t, "oculto", base)
            peor_h = max(peor_h, _error_relativo(numerico, grad_h[t], comparables))
            excluidas += int((~comparables).sum())
            totales += comparables.numel()

            # El gancho solo puede discrepar antes del último paso: en el
            # último coincide, porque la pérdida sale justo de ahí.
            if t < PASOS_PRUEBA - 1:
                peor_gancho = min(peor_gancho,
                                  _error_relativo(gancho[:, t, :], numerico,
                                                  comparables))
            if es_lstm:
                numerico_c, _ = _gradiente_numerico(
                    red, entrada, objetivo, problema, t, "celda", base)
                peor_c = max(peor_c, _error_relativo(numerico_c, grad_c[t]))
                if t == PASOS_PRUEBA - 1:
                    numerico_ultima_celda = numerico_c

        etiqueta = (f"{problema}, {tipo}" if tipo != modelos.TIPO_RNN
                    else f"{problema}, {tipo} con {activacion}")
        nota = ""
        if excluidas:
            nota = (f"; {excluidas} de {totales} componentes fuera de la "
                    f"comparación por caer en el codo de la ReLU")
        bien &= _linea(f"{etiqueta}: el gradiente respecto a h_t coincide",
                       peor_h < TOLERANCIA_RELATIVA,
                       f"peor error relativo {peor_h:.2e}{nota}")
        if es_lstm:
            bien &= _linea(
                f"{etiqueta}: la derivada total respecto a c_t coincide en "
                f"todos los pasos",
                peor_c < TOLERANCIA_RELATIVA,
                f"peor error relativo {peor_c:.2e}")
            ultima_parcial = parcial[PASOS_PRUEBA - 1]
            bien &= _linea(
                f"{etiqueta}: control negativo, la derivada parcial da cero en "
                f"el último paso",
                ultima_parcial is None or float(ultima_parcial.abs().max()) == 0.0,
                f"diferencias finitas dan "
                f"{float(numerico_ultima_celda.abs().max()):.3e} ahí")
        bien &= _linea(
            f"{etiqueta}: control negativo, el gancho sobre la capa completa "
            f"discrepa en t < T",
            peor_gancho > MARGEN_CONTROL_NEGATIVO,
            f"mejor error relativo del gancho {peor_gancho:.2f}; el gancho da "
            f"{float(gancho[:, :-1, :].abs().max()):.1e} de máximo en esos pasos")
    return bien


# ── 2. El paso escrito a mano contra nn.LSTM ─────────────────────────────────

def verificar_paso_lstm() -> bool:
    print("\nEl paso con la celda a la vista calcula lo mismo que nn.LSTM")
    print(f"  (precisión simple, tolerancia {TOLERANCIA_RECORRIDO:g})")
    bien = True
    for problema, perilla in (("suma", 50), ("texto", 25)):
        if problema == "suma":
            d = datos.cargar_suma(SEMILLA, perilla)
            vocabulario = 0
        else:
            d = datos.cargar_texto(SEMILLA, perilla)
            vocabulario = len(d.vocabulario)
        torch.manual_seed(SEMILLA)
        red = modelos.construir(problema, modelos.TIPO_LSTM, vocabulario)
        entrada = d.entrada_prueba[:64]

        with torch.no_grad():
            x = red.entrada_recurrente(entrada)
            salidas, (h_final, c_final) = red.recurrente(x)
            recorrido = sonda.recorrer(red, entrada)
            a_mano_h = torch.stack(recorrido.oculto, dim=1)
            a_mano_c = recorrido.celda[-1]

            # Control negativo: con la compuerta de salida fija en uno, el
            # estado oculto deja de ser o_t · tanh(c_t) y tiene que discrepar.
            h, c = torch.zeros_like(h_final[0]), torch.zeros_like(c_final[0])
            for t in range(x.shape[1]):
                _, c, _ = sonda.paso_lstm(red.recurrente, x[:, t, :], h, c)
                h = torch.tanh(c)
            suelto = h

        dif_h = float((a_mano_h - salidas).abs().max())
        dif_c = float((a_mano_c - c_final[0]).abs().max())
        dif_suelto = float((suelto - h_final[0]).abs().max())
        etiqueta = f"{problema}, T={entrada.shape[1]}"
        bien &= _linea(f"{etiqueta}: mismos h_t en todos los pasos",
                       dif_h < TOLERANCIA_RECORRIDO,
                       f"diferencia máxima {dif_h:.2e}")
        bien &= _linea(f"{etiqueta}: misma c_T",
                       dif_c < TOLERANCIA_RECORRIDO,
                       f"diferencia máxima {dif_c:.2e}")
        bien &= _linea(
            f"{etiqueta}: control negativo, con la compuerta de salida fija en "
            f"uno difieren",
            dif_suelto > TOLERANCIA_RECORRIDO,
            f"diferencia máxima {dif_suelto:.2e}")
    return bien


# ── 3. El recorrido paso a paso contra la capa completa ──────────────────────

def verificar_recorrido() -> bool:
    print("\nEl recorrido paso a paso calcula lo mismo que la capa completa")
    print(f"  (precisión simple, tolerancia {TOLERANCIA_RECORRIDO:g})")
    bien = True
    for problema, perilla, tipo in (("suma", 50, modelos.TIPO_RNN),
                                    ("suma", 50, modelos.TIPO_GRU),
                                    ("suma", 50, modelos.TIPO_LSTM),
                                    ("texto", 25, modelos.TIPO_GRU),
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
            paso_a_paso = torch.stack(sonda.recorrer(red, entrada).oculto, dim=1)
            # Control negativo: cada paso desde el estado en cero, sin pasarle
            # el del paso anterior. Es la recurrencia rota.
            sueltas = []
            for t in range(x.shape[1]):
                salida, _ = red.paso(x[:, t:t + 1, :], None)
                sueltas.append(salida[:, 0, :])
            suelto = torch.stack(sueltas, dim=1)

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


def medir_tiempos() -> None:
    print("\nTiempos en CPU, módulo Celda (solo se reportan)")
    for problema, perilla in (("suma", 200), ("texto", 100)):
        enj = ent.crear_enjambre(problema, perilla, config.MODULO_CELDA,
                                 SEMILLA, epocas=1,
                                 dispositivo=config.DISPOSITIVO_CPU)
        inicio = time.perf_counter()
        sonda.sondear_enjambre(enj, 0)
        tiempo_sonda = time.perf_counter() - inicio

        inicio = time.perf_counter()
        ent.avanzar_epoca(enj)
        tiempo_epoca = time.perf_counter() - inicio

        print(f"  {problema}, perilla {perilla}: sonda de las "
              f"{len(enj.redes)} redes {tiempo_sonda:.3f} s, una época "
              f"{tiempo_epoca:.3f} s "
              f"({100 * tiempo_sonda / tiempo_epoca:.1f} % de la época)")


def main() -> int:
    print("=" * 72)
    print("verificar_sonda.py — la sonda del gradiente")
    print("=" * 72)
    bien = verificar_contra_diferencias_finitas()
    bien &= verificar_paso_lstm()
    bien &= verificar_recorrido()
    medir_tiempos()
    print("\n" + "=" * 72)
    print("SONDA: " + ("todo pasa" if bien else "HAY FALLAS"))
    print("=" * 72)
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
