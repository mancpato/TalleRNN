"""contexto_texto.py — arnés de medición para TalleRNN

Cuánto contexto usa una red en el texto. Hoy la pérdida de prueba es el promedio
sobre las T posiciones de cada ventana y no dice si la red aprovecha un
carácter, tres o cien. Aquí se mide la pérdida en cada posición k de la ventana,
con k = cuántos caracteres ha leído la red (k = 1 predice el segundo carácter
de la ventana dado el primero), de cada red del módulo Celda antes y después de
entrenarla, y se compara con los atajos de n-gramas de `atajo_texto.py`. Con eso
se decide si la perilla T enseña algo y si bajar del atajo de tres caracteres
basta como criterio de "aprendió".

Es un arnés de medición y de verificación a la vez; no toca el motor. La pérdida
por posición sale de la salida de la red sobre el conjunto de prueba del motor
(`entrenamiento.crear_enjambre`), que ya tiene la forma (ventanas, T,
vocabulario), y de `cross_entropy` sin promediar. Las redes se entrenan con
`entrenamiento.avanzar_epoca`, como las entrena el programa: Adam con
`config.TASA_ADAM`, 60 épocas (`config.EPOCAS`).

Qué se comprueba, con el criterio fijado antes de correr:
  a) el promedio de las pérdidas por posición de cada red entrenada coincide a
     1e-4 bits con la pérdida de prueba que el motor anotó en la última época.
     Control negativo: el promedio sin la primera posición no coincide.
  b) sin entrenar, la mediana entre semillas de la pérdida en cada posición queda
     a 0.15 bits de log2(vocabulario). Control negativo: la red entrenada no.
  c) entrenada, la mediana en k = 1 queda a 0.15 bits del atajo de dos
     caracteres. Control negativo: la red sin entrenar no. Es un hallazgo y no un
     fallo: con T = 100 la RNN simple y la GRU quedan a 0.29 y 0.23 bits, quizá
     porque k = 1 pesa 1/100 de la pérdida y con T = 25 pesa 1/25 (inferido, no
     medido). El arnés la imprime como observación, con la misma tolerancia, y
     no cambia su código de salida.
Los atajos de 4 y 5 caracteres, y su comprobación contra una ruta independiente,
son de `atajo_texto.py`.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/contexto_texto.py
    PYTHONPATH=. python experimentos/contexto_texto.py --cpu
"""

import argparse
import math
import statistics
import sys
import time
from pathlib import Path

import torch


def _pedir_redondeo() -> bool:
    """Pide el redondeo de subnormales al importar, antes de la primera
    operación con tensores y de que exista el grupo de hilos (D82)."""
    return bool(torch.set_flush_denormal(True))


REDONDEO_ACEPTADO = _pedir_redondeo()

_AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(_AQUI.parent))
sys.path.insert(1, str(_AQUI))

import atajo_texto
import config
import datos
import entrenamiento
import ngramas

PROBLEMA = "texto"
PERILLAS = (25, 100)
SEMILLAS = (0, 1, 42, 556, 6226)
EPOCAS = config.EPOCAS[PROBLEMA]
POSICIONES_IMPRESAS = (1, 2, 3, 4, 5, 10, 25, 50, 75, 100)
TOLERANCIA_PROMEDIO = 1e-4
TOLERANCIA_NIVEL = 0.15
LN2 = math.log(2.0)


# ── Una red ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def perdida_por_posicion(enj, red) -> list:
    """La pérdida de prueba en bits por carácter en cada una de las T posiciones:
    el promedio, sobre todas las ventanas de prueba, de la entropía cruzada de la
    posición. Los lotes son los del motor, y cada posición pesa por el número de
    ventanas, que es el mismo en todas."""
    red.eval()
    entrada, objetivo = enj.entrada_prueba, enj.objetivo_prueba
    suma = torch.zeros(entrada.shape[1], dtype=torch.float64,
                       device=entrada.device)
    for inicio in range(0, entrada.shape[0], config.TAMANIO_LOTE):
        x = entrada[inicio:inicio + config.TAMANIO_LOTE]
        y = objetivo[inicio:inicio + config.TAMANIO_LOTE]
        prediccion = red(x)
        perdida = torch.nn.functional.cross_entropy(
            prediccion.reshape(-1, prediccion.shape[-1]), y.reshape(-1),
            reduction="none").view(y.shape)
        suma += perdida.double().sum(dim=0)
    red.train()
    return (suma / entrada.shape[0] / LN2).tolist()


def corrida(perilla: int, semilla: int, dispositivo: str) -> dict:
    """Entrena el módulo Celda y devuelve, por red, la pérdida por posición antes
    y después de entrenar y la métrica de prueba que anotó el motor."""
    enj = entrenamiento.crear_enjambre(
        PROBLEMA, perilla, config.MODULO_CELDA, semilla, epocas=EPOCAS,
        dispositivo=dispositivo)
    sin_entrenar = {e.etiqueta: perdida_por_posicion(enj, e.red)
                    for e in enj.redes}
    while not entrenamiento.terminado(enj):
        entrenamiento.avanzar_epoca(enj)
    redes = {}
    for e in enj.redes:
        if e.estado == config.ESTADO_DIVERGENTE:
            raise RuntimeError(f"{e.etiqueta} divergió con T={perilla} y "
                               f"semilla {semilla}: {e.motivo}")
        if len(e.historial) != EPOCAS:
            raise RuntimeError(f"{e.etiqueta} entrenó {len(e.historial)} épocas "
                               f"y se pedían {EPOCAS}")
        redes[e.etiqueta] = {
            "sin_entrenar": sin_entrenar[e.etiqueta],
            "entrenada": perdida_por_posicion(enj, e.red),
            "motor": e.historial[-1]["metrica_prueba"],
        }
    return {"redes": redes, "vocabulario": len(enj.datos_problema.vocabulario)}


# ── Tablas y comprobaciones ──────────────────────────────────────────────────

def mediana_por_posicion(series: list) -> list:
    return [statistics.median(columna) for columna in zip(*series)]


def imprimir(corridas: dict, atajos: dict, lineas: list) -> dict:
    """Las tablas de la mediana entre semillas por posición, y las medianas que
    las comprobaciones necesitan."""
    medianas = {}
    for perilla in PERILLAS:
        ks = [k for k in POSICIONES_IMPRESAS if k <= perilla]
        etiquetas = list(corridas[(perilla, SEMILLAS[0])]["redes"])
        lineas.append("")
        lineas.append(f"PÉRDIDA DE PRUEBA POR POSICIÓN — T = {perilla}, módulo Celda, "
                      f"{EPOCAS} épocas, mediana de {len(SEMILLAS)} semillas "
                      "(bits por carácter; k = caracteres leídos)")
        lineas.append("  " + "".ljust(24) + "".join(f"k={k:<7d}" for k in ks)
                      + "promedio")
        for etiqueta in etiquetas:
            for momento, nombre in (("sin_entrenar", "sin entrenar"),
                                    ("entrenada", "entrenada")):
                series = [corridas[(perilla, s)]["redes"][etiqueta][momento]
                          for s in SEMILLAS]
                m = mediana_por_posicion(series)
                medianas[(perilla, etiqueta, momento)] = m
                celdas = "".join(f"{m[k - 1]:<9.3f}" for k in ks)
                lineas.append(f"  {etiqueta + ', ' + nombre:<24}{celdas}"
                              f"{sum(m) / len(m):.3f}")
        lineas.append("  atajos de n-gramas (promedio de la ventana, no por "
                      "posición): " + ", ".join(
                          f"{o} car. {atajos[perilla][o]['bits']:.3f}"
                          for o in atajo_texto.ORDENES_TODOS))
    return medianas


def comprobar(corridas: dict, medianas: dict, atajos: dict,
              lineas: list) -> bool:
    """Las comprobaciones a) y b) del encabezado, y c) como observación.
    Devuelve si a) y b) pasaron."""
    bien = True

    def informar(texto: str, paso: bool, observacion: bool = False) -> None:
        nonlocal bien
        if not observacion:
            bien = bien and paso
        marca = ("·" if paso else "?") if observacion else ("✓" if paso else "✗")
        lineas.append(f"  {marca} {texto}")

    lineas.append("")
    lineas.append("COMPROBACIONES")
    vocabulario = next(iter(corridas.values()))["vocabulario"]
    nivel = math.log2(vocabulario)

    peor, control = 0.0, math.inf
    for (perilla, semilla), c in corridas.items():
        for etiqueta, r in c["redes"].items():
            promedio = sum(r["entrenada"]) / len(r["entrenada"])
            peor = max(peor, abs(promedio - r["motor"]))
            sin_primera = sum(r["entrenada"][1:]) / (len(r["entrenada"]) - 1)
            control = min(control, abs(sin_primera - r["motor"]))
    informar(f"a) promedio por posición contra el del motor: diferencia máxima "
             f"{peor:.1e} en {len(corridas) * 3} redes (criterio {TOLERANCIA_PROMEDIO:g})",
             peor <= TOLERANCIA_PROMEDIO)
    informar(f"   control: el promedio sin la primera posición queda a "
             f"{control:.1e} como mínimo", control > TOLERANCIA_PROMEDIO)

    desvio, individual, control = 0.0, 0.0, math.inf
    for (perilla, etiqueta, momento), m in medianas.items():
        if momento == "sin_entrenar":
            desvio = max(desvio, max(abs(x - nivel) for x in m))
        else:
            control = min(control, max(abs(x - nivel) for x in m[:1]))
    for c in corridas.values():
        for r in c["redes"].values():
            individual = max(individual,
                             max(abs(x - nivel) for x in r["sin_entrenar"]))
    informar(f"b) sin entrenar, mediana por posición contra log2({vocabulario}) = "
             f"{nivel:.3f}: desvío máximo {desvio:.3f} (criterio "
             f"{TOLERANCIA_NIVEL}); el peor individual, {individual:.3f}",
             desvio <= TOLERANCIA_NIVEL)
    informar(f"   control: entrenada, k = 1 queda a {control:.3f} de ese nivel",
             control > TOLERANCIA_NIVEL)

    for perilla in PERILLAS:
        referencia = atajos[perilla][2]["bits"]
        for etiqueta in list(corridas[(perilla, SEMILLAS[0])]["redes"]):
            k1 = medianas[(perilla, etiqueta, "entrenada")][0]
            sin = medianas[(perilla, etiqueta, "sin_entrenar")][0]
            informar(f"c) T={perilla}, {etiqueta}: k = 1 entrenada {k1:.3f} contra "
                     f"el atajo de 2 caracteres {referencia:.3f} (diferencia "
                     f"{abs(k1 - referencia):.3f}, criterio {TOLERANCIA_NIVEL}); "
                     f"control, sin entrenar {sin:.3f}",
                     abs(k1 - referencia) <= TOLERANCIA_NIVEL
                     and abs(sin - referencia) > TOLERANCIA_NIVEL,
                     observacion=True)
    return bien


def main() -> int:
    analizador = argparse.ArgumentParser(description=__doc__)
    analizador.add_argument("--cpu", action="store_true", help="fuerza la CPU")
    opciones = analizador.parse_args()
    dispositivo = config.DISPOSITIVO_CPU
    if not opciones.cpu and torch.cuda.is_available():
        dispositivo = config.DISPOSITIVO_GPU
    print(f"contexto_texto — {dispositivo}, {EPOCAS} épocas", flush=True)

    inicio = time.perf_counter()
    corridas = {}
    for perilla in PERILLAS:
        for semilla in SEMILLAS:
            corridas[(perilla, semilla)] = corrida(perilla, semilla, dispositivo)
            print(f"  T={perilla} semilla {semilla}: "
                  f"{time.perf_counter() - inicio:.0f} s", flush=True)

    atajos = {}
    for perilla in PERILLAS:
        d = datos.cargar_texto(0, perilla)
        atajos[perilla] = ngramas.atajos(d, len(d.vocabulario),
                                             atajo_texto.ORDENES_TODOS)
    lineas = []
    medianas = imprimir(corridas, atajos, lineas)
    bien = comprobar(corridas, medianas, atajos, lineas)
    lineas.append(f"\ntiempo total: {(time.perf_counter() - inicio) / 60:.1f} min")
    print("\n".join(lineas))
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
