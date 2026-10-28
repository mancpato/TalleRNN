"""atajo_texto.py — arnés de medición para TalleRNN

Los atajos del texto: modelos de 1, 2 y 3 caracteres, es decir, la frecuencia de
cada carácter, la del par y la del trío, contra los que se dirá cuándo una red
"aprendió" el texto. En la suma, los paréntesis y las manchas el umbral quedó
siempre por encima de lo que logra un atajo (D60, D143, D158); en el texto los
atajos naturales son estos. El de un carácter es la línea base de §5 de la
especificación.

Qué mide. Cada modelo estima p(siguiente | los n - 1 caracteres anteriores) con
las cuentas del tramo de entrenamiento y un suavizado de sumar alfa a cada
cuenta; se evalúa en las mismas posiciones y con el mismo contexto que ve la red,
es decir, en los T caracteres que cada ventana de prueba predice, usando solo
los de su propia ventana (`datos.DatosTexto.entrada_prueba`). Así el atajo y la
red se comparan en bits por carácter sobre lo mismo. En los primeros pasos de la
ventana no hay n - 1 caracteres de contexto, y ahí se usa el modelo de menor
orden que sí cabe, con su propio alfa: la red tampoco tiene más.

El alfa de cada orden se elige sin mirar la prueba: se ajusta con el primer 90 %
del tramo de entrenamiento y se evalúa en el 10 % final, para cada alfa de
`ALFAS`, y se queda el que da menos bits; con ese alfa se reajusta con el
tramo de entrenamiento entero. Con alfa uno, que es el que usa la línea base de
`datos.py`, el trío se come casi todo su peso en cuentas que no ha visto.

Comprobación, por dos rutas independientes. La primera cuenta con matrices
densas de numpy. La segunda recorre el corpus con diccionarios de Python, sin
numpy ni el índice de contexto, y evalúa la prueba ventana a ventana. Coinciden
a 1e-9 bits, y el control negativo es la segunda ruta con el alfa multiplicado
por diez, que tiene que quedar fuera de esa tolerancia. Además, el modelo de un
carácter con alfa uno sobre todo el tramo de prueba tiene que dar la línea base
de `datos.py`, que es otra ruta hacia el mismo número.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/atajo_texto.py

Escribe `resultados/atajo_texto.txt` y lo imprime.
"""

import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(_AQUI.parent))

import config
import datos

RUTA_RESULTADOS = _AQUI / "resultados"
RUTA_TABLAS = RUTA_RESULTADOS / "atajo_texto.txt"

ORDENES = (1, 2, 3)
ALFAS = tuple(10.0 ** k for k in range(-4, 2)) + (0.05, 0.5)
FRACCION_VALIDACION = 0.10
TOLERANCIA_RUTAS = 1e-9
TOLERANCIA_BASE = 1e-6


# ── Primera ruta: matrices densas ────────────────────────────────────────────

def _cuentas(flujo: np.ndarray, orden: int, tamanio: int) -> np.ndarray:
    """Las cuentas de un modelo de `orden` caracteres: una fila por contexto de
    orden - 1 caracteres (un solo contexto vacío en el orden 1) y una columna por
    carácter siguiente."""
    contexto = np.zeros(len(flujo) - orden + 1, dtype=np.int64)
    for k in range(orden - 1):
        contexto = contexto * tamanio + flujo[k: len(flujo) - orden + 1 + k]
    siguiente = flujo[orden - 1:]
    plano = contexto * tamanio + siguiente
    cuentas = np.bincount(plano, minlength=tamanio ** (orden - 1) * tamanio)
    return cuentas.reshape(tamanio ** (orden - 1), tamanio).astype(np.float64)


def _log2_prob(cuentas: np.ndarray, alfa: float) -> np.ndarray:
    """log2 de p(siguiente | contexto) para todas las celdas de la tabla."""
    tamanio = cuentas.shape[1]
    total = cuentas.sum(axis=1, keepdims=True)
    return np.log2((cuentas + alfa) / (total + alfa * tamanio))


def _bits_en_flujo(tabla: np.ndarray, flujo: np.ndarray, orden: int,
                   tamanio: int, desde: int) -> float:
    """Bits por carácter de un modelo sobre las posiciones `desde` en adelante de
    un flujo continuo, con el contexto que da el propio flujo."""
    posiciones = np.arange(max(desde, orden - 1), len(flujo))
    contexto = np.zeros(len(posiciones), dtype=np.int64)
    for k in range(orden - 1, 0, -1):
        contexto = contexto * tamanio + flujo[posiciones - k]
    return float(-tabla[contexto, flujo[posiciones]].mean())


def elegir_alfa(entrenamiento: np.ndarray, orden: int, tamanio: int) -> float:
    """El alfa de un orden, por validación en la parte final del tramo de
    entrenamiento y nunca en la prueba."""
    corte = int(len(entrenamiento) * (1.0 - FRACCION_VALIDACION))
    cuentas = _cuentas(entrenamiento[:corte], orden, tamanio)
    mejor, elegido = None, None
    for alfa in ALFAS:
        bits = _bits_en_flujo(_log2_prob(cuentas, alfa), entrenamiento, orden,
                              tamanio, corte)
        if mejor is None or bits < mejor:
            mejor, elegido = bits, alfa
    return elegido


def atajos(d, tamanio: int) -> dict:
    """Los tres atajos medidos sobre la prueba de un `DatosTexto`: {orden:
    {"bits": ..., "alfa": ...}}. En los pasos de una ventana donde no cabe el
    contexto de un orden se usa el de menor orden que cabe, que es el
    modelo de ese orden con su propio alfa."""
    entrenamiento = d.corpus_entrenamiento.cpu().numpy().astype(np.int64)
    ventanas = np.concatenate(
        (d.entrada_prueba.cpu().numpy()[:, :1],
         d.objetivo_prueba.cpu().numpy()), axis=1).astype(np.int64)
    n_pasos = ventanas.shape[1] - 1

    tablas, alfas = {}, {}
    for orden in ORDENES:
        alfas[orden] = elegir_alfa(entrenamiento, orden, tamanio)
        tablas[orden] = _log2_prob(_cuentas(entrenamiento, orden, tamanio),
                                   alfas[orden])

    resultado = {}
    for orden in ORDENES:
        total = 0.0
        for paso in range(n_pasos):
            # El objetivo del paso es ventanas[:, paso + 1] y su contexto,
            # ventanas[:, : paso + 1]: cabe un modelo de a lo sumo paso + 2.
            efectivo = min(orden, paso + 2)
            contexto = np.zeros(len(ventanas), dtype=np.int64)
            for k in range(efectivo - 1, 0, -1):
                contexto = contexto * tamanio + ventanas[:, paso + 1 - k]
            total += -tablas[efectivo][contexto, ventanas[:, paso + 1]].sum()
        resultado[orden] = {"bits": total / ventanas[:, 1:].size,
                            "alfa": alfas[orden]}
    return resultado


# ── Segunda ruta: diccionarios de Python ─────────────────────────────────────

def bits_aparte(d, tamanio: int, orden: int, alfa: float) -> float:
    """El modelo de un orden con un alfa dado, calculado por otra ruta:
    diccionarios de Python que cuentan el tramo de entrenamiento carácter a
    carácter y una evaluación ventana a ventana de la prueba. Para el orden 3 el
    segundo paso de cada ventana usa el modelo de orden 2 con ese mismo alfa, y
    el primero el de orden 1; la comparación con `atajos` es por tanto a igual
    alfa en los tres órdenes."""
    entrenamiento = d.corpus_entrenamiento.cpu().tolist()
    cuentas = {m: Counter() for m in range(1, orden + 1)}
    contextos = {m: Counter() for m in range(1, orden + 1)}
    for i in range(len(entrenamiento)):
        for m in range(1, orden + 1):
            if i - (m - 1) < 0:
                continue
            previo = tuple(entrenamiento[i - m + 1: i])
            cuentas[m][(previo, entrenamiento[i])] += 1
            contextos[m][previo] += 1

    def prob(m, previo, siguiente):
        return ((cuentas[m][(previo, siguiente)] + alfa)
                / (contextos[m][previo] + alfa * tamanio))

    entrada = d.entrada_prueba.cpu().tolist()
    objetivo = d.objetivo_prueba.cpu().tolist()
    suma, cuantos = 0.0, 0
    for fila_e, fila_o in zip(entrada, objetivo):
        ventana = [fila_e[0]] + fila_o
        for paso in range(len(fila_o)):
            m = min(orden, paso + 2)
            previo = tuple(ventana[paso + 1 - (m - 1): paso + 1])
            suma += -math.log2(prob(m, previo, ventana[paso + 1]))
            cuantos += 1
    return suma / cuantos


def linea_base_aparte(d, tamanio: int) -> float:
    """La línea base de `datos.py` rehecha con `Counter`: frecuencias del tramo
    de entrenamiento con suavizado de uno, evaluadas en TODO el tramo de
    prueba."""
    cuentas = Counter(d.corpus_entrenamiento.cpu().tolist())
    total = len(d.corpus_entrenamiento) + tamanio
    prueba = d.corpus_prueba.cpu().tolist()
    return sum(-math.log2((cuentas[c] + 1.0) / total) for c in prueba) / len(prueba)


def comprobar(d, tamanio: int, medidos: dict, lineas: list) -> None:
    lineas.append("")
    lineas.append("COMPROBACIÓN POR OTRA RUTA (T = %d) — numpy denso contra "
                  "diccionarios de Python, a igual alfa" % d.pasos)
    for orden in ORDENES:
        alfa = medidos[orden]["alfa"]
        # La ruta de numpy con el mismo alfa en los tres órdenes: se rehace
        # forzando el alfa, porque `atajos` elige uno por orden.
        entrenamiento = d.corpus_entrenamiento.cpu().numpy().astype(np.int64)
        ventanas = np.concatenate(
            (d.entrada_prueba.cpu().numpy()[:, :1],
             d.objetivo_prueba.cpu().numpy()), axis=1).astype(np.int64)
        tablas = {m: _log2_prob(_cuentas(entrenamiento, m, tamanio), alfa)
                  for m in range(1, orden + 1)}
        total = 0.0
        for paso in range(ventanas.shape[1] - 1):
            efectivo = min(orden, paso + 2)
            contexto = np.zeros(len(ventanas), dtype=np.int64)
            for k in range(efectivo - 1, 0, -1):
                contexto = contexto * tamanio + ventanas[:, paso + 1 - k]
            total += -tablas[efectivo][contexto, ventanas[:, paso + 1]].sum()
        uno = total / ventanas[:, 1:].size
        otro = bits_aparte(d, tamanio, orden, alfa)
        control = bits_aparte(d, tamanio, orden, alfa * 10.0)
        if abs(uno - otro) > TOLERANCIA_RUTAS:
            raise RuntimeError(f"el orden {orden} no coincide: {uno:.9f} "
                               f"contra {otro:.9f}")
        if abs(control - otro) <= TOLERANCIA_RUTAS:
            raise RuntimeError(f"el control negativo del orden {orden} cae "
                               f"dentro de la tolerancia")
        lineas.append(f"  {orden} caracteres, alfa {alfa:g}: {uno:.6f} contra "
                      f"{otro:.6f} (diferencia {abs(uno - otro):.1e}); control "
                      f"con alfa x10: {control:.4f}")
    aparte = linea_base_aparte(d, tamanio)
    if abs(aparte - d.linea_base) > TOLERANCIA_BASE:
        raise RuntimeError(f"la línea base de datos.py ({d.linea_base:.6f}) no "
                           f"coincide con la rehecha ({aparte:.6f})")
    lineas.append(f"  línea base de datos.py {d.linea_base:.6f} contra "
                  f"{aparte:.6f} rehecha con Counter (alfa 1, toda la prueba)")


def calcular() -> dict:
    """Los atajos de cada T de `config.PERILLAS["texto"]`: {T: {orden: {...}}}."""
    salida = {}
    for pasos in config.PERILLAS["texto"]:
        d = datos.cargar_texto(0, pasos)
        salida[pasos] = atajos(d, len(d.vocabulario))
    return salida


def tabla(medidos: dict, lineas: list) -> None:
    lineas.append("")
    lineas.append("ATAJOS DE N-GRAMAS — bits por carácter en la prueba, en las "
                  "mismas posiciones que ve la red")
    lineas.append("  alfa = el suavizado elegido en el último "
                  f"{FRACCION_VALIDACION:.0%} del entrenamiento")
    lineas.append("  T      1 carácter (alfa)    2 caracteres (alfa)   "
                  "3 caracteres (alfa)")
    for pasos, por_orden in medidos.items():
        celdas = "   ".join(f"{por_orden[o]['bits']:>8.4f} ({por_orden[o]['alfa']:g})"
                            .ljust(18) for o in ORDENES)
        lineas.append(f"  {pasos:<5d}  {celdas}")


def main() -> int:
    lineas = ["atajo_texto"]
    medidos = calcular()
    tabla(medidos, lineas)
    for pasos in config.PERILLAS["texto"]:
        d = datos.cargar_texto(0, pasos)
        comprobar(d, len(d.vocabulario), medidos[pasos], lineas)
    texto = "\n".join(lineas) + "\n"
    print(texto)
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_TABLAS.write_text(texto)
    return 0


if __name__ == "__main__":
    sys.exit(main())
