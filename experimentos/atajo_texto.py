"""atajo_texto.py — arnés de medición para TalleRNN

Los atajos del texto: modelos de 1, 2, 3, 4 y 5 caracteres, es decir, la
frecuencia de cada carácter, la del par, la del trío, la de cuatro y la de
cinco. En la suma, los paréntesis y las manchas el umbral de "aprendió" quedó
siempre por encima de lo que logra un atajo (D60, D143, D158); en el texto los
atajos naturales son estos. El de un carácter es la línea base de §5 de la
especificación.

El cálculo vive en `ngramas.py`, que es el mismo código con que el programa
fija el umbral de "aprendió" del texto (el atajo de 3 caracteres); este arnés lo
mide para cada T y lo comprueba por otra ruta.

Comprobación, por dos rutas independientes. La primera es `ngramas.py`,
con tablas dispersas de numpy. La segunda
recorre el corpus con diccionarios de Python, sin numpy ni el índice de
contexto, y evalúa la prueba ventana a ventana con `math.fsum`. Coinciden a
1e-12 bits, y el control negativo es la segunda ruta con el alfa multiplicado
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
import ngramas

RUTA_RESULTADOS = _AQUI / "resultados"
RUTA_TABLAS = RUTA_RESULTADOS / "atajo_texto.txt"

# ORDENES son los tres atajos con que `epocas_texto.py` compara las redes;
# ORDENES_TODOS añade los de 4 y 5, que `contexto_texto.py` usa para ver cuánto
# contexto aprovecha la red. Se separan para que las tablas de las épocas no
# cambien de columnas.
ORDENES = (1, 2, 3)
ORDENES_TODOS = (1, 2, 3, 4, 5)
TOLERANCIA_RUTAS = 1e-12
TOLERANCIA_BASE = 1e-6


# ── Segunda ruta: diccionarios de Python ─────────────────────────────────────

def contar_aparte(d, orden_maximo: int) -> tuple:
    """Las cuentas de los modelos de 1 a `orden_maximo` caracteres por otra ruta:
    diccionarios de Python que recorren el tramo de entrenamiento carácter a
    carácter. Dependen solo del entrenamiento, que es el mismo para todo T."""
    entrenamiento = d.corpus_entrenamiento.cpu().tolist()
    cuentas = {m: Counter() for m in range(1, orden_maximo + 1)}
    contextos = {m: Counter() for m in range(1, orden_maximo + 1)}
    for i in range(len(entrenamiento)):
        for m in range(1, orden_maximo + 1):
            if i - (m - 1) < 0:
                continue
            previo = tuple(entrenamiento[i - m + 1: i])
            cuentas[m][(previo, entrenamiento[i])] += 1
            contextos[m][previo] += 1
    return cuentas, contextos


def bits_aparte(d, conteos: tuple, tamanio: int, orden: int,
                alfa: float) -> float:
    """El modelo de un orden con un alfa dado, evaluado por otra ruta: ventana a
    ventana de la prueba, con las cuentas de `contar_aparte` y las sumas con
    `math.fsum`. En los pasos donde no cabe el contexto usa el modelo de menor
    orden con ese mismo alfa, así que la comparación con `ngramas.bits_de_ventanas` es
    a igual alfa en todos los órdenes."""
    cuentas, contextos = conteos

    def prob(m, previo, siguiente):
        return ((cuentas[m][(previo, siguiente)] + alfa)
                / (contextos[m][previo] + alfa * tamanio))

    entrada = d.entrada_prueba.cpu().tolist()
    objetivo = d.objetivo_prueba.cpu().tolist()
    terminos = []
    for fila_e, fila_o in zip(entrada, objetivo):
        ventana = [fila_e[0]] + fila_o
        for paso in range(len(fila_o)):
            m = min(orden, paso + 2)
            previo = tuple(ventana[paso + 1 - (m - 1): paso + 1])
            terminos.append(-math.log2(prob(m, previo, ventana[paso + 1])))
    return math.fsum(terminos) / len(terminos)


def linea_base_aparte(d, tamanio: int) -> float:
    """La línea base de `datos.py` rehecha con `Counter`: frecuencias del tramo
    de entrenamiento con suavizado de uno, evaluadas en TODO el tramo de
    prueba."""
    cuentas = Counter(d.corpus_entrenamiento.cpu().tolist())
    total = len(d.corpus_entrenamiento) + tamanio
    prueba = d.corpus_prueba.cpu().tolist()
    return sum(-math.log2((cuentas[c] + 1.0) / total) for c in prueba) / len(prueba)


def comprobar(d, tamanio: int, medidos: dict, conteos: tuple,
              lineas: list) -> None:
    lineas.append("")
    lineas.append("COMPROBACIÓN POR OTRA RUTA (T = %d) — numpy disperso contra "
                  "diccionarios de Python, a igual alfa" % d.pasos)
    entrenamiento = d.corpus_entrenamiento.cpu().numpy().astype(np.int64)
    ventanas = ngramas.ventanas_de_prueba(d)
    modelos = {m: ngramas.Modelo(entrenamiento, m, tamanio) for m in medidos}
    for orden in medidos:
        alfa = medidos[orden]["alfa"]
        # La ruta de numpy con el mismo alfa en todos los órdenes: se rehace
        # forzando el alfa, porque `atajos` elige uno por orden.
        uno = ngramas.bits_deventanas_de_prueba(modelos, {m: alfa for m in modelos}, ventanas,
                               orden, tamanio)
        otro = bits_aparte(d, conteos, tamanio, orden, alfa)
        control = bits_aparte(d, conteos, tamanio, orden, alfa * 10.0)
        if abs(uno - otro) > TOLERANCIA_RUTAS:
            raise RuntimeError(f"el orden {orden} no coincide: {uno:.15f} "
                               f"contra {otro:.15f}")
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


def calcular(ordenes=ORDENES) -> dict:
    """Los atajos de cada T de `config.PERILLAS["texto"]`: {T: {orden: {...}}}."""
    salida = {}
    for pasos in config.PERILLAS["texto"]:
        d = datos.cargar_texto(0, pasos)
        salida[pasos] = ngramas.atajos(d, len(d.vocabulario), ordenes)
    return salida


def tabla(medidos: dict, lineas: list) -> None:
    ordenes = list(next(iter(medidos.values())))
    lineas.append("")
    lineas.append("ATAJOS DE N-GRAMAS — bits por carácter en la prueba, en las "
                  "mismas posiciones que ve la red")
    lineas.append("  alfa = el suavizado elegido en el último "
                  f"{ngramas.FRACCION_VALIDACION:.0%} del entrenamiento")
    encabezado = "   ".join(f"{o} car. (alfa)".ljust(18) for o in ordenes)
    lineas.append(f"  T      {encabezado}")
    for pasos, por_orden in medidos.items():
        celdas = "   ".join(f"{por_orden[o]['bits']:>8.4f} ({por_orden[o]['alfa']:g})"
                            .ljust(18) for o in ordenes)
        lineas.append(f"  {pasos:<5d}  {celdas}")


def main() -> int:
    lineas = ["atajo_texto"]
    medidos = calcular(ORDENES_TODOS)
    tabla(medidos, lineas)
    d0 = datos.cargar_texto(0, config.PERILLAS["texto"][0])
    conteos = contar_aparte(d0, max(ORDENES_TODOS))
    for pasos in config.PERILLAS["texto"]:
        d = datos.cargar_texto(0, pasos)
        comprobar(d, len(d.vocabulario), medidos[pasos], conteos, lineas)
    texto = "\n".join(lineas) + "\n"
    print(texto)
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_TABLAS.write_text(texto)
    return 0


if __name__ == "__main__":
    sys.exit(main())
