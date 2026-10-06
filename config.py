"""
config.py — TalleRNN
Constantes del proyecto en un solo sitio: rutas de los archivos de datos,
tamaño de los conjuntos, valores de la perilla de cada problema, y los
parámetros que fijan la partición, la normalización y las líneas base
teóricas.

Aquí no hay lógica ni cálculo: son literales que los demás módulos leen tal
cual. Lo que se deriva de ellos —estadísticas de normalización, líneas base
medidas sobre los datos— se calcula en `datos.py`, donde se puede comprobar
contra la serie o el corpus que lo justifica.
"""

import math
from pathlib import Path

# ── Rutas ────────────────────────────────────────────────────────────────────
RAIZ_PROYECTO = Path(__file__).parent
RUTA_DATOS    = RAIZ_PROYECTO / "datos"
RUTA_MANCHAS  = RUTA_DATOS / "SN_m_tot_V2.0.csv"
RUTA_TEXTO    = RUTA_DATOS / "quijote.txt"

# ── Tamaño de los conjuntos ──────────────────────────────────────────────────
# El tope de entrenamiento es el mismo de TalleCNN (spec §7). En el texto no
# es un tope sino el número de ventanas que se muestrean en cada época: la red
# recorre todo el corpus a lo largo de las épocas.
N_ENTRENAMIENTO     = 10_000
N_PRUEBA_SINTETICOS = 2_000   # suma y paréntesis

# ── Perillas: longitud de la dependencia, por problema ───────────────────────
# Suma y texto: T, pasos de la secuencia. Paréntesis: L, longitud de la cadena.
# Manchas: W, meses de contexto que ve la red. Son los valores del control que
# propone la especificación (§4); la escala definitiva se fija en la Etapa 2.
#
# Los paréntesis empiezan en 20 y no en 10. Con L=10 la primera violación solo
# puede caer en p = 0, 2 o 4, y aun repartiendo p uniforme un tercio de las
# cadenas no balanceadas empezaría con ")", cosa que ninguna balanceada hace:
# una red que solo recordara el primer símbolo clasificaría tres de cada cuatro
# sin contar nada. La prueba de generalización en longitud sigue llegando a 160,
# el doble del mayor valor del control.
PERILLAS = {
    "suma":       (10, 25, 50, 100, 200),
    "parentesis": (20, 40, 80),
    "manchas":    (12, 36, 66, 132),
    "texto":      (25, 50, 100),
}

# ── Suma ─────────────────────────────────────────────────────────────────────
# Línea base teórica: error cuadrático medio de predecir siempre la media de
# la suma, que es 1. Ese error es la varianza de la suma de dos uniformes
# independientes en [0, 1]: 2 × 1/12 = 1/6. No se mide, se deduce; el arnés
# comprueba que el conjunto generado se le acerca.
LINEA_BASE_SUMA = 1.0 / 6.0

# ── Paréntesis balanceados ───────────────────────────────────────────────────
# Las dos clases van al 50 %, así que adivinar da 50 % de acierto y la entropía
# cruzada de predecir media y media es ln 2. Las dos van al panel de curvas:
# un modelo puede tener 50 % de acierto con una entropía cruzada menor que
# ln 2, es decir, equivocarse con confianza mal calibrada, y eso se discute en
# clase (spec §4.2).
LINEA_BASE_PARENTESIS_ACIERTO  = 0.5
LINEA_BASE_PARENTESIS_ENTROPIA = math.log(2.0)

# Etiquetas de las dos clases.
CLASE_NO_BALANCEADA = 0
CLASE_BALANCEADA    = 1

# ── Manchas solares ──────────────────────────────────────────────────────────
# El archivo de SILSO es texto separado por punto y coma, sin encabezado, con
# siete campos: año, mes, fecha fraccional, número de manchas, desviación
# estándar, número de observaciones y marca de definitivo. Los índices son los
# que usa `datos.py` al partir cada línea.
SEPARADOR_MANCHAS      = ";"
CAMPOS_MANCHAS         = 7
CAMPO_MANCHAS_ANIO     = 0
CAMPO_MANCHAS_MES      = 1
CAMPO_MANCHAS_VALOR    = 3
CAMPO_MANCHAS_DEFINITIVO = 6
MARCA_MANCHAS_DEFINITIVO = "1"

# La red ve W meses y predice el valor de 12 meses después. Predecir el mes
# siguiente sería casi suavizar la serie y el ciclo de once años nunca se
# pondría a prueba (spec §4.3).
HORIZONTE_MANCHAS = 12

# El tramo de prueba empieza con el ciclo 22. La partición se hace por la
# fecha del valor a predecir, no por la de la ventana: las ventanas de prueba
# sí pueden contener meses del periodo de entrenamiento, porque son pasado.
ANIO_INICIO_PRUEBA_MANCHAS = 1986
MES_INICIO_PRUEBA_MANCHAS  = 9

# ── Texto ────────────────────────────────────────────────────────────────────
# Marcas con que Project Gutenberg delimita la obra dentro de su archivo. El
# encabezado y la licencia se conservan en disco (lo exige la licencia) y se
# recortan al cargar.
MARCA_INICIO_GUTENBERG = "*** START OF"
MARCA_FIN_GUTENBERG    = "*** END OF"

FRACCION_PRUEBA_TEXTO = 0.10
