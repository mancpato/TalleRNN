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

# ── Tamaños de las redes ─────────────────────────────────────────────────────
# La RNN simple lleva 64 unidades en todos los módulos y problemas. La LSTM se
# ajusta para que el total de parámetros de las dos casi coincida, y así la
# ventaja de la LSTM no se pueda atribuir a su tamaño (spec §3.1): con 32
# unidades en los tres problemas de entrada pequeña, y con 36 en el texto,
# donde la incrustación y la capa de salida pesan mucho más.
UNIDADES_RNN = 64
UNIDADES_LSTM = {
    "suma":       32,
    "parentesis": 32,
    "manchas":    32,
    "texto":      36,
}

# Dimensión de la entrada de la capa recurrente. En la suma y los paréntesis
# son dos canales; en las manchas, el valor del mes. En el texto la entrada de
# la capa recurrente es la incrustación, así que su dimensión es la de ésta.
DIM_ENTRADA = {
    "suma":       2,
    "parentesis": 2,
    "manchas":    1,
}

# Dimensión de la salida. Los paréntesis llevan una sola salida, un logit con
# entropía cruzada binaria, y no dos clases: con dos clases habría parámetros
# de más que no dicen nada, porque la segunda es el negativo de la primera. En
# el texto la salida tiene un valor por símbolo del vocabulario, así que se
# fija al construir.
DIM_SALIDA = {
    "suma":       1,
    "parentesis": 1,
    "manchas":    1,
}

# La incrustación del texto es igual en las dos redes (spec §4.4).
DIM_INCRUSTACION = 16

# Desviación estándar de los pesos de entrada de la IRNN. Es el valor del
# artículo que la define, Le, Jaitly y Hinton (2015, arXiv:1504.00941): la
# matriz recurrente es la identidad, los sesgos son cero y los pesos no
# recurrentes salen de una gaussiana de media cero y esta desviación.
DESVIACION_ENTRADA_IRNN = 0.001

# Problemas cuya pérdida se calcula en todos los pasos y no solo al final de la
# secuencia (spec §7). Solo el texto.
PROBLEMAS_TODOS_LOS_PASOS = ("texto",)

# ── Dispositivo ──────────────────────────────────────────────────────────────
# CPU por omisión y a propósito. Con redes de unos miles de parámetros la GPU
# no tiene gran cosa que paralelizar, y en CPU las corridas son reproducibles
# entre máquinas: un alumno puede repetir en casa lo que vio en clase. La GPU
# es una opción explícita para los barridos de la Etapa 2, con el aviso de que
# reaparece la no determinación de cuDNN que se vio en TalleCNN (spec §7).
DISPOSITIVO_CPU = "cpu"
DISPOSITIVO_GPU = "cuda"
DISPOSITIVO_POR_OMISION = DISPOSITIVO_CPU

# ── Entrenamiento ────────────────────────────────────────────────────────────
# Los tres módulos. Cada uno fija qué es lo único que cambia entre las dos
# redes del par (spec §3).
MODULO_CELDA = "celda"
MODULO_INICIALIZACION = "inicializacion"
MODULO_RECORTE = "recorte"
MODULOS = (MODULO_CELDA, MODULO_INICIALIZACION, MODULO_RECORTE)

# El orden de los lotes es una permutación nueva en cada época, compartida por
# las dos redes (spec §7). El tamaño del lote está dentro del rango que la
# especificación propone, de 64 a 128.
TAMANIO_LOTE = 128

# Adam en los módulos Celda e Inicialización. En Recorte se usa descenso de
# gradiente estocástico porque es el régimen en que se introdujo el recorte:
# Adam normaliza el tamaño del paso y enmascara buena parte de la explosión
# (spec §3.3).
TASA_ADAM = 1e-3

# ⚠️ PROVISIONALES, se calibran en la Etapa 2. La tasa del descenso de
# gradiente estocástico y el umbral de recorte salen de §2.3, con el protocolo
# de la especificación: la tasa se elige una vez y lo que el alumno mueve es la
# perilla, para que la explosión aparezca por longitud y no por un
# hiperparámetro ajustado para producirla.
TASA_SGD_RECORTE = 0.01          # PROVISIONAL
UMBRAL_RECORTE = 1.0             # PROVISIONAL

# ⚠️ PROVISIONALES, salen de §2.2. Épocas por problema; el número es fijo y las
# dos redes corren todas las que les tocan salvo que una diverja.
EPOCAS = {                       # PROVISIONALES
    "suma":       40,
    "parentesis": 40,
    "manchas":    200,
    "texto":      30,
}

# Divergencia (spec §7). Una red es divergente si su pérdida no es finita, si
# supera FACTOR_DIVERGENCIA_BASE veces la línea base del problema, o si se
# multiplica por FACTOR_DIVERGENCIA_RATIO de una época a la siguiente.
#
# Hacen falta los dos detectores de explosión, y es lo que enseñó TalleCNN: el
# de razón no puede ver una explosión que ocurre dentro de la primera época,
# porque no hay época anterior con que comparar, y el absoluto sí dispara ahí.
#
# PERDIDA_MINIMA_RATIO existe para que la razón no dispare con pérdidas
# diminutas: una pérdida que pasa de 1e-8 a 1e-7 se multiplicó por diez y no es
# ninguna explosión. No está en la especificación; se añadió aquí.
FACTOR_DIVERGENCIA_BASE = 10.0   # PROVISIONAL
FACTOR_DIVERGENCIA_RATIO = 10.0  # PROVISIONAL
PERDIDA_MINIMA_RATIO = 1e-3      # PROVISIONAL

# Estados en que termina una red. No hay parada por convergencia ni estado de
# no convergido: las dos corren las épocas fijadas, y una red atascada en la
# línea base termina normal y conserva sus números (spec §7).
ESTADO_ACTIVA = "activa"
ESTADO_DIVERGENTE = "divergente"
ESTADO_TERMINADA = "terminada"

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
