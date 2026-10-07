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

# ── Interfaz: identidad de la ventana y reparto de la pantalla ───────────────
# La rejilla de dos por dos y sus proporciones son las de TalleCNN, verificadas
# allí a lo largo de las etapas de dibujo (spec §2). El alto disponible para los
# paneles sale de restar al de la ventana la barra global, la fila de módulos y
# dos píxeles de separación.
TITULO_VENTANA = "TalleRNN"

ANCHO_DEF, ALTO_DEF = 1280, 800
ANCHO_MIN, ALTO_MIN = 1100, 720

BARRA_H = 60            # alto de la barra global
ALTO_MODULOS = 26       # alto de la fila de módulos y de los tres botones

PROP_HORIZONTAL = 0.60  # ancho de la columna izquierda sobre el total
PROP_VERTICAL   = 0.65  # alto de la fila superior sobre el disponible

TAG_BARRA  = "barra_global"
TAG_PANEL1 = "panel1"
TAG_PANEL2 = "panel2"
TAG_PANEL3 = "panel3"
TAG_PANEL4 = "panel4"

# Títulos de los cuatro paneles (spec §6). El 3 es de inspección y no de
# controles, que es donde se aparta de TalleCNN.
TITULO_PANEL1 = "Panel 1 · Gradiente en el tiempo"
TITULO_PANEL2 = "Panel 2 · Curvas de entrenamiento"
TITULO_PANEL3 = "Panel 3 · Inspección"
TITULO_PANEL4 = "Panel 4 · Resumen"

# ── Interfaz: paleta ────────────────────────────────────────────────────────
# La de TalleCNN, para que las dos herramientas de la suite se vean como una.
# Colores siempre como tuplas (R, G, B, A) de 0 a 255.
COLOR_FONDO    = (240, 244, 248, 255)
COLOR_BORDE    = (200, 208, 216, 255)
COLOR_TEXTO    = (51, 51, 51, 255)
COLOR_ATENUADO = (120, 130, 140, 255)
COLOR_BOTON    = (55, 138, 221, 200)
COLOR_MODULO_ACTIVO = (45, 74, 105, 255)
COLOR_DESHABILITADO_FONDO = (228, 232, 236, 255)
COLOR_DIVERGENTE = (226, 75, 74, 255)

COLOR_NOTIF_FONDO  = (255, 248, 225, 230)
COLOR_NOTIF_BORDE  = (200, 180, 120, 255)
COLOR_NOTIF_TEXTO  = (85, 85, 85, 255)
DURACION_NOTIF_S   = 4.0   # segundos que un aviso queda visible

# Tipos de control que el tema atenúa cuando están deshabilitados. Son nombres
# y no los valores de Dear PyGui porque este archivo no importa `dearpygui`: si
# lo importara, importar `estados` arrastraría la biblioteca detrás y se perdería
# la frontera que permite ejercer la máquina de estados sin abrir ventana. Un
# tipo que falte en esta lista nace con aspecto normal aunque esté
# deshabilitado, sin error y sin aviso; el comodín `mvAll` no sirve, porque no
# distingue el estado (I27 y D98 de TalleCNN).
TIPOS_DESHABILITABLES = ("mvButton", "mvCombo", "mvSliderInt", "mvCheckbox")

# ── Interfaz: valores de arranque y etiquetas ───────────────────────────────
# Un solo problema hasta que la Etapa 3 cierre; los otros tres entran uno por
# uno, cada uno con sus mediciones.
PROBLEMAS_DISPONIBLES = ("suma",)
ETIQUETAS_PROBLEMA = {"suma": "Suma",
                      "parentesis": "Paréntesis",
                      "manchas": "Manchas solares",
                      "texto": "Texto"}
PROBLEMA_DEFECTO = "suma"

# Nombre de la perilla de cada problema, para el rótulo de la barra global
# (spec §6): T en la suma y el texto, L en los paréntesis, W en las manchas.
NOMBRE_PERILLA = {"suma": "T", "parentesis": "L", "manchas": "W", "texto": "T"}

# El valor de la perilla con que arranca cada problema. El pequeño del control:
# con T=10 las dos redes de Celda bajan de la línea base, que es la primera cosa
# que el alumno tiene que ver antes de subir la perilla.
PERILLA_DEFECTO = {"suma": 10, "parentesis": 20, "manchas": 12, "texto": 25}

ETIQUETAS_MODULO = {MODULO_CELDA: "Celda",
                    MODULO_INICIALIZACION: "Inicialización",
                    MODULO_RECORTE: "Recorte"}
MODULO_DEFECTO = MODULO_CELDA

SEMILLA_DEFECTO = 42
SEMILLA_MIN = 0
SEMILLA_MAX = 9999

# ── Interfaz: hilos ─────────────────────────────────────────────────────────
# Cuánto se espera a que cada hilo muera al detener o al cerrar. El del
# entrenamiento cede entre épocas, así que lo que se espera es que termine la
# época en curso; el visual cede entre peticiones y es más rápido.
TIMEOUT_JOIN_HILO_S = 20.0
TIMEOUT_JOIN_VISUAL_S = 5.0

# ── El panel de curvas ──────────────────────────────────────────────────────
# El panel lleva dos gráficas, una encima de otra: arriba la pérdida de prueba
# de las dos redes y abajo la mediana por época de la norma del gradiente
# respecto a todos los parámetros (spec §6). La de arriba se lleva la mayor
# parte del alto porque es la que trae la lección; la de abajo solo tiene que
# dejar ver si el gradiente crece y dónde queda el umbral de recorte.
PROP_GRAFICA_PERDIDA = 0.62   # alto de la gráfica de arriba sobre el total
SEPARACION_GRAFICAS_PANEL2 = 22   # píxeles entre las dos, para el eje de arriba

# Márgenes de cada gráfica dentro de la lista de dibujo. El izquierdo es ancho
# porque ahí van las etiquetas del eje vertical, de hasta siete caracteres
# ("1.23e-3" en la escala logarítmica).
MARGEN_IZQ_PANEL2 = 62
MARGEN_DER_PANEL2 = 12
MARGEN_SUP_PANEL2 = 10
MARGEN_INF_PANEL2 = 20

# Lo que se descuenta del panel para que la lista de dibujo no se salga por el
# borde; con no_scrollbar lo que sobra se recorta sin aviso, y abajo viven el
# eje horizontal y sus etiquetas.
MARGEN_INTERIOR_PANEL2 = 12

# Divisiones de la rejilla y marcas que se buscan en el eje de épocas.
DIVISIONES_REJILLA_PANEL2 = 4
MARCAS_OBJETIVO_EJE_X = 8

# El eje vertical sigue a las curvas con este margen, en fracción de su
# recorrido, y con este mínimo cuando todas las curvas valen lo mismo, para que
# la banda no tenga alto cero.
MARGEN_RANGO_Y_PANEL2 = 0.08
MARGEN_MINIMO_Y_PANEL2 = 0.01

# Piso de la escala logarítmica de la norma del gradiente. Una norma puede ser
# cero —una red cuyo gradiente se desvaneció del todo— y log10(0) no existe.
PISO_ESCALA_LOG = 1e-12

# Texto: tamaño de las etiquetas y de los rótulos, y cuánto mide un carácter a
# ese tamaño. El ancho y el alto están medidos a este tamaño y solo a éste; a
# cualquier otro, centrar y alinear las etiquetas deja de tener fundamento.
TAM_TEXTO_ROTULO = 13
ANCHO_CHAR_ROTULO = 6.0
ALTO_LINEA_ROTULO = 14
SEPARACION_ETIQUETA_EJE = 5
DECIMALES_ETIQUETA_Y = 3
DECIMALES_MAX_ETIQUETA_Y = 5

# Las dos redes del par conservan su color en todos los paneles y en los tres
# módulos: la red A el azul y la red B el naranja. El mapa de gradiente y la
# matriz de memoria usarán los mismos, para que el alumno no tenga que volver a
# aprender qué curva es cuál al mirar otro panel.
COLOR_RED_A = (55, 138, 221, 255)
COLOR_RED_B = (232, 131, 42, 255)
COLORES_RED = (COLOR_RED_A, COLOR_RED_B)

GROSOR_CURVA = 2.0
RADIO_PUNTO_CURVA = 2.5

# Las líneas de referencia: las dos rectas de la suma, el umbral de recorte y la
# época en que una red divergió. Todas punteadas, con este largo de guion y este
# hueco, para que no se confundan con las curvas de las redes.
COLOR_REFERENCIA = (130, 140, 150, 255)
COLOR_REJILLA_PANEL2 = (225, 230, 235, 255)
COLOR_FONDO_GRAFICA = (250, 252, 254, 255)
LARGO_GUION = 6.0
HUECO_GUION = 4.0

# Rótulos de las rectas de referencia de la suma. El primero es la línea base
# de la especificación, el error de predecir siempre la media; el segundo es el
# de una red que suma los números sin mirar las marcas (datos.py).
TEXTO_LINEA_BASE_SUMA = "predecir la media"
TEXTO_LINEA_SIN_MARCAS = "sumar todo sin mirar las marcas"
TEXTO_UMBRAL_RECORTE = "umbral de recorte"
TEXTO_DIVERGIO = "divergió"
TITULO_GRAFICA_PERDIDA = "pérdida de prueba"
TITULO_GRAFICA_GRADIENTE = "norma del gradiente (mediana por época)"
TEXTO_PANEL2_SIN_DATOS = "sin épocas todavía"
