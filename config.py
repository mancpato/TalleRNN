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
# El programa usa la GPU si existe y calcula, y la CPU si no; una opción de la
# línea de comandos fuerza la CPU. Se aparta de la especificación, que pedía la
# CPU por omisión para que las corridas fueran reproducibles entre máquinas: en
# el barrido de la suma el destino de cada semilla fue el mismo en los dos
# dispositivos en los cuatro casos medidos, así que lo que se gana en velocidad
# —treinta y tres veces por época— no se paga con una lección distinta (D50). La
# ventana dice cuál se está usando.
DISPOSITIVO_POR_OMISION = DISPOSITIVO_GPU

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

# El umbral de recorte del módulo Inicialización, que es otra constante aunque
# hoy valga lo mismo. Allí las dos redes recortan con el mismo umbral (spec
# §3.2) y lo que cambia entre ellas es la inicialización; aquí el recorte es
# parte del montaje y no lo que se estudia, así que este valor no es
# provisional: con él están medidas las corridas de Inicialización.
#
# Por qué no comparten constante. La de arriba se recalibra cuando se revise el
# módulo Recorte, que es de lo que va; si fueran la misma, Inicialización
# cambiaría de comportamiento sin que nadie lo decidiera y sus mediciones
# dejarían de valer.
UMBRAL_RECORTE_INICIALIZACION = 1.0

# Épocas por problema; el número es fijo y las dos redes corren todas las que
# les tocan salvo que una diverja. Las de la suma salen del barrido de §2.1 y
# §2.2 y ya no son provisionales: con el sesgo de olvido en uno, T=100 despega
# en todas las semillas entre las épocas 26 y 40, y con T=200 la mediana de
# despegue es 56, así que con sesenta el alumno ve que la LSTM también tiene un
# límite en el extremo de la perilla (D49). Las otras tres siguen
# ⚠️ PROVISIONALES hasta que se mida cada problema.
EPOCAS = {
    "suma":       60,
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
# La fila de arriba se llevaba 0.65, luego 0.58 y ahora 0.55: los paneles de
# abajo, que son el de una muestra y el del resumen, necesitan alto para que las
# matrices de memoria no queden aplastadas y para que los planos de los
# eigenvalores se lean, y los de arriba tenían de sobra (D61).
PROP_VERTICAL   = 0.55  # alto de la fila superior sobre el disponible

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
# La de arriba se llevaba 0.62 y ahora 0.58: la de abajo gastó una fila de las
# suyas en el rótulo del umbral de recorte, que en la del título no cabía, y sin
# devolverle ese alto se quedaba en poco más de cincuenta píxeles para un eje de
# varias décadas.
PROP_GRAFICA_PERDIDA = 0.58   # alto de la gráfica de arriba sobre el total
SEPARACION_GRAFICAS_PANEL2 = 22   # píxeles entre las dos, para el eje de arriba

# Márgenes de cada gráfica dentro de la lista de dibujo. El izquierdo es ancho
# porque ahí van las etiquetas del eje vertical, de hasta siete caracteres
# ("1.23e-3" en la escala logarítmica).
MARGEN_IZQ_PANEL2 = 62
MARGEN_DER_PANEL2 = 12
MARGEN_SUP_PANEL2 = 48          # el título, las dos redes y una fila por recta
MARGEN_SUP_GRAFICA_BAJA = 32    # dos filas: el título y el rótulo del umbral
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
# La fuente por omisión de Dear PyGui es de paso fijo y mide 7 píxeles por
# carácter a este tamaño. Está medido con `get_text_size` y no estimado: antes
# aquí había un 6.0 heredado de TalleCNN, y con él todo lo que se centra o se
# alinea por la derecha se calculaba un 14 % más estrecho de lo que ocupa. Eso
# es lo que hacía que, con la ventana en su tamaño mínimo, el título del mapa
# de gradiente se metiera debajo de su leyenda y el de la gráfica del gradiente
# debajo del rótulo del umbral de recorte.
TAM_TEXTO_ROTULO = 13
ANCHO_CHAR_ROTULO = 7.0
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

# ── El panel de curvas: correcciones vistas en pantalla ─────────────────────
# El eje de la pérdida va de cero a la línea base del problema por este factor,
# y es fijo en toda la corrida. Lo que se sale por arriba se marca en el borde.
# Antes seguía a las curvas, y con la semilla 6226 y T=100, donde ninguna red
# baja, el eje se ajustaba al intervalo de 0.1628 a 0.1700: el ruido llenaba la
# gráfica y se leía como oscilación.
FACTOR_TECHO_PERDIDA = 1.12

# Cuánto hueco se le deja a un rótulo del eje vertical por encima del siguiente.
# Dos marcas separadas justo el alto de una línea dejan sus rótulos tocándose, y
# tocándose se leen como un solo número. Es el equivalente vertical del carácter
# de hueco que el eje de los pasos deja entre dos etiquetas (D62).
HUECO_ETIQUETA_EJE_Y = 4

# Tamaño de la marca triangular con que se señala, en el borde superior, una
# época cuyo valor se sale por arriba del eje.
LADO_MARCA_FUERA = 5.0

# ── El mapa de gradiente ────────────────────────────────────────────────────
# El panel 1 lleva un mapa de calor por red, uno encima del otro con el eje de
# los pasos alineado, y debajo una gráfica con g_t de la época actual de las dos
# redes (spec §5).
PROP_MAPAS_PANEL1 = 0.70    # alto de los dos mapas sobre el total del panel
SEPARACION_MAPAS = 26       # píxeles entre un mapa y el siguiente

MARGEN_IZQ_PANEL1 = 62
MARGEN_DER_PANEL1 = 12
MARGEN_SUP_PANEL1 = 34      # cabe la banda de títulos y leyendas
MARGEN_INF_PANEL1 = 20

# El rango de la escala de color, en log10 de g_t. Es común a las dos redes y
# fijo durante la corrida, para que dos filas de dos mapas distintos con el
# mismo color signifiquen lo mismo.
#
# De dónde salen estos dos números. Medidos por Claude Code en la suma con el
# módulo Celda, en las tres corridas de 40 épocas que decidieron el rango
# (T=100 con semilla 0, T=10 con semilla 0, y T=100 con semilla 6226):
#
# - el techo. El mayor log10 g_t observado en las tres corridas es 0.31, así que
#   con el techo en 0.5 no satura ningún valor por arriba y el color más claro
#   queda reservado para la señal que llega entera al último paso.
# - el piso. Con el piso en -12 la LSTM satura el 1.0 % de sus valores con T=100
#   y la RNN simple el 34.7 %, que es justo su parte apagada: con T=100 el
#   primer paso de la RNN simple vale cero exacto o 1e-20 en todas las épocas,
#   mientras que el de la LSTM vale 1e-10 antes de despegar y 1e-1 después, así
#   que el piso tiene que dejar dentro ese recorrido para que el encendido de
#   las épocas 21 a 25 se vea. Con el piso en -10 la LSTM saturaría del 6.6 al
#   10.2 % y taparía parte de ese recorrido; con el piso en -20 no saturaría
#   nada, pero su recorrido útil se quedaría en el 55 % de la escala y la
#   gradación se perdería. Con T=10 ningún valor de ninguna de las dos redes
#   llega al piso, así que los dos mapas salen encendidos en todos los pasos.
PISO_MAPA_GRADIENTE = -12.0
TECHO_MAPA_GRADIENTE = 0.5

# La rampa de color del mapa, de morado oscuro a amarillo claro. Crece en
# claridad de punta a punta, así que el orden de los valores se lee sin
# consultar la leyenda.
PALETA_GRADIENTE = (
    (40, 10, 70),
    (55, 70, 135),
    (35, 140, 140),
    (120, 195, 90),
    (250, 230, 60),
)

# El color de un g_t que vale exactamente cero, distinto de cualquiera de la
# rampa. Cero exacto quiere decir que el gradiente que llega a ese paso es cero
# en todas sus componentes y en todas las muestras del lote, porque cayó por
# debajo de lo representable en precisión sencilla; es una cosa distinta de ser
# pequeño (D79).
COLOR_CERO_EXACTO = (230, 60, 160, 255)

# El tamaño de las dos texturas del mapa, una por red. Se crean una sola vez con
# el mayor tamaño que cualquier problema puede necesitar y después se dibuja
# solo el trozo que toca: recrear una textura con el mismo nombre es lo que en
# TalleCNN lanzaba "Alias already exists" (I26).
ANCHO_TEXTURA_MAPA = 200    # el mayor T de todas las perillas
ALTO_TEXTURA_MAPA = 201     # las mayores épocas de un problema, más la cero

# Los dos estados de la LSTM entre los que elige el selector del mapa.
ESTADO_OCULTO = "h"
ESTADO_CELDA = "c"
ETIQUETAS_ESTADO = {ESTADO_OCULTO: "estado oculto h",
                    ESTADO_CELDA: "celda c"}

# El título del mapa no dice "log10": lo que el color representa lo dice la
# barra de la leyenda, con sus dos extremos en potencias de diez, y decirlo dos
# veces chocaba en pantalla.
TITULO_PANEL1_MAPA = "gradiente de la pérdida respecto a {estado}"
# El título no dice de qué época es, y el rótulo del factor de cada red sí:
# cuando una red diverge, su fila es la de su última época válida y la de la
# otra sigue avanzando, así que una época en el título mentiría sobre una de
# las dos curvas.
TITULO_GRAFICA_GT = "señal de error que llega a cada paso"
TEXTO_LEYENDA_CERO = "cero exacto"
# El factor se escribe con palabras y con el sentido a la vista: es por cuánto
# se multiplica la señal al retroceder un paso, así que menor que uno quiere
# decir que se apaga (D44).
TEXTO_FACTOR_PASO = ("época {epoca} · ×{factor:.2f} por paso hacia atrás "
                     "(t={inicio} a {fin})")
TEXTO_PANEL1_SIN_DATOS = "sin filas todavía"

# ── La inicialización de la compuerta de olvido de la LSTM ──────────────────
# El sesgo total de la compuerta de olvido, el mismo en todas las unidades. Con
# el valor por omisión de PyTorch, que ronda el cero, la compuerta arranca medio
# abierta y la celda pierde la mitad de lo que guarda en cada paso. Con el sesgo
# en uno arranca abierta en un 73 %, y en el barrido de la suma eso cambia el
# resultado: con T=100 aprenden antes de la época 40 las diez semillas, contra
# cuatro de diez con la inicialización por omisión (D48). Vale para todos los
# problemas y se revisa al medir cada uno.
SESGO_OLVIDO_LSTM = 1.0

# ── La matriz de memoria ────────────────────────────────────────────────────
# Qué canal de la entrada de la suma lleva el número. El otro lleva la marca, y
# la matriz de memoria no lo mira: la red es sensible a la marca en cualquier
# paso, porque una marca en un paso no marcado sumaría su número, y eso tapa la
# selección que la matriz busca enseñar (D27).
CANAL_NUMERO_SUMA = 0

# ── El panel de una muestra: la matriz de memoria ───────────────────────────
# Las dos matrices van lado a lado, la red A a la izquierda y la red B a la
# derecha, con el eje del paso de la entrada (s) en horizontal y el del estado
# (t) en vertical. El triángulo s > t queda vacío: ahí la entrada todavía no
# había ocurrido y la derivada es cero por construcción, no por medición.
MARGEN_IZQ_PANEL3 = 44
MARGEN_DER_PANEL3 = 12
MARGEN_SUP_PANEL3 = 34      # el título y la leyenda de la escala; el nombre
                            # de cada red va dentro de su propio dibujo (D61)
# Debajo del área caben dos filas: las marcas numeradas del eje de los pasos y,
# bajo ellas, la línea que dice qué es cada eje. Antes eran 20 px, que no daban
# ni para las marcas: la línea de los ejes se dibujaba fuera de la lista y, como
# el panel no tiene barra de desplazamiento, se recortaba sin aviso. Eso es lo
# que Miguel no encontraba en pantalla.
MARGEN_INF_PANEL3 = 42
SEPARACION_MATRICES = 34    # píxeles entre la matriz de la izquierda y la otra

# El rango de la escala de color, en log10 del valor de la matriz. Es común a
# las dos redes y fijo, para que el mismo color signifique lo mismo en las dos.
#
# De dónde salen los dos números. Medidos por Claude Code en la suma con T=50 y
# el módulo Celda, sobre tres muestras del lote de sonda y los dos estados de la
# LSTM, antes de entrenar y después de las sesenta épocas:
#
# - el techo. El mayor valor observado en todas las matrices es 10^0.80, así que
#   con el techo en 1.0 no se recorta nada por arriba.
# - el piso. Con el piso en -3 la distancia entre la mediana de las columnas
#   marcadas y la de las no marcadas es del 25 al 28 % de la escala en la LSTM
#   entrenada, así que sus columnas se distinguen del fondo; con el piso en -4
#   baja al 20-23 % y el dibujo pierde contraste. En la RNN simple entrenada esa
#   misma distancia es del 3 al 5 %, y eso no es un defecto de la escala sino la
#   lección: no selecciona. Su recorrido entero, de 10^-2.21 a 10^0.80, cabe
#   dentro, así que se ve cómo su banda se apaga con la distancia. Lo que satura
#   en el piso es la red sin entrenar, que olvida hasta 10^-11: su matriz sale
#   casi toda en el piso salvo junto a la diagonal, que es justo lo que hay que
#   ver de una red que no ha aprendido a guardar nada.
PISO_MATRIZ_MEMORIA = -3.0
TECHO_MATRIZ_MEMORIA = 1.0

# El tamaño de las dos texturas de las matrices. Como las del mapa de gradiente,
# se crean una vez con el mayor tamaño que cualquier problema puede necesitar.
LADO_TEXTURA_MATRIZ = 200   # el mayor T de todas las perillas

# El color del triángulo que la matriz no mide, s > t.
COLOR_SIN_MEDIR = (228, 230, 234, 255)

# La época no va en el título sino con el nombre de cada red, por lo mismo que
# en la gráfica de la señal de error: las dos matrices pueden ser de épocas
# distintas si una red divergió.
TITULO_PANEL3_MATRIZ = "matriz de memoria · {estado}"
TEXTO_RED_Y_EPOCA = "{etiqueta} · época {epoca}"
TEXTO_BOTON_MATRIZ = "Calcular la matriz"
TEXTO_PANEL3_SIN_MATRIZ = "pulsa «Calcular la matriz» con el par detenido"
TEXTO_PANEL3_CALCULANDO = "calculando la matriz de memoria..."
# Qué es cada eje de una vista, en una sola línea bajo el área. Los dos ejes van
# en la misma línea y no uno en cada borde: el nombre del eje vertical, escrito
# en vertical, pediría una letra por renglón —Dear PyGui no rota el texto— y de
# lado no cabe en el margen izquierdo, que mide lo que miden tres dígitos.
TEXTO_EJES_MATRIZ = "columnas: paso de la entrada (s)   ·   filas: estado (t)"

# Cuántas muestras tiene el lote de la sonda, que es también entre cuántas elige
# el selector de la matriz de memoria. Es el valor por omisión de
# `sonda.lote_de_sonda`, y vive aquí para que la interfaz no lo adivine.
N_LOTE_SONDA = 64

# Cuándo se dice que una red "aprendió" la suma: su pérdida de prueba baja de
# aquí en alguna época. Está por debajo de 1/12 = 0.0833, que es el error de
# recordar solo la marca cercana y adivinar la otra, así que bajar de aquí exige
# haber usado las dos marcas. Es el criterio del barrido de la Etapa 2, y el que
# el panel de resumen reporta; "superar la línea base" no sirve, porque en la
# suma las dos redes cruzan 1/6 en las primeras épocas al llegar a la meseta de
# 1/6 - 1/(3T) (D60).
UMBRAL_APRENDE = 0.05

# La paleta de un valor con signo, para la vista del estado: azul los negativos,
# blanco el cero y rojo los positivos. Con el blanco en el cero, lo que se ve es
# la magnitud a los dos lados del signo.
PALETA_DIVERGENTE = (
    (33, 102, 172),
    (103, 169, 207),
    (247, 247, 247),
    (239, 138, 98),
    (178, 24, 43),
)

# ── Las tres vistas del panel de una muestra ────────────────────────────────
VISTA_MATRIZ = "matriz"
VISTA_ESTADO = "estado"
VISTA_COMPUERTAS = "compuertas"
VISTAS = (VISTA_MATRIZ, VISTA_ESTADO, VISTA_COMPUERTAS)
ETIQUETAS_VISTA = {VISTA_MATRIZ: "matriz de memoria",
                   VISTA_ESTADO: "estado por unidad",
                   VISTA_COMPUERTAS: "compuertas de la LSTM"}
ETIQUETAS_COMPUERTA = {"entrada": "compuerta de entrada",
                       "olvido": "compuerta de olvido"}

# La matriz de memoria se dibuja vez y media más ancha que alta. Con el área
# cuadrada los números del eje de los pasos no caben y el dibujo queda pequeño,
# y la diagonal se lee igual de bien un poco tumbada (D61).
PROPORCION_MATRIZ = 1.5

TITULO_PANEL3_ESTADO = "estado de cada unidad en cada paso · {estado}"
TITULO_PANEL3_COMPUERTAS = "compuertas de {red}, por unidad y paso · época {epoca}"
TEXTO_PANEL3_SIN_EPOCA = "sin épocas todavía"
TEXTO_EJES_UNIDADES = "columnas: paso (t)   ·   filas: una por unidad"

# ── La vista de los eigenvalores ────────────────────────────────────────────
# El panel de resumen lleva, debajo de su tabla, un plano complejo por red con
# los eigenvalores de su matriz recurrente y un círculo punteado de radio igual
# a su mayor valor singular. Solo donde ninguna de las dos redes es LSTM, es
# decir en los módulos Inicialización y Recorte: la LSTM no tiene una sola
# matriz que gobierne su memoria, así que en Celda el panel queda como estaba.

# Hasta dónde llega el plano: `RADIO_PLANO_ESPECTRO` unidades del eje real y del
# imaginario desde el cero hasta el borde. Es fijo y el mismo en los dos planos,
# así que el círculo unitario mide lo mismo en los dos y no cambia durante la
# corrida: una nube que se abre al entrenar se ve abrirse, en lugar de quedarse
# quieta mientras el eje se estira detrás de ella. Con 1.6 caben el círculo
# unitario, el mayor valor singular de la inicialización por omisión de PyTorch
# —entre 1.05 y 1.19 en una matriz de 64 por 64— y bastante margen por encima;
# lo que se salga se marca en el borde y no desaparece, como en el panel de
# curvas (D37).
RADIO_PLANO_ESPECTRO = 1.6

# Márgenes del área de dibujo del panel de resumen. Las cifras no van debajo de
# los planos sino a su derecha, en una columna, y la leyenda va en lo alto de
# esa columna: en este panel lo escaso es el alto y lo que sobra es el ancho, y
# con las cuatro filas de texto debajo el plano se quedaba en 82 píxeles de lado
# —el círculo unitario en 24 de radio, con la nube de la RNN por defecto
# ocupando 14 de ellos— y no se leía.
MARGEN_IZQ_PANEL4 = 8
MARGEN_DER_PANEL4 = 8
MARGEN_SUP_PANEL4 = 4
MARGEN_INF_PANEL4 = 4
SEPARACION_PLANOS = 14

# La columna de las cifras: su ancho, lo que la separa de los planos y cuántas
# filas de texto lleva. Las ocho son la leyenda, que ocupa dos, y cada cifra con
# su rótulo y un renglón por red, que ocupan tres y tres. El ancho lo fija el
# rótulo más largo, "mayor valor singular". No hay fila en blanco entre la
# leyenda y las cifras: con la ventana en su tamaño mínimo, esa fila es la
# diferencia entre dibujar los planos y no dibujarlos.
ANCHO_CIFRAS_ESPECTRO = 148
SEPARACION_CIFRAS = 12
FILAS_CIFRAS_ESPECTRO = 8

# Por debajo de este lado un plano no es un dibujo pequeño: es un dibujo que no
# se puede leer. Cuando no se llega, se dibujan solo las cifras.
LADO_MINIMO_PLANO = 40

# Lo que la zona de avisos ocupa al pie del panel de resumen. Se descuenta
# siempre y no solo cuando hay un aviso: la zona nace oculta y aparece durante
# unos segundos, y un área que se encogiera al aparecer el aviso redibujaría los
# dos planos más pequeños y los volvería a agrandar después.
ALTO_ZONA_AVISO = 40

# Las dos marcas de un eigenvalor. El de la época cero va hueco y el de la época
# actual lleno, los dos del color de su red: el color dice de qué red es y el
# relleno de qué época, así que las dos cosas se leen a la vez sin una tercera
# paleta.
# El radio de un punto crece con el plano hasta este tope, y nunca baja del
# mínimo. Fijo, un punto de dos píxeles y medio en un plano de cincuenta
# convierte la nube de 64 eigenvalores de la RNN simple en una mancha sin
# textura; el mismo punto en un plano de doscientos se pierde.
RADIO_EIGENVALOR = 2.6
RADIO_EIGENVALOR_CERO = 3.2
RADIO_MINIMO_EIGENVALOR = 1.4
DIVISOR_RADIO_EIGENVALOR = 40.0
GROSOR_CIRCULO_UNITARIO = 1.0

# El círculo unitario va continuo y gris, el del mayor valor singular punteado y
# del color de su red. Son dos cosas distintas —uno es la frontera entre
# apagarse y crecer a la larga, el otro cuánto puede estirar un solo paso— y
# tienen que distinguirse sin consultar nada.
COLOR_CIRCULO_UNITARIO = (150, 158, 166, 255)
COLOR_EJES_PLANO = (215, 221, 227, 255)

# Los nombres de la leyenda son cortos porque los tres tienen que caber en el
# ancho de la columna: con "eigenvalores: época 0" en la primera fila, el "●
# ahora" que va detrás se salía del panel.
TEXTO_LEYENDA_EIG_CERO = "época 0"
TEXTO_LEYENDA_EIG_AHORA = "ahora"
TEXTO_LEYENDA_SINGULAR = "valor singular"
TEXTO_ROTULO_MODULO = "mayor módulo"
TEXTO_ROTULO_SINGULAR = "mayor valor singular"
TEXTO_EPOCA_PESOS = "época {epoca}"
TEXTO_CIFRA_ESPECTRO = "de {inicial:.3f} a {actual:.3f}"
# El largo del trazo punteado de la leyenda, más corto que el de las leyendas
# del panel de curvas para que su entrada quepa en el ancho de la columna.
LARGO_TRAZO_LEYENDA_ESPECTRO = 24
# Cuántos eigenvalores caen en el mismo punto, cuando son bastantes. La IRNN
# empieza con los 64 en el uno y un punto solo se leería como uno.
#
# A partir de ocho y no a partir de dos. En la nube de la RNN simple hay
# siempre parejas y tríos que se tocan, y rotularlos todos llena el plano de
# "×2" y "×3" que no dicen nada: lo que hay que ver ahí es la forma de la nube.
# Lo que la cuenta existe para decir es que un punto son muchos, y eso empieza a
# ser verdad cuando son una fracción apreciable de las 64 unidades. Con cinco
# todavía salían dos o tres cuentas por nube, medido sobre las corridas de las
# capturas: la octava parte de las unidades no la junta el azar.
MINIMO_CUMULO_ROTULADO = 8
TEXTO_CUMULO = "×{cuenta}"
TEXTO_PANEL4_SIN_ESPECTRO = "sin épocas todavía"
TEXTO_PANEL4_SIN_SITIO = "la ventana es demasiado baja para los dos planos"

# ── La muestra con que arranca el panel de una muestra ──────────────────────
# La media de la suma de dos uniformes en [0, 1], que es lo que predice una red
# que no aprendió nada, y cuánto tiene que alejarse de ella la suma de una
# muestra para que valga como caso de arranque.
#
# Por qué no se arranca en la muestra cero. En la corrida de Miguel con T=100 y
# semilla 42, la muestra cero suma 0.9992, casi la media, y la RNN simple —que
# no aprendió y predice cerca de la media— acertaba con 1.058: la pantalla
# enseñaba a las dos redes dando el resultado bueno por razones distintas. Con
# la regla, la muestra de arranque es una en la que predecir la media se ve
# mal. La cumple una de cada cuatro muestras del conjunto de prueba —el 25.1 %
# con la semilla 42 y el 24.8 % con la 0—, aunque del lote de sonda, que son
# las primeras 64, solo 9 y 10.
MEDIA_SUMA = 1.0
DISTANCIA_MUESTRA_INICIAL = 0.5

# Ancho del selector de las tres vistas del panel de una muestra. Con 150 px el
# nombre más largo se cortaba y se leía "compuertas de la L".
ANCHO_SELECTOR_VISTA = 210

# El rótulo del tiempo por época, que es el de la época del par y no el de cada
# red: el bucle entrena las dos una tras otra dentro de la misma época y no las
# cronometra por dentro.
TEXTO_TIEMPO_EPOCA = "tiempo por época del par: {tiempo}"

# Cuánto se le deja de ancho a la columna de una red en la tabla del resumen.
# Con esto las líneas largas —el motivo de una divergencia— se parten en dos en
# lugar de salirse del panel; sin ello, "pérdida muy por encima de la línea
# base" se cortaba en "...de la línea bas".
ANCHO_COLUMNA_TABLA = 132

# Lo que se escribe donde iría un número que todavía no hay. Un guion corriente
# y no una raya larga: la fuente por omisión de Dear PyGui no tiene la raya
# —solo llega hasta el final del latín-1— y la dibuja como una interrogación,
# que es lo que salía en la tabla del resumen antes de la primera época.
TEXTO_SIN_DATO = "-"

# Los tres textos de la fila "aprendió" del resumen, y hacen falta los tres.
# Antes de la primera época no se afirma nada y va el texto de arriba, como la
# pérdida de prueba de la misma tabla: sin épocas no hay con qué decir si
# aprendió, y "no aprendió" ahí se leía como un resultado. Mientras la corrida
# avanza, una red que todavía no ha bajado del umbral dice "todavía no", que es
# lo que es cuando aún le quedan épocas. "No aprendió" se reserva para cuando
# la corrida terminó y ya no puede cambiar (D80).
TEXTO_APRENDIO = "época {epoca}"
TEXTO_TODAVIA_NO = "todavía no"
TEXTO_NO_APRENDIO = "no aprendió"

# Con qué se separan las partes de una línea que caracteriza algo en pantalla, y
# el único sitio por donde esa línea se puede partir en dos renglones: un número
# partido por dentro se lee como dos números.
SEPARADOR_PARTES = "   ·   "

# ── La escala de la vista del estado ────────────────────────────────────────
# El tope de la escala de color del estado, uno por estado y simétrico alrededor
# del cero porque la paleta pone el blanco ahí. Es fijo durante la corrida y
# común a las dos redes: antes seguía a los datos de cada época, así que el
# mismo color significaba una cosa en la época 3 y otra en la 40, y una unidad
# que crecía se veía igual de intensa todo el rato.
#
# De dónde salen los dos números. Medidos por Claude Code con un arnés
# desechable, en la suma con T=100 y semilla 42, al final de las 60 épocas, en
# los módulos Inicialización y Celda, sobre tres muestras de las que cumplen la
# regla de arranque:
#
# - el estado oculto, 1.2. Es el mayor valor observado con holgura: la RNN
#   simple y la LSTM lo tienen acotado por la tangente hiperbólica y nunca
#   llegan a uno, y la IRNN, cuyo estado es ReLU y no está acotado, llega a
#   1.206. Con este tope la IRNN satura del 0.02 al 1.61 % de sus valores según
#   la muestra y las otras tres redes el 0.00 %, muy por debajo del 5 % que se
#   fijó como límite.
# - la celda de la LSTM, 8.0. No está acotada y llega a 7.26; satura del 0.00 al
#   1.41 %.
#
# Lo que se ve con estos topes es que el estado de la IRNN es casi todo cero
# —el 90 % de sus valores lo son, que es la mitad muerta del ReLU— con unas
# pocas unidades llevando el valor, mientras que la RNN con tangente
# hiperbólica reparte el suyo por casi todas.
TOPE_ESTADO = {ESTADO_OCULTO: 1.2, ESTADO_CELDA: 8.0}

# Cuánto se sangra el renglón de una cifra bajo su rótulo, en la columna del
# panel de resumen.
SANGRIA_CIFRAS_ESPECTRO = 10

# Cuánto mayor es el círculo hueco de la época cero que el punto lleno de la
# actual. Con el mismo radio, un eigenvalor que no se ha movido deja el lleno
# justo encima del hueco y el hueco desaparece.
CRECE_RADIO_HUECO = 1.2

# Lo que se descuenta del ancho de un panel para que una línea de texto parta
# antes de llegar al borde: el espaciador de la izquierda y otro tanto a la
# derecha.
MARGEN_TEXTO_PANEL = 16

# A qué distancia extra se prueba la cuenta de un cúmulo cuando pegada al punto
# no cabe sin tapar a sus vecinos.
SALTO_CUENTA_LEJOS = 14.0
