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
# El logo de la suite, a la derecha de la fila de módulos. El archivo todavía no
# existe: lo hace Claude en la web. Mientras no esté, su sitio queda reservado y
# vacío, y el programa no avisa de nada; es un adorno y no una pieza.
RUTA_RECURSOS = RAIZ_PROYECTO / "recursos"
RUTA_LOGO     = RUTA_RECURSOS / "logo_tallernn.png"

# ── Tamaño de los conjuntos ──────────────────────────────────────────────────
# El tope de entrenamiento es el mismo de TalleCNN (spec §7). En el texto no
# es un tope sino el número de ventanas que se muestrean en cada época: la red
# recorre todo el corpus a lo largo de las épocas.
N_ENTRENAMIENTO     = 10_000
N_PRUEBA_SINTETICOS = 2_000   # suma y paréntesis

# ── Perillas: longitud de la dependencia, por problema ───────────────────────
# Suma y texto: T, pasos de la secuencia. Paréntesis: L, longitud de la cadena.
# Manchas: W, meses de contexto que ve la red. Son los valores del control que
# propone la especificación (§4). Los de las manchas quedan fijos en los de §5.3
# (D157) y los del texto en 25, 50 y 100 (D163): las redes usan los últimos 10 a
# 25 caracteres (`experimentos/contexto_texto.py`), así que alargar T no crea una
# dependencia que la RNN simple no alcance.
#
# Los de los paréntesis se quedan en los tres de D4, ya medidos: con L=20
# aprenden las doce redes y la caída del acierto al pasar a cadenas del doble de
# largo es la mayor, con L=40 se ve la diferencia de velocidad entre las redes y
# con L=80 se ve qué redes aprenden y cuáles no (D145).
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
# Todas las celdas llevan las mismas unidades, en todos los módulos y en todos
# los problemas: son las de la red base (spec §3.1). El número de parámetros de
# una GRU o de una LSTM de 64 unidades es mayor que el de una RNN simple de 64,
# y eso no cuenta como segunda diferencia: es consecuencia de la celda y se
# muestra en el panel de resumen (D87). La objeción de que una celda gana por
# tener más parámetros la responde el módulo Unidades.
#
# Reemplaza a los tamaños de D6, donde la LSTM llevaba 32 unidades en la suma,
# los paréntesis y las manchas y 36 en el texto para que el conteo de
# parámetros de las dos casi coincidiera. El texto conserva las 64 unidades y no
# pasa a una arquitectura documentada (D162).
UNIDADES_BASE = 64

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
# En el texto la salida tiene un valor por símbolo del vocabulario, y su tamaño
# lo mide `datos.cargar_texto` al leer el corpus: no vive aquí.

# La incrustación del texto se copia de la base en todas las redes (D88).
DIM_INCRUSTACION = 16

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

# Cuántas redes caben a la vez en cada dispositivo (D83, spec §4). Es un
# máximo y no una meta: ningún módulo de esta versión pasa de cuatro valores,
# así que el tope solo se alcanza si alguna vez se añade uno con más. La barra
# global lo dice junto al dispositivo.
TOPE_ENJAMBRE_GPU = 8
TOPE_ENJAMBRE_CPU = 4


def tope_enjambre(dispositivo: str) -> int:
    """Cuántas redes se pueden entrenar a la vez en este dispositivo."""
    if dispositivo not in (DISPOSITIVO_CPU, DISPOSITIVO_GPU):
        raise ValueError(f"dispositivo desconocido: {dispositivo!r}")
    return (TOPE_ENJAMBRE_GPU if dispositivo == DISPOSITIVO_GPU
            else TOPE_ENJAMBRE_CPU)


# ── Entrenamiento ────────────────────────────────────────────────────────────
# Los módulos. Cada uno es un hiperparámetro de la base, y las redes del
# enjambre difieren solo en su valor (spec §4). Están los cuatro de esta
# versión, en el orden de la tabla de §4; Capas entra al final. La tabla de
# valores de cada uno vive en `enjambre.py`.
MODULO_CELDA = "celda"
MODULO_UNIDADES = "unidades"
MODULO_INICIALIZACION = "inicializacion"
MODULO_ACTIVACION = "activacion"
MODULOS = (MODULO_CELDA, MODULO_UNIDADES, MODULO_INICIALIZACION,
           MODULO_ACTIVACION)

# El orden de los lotes es una permutación nueva en cada época, compartida por
# todas las redes del enjambre (spec §9.1). El tamaño del lote está dentro del
# rango que la especificación propone, de 64 a 128.
TAMANIO_LOTE = 128

# Adam es el entorno y no una variable: el mismo optimizador y la misma tasa en
# todos los módulos y en todos los problemas (spec §2, §3.2). Sin recorte del
# gradiente, sin decaimiento de pesos y sin apagado de unidades.
TASA_ADAM = 1e-3

# Épocas por problema; el número es fijo y todas las redes corren las que
# les tocan salvo que alguna diverja. Las de la suma salen del barrido de §2.1 y
# §2.2 y ya no son provisionales: con el sesgo de olvido en uno, T=100 despega
# en todas las semillas entre las épocas 26 y 40, y con T=200 la mediana de
# despegue es 56, así que con sesenta el alumno ve que la LSTM también tiene un
# límite en el extremo de la perilla (D49).
#
# Las de los paréntesis tampoco son provisionales ya, y son las mismas sesenta:
# medido con cien en `experimentos/epocas_parentesis.py`, ninguna lección cambia
# —lo que se mueve son filas de aprendizaje tardío— y aparecen dos divergencias
# después de la época ochenta, una de ellas de la red con tangente hiperbólica,
# que contradiría la lección del módulo Activación (D144).
#
# Las de las manchas son también las mismas sesenta: de 60 a 100 épocas la mejor
# medida apenas baja y ninguna red diverge (`experimentos/epocas_manchas.py`).
# Las del texto también son sesenta, por decisión (D162) y no porque la pérdida
# llegue a meseta: de 60 a 100 épocas sigue bajando
# (`experimentos/epocas_texto.py`).
EPOCAS = {
    "suma":       60,
    "parentesis": 60,
    "manchas":    60,
    "texto":      60,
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
# no convergido: todas corren las épocas fijadas, y una red atascada en la
# línea base termina normal y conserva sus números (spec §9.2).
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

# El atajo lineal de las manchas (`datos.atajo_lineal_manchas`): con qué pesos
# de ridge se prueba y qué parte final del tramo de entrenamiento elige entre
# ellos. Son los de `experimentos/atajo_manchas.py`, que lo midió (D158).
PESOS_RIDGE_ATAJO = tuple(10.0 ** k for k in range(-3, 6))
FRACCION_VALIDACION_ATAJO = 0.2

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

# El alto de la barra global: tres renglones. El tercero, que distingue la
# dependencia que la perilla fuerza del contexto que solo pone a disposición
# (D175), le sumó 17 píxeles —13 de texto y 4 de separación— a los 60 que tenía
# con dos, y esos 17 salen de la fila de arriba de paneles: la de abajo tiene
# su alto fijo (D114).
ALTO_RENGLON_BARRA = 17
BARRA_H = 60 + ALTO_RENGLON_BARRA
# Dónde va ese tercer renglón dentro de la barra, en coordenadas de la barra:
# debajo del segundo, que acaba en el píxel 42, con los 4 de separación entre
# renglones; Dear PyGui dibuja el texto 3 píxeles por debajo de la posición que
# se le da, así que el renglón ocupa del 46 al 59. Va en una posición fija y no en
# el flujo de la barra, porque el grupo de los dos primeros renglones mide lo
# que mide el logo cuando se ve y menos cuando se esconde, y el renglón saltaría
# siete píxeles al angostar la ventana.
POS_RENGLON_DEPENDENCIA = (16, 43)
ALTO_MODULOS = 26       # alto de la fila de módulos y de los botones

# El logo, en la esquina de arriba a la derecha de la barra global. Se carga
# del archivo y se escala a este alto guardando la proporción, como el de
# TalleCNN.
#
# Dónde está y por qué no está donde lo ponía §8.2 de la especificación. Estaba
# a la derecha de la fila de los botones de módulo, y esa fila la necesita
# ahora la línea que dice qué varía el módulo. En la barra global, que mide dos
# renglones, cabe más alto que en la fila de botones, que mide uno.
#
# Cuánto alto, y cuánto se deja por arriba y por abajo. El alto de la barra
# menos seis píxeles a cada lado; de esos seis, cuatro los pone sola la ventana
# hija de la barra con su relleno y los otros dos el espaciador que centra el
# logo, que es lo que vale `MARGEN_LOGO_BARRA` menos ese relleno. Con 52 de alto
# el logo se salía por abajo del borde de la barra, mirado en pantalla.
#
# El logo del proyecto es muy apaisado —681 por 106, seis veces y media más
# ancho que alto—, así que el alto se paga en ancho: a este alto mide 308
# píxeles y con el módulo Celda hace falta una ventana de unos 1 390 píxeles
# para que quepa detrás de la notación compacta de la base, medido abriendo el
# programa. Con la mínima, 1 100, y con la de arranque, 1 280, no se ve. Cuando
# no cabe se esconde, como en TalleCNN (D105 de allí): un logo partido por el
# borde parece un fallo de dibujo, y el nombre de la herramienta sigue en el
# título de la ventana.
#
# Mientras el archivo no exista no se dibuja nada y no se le reserva sitio: ese
# sitio se lo quitaría a la notación compacta de la base, que sí se lee.
MARGEN_LOGO_BARRA = 6
RELLENO_BARRA = 4           # el que Dear PyGui mete dentro de la ventana hija
# Fijo y no sacado de `BARRA_H`: la barra creció un renglón (D175) y el logo
# conserva el alto de los dos de arriba.
ALTO_LOGO = 48
# Lo que se deja entre el logo y lo que va a su izquierda, que es la notación
# compacta de la base en el primer renglón y el dispositivo en el segundo.
SEPARACION_LOGO = 20
# Lo que se deja entre el borde derecho de la ventana y lo que va pegado a él:
# el logo y los textos de la derecha de la barra global.
MARGEN_DER_BANDA = 16
# Lo menos que mide un espaciador de los que empujan algo a la derecha. Cuando
# no cabe lo que lleva detrás, el espaciador se queda en esto y el texto se pega
# a lo de su izquierda: un espaciador que creciera sin tope lo echaría fuera de
# la ventana.
SEPARACION_MINIMA = 16
# El botón principal es más ancho que los de módulo: su etiqueta más larga es
# "Entrenar enjambre", que con 120 px se cortaba por la derecha.
ANCHO_BOTON_PRINCIPAL = 160

PROP_HORIZONTAL = 0.60  # ancho de la columna izquierda sobre el total

# La fila de abajo no se lleva una proporción del alto sino los píxeles que su
# contenido pide, y todo lo que sobra va a la de arriba. El reparto cambió de
# clase porque los dos lados son de distinta naturaleza: los paneles de abajo
# son texto y controles, que ocupan lo que ocupan y no mejoran con más sitio,
# mientras que los de arriba son dibujos que se leen mejor cuanto más altos
# sean. Antes era una proporción —0.65, luego 0.58, 0.55 y 0.70—, y cada vez
# que el contenido de abajo cambiaba había que volver a calcularla.
#
# De dónde salen los 206 píxeles. Los pide el panel del resumen con cuatro
# redes, que es el más alto de los dos: su cabecera, cuatro píxeles de hueco,
# los dos renglones de contadores, otro hueco, cinco filas de tabla —la de
# rótulos y una por red— y la zona de avisos, que mide 32 y va al pie. Medido
# abriendo la ventana con cuatro redes forzadas: la zona de avisos acaba a 6
# píxeles del borde de abajo del panel. El de controles pide 164 con cuatro
# casillas —su cabecera, la fila del botón principal, cuatro casillas y las dos
# líneas de abajo—, así que le sobran 42.
ALTO_FILA_INFERIOR = 206

TAG_BARRA  = "barra_global"
TAG_PANEL1 = "panel1"
TAG_PANEL2 = "panel2"
TAG_PANEL3 = "panel3"
TAG_PANEL4 = "panel4"

# Títulos de los cuatro paneles (spec §8.1). El 1 junta todo lo que se lee a lo
# largo de los pasos —los mapas, la señal de error y las vistas de la red
# seleccionada— y el 3 vuelve a ser el de los controles del módulo, como en el
# resto de la suite (D92).
TITULO_PANEL1 = "Panel 1 · Gradiente en el tiempo"
TITULO_PANEL2 = "Panel 2 · Curvas de entrenamiento"
TITULO_PANEL3 = "Panel 3 · Controles del módulo"
TITULO_PANEL4 = "Panel 4 · Resumen"

# Qué resuelve cada problema, en una línea, junto a su selector. Es una prueba:
# se verá en pantalla si una línea basta o si hace falta otra cosa; la
# explicación completa va en el README de la Etapa G.
TEXTO_PROBLEMA = {
    "suma": ("Suma: la red lee T pares (número, marca) y debe dar la suma de "
             "los dos números marcados."),
    "parentesis": ("Paréntesis: la red lee L paréntesis y al final dice si la "
                   "cadena está balanceada."),
    "manchas": ("Manchas solares: la red ve W meses de la serie y predice el "
                "número de manchas 12 meses después."),
    "texto": ("Texto: la red lee T caracteres del Quijote y predice el "
              "siguiente."),
}

# El tercer renglón de la barra global (D175): en la suma y los paréntesis la
# perilla fuerza la dependencia; en las manchas y el texto solo fija el contexto
# que la red tiene a la vista.
TEXTO_DEPENDENCIA = {
    "suma": ("Una marca cae en cada mitad: la red tiene que recordar al menos "
             "T/2 pasos."),
    "parentesis": ("La primera violación cae en la primera mitad: hay que "
                   "recordarla al menos L/2 pasos."),
    "manchas": ("W es el contexto disponible, no la memoria necesaria; la "
                "matriz muestra cómo influyen los meses anteriores en el "
                "estado."),
    "texto": ("T es el contexto disponible, no la memoria necesaria; la matriz "
              "muestra cómo influyen los caracteres anteriores en el estado."),
}

# Qué varía cada módulo, en una línea, a la derecha de los botones de módulo.
# Misma prueba que la del problema. Estaba en el panel de controles (D111) y
# subió a la fila de los botones al quedar ésta libre con la marcha del logo:
# así la línea queda pegada al botón que la cambia.
TEXTO_MODULO = {
    MODULO_CELDA: ("Celda: las redes difieren solo en el tipo de celda "
                   "recurrente."),
    MODULO_UNIDADES: ("Unidades: las redes difieren solo en el número de "
                      "unidades de la RNN simple."),
    MODULO_INICIALIZACION: ("Inicialización: las redes difieren solo en la "
                            "matriz recurrente con que empiezan."),
    MODULO_ACTIVACION: ("Activación: las redes difieren solo en la función de "
                        "activación."),
}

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
# Los problemas entraron uno por uno, cada uno con sus mediciones.
PROBLEMAS_DISPONIBLES = ("suma", "parentesis", "manchas", "texto")
ETIQUETAS_PROBLEMA = {"suma": "Suma",
                      "parentesis": "Paréntesis",
                      "manchas": "Manchas solares",
                      "texto": "Texto"}
PROBLEMA_DEFECTO = "suma"

# Nombre de la perilla de cada problema, para el rótulo de la barra global
# (spec §6): T en la suma y el texto, L en los paréntesis, W en las manchas.
NOMBRE_PERILLA = {"suma": "T", "parentesis": "L", "manchas": "W", "texto": "T"}

# El valor de la perilla con que arranca cada problema. El pequeño del control:
# con T=10 las tres redes de Celda bajan de la línea base, que es la primera cosa
# que el alumno tiene que ver antes de subir la perilla.
PERILLA_DEFECTO = {"suma": 10, "parentesis": 20, "manchas": 12, "texto": 25}

ETIQUETAS_MODULO = {MODULO_CELDA: "Celda", MODULO_UNIDADES: "Unidades",
                    MODULO_INICIALIZACION: "Inicialización",
                    MODULO_ACTIVACION: "Activación"}
MODULO_DEFECTO = MODULO_CELDA

# Cómo se nombra el hiperparámetro de cada módulo dentro de la notación compacta
# de la barra global, donde va seguido de sus valores: "celda = RNN simple, GRU,
# LSTM". En los módulos que varían un número es su símbolo, como la H de las
# unidades en el ejemplo de §8.2 de la especificación; en los de categorías, la
# palabra.
SIMBOLO_MODULO = {MODULO_CELDA: "celda", MODULO_UNIDADES: "H",
                  MODULO_INICIALIZACION: "W", MODULO_ACTIVACION: "f"}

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
# de todas las redes y abajo la mediana por época de la norma del gradiente
# respecto a todos los parámetros (spec §6). La de arriba se lleva la mayor
# parte del alto porque es la que trae la lección; la de abajo solo tiene que
# dejar ver si el gradiente crece y dónde queda el umbral de recorte.
# La de arriba se llevaba 0.62 y ahora 0.58: la de abajo gastó una fila de las
# suyas en el rótulo del umbral de recorte, que en la del título no cabía, y sin
# devolverle ese alto se quedaba en poco más de cincuenta píxeles para un eje de
# varias décadas.
PROP_GRAFICA_PERDIDA = 0.58   # alto de la gráfica de arriba sobre el total
SEPARACION_GRAFICAS_PANEL2 = 22   # píxeles entre las dos, para el eje de arriba

# El reparto del alto cuando el panel lleva TRES gráficas, que es lo que los
# paréntesis necesitan: el acierto de prueba, la entropía cruzada de prueba y la
# norma del gradiente (D150). La primera se lleva más porque es la que trae la
# lección —cuándo cada red llega al umbral de "aprendió"—, y las otras dos se
# reparten el resto por igual: la entropía solo tiene que dejar ver si la red
# baja de ln 2, y el gradiente, si crece y dónde revienta. Las tres fracciones
# suman uno; si no sumaran, la última se quedaría con lo que sobrara o se
# saldría del panel.
PROP_TRES_GRAFICAS = (0.40, 0.30, 0.30)

# El eje del acierto es fijo y va de cero a uno entero, y no sigue a las curvas
# ni se recorta por abajo. Es la misma razón del eje fijo de la pérdida (D37):
# con un eje ajustado al recorrido de las curvas, una corrida donde ninguna red
# pasa del azar llena la gráfica con el ruido del acierto y se lee como si las
# redes se movieran. Con el eje entero, el 50 % cae en la mitad y el 90 % cerca
# del borde de arriba, y una curva pegada al 50 % se ve como lo que es.
SUELO_ACIERTO_PANEL2 = 0.0
TECHO_ACIERTO_PANEL2 = 1.0

# Márgenes de cada gráfica dentro de la lista de dibujo. El izquierdo es ancho
# porque ahí van las etiquetas del eje vertical, de hasta siete caracteres
# ("1.23e-3" en la escala logarítmica).
MARGEN_IZQ_PANEL2 = 62
MARGEN_DER_PANEL2 = 12
# El alto de la banda de encima de la gráfica de la pérdida con una sola fila de
# leyenda: el título con los nombres de las redes y una fila por recta de
# referencia. Cada fila de leyenda de más le suma el alto de un renglón, y eso lo
# cuenta `visual.dos_areas`.
MARGEN_SUP_PANEL2 = 48
# Lo que el título "pérdida de prueba" reserva a la izquierda de la fila de la
# leyenda de las redes. La leyenda va pegada a la derecha y no empieza antes de
# aquí, para que no se meta debajo del título.
ANCHO_TITULO_PANEL2 = 150
MARGEN_SUP_GRAFICA_BAJA = 32    # dos filas: el título y el rótulo del umbral
MARGEN_INF_PANEL2 = 20

# La época actual, como número grande entre las dos gráficas y pegada a la
# derecha, con la palabra "época" encima en el tamaño de los rótulos. Sustituye
# al renglón de texto que el panel llevaba arriba —"época 60/60 · RNN simple:
# 0.0074 · ..."—: la época se lee de un vistazo desde lejos y las pérdidas de
# cada red están en la tabla del panel 4, que es donde se comparan.
#
# El hueco donde cabe son los 74 píxeles que separan las dos gráficas
# —`MARGEN_INF_PANEL2` más la separación más `MARGEN_SUP_GRAFICA_BAJA`—, menos
# los 19 de las etiquetas del eje de arriba. A lo ancho, lo que queda a la
# derecha del título de la gráfica de abajo. Con 30, un dígito mide 16 px: la
# época de tres cifras ocupa 48 de los 88 que quedan libres en la ventana
# mínima. No se usa `ANCHO_CHAR_ROTULO`, que solo vale al tamaño de los
# rótulos; el ancho de este número se mide con `get_text_size`.
TAM_TEXTO_EPOCA = 30
TEXTO_ROTULO_EPOCA = "época"

# Cuántos píxeles de distancia admite el ratón para que una curva cuente como
# la que está debajo. Es la tolerancia de TalleCNN (D147 de allí): con cero,
# habría que acertar el píxel exacto de una línea de dos píxeles de grosor.
TOLERANCIA_HOVER_PANEL2 = 5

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

# El color de cada red, por módulo y por valor. Cada red lo conserva en todos
# los paneles, para que el alumno no tenga que volver a aprender qué curva es
# cuál al mirar otro panel (spec §8.7).
#
# La base lleva el mismo azul en todos los módulos, porque es la red de
# referencia y está en todos. Celda es un módulo de categorías, así que sus
# tres valores llevan colores distintos y no un degradado; los degradados son
# para los módulos de valores en orden, como Unidades. Los colores salen de las
# paletas de §11 de TalleCNN, para que las dos herramientas de la suite se vean
# como una.
#
# Ningún color tiene dos papeles: el rojo de la divergencia y el rosa del cero
# exacto del mapa no están aquí.
COLOR_BASE = (55, 138, 221, 255)          # #378ADD
# El naranja de los módulos de categorías, el del segundo valor de Celda, de
# Inicialización y de Activación. No es ninguno de los de TalleCNN y tiene que
# cumplir dos cosas a la vez: leerse como texto y no confundirse con el rojo de
# la divergencia, que se ve a su lado en cuanto una red explota. El naranja que
# el proyecto traía, #E8832A, daba 2.46 a 1 contra el fondo de los paneles y no
# llegaba al criterio de 3 a 1 de `experimentos/verificar_contraste.py`; el
# naranja oscuro de TalleCNN, #D85A30, se lee —3.50 a 1— pero queda a 32 del
# rojo, menos de la mitad de lo que distaba el anterior. Éste da 3.57 a 1 y
# queda a 74 del rojo.
COLOR_SEGUNDO = (194, 105, 15, 255)       # #C2690F
PALETA_CELDA = (
    COLOR_BASE,                            # RNN simple, la base
    COLOR_SEGUNDO,                         # GRU
    (123, 94, 167, 255),                   # LSTM, violeta #7B5EA7
)

# Unidades es un módulo de valores en orden, así que su paleta es un degradado
# y no cuatro colores distintos: el orden del color dice el orden del valor, y
# con cuatro curvas en la misma gráfica eso es lo que deja leer de un vistazo
# cuál es la de más unidades. El de 64 es el azul #378ADD porque es la base, y
# la base lleva ese azul en todos los módulos (spec §8.7).
#
# Por qué el degradado no va de claro a oscuro, que es lo natural y es lo que
# hace el de Filtros de TalleCNN (§11.2 de allí). Estos colores se escriben como
# texto —el rótulo de cada mapa, la leyenda de la señal de error, la del panel de
# curvas y la fila de la tabla del resumen—, y un color más claro que el azul de
# la base no se lee sobre el fondo de los paneles: los dos azules claros de
# Filtros daban 1.39 y 1.91 a 1, medido por
# `experimentos/verificar_contraste.py`, contra un criterio de 3 a 1. Y el azul
# de la base, que está fijado, da 3.25, así que no hay sitio por encima de él.
# El degradado va entonces de menos a más color, dentro de la banda que se lee:
# un verde azulado apagado, un azul apagado, el azul vivo de la base y el verde
# oscuro del extremo. Los dos primeros no son el gris de los casos mínimos de
# TalleCNN (D164 de allí) porque ese gris queda a 21 de distancia del gris de
# los rótulos del programa y una fila de red se leería como un rótulo.
PALETA_UNIDADES = (
    (13, 126, 138, 255),                   # 16, verde azulado #0D7E8A
    (79, 127, 165, 255),                   # 32, azul apagado #4F7FA5
    COLOR_BASE,                            # 64, la base
    (59, 109, 17, 255),                    # 128, verde oscuro #3B6D11
)

# Inicialización y Activación son módulos de categorías, como Celda, así que
# sus valores llevan colores distintos y no un degradado. Son los mismos tres
# colores de Celda, y repetirlos entre módulos es correcto: dos módulos nunca
# están en pantalla a la vez, y es lo que TalleCNN hace entre los suyos (D85 y
# §11.4 de allí). El valor de la base lleva el azul #378ADD en los dos, como en
# todos los módulos (spec §8.7).
PALETA_INICIALIZACION = (
    COLOR_BASE,                            # por omisión, la base
    COLOR_SEGUNDO,                         # ortogonal
    (123, 94, 167, 255),                   # identidad, violeta #7B5EA7
)
PALETA_ACTIVACION = (
    COLOR_BASE,                            # tanh, la base
    COLOR_SEGUNDO,                         # ReLU
)

GROSOR_CURVA = 2.0
# La curva de la red seleccionada va más gruesa, que es como se resalta en los
# paneles de curvas (spec §8.4, §8.7). La que está bajo el cursor va aún más
# gruesa: son dos cosas distintas —una dura hasta el clic siguiente y la otra lo
# que el ratón esté ahí— y se distinguen porque el hover es el más grueso de los
# tres grosores.
GROSOR_CURVA_SELECCIONADA = 3.5
GROSOR_CURVA_HOVER = 5.0
RADIO_PUNTO_CURVA = 2.5
# La pérdida de entrenamiento del texto, punteada y más fina que la de prueba:
# es la de referencia, y la que se mira y se selecciona es la otra.
GROSOR_CURVA_PUNTEADA = 1.5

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
# Las rectas de los paréntesis. Sobre el acierto van dos: el 50 % de responder
# al azar, que es la línea base del problema, y el 90 % del umbral de "aprendió"
# (D143), que es el que deja veintiún puntos por encima de lo que logra el atajo
# de la profundidad media de la cadena (D3). Sobre la entropía va una, ln 2, que
# es la misma línea base dicha en las unidades que el entrenamiento minimiza.
TEXTO_LINEA_BASE_PARENTESIS = "responder al azar"
TEXTO_LINEA_ENTROPIA_PARENTESIS = "ln 2, responder al azar"
# Las rectas de las manchas, las dos sobre la medida de D5 (D159): la
# persistencia, que es la línea base de la especificación, y el atajo lineal con
# ridge de la W elegida, que es el criterio de "aprendió" (D158).
TEXTO_LINEA_PERSISTENCIA = "persistencia a 12 meses"
# Las rectas del texto, las dos en bits por carácter (D167): el atajo de 1
# carácter, que es la línea base de la especificación, y el de 3 caracteres de
# la T elegida, que es el umbral de "aprendió" (D164). El de 5 no entra.
TEXTO_LINEA_FRECUENCIA = "frecuencia de cada carácter"
# El umbral de "aprendió", en los cuatro problemas con el mismo rótulo y el
# mismo trazo: el gris de las rectas con un patrón de puntos, distinto del
# guion de las líneas base, y ningún color de red (D176). En las manchas y en
# el texto el rótulo dice además de qué atajo sale el umbral. Su valor no está
# aquí: lo da `app.umbral_aprende`, que es lo que mira el criterio.
TEXTO_UMBRAL_APRENDE = "umbral de «aprendió»"
TEXTO_UMBRAL_MANCHAS = "umbral de «aprendió»: atajo lineal, W={ventana}"
TEXTO_UMBRAL_TEXTO = "umbral de «aprendió»: atajo de 3 símbolos"
LARGO_PUNTO_UMBRAL = 2.0
HUECO_PUNTO_UMBRAL = 3.0
GROSOR_UMBRAL = 2.0
TEXTO_DIVERGIO = "divergió"
TITULO_GRAFICA_PERDIDA = "pérdida de prueba"
# Los títulos de las dos gráficas propias de los paréntesis. La de arriba es el
# acierto, que es la cifra del criterio de "aprendió" (D143), y la de en medio
# la entropía cruzada, que es lo que el entrenamiento minimiza: las dos van
# porque una red puede tener el 50 % de acierto con una entropía menor que ln 2,
# y eso se discute en clase (spec §5.2).
TITULO_GRAFICA_ACIERTO = "acierto de prueba"
TITULO_GRAFICA_ENTROPIA = "entropía cruzada de prueba"
# El de la gráfica de arriba en las manchas: el error cuadrático de prueba
# dividido entre la varianza de la serie anterior a 1986-09 (D5). Cabe en los
# `ANCHO_TITULO_PANEL2` píxeles que el título tiene reservados.
TITULO_GRAFICA_MANCHAS = "error normalizado"
# El de la gráfica de arriba en el texto: la pérdida de prueba de cada red y,
# punteada en su color, la de entrenamiento, las dos en bits por carácter. La
# de entrenamiento va porque es la que dice si las redes memorizan el libro
# (spec §5.4); la leyenda la nombra con un trazo punteado.
TITULO_GRAFICA_TEXTO = "bits por carácter"
TEXTO_LEYENDA_ENTRENAMIENTO = "entrenamiento"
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

# ── El panel 1: cómo se reparte su alto ─────────────────────────────────────
# El panel 1 va de arriba abajo con el eje de los pasos alineado: los mapas de
# todas las redes, la señal de error de la época actual y, debajo, las vistas de
# la red seleccionada (spec §8.3). Son dos listas de dibujo, una por encima y
# otra por debajo de la fila de controles de las vistas, y este número reparte
# entre ellas el alto que queda después de las bandas de widgets.
#
# De dónde sale el 0.67. Ninguna de las dos listas cabe holgada en la ventana
# mínima, porque las dos gastan la mayor parte en lo que no se puede encoger: la
# de los mapas, 151 píxeles con tres redes y 186 con cuatro —la banda de
# títulos, los huecos entre mapas, la separación de la gráfica, los renglones de
# los factores por paso, las tiras de lo que queda bajo el piso y el margen de
# abajo con el eje de los pasos—, y la de las vistas, 76 entre el título con su
# leyenda, las marcas del eje de los pasos y la línea que nombra los ejes.
#
# Qué sale de este número. Medido abriendo la ventana en sus tres tamaños, en el
# módulo Celda y con la fila de la época cero ya dibujada, leyendo lo que
# devuelven `ui._medir_panel1` y la geometría de `visual.py`:
#
#   ventana      mapas y señal   cada mapa   señal   vistas   matriz
#   1100×720        207 px         12 px     20 px   120 px    44 px
#   1280×800        272 px         28 px     37 px   135 px    59 px
#   1920×1016       417 px         62 px     80 px   206 px   130 px
#
# Son las tres redes de Celda, y con el selector entre h_t y c_t en pantalla,
# porque una de ellas es la LSTM; ese selector se lleva 19 píxeles de los que
# las dos listas reparten. Con cuatro redes los mapas bajan a cinco píxeles en
# la ventana mínima: con una red más, la banda de los factores por paso crece un
# renglón y las tiras de lo que queda bajo el piso crecen otra.
#
# Lo que se queda corto en la ventana mínima son los mapas. Por encima de 0.67
# no se gana nada ahí, porque entonces manda el mínimo de las vistas; lo que
# sube el alto de los mapas en la ventana mínima es quitarle píxeles a la fila
# de abajo (`ALTO_FILA_INFERIOR`) o abrir la ventana más grande.
PROP_MAPAS_Y_SENAL = 0.67
# Por debajo de esto la columna de cifras del espectro no cabe —ocho filas de
# texto, que son `FILAS_CIFRAS_ESPECTRO`, y son 112 píxeles— y la vista se queda
# sin la mitad de lo que dice. Cuando el reparto le daría menos, se le da esto y
# los mapas se quedan con el resto: es la regla de que si falta espacio lo que
# se dibuja más pequeño son las vistas (spec §8.1), con el suelo de que las
# cuatro dibujen algo entero.
#
# Son 140 y no los 120 de antes (precisa D108): el renglón del título del
# espectro y el tercer renglón de la barra global (D174, D175) dejaban la lista
# en 129 píxeles en el tamaño de arranque, 1 280×800, y ahí la columna de cifras
# ya no cabía junto a los planos, así que el espectro dibujaba solo las cifras.
# En la ventana mínima manda el suelo de los mapas y el espectro se queda sin
# planos (D108).
ALTO_MINIMO_VISTAS = 140

# ── El mapa de gradiente ────────────────────────────────────────────────────
# Un mapa de calor por red, uno encima del otro con el eje de los pasos
# alineado, y debajo una gráfica con g_t de la época actual de todas las redes
# (spec §6.2, §6.3).
PROP_MAPAS_SOBRE_SENAL = 0.70   # alto de los mapas sobre el de su lista
# Píxeles entre el último mapa y la banda de texto de la gráfica de la señal de
# error. Eran 26, porque ahí iban las marcas numeradas del eje de los pasos;
# desde que ese eje va una sola vez y al pie de todo, aquí solo hace falta un
# hueco que separe las dos cosas.
SEPARACION_MAPAS = 6
# Entre un mapa y el siguiente basta con la fila donde va el nombre de la red
# de abajo, más un par de píxeles. Con los 26 de la separación de abajo, tres
# mapas perdían veinte píxeles de alto que sí caben en el dibujo.
SEPARACION_ENTRE_MAPAS = 16
# Por debajo de esto un mapa o la gráfica de la señal de error no son un dibujo
# pequeño: son un dibujo que no se puede leer, y entonces el panel dice que no
# cabe en lugar de pintar una franja de un píxel.
#
# El de la gráfica son 20 píxeles y el número no es redondo por casualidad: es
# el alto más pequeño al que `experimentos/verificar_ejes.py` comprueba que su
# eje logarítmico lleva dos marcas rotuladas sin encimarse, que es lo que hace
# falta para leer en qué orden de magnitud va la señal. Con cuatro redes y la
# ventana en su tamaño mínimo la proporción le daba 14, así que este suelo
# actúa y lo que se encoge son los mapas: un mapa de un píxel menos sigue
# diciendo lo mismo, un eje sin rótulos no.
ALTO_MINIMO_MAPA = 4
ALTO_MINIMO_GRAFICA_GT = 20

# Grosor del marco de la red seleccionada y de las demás. La seleccionada se
# resalta en todos los paneles (spec §8.7), y en el mapa lo que la resalta es
# su marco: pintarla de otro color le quitaría el suyo, que es lo que dice de
# qué red es.
GROSOR_MARCO_SELECCIONADA = 2.0
GROSOR_MARCO_MAPA = 1.0

# Cuántos factores por paso caben sobre la gráfica de la señal de error, uno
# por renglón. La geometría del panel reserva ese alto, así que con más redes
# que filas las que no caben se quedan fuera antes que taparse unas a otras. Son
# cuatro porque ningún módulo de esta versión pasa de cuatro valores (spec §4).
#
# El título ya no gasta una fila propia encima: va a la izquierda de la leyenda
# y en dos renglones, así que la banda mide lo que pidan los factores y nunca
# menos de los dos renglones del título. Con tres redes eso es una fila menos
# que antes, y en la ventana mínima una fila son catorce píxeles que se van a
# los mapas. Detrás de estas filas va siempre una más, la del factor de la época
# cero de la red seleccionada (D172), que no cuenta en este tope.
FILAS_FACTOR_PANEL1 = 4

# Los márgenes de la izquierda y de la derecha son del panel entero y no de cada
# lista de dibujo, y eso es justo lo que alinea el eje de los pasos: los mapas,
# la gráfica de la señal de error y las vistas que tienen el paso en horizontal
# empiezan y acaban en la misma x, así que una columna es el mismo paso en todas
# (spec §8.3). Si cada parte eligiera el suyo, el dibujo se vería bien y la
# alineación sería falsa.
#
# El de la izquierda son 62 porque es el mayor de lo que las partes necesitan:
# ahí van las etiquetas del eje de las épocas de los mapas y las del eje del
# estado de la matriz de memoria, que llegan a tres dígitos.
MARGEN_IZQ_PANEL1 = 62
MARGEN_DER_PANEL1 = 12
MARGEN_SUP_MAPAS = 34       # cabe la banda de títulos y leyendas
# Debajo de la gráfica de la señal de error van las tiras de lo que queda bajo
# el piso, una por red, y debajo de ellas las etiquetas del eje de los pasos.
# Este margen es solo el de las etiquetas; el alto de las tiras lo suma la
# geometría, porque depende de cuántas redes hay.
MARGEN_INF_MAPAS = 20

# Las tiras de lo que queda bajo el piso de la señal de error: una por red,
# debajo del área de la gráfica, del color de su red y en el rosa del cero
# exacto donde g_t vale cero. Cada una cubre los pasos en que esa red cae por
# debajo del piso.
#
# Sustituyen a los triángulos del borde inferior (D84), que decían lo mismo y en
# la práctica no se leían: con T=200, en la época cero, las tres redes caen bajo
# el piso en casi todos los pasos, y sus tres filas de triángulos —de cinco
# píxeles de lado y uno cada paso— formaban una banda continua en la que no se
# distinguía ni qué red ni dónde. Una tira es una franja llena: se ve de un
# vistazo cuánto tramo de la secuencia tiene cada red apagado.
ALTO_TIRA = 4
SEPARACION_TIRAS = 1
SEPARACION_ANTES_TIRAS = 3

# El rango de la escala de color, en log10 de g_t. Es común a todas las redes y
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
#   gradación se perdería. Con T=10 ningún valor de ninguna de las dos celdas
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

# El tamaño de las texturas del mapa, una por red. Se crean una sola vez, tantas
# como redes caben en el dispositivo más generoso, y con el mayor tamaño que
# cualquier problema puede necesitar; después se dibuja solo el trozo que toca.
# Recrear una textura con el mismo nombre es lo que en TalleCNN lanzaba "Alias
# already exists" (I26), y por eso se crean todas al arrancar aunque el módulo
# del momento use menos.
ANCHO_TEXTURA_MAPA = 200    # el mayor T de todas las perillas
ALTO_TEXTURA_MAPA = 201     # las mayores épocas de un problema, más la cero
TEXTURAS_MAPA = TOPE_ENJAMBRE_GPU

# Los dos estados de la LSTM entre los que elige el selector del mapa.
ESTADO_OCULTO = "h"
ESTADO_CELDA = "c"
ETIQUETAS_ESTADO = {ESTADO_OCULTO: "estado oculto h",
                    ESTADO_CELDA: "celda c"}

# Cada vista del panel 1 lleva en su título la pregunta que responde, y detrás,
# separados con " · ", los datos que el título ya llevaba: el estado con su
# letra, la red, la época (D174). El nombre técnico de cada vista va al README.
# Los mapas y la señal de error responden la misma pregunta; el rótulo de la
# señal ("señal de error / en cada paso") se queda, porque nombra esa gráfica
# junto a su leyenda.
#
# Cuando no todas las redes dibujan el mismo estado, que pasa con el selector en
# la celda y alguna red sin celda, el estado no va en el título común y lo dice
# el rótulo de cada mapa. En el texto la sonda usa solo la pérdida del último
# carácter, aunque el entrenamiento usa la de todos, y la pregunta lo dice
# (spec §5.4).
TITULO_MAPAS = "¿Hasta qué paso llega la señal de error? · {estado}"
TITULO_MAPAS_MEZCLA = "¿Hasta qué paso llega la señal de error?"
TITULO_MAPAS_TEXTO = ("¿Hasta qué paso llega la señal de error del último "
                      "carácter? · {estado}")
TITULO_MAPAS_MEZCLA_TEXTO = ("¿Hasta qué paso llega la señal de error del "
                             "último carácter?")
# Cómo se rotula una red cuando hay que decir qué estado dibuja: en el rótulo de
# su mapa y al principio de su renglón de la leyenda de la señal de error.
TEXTO_RED_Y_ESTADO = "{etiqueta} · {estado}"
# El título de la gráfica de la señal de error, en dos renglones y a la
# izquierda de la leyenda. Antes ocupaba una fila entera encima de ella, y esa
# fila es alto que con la ventana en su tamaño mínimo les hace falta a los
# mapas; a la izquierda cabe porque la leyenda empieza más a la derecha.
TITULO_GRAFICA_GT = ("señal de error", "en cada paso")
TEXTO_LEYENDA_CERO = "cero exacto"
# El factor se escribe con palabras y con el sentido a la vista: es por cuánto
# se multiplica la señal al retroceder un paso, así que menor que uno quiere
# decir que se apaga (D44).
#
# Cada renglón empieza por el nombre de su red. Sin él, la red se reconocía solo
# por el color del trazo de la leyenda: con dos redes se adivinaba y con cuatro
# hay que ir a buscar el mapa del mismo color para saber de quién es el factor
# que se está leyendo.
#
# La época no se dice, porque es la misma para todas las redes y ya está en el
# número grande del panel de curvas. La dice solo la red cuya época no es la
# actual, que es la que divergió y se quedó en su última época válida (D78): ahí
# el número es distinto del de las demás y hay que saberlo. La misma plantilla,
# con la época 0, escribe el renglón de la curva discontinua de la época cero de
# la red seleccionada (D172).
TEXTO_FACTOR_PASO = ("{red} · ×{factor:.2f} por paso hacia atrás "
                     "(t={inicio} a {fin})")
TEXTO_FACTOR_PASO_EPOCA = ("{red} · época {epoca} · ×{factor:.2f} por paso "
                           "hacia atrás (t={inicio} a {fin})")
TEXTO_SIN_FILAS = "sin filas todavía"

# ── La matriz de memoria ────────────────────────────────────────────────────
# Qué canal de la entrada de la suma lleva el número. El otro lleva la marca, y
# la matriz de memoria no lo mira: la red es sensible a la marca en cualquier
# paso, porque una marca en un paso no marcado sumaría su número, y eso tapa la
# selección que la matriz busca enseñar (D27).
CANAL_NUMERO_SUMA = 0

# ── Las vistas de la red seleccionada: la matriz de memoria ─────────────────
# La matriz es de la red seleccionada y ocupa el ancho de su lista de dibujo,
# con el eje del paso de la entrada (s) en horizontal —alineado con los mapas— y
# el del estado (t) en vertical. El triángulo s > t queda vacío: ahí la entrada
# todavía no había ocurrido y la derivada es cero por construcción, no por
# medición.
#
# Los márgenes de los lados son los del panel, `MARGEN_IZQ_PANEL1` y
# `MARGEN_DER_PANEL1`, y por eso no hay aquí un par propio: lo que los comparte
# es lo que alinea el eje de los pasos.
MARGEN_SUP_VISTAS = 34      # el título y la leyenda de la escala; el nombre
                            # de cada red va dentro de su propio dibujo (D61)
# Debajo del área caben dos filas: las marcas numeradas del eje de los pasos y,
# bajo ellas, la línea que dice qué es cada eje. Antes eran 20 px, que no daban
# ni para las marcas: la línea de los ejes se dibujaba fuera de la lista y, como
# el panel no tiene barra de desplazamiento, se recortaba sin aviso. Eso es lo
# que Miguel no encontraba en pantalla.
MARGEN_INF_VISTAS = 42
# La fila de los paréntesis de la muestra debajo de las vistas con eje de pasos,
# un renglón de rótulo de alto, y el renglón con la cadena entera debajo de la
# línea de la muestra (D173).
ALTO_FILA_SIMBOLOS = 14
TEXTO_CADENA = "cadena:"
# Entre las dos compuertas, que van una encima de la otra: basta la fila donde
# va el nombre de la de abajo, como entre dos mapas de gradiente.
SEPARACION_COMPUERTAS = 16

# El rango de la escala de color, en log10 del valor de la matriz. Es común a
# todas las redes y fijo, para que el mismo color signifique lo mismo en todas.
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
# en la gráfica de la señal de error: si la red seleccionada divergió, sus pesos
# son los de su última época válida y no los de la época del enjambre.
TITULO_VISTA_MATRIZ = ("¿Cómo influye cada entrada en los estados "
                       "posteriores? · {estado}")
TEXTO_RED_Y_EPOCA = "{etiqueta} · época {epoca}"
TEXTO_BOTON_MATRIZ = "Calcular la matriz"
TEXTO_VISTA_SIN_MATRIZ = "pulsa «Calcular la matriz» con el enjambre detenido"
TEXTO_VISTA_CALCULANDO = "calculando la matriz de memoria..."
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
# suma todas las redes cruzan 1/6 en las primeras épocas al llegar a la meseta de
# 1/6 - 1/(3T) (D60).
UMBRAL_APRENDE = 0.05

# Cuándo se dice que una red "aprendió" los paréntesis: su acierto de prueba
# llega a aquí en alguna época. Es el análogo del umbral de la suma y se eligió
# igual, por encima de lo que logra el atajo del problema: la profundidad media
# de la cadena distingue algo las clases (D3), y un clasificador que solo la mira
# acierta hasta el 68.8 % con su mejor umbral, medido en
# `experimentos/atajos_parentesis.py` sobre las tres longitudes y las cinco
# semillas. El 90 % le deja veintiún puntos de margen (D143).
UMBRAL_APRENDE_PARENTESIS = 0.90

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

# ── Las cuatro vistas de la red seleccionada ────────────────────────────────
# El selector lleva siempre las cuatro, y no solo las que la red seleccionada
# tiene: si no tiene compuertas, o no tiene una sola matriz recurrente, la vista
# lo dice. Así el selector no cambia de opciones al cambiar de red, que es lo
# que hacía al alumno perder de vista la que estaba mirando; antes, al pasar de
# la LSTM a la RNN simple, la vista de compuertas desaparecía de la lista y el
# selector saltaba solo a la matriz de memoria. Precisa D94.
VISTA_MATRIZ = "matriz"
VISTA_ESTADO = "estado"
VISTA_COMPUERTAS = "compuertas"
VISTA_ESPECTRO = "espectro"
VISTA_PROFUNDIDAD = "profundidad"
VISTA_PREDICCION = "prediccion"
VISTA_GENERADO = "generado"
VISTAS = (VISTA_MATRIZ, VISTA_ESTADO, VISTA_COMPUERTAS, VISTA_ESPECTRO,
          VISTA_PROFUNDIDAD, VISTA_PREDICCION, VISTA_GENERADO)
ETIQUETAS_VISTA = {VISTA_MATRIZ: "matriz de memoria",
                   VISTA_ESTADO: "estado por unidad",
                   VISTA_COMPUERTAS: "compuertas",
                   VISTA_ESPECTRO: "espectro",
                   VISTA_PROFUNDIDAD: "profundidad leída",
                   VISTA_PREDICCION: "predicción",
                   VISTA_GENERADO: "texto generado"}
# Qué vistas existen en cada problema. Las cuatro primeras son de cualquier red
# recurrente y están en los cuatro problemas; la de la profundidad pregunta por
# la cantidad que la cadena de paréntesis obliga a contar, y en la suma o en las
# manchas no significa nada, así que el selector no la ofrece (spec §5.2). La de
# la predicción es la de las manchas (spec §5.3): la serie real del tramo de
# prueba contra lo que predice cada red, que en los demás problemas no existe. La
# del texto generado es la del texto (spec §5.4): cómo sigue cada red la
# ventana, contra cómo sigue el libro. El selector sí
# lleva siempre todas las del problema, también las que la red seleccionada no
# tiene, y entonces la vista dice por qué está vacía.
VISTAS_DEL_PROBLEMA = {
    "suma": (VISTA_MATRIZ, VISTA_ESTADO, VISTA_COMPUERTAS, VISTA_ESPECTRO),
    "parentesis": (VISTA_MATRIZ, VISTA_ESTADO, VISTA_COMPUERTAS,
                   VISTA_ESPECTRO, VISTA_PROFUNDIDAD),
    "manchas": (VISTA_MATRIZ, VISTA_ESTADO, VISTA_COMPUERTAS, VISTA_ESPECTRO,
                VISTA_PREDICCION),
    "texto": (VISTA_MATRIZ, VISTA_ESTADO, VISTA_COMPUERTAS, VISTA_ESPECTRO,
              VISTA_GENERADO),
}
# Las compuertas que cada celda tiene (spec §7.3). La LSTM, la de entrada y la
# de olvido; la GRU, la de reinicio y la de actualización. La RNN simple no
# tiene ninguna, y entonces la vista no existe.
ETIQUETAS_COMPUERTA = {"entrada": "compuerta de entrada",
                       "olvido": "compuerta de olvido",
                       "reinicio": "compuerta de reinicio",
                       "actualizacion": "compuerta de actualización"}

TITULO_VISTA_ESTADO = ("¿Cómo cambia cada unidad a lo largo de la muestra? · "
                       "{estado}")
TITULO_VISTA_COMPUERTAS = ("¿Cuánto abre cada compuerta en cada paso? · {red} · "
                           "época {epoca}")
# Lo que se escribe cuando la red seleccionada no tiene compuertas.
TEXTO_VISTA_SIN_COMPUERTAS = "{etiqueta} no tiene compuertas"
TEXTO_VISTA_SIN_EPOCA = "sin épocas todavía"
TEXTO_EJES_UNIDADES = "columnas: paso (t)   ·   filas: una por unidad"

# ── La quinta vista: la profundidad leída (spec §5.2) ───────────────────────
# Solo en los paréntesis. Una curva por red con la profundidad que su sonda
# lineal lee en el estado, paso a paso, y encima de todas la profundidad real de
# la muestra. Es la única vista que dibuja TODAS las redes aunque viva en el
# selector de vistas, que en lo demás es de la red seleccionada: sigue la regla
# de §5 de que lo que es curva se dibuja para todas (D152).
#
# Cuántas cadenas del lote de sonda ajustan la lectura, y las demás miden su R².
# La mitad de las sesenta y cuatro: con L=80 son 2 560 pasos de ajuste para
# ciento veintiocho coeficientes en la red más grande del módulo Unidades, veinte
# observaciones por coeficiente, y quedan otras 2 560 para medir.
N_AJUSTE_PROFUNDIDAD = 32
TITULO_VISTA_PROFUNDIDAD = ("¿Se puede recuperar del estado la profundidad de "
                            "los paréntesis? · {estado}")
# El mismo título cuando no todas las redes leen del mismo estado, que pasa
# con el selector en la celda y alguna red que no tiene celda: el estado deja
# de caber en el título común y lo dice la entrada de cada red en la leyenda.
TITULO_VISTA_PROFUNDIDAD_MEZCLA = ("¿Se puede recuperar del estado la "
                                   "profundidad de los paréntesis?")
TEXTO_EJES_PROFUNDIDAD = ("horizontal: paso (t)   ·   vertical: paréntesis "
                          "abiertos")
# La leyenda de esta vista: la profundidad real primero y después cada red con
# su R². El R² es de las cadenas que no ajustaron la lectura, y eso lo dice el
# rótulo de la leyenda una sola vez y no red por red.
TEXTO_PROFUNDIDAD_REAL = "profundidad real"
TEXTO_R2_LEYENDA = "{etiqueta} R²={r2:.2f}"
TEXTO_R2_SIN_DATO = "{etiqueta} R²=-"
# La misma leyenda cuando los nombres de las redes no caben en una fila, que es
# lo que pasa con cuatro redes en la ventana mínima: queda el R² en el color de
# su red, que es el que esa red lleva en su mapa, en su curva y en su casilla.
TEXTO_PROFUNDIDAD_REAL_BREVE = "real"
TEXTO_R2_BREVE = "R²={r2:.2f}"
TEXTO_R2_BREVE_SIN_DATO = "R²=-"
TEXTO_PROFUNDIDAD_SIN_SONDA = "sin épocas todavía"
# El negro de la profundidad real, sobre el fondo claro de las gráficas. No es
# `COLOR_TEXTO`, que es el gris oscuro de las letras: esta curva es la referencia
# contra la que se miran las demás y va más negra que cualquier texto, para que
# se distinga de los rótulos que la rodean.
COLOR_PROFUNDIDAD_REAL = (20, 20, 20, 255)
GROSOR_PROFUNDIDAD_REAL = 2.0
# Cuántos paréntesis de margen deja el eje vertical por arriba y por abajo de la
# profundidad real de la muestra. Dos: con cero, la cima de la cadena y su suelo
# caen justo en los bordes del área y la curva negra se confunde con el marco.
MARGEN_PROFUNDIDAD = 2
# De qué época son las lecturas, al pie de la vista y a la derecha. Es el rótulo
# de época que D78 pide, y aquí es uno solo y no uno por red: las lecturas salen
# todas del mismo paquete, que es de una época, y de una red que divergió no hay
# ninguna, lo que su entrada de la leyenda dice.
TEXTO_ROTULO_EPOCA_VISTA = "época {epoca}"

# ── La vista de la predicción (spec §5.3) ───────────────────────────────────
# Solo en las manchas. La serie real del tramo de prueba en negro y lo que
# predice cada red en su color, mes a mes y con eje de fechas, en número de
# manchas y no en la escala normalizada con que entrenan. Dibuja todas las
# redes, como la de la profundidad (D160), y su pie nombra la fuente de los
# datos, que la licencia de SILSO pide citar (D161).
TITULO_VISTA_PREDICCION = ("¿Sigue la predicción al ciclo en los años que la "
                           "red no vio?")
TEXTO_SERIE_REAL = "serie real"
TEXTO_SERIE_REAL_BREVE = "real"
TEXTO_PREDICCION_SIN_DATO = "sin épocas todavía"
TEXTO_FUENTE_MANCHAS = "datos: WDC-SILSO, Royal Observatory of Belgium"
# El eje vertical lo fija la serie real: de cero a su máximo por este factor.
# Lo que una red predice fuera se recorta, y por arriba lleva su triángulo en el
# borde, como en el panel de curvas.
FACTOR_TECHO_PREDICCION = 1.05

# ── La vista del texto generado (spec §5.4) ─────────────────────────────────
# Solo en el texto. Cada red lee la ventana de la muestra elegida y sigue
# escribiendo, sorteando cada carácter de la distribución que da (D166). Con
# temperatura uno, porque es la distribución que mide la pérdida en bits: con
# otra, la muestra y la curva hablarían de cosas distintas. Con la misma semilla
# de sorteo en cada época y en cada red, para que lo que cambia de una época a
# otra sea la red y no el sorteo. Dibuja todas las redes y, encima, cómo sigue
# de verdad el libro.
LARGO_GENERADO = 120
TEMPERATURA_GENERADO = 1.0
SEMILLA_GENERADO = 0
TITULO_VISTA_GENERADO = ("¿Qué escribe la red al seguir el libro? · "
                         "{largo} caracteres · temperatura {temperatura:g}")
TEXTO_EL_LIBRO = "el libro"
TEXTO_GENERADO_SIN_DATO = "sin épocas todavía"
TEXTO_GENERADO_DIVERGIO = "divergió: sin texto"
# Hueco entre el nombre y su texto, en caracteres, y entre dos muestras, en
# píxeles.
HUECO_NOMBRE_GENERADO = 2
HUECO_ENTRE_GENERADOS = 3
# Lo que la última muestra deja libre hasta el fondo de la lista de dibujo.
MARGEN_FONDO_GENERADO = 2

# Los símbolos del vocabulario que la fuente por omisión de Dear PyGui no
# dibuja, que llega hasta el final del latín-1 y nada más: el salto de línea se
# escribe ¶, y la raya del diálogo, que saldría como una interrogación, se
# escribe con dos guiones. Todo lo demás del vocabulario cae en el latín-1
# imprimible y se dibuja tal cual; lo comprueba `experimentos/verificar_texto.py`.
SUSTITUCIONES_TEXTO = {"\n": "¶", "\u2014": "--"}
# En la línea de la muestra un carácter suelto no se ve si es un espacio, así
# que ahí el espacio se escribe con su nombre.
NOMBRE_ESPACIO = "espacio"
# Cuántos caracteres del final de la ventana dice la línea de la muestra.
CARACTERES_VENTANA_MUESTRA = 30
# Cada cuántos años puede ir una marca del eje de fechas; se usa el menor que
# deje hueco entre dos rótulos.
PASOS_ANIOS_PREDICCION = (1, 2, 5, 10, 20)

# ── La vista de los eigenvalores ────────────────────────────────────────────
# La cuarta vista de la red SELECCIONADA: dos planos complejos, uno con los
# pesos de la época cero y otro con los de la época actual (spec §7.4). En cada
# uno van los eigenvalores de su matriz recurrente, el círculo unitario y un
# círculo punteado de radio igual a su mayor valor singular. Bajó del panel del
# resumen, donde estaba por D64, al panel 1 con las demás vistas (D92).
#
# Es la única vista que no tiene el paso en horizontal, así que es la única que
# no alinea nada con los mapas: sus dos ejes son las dos partes de un número
# complejo. De ahí que tenga sus propios cuatro márgenes en lugar de los del
# panel, y que sean pequeños: lo que va dentro de cada plano es su nombre y su
# época, y lo que va fuera es la columna de las cifras, a la derecha.
#
# Existe solo si la red seleccionada tiene una sola matriz recurrente, que es
# el caso de la RNN simple. La LSTM y la GRU apilan varias —cuatro y tres
# compuertas—, y ninguna de ellas gobierna sola lo que la red conserva, así que
# con una de las dos seleccionada la vista no existe y lo dice (D65).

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

# Márgenes del área de los dos planos. Las cifras no van debajo de los planos
# sino a su derecha, en una columna, y la leyenda va en lo alto de esa columna:
# en esta vista lo escaso es el alto y lo que sobra es el ancho, y con las cuatro
# filas de texto debajo el plano se quedaba en 82 píxeles de lado —el círculo
# unitario en 24 de radio, con la nube de la RNN por defecto ocupando 14 de
# ellos— y no se leía.
MARGEN_IZQ_ESPECTRO = 8
MARGEN_DER_ESPECTRO = 8
MARGEN_SUP_ESPECTRO = 4
# El renglón del título del espectro, encima de los dos planos, con la pregunta
# que la vista responde (D174). Su alto lo pierden los planos; si con él no
# caben, la vista dibuja solo la columna de las cifras (D108).
ALTO_TITULO_ESPECTRO = 14
TITULO_VISTA_ESPECTRO = ("¿Cómo cambió el espectro de la matriz recurrente "
                         "desde la época 0?")
MARGEN_INF_ESPECTRO = 4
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
TEXTO_VISTA_SIN_ESPECTRO = "sin épocas todavía"
TEXTO_VISTA_SIN_SITIO = "la ventana es demasiado baja para los dos planos"
# Lo que escribe una vista del panel 1 que no cabe ni sin la fila de los
# paréntesis, en lugar de quedarse en blanco: una vista vacía se lee como una
# falla del programa y el aviso de la consola no lo ve nadie (D177).
TEXTO_VISTA_NO_CABE = "agranda la ventana para ver esta vista"
# Qué se escribe cuando la red seleccionada no tiene una sola matriz
# recurrente. Se dice y no se deja el hueco en blanco: callar se leería como
# que la vista está rota (D65).
TEXTO_VISTA_SIN_MATRIZ_UNICA = (
    "{etiqueta} apila varias matrices recurrentes: no hay espectro")
# El rótulo de cada plano, dentro de él: de qué época son los pesos.
TEXTO_PLANO_EPOCA_CERO = "época 0"
TEXTO_PLANO_EPOCA_ACTUAL = "época {epoca}"

# ── La muestra con que arrancan las vistas ─────────────────────────────────
# La media de la suma de dos uniformes en [0, 1], que es lo que predice una red
# que no aprendió nada, y cuánto tiene que alejarse de ella la suma de una
# muestra para que valga como caso de arranque.
#
# Por qué no se arranca en la muestra cero. En la corrida de Miguel con T=100 y
# semilla 42, la muestra cero suma 0.9992, casi la media, y la RNN simple —que
# no aprendió y predice cerca de la media— acertaba con 1.058: la pantalla
# enseñaba a todas las redes dando el resultado bueno por razones distintas. Con
# la regla, la muestra de arranque es una en la que predecir la media se ve
# mal. La cumple una de cada cuatro muestras del conjunto de prueba —el 25.1 %
# con la semilla 42 y el 24.8 % con la 0—, aunque del lote de sonda, que son
# las primeras 64, solo 9 y 10.
MEDIA_SUMA = 1.0
DISTANCIA_MUESTRA_INICIAL = 0.5

# Ancho del selector de las cuatro vistas de la red seleccionada. Con 150 px el
# nombre más largo se cortaba y se leía "compuertas de la L".
ANCHO_SELECTOR_VISTA = 210

# ── La tabla del panel de resumen ───────────────────────────────────────────
# Una fila por red y una columna por cifra, no al revés. Con dos redes las dos
# disposiciones cabían; con ocho, una columna por red no cabe en el ancho del
# panel, que es el 40 % de la ventana.
#
# Las columnas se alinean contando caracteres y no con espaciadores, porque la
# fuente por omisión de Dear PyGui es de paso fijo: cada carácter mide
# ANCHO_CHAR_ROTULO píxeles, así que una fila rellenada a un ancho fijo cae
# exactamente bajo su rótulo. Los anchos son los de la cifra más larga que cada
# columna puede llevar.
#
# Las seis columnas de §8.6 y, delante de todas, dos caracteres para la marca de
# la red seleccionada: "pasa" es cuántos números cruzan de un paso al siguiente
# —las unidades, el doble en la LSTM— y "factor" es por cuánto se multiplica la
# señal de error al retroceder un paso. Las dos faltaban y no por una decisión:
# §2 las pide como las consecuencias del valor que el alumno tiene que ver.
#
# Los sesenta y un caracteres de la suma de los anchos son 427 píxeles, y la
# fila empieza a ocho del borde de un panel que mide 438 por dentro en la
# ventana mínima: quedan tres de margen. Por eso cada ancho es el de su cifra
# más larga: el nombre cabe "128 unidades" en doce y "no aprendió" ocupa los
# once de su columna.
#
# Cada ancho es además uno más que su rótulo, y eso no es holgura: un rótulo que
# llena su columna queda pegado al de la columna siguiente, porque todos van
# alineados a la derecha. Con "s/época" en siete se leía "factors/época". El
# carácter que hacía falta sale del conteo de parámetros, que va sin la coma de
# los miles: con cuatro o cinco dígitos se lee igual, y ninguna red de esta
# versión pasa de cinco.
#
# Y lo mismo vale para lo que la columna escribe, no solo para su rótulo: con
# "aprendió" en once, que es justo lo que mide "no aprendió", la fila decía
# "0.1673no aprendió". Ese carácter sale del factor por paso, cuyo rótulo mide
# seis y cuyo valor, "×0.58", cinco; la suma de los anchos no cambia, que es lo
# que tiene que seguir cabiendo en el ancho del panel. Que el hueco esté no
# depende de haber acertado con estos números: lo deja `ui._fila_de_columnas`
# en toda columna alineada a la derecha.
ANCHOS_TABLA_PANEL4 = (2, 12, 9, 12, 6, 5, 7, 8)
ROTULOS_TABLA_PANEL4 = ("", "", "prueba", "aprendió", "par.", "pasa",
                        "factor", "s/época")
# En los paréntesis la columna de prueba da el ACIERTO y no la pérdida, porque
# es la cifra del criterio de "aprendió" y la que el alumno compara con el
# umbral, y entra una columna más con el acierto en cadenas del doble de largo,
# que es el número de la lección de generalización (D151, spec §5.2).
#
# Las dos columnas caben sin ensanchar el panel porque las nueve suman los
# mismos 61 caracteres que las ocho de la suma, que es lo que el panel tiene en
# la ventana mínima: el acierto ocupa menos que una pérdida de cuatro decimales,
# y de "factor", "s/época" y "aprendió" se recortó el carácter que les sobraba
# —el valor más largo de cada una mide lo que ahora mide su columna—. El acierto
# en 2L va sin decimales y el de prueba con una: la caída al doblar la longitud
# es de diez a cuarenta y ocho puntos, así que ahí la décima no dice nada,
# mientras en el de prueba separa el 89.9 % del 90.1 %.
#
# Los rótulos son más cortos que los de la suma —"ac. L" en vez de "prueba",
# "fact." en vez de "factor"— porque las columnas van justas y todas se alinean
# a la derecha: un campo que midiera exactamente su columna se pegaría al de la
# izquierda, y la fila se leía "prueba %2L %" y "pasafactors/época". "ac. L" y
# "2L" se leen además como la pareja que son: el acierto con la longitud con que
# la red entrenó y el acierto con el doble.
#
# El hueco entre columnas no depende de acertar con estos números: lo garantiza
# `ui._fila_de_columnas`, que a las columnas alineadas a la derecha les deja
# siempre un carácter libre. Lo que estos anchos deciden es si un campo cabe
# entero o se corta, y eso lo comprueba la guarda de
# `ui._columnas_del_problema` contra los rótulos y contra los valores más
# largos de abajo. Cuidar solo los rótulos no bastaba: con "aprendió" en once,
# que es justo lo que mide "no aprendió", la fila decía "67%no aprendió".
ANCHOS_TABLA_PANEL4_PARENTESIS = (2, 12, 7, 5, 12, 6, 5, 6, 6)
ROTULOS_TABLA_PANEL4_PARENTESIS = ("", "", "ac. L", "2L", "aprendió",
                                   "par.", "pasa", "fact.", "s/ép.")
# El campo más largo que cada columna puede recibir, para la guarda. No son
# ejemplos: son los máximos de lo que cada columna escribe. El acierto llega a
# "100.0%"; la columna de "aprendió" escribe "no aprendió", que es su texto más
# largo, y con la marca de recaída "época 100!"; los parámetros no pasan de
# cinco dígitos en ninguna red de esta versión; el factor y el tiempo eligen
# sus decimales según el ancho que les queda (`ui._numero_en_ancho`), así que su
# máximo es el ancho mismo menos el hueco.
VALORES_MAS_LARGOS_TABLA_PANEL4 = ("» ", "128 unidades", "12.3456",
                                   "no aprendió", "67713", "128", "×12.34",
                                   "1234.56")
VALORES_MAS_LARGOS_TABLA_PANEL4_PARENTESIS = ("» ", "128 unidades", "100.0%",
                                              "100%", "no aprendió", "67713",
                                              "128", "×0.98", "123.5")
# Cómo se escribe cada uno de los dos aciertos de esa tabla. El signo va en cada
# número y no en el rótulo: en la columna del 2L el rótulo no tiene sitio para
# él, y una columna de números sueltos no dice de qué son.
TEXTO_ACIERTO_TABLA = "{acierto:.1f}%"
TEXTO_ACIERTO_DOBLE_TABLA = "{acierto:.0f}%"
# La marca de la red seleccionada delante de su fila, en la tabla del resumen y
# en su casilla del panel de controles. Son dos caracteres, el segundo un
# espacio, para que las columnas no se muevan al cambiar de red. La comilla
# angular está en el latín-1, que es hasta donde llega la fuente por omisión de
# Dear PyGui; una flecha o un triángulo saldrían como una interrogación.
MARCA_SELECCIONADA = "» "
MARCA_NO_SELECCIONADA = "  "
# El factor por paso en la tabla, solo la cifra: sobre qué pasos se ajustó lo
# dice la leyenda de la gráfica de la señal de error, que es donde se mira el
# ajuste.
TEXTO_FACTOR_TABLA = "×{factor:.2f}"

# El tiempo por época es de cada red y no del enjambre: el panel 4 lo da por red
# (spec §8.6) y es consecuencia del valor de cada una, como el número de
# parámetros. El bucle cronometra cada red por dentro de la época.
TEXTO_TIEMPO_EPOCA = "{tiempo} s"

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
# La marca de la recaída: una red que aprendió y cuya medida de la última época
# volvió al lado equivocado del umbral (D155). La época se conserva, porque
# aprender es algo que pasó en la corrida, y el signo dice que hoy no lo cumple.
# Es un signo y no una palabra porque la columna mide doce caracteres y "época
# 27" ya gasta ocho; la palabra la escribe la casilla del panel de controles,
# que no va en columnas, y las dos juntas lo explican. El signo de admiración no
# tiene ningún otro papel en el programa y está en el latín-1, que es hasta
# donde llega la fuente por omisión de Dear PyGui.
TEXTO_APRENDIO_RECAIDA = "época {epoca}!"
TEXTO_TODAVIA_NO = "todavía no"
TEXTO_NO_APRENDIO = "no aprendió"

# ── Los contadores del panel de resumen ─────────────────────────────────────
# Arriba de la tabla, los contadores de la suite con las palabras de TalleRNN
# (spec §8.6): cuántas redes aprendieron, cuántas divergieron, cuántas no
# aprendieron y de cuántas todavía no se puede decir, más cuál es la mejor.
#
# Los cuatro reparten las redes sin solaparse y sin dejar ninguna fuera, así que
# su suma es el número de redes y eso se puede mirar en pantalla: "aprendió" es
# haber bajado del umbral en alguna época (D60), "divergió" es lo que marcó el
# detector de divergencia, "no aprendió" es el veredicto de una corrida
# terminada y "todavía no" es el resto, que son las redes a las que les quedan
# épocas (D80).
#
# Los cuatro contadores van en un renglón y la mejor red en el siguiente: los
# cinco en el mismo medirían 100 caracteres, que son 700 píxeles, y el panel
# mide 428 en la ventana mínima. Los cuatro solos miden 54 caracteres, 378
# píxeles, con el separador corto; con el separador de las demás líneas del
# programa, que lleva tres espacios a cada lado, medirían 462 y no cabrían.
TEXTO_CONTADORES = ("aprendió {aprendio} · divergió {divergio} · "
                    "no aprendió {no_aprendio} · todavía no {todavia_no}")
TEXTO_MEJOR_RED = "mejor red: {etiqueta} con {perdida:.4f} de pérdida de prueba"
# En los paréntesis la mejor es la de mayor acierto y no la de menor entropía
# cruzada, porque el acierto es la cifra del criterio de "aprendió" de ese
# problema y la que la tabla y las casillas dan (D154).
TEXTO_MEJOR_RED_PARENTESIS = ("mejor red: {etiqueta} con {acierto:.1f}% de "
                              "acierto de prueba")
# En las manchas, la de menor error normalizado (D5), la cifra de la tabla.
TEXTO_MEJOR_RED_MANCHAS = ("mejor red: {etiqueta} con {medida:.4f} de error "
                           "normalizado")
# En el texto, la de menos bits por carácter en la prueba, la cifra de la tabla.
TEXTO_MEJOR_RED_TEXTO = ("mejor red: {etiqueta} con {bits:.4f} bits por "
                         "carácter")
TEXTO_MEJOR_RED_SIN_DATO = "mejor red: todavía no hay ninguna época"

# ── Las casillas del panel de controles ─────────────────────────────────────
# Una casilla por valor del módulo (spec §8.5). Cada una lleva, en este orden:
# la casilla con el nombre de su valor, el cuadro del color de su red, su
# pérdida de prueba de la última época y la marca de que aprendió o divergió.
#
# El cuadro del color es también el sitio donde se hace clic para seleccionar
# esa red: la casilla misma no puede serlo, porque su clic es el que marca y
# desmarca. Qué ancho tiene cada cosa está fijado para que las cuatro columnas
# caigan unas bajo otras, que es lo que permite comparar las pérdidas de un
# vistazo; el ancho del nombre es el del valor más largo de cualquier módulo de
# esta versión, "RNN simple" y "128 unidades".
# El ancho en caracteres al que se rellena el nombre del valor dentro de su
# casilla, sin contar los dos de la marca de la red seleccionada, que van
# delante. Es el del nombre más largo de cualquier módulo de esta versión, "128
# unidades", más uno de holgura: así el cuadro de color, la pérdida y la marca
# de todas las filas caen en la misma columna, y también al cambiar de módulo.
ANCHO_NOMBRE_CASILLA = 14
LADO_CUADRO_COLOR = 12
ALTO_LIENZO_CUADRO = 19     # el alto de un renglón de texto, para centrarlo
ANCHO_PERDIDA_CASILLA = 8   # "0.0074", "100.0%" y el guion de cuando no hay
# Las dos marcas de una casilla. Ni palomita ni cruz: la fuente por omisión de
# Dear PyGui llega hasta el final del latín-1 y ninguna de las dos está (A15).
TEXTO_MARCA_APRENDIO = "aprendió"
TEXTO_MARCA_DIVERGIO = "divergió"
# La tercera marca: la red aprendió en alguna época y su medida de ahora volvió
# al lado equivocado del umbral (D155). Aquí sí cabe la palabra, porque la
# casilla no va en columnas, y es la que explica el signo de la tabla.
TEXTO_MARCA_RECAIDA = "recayó"

# La línea de lo que queda fijo de la base, debajo de la del módulo. Dice lo que
# NO varía, que es lo que hace que la diferencia entre las redes se pueda
# atribuir al valor del módulo (spec §2).
TEXTO_BASE_FIJA = "Igual en todas: {texto}"

# Con qué se separan las partes de una línea que caracteriza algo en pantalla, y
# el único sitio por donde esa línea se puede partir en dos renglones: un número
# partido por dentro se lee como dos números.
SEPARADOR_PARTES = "   ·   "

# ── La escala de la vista del estado ────────────────────────────────────────
# El tope de la escala de color del estado, uno por estado y simétrico alrededor
# del cero porque la paleta pone el blanco ahí. Es fijo durante la corrida y
# común a todas las redes: antes seguía a los datos de cada época, así que el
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
