"""
estados.py — TalleRNN
El estado de la aplicación y sus transiciones, más los avisos temporales que se
pintan en pantalla. Es la única fuente de verdad sobre en qué situación está el
programa: `ui.py` y `main.py` lo consultan, y solo las funciones de transición
de aquí lo cambian.

Cuatro estados y por qué esos cuatro. En reposo no hay enjambre entrenando y
todo lo que lo regenera —problema, perilla, módulo, semilla y casillas— se puede
tocar. Entrenando hay un hilo avanzando épocas. Detenido es la pausa: el hilo
murió pero la corrida sigue a medias y se puede reanudar. Terminado es que
ninguna red sigue activa, porque agotaron las épocas o porque divergieron. No
hay estado de convergido: todas corren las épocas fijadas y una red atascada en
la línea base termina normal (spec §8.8).

Este archivo no importa `torch` ni `dearpygui`, y esa frontera cierra un modo de
fallo concreto: tocar Dear PyGui sin `create_context()` aborta el proceso con
SIGSEGV y sin traza, así que mientras este módulo no lo importe se puede ejercer
la máquina de estados sin abrir ventana. Las transiciones solo cambian estado;
quien pinta los controles es `ui.sincronizar_controles`, una vez por fotograma.
"""

import time

import config

# ── Los cuatro estados ───────────────────────────────────────────────────────
REPOSO     = "REPOSO"
ENTRENANDO = "ENTRENANDO"
DETENIDO   = "DETENIDO"
TERMINADO  = "TERMINADO"

# Qué dice el botón principal en cada estado. La etiqueta es también la que
# decide a qué transición despacha el clic, así que el botón no necesita saber
# nada más que el estado.
ETIQUETA_BOTON = {
    REPOSO:     "Entrenar enjambre",
    ENTRENANDO: "Detener",
    DETENIDO:   "Continuar",
    TERMINADO:  "Reiniciar",
}


class EstadoApp:
    """El estado global de la aplicación. No duplica nada del motor: las redes
    del enjambre, los datos y la configuración de la corrida viven en
    `app.motor`, y aquí solo está en qué situación está el programa y qué época
    lleva."""

    def __init__(self):
        self.estado = REPOSO
        self.epoca = 0
        self.aviso_texto = ""
        self.aviso_hasta = 0.0   # instante en que el aviso debe desaparecer

        # Vigencia del canal visual. Entero que crece y que viaja dentro de la
        # clave de cada petición al hilo visual. Cuando el enjambre deja de ser
        # el que lo originó —al reiniciar o al cambiar perilla, módulo, semilla,
        # problema o casillas—, este número cambia y los paquetes que venían en
        # camino dejan de coincidir con la clave vigente, así que se descartan
        # sin mirarlos. La red seleccionada NO entra aquí: cambiarla no
        # invalida el enjambre, solo pide una cosa más (spec §10). Se compara solo por igualdad: no hay orden que interpretar
        # ni aritmética que pueda desbordar.
        self.token_visual = 0


# Instancia única; los demás módulos importan `estados` y leen `estados.app`.
app = EstadoApp()


# ── Transiciones ─────────────────────────────────────────────────────────────
# Cada una comprueba de qué estado se puede venir, así que una llamada fuera de
# lugar no hace nada en lugar de dejar el programa en una combinación imposible
# —entrenando sin hilo, o detenido con un hilo vivo.

def transicionar(nuevo: str) -> None:
    """Cambia el estado y lo dice en la consola. Una transición al mismo estado
    no se imprime: reiniciar desde el reposo es una de ellas, y una línea que
    dice "reposo → reposo" es ruido que hace dudar de las que sí informan."""
    anterior = app.estado
    app.estado = nuevo
    if anterior != nuevo:
        print(f"[estado] {anterior} → {nuevo}")


def en_estado(*cuales) -> bool:
    return app.estado in cuales


def en_reposo() -> bool:
    """¿Se pueden tocar el problema, la perilla, el módulo, la semilla y las
    casillas?

    Solo en reposo, y esa es la frontera del proyecto: todos regeneran los datos
    o el enjambre, y hacerlo a media corrida tiraría lo que el alumno está
    mirando. Terminado no cuenta como reposo aunque no haya hilo vivo: el
    enjambre terminado conserva sus números en pantalla, y para cambiar de
    corrida se pulsa Reiniciar, que es lo que el botón principal ofrece ahí."""
    return app.estado == REPOSO


def iniciar():
    """Reposo → entrenando."""
    if en_estado(REPOSO):
        transicionar(ENTRENANDO)


def detener():
    """Entrenando → detenido."""
    if en_estado(ENTRENANDO):
        transicionar(DETENIDO)


def reanudar():
    """Detenido → entrenando."""
    if en_estado(DETENIDO):
        transicionar(ENTRENANDO)


def terminar():
    """Entrenando → terminado. Lo dispara el hilo de entrenamiento cuando
    ninguna red sigue activa, y el camino es el evento que el hilo publica en su
    cola: el hilo no cambia estado por sí mismo."""
    if en_estado(ENTRENANDO):
        transicionar(TERMINADO)


def reiniciar():
    """Cualquier estado → reposo, con la época a cero.

    Pone el canal visual en una vigencia nueva, porque todo lo que viajara por
    él pertenece a un enjambre que ya no es el que hay: un paquete de la época
    siete aplicado después de reiniciar dibujaría un gradiente de una corrida
    que ya no existe."""
    app.epoca = 0
    app.token_visual += 1
    transicionar(REPOSO)


# ── Avisos temporales ────────────────────────────────────────────────────────

def avisar(texto: str) -> None:
    """Registra un aviso sin pintarlo: lo pinta `ui.sincronizar_aviso` en el
    fotograma siguiente.

    `aviso_hasta` se queda en cero, que aquí significa pendiente de mostrar y no
    caducado: el reloj lo arranca `actualizar_aviso` cuando el bucle de dibujo
    ve el aviso por primera vez. Sin eso, un aviso emitido mientras el bucle
    está bloqueado —cargando los datos de un problema, por ejemplo— gastaría su
    tiempo de pantalla sin haberse dibujado nunca."""
    app.aviso_texto = texto
    app.aviso_hasta = 0.0


def actualizar_aviso() -> None:
    """El reloj del aviso, una vez por fotograma. Lógica pura, sin Dear PyGui."""
    if app.aviso_texto and app.aviso_hasta == 0.0:
        app.aviso_hasta = time.time() + config.DURACION_NOTIF_S
    elif app.aviso_hasta > 0.0 and time.time() > app.aviso_hasta:
        app.aviso_texto = ""
        app.aviso_hasta = 0.0


# Los avisos del programa. Sin el carácter único de puntos suspensivos: no
# consta que esté en la fuente de la ventana, y un aviso que se dibuja una vez
# es el peor sitio para descubrir que sale un cuadrado (I17 de TalleCNN).
MSG_CAMBIO_IGNORADO = "Solo se puede cambiar en reposo"
MSG_PREPARANDO      = "Preparando los datos..."
MSG_HILO_OCUPADO    = "El hilo de entrenamiento sigue activo"
MSG_ERROR_HILO      = "Error en el entrenamiento · ver consola"
MSG_VISUAL_DETENIDA = "El hilo visual no está vivo · ver consola"
MSG_DIVERGIO        = "{etiqueta}: {motivo}"
MSG_TODAS_DIVERGEN  = "Todas las redes divergieron"
MSG_EPOCAS_AGOTADAS  = "Épocas agotadas"
MSG_MATRIZ_ENTRENANDO = "La matriz se calcula con el enjambre detenido"
MSG_CALCULANDO_MATRIZ = "Calculando la matriz de memoria..."
# Los dos rechazos de las casillas. El mínimo es dos redes, porque con una no
# hay nada que comparar; el máximo es lo que cabe en el dispositivo (D83).
MSG_MINIMO_REDES    = "Mínimo dos redes marcadas"
MSG_MAXIMO_REDES    = "Máximo {tope} redes en {dispositivo}"
