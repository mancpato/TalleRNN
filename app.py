"""
app.py — TalleRNN
La orquestación entre la interfaz y lo que calcula. Posee el estado del motor
—el problema, la perilla, el módulo, la semilla y el par de redes que entrena—,
lanza y para los dos hilos, y traduce lo que llega de ellos en cambios de
estado y en avisos.

La dirección de las dependencias es una sola: `ui` llama a `app`, `app` llama a
`estados`, y nunca al revés. `app` importa además `visualizador`, y esa
dirección también es de una vía: el hilo visual no importa nada de aquí, y quien
le ensambla las peticiones es este archivo y el hilo de entrenamiento.

Los dos hilos y lo que cada uno puede tocar. El de entrenamiento avanza épocas
del par y escribe solo en el par y en las dos colas: nunca toca Dear PyGui ni
el estado de la aplicación, así que ninguna transición de estado nace dentro de
él. Lo que publica son eventos, y quien los convierte en transiciones es
`procesar_eventos`, en el hilo del bucle de dibujo. El visual trabaja solo con
la copia de los pesos que el de entrenamiento le manda al cerrar cada época, y
nunca toca las redes que entrenan.

Por qué la petición visual la publica el hilo de entrenamiento y no el
principal. Porque la copia de los pesos de una época la crea ese hilo, y
mandarla en el momento de crearla evita que el principal tenga que leer la
lista de copias del par mientras el otro le añade elementos. El hilo lleva el
token de vigencia en una copia local tomada antes de arrancar: el token solo
cambia en reposo, cuando no hay hilo vivo, así que la copia local es siempre la
vigente.
"""

import argparse
import queue
import random
import statistics
import threading
import time
import traceback

import config
import datos
import entrenamiento
import espectro
import estados
import memoria
import modelos
import sonda
import visualizador


class EstadoMotor:
    """El estado del motor: la configuración de la corrida y el par que
    entrena. No duplica lo que ya vive en `estados.app` —el estado, la época y
    la vigencia visual se leen de allí."""

    def __init__(self):
        self.problema = config.PROBLEMA_DEFECTO
        self.perilla = config.PERILLA_DEFECTO[config.PROBLEMA_DEFECTO]
        self.modulo = config.MODULO_DEFECTO
        self.semilla = config.SEMILLA_DEFECTO
        self.dispositivo = config.DISPOSITIVO_POR_OMISION
        # El nombre de la tarjeta, para que la barra global pueda decirlo. Vacío
        # mientras el dispositivo sea la CPU.
        self.nombre_dispositivo = ""

        # El par de `entrenamiento.py`: las dos redes con sus datos y sus
        # optimizadores. Lo crea `cargar_par` y lo avanza el hilo de
        # entrenamiento.
        self.par = None

        # El lote de sonda del problema, ya en la CPU: las primeras 64 muestras
        # del conjunto de prueba. Se prepara una vez por par y viaja en cada
        # petición visual. En la CPU porque la sonda se calcula allí aunque el
        # entrenamiento vaya en la GPU (D19).
        self.lote_sonda = None

        # Las cifras de cada época de cada red, como una lista por red en el
        # orden del par. Las escribe el drenaje de la cola con lo que llega del
        # hilo de entrenamiento, así que la interfaz lee de aquí y no del par:
        # el historial del par lo está escribiendo el otro hilo, y leerlo
        # mientras crece obligaría a congelar su longitud en cada repintado.
        self.series = [[], []]

        # Qué red divergió, cuándo y por qué: {índice: (época, motivo)}. Lo
        # escribe el mismo drenaje, por el mismo motivo.
        self.divergencias = {}

        # Lo que la interfaz necesita del par y no cambia durante la corrida: se
        # copia al crear el par y así el dibujo no tiene que tocarlo. Las
        # etiquetas son los nombres de las dos redes según el módulo; los
        # recortes, si cada una recorta el gradiente y con qué umbral; las
        # referencias, los valores de las rectas horizontales del panel con su
        # rótulo.
        # La matriz de memoria que se está mirando, o None. Es un PaqueteMatriz
        # tal como vino del hilo visual, con las matrices de las dos redes y de
        # los dos estados de la LSTM, y dice de qué época son los pesos con que
        # se calculó. Se borra al rehacer el par: una matriz de la corrida
        # anterior dibujaría una red que ya no existe.
        self.matriz = None
        # El último paquete de la sonda que llegó, entero: trae el estado y las
        # compuertas de la muestra, sus marcas, el objetivo y lo que cada red
        # predice. Es lo que el panel de una muestra dibuja en vivo, y vive
        # aparte de `filas_sonda` porque de aquello solo se guarda la sonda, que
        # es lo que el mapa acumula época a época.
        self.paquete = None
        # Qué muestra del lote de sonda se mira, y si hay un cálculo en marcha.
        self.muestra = 0
        self.matriz_pedida = False

        self.etiquetas = ("", "")
        # Los parámetros de cada red y los segundos que tardó cada época del
        # PAR, para el panel de resumen. El tiempo es uno y no dos: el bucle
        # entrena las dos redes una tras otra dentro de la misma época y no las
        # cronometra por dentro, así que lo que se mide es la época del par.
        # Antes se repartía entre las dos redes y la tabla lo escribía en las
        # dos columnas, donde se leía como el tiempo de cada una.
        self.parametros = (0, 0)
        self.tiempos = []

        # El espectro de la matriz recurrente de cada red: el de la época cero,
        # que se queda fijo, y el último que llegó con su época. Son listas de
        # dos, una entrada por red, con (época, espectro) o None.
        #
        # Por qué se guarda aparte y no se lee del paquete de la época. De la
        # época en que una red diverge no se guarda copia de los pesos (D12),
        # así que esa red no viene en el paquete y su espectro actual tiene que
        # seguir siendo el de su última época válida; leyéndolo del último
        # paquete, el plano de la red que divergió se quedaría vacío.
        self.espectros = [None, None]
        self.espectros_cero = [None, None]
        self.recortes = ((False, 0.0), (False, 0.0))
        self.referencias = ()
        self.linea_base = 0.0
        self.epocas_max = 0
        self.perilla_cargada = 0

        # Las filas del mapa del gradiente que ya se han calculado,
        # {época: tupla de ResultadoRed}. Todavía no se dibujan; es lo que la
        # Etapa 4 convierte en los dos mapas de calor.
        self.filas_sonda = {}

        # El cambio de configuración que el alumno pidió y que todavía no se ha
        # aplicado, como (campo, valor), o None. Lo anota la petición y lo
        # consume `procesar_cambio` al principio del fotograma siguiente, con el
        # aviso ya dibujado en medio: rehacer el par bloquea el bucle, y el
        # alumno tiene que ver por qué. No es una segunda fuente de verdad sobre
        # la configuración vigente; vuelve a None en cuanto se atiende.
        self.pendiente = None

        self.hilo = None
        self.evento_parada = None


motor = EstadoMotor()

# El canal del hilo de entrenamiento al principal. Sin límite: son dos o tres
# eventos por época y el bucle de dibujo lo vacía entero en cada fotograma.
cola_eventos = queue.Queue()

# La clave de la última petición visual publicada, para no publicar dos veces la
# misma época, y la cuenta de los paquetes que llegaron de un par que ya no era
# el vigente. Lo segundo no se avisa: pasa justo después de que el alumno
# reinicie o cambie la perilla, y se cura solo; avisar ahí enseñaría a ignorar
# los avisos. Se imprime al cerrar.
_ultima_clave_publicada = None
_paquetes_superados = 0

# El aviso de hilo visual muerto se da una sola vez; sin esta bandera saldría
# en cada fotograma.
_aviso_visual_muerto = False


# ── El par ───────────────────────────────────────────────────────────────────

def cargar_par(entre_fases=None) -> None:
    """Rehace el par con la configuración vigente del motor y deja el programa
    en reposo, con la fila de la época cero pedida al hilo visual.

    `entre_fases` dibuja un fotograma entre fase y fase. Hace falta porque esto
    corre en el hilo del bucle de dibujo y lo bloquea: generar los datos y
    construir las redes tarda, y el gestor de ventanas da la ventana por colgada
    si no contesta durante unos segundos (I36 de TalleCNN). Solo dibuja: no
    ejecuta los clics que el alumno haya hecho mientras tanto, que se quedan en
    la cola y corren cuando esto termina, porque uno de ellos podría volver a
    rehacer el par a media carga.

    La fila de la época cero se pide aquí y no en el hilo de entrenamiento: es
    la sonda con los pesos de antes de entrenar, y es lo que separa lo que
    produce la arquitectura recién inicializada de lo que produce el
    entrenamiento (spec §5)."""
    global _ultima_clave_publicada

    if motor.hilo is not None and motor.hilo.is_alive():
        raise RuntimeError(
            "cargar_par con el hilo de entrenamiento vivo: el par se rehace "
            "solo en reposo, y quien lo garantiza son las barreras de las "
            "funciones de petición")

    # Lo que viajaba por el canal visual pertenece al par anterior. Se tira lo
    # que el hilo visual todavía no ha empezado, para que no se pase unos
    # segundos calculando filas de una corrida que ya no existe; lo que ya tenga
    # en la mano lo descarta `procesar_paquetes` al no coincidir la clave.
    estados.reiniciar()
    tiradas = visualizador.vaciar_peticiones()
    if tiradas:
        print(f"[visual] {tiradas} peticiones tiradas: son del par anterior")

    if entre_fases is not None:
        entre_fases()

    t0 = time.perf_counter()
    motor.par = entrenamiento.crear_par(
        motor.problema, motor.perilla, motor.modulo, motor.semilla,
        dispositivo=motor.dispositivo)
    t1 = time.perf_counter()

    if entre_fases is not None:
        entre_fases()

    # El lote de sonda se mueve a la CPU una sola vez, aquí: es fijo durante
    # toda la corrida y así el hilo de entrenamiento no lo mueve en cada época.
    entrada, objetivo = sonda.lote_de_sonda(motor.par.datos_problema,
                                            motor.problema)
    motor.lote_sonda = (entrada.to(visualizador.DISPOSITIVO_VISUAL),
                        objetivo.to(visualizador.DISPOSITIVO_VISUAL))
    motor.series = [[] for _ in motor.par.redes]
    motor.divergencias = {}
    motor.matriz = None
    motor.matriz_pedida = False
    motor.paquete = None
    motor.filas_sonda = {}
    motor.etiquetas = tuple(e.etiqueta for e in motor.par.redes)
    motor.parametros = tuple(modelos.contar_parametros(e.red)
                             for e in motor.par.redes)
    motor.tiempos = []
    motor.espectros = [None for _ in motor.par.redes]
    motor.espectros_cero = [None for _ in motor.par.redes]
    motor.muestra = _muestra_inicial(motor.lote_sonda[1])
    motor.recortes = tuple((e.recorta, e.umbral) for e in motor.par.redes)
    motor.referencias = _referencias_del_problema()
    motor.linea_base = motor.par.linea_base_perdida
    motor.epocas_max = motor.par.epocas_max
    # La perilla con que se construyó el par, que es el número de pasos de la
    # secuencia y por tanto el ancho del mapa de gradiente. Se copia aquí y no
    # se lee de `motor.perilla`, que es la que el alumno tiene elegida: entre
    # que la cambia y que el par se rehace pasa un fotograma, y el mapa dibujado
    # con un ancho que no es el de sus datos los desplazaría.
    motor.perilla_cargada = motor.perilla
    _ultima_clave_publicada = None

    print(f"[par] {motor.problema} · {config.NOMBRE_PERILLA[motor.problema]}="
          f"{motor.perilla} · módulo {motor.modulo} · semilla {motor.semilla} "
          f"· {motor.dispositivo} · {t1 - t0:.2f} s")
    for estado in motor.par.redes:
        print(f"      {estado.etiqueta}: {estado.red.unidades} unidades, "
              f"{modelos.contar_parametros(estado.red)} parámetros")

    _publicar_peticion(0, estados.app.token_visual)


def _referencias_del_problema() -> tuple:
    """Las rectas horizontales que el panel de curvas dibuja sobre la pérdida,
    como pares (valor, rótulo), para el problema y la perilla vigentes.

    En la suma son dos. La primera es la línea base de la especificación: el
    error de predecir siempre la media, 1/6, que no depende de T. La segunda es
    el error de una red que suma los números sin mirar las marcas, que sí
    depende de T y se recalcula al cambiar la perilla; es la meseta en la que se
    queda una red que aprendió a sumar pero no a seleccionar, y en la corrida de
    Miguel con T=10 y semilla 556 las dos redes se pararon ahí antes de bajar
    (D33).

    Los otros tres problemas entran con sus paneles, cada uno en su subtarea; de
    momento devuelven solo su línea base, que es la que el par ya calcula."""
    if motor.problema == "suma":
        return ((motor.par.linea_base_perdida, config.TEXTO_LINEA_BASE_SUMA),
                (datos.linea_base_suma_sin_marcas(motor.perilla),
                 config.TEXTO_LINEA_SIN_MARCAS))
    return ((motor.par.linea_base_perdida, ""),)


def _muestra_inicial(objetivo) -> int:
    """Con qué muestra del lote de sonda arranca el panel de una muestra.

    La primera cuya suma se aleje de la media en más de
    `config.DISTANCIA_MUESTRA_INICIAL`, y la muestra cero si ninguna lo hace.

    Por qué no la cero. La red que no aprendió predice cerca de la media, así
    que en una muestra que suma casi la media acierta: en la corrida de Miguel
    con T=100 y semilla 42 la muestra cero suma 0.9992 y la RNN simple, que no
    había aprendido nada, respondía 1.058. El panel enseñaba a las dos redes
    dando casi el resultado bueno y la diferencia que tiene que enseñar no se
    veía. Con la regla, el panel arranca en un caso donde predecir la media se
    ve mal. La cumple una de cada cuatro muestras del conjunto de prueba —el
    25.1 % con la semilla 42 y el 24.8 % con la 0—, aunque del lote de sonda,
    que son las primeras 64, solo 9 y 10.

    Vale para la suma, que es el problema que hay. Los otros tres entran con sus
    paneles y cada uno decidirá qué muestra le sirve de arranque; hasta entonces
    arrancan en la cero, que es lo que hacía esto antes de existir."""
    if motor.problema != "suma" or objetivo is None or objetivo.dim() != 1:
        return 0
    for indice in range(objetivo.shape[0]):
        if abs(float(objetivo[indice]) - config.MEDIA_SUMA) > \
                config.DISTANCIA_MUESTRA_INICIAL:
            return indice
    return 0


def arrancar(entre_fases=None) -> None:
    """La secuencia de arranque, con la ventana ya visible: levanta el hilo
    visual y carga el primer par."""
    visualizador.arrancar_hilo()
    cargar_par(entre_fases=entre_fases)


# ── Lo que el alumno pide desde la barra global ──────────────────────────────
# Las cuatro peticiones solo anotan y avisan: ninguna rehace el par. Un callback
# que tardara segundos congelaría la ventana desde dentro del propio fotograma,
# sin haber llegado a dibujar el aviso de que está trabajando.

def _pedir(campo: str, valor) -> None:
    """Anota un cambio de configuración para el fotograma siguiente.

    La barrera de estado está aquí y no en que el control esté deshabilitado:
    Dear PyGui no bloquea la interacción de un control deshabilitado, el control
    sigue respondiendo (I27 de TalleCNN), así que un clic puede llegar en
    cualquier estado. Lo que el clic dejara en el widget lo deshace la
    sincronización del fotograma siguiente, que lo repinta desde el motor."""
    if not estados.en_reposo():
        estados.avisar(estados.MSG_CAMBIO_IGNORADO)
        return
    if getattr(motor, campo) == valor:
        return
    motor.pendiente = (campo, valor)
    estados.avisar(estados.MSG_PREPARANDO)


def pedir_problema(nombre: str) -> None:
    if nombre not in config.PROBLEMAS_DISPONIBLES:
        raise ValueError(f"problema que no está en el control: {nombre!r}")
    _pedir("problema", nombre)


def pedir_perilla(valor: int) -> None:
    if valor not in config.PERILLAS[motor.problema]:
        raise ValueError(
            f"la perilla {valor} no es de las del control de "
            f"{motor.problema!r}: {config.PERILLAS[motor.problema]}")
    _pedir("perilla", valor)


def pedir_modulo(clave: str) -> None:
    if clave not in config.MODULOS:
        raise ValueError(f"módulo desconocido: {clave!r}")
    _pedir("modulo", clave)


def pedir_semilla() -> None:
    """El dado de la barra global: una semilla nueva al azar, distinta de la que
    hay. Se sortea con el azar de Python y no con el de PyTorch, para no mover
    el estado global que decide los pesos iniciales del par."""
    nueva = motor.semilla
    while nueva == motor.semilla:
        nueva = random.randint(config.SEMILLA_MIN, config.SEMILLA_MAX)
    _pedir("semilla", nueva)


def procesar_cambio(entre_fases=None) -> None:
    """Aplica el cambio de configuración que quedó anotado en el fotograma
    anterior, si hay alguno. La llama el bucle de dibujo lo primero, por delante
    incluso de ejecutar los clics: así el aviso de que se están preparando los
    datos ya está en pantalla cuando esto bloquea el bucle."""
    if motor.pendiente is None:
        return
    campo, valor = motor.pendiente
    motor.pendiente = None
    setattr(motor, campo, valor)
    # Cambiar de problema cambia la escala de la perilla: la que hubiera no
    # tiene por qué ser un valor del control del problema nuevo.
    if campo == "problema":
        motor.perilla = config.PERILLA_DEFECTO[valor]
    cargar_par(entre_fases=entre_fases)


# ── El hilo de entrenamiento ─────────────────────────────────────────────────

def _peticion(epoca: int) -> visualizador.PeticionVisual:
    """Ensambla la petición visual de una época: las copias de los pesos de las
    dos redes, ya en la CPU, con el lote de sonda.

    Una red que no tenga copia de esta época deja un hueco en `None`. Eso pasa
    en la época en que una red diverge, de la que no se guarda copia porque con
    pesos que no son finitos la sonda no da nada que dibujar (D12): esa red no
    tiene fila en esa época, que es distinto de que la fila haya fallado."""
    vocabulario = (len(motor.par.datos_problema.vocabulario)
                   if motor.problema == "texto" else 0)
    entradas = []
    for indice, estado in enumerate(motor.par.redes):
        if len(estado.copias) != epoca + 1:
            entradas.append(None)
            continue
        copia = {nombre: tensor.to(visualizador.DISPOSITIVO_VISUAL)
                 for nombre, tensor in estado.copias[epoca].items()}
        entradas.append(visualizador.EntradaRed(
            indice=indice, etiqueta=estado.etiqueta,
            tipo=estado.red.tipo, copia=copia, epoca=epoca))
    entrada, objetivo = motor.lote_sonda
    return visualizador.PeticionVisual(
        epoca=epoca, problema=motor.problema, redes=tuple(entradas),
        entrada=entrada, objetivo=objetivo, muestra=motor.muestra,
        tamanio_vocabulario=vocabulario)


def _publicar_peticion(epoca: int, token: int) -> None:
    """Publica la petición de una época con su clave. Una época se publica una
    sola vez: la clave es (token, época) y se compara contra la última, así que
    un segundo intento con la misma clave no llega a la cola."""
    global _ultima_clave_publicada
    clave = visualizador.ClaveVisual(token=token, epoca=epoca,
                                     muestra=motor.muestra)
    if clave == _ultima_clave_publicada:
        return
    _ultima_clave_publicada = clave
    visualizador.cola_peticiones.put((clave, _peticion(epoca)))


def pedir_matriz() -> bool:
    """Pide al hilo visual la matriz de memoria de la muestra elegida, con los
    pesos de la última época que tenga copia. Devuelve si la pidió.

    No se puede pedir mientras el par entrena, y la barrera está aquí y no en
    que el botón esté apagado: Dear PyGui no bloquea la interacción de un control
    apagado (I27). El motivo no es que el cálculo estorbe —corre en el hilo
    visual, que es otro hilo— sino que los pesos cambiarían debajo: la matriz
    dice de qué época es, y a media época no hay ninguna de la que sea.

    Se piden las dos redes y, dentro de cada una, todos los estados que tenga;
    el selector entre el estado oculto y la celda solo elige cuál se dibuja."""
    if motor.par is None:
        return False
    if estados.en_estado(estados.ENTRENANDO):
        estados.avisar(estados.MSG_MATRIZ_ENTRENANDO)
        return False
    if motor.matriz_pedida:
        return False            # ya hay una en camino

    epoca = max(0, len(motor.par.redes[0].copias) - 1)
    entradas, _ = motor.lote_sonda
    if not 0 <= motor.muestra < entradas.shape[0]:
        raise RuntimeError(
            f"la muestra {motor.muestra} no está en el lote de sonda, que tiene "
            f"{entradas.shape[0]}")

    vocabulario = (len(motor.par.datos_problema.vocabulario)
                   if motor.problema == "texto" else 0)
    redes = []
    for indice, estado in enumerate(motor.par.redes):
        if not estado.copias:
            continue
        copia = {nombre: tensor.to(visualizador.DISPOSITIVO_VISUAL)
                 for nombre, tensor in estado.copias[-1].items()}
        redes.append(visualizador.EntradaRed(
            indice=indice, etiqueta=estado.etiqueta, tipo=estado.red.tipo,
            copia=copia, epoca=len(estado.copias) - 1))
    if not redes:
        return False

    clave = visualizador.ClaveMatriz(token=estados.app.token_visual,
                                     epoca=epoca, muestra=motor.muestra)
    peticion = visualizador.PeticionMatriz(
        epoca=epoca, muestra=motor.muestra, problema=motor.problema,
        redes=tuple(redes), entrada=entradas[motor.muestra],
        canales=memoria.canales_del_problema(motor.problema),
        tamanio_vocabulario=vocabulario)
    motor.matriz_pedida = True
    visualizador.cola_peticiones.put((clave, peticion))
    estados.avisar(estados.MSG_CALCULANDO_MATRIZ)
    return True


def fijar_muestra(indice: int) -> None:
    """Cambia la muestra que se inspecciona.

    Se puede cambiar en cualquier momento, también mientras el par entrena. Lo
    que pasa entonces es distinto según la vista: el estado y las compuertas se
    calculan en cada época, así que la época siguiente ya los trae de la muestra
    nueva, y aquí se pide además la época actual para que el cambio se vea
    enseguida en reposo. La matriz de memoria solo se recalcula si ya había una,
    porque el primer cálculo lo pide el botón (D58).

    Si al llegar el paquete la muestra ya no es esta, quien lo recibe pide otro;
    ver `procesar_paquetes`."""
    entradas, _ = motor.lote_sonda if motor.lote_sonda else (None, None)
    if entradas is None or not 0 <= indice < entradas.shape[0]:
        return
    if indice == motor.muestra:
        return
    motor.muestra = indice
    # La época actual con la muestra nueva, para que el estado y las compuertas
    # no esperen a la época siguiente.
    epoca = max(0, len(motor.par.redes[0].copias) - 1) if motor.par else 0
    _publicar_peticion(epoca, estados.app.token_visual)
    if motor.matriz is not None:
        pedir_matriz()


def _bucle_entrenamiento(evento_parada: threading.Event, token: int) -> None:
    """El cuerpo del hilo de entrenamiento: avanza épocas del par hasta que
    quien lo arrancó pide parar o hasta que ninguna de las dos redes sigue
    activa.

    No escribe en `estados.app` ni llama a Dear PyGui: lee lo que necesita en
    copias locales antes del bucle y a partir de ahí solo escribe en el par y
    publica en las dos colas. Todas las transiciones de estado nacen de
    `procesar_eventos`, en el hilo del bucle de dibujo.

    El aviso de parada se mira entre épocas y no dentro de una, porque el bucle
    del par no admite que se le corte a media época. Lo que cuesta está medido:
    una época de la suma con T=200 tarda unos diez segundos en la CPU, así que
    Detener puede tardar eso en hacerse efectivo. Quien lo pide no espera en
    seco; ver `detener`.

    La captura del final no sobra: sin ella un fallo mataría este hilo y
    dejaría el programa entrenando para siempre, con la traza perdida en la
    consola y la interfaz respondiendo como si todo fuera bien."""
    try:
        while not evento_parada.is_set():
            if entrenamiento.terminado(motor.par):
                cola_eventos.put(("terminado",))
                return

            antes = [estado.estado for estado in motor.par.redes]
            inicio = time.perf_counter()
            entrenamiento.avanzar_epoca(motor.par)
            segundos = time.perf_counter() - inicio
            epoca = motor.par.epoca

            cifras = tuple(
                (indice, estado.historial[-1])
                for indice, estado in enumerate(motor.par.redes)
                if len(estado.historial) == epoca)
            cola_eventos.put(("epoca_fin", epoca, cifras, segundos))

            for indice, estado in enumerate(motor.par.redes):
                if (antes[indice] == config.ESTADO_ACTIVA
                        and estado.estado == config.ESTADO_DIVERGENTE):
                    cola_eventos.put(("divergio", indice, estado.etiqueta,
                                      estado.motivo))

            _publicar_peticion(epoca, token)

            if entrenamiento.terminado(motor.par):
                cola_eventos.put(("terminado",))
                return
    except Exception as e:
        traceback.print_exc()
        cola_eventos.put(("error", repr(e)))


def _arrancar_hilo() -> bool:
    """Lanza el hilo de entrenamiento. La guarda es dura: nunca dos hilos vivos,
    que escribirían el par a la vez.

    El token de vigencia se le pasa como argumento y no lo lee él: el hilo no
    toca el estado de la aplicación. Que una copia local valga es consecuencia
    de que el token solo cambia en reposo, cuando no hay hilo que la tenga."""
    if motor.hilo is not None and motor.hilo.is_alive():
        estados.avisar(estados.MSG_HILO_OCUPADO)
        return False
    motor.evento_parada = threading.Event()
    motor.hilo = threading.Thread(
        target=_bucle_entrenamiento,
        args=(motor.evento_parada, estados.app.token_visual),
        name="hilo-entrenamiento", daemon=True)
    motor.hilo.start()
    return True


def _detener_hilo(entre_fases=None) -> bool:
    """Pide la parada y espera a que el hilo acabe la época que tenga a medias,
    cediendo un fotograma mientras espera.

    Por qué se cede un fotograma en lugar de esperar en seco. Esto corre en el
    hilo del bucle de dibujo, así que una espera bloqueante congela la ventana;
    una época de la suma con T=200 tarda unos diez segundos en la CPU, y el
    gestor de ventanas da por colgada una ventana que no contesta durante unos
    segundos (I36 de TalleCNN). Cediendo un fotograma la ventana sigue viva y el
    botón sigue diciendo Detener hasta que la parada es efectiva, que es la
    verdad.

    El fotograma solo dibuja: los clics que el alumno haga mientras tanto se
    quedan en la cola y corren después.

    Deja `motor.hilo` en None solo si el hilo murió de verdad. Un hilo vivo
    pasado el plazo sigue escribiendo el par, y perderlo de vista sería peor que
    reportarlo."""
    if motor.hilo is None or not motor.hilo.is_alive():
        motor.hilo = None
        return True

    t0 = time.perf_counter()
    motor.evento_parada.set()
    while motor.hilo.is_alive():
        if time.perf_counter() - t0 > config.TIMEOUT_JOIN_HILO_S:
            break
        if entre_fases is not None:
            entre_fases()
        # Se espera un instante al hilo en cada vuelta, y no solo cuando no hay
        # fotograma que dibujar. Sin esta espera el bucle gira a toda velocidad
        # y le roba procesador justo a la época que está esperando: medido, con
        # un fotograma que no dibujaba nada una época de dos segundos no había
        # terminado en veinte.
        motor.hilo.join(timeout=0.005)
    dt = time.perf_counter() - t0

    if motor.hilo.is_alive():
        print(f"[hilo] sigue vivo tras {dt:.2f} s "
              f"(plazo={config.TIMEOUT_JOIN_HILO_S} s)")
        return False

    print(f"[hilo] parada en {dt * 1000:.0f} ms")
    motor.hilo = None
    return True


# ── Las tres acciones del botón principal ────────────────────────────────────
# Lo que devuelven las funciones de arranque y parada del hilo no se ignora:
# quedar entrenando sin hilo, o detenido con un hilo vivo escribiendo el par,
# son los dos estados que estas guardas existen para impedir.

def iniciar() -> None:
    """Reposo → entrenando. La transición va primero y sin esperar al arranque
    del hilo: la etiqueta del botón la repinta la sincronización del fotograma
    siguiente, no esta llamada."""
    estados.iniciar()
    if not _arrancar_hilo():
        estados.detener()


def reanudar() -> None:
    """Detenido → entrenando."""
    estados.reanudar()
    if not _arrancar_hilo():
        estados.detener()


def detener(entre_fases=None) -> None:
    """Entrenando → detenido. Se para el hilo primero: no se quiere quedar
    detenido con el hilo todavía corriendo.

    La cola se drena aquí, antes de la transición, y no es por frescura sino
    por la máquina de estados: si el hilo publicó que el par
    terminó justo antes de morir, hay que consumirlo mientras seguimos
    entrenando, porque es el único estado desde el que se puede pasar a
    terminado. Dejarlo para el fotograma siguiente lo encontraría ya detenido y
    el programa se quedaría detenido debiendo estar terminado."""
    if not _detener_hilo(entre_fases=entre_fases):
        estados.avisar(estados.MSG_HILO_OCUPADO)
        return                      # sigue entrenando: refleja la realidad
    _drenar_eventos()
    estados.detener()


def reiniciar(entre_fases=None) -> None:
    """Vuelve al reposo con un par nuevo y la misma configuración. Es lo que
    hace el botón principal cuando el par terminó, y lo que permite cambiar de
    perilla, de módulo o de semilla después de una corrida."""
    _detener_hilo(entre_fases=entre_fases)
    cargar_par(entre_fases=entre_fases)


# ── Lo que llega de los dos hilos ────────────────────────────────────────────

def procesar_eventos() -> None:
    """Vacía la cola del hilo de entrenamiento y comprueba que el hilo sigue
    donde el estado dice. La llama el bucle de dibujo una vez por fotograma."""
    _drenar_eventos()
    _vigilar_hilo_entrenamiento()


def _drenar_eventos() -> None:
    """Vacía la cola del hilo de entrenamiento, en el hilo principal. Es el
    único sitio donde lo que pasa en ese hilo toca el estado de la aplicación.

    Está separado de la vigilancia de abajo porque Detener necesita el drenaje
    sin ella: allí el hilo acaba de morir a propósito, y la vigilancia daría por
    sorpresa lo que se acaba de pedir."""
    while True:
        try:
            evento = cola_eventos.get_nowait()
        except queue.Empty:
            return

        if evento[0] == "epoca_fin":
            _, epoca, cifras, segundos = evento
            estados.app.epoca = epoca
            for indice, numeros in cifras:
                motor.series[indice].append(numeros)
            # El tiempo se guarda una vez y sin repartir: es el de la época del
            # par, que es lo único que el hilo mide.
            motor.tiempos.append(segundos)
            _imprimir_epoca(epoca, cifras)
        elif evento[0] == "divergio":
            _, indice, etiqueta, motivo = evento
            motor.divergencias[indice] = (estados.app.epoca, motivo)
            estados.avisar(estados.MSG_DIVERGIO.format(etiqueta=etiqueta,
                                                        motivo=motivo))
            print(f"[par] {etiqueta} divergió en la época "
                  f"{estados.app.epoca}: {motivo}")
        elif evento[0] == "terminado":
            aviso = _motivo_del_fin()
            if aviso is not None:
                estados.avisar(aviso)
            estados.terminar()
        elif evento[0] == "error":
            estados.avisar(estados.MSG_ERROR_HILO)
            estados.detener()


def _vigilar_hilo_entrenamiento() -> None:
    """Pasa a detenido si el programa dice que entrena y el hilo ya no está
    vivo.

    Hay un camino que lleva ahí. Detener pide la parada y espera a que el hilo
    acabe la época que tenga a medias; si esa época tarda más que el plazo, la
    espera se da por vencida y el programa sigue diciendo que entrena, aunque el
    hilo muera un momento después. Sin esto quedaría entrenando para siempre,
    con el botón ofreciendo Detener sobre un hilo que ya no existe.

    Va detrás del drenaje de la cola y no delante: un hilo que murió porque el
    par terminó publicó su aviso, y ese aviso ya se consumió en esta misma
    pasada, así que aquí el estado ya es terminado y no entrenando."""
    if not estados.en_estado(estados.ENTRENANDO):
        return
    if motor.hilo is not None and motor.hilo.is_alive():
        return
    motor.hilo = None
    print("[hilo] el hilo de entrenamiento ya no está vivo; se pasa a detenido")
    estados.detener()


def _imprimir_epoca(epoca: int, cifras: tuple) -> None:
    """Una línea por red en la consola, con las cifras de la época que acaba de
    terminar. Las cifras llegan en el evento y no se leen del par: el historial
    del par lo escribe el otro hilo."""
    print(f"── época {epoca} " + "─" * 44)
    for indice, numeros in cifras:
        etiqueta = motor.par.redes[indice].etiqueta
        print(f"  {etiqueta:<18} entrenamiento "
              f"{numeros['perdida_entrenamiento']:.4f}  prueba "
              f"{numeros['perdida_prueba']:.4f}  "
              f"{motor.par.nombre_metrica} {numeros['metrica_prueba']:.4f}  "
              f"|grad| {numeros['norma_gradiente']:.3f}")


def _motivo_del_fin() -> str:
    """Por qué terminó el par, para el aviso. Devuelve None cuando no hay nada
    que avisar que la pantalla no diga ya."""
    estado = [e.estado for e in motor.par.redes]
    if all(e == config.ESTADO_DIVERGENTE for e in estado):
        return estados.MSG_LAS_DOS_DIVERGEN
    if any(e == config.ESTADO_TERMINADA for e in estado):
        return estados.MSG_EPOCAS_AGOTADAS
    return None


def _vigilar_hilo_visual() -> None:
    """Un hilo visual muerto no tiene ningún síntoma: la interfaz responde, el
    entrenamiento sigue, y el mapa del gradiente se queda sin filas nuevas. El
    alumno leería que el gradiente dejó de cambiar, que es una conclusión
    razonable y falsa. Por eso el silencio se rompe explícitamente."""
    global _aviso_visual_muerto
    if _aviso_visual_muerto:
        return
    if (visualizador.hilo_visual is not None
            and visualizador.hilo_visual.is_alive()):
        return
    if visualizador.evento_parada.is_set():
        return                      # la parada ordenada no es una sorpresa
    _aviso_visual_muerto = True
    estados.avisar(estados.MSG_VISUAL_DETENIDA)
    print("[visual] el hilo visual no está vivo. El mapa del gradiente se "
          "quedará sin filas nuevas, y eso no significa que las redes hayan "
          "dejado de aprender: el entrenamiento sigue.")


def procesar_paquetes() -> None:
    """Vacía la cola de paquetes y guarda los que pertenecen al par vigente.

    Se compara la clave completa y no solo el token, porque el token no cambia
    de una época a la siguiente: con solo el token, un paquete de la época tres
    entraría como la fila de la cuatro. La clave llega con el paquete y no se
    reconstruye aquí, así que un campo nuevo no puede desincronizar dos sitios.

    Se guardan todos los que valen y no solo el último: cada época es una fila
    del mapa, y quedarse con la última dejaría huecos en el dibujo."""
    global _paquetes_superados

    _vigilar_hilo_visual()

    while True:
        try:
            clave, paquete = visualizador.cola_paquetes.get_nowait()
        except queue.Empty:
            return
        if clave.token != estados.app.token_visual:
            _paquetes_superados += 1
            continue
        # Las dos clases de paquete vuelven por la misma cola y se distinguen
        # por su tipo, no por la clave: la sonda de una época y la matriz de
        # memoria de una muestra.
        if isinstance(paquete, visualizador.PaqueteMatriz):
            motor.matriz = paquete
            motor.matriz_pedida = False
            # El aviso de que se estaba calculando ya no es cierto: la matriz
            # está aquí. Dejarlo caducar solo lo mantenía en pantalla unos
            # segundos después de que el dibujo apareciera.
            if estados.app.aviso_texto == estados.MSG_CALCULANDO_MATRIZ:
                estados.app.aviso_texto = ""
                estados.app.aviso_hasta = 0.0
            if paquete.muestra != motor.muestra:
                # El alumno movió el selector mientras esto se calculaba. Lo que
                # llegó ya no es lo que se está mirando, así que se pide otra.
                pedir_matriz()
            continue
        motor.filas_sonda[paquete.epoca] = paquete.resultados
        _guardar_espectros(paquete)
        # El paquete entero solo se guarda si es de la muestra que se está
        # mirando: si el alumno movió el selector mientras venía, el estado y
        # las compuertas que trae son de otra muestra, y la petición de la
        # muestra nueva ya está en camino.
        if paquete.muestra == motor.muestra:
            motor.paquete = paquete


# ── Lo que la interfaz pregunta ──────────────────────────────────────────────
# Lecturas, ninguna escritura. Viven aquí y no en `ui.py` porque la frontera del
# proyecto es ui → app → estados: la interfaz pregunta y el motor responde.

def texto_arquitecturas() -> str:
    """Las dos redes del módulo con sus unidades y sus parámetros totales, para
    la barra global (spec §6).

    Se leen del par que de verdad está cargado y no de `config`: hoy coincidirían
    y dejarían de coincidir en cuanto alguien cambie una constante, y un texto
    que miente desde el arranque es peor que no tenerlo."""
    if motor.par is None:
        return ""
    partes = []
    for estado in motor.par.redes:
        partes.append(f"{estado.etiqueta}: {estado.red.unidades} u, "
                      f"{modelos.contar_parametros(estado.red):,} par.")
    return "   ·   ".join(partes)


def texto_estado() -> str:
    """La línea que resume la corrida: la época, la pérdida de prueba de cada
    red y la línea base del problema. Es lo único que los paneles dibujan
    todavía.

    La pérdida de prueba y no la de entrenamiento, porque es la que se compara
    con la línea base: la línea base es el error de predecir siempre la media,
    medido sobre datos que la red no vio. De qué pérdida es el número no lo
    dice esta línea sino el título de la gráfica que va justo debajo, "pérdida
    de prueba": repetirlo por red dejaba la línea más ancha que el panel, y al
    partirla en dos el corte caía dentro del número."""
    if motor.par is None:
        return ""
    partes = [f"época {estados.app.epoca}/{motor.epocas_max}"]
    for indice, etiqueta in enumerate(motor.etiquetas):
        serie = motor.series[indice]
        if indice in motor.divergencias:
            _, motivo = motor.divergencias[indice]
            partes.append(f"{etiqueta}: divergió ({motivo})")
        elif not serie:
            partes.append(f"{etiqueta}: sin épocas")
        else:
            partes.append(f"{etiqueta}: {serie[-1]['perdida_prueba']:.4f}")
    return "   ·   ".join(partes)


def partes_de_la_muestra() -> list:
    """La línea que caracteriza la muestra que se está mirando, parte por parte:
    dónde están sus dos marcas, qué suman y qué predice cada red con los pesos
    de la época que se muestra.

    Es más concreta que la pérdida media de todo el conjunto: dice en qué se
    equivoca la red en el caso que el alumno tiene delante, y en la suma eso se
    lee de un vistazo —si una red predice 1.0 siempre, está prediciendo la media
    y no ha aprendido nada.

    Devuelve las partes y no la línea armada porque quien la dibuja decide en
    cuántos renglones las reparte, y los cortes solo pueden caer entre dos
    partes: el ajuste de línea de Dear PyGui partía el número de la predicción
    por dentro."""
    paquete = motor.paquete
    if paquete is None:
        return []
    partes = [f"muestra {paquete.muestra}"]
    if paquete.marcas:
        partes.append("marcas en " + " y ".join(str(m + 1)
                                                for m in paquete.marcas))
    if paquete.objetivo is not None:
        partes.append(f"suman {paquete.objetivo:.4f}")
    for resultado in paquete.resultados:
        if resultado.prediccion is None:
            continue
        partes.append(f"{resultado.etiqueta} predice "
                      f"{resultado.prediccion:.4f}")
    return partes


def _guardar_espectros(paquete) -> None:
    """Guarda el espectro de cada red que venga en un paquete de la sonda: el de
    la época cero aparte, porque la vista lo dibuja junto al actual durante toda
    la corrida.

    Solo se adelanta, nunca se retrocede. El hilo visual atiende las peticiones
    en orden, pero cambiar de muestra en reposo vuelve a pedir la época que ya
    está dibujada, y ese paquete llega con la misma época: comparar evita que un
    paquete repetido o tardío sustituya el espectro de una época posterior."""
    for resultado in paquete.resultados:
        if resultado.espectro is None:
            continue
        indice = resultado.indice
        if paquete.epoca == 0:
            motor.espectros_cero[indice] = (0, resultado.espectro)
        guardado = motor.espectros[indice]
        if guardado is None or paquete.epoca >= guardado[0]:
            motor.espectros[indice] = (paquete.epoca, resultado.espectro)


def hay_vista_de_espectro() -> bool:
    """¿Existe la vista de los eigenvalores en el módulo cargado?

    Existe donde las dos redes tienen una sola matriz recurrente, que son los
    módulos Inicialización y Recorte. En Celda no: la LSTM guarda sus pesos
    recurrentes como las cuatro compuertas apiladas y ninguna de las cuatro
    gobierna sola lo que la celda conserva, así que no hay una matriz cuyos
    eigenvalores digan lo que la vista dice.

    Se decide por el tipo de celda de las dos redes y no por si ya llegó un
    espectro: así la respuesta es la misma desde que el par se carga, y el panel
    no cambia de forma en el primer fotograma que recibe un paquete."""
    if motor.par is None:
        return False
    return all(espectro.tiene_espectro(e.red.tipo) for e in motor.par.redes)


def espectros_para_dibujar() -> list:
    """Lo que la vista de los eigenvalores necesita de cada red: su etiqueta, de
    qué época son los pesos que se dibujan, y los dos espectros, el de la época
    cero y el de esa época.

    Una entrada por red y en el orden del par, con los espectros en None
    mientras no haya llegado el paquete que los trae. La época es la de la red y
    no la del par: si una red divergió, su espectro actual es el de su última
    época válida (D12), y la vista tiene que decir cuál es."""
    salida = []
    for indice, etiqueta in enumerate(motor.etiquetas):
        actual = motor.espectros[indice]
        cero = motor.espectros_cero[indice]
        salida.append({
            "etiqueta": etiqueta,
            "epoca": actual[0] if actual else None,
            "inicial": cero[1] if cero else None,
            "actual": actual[1] if actual else None,
            "divergio": indice in motor.divergencias,
        })
    return salida


def texto_tiempo_epoca() -> str:
    """Lo que tarda una época del par, como mediana de las corridas.

    Del par y no de cada red: el bucle entrena las dos una tras otra dentro de
    la misma época y no las cronometra por dentro, así que un tiempo por red
    sería el del par repartido, y escrito en las dos columnas de la tabla se
    leía como el de cada una."""
    if not motor.tiempos:
        return config.TEXTO_SIN_DATO
    return f"{statistics.median(motor.tiempos):.2f} s"


def resumen_redes() -> list:
    """Lo que el panel de resumen dice de cada red: su etiqueta, su estado, la
    pérdida de prueba final, los parámetros totales y la época en que aprendió.
    El tiempo por época no está aquí porque no es de cada red sino del par; lo
    da `texto_tiempo_epoca`.

    Qué quiere decir que aprendió, y por qué no es "superó la línea base". En la
    suma, las dos redes cruzan 1/6 en las primeras épocas al llegar a la meseta
    de 1/6 - 1/(3T), que es sumar sin seleccionar: esa época no dice nada. Lo que
    dice algo es cuándo la pérdida de prueba baja de 0.05, que está por debajo de
    1/12 —el error de recordar solo la marca cercana— y por tanto exige haber
    usado las dos marcas. Es el mismo criterio del barrido (D60).

    `aprendio` en `None` no quiere decir que no aprendió: quiere decir que
    todavía no, y mientras queden épocas puede dejar de ser verdad. Para que
    quien lo escriba distinga los tres casos van también cuántas épocas lleva la
    red y si la corrida terminó. Lo de terminar es del par y no de cada red —el
    bucle las avanza juntas—, y viaja aquí porque es donde se consume."""
    termino = estados.en_estado(estados.TERMINADO)
    salida = []
    for indice, etiqueta in enumerate(motor.etiquetas):
        serie = motor.series[indice]
        aprendio = None
        for cifras in serie:
            if cifras["perdida_prueba"] < config.UMBRAL_APRENDE:
                aprendio = cifras["epoca"]
                break
        divergio = indice in motor.divergencias
        salida.append({
            "etiqueta": etiqueta,
            "divergio": divergio,
            "motivo": motor.divergencias[indice][1] if divergio else "",
            "perdida": serie[-1]["perdida_prueba"] if serie else None,
            "parametros": motor.parametros[indice],
            "aprendio": aprendio,
            "epocas": len(serie),
            "termino": termino,
        })
    return salida


def filas_calculadas() -> int:
    """Cuántas épocas tienen ya su fila del mapa del gradiente. No se dibuja
    todavía; está para que la línea de estado pueda decir que el hilo visual va
    al día."""
    return len(motor.filas_sonda)


# ── Arranque y cierre ────────────────────────────────────────────────────────

def leer_linea_de_comandos() -> None:
    """Lee las opciones de la línea de comandos y decide el dispositivo.

    La GPU se usa si existe y calcula, y la CPU si no; `--cpu` la fuerza. Se
    aparta de la especificación, que pedía la CPU por omisión para que las
    corridas fueran reproducibles entre máquinas: en el barrido de la suma el
    destino de cada semilla fue el mismo en los dos dispositivos en los cuatro
    casos medidos, así que la velocidad —una época es unas treinta veces más
    rápida— no se paga con una lección distinta (D50). Con la GPU reaparece la
    no determinación de cuDNN, que elige entre varias implementaciones de la
    capa recurrente y no suma en el mismo orden, así que dos corridas con la
    misma semilla pueden diferir en los últimos dígitos (spec §7); la ventana
    dice qué dispositivo se está usando.

    No basta preguntar si hay GPU. Eso dice que hay tarjeta y controlador, no que
    PyTorch pueda calcular en ella, y ese fallo sale en el primer cálculo, que
    sin esta prueba sería el de la primera época con la ventana ya abierta. Leer
    el resultado obliga a esperarlo, porque los cálculos en la tarjeta son
    asíncronos y un error suyo puede no aparecer hasta la siguiente
    sincronización. Si algo falla se avisa y se sigue en la CPU, en lugar de
    terminar con una traza."""
    analizador = argparse.ArgumentParser(
        description="TalleRNN: dos redes recurrentes que entrenan en paralelo "
                    "y difieren en una sola cosa.")
    analizador.add_argument(
        "--cpu", action="store_true",
        help="entrena en la CPU aunque haya GPU. En la CPU las corridas son "
             "reproducibles entre máquinas; en la GPU, la misma semilla puede "
             "dar números distintos en los últimos dígitos.")
    opciones = analizador.parse_args()

    if opciones.cpu:
        motor.dispositivo = config.DISPOSITIVO_CPU
        print("[dispositivo] CPU, pedida en la línea de comandos")
        return

    import torch
    if not torch.cuda.is_available():
        motor.dispositivo = config.DISPOSITIVO_CPU
        print("[dispositivo] CPU: no hay GPU disponible")
        return
    try:
        x = torch.arange(8, dtype=torch.float32,
                         device=config.DISPOSITIVO_GPU)
        (x * x).sum().item()
    except Exception as e:
        motor.dispositivo = config.DISPOSITIVO_CPU
        print(f"[dispositivo] CPU: hay GPU pero no se puede calcular en ella. "
              f"Detalle: {e!r}")
        return
    motor.dispositivo = config.DISPOSITIVO_GPU
    motor.nombre_dispositivo = torch.cuda.get_device_name(0)
    print(f"[dispositivo] GPU: {motor.nombre_dispositivo}. La misma semilla "
          f"puede dar números distintos en los últimos dígitos.")


def texto_dispositivo() -> str:
    """Qué dispositivo se está usando, para la barra global. El alumno tiene que
    poder saberlo sin mirar la consola: en la GPU la corrida no se repite dígito
    a dígito, y eso explica que la misma semilla dé números algo distintos en
    otra máquina."""
    if motor.dispositivo == config.DISPOSITIVO_GPU:
        return f"GPU: {motor.nombre_dispositivo}" if motor.nombre_dispositivo \
            else "GPU"
    return "CPU"


def cerrar() -> None:
    """Para los dos hilos, en orden, y dice cuántos paquetes se tiraron por
    pertenecer a un par que ya no era el vigente. Es un número de salud del
    canal: uno que sube despacio es lo normal, uno grande dice que algo
    reinicia el par más de lo que debería."""
    print("[cierre] parando el hilo de entrenamiento")
    _detener_hilo()
    print("[cierre] parando el hilo visual")
    visualizador.detener_hilo(config.TIMEOUT_JOIN_VISUAL_S)
    print(f"[cierre] paquetes visuales tirados por ser de otro par: "
          f"{_paquetes_superados}")
