"""
app.py — TalleRNN
La orquestación entre la interfaz y lo que calcula. Posee el estado del motor
—el problema, la perilla, el módulo, la semilla, las casillas y el enjambre de
redes que entrena—, lanza y para los dos hilos, y traduce lo que llega de ellos
en cambios de estado y en avisos.

La dirección de las dependencias es una sola: `ui` llama a `app`, `app` llama a
`estados`, y nunca al revés. `app` importa además `visualizador`, y esa
dirección también es de una vía: el hilo visual no importa nada de aquí, y quien
le ensambla las peticiones es este archivo y el hilo de entrenamiento.

Los dos hilos y lo que cada uno puede tocar. El de entrenamiento avanza épocas
del enjambre y escribe solo en él y en las dos colas: nunca toca Dear PyGui ni
el estado de la aplicación, así que ninguna transición de estado nace dentro de
él. Lo que publica son eventos, y quien los convierte en transiciones es
`procesar_eventos`, en el hilo del bucle de dibujo. El visual trabaja solo con
la copia de los pesos que el de entrenamiento le manda al cerrar cada época, y
nunca toca las redes que entrenan.

Por qué la petición visual la publica el hilo de entrenamiento y no el
principal. Porque la copia de los pesos de una época la crea ese hilo, y
mandarla en el momento de crearla evita que el principal tenga que leer la
lista de copias del enjambre mientras el otro le añade elementos. El hilo lleva
el token de vigencia en una copia local tomada antes de arrancar: el token solo
cambia en reposo, cuando no hay hilo vivo, así que la copia local es siempre la
vigente.
"""

import argparse
import math
import queue
import random
import statistics
import threading
import time
import traceback

import config
import datos
import enjambre as gen
import entrenamiento
import espectro
import estados
import memoria
import modelos
import ngramas
import sonda
import visual
import visualizador


class EstadoMotor:
    """El estado del motor: la configuración de la corrida y el enjambre que
    entrena. No duplica lo que ya vive en `estados.app` —el estado, la época y
    la vigencia visual se leen de allí."""

    def __init__(self):
        self.problema = config.PROBLEMA_DEFECTO
        self.perilla = config.PERILLA_DEFECTO[config.PROBLEMA_DEFECTO]
        self.modulo = config.MODULO_DEFECTO
        self.semilla = config.SEMILLA_DEFECTO
        self.dispositivo = config.DISPOSITIVO_POR_OMISION
        # El nombre de la tarjeta, para el aviso de arranque de la consola.
        # Vacío mientras el dispositivo sea la CPU. En pantalla no se escribe:
        # la barra global dice solo "GPU" o "CPU".
        self.nombre_dispositivo = ""

        # Las casillas de cada módulo: una tupla de bool por módulo, con una
        # entrada por valor y en el orden de la tabla de `enjambre.py`.
        #
        # Duran toda la sesión y no se reinician: ni al regenerar el enjambre,
        # ni al cambiar de módulo, ni al cambiar de problema. Es la misma clase
        # de preferencia que la muestra que se mira, y por el mismo motivo: el
        # alumno que vuelve a un módulo encuentra lo que dejó marcado (D158 de
        # TalleCNN). La única que las escribe es `fijar_casilla`.
        self.seleccion = {
            modulo: gen.seleccion_defecto(modulo, self.dispositivo)
            for modulo in config.MODULOS}

        # El enjambre de `entrenamiento.py`: las redes con sus datos y sus
        # optimizadores. Lo crea `cargar_enjambre` y lo avanza el hilo de
        # entrenamiento.
        self.enjambre = None

        # Qué red se mira en las vistas de detalle, por su índice en el
        # enjambre. Al abrir y al regenerar es la base (spec §8.7). No viaja en
        # el token de vigencia: cambiarla no invalida nada de lo que ya llegó,
        # solo pide una cosa más al hilo visual.
        self.seleccionada = 0

        # El lote de sonda del problema, ya en la CPU: las primeras 64 muestras
        # del conjunto de prueba. Se prepara una vez por enjambre y viaja en
        # cada petición visual. En la CPU porque la sonda se calcula allí aunque
        # el entrenamiento vaya en la GPU (D19).
        self.lote_sonda = None

        # Lo propio de las manchas, que la vista de la predicción y la línea de
        # la muestra necesitan y no cambia durante la corrida; vacío en los
        # demás problemas. La entrada de TODO el tramo de prueba, en la CPU, que
        # viaja en cada petición para que el hilo visual prediga la serie
        # entera; la serie real de ese tramo y las fechas de sus meses, en
        # número de manchas; la media y la desviación con que se normalizó,
        # para devolver las predicciones a número de manchas; y el atajo lineal
        # de la W cargada, que es el criterio de "aprendió" (D158).
        self.serie_entrada = None
        self.serie_real = ()
        self.fechas_serie = ()
        self.media_manchas = 0.0
        self.desviacion_manchas = 1.0
        self.atajo_manchas = None

        # Lo propio del texto. El atajo de 3 caracteres de la T cargada, en bits
        # por carácter, que es el criterio de "aprendió" (D164), y el de 1
        # carácter, que es la línea base; los dos son las rectas del panel de
        # curvas (D167). El vocabulario, para devolver los índices a caracteres,
        # y el tramo de prueba entero como índices, para la continuación real
        # del libro detrás de cada ventana. Vacío en los demás problemas.
        self.atajo_texto = None
        self.atajo_texto_uno = None
        self.vocabulario = ()
        self.prueba_texto = ()

        # Las cifras de cada época de cada red, como una lista por red en el
        # orden del enjambre. Las escribe el drenaje de la cola con lo que llega
        # del hilo de entrenamiento, así que la interfaz lee de aquí y no del
        # enjambre: el historial lo está escribiendo el otro hilo, y leerlo
        # mientras crece obligaría a congelar su longitud en cada repintado.
        self.series = []

        # Qué red divergió, cuándo y por qué: {índice: (época, motivo)}. Lo
        # escribe el mismo drenaje, por el mismo motivo.
        self.divergencias = {}

        # La matriz de memoria que se está mirando, o None. Es un PaqueteMatriz
        # tal como vino del hilo visual, con las matrices de la red seleccionada
        # y de los dos estados de la LSTM, y dice de qué época son los pesos con
        # que se calculó. Se borra al rehacer el enjambre: una matriz de la
        # corrida anterior dibujaría una red que ya no existe.
        self.matriz = None
        # El último paquete de la sonda que llegó, entero: trae el detalle de la
        # red seleccionada sobre la muestra, sus marcas, el objetivo y lo que
        # esa red predice. Es lo que el panel de una muestra dibuja en vivo, y
        # vive aparte de `filas_sonda` porque de aquello solo se guarda la
        # sonda, que es lo que el mapa acumula época a época.
        self.paquete = None
        # Qué muestra del lote de sonda se mira, y si hay un cálculo en marcha.
        self.muestra = 0
        self.matriz_pedida = False

        # Lo que la interfaz necesita de cada red y no cambia durante la
        # corrida: se copia al crear el enjambre y así el dibujo no tiene que
        # tocarlo. Una entrada por red y en su orden.
        self.etiquetas = ()
        self.colores = ()
        self.tipos = ()
        self.parametros = ()
        # Cuántos números pasa cada red de un paso al siguiente: las unidades,
        # el doble en la LSTM. Es consecuencia del valor de su módulo y se
        # muestra como tal (spec §2, regla 3).
        self.tamanios = ()
        # Los segundos de cada época de cada red, una lista por red. El tiempo
        # es de cada red y no del enjambre: es consecuencia de su valor, igual
        # que el número de parámetros (spec §8.6).
        self.tiempos = []

        # Las rectas de la gráfica de arriba del panel de curvas y las de la
        # de en medio, que solo existe en los paréntesis. Van en dos campos y no
        # en uno porque son de dos gráficas con escalas distintas: mezclarlas
        # dibujaría el ln 2 sobre el eje del acierto.
        self.referencias = ()
        self.referencias_entropia = ()
        self.linea_base = 0.0
        self.epocas_max = 0
        self.perilla_cargada = 0

        # Las filas del mapa del gradiente que ya se han calculado,
        # {época: tupla de ResultadoSonda}.
        self.filas_sonda = {}

        # El cambio de configuración que el alumno pidió y que todavía no se ha
        # aplicado, como (campo, valor), o None. Lo anota la petición y lo
        # consume `procesar_cambio` al principio del fotograma siguiente, con el
        # aviso ya dibujado en medio: rehacer el enjambre bloquea el bucle, y el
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
# misma, y la cuenta de los paquetes que llegaron de un enjambre que ya no era
# el vigente. Lo segundo no se avisa: pasa justo después de que el alumno
# reinicie o cambie la perilla, y se cura solo; avisar ahí enseñaría a ignorar
# los avisos. Se imprime al cerrar.
_ultima_clave_publicada = None
_paquetes_superados = 0

# El aviso de hilo visual muerto se da una sola vez; sin esta bandera saldría
# en cada fotograma.
_aviso_visual_muerto = False


# ── El enjambre ──────────────────────────────────────────────────────────────

def cargar_enjambre(entre_fases=None) -> None:
    """Rehace el enjambre con la configuración vigente del motor y deja el
    programa en reposo, con la fila de la época cero pedida al hilo visual.

    `entre_fases` dibuja un fotograma entre fase y fase. Hace falta porque esto
    corre en el hilo del bucle de dibujo y lo bloquea: generar los datos y
    construir las redes tarda, y el gestor de ventanas da la ventana por colgada
    si no contesta durante unos segundos (I36 de TalleCNN). Solo dibuja: no
    ejecuta los clics que el alumno haya hecho mientras tanto, que se quedan en
    la cola y corren cuando esto termina, porque uno de ellos podría volver a
    rehacer el enjambre a media carga.

    La fila de la época cero se pide aquí y no en el hilo de entrenamiento: es
    la sonda con los pesos de antes de entrenar, y es lo que separa lo que
    produce la arquitectura recién inicializada de lo que produce el
    entrenamiento (spec §6.2)."""
    global _ultima_clave_publicada

    if motor.hilo is not None and motor.hilo.is_alive():
        raise RuntimeError(
            "cargar_enjambre con el hilo de entrenamiento vivo: el enjambre se "
            "rehace solo en reposo, y quien lo garantiza son las barreras de "
            "las funciones de petición")

    # Lo que viajaba por el canal visual pertenece al enjambre anterior. Se tira
    # lo que el hilo visual todavía no ha empezado, para que no se pase unos
    # segundos calculando filas de una corrida que ya no existe; lo que ya tenga
    # en la mano lo descarta `procesar_paquetes` al no coincidir la clave.
    estados.reiniciar()
    tiradas = visualizador.vaciar_peticiones()
    if tiradas:
        print(f"[visual] {tiradas} peticiones tiradas: son del enjambre "
              f"anterior")

    if entre_fases is not None:
        entre_fases()

    t0 = time.perf_counter()
    motor.enjambre = entrenamiento.crear_enjambre(
        motor.problema, motor.perilla, motor.modulo, motor.semilla,
        seleccion=motor.seleccion[motor.modulo],
        dispositivo=motor.dispositivo)
    t1 = time.perf_counter()

    if entre_fases is not None:
        entre_fases()

    # El lote de sonda se mueve a la CPU una sola vez, aquí: es fijo durante
    # toda la corrida y así el hilo de entrenamiento no lo mueve en cada época.
    entrada, objetivo = sonda.lote_de_sonda(motor.enjambre.datos_problema,
                                            motor.problema)
    motor.lote_sonda = (entrada.to(visualizador.DISPOSITIVO_VISUAL),
                        objetivo.to(visualizador.DISPOSITIVO_VISUAL))
    _cargar_lo_de_las_manchas()
    _cargar_lo_del_texto()
    redes = motor.enjambre.redes
    motor.series = [[] for _ in redes]
    motor.tiempos = [[] for _ in redes]
    motor.divergencias = {}
    motor.matriz = None
    motor.matriz_pedida = False
    motor.paquete = None
    motor.filas_sonda = {}
    motor.etiquetas = tuple(e.etiqueta for e in redes)
    motor.colores = tuple(e.color for e in redes)
    motor.tipos = tuple(e.red.tipo for e in redes)
    motor.parametros = tuple(modelos.contar_parametros(e.red) for e in redes)
    motor.tamanios = tuple(modelos.tamanio_del_paso(e.red) for e in redes)
    # Al abrir y al regenerar, la red seleccionada es la base (spec §8.7).
    motor.seleccionada = gen.indice_de_la_base(motor.modulo,
                                               motor.enjambre.seleccion)
    motor.muestra = _muestra_inicial(*motor.lote_sonda)
    motor.referencias = _referencias_del_problema()
    motor.referencias_entropia = _referencias_de_la_entropia()
    motor.linea_base = motor.enjambre.linea_base_perdida
    motor.epocas_max = motor.enjambre.epocas_max
    # La perilla con que se construyó el enjambre, que es el número de pasos de
    # la secuencia y por tanto el ancho del mapa de gradiente. Se copia aquí y
    # no se lee de `motor.perilla`, que es la que el alumno tiene elegida: entre
    # que la cambia y que el enjambre se rehace pasa un fotograma, y el mapa
    # dibujado con un ancho que no es el de sus datos los desplazaría.
    motor.perilla_cargada = motor.perilla
    _ultima_clave_publicada = None

    print(f"[enjambre] {motor.problema} · "
          f"{config.NOMBRE_PERILLA[motor.problema]}={motor.perilla} · módulo "
          f"{motor.modulo} · semilla {motor.semilla} · {motor.dispositivo} · "
          f"{len(redes)} redes · {t1 - t0:.2f} s")
    for estado in redes:
        print(f"      {estado.etiqueta}: {estado.red.unidades} unidades, "
              f"{modelos.contar_parametros(estado.red)} parámetros")

    _publicar_peticion(0, estados.app.token_visual)


def _cargar_lo_de_las_manchas() -> None:
    """Copia al motor lo que la vista de la predicción y la línea de la muestra
    necesitan de los datos de las manchas, o lo vacía en los demás problemas.

    Se copia aquí, en el hilo del bucle de dibujo y antes de que arranque el
    hilo de entrenamiento, para que la interfaz no lea los datos del enjambre
    mientras el otro hilo entrena con ellos. La serie real sale de los mismos
    objetivos de prueba con que se mide la red, devueltos a número de manchas,
    así que la curva negra y la medida de D5 hablan del mismo tramo."""
    if motor.problema != "manchas":
        motor.serie_entrada = None
        motor.serie_real = ()
        motor.fechas_serie = ()
        motor.media_manchas, motor.desviacion_manchas = 0.0, 1.0
        motor.atajo_manchas = None
        return
    d = motor.enjambre.datos_problema
    motor.media_manchas, motor.desviacion_manchas = d.media, d.desviacion
    motor.serie_entrada = d.entrada_prueba.to(visualizador.DISPOSITIVO_VISUAL)
    motor.serie_real = tuple(a_manchas(v) for v in
                             d.objetivo_prueba.cpu().tolist())
    motor.fechas_serie = tuple(d.fechas_objetivo_prueba)
    motor.atajo_manchas = d.atajo_lineal


def _cargar_lo_del_texto() -> None:
    """Copia al motor lo que el texto necesita de sus datos, o lo vacía en los
    demás problemas.

    El umbral de "aprendió" es el atajo de 3 caracteres de la T cargada, y la
    línea base el de 1 carácter; los dos los calcula `ngramas.atajos` con el
    mismo código que mide `experimentos/atajo_texto.py`. Se calcula aquí, en el
    hilo del bucle de dibujo y antes de que arranque el de entrenamiento, como
    lo de las manchas. La primera vez cuesta unos 0.8 s por elegir los alfas;
    después, 0.04 s, porque los alfas y las cuentas son del tramo de
    entrenamiento y no de T."""
    if motor.problema != "texto":
        motor.atajo_texto = motor.atajo_texto_uno = None
        motor.vocabulario = motor.prueba_texto = ()
        return
    d = motor.enjambre.datos_problema
    atajos = ngramas.atajos(d, len(d.vocabulario), (1, 3))
    motor.atajo_texto_uno = float(atajos[1]["bits"])
    motor.atajo_texto = float(atajos[3]["bits"])
    motor.vocabulario = tuple(d.vocabulario)
    motor.prueba_texto = tuple(d.corpus_prueba.cpu().tolist())


def a_manchas(valor: float) -> float:
    """Un valor de la serie normalizada, devuelto a número de manchas con la
    media y la desviación del tramo anterior a 1986-09 (`datos.cargar_manchas`).
    Es lo que el alumno puede comparar con la serie publicada."""
    return valor * motor.desviacion_manchas + motor.media_manchas


def _referencias_del_problema() -> tuple:
    """Las rectas horizontales de la gráfica de ARRIBA del panel de curvas, como
    ternas (valor, rótulo, es el umbral), para el problema y la perilla
    vigentes. La de arriba
    es la que el problema mira primero: la pérdida de prueba en la suma, el
    acierto de prueba en los paréntesis.

    En la suma son tres. La primera es la línea base de la especificación: el
    error de predecir siempre la media, 1/6, que no depende de T. La segunda es
    el error de una red que suma los números sin mirar las marcas, que sí
    depende de T y se recalcula al cambiar la perilla; es la meseta en la que se
    queda una red que aprendió a sumar pero no a seleccionar (D33).

    En los paréntesis son también dos, y las dos sobre el acierto: el 50 % de
    responder al azar, que es la línea base del problema, y el 90 % del umbral
    de "aprendió" (D143). La segunda no es una línea base sino un criterio, y va
    porque es la que convierte la gráfica en algo que se lee de un vistazo:
    cuándo cada curva la cruza es la época que la tabla del panel 4 escribe.

    En las manchas son también dos, las dos sobre la medida de D5 (D159): la
    persistencia a 12 meses, que es la línea base de la especificación, y el
    atajo lineal con ridge de la W cargada, que es el criterio de "aprendió"
    (D158). La persistencia es la misma en las cuatro W; el atajo no, y por eso
    su rótulo dice de qué W es.

    En el texto son también dos, en bits por carácter (D167): el atajo de 1
    carácter, que es la línea base de la especificación, y el de 3 caracteres
    de la T cargada, que es el umbral de "aprendió" (D164).

    Cada recta es (valor, rótulo, es el umbral). La del umbral de "aprendió" va
    en los cuatro problemas, la última, con su valor sacado de `umbral_aprende`,
    que es lo mismo que mira el criterio, y con su propio trazo (D176). En la
    suma es una tercera recta, en el 0.05 de D60."""
    umbral = umbral_aprende()
    if motor.problema == "suma":
        return ((motor.enjambre.linea_base_perdida,
                 config.TEXTO_LINEA_BASE_SUMA, False),
                (datos.linea_base_suma_sin_marcas(motor.perilla),
                 config.TEXTO_LINEA_SIN_MARCAS, False),
                (umbral, config.TEXTO_UMBRAL_APRENDE, True))
    if motor.problema == "parentesis":
        return ((config.LINEA_BASE_PARENTESIS_ACIERTO,
                 config.TEXTO_LINEA_BASE_PARENTESIS, False),
                (umbral, config.TEXTO_UMBRAL_APRENDE, True))
    if motor.problema == "manchas":
        return ((motor.enjambre.linea_base_metrica,
                 config.TEXTO_LINEA_PERSISTENCIA, False),
                (umbral, config.TEXTO_UMBRAL_MANCHAS.format(
                    ventana=motor.perilla), True))
    if motor.problema == "texto":
        return ((motor.atajo_texto_uno, config.TEXTO_LINEA_FRECUENCIA, False),
                (umbral, config.TEXTO_UMBRAL_TEXTO, True))
    return ((motor.enjambre.linea_base_perdida, "", False),)


def _referencias_de_la_entropia() -> tuple:
    """Las rectas de la gráfica de en medio, la de la entropía cruzada, que solo
    existe en los paréntesis: una sola, ln 2.

    Es la misma línea base que el 50 % de la gráfica de arriba, dicha en las
    unidades que el entrenamiento minimiza, y las dos van en pantalla porque no
    dicen lo mismo: un modelo puede tener el 50 % de acierto con una entropía
    menor que ln 2, y eso se discute en clase (spec §5.2)."""
    if motor.problema == "parentesis":
        return ((config.LINEA_BASE_PARENTESIS_ENTROPIA,
                 config.TEXTO_LINEA_ENTROPIA_PARENTESIS, False),)
    return ()


def _muestra_inicial(entrada, objetivo) -> int:
    """Con qué muestra del lote de sonda arranca el panel de una muestra.

    En la suma, la primera cuya suma se aleje de la media en más de
    `config.DISTANCIA_MUESTRA_INICIAL`. Por qué no la cero: la red que no
    aprendió predice cerca de la media, así que en una muestra que suma casi la
    media acierta: en la corrida de Miguel con T=100 y semilla 42 la muestra
    cero suma 0.9992 y la RNN simple, que no había aprendido nada, respondía
    1.058. El panel enseñaba a las redes dando casi el resultado bueno y la
    diferencia que tiene que enseñar no se veía. Con la regla, el panel arranca
    en un caso donde predecir la media se ve mal. La cumple una de cada cuatro
    muestras del conjunto de prueba —el 25.1 % con la semilla 42 y el 24.8 % con
    la 0—, aunque del lote de sonda, que son las primeras 64, solo 9 y 10 (D69).

    En los paréntesis, la primera cadena no balanceada, por el mismo motivo
    traducido a ese problema: lo que la vista tiene que enseñar es la primera
    violación, que es el paso que la red ha de recordar hasta el final, y una
    cadena balanceada no tiene ninguna, así que no lleva el triángulo (D153) y
    el panel abre sin la posición que da la lección (D156). Se pregunta por la
    violación con la misma función que coloca el triángulo, así que las dos
    coinciden por construcción y no por acuerdo.

    En los dos problemas, la muestra cero si ninguna cumple la regla. En las
    manchas también la cero, que predice 1986-09, el primer mes de la prueba:
    ninguna ventana tiene un mes que sea el que hay que recordar, así que no hay
    una muestra que enseñe más que otra, y en el texto, por lo mismo con los
    caracteres."""
    if motor.problema == "parentesis":
        if entrada is None:
            return 0
        for indice in range(entrada.shape[0]):
            if datos.primera_violacion(entrada[indice]) is not None:
                return indice
        return 0
    if motor.problema != "suma" or objetivo is None or objetivo.dim() != 1:
        return 0
    for indice in range(objetivo.shape[0]):
        if abs(float(objetivo[indice]) - config.MEDIA_SUMA) > \
                config.DISTANCIA_MUESTRA_INICIAL:
            return indice
    return 0


def arrancar(entre_fases=None) -> None:
    """La secuencia de arranque, con la ventana ya visible: levanta el hilo
    visual y carga el primer enjambre."""
    visualizador.arrancar_hilo()
    cargar_enjambre(entre_fases=entre_fases)


# ── Lo que el alumno pide desde la barra global ──────────────────────────────
# Las cuatro peticiones solo anotan y avisan: ninguna rehace el enjambre. Un
# callback que tardara segundos congelaría la ventana desde dentro del propio
# fotograma, sin haber llegado a dibujar el aviso de que está trabajando.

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
    el estado global que decide los pesos iniciales del enjambre."""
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
    cargar_enjambre(entre_fases=entre_fases)


# ── Las casillas del módulo ──────────────────────────────────────────────────

def fijar_casilla(indice: int, valor: bool, entre_fases=None) -> bool:
    """Marca o desmarca una casilla del módulo activo y rehace el enjambre con
    la selección nueva. Devuelve si cambió algo.

    Las reglas no están aquí sino en `enjambre.problema_seleccion`, al lado de
    las tablas que describen (D159 de TalleCNN): mínimo dos redes y como máximo
    el tope del dispositivo. Aquí solo se consultan y se avisa.

    Qué hace según el caso, en este orden:

    - lanza RuntimeError si el valor no es bool o si el índice se sale de la
      selección. Es un fallo de programa: un gesto del alumno no llega ahí;
    - si el valor es el que ya había, nada;
    - fuera del reposo, avisa y no cambia nada. La barrera está aquí y no en
      que la casilla esté deshabilitada, porque deshabilitar no bloquea la
      interacción (I27 de TalleCNN);
    - si la selección nueva baja del mínimo o pasa del tope, avisa y no cambia
      nada. Marcar de más se rechaza en lugar de entrenar las primeras
      marcadas: eso dejaría una casilla marcada cuya red no existe, que es la
      interfaz mintiendo en pantalla;
    - si no, escribe la selección y rehace el enjambre."""
    if not isinstance(valor, bool):
        raise RuntimeError(
            f"fijar_casilla: se esperaba un bool y llegó {valor!r} "
            f"({type(valor).__name__})")
    actual = motor.seleccion[motor.modulo]
    if (not isinstance(indice, int) or isinstance(indice, bool)
            or not 0 <= indice < len(actual)):
        raise RuntimeError(
            f"fijar_casilla: índice {indice!r} fuera de la selección de "
            f"{motor.modulo!r}, que tiene {len(actual)} casillas")

    if actual[indice] == valor:
        return False
    if not estados.en_reposo():
        estados.avisar(estados.MSG_CAMBIO_IGNORADO)
        return False
    if motor.hilo is not None and motor.hilo.is_alive():
        estados.avisar(estados.MSG_HILO_OCUPADO)
        return False

    nueva = actual[:indice] + (valor,) + actual[indice + 1:]
    problema = gen.problema_seleccion(motor.modulo, nueva, motor.dispositivo)
    if problema == "minimo":
        estados.avisar(estados.MSG_MINIMO_REDES)
        return False
    if problema == "maximo":
        estados.avisar(estados.MSG_MAXIMO_REDES.format(
            tope=config.tope_enjambre(motor.dispositivo),
            dispositivo=texto_dispositivo()))
        return False

    motor.seleccion[motor.modulo] = nueva
    cargar_enjambre(entre_fases=entre_fases)
    return True


# ── La red seleccionada ──────────────────────────────────────────────────────

def fijar_seleccionada(indice: int) -> None:
    """Cambia la red cuyo detalle se mira: su estado, sus compuertas, su
    espectro, su matriz de memoria y su resalte en los demás paneles.

    Se puede cambiar en cualquier momento, también mientras el enjambre entrena,
    y por el mismo mecanismo que la muestra: al cambiarla se pide además la
    época actual, para que su detalle se vea sin esperar a la época siguiente
    (D58, spec §7). No toca la máquina de estados ni el token de vigencia, y no
    tira nada de lo que ya llegó: el mapa de cada red se sigue dibujando con sus
    filas.

    La matriz de memoria sí se recalcula, porque la que hay en pantalla es de
    otra red; solo si ya había una, porque el primer cálculo lo pide el botón
    (D53).

    Guarda con RuntimeError y no `assert`: un índice inventado no falla aquí,
    falla después y lejos, en una petición que pide el detalle de una red que no
    existe."""
    n = len(motor.enjambre.redes) if motor.enjambre else 0
    if not isinstance(indice, int) or isinstance(indice, bool) \
            or not 0 <= indice < n:
        raise RuntimeError(
            f"fijar_seleccionada: el índice {indice!r} no es de ninguna red "
            f"del enjambre vigente, que tiene {n}")
    if indice == motor.seleccionada:
        return
    motor.seleccionada = indice
    _publicar_peticion(_epoca_con_copia(), estados.app.token_visual)
    if motor.matriz is not None:
        pedir_matriz()


def _epoca_con_copia() -> int:
    """La época más avanzada de la que alguna red tiene copia de pesos, que es
    la que el hilo visual puede calcular ahora mismo.

    No es siempre la época del enjambre: una red que divergió se quedó atrás, y
    si la seleccionada es ésa su detalle será el de su última época válida. Lo
    que esta función decide es qué fila del mapa se vuelve a pedir."""
    if motor.enjambre is None:
        return 0
    return max((len(e.copias) - 1 for e in motor.enjambre.redes), default=0)


# ── El hilo de entrenamiento ─────────────────────────────────────────────────

def _entrada_de(estado, epoca: int, con_cero: bool = False):
    """La `EntradaRed` de una red con la copia de pesos de una época, o `None`
    si no la tiene.

    `con_cero` añade además su copia de la época cero, que es la que la vista
    del espectro necesita para su primer plano (spec §7.4). Solo la lleva la red
    del detalle: mandarla en todas duplicaría el peso de cada petición sin que
    nadie la mirara."""
    if not 0 <= epoca < len(estado.copias):
        return None
    copia = {nombre: tensor.to(visualizador.DISPOSITIVO_VISUAL)
             for nombre, tensor in estado.copias[epoca].items()}
    cero = None
    if con_cero and estado.copias:
        cero = {nombre: tensor.to(visualizador.DISPOSITIVO_VISUAL)
                for nombre, tensor in estado.copias[0].items()}
    return visualizador.EntradaRed(
        indice=estado.indice, etiqueta=estado.etiqueta, tipo=estado.red.tipo,
        copia=copia, unidades=estado.red.unidades,
        activacion=estado.red.activacion, epoca=epoca, copia_cero=cero)


def _peticion(epoca: int) -> visualizador.PeticionVisual:
    """Ensambla la petición visual de una época: las copias de los pesos de
    todas las redes, ya en la CPU, con el lote de sonda, y la copia con que se
    calcula el detalle de la red seleccionada.

    Una red que no tenga copia de esta época deja un hueco en `None`. Eso pasa
    en la época en que una red diverge, de la que no se guarda copia porque con
    pesos que no son finitos la sonda no da nada que dibujar (D12): esa red no
    tiene fila en esa época, que es distinto de que la fila haya fallado.

    El detalle no deja hueco aunque la red seleccionada haya divergido: se pide
    con su última copia válida, que es de una época anterior, y la entrada dice
    cuál es. Así el panel de la red seleccionada sigue enseñando lo último que
    esa red llegó a tener en lugar de quedarse vacío para siempre (D78)."""
    vocabulario = (len(motor.enjambre.datos_problema.vocabulario)
                   if motor.problema == "texto" else 0)
    entradas = [_entrada_de(estado, epoca) for estado in motor.enjambre.redes]

    seleccionada = motor.seleccionada
    detalle = None
    if 0 <= seleccionada < len(motor.enjambre.redes):
        estado = motor.enjambre.redes[seleccionada]
        detalle = _entrada_de(estado, len(estado.copias) - 1, con_cero=True)

    entrada, objetivo = motor.lote_sonda
    return visualizador.PeticionVisual(
        epoca=epoca, problema=motor.problema, redes=tuple(entradas),
        detalle=detalle, entrada=entrada, objetivo=objetivo,
        muestra=motor.muestra, seleccionada=seleccionada,
        tamanio_vocabulario=vocabulario, serie_entrada=motor.serie_entrada)


def _publicar_peticion(epoca: int, token: int) -> None:
    """Publica la petición de una época con su clave. La misma clave no se
    publica dos veces: se compara contra la última, así que un segundo intento
    idéntico no llega a la cola.

    La clave lleva la muestra y la red seleccionada además de la época, y por
    eso cambiar cualquiera de las dos sí vuelve a publicar la época actual: lo
    que se pide no es la misma cosa."""
    global _ultima_clave_publicada
    clave = visualizador.ClaveVisual(token=token, epoca=epoca,
                                     muestra=motor.muestra,
                                     seleccionada=motor.seleccionada)
    if clave == _ultima_clave_publicada:
        return
    _ultima_clave_publicada = clave
    visualizador.cola_peticiones.put((clave, _peticion(epoca)))


def pedir_matriz() -> bool:
    """Pide al hilo visual la matriz de memoria de la muestra elegida para la
    red seleccionada, con los pesos de su última copia. Devuelve si la pidió.

    No se puede pedir mientras el enjambre entrena, y la barrera está aquí y no
    en que el botón esté apagado: Dear PyGui no bloquea la interacción de un
    control apagado (I27). El motivo no es que el cálculo estorbe —corre en el
    hilo visual, que es otro hilo— sino que los pesos cambiarían debajo: la
    matriz dice de qué época es, y a media época no hay ninguna de la que sea.

    Se piden todos los estados que la red tenga; el selector entre el estado
    oculto y la celda solo elige cuál se dibuja (D53)."""
    if motor.enjambre is None:
        return False
    if estados.en_estado(estados.ENTRENANDO):
        estados.avisar(estados.MSG_MATRIZ_ENTRENANDO)
        return False
    if motor.matriz_pedida:
        return False            # ya hay una en camino

    entradas, _ = motor.lote_sonda
    if not 0 <= motor.muestra < entradas.shape[0]:
        raise RuntimeError(
            f"la muestra {motor.muestra} no está en el lote de sonda, que tiene "
            f"{entradas.shape[0]}")

    estado = motor.enjambre.redes[motor.seleccionada]
    red = _entrada_de(estado, len(estado.copias) - 1)
    if red is None:
        return False

    vocabulario = (len(motor.enjambre.datos_problema.vocabulario)
                   if motor.problema == "texto" else 0)
    clave = visualizador.ClaveMatriz(token=estados.app.token_visual,
                                     epoca=red.epoca, muestra=motor.muestra,
                                     seleccionada=motor.seleccionada)
    peticion = visualizador.PeticionMatriz(
        epoca=red.epoca, muestra=motor.muestra,
        seleccionada=motor.seleccionada, problema=motor.problema, red=red,
        entrada=entradas[motor.muestra],
        canales=memoria.canales_del_problema(motor.problema),
        tamanio_vocabulario=vocabulario)
    motor.matriz_pedida = True
    visualizador.cola_peticiones.put((clave, peticion))
    estados.avisar(estados.MSG_CALCULANDO_MATRIZ)
    return True


def fijar_muestra(indice: int) -> None:
    """Cambia la muestra que se inspecciona.

    Se puede cambiar en cualquier momento, también mientras el enjambre entrena.
    Lo que pasa entonces es distinto según la vista: el estado y las compuertas
    se calculan en cada época, así que la época siguiente ya los trae de la
    muestra nueva, y aquí se pide además la época actual para que el cambio se
    vea enseguida en reposo. La matriz de memoria solo se recalcula si ya había
    una, porque el primer cálculo lo pide el botón (D58).

    Si al llegar el paquete la muestra ya no es ésta, quien lo recibe pide otro;
    ver `procesar_paquetes`."""
    entradas, _ = motor.lote_sonda if motor.lote_sonda else (None, None)
    if entradas is None or not 0 <= indice < entradas.shape[0]:
        return
    if indice == motor.muestra:
        return
    motor.muestra = indice
    _publicar_peticion(_epoca_con_copia(), estados.app.token_visual)
    if motor.matriz is not None:
        pedir_matriz()


def _bucle_entrenamiento(evento_parada: threading.Event, token: int) -> None:
    """El cuerpo del hilo de entrenamiento: avanza épocas del enjambre hasta que
    quien lo arrancó pide parar o hasta que ninguna red sigue activa.

    No escribe en `estados.app` ni llama a Dear PyGui: lee lo que necesita en
    copias locales antes del bucle y a partir de ahí solo escribe en el enjambre
    y publica en las dos colas. Todas las transiciones de estado nacen de
    `procesar_eventos`, en el hilo del bucle de dibujo.

    El aviso de parada se mira entre épocas y no dentro de una, porque el bucle
    no admite que se le corte a media época. Lo que cuesta está medido: una
    época de la suma con T=200 tarda unos diez segundos en la CPU, así que
    Detener puede tardar eso en hacerse efectivo. Quien lo pide no espera en
    seco; ver `detener`.

    La captura del final no sobra: sin ella un fallo mataría este hilo y
    dejaría el programa entrenando para siempre, con la traza perdida en la
    consola y la interfaz respondiendo como si todo fuera bien."""
    try:
        while not evento_parada.is_set():
            if entrenamiento.terminado(motor.enjambre):
                cola_eventos.put(("terminado",))
                return

            antes = [estado.estado for estado in motor.enjambre.redes]
            entrenamiento.avanzar_epoca(motor.enjambre)
            epoca = motor.enjambre.epoca

            cifras = tuple(
                (estado.indice, estado.historial[-1])
                for estado in motor.enjambre.redes
                if len(estado.historial) == epoca)
            cola_eventos.put(("epoca_fin", epoca, cifras))

            for indice, estado in enumerate(motor.enjambre.redes):
                if (antes[indice] == config.ESTADO_ACTIVA
                        and estado.estado == config.ESTADO_DIVERGENTE):
                    cola_eventos.put(("divergio", indice, estado.etiqueta,
                                      estado.motivo))

            _publicar_peticion(epoca, token)

            if entrenamiento.terminado(motor.enjambre):
                cola_eventos.put(("terminado",))
                return
    except Exception as e:
        traceback.print_exc()
        cola_eventos.put(("error", repr(e)))


def _arrancar_hilo() -> bool:
    """Lanza el hilo de entrenamiento. La guarda es dura: nunca dos hilos vivos,
    que escribirían el enjambre a la vez.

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
    pasado el plazo sigue escribiendo el enjambre, y perderlo de vista sería
    peor que reportarlo."""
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
# quedar entrenando sin hilo, o detenido con un hilo vivo escribiendo el
# enjambre, son los dos estados que estas guardas existen para impedir.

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
    por la máquina de estados: si el hilo publicó que la corrida terminó justo
    antes de morir, hay que consumirlo mientras seguimos entrenando, porque es
    el único estado desde el que se puede pasar a terminado. Dejarlo para el
    fotograma siguiente lo encontraría ya detenido y el programa se quedaría
    detenido debiendo estar terminado."""
    if not _detener_hilo(entre_fases=entre_fases):
        estados.avisar(estados.MSG_HILO_OCUPADO)
        return                      # sigue entrenando: refleja la realidad
    _drenar_eventos()
    estados.detener()


def reiniciar(entre_fases=None) -> None:
    """Vuelve al reposo con un enjambre nuevo y la misma configuración. Es lo
    que hace el botón principal cuando la corrida terminó, y lo que permite
    cambiar de perilla, de módulo o de semilla después de una corrida."""
    _detener_hilo(entre_fases=entre_fases)
    cargar_enjambre(entre_fases=entre_fases)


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
            _, epoca, cifras = evento
            estados.app.epoca = epoca
            for indice, numeros in cifras:
                motor.series[indice].append(numeros)
                motor.tiempos[indice].append(numeros["segundos"])
            _imprimir_epoca(epoca, cifras)
        elif evento[0] == "divergio":
            _, indice, etiqueta, motivo = evento
            motor.divergencias[indice] = (estados.app.epoca, motivo)
            estados.avisar(estados.MSG_DIVERGIO.format(etiqueta=etiqueta,
                                                       motivo=motivo))
            print(f"[enjambre] {etiqueta} divergió en la época "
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

    Va detrás del drenaje de la cola y no delante: un hilo que murió porque la
    corrida terminó publicó su aviso, y ese aviso ya se consumió en esta misma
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
    terminar. Las cifras llegan en el evento y no se leen del enjambre: el
    historial lo escribe el otro hilo."""
    print(f"── época {epoca} " + "─" * 44)
    for indice, numeros in cifras:
        etiqueta = motor.etiquetas[indice]
        print(f"  {etiqueta:<18} entrenamiento "
              f"{numeros['perdida_entrenamiento']:.4f}  prueba "
              f"{numeros['perdida_prueba']:.4f}  "
              f"{motor.enjambre.nombre_metrica} "
              f"{numeros['metrica_prueba']:.4f}  "
              f"|grad| {numeros['norma_gradiente']:.3f}  "
              f"{numeros['segundos']:.2f} s")


def _motivo_del_fin() -> str:
    """Por qué terminó la corrida, para el aviso. Devuelve None cuando no hay
    nada que avisar que la pantalla no diga ya."""
    estado = [e.estado for e in motor.enjambre.redes]
    if all(e == config.ESTADO_DIVERGENTE for e in estado):
        return estados.MSG_TODAS_DIVERGEN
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
    """Vacía la cola de paquetes y guarda los que pertenecen al enjambre
    vigente.

    Se compara el token y no la clave entera, porque la clave entera lleva la
    muestra y la red seleccionada: un paquete pedido antes de moverlas sigue
    trayendo filas del mapa que valen, y tirarlo dejaría un hueco permanente.
    Lo que sí se mira después es si su detalle es el que se está mirando.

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
            _recibir_matriz(paquete)
            continue
        motor.filas_sonda[paquete.epoca] = paquete.sondas
        # El paquete entero solo se guarda si su detalle es el que se está
        # mirando: si el alumno movió la muestra o cambió de red mientras venía,
        # lo que trae ya no es lo que hay que dibujar, y la petición de lo nuevo
        # ya está en camino.
        if (paquete.muestra == motor.muestra
                and paquete.seleccionada == motor.seleccionada
                and (motor.paquete is None
                     or paquete.epoca >= motor.paquete.epoca)):
            motor.paquete = paquete


def _recibir_matriz(paquete) -> None:
    """Guarda la matriz de memoria que llegó, y vuelve a pedirla si ya no es de
    lo que se está mirando."""
    motor.matriz = paquete
    motor.matriz_pedida = False
    # El aviso de que se estaba calculando ya no es cierto: la matriz está
    # aquí. Dejarlo caducar solo lo mantenía en pantalla unos segundos después
    # de que el dibujo apareciera.
    if estados.app.aviso_texto == estados.MSG_CALCULANDO_MATRIZ:
        estados.app.aviso_texto = ""
        estados.app.aviso_hasta = 0.0
    if (paquete.muestra != motor.muestra
            or paquete.seleccionada != motor.seleccionada):
        # El alumno movió el selector o cambió de red mientras esto se
        # calculaba. Lo que llegó ya no es lo que se está mirando.
        pedir_matriz()


# ── Lo que la interfaz pregunta ──────────────────────────────────────────────
# Lecturas, ninguna escritura. Viven aquí y no en `ui.py` porque la frontera del
# proyecto es ui → app → estados: la interfaz pregunta y el motor responde.

def texto_base() -> str:
    """La base en notación compacta con los valores del módulo activo, para la
    barra global (spec §8.2). Por ejemplo, en el módulo Celda:

        RNN tanh(64)->Lineal(1) · celda = RNN simple, GRU, LSTM · Adam 1e-3 ·
        lote 128

    Qué dice y qué no. Dice la configuración base, que es la misma en todos los
    módulos y en todos los problemas, y detrás el hiperparámetro que el módulo
    varía con todos sus valores, estén marcados o no: lo que el alumno tiene que
    poder leer de un vistazo es de qué enjambre se trata. Ya no dice las
    unidades ni los parámetros de cada red, que es lo que esta línea llevaba
    antes: los parámetros son consecuencia del valor de cada red y viven en la
    tabla del panel 4, donde se comparan en columna (spec §8.6).

    La flecha se escribe `->` y no una flecha de verdad: la fuente por omisión
    de Dear PyGui llega hasta el final del latín-1 y la dibujaría como una
    interrogación (spec §8.2).

    Donde el módulo varía algo que la base nombra, la base escribe el símbolo de
    ese algo en lugar de su valor: la H de las unidades en el módulo Unidades y
    la f de la activación en el de Activación, que son las letras que la línea
    usa detrás para enumerar los valores, "H = 16, 32, 64, 128" (spec §8.2).
    Escribir el 64 de la base y luego los cuatro valores diría dos cosas
    distintas de la misma red. En Celda y en Inicialización no hace falta: lo
    que varía no aparece en la notación de la base, que no dice ni el tipo de
    celda ni con qué empieza la matriz recurrente.

    Los valores salen de la tabla del módulo y no del enjambre cargado, así que
    la línea dice lo mismo con una casilla desmarcada; la base sale de `config`,
    que es donde está escrita."""
    unidades = ("H" if motor.modulo == config.MODULO_UNIDADES
                else config.UNIDADES_BASE)
    activacion = ("f" if motor.modulo == config.MODULO_ACTIVACION
                  else modelos.ACTIVACION_TANH)
    salida = (len(motor.vocabulario) if motor.problema == "texto"
              else config.DIM_SALIDA.get(motor.problema, 1))
    valores = ", ".join(v.compacto for v in gen.valores(motor.modulo))
    # El separador es el corto y no el de tres espacios a cada lado de las
    # demás líneas del programa: con ése la línea medía 637 píxeles y no cabía
    # detrás de los controles en la ventana mínima, que deja 611.
    return (f"RNN {activacion}({unidades})->Lineal({salida})"
            f" · {config.SIMBOLO_MODULO[motor.modulo]} = {valores}"
            f" · Adam {config.TASA_ADAM:g}"
            f" · lote {config.TAMANIO_LOTE}")


def texto_base_fija() -> str:
    """Lo que queda igual en todas las redes del módulo activo, para la línea de
    abajo del panel de controles (spec §8.5).

    Es el complemento de la línea que dice qué varía: entre las dos está el
    principio del enjambre, que las redes solo difieren en un hiperparámetro
    (spec §2). Lo que el módulo varía no se repite aquí.

    En el módulo Celda lo fijo son las unidades, la capa y la capa de salida:
    las tres celdas llevan las 64 unidades de la base (D87) y la capa de salida
    se copia de la base (D88).

    En el módulo Unidades lo fijo es la celda, la activación y la capa, y la
    capa de salida no está en la lista: su forma depende del número de unidades,
    así que no se copia de la base y no es igual en todas (spec §4.2).

    En Inicialización y en Activación lo fijo es la red entera menos lo que el
    módulo cambia, porque las redes de esos dos módulos parten de los mismos
    pesos: en el primero solo se reescribe la matriz recurrente y en el segundo
    no se reescribe nada (spec §4.3, §4.4). La línea no lo dice pieza por pieza
    porque no cabe en el ancho del panel con la ventana en su tamaño mínimo;
    quien lo dice entera es la línea de qué varía, que está arriba."""
    if motor.modulo == config.MODULO_CELDA:
        # "salida copiada de la base" y no "capa de salida copiada de la base":
        # con la palabra "capa" la línea medía 94 caracteres y en la ventana
        # mínima se le cortaban los dos últimos, que eran el tamaño del lote.
        return (f"{config.UNIDADES_BASE} unidades, una capa, salida copiada "
                f"de la base, Adam {config.TASA_ADAM:g}, "
                f"lote {config.TAMANIO_LOTE}")
    if motor.modulo == config.MODULO_UNIDADES:
        return (f"RNN simple con tanh, una capa, "
                f"Adam {config.TASA_ADAM:g}, lote {config.TAMANIO_LOTE}")
    if motor.modulo == config.MODULO_INICIALIZACION:
        return (f"RNN simple con tanh, {config.UNIDADES_BASE} unidades, una "
                f"capa, Adam {config.TASA_ADAM:g}, "
                f"lote {config.TAMANIO_LOTE}")
    if motor.modulo == config.MODULO_ACTIVACION:
        return (f"RNN simple, {config.UNIDADES_BASE} unidades, una capa, los "
                f"mismos pesos, Adam {config.TASA_ADAM:g}")
    return (f"Adam {config.TASA_ADAM:g}, lote {config.TAMANIO_LOTE}")


def contadores() -> dict:
    """Los contadores del panel de resumen: cuántas redes aprendieron, cuántas
    divergieron, cuántas no aprendieron y de cuántas todavía no se puede decir,
    más la mejor red y su pérdida (spec §8.6).

    Los cuatro reparten las redes sin solaparse y sin dejar ninguna fuera, así
    que su suma es el número de redes: cada red cae en uno y solo uno, por el
    mismo orden con que `resumen_redes` decide lo que escribe en su fila.
    Divergió gana a todo lo demás —una red que explotó no se mira para ver si
    había aprendido antes—, y entre las que siguen, aprendió es haber bajado del
    umbral en alguna época (D60); "no aprendió" solo se afirma con la corrida
    terminada y el resto es "todavía no" (D80).

    La mejor red es la de mejor medida de prueba de la última época entre las
    que no divergieron: la de mayor acierto en los paréntesis y la de menor
    pérdida en los demás problemas, por `metrica_de` y `mejora`. Es `None`
    mientras ninguna tenga ninguna época: decir cuál es la mejor antes de la
    primera época sería decir que la primera de la lista lo es.

    Una red recaída sigue contando en "aprendió": el reparto cuenta lo que pasó
    en la corrida, y esa red bajó del umbral en una época. Lo que hoy no cumpla
    lo dice su fila y no el contador (D155)."""
    filas = resumen_redes()
    cuenta = {"aprendio": 0, "divergio": 0, "no_aprendio": 0, "todavia_no": 0}
    mejor = None
    for fila in filas:
        if fila["divergio"]:
            cuenta["divergio"] += 1
        elif fila["aprendio"] is not None:
            cuenta["aprendio"] += 1
        elif fila["termino"]:
            cuenta["no_aprendio"] += 1
        else:
            cuenta["todavia_no"] += 1
        if fila["divergio"] or metrica_de(fila) is None:
            continue
        if mejor is None or mejora(metrica_de(fila), metrica_de(mejor)):
            mejor = fila
    cuenta["mejor"] = mejor
    return cuenta


def valores_del_modulo() -> list:
    """Una entrada por casilla del módulo activo, en el orden de su tabla: cómo
    se llama su valor, su color, si está marcada y, cuando lo está, lo que su
    red lleva hecho (spec §8.5).

    Es por valor y no por red, y en eso se aparta de `resumen_redes`: las
    casillas existen también para los valores desmarcados, que no tienen red.
    Quien las dibuja no tiene que saber la correspondencia entre la posición de
    una casilla y el índice de su red, que no es la identidad en cuanto hay una
    casilla desmarcada (D160 de TalleCNN); la hace esta función.

    `indice` es el de la red en el enjambre, o `None` si esa casilla no está
    marcada o si el enjambre todavía no está cargado con esta selección."""
    tabla = gen.valores(motor.modulo)
    seleccion = motor.seleccion[motor.modulo]
    filas = resumen_redes()
    # La correspondencia entre casilla y red vale solo si el enjambre que hay
    # cargado es el de esta selección. Entre que se marca una casilla y que el
    # enjambre se rehace no pasa ningún fotograma —`fijar_casilla` lo rehace
    # antes de volver—, pero la cuenta se comprueba igual: si no cuadra, las
    # casillas se dibujan sin números en lugar de colgarle a una red los de
    # otra.
    marcados = gen.indices_marcados(seleccion)
    cuadra = len(marcados) == len(filas)
    salida = []
    for variante, valor in enumerate(tabla):
        fila = None
        indice = None
        if cuadra and seleccion[variante]:
            indice = marcados.index(variante)
            fila = filas[indice]
        salida.append({
            "etiqueta": valor.etiqueta,
            "color": valor.color,
            "marcada": bool(seleccion[variante]),
            "indice": indice,
            "fila": fila,
        })
    return salida


def partes_de_la_muestra() -> list:
    """La línea que caracteriza la muestra que se está mirando, parte por parte,
    y lo que la red seleccionada responde en ella con los pesos de su última
    época.

    Es más concreta que la pérdida media de todo el conjunto: dice en qué se
    equivoca la red en el caso que el alumno tiene delante. En la suma eso se
    lee de un vistazo —si una red predice 1.0 siempre, está prediciendo la media
    y no ha aprendido nada—, y en los paréntesis la línea dice si la cadena está
    balanceada y, cuando no lo está, en qué paso cae su primera violación, que
    es el paso que la red tiene que recordar hasta el final.

    Devuelve las partes y no la línea armada porque quien la dibuja decide en
    cuántos renglones las reparte, y los cortes solo pueden caer entre dos
    partes: el ajuste de línea de Dear PyGui partía el número de la predicción
    por dentro."""
    paquete = motor.paquete
    if paquete is None:
        return []
    if motor.problema == "parentesis":
        return _partes_de_la_muestra_parentesis(paquete)
    if motor.problema == "manchas":
        return _partes_de_la_muestra_manchas(paquete)
    if motor.problema == "texto":
        return _partes_de_la_muestra_texto(paquete)
    partes = [f"muestra {paquete.muestra}"]
    if paquete.marcas:
        partes.append("marcas en " + " y ".join(str(m + 1)
                                                for m in paquete.marcas))
    if paquete.objetivo is not None:
        partes.append(f"suman {paquete.objetivo:.4f}")
    detalle = paquete.detalle
    if detalle is not None and detalle.prediccion is not None:
        partes.append(f"{detalle.etiqueta} predice {detalle.prediccion:.4f}")
    return partes


def cadena_de_la_muestra():
    """La cadena de paréntesis de la muestra que se está mirando, o None fuera
    de los paréntesis o sin enjambre (D173).

    La muestra es la del paquete vigente, que es la que dibujan las vistas y la
    que dice la línea de la muestra, y por eso sus símbolos caen bajo los mismos
    triángulos. Antes de que llegue el primer paquete es la que el motor tiene
    elegida: el renglón de la cadena está siempre, y esa es la que el paquete
    traerá."""
    if motor.problema != "parentesis" or motor.lote_sonda is None:
        return None
    muestra = (motor.paquete.muestra if motor.paquete is not None
               else motor.muestra)
    return datos.cadena_parentesis(motor.lote_sonda[0][muestra])


def _partes_de_la_muestra_parentesis(paquete) -> list:
    """Las partes de esa línea en los paréntesis.

    La clase va en palabras y no como un número: el objetivo del problema es un
    cero o un uno y "objetivo 0.0000" no dice nada en pantalla. La primera
    violación se cuenta desde uno, como las marcas de la suma, porque es la
    posición que el alumno cuenta en el eje de los pasos, que empieza en uno.

    Lo que la red responde sale del signo de su logit, que es el mismo criterio
    con que el motor cuenta un acierto: la salida del problema es un solo logit
    con entropía cruzada binaria (D7), así que el número crudo es una cantidad
    sin unidades que no se puede comparar con nada de lo que la línea dice."""
    partes = [f"muestra {paquete.muestra}"]
    if paquete.objetivo is not None:
        balanceada = paquete.objetivo > 0.5
        partes.append("balanceada" if balanceada else "no balanceada")
    if paquete.marcas:
        partes.append(f"primera violación en el paso {paquete.marcas[0] + 1}")
    detalle = paquete.detalle
    if detalle is not None and detalle.prediccion is not None:
        dice = ("balanceada" if detalle.prediccion > 0
                else "no balanceada")
        partes.append(f"{detalle.etiqueta} dice {dice}")
    return partes


def _partes_de_la_muestra_manchas(paquete) -> list:
    """Las partes de esa línea en las manchas: el mes que la muestra predice,
    cuántas manchas hubo de verdad ese mes y cuántas predice la red
    seleccionada. Las dos cifras en número de manchas y no en la escala
    normalizada con que la red entrena, que no se puede comparar con nada que el
    alumno conozca. Sin triángulos: la ventana no tiene ningún mes que sea el
    que hay que recordar."""
    partes = [f"muestra {paquete.muestra}"]
    if 0 <= paquete.muestra < len(motor.fechas_serie):
        anio, mes = motor.fechas_serie[paquete.muestra]
        partes.append(f"se predice {anio}-{mes:02d}")
    if paquete.objetivo is not None:
        partes.append(f"real {a_manchas(paquete.objetivo):.1f}")
    detalle = paquete.detalle
    if detalle is not None and detalle.prediccion is not None:
        partes.append(f"{detalle.etiqueta} predice "
                      f"{a_manchas(detalle.prediccion):.1f}")
    return partes


def _partes_de_la_muestra_texto(paquete) -> list:
    """Las partes de esa línea en el texto: los últimos caracteres de la
    ventana, el carácter que sigue de verdad en el libro y el que la red
    seleccionada da por más probable, con su probabilidad. Sin triángulos: la
    ventana no tiene ningún carácter que sea el que hay que recordar.

    Un carácter suelto se escribe con su nombre si es un espacio, que en
    pantalla no se ve; los demás, con la sustitución de los que la fuente no
    dibuja (`config.SUSTITUCIONES_TEXTO`)."""
    partes = [f"muestra {paquete.muestra}"]
    ventana = ventana_del_texto(paquete.muestra)
    if ventana:
        cola = ventana[-config.CARACTERES_VENTANA_MUESTRA:]
        partes.append(("..." if len(ventana) > len(cola) else "")
                      + visual.texto_para_pantalla(cola))
        partes.append(f"sigue {_caracter_suelto(continuacion_del_libro(paquete.muestra)[:1])}")
    detalle = paquete.detalle
    if detalle is not None and detalle.mas_probable is not None:
        indice, prob = detalle.mas_probable
        partes.append(f"{detalle.etiqueta} espera "
                      f"{_caracter_suelto(motor.vocabulario[indice])} "
                      f"con {prob:.2f}")
    return partes


def _caracter_suelto(caracter: str) -> str:
    """Un carácter para escribirlo solo en la línea de la muestra."""
    if caracter == " ":
        return config.NOMBRE_ESPACIO
    return visual.texto_para_pantalla(caracter)


def ventana_del_texto(muestra: int) -> str:
    """Los T caracteres de la ventana de una muestra del lote de sonda, como
    texto, o "" fuera del texto. Las ventanas de prueba son consecutivas y sin
    traslape, de T + 1 caracteres cada una (`datos.cargar_texto`), así que la
    ventana i empieza en el carácter i·(T + 1) del tramo de prueba."""
    if motor.problema != "texto" or not motor.prueba_texto:
        return ""
    pasos = motor.perilla_cargada
    inicio = muestra * (pasos + 1)
    return "".join(motor.vocabulario[i]
                   for i in motor.prueba_texto[inicio:inicio + pasos])


def continuacion_del_libro(muestra: int) -> str:
    """Cómo sigue de verdad el libro detrás de la ventana de una muestra: los
    `config.LARGO_GENERADO` caracteres que vienen después en el tramo de prueba,
    el primero de los cuales es el objetivo del último paso de la ventana. Pasan
    por encima de la ventana siguiente, que es la continuación del texto y no
    otra muestra."""
    if motor.problema != "texto" or not motor.prueba_texto:
        return ""
    pasos = motor.perilla_cargada
    inicio = muestra * (pasos + 1) + pasos
    return "".join(motor.vocabulario[i] for i in motor.prueba_texto[
        inicio:inicio + config.LARGO_GENERADO])


def generado_vigente():
    """Lo que la vista del texto generado dibuja, o `None`: `(época, el libro,
    textos)`, con el texto que escribió cada red en el orden del enjambre, o
    `None` donde no hay ninguno.

    Sale del paquete vigente, como la profundidad, porque depende de la
    muestra: una fila de otra época puede ser de otra ventana. De una red que
    divergió no hay entrada en el paquete (D12) y su sitio queda en `None`."""
    paquete = motor.paquete
    if paquete is None or motor.problema != "texto":
        return None
    if paquete.muestra != motor.muestra:
        return None
    textos = [None] * len(motor.etiquetas)
    for resultado in paquete.sondas:
        if (resultado.generado is not None
                and 0 <= resultado.indice < len(textos)):
            textos[resultado.indice] = "".join(
                motor.vocabulario[i] for i in resultado.generado["indices"])
    return paquete.epoca, continuacion_del_libro(paquete.muestra), textos


def curvas_del_texto() -> tuple:
    """Las dos curvas de cada red en el panel de curvas del texto, como
    (prueba, entrenamiento): por red, una lista de (época, bits por carácter).

    La de prueba es la métrica que el motor anota, que en el texto ya va en
    bits; la de entrenamiento la anota en nats, porque es la entropía cruzada
    que el optimizador minimiza, y aquí se pasa a bits para que las dos se lean
    en la misma escala. La época sale del registro y no de su posición en la
    lista: una red que divergió tiene la lista más corta."""
    prueba = [[(c["epoca"], c["metrica_prueba"]) for c in serie]
              for serie in motor.series]
    entrenamiento = [[(c["epoca"], c["perdida_entrenamiento"] / math.log(2.0))
                      for c in serie] for serie in motor.series]
    return prueba, entrenamiento


def detalle_vigente():
    """El detalle de la red seleccionada que hay en pantalla, o `None`.

    Es `None` también cuando lo que llegó es de otra red: entre que el alumno
    cambia de red y que vuelve su paquete pasa lo que tarde una sonda, y dibujar
    el detalle de la red anterior con el nombre de la nueva sería mentir."""
    paquete = motor.paquete
    if paquete is None or paquete.detalle is None:
        return None
    if paquete.seleccionada != motor.seleccionada:
        return None
    return paquete.detalle


def profundidad_vigente():
    """Lo que la vista de la profundidad de los paréntesis dibuja, o `None`:
    `(época, profundidad real, lecturas)`, donde las lecturas son una lista con
    una entrada por red, cada una `{"lectura": ..., "r2": ...}` del estado que
    esa red tenga, o `None` donde no hay nada que dibujar.

    Sale del paquete vigente y no del historial de filas de la sonda, al revés
    que el mapa del gradiente, y la razón es la muestra: la lectura de una red es
    la de la cadena que se está mirando, así que una fila de una época anterior
    puede ser de otra muestra y dibujarla sería enseñar una cadena con el eje de
    otra. Por eso también se comprueba que la muestra del paquete sea la
    elegida, igual que el detalle comprueba la red (D152).

    De una red que divergió no hay entrada en el paquete, porque de la época en
    que diverge no se guarda copia de los pesos (D12): su sitio queda en `None`
    y la leyenda lo dice. Es la diferencia con el mapa del gradiente, que
    conserva sus filas anteriores porque ésas no dependen de la muestra."""
    paquete = motor.paquete
    if paquete is None or motor.problema != "parentesis":
        return None
    if paquete.muestra != motor.muestra or not paquete.profundidad_real:
        return None
    lecturas = [None] * len(motor.etiquetas)
    for resultado in paquete.sondas:
        if 0 <= resultado.indice < len(lecturas):
            lecturas[resultado.indice] = resultado.profundidad
    return paquete.epoca, paquete.profundidad_real, lecturas


def prediccion_vigente():
    """Lo que la vista de la predicción de las manchas dibuja, o `None`:
    `(época, fechas, serie real, predicciones)`, con una predicción por red en
    número de manchas, o `None` donde no hay nada que dibujar.

    Sale de la última fila de la sonda que llegó y no del paquete vigente, al
    revés que la profundidad: la predicción es de todo el tramo de prueba y no
    depende de la muestra, así que no hay que esperar a que la muestra del
    paquete sea la elegida. De una red que divergió no hay entrada en esa fila,
    porque de la época en que diverge no se guarda copia de los pesos (D12): su
    sitio queda en `None` y la leyenda lo dice."""
    if motor.problema != "manchas" or not motor.filas_sonda:
        return None
    epoca = max(motor.filas_sonda)
    predicciones = [None] * len(motor.etiquetas)
    for resultado in motor.filas_sonda[epoca]:
        if (resultado.prediccion_serie is not None
                and 0 <= resultado.indice < len(predicciones)):
            predicciones[resultado.indice] = tuple(
                a_manchas(v) for v in resultado.prediccion_serie)
    return epoca, motor.fechas_serie, motor.serie_real, predicciones


def etiqueta_seleccionada() -> str:
    """Cómo se llama la red seleccionada. La pantalla la nombra en varios
    sitios y ninguno debe deducirla por su cuenta."""
    if not motor.etiquetas:
        return ""
    return motor.etiquetas[motor.seleccionada]


def tiene_celda(indice: int) -> bool:
    """Si la red de ese índice tiene estado de celda, que es lo que decide si su
    mapa y sus vistas pueden dibujar la celda o dibujan el estado oculto (spec
    §6.2).

    Solo la LSTM lo tiene. La interfaz lo pregunta porque el selector entre los
    dos estados es uno para todo el enjambre y las redes que no tienen celda
    siguen dibujando lo único que tienen; lo que no puede es decir que están
    dibujando la celda."""
    if motor.enjambre is None or not 0 <= indice < len(motor.tipos):
        return False
    return motor.tipos[indice] == modelos.TIPO_LSTM


def hay_vista_de_espectro() -> bool:
    """¿Existe la vista de los eigenvalores para la red seleccionada?

    Existe donde la red tiene una sola matriz recurrente, que es la RNN simple.
    En la GRU y en la LSTM no: sus pesos recurrentes son las compuertas
    apiladas y ninguna de ellas gobierna sola lo que la red conserva, así que no
    hay una matriz cuyos eigenvalores digan lo que la vista dice (D65).

    Se decide por el tipo de celda de la red seleccionada y no por si ya llegó
    un espectro: así la respuesta es la misma desde que el enjambre se carga, y
    el panel no cambia de forma en el primer fotograma que recibe un paquete."""
    if motor.enjambre is None or not motor.tipos:
        return False
    return espectro.tiene_espectro(motor.tipos[motor.seleccionada])


def espectro_para_dibujar():
    """Lo que la vista de los eigenvalores necesita: la etiqueta de la red
    seleccionada, de qué época son los pesos del plano de la derecha, y los dos
    espectros, el de la época cero y el de esa época.

    La época es la de la red y no la del enjambre: si esa red divergió, su
    espectro actual es el de su última época válida (D12), y la vista tiene que
    decir cuál es."""
    detalle = detalle_vigente()
    if detalle is None:
        return None
    return {
        "etiqueta": detalle.etiqueta,
        "epoca": detalle.epoca,
        "inicial": detalle.espectro_cero,
        "actual": detalle.espectro,
        "divergio": motor.seleccionada in motor.divergencias,
    }


def _aprendio_en_esta_epoca(cifras: dict) -> bool:
    """Si las cifras de una época cumplen el criterio de "aprendió" del problema
    que corre.

    Cada problema mira la cifra que le corresponde y en la dirección que le
    corresponde, y por eso el criterio no puede ser uno solo: en la suma es la
    pérdida de prueba, que baja, y en los paréntesis es el acierto de prueba,
    que sube. En las manchas es la medida de D5, que baja, contra el atajo
    lineal con ridge de su W (D158). En el texto es la pérdida de prueba en bits
    por carácter contra el atajo de 3 caracteres de su T (D164)."""
    umbral = umbral_aprende()
    if umbral is None:
        return False
    if motor.problema == "suma":
        return cifras["perdida_prueba"] < umbral
    if motor.problema == "parentesis":
        return cifras["metrica_prueba"] >= umbral
    return cifras["metrica_prueba"] < umbral


def umbral_aprende():
    """El valor del umbral de "aprendió" del problema que corre, o None si el
    problema no tiene uno: 0.05 de pérdida de prueba en la suma (D60), el 90 %
    de acierto en los paréntesis (D143), el atajo lineal con ridge de la W
    cargada en las manchas (D158) y el atajo de 3 caracteres de la T cargada en
    el texto, en bits por carácter (D164).

    Lo usan el criterio, `_aprendio_en_esta_epoca`, y la recta del umbral del
    panel de curvas, y por eso vive en una sola función: con el valor escrito en
    dos sitios la recta podría decir un umbral y el resumen juzgar con otro
    (D176)."""
    if motor.problema == "suma":
        return config.UMBRAL_APRENDE
    if motor.problema == "parentesis":
        return config.UMBRAL_APRENDE_PARENTESIS
    if motor.problema == "manchas":
        return motor.atajo_manchas
    if motor.problema == "texto":
        return motor.atajo_texto
    return None


def metrica_de(fila: dict):
    """La cifra con que se juzga una red en el problema que corre: el acierto de
    prueba en los paréntesis y la pérdida de prueba en los demás.

    Existe porque tres sitios tienen que dar la misma cifra y antes daban dos
    distintas: la casilla del panel de controles, la tabla del resumen y la
    línea de la mejor red. La tabla pasó al acierto con los paréntesis (D151) y
    las otras dos se quedaron en la entropía cruzada, así que la misma red se
    describía con 66.8 % en un panel y con 0.0269 de pérdida en el de al lado,
    y el umbral del 90 % que la gráfica dibuja no se podía comparar con ninguna
    de las dos. Las tres van ahora con el acierto, que es la cifra del criterio
    de "aprendió" de ese problema (D154).

    En las manchas es la medida de D5 —el error cuadrático de prueba entre la
    varianza de la serie anterior a 1986-09—, que es la que se compara con la
    persistencia y con el atajo (D158) y no la pérdida a secas.

    Devuelve `None` cuando esa red todavía no tiene ninguna época."""
    if motor.problema in ("parentesis", "manchas", "texto"):
        return fila["metrica"]
    return fila["perdida"]


def mejora(valor, mejor) -> bool:
    """Si `valor` es mejor que `mejor` en la dirección del problema que corre:
    el acierto sube y la pérdida baja."""
    if motor.problema == "parentesis":
        return valor > mejor
    return valor < mejor


def resumen_redes() -> list:
    """Lo que el panel de resumen dice de cada red: su etiqueta, su estado, la
    pérdida de prueba final, los parámetros totales, la época en que aprendió y
    lo que tarda una de sus épocas.

    Qué quiere decir que aprendió, y por qué no es "superó la línea base". En
    los problemas que tienen criterio, el umbral queda del lado difícil
    de lo que logra el atajo del problema, y no en la línea base. En la suma las
    redes cruzan 1/6 en las primeras épocas al llegar a la meseta de 1/6 -
    1/(3T), que es sumar sin seleccionar: esa época no dice nada, y la que dice
    algo es cuándo la pérdida de prueba baja de 0.05, por debajo de 1/12, el
    error de recordar solo la marca cercana (D60). En los paréntesis la línea
    base es el 50 % de acierto, el atajo de la profundidad media de la cadena
    llega al 68.8 %, y el umbral es el 90 % (D143). En las manchas la línea
    base es la persistencia a 12 meses, a la que todas las redes ganan entre las
    épocas 1 y 3, y el umbral es el atajo lineal con ridge de su W (D158). En el
    texto la línea base es el atajo de 1 carácter y el umbral el de 3 caracteres
    de su T (D164).

    `aprendio` en `None` no quiere decir que no aprendió: quiere decir que
    todavía no, y mientras queden épocas puede dejar de ser verdad. Para que
    quien lo escriba distinga los tres casos van también cuántas épocas lleva la
    red y si la corrida terminó (D80)."""
    termino = estados.en_estado(estados.TERMINADO)
    salida = []
    for indice, etiqueta in enumerate(motor.etiquetas):
        serie = motor.series[indice]
        aprendio = None
        for cifras in serie:
            if _aprendio_en_esta_epoca(cifras):
                aprendio = cifras["epoca"]
                break
        divergio = indice in motor.divergencias
        # La recaída: una red que aprendió y cuya medida de la última época
        # volvió al lado equivocado del umbral. La época en que aprendió se
        # conserva —es un hecho de la corrida y no deja de haber pasado (D60)—,
        # y la fila dice además que hoy no lo cumple, porque "aprendió en la
        # época 9" junto al 80.7 % con que terminó se lee como que el 80.7 %
        # está por encima del umbral. Vale en todo problema con umbral medido:
        # donde no hay criterio, `aprendio` es siempre None y no hay recaída
        # (D155).
        recaida = (aprendio is not None and bool(serie)
                   and not _aprendio_en_esta_epoca(serie[-1]))
        salida.append({
            "etiqueta": etiqueta,
            "color": motor.colores[indice],
            "divergio": divergio,
            "motivo": motor.divergencias[indice][1] if divergio else "",
            "perdida": serie[-1]["perdida_prueba"] if serie else None,
            "parametros": motor.parametros[indice],
            "tamanio": motor.tamanios[indice],
            "aprendio": aprendio,
            "recaida": recaida,
            "epocas": len(serie),
            # La métrica de prueba de la última época, que en los paréntesis es
            # el acierto, y el acierto con cadenas del doble de largo, que solo
            # existe allí. Son las dos columnas propias de ese problema (D151);
            # en la suma la métrica es la misma pérdida y su tabla no la usa.
            "metrica": serie[-1].get("metrica_prueba") if serie else None,
            "acierto_doble": serie[-1].get("acierto_doble") if serie else None,
            "tiempo": (statistics.median(motor.tiempos[indice])
                       if motor.tiempos[indice] else None),
            "seleccionada": indice == motor.seleccionada,
            "termino": termino,
        })
    return salida


def filas_calculadas() -> int:
    """Cuántas épocas tienen ya su fila del mapa del gradiente."""
    return len(motor.filas_sonda)


# ── Arranque y cierre ────────────────────────────────────────────────────────

def leer_linea_de_comandos() -> None:
    """Lee las opciones de la línea de comandos y decide el dispositivo.

    La GPU se usa si existe y calcula, y la CPU si no; `--cpu` la fuerza. Se
    aparta de la especificación anterior, que pedía la CPU por omisión para que
    las corridas fueran reproducibles entre máquinas: en el barrido de la suma
    el destino de cada semilla fue el mismo en los dos dispositivos en los
    cuatro casos medidos, así que la velocidad —una época es unas treinta veces
    más rápida— no se paga con una lección distinta (D50). Con la GPU reaparece
    la no determinación de cuDNN, que elige entre varias implementaciones de la
    capa recurrente y no suma en el mismo orden, así que dos corridas con la
    misma semilla pueden diferir en los últimos dígitos (spec §9.3); la ventana
    dice qué dispositivo se está usando.

    No basta preguntar si hay GPU. Eso dice que hay tarjeta y controlador, no que
    PyTorch pueda calcular en ella, y ese fallo sale en el primer cálculo, que
    sin esta prueba sería el de la primera época con la ventana ya abierta. Leer
    el resultado obliga a esperarlo, porque los cálculos en la tarjeta son
    asíncronos y un error suyo puede no aparecer hasta la siguiente
    sincronización. Si algo falla se avisa y se sigue en la CPU, en lugar de
    terminar con una traza.

    El tope del enjambre depende del dispositivo, así que las casillas se
    rehacen aquí: las del arranque se montaron con el dispositivo por omisión,
    antes de saber cuál hay."""
    analizador = argparse.ArgumentParser(
        description="TalleRNN: un enjambre de redes recurrentes que entrenan "
                    "en paralelo y difieren en una sola cosa.")
    analizador.add_argument(
        "--cpu", action="store_true",
        help="entrena en la CPU aunque haya GPU. En la CPU las corridas son "
             "reproducibles entre máquinas; en la GPU, la misma semilla puede "
             "dar números distintos en los últimos dígitos.")
    opciones = analizador.parse_args()

    _elegir_dispositivo(opciones.cpu)
    motor.seleccion = {
        modulo: gen.seleccion_defecto(modulo, motor.dispositivo)
        for modulo in config.MODULOS}


def _elegir_dispositivo(forzar_cpu: bool) -> None:
    """La GPU si existe y calcula, la CPU si no o si se pidió."""
    if forzar_cpu:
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
    """En qué dispositivo se está calculando: "GPU" o "CPU", y nada más.

    Lo usan la barra global y los avisos de las casillas. El alumno tiene que
    poder saberlo sin mirar la consola, porque en la GPU la corrida no se repite
    dígito a dígito y eso explica que la misma semilla dé números algo distintos
    en otra máquina (D50).

    Lo que ya no dice, y por qué. Decía además la marca y el modelo de la tarjeta
    y el tope de redes del dispositivo —"GPU: NVIDIA GeForce RTX 3060 (tope
    8)"—, como pedía §8.2 de la especificación. La marca y el modelo no cambian
    nada de lo que el alumno hace, y el tope solo importa en el momento en que
    marca una casilla de más, que es cuando el aviso se lo dice con su número.
    Ese renglón es el que tiene que ceder sitio en la banda de arriba: con el
    texto largo, la línea de qué resuelve el problema y el dispositivo no caben
    juntos cuando a la derecha hay logo."""
    return "GPU" if motor.dispositivo == config.DISPOSITIVO_GPU else "CPU"


def cerrar() -> None:
    """Para los dos hilos, en orden, y dice cuántos paquetes se tiraron por
    pertenecer a un enjambre que ya no era el vigente. Es un número de salud del
    canal: uno que sube despacio es lo normal, uno grande dice que algo
    reinicia el enjambre más de lo que debería."""
    print("[cierre] parando el hilo de entrenamiento")
    _detener_hilo()
    print("[cierre] parando el hilo visual")
    visualizador.detener_hilo(config.TIMEOUT_JOIN_VISUAL_S)
    print(f"[cierre] paquetes visuales tirados por ser de otro enjambre: "
          f"{_paquetes_superados}")
