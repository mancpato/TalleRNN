"""
visualizador.py — TalleRNN
El hilo visual y su canal de dos colas. Recibe una petición autocontenida con la
copia de los pesos de las redes al final de una época, reconstruye cada red a
partir de esa copia y le calcula la sonda del gradiente paso a paso
(`sonda.py`); de la red seleccionada calcula además el estado y las compuertas
de una muestra (`inspeccion.py`) y el espectro de su matriz recurrente
(`espectro.py`). Devuelve un paquete por su cola; quien lo aplica es el hilo
principal.

Qué se calcula de todas las redes y qué solo de una. La sonda, de todas y en
cada época: cada fila del mapa de gradiente es una época de una red, y una fila
que falte deja un hueco permanente (D30). El estado, las compuertas y el
espectro, solo de la red seleccionada, porque son el detalle de una sola red y
es lo único que el panel dibuja (D58). Cambiar de red seleccionada pide otra vez
la época actual, para que su detalle se vea sin esperar a la época siguiente.

Por qué el detalle viaja aparte de la sonda. La sonda de una época es de esa
época y de todas las redes; el detalle es de la red seleccionada y de la última
época en que esa red tuvo pesos válidos, que no es la misma cuando esa red
divergió (D12, D78). Mezclarlos obligaría a dibujar el detalle de una época en
la fila de otra, o a dejar el panel vacío para siempre en cuanto la red
seleccionada divergiera.

Por qué la petición es autocontenida y no una referencia al enjambre. Este
archivo no importa `app` ni `estados`, así que no puede leer el enjambre que
está entrenando, y eso es deliberado: el hilo de entrenamiento escribe en él
—añade cifras al historial y copias de pesos— mientras el visual trabajaría
sobre él. Quien ensambla la petición es el hilo de entrenamiento, con los
tensores que acaba de clonar, y a partir de ahí nadie más los toca.

Por qué la sonda va en la CPU aunque el entrenamiento vaya en la GPU. Está
medido: la sonda son T llamadas seguidas con un lote de 64, así que lo que
domina es lanzar cada operación y no calcularla, y en la GPU sale más lenta que
en la CPU —0.29 s contra 0.20 s en la suma con T=200. Dejar el hilo visual fuera
de la tarjeta además la deja entera para entrenar (D19). La petición llega con
los tensores ya en la CPU; moverlos es trabajo del que la ensambla.

Por qué este hilo no descarta peticiones viejas. En TalleCNN el hilo visual
drenaba su cola y se quedaba con la última, porque lo que dibujaba era el estado
actual del enjambre y una petición vieja era información caducada. Aquí no: cada
época es una fila del mapa de calor, y una fila que se tire deja un hueco
permanente en el dibujo. El hilo procesa en orden y sin saltarse ninguna. Lo que
sí se descarta es lo que pertenece a un enjambre que ya no existe, y eso lo hace
el hilo principal comparando la clave completa del paquete, más un vaciado de la
cola de peticiones cuando el enjambre se rehace.
"""

import queue
import threading
import time
from typing import NamedTuple, Optional

import torch

import config
import datos
import espectro
import generacion
import inspeccion
import memoria
import profundidad
import sonda

# La sonda se calcula siempre aquí, sea cual sea el dispositivo del
# entrenamiento. La razón, medida, está en la cabecera del archivo.
DISPOSITIVO_VISUAL = "cpu"


class ClaveVisual(NamedTuple):
    """Qué estado describe una petición. Viaja con ella de ida y vuelve con el
    paquete, y el hilo visual la transporta sin interpretarla: no compara sus
    campos ni decide nada con ellos.

    Son cuatro campos y ninguno sobra. El token dice de qué enjambre es: cambia
    cuando se reinicia o se toca la perilla, el módulo, la semilla o el
    problema, y sin él un paquete de la corrida anterior se aplicaría como si
    fuera de ésta. La época dice qué fila del mapa es: el token no cambia de una
    época a la siguiente, así que comparar solo por token dejaría pasar un
    paquete de la época tres como si fuera el de la cuatro. Y la muestra y la
    red seleccionada, porque el paquete trae además el detalle de UNA red sobre
    UNA muestra: sin esos campos, cambiarlas no pediría nada —la petición de esa
    época ya se habría publicado— y la pantalla seguiría enseñando el detalle
    anterior con el control movido.

    La red seleccionada entra aquí y no en el token, que es lo que la distingue
    de los cuatro de arriba: cambiarla no invalida el enjambre ni tira nada de
    lo que ya llegó, solo pide una cosa más (spec §10).

    Es un tipo con nombre y no una tupla desnuda porque cruza un hilo: quien
    añada un campo dentro de unos meses necesita ver el contrato y no deducirlo
    del sitio donde se desempaqueta."""
    token:        int
    epoca:        int
    muestra:      int
    seleccionada: int


class ClaveMatriz(NamedTuple):
    """Qué matriz de memoria describe una petición, y la clave con que su
    paquete vuelve. De qué enjambre es, de qué época son los pesos, de qué
    muestra del lote de sonda y de qué red.

    Es un tipo aparte y no un campo más en la clave de la sonda, aunque las dos
    viajen por las mismas colas. La matriz se pide a mano y la sonda sale sola en
    cada época, así que una clave común tendría un campo que a la mitad de los
    paquetes no le dice nada, y un campo que no significa nada es un campo que se
    olvida de llenar sin que nada avise."""
    token:        int
    epoca:        int
    muestra:      int
    seleccionada: int


class EntradaRed(NamedTuple):
    """Una red del enjambre, reducida a lo que hace falta para reconstruirla.

    No lleva la red viva, y no llevarla hace imposible tocarla por descuido: la
    red que entrena es del hilo de entrenamiento y el visual trabaja solo con la
    copia de los pesos.

    `copia` es el diccionario de pesos ya clonado y ya en la CPU que el hilo de
    entrenamiento guardó al cerrar la época. Se comparte la referencia y no se
    vuelve a copiar: esos tensores nacen clonados y nadie los muta después.

    `epoca` es de qué época son esos pesos, y es de cada red y no de la
    petición: el detalle y la matriz de memoria se piden con la última copia de
    la red, y una red que divergió se quedó en una época anterior (D12). Es lo
    que el dibujo escribe al lado de cada vista (D78).

    `copia_cero` solo la lleva la red del detalle: son sus pesos de antes de
    entrenar, y existen porque la vista del espectro enseña dos planos, el de la
    época cero y el de la actual (spec §7.4). Pedirlos en la misma petición
    evita que el hilo principal tenga que guardar un espectro por red para
    siempre, cuando solo se dibuja el de una."""
    indice:     int     # su posición en el enjambre
    etiqueta:   str     # cómo se llama la red en pantalla
    tipo:       str     # tipo de celda, para reconstruirla
    copia:      dict
    unidades:   int     # el tamaño de su capa recurrente, para reconstruirla
    activacion: str     # la de su capa recurrente, para reconstruirla
    epoca:      int = 0
    copia_cero: Optional[dict] = None


class PeticionVisual(NamedTuple):
    """Lo que hay que calcular de una época, con todo dentro.

    La unidad de trabajo es la época completa del enjambre y no una red suelta:
    con una red por petición el mapa de una tendría una fila que el de otra
    todavía no, y el alumno compararía dos épocas distintas creyendo que compara
    dos arquitecturas.

    `redes` puede traer huecos en `None`: de la época en que una red diverge no
    se guarda copia de los pesos, porque con pesos que no son finitos la sonda
    no da nada que dibujar (D12). Ese hueco significa que esa red no tiene fila
    en esta época, que es distinto de que la fila haya fallado.

    `detalle` es la red seleccionada con su última copia válida, o `None` si no
    tiene ninguna. Su época puede ser anterior a la de la petición, y por eso va
    dentro de la propia entrada.

    El lote de sonda —las primeras 64 muestras del conjunto de prueba, siempre
    las mismas— viaja en cada petición y no se vuelve a construir aquí: es fijo
    durante toda la corrida, y si cambiara, la fila de una época no sería
    comparable con la de la anterior (D14)."""
    epoca:        int
    problema:     str
    redes:        tuple          # tupla de EntradaRed, o None en un hueco
    detalle:      Optional[EntradaRed]
    entrada:      object         # el lote de sonda, en la CPU
    objetivo:     object
    muestra:      int = 0        # qué muestra del lote se inspecciona
    seleccionada: int = 0        # qué red es la del detalle
    tamanio_vocabulario: int = 0
    # En las manchas, la entrada de TODO el tramo de prueba, en la CPU: la vista
    # de la predicción dibuja la serie entera y el lote de sonda son solo sus
    # 64 primeros meses. `None` en los demás problemas.
    serie_entrada: object = None


class ResultadoSonda(NamedTuple):
    """La sonda de una red en una época.

    `sonda` lleva la norma del gradiente respecto al estado oculto en cada paso
    y, en la LSTM, también respecto a la celda, como {"h": tupla de números,
    "c": tupla o None}. Son números y no tensores a propósito: así el paquete
    cruza la frontera sin arrastrar PyTorch, y quien lo dibuja no tiene que
    importar torch para leerlo. Es `None` cuando esa red no tenía copia en esta
    época o cuando el cálculo falló, y para distinguir los dos casos está
    `error`.

    `profundidad` es la sonda lineal de la profundidad de los paréntesis
    (`profundidad.py`), como {"h": {"lectura": tupla de T números, "r2": número
    o None}, "c": lo mismo o None}, y es `None` en los demás problemas, donde la
    cantidad que lee no existe. Va en el resultado de cada red y no en el
    detalle porque su vista dibuja todas las redes, como la señal de error
    (D152), mientras el detalle es de una sola (D98). La lectura es la de la
    muestra que se está mirando, así que cambiar de muestra vuelve a pedir la
    época actual, que es lo que ya hacía el detalle.

    `prediccion_serie` es, en las manchas, lo que la red predice para cada mes
    del tramo de prueba, en la escala normalizada con que entrena, y `None` en
    los demás problemas. Va aquí por lo mismo que la profundidad: su vista dibuja
    todas las redes (D160). No depende de la muestra.

    `generado` es, en el texto, lo que la red escribe detrás de la ventana de la
    muestra elegida (`generacion.generar`), como {"indices": tupla, "prob_primero":
    número}, y `None` en los demás problemas. Va aquí por lo mismo: su vista
    dibuja todas las redes (D166). Depende de la muestra, como la profundidad."""
    indice:      int
    etiqueta:    str
    sonda:       Optional[dict]
    error:       Optional[str]
    profundidad: Optional[dict] = None
    prediccion_serie: Optional[tuple] = None
    generado:    Optional[dict] = None


class ResultadoDetalle(NamedTuple):
    """Lo que se ve por dentro de la red seleccionada, sobre la muestra elegida.

    `estado` lleva su estado en cada paso y por unidad, y `compuertas` las que
    su celda tenga —entrada y olvido en la LSTM, reinicio y actualización en la
    GRU, ninguna en la RNN simple—, las dos como diccionarios de tuplas de
    tuplas. `prediccion` es lo que la red predice para esa muestra, para la
    línea que la caracteriza en pantalla; en el texto no existe, y lo que esa
    línea dice es `mas_probable`, el carácter que la red da por más probable
    detrás de la ventana con su probabilidad, como (índice, probabilidad).

    `espectro` y `espectro_cero` son los eigenvalores de su matriz recurrente y
    su mayor valor singular con los pesos de esta época y con los de la época
    cero (`espectro.py`). Son `None` cuando la red no tiene una sola matriz
    recurrente, que es el caso de la GRU y de la LSTM, y eso no es un error: es
    que la vista no existe para ella.

    `epoca` es la de los pesos con que se calculó todo esto, que es la última
    válida de esa red y no tiene por qué ser la de la petición (D78)."""
    indice:        int
    etiqueta:      str
    epoca:         int
    estado:        Optional[dict] = None
    compuertas:    Optional[dict] = None
    prediccion:    Optional[float] = None
    mas_probable:  Optional[tuple] = None
    espectro:      Optional[dict] = None
    espectro_cero: Optional[dict] = None
    error:         Optional[str] = None


class PaqueteVisual(NamedTuple):
    """Lo calculado de una época, listo para que la interfaz lo guarde.

    Repite la época, la muestra y la red seleccionada para que el paquete se
    entienda por sí solo: cuando el hilo principal lo saca de la cola, la
    petición que lo originó puede haber sido ya descartada."""
    epoca:        int
    sondas:       tuple           # tupla de ResultadoSonda
    detalle:      Optional[ResultadoDetalle] = None
    muestra:      int = 0
    seleccionada: int = 0
    marcas:       tuple = ()
    objetivo:     Optional[float] = None
    # La profundidad real de la muestra en cada paso, en los paréntesis: la
    # curva contra la que se miran las lecturas de las redes. Vacía en los demás
    # problemas. Viaja calculada y no se recalcula al dibujar, para que la curva
    # negra y las de las redes salgan del mismo tensor de entrada.
    profundidad_real: tuple = ()


class PeticionMatriz(NamedTuple):
    """La matriz de memoria de una muestra, para la red seleccionada y para
    todos los estados que tenga.

    Se calculan los dos estados de la LSTM de una vez, aunque en pantalla solo
    se vea uno: el selector entre el oculto y la celda cambia lo que se dibuja y
    no tiene por qué esperar entre uno y diez segundos a que se recalcule lo que
    ya se podía haber calculado (D53).

    `entrada` es la secuencia de UNA muestra, (T, canales), ya en la CPU.
    `canales` dice qué componentes entran en la norma: en la suma, solo el del
    número (D27)."""
    epoca:        int
    muestra:      int
    seleccionada: int
    problema:     str
    red:          EntradaRed
    entrada:      object
    canales:      object
    tamanio_vocabulario: int = 0


class ResultadoMatriz(NamedTuple):
    """Las matrices de la red: {"h": filas, "c": filas o None}, cada una una
    tupla de tuplas de números.

    Números y no tensores, como en la sonda: así el paquete cruza la frontera sin
    arrastrar PyTorch y quien lo dibuja no tiene que importar torch para
    leerlo."""
    indice:    int
    etiqueta:  str
    matrices:  Optional[dict]
    error:     Optional[str]
    epoca:     int = 0


class PaqueteMatriz(NamedTuple):
    """La matriz de una época, una muestra y una red, lista para dibujar."""
    epoca:        int
    muestra:      int
    seleccionada: int
    marcas:       tuple
    resultado:    Optional[ResultadoMatriz]


def calcular_matrices(peticion: PeticionMatriz) -> PaqueteMatriz:
    """Calcula la matriz de memoria de la red seleccionada para una muestra.

    Es lo más caro que el hilo visual hace: de uno a diez segundos, de tres a
    catorce veces lo que cuesta una época en la GPU (D26). Por eso se pide a
    mano y no en cada época, y por eso corre aquí: la interfaz sigue
    respondiendo mientras este hilo calcula.

    El fallo se captura, como en la sonda: deja el resultado en `None` con el
    motivo escrito en lugar de tumbar el hilo."""
    entrada = peticion.red
    # Las mismas marcas que las demás vistas con eje de pasos, por la misma
    # función: la matriz pedía aquí las de la suma —los pasos donde el canal de
    # la marca vale uno—, y en los paréntesis ese canal es el del paréntesis que
    # cierra, así que debajo de la matriz salía un triángulo por cada cierre, y
    # también en una cadena balanceada, donde no tiene que haber ninguno
    # (D153).
    marcas = _marcas_de_la_muestra(peticion.problema, peticion.entrada)
    try:
        red = sonda.reconstruir(peticion.problema, entrada.tipo, entrada.copia,
                                peticion.tamanio_vocabulario,
                                entrada.unidades, entrada.activacion)
        x = red.entrada_recurrente(peticion.entrada.unsqueeze(0))[0]
        matrices = {}
        for cual in memoria.estados_de_una_red(red):
            matriz = memoria.matriz_de_memoria(
                memoria.estados_de(red, cual), x, red.unidades,
                peticion.canales)
            matrices[cual] = tuple(tuple(fila) for fila in matriz.tolist())
        matrices.setdefault("c", None)
        resultado = ResultadoMatriz(
            indice=entrada.indice, etiqueta=entrada.etiqueta,
            matrices=matrices, error=None, epoca=entrada.epoca)
    except Exception as e:
        print(f"[visual] matriz de la época {peticion.epoca}, muestra "
              f"{peticion.muestra}, red {entrada.etiqueta}: sin matriz por "
              f"error — {e!r}")
        resultado = ResultadoMatriz(
            indice=entrada.indice, etiqueta=entrada.etiqueta,
            matrices=None, error=repr(e), epoca=entrada.epoca)
    return PaqueteMatriz(epoca=peticion.epoca, muestra=peticion.muestra,
                         seleccionada=peticion.seleccionada, marcas=marcas,
                         resultado=resultado)


def calcular_paquete(peticion: PeticionVisual) -> PaqueteVisual:
    """Calcula la sonda de todas las redes de una época y el detalle de la
    seleccionada. Función pura respecto al estado del programa: solo lee lo que
    trae la petición y devuelve el resultado, sin escribir en ninguna cola ni en
    el enjambre.

    El fallo se captura por red y no por paquete. Una red que falla deja su
    resultado en `None` con el motivo escrito, y las demás se calculan igual:
    tumbar el programa entero, o perder todas las filas, porque una red dio un
    error es desproporcionado en una herramienta de aula. Silenciarlo sería
    peor, de ahí el aviso en consola y el campo `error`."""
    sondas = []
    for entrada in peticion.redes:
        if entrada is None:
            continue
        try:
            red = _reconstruir_en_la_cpu(peticion, entrada)
            resultado = sonda.calcular(red, peticion.entrada,
                                       peticion.objetivo, peticion.problema)
            sondas.append(ResultadoSonda(
                indice=entrada.indice, etiqueta=entrada.etiqueta,
                sonda={clave: (tuple(v.tolist()) if v is not None else None)
                       for clave, v in resultado.items()},
                error=None,
                profundidad=(profundidad.calcular(red, peticion.entrada,
                                                  peticion.muestra)
                             if peticion.problema == "parentesis" else None),
                prediccion_serie=_predecir_la_serie(red, peticion),
                generado=_generar_texto(red, peticion)))
        except Exception as e:
            print(f"[visual] época {peticion.epoca}, red {entrada.etiqueta}: "
                  f"sin sonda por error — {e!r}")
            sondas.append(ResultadoSonda(indice=entrada.indice,
                                         etiqueta=entrada.etiqueta,
                                         sonda=None, error=repr(e)))

    muestra = peticion.entrada[peticion.muestra]
    return PaqueteVisual(
        epoca=peticion.epoca, sondas=tuple(sondas),
        detalle=_calcular_detalle(peticion, muestra),
        muestra=peticion.muestra, seleccionada=peticion.seleccionada,
        marcas=_marcas_de_la_muestra(peticion.problema, muestra),
        objetivo=float(peticion.objetivo[peticion.muestra])
        if peticion.objetivo.dim() == 1 else None,
        profundidad_real=(
            tuple(datos.profundidad_parentesis(muestra).tolist())
            if peticion.problema == "parentesis" else ()))


def _predecir_la_serie(red, peticion: PeticionVisual):
    """Lo que la red predice para cada mes del tramo de prueba de las manchas,
    como tupla de números en la escala normalizada, o `None` si la petición no
    trae la serie. Una sola pasada hacia delante, sin gradientes: son unos
    cuatrocientos setenta meses y la red ya está reconstruida en la CPU para la
    sonda."""
    if peticion.serie_entrada is None:
        return None
    with torch.no_grad():
        return tuple(red(peticion.serie_entrada).tolist())


def _generar_texto(red, peticion: PeticionVisual):
    """Lo que la red escribe detrás de la ventana de la muestra elegida, en el
    texto, o `None` en los demás problemas. La longitud, la temperatura y la
    semilla son las de `config` y las mismas en todas las épocas (D166)."""
    if peticion.problema != "texto":
        return None
    return generacion.generar(red, peticion.entrada[peticion.muestra],
                              config.LARGO_GENERADO,
                              config.SEMILLA_GENERADO,
                              config.TEMPERATURA_GENERADO)


def _marcas_de_la_muestra(problema: str, muestra) -> tuple:
    """Qué posiciones de la muestra llevan el triángulo debajo de las vistas.

    En la suma son las dos marcas, los pasos cuyo número entra en la suma. En
    los paréntesis es la primera violación de una cadena no balanceada, que es
    la dependencia larga del problema: el paso que la red tiene que recordar
    durante todo el resto de la cadena. Una cadena balanceada no tiene ninguna y
    no lleva marca (D153), y eso es información y no un hueco: la ausencia del
    triángulo dice que la cadena está bien formada.

    En las manchas y en el texto ninguna: la ventana no tiene un mes ni un
    carácter que sea el que hay que recordar."""
    if problema == "suma":
        return tuple(memoria.marcas_de(muestra))
    if problema == "parentesis":
        paso = datos.primera_violacion(muestra)
        return () if paso is None else (paso,)
    return ()


def _calcular_detalle(peticion: PeticionVisual, muestra):
    """El detalle de la red seleccionada sobre la muestra elegida: su estado,
    sus compuertas, lo que predice y el espectro de su matriz recurrente en la
    época cero y en la suya.

    Son baratos —no hay gradientes en ninguno— y por eso van en el paquete de
    cada época en lugar de pedirse a mano: así se ven en vivo mientras el
    enjambre entrena (D58). La matriz de memoria es la única que se pide a mano,
    porque cuesta segundos."""
    entrada = peticion.detalle
    if entrada is None:
        return None
    try:
        red = _reconstruir_en_la_cpu(peticion, entrada)
        espectro_cero = None
        if entrada.copia_cero is not None:
            red_cero = _reconstruir_en_la_cpu(
                peticion, entrada._replace(copia=entrada.copia_cero))
            espectro_cero = espectro.espectro_de_la_red(red_cero)
        return ResultadoDetalle(
            indice=entrada.indice, etiqueta=entrada.etiqueta,
            epoca=entrada.epoca,
            estado=_a_numeros(inspeccion.estados_por_paso(red, muestra)),
            compuertas=_a_numeros(inspeccion.compuertas_de(red, muestra)),
            prediccion=(inspeccion.prediccion(red, muestra)
                        if peticion.problema != "texto" else None),
            mas_probable=(inspeccion.mas_probable(red, muestra)
                          if peticion.problema == "texto" else None),
            espectro=espectro.espectro_de_la_red(red),
            espectro_cero=espectro_cero)
    except Exception as e:
        print(f"[visual] época {peticion.epoca}, detalle de "
              f"{entrada.etiqueta}: sin vistas por error — {e!r}")
        return ResultadoDetalle(indice=entrada.indice,
                                etiqueta=entrada.etiqueta,
                                epoca=entrada.epoca, error=repr(e))


def _reconstruir_en_la_cpu(peticion: PeticionVisual, entrada: EntradaRed):
    """Reconstruye una red de la petición y comprueba que quedó en la CPU.

    Se comprueba en lugar de darlo por hecho: si algún día la petición llegara
    con pesos de la GPU, la sonda se calcularía allí y la constante de arriba
    quedaría mintiendo sin que nada avise."""
    red = sonda.reconstruir(peticion.problema, entrada.tipo, entrada.copia,
                            peticion.tamanio_vocabulario,
                            entrada.unidades, entrada.activacion)
    dispositivo = next(red.parameters()).device.type
    if dispositivo != DISPOSITIVO_VISUAL:
        raise RuntimeError(
            f"la red {entrada.etiqueta!r} se reconstruyó en {dispositivo!r}, "
            f"pero el hilo visual calcula en {DISPOSITIVO_VISUAL!r}: la "
            f"petición tiene que llegar con los pesos ya movidos a la CPU")
    return red


def _a_numeros(mapas):
    """Pasa un diccionario de tensores a uno de tuplas de tuplas, para que el
    paquete cruce la frontera sin arrastrar PyTorch. Un `None` pasa tal cual, y
    lo mismo un valor `None` dentro del diccionario: la celda solo existe en la
    LSTM."""
    if mapas is None:
        return None
    return {clave: (tuple(tuple(fila) for fila in valor.tolist())
                    if valor is not None else None)
            for clave, valor in mapas.items()}


# ── El hilo y su canal ───────────────────────────────────────────────────────
#
# De aquí abajo todo es maquinaria de concurrencia y ni una línea de cálculo. El
# cálculo es `calcular_paquete`, que sigue siendo puro y no sabe que hay un hilo
# llamándolo.

# Ninguna de las dos colas tiene límite, y es deliberado: una cola acotada
# bloquearía a quien publica, y quien publica es el hilo de entrenamiento. El
# entrenamiento no se puede quedar esperando a que el visual se ponga al día.
# Lo que acota el crecimiento es que una corrida tiene un número fijo de épocas
# y cada petición lleva unos miles de parámetros por red.
cola_peticiones = queue.Queue()   # (ClaveVisual, PeticionVisual)
cola_paquetes = queue.Queue()     # (ClaveVisual, PaqueteVisual)

# La parada es doble y hacen falta las dos cosas. El aviso solo no despierta a
# un hilo bloqueado esperando una petición, y ponerle plazo a esa espera sería
# un sondeo que despierta a un hilo que casi nunca tiene nada que hacer. La
# petición vacía despierta al que espera; el aviso corta entre sacar el trabajo
# de la cola y empezarlo, cuando el hilo ya lo tiene en la mano.
evento_parada = threading.Event()

hilo_visual = None


def arrancar_hilo() -> None:
    """Arranca el hilo visual si no hay uno vivo. Es idempotente a propósito:
    los sitios desde los que se puede querer arrancar son varios y ninguno sabe
    lo que hicieron los otros. Un segundo hilo leyendo de la misma cola daría
    dos lectores compitiendo y paquetes fuera de orden.

    El aviso de parada se limpia antes de crear el hilo: si quedara puesto de
    una parada anterior, el hilo nuevo moriría en la primera petición que
    atendiera, y lo haría en silencio.

    Es un hilo de servicio, así que si la ventana se cierra sin pasar por la
    parada ordenada el proceso no se queda colgado esperándolo."""
    global hilo_visual
    if hilo_visual is not None and hilo_visual.is_alive():
        return
    evento_parada.clear()
    hilo_visual = threading.Thread(target=_bucle, name="hilo-visual",
                                   daemon=True)
    hilo_visual.start()


def _bucle() -> None:
    """Espera una petición, la calcula y publica el paquete, en orden y sin
    saltarse ninguna. El porqué de no descartar está en la cabecera del
    archivo."""
    while True:
        item = cola_peticiones.get()     # espera, sin sondeo
        if item is None:                 # la petición vacía es la señal de fin
            return
        # Segundo punto de corte, entre tener el trabajo y empezarlo. Sin él,
        # una parada que llega justo aquí pagaría el cálculo entero de una
        # época antes de morir, y quien espera agotaría su plazo por nada.
        if evento_parada.is_set():
            return

        clave, peticion = item
        try:
            # Las dos clases de trabajo viajan por la misma cola y se distinguen
            # por el tipo de la petición: la sonda de una época, que sale sola, y
            # la matriz de memoria de una muestra, que se pide a mano.
            if isinstance(peticion, PeticionMatriz):
                paquete = calcular_matrices(peticion)
            else:
                paquete = calcular_paquete(peticion)
        except Exception as e:
            # El hilo no puede morir aquí. Un hilo visual muerto deja el
            # programa sin ninguna señal: la interfaz responde, el
            # entrenamiento sigue, y el mapa del gradiente simplemente se
            # queda sin filas nuevas. Esto es distinto del fallo de una red,
            # que `calcular_paquete` ya atrapa y deja sin sonda: lo de aquí es
            # que falle la llamada entera.
            print(f"[visual] petición {clave} descartada por error en el "
                  f"cálculo — {e!r}")
            continue
        cola_paquetes.put((clave, paquete))


def vaciar_peticiones() -> int:
    """Tira las peticiones que todavía no se han atendido y devuelve cuántas.

    La llama el hilo principal cuando el enjambre deja de ser el que originó
    esas peticiones. Sin esto, el hilo visual se pasaría unos segundos
    calculando filas de una corrida que ya no existe mientras la nueva espera
    detrás. Lo que ya tenga en la mano no se puede cancelar, y para eso está la
    comparación de clave del lado del hilo principal.

    Se llama en reposo, cuando nadie está publicando, así que vaciar no deja
    nada a medias."""
    tiradas = 0
    while True:
        try:
            item = cola_peticiones.get_nowait()
        except queue.Empty:
            return tiradas
        if item is None:
            # La señal de fin no se tira: se devuelve a la cola, porque quien
            # la puso está esperando a que el hilo muera.
            cola_peticiones.put(None)
            return tiradas
        tiradas += 1


def detener_hilo(plazo: float) -> bool:
    """Pide la parada y espera hasta `plazo` segundos. Devuelve si el hilo
    murió.

    No lanza nunca: se llama al cerrar el programa, y una excepción en el camino
    de salida convertiría un cierre lento en un cierre roto. Si el hilo no muere
    a tiempo lo dice por consola con el tiempo que esperó de verdad, que es lo
    que distingue "está calculando una sonda larga" de "se quedó bloqueado en
    otra parte"."""
    global hilo_visual
    if hilo_visual is None:
        return True

    evento_parada.set()
    cola_peticiones.put(None)

    t0 = time.perf_counter()
    hilo_visual.join(plazo)
    esperado = time.perf_counter() - t0

    if hilo_visual.is_alive():
        print(f"[visual] el hilo sigue vivo tras esperar {esperado:.2f} s "
              f"(plazo={plazo} s). Es un hilo de servicio, así que no impedirá "
              f"el cierre, pero puede publicar un paquete tardío.")
        return False
    print(f"[visual] hilo detenido en {esperado * 1000:.0f} ms")
    return True
