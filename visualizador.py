"""
visualizador.py — TalleRNN
El hilo visual y su canal de dos colas. Recibe una petición autocontenida con
la copia de los pesos de las dos redes al final de una época, reconstruye cada
red a partir de esa copia y le calcula la sonda del gradiente paso a paso
(`sonda.py`), el estado y las compuertas de una muestra (`inspeccion.py`) y el
espectro de su matriz recurrente (`espectro.py`). Devuelve un paquete por su
cola; quien lo aplica es el hilo principal.

Por qué la petición es autocontenida y no una referencia al par. Este archivo
no importa `app` ni `estados`, así que no puede leer el par que está
entrenando, y eso es deliberado: el hilo de entrenamiento escribe en el par
—añade cifras al historial y copias de pesos— mientras el visual trabajaría
sobre él. Quien ensambla la petición es el hilo de entrenamiento, con los
tensores que acaba de clonar, y a partir de ahí nadie más los toca.

Por qué la sonda va en la CPU aunque el entrenamiento vaya en la GPU. Está
medido: la sonda son T llamadas seguidas con un lote de 64, así que lo que
domina es lanzar cada operación y no calcularla, y en la GPU sale más lenta que
en la CPU —0.29 s contra 0.20 s en la suma con T=200. Dejar el hilo visual
fuera de la tarjeta además la deja entera para entrenar (D19). La petición llega
con los tensores ya en la CPU; moverlos es trabajo del que la ensambla.

Por qué este hilo no descarta peticiones viejas. En TalleCNN el hilo visual
drenaba su cola y se quedaba con la última, porque lo que dibujaba era el estado
actual del enjambre y una petición vieja era información caducada. Aquí no: cada
época es una fila del mapa de calor, y una fila que se tire deja un hueco
permanente en el dibujo. El hilo procesa en orden y sin saltarse ninguna. Lo que
sí se descarta es lo que pertenece a un par que ya no existe, y eso lo hace el
hilo principal comparando la clave completa del paquete, más un vaciado de la
cola de peticiones cuando el par se rehace.
"""

import queue
import threading
import time
from typing import NamedTuple, Optional

import espectro
import inspeccion
import memoria
import modelos
import sonda

# La sonda se calcula siempre aquí, sea cual sea el dispositivo del
# entrenamiento. La razón, medida, está en la cabecera del archivo.
DISPOSITIVO_VISUAL = "cpu"


class ClaveVisual(NamedTuple):
    """Qué estado describe una petición. Viaja con ella de ida y vuelve con el
    paquete, y el hilo visual la transporta sin interpretarla: no compara sus
    campos ni decide nada con ellos.

    Son los tres campos y ninguno sobra. El token dice de qué par es: cambia
    cuando se reinicia o se toca la perilla, el módulo, la semilla o el
    problema, y sin él un paquete de la corrida anterior se aplicaría como si
    fuera de esta. La época dice qué fila del mapa es: el token no cambia de una
    época a la siguiente, así que comparar solo por token dejaría pasar un
    paquete de la época tres como si fuera el de la cuatro. Y la muestra, porque
    el paquete trae además el estado y las compuertas de UNA muestra: sin ese
    campo, cambiar de muestra en reposo no pediría nada y la pantalla seguiría
    enseñando la anterior con el control movido.

    Es un tipo con nombre y no una tupla desnuda porque cruza un hilo: quien
    añada un tercer campo dentro de unos meses necesita ver el contrato y no
    deducirlo del sitio donde se desempaqueta."""
    token:   int
    epoca:   int
    muestra: int


class ClaveMatriz(NamedTuple):
    """Qué matriz de memoria describe una petición, y la clave con que su
    paquete vuelve. Tres campos: de qué par es, de qué época son los pesos y de
    qué muestra del lote de sonda.

    Es un tipo aparte y no un campo más en la clave de la sonda, aunque las dos
    viajen por las mismas colas. La matriz se pide a mano y la sonda sale sola en
    cada época, así que una clave común tendría un campo que a la mitad de los
    paquetes no le dice nada, y un campo que no significa nada es un campo que se
    olvida de llenar sin que nada avise."""
    token:   int
    epoca:   int
    muestra: int


class EntradaRed(NamedTuple):
    """Una de las dos redes del par, reducida a lo que hace falta para
    reconstruirla.

    No lleva la red viva, y no llevarla hace imposible tocarla por descuido: la
    red que entrena es del hilo de entrenamiento y el visual trabaja solo con la
    copia de los pesos.

    `copia` es el diccionario de pesos ya clonado y ya en la CPU que el hilo de
    entrenamiento guardó al cerrar la época. Se comparte la referencia y no se
    vuelve a copiar: esos tensores nacen clonados y nadie los muta después.

    `epoca` es de qué época son esos pesos, y es de cada red y no de la
    petición: la matriz de memoria se pide con la última copia de cada una, y
    una red que divergió se quedó en una época anterior (D12). Es lo que el
    dibujo escribe al lado de cada matriz."""
    indice:   int     # 0 o 1, el orden del par
    etiqueta: str     # cómo se llama la red en pantalla
    tipo:     str     # tipo de celda, para reconstruirla
    copia:    dict
    epoca:    int = 0  # de qué época son esos pesos


class PeticionVisual(NamedTuple):
    """Lo que hay que calcular de una época, con todo dentro.

    La unidad de trabajo es la época completa del par y no una red suelta: con
    una red por petición el mapa de una tendría una fila que el de la otra
    todavía no, y el alumno compararía dos épocas distintas creyendo que compara
    dos arquitecturas.

    `redes` puede traer un hueco en `None`: de la época en que una red diverge no
    se guarda copia de los pesos, porque con pesos que no son finitos la sonda no
    da nada que dibujar (D12). Ese hueco significa que esa red no tiene fila en
    esta época, que es distinto de que la fila haya fallado.

    El lote de sonda —las primeras 64 muestras del conjunto de prueba, siempre
    las mismas— viaja en cada petición y no se vuelve a construir aquí: es fijo
    durante toda la corrida, y si cambiara, la fila de una época no sería
    comparable con la de la anterior (D14)."""
    epoca:       int
    problema:    str
    redes:       tuple          # tupla de EntradaRed, o None en un hueco
    entrada:     object         # el lote de sonda, en la CPU
    objetivo:    object
    muestra:     int = 0        # qué muestra del lote se inspecciona
    tamanio_vocabulario: int = 0


class ResultadoRed(NamedTuple):
    """La sonda de una red en una época.

    `estado` lleva el estado de la red en cada paso de la muestra elegida, por
    unidad, y `compuertas` las de entrada y olvido de la LSTM; las dos como
    diccionarios de tuplas de tuplas. Se calculan en cada época y en el mismo
    paquete que la sonda, porque son baratas —no hay gradientes— y porque así se
    ven en vivo mientras el par entrena (D58). `prediccion` es lo que la red
    predice para esa muestra, para la línea que la caracteriza en pantalla.

    `sonda` lleva la norma del gradiente respecto al estado oculto en cada paso
    y, en la LSTM, también respecto a la celda, como {"h": tupla de números,
    "c": tupla o None}. Son números y no tensores a propósito: así el paquete
    cruza la frontera sin arrastrar PyTorch, y quien lo dibuja no tiene que
    importar torch para leerlo. Es `None` cuando esa red no tenía copia en esta
    época o cuando el cálculo falló, y para distinguir los dos casos está
    `error`.

    `espectro` lleva los eigenvalores de la matriz recurrente y su mayor valor
    singular (`espectro.py`), y viaja en el mismo paquete que el estado y las
    compuertas por la misma razón: es barato y así la vista se ve en vivo (D58).
    Es `None` cuando la red no tiene una sola matriz recurrente, que es el caso
    de la LSTM, y eso no es un error: es que la vista no existe para ella."""
    indice:     int
    etiqueta:   str
    sonda:      Optional[dict]
    error:      Optional[str]
    estado:     Optional[dict] = None
    compuertas: Optional[dict] = None
    prediccion: Optional[float] = None
    espectro:   Optional[dict] = None


class PaqueteVisual(NamedTuple):
    """Lo calculado de una época, listo para que la interfaz lo guarde.

    Repite la época para que el paquete se entienda por sí solo: cuando el hilo
    principal lo saca de la cola, la petición que lo originó puede haber sido ya
    descartada."""
    epoca:      int
    resultados: tuple           # tupla de ResultadoRed
    muestra:    int = 0
    marcas:     tuple = ()
    objetivo:   Optional[float] = None


class PeticionMatriz(NamedTuple):
    """La matriz de memoria de una muestra, para las dos redes y para todos los
    estados que cada una tenga.

    Se calculan los dos estados de la LSTM de una vez, aunque en pantalla solo
    se vea uno: el selector entre el oculto y la celda cambia lo que se dibuja y
    no tiene por qué esperar entre uno y diez segundos a que se recalcule lo que
    ya se podía haber calculado.

    `entrada` es la secuencia de UNA muestra, (T, canales), ya en la CPU.
    `canales` dice qué componentes entran en la norma: en la suma, solo el del
    número (D27)."""
    epoca:       int
    muestra:     int
    problema:    str
    redes:       tuple          # tupla de EntradaRed
    entrada:     object
    canales:     object
    tamanio_vocabulario: int = 0


class ResultadoMatriz(NamedTuple):
    """Las matrices de una red: {"h": filas, "c": filas o None}, cada una una
    tupla de tuplas de números, y las posiciones marcadas de la muestra.

    Números y no tensores, como en la sonda: así el paquete cruza la frontera sin
    arrastrar PyTorch y quien lo dibuja no tiene que importar torch para
    leerlo."""
    indice:    int
    etiqueta:  str
    matrices:  Optional[dict]
    error:     Optional[str]
    epoca:     int = 0


class PaqueteMatriz(NamedTuple):
    """Las matrices de una época y una muestra, listas para dibujar."""
    epoca:      int
    muestra:    int
    marcas:     tuple
    resultados: tuple


def calcular_matrices(peticion: PeticionMatriz) -> PaqueteMatriz:
    """Calcula la matriz de memoria de las dos redes para una muestra.

    Es lo más caro que el hilo visual hace: de uno a diez segundos para las dos
    redes, de tres a catorce veces lo que cuesta una época en la GPU (D26). Por
    eso se pide a mano y no en cada época, y por eso corre aquí: la interfaz
    sigue respondiendo mientras este hilo calcula.

    El fallo se captura por red, como en la sonda: una red que falla deja su
    resultado en `None` con el motivo escrito y la otra se calcula igual."""
    resultados = []
    marcas = ()
    for entrada in peticion.redes:
        if entrada is None:
            continue
        try:
            red = sonda.reconstruir(peticion.problema, entrada.tipo,
                                    entrada.copia,
                                    peticion.tamanio_vocabulario)
            x = red.entrada_recurrente(peticion.entrada.unsqueeze(0))[0]
            marcas = tuple(memoria.marcas_de(peticion.entrada))
            matrices = {}
            for cual in memoria.estados_de_una_red(red):
                matriz = memoria.matriz_de_memoria(
                    memoria.estados_de(red, cual), x, red.unidades,
                    peticion.canales)
                matrices[cual] = tuple(tuple(fila) for fila in matriz.tolist())
            matrices.setdefault("c", None)
            resultados.append(ResultadoMatriz(
                indice=entrada.indice, etiqueta=entrada.etiqueta,
                matrices=matrices, error=None, epoca=entrada.epoca))
        except Exception as e:
            print(f"[visual] matriz de la época {peticion.epoca}, muestra "
                  f"{peticion.muestra}, red {entrada.etiqueta}: sin matriz por "
                  f"error — {e!r}")
            resultados.append(ResultadoMatriz(
                indice=entrada.indice, etiqueta=entrada.etiqueta,
                matrices=None, error=repr(e), epoca=entrada.epoca))
    return PaqueteMatriz(epoca=peticion.epoca, muestra=peticion.muestra,
                         marcas=marcas, resultados=tuple(resultados))


def calcular_paquete(peticion: PeticionVisual) -> PaqueteVisual:
    """Calcula la sonda de las dos redes de una época. Función pura respecto al
    estado del programa: solo lee lo que trae la petición y devuelve el
    resultado, sin escribir en ninguna cola ni en el par.

    El fallo se captura por red y no por paquete. Una red que falla deja su
    resultado en `None` con el motivo escrito, y la otra se calcula igual: tumbar
    el programa entero, o perder las dos filas, porque una de las dos redes dio
    un error es desproporcionado en una herramienta de aula. Silenciarlo sería
    peor, de ahí el aviso en consola y el campo `error`."""
    resultados = []
    for entrada in peticion.redes:
        if entrada is None:
            continue
        try:
            red = sonda.reconstruir(peticion.problema, entrada.tipo,
                                    entrada.copia,
                                    peticion.tamanio_vocabulario)
            # La red se reconstruye donde están los pesos que le llegan, y la
            # petición los trae en la CPU. Se comprueba en lugar de darlo por
            # hecho: si algún día la petición llegara con pesos de la GPU, la
            # sonda se calcularía allí y la constante de arriba quedaría
            # mintiendo sin que nada avise.
            dispositivo = next(red.parameters()).device.type
            if dispositivo != DISPOSITIVO_VISUAL:
                raise RuntimeError(
                    f"la red {entrada.etiqueta!r} se reconstruyó en "
                    f"{dispositivo!r}, pero la sonda va en "
                    f"{DISPOSITIVO_VISUAL!r}: la petición tiene que llegar con "
                    f"los pesos ya movidos a la CPU")
            resultado = sonda.calcular(red, peticion.entrada,
                                       peticion.objetivo, peticion.problema)
            # El estado y las compuertas de la muestra elegida, en el mismo
            # paquete: son baratas y así se ven en vivo (D58).
            x = peticion.entrada[peticion.muestra]
            estado = inspeccion.estados_por_paso(red, x)
            compuertas = (inspeccion.compuertas_lstm(red, x)
                          if red.tipo == modelos.TIPO_LSTM else None)
            resultados.append(ResultadoRed(
                indice=entrada.indice, etiqueta=entrada.etiqueta,
                sonda={clave: (tuple(v.tolist()) if v is not None else None)
                       for clave, v in resultado.items()},
                error=None,
                estado=_a_numeros(estado), compuertas=_a_numeros(compuertas),
                prediccion=inspeccion.prediccion(red, x),
                espectro=espectro.espectro_de_la_red(red)))
        except Exception as e:
            print(f"[visual] época {peticion.epoca}, red {entrada.etiqueta}: "
                  f"sin sonda por error — {e!r}")
            resultados.append(ResultadoRed(indice=entrada.indice,
                                           etiqueta=entrada.etiqueta,
                                           sonda=None, error=repr(e)))
    muestra = peticion.entrada[peticion.muestra]
    return PaqueteVisual(
        epoca=peticion.epoca, resultados=tuple(resultados),
        muestra=peticion.muestra,
        marcas=tuple(memoria.marcas_de(muestra))
        if peticion.problema == "suma" else (),
        objetivo=float(peticion.objetivo[peticion.muestra])
        if peticion.objetivo.dim() == 1 else None)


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
# y cada petición lleva unos miles de parámetros.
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
            # queda sin filas nuevas. Esto es distinto del fallo de una de las
            # dos redes, que `calcular_paquete` ya atrapa y deja sin sonda:
            # lo de aquí es que falle la llamada entera.
            print(f"[visual] petición {clave} descartada por error en el "
                  f"cálculo — {e!r}")
            continue
        cola_paquetes.put((clave, paquete))


def vaciar_peticiones() -> int:
    """Tira las peticiones que todavía no se han atendido y devuelve cuántas.

    La llama el hilo principal cuando el par deja de ser el que originó esas
    peticiones. Sin esto, el hilo visual se pasaría unos segundos calculando
    filas de una corrida que ya no existe mientras la nueva espera detrás. Lo
    que ya tenga en la mano no se puede cancelar, y para eso está la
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
