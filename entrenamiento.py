"""
entrenamiento.py — TalleRNN
El bucle del enjambre: N redes que entrenan con los mismos datos y el mismo
orden de lotes, y que difieren en el valor de un solo hiperparámetro. Sin
hilos, sin interfaz y sin `dpg`: funciones que avanzan una época cuando se las
llama.

Quién las llama. El hilo de entrenamiento de `app.py` y los arneses de
consola. De ahí que no haya bucle propio: quien llama decide cuándo avanzar,
cuándo parar y qué hacer con lo que devuelve, y así la misma lógica sirve a la
consola y a la interfaz sin duplicarse.

Qué garantiza la semilla. La permutación de cada época sale de la terna
(semilla, perilla, época), así que repetir semilla y perilla repite la corrida
completa, orden de lotes incluido, y todas las redes ven las mismas muestras en
el mismo orden (spec §9.1). Lo que la semilla no garantiza es que dos redes de
celdas distintas partan del mismo punto: cada una consume el azar a su manera.
Lo que sí se iguala es lo que el valor del módulo no cambia, y eso lo hace
`enjambre.py` cargando la capa de salida de la base en todas (D88).

El tiempo se mide por red y no por época del enjambre. El panel de resumen lo
da por red (spec §8.6) porque es consecuencia de su valor, igual que el número
de parámetros: una LSTM de 64 unidades cuesta más por época que una RNN simple
de 64, y eso es parte de lo que el módulo Celda enseña. Reemplaza a D71, que lo
escribía una vez para el par porque el bucle no cronometraba por dentro.

Sin recorte del gradiente, sin decaimiento de pesos y sin apagado de unidades
(spec §3.2). La norma del gradiente respecto a todos los parámetros se mide
igual, porque es lo que la gráfica de abajo del panel de curvas dibuja.
"""

import math
import statistics
import time
from dataclasses import dataclass, field

import torch
from torch import nn

import config
import datos
import enjambre as gen
import modelos


@dataclass
class EstadoRed:
    """Una red del enjambre, con lo que hace falta para avanzarla y para
    dibujarla.

    `variante` es su índice en la tabla completa de su módulo y de ahí salen su
    etiqueta y su color; `indice` es su posición en el enjambre, que es como el
    resto del programa la nombra (ver la cabecera de `enjambre.py`).

    `copias` lleva una copia de los pesos por cada época completada, más la de
    antes de entrenar, que es la época cero del mapa de gradiente. Son copias
    desprendidas del grafo y clonadas, así que la red puede seguir entrenando
    sin tocarlas: es lo que el hilo visual recibe para reconstruir la red y
    calcular la sonda mientras el entrenamiento sigue.

    No se guarda la copia de la época en que la red divergió: con pesos que no
    son finitos la sonda no da nada que dibujar, así que la última copia es
    siempre de una época válida (D12)."""
    indice:       int
    variante:     int
    etiqueta:     str
    color:        tuple
    red:          modelos.RedRecurrente
    optimizador:  torch.optim.Optimizer
    estado:       str = config.ESTADO_ACTIVA
    motivo:       str = ""
    historial:    list = field(default_factory=list, repr=False)
    copias:       list = field(default_factory=list, repr=False)


@dataclass
class Enjambre:
    """Las redes de un módulo con sus datos y el estado de la corrida."""
    problema:       str
    perilla:        int
    modulo:         str
    semilla:        int
    seleccion:      tuple
    epocas_max:     int
    redes:          tuple
    linea_base_perdida: float
    linea_base_metrica: float
    nombre_metrica: str
    epoca:          int = 0
    dispositivo:    str = config.DISPOSITIVO_CPU
    datos_problema: object = field(default=None, repr=False)
    entrada_entrenamiento:  torch.Tensor = field(default=None, repr=False)
    objetivo_entrenamiento: torch.Tensor = field(default=None, repr=False)
    entrada_prueba:         torch.Tensor = field(default=None, repr=False)
    objetivo_prueba:        torch.Tensor = field(default=None, repr=False)
    datos_doble:    object = field(default=None, repr=False)


# ── Pérdidas y métricas ──────────────────────────────────────────────────────

def _perdida(problema: str, prediccion: torch.Tensor,
             objetivo: torch.Tensor) -> torch.Tensor:
    """La pérdida de cada problema. En el texto se calcula en todos los pasos,
    así que la predicción llega como (muestras, pasos, vocabulario) y hay que
    aplanarla; en los otros tres la pérdida es del último paso (spec §5)."""
    if problema in ("suma", "manchas"):
        return nn.functional.mse_loss(prediccion, objetivo)
    if problema == "parentesis":
        return nn.functional.binary_cross_entropy_with_logits(
            prediccion, objetivo.to(prediccion.dtype))
    if problema == "texto":
        return nn.functional.cross_entropy(
            prediccion.reshape(-1, prediccion.shape[-1]), objetivo.reshape(-1))
    raise ValueError(f"problema desconocido: {problema!r}")


def _linea_base_en_unidades_de_la_perdida(problema: str, d) -> float:
    """La línea base del problema expresada en las unidades en que se mide la
    pérdida, que es lo que la detección de divergencia necesita para comparar.

    En las manchas la línea base viene dividida entre la varianza de referencia
    (D5) y la pérdida es el error cuadrático a secas, así que se multiplica de
    vuelta. En el texto la línea base está en bits por carácter y la pérdida en
    nats, así que se pasa de bits a nats."""
    if problema == "suma":
        return d.linea_base
    if problema == "parentesis":
        return d.linea_base_entropia
    if problema == "manchas":
        return d.linea_base * d.varianza_referencia
    if problema == "texto":
        return d.linea_base * math.log(2.0)
    raise ValueError(f"problema desconocido: {problema!r}")


def _linea_base_en_unidades_de_la_metrica(problema: str, d) -> float:
    """La línea base expresada en las unidades de la métrica de prueba, que es
    con lo que se compara en pantalla y en el arnés de consola. No coincide con
    la que usa la divergencia: ésa va en unidades de la pérdida, porque es la
    pérdida lo que se compara contra ella."""
    if problema == "parentesis":
        return d.linea_base_acierto
    return d.linea_base


def _nombre_metrica(problema: str) -> str:
    return {"suma": "error cuadrático",
            "parentesis": "acierto",
            "manchas": "error cuadrático normalizado",
            "texto": "bits por carácter"}[problema]


@torch.no_grad()
def evaluar(enj: Enjambre, red: modelos.RedRecurrente,
            entrada: torch.Tensor, objetivo: torch.Tensor) -> tuple:
    """Pérdida y métrica sobre un conjunto, en lotes para no construir de golpe
    la salida de todo el conjunto de prueba del texto, que tiene miles de
    ventanas por tantos símbolos del vocabulario.

    La pérdida se promedia pesando cada lote por su tamaño; con lotes desiguales
    un promedio simple daría un número que no es la pérdida del conjunto."""
    red.eval()
    n = entrada.shape[0]
    suma_perdida, aciertos, total = 0.0, 0, 0
    for inicio in range(0, n, config.TAMANIO_LOTE):
        fin = min(inicio + config.TAMANIO_LOTE, n)
        x, y = entrada[inicio:fin], objetivo[inicio:fin]
        prediccion = red(x)
        suma_perdida += float(_perdida(enj.problema, prediccion, y)) * (fin - inicio)
        if enj.problema == "parentesis":
            aciertos += int(((prediccion > 0).to(y.dtype) == y).sum())
        total += fin - inicio
    red.train()

    perdida = suma_perdida / total
    if enj.problema == "parentesis":
        metrica = aciertos / total
    elif enj.problema == "manchas":
        metrica = perdida / enj.datos_problema.varianza_referencia
    elif enj.problema == "texto":
        metrica = perdida / math.log(2.0)
    else:
        metrica = perdida
    return perdida, metrica


# ── Construcción del enjambre ────────────────────────────────────────────────

def _cargar_datos(problema: str, perilla: int, semilla: int):
    if problema == "suma":
        return datos.cargar_suma(semilla, perilla)
    if problema == "parentesis":
        return datos.cargar_parentesis(semilla, perilla)
    if problema == "manchas":
        return datos.cargar_manchas(perilla)
    if problema == "texto":
        return datos.cargar_texto(semilla, perilla)
    raise ValueError(f"problema desconocido: {problema!r}")


def copiar_pesos(red: nn.Module) -> dict:
    """Una copia de los pesos independiente de la red: cada tensor desprendido
    del grafo y clonado. Sin el clon, el diccionario compartiría memoria con la
    red y el siguiente paso del optimizador lo cambiaría por debajo."""
    return {nombre: tensor.detach().clone()
            for nombre, tensor in red.state_dict().items()}


def crear_enjambre(problema: str, perilla: int, modulo: str, semilla: int,
                   seleccion=None, epocas: int = 0,
                   dispositivo: str = config.DISPOSITIVO_POR_OMISION) -> Enjambre:
    """Arma las redes de un módulo con sus datos y sus optimizadores.

    `seleccion` es la tupla de casillas del módulo, una por valor; con `None` se
    usan las de `enjambre.seleccion_defecto`. `epocas` existe para los arneses,
    que necesitan dos épocas en lugar de sesenta; con su valor por omisión se
    usan las de `config`.

    Las redes se construyen en la CPU y se mueven después, para que los pesos
    iniciales sean los mismos en los dos dispositivos. Con la GPU el
    entrenamiento es el mismo salvo en una cosa que no se puede evitar: cuDNN
    elige entre varias implementaciones de la capa recurrente y sus sumas no van
    en el mismo orden, así que dos corridas con la misma semilla pueden diferir
    en los últimos dígitos (spec §9.3)."""
    if modulo not in config.MODULOS:
        raise ValueError(f"módulo desconocido: {modulo!r}; los que hay son "
                         f"{config.MODULOS}")
    if perilla not in config.PERILLAS.get(problema, ()):
        raise ValueError(
            f"la perilla {perilla} no es de las del control de {problema!r}: "
            f"{config.PERILLAS.get(problema)}")
    if seleccion is None:
        seleccion = gen.seleccion_defecto(modulo, dispositivo)

    d = datos.mover(_cargar_datos(problema, perilla, semilla), dispositivo)
    vocabulario = len(d.vocabulario) if problema == "texto" else 0

    redes = []
    for ficha in gen.generar(problema, modulo, semilla, seleccion,
                             dispositivo, vocabulario):
        red = ficha["red"]
        redes.append(EstadoRed(
            indice=ficha["indice"], variante=ficha["variante"],
            etiqueta=ficha["etiqueta"], color=ficha["color"], red=red,
            optimizador=torch.optim.Adam(red.parameters(),
                                         lr=config.TASA_ADAM),
            copias=[copiar_pesos(red)]))

    enj = Enjambre(
        problema=problema, perilla=perilla, modulo=modulo, semilla=semilla,
        seleccion=tuple(seleccion), dispositivo=dispositivo,
        epocas_max=epocas if epocas else config.EPOCAS[problema],
        redes=tuple(redes),
        linea_base_perdida=_linea_base_en_unidades_de_la_perdida(problema, d),
        linea_base_metrica=_linea_base_en_unidades_de_la_metrica(problema, d),
        nombre_metrica=_nombre_metrica(problema),
        datos_problema=d,
        entrada_prueba=d.entrada_prueba, objetivo_prueba=d.objetivo_prueba)

    if problema != "texto":
        enj.entrada_entrenamiento = d.entrada_entrenamiento
        enj.objetivo_entrenamiento = d.objetivo_entrenamiento
    if problema == "parentesis":
        # El conjunto del doble de longitud se construye una vez y se evalúa en
        # cada época: es la lección de que la red no aprendió la regla, sino
        # algo que funciona hasta la longitud que vio (spec §5.2).
        enj.datos_doble = datos.mover(
            datos.cargar_parentesis(semilla, 2 * perilla), dispositivo)
    return enj


# ── Avanzar una época ────────────────────────────────────────────────────────

def terminado(enj: Enjambre) -> bool:
    """La corrida terminó cuando ninguna red sigue activa, porque agotaron sus
    épocas o porque divergieron (spec §8.8)."""
    return all(e.estado != config.ESTADO_ACTIVA for e in enj.redes)


def _datos_de_epoca(enj: Enjambre) -> tuple:
    """Los datos de entrenamiento de esta época, compartidos por todas las
    redes.

    En el texto se muestrean diez mil ventanas nuevas cada época, así que la red
    recorre todo el corpus a lo largo de las épocas (spec §5.4). En los otros
    tres problemas el conjunto es fijo y lo único que cambia por época es el
    orden."""
    if enj.problema == "texto":
        g = datos.generador_texto(enj.semilla, enj.perilla, enj.epoca)
        return enj.datos_problema.muestrear_entrenamiento(g)
    return enj.entrada_entrenamiento, enj.objetivo_entrenamiento


def _norma_gradiente(red: nn.Module) -> float:
    """Norma del gradiente respecto a todos los parámetros. Se calcula aquí y
    no se toma de ninguna otra parte, para que el número sea el mismo en todas
    las redes."""
    total = 0.0
    for p in red.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return math.sqrt(total)


def _entrenar_una_epoca(enj: Enjambre, estado: EstadoRed, entrada: torch.Tensor,
                        objetivo: torch.Tensor, orden: torch.Tensor) -> dict:
    """Una época de una red, en el orden de lotes que se le pasa. Devuelve las
    cifras de la época: la pérdida media de entrenamiento, la pérdida y la
    métrica de prueba, la mediana sobre los lotes de la norma del gradiente y
    los segundos que costó.

    La mediana y no la media, porque un solo lote con el gradiente explotado
    arrastraría la media y la curva diría que explotó toda la época.

    El cronómetro incluye la evaluación sobre el conjunto de prueba, como en
    TalleCNN: es una pasada más por época y por red, y "tiempo por época" tiene
    que decir lo que la época cuesta de verdad."""
    inicio_reloj = time.perf_counter()
    estado.red.train()
    normas, suma_perdida, total = [], 0.0, 0

    for inicio in range(0, orden.numel(), config.TAMANIO_LOTE):
        indices = orden[inicio:inicio + config.TAMANIO_LOTE]
        x, y = entrada[indices], objetivo[indices]

        estado.optimizador.zero_grad(set_to_none=True)
        perdida = _perdida(enj.problema, estado.red(x), y)
        perdida.backward()
        normas.append(_norma_gradiente(estado.red))
        estado.optimizador.step()

        suma_perdida += float(perdida) * indices.numel()
        total += indices.numel()

    perdida_prueba, metrica = evaluar(enj, estado.red,
                                      enj.entrada_prueba, enj.objetivo_prueba)
    cifras = {
        "epoca": enj.epoca,
        "perdida_entrenamiento": suma_perdida / total,
        "perdida_prueba": perdida_prueba,
        "metrica_prueba": metrica,
        "norma_gradiente": statistics.median(normas),
    }
    if enj.problema == "parentesis":
        _, cifras["acierto_doble"] = evaluar(
            enj, estado.red, enj.datos_doble.entrada_prueba,
            enj.datos_doble.objetivo_prueba)
    cifras["segundos"] = time.perf_counter() - inicio_reloj
    return cifras


def _verificar_divergencia(enj: Enjambre, estado: EstadoRed) -> str:
    """Decide si la red divergió y por qué, con los tres criterios de la
    especificación (§9.2). Devuelve el motivo, o la cadena vacía si sigue sana.

    El orden importa. La pérdida no finita va primero porque es lo más barato y
    porque con una pérdida que es NaN cualquier comparación devuelve falso: si
    las explosiones se miraran antes, una red ya muerta pasaría de largo y se
    reportaría con el motivo equivocado. Después los parámetros, porque una red
    puede tener pesos no finitos con una pérdida que todavía parece un número.

    Los dos detectores de explosión hacen falta los dos, y es lo que enseñó
    TalleCNN: el de razón no puede ver una explosión que ocurre dentro de la
    primera época, porque no hay época anterior con que comparar.

    El de razón pide ADEMÁS que la pérdida nueva quede por encima de la línea
    base del problema, y eso es lo que corrige D56. Sin esa condición, una red
    que ya resolvió el problema y rebota se marcaba como divergente: en el
    barrido de la suma, ocho de diez redes con T=25 se marcaron al pasar de 1e-4
    a 1e-3, es decir después de aprender. Una red que salta pero sigue por
    debajo de la línea base está rebotando, no divergiendo, y marcarla la deja
    en rojo y sin entrenar en un panel donde de hecho había ganado. El umbral de
    pérdida mínima no basta: con él, el salto de 1e-4 a 1e-3 pasaba igual."""
    historial = estado.historial
    if not historial:
        return ""
    perdida = historial[-1]["perdida_entrenamiento"]

    if not math.isfinite(perdida):
        return "pérdida no finita"
    if any(not torch.isfinite(p).all() for p in estado.red.parameters()):
        return "pesos no finitos"
    if perdida > config.FACTOR_DIVERGENCIA_BASE * enj.linea_base_perdida:
        return "pérdida muy por encima de la línea base"
    if len(historial) >= 2:
        anterior = historial[-2]["perdida_entrenamiento"]
        if (perdida > anterior * config.FACTOR_DIVERGENCIA_RATIO
                and perdida > config.PERDIDA_MINIMA_RATIO
                and perdida > enj.linea_base_perdida):
            return "la pérdida se multiplicó de una época a la siguiente"
    return ""


def avanzar_epoca(enj: Enjambre) -> list:
    """Avanza una época las redes que siguen activas y devuelve sus cifras, una
    por red que completó la época.

    Todas las redes reciben los mismos datos y el mismo orden de lotes. Cuando
    una diverge deja de entrenar y las demás siguen: en las llamadas siguientes
    se salta sin error, así que quien llama no tiene que llevar la cuenta
    (spec §9.2)."""
    if terminado(enj):
        return []

    enj.epoca += 1
    entrada, objetivo = _datos_de_epoca(enj)
    g = datos.generador(enj.semilla, enj.perilla, f"orden/{enj.epoca}")
    # El orden se sortea en la CPU y se mueve: así la misma semilla da la misma
    # permutación en los dos dispositivos.
    orden = torch.randperm(entrada.shape[0], generator=g).to(enj.dispositivo)

    cifras_epoca = []
    for estado in enj.redes:
        if estado.estado != config.ESTADO_ACTIVA:
            continue
        cifras = _entrenar_una_epoca(enj, estado, entrada, objetivo, orden)
        estado.historial.append(cifras)
        cifras_epoca.append(cifras)

        motivo = _verificar_divergencia(enj, estado)
        if motivo:
            estado.estado = config.ESTADO_DIVERGENTE
            estado.motivo = motivo
            continue
        estado.copias.append(copiar_pesos(estado.red))
        if enj.epoca >= enj.epocas_max:
            estado.estado = config.ESTADO_TERMINADA
    return cifras_epoca
