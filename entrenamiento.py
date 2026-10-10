"""
entrenamiento.py — TalleRNN
El bucle del par: dos redes que entrenan con los mismos datos y el mismo orden
de lotes, y que difieren en una sola cosa según el módulo. Sin hilos, sin
interfaz y sin `dpg`: funciones que avanzan una época cuando se las llama.

Quién las llama. El hilo de entrenamiento de la Etapa 3 y el arnés de consola
de §1.5. De ahí que no haya bucle propio: quien llama decide cuándo avanzar,
cuándo parar y qué hacer con lo que devuelve, y así la misma lógica sirve a la
consola y a la interfaz sin duplicarse.

Qué garantiza la semilla. La permutación de cada época sale de la terna
(semilla, perilla, época), así que repetir semilla y perilla repite la corrida
completa, orden de lotes incluido. Eso elimina la diferencia por orden de lotes
que en TalleCNN llegó a algo más de un punto porcentual entre modelos idénticos
(spec §7). Lo que la semilla no garantiza es que las dos redes partan del mismo
punto: cuando son de tipos distintos, cada una consume el azar a su manera.

Cómo se igualan los puntos de partida, donde tiene sentido. En el módulo
Recorte las dos redes son la misma arquitectura y parten de pesos idénticos: lo
único que difiere es que una recorta el gradiente y la otra no. En
Inicialización comparten la capa de salida y la incrustación, y difieren solo en
la capa recurrente, que es lo que el módulo compara. En Celda no se puede
igualar nada: una RNN simple de 64 unidades y una LSTM de 32 no tienen pesos que
se correspondan.

La norma del gradiente se mide antes del recorte. Si se midiera después, la
curva de la red que recorta sería plana por construcción y el módulo Recorte no
enseñaría nada: lo que el alumno tiene que ver es que el gradiente crece y que
el recorte lo frena.
"""

import math
import statistics
from dataclasses import dataclass, field

import torch
from torch import nn

import config
import datos
import modelos


# ── Qué cambia entre las dos redes, por módulo ───────────────────────────────
# Para cada módulo: el tipo de celda de cada red, su etiqueta para la pantalla,
# y cuál de las dos recorta el gradiente. En Inicialización recortan las dos con
# el mismo umbral, porque la IRNN es inestable en las primeras épocas sin
# recorte y, si solo una lo llevara, las redes diferirían en dos cosas
# (spec §3.2).
_RECETAS = {
    config.MODULO_CELDA: {
        "tipos": (modelos.TIPO_RNN, modelos.TIPO_LSTM),
        "etiquetas": ("RNN simple", "LSTM"),
        "recortan": (False, False),
        # Ninguna de las dos recorta, así que este umbral no se usa nunca; está
        # para que las tres recetas tengan los mismos campos.
        "umbral": config.UMBRAL_RECORTE,
    },
    config.MODULO_INICIALIZACION: {
        "tipos": (modelos.TIPO_RNN, modelos.TIPO_IRNN),
        "etiquetas": ("RNN por defecto", "IRNN"),
        "recortan": (True, True),
        "umbral": config.UMBRAL_RECORTE_INICIALIZACION,
    },
    config.MODULO_RECORTE: {
        "tipos": (modelos.TIPO_RNN, modelos.TIPO_RNN),
        "etiquetas": ("sin recorte", "con recorte"),
        "recortan": (False, True),
        "umbral": config.UMBRAL_RECORTE,
    },
}


@dataclass
class EstadoRed:
    """Una de las dos redes, con lo que hace falta para avanzarla y para
    dibujarla.

    `copias` lleva una copia de los pesos por cada época completada, más la de
    antes de entrenar, que es la época cero del mapa de gradiente. Son copias
    desprendidas del grafo y clonadas, así que la red puede seguir entrenando
    sin tocarlas: es lo que el hilo visual recibe para reconstruir la red y
    calcular la sonda mientras el entrenamiento sigue (D1 del proyecto).

    No se guarda la copia de la época en que la red divergió: con pesos que no
    son finitos la sonda no da nada que dibujar, así que la última copia es
    siempre de una época válida."""
    etiqueta:     str
    red:          modelos.RedRecurrente
    optimizador:  torch.optim.Optimizer
    recorta:      bool
    umbral:       float
    estado:       str = config.ESTADO_ACTIVA
    motivo:       str = ""
    historial:    list = field(default_factory=list, repr=False)
    copias:       list = field(default_factory=list, repr=False)


@dataclass
class Par:
    """Las dos redes de un módulo con sus datos y el estado de la corrida."""
    problema:       str
    perilla:        int
    modulo:         str
    semilla:        int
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
    aplanarla; en los otros tres la pérdida es del último paso (spec §7)."""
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
def evaluar(par: Par, red: modelos.RedRecurrente,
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
        suma_perdida += float(_perdida(par.problema, prediccion, y)) * (fin - inicio)
        if par.problema == "parentesis":
            aciertos += int(((prediccion > 0).to(y.dtype) == y).sum())
        total += fin - inicio
    red.train()

    perdida = suma_perdida / total
    if par.problema == "parentesis":
        metrica = aciertos / total
    elif par.problema == "manchas":
        metrica = perdida / par.datos_problema.varianza_referencia
    elif par.problema == "texto":
        metrica = perdida / math.log(2.0)
    else:
        metrica = perdida
    return perdida, metrica


# ── Construcción del par ─────────────────────────────────────────────────────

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


def _copiar_pesos(red: nn.Module) -> dict:
    """Una copia de los pesos independiente de la red: cada tensor desprendido
    del grafo y clonado. Sin el clon, el diccionario compartiría memoria con la
    red y el siguiente paso del optimizador lo cambiaría por debajo."""
    return {nombre: tensor.detach().clone()
            for nombre, tensor in red.state_dict().items()}


def crear_par(problema: str, perilla: int, modulo: str, semilla: int,
              epocas: int = 0, tasas_sgd=None, umbral_recorte: float = 0.0,
              dispositivo: str = config.DISPOSITIVO_POR_OMISION) -> Par:
    """Arma las dos redes de un módulo con sus datos y sus optimizadores.

    `epocas`, `tasas_sgd` y `umbral_recorte` existen para los arneses, que
    necesitan forzar condiciones que no se dan con los valores de `config`: dos
    épocas en lugar de cuarenta, un umbral tan alto que nunca actúe, o una tasa
    absurda en una sola de las dos redes. Con sus valores por defecto se usan
    los de `config`.

    Sembrar aquí es lo que hace reproducible el punto de partida: construir una
    red consume números aleatorios del estado global de PyTorch. La siembra va
    en la CPU y las redes se mueven después, para que los pesos iniciales sean
    los mismos en los dos dispositivos.

    `dispositivo` es "cpu" por omisión. Con la GPU el entrenamiento es el mismo
    salvo en una cosa que no se puede evitar: cuDNN elige entre varias
    implementaciones de la capa recurrente y sus sumas no van en el mismo orden,
    así que dos corridas con la misma semilla pueden diferir en los últimos
    dígitos (spec §7)."""
    if modulo not in config.MODULOS:
        raise ValueError(f"módulo desconocido: {modulo!r}; los que hay son "
                         f"{config.MODULOS}")
    if perilla not in config.PERILLAS.get(problema, ()):
        raise ValueError(
            f"la perilla {perilla} no es de las del control de {problema!r}: "
            f"{config.PERILLAS.get(problema)}")

    receta = _RECETAS[modulo]
    d = datos.mover(_cargar_datos(problema, perilla, semilla), dispositivo)
    vocabulario = len(d.vocabulario) if problema == "texto" else 0
    # El umbral lo fija el módulo y no una constante única: el de Recorte es
    # provisional y se recalibrará al revisar ese módulo, mientras que el de
    # Inicialización es parte de un montaje ya medido (D73).
    umbral = umbral_recorte if umbral_recorte else receta["umbral"]

    if tasas_sgd is None:
        tasas = (config.TASA_SGD_RECORTE, config.TASA_SGD_RECORTE)
    elif isinstance(tasas_sgd, (int, float)):
        tasas = (float(tasas_sgd), float(tasas_sgd))
    else:
        tasas = tuple(float(t) for t in tasas_sgd)
        if len(tasas) != 2:
            raise ValueError(f"tasas_sgd debe traer dos valores; llegó {tasas_sgd!r}")

    torch.manual_seed(semilla)
    redes = []
    for indice in (0, 1):
        red = modelos.construir(problema, receta["tipos"][indice],
                                vocabulario).to(dispositivo)
        if modulo == config.MODULO_RECORTE:
            optimizador = torch.optim.SGD(red.parameters(), lr=tasas[indice])
        else:
            optimizador = torch.optim.Adam(red.parameters(), lr=config.TASA_ADAM)
        redes.append(EstadoRed(
            etiqueta=receta["etiquetas"][indice], red=red,
            optimizador=optimizador, recorta=receta["recortan"][indice],
            umbral=umbral))

    _igualar_punto_de_partida(modulo, redes)

    for estado in redes:
        estado.copias.append(_copiar_pesos(estado.red))

    par = Par(
        problema=problema, perilla=perilla, modulo=modulo, semilla=semilla,
        dispositivo=dispositivo,
        epocas_max=epocas if epocas else config.EPOCAS[problema],
        redes=tuple(redes),
        linea_base_perdida=_linea_base_en_unidades_de_la_perdida(problema, d),
        linea_base_metrica=_linea_base_en_unidades_de_la_metrica(problema, d),
        nombre_metrica=_nombre_metrica(problema),
        datos_problema=d,
        entrada_prueba=d.entrada_prueba, objetivo_prueba=d.objetivo_prueba)

    if problema != "texto":
        par.entrada_entrenamiento = d.entrada_entrenamiento
        par.objetivo_entrenamiento = d.objetivo_entrenamiento
    if problema == "parentesis":
        # El conjunto del doble de longitud se construye una vez y se evalúa en
        # cada época: es la lección de que la red no aprendió la regla, sino
        # algo que funciona hasta la longitud que vio (spec §4.2).
        par.datos_doble = datos.mover(
            datos.cargar_parentesis(semilla, 2 * perilla), dispositivo)
    return par


def _igualar_punto_de_partida(modulo: str, redes: list) -> None:
    """Copia de la red A a la red B lo que el módulo exige que sea idéntico.

    En Recorte, todo: las dos redes son la misma arquitectura y la única
    diferencia tiene que ser el recorte. Si partieran de pesos distintos, parte
    de lo que el alumno viera sería la diferencia entre dos inicializaciones.

    En Inicialización, la capa de salida y la incrustación: así las dos redes
    difieren solo en la capa recurrente, que es lo que el módulo compara. Los
    pesos de entrada no se copian, porque la gaussiana estrecha de la IRNN es
    parte de lo que la define (D8, y la decisión de esta subtarea).

    En Celda no se copia nada: una RNN simple de 64 unidades y una LSTM de 32 no
    tienen pesos que se correspondan."""
    a, b = redes
    if modulo == config.MODULO_RECORTE:
        b.red.load_state_dict(a.red.state_dict())
    elif modulo == config.MODULO_INICIALIZACION:
        b.red.salida.load_state_dict(a.red.salida.state_dict())
        if a.red.incrustacion is not None:
            b.red.incrustacion.load_state_dict(a.red.incrustacion.state_dict())


# ── Avanzar una época ────────────────────────────────────────────────────────

def terminado(par: Par) -> bool:
    """El par terminó cuando ninguna de las dos redes sigue activa."""
    return all(e.estado != config.ESTADO_ACTIVA for e in par.redes)


def _datos_de_epoca(par: Par) -> tuple:
    """Los datos de entrenamiento de esta época, compartidos por las dos redes.

    En el texto se muestrean diez mil ventanas nuevas cada época, así que la red
    recorre todo el corpus a lo largo de las épocas sin que el tope limite lo
    que ve (spec §4.4). En los otros tres problemas el conjunto es fijo y lo
    único que cambia por época es el orden."""
    if par.problema == "texto":
        g = datos.generador_texto(par.semilla, par.perilla, par.epoca)
        return par.datos_problema.muestrear_entrenamiento(g)
    return par.entrada_entrenamiento, par.objetivo_entrenamiento


def _norma_gradiente(red: nn.Module) -> float:
    """Norma del gradiente respecto a todos los parámetros, antes de cualquier
    recorte. Se calcula aquí y no se toma del valor que devuelve el recorte,
    para que el número sea el mismo en las redes que recortan y en las que no."""
    total = 0.0
    for p in red.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return math.sqrt(total)


def _entrenar_una_epoca(par: Par, estado: EstadoRed, entrada: torch.Tensor,
                        objetivo: torch.Tensor, orden: torch.Tensor) -> dict:
    """Una época de una red, en el orden de lotes que se le pasa. Devuelve las
    cifras de la época: la pérdida media de entrenamiento, la pérdida y la
    métrica de prueba, y la mediana sobre los lotes de la norma del gradiente.

    La mediana y no la media, porque un solo lote con el gradiente explotado
    arrastraría la media y la curva diría que explotó toda la época."""
    estado.red.train()
    normas, suma_perdida, total = [], 0.0, 0

    for inicio in range(0, orden.numel(), config.TAMANIO_LOTE):
        indices = orden[inicio:inicio + config.TAMANIO_LOTE]
        x, y = entrada[indices], objetivo[indices]

        estado.optimizador.zero_grad(set_to_none=True)
        perdida = _perdida(par.problema, estado.red(x), y)
        perdida.backward()
        normas.append(_norma_gradiente(estado.red))
        if estado.recorta:
            nn.utils.clip_grad_norm_(estado.red.parameters(), estado.umbral)
        estado.optimizador.step()

        suma_perdida += float(perdida) * indices.numel()
        total += indices.numel()

    perdida_prueba, metrica = evaluar(par, estado.red,
                                       par.entrada_prueba, par.objetivo_prueba)
    cifras = {
        "epoca": par.epoca,
        "perdida_entrenamiento": suma_perdida / total,
        "perdida_prueba": perdida_prueba,
        "metrica_prueba": metrica,
        "norma_gradiente": statistics.median(normas),
    }
    if par.problema == "parentesis":
        _, cifras["acierto_doble"] = evaluar(
            par, estado.red, par.datos_doble.entrada_prueba,
            par.datos_doble.objetivo_prueba)
    return cifras


def _verificar_divergencia(par: Par, estado: EstadoRed) -> str:
    """Decide si la red divergió y por qué, con los tres criterios de la
    especificación (§7). Devuelve el motivo, o la cadena vacía si sigue sana.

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
    barrido de la suma, ocho de diez IRNN con T=25 se marcaron al pasar de 1e-4
    a 1e-3, con la pérdida de prueba por debajo de 0.01, es decir después de
    aprender. Una red que salta pero sigue por debajo de la línea base está
    rebotando, no divergiendo, y marcarla la deja en rojo y sin entrenar en un
    panel donde de hecho había ganado. El umbral de pérdida mínima no basta:
    con él, el salto de 1e-4 a 1e-3 pasaba igual."""
    historial = estado.historial
    if not historial:
        return ""
    perdida = historial[-1]["perdida_entrenamiento"]

    if not math.isfinite(perdida):
        return "pérdida no finita"
    if any(not torch.isfinite(p).all() for p in estado.red.parameters()):
        return "pesos no finitos"
    if perdida > config.FACTOR_DIVERGENCIA_BASE * par.linea_base_perdida:
        return "pérdida muy por encima de la línea base"
    if len(historial) >= 2:
        anterior = historial[-2]["perdida_entrenamiento"]
        if (perdida > anterior * config.FACTOR_DIVERGENCIA_RATIO
                and perdida > config.PERDIDA_MINIMA_RATIO
                and perdida > par.linea_base_perdida):
            return "la pérdida se multiplicó de una época a la siguiente"
    return ""


def avanzar_epoca(par: Par) -> list:
    """Avanza una época las redes que siguen activas y devuelve sus cifras, una
    por red que completó la época.

    Las dos redes reciben los mismos datos y el mismo orden de lotes. Cuando una
    diverge deja de entrenar y la otra sigue: en las llamadas siguientes se
    salta sin error, así que quien llama no tiene que llevar la cuenta."""
    if terminado(par):
        return []

    par.epoca += 1
    entrada, objetivo = _datos_de_epoca(par)
    g = datos.generador(par.semilla, par.perilla, f"orden/{par.epoca}")
    # El orden se sortea en la CPU y se mueve: así la misma semilla da la misma
    # permutación en los dos dispositivos.
    orden = torch.randperm(entrada.shape[0], generator=g).to(par.dispositivo)

    cifras_epoca = []
    for estado in par.redes:
        if estado.estado != config.ESTADO_ACTIVA:
            continue
        cifras = _entrenar_una_epoca(par, estado, entrada, objetivo, orden)
        estado.historial.append(cifras)
        cifras_epoca.append(cifras)

        motivo = _verificar_divergencia(par, estado)
        if motivo:
            estado.estado = config.ESTADO_DIVERGENTE
            estado.motivo = motivo
            continue
        estado.copias.append(_copiar_pesos(estado.red))
        if par.epoca >= par.epocas_max:
            estado.estado = config.ESTADO_TERMINADA
    return cifras_epoca
