"""
datos.py — TalleRNN
Los problemas como tensores en memoria, con su línea base. No conoce la
interfaz, no importa `dpg` y no entrena nada: recibe una semilla y un valor de
la perilla, y devuelve datos.

Qué devuelve cada problema. Un objeto propio por problema en lugar de una
estructura común, porque lo que el resto del programa necesita saber no es lo
mismo en los tres: la suma no tiene nada que recordar, las manchas llevan las
estadísticas de normalización y las fechas, y el texto lleva el vocabulario y
no tiene conjunto de entrenamiento fijo —se muestrea en cada época—. Forzar
los tres en una sola forma obligaría a un campo suelto de contenido variable,
que es justo lo que oculta los errores.

Forma de los tensores. Las secuencias son `float32` de forma
(muestras, pasos, dimensión de entrada): la suma tiene dimensión 2 (el número
y la marca) y las manchas dimensión 1. El texto es la excepción: entra por una
capa de incrustación, así que son índices `long` de forma (muestras, pasos).

Reproducibilidad. Cada conjunto sale de su propio `torch.Generator`, sembrado
con una semilla derivada de la terna (semilla, perilla, nombre del conjunto).
Entrenamiento y prueba derivan semillas distintas para que no puedan compartir
muestras por coincidencia. La misma semilla y la misma perilla dan tensores
idénticos; el arnés `experimentos/verificar_datos.py` lo comprueba junto con
su control negativo.
"""

import functools
import hashlib
from dataclasses import dataclass, field

import numpy as np
import torch

import config


# ── Semillas ─────────────────────────────────────────────────────────────────

def _semilla_derivada(semilla: int, perilla: int, conjunto: str) -> int:
    """Mezcla la terna (semilla, perilla, nombre del conjunto) en una semilla
    propia. Se usa SHA-256 y no `hash()` de Python porque `hash()` de una
    cadena cambia entre ejecuciones: el mismo programa daría datos distintos
    en dos arranques, que es exactamente lo que esta función existe para
    impedir."""
    crudo = f"{semilla}|{perilla}|{conjunto}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(crudo).digest()[:8], "big") % (2**63)


def generador(semilla: int, perilla: int, conjunto: str) -> torch.Generator:
    """Generador propio de un conjunto. Lo usan los cuatro problemas y también
    `entrenamiento.py` para la permutación de cada época, que debe depender de
    la terna y no de un contador suelto."""
    g = torch.Generator()
    g.manual_seed(_semilla_derivada(semilla, perilla, conjunto))
    return g


# ── Suma ─────────────────────────────────────────────────────────────────────

@dataclass
class DatosSuma:
    """Suma de dos números marcados (spec §4.1). Entradas de forma (N, T, 2):
    el canal 0 lleva el número y el canal 1 la marca. Objetivos de forma (N,).
    La línea base es teórica, 1/6, no medida sobre estos tensores."""
    entrada_entrenamiento:  torch.Tensor
    objetivo_entrenamiento: torch.Tensor
    entrada_prueba:         torch.Tensor
    objetivo_prueba:        torch.Tensor
    linea_base:             float
    pasos:                  int


def _construir_suma(n: int, pasos: int, g: torch.Generator) -> tuple:
    """Un conjunto de la suma. La primera marca cae en [0, T/2) y la segunda
    en [T/2, T), como en Hochreiter y Schmidhuber (1997), así que la distancia
    entre las dos crece con T y con ella la dependencia que la red debe
    sostener.

    Con T impar el corte va en T//2 y la segunda mitad se queda con un paso
    más. Las dos mitades no tienen por qué medir lo mismo: lo que importa es
    que haya una marca en cada una, y T=25 es un valor del control."""
    mitad = pasos // 2
    valores = torch.rand(n, pasos, generator=g)
    primera = torch.randint(0, mitad, (n,), generator=g)
    segunda = torch.randint(mitad, pasos, (n,), generator=g)

    marcas = torch.zeros(n, pasos)
    filas = torch.arange(n)
    marcas[filas, primera] = 1.0
    marcas[filas, segunda] = 1.0

    entrada = torch.stack((valores, marcas), dim=2)
    objetivo = valores[filas, primera] + valores[filas, segunda]
    return entrada, objetivo


def cargar_suma(semilla: int, pasos: int) -> DatosSuma:
    if pasos < 2:
        raise ValueError(f"la suma necesita al menos 2 pasos; se pidió T={pasos}")

    ent_e, obj_e = _construir_suma(
        config.N_ENTRENAMIENTO, pasos, generador(semilla, pasos, "suma/entrenamiento"))
    ent_p, obj_p = _construir_suma(
        config.N_PRUEBA_SINTETICOS, pasos, generador(semilla, pasos, "suma/prueba"))
    return DatosSuma(ent_e, obj_e, ent_p, obj_p, config.LINEA_BASE_SUMA, pasos)

def linea_base_suma_sin_marcas(pasos: int) -> float:
    """La segunda línea base de la suma: el error cuadrático medio de la mejor
    red que suma los números sin mirar el canal de la marca, 1/6 - 1/(3T).

    De dónde sale. El objetivo es la suma de los dos números marcados y su
    varianza es 2/12 = 1/6, que es la primera línea base, la de predecir
    siempre la media. Una red que no mira las marcas solo puede usar los
    valores, y por simetría lo mejor que puede hacer es promediar cada mitad de
    la secuencia, porque una marca cae en cada una. Ese predictor tiene varianza
    1/(3T) y la resta de la del objetivo deja el error que queda: con la suma de
    los T números, la varianza del predictor es T/12 y su covarianza con el
    objetivo 2/12, así que el error mínimo es 1/6 - (2/12)^2/(T/12) = 1/6 -
    1/(3T).

    Para qué sirve en pantalla. Es la meseta en la que una red se queda cuando
    aprendió a sumar pero no a seleccionar: con T=10 vale 0.1333, y entre 1/6 y
    ese valor hay la quinta parte del recorrido, así que una curva parada ahí se
    distingue de una parada en 1/6. Cuando T crece las dos se juntan —con T=200
    la diferencia es 0.0017— y eso también es la lección: con la dependencia
    larga, sumar todo sin seleccionar ya no ayuda.

    Con T impar la cuenta exacta difiere en la quinta cifra, y se acepta. Las
    dos mitades no miden lo mismo: la primera marca cae en [0, T//2) y la
    segunda en [T//2, T), así que la varianza del predictor es
    (1/12)(1/m + 1/(T-m)) con m = T//2, y con T=25 —el único valor impar del
    control— eso da 0.013355 en lugar de 0.013333. La fórmula redonda se queda
    porque es la que se explica en clase.

    `experimentos/verificar_datos.py` la comprueba contra el error medido de ese
    predictor ajustado sobre los datos de verdad."""
    if pasos < 2:
        raise ValueError(f"la suma necesita al menos 2 pasos; se pidió T={pasos}")
    return config.LINEA_BASE_SUMA - 1.0 / (3.0 * pasos)


# ── Paréntesis balanceados ───────────────────────────────────────────────────
#
# Las dos clases se igualan en profundidad máxima por construcción. Sin eso, la
# profundidad máxima delata la clase: medido con el arnés, las no balanceadas
# quedaban más de una unidad por debajo de las balanceadas y un umbral sobre esa
# sola cifra acertaba entre el 67 % y el 77 % según L, sin leer la cadena. La
# razón es geométrica: una cadena no balanceada se parte en dos tramos —antes y
# después de la violación— y la altura de un camino crece como la raíz de su
# longitud, así que el mayor de dos tramos cortos se queda por debajo de la
# altura de un tramo largo.
#
# La igualación consiste en sortear primero la profundidad máxima h, de una
# distribución común, y construir después la cadena condicionada a tener
# exactamente esa h. Así las dos clases comparten la distribución de h por
# diseño y no por suerte, que es lo que pide la especificación (§4.2).

@dataclass
class DatosParentesis:
    """Clasificación de cadenas de paréntesis de longitud fija (spec §4.2).
    Entradas de forma (N, L, 2): el canal 0 marca el paréntesis que abre y el
    canal 1 el que cierra. Objetivos de forma (N,) con las etiquetas de
    `config`: 1 si la cadena está balanceada, 0 si no.

    Dos líneas base, las dos del panel de curvas: el acierto de adivinar, que
    es 50 % porque las clases van mitad y mitad, y la entropía cruzada ln 2."""
    entrada_entrenamiento:  torch.Tensor
    objetivo_entrenamiento: torch.Tensor
    entrada_prueba:         torch.Tensor
    objetivo_prueba:        torch.Tensor
    linea_base_acierto:     float
    linea_base_entropia:    float
    longitud:               int
    alturas:                list = field(default_factory=list, repr=False)
    pesos_alturas:          list = field(default_factory=list, repr=False)
    alturas_excluidas:      list = field(default_factory=list, repr=False)


# Los dos tramos con que se arma una cadena. El prefijo no puede bajar de cero;
# el sufijo arranca en -1, justo después de la violación, y no puede bajar de
# ahí: eso es lo que significa que la cadena "se recupera" y no se vuelve a
# hundir.
_SUELO_PREFIJO = 0
_SUELO_SUFIJO = -1


def _tabla_caminos(pasos_max: int, suelo: int, techo: int, tocando: bool) -> tuple:
    """Cuenta caminos y, de paso, calcula con qué probabilidad hay que subir en
    cada situación. Un camino es una sucesión de subidas (abrir un paréntesis) y
    bajadas (cerrarlo) que acaba en profundidad cero sin bajar de `suelo` ni
    subir de `techo`. Con `tocando`, solo cuentan los caminos que llegan a
    tocar el techo al menos una vez: ésos son los que tienen profundidad máxima
    exactamente igual al techo, y es lo que hace falta para condicionar a una h
    dada.

    El estado es el par (profundidad, ya se tocó el techo). La bandera es lo que
    permite muestrear "máximo exactamente h" sin generar y descartar: mientras
    no se haya tocado el techo, los caminos que quedan son solo los que todavía
    pueden tocarlo, y la probabilidad de subir se calcula sobre ésos.

    `conteo[k, j, t]` es el número de caminos que quedan con k pasos por
    delante, estando en la profundidad j + suelo y con la bandera en t.
    `probabilidad[k, j, t]` es la fracción de ellos que suben en el paso
    siguiente, que es exactamente la probabilidad con que hay que subir para
    que el muestreo salga uniforme.

    Los conteos se llevan en coma flotante de doble precisión y no en enteros
    exactos: llegan a 10^45 con L = 160, muy por debajo del tope de 10^308, y
    los 16 dígitos de precisión relativa no cambian ninguna decisión de subir o
    bajar. Un entero de 64 bits sí desbordaría, a partir de L ≈ 128. La
    recurrencia se resuelve con NumPy por filas enteras, que es lo que hace
    viable construir una tabla por cada techo."""
    ancho = techo - suelo + 1
    destino = -suelo                      # la profundidad cero, en índices

    conteo = np.zeros((pasos_max + 1, ancho, 2))
    probabilidad = np.zeros((pasos_max + 1, ancho, 2))
    if tocando:
        conteo[0, destino, 1] = 1.0
    else:
        conteo[0, destino, :] = 1.0

    for k in range(1, pasos_max + 1):
        anterior = conteo[k - 1]
        subida = np.zeros((ancho, 2))
        # Subir sin llegar al techo: la bandera no cambia.
        if ancho >= 3:
            subida[:ancho - 2] += anterior[1:ancho - 1]
        # Subir justo al techo: la bandera queda en uno, se viniera de donde
        # se viniera.
        if ancho >= 2:
            subida[ancho - 2, 0] += anterior[ancho - 1, 1]
            subida[ancho - 2, 1] += anterior[ancho - 1, 1]
        bajada = np.zeros((ancho, 2))
        bajada[1:] += anterior[:-1]       # bajar nunca cambia la bandera

        total = subida + bajada
        conteo[k] = total
        np.divide(subida, total, out=probabilidad[k], where=total > 0)
    return conteo, probabilidad


@dataclass
class _PlanParentesis:
    """Todo lo que hace falta para construir cadenas de una longitud dada: la
    distribución de la profundidad máxima, qué posiciones de violación admite
    cada altura, y las tablas de probabilidad del muestreo."""
    longitud:          int
    alturas:           torch.Tensor      # las h con peso, en orden
    pesos:             torch.Tensor      # peso de cada h, de las balanceadas
    excluidas:         list              # las h que no admiten no balanceadas
    posiciones:        dict              # h -> tensor de p admisibles
    reparto_casos:     dict              # h -> tensor (n_p, 2) con los dos pesos
    prob_prefijo:      dict              # tocando -> tensor (techo, k, j, t)
    prob_sufijo:       dict


def _apilar(tablas: list, pasos_max: int, ancho_max: int) -> torch.Tensor:
    """Pone las tablas de todos los techos en un solo tensor, rellenando con
    ceros las profundidades que un techo bajo no alcanza. Permite muestrear de
    una vez cadenas con alturas distintas: la probabilidad se busca con un
    índice que incluye el techo."""
    apilado = torch.zeros(len(tablas), pasos_max + 1, ancho_max, 2, dtype=torch.float64)
    for techo, tabla in enumerate(tablas):
        if tabla is None:
            continue
        t = torch.from_numpy(tabla)
        apilado[techo, :, : t.shape[1], :] = t
    return apilado


@functools.lru_cache(maxsize=6)
def _plan_parentesis(longitud: int) -> _PlanParentesis:
    """Prepara la construcción de una longitud. Se cachea porque las tablas de
    conteo son lo caro y no dependen de la semilla: un mismo L se construye
    muchas veces con semillas distintas.

    La distribución de la altura es la de las cadenas balanceadas de longitud
    L, no una inventada: así la clase balanceada conserva su forma natural y es
    la no balanceada la que se adapta. Se le quitan las alturas que ninguna
    cadena no balanceada puede alcanzar y se renormaliza. Siempre sobra alguna
    por arriba: una no balanceada gasta parte de su longitud en bajar a -1 y
    volver, así que no llega tan alto como la balanceada más profunda, que es la
    escalera (((...))). Las alturas excluidas quedan anotadas en el plan para
    que el arnés las reporte."""
    media = longitud // 2
    max_altura = media                       # la escalera, el caso extremo

    # Prefijo balanceado y cadena completa comparten suelo y tabla.
    conteos_prefijo, probs_prefijo = {}, {}
    conteos_sufijo, probs_sufijo = {}, {}
    for techo in range(0, max_altura + 1):
        for tocando in (False, True):
            c, p = _tabla_caminos(longitud, _SUELO_PREFIJO, techo, tocando)
            conteos_prefijo[(techo, tocando)] = c
            probs_prefijo[(techo, tocando)] = p
            c, p = _tabla_caminos(longitud, _SUELO_SUFIJO, techo, tocando)
            conteos_sufijo[(techo, tocando)] = c
            probs_sufijo[(techo, tocando)] = p

    inicio_prefijo = -_SUELO_PREFIJO         # profundidad 0 en índices
    inicio_sufijo = -1 - _SUELO_SUFIJO       # profundidad -1 en índices

    pares = [p for p in range(0, media) if p % 2 == 0]
    alturas, pesos, excluidas = [], [], []
    posiciones, reparto_casos = {}, {}

    for h in range(1, max_altura + 1):
        # Cadenas balanceadas con profundidad máxima exactamente h.
        peso_balanceadas = conteos_prefijo[(h, True)][longitud, inicio_prefijo, 0]
        if peso_balanceadas <= 0.0:
            continue

        # Para cada posición de la violación, los dos casos disjuntos que dan
        # máximo exactamente h: o lo toca el prefijo, o lo toca el sufijo con un
        # prefijo que se queda por debajo.
        validas, filas = [], []
        for p in pares:
            pasos_sufijo = longitud - p - 1
            prefijo_toca = conteos_prefijo[(h, True)][p, inicio_prefijo, 0]
            prefijo_bajo = (conteos_prefijo[(h - 1, False)][p, inicio_prefijo, 0]
                            if h >= 1 else 0.0)
            sufijo_libre = conteos_sufijo[(h, False)][pasos_sufijo, inicio_sufijo, 0]
            sufijo_toca = conteos_sufijo[(h, True)][pasos_sufijo, inicio_sufijo, 0]
            caso_prefijo = prefijo_toca * sufijo_libre
            caso_sufijo = prefijo_bajo * sufijo_toca
            if caso_prefijo + caso_sufijo > 0.0:
                validas.append(p)
                filas.append((caso_prefijo, caso_sufijo))

        if not validas:
            excluidas.append(h)
            continue

        alturas.append(h)
        pesos.append(float(peso_balanceadas))
        posiciones[h] = torch.tensor(validas, dtype=torch.long)
        reparto_casos[h] = torch.tensor(filas, dtype=torch.float64)

    if not alturas:
        raise ValueError(
            f"con L={longitud} ninguna altura admite las dos clases a la vez")

    ancho_prefijo = max_altura - _SUELO_PREFIJO + 1
    ancho_sufijo = max_altura - _SUELO_SUFIJO + 1
    prob_prefijo = {
        tocando: _apilar([probs_prefijo[(t, tocando)] for t in range(max_altura + 1)],
                         longitud, ancho_prefijo)
        for tocando in (False, True)}
    prob_sufijo = {
        tocando: _apilar([probs_sufijo[(t, tocando)] for t in range(max_altura + 1)],
                         longitud, ancho_sufijo)
        for tocando in (False, True)}

    return _PlanParentesis(
        longitud=longitud,
        alturas=torch.tensor(alturas, dtype=torch.long),
        pesos=torch.tensor(pesos, dtype=torch.float64),
        excluidas=excluidas,
        posiciones=posiciones,
        reparto_casos=reparto_casos,
        prob_prefijo=prob_prefijo,
        prob_sufijo=prob_sufijo)


def _muestrear_tramos(prob: torch.Tensor, techo: torch.Tensor, techo_j: torch.Tensor,
                      pasos: torch.Tensor, inicio_j: int,
                      g: torch.Generator) -> torch.Tensor:
    """Muestrea un tramo por cada fila, cada uno con su techo y su longitud, en
    un solo recorrido. Devuelve un tensor (filas, pasos máximos) con +1 donde el
    camino sube, -1 donde baja y 0 en el relleno de las filas más cortas.

    En cada paso, la probabilidad de subir se busca en la tabla con el índice
    completo (techo, pasos que quedan, profundidad, bandera). Vectorizar sobre
    el techo es lo que evita un grupo por cada combinación de altura y posición
    de violación: con L=160 serían miles, y el arnés tardaría minutos."""
    filas = pasos.numel()
    if filas == 0:
        return torch.zeros(0, 0, dtype=torch.long)
    maximo = int(pasos.max())
    if maximo == 0:
        return torch.zeros(filas, 0, dtype=torch.long)

    j = torch.full((filas,), inicio_j, dtype=torch.long)
    tocado = (j == techo_j).to(torch.long)
    movimientos = torch.zeros(filas, maximo, dtype=torch.long)

    for i in range(maximo):
        restantes = pasos - i
        activo = restantes > 0
        p = prob[techo, restantes.clamp(min=0), j, tocado]
        sorteo = torch.rand(filas, generator=g, dtype=torch.float64)
        sube = (sorteo < p) & activo
        paso = sube.to(torch.long) - (activo & ~sube).to(torch.long)
        movimientos[:, i] = paso
        j = j + paso
        tocado = tocado | (j == techo_j).to(torch.long)
    return movimientos


def _componer_negativos(prefijos: torch.Tensor, sufijos: torch.Tensor,
                        posicion: torch.Tensor, longitud: int) -> torch.Tensor:
    """Pega los tres tramos de cada cadena no balanceada: el prefijo balanceado,
    el cierre que comete la violación y el sufijo. Los dos tramos vienen
    rellenos a la derecha, así que se recortan con la posición de la violación
    de cada fila."""
    filas = posicion.numel()
    columna = posicion.unsqueeze(1)
    lugar = torch.arange(longitud).unsqueeze(0)

    prefijo_ancho = torch.zeros(filas, longitud, dtype=torch.long)
    if prefijos.shape[1]:
        ancho = min(prefijos.shape[1], longitud)
        prefijo_ancho[:, :ancho] = prefijos[:, :ancho]
    sufijo_ancho = torch.zeros(filas, longitud, dtype=torch.long)
    if sufijos.shape[1]:
        ancho = min(sufijos.shape[1], longitud)
        sufijo_ancho[:, :ancho] = sufijos[:, :ancho]

    indice_sufijo = (lugar - columna - 1).clamp(min=0)
    desde_sufijo = sufijo_ancho.gather(1, indice_sufijo.expand(filas, longitud))

    cadena = torch.where(lugar < columna, prefijo_ancho, desde_sufijo)
    return torch.where(lugar == columna, torch.full_like(cadena, -1), cadena)


def _entrada_parentesis(movimientos: torch.Tensor) -> torch.Tensor:
    """Pasa los movimientos (+1 abre, -1 cierra) a la entrada de la red: dos
    canales, uno por símbolo. La dimensión de entrada es 2, la misma de la
    suma, que es la que fija la tabla de parámetros de la spec (§3.1)."""
    abre = (movimientos > 0).to(torch.float32)
    return torch.stack((abre, 1.0 - abre), dim=2)


def profundidad_parentesis(entrada: torch.Tensor) -> torch.Tensor:
    """La profundidad real de cada cadena en cada paso: cuántos paréntesis
    quedan abiertos después de leer el símbolo de ese paso.

    Es la cantidad que la cadena obliga a contar, y por eso es la que la vista
    de los paréntesis dibuja en negro y la que su sonda lineal trata de leer en
    el estado de cada red (spec §5.2). Se calcula de la entrada y no de los
    movimientos con que se construyó la cadena: así vale para cualquier tensor
    que la red haya visto, venga del conjunto de entrenamiento, del de prueba o
    del de longitud doble.

    `entrada` es (N, T, 2) o (T, 2), con el primer canal en uno donde hay un
    paréntesis que abre (`_entrada_parentesis`). Devuelve (N, T) o (T,), en
    enteros."""
    if entrada.shape[-1] != 2:
        raise ValueError(
            f"la entrada de los paréntesis tiene dos canales, uno por símbolo; "
            f"llegó {tuple(entrada.shape)}")
    movimientos = torch.where(entrada[..., 0] > 0.5, 1, -1)
    return movimientos.cumsum(dim=-1)


def cadena_parentesis(entrada: torch.Tensor) -> str:
    """La cadena de una muestra de los paréntesis escrita con sus símbolos, "("
    y ")", un carácter por paso.

    Decodifica la entrada con la misma regla que `profundidad_parentesis`: abre
    donde el primer canal vale uno (D99). Es lo que la interfaz escribe debajo
    de las vistas y en el renglón de la cadena (D173); con la regla escrita en
    dos sitios, el símbolo que se dibuja y la profundidad que se dibuja encima
    podrían contar cadenas distintas.

    `entrada` es la secuencia de una sola muestra, (T, 2)."""
    if entrada.dim() != 2 or entrada.shape[-1] != 2:
        raise ValueError(f"la entrada es la de una muestra, (T, 2); llegó "
                         f"{tuple(entrada.shape)}")
    return "".join("(" if abre else ")"
                   for abre in (entrada[:, 0] > 0.5).tolist())


def primera_violacion(entrada: torch.Tensor):
    """En qué paso cae la primera violación de una cadena, o `None` si está
    balanceada.

    Una violación es un paréntesis que cierra sin tener uno abierto que le
    corresponda, y en la profundidad se ve como el primer paso en que baja de
    cero. La cadena no balanceada se construye para que eso pase una sola vez y
    en la primera mitad, y después se recupera (D1), así que ese paso es la
    dependencia larga del problema: lo que la red tiene que recordar durante el
    resto de la cadena.

    El paso se devuelve contado desde cero, como los índices de los tensores;
    quien lo escriba en pantalla decide si lo cuenta desde uno.

    `entrada` es la secuencia de una sola muestra, (T, 2)."""
    if entrada.dim() != 2:
        raise ValueError(f"la entrada es la de una muestra, (T, 2); llegó "
                         f"{tuple(entrada.shape)}")
    negativos = torch.nonzero(profundidad_parentesis(entrada) < 0).flatten()
    return int(negativos[0]) if negativos.numel() else None


def _construir_parentesis(n: int, longitud: int, g: torch.Generator) -> tuple:
    """Un conjunto de paréntesis, mitad balanceadas y mitad no, con la misma
    distribución de profundidad máxima en las dos clases.

    Para cada muestra se sortea primero la profundidad máxima h de la
    distribución común del plan, y después la cadena entre las que tienen
    exactamente esa h. El motivo de igualar h está al principio de esta
    sección: sin igualarla, la profundidad máxima sola clasifica mejor que el
    azar y el problema deja de medir la dependencia larga que existe para medir.

    Balanceada: un camino de longitud L que toca el techo h y no lo pasa.

    No balanceada: la posición p de la violación, uniforme entre las pares de la
    primera mitad que admiten esa h —uniforme y no en proporción a los conteos,
    porque en proporción la mayoría empezaría con ")" y una red que solo
    recordara el primer símbolo acertaría sin contar nada—. Dado p, la cadena es
    un prefijo balanceado de longitud p, el cierre que baja a -1, y un sufijo
    que vuelve a cero sin hundirse más. El máximo de la cadena es el mayor de
    los dos tramos, así que "máximo exactamente h" se parte en dos casos
    disjuntos: lo toca el prefijo y el sufijo se queda por debajo, o lo toca el
    sufijo con un prefijo que no pasa de h-1. Se sortea cuál de los dos en
    proporción a cuántas cadenas tiene cada uno, y dentro de cada caso los dos
    tramos son uniformes. Esa partición es lo que permite construir sin generar
    y descartar: cada tramo se muestrea con su propia tabla, y la condición
    sobre el máximo ya está metida en el techo y en la bandera."""
    if n % 2 != 0:
        raise ValueError(f"el conjunto se parte en dos clases iguales; {n} es impar")
    mitad = n // 2
    plan = _plan_parentesis(longitud)

    probabilidades = plan.pesos / plan.pesos.sum()
    indice_pos = torch.multinomial(probabilidades, mitad, replacement=True, generator=g)
    indice_neg = torch.multinomial(probabilidades, mitad, replacement=True, generator=g)
    h_pos = plan.alturas[indice_pos]
    h_neg = plan.alturas[indice_neg]

    # Balanceadas: un solo lote, cada fila con su techo.
    positivos = _muestrear_tramos(
        plan.prob_prefijo[True], h_pos, h_pos,
        torch.full((mitad,), longitud, dtype=torch.long),
        -_SUELO_PREFIJO, g)

    # No balanceadas: posición de la violación y cuál de los dos casos.
    posicion = torch.zeros(mitad, dtype=torch.long)
    toca_prefijo = torch.zeros(mitad, dtype=torch.bool)
    for h in plan.alturas.tolist():
        filas = (h_neg == h).nonzero(as_tuple=True)[0]
        if filas.numel() == 0:
            continue
        validas = plan.posiciones[h]
        elegida = torch.randint(0, validas.numel(), (filas.numel(),), generator=g)
        posicion[filas] = validas[elegida]
        casos = plan.reparto_casos[h][elegida]
        parte = casos[:, 0] / casos.sum(dim=1)
        sorteo = torch.rand(filas.numel(), generator=g, dtype=torch.float64)
        toca_prefijo[filas] = sorteo < parte

    prefijos = torch.zeros(mitad, max(1, longitud), dtype=torch.long)
    sufijos = torch.zeros(mitad, max(1, longitud), dtype=torch.long)
    pasos_sufijo = longitud - posicion - 1

    for marca in (True, False):
        filas = marca == toca_prefijo
        filas = filas.nonzero(as_tuple=True)[0]
        if filas.numel() == 0:
            continue
        altura = h_neg[filas]
        # Cuando el prefijo toca el techo va con la tabla de "tocando" y techo
        # h; cuando no, con la libre y techo h-1. El sufijo, al contrario.
        techo_pref = altura if marca else (altura - 1).clamp(min=0)
        tramo = _muestrear_tramos(
            plan.prob_prefijo[marca], techo_pref, techo_pref,
            posicion[filas], -_SUELO_PREFIJO, g)
        if tramo.shape[1]:
            prefijos[filas, :tramo.shape[1]] = tramo
        tramo = _muestrear_tramos(
            plan.prob_sufijo[not marca], altura, altura - _SUELO_SUFIJO,
            pasos_sufijo[filas], -1 - _SUELO_SUFIJO, g)
        if tramo.shape[1]:
            sufijos[filas, :tramo.shape[1]] = tramo

    negativos = _componer_negativos(prefijos, sufijos, posicion, longitud)

    movimientos = torch.cat((positivos, negativos), dim=0)
    etiquetas = torch.cat((
        torch.full((mitad,), config.CLASE_BALANCEADA, dtype=torch.long),
        torch.full((mitad,), config.CLASE_NO_BALANCEADA, dtype=torch.long),
    ))
    orden = torch.randperm(n, generator=g)
    return _entrada_parentesis(movimientos[orden]), etiquetas[orden]


def cargar_parentesis(semilla: int, longitud: int) -> DatosParentesis:
    """Construye el problema de los paréntesis. Acepta cualquier L par: la
    prueba de generalización en longitud evalúa con 2L, así que la función se
    llama también con el doble del mayor valor del control."""
    if longitud < 4:
        raise ValueError(
            f"con menos de cuatro símbolos no hay ninguna altura que admita las "
            f"dos clases; se pidió L={longitud}")
    if longitud % 2 != 0:
        raise ValueError(
            f"con L impar ninguna cadena puede estar balanceada; se pidió "
            f"L={longitud}")

    plan = _plan_parentesis(longitud)
    ent_e, obj_e = _construir_parentesis(
        config.N_ENTRENAMIENTO, longitud,
        generador(semilla, longitud, "parentesis/entrenamiento"))
    ent_p, obj_p = _construir_parentesis(
        config.N_PRUEBA_SINTETICOS, longitud,
        generador(semilla, longitud, "parentesis/prueba"))
    return DatosParentesis(
        ent_e, obj_e, ent_p, obj_p,
        config.LINEA_BASE_PARENTESIS_ACIERTO,
        config.LINEA_BASE_PARENTESIS_ENTROPIA,
        longitud,
        alturas=plan.alturas.tolist(),
        pesos_alturas=(plan.pesos / plan.pesos.sum()).tolist(),
        alturas_excluidas=list(plan.excluidas))


# ── Manchas solares ──────────────────────────────────────────────────────────

@dataclass
class DatosManchas:
    """Predicción de las manchas solares a 12 meses (spec §4.3). Entradas de
    forma (N, W, 1) con los W meses que terminan en el mes i; objetivo, el
    valor del mes i + 12. Tensores en el espacio normalizado.

    `fechas_objetivo_prueba` lleva el (año, mes) de cada objetivo de prueba, en
    el mismo orden que los tensores, para que el panel de inspección pueda
    dibujar la predicción contra la serie real con su eje de tiempo.

    La métrica es el error cuadrático dividido entre la varianza de la serie
    anterior al tramo de prueba, que es la misma con que se normaliza. El
    denominador no es la varianza de los objetivos de entrenamiento porque ese
    conjunto cambia con la ventana —con W grande caben menos ventanas al
    principio de la serie—, y entonces la misma predicción daría cifras
    distintas según W y las cuatro ventanas dejarían de ser comparables, que es
    justo lo que la métrica existe para permitir. Con la varianza de la serie,
    la línea base de persistencia sale idéntica para los cuatro valores de W.

    Al ser un cociente de la misma escala, da lo mismo calcularla con los
    valores crudos o con los normalizados; en el espacio normalizado el
    denominador vale uno por construcción.
    """
    entrada_entrenamiento:  torch.Tensor
    objetivo_entrenamiento: torch.Tensor
    entrada_prueba:         torch.Tensor
    objetivo_prueba:        torch.Tensor
    linea_base:             float          # persistencia, con la métrica de arriba
    atajo_lineal:           float          # regresión lineal con ridge, misma métrica
    peso_ridge:             float          # el peso con que se ajustó el atajo
    media:                  float
    desviacion:             float
    varianza_referencia:    float
    fechas_objetivo_prueba: list = field(repr=False)
    ventana:                int = 0


def _leer_serie_manchas() -> tuple:
    """Lee el CSV de SILSO y devuelve los meses definitivos como lista de
    (año, mes, valor). Descarta los provisionales, que el archivo marca en su
    séptimo campo, porque se revisan después de publicarse y cambiarían los
    datos de un alumno a otro según cuándo descargó el archivo.

    Exige que los meses definitivos sean consecutivos: la serie se indexa por
    posición y un hueco desplazaría en silencio el horizonte de 12 meses."""
    if not config.RUTA_MANCHAS.exists():
        raise FileNotFoundError(
            f"no está el CSV de manchas solares en {config.RUTA_MANCHAS}")

    filas = []
    with open(config.RUTA_MANCHAS, encoding="utf-8") as f:
        for numero, linea in enumerate(f, start=1):
            if not linea.strip():
                continue
            campos = linea.split(config.SEPARADOR_MANCHAS)
            if len(campos) != config.CAMPOS_MANCHAS:
                raise ValueError(
                    f"{config.RUTA_MANCHAS}, línea {numero}: se esperaban "
                    f"{config.CAMPOS_MANCHAS} campos y hay {len(campos)}")
            if campos[config.CAMPO_MANCHAS_DEFINITIVO].strip() != config.MARCA_MANCHAS_DEFINITIVO:
                continue
            filas.append((
                int(campos[config.CAMPO_MANCHAS_ANIO]),
                int(campos[config.CAMPO_MANCHAS_MES]),
                float(campos[config.CAMPO_MANCHAS_VALOR]),
            ))

    if not filas:
        raise ValueError(f"{config.RUTA_MANCHAS} no tiene ninguna fila definitiva")

    for i in range(len(filas) - 1):
        anio, mes, _ = filas[i]
        siguiente = filas[i + 1]
        esperado = (anio + 1, 1) if mes == 12 else (anio, mes + 1)
        if (siguiente[0], siguiente[1]) != esperado:
            raise ValueError(
                f"hueco en la serie definitiva: tras {anio}-{mes:02d} viene "
                f"{siguiente[0]}-{siguiente[1]:02d} y se esperaba "
                f"{esperado[0]}-{esperado[1]:02d}")
    return filas


def _indice_inicio_prueba(filas: list) -> int:
    """Posición del primer mes del tramo de prueba dentro de la serie."""
    objetivo = (config.ANIO_INICIO_PRUEBA_MANCHAS, config.MES_INICIO_PRUEBA_MANCHAS)
    for i, (anio, mes, _) in enumerate(filas):
        if (anio, mes) == objetivo:
            return i
    raise ValueError(
        f"la serie definitiva no llega a {objetivo[0]}-{objetivo[1]:02d}, "
        f"que es donde empieza el tramo de prueba")


def cargar_manchas(ventana: int) -> DatosManchas:
    """Construye el problema de las manchas. No lleva semilla: la serie es un
    archivo y la partición es temporal, así que los tensores no dependen del
    azar.

    La muestra i usa los W meses que terminan en el mes i y predice el mes
    i + 12. La partición va por la fecha del objetivo: objetivo desde
    1986-09, prueba; antes, entrenamiento. La normalización usa solo los
    valores de la serie anteriores a esa fecha, para que ninguna estadística
    del futuro se filtre al entrenamiento."""
    if ventana < 1:
        raise ValueError(f"la ventana debe ser de al menos un mes; se pidió W={ventana}")

    filas = _leer_serie_manchas()
    corte = _indice_inicio_prueba(filas)
    serie = torch.tensor([v for _, _, v in filas], dtype=torch.float32)

    pasado = serie[:corte]
    media = float(pasado.mean())
    desviacion = float(pasado.std(unbiased=False))
    if desviacion == 0.0:
        raise ValueError("la serie anterior al tramo de prueba es constante; "
                         "no se puede normalizar")
    serie_norm = (serie - media) / desviacion

    horizonte = config.HORIZONTE_MANCHAS
    ultimo_centro = len(serie) - 1 - horizonte
    if ultimo_centro < ventana - 1:
        raise ValueError(
            f"la serie tiene {len(serie)} meses definitivos, insuficientes para "
            f"una ventana de {ventana} con horizonte de {horizonte}")

    ent_e, obj_e, ent_p, obj_p, fechas_p, persist_p = [], [], [], [], [], []
    for i in range(ventana - 1, ultimo_centro + 1):
        destino = i + horizonte
        ventana_i = serie_norm[i - ventana + 1 : i + 1]
        if destino >= corte:
            ent_p.append(ventana_i)
            obj_p.append(serie_norm[destino])
            fechas_p.append((filas[destino][0], filas[destino][1]))
            # Persistencia: para el mes i + 12 se predice el valor del mes i,
            # que es el último de la ventana.
            persist_p.append(serie_norm[i])
        else:
            ent_e.append(ventana_i)
            obj_e.append(serie_norm[destino])

    if not ent_e or not ent_p:
        raise ValueError(
            f"con W={ventana} uno de los dos conjuntos queda vacío: "
            f"{len(ent_e)} de entrenamiento y {len(ent_p)} de prueba")

    entrada_e = torch.stack(ent_e).unsqueeze(2)
    objetivo_e = torch.stack(obj_e)
    entrada_p = torch.stack(ent_p).unsqueeze(2)
    objetivo_p = torch.stack(obj_p)

    # Varianza de la serie anterior al tramo de prueba, medida sobre la serie
    # ya normalizada: vale uno salvo el error de punto flotante. Se calcula en
    # lugar de escribir 1.0 para que el número salga de los datos y un cambio
    # en la normalización se note aquí.
    varianza = float(serie_norm[:corte].var(unbiased=False))
    if varianza == 0.0:
        raise ValueError("la serie anterior al tramo de prueba tiene varianza "
                         "cero; la métrica dividiría entre cero")
    persistencia = torch.stack(persist_p)
    linea_base = metrica_manchas(persistencia, objetivo_p, varianza)
    atajo, peso = atajo_lineal_manchas(entrada_e, objetivo_e, entrada_p,
                                       objetivo_p, varianza)

    return DatosManchas(
        entrada_e, objetivo_e, entrada_p, objetivo_p, linea_base, atajo, peso,
        media, desviacion, varianza, fechas_p, ventana)


def _ajustar_ridge(x: torch.Tensor, y: torch.Tensor, peso: float) -> tuple:
    """Regresión lineal con término independiente y penalización ridge de peso
    `peso` sobre los coeficientes, no sobre el término independiente: se centran
    las dos variables, se resuelven las ecuaciones normales penalizadas y el
    término sale de las medias. En float64, porque con W = 132 las ventanas se
    solapan casi enteras y las columnas de `x` son casi iguales."""
    media_x, media_y = x.mean(dim=0), y.mean()
    xc, yc = x - media_x, y - media_y
    beta = torch.linalg.solve(
        xc.T @ xc + peso * torch.eye(x.shape[1], dtype=x.dtype), xc.T @ yc)
    return beta, media_y - media_x @ beta


def atajo_lineal_manchas(entrada_e: torch.Tensor, objetivo_e: torch.Tensor,
                         entrada_p: torch.Tensor, objetivo_p: torch.Tensor,
                         varianza_referencia: float) -> tuple:
    """El atajo lineal de las manchas: la regresión del valor de dentro de 12
    meses sobre los W valores de la ventana, con ridge, medida en el tramo de
    prueba con la métrica de D5. Devuelve (medida, peso de ridge).

    Es la línea contra la que se dice que una red aprendió (D158): todas le
    ganan a la persistencia entre las épocas 1 y 3, así que la persistencia no
    separa a nadie, y el atajo es lo que logra una red sin estado que solo pesa
    los meses que ve. El peso de ridge se elige entre
    `config.PESOS_RIDGE_ATAJO` en la parte final del tramo de entrenamiento —el
    último `config.FRACCION_VALIDACION_ATAJO` de sus ventanas, en orden
    cronológico, ajustando con lo anterior— y nunca en la prueba; con el peso
    elegido se reajusta con todo el entrenamiento. Con W = 12, 36 y 66 elige el
    menor y el atajo es el de mínimos cuadrados sin regularizar; con W = 132
    elige 100. Lo mide también `experimentos/atajo_manchas.py` por otra ruta."""
    x = entrada_e.squeeze(-1).double().cpu()
    y = objetivo_e.double().cpu()
    xp = entrada_p.squeeze(-1).double().cpu()
    yp = objetivo_p.double().cpu()
    corte = int(round(x.shape[0] * (1.0 - config.FRACCION_VALIDACION_ATAJO)))
    if corte < 1 or corte >= x.shape[0]:
        raise ValueError(
            f"el tramo de entrenamiento ({x.shape[0]} ventanas) no se puede "
            f"partir para elegir el peso de ridge")
    elegido, mejor = None, None
    for peso in config.PESOS_RIDGE_ATAJO:
        beta, sesgo = _ajustar_ridge(x[:corte], y[:corte], peso)
        medida = metrica_manchas(x[corte:] @ beta + sesgo, y[corte:],
                                 varianza_referencia)
        if mejor is None or medida < mejor:
            elegido, mejor = peso, medida
    beta, sesgo = _ajustar_ridge(x, y, elegido)
    return metrica_manchas(xp @ beta + sesgo, yp, varianza_referencia), elegido


def metrica_manchas(prediccion: torch.Tensor, objetivo: torch.Tensor,
                    varianza_referencia: float) -> float:
    """Error cuadrático dividido entre la varianza de la serie anterior al
    tramo de prueba. Es la métrica con que se compara cualquier predicción de
    manchas, incluida la línea base de persistencia. El denominador no depende
    de la ventana, así que las cuatro ventanas del control se comparan entre
    sí."""
    return float(((prediccion - objetivo) ** 2).mean()) / varianza_referencia


# ── Texto ────────────────────────────────────────────────────────────────────

@dataclass
class DatosTexto:
    """Predicción del siguiente carácter sobre el Quijote (spec §4.4).

    No hay conjunto de entrenamiento fijo: en cada época se muestrean ventanas
    nuevas del tramo de entrenamiento con `muestrear_entrenamiento`, así que la
    red recorre todo el corpus a lo largo de las épocas sin que el tope de
    10,000 ventanas limite lo que ve. El conjunto de prueba sí es fijo.

    `corpus_entrenamiento` y `corpus_prueba` son los índices de carácter de
    cada tramo, no ventanas. El vocabulario es la lista ordenada de caracteres
    del texto limpio completo; `indice_de` es su inversa.
    """
    corpus_entrenamiento: torch.Tensor = field(repr=False)
    corpus_prueba:        torch.Tensor = field(repr=False)
    entrada_prueba:       torch.Tensor = field(repr=False)
    objetivo_prueba:      torch.Tensor = field(repr=False)
    vocabulario:          list = field(repr=False)
    indice_de:            dict = field(repr=False)
    linea_base:           float = 0.0   # bits por carácter
    pasos:                int = 0
    n_caracteres_limpios: int = 0
    semilla:              int = 0

    def muestrear_entrenamiento(self, generador: torch.Generator) -> tuple:
        """Muestrea `config.N_ENTRENAMIENTO` ventanas de T + 1 caracteres con
        inicio uniforme en el tramo de entrenamiento. Devuelve (entrada,
        objetivo): la entrada son los primeros T caracteres de cada ventana y
        el objetivo esos mismos desplazados uno, porque la pérdida del texto se
        calcula en todos los pasos. Se llama una vez por época, con el
        generador del par para que las dos redes vean las mismas ventanas."""
        n = self.corpus_entrenamiento.numel()
        topes = n - self.pasos
        if topes < 1:
            raise ValueError(
                f"el tramo de entrenamiento tiene {n} caracteres, insuficientes "
                f"para ventanas de {self.pasos + 1}")
        # Los índices se sortean siempre en la CPU, con el generador sembrado, y
        # solo después se mueven adonde esté el corpus: un generador de CUDA da
        # otra secuencia, y entonces la misma semilla vería ventanas distintas
        # según el dispositivo.
        inicios = torch.randint(0, topes, (config.N_ENTRENAMIENTO,), generator=generador)
        desplazamientos = torch.arange(self.pasos + 1)
        indices = (inicios.unsqueeze(1) + desplazamientos).to(
            self.corpus_entrenamiento.device)
        ventanas = self.corpus_entrenamiento[indices]
        return ventanas[:, :-1], ventanas[:, 1:]


def _texto_limpio() -> str:
    """Lee el archivo de Project Gutenberg y devuelve solo la obra: convierte
    CRLF a LF y recorta el encabezado y la licencia por sus propias marcas. El
    archivo en disco los conserva íntegros, que es lo que pide la licencia; lo
    que no debe entrar al corpus es el inglés administrativo, porque falsearía
    el vocabulario y las frecuencias de la línea base."""
    if not config.RUTA_TEXTO.exists():
        raise FileNotFoundError(f"no está el corpus de texto en {config.RUTA_TEXTO}")

    crudo = config.RUTA_TEXTO.read_text(encoding="utf-8").replace("\r\n", "\n")

    inicio = crudo.find(config.MARCA_INICIO_GUTENBERG)
    if inicio < 0:
        raise ValueError(
            f"{config.RUTA_TEXTO} no tiene la marca {config.MARCA_INICIO_GUTENBERG!r}")
    salto = crudo.find("\n", inicio)
    if salto < 0:
        raise ValueError("la marca de inicio de Gutenberg no termina en salto de línea")

    fin = crudo.find(config.MARCA_FIN_GUTENBERG, salto)
    if fin < 0:
        raise ValueError(
            f"{config.RUTA_TEXTO} no tiene la marca {config.MARCA_FIN_GUTENBERG!r}")

    limpio = crudo[salto + 1 : fin].strip("\n")
    if not limpio:
        raise ValueError("el texto entre las dos marcas de Gutenberg está vacío")
    return limpio


def _linea_base_texto(entrenamiento: torch.Tensor, prueba: torch.Tensor,
                      tamanio_vocabulario: int) -> float:
    """Entropía cruzada en bits por carácter de un modelo de frecuencias
    ajustado al tramo de entrenamiento y evaluado en el de prueba. El suavizado
    de sumar uno evita que un carácter que solo aparece en la prueba dé
    probabilidad cero y entropía infinita.

    Es la línea base del panel de curvas: una red que no aprende nada del
    contexto no puede bajar de aquí."""
    conteos = torch.bincount(entrenamiento, minlength=tamanio_vocabulario).double() + 1.0
    probabilidades = conteos / conteos.sum()
    bits = -torch.log2(probabilidades[prueba])
    return float(bits.mean())


def cargar_texto(semilla: int, pasos: int) -> DatosTexto:
    """Construye el problema del texto. El vocabulario sale del texto limpio
    completo, no solo del tramo de entrenamiento, para que un carácter raro del
    último 10 % no deje a la red sin índice con que representarlo.

    El conjunto de prueba son ventanas consecutivas y sin traslape del tramo de
    prueba: cada una consume T + 1 caracteres y la siguiente empieza donde
    acabó la anterior, así que ningún carácter se evalúa dos veces."""
    if pasos < 1:
        raise ValueError(f"el texto necesita al menos un paso; se pidió T={pasos}")

    limpio = _texto_limpio()
    vocabulario = sorted(set(limpio))
    indice_de = {c: i for i, c in enumerate(vocabulario)}
    corpus = torch.tensor([indice_de[c] for c in limpio], dtype=torch.long)

    corte = int(len(corpus) * (1.0 - config.FRACCION_PRUEBA_TEXTO))
    entrenamiento = corpus[:corte]
    prueba = corpus[corte:]
    if entrenamiento.numel() <= pasos or prueba.numel() <= pasos:
        raise ValueError(
            f"con T={pasos} no caben ventanas: {entrenamiento.numel()} caracteres "
            f"de entrenamiento y {prueba.numel()} de prueba")

    n_ventanas = prueba.numel() // (pasos + 1)
    if n_ventanas < 1:
        raise ValueError(
            f"el tramo de prueba tiene {prueba.numel()} caracteres, insuficientes "
            f"para una ventana de {pasos + 1}")
    recortado = prueba[: n_ventanas * (pasos + 1)].view(n_ventanas, pasos + 1)
    entrada_prueba = recortado[:, :-1]
    objetivo_prueba = recortado[:, 1:]

    linea_base = _linea_base_texto(entrenamiento, prueba, len(vocabulario))

    return DatosTexto(
        corpus_entrenamiento=entrenamiento,
        corpus_prueba=prueba,
        entrada_prueba=entrada_prueba,
        objetivo_prueba=objetivo_prueba,
        vocabulario=vocabulario,
        indice_de=indice_de,
        linea_base=linea_base,
        pasos=pasos,
        n_caracteres_limpios=len(limpio),
        semilla=semilla,
    )


def mover(d, dispositivo: str):
    """Mueve al dispositivo todos los tensores de un objeto de datos, en sitio,
    y lo devuelve.

    En sitio porque cada carga construye su propio objeto y nadie más lo
    comparte. Con el dispositivo "cpu" no hace nada: `to` devuelve el mismo
    tensor, así que el camino de la CPU queda exactamente como estaba."""
    for nombre, valor in vars(d).items():
        if isinstance(valor, torch.Tensor):
            setattr(d, nombre, valor.to(dispositivo))
    return d


def generador_texto(semilla: int, pasos: int, epoca: int) -> torch.Generator:
    """Generador con que se muestrean las ventanas de una época del texto. La
    época entra en la semilla derivada para que cada época vea ventanas
    distintas y la corrida siga siendo reproducible: repetir semilla, perilla y
    época da exactamente las mismas ventanas."""
    return generador(semilla, pasos, f"texto/entrenamiento/{epoca}")
