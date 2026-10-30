"""
enjambre.py — TalleRNN
De qué redes se compone el enjambre de un módulo: la tabla de valores de cada
módulo, las reglas de las casillas que eligen cuáles entran, y la construcción
de las redes a partir de la base.

El principio que este archivo implementa (spec §2). Las redes del enjambre son
idénticas salvo en un hiperparámetro, para que lo que el alumno ve se pueda
atribuir a él. Hay una configuración base —una RNN simple con tanh, las unidades
de `config.UNIDADES_BASE` y una capa, con los pesos que PyTorch da por omisión—
que es la misma en todos los módulos, y cada red del enjambre es una copia de
esa base hecha con la semilla a la que se le cambia solo lo que su valor cambia
(D85). Lo que el valor no toca empieza igual en todas: en el módulo Celda, la
capa de salida, y en el texto también la incrustación (D88). Lo que decide qué
se copia es la forma: se carga de la base todo lo que en la red tiene la misma
forma, así que una capa cuyo tamaño cambia —la recurrente y la de salida del
módulo Unidades— nace de la semilla, y en Inicialización y en Activación, donde
no cambia ninguna forma, las redes parten de los pesos de la base y lo que su
valor cambia se escribe encima (D131).

Por qué las reglas de las casillas viven aquí y no en la interfaz. Son las de
TalleCNN (D158 a D163 de allí): mínimo dos redes, porque con una no hay nada que
comparar, y como máximo el tope del dispositivo, ocho en la GPU y cuatro en la
CPU (D83). La interfaz pregunta y pinta; quien decide si una selección se puede
entrenar es el motor, al lado de las tablas que describe. Marcar de más se
rechaza en lugar de entrenar las primeras marcadas: eso dejaría una casilla
marcada cuyo red no existe, que es la interfaz mintiendo en pantalla.

Qué es el índice y qué es la variante, que son dos cosas. El índice es la
posición de la red en el enjambre construido, de cero a N-1, y es con lo que el
resto del programa la nombra: la red seleccionada, las filas del mapa, las
curvas, el canal visual. La variante es su índice en la tabla COMPLETA de su
módulo, y de ella salen su etiqueta y su color. Coinciden solo cuando están
todas marcadas; con la GRU desmarcada, la LSTM tiene índice 1 y variante 2
(D160 de TalleCNN).

Este módulo no entrena, no dibuja y no conoce la interfaz. El bucle de las
épocas es `entrenamiento.py`.
"""

from dataclasses import dataclass

import re

import torch
from torch import nn

import config
import modelos


@dataclass(frozen=True)
class Valor:
    """Un valor de un módulo: una casilla, y una red si está marcada.

    `clave` es cómo se nombra por dentro, `etiqueta` cómo se rotula en pantalla
    y `color` el que esa red conserva en todos los paneles. `tipo` es el tipo de
    celda y `unidades` el tamaño de la capa recurrente con que se construye su
    red.

    `compacto` es cómo se escribe el valor en la notación compacta de la barra
    global, donde los valores del módulo van uno detrás de otro detrás del
    nombre del hiperparámetro: "H = 16, 32, 64, 128" (spec §8.2). Es más corto
    que la etiqueta cuando la etiqueta repite ahí lo que el nombre del
    hiperparámetro ya dice; con las cuatro etiquetas enteras, esa línea se salía
    del borde derecho de la ventana en su tamaño mínimo.

    Los cuatro últimos describen la red entera y no solo lo que el módulo
    varía, y eso es deliberado: así la tabla de cualquier módulo dice con qué se
    construye cada una de sus redes sin que haya que saber qué módulo es. En
    Celda las tres filas llevan las unidades de la base y en Unidades las cuatro
    llevan la RNN simple; lo que varía es lo que cambia de una fila a otra.

    `inicializacion` es con qué empieza la matriz recurrente —la de PyTorch por
    omisión, una ortogonal sorteada con la semilla o la identidad— y solo la
    cambia el módulo Inicialización (spec §4.3). `activacion` es la de la capa
    recurrente, y solo la cambia el módulo Activación (spec §4.4); las celdas de
    compuertas no eligen la suya, así que en sus filas es siempre la de la
    base. `capas` es cuántas capas recurrentes apiladas lleva la RNN simple, y
    solo la cambia el módulo Capas (spec §4.5)."""
    clave:    str
    etiqueta: str
    compacto: str
    color:    tuple
    tipo:     str
    unidades: int
    inicializacion: str = "omision"
    activacion:     str = modelos.ACTIVACION_TANH
    capas:          int = 1


# ── Con qué empieza la matriz recurrente ─────────────────────────────────────
# Los tres valores del módulo Inicialización (spec §4.3). Cambian SOLO la matriz
# recurrente: los sesgos, los pesos de entrada y la capa de salida se quedan
# como los de la base (D85, D88). La receta IRNN, que además cambia la
# activación, los sesgos y la escala de la entrada, no entra (D86).
INIT_OMISION = "omision"
INIT_ORTOGONAL = "ortogonal"
INIT_IDENTIDAD = "identidad"
INICIALIZACIONES = (INIT_OMISION, INIT_ORTOGONAL, INIT_IDENTIDAD)


# ── Las tablas de los módulos ────────────────────────────────────────────────
# Una tabla por módulo, en el orden en que sus casillas se numeran, y de su
# longitud sale cuántas casillas tiene. El valor de la base va entre ellos, para
# que la red de referencia esté siempre en pantalla (spec §2).

_VALORES = {
    config.MODULO_CELDA: (
        Valor("rnn",  "RNN simple", "RNN simple", config.PALETA_CELDA[0],
              modelos.TIPO_RNN, config.UNIDADES_BASE),
        Valor("gru",  "GRU",        "GRU",        config.PALETA_CELDA[1],
              modelos.TIPO_GRU, config.UNIDADES_BASE),
        Valor("lstm", "LSTM",       "LSTM",       config.PALETA_CELDA[2],
              modelos.TIPO_LSTM, config.UNIDADES_BASE),
    ),
    # Unidades: la misma RNN simple con tanh de la base, con 16, 32, 64 y 128
    # unidades (spec §4.2). La etiqueta dice el número y la palabra, que es lo
    # que distingue una red de otra en los paneles —"RNN simple" no lo diría,
    # porque las cuatro lo son—, y en la notación compacta va solo el número,
    # porque ahí la palabra ya está en la H que los encabeza.
    config.MODULO_UNIDADES: tuple(
        Valor(f"h{h}", f"{h} unidades", str(h), config.PALETA_UNIDADES[i],
              modelos.TIPO_RNN, h)
        for i, h in enumerate((16, 32, 64, 128))
    ),
    # Inicialización: la misma RNN simple con tanh y las unidades de la base,
    # con tres matrices recurrentes de partida (spec §4.3). La etiqueta dice la
    # matriz, porque es lo único que distingue una red de otra. En la notación
    # compacta la primera va sin el "por": con él la línea medía 87 caracteres y
    # en la ventana mínima se le cortaban los dos últimos.
    config.MODULO_INICIALIZACION: (
        Valor("omision",   "por omisión", "omisión",
              config.PALETA_INICIALIZACION[0], modelos.TIPO_RNN,
              config.UNIDADES_BASE, inicializacion=INIT_OMISION),
        Valor("ortogonal", "ortogonal",   "ortogonal",
              config.PALETA_INICIALIZACION[1], modelos.TIPO_RNN,
              config.UNIDADES_BASE, inicializacion=INIT_ORTOGONAL),
        Valor("identidad", "identidad",   "identidad",
              config.PALETA_INICIALIZACION[2], modelos.TIPO_RNN,
              config.UNIDADES_BASE, inicializacion=INIT_IDENTIDAD),
    ),
    # Activación: la misma RNN simple de la base con las dos activaciones que
    # `nn.RNN` admite (spec §4.4). Las dos redes tienen los mismos pesos
    # iniciales; lo único que cambia es la función.
    config.MODULO_ACTIVACION: (
        Valor("tanh", "tanh", "tanh", config.PALETA_ACTIVACION[0],
              modelos.TIPO_RNN, config.UNIDADES_BASE,
              activacion=modelos.ACTIVACION_TANH),
        Valor("relu", "ReLU", "ReLU", config.PALETA_ACTIVACION[1],
              modelos.TIPO_RNN, config.UNIDADES_BASE,
              activacion=modelos.ACTIVACION_RELU),
    ),
}

# Cuál de los valores de cada módulo es el de la base, por su posición en la
# tabla. En Celda es la RNN simple, que es la base entera (spec §3.1); en
# Unidades, la de 64, que son las unidades de la base; en Inicialización, la
# matriz que PyTorch pone por omisión; y en Activación, la tangente hiperbólica.
_VARIANTE_BASE = {
    config.MODULO_CELDA: 0,
    config.MODULO_UNIDADES: 2,
    config.MODULO_INICIALIZACION: 0,
    config.MODULO_ACTIVACION: 0,
}


def valores(modulo: str) -> tuple:
    """La tabla de un módulo: un `Valor` por casilla, en el orden de sus
    filas."""
    if modulo not in _VALORES:
        raise ValueError(f"módulo desconocido: {modulo!r}; los que hay son "
                         f"{tuple(_VALORES)}")
    return _VALORES[modulo]


def variante_base(modulo: str) -> int:
    """Qué posición de la tabla es la de la base."""
    if modulo not in _VARIANTE_BASE:
        raise ValueError(f"módulo desconocido: {modulo!r}; los que hay son "
                         f"{tuple(_VARIANTE_BASE)}")
    return _VARIANTE_BASE[modulo]


# ── Las casillas y sus reglas ────────────────────────────────────────────────

def _validar_seleccion(modulo: str, seleccion) -> None:
    """Lanza RuntimeError si la selección está mal formada: módulo desconocido,
    algo que no es una tupla, longitud distinta del número de casillas, o alguna
    entrada que no es bool.

    Es un fallo de programa y no un gesto del alumno. Lo que el alumno puede
    pedir y no se puede entrenar —menos de dos redes, más que el tope— lo
    describe `problema_seleccion` devolviendo un motivo."""
    tabla = valores(modulo)
    if not isinstance(seleccion, tuple) or len(seleccion) != len(tabla):
        raise RuntimeError(
            f"selección mal formada para {modulo!r}: se esperaba una tupla de "
            f"{len(tabla)} bool y llegó {seleccion!r}")
    if not all(isinstance(marcada, bool) for marcada in seleccion):
        raise RuntimeError(
            f"selección mal formada para {modulo!r}: todas las entradas tienen "
            f"que ser bool y llegó {seleccion!r}")


def seleccion_defecto(modulo: str, dispositivo: str) -> tuple:
    """Con qué casillas nace un módulo: todas marcadas, y si su tabla pasara del
    tope del dispositivo, las primeras que quepan.

    Ningún módulo de esta versión pasa de cuatro valores, así que hoy el recorte
    no actúa; está para que añadir un módulo con más no arranque en una
    selección que `problema_seleccion` rechaza."""
    n = len(valores(modulo))
    cabe = min(config.tope_enjambre(dispositivo), n)
    return tuple(i < cabe for i in range(n))


def problema_seleccion(modulo: str, seleccion: tuple,
                       dispositivo: str) -> str:
    """Qué impide entrenar con esta selección: la cadena vacía si nada,
    "minimo" o "maximo".

    Mínimo dos redes: con una no hay nada que comparar, y el enjambre entero
    existe para comparar. Máximo el tope del dispositivo, porque es lo que cabe
    bajo el límite de tiempo de una corrida (D81, D83)."""
    _validar_seleccion(modulo, seleccion)
    marcadas = sum(seleccion)
    if marcadas < 2:
        return "minimo"
    if marcadas > config.tope_enjambre(dispositivo):
        return "maximo"
    return ""


def indices_marcados(seleccion: tuple) -> list:
    """Las posiciones de tabla marcadas, en orden. Cada una es la variante de
    una red, y su posición en esta lista es el índice de esa red."""
    return [i for i, marcada in enumerate(seleccion) if marcada]


def indice_de_la_base(modulo: str, seleccion: tuple) -> int:
    """Qué red del enjambre es la base, por su índice.

    Es la que la aplicación deja seleccionada al abrir y al regenerar (spec
    §8.7). Si el alumno desmarcó la base, se selecciona la primera: el enjambre
    sigue teniendo una red seleccionada, que es lo que los paneles de detalle
    necesitan."""
    marcados = indices_marcados(seleccion)
    if not marcados:
        raise RuntimeError(f"la selección de {modulo!r} no tiene ninguna "
                           f"casilla marcada: {seleccion!r}")
    variante = variante_base(modulo)
    return marcados.index(variante) if variante in marcados else 0


# ── La base y las redes del enjambre ─────────────────────────────────────────

def _copiar(red: nn.Module) -> dict:
    """Una copia de los pesos independiente de la red: cada tensor desprendido
    del grafo y clonado."""
    return {nombre: tensor.detach().clone()
            for nombre, tensor in red.state_dict().items()}


def pesos_de_la_base(problema: str, semilla: int,
                     tamanio_vocabulario: int = 0) -> dict:
    """El estado de la red base: la RNN simple con tanh construida justo después
    de sembrar la semilla.

    Se siembra aquí y la red se construye en la CPU; quien la quiera en la GPU
    la mueve después, para que los pesos iniciales sean los mismos en los dos
    dispositivos.

    Es la referencia de todo el enjambre: cada red se construye y después se le
    carga encima lo que su valor no cambia, así que la diferencia entre dos
    redes es la diferencia entre sus valores y no entre dos inicializaciones
    (D85)."""
    torch.manual_seed(semilla)
    base = modelos.construir(problema, modelos.TIPO_RNN, tamanio_vocabulario)
    return _copiar(base)


def es_la_base(modulo: str, variante: int) -> bool:
    """Si ese valor es el de la base del módulo. Es lo que decide que su red se
    cargue entera de la base en lugar de copiarle solo una parte."""
    return variante == variante_base(modulo)


def construir_red(problema: str, modulo: str, variante: int, semilla: int,
                  pesos_base: dict,
                  tamanio_vocabulario: int = 0) -> modelos.RedRecurrente:
    """La red de un valor: la base con lo que su valor cambia, en la CPU.

    Se siembra con la misma semilla antes de construir cada red y no una sola
    vez antes de todas, y eso es deliberado: así los pesos de una red dependen
    solo de la semilla y de su valor, y no de cuántas casillas hay marcadas ni
    de en qué orden se construyeron. Con una siembra única, desmarcar la GRU
    cambiaría los pesos iniciales de la LSTM y el alumno vería moverse una red
    que no tocó.

    Qué se copia de la base, en tres pasos. La red se construye con la semilla;
    después se le carga de la base todo lo que en ella tiene la misma forma, que
    es lo que su valor no cambia; y al final se aplica lo que su valor sí
    cambia y no estaba ya en la construcción, que hoy es la matriz recurrente
    del módulo Inicialización. El valor de la base se carga entero y de una vez,
    así que es la base bit a bit: en Unidades eso hace que la red de 64 sea la
    misma red que la RNN simple del módulo Celda, y en Inicialización y en
    Activación, que la de "por omisión" y la de tanh lo sean también."""
    return construir_red_de_valor(
        problema, valores(modulo)[variante], es_la_base(modulo, variante),
        semilla, pesos_base, tamanio_vocabulario)


def construir_red_de_valor(problema: str, valor: Valor, es_base: bool,
                           semilla: int, pesos_base: dict,
                           tamanio_vocabulario: int = 0) -> modelos.RedRecurrente:
    """Lo que `construir_red` hace para el valor de una tabla, para un `Valor`
    cualquiera. Existe porque los arneses de medición construyen redes de valores
    que ningún módulo del programa tiene todavía, como las de varias capas, y
    quieren hacerlo por el mismo camino que el enjambre y no por una copia suya.

    Las capas de encima de la primera nacen de la semilla, sembrada otra vez
    antes de construir (D97): la primera capa de una red de varias capas sale
    igual que la de la base porque `nn.RNN` sortea sus pesos capa por capa y la
    primera se sortea antes que las demás, y además se copia de la base, que es
    lo que garantiza la igualdad aunque ese orden cambiara."""
    torch.manual_seed(semilla)
    red = modelos.construir(problema, valor.tipo, tamanio_vocabulario,
                            unidades=valor.unidades,
                            activacion=valor.activacion, capas=valor.capas)
    if es_base:
        # Entero y en modo estricto: si la red de este valor no tuviera
        # exactamente las piezas de la base, aquí se sabría en lugar de salir
        # una red a medio copiar que nadie distingue de la base.
        red.load_state_dict(pesos_base)
    else:
        _cargar_lo_que_no_cambia(red, pesos_base)
    _iniciar_matriz_recurrente(red, valor.inicializacion, semilla)
    return red


# Las piezas de las capas recurrentes de encima de la primera, que es como
# `nn.RNN` nombra los pesos de una red apilada: `recurrente.weight_ih_l1`,
# `recurrente.bias_hh_l2`. Solo esas pueden faltar en la base (D131).
_PIEZA_DE_CAPA_SUPERIOR = re.compile(
    r"^recurrente\.(weight|bias)_(ih|hh)_l[1-9][0-9]*$")


def _es_de_capa_superior(nombre: str) -> bool:
    """Si la pieza es de una capa recurrente de encima de la primera."""
    return _PIEZA_DE_CAPA_SUPERIOR.match(nombre) is not None


def _cargar_lo_que_no_cambia(red: modelos.RedRecurrente,
                             pesos_base: dict) -> None:
    """Carga en la red todos los pesos de la base que tienen en ella la misma
    forma, que es la regla general del enjambre: lo que el valor no cambia
    empieza igual en todas las redes (spec §2, D85, D88).

    Por qué la forma es el criterio, y qué pasa en cada módulo:

    - en Celda, la capa recurrente de la GRU y la de la LSTM no tienen la forma
      de la de la base —son sus compuertas apiladas—, así que no se copia; la
      capa de salida sí, porque las tres celdas llevan las unidades de la base,
      y copiarla es lo que hace que la diferencia entre ellas sea la celda y
      nada más (D88);
    - en Unidades no coincide nada: con otro número de unidades cambian de forma
      tanto la capa recurrente como la de salida, que lee el estado. Esa red
      nace entera de la semilla, que es lo más cerca de la base que se puede
      estar cuando la forma no coincide (spec §4.2); la semilla es la misma, así
      que la corrida se repite;
    - en Inicialización y en Activación coincide todo, y eso es lo que se
      quiere: las redes de esos dos módulos parten de los mismos pesos y lo que
      cambia es la matriz recurrente que se escribe después, o la función que se
      les aplica (spec §4.3, §4.4).

    Una pieza de la base que no exista en la red se ignora y una de la red que
    no exista en la base es un error: lo primero es el caso normal de un módulo
    que cambia la forma de una capa, y lo segundo quiere decir que la base no es
    la red que se cree. La única excepción son las piezas de las capas
    recurrentes de encima de la primera, que la base de una capa no puede traer:
    en el módulo Capas la primera capa se copia de la base y las demás nacen de
    la semilla. Cualquier otra pieza faltante sigue siendo un error."""
    destino = red.state_dict()
    faltan = [nombre for nombre in destino
              if nombre not in pesos_base and not _es_de_capa_superior(nombre)]
    if faltan:
        raise RuntimeError(
            f"la base no trae piezas que esta red tiene: faltan {faltan}")
    recortado = {nombre: pesos_base[nombre] for nombre, tensor in destino.items()
                 if nombre in pesos_base
                 and pesos_base[nombre].shape == tensor.shape}
    red.load_state_dict(recortado, strict=False)


def _iniciar_matriz_recurrente(red: modelos.RedRecurrente, cual: str,
                               semilla: int) -> None:
    """Escribe en la matriz recurrente la que pida el valor del módulo
    Inicialización, y nada más: los sesgos, los pesos de entrada y la capa de
    salida se quedan con los de la base (spec §4.3).

    Con "por omisión" no se toca nada, porque los pesos que la red ya tiene son
    los que PyTorch puso o los que se copiaron de la base.

    La ortogonal se sortea tras sembrar la semilla otra vez, por lo mismo que se
    siembra antes de construir cada red (D97): así la matriz depende solo de la
    semilla y del valor, y no de cuántos números aleatorios haya consumido la
    construcción de esta red en particular. Dos corridas con la misma semilla
    dan la misma matriz.

    Qué enseñan las otras dos, que es por lo que el módulo existe. Las dos
    conservan la señal de error hacia atrás mucho mejor que la de PyTorch: al
    nacer, el factor por paso pasa de ×0.58 a ×0.93 con la identidad y a ×0.96
    con la ortogonal, medido en `experimentos/resultados/receta_irnn.txt` sobre
    cinco semillas en la suma con T=10. Empezar así no basta: con T=100 ninguna
    de las tres aprende, y el entrenamiento vuelve a apagar la señal."""
    if cual not in INICIALIZACIONES:
        raise ValueError(f"inicialización desconocida: {cual!r}; las que hay "
                         f"son {INICIALIZACIONES}")
    if cual == INIT_OMISION:
        return
    matriz = red.recurrente.weight_hh_l0
    filas, columnas = matriz.shape
    if filas != columnas:
        raise RuntimeError(
            f"la inicialización {cual!r} escribe la matriz recurrente entera y "
            f"la de una red de tipo {red.tipo!r} no es cuadrada: es de "
            f"{filas}×{columnas}, las compuertas apiladas")
    with torch.no_grad():
        if cual == INIT_IDENTIDAD:
            matriz.copy_(torch.eye(filas, dtype=matriz.dtype))
        else:
            torch.manual_seed(semilla)
            nn.init.orthogonal_(matriz)


def generar(problema: str, modulo: str, semilla: int, seleccion: tuple,
            dispositivo: str, tamanio_vocabulario: int = 0) -> list:
    """Las redes del enjambre, en el orden de las casillas marcadas.

    Devuelve una lista de diccionarios con lo que el resto del programa necesita
    de cada red: su índice, su variante, su etiqueta, su color, su tipo de celda
    y la red ya en su dispositivo.

    Una selección que `problema_seleccion` rechaza lanza RuntimeError: la
    interfaz la filtra antes y avisa, así que llegar aquí con ella es un fallo
    de programa."""
    problema_hay = problema_seleccion(modulo, seleccion, dispositivo)
    if problema_hay:
        raise RuntimeError(
            f"la selección {seleccion!r} de {modulo!r} no se puede entrenar "
            f"({problema_hay})")

    base = pesos_de_la_base(problema, semilla, tamanio_vocabulario)
    tabla = valores(modulo)
    redes = []
    for indice, variante in enumerate(indices_marcados(seleccion)):
        red = construir_red(problema, modulo, variante, semilla, base,
                            tamanio_vocabulario)
        redes.append({
            "indice": indice,
            "variante": variante,
            "etiqueta": tabla[variante].etiqueta,
            "color": tabla[variante].color,
            "tipo": tabla[variante].tipo,
            "red": red.to(dispositivo),
        })
    return redes
