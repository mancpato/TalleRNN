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
capa de salida, y en el texto también la incrustación (D88). Cuando el valor
cambia el tamaño de una capa, como en el módulo Unidades, esa capa no se puede
copiar y nace de la semilla; de eso se ocupa `_cargar_lo_que_no_cambia`.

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

    Los dos últimos describen la red entera y no solo lo que el módulo varía, y
    eso es deliberado: así la tabla de cualquier módulo dice con qué se
    construye cada una de sus redes sin que haya que saber qué módulo es. En
    Celda las tres filas llevan las unidades de la base y en Unidades las cuatro
    llevan la RNN simple; lo que varía es lo que cambia de una fila a otra."""
    clave:    str
    etiqueta: str
    compacto: str
    color:    tuple
    tipo:     str
    unidades: int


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
}

# Cuál de los valores de cada módulo es el de la base, por su posición en la
# tabla. En Celda es la RNN simple, que es la base entera (spec §3.1); en
# Unidades, la de 64, que son las unidades de la base.
_VARIANTE_BASE = {
    config.MODULO_CELDA: 0,
    config.MODULO_UNIDADES: 2,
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

    Qué se copia de la base. El valor de la base se carga entero de la base, así
    que es la base bit a bit; en el módulo Unidades eso hace que la red de 64
    sea la misma red que la RNN simple del módulo Celda. Los demás valores
    copian de la base lo que su valor no toca, que es lo que
    `_cargar_lo_que_no_cambia` decide (D85, D88)."""
    valor = valores(modulo)[variante]
    torch.manual_seed(semilla)
    red = modelos.construir(problema, valor.tipo, tamanio_vocabulario,
                            unidades=valor.unidades)
    if es_la_base(modulo, variante):
        red.load_state_dict(pesos_base)
        return red
    _cargar_lo_que_no_cambia(red, pesos_base)
    return red


def _cargar_lo_que_no_cambia(red: modelos.RedRecurrente,
                             pesos_base: dict) -> None:
    """Carga en la red los pesos de la base que su valor no toca: la capa de
    salida y, cuando existe, la incrustación, y solo si tienen la misma forma
    que en la base.

    Los nombres se filtran por el prefijo del submódulo, que es como
    `state_dict` los escribe: `salida.weight`, `incrustacion.weight`. La capa
    recurrente no se toca, porque es lo que el tipo de celda cambia y sus pesos
    ni siquiera tienen la misma forma en las tres celdas.

    Por qué además se comparan las formas, que es lo que trae el módulo
    Unidades. En Celda la capa de salida tiene la misma forma en las tres redes
    —las tres llevan las unidades de la base—, así que copiarla es lo que hace
    que la diferencia entre ellas sea la celda y nada más (D88). En Unidades no:
    la capa de salida lee el estado, así que con otro número de unidades cambia
    de forma y no hay nada que copiar. Esa red nace entera de la semilla, que es
    lo más cerca de la base que se puede estar cuando la forma no coincide (spec
    §4.2); la semilla es la misma, así que la corrida se repite.

    Una forma que no coincide se salta en silencio y una pieza que falta en la
    base es un error: lo primero es el caso normal de un módulo que cambia el
    tamaño, y lo segundo quiere decir que la base no es la red que se cree."""
    prefijos = ["salida."]
    if red.incrustacion is not None:
        prefijos.append("incrustacion.")
    destino = red.state_dict()
    esperados = [nombre for nombre in destino
                 if any(nombre.startswith(p) for p in prefijos)]
    faltan = [nombre for nombre in esperados if nombre not in pesos_base]
    if faltan:
        raise RuntimeError(
            f"la base no trae los pesos que esta red debe copiar de ella: "
            f"faltan {faltan}")
    recortado = {nombre: pesos_base[nombre] for nombre in esperados
                 if pesos_base[nombre].shape == destino[nombre].shape}
    red.load_state_dict(recortado, strict=False)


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
