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
capa de salida, y en el texto también la incrustación (D88).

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
    celda con que se construye su red."""
    clave:    str
    etiqueta: str
    color:    tuple
    tipo:     str


# ── Las tablas de los módulos ────────────────────────────────────────────────
# Una tabla por módulo, en el orden en que sus casillas se numeran, y de su
# longitud sale cuántas casillas tiene. El valor de la base va entre ellos, para
# que la red de referencia esté siempre en pantalla (spec §2).

_VALORES = {
    config.MODULO_CELDA: (
        Valor("rnn",  "RNN simple", config.PALETA_CELDA[0], modelos.TIPO_RNN),
        Valor("gru",  "GRU",        config.PALETA_CELDA[1], modelos.TIPO_GRU),
        Valor("lstm", "LSTM",       config.PALETA_CELDA[2], modelos.TIPO_LSTM),
    ),
}

# Cuál de los valores de cada módulo es el de la base, por su posición en la
# tabla. En Celda es la RNN simple, que es la base entera (spec §3.1).
_VARIANTE_BASE = {
    config.MODULO_CELDA: 0,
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

    Qué se copia de la base, en el módulo Celda. El valor es el tipo de celda,
    así que lo que cambia es la capa recurrente y lo que no cambia es la capa de
    salida —y la incrustación, en el texto—: esas se cargan de la base (D88).
    Con el valor de la base, la red entera se carga de la base, así que es la
    base bit a bit."""
    valor = valores(modulo)[variante]
    torch.manual_seed(semilla)
    red = modelos.construir(problema, valor.tipo, tamanio_vocabulario)
    if valor.tipo == modelos.TIPO_RNN:
        red.load_state_dict(pesos_base)
        return red
    _cargar_lo_que_no_cambia(red, pesos_base)
    return red


def _cargar_lo_que_no_cambia(red: modelos.RedRecurrente,
                             pesos_base: dict) -> None:
    """Carga en la red los pesos de la base que su valor no toca: la capa de
    salida y, cuando existe, la incrustación.

    Los nombres se filtran por el prefijo del submódulo, que es como
    `state_dict` los escribe: `salida.weight`, `incrustacion.weight`. La capa
    recurrente no se toca, porque es lo que el tipo de celda cambia y sus pesos
    ni siquiera tienen la misma forma en las tres celdas."""
    prefijos = ["salida."]
    if red.incrustacion is not None:
        prefijos.append("incrustacion.")
    recortado = {nombre: tensor for nombre, tensor in pesos_base.items()
                 if any(nombre.startswith(p) for p in prefijos)}
    faltan = [nombre for nombre in red.state_dict()
              if any(nombre.startswith(p) for p in prefijos)
              and nombre not in recortado]
    if faltan:
        raise RuntimeError(
            f"la base no trae los pesos que esta red debe copiar de ella: "
            f"faltan {faltan}")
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
