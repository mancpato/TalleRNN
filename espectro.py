"""
espectro.py — TalleRNN
El espectro de la matriz recurrente de una red: sus eigenvalores en el plano
complejo y su mayor valor singular.

Qué dice cada cosa, que es la lección que la vista de la red seleccionada
lleva.
La matriz recurrente W multiplica el estado en cada paso, así que al retroceder
T pasos la señal de error pasa T veces por su transpuesta. Los eigenvalores
dicen qué le pasa a esa señal a la larga: el mayor módulo es la tasa de
crecimiento asintótica de las potencias de W, y con todos dentro del círculo
unitario las potencias tienden a cero —la señal se apaga— mientras que con uno
fuera crecen sin límite. El mayor valor singular dice qué le pasa en UN paso:
es por cuánto puede W estirar el vector más favorable, así que acota el
crecimiento de un paso suelto. Los dos números no coinciden y la distancia
entre ellos es lo que explica la página de BasicRNA: una matriz puede estirar
en un paso (valor singular mayor que uno) y apagarse a la larga (todos los
eigenvalores dentro del círculo), que es justo el caso de la inicialización por
omisión de PyTorch.

Qué redes tienen espectro. La RNN simple, que tiene una sola matriz recurrente
de unidades por unidades, con cualquier activación, número de unidades o
inicialización. La LSTM y la GRU no: sus pesos recurrentes son varias matrices
apiladas —cuatro compuertas y tres—, y ninguna de ellas gobierna por sí sola lo
que la red conserva; en la LSTM eso lo hace la compuerta de olvido,
multiplicando elemento a elemento y no por una matriz. De ahí que con una de las
dos seleccionada la vista no exista (D65).

Este módulo no entrena, no dibuja y no conoce la interfaz. Devuelve números
corrientes y no tensores, como `sonda.py` y `memoria.py`, para que el paquete
que cruza del hilo visual al principal no arrastre PyTorch detrás.

El cálculo va en doble precisión aunque los pesos sean de precisión simple. Los
pesos se convierten antes de descomponer: la descomposición no gana exactitud
que los datos no tengan, pero sí deja de perderla por el camino, y así la cifra
que la pantalla escribe con tres decimales es la misma que sale al recalcularla
aparte (lo comprueba `experimentos/verificar_espectro.py`).
"""

import torch

import modelos


def tiene_espectro(tipo: str) -> bool:
    """¿Las redes de este tipo de celda tienen una sola matriz recurrente?

    Es lo que decide si la vista de los eigenvalores existe para la red
    seleccionada: la RNN simple la tiene y la GRU y la LSTM no.

    Se pregunta por los tipos que la tienen y no por los que no. En la GRU,
    igual que en la LSTM, `weight_hh_l0` guarda varias matrices apiladas —tres,
    una por compuerta—, y pedirle los eigenvalores a ese bloque de 3·unidades
    por unidades no es siquiera una matriz cuadrada."""
    if tipo not in modelos.TIPOS:
        raise ValueError(f"tipo de celda desconocido: {tipo!r}; los que hay "
                         f"son {modelos.TIPOS}")
    return tipo == modelos.TIPO_RNN


def matriz_recurrente(red: modelos.RedRecurrente) -> torch.Tensor:
    """La matriz que multiplica el estado en cada paso, de la forma (unidades,
    unidades) y en doble precisión.

    Es `weight_hh_l0` de la capa. La guarda no es decorativa: en la LSTM ese
    mismo nombre guarda una matriz de 4·unidades por unidades y en la GRU de
    3·unidades por unidades, y pedirle los eigenvalores a una matriz que no es
    cuadrada falla con un mensaje de álgebra lineal que no explica nada de lo
    que pasó aquí."""
    if not tiene_espectro(red.tipo):
        raise ValueError(
            f"la red de tipo {red.tipo!r} no tiene una sola matriz recurrente: "
            f"sus pesos recurrentes son sus compuertas apiladas, y ninguna de "
            f"ellas gobierna sola lo que la red conserva")
    matriz = red.recurrente.weight_hh_l0.detach().double()
    filas, columnas = matriz.shape
    if filas != columnas:
        raise RuntimeError(
            f"la matriz recurrente de una red de tipo {red.tipo!r} tendría que "
            f"ser cuadrada; llegó de {filas}×{columnas}")
    return matriz


def espectro_de_la_matriz(matriz: torch.Tensor) -> dict:
    """Los eigenvalores de una matriz cuadrada y su mayor valor singular.

    Devuelve {"eigenvalores": tupla de pares (real, imaginario),
    "mayor_modulo": float, "mayor_singular": float}, todo en números corrientes.

    Los eigenvalores vienen sin ordenar de la descomposición y se devuelven
    ordenados por módulo decreciente, para que el dibujo no dependa del orden en
    que la biblioteca los entregue y para que el primero sea el que manda."""
    if matriz.dim() != 2 or matriz.shape[0] != matriz.shape[1]:
        raise ValueError(f"el espectro es de una matriz cuadrada; llegó "
                         f"{tuple(matriz.shape)}")
    doble = matriz.detach().double()
    valores = torch.linalg.eigvals(doble)
    modulos = valores.abs()
    orden = torch.argsort(modulos, descending=True)
    valores = valores[orden]
    singulares = torch.linalg.svdvals(doble)
    return {
        "eigenvalores": tuple((float(v.real), float(v.imag))
                              for v in valores),
        "mayor_modulo": float(modulos.max()),
        "mayor_singular": float(singulares[0]),
    }


def espectro_de_la_red(red: modelos.RedRecurrente):
    """El espectro de la matriz recurrente de una red, o `None` si esa red no
    tiene una sola matriz recurrente.

    Devuelve `None` en lugar de lanzar porque quien llama es el hilo visual, que
    pide lo mismo de la red seleccionada sea cual sea su tipo: en el módulo
    Celda dos de las tres no tienen espectro y eso no es un error, es que la
    vista no existe para ellas."""
    if not tiene_espectro(red.tipo):
        return None
    return espectro_de_la_matriz(matriz_recurrente(red))
