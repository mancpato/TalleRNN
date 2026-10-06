"""
sonda.py — TalleRNN
El dato del mapa de calor central: para cada paso t de la secuencia, la norma
del gradiente de la pérdida respecto al estado oculto h_t, y en la LSTM también
respecto a la celda c_t, promediada sobre las muestras del lote de sonda.

Por qué no basta con un gancho sobre la capa. Para la autodiferenciación, la
capa recurrente de PyTorch completa es una sola operación: recibe la secuencia y
devuelve todas las salidas, y la recurrencia ocurre dentro. Si la pérdida
depende solo de la última salida, el gradiente respecto a las salidas
intermedias es exactamente cero, porque esas salidas no están en el camino por
donde la pérdida llegó (spec §5.1). La sonda llama a la misma capa T veces con
secuencias de longitud uno, pasándole el estado del paso anterior, y así cada
estado intermedio es un tensor propio del grafo al que se le puede pedir su
gradiente.

De dónde sale la pérdida, y por qué siempre del último paso. La capa de salida
se aplica al estado del último paso y la pérdida se calcula ahí. En la suma, los
paréntesis y las manchas eso es la pérdida del entrenamiento. En el texto no: el
entrenamiento usa la pérdida en todos los pasos, y la sonda se queda solo con la
del último carácter, para que el mapa sea comparable con el de los otros tres
problemas (spec §4.4). La pantalla lo dice junto al mapa.

Un detalle que decide si la sonda mide algo o no: la capa de salida se aplica al
estado del último paso y no a la salida que devuelve la capa. Con una sola capa
recurrente los dos tienen el mismo valor, pero son tensores distintos del grafo,
y si la pérdida se calculara desde la salida, el gradiente respecto al estado
del último paso saldría cero. Las diferencias finitas del arnés lo detectan.

Sin optimizador y sin tocar la red que entrena: la sonda recibe una red
reconstruida a partir de una copia de los pesos, corre en el hilo visual y no da
ningún paso de optimización (D1 del proyecto).
"""

import torch
from torch import nn

import config
import modelos


def lote_de_sonda(d, problema: str, n: int = 64) -> tuple:
    """Las primeras `n` muestras del conjunto de prueba del problema.

    El lote es fijo y el mismo en todas las épocas y en las dos redes: si
    cambiara, la fila del mapa de una época no sería comparable con la de la
    anterior y el apagado hacia los primeros pasos quedaría mezclado con el
    ruido de haber cambiado de muestras. Son 64 porque con una sola muestra la
    norma es demasiado ruidosa (spec §5.1)."""
    if n < 1:
        raise ValueError(f"el lote de sonda necesita al menos una muestra; se "
                         f"pidió {n}")
    disponibles = d.entrada_prueba.shape[0]
    if disponibles < n:
        raise ValueError(
            f"el conjunto de prueba de {problema!r} tiene {disponibles} muestras "
            f"y el lote de sonda pide {n}")
    return d.entrada_prueba[:n], d.objetivo_prueba[:n]


def perdida_por_muestra(problema: str, prediccion: torch.Tensor,
                        objetivo: torch.Tensor) -> torch.Tensor:
    """La pérdida de la sonda, una por muestra y sin reducir.

    Sin reducir porque el arnés la necesita así: perturbando una componente del
    estado en todas las muestras a la vez y mirando cómo cambia la pérdida de
    cada una, saca de una sola pasada la derivada de esa componente para las 64
    muestras, porque las muestras no interactúan entre sí."""
    if problema in ("suma", "manchas"):
        return (prediccion.squeeze(-1) - objetivo) ** 2
    if problema == "parentesis":
        return nn.functional.binary_cross_entropy_with_logits(
            prediccion.squeeze(-1), objetivo.to(prediccion.dtype),
            reduction="none")
    if problema == "texto":
        # Solo el último carácter de la ventana (spec §4.4).
        return nn.functional.cross_entropy(prediccion, objetivo[:, -1],
                                           reduction="none")
    raise ValueError(f"problema desconocido: {problema!r}")


def recorrer(red: modelos.RedRecurrente, entrada: torch.Tensor) -> tuple:
    """Recorre la secuencia paso a paso y devuelve (estados h, estados c, salida
    de la capa de salida en el último paso).

    `estados c` queda vacío si la celda no tiene celda, es decir en todo lo que
    no es una LSTM. Cada estado es el tensor que la capa devolvió y que entró al
    paso siguiente, así que el gradiente que se le pida es el que llega desde
    todos los pasos posteriores, no solo el directo (spec §5)."""
    x = red.entrada_recurrente(entrada)
    pasos = x.shape[1]
    if pasos < 1:
        raise ValueError("la secuencia no tiene ningún paso")

    estado = None
    estados_h, estados_c = [], []
    for t in range(pasos):
        _, estado = red.paso(x[:, t:t + 1, :], estado)
        if isinstance(estado, tuple):
            estados_h.append(estado[0])
            estados_c.append(estado[1])
        else:
            estados_h.append(estado)
    # El estado viene como (capas, muestras, unidades) y la capa de salida
    # espera (muestras, unidades).
    return estados_h, estados_c, red.salida(estados_h[-1][0])


def gradientes(red: modelos.RedRecurrente, entrada: torch.Tensor,
               objetivo: torch.Tensor, problema: str) -> tuple:
    """Los gradientes de la pérdida respecto a cada estado, sin reducir a
    normas: devuelve (lista por paso para h, lista por paso para c), cada
    elemento de la forma del estado o `None`.

    Es la ruta que `calcular` usa; está separada para que el arnés pueda
    comparar los vectores completos contra diferencias finitas, y no solo las
    normas que ya salieron de aquí.

    La pérdida se suma sobre las muestras en lugar de promediarse, para que el
    valor de g_t no dependa del tamaño del lote de sonda: con la media, cada
    muestra aportaría su gradiente dividido entre 64 y el mapa entero se
    desplazaría al cambiar el tamaño del lote.

    Se usa `torch.autograd.grad` y no `backward`, así que los gradientes de los
    parámetros no se acumulan: la red de la sonda es una copia y no debe
    arrastrar nada que parezca un paso de entrenamiento."""
    estados_h, estados_c, prediccion = recorrer(red, entrada)
    perdida = perdida_por_muestra(problema, prediccion, objetivo).sum()

    # `allow_unused` por la celda del último paso, y solo por ella. g_t es el
    # gradiente que llega a un estado desde los pasos posteriores (spec §5), y a
    # c_T no llega ninguno: la secuencia termina ahí y la pérdida se calcula
    # desde h_T, que la operación fusionada de la LSTM produce como hermano de
    # c_T y no como su descendiente. Así que ∂L/∂c_T es cero, y es el valor
    # correcto, no un hueco que haya que rellenar con otra cosa. Las diferencias
    # finitas del arnés dan cero ahí también, por la misma razón: perturbar c_T
    # no cambia un h_T que ya está calculado.
    crudos = torch.autograd.grad(perdida, estados_h + estados_c,
                                 allow_unused=True)
    corte = len(estados_h)
    return list(crudos[:corte]), list(crudos[corte:])


def calcular(red: modelos.RedRecurrente, entrada: torch.Tensor,
             objetivo: torch.Tensor, problema: str) -> dict:
    """La sonda: devuelve {"h": tensor de T valores, "c": tensor de T valores o
    None}, donde cada valor es la media sobre las muestras de la norma del
    gradiente de la pérdida respecto a ese estado en ese paso."""
    grad_h, grad_c = gradientes(red, entrada, objetivo, problema)
    return {"h": _normas(grad_h), "c": _normas(grad_c) if grad_c else None}


def _normas(crudos) -> torch.Tensor:
    """Pasa de los gradientes por paso a un valor por paso: la norma euclídea
    por muestra, promediada sobre las muestras. Un gradiente ausente cuenta como
    cero, que es lo que significa."""
    valores = []
    for g in crudos:
        if g is None:
            valores.append(0.0)
            continue
        # g es (capas, muestras, unidades); la norma es por muestra.
        valores.append(float(g[0].norm(dim=1).mean()))
    return torch.tensor(valores)


def reconstruir(problema: str, tipo: str, copia: dict,
                tamanio_vocabulario: int = 0) -> modelos.RedRecurrente:
    """Arma una red del problema y le carga una copia de los pesos.

    Es lo que hará el hilo visual en cada época: recibe la copia que el hilo de
    entrenamiento mandó y reconstruye las dos redes con ella, sin tocar las que
    siguen entrenando. La red queda en modo de evaluación, porque la sonda no
    entrena; da igual en estas redes, que no llevan normalización ni apagado de
    unidades, pero deja dicho para qué es."""
    red = modelos.construir(problema, tipo, tamanio_vocabulario)
    red.load_state_dict(copia)
    red.eval()
    return red


def sondear_par(par, indice_copia: int = -1) -> list:
    """La sonda de las dos redes de un par, sobre el lote de sonda del problema
    y con la copia de pesos que se le pida; por defecto la última.

    Devuelve una lista con un diccionario por red, en el orden del par, o `None`
    en el hueco de una red que no tiene esa copia porque divergió antes."""
    entrada, objetivo = lote_de_sonda(par.datos_problema, par.problema)
    vocabulario = (len(par.datos_problema.vocabulario)
                   if par.problema == "texto" else 0)
    resultado = []
    for estado in par.redes:
        if not estado.copias or abs(indice_copia) > len(estado.copias):
            resultado.append(None)
            continue
        red = reconstruir(par.problema, estado.red.tipo,
                          estado.copias[indice_copia], vocabulario)
        resultado.append(calcular(red, entrada, objetivo, par.problema))
    return resultado
