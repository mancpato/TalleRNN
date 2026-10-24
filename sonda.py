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
donde la pérdida llegó (spec §6.1). La sonda llama a la misma capa T veces con
secuencias de longitud uno, pasándole el estado del paso anterior, y así cada
estado intermedio es un tensor propio del grafo al que se le puede pedir su
gradiente.

De dónde sale la pérdida, y por qué siempre del último paso. La capa de salida
se aplica al estado del último paso y la pérdida se calcula ahí. En la suma, los
paréntesis y las manchas eso es la pérdida del entrenamiento. En el texto no: el
entrenamiento usa la pérdida en todos los pasos, y la sonda se queda solo con la
del último carácter, para que el mapa sea comparable con el de los otros tres
problemas (spec §5.4). La pantalla lo dice junto al mapa.

Un detalle que decide si la sonda mide algo o no: la capa de salida se aplica al
estado del último paso y no a la salida que devuelve la capa. Con una sola capa
recurrente los dos tienen el mismo valor, pero son tensores distintos del grafo,
y si la pérdida se calculara desde la salida, el gradiente respecto al estado
del último paso saldría cero. Las diferencias finitas del arnés lo detectan.

Sin optimizador y sin tocar la red que entrena: la sonda recibe una red
reconstruida a partir de una copia de los pesos, corre en el hilo visual y no da
ningún paso de optimización (D19).
"""

from dataclasses import dataclass

import torch
from torch import nn

import config
import modelos


def lote_de_sonda(d, problema: str, n: int = 64) -> tuple:
    """Las primeras `n` muestras del conjunto de prueba del problema.

    El lote es fijo y el mismo en todas las épocas y en todas las redes: si
    cambiara, la fila del mapa de una época no sería comparable con la de la
    anterior y el apagado hacia los primeros pasos quedaría mezclado con el
    ruido de haber cambiado de muestras. Son 64 porque con una sola muestra la
    norma es demasiado ruidosa (D14)."""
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
        # Solo el último carácter de la ventana (spec §5.4).
        return nn.functional.cross_entropy(prediccion, objetivo[:, -1],
                                           reduction="none")
    raise ValueError(f"problema desconocido: {problema!r}")


@dataclass
class Recorrido:
    """Lo que queda de recorrer la secuencia paso a paso. Cada lista tiene un
    tensor por paso, de la forma (muestras, unidades).

    `celda` queda vacía en todo lo que no es una LSTM —la GRU incluida, que no
    tiene celda—, y `compuerta_salida` guarda o_t, que es lo que hace falta para rehacer h_t a partir de un c_t
    cambiado: el arnés lo necesita para que sus diferencias finitas midan la
    derivada total y no la parcial."""
    oculto:           list
    celda:            list
    compuerta_salida: list
    prediccion:       torch.Tensor


def paso_lstm(capa: nn.LSTM, x_t: torch.Tensor, h_previo: torch.Tensor,
              c_previo: torch.Tensor) -> tuple:
    """Un paso de la LSTM escrito con las cuatro compuertas a la vista, usando
    los pesos de la capa de PyTorch, no una copia.

    Por qué no se usa la capa aquí, cuando el resto de la sonda sí la usa.
    `nn.LSTM` devuelve h_t y c_t como dos salidas de la misma operación, no una
    derivada de la otra, así que el gradiente respecto al c_t que devuelve omite
    el camino que va de c_t a h_t dentro del mismo paso. En el último paso ese
    camino es el único que hay, y por eso la versión anterior daba cero. Lo que
    el mapa de la celda debe mostrar es la derivada total,

        dc_t = dh_t · o_t · (1 - tanh(c_t)^2) + dc_{t+1} · f_{t+1}

    y para que la autodiferenciación la calcule sola hace falta que h_t se
    construya a partir de c_t en el grafo. Escribir el paso es la forma de
    conseguirlo; que calcula lo mismo que la capa lo comprueba el arnés.

    El orden de las cuatro compuertas en los pesos de PyTorch es entrada,
    olvido, candidato y salida."""
    unidades = capa.hidden_size
    puertas = (x_t @ capa.weight_ih_l0.T + capa.bias_ih_l0
               + h_previo @ capa.weight_hh_l0.T + capa.bias_hh_l0)
    entrada = torch.sigmoid(puertas[:, :unidades])
    olvido = torch.sigmoid(puertas[:, unidades:2 * unidades])
    candidato = torch.tanh(puertas[:, 2 * unidades:3 * unidades])
    salida = torch.sigmoid(puertas[:, 3 * unidades:])

    celda = olvido * c_previo + entrada * candidato
    oculto = salida * torch.tanh(celda)
    return oculto, celda, salida


def recorrer(red: modelos.RedRecurrente, entrada: torch.Tensor) -> Recorrido:
    """Recorre la secuencia un paso a la vez. Cada estado es el tensor que entró
    al paso siguiente, así que el gradiente que se le pida es el que llega desde
    todos los pasos posteriores, no solo el directo (spec §6).

    La RNN simple y la GRU van por la capa de PyTorch, llamada con
    secuencias de longitud uno. La LSTM va por `paso_lstm`, por lo que explica
    esa función: lo que obliga a escribir el paso es la celda, y la GRU no
    tiene, así que el estado que la capa devuelve es el único y la
    autodiferenciación ya da su derivada total."""
    x = red.entrada_recurrente(entrada)
    pasos = x.shape[1]
    if pasos < 1:
        raise ValueError("la secuencia no tiene ningún paso")

    ocultos, celdas, compuertas = [], [], []
    if red.tipo == modelos.TIPO_LSTM:
        muestras = x.shape[0]
        forma = (muestras, red.unidades)
        h = torch.zeros(forma, dtype=x.dtype, device=x.device)
        c = torch.zeros(forma, dtype=x.dtype, device=x.device)
        for t in range(pasos):
            h, c, o = paso_lstm(red.recurrente, x[:, t, :], h, c)
            ocultos.append(h)
            celdas.append(c)
            compuertas.append(o)
    else:
        # La capa devuelve el estado como (capas, muestras, unidades) y aquí se
        # guarda sin esa primera dimensión, para que todos los estados del
        # recorrido tengan la misma forma. El que se guarda es el que se le pasa
        # al paso siguiente: si se guardara una vista aparte, esa vista no
        # estaría en el camino de la pérdida y su gradiente no existiría.
        h = None
        for t in range(pasos):
            previo = None if h is None else h.unsqueeze(0)
            _, estado = red.paso(x[:, t:t + 1, :], previo)
            h = estado[0]
            ocultos.append(h)
    return Recorrido(ocultos, celdas, compuertas, red.salida(ocultos[-1]))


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
    recorrido = recorrer(red, entrada)
    perdida = perdida_por_muestra(problema, recorrido.prediccion, objetivo).sum()

    # Todos los estados están en el camino de la pérdida, la celda del último
    # paso incluida: h_t se construye a partir de c_t, así que el gradiente que
    # sale de aquí es la derivada total.
    crudos = torch.autograd.grad(perdida, recorrido.oculto + recorrido.celda)
    corte = len(recorrido.oculto)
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
    por muestra, promediada sobre las muestras.

    La medida va en doble precisión y el tensor de g_t que sale de aquí también,
    aunque el gradiente siga en la precisión sencilla en que la red lo calcula.
    No es escrupulosidad: la norma eleva al cuadrado cada componente, y en
    precisión sencilla el cuadrado de una componente menor que 2^-75 —unos
    2.6e-23— se redondea a cero, así que un vector entero de componentes de ese
    orden da una suma de cuadrados que vale cero y una norma que vale cero con
    un gradiente que no es cero.

    Está medido en la suma con T=100, semilla 42 y los pesos de la época cero:
    los pasos 1 a 6 de la RNN simple daban cero teniendo componentes de 1e-24 a
    2e-23 en las 64 muestras, y antes de llegar al cero la norma ya se
    equivocaba —un 91 % en el paso 7, un 4.3 % en el 10 y un 1.4 % en el 11—.
    En doble precisión no hay margen de error que importe: el cuadrado de la
    componente más pequeña que la precisión sencilla representa, 2^-149, sigue
    siendo un número con holgura.

    Lo que esto compra es que g_t valga cero exactamente cuando los vectores
    gradiente de todas las muestras son cero en todas sus componentes, que es
    lo que el color del cero exacto del mapa dice que marca (D79)."""
    # Cada gradiente es (muestras, unidades): la norma va por muestra y luego
    # se promedia.
    return torch.tensor([float(g.double().norm(dim=1).mean()) for g in crudos],
                        dtype=torch.float64)


def reconstruir(problema: str, tipo: str, copia: dict,
                tamanio_vocabulario: int = 0, unidades: int = None,
                activacion: str = modelos.ACTIVACION_TANH
                ) -> modelos.RedRecurrente:
    """Arma una red del problema y le carga una copia de los pesos.

    Es lo que el hilo visual hace en cada época: recibe la copia que el hilo de
    entrenamiento mandó y reconstruye cada red con ella, sin tocar las que
    siguen entrenando.

    `tipo`, `unidades` y `activacion` son la red que esos pesos esperan, y tienen
    que llegar desde fuera: la copia es un diccionario de tensores y no dice de
    qué red salió. Sin `unidades` y sin `activacion` se arma la red de la base,
    que es lo que llevan todas menos las de los módulos Unidades y Activación
    (spec §4.2, §4.4).

    Un tipo o un número de unidades que no cuadren con la copia los caza
    `load_state_dict`, y la sonda de esa red queda sin calcular con el motivo
    escrito, que es lo que hoy pasa con la RNN de dos capas. Una activación que
    no cuadre NO los caza: la ReLU y la tangente hiperbólica llevan exactamente
    los mismos pesos, así que la red se rehace sin una queja y la sonda sale
    limpia midiendo otra red. Por eso la activación viaja con la copia en lugar
    de darse por supuesta.

    La red queda en modo de entrenamiento y no de evaluación, aunque la sonda no
    entrene. No es un descuido: en la GPU, cuDNN se niega a retropropagar una
    capa recurrente que está en modo de evaluación —"cudnn RNN backward can only
    be called in training mode"— y la sonda necesita precisamente eso. En estas
    redes los dos modos calculan lo mismo, porque no llevan normalización por
    lotes ni apagado de unidades, así que el modo no cambia ningún número."""
    red = modelos.construir(problema, tipo, tamanio_vocabulario, unidades,
                            activacion)
    # La red se mueve adonde esté la copia: `load_state_dict` copia los valores
    # pero conserva el dispositivo del destino, así que una red en la CPU con
    # pesos venidos de la GPU fallaría al ejecutarse.
    primer_tensor = next(iter(copia.values()))
    red = red.to(primer_tensor.device)
    red.load_state_dict(copia)
    red.train()
    return red


def sondear_enjambre(enj, indice_copia: int = -1) -> list:
    """La sonda de todas las redes de un enjambre, sobre el lote de sonda del
    problema y con la copia de pesos que se le pida; por defecto la última.

    Devuelve una lista con un diccionario por red, en el orden del enjambre, o
    `None` en el hueco de una red que no tiene esa copia porque divergió
    antes."""
    entrada, objetivo = lote_de_sonda(enj.datos_problema, enj.problema)
    vocabulario = (len(enj.datos_problema.vocabulario)
                   if enj.problema == "texto" else 0)
    resultado = []
    for estado in enj.redes:
        if not estado.copias or abs(indice_copia) > len(estado.copias):
            resultado.append(None)
            continue
        red = reconstruir(enj.problema, estado.red.tipo,
                          estado.copias[indice_copia], vocabulario,
                          estado.red.unidades, estado.red.activacion)
        resultado.append(calcular(red, entrada, objetivo, enj.problema))
    return resultado
