"""
memoria.py — TalleRNN
La matriz de memoria: para una muestra, cuánto depende el estado de cada paso de
lo que entró en cada paso anterior.

    M[t, s] = || d estado_t / d entrada_s ||_F ,   s <= t

La derivada de un estado —un vector con tantas componentes como unidades— respecto
a la entrada de un paso —un vector con tantos canales como el problema— es una
matriz jacobiana, y la norma que se toma es la de Frobenius: la raíz de la suma
de los cuadrados de todas sus entradas. Para s > t la entrada todavía no había
ocurrido y la derivada es cero por construcción, no por medición; el dibujo lo
deja vacío.

Qué la distingue de la sonda. La sonda (`sonda.py`) mide el gradiente de la
pérdida respecto al estado de cada paso: una fila de T valores que dice hasta
dónde llega la señal de error hacia atrás. La matriz de memoria no usa la pérdida
ni el objetivo: mide cuánta información de cada entrada sigue presente en cada
estado, hacia adelante. Tiene la forma de una matriz de atención, y es el puente
hacia esa parte del taller. La especificación no la tiene; entra por D25.

Por qué separa dos cosas que la curva de pérdida no separa. Una red puede fallar
porque olvida lo que vio hace muchos pasos, y puede fallar porque no aprendió qué
guardar. En la matriz son dos dibujos distintos: el olvido por distancia es una
banda que se apaga al alejarse de la diagonal, y no saber qué guardar es un
dibujo sin columnas, donde ningún paso de entrada destaca sobre los demás.

Este módulo no entrena, no dibuja y no conoce la interfaz. El arnés de medición
`experimentos/memoria.py`, que es donde todo esto se verificó contra diferencias
finitas, importa de aquí para que haya una sola definición.
"""

import torch

import config
import modelos
import sonda


def matriz_de_memoria(estados_de_la_secuencia, entrada: torch.Tensor,
                      componentes: int, canales=None) -> torch.Tensor:
    """La matriz de memoria de una muestra, de la forma (T, T) y en la CPU.

    `estados_de_la_secuencia` recibe un lote de secuencias ya en el espacio que
    ve la capa recurrente, de la forma (muestras, T, dimensión), y devuelve la
    lista de los T estados, cada uno (muestras, componentes). `entrada` es la
    secuencia de una sola muestra, (T, dimensión). `componentes` es el número de
    componentes del estado, y es lo único que esta función necesita saber de la
    red.

    `canales` dice qué componentes de la entrada entran en la norma, y por
    omisión son todas: la matriz del vector completo. Restringirlas cambia la
    pregunta que se le hace a la red. En la suma, con el vector completo la
    pregunta es cuánto depende el estado de todo lo que pasó en el paso s, y ahí
    entra la marca: el estado es sensible a ella en cualquier paso, porque una
    marca en un paso no marcado sumaría su número. Con el canal del número solo,
    la pregunta es cuánto depende el estado del número que hubo en s, que es lo
    que la red tiene que recordar de los pasos marcados y olvidar de los demás.

    La muestra se repite `componentes` veces en el lote y al elemento k se le
    pide el gradiente de la componente k del estado: por eso basta una llamada a
    `autograd.grad` por paso t para tener la jacobiana completa de ese paso. El
    gradiente se pide respecto a la secuencia entera, así que en una llamada
    vienen las T columnas; las de s > t salen cero, que es lo que valen."""
    if entrada.dim() != 2:
        raise ValueError(f"la entrada es la de una muestra, (T, dimensión); "
                         f"llegó {tuple(entrada.shape)}")
    if componentes < 1:
        raise ValueError(f"el estado necesita al menos una componente; se pidió "
                         f"{componentes}")

    pasos, dimension = entrada.shape
    elegidos = (list(range(dimension)) if canales is None
                else sorted({int(c) for c in canales}))
    if not elegidos or elegidos[0] < 0 or elegidos[-1] >= dimension:
        raise ValueError(f"los canales {canales} no caben en una entrada de "
                         f"dimensión {dimension}")

    x = entrada.unsqueeze(0).repeat(componentes, 1, 1).requires_grad_(True)
    estados = estados_de_la_secuencia(x)
    if len(estados) != pasos:
        raise ValueError(f"la función devolvió {len(estados)} estados para una "
                         f"secuencia de {pasos} pasos")

    # El elemento k del lote lleva el cotangente e_k, así que su gradiente es el
    # renglón k de la jacobiana.
    cotangente = torch.eye(componentes, dtype=x.dtype, device=x.device)
    matriz = torch.zeros(pasos, pasos, dtype=torch.float64)
    for t, estado in enumerate(estados):
        gradiente, = torch.autograd.grad(estado, x, grad_outputs=cotangente,
                                         retain_graph=True)
        # gradiente es (componentes, T, dimensión): la norma de Frobenius de la
        # jacobiana del paso t respecto al paso s suma sobre las componentes del
        # estado y sobre los canales elegidos de la entrada.
        matriz[t] = (gradiente[:, :, elegidos].double()
                     .pow(2).sum(dim=(0, 2)).sqrt().cpu())
    return matriz


def estados_de(red: modelos.RedRecurrente, cual: str):
    """Arma la función que `matriz_de_memoria` necesita: de la secuencia ya
    incrustada a la lista de estados por paso.

    `cual` es "h" para el estado oculto y "c" para la celda de la LSTM. La RNN
    simple y la IRNN van por la capa de PyTorch llamada con secuencias de
    longitud uno, y la LSTM por `sonda.paso_lstm`, que escribe el paso con las
    cuatro compuertas a la vista y entrega los dos estados del mismo recorrido
    (D16). Aquí la derivada es respecto a la entrada y no respecto a un estado
    intermedio, así que no hay la ambigüedad que obligó a escribir ese paso;
    se reutiliza porque ya está verificado contra la capa."""
    if cual not in ("h", "c"):
        raise ValueError(f"estado desconocido: {cual!r}; son 'h' o 'c'")
    if cual == "c" and red.tipo != modelos.TIPO_LSTM:
        raise ValueError(f"solo la LSTM tiene celda; esta red es {red.tipo!r}")

    def recorrido(x: torch.Tensor) -> list:
        pasos = x.shape[1]
        if red.tipo == modelos.TIPO_LSTM:
            forma = (x.shape[0], red.unidades)
            h = torch.zeros(forma, dtype=x.dtype, device=x.device)
            c = torch.zeros(forma, dtype=x.dtype, device=x.device)
            ocultos, celdas = [], []
            for t in range(pasos):
                h, c, _ = sonda.paso_lstm(red.recurrente, x[:, t, :], h, c)
                ocultos.append(h)
                celdas.append(c)
            return celdas if cual == "c" else ocultos
        h = None
        ocultos = []
        for t in range(pasos):
            previo = None if h is None else h.unsqueeze(0)
            _, estado = red.paso(x[:, t:t + 1, :], previo)
            h = estado[0]
            ocultos.append(h)
        return ocultos

    return recorrido


def estados_de_una_red(red: modelos.RedRecurrente) -> tuple:
    """Los estados que una red ofrece: ("h",) o ("h", "c") en la LSTM."""
    return ("h", "c") if red.tipo == modelos.TIPO_LSTM else ("h",)


def marcas_de(entrada: torch.Tensor) -> list:
    """Las posiciones marcadas de una muestra de la suma: los pasos donde el
    canal de la marca vale uno (spec §4.1)."""
    return [int(i) for i in torch.nonzero(entrada[:, 1] > 0.5).flatten()]


def canales_del_problema(problema: str):
    """Qué componentes de la entrada entran en la norma, por problema.

    En la suma, solo el canal del número. Con el vector completo entra también
    la marca, y la red es sensible a ella en cualquier paso —una marca en un paso
    no marcado sumaría su número—, lo que tapa la selección que se busca: medido
    en §2.6, el cociente local de una columna marcada contra sus vecinas va de
    9.5 a 17.7 con el vector completo y de 35 a 81 con el número solo (D27).

    `None` quiere decir todas, que es lo que vale para un problema de un solo
    canal."""
    if problema == "suma":
        return (config.CANAL_NUMERO_SUMA,)
    return None
