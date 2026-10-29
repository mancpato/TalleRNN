"""
inspeccion.py — TalleRNN
Lo que se ve por dentro de una red al pasarle una muestra: el estado de cada
unidad en cada paso, en la LSTM las compuertas de entrada y de olvido, y en la
GRU las de reinicio y de actualización.

Para qué sirve cada cosa. El estado dice qué tiene la red en la cabeza en cada
paso: en la suma, lo que hay que buscar es si alguna unidad sostiene un valor
desde la primera marca hasta el final. Las compuertas dicen cómo lo hace: la de
entrada, cuánto de lo que acaba de llegar se escribe en la celda, y la de olvido,
qué fracción de la celda sobrevive de un paso al siguiente.

Por unidad y nunca promediado, y es una decisión medida (D59). En el arnés de
§2.6, la media de la compuerta de olvido de la LSTM entrenada fue 0.59, que
leído solo diría que la red olvida casi la mitad en cada paso, mientras la matriz
de memoria mostraba que casi no olvida. La media mezcla las unidades que guardan
con las que no, y las que guardan son unas pocas.

No deriva nada: aquí no hay gradientes. Eso lo hacen `sonda.py`, que mide hasta
dónde llega la señal de error hacia atrás, y `memoria.py`, que mide cuánta
información de cada entrada sigue presente en cada estado.

Este módulo no entrena, no dibuja y no conoce la interfaz. El arnés
`experimentos/memoria.py` importa de aquí las compuertas, que es donde se
escribieron, para que no haya dos copias de la misma fórmula.
"""

import torch

import modelos
import sonda


def estados_por_paso(red: modelos.RedRecurrente,
                     entrada: torch.Tensor) -> dict:
    """El estado de la red en cada paso de una muestra, por unidad.

    Devuelve {"h": tensor (T, unidades), "c": tensor o None}, en la CPU y sin
    gradientes. La celda solo existe en la LSTM.

    La LSTM va por el paso escrito con las compuertas a la vista
    (`sonda.paso_lstm`) y no por la capa de PyTorch llamada de una vez. No es por
    la razón que obligó a escribir ese paso —aquí no se deriva nada—, sino
    porque la capa completa devuelve la secuencia de estados ocultos pero no la
    de celdas, y la celda es la mitad de lo que hay que ver. Que el paso escrito
    calcula lo mismo que la capa lo comprueba el arnés de la sonda.

    La GRU va por la capa llamada de una vez, como la RNN simple y la IRNN: su
    único estado es el oculto, así que la secuencia que la capa devuelve es todo
    lo que hay que ver.

    `entrada` es la secuencia de una muestra, (T, canales), tal como la red la
    recibe, o (T,) de índices en el texto; la incrustación del texto se aplica
    aquí dentro, igual que en el entrenamiento."""
    esperadas = 1 if red.incrustacion is not None else 2
    if entrada.dim() != esperadas:
        raise ValueError(f"la entrada es la de una muestra, (T, canales), o "
                         f"(T,) de índices en el texto; llegó "
                         f"{tuple(entrada.shape)}")
    mapas = estados_del_lote(red, entrada.unsqueeze(0))
    return {clave: (valor[0] if valor is not None else None)
            for clave, valor in mapas.items()}


def estados_del_lote(red: modelos.RedRecurrente,
                     entrada: torch.Tensor) -> dict:
    """Lo mismo que `estados_por_paso` pero de un lote entero: {"h": tensor
    (muestras, T, unidades), "c": tensor o None}, en la CPU y sin gradientes.

    Existe porque la sonda lineal de la profundidad de los paréntesis
    (`profundidad.py`) ajusta una lectura con todos los pasos de decenas de
    cadenas juntas, y llamar al paso de la LSTM una vez por cadena multiplicaría
    por ese número las llamadas: la LSTM va paso a paso, y lo que domina en la
    CPU es lanzar cada operación y no calcularla. `estados_por_paso` es esta
    misma función con un lote de una muestra, para que la fórmula de la LSTM no
    esté escrita dos veces.

    `entrada` es (muestras, T, canales), tal como la red la recibe, o
    (muestras, T) de índices en el texto."""
    esperadas = 2 if red.incrustacion is not None else 3
    if entrada.dim() != esperadas:
        raise ValueError(f"la entrada es la de un lote, (muestras, T, "
                         f"canales), o (muestras, T) de índices en el texto; "
                         f"llegó {tuple(entrada.shape)}")
    with torch.no_grad():
        x = red.entrada_recurrente(entrada)
        muestras, pasos = x.shape[0], x.shape[1]
        if red.tipo == modelos.TIPO_LSTM:
            forma = (muestras, red.unidades)
            h = torch.zeros(forma, dtype=x.dtype, device=x.device)
            c = torch.zeros(forma, dtype=x.dtype, device=x.device)
            ocultos, celdas = [], []
            for paso in range(pasos):
                h, c, _ = sonda.paso_lstm(red.recurrente, x[:, paso, :], h, c)
                ocultos.append(h)
                celdas.append(c)
            return {"h": torch.stack(ocultos, dim=1).cpu(),
                    "c": torch.stack(celdas, dim=1).cpu()}
        secuencia, _ = red.recurrente(x)
        return {"h": secuencia.cpu(), "c": None}


def compuertas_lstm(red: modelos.RedRecurrente,
                    entrada: torch.Tensor) -> dict:
    """Las compuertas de entrada y de olvido de una LSTM en cada paso de una
    muestra, por unidad.

    Devuelve {"entrada": tensor (T, unidades), "olvido": tensor (T, unidades)},
    en la CPU, con valores entre cero y uno porque son sigmoides. No deriva nada.

    `sonda.paso_lstm` devuelve solo la compuerta de salida, que es la que hace
    falta para rehacer el estado oculto a partir de una celda cambiada; aquí
    hacen falta las otras dos. Se calculan con la misma fórmula y los mismos
    pesos de la capa, no con una copia. El orden de las cuatro compuertas en los
    pesos de PyTorch es entrada, olvido, candidato y salida."""
    if red.tipo != modelos.TIPO_LSTM:
        raise ValueError(f"solo la LSTM tiene compuertas; esta red es "
                         f"{red.tipo!r}")
    capa = red.recurrente
    unidades = capa.hidden_size
    with torch.no_grad():
        x = red.entrada_recurrente(entrada.unsqueeze(0))
        h = torch.zeros(1, unidades, dtype=x.dtype, device=x.device)
        c = torch.zeros(1, unidades, dtype=x.dtype, device=x.device)
        entradas, olvidos = [], []
        for paso in range(x.shape[1]):
            puertas = (x[:, paso, :] @ capa.weight_ih_l0.T + capa.bias_ih_l0
                       + h @ capa.weight_hh_l0.T + capa.bias_hh_l0)
            i = torch.sigmoid(puertas[:, :unidades])
            f = torch.sigmoid(puertas[:, unidades:2 * unidades])
            candidato = torch.tanh(puertas[:, 2 * unidades:3 * unidades])
            o = torch.sigmoid(puertas[:, 3 * unidades:])
            c = f * c + i * candidato
            h = o * torch.tanh(c)
            entradas.append(i[0])
            olvidos.append(f[0])
    return {"entrada": torch.stack(entradas).cpu(),
            "olvido": torch.stack(olvidos).cpu()}


def compuertas_gru(red: modelos.RedRecurrente,
                   entrada: torch.Tensor) -> dict:
    """Las compuertas de reinicio y de actualización de una GRU en cada paso de
    una muestra, por unidad.

    Devuelve {"reinicio": tensor (T, unidades), "actualizacion": tensor (T,
    unidades)}, en la CPU, con valores entre cero y uno porque son sigmoides. No
    deriva nada.

    Cuál de las dos conserva el estado, que es lo que hay que tener claro antes
    de leer el número. PyTorch escribe el paso así:

        r_t = σ(W_ir x_t + b_ir + W_hr h_{t-1} + b_hr)
        z_t = σ(W_iz x_t + b_iz + W_hz h_{t-1} + b_hz)
        n_t = tanh(W_in x_t + b_in + r_t · (W_hn h_{t-1} + b_hn))
        h_t = (1 - z_t) · n_t + z_t · h_{t-1}

    así que es z la que conserva: con z en uno el estado pasa intacto y lo nuevo
    no entra, como la compuerta de olvido de la LSTM abierta. El artículo que
    define la GRU la escribe al revés, con z pesando lo nuevo, y con esa
    convención un sesgo en uno significaría lo contrario; aquí vale la de
    PyTorch, que es la que la capa calcula. La de reinicio, r, decide cuánto del
    estado anterior entra en el candidato n.

    El reinicio multiplica la suma completa del estado, `b_hn` incluido, y no
    solo el producto por la matriz: así lo hace la capa, y escribirlo de la otra
    forma da otro número. El orden de las tres compuertas en los pesos de
    PyTorch es reinicio, actualización y candidato.

    Se calcula con la misma fórmula y los mismos pesos de la capa, no con una
    copia, por lo mismo que `compuertas_lstm`: la capa completa devuelve la
    secuencia de estados ocultos pero no las compuertas, y las compuertas son lo
    que se quiere ver."""
    if red.tipo != modelos.TIPO_GRU:
        raise ValueError(f"las compuertas de reinicio y actualización son de "
                         f"una GRU; esta red es {red.tipo!r}")
    capa = red.recurrente
    unidades = capa.hidden_size
    with torch.no_grad():
        x = red.entrada_recurrente(entrada.unsqueeze(0))
        h = torch.zeros(1, unidades, dtype=x.dtype, device=x.device)
        reinicios, actualizaciones = [], []
        for paso in range(x.shape[1]):
            desde_x = x[:, paso, :] @ capa.weight_ih_l0.T + capa.bias_ih_l0
            desde_h = h @ capa.weight_hh_l0.T + capa.bias_hh_l0
            r = torch.sigmoid(desde_x[:, :unidades] + desde_h[:, :unidades])
            z = torch.sigmoid(desde_x[:, unidades:2 * unidades]
                              + desde_h[:, unidades:2 * unidades])
            n = torch.tanh(desde_x[:, 2 * unidades:]
                           + r * desde_h[:, 2 * unidades:])
            h = (1.0 - z) * n + z * h
            reinicios.append(r[0])
            actualizaciones.append(z[0])
    return {"reinicio": torch.stack(reinicios).cpu(),
            "actualizacion": torch.stack(actualizaciones).cpu()}


def compuertas_de(red: modelos.RedRecurrente, entrada: torch.Tensor):
    """Las compuertas de la celda que sea, o `None` si esa celda no tiene.

    Existe para que el hilo visual no tenga que saber qué compuertas lleva cada
    celda: pide las de la red seleccionada y dibuja las que vengan, con el
    nombre que cada clave tiene en `config.ETIQUETAS_COMPUERTA`. La RNN simple
    no tiene ninguna, y entonces la vista de las compuertas no existe para
    ella, que no es un error."""
    if red.tipo == modelos.TIPO_LSTM:
        return compuertas_lstm(red, entrada)
    if red.tipo == modelos.TIPO_GRU:
        return compuertas_gru(red, entrada)
    return None


def prediccion(red: modelos.RedRecurrente, entrada: torch.Tensor) -> float:
    """Lo que la red predice para una muestra, como un solo número.

    Es para la línea que caracteriza la muestra en pantalla: junto al objetivo,
    dice de un vistazo cuánto se equivoca cada red en el caso que se está
    mirando, que es más concreto que la pérdida media de todo el conjunto.

    Vale para los problemas de una sola salida al final de la secuencia, que son
    la suma, los paréntesis y las manchas. En el texto la salida es un valor por
    símbolo del vocabulario y en cada paso, y lo que se dice allí es
    `mas_probable`."""
    with torch.no_grad():
        salida = red(entrada.unsqueeze(0))
    if salida.numel() != 1:
        raise ValueError(
            f"la predicción de una muestra es un número; la red devolvió "
            f"{salida.numel()} valores, así que este problema necesita otra "
            f"forma de decirlo")
    return float(salida.reshape(-1)[0])


def mas_probable(red: modelos.RedRecurrente, entrada: torch.Tensor) -> tuple:
    """En el texto, el carácter que la red da por más probable detrás de la
    ventana y su probabilidad, como (índice del vocabulario, probabilidad). Es
    lo que dice la línea de la muestra junto al carácter que de verdad sigue."""
    with torch.no_grad():
        salida = red(entrada.unsqueeze(0))
    if salida.dim() != 3:
        raise ValueError(
            f"el carácter más probable sale de una red del texto, con una "
            f"salida por paso y por símbolo; la red devolvió la forma "
            f"{tuple(salida.shape)}")
    prob = torch.softmax(salida[0, -1].double(), dim=-1)
    indice = int(torch.argmax(prob))
    return indice, float(prob[indice])
