"""
modelos.py — TalleRNN
Las redes del proyecto —la RNN simple con tanh, la LSTM, la IRNN y la GRU— con
su capa de salida y, en el texto, su capa de incrustación. No entrena, no dibuja
y no conoce la interfaz: construye y ejecuta.

Por qué las tres piezas están separadas y a la vista. El entrenamiento (§1.3)
usa la red completa, pero la sonda del gradiente (§1.4) tiene que llamar a la
capa recurrente un paso a la vez, pasándole el estado anterior, para que cada
estado intermedio sea un tensor propio en el grafo de derivación. Con la capa
recurrente completa, la autodiferenciación la trata como una sola operación y
el gradiente respecto a los estados intermedios es exactamente cero (spec
§5.1). De ahí que `recurrente`, `salida` e `incrustacion` sean atributos
públicos y que haya un método para ejecutar un solo paso.

Tamaños. Salen de `config`: la RNN simple lleva 64 unidades siempre y la LSTM
las que hagan falta para igualar el total de parámetros. La GRU lleva las
unidades de la RNN simple, porque su tamaño no se eligió para igualar nada: las
celdas del módulo Celda llevan todas 64 unidades y el número de parámetros es
consecuencia de la celda (D87). El conteo exacto lo comprueba
`experimentos/verificar_modelos.py` contra la tabla de la especificación, que no
tiene fila para la GRU.

Semillas. Construir una red consume números aleatorios del estado global de
PyTorch, así que la reproducibilidad se consigue sembrando `torch.manual_seed`
antes de construir; eso lo hace quien arma el par, no este módulo. Dos redes de
tipos distintos consumen el azar a su manera y sus pesos iniciales no se
corresponden: lo que la semilla garantiza es que la corrida completa se repite
(spec §3).
"""

import torch
from torch import nn

import config

# Los tipos de celda. La IRNN no es un tipo de capa aparte: es la misma capa
# recurrente con ReLU en lugar de tanh y con otra inicialización.
#
# La GRU se construye con la inicialización por omisión de PyTorch, y en eso se
# aparta de la LSTM, que pone el sesgo de su compuerta de olvido en uno (D48).
# No es una omisión: si su compuerta de actualización debe arrancar sesgada es
# justo lo que mide `experimentos/celdas_suma.py`, y hasta que eso se decida la
# variante sesgada vive en ese arnés, como la LSTM con el sesgo de olvido en uno
# vivió en `experimentos/barrido_suma.py` antes de D48.
TIPO_RNN = "rnn"
TIPO_LSTM = "lstm"
TIPO_IRNN = "irnn"
TIPO_GRU = "gru"
TIPOS = (TIPO_RNN, TIPO_LSTM, TIPO_IRNN, TIPO_GRU)


class RedRecurrente(nn.Module):
    """Una capa recurrente con su capa de salida, y una incrustación delante
    cuando la entrada son índices de carácter.

    `todos_los_pasos` decide dónde se aplica la capa de salida: en el último
    paso de la secuencia para la suma, los paréntesis y las manchas, donde la
    pérdida se calcula al final; en todos los pasos para el texto, donde cada
    ventana aporta tantas predicciones como caracteres tiene (spec §7)."""

    def __init__(self, tipo: str, dim_entrada: int, unidades: int,
                 dim_salida: int, todos_los_pasos: bool = False,
                 tamanio_vocabulario: int = 0):
        super().__init__()
        if tipo not in TIPOS:
            raise ValueError(
                f"tipo de celda desconocido: {tipo!r}; los que hay son {TIPOS}")
        if unidades < 1:
            raise ValueError(f"la capa recurrente necesita al menos una unidad; "
                             f"se pidió {unidades}")

        self.tipo = tipo
        self.unidades = unidades
        self.todos_los_pasos = todos_los_pasos

        # La incrustación solo existe cuando la entrada son índices. Con ella,
        # la dimensión que ve la capa recurrente es la de la incrustación y no
        # la del vocabulario.
        if tamanio_vocabulario:
            self.incrustacion = nn.Embedding(tamanio_vocabulario, dim_entrada)
        else:
            self.incrustacion = None

        if tipo == TIPO_LSTM:
            self.recurrente = nn.LSTM(dim_entrada, unidades, batch_first=True)
        elif tipo == TIPO_GRU:
            self.recurrente = nn.GRU(dim_entrada, unidades, batch_first=True)
        else:
            activacion = "relu" if tipo == TIPO_IRNN else "tanh"
            self.recurrente = nn.RNN(dim_entrada, unidades, batch_first=True,
                                     nonlinearity=activacion)
        self.salida = nn.Linear(unidades, dim_salida)

        if tipo == TIPO_IRNN:
            self.inicializar_irnn()
        if tipo == TIPO_LSTM:
            self.inicializar_olvido()

    def inicializar_irnn(self) -> None:
        """Pone la inicialización de la IRNN: matriz recurrente igual a la
        identidad, sesgos en cero y pesos de entrada de una gaussiana estrecha
        (Le, Jaitly y Hinton, 2015).

        La identidad hace que, en la parte lineal de la red, el gradiente se
        mantenga constante al retroceder paso a paso en lugar de encogerse, que
        es lo que la RNN con tanh no consigue. Con ReLU la derivada de la
        activación es uno donde la unidad está activa, así que la cadena de
        derivadas no se apaga por la activación.

        El artículo habla de los pesos "no recurrentes", que en su red incluyen
        también los de la capa de salida; aquí solo se tocan los de entrada, y
        la capa de salida se queda con la inicialización por defecto de
        PyTorch."""
        with torch.no_grad():
            self.recurrente.weight_hh_l0.copy_(
                torch.eye(self.unidades, dtype=self.recurrente.weight_hh_l0.dtype))
            self.recurrente.bias_ih_l0.zero_()
            self.recurrente.bias_hh_l0.zero_()
            self.recurrente.weight_ih_l0.normal_(
                mean=0.0, std=config.DESVIACION_ENTRADA_IRNN)

    def inicializar_olvido(self) -> None:
        """Pone el sesgo total de la compuerta de olvido de la LSTM en el valor
        de `config.SESGO_OLVIDO_LSTM`, el mismo en todas las unidades.

        Por qué no se deja la inicialización por omisión de PyTorch, que era lo
        que el proyecto hacía hasta aquí (D8). Con el sesgo de olvido en cero la
        compuerta arranca medio abierta, así que la celda pierde la mitad de lo
        que guarda en cada paso y la red tiene que aprender a cerrarla antes de
        poder aprender a sumar. Con el sesgo en uno arranca abierta en un 73 %, y
        eso está medido en el barrido de la suma: con T=100 aprenden antes de la
        época 40 las diez semillas, contra cuatro de diez con la inicialización
        por omisión, y con T=200 las diez en 120 épocas contra seis (D48).

        Cómo se pone, que es lo que hay que mirar al leerlo. PyTorch guarda los
        cuatro sesgos de la capa en un solo vector de cuatro veces las unidades,
        en el orden entrada, olvido, candidato, salida, y lo hace dos veces: uno
        para la entrada y otro para el estado. El sesgo que la compuerta ve es la
        SUMA de los dos, así que para que esa suma sea exactamente el valor
        pedido se pone uno al valor y el otro a cero. Tocar solo uno dejaría la
        suma en el valor más lo que la inicialización por omisión hubiera puesto
        en el otro, que es un número distinto en cada unidad.

        Las otras tres compuertas se quedan como PyTorch las dejó: lo único que
        esta inicialización cambia es el olvido."""
        if self.tipo != TIPO_LSTM:
            raise RuntimeError(
                f"la compuerta de olvido solo existe en una LSTM; esta red es "
                f"de tipo {self.tipo!r}")
        unidades = self.unidades
        with torch.no_grad():
            self.recurrente.bias_ih_l0[unidades:2 * unidades] = \
                config.SESGO_OLVIDO_LSTM
            self.recurrente.bias_hh_l0[unidades:2 * unidades] = 0.0

    def entrada_recurrente(self, x: torch.Tensor) -> torch.Tensor:
        """Lo que recibe la capa recurrente: la incrustación de los índices
        cuando hay vocabulario, o la secuencia tal cual. La sonda la necesita
        por separado para armar los pasos uno a uno."""
        if self.incrustacion is not None:
            return self.incrustacion(x)
        return x

    def paso(self, entrada: torch.Tensor, estado=None) -> tuple:
        """Un solo paso de la capa recurrente, con el estado que se le pase.
        `entrada` es (muestras, 1, dimensión) y lo que devuelve es (salida de la
        capa, estado nuevo).

        Existe para la sonda: llamando aquí T veces, cada estado intermedio es
        un tensor propio del grafo y se le puede pedir su gradiente. Usa los
        mismos pesos que el entrenamiento, no una copia distinta."""
        if entrada.dim() != 3 or entrada.shape[1] != 1:
            raise ValueError(
                f"un paso espera una entrada (muestras, 1, dimensión); llegó "
                f"{tuple(entrada.shape)}")
        return self.recurrente(entrada, estado)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        secuencia, _ = self.recurrente(self.entrada_recurrente(x))
        if self.todos_los_pasos:
            return self.salida(secuencia)
        return self.salida(secuencia[:, -1, :]).squeeze(-1)


def construir(problema: str, tipo: str, tamanio_vocabulario: int = 0) -> RedRecurrente:
    """Arma la red de un problema con los tamaños de `config`.

    El tamaño del vocabulario se pasa desde fuera y no vive en `config`: lo fija
    el corpus, y `datos.cargar_texto` lo mide al leerlo. Así el conteo de
    parámetros del texto no puede discrepar del vocabulario real."""
    if problema not in config.PERILLAS:
        raise ValueError(f"problema desconocido: {problema!r}")

    unidades = (config.UNIDADES_LSTM[problema] if tipo == TIPO_LSTM
                else config.UNIDADES_RNN)
    todos_los_pasos = problema in config.PROBLEMAS_TODOS_LOS_PASOS

    if problema == "texto":
        if tamanio_vocabulario < 1:
            raise ValueError(
                "el texto necesita el tamaño del vocabulario, que lo da "
                "datos.cargar_texto; llegó "
                f"{tamanio_vocabulario}")
        return RedRecurrente(tipo, config.DIM_INCRUSTACION, unidades,
                             tamanio_vocabulario, todos_los_pasos,
                             tamanio_vocabulario)

    if tamanio_vocabulario:
        raise ValueError(
            f"el problema {problema!r} no lleva incrustación; no se le pasa "
            f"tamaño de vocabulario")
    return RedRecurrente(tipo, config.DIM_ENTRADA[problema], unidades,
                         config.DIM_SALIDA[problema], todos_los_pasos)


def contar_parametros(modelo: nn.Module) -> int:
    """Parámetros totales de la red, capa de salida e incrustación incluidas.
    Es la cifra que el panel de resumen muestra, y la que iguala a las dos
    redes del módulo Celda."""
    return sum(p.numel() for p in modelo.parameters())
