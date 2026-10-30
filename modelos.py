"""
modelos.py — TalleRNN
Las redes del proyecto —la RNN simple, con tangente hiperbólica o con ReLU, la
GRU y la LSTM— con su capa de salida y, en el texto, su capa de incrustación.
No entrena, no dibuja y no conoce la interfaz: construye y ejecuta.

Por qué las tres piezas están separadas y a la vista. El entrenamiento usa la
red completa, pero la sonda del gradiente tiene que llamar a la capa recurrente
un paso a la vez, pasándole el estado anterior, para que cada estado intermedio
sea un tensor propio en el grafo de derivación. Con la capa recurrente completa,
la autodiferenciación la trata como una sola operación y el gradiente respecto a
los estados intermedios es exactamente cero (spec §6.1). De ahí que
`recurrente`, `salida` e `incrustacion` sean atributos públicos y que haya un
método para ejecutar un solo paso.

Tamaños. En el módulo Celda las tres celdas llevan las unidades de la base,
`config.UNIDADES_BASE` (D87). El número de parámetros es distinto en las tres y
es consecuencia de la celda: se muestra en el panel de resumen, pero no cuenta
como segunda diferencia, y la objeción de que una celda gana por tener más
parámetros la responde el módulo Unidades (spec §4.1), que construye la misma
RNN simple con 16, 32, 64 y 128 unidades. El conteo exacto lo comprueba
`experimentos/verificar_modelos.py`.

Inicialización. Las tres celdas se inician como las construye PyTorch (spec
§4.1). La LSTM no lleva el sesgo de su compuerta de olvido en uno, que es lo que
el proyecto hacía hasta aquí (D48): con 64 unidades no cambia lo que aprende en
la suma, medido en `experimentos/celdas_suma.py`, y así la regla es la misma
para las tres. Lo que el tipo de celda no toca —la capa de salida, y en el texto
la incrustación— se copia de la base, y eso lo hace `enjambre.py` (D88).

Semillas. Construir una red consume números aleatorios del estado global de
PyTorch, así que la reproducibilidad se consigue sembrando `torch.manual_seed`
antes de construir; eso lo hace quien arma el enjambre, no este módulo. Dos
redes de tipos distintos consumen el azar a su manera y sus pesos iniciales no
se corresponden: lo que la semilla garantiza es que la corrida completa se
repite (spec §9.1).
"""

import torch
from torch import nn

import config

# Los tipos de celda, en el orden en que el módulo Celda los numera: la RNN
# simple, que es la base, la GRU y la LSTM. Las tres se construyen con la
# inicialización por omisión de PyTorch.
#
# La receta IRNN —ReLU, matriz recurrente igual a la identidad, sesgos en cero
# y pesos de entrada de una gaussiana estrecha— no está: sin recorte no aprende
# la suma con T=100 en más de una semilla de cinco, medido en
# `experimentos/receta_irnn.py` (D86). La ReLU a secas y la matriz identidad a
# secas sí están, cada una en su módulo —Activación e Inicialización—, y son
# otra cosa: cada una cambia una sola cosa de la base.
TIPO_RNN = "rnn"
TIPO_GRU = "gru"
TIPO_LSTM = "lstm"
TIPOS = (TIPO_RNN, TIPO_GRU, TIPO_LSTM)

# Las dos activaciones que `nn.RNN` admite, escritas como las escribe PyTorch
# porque es el valor que se le pasa en `nonlinearity`. La base es la tangente
# hiperbólica y la ReLU entra con el módulo Activación (spec §4.4). Solo la RNN
# simple las tiene: la GRU y la LSTM llevan las suyas dentro de sus compuertas y
# no se eligen.
ACTIVACION_TANH = "tanh"
ACTIVACION_RELU = "relu"
ACTIVACIONES = (ACTIVACION_TANH, ACTIVACION_RELU)


class RedRecurrente(nn.Module):
    """Una capa recurrente con su capa de salida, y una incrustación delante
    cuando la entrada son índices de carácter.

    `todos_los_pasos` decide dónde se aplica la capa de salida: en el último
    paso de la secuencia para la suma, los paréntesis y las manchas, donde la
    pérdida se calcula al final; en todos los pasos para el texto, donde cada
    ventana aporta tantas predicciones como caracteres tiene (spec §7).

    `capas` es el número de capas recurrentes apiladas, y solo la RNN simple
    admite más de una (spec §4.5). Con varias, `nn.RNN` nombra los pesos de las
    de encima con el sufijo `_l1`, `_l2`, y `enjambre.py` se apoya en eso para
    saber qué piezas son de capas superiores (D131). Las capas van dentro de un
    solo `nn.RNN` y no como capas sueltas, para que la capa recurrente siga
    siendo una sola operación del entrenamiento. La sonda, la matriz de memoria
    y el espectro llaman a la primera capa paso a paso y todavía no saben de las
    de encima: una red de varias capas se entrena, pero el hilo visual no la
    reconstruye (`sonda.reconstruir`)."""

    def __init__(self, tipo: str, dim_entrada: int, unidades: int,
                 dim_salida: int, todos_los_pasos: bool = False,
                 tamanio_vocabulario: int = 0,
                 activacion: str = ACTIVACION_TANH, capas: int = 1):
        super().__init__()
        if tipo not in TIPOS:
            raise ValueError(
                f"tipo de celda desconocido: {tipo!r}; los que hay son {TIPOS}")
        if unidades < 1:
            raise ValueError(f"la capa recurrente necesita al menos una unidad; "
                             f"se pidió {unidades}")
        if activacion not in ACTIVACIONES:
            raise ValueError(f"activación desconocida: {activacion!r}; las que "
                             f"hay son {ACTIVACIONES}")
        # La activación es de la RNN simple y de nadie más: la GRU y la LSTM
        # llevan las suyas dentro de sus compuertas y `nn.GRU` y `nn.LSTM` no
        # admiten elegirlas. Pedir una ReLU con una celda de compuertas sería
        # pedir algo que el programa no puede hacer, así que se dice en lugar de
        # construir callando una red que no es la que se pidió.
        if capas < 1:
            raise ValueError(f"la red necesita al menos una capa recurrente; "
                             f"se pidió {capas}")
        if tipo != TIPO_RNN and capas != 1:
            raise ValueError(
                f"solo la RNN simple se apila en varias capas; se pidieron "
                f"{capas} con una celda de tipo {tipo!r}")
        if tipo != TIPO_RNN and activacion != ACTIVACION_TANH:
            raise ValueError(
                f"solo la RNN simple elige activación; se pidió "
                f"{activacion!r} con una celda de tipo {tipo!r}")

        self.tipo = tipo
        self.unidades = unidades
        self.capas = capas
        self.activacion = activacion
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
            self.recurrente = nn.RNN(dim_entrada, unidades, num_layers=capas,
                                     batch_first=True,
                                     nonlinearity=activacion)
        self.salida = nn.Linear(unidades, dim_salida)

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


def construir(problema: str, tipo: str, tamanio_vocabulario: int = 0,
              unidades: int = None,
              activacion: str = ACTIVACION_TANH,
              capas: int = 1) -> RedRecurrente:
    """Arma la red de un problema con los tamaños de `config`.

    El tamaño del vocabulario se pasa desde fuera y no vive en `config`: lo fija
    el corpus, y `datos.cargar_texto` lo mide al leerlo. Así el conteo de
    parámetros del texto no puede discrepar del vocabulario real.

    `unidades` sin dar son las de la base, `config.UNIDADES_BASE`, que es lo que
    llevan las redes de todos los módulos menos el de Unidades: ahí el número de
    unidades es precisamente lo que varía de una red a otra (spec §4.2), y quien
    lo sabe es la tabla de ese módulo en `enjambre.py`. Lo mismo con
    `activacion`, que es la de la base en todos los módulos menos en el de
    Activación (spec §4.4). `capas` sin dar es una, la de la base, y solo el
    módulo Capas (spec §4.5) la cambia."""
    if problema not in config.PERILLAS:
        raise ValueError(f"problema desconocido: {problema!r}")

    if unidades is None:
        unidades = config.UNIDADES_BASE
    todos_los_pasos = problema in config.PROBLEMAS_TODOS_LOS_PASOS

    if problema == "texto":
        if tamanio_vocabulario < 1:
            raise ValueError(
                "el texto necesita el tamaño del vocabulario, que lo da "
                "datos.cargar_texto; llegó "
                f"{tamanio_vocabulario}")
        return RedRecurrente(tipo, config.DIM_INCRUSTACION, unidades,
                             tamanio_vocabulario, todos_los_pasos,
                             tamanio_vocabulario, activacion, capas)

    if tamanio_vocabulario:
        raise ValueError(
            f"el problema {problema!r} no lleva incrustación; no se le pasa "
            f"tamaño de vocabulario")
    return RedRecurrente(tipo, config.DIM_ENTRADA[problema], unidades,
                         config.DIM_SALIDA[problema], todos_los_pasos,
                         activacion=activacion, capas=capas)


def contar_parametros(modelo: nn.Module) -> int:
    """Parámetros totales de la red, capa de salida e incrustación incluidas.
    Es la cifra que el panel de resumen muestra de cada red, como consecuencia
    del valor de su módulo y no como segunda diferencia (D87)."""
    return sum(p.numel() for p in modelo.parameters())


def tamanio_del_paso(red: "RedRecurrente") -> int:
    """Cuántos números pasa la red de un paso al siguiente: las unidades, y el
    doble en la LSTM, que lleva dos estados —el oculto h y la celda c—.

    Es la otra consecuencia del valor del módulo que el panel de resumen muestra
    sin que cuente como segunda diferencia (spec §2, regla 3; D87), y la que
    hace ver que con las mismas 64 unidades la LSTM arrastra 128 números y las
    otras dos 64. En el módulo Unidades es además lo que iguala la RNN de 128
    con la LSTM de 64: las dos pasan 128 (spec §4.2).

    La GRU tiene un solo estado, aunque por dentro use tres compuertas: lo que
    cruza de un paso al siguiente es h. Y cada capa de una red apilada pasa el
    suyo, así que con varias capas se multiplica por ellas."""
    return red.unidades * red.capas * (2 if red.tipo == TIPO_LSTM else 1)
