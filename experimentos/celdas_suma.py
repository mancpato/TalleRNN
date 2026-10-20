"""celdas_suma.py — arnés de medición para TalleRNN

Con qué inicialización entran la GRU y la LSTM al módulo Celda: la de PyTorch
por omisión, o con el sesgo de su compuerta de conservación en uno. La LSTM ya
lo lleva en uno en el programa (D48) y la GRU no lleva nada, así que las dos
versiones de cada celda se miden aquí antes de decidir si el sesgo es parte de
lo que la herramienta llama LSTM y GRU o si las dos versiones son valores del
módulo.

Es un arnés de medición para decidir un diseño, no de verificación: no tiene
criterio de aprobado sobre lo que mide. Lo que sí tiene criterio es la
construcción de las seis redes y los dos controles de la corrida, porque sin
ellos las tablas no dirían de qué red son.

      #  red
      1  RNN simple tanh por omisión (la base)
      2  GRU por omisión de PyTorch
      3  GRU con el sesgo total de z en uno
      4  LSTM por omisión de PyTorch
      5  LSTM con el sesgo total de f en uno (D48)
      6  la configuración 9 de receta_irnn.py (IRNN) con recorte de umbral 1.0

Cuál es la compuerta de conservación de cada celda. En la LSTM es la de olvido,
f, la fracción de la celda que sobrevive de un paso al siguiente. En la GRU es
la de actualización, z, por cómo PyTorch escribe el paso:
h_t = (1 - z)·n_t + z·h_{t-1}, donde z pesa el estado anterior y no lo nuevo. Con
el sesgo en uno las dos arrancan abiertas en un 73 % y el estado pasa casi
intacto. El artículo que define la GRU escribe z al revés, así que un sesgo en
uno significaría lo contrario; aquí vale la convención de PyTorch, que es la que
la capa calcula, y el cálculo de las compuertas vive en `inspeccion.py`.

Cómo se construye cada una. Todas parten de la base fija de D85 —RNN simple
tanh de 64 unidades, Adam con tasa 1e-3, lote 128, 60 épocas, sin recorte— y
todas llevan 64 unidades, también la LSTM, que en `config` lleva 32 para igualar
el conteo de parámetros: las celdas del módulo Celda llevan todas 64 y el número
de parámetros es consecuencia de la celda (D87). La capa de salida se copia de
la base, que es lo que el tipo de celda no toca (D88). Cada configuración se
construye tras sembrar la misma semilla, así que la 2 y la 3 salen idénticas
salvo el sesgo de z, y la 4 y la 5 salvo el de f: poner ese sesgo no consume
azar.

Lo que el arnés fuerza, condiciones que la interfaz no ofrece, como hace
`experimentos/barrido_suma.py` (D47): las 64 unidades de la LSTM, el sesgo de z
de la GRU —que vive aquí mientras no se decida si entra al programa, como la
LSTM con el sesgo de olvido en uno vivió en el barrido antes de D48—, la LSTM
sin el sesgo de olvido de D48 para tener la de PyTorch por omisión, el recorte
en una red del módulo Celda, y la cuenta de los lotes en que el recorte actúa.
La configuración 6 la construye `experimentos/receta_irnn.py` llamando a su
propia función, no una copia de ella.

La sonda y las compuertas van en la CPU aunque el entrenamiento vaya en la GPU,
como en el programa (D19). El factor por paso sale del ajuste de log10 g_t
contra t con la norma en doble precisión (D44, D79) sobre el lote de sonda
(D14), respecto a h_t en todas las celdas y además respecto a c_t en la LSTM,
donde es la derivada total (D16).

Se corre desde la raíz del repositorio, con el entorno activado:

    python experimentos/celdas_suma.py
    python experimentos/celdas_suma.py --dispositivo cpu
    python experimentos/celdas_suma.py --solo-tablas

Lo crudo se guarda en `resultados/celdas_suma.json` a medida que sale y una
corrida nueva se salta los casos que ya están: las 90 corridas pasan de veinte
minutos y una interrupción no debería tirar lo hecho. Las tablas se escriben en
`resultados/celdas_suma.txt` y en la consola. Ese directorio va al `.gitignore`
porque es regenerable (D47).
"""

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn


def _pedir_redondeo() -> bool:
    """Pide que las operaciones en float32 redondeen a cero los subnormales, y
    devuelve si PyTorch lo aceptó.

    Se llama al importar el módulo y no en `main` por lo que explica D82:
    `torch.set_flush_denormal` cambia el modo del hilo que lo llama y de ningún
    otro, y los hilos de trabajo de PyTorch heredan el modo del hilo que los
    creó, así que pedirlo cuando el grupo de hilos ya existe deja sin redondear
    la mayor parte del trabajo."""
    return bool(torch.set_flush_denormal(True))


REDONDEO_ACEPTADO = _pedir_redondeo()

_AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(_AQUI.parent))
sys.path.insert(0, str(_AQUI))

import config
import entrenamiento
import inspeccion
import modelos
import sonda
import visual

import receta_irnn

RUTA_RESULTADOS = _AQUI / "resultados"
RUTA_CRUDO = RUTA_RESULTADOS / "celdas_suma.json"
RUTA_TABLAS = RUTA_RESULTADOS / "celdas_suma.txt"

PROBLEMA = "suma"
PERILLAS = (10, 100, 200)
SEMILLAS = (0, 1, 42, 556, 6226)
UNIDADES = config.UNIDADES_RNN

# Cuántas unidades se cuentan como "conserva": las que tienen la compuerta de
# conservación con media por encima de este valor sobre el lote de sonda y todos
# los pasos. Con 0.9 la unidad retiene al menos el 90 % de lo que guarda en cada
# paso, así que a lo largo de T=100 pasos conserva 0.9^100 = 2.7e-5 en el peor
# caso del umbral y casi todo si está cerca de uno. La media por unidad y nunca
# la media de todas: la media mezcla las unidades que guardan con las que no, y
# las que guardan son unas pocas (D59).
UMBRAL_CONSERVA = 0.9

# El sesgo total con que arranca una compuerta de conservación cuando se le pone
# a mano, la misma convención con que `modelos` pone el de olvido de la LSTM.
SESGO_CONSERVACION = config.SESGO_OLVIDO_LSTM


@dataclass(frozen=True)
class Celda:
    """Una de las seis configuraciones: su número, su nombre, el tipo de celda,
    si lleva el sesgo de la compuerta de conservación en uno y si recorta."""
    numero: int
    nombre: str
    tipo: str
    sesgo_en_uno: bool
    recorta: bool

    @property
    def tiene_conservacion(self) -> bool:
        """¿Tiene una compuerta que conserva el estado? La RNN simple y la IRNN
        no: su estado se recalcula entero en cada paso."""
        return self.tipo in (modelos.TIPO_GRU, modelos.TIPO_LSTM)

    @property
    def nombre_conservacion(self) -> str:
        return {modelos.TIPO_GRU: "z", modelos.TIPO_LSTM: "f"}.get(self.tipo, "")


CELDAS = (
    Celda(1, "RNN simple tanh por omisión", modelos.TIPO_RNN,  False, False),
    Celda(2, "GRU por omisión",             modelos.TIPO_GRU,  False, False),
    Celda(3, "GRU con el sesgo de z en 1",  modelos.TIPO_GRU,  True,  False),
    Celda(4, "LSTM por omisión",            modelos.TIPO_LSTM, False, False),
    Celda(5, "LSTM con el sesgo de f en 1", modelos.TIPO_LSTM, True,  False),
    Celda(6, "IRNN con recorte 1.0",        modelos.TIPO_IRNN, False, True),
)

# La configuración 9 de `receta_irnn.py`: ReLU, matriz recurrente identidad,
# sesgos en cero y pesos de entrada de desviación 0.001, que es la receta IRNN
# completa. La configuración 6 de aquí es ésa con recorte.
RECETA_IRNN = receta_irnn.RECETAS[8]


# ── Lo crudo, que sobrevive a una interrupción ───────────────────────────────

def cargar_crudo() -> dict:
    return json.loads(RUTA_CRUDO.read_text()) if RUTA_CRUDO.exists() else {}


def guardar_crudo(crudo: dict) -> None:
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_CRUDO.write_text(json.dumps(crudo, indent=1, ensure_ascii=False))


# ── Lo que el arnés fuerza ──────────────────────────────────────────────────

class lstm_de_64_unidades:
    """Deja `config` diciendo que la LSTM de la suma lleva 64 unidades mientras
    se construye, y lo devuelve a su valor al salir.

    Hace falta porque `modelos.construir` lee las unidades de `config`, donde la
    LSTM lleva 32 para que su conteo de parámetros iguale al de la RNN simple
    (D6), y aquí todas las celdas llevan 64 (D87). También porque
    `sonda.reconstruir` vuelve a construir la red desde cero para la sonda: si
    la constante no acompañara, la reconstrucción no sabría armar la red que se
    está midiendo. Es el mismo forzado que `experimentos/costo_enjambre.py` hace
    para medir redes de otro tamaño."""

    def __enter__(self):
        self.antes = dict(config.UNIDADES_LSTM)
        config.UNIDADES_LSTM[PROBLEMA] = UNIDADES
        return self

    def __exit__(self, *_):
        config.UNIDADES_LSTM.clear()
        config.UNIDADES_LSTM.update(self.antes)


class lstm_sin_sesgo_de_olvido:
    """Neutraliza `inicializar_olvido` mientras se construye, y la devuelve a su
    sitio al salir, para tener la LSTM con la inicialización de PyTorch por
    omisión, que es la configuración 4.

    Por qué así y no deshaciéndolo después. Los valores que PyTorch puso en el
    trozo de la compuerta de olvido de los dos vectores de sesgo se pierden en
    cuanto `inicializar_olvido` escribe encima, y no hay forma de recuperarlos:
    salen del estado global del azar en un orden que no se puede rehacer sin
    reconstruir la capa. Neutralizar el método los deja intactos.

    Que esto no cambia ningún otro peso es la razón de que las configuraciones 4
    y 5 difieran solo en el sesgo de f: `inicializar_olvido` no consume azar,
    solo asigna, así que la red construida con el método neutralizado consume
    exactamente los mismos números aleatorios que la construida con él."""

    def __enter__(self):
        self.antes = modelos.RedRecurrente.inicializar_olvido
        modelos.RedRecurrente.inicializar_olvido = lambda red: None
        return self

    def __exit__(self, *_):
        modelos.RedRecurrente.inicializar_olvido = self.antes


class contar_recortes:
    """Cuenta los lotes en que el recorte del gradiente actuó de verdad,
    envolviendo la función que `entrenamiento` llama y devolviéndola a su sitio
    al salir.

    Se envuelve `clip_grad_norm_` y no se reconstruye su criterio a partir de
    las normas que el bucle del par guarda, porque esa función devuelve la norma
    total de antes de recortar, que es la misma cantidad con que decide si
    recorta: así la cuenta es la del recorte y no una aproximación suya hecha
    con otra aritmética. `llamadas` sirve de control en las configuraciones que
    no recortan, donde tiene que quedar en cero."""

    def __init__(self):
        self.llamadas = 0
        self.recortados = 0

    def __enter__(self):
        self.antes = nn.utils.clip_grad_norm_
        contador = self

        def envuelto(parametros, umbral, *resto, **nombrados):
            norma = contador.antes(parametros, umbral, *resto, **nombrados)
            contador.llamadas += 1
            if float(norma) > float(umbral):
                contador.recortados += 1
            return norma

        nn.utils.clip_grad_norm_ = envuelto
        return self

    def __exit__(self, *_):
        nn.utils.clip_grad_norm_ = self.antes


def sesgo_total_de_conservacion(red: modelos.RedRecurrente) -> torch.Tensor:
    """El sesgo que la compuerta de conservación ve de verdad, una componente
    por unidad.

    PyTorch guarda los sesgos de la capa en dos vectores, uno para la entrada y
    otro para el estado, cada uno con las compuertas apiladas en el orden que su
    celda fija: entrada, olvido, candidato y salida en la LSTM; reinicio,
    actualización y candidato en la GRU. La compuerta de conservación es la
    segunda en las dos, así que su trozo es el de las componentes de `unidades`
    a `2·unidades`, y el sesgo que ve es la SUMA de los dos vectores."""
    if red.tipo not in (modelos.TIPO_GRU, modelos.TIPO_LSTM):
        raise ValueError(f"solo la GRU y la LSTM tienen compuerta de "
                         f"conservación; esta red es {red.tipo!r}")
    capa = red.recurrente
    unidades = capa.hidden_size
    trozo = slice(unidades, 2 * unidades)
    return (capa.bias_ih_l0[trozo] + capa.bias_hh_l0[trozo]).detach()


def poner_sesgo_de_conservacion(red: modelos.RedRecurrente,
                                valor: float) -> None:
    """Pone el sesgo total de la compuerta de conservación en `valor`, el mismo
    en todas las unidades, con la convención de `modelos.inicializar_olvido`:
    uno de los dos vectores al valor y el otro a cero, para que la suma sea
    exactamente el valor pedido y no el valor más lo que la inicialización por
    omisión hubiera dejado en el otro, que es un número distinto en cada
    unidad."""
    capa = red.recurrente
    unidades = capa.hidden_size
    trozo = slice(unidades, 2 * unidades)
    with torch.no_grad():
        capa.bias_ih_l0[trozo] = valor
        capa.bias_hh_l0[trozo] = 0.0


# ── Construir las seis redes ────────────────────────────────────────────────

def construir_celda(celda: Celda, semilla: int, perilla: int,
                    dispositivo: str) -> modelos.RedRecurrente:
    """La red de una configuración, ya en su dispositivo.

    La configuración 6 la construye `receta_irnn.construir_receta`, que es donde
    vive la receta IRNN desarmada; aquí solo se le añade el recorte, y eso no es
    un peso sino un ajuste del entrenamiento.

    Las demás se siembran con la semilla y se construyen con su tipo de celda,
    con 64 unidades, y se les copia la capa de salida de la base (D88). Sembrar
    antes de construir cada una es lo que hace que la 2 y la 3 compartan todo
    menos el sesgo de z, y la 4 y la 5 todo menos el de f."""
    if celda.numero == 6:
        return receta_irnn.construir_receta(RECETA_IRNN, semilla, perilla,
                                            dispositivo)

    base = receta_irnn.pesos_base(semilla)
    torch.manual_seed(semilla)
    with lstm_de_64_unidades():
        if celda.tipo == modelos.TIPO_LSTM and not celda.sesgo_en_uno:
            with lstm_sin_sesgo_de_olvido():
                red = modelos.construir(PROBLEMA, celda.tipo)
        else:
            red = modelos.construir(PROBLEMA, celda.tipo)

    red.salida.load_state_dict({"weight": base["salida.weight"],
                                "bias": base["salida.bias"]})
    if celda.sesgo_en_uno and celda.tipo == modelos.TIPO_GRU:
        poner_sesgo_de_conservacion(red, SESGO_CONSERVACION)
    return red.to(dispositivo)


def par_de_una_red(celda: Celda, perilla: int, semilla: int, epocas: int,
                   dispositivo: str):
    """El par del módulo Celda con su RNN simple sustituida por la red de la
    configuración y su LSTM marcada como terminada.

    Lo que queda entrena como entrenaría en el programa: mismos datos, misma
    permutación por época y Adam con la tasa de `config`. El recorte lo lleva
    solo la configuración 6, con el umbral del módulo Inicialización (D73). La
    copia de la época cero se rehace, porque `crear_par` guardó la de la red que
    se acaba de sustituir."""
    par = entrenamiento.crear_par(PROBLEMA, perilla, config.MODULO_CELDA,
                                  semilla, epocas=epocas,
                                  dispositivo=dispositivo)
    red = construir_celda(celda, semilla, perilla, dispositivo)
    estado = par.redes[0]
    estado.etiqueta = f"{celda.numero} · {celda.nombre}"
    estado.red = red
    estado.optimizador = torch.optim.Adam(red.parameters(),
                                          lr=config.TASA_ADAM)
    estado.recorta = celda.recorta
    estado.umbral = config.UMBRAL_RECORTE_INICIALIZACION
    estado.copias = [{nombre: tensor.detach().clone()
                      for nombre, tensor in red.state_dict().items()}]
    par.redes[1].estado = config.ESTADO_TERMINADA
    return par, estado


# ── Las comprobaciones de construcción ──────────────────────────────────────

def _iguales(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Igualdad bit a bit, en la CPU y sobre la representación."""
    x, y = a.detach().cpu(), b.detach().cpu()
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    if x.dtype == torch.float32:
        return bool(torch.equal(x.view(torch.int32), y.view(torch.int32)))
    return bool(torch.equal(x, y))


def _reproduce_la_capa(red: modelos.RedRecurrente,
                       muestra: torch.Tensor) -> tuple:
    """Cuánto se aparta el estado rehecho desde las compuertas de `inspeccion`
    del que la capa de PyTorch calcula, y cuánto se aparta el de la variante
    equivocada que sirve de control.

    Es la comprobación que `inspeccion.compuertas_gru` necesita: una fórmula
    escrita a mano que corre limpia y da otro número no se nota en ninguna
    tabla. El control es el error fácil de esa fórmula, aplicar el reinicio solo
    al producto por la matriz y dejar su sesgo fuera; si la comprobación no lo
    distinguiera, no distinguiría nada."""
    capa = red.recurrente
    unidades = red.unidades
    puertas = inspeccion.compuertas_gru(red, muestra)
    with torch.no_grad():
        de_la_capa, _ = capa(muestra.unsqueeze(0))
        rehechos, controles = [], []
        h, h_control = (torch.zeros(1, unidades), torch.zeros(1, unidades))
        for paso in range(muestra.shape[0]):
            desde_x = muestra[paso:paso + 1] @ capa.weight_ih_l0.T + capa.bias_ih_l0
            r = puertas["reinicio"][paso:paso + 1]
            z = puertas["actualizacion"][paso:paso + 1]

            desde_h = h @ capa.weight_hh_l0.T + capa.bias_hh_l0
            n = torch.tanh(desde_x[:, 2 * unidades:]
                           + r * desde_h[:, 2 * unidades:])
            h = (1.0 - z) * n + z * h
            rehechos.append(h[0])

            producto = h_control @ capa.weight_hh_l0.T
            n_malo = torch.tanh(desde_x[:, 2 * unidades:]
                                + r * producto[:, 2 * unidades:]
                                + capa.bias_hh_l0[2 * unidades:])
            h_control = (1.0 - z) * n_malo + z * h_control
            controles.append(h_control[0])
    esperado = de_la_capa[0]
    return (float((esperado - torch.stack(rehechos)).abs().max()),
            float((esperado - torch.stack(controles)).abs().max()))


def comprobar_construccion(dispositivo: str, lineas: list) -> bool:
    """Las comprobaciones de construcción, cada una con su control negativo,
    sobre las seis configuraciones por las tres T y las cinco semillas. Devuelve
    si todas pasaron.

    Una comprobación que no puede fallar no distingue nada, así que cada una
    lleva al lado el caso que debe fallar."""
    fallos = []
    pasadas = {}

    def anotar(nombre: str, bien: bool, detalle: str = "") -> None:
        pasadas[nombre] = pasadas.get(nombre, 0) + 1
        if not bien:
            fallos.append(f"{nombre}: {detalle}")

    # El sesgo por omisión de PyTorch sale de una uniforme en ±1/sqrt(unidades)
    # en cada uno de los dos vectores, así que su suma no puede salir de
    # ±2/sqrt(unidades). Es con lo que se distingue "el de PyTorch" de "el que
    # se puso a mano".
    tope_pytorch = 2.0 / UNIDADES ** 0.5

    for perilla in PERILLAS:
        for semilla in SEMILLAS:
            base = receta_irnn.pesos_base(semilla)
            par = entrenamiento.crear_par(
                PROBLEMA, perilla, config.MODULO_CELDA, semilla,
                epocas=1, dispositivo=config.DISPOSITIVO_CPU)
            del_programa = par.redes[0].red.state_dict()
            donde_caso = f"T={perilla} semilla={semilla}"

            redes = {c.numero: construir_celda(c, semilla, perilla, dispositivo)
                     for c in CELDAS}
            estados = {n: r.state_dict() for n, r in redes.items()}

            # La 1 es bit a bit la RNN simple del módulo Celda del programa, por
            # dos rutas: la del arnés y la de `crear_par`.
            anotar("la 1 es la RNN simple del módulo Celda",
                   all(_iguales(estados[1][n], del_programa[n]) for n in base),
                   donde_caso)
            otra = receta_irnn.pesos_base(
                SEMILLAS[(SEMILLAS.index(semilla) + 1) % len(SEMILLAS)])
            anotar("control: otra semilla da otra red",
                   any(not _iguales(otra[n], del_programa[n]) for n in base),
                   donde_caso)

            # La capa de salida de todas es la de la base.
            for numero, estado in estados.items():
                anotar("la capa de salida es la de la base",
                       _iguales(estado["salida.weight"], base["salida.weight"])
                       and _iguales(estado["salida.bias"], base["salida.bias"]),
                       f"#{numero} {donde_caso}")

            # Control: una GRU construida sin copiar la capa de salida no tiene
            # la de la base. Sin esto, una copia que no copiara nada pasaría la
            # comprobación de arriba en cuanto las dos capas coincidieran por
            # casualidad del azar sembrado.
            torch.manual_seed(semilla)
            with lstm_de_64_unidades():
                sin_copiar = modelos.construir(PROBLEMA, modelos.TIPO_GRU)
            anotar("control: sin copiarla, la capa de salida no es la de la "
                   "base",
                   not _iguales(sin_copiar.salida.weight, base["salida.weight"]),
                   donde_caso)

            # Las parejas 2–3 y 4–5 difieren solo en el sesgo de su compuerta de
            # conservación: todo igual, los dos vectores de sesgo iguales fuera
            # del trozo de esa compuerta, y distintos dentro.
            for a, b, puerta in ((2, 3, "z"), (4, 5, "f")):
                donde = f"#{a}–#{b} {donde_caso}"
                otros = [n for n in estados[a]
                         if n not in ("recurrente.bias_ih_l0",
                                      "recurrente.bias_hh_l0")]
                igual_fuera = True
                for nombre in ("recurrente.bias_ih_l0",
                               "recurrente.bias_hh_l0"):
                    va, vb = estados[a][nombre].cpu(), estados[b][nombre].cpu()
                    fuera = torch.cat((va[:UNIDADES], va[2 * UNIDADES:]))
                    fuera_b = torch.cat((vb[:UNIDADES], vb[2 * UNIDADES:]))
                    igual_fuera = igual_fuera and _iguales(fuera, fuera_b)
                anotar(f"la pareja difiere solo en el sesgo de {puerta}",
                       all(_iguales(estados[a][n], estados[b][n])
                           for n in otros) and igual_fuera, donde)
                anotar(f"control: el sesgo de {puerta} sí difiere",
                       not _iguales(sesgo_total_de_conservacion(redes[a]),
                                    sesgo_total_de_conservacion(redes[b])),
                       donde)

            # El sesgo total de la compuerta de conservación: uno en las 64
            # unidades donde se puso, y el de PyTorch donde no.
            for celda in CELDAS:
                if not celda.tiene_conservacion:
                    continue
                sesgo = sesgo_total_de_conservacion(redes[celda.numero]).cpu()
                donde = f"#{celda.numero} {donde_caso}"
                en_uno = bool((sesgo == SESGO_CONSERVACION).all())
                if celda.sesgo_en_uno:
                    anotar(f"el sesgo de {celda.nombre_conservacion} vale uno "
                           f"en las {UNIDADES} unidades", en_uno,
                           f"{donde}: {float(sesgo.min()):.4f} a "
                           f"{float(sesgo.max()):.4f}")
                else:
                    anotar(f"el sesgo de {celda.nombre_conservacion} es el de "
                           f"PyTorch",
                           not en_uno
                           and float(sesgo.abs().max()) <= tope_pytorch
                           and float(sesgo.std()) > 0.0,
                           f"{donde}: {float(sesgo.min()):.4f} a "
                           f"{float(sesgo.max()):.4f}")

            # La 6 es la configuración 9 de receta_irnn.py. La igualdad bit a
            # bit es por construcción, porque la arma su propia función; lo que
            # se comprueba son las propiedades que la definen, con la 1 como
            # control.
            de_receta = receta_irnn.construir_receta(
                RECETA_IRNN, semilla, perilla, dispositivo).state_dict()
            anotar("la 6 es la configuración 9 de receta_irnn",
                   all(_iguales(estados[6][n], de_receta[n])
                       for n in de_receta), donde_caso)
            identidad = torch.eye(UNIDADES, dtype=torch.float32)
            for numero, debe in ((6, True), (1, False)):
                estado = estados[numero]
                propiedades = (
                    redes[numero].tipo == modelos.TIPO_IRNN
                    and _iguales(estado["recurrente.weight_hh_l0"], identidad)
                    and float(estado["recurrente.bias_ih_l0"].abs().max()) == 0.0
                    and float(estado["recurrente.bias_hh_l0"].abs().max()) == 0.0
                    and abs(float(estado["recurrente.weight_ih_l0"].std())
                            - config.DESVIACION_ENTRADA_IRNN)
                    <= receta_irnn.TOLERANCIA_DESVIACION
                    * config.DESVIACION_ENTRADA_IRNN)
                etiqueta = ("la 6 cumple la receta IRNN" if debe else
                            "control: la 1 no cumple la receta IRNN")
                anotar(etiqueta, propiedades == debe, donde_caso)

    # El paso de la GRU escrito en `inspeccion` contra la capa de PyTorch, con
    # la variante equivocada como control. Va una vez y no por caso: lo que se
    # comprueba es una fórmula, no una construcción.
    perilla_gru, semilla_gru = max(PERILLAS), SEMILLAS[0]
    par = entrenamiento.crear_par(PROBLEMA, perilla_gru, config.MODULO_CELDA,
                                  semilla_gru, epocas=1,
                                  dispositivo=config.DISPOSITIVO_CPU)
    muestra = par.datos_problema.entrada_prueba[0]
    red_gru = construir_celda(CELDAS[1], semilla_gru, perilla_gru,
                              config.DISPOSITIVO_CPU)
    error, error_control = _reproduce_la_capa(red_gru, muestra)
    anotar("las compuertas de la GRU reproducen la capa de PyTorch",
           error <= 1e-6, f"{error:.2e}")
    anotar("control: con el sesgo del reinicio fuera, no la reproducen",
           error_control > 1e-6, f"{error_control:.2e}")

    # El recorte: actúa en la 6 y no se llama en las demás. Una época basta, y
    # es lo único de estas comprobaciones que entrena.
    #
    # Qué configuración recorta se decide por su número y no por el campo
    # `recorta` de la receta, que es justo lo que podría estar mal: preguntando
    # por el campo, una receta con el recorte apagado se iría por la rama del
    # control y la comprobación no llegaría a ejecutarse.
    for celda in CELDAS:
        debe_recortar = celda.numero == 6
        anotar("solo la 6 lleva recorte en su receta",
               celda.recorta == debe_recortar, f"#{celda.numero}")
        par, estado = par_de_una_red(celda, PERILLAS[0], SEMILLAS[0], 1,
                                     dispositivo)
        with contar_recortes() as contador:
            entrenamiento.avanzar_epoca(par)
        if debe_recortar:
            anotar("el recorte actúa en al menos un lote de la 6",
                   contador.recortados >= 1,
                   f"{contador.recortados} de {contador.llamadas} lotes")
        else:
            anotar("control: en las que no recortan no se llama al recorte",
                   contador.llamadas == 0,
                   f"#{celda.numero}: {contador.llamadas} llamadas")

    lineas.append("")
    lineas.append("=" * 78)
    lineas.append("COMPROBACIONES DE CONSTRUCCIÓN")
    lineas.append(f"  seis configuraciones × T {PERILLAS} × semillas "
                  f"{SEMILLAS}")
    lineas.append("=" * 78)
    for nombre in sorted(pasadas):
        malas = sum(1 for f in fallos if f.startswith(nombre + ":"))
        marca = "✓" if malas == 0 else "✗"
        lineas.append(f"  {marca} {nombre}: {pasadas[nombre] - malas} de "
                      f"{pasadas[nombre]}")
    for fallo in fallos[:20]:
        lineas.append(f"      FALLO {fallo}")
    return not fallos


# ── Una corrida ─────────────────────────────────────────────────────────────

def aprendio(perdidas) -> int:
    """La primera época en que la pérdida de prueba baja del umbral, o None. Es
    el criterio de D60, el mismo del resumen del programa, y las épocas se
    cuentan desde uno."""
    for indice, valor in enumerate(perdidas):
        if valor < config.UMBRAL_APRENDE:
            return indice + 1
    return None


def _red_en_la_cpu(estado, indice: int) -> modelos.RedRecurrente:
    """La red reconstruida en la CPU a partir de una de sus copias de pesos. La
    sonda y las compuertas van en la CPU aunque el entrenamiento vaya en la GPU,
    como en el programa (D19)."""
    copia = {nombre: tensor.to(config.DISPOSITIVO_CPU)
             for nombre, tensor in estado.copias[indice].items()}
    with lstm_de_64_unidades():
        return sonda.reconstruir(PROBLEMA, estado.red.tipo, copia)


def _epoca_de_la_copia(estado, indice: int) -> int:
    """De qué época son los pesos de una copia. La copia 0 es la de antes de
    entrenar y la última es la de la última época válida, porque de la época en
    que una red diverge no se guarda copia (D12)."""
    return indice if indice >= 0 else len(estado.copias) + indice


def factores_por_paso(par, estado, indice: int) -> dict:
    """Los factores por paso de una copia de los pesos: respecto a h_t siempre y
    respecto a c_t en la LSTM, donde la sonda da la derivada total (D16).

    El factor es 10 elevado a menos la pendiente del ajuste de log10 g_t contra
    t (D44), con la norma en doble precisión (D79) sobre el lote de sonda
    (D14)."""
    entrada, objetivo = sonda.lote_de_sonda(par.datos_problema, PROBLEMA)
    red = _red_en_la_cpu(estado, indice)
    medido = sonda.calcular(red, entrada.to(config.DISPOSITIVO_CPU),
                            objetivo.to(config.DISPOSITIVO_CPU), PROBLEMA)
    salida = {"epoca": _epoca_de_la_copia(estado, indice)}
    for clave in ("h", "c"):
        serie = medido[clave]
        if serie is None:
            salida[clave] = None
            continue
        valores = serie.tolist()
        ajuste = visual.factor_por_paso(valores)
        salida[clave] = {
            "factor": None if ajuste is None else ajuste[0],
            "desde": None if ajuste is None else ajuste[1],
            "hasta": None if ajuste is None else ajuste[2],
            "ceros": sum(1 for v in valores if v == 0.0),
        }
    return salida


def conservacion(par, estado, indice: int) -> dict:
    """La compuerta que conserva el estado, con los pesos de una copia: su media
    sobre el lote de sonda, todos los pasos y todas las unidades, y cuántas
    unidades la tienen por encima del umbral de media.

    La media por unidad se saca primero y la global después, promediándola: así
    las dos salen de la misma cuenta y la global no puede discrepar de las
    unidades que se cuentan. El cálculo de las compuertas sale de
    `inspeccion.py`, que es donde vive, y esa función trabaja con una muestra a
    la vez, así que el lote se recorre muestra por muestra."""
    red = _red_en_la_cpu(estado, indice)
    entrada, _ = sonda.lote_de_sonda(par.datos_problema, PROBLEMA)
    suma = torch.zeros(red.unidades, dtype=torch.float64)
    valores_por_unidad = 0
    for muestra in entrada.to(config.DISPOSITIVO_CPU):
        if red.tipo == modelos.TIPO_GRU:
            puerta = inspeccion.compuertas_gru(red, muestra)["actualizacion"]
        else:
            puerta = inspeccion.compuertas_lstm(red, muestra)["olvido"]
        suma += puerta.double().sum(dim=0)
        valores_por_unidad += puerta.shape[0]
    por_unidad = suma / valores_por_unidad
    return {"epoca": _epoca_de_la_copia(estado, indice),
            "media": float(por_unidad.mean()),
            "unidades_conservan": int((por_unidad > UMBRAL_CONSERVA).sum())}


def corrida(celda: Celda, perilla: int, semilla: int, epocas: int,
            dispositivo: str) -> dict:
    """Entrena una configuración y devuelve lo que se anota de ella."""
    par, estado = par_de_una_red(celda, perilla, semilla, epocas, dispositivo)
    inicio = time.perf_counter()

    factores_cero = factores_por_paso(par, estado, 0)
    conservacion_cero = (conservacion(par, estado, 0)
                         if celda.tiene_conservacion else None)

    with contar_recortes() as contador:
        while not entrenamiento.terminado(par):
            entrenamiento.avanzar_epoca(par)

    divergio = estado.estado == config.ESTADO_DIVERGENTE
    perdidas = [h["perdida_prueba"] for h in estado.historial]
    return {
        "perdidas": perdidas,
        "perdidas_entrenamiento": [h["perdida_entrenamiento"]
                                   for h in estado.historial],
        "aprendio": aprendio(perdidas),
        "divergio": divergio,
        "motivo": estado.motivo,
        "epoca_divergencia": len(estado.historial) if divergio else None,
        "parametros": modelos.contar_parametros(estado.red),
        "factores_epoca_cero": factores_cero,
        "factores_ultima": factores_por_paso(par, estado, -1),
        "conservacion_epoca_cero": conservacion_cero,
        "conservacion_ultima": (conservacion(par, estado, -1)
                                if celda.tiene_conservacion else None),
        "lotes_recortados": contador.recortados,
        "llamadas_al_recorte": contador.llamadas,
        "segundos": time.perf_counter() - inicio,
    }


def todas_las_corridas(crudo: dict, epocas: int, dispositivo: str) -> None:
    """Las 90 corridas, salteando las que ya están en lo crudo."""
    for perilla in PERILLAS:
        for celda in CELDAS:
            for semilla in SEMILLAS:
                clave = f"{celda.numero}/T{perilla}/s{semilla}/{dispositivo}"
                if clave in crudo:
                    continue
                reloj = time.perf_counter()
                crudo[clave] = corrida(celda, perilla, semilla, epocas,
                                       dispositivo)
                guardar_crudo(crudo)
                print(f"  {clave}: {time.perf_counter() - reloj:.0f} s",
                      flush=True)


# ── Las tablas ──────────────────────────────────────────────────────────────

def _mediana(valores):
    return statistics.median(valores) if valores else None


def _celda_tabla(valor, ancho: int, decimales: int, prefijo: str = "") -> str:
    """Un número en su columna, o el guion de los números que no hay, con el
    mismo ancho: con un guion sin rellenar, las columnas de la fila se corren y
    la tabla deja de leerse por columnas."""
    if valor is None:
        return "—".rjust(ancho)
    return (prefijo + format(valor, f".{decimales}f")).rjust(ancho)


ANCHO_NOMBRE = 30


def _cabecera(columnas) -> str:
    """La cabecera de una tabla, con los mismos anchos con que se escriben sus
    filas. Se construye y no se teclea para que un rótulo no pueda quedar sobre
    otra columna: una columna mal rotulada no es un adorno, es un número leído
    como lo que no es."""
    return ("  #  " + "configuración".ljust(ANCHO_NOMBRE)
            + "".join(titulo.rjust(ancho) for titulo, ancho in columnas))


def _casos(crudo: dict, numero: int, perilla: int, dispositivo: str) -> list:
    presentes = [crudo.get(f"{numero}/T{perilla}/s{s}/{dispositivo}")
                 for s in SEMILLAS]
    return [c for c in presentes if c is not None]


def _factores(casos: list, cual: str, clave: str) -> list:
    """Los factores por paso que hay, de h o de c, en un momento."""
    salida = []
    for caso in casos:
        parte = caso[cual].get(clave)
        if parte is not None and parte["factor"] is not None:
            salida.append(parte["factor"])
    return salida


def tabla_celdas(lineas: list) -> None:
    lineas.append("")
    lineas.append("LAS SEIS CONFIGURACIONES")
    lineas.append(f"  todas de {UNIDADES} unidades, con la capa de salida de la "
                  f"base y Adam con tasa {config.TASA_ADAM}")
    for celda in CELDAS:
        cola = "  (la base)" if celda.numero == 1 else ""
        lineas.append(f"  {celda.numero}  {celda.nombre}{cola}")


def tabla_de_perilla(crudo: dict, perilla: int, epocas: int, dispositivo: str,
                     lineas: list) -> None:
    """La tabla de esta T, en dos bloques de columnas con las mismas filas: lo
    que la red aprendió y lo que se le midió dentro. Partida porque las once
    columnas juntas no se leen en una línea."""
    lineas.append("")
    lineas.append("=" * 100)
    lineas.append(f"SUMA · T = {perilla} · {epocas} épocas · semillas "
                  f"{', '.join(str(s) for s in SEMILLAS)} · {dispositivo}")
    lineas.append(f"  aprende = la pérdida de prueba baja de "
                  f"{config.UMBRAL_APRENDE} en alguna época (D60)")
    lineas.append("  medianas sobre las cinco semillas; la de la época de "
                  "aprendizaje, sobre las que aprendieron")
    lineas.append("=" * 100)
    lineas.append(_cabecera((("aprenden", 9), ("época", 7), ("divergen", 10),
                             ("pérdida", 12), ("recortados", 11),
                             ("segundos", 10))))

    notas = []
    for celda in CELDAS:
        casos = _casos(crudo, celda.numero, perilla, dispositivo)
        if not casos:
            continue
        aprendieron = [c["aprendio"] for c in casos if c["aprendio"] is not None]
        finales = [c["perdidas"][-1] for c in casos if c["perdidas"]]
        finitas = [v for v in finales if v == v and abs(v) != float("inf")]
        marca = "" if len(finitas) == len(finales) else "*"
        if marca:
            notas.append(f"  * configuración {celda.numero}: "
                         f"{len(finales) - len(finitas)} de {len(finales)} "
                         f"acabaron con pérdida de prueba no finita; la mediana "
                         f"es de las demás")
        recortados = [c["lotes_recortados"] for c in casos]
        lineas.append(
            f"  {celda.numero}  {celda.nombre:<{ANCHO_NOMBRE}s}"
            f"{f'{len(aprendieron)} de {len(casos)}':>9s}"
            f"{_celda_tabla(_mediana(aprendieron), 7, 0)}"
            f"{sum(1 for c in casos if c['divergio']):>10d}"
            f"{_celda_tabla(_mediana(finitas), 11, 5)}{marca:<1s}"
            f"{_celda_tabla(_mediana(recortados), 11, 0)}"
            f"{_celda_tabla(_mediana([c['segundos'] for c in casos]), 10, 1)}")
    lineas.extend(notas)

    lineas.append("")
    lineas.append("  el gradiente y la compuerta que conserva el estado: f en "
                  "la LSTM, z en la GRU")
    lineas.append("  f/z = su media sobre el lote de sonda, todos los pasos y "
                  "todas las unidades")
    lineas.append("  ×paso = factor por el que se multiplica la señal de error "
                  "en cada paso hacia atrás (D44)")
    lineas.append(f"  conservan = unidades de {UNIDADES} con la compuerta por "
                  f"encima de {UMBRAL_CONSERVA} de media, en la última época")
    lineas.append(_cabecera((("×h ép.0", 9), ("×h últ.", 10),
                             ("×c ép.0", 10), ("×c últ.", 11),
                             ("f/z ép.0", 11), ("f/z últ.", 10),
                             ("conservan", 11), ("(ép.)", 7))))
    for celda in CELDAS:
        casos = _casos(crudo, celda.numero, perilla, dispositivo)
        if not casos:
            continue
        medias_cero = [c["conservacion_epoca_cero"]["media"] for c in casos
                       if c["conservacion_epoca_cero"] is not None]
        medias_ultima = [c["conservacion_ultima"]["media"] for c in casos
                         if c["conservacion_ultima"] is not None]
        conservan = [c["conservacion_ultima"]["unidades_conservan"]
                     for c in casos if c["conservacion_ultima"] is not None]
        lineas.append(
            f"  {celda.numero}  {celda.nombre:<{ANCHO_NOMBRE}s}"
            f"{_celda_tabla(_mediana(_factores(casos, 'factores_epoca_cero', 'h')), 9, 4, '×')}"
            f"{_celda_tabla(_mediana(_factores(casos, 'factores_ultima', 'h')), 10, 4, '×')}"
            f"{_celda_tabla(_mediana(_factores(casos, 'factores_epoca_cero', 'c')), 10, 4, '×')}"
            f"{_celda_tabla(_mediana(_factores(casos, 'factores_ultima', 'c')), 11, 4, '×')}"
            f"{_celda_tabla(_mediana(medias_cero), 11, 4)}"
            f"{_celda_tabla(_mediana(medias_ultima), 10, 4)}"
            f"{_celda_tabla(_mediana(conservan), 11, 0)}"
            f"{_celda_tabla(_mediana([c['factores_ultima']['epoca'] for c in casos]), 7, 0)}")

    divergencias = []
    for celda in CELDAS:
        for s in SEMILLAS:
            caso = crudo.get(f"{celda.numero}/T{perilla}/s{s}/{dispositivo}")
            if caso and caso["divergio"]:
                divergencias.append(
                    f"  #{celda.numero} semilla {s}: época "
                    f"{caso['epoca_divergencia']}, {caso['motivo']}")
    if divergencias:
        lineas.append("")
        lineas.append("  divergencias, una por una (criterio de D56)")
        lineas.extend(divergencias)


def tabla_controles(crudo: dict, dispositivo: str, lineas: list) -> bool:
    """Los controles de la corrida: la base aprende T=10 en las cinco semillas y
    no aprende T=100 en más de una, y el recorte solo actúa donde debe.

    Si la base no se comporta como en el barrido de la suma, lo que las tablas
    digan de las otras cinco configuraciones no se puede leer, porque no se
    sabría si la diferencia es de la celda o del montaje."""
    def cuantas_aprenden(perilla: int):
        casos = _casos(crudo, 1, perilla, dispositivo)
        return (sum(1 for c in casos if c["aprendio"] is not None), len(casos))

    diez, n_diez = cuantas_aprenden(10)
    cien, n_cien = cuantas_aprenden(100)
    bien_diez = n_diez == len(SEMILLAS) and diez == len(SEMILLAS)
    bien_cien = n_cien == len(SEMILLAS) and cien <= 1

    # Solo las corridas del dispositivo del que son las tablas: lo crudo puede
    # llevar las de los dos y el control sería de una mezcla.
    propias = {clave: caso for clave, caso in crudo.items()
               if clave.endswith(f"/{dispositivo}")}
    sin_recorte = [clave for clave, caso in propias.items()
                   if not clave.startswith("6/") and caso["llamadas_al_recorte"]]
    con_recorte = [caso["lotes_recortados"] for clave, caso in propias.items()
                   if clave.startswith("6/")]
    bien_recorte = not sin_recorte and con_recorte and min(con_recorte) >= 1

    lineas.append("")
    lineas.append("=" * 78)
    lineas.append("CONTROLES DE LA CORRIDA")
    lineas.append("=" * 78)
    lineas.append(f"  {'✓' if bien_diez else '✗'} la base aprende T=10 en las "
                  f"cinco semillas: {diez} de {n_diez}")
    lineas.append(f"  {'✓' if bien_cien else '✗'} la base no aprende T=100 en "
                  f"más de una: {cien} de {n_cien}")
    lineas.append(f"  {'✓' if bien_recorte else '✗'} el recorte actúa en las "
                  f"{len(con_recorte)} corridas de la 6 y en ninguna otra: "
                  f"{min(con_recorte) if con_recorte else 0} lotes en la que "
                  f"menos, {len(sin_recorte)} corridas ajenas con recorte")
    return bien_diez and bien_cien and bien_recorte


def tabla_tiempo(crudo: dict, lineas: list) -> None:
    segundos = [c["segundos"] for c in crudo.values() if "segundos" in c]
    if not segundos:
        return
    parametros = sorted({(c["parametros"]) for c in crudo.values()
                         if "parametros" in c})
    lineas.append("")
    lineas.append(f"TIEMPO — {len(segundos)} corridas, "
                  f"{sum(segundos) / 60:.1f} minutos en total, mediana "
                  f"{statistics.median(segundos):.1f} s por corrida")
    lineas.append(f"PARÁMETROS — los totales que aparecen: "
                  f"{', '.join(str(p) for p in parametros)}")


# ── Arranque ────────────────────────────────────────────────────────────────

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dispositivo", default=config.DISPOSITIVO_GPU,
                   choices=(config.DISPOSITIVO_GPU, config.DISPOSITIVO_CPU))
    p.add_argument("--solo-tablas", action="store_true")
    args = p.parse_args()

    epocas = config.EPOCAS[PROBLEMA]
    lineas = [f"celdas_suma — redondeo de subnormales: "
              f"{'aceptado' if REDONDEO_ACEPTADO else 'NO ACEPTADO'}"]

    crudo = cargar_crudo()
    if not args.solo_tablas:
        if not comprobar_construccion(args.dispositivo, lineas):
            print("\n".join(lineas))
            print("\nLa construcción no pasa: no se entrena nada.")
            return 1
        print("\n".join(lineas), flush=True)
        todas_las_corridas(crudo, epocas, args.dispositivo)

    tabla_celdas(lineas)
    for perilla in PERILLAS:
        tabla_de_perilla(crudo, perilla, epocas, args.dispositivo, lineas)
    controles = tabla_controles(crudo, args.dispositivo, lineas)
    tabla_tiempo(crudo, lineas)

    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_TABLAS.write_text("\n".join(lineas) + "\n")
    print("\n".join(lineas))
    print(f"\nTablas en {RUTA_TABLAS}")
    return 0 if controles else 1


if __name__ == "__main__":
    sys.exit(main())
