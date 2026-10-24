"""
experimentos/verificar_memoria.py — TalleRNN
Arnés de la matriz de memoria: comprueba que lo que `memoria.py` calcula es la
norma de la jacobiana que dice ser, en las tres celdas —RNN simple, GRU y
LSTM—, en los dos estados de la LSTM —el oculto y la celda— y en las dos
activaciones de la RNN simple, que son las dos redes del módulo Activación.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/verificar_memoria.py

Por qué existe este archivo. La comprobación vivía en
`experimentos/memoria.py`, el arnés de medición que decidió la vista, y se
quedó sin correr cuando el par de redes pasó a ser el enjambre. La GRU entró al
programa sin pasar nunca por ella, aunque el hilo visual ya le dibuja su matriz.
Aquí vuelve, cubriendo las tres celdas.

Es un fallo silencioso de los caros: una matriz mal calculada sale igual de
plausible —una banda que se apaga con la distancia y un triángulo vacío— y la
vista es la única que separa olvidar por distancia de no saber qué guardar
(D25). No hay forma de verla mal mirando la pantalla.

Las dos rutas son independientes de verdad. La que se comprueba llama la capa
paso a paso y deriva con autodiferenciación, pidiendo la jacobiana de cada
estado respecto a la secuencia entera. La referencia llama a la capa de otra
manera —la secuencia completa de una vez para el estado oculto, y paso a paso
pidiéndole el estado a la propia capa para la celda de la LSTM— y deriva con
diferencias centradas. Ninguna de las dos usa nada de la otra.

Los controles negativos, uno por pregunta:

- la misma matriz con las columnas corridas un paso, que es la hipótesis de que
  la dependencia está desplazada: la comparación tiene que rechazarla;
- la matriz de un solo canal de la entrada contra la referencia del vector
  completo: sin él, una función que ignorara el argumento `canales` y midiera
  siempre el vector completo pasaría;
- en la LSTM, la matriz del estado oculto contra la referencia de la celda: sin
  él, un `estados_de` que devolviera siempre el oculto pasaría las dos.

El tamaño es pequeño a propósito —cuatro unidades y seis pasos, en doble
precisión—: la referencia cuesta dos pasadas por cada componente de cada
entrada, y lo que se comprueba es la fórmula, no el tamaño.

Con ReLU la referencia no vale en todas partes, y por eso la calcula sabiendo
qué activación lleva la red. La función tiene un codo en cero: si al perturbar
una entrada alguna unidad de algún paso pasa de apagada a encendida, las dos
evaluaciones de la diferencia centrada caen en ramas distintas y lo que sale es
el promedio de dos derivadas que no son la misma. No es un error de lo que se
comprueba —ahí la derivada no existe—, así que esas entradas de la matriz
quedan fuera de la comparación, contadas y reportadas. Con tanh y con las dos
celdas de compuertas no se excluye ninguna: son funciones suaves.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import memoria
import modelos

SEMILLA = 0

# Criterio fijado antes de correrlo: el error relativo máximo entre las dos
# rutas, sobre las entradas con s <= t y valor por encima del piso, queda por
# debajo de la tolerancia; y cada control negativo la supera por más de cien
# veces. En doble precisión y con diferencias centradas, el error de
# truncamiento de la referencia es del orden de 1e-12, así que la tolerancia no
# está ajustada a lo que salió.
UNIDADES = 4
PASOS = 6
CANALES = 2
CANAL_SOLO = 0
EPSILON = 1e-6
TOLERANCIA = 1e-6
PISO_COMPARACION = 1e-8
FACTOR_CONTROL = 100.0


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    marca = "ok  " if veredicto else "FALLA"
    print(f"  [{marca}] {etiqueta}{(' — ' + detalle) if detalle else ''}")
    return veredicto


# ── La ruta de la referencia ────────────────────────────────────────────────

def _referencia_de_estados(red: modelos.RedRecurrente, cual: str):
    """La función que, dada una secuencia, devuelve sus estados por una ruta
    distinta de la que `memoria.estados_de` usa.

    Para el estado oculto se le pide a la capa la secuencia entera de una sola
    llamada: en las tres celdas, lo que la capa devuelve en cada paso es el
    estado oculto de ese paso. Para la celda de la LSTM eso no sirve —la capa
    solo devuelve la última—, así que se la llama paso a paso y se toma la celda
    del estado que ella misma entrega. Ninguna de las dos pasa por el paso
    escrito a mano de `sonda.paso_lstm`, que es lo que usa la ruta que se
    comprueba."""
    if cual == "h":
        def por_la_capa(x: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                salida, _ = red.recurrente(x)
            return salida[0]
        return por_la_capa

    if red.tipo != modelos.TIPO_LSTM:
        raise ValueError(f"solo la LSTM tiene celda; esta red es {red.tipo!r}")

    def por_la_capa_paso_a_paso(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            estado, celdas = None, []
            for t in range(x.shape[1]):
                _, estado = red.recurrente(x[:, t:t + 1, :], estado)
                celdas.append(estado[1][0, 0])
        return torch.stack(celdas)

    return por_la_capa_paso_a_paso


def _matriz_por_diferencias_finitas(estados, entrada: torch.Tensor,
                                    canales=None,
                                    hay_codo: bool = False) -> tuple:
    """La referencia: la misma matriz con diferencias centradas, perturbando una
    componente de una entrada a la vez. Devuelve (matriz, comparables).

    `canales` es el mismo subconjunto que recibe `matriz_de_memoria`, y por
    omisión son todas.

    `comparables` marca las entradas de la matriz en que la diferencia centrada
    es una referencia válida. Con ReLU no siempre lo es: si al perturbar la
    entrada del paso s alguna unidad del paso t cambia de signo, las dos
    evaluaciones caen en ramas distintas del codo y su promedio no es ninguna de
    las dos derivadas. La entrada (t, s) queda entonces fuera. Sin codo están
    todas dentro."""
    pasos, dimension = entrada.shape
    elegidos = (range(dimension) if canales is None
                else sorted({int(c) for c in canales}))
    base = entrada.unsqueeze(0)
    matriz = torch.zeros(pasos, pasos, dtype=torch.float64)
    comparables = torch.ones(pasos, pasos, dtype=torch.bool)
    for s in range(pasos):
        for j in elegidos:
            mas, menos = base.clone(), base.clone()
            mas[0, s, j] += EPSILON
            menos[0, s, j] -= EPSILON
            arriba, abajo = estados(mas), estados(menos)
            derivada = (arriba - abajo) / (2 * EPSILON)
            # derivada es (T, unidades): la columna j de la jacobiana de cada t.
            matriz[:, s] += derivada.double().pow(2).sum(dim=1)
            if hay_codo:
                cruza = ((arriba > 0) != (abajo > 0)).any(dim=1)
                comparables[:, s] &= ~cruza
    return matriz.sqrt(), comparables


def _error_relativo(medida: torch.Tensor, referencia: torch.Tensor,
                    comparables: torch.Tensor = None) -> float:
    """El peor error relativo sobre el triángulo que la matriz sí mide, por
    encima del piso y donde la referencia vale. Las entradas diminutas quedan
    fuera porque ahí la diferencia finita es casi todo redondeo, y las del codo
    de la ReLU porque ahí la derivada no existe."""
    pasos = referencia.shape[0]
    indices = torch.tril(torch.ones(pasos, pasos, dtype=torch.bool))
    cuenta = indices & (referencia > PISO_COMPARACION)
    if comparables is not None:
        cuenta = cuenta & comparables
    if not bool(cuenta.any()):
        raise ValueError("la referencia no tiene ninguna entrada por encima del "
                         "piso; la comparación no distinguiría nada")
    return float(((medida[cuenta] - referencia[cuenta]).abs()
                  / referencia[cuenta]).max())


# ── Una celda y un estado ───────────────────────────────────────────────────

def _matriz(red: modelos.RedRecurrente, cual: str, entrada: torch.Tensor,
            canales) -> torch.Tensor:
    """La matriz por la ruta del programa, que es la que se comprueba."""
    return memoria.matriz_de_memoria(memoria.estados_de(red, cual), entrada,
                                     red.unidades, canales)


def verificar_celda(tipo: str, cual: str,
                    activacion: str = modelos.ACTIVACION_TANH) -> bool:
    """Compara la matriz de una celda y un estado contra las diferencias
    finitas, con sus controles negativos.

    `activacion` solo la tiene la RNN simple. Con ReLU, las entradas de la
    matriz que el codo deja sin derivada quedan fuera de las comparaciones, y
    cuántas son se dice en la línea."""
    nombre = f"{tipo}, estado {cual}"
    if tipo == modelos.TIPO_RNN:
        nombre += f", {activacion}"
    print(f"\n{nombre}: {UNIDADES} unidades, T={PASOS}, doble precisión")
    torch.manual_seed(SEMILLA)
    red = modelos.RedRecurrente(tipo, CANALES, UNIDADES, 1,
                                activacion=activacion).double()
    red.train()
    entrada = torch.randn(PASOS, CANALES, dtype=torch.float64)
    estados = _referencia_de_estados(red, cual)
    piso = FACTOR_CONTROL * TOLERANCIA
    hay_codo = activacion == modelos.ACTIVACION_RELU

    bien = True
    for etiqueta, canales in (("vector completo", None),
                              (f"canal {CANAL_SOLO} solo", (CANAL_SOLO,))):
        medida = _matriz(red, cual, entrada, canales)
        referencia, comparables = _matriz_por_diferencias_finitas(
            estados, entrada, canales, hay_codo)
        error = _error_relativo(medida, referencia, comparables)
        fuera = int((~comparables).tril().sum())
        nota = (f"; {fuera} entradas fuera por el codo de la ReLU" if fuera
                else "")
        bien &= _linea(f"{etiqueta}: coincide con las diferencias finitas",
                       error < TOLERANCIA,
                       f"peor error relativo {error:.3e}, tolerancia "
                       f"{TOLERANCIA:g}{nota}")

        # Control negativo: la misma matriz con las columnas corridas un paso.
        control = _error_relativo(torch.roll(medida, shifts=1, dims=1),
                                  referencia, comparables)
        bien &= _linea(
            f"{etiqueta}: control negativo, con las columnas corridas no pasa",
            control > piso, f"error {control:.3e}, más de {piso:g}")

        # El triángulo s > t vale cero por construcción, no por medición.
        vacio = float(medida.triu(diagonal=1).abs().max())
        bien &= _linea(f"{etiqueta}: el triángulo s > t es exactamente cero",
                       vacio == 0.0, f"mayor valor {vacio:.1e}")

    # Control negativo del subconjunto: la matriz de un canal contra la
    # referencia del vector completo. Sin él, una función que ignorara
    # `canales` pasaría las dos comparaciones de arriba.
    referencia, comparables = _matriz_por_diferencias_finitas(
        estados, entrada, None, hay_codo)
    cruzado = _error_relativo(_matriz(red, cual, entrada, (CANAL_SOLO,)),
                              referencia, comparables)
    bien &= _linea(
        "control negativo: el canal solo contra la referencia del completo",
        cruzado > piso, f"error {cruzado:.3e}, más de {piso:g}")

    # Y en la LSTM, el otro estado contra esta referencia: sin él, un
    # `estados_de` que devolviera siempre el oculto pasaría las dos.
    if cual == "c":
        otro = _error_relativo(_matriz(red, "h", entrada, None), referencia,
                               comparables)
        bien &= _linea(
            "control negativo: el estado oculto contra la referencia de la "
            "celda", otro > piso, f"error {otro:.3e}, más de {piso:g}")
    return bien


def main() -> int:
    print("=" * 72)
    print("verificar_memoria.py — la matriz de memoria contra diferencias "
          "finitas")
    print("=" * 72)
    bien = True
    # La RNN simple va con sus dos activaciones, que son las dos redes del
    # módulo Activación; la GRU y la LSTM no eligen la suya.
    casos = ((modelos.TIPO_RNN, modelos.ACTIVACION_TANH),
             (modelos.TIPO_RNN, modelos.ACTIVACION_RELU),
             (modelos.TIPO_GRU, modelos.ACTIVACION_TANH),
             (modelos.TIPO_LSTM, modelos.ACTIVACION_TANH))
    for tipo, activacion in casos:
        for cual in memoria.estados_de_una_red(
                modelos.RedRecurrente(tipo, CANALES, UNIDADES, 1)):
            bien &= verificar_celda(tipo, cual, activacion)
    print("\n" + "=" * 72)
    print("MATRIZ DE MEMORIA: " + ("todo pasa" if bien else "HAY FALLAS"))
    print("=" * 72)
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
