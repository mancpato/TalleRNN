"""
experimentos/verificar_memoria.py — TalleRNN
Arnés de la matriz de memoria: comprueba que lo que `memoria.py` calcula es la
norma de la jacobiana que dice ser, en las tres celdas —RNN simple, GRU y
LSTM— y en los dos estados de la LSTM, el oculto y la celda.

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
entrada, y lo que se comprueba es la fórmula, no el tamaño. No se usa ReLU
porque con el codo en cero las diferencias centradas promedian dos derivadas
distintas en las unidades cuyo estado es del orden de la perturbación.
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
                                    canales=None) -> torch.Tensor:
    """La referencia: la misma matriz con diferencias centradas, perturbando una
    componente de una entrada a la vez.

    `canales` es el mismo subconjunto que recibe `matriz_de_memoria`, y por
    omisión son todas."""
    pasos, dimension = entrada.shape
    elegidos = (range(dimension) if canales is None
                else sorted({int(c) for c in canales}))
    base = entrada.unsqueeze(0)
    matriz = torch.zeros(pasos, pasos, dtype=torch.float64)
    for s in range(pasos):
        for j in elegidos:
            mas, menos = base.clone(), base.clone()
            mas[0, s, j] += EPSILON
            menos[0, s, j] -= EPSILON
            derivada = (estados(mas) - estados(menos)) / (2 * EPSILON)
            # derivada es (T, unidades): la columna j de la jacobiana de cada t.
            matriz[:, s] += derivada.double().pow(2).sum(dim=1)
    return matriz.sqrt()


def _error_relativo(medida: torch.Tensor, referencia: torch.Tensor) -> float:
    """El peor error relativo sobre el triángulo que la matriz sí mide y por
    encima del piso. Las entradas diminutas quedan fuera porque ahí la
    diferencia finita es casi todo redondeo."""
    pasos = referencia.shape[0]
    indices = torch.tril(torch.ones(pasos, pasos, dtype=torch.bool))
    cuenta = indices & (referencia > PISO_COMPARACION)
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


def verificar_celda(tipo: str, cual: str) -> bool:
    """Compara la matriz de una celda y un estado contra las diferencias
    finitas, con sus controles negativos."""
    nombre = f"{tipo}, estado {cual}"
    print(f"\n{nombre}: {UNIDADES} unidades, T={PASOS}, doble precisión")
    torch.manual_seed(SEMILLA)
    red = modelos.RedRecurrente(tipo, CANALES, UNIDADES, 1).double()
    red.train()
    entrada = torch.randn(PASOS, CANALES, dtype=torch.float64)
    estados = _referencia_de_estados(red, cual)
    piso = FACTOR_CONTROL * TOLERANCIA

    bien = True
    for etiqueta, canales in (("vector completo", None),
                              (f"canal {CANAL_SOLO} solo", (CANAL_SOLO,))):
        medida = _matriz(red, cual, entrada, canales)
        referencia = _matriz_por_diferencias_finitas(estados, entrada, canales)
        error = _error_relativo(medida, referencia)
        bien &= _linea(f"{etiqueta}: coincide con las diferencias finitas",
                       error < TOLERANCIA,
                       f"peor error relativo {error:.3e}, tolerancia "
                       f"{TOLERANCIA:g}")

        # Control negativo: la misma matriz con las columnas corridas un paso.
        control = _error_relativo(torch.roll(medida, shifts=1, dims=1),
                                  referencia)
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
    cruzado = _error_relativo(
        _matriz(red, cual, entrada, (CANAL_SOLO,)),
        _matriz_por_diferencias_finitas(estados, entrada, None))
    bien &= _linea(
        "control negativo: el canal solo contra la referencia del completo",
        cruzado > piso, f"error {cruzado:.3e}, más de {piso:g}")

    # Y en la LSTM, el otro estado contra esta referencia: sin él, un
    # `estados_de` que devolviera siempre el oculto pasaría las dos.
    if cual == "c":
        otro = _error_relativo(
            _matriz(red, "h", entrada, None),
            _matriz_por_diferencias_finitas(estados, entrada, None))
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
    for tipo in (modelos.TIPO_RNN, modelos.TIPO_GRU, modelos.TIPO_LSTM):
        for cual in memoria.estados_de_una_red(
                modelos.RedRecurrente(tipo, CANALES, UNIDADES, 1)):
            bien &= verificar_celda(tipo, cual)
    print("\n" + "=" * 72)
    print("MATRIZ DE MEMORIA: " + ("todo pasa" if bien else "HAY FALLAS"))
    print("=" * 72)
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
