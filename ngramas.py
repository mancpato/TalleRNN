"""ngramas.py — TalleRNN

Los atajos de n-gramas del texto: modelos de 1 a 5 caracteres que estiman
p(siguiente | los n - 1 caracteres anteriores) con las cuentas del tramo de
entrenamiento y un suavizado de sumar alfa a cada cuenta. Es el cálculo que dice
cuándo una red del texto "aprendió" (el atajo de 3 caracteres de su T) y el que
mide `experimentos/atajo_texto.py`, que lo importa y lo comprueba por otra ruta.
Vive aquí y solo aquí, y no importa `dearpygui`.

Se evalúa en las mismas posiciones y con el mismo contexto que ve la red, es
decir, en los T caracteres que cada ventana de prueba predice, usando solo los
de su propia ventana (`datos.DatosTexto.entrada_prueba`). En los primeros pasos
de la ventana no hay n - 1 caracteres de contexto, y ahí se usa el modelo de
menor orden que sí cabe, con su propio alfa: la red tampoco tiene más.

El alfa de cada orden se elige sin mirar la prueba: se ajusta con el primer 90 %
del tramo de entrenamiento y se evalúa en el 10 % final, para cada alfa de
`ALFAS`, y se queda el que da menos bits; con ese alfa se reajusta con el tramo
de entrenamiento entero.

El alfa y las cuentas dependen solo del tramo de entrenamiento, que es el mismo
para todo T y toda semilla, así que se guardan (`_CACHE`) y cambiar de T solo
cuesta evaluar la prueba. Las tablas son dispersas porque una densa de 92^5
celdas no cabe en memoria.
"""

import numpy as np

ALFAS = tuple(10.0 ** k for k in range(-4, 2)) + (0.05, 0.5)
FRACCION_VALIDACION = 0.10


# Los modelos y los alfas de cada conjunto de órdenes, por tramo de entrenamiento.
_CACHE: dict = {}


def _preparar(entrenamiento: np.ndarray, ordenes: tuple, tamanio: int) -> tuple:
    """Los alfas y los modelos de `ordenes` para un tramo de entrenamiento, de la
    caché si ya se calcularon. La clave identifica el tramo por su largo, su suma
    y sus extremos."""
    clave = (len(entrenamiento), int(entrenamiento.sum()),
             int(entrenamiento[0]), int(entrenamiento[-1]), tamanio)
    for o in ordenes:
        if (clave, o) not in _CACHE:
            _CACHE[(clave, o)] = (elegir_alfa(entrenamiento, o, tamanio),
                                  Modelo(entrenamiento, o, tamanio))
    return ({o: _CACHE[(clave, o)][0] for o in ordenes},
            {o: _CACHE[(clave, o)][1] for o in ordenes})


class Modelo:
    """Las cuentas de un modelo de `orden` caracteres, guardadas solo donde hay
    algo: el índice de cada par (contexto, siguiente) visto y el de cada
    contexto visto, con su cuenta. Una tabla densa de 92^5 celdas no cabe en
    memoria, y con dispersa los órdenes 1 a 3 dan lo mismo que con densa.

    El índice de un contexto de orden - 1 caracteres es el número en base
    `tamanio` que forman, y el del par es ese número por `tamanio` más el
    siguiente; 92^5 cabe en un entero de 64 bits."""

    def __init__(self, flujo: np.ndarray, orden: int, tamanio: int):
        self.orden, self.tamanio = orden, tamanio
        n = len(flujo) - orden + 1
        contexto = np.zeros(n, dtype=np.int64)
        for k in range(orden - 1):
            contexto = contexto * tamanio + flujo[k: k + n]
        pares = contexto * tamanio + flujo[orden - 1:]
        self.pares, self.cuenta_par = np.unique(pares, return_counts=True)
        self.contextos, self.cuenta_ctx = np.unique(contexto, return_counts=True)

    @staticmethod
    def _buscar(claves, cuentas, consulta):
        i = np.minimum(np.searchsorted(claves, consulta), len(claves) - 1)
        return np.where(claves[i] == consulta, cuentas[i], 0).astype(np.float64)

    def log2_prob(self, contexto: np.ndarray, siguiente: np.ndarray,
                  alfa: float) -> np.ndarray:
        """log2 de p(siguiente | contexto) con el suavizado de sumar alfa a cada
        una de las `tamanio` cuentas del contexto."""
        c = self._buscar(self.pares, self.cuenta_par,
                         contexto * self.tamanio + siguiente)
        total = self._buscar(self.contextos, self.cuenta_ctx, contexto)
        return np.log2((c + alfa) / (total + alfa * self.tamanio))


def _bits_en_flujo(modelo: Modelo, flujo: np.ndarray, alfa: float,
                   desde: int) -> float:
    """Bits por carácter de un modelo sobre las posiciones `desde` en adelante de
    un flujo continuo, con el contexto que da el propio flujo."""
    orden, tamanio = modelo.orden, modelo.tamanio
    posiciones = np.arange(max(desde, orden - 1), len(flujo))
    contexto = np.zeros(len(posiciones), dtype=np.int64)
    for k in range(orden - 1, 0, -1):
        contexto = contexto * tamanio + flujo[posiciones - k]
    return float(-modelo.log2_prob(contexto, flujo[posiciones], alfa).mean())


def elegir_alfa(entrenamiento: np.ndarray, orden: int, tamanio: int) -> float:
    """El alfa de un orden, por validación en la parte final del tramo de
    entrenamiento y nunca en la prueba."""
    corte = int(len(entrenamiento) * (1.0 - FRACCION_VALIDACION))
    modelo = Modelo(entrenamiento[:corte], orden, tamanio)
    mejor, elegido = None, None
    for alfa in ALFAS:
        bits = _bits_en_flujo(modelo, entrenamiento, alfa, corte)
        if mejor is None or bits < mejor:
            mejor, elegido = bits, alfa
    return elegido


def ventanas_de_prueba(d) -> np.ndarray:
    """Las ventanas de prueba con sus T + 1 caracteres, una por fila."""
    return np.concatenate(
        (d.entrada_prueba.cpu().numpy()[:, :1],
         d.objetivo_prueba.cpu().numpy()), axis=1).astype(np.int64)


def bits_deventanas_de_prueba(modelos: dict, alfas: dict, ventanas: np.ndarray,
                     orden: int, tamanio: int) -> float:
    """Bits por carácter del modelo de `orden` sobre las ventanas de prueba. En
    los pasos donde no cabe el contexto se usa el modelo de menor orden que
    cabe, cada uno con su alfa (`alfas[orden]`)."""
    total = 0.0
    for paso in range(ventanas.shape[1] - 1):
        # El objetivo del paso es ventanas[:, paso + 1] y su contexto,
        # ventanas[:, : paso + 1]: cabe un modelo de a lo sumo paso + 2.
        efectivo = min(orden, paso + 2)
        contexto = np.zeros(len(ventanas), dtype=np.int64)
        for k in range(efectivo - 1, 0, -1):
            contexto = contexto * tamanio + ventanas[:, paso + 1 - k]
        total += -modelos[efectivo].log2_prob(
            contexto, ventanas[:, paso + 1], alfas[efectivo]).sum()
    return total / ventanas[:, 1:].size


def atajos(d, tamanio: int, ordenes=(1, 2, 3)) -> dict:
    """Los atajos medidos sobre la prueba de un `DatosTexto`: {orden:
    {"bits": ..., "alfa": ...}}."""
    entrenamiento = d.corpus_entrenamiento.cpu().numpy().astype(np.int64)
    ventanas = ventanas_de_prueba(d)
    alfas, modelos = _preparar(entrenamiento, tuple(range(1, max(ordenes) + 1)),
                               tamanio)
    return {o: {"bits": bits_deventanas_de_prueba(modelos, alfas, ventanas, o, tamanio),
                "alfa": alfas[o]} for o in ordenes}


def atajo_de_tres(d) -> float:
    """El atajo de 3 caracteres de un `DatosTexto`, en bits por carácter: el
    umbral de "aprendió" del texto."""
    return atajos(d, len(d.vocabulario), (3,))[3]["bits"]
