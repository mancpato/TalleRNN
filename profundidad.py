"""
profundidad.py — TalleRNN
La sonda lineal de la profundidad de los paréntesis: una lectura lineal del
estado de la red que trata de recuperar cuántos paréntesis quedan abiertos en
cada paso, y su coeficiente R² (spec §5.2).

Para qué sirve. Los paréntesis obligan a contar, y contar es llevar un número en
el estado. Esta sonda pregunta si ese número está ahí y si se puede leer con una
operación lineal: si lo está, el R² es alto y la lectura sigue a la profundidad
real paso a paso; si la red se queda sin sitio donde ponerlo, la lectura se
aplana aunque la profundidad real siga subiendo. Eso es lo que se espera de una
unidad con tangente hiperbólica de la RNN simple, que satura, y lo que no se
espera de la celda de la LSTM, que acumula sin pasar por la tangente.

Una sola lectura por red, ajustada con todos los pasos juntos, y no una
regresión por paso (D149). Un contador es la misma lectura en todos los pasos:
si en el paso 40 la profundidad 3 se lee de una manera y en el paso 41 de otra,
lo que hay en el estado no es un contador. Ajustar paso por paso reescalaría
cada paso con su propio coeficiente y escondería justo la saturación que la
vista existe para mostrar.

El R² se mide en cadenas que no entraron en el ajuste. Con los mismos pasos con
que se ajustó, una lectura con tantos coeficientes como unidades puede salir
alta sin que haya ningún contador: lo que mediría es cuánto cabe de una nube de
puntos en un hiperplano de esa dimensión, no si la red cuenta.

Este módulo no entrena, no dibuja y no conoce la interfaz. Los estados se los
pide a `inspeccion.py`, que es donde está escrito cómo se recorre cada celda, y
la profundidad real a `datos.py`, que es donde se construyen las cadenas.
"""

import torch

import config
import datos
import inspeccion
import modelos


def _ajustar(estados: torch.Tensor, objetivo: torch.Tensor) -> torch.Tensor:
    """Los coeficientes de la lectura lineal, por mínimos cuadrados.

    `estados` es (muestras, T, unidades) y `objetivo` (muestras, T): todos los
    pasos de todas las cadenas se apilan como observaciones independientes, que
    es lo que quiere decir "una sola lectura para todos los pasos". Devuelve un
    vector de unidades + 1 componentes, la última el término constante.

    En doble precisión y con la pseudoinversa, no con la ecuación normal: las
    unidades de una red entrenada están correlacionadas entre sí —varias
    sostienen el mismo contador— y la matriz del sistema queda casi singular, de
    modo que resolverla por la ecuación normal da coeficientes enormes que se
    cancelan y una lectura que depende del redondeo. La pseudoinversa devuelve
    en ese caso la solución de norma mínima, que es estable."""
    x = estados.reshape(-1, estados.shape[-1]).to(torch.float64)
    y = objetivo.reshape(-1).to(torch.float64)
    if x.shape[0] <= x.shape[1]:
        raise RuntimeError(
            f"la lectura lineal necesita más pasos de ajuste que unidades: hay "
            f"{x.shape[0]} pasos para {x.shape[1]} unidades")
    unos = torch.ones((x.shape[0], 1), dtype=x.dtype)
    return torch.linalg.pinv(torch.cat((x, unos), dim=1)) @ y


def leer(estados: torch.Tensor, coeficientes: torch.Tensor) -> torch.Tensor:
    """Aplica la lectura a unos estados: (…, unidades) por los coeficientes más
    el término constante. Devuelve la profundidad leída, con la forma de
    `estados` sin su última dimensión."""
    x = estados.to(torch.float64)
    return x @ coeficientes[:-1] + coeficientes[-1]


def _r2(leida: torch.Tensor, real: torch.Tensor) -> float:
    """El coeficiente de determinación de la lectura contra la profundidad real:
    uno menos la suma de los cuadrados de los residuos entre la suma de los
    cuadrados de las desviaciones respecto a la media.

    La media es la del conjunto donde se mide, así que el R² compara la lectura
    contra lo mejor que puede hacer quien no mira el estado y responde siempre
    lo mismo. Puede salir negativo, y eso no es un error: quiere decir que la
    lectura es peor que esa constante, que es lo que pasa con una lectura
    ajustada en cadenas sin relación con las que se miden. Es el control
    negativo de la verificación.

    Si la profundidad real no varía en el conjunto de medición no hay nada que
    explicar y el R² no está definido; entonces se devuelve `None` en lugar de
    dividir entre cero."""
    y = real.reshape(-1).to(torch.float64)
    residuos = float(((leida.reshape(-1) - y) ** 2).sum())
    desviaciones = float(((y - y.mean()) ** 2).sum())
    if desviaciones <= 0.0:
        return None
    return 1.0 - residuos / desviaciones


def calcular(red: modelos.RedRecurrente, entrada: torch.Tensor,
             muestra: int, n_ajuste: int = None) -> dict:
    """La sonda lineal de una red sobre el lote de sonda, para los estados que
    esa red tenga.

    Devuelve {"h": {"lectura": tupla de T números, "r2": número o None},
    "c": lo mismo o None}: la lectura es la de la muestra que se está mirando,
    que es la curva que la vista dibuja, y el R² es el del conjunto de medición.
    Los dos estados de la LSTM se calculan de una vez, como en la matriz de
    memoria (D28): el selector entre el oculto y la celda cambia lo que se
    dibuja y no tiene por qué pedir un cálculo nuevo.

    El lote se parte en dos: las primeras `n_ajuste` cadenas ajustan la lectura
    y las demás miden su R². La muestra que se dibuja puede caer en cualquiera
    de las dos mitades; la cifra que se reporta es la del conjunto de medición
    en todo caso.

    `entrada` es el lote de sonda entero, (muestras, T, 2), en la CPU."""
    if n_ajuste is None:
        n_ajuste = config.N_AJUSTE_PROFUNDIDAD
    total = entrada.shape[0]
    if not 0 < n_ajuste < total:
        raise RuntimeError(
            f"el lote de sonda tiene {total} cadenas y se pidieron "
            f"{n_ajuste} para ajustar: hacen falta cadenas para ajustar y "
            f"cadenas distintas para medir el R²")
    if not 0 <= muestra < total:
        raise RuntimeError(f"la muestra {muestra} no está en un lote de "
                           f"{total} cadenas")

    real = datos.profundidad_parentesis(entrada)
    mapas = inspeccion.estados_del_lote(red, entrada)
    salida = {}
    for cual in ("h", "c"):
        estados = mapas.get(cual)
        if estados is None:
            salida[cual] = None
            continue
        coeficientes = _ajustar(estados[:n_ajuste], real[:n_ajuste])
        salida[cual] = {
            "lectura": tuple(leer(estados[muestra], coeficientes).tolist()),
            "r2": _r2(leer(estados[n_ajuste:], coeficientes),
                      real[n_ajuste:])}
    return salida
