"""
experimentos/verificar_profundidad.py — TalleRNN
Arnés de la vista de la profundidad de los paréntesis: comprueba que la
profundidad real que la vista dibuja es la de la cadena, que la primera
violación que marca con el triángulo es la primera de verdad, y que el R² de la
sonda lineal es el que dice ser.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/verificar_profundidad.py

Por qué existe. Las tres son fallas silenciosas de las caras. Una profundidad
corrida un paso, una violación en el paso de al lado o un R² calculado con las
mismas cadenas con que se ajustó la lectura salen en pantalla igual de
plausibles que lo correcto: una escalera que sube y baja, un triángulo en la
primera mitad y una cifra alta. No hay forma de verlas mal mirando la ventana, y
la vista existe para decidir en clase si una red lleva un contador o no.

Las rutas son independientes de verdad:

- la profundidad, contra un bucle de Python que lee los dos canales de cada paso
  y suma a mano, sin `cumsum` ni nada de torch;
- la primera violación, contra la primera posición negativa de ese mismo bucle;
- el R² y la lectura, contra una resolución de los mínimos cuadrados con la
  descomposición QR de numpy y un R² escrito con sumas, sin pasar por la
  pseudoinversa ni por ninguna función de `profundidad.py`;
- lo que la interfaz recibe, llamando al hilo visual como lo llama el programa,
  con una petición armada igual, y comparando contra esas mismas rutas.

Y un control negativo por pregunta, cada uno un caso que TIENE que fallar:

- la profundidad con las columnas corridas un paso: si pasara, la comparación no
  distinguiría dónde cae cada símbolo;
- una cadena balanceada, que no tiene ninguna violación: si la función diera un
  paso, el triángulo aparecería donde no hay nada;
- la profundidad barajada entre cadenas, que es el contador de OTRA cadena: una
  lectura ajustada con ella no puede explicar nada, así que su R² tiene que
  quedar por debajo de cero más un margen. Es el control que caza el error de
  medir el R² con las cadenas del ajuste, donde una lectura con tantos
  coeficientes como unidades sale alta sin que haya ningún contador;
- la profundidad real de otra muestra: si el paquete la mandara sin mirar qué
  muestra se pide, la curva negra sería de otra cadena.
"""

import sys

import numpy as np
import torch

import config
import datos
import inspeccion
import modelos
import profundidad
import sonda
import visualizador

# El criterio se fija aquí y antes de correr nada.
#
# La profundidad y la violación son números enteros que salen de contar, así que
# se exige coincidencia exacta y no una tolerancia: una tolerancia sobre enteros
# no se dispara nunca y no es prueba.
#
# El R² y la lectura se comparan en doble precisión contra otra resolución del
# mismo sistema de mínimos cuadrados. La tolerancia no puede ser el redondeo de
# la doble precisión: la matriz del sistema está mal condicionada —varias
# unidades de una red entrenada sostienen el mismo contador— y dos rutas que
# resuelven bien el mismo sistema difieren por el condicionamiento, no por el
# redondeo. Con 1e-6 en el R², que es lo que se escribe en pantalla con dos
# decimales, un error que importara en la cifra dibujada no pasaría.
TOLERANCIA_R2 = 1e-6
TOLERANCIA_LECTURA = 1e-4
# El R² del control barajado: la lectura ajustada con la profundidad de otra
# cadena no explica nada, así que no puede subir de aquí. No se pide que sea
# negativo a secas porque con cadenas de la misma longitud y la misma estadística
# algo de la profundidad media coincide por azar.
MAXIMO_R2_BARAJADO = 0.10

LONGITUD = 20
SEMILLA = 0
UNIDADES = 8


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    marca = "ok  " if veredicto else "FALLA"
    print(f"  [{marca}] {etiqueta}{(' — ' + detalle) if detalle else ''}")
    return veredicto


# ── Las rutas de referencia ─────────────────────────────────────────────────

def _profundidad_a_mano(entrada: torch.Tensor) -> list:
    """La profundidad de una cadena contada con un bucle de Python, leyendo los
    dos canales de cada paso. Es la ruta independiente: no usa `cumsum` ni
    `datos.py`."""
    nivel, salida = 0, []
    for paso in range(entrada.shape[0]):
        abre = float(entrada[paso, 0]) > 0.5
        cierra = float(entrada[paso, 1]) > 0.5
        if abre == cierra:
            raise RuntimeError(
                f"el paso {paso} tiene los dos canales en {abre}: la entrada de "
                f"los paréntesis lleva un canal por símbolo y exactamente uno "
                f"encendido (D99)")
        nivel += 1 if abre else -1
        salida.append(nivel)
    return salida


def _violacion_a_mano(entrada: torch.Tensor):
    """El primer paso en que esa cuenta baja de cero, o None."""
    for paso, nivel in enumerate(_profundidad_a_mano(entrada)):
        if nivel < 0:
            return paso
    return None


def _sonda_a_mano(estados: torch.Tensor, real: torch.Tensor, n_ajuste: int,
                  muestra: int) -> tuple:
    """La lectura de la muestra y el R², resolviendo los mínimos cuadrados con
    numpy y escribiendo el R² con sumas.

    `numpy.linalg.lstsq` usa la descomposición en valores singulares de LAPACK
    sobre la matriz tal cual; `profundidad.py` construye la pseudoinversa y la
    multiplica. Son dos caminos distintos al mismo sistema, y en un sistema mal
    condicionado los dos dan la solución de norma mínima pero no los mismos
    dígitos."""
    x = estados.reshape(-1, estados.shape[-1]).double().numpy()
    y = real.reshape(-1).double().numpy()
    n = n_ajuste * estados.shape[1]
    diseno = np.concatenate((x[:n], np.ones((n, 1))), axis=1)
    coeficientes, *_ = np.linalg.lstsq(diseno, y[:n], rcond=None)

    def aplicar(bloque):
        return bloque @ coeficientes[:-1] + coeficientes[-1]

    medicion = x[n:]
    objetivo = y[n:]
    leida = aplicar(medicion)
    residuos = float(np.sum((leida - objetivo) ** 2))
    desviaciones = float(np.sum((objetivo - np.mean(objetivo)) ** 2))
    r2 = 1.0 - residuos / desviaciones
    uno = estados[muestra].double().numpy()
    return aplicar(uno), r2


# ── Las cuatro preguntas ────────────────────────────────────────────────────

def verificar_profundidad(entrada: torch.Tensor) -> bool:
    """La profundidad de `datos.py` contra el bucle de Python, en todas las
    cadenas del lote, y el control de las columnas corridas."""
    print("\nla profundidad real de cada cadena")
    calculada = datos.profundidad_parentesis(entrada)
    a_mano = torch.tensor([_profundidad_a_mano(entrada[i])
                           for i in range(entrada.shape[0])])
    bien = _linea(f"coincide con contar a mano en las {entrada.shape[0]} "
                  f"cadenas", bool(torch.equal(calculada, a_mano)),
                  f"{calculada.numel()} valores comparados")
    corrida = torch.roll(a_mano, shifts=1, dims=1)
    bien &= _linea("control negativo: con las columnas corridas un paso no "
                   "pasa", not bool(torch.equal(calculada, corrida)))
    return bien


def verificar_violacion(entrada: torch.Tensor, etiquetas: torch.Tensor) -> bool:
    """La primera violación contra la del bucle, y el control de las cadenas
    balanceadas, que no tienen ninguna."""
    print("\nla primera violación, que lleva el triángulo")
    mal = []
    for i in range(entrada.shape[0]):
        if datos.primera_violacion(entrada[i]) != _violacion_a_mano(entrada[i]):
            mal.append(i)
    bien = _linea("coincide con buscarla a mano", not mal,
                  f"{entrada.shape[0]} cadenas, {len(mal)} discrepancias")

    # El control: las balanceadas no tienen violación y las otras sí. Si las dos
    # clases no están las dos presentes, el control no distingue nada y el arnés
    # lo dice en lugar de pasar.
    balanceadas = [i for i in range(entrada.shape[0]) if etiquetas[i] > 0.5]
    otras = [i for i in range(entrada.shape[0]) if etiquetas[i] <= 0.5]
    bien &= _linea("el lote trae cadenas de las dos clases",
                   bool(balanceadas) and bool(otras),
                   f"{len(balanceadas)} balanceadas, {len(otras)} no")
    bien &= _linea("control negativo: ninguna balanceada tiene violación",
                   all(datos.primera_violacion(entrada[i]) is None
                       for i in balanceadas))
    bien &= _linea("todas las no balanceadas tienen una",
                   all(datos.primera_violacion(entrada[i]) is not None
                       for i in otras))
    return bien


def verificar_sonda_lineal(red: modelos.RedRecurrente, entrada: torch.Tensor,
                           tipo: str) -> bool:
    """El R² y la lectura contra la ruta de numpy, y el control de la
    profundidad barajada entre cadenas."""
    print(f"\nla sonda lineal en una {tipo}")
    muestra = 3
    n_ajuste = config.N_AJUSTE_PROFUNDIDAD
    real = datos.profundidad_parentesis(entrada)
    estados = inspeccion.estados_del_lote(red, entrada)["h"]
    medida = profundidad.calcular(red, entrada, muestra)["h"]
    lectura_ref, r2_ref = _sonda_a_mano(estados, real, n_ajuste, muestra)

    error_r2 = abs(medida["r2"] - r2_ref)
    bien = _linea("el R² coincide con la ruta de numpy",
                  error_r2 < TOLERANCIA_R2,
                  f"{medida['r2']:.6f} contra {r2_ref:.6f}, diferencia "
                  f"{error_r2:.2e}, tolerancia {TOLERANCIA_R2:g}")
    error_lectura = float(np.max(np.abs(np.array(medida["lectura"])
                                        - lectura_ref)))
    bien &= _linea("la lectura de la muestra coincide con esa ruta",
                   error_lectura < TOLERANCIA_LECTURA,
                   f"peor diferencia {error_lectura:.2e}, tolerancia "
                   f"{TOLERANCIA_LECTURA:g}")

    # El control negativo: la lectura ajustada con la profundidad de OTRA
    # cadena. Es el caso que tiene que fallar, y con él se comprueba a la vez
    # que el R² se mide fuera del ajuste: con las cadenas del ajuste, una
    # lectura con tantos coeficientes como unidades sube aunque la profundidad
    # sea de otra cadena.
    g = torch.Generator().manual_seed(SEMILLA)
    orden = torch.randperm(real.shape[0], generator=g)
    _, r2_barajado = _sonda_a_mano(estados, real[orden], n_ajuste, muestra)
    bien &= _linea("control negativo: con la profundidad barajada entre "
                   "cadenas el R² se cae",
                   r2_barajado <= MAXIMO_R2_BARAJADO,
                   f"R² {r2_barajado:.4f}, tope {MAXIMO_R2_BARAJADO:g}")
    return bien


def verificar_paquete(entrada: torch.Tensor, objetivo: torch.Tensor) -> bool:
    """Lo que la interfaz recibe: se arma una petición como la del programa y se
    comprueba que el paquete trae la profundidad de la muestra pedida, su marca
    y un R² por red.

    Se prueba con una cadena de cada clase, y no con una cualquiera: la marca de
    la violación es la única cosa de la vista que no se dibuja igual en las dos
    —la balanceada no lleva triángulo (D153)—, así que con una sola clase la
    mitad del caso no se tocaría."""
    print("\nel paquete que la interfaz recibe")
    redes, entradas = [], []
    for indice, tipo in enumerate((modelos.TIPO_RNN, modelos.TIPO_LSTM)):
        torch.manual_seed(SEMILLA + indice)
        red = modelos.construir("parentesis", tipo, unidades=UNIDADES)
        redes.append(red)
        entradas.append(visualizador.EntradaRed(
            indice=indice, etiqueta=f"red {indice}", tipo=tipo,
            copia={n: p.detach().clone() for n, p in red.state_dict().items()},
            unidades=UNIDADES, activacion=red.activacion, epoca=7))

    def pedir(cual: int):
        return visualizador.calcular_paquete(visualizador.PeticionVisual(
            epoca=7, problema="parentesis", redes=tuple(entradas),
            detalle=entradas[0], entrada=entrada, objetivo=objetivo,
            muestra=cual, seleccionada=0))

    bien = True
    muestra = 0
    for clase, nombre in ((True, "balanceada"), (False, "no balanceada")):
        cual = next((i for i in range(entrada.shape[0])
                     if bool(objetivo[i] > 0.5) == clase), None)
        if cual is None:
            bien &= _linea(f"el lote trae alguna cadena {nombre}", False)
            continue
        muestra = cual
        paquete = pedir(cual)
        esperada = tuple(_profundidad_a_mano(entrada[cual]))
        bien &= _linea(f"cadena {nombre} (muestra {cual}): el paquete trae su "
                       f"profundidad", paquete.profundidad_real == esperada,
                       f"{len(paquete.profundidad_real)} pasos")
        violacion = _violacion_a_mano(entrada[cual])
        bien &= _linea(f"cadena {nombre}: la marca del triángulo es su primera "
                       f"violación",
                       paquete.marcas == (() if violacion is None
                                          else (violacion,)),
                       f"marcas {paquete.marcas}, a mano {violacion}")
    bien &= _linea("cada red trae su sonda de profundidad",
                   all(s.profundidad is not None
                       and s.profundidad["h"] is not None
                       for s in paquete.sondas),
                   f"{len(paquete.sondas)} redes")
    bien &= _linea("la LSTM trae también la celda y la RNN simple no",
                   paquete.sondas[0].profundidad["c"] is None
                   and paquete.sondas[1].profundidad["c"] is not None)

    # El control negativo: otra muestra tiene que dar otra profundidad. Sin él,
    # un paquete que mandara siempre la cadena cero pasaría todo lo de arriba.
    otra = pedir(muestra + 1)
    bien &= _linea("control negativo: otra muestra da otra profundidad",
                   otra.profundidad_real != paquete.profundidad_real,
                   f"muestra {muestra + 1} contra {muestra}")
    return bien


def main() -> int:
    print("=" * 72)
    print("verificar_profundidad.py — la vista de la profundidad de los "
          "paréntesis")
    print("=" * 72)
    d = datos.cargar_parentesis(SEMILLA, LONGITUD)
    entrada, objetivo = sonda.lote_de_sonda(d, "parentesis")

    bien = verificar_profundidad(entrada)
    bien &= verificar_violacion(entrada, objetivo)
    for tipo in (modelos.TIPO_RNN, modelos.TIPO_GRU, modelos.TIPO_LSTM):
        torch.manual_seed(SEMILLA)
        red = modelos.construir("parentesis", tipo, unidades=UNIDADES)
        bien &= verificar_sonda_lineal(red, entrada, tipo)
    bien &= verificar_paquete(entrada, objetivo)

    print("\n" + "=" * 72)
    print("PROFUNDIDAD: " + ("todo pasa" if bien else "HAY FALLAS"))
    print("=" * 72)
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
