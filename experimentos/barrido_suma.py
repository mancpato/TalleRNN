"""
experimentos/barrido_suma.py — TalleRNN
Arnés de barrido de la suma: las mediciones de la Etapa 2 que deciden la escala
de T, las épocas, si cambia la inicialización de la LSTM y los valores del
módulo Recorte. Reporta tablas y no cambia nada del programa.

Es un arnés de medición para decidir un diseño, no de verificación: no tiene
criterio de aprobado, y los valores que salgan los decide Miguel con las tablas
a la vista.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/barrido_suma.py            # las tres
    PYTHONPATH=. python experimentos/barrido_suma.py --medicion 1
    PYTHONPATH=. python experimentos/barrido_suma.py --dispositivo cpu

Las corridas usan el mismo código de entrenamiento que la aplicación
—`entrenamiento.crear_par` y `entrenamiento.avanzar_epoca`—, así que cada red ve
los mismos datos y la misma permutación por época que vería en el par con esa
semilla. Lo único que el arnés hace por su cuenta es forzar condiciones que la
interfaz no ofrece: una variante de la LSTM que no existe en el programa, una
tasa del descenso de gradiente distinta en cada red del par, y la cuenta de las
normas del gradiente lote a lote.

Qué quiere decir que una red aprende. Que su pérdida de prueba baja de 0.05 en
alguna época, y la época de despegue es la primera en que lo hace. El umbral
está por debajo de 1/12 = 0.0833, que es el error de recordar solo la marca
cercana y adivinar la otra, así que bajar de ahí exige haber usado las dos
marcas.

Lo crudo se guarda en `resultados/barrido_suma.json` a medida que sale, y una
corrida nueva se salta los casos que ya están: el barrido entero tarda más de
una hora y una interrupción no debería tirar lo hecho. Las tablas se escriben en
`resultados/barrido_suma.txt` y en la consola. Los dos archivos son salida
regenerable y están en `.gitignore`.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import entrenamiento
import espectro
import modelos
import sonda
import visual

RUTA_RESULTADOS = Path(__file__).resolve().parent / "resultados"
RUTA_TABLAS = RUTA_RESULTADOS / "barrido_suma.txt"
# El archivo crudo de ESTA corrida. Lo cambia `--parte`, para poder repartir el
# barrido entre varios procesos: los casos son independientes y la GPU tiene
# sitio de sobra para redes de unos miles de parámetros, así que cuatro procesos
# lo bajan de dos horas a media. Cada uno escribe en su archivo y la lectura
# junta todos, que es lo que evita que dos se pisen el mismo JSON.
ruta_crudo = RUTA_RESULTADOS / "barrido_suma.json"

# Una red aprende si su pérdida de prueba baja de aquí en alguna época.
UMBRAL_APRENDE = 0.05

# Los casos que esta corrida ha calculado, que son los únicos que escribe en su
# archivo. Lo que leyó de otros procesos no se reescribe.
_propios = {}

# ── Medición 1: separación y épocas ─────────────────────────────────────────
PERILLAS_M1 = (10, 25, 50, 100, 200)
SEMILLAS_M1 = tuple(range(10))
EPOCAS_M1 = 120
CORTES_M1 = (40, 80, 120)

# Las cuatro redes del barrido. Cada una dice de qué módulo toma sus ajustes y
# qué puesto ocupa en ese par, porque los ajustes de una red no son solo su tipo
# de celda: la RNN simple del módulo Celda no recorta el gradiente y la del
# módulo Inicialización sí, así que no son la misma red.
#
# La LSTM con el sesgo de la compuerta de olvido en 1 no existe en el programa y
# vive solo aquí: es la variante que la especificación deja planteada por si la
# LSTM por omisión no resuelve la suma con T grande (D8).
REDES_M1 = (
    ("RNN simple", config.MODULO_CELDA, 0, None),
    ("LSTM por omisión", config.MODULO_CELDA, 1, None),
    ("LSTM sesgo olvido 1", config.MODULO_CELDA, 1, "olvido_1"),
    ("IRNN", config.MODULO_INICIALIZACION, 1, None),
)

# ── Medición 4: el par del módulo Inicialización, con el control a la vista ─
# El barrido midió la IRNN pero nunca la RNN por defecto, que es la otra red de
# ese par: la "RNN simple" de la medición 1 es la del módulo Celda, que NO
# recorta el gradiente, así que no es la misma red. La RNN por defecto es el
# control del módulo, y si aprende la suma con T=100 la lección se debilita.
PERILLA_M4 = 100
SEMILLAS_M4 = tuple(range(10))
EPOCAS_M4 = 60

# ── Medición 2: CPU contra GPU ──────────────────────────────────────────────
SEMILLAS_M2 = (42, 6226)
PERILLA_M2 = 100
EPOCAS_M2 = 40

# ── Medición 3: el módulo Recorte ───────────────────────────────────────────
TASAS_M3 = (0.01, 0.03, 0.1)
PERILLAS_M3 = (10, 50, 100, 200)
SEMILLAS_M3 = (0, 1, 2)
EPOCAS_M3 = 40


# ── Lo crudo, que se guarda a medida que sale ───────────────────────────────

def cargar_crudo() -> dict:
    """Junta lo crudo de todos los archivos que haya, el propio incluido. Así
    una corrida ve lo que hicieron las demás y no lo repite, y las tablas salen
    con todos los casos aunque los calcularan procesos distintos."""
    junto = {}
    if RUTA_RESULTADOS.exists():
        for ruta in sorted(RUTA_RESULTADOS.glob("barrido_suma*.json")):
            junto.update(json.loads(ruta.read_text()))
    return junto


def guardar_crudo() -> None:
    """Escribe los casos de esta corrida en su propio archivo. Escribir también
    lo leído dejaría a dos procesos sobrescribiéndose el trabajo."""
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    ruta_crudo.write_text(json.dumps(_propios, indent=1))


# ── Cómo se entrena una sola red del par ────────────────────────────────────

def _poner_sesgo_olvido(red: modelos.RedRecurrente, valor: float) -> None:
    """Pone el sesgo total de la compuerta de olvido de una LSTM en `valor`, en
    todas sus unidades.

    PyTorch guarda los cuatro sesgos de la capa en un solo vector de 4H, en el
    orden entrada, olvido, candidato, salida, y lo hace dos veces: uno para la
    entrada y otro para el estado. El sesgo que la compuerta ve de verdad es la
    suma de los dos, así que para que esa suma sea exactamente `valor` se pone
    uno a `valor` y el otro a cero. Cambiar solo uno de los dos dejaría la suma
    en `valor` más lo que la inicialización por omisión hubiera puesto en el
    otro, que es un número distinto en cada unidad."""
    if red.tipo != modelos.TIPO_LSTM:
        raise RuntimeError(
            f"el sesgo de la compuerta de olvido solo existe en una LSTM; "
            f"llegó una red de tipo {red.tipo!r}")
    unidades = red.unidades
    with torch.no_grad():
        red.recurrente.bias_ih_l0[unidades:2 * unidades] = valor
        red.recurrente.bias_hh_l0[unidades:2 * unidades] = 0.0


def _solo_una_red(par, indice: int) -> None:
    """Deja activa una sola de las dos redes del par, marcando la otra como
    terminada para que el bucle se la salte.

    La trayectoria de la que queda es exactamente la que tendría si las dos
    entrenaran: las dos redes no se tocan, la permutación de cada época se
    sortea igual, y las dos se construyen antes de desactivar ninguna, así que
    los pesos iniciales son los del par de verdad. Lo que se ahorra es el tiempo
    de entrenar una red que no se va a mirar."""
    for otro, estado in enumerate(par.redes):
        if otro != indice:
            estado.estado = config.ESTADO_TERMINADA


def _factor_epoca_cero(par, indice: int) -> dict:
    """El factor por paso de la época cero de una red: la sonda con los pesos de
    antes de entrenar, y el ajuste de log10 g_t contra t.

    Va en la CPU, como en el programa, y sobre la copia de los pesos que
    `crear_par` guarda antes de la primera época."""
    estado = par.redes[indice]
    entrada, objetivo = sonda.lote_de_sonda(par.datos_problema, par.problema)
    copia = {n: t.to("cpu") for n, t in estado.copias[0].items()}
    red = sonda.reconstruir(par.problema, estado.red.tipo, copia)
    resultado = sonda.calcular(red, entrada.to("cpu"), objetivo.to("cpu"),
                               par.problema)
    serie = resultado["h"].tolist()
    ajuste = visual.factor_por_paso(serie)
    if ajuste is None:
        return {"factor": None, "desde": None, "hasta": None, "ceros": 0}
    factor, desde, hasta = ajuste
    return {"factor": factor, "desde": desde, "hasta": hasta,
            "ceros": sum(1 for v in serie if v == 0.0)}


def corrida_una_red(perilla: int, modulo: str, indice: int, variante,
                    semilla: int, epocas: int, dispositivo: str,
                    tasas=None) -> dict:
    """Entrena una red del par con los ajustes de su módulo y devuelve su
    historia: la pérdida de prueba por época, si divergió y en qué época, y el
    factor por paso de la época cero."""
    par = entrenamiento.crear_par("suma", perilla, modulo, semilla,
                                  epocas=epocas, tasas_sgd=tasas,
                                  dispositivo=dispositivo)
    if variante == "olvido_1":
        _poner_sesgo_olvido(par.redes[indice].red, 1.0)
        # El sesgo se toca después de que `crear_par` guardara la copia de la
        # época cero, así que esa copia tiene el sesgo viejo. Se rehace, para
        # que el factor de la época cero sea el de la red que de verdad va a
        # entrenar.
        par.redes[indice].copias[0] = {
            n: t.detach().clone()
            for n, t in par.redes[indice].red.state_dict().items()}
    elif variante is not None:
        raise RuntimeError(f"variante desconocida: {variante!r}")

    _solo_una_red(par, indice)
    factor = _factor_epoca_cero(par, indice)

    estado = par.redes[indice]
    while not entrenamiento.terminado(par):
        entrenamiento.avanzar_epoca(par)
    # Las dos pérdidas. La de prueba es la que se compara con la línea base y
    # la que las tablas reportan; la de entrenamiento es la que miran los
    # detectores de divergencia, y sin ella una divergencia no se puede explicar:
    # la de prueba puede estar en la línea base mientras la de entrenamiento se
    # fue por encima del umbral.
    return {
        "perdidas": [h["perdida_prueba"] for h in estado.historial],
        "perdidas_entrenamiento": [h["perdida_entrenamiento"]
                                   for h in estado.historial],
        "divergio": estado.estado == config.ESTADO_DIVERGENTE,
        "motivo": estado.motivo,
        "epoca_divergencia": len(estado.historial)
                             if estado.estado == config.ESTADO_DIVERGENTE
                             else None,
        "factor_epoca_cero": factor,
    }


def corrida_recorte(perilla: int, semilla: int, tasa: float, epocas: int,
                    dispositivo: str) -> dict:
    """Una corrida del módulo Recorte: las dos redes a la vez, que es como el
    alumno las ve, con la cuenta de las normas del gradiente lote a lote.

    Las normas se recogen envolviendo la función que el entrenamiento usa para
    medirlas. El bucle del par guarda solo la mediana de cada época, y para
    saber en qué fracción de los pasos actuó el recorte hacen falta todas. Se
    envuelve y se deja como estaba al salir, así que ninguna otra corrida ve el
    envoltorio."""
    normas = {0: [], 1: []}
    original = entrenamiento._norma_gradiente
    par = entrenamiento.crear_par("suma", perilla, config.MODULO_RECORTE,
                                  semilla, epocas=epocas, tasas_sgd=tasa,
                                  dispositivo=dispositivo)
    por_red = {id(e.red): i for i, e in enumerate(par.redes)}

    def envoltorio(red):
        valor = original(red)
        indice = por_red.get(id(red))
        if indice is not None:
            normas[indice].append(valor)
        return valor

    entrenamiento._norma_gradiente = envoltorio
    try:
        while not entrenamiento.terminado(par):
            entrenamiento.avanzar_epoca(par)
    finally:
        entrenamiento._norma_gradiente = original

    salida = {"umbral": par.redes[1].umbral, "redes": []}
    for indice, estado in enumerate(par.redes):
        finitas = [n for n in normas[indice] if n == n and abs(n) != float("inf")]
        salida["redes"].append({
            "etiqueta": estado.etiqueta,
            "recorta": estado.recorta,
            "divergio": estado.estado == config.ESTADO_DIVERGENTE,
            "epoca_divergencia": len(estado.historial)
                                 if estado.estado == config.ESTADO_DIVERGENTE
                                 else None,
            "perdida_final": (estado.historial[-1]["perdida_prueba"]
                              if estado.historial else None),
            "normas": finitas,
            "n_normas": len(normas[indice]),
        })
    return salida


def corrida_inicializacion(perilla: int, semilla: int, epocas: int,
                           dispositivo: str) -> dict:
    """Una corrida del módulo Inicialización con las dos redes a la vez, que es
    como el alumno las ve, y con tres cosas que la medición 1 no guardaba: la
    historia de la RNN por defecto, el espectro final de cada red y en qué
    fracción de los lotes actuó el recorte.

    Las normas se recogen envolviendo la función que el entrenamiento usa para
    medirlas, igual que en `corrida_recorte`: el bucle del par guarda solo la
    mediana de cada época, y para saber cuántas veces pasó del umbral hacen
    falta todas. Se envuelve y se deja como estaba al salir.

    El espectro se toma de la última copia de pesos de cada red, que es la de su
    última época válida: de la época en que una red diverge no se guarda copia
    (D12)."""
    normas = {0: [], 1: []}
    original = entrenamiento._norma_gradiente
    par = entrenamiento.crear_par("suma", perilla,
                                  config.MODULO_INICIALIZACION, semilla,
                                  epocas=epocas, dispositivo=dispositivo)
    por_red = {id(e.red): i for i, e in enumerate(par.redes)}

    def envoltorio(red):
        valor = original(red)
        indice = por_red.get(id(red))
        if indice is not None:
            normas[indice].append(valor)
        return valor

    entrenamiento._norma_gradiente = envoltorio
    try:
        while not entrenamiento.terminado(par):
            entrenamiento.avanzar_epoca(par)
    finally:
        entrenamiento._norma_gradiente = original

    salida = {"umbral": par.redes[0].umbral, "redes": []}
    for indice, estado in enumerate(par.redes):
        finitas = [n for n in normas[indice]
                   if n == n and abs(n) != float("inf")]
        copia = {n: t.to("cpu") for n, t in estado.copias[-1].items()}
        suyo = espectro.espectro_de_la_matriz(copia["recurrente.weight_hh_l0"])
        salida["redes"].append({
            "etiqueta": estado.etiqueta,
            "recorta": estado.recorta,
            "divergio": estado.estado == config.ESTADO_DIVERGENTE,
            "epoca_divergencia": len(estado.historial)
                                 if estado.estado == config.ESTADO_DIVERGENTE
                                 else None,
            "perdidas": [h["perdida_prueba"] for h in estado.historial],
            "epoca_pesos": len(estado.copias) - 1,
            "mayor_modulo": suyo["mayor_modulo"],
            "mayor_singular": suyo["mayor_singular"],
            "normas": finitas,
            "n_normas": len(normas[indice]),
        })
    return salida


# ── Lectura de una historia ─────────────────────────────────────────────────

def despegue(perdidas) -> int:
    """La primera época en que la pérdida de prueba baja del umbral, o None. Las
    épocas se cuentan desde uno, como en el programa."""
    for indice, valor in enumerate(perdidas):
        if valor < UMBRAL_APRENDE:
            return indice + 1
    return None


def _mediana_y_rango(valores):
    if not valores:
        return "—", "—"
    return (f"{statistics.median(valores):.0f}",
            f"{min(valores):.0f}–{max(valores):.0f}")


def _percentil(valores, fraccion: float) -> float:
    if not valores:
        return float("nan")
    ordenados = sorted(valores)
    indice = min(len(ordenados) - 1,
                 max(0, int(round(fraccion * (len(ordenados) - 1)))))
    return ordenados[indice]


# ── Las tres mediciones ─────────────────────────────────────────────────────

def medicion1(crudo: dict, dispositivo: str, lineas: list,
              solo_red=None) -> None:
    """Separación y épocas: las cuatro redes contra T, con diez semillas cada
    una.

    `solo_red` limita lo que se CALCULA y no lo que se reporta: las tablas se
    escriben con todo lo que haya en lo crudo, venga de esta corrida o de otra.
    Es lo que permite repartir el barrido entre varios procesos."""
    for nombre, modulo, indice, variante in REDES_M1:
        if solo_red is not None and nombre != solo_red:
            continue
        for perilla in PERILLAS_M1:
            for semilla in SEMILLAS_M1:
                clave = f"m1/{nombre}/T{perilla}/s{semilla}/{dispositivo}"
                if clave in crudo:
                    continue
                inicio = time.perf_counter()
                crudo[clave] = corrida_una_red(perilla, modulo, indice,
                                                variante, semilla, EPOCAS_M1,
                                                dispositivo)
                _propios[clave] = crudo[clave]
                guardar_crudo()
                print(f"  {clave}: {time.perf_counter() - inicio:.0f} s",
                      flush=True)

    lineas.append("")
    lineas.append("=" * 78)
    lineas.append("MEDICIÓN 1 — separación y épocas (§2.1 y §2.2)")
    lineas.append(f"  suma · {EPOCAS_M1} épocas · semillas "
                  f"{SEMILLAS_M1[0]} a {SEMILLAS_M1[-1]} · {dispositivo}")
    lineas.append(f"  aprende = la pérdida de prueba baja de {UMBRAL_APRENDE} "
                  f"en alguna época")
    lineas.append("=" * 78)

    for nombre, _, _, _ in REDES_M1:
        lineas.append("")
        lineas.append(f"{nombre}")
        lineas.append("   T   aprenden de 10          época de despegue      "
                      "divergen")
        lineas.append("        <40   <80  <120     mediana     rango")
        for perilla in PERILLAS_M1:
            casos = [crudo.get(f"m1/{nombre}/T{perilla}/s{s}/{dispositivo}")
                     for s in SEMILLAS_M1]
            casos = [c for c in casos if c is not None]
            if not casos:
                continue
            despegues = [d for d in (despegue(c["perdidas"]) for c in casos)
                         if d is not None]
            cuentas = [sum(1 for d in despegues if d <= corte)
                       for corte in CORTES_M1]
            mediana, rango = _mediana_y_rango(despegues)
            divergen = sum(1 for c in casos if c["divergio"])
            lineas.append(f" {perilla:3d}   {cuentas[0]:3d}   {cuentas[1]:3d}  "
                          f"{cuentas[2]:4d}     {mediana:>7s}  {rango:>10s}   "
                          f"{divergen:5d}")

        lineas.append(f"   pérdida final por semilla ({nombre})")
        for perilla in PERILLAS_M1:
            finales = []
            for s in SEMILLAS_M1:
                caso = crudo.get(f"m1/{nombre}/T{perilla}/s{s}/{dispositivo}")
                if caso is None or not caso["perdidas"]:
                    finales.append("    —")
                else:
                    finales.append(f"{caso['perdidas'][-1]:5.3f}")
            lineas.append(f" T={perilla:<4} " + " ".join(finales))

        lineas.append(f"   factor por paso hacia atrás en la época 0 ({nombre})")
        lineas.append("   T    mediana        rango           pasos con g_t=0")
        for perilla in PERILLAS_M1:
            factores, ceros = [], []
            for s in SEMILLAS_M1:
                caso = crudo.get(f"m1/{nombre}/T{perilla}/s{s}/{dispositivo}")
                if caso is None:
                    continue
                f = caso["factor_epoca_cero"]
                if f["factor"] is not None:
                    factores.append(f["factor"])
                ceros.append(f["ceros"])
            if not factores:
                continue
            lineas.append(
                f" {perilla:3d}   ×{statistics.median(factores):.4f}   "
                f"×{min(factores):.4f} a ×{max(factores):.4f}   "
                f"{min(ceros)} a {max(ceros)} de {perilla}")


def tabla_divergencias(crudo: dict, dispositivo: str, lineas: list) -> None:
    """Las divergencias de la medición 1, con qué detector disparó y las dos
    pérdidas de la época anterior y de la que se marcó.

    Por qué hace falta mirarlas una por una. Una red marcada como divergente deja
    de entrenar y en el panel aparece en rojo, así que si el detector se dispara
    con una red que resolvió el problema, el alumno ve lo contrario de lo que
    pasó. En la IRNN con T=25 eso es lo corriente: divergen ocho de diez semillas
    con la pérdida de prueba por debajo de 0.01, es decir después de aprender.

    Las dos pérdidas, y no solo la de prueba, porque los detectores miran la de
    ENTRENAMIENTO: sin ella los números no cuadran con los umbrales y la tabla
    parece decir que el detector disparó sin motivo."""
    lineas.append("")
    lineas.append("=" * 78)
    lineas.append("LAS DIVERGENCIAS DE LA MEDICIÓN 1, UNA POR UNA")
    lineas.append(f"  los detectores miran la pérdida de ENTRENAMIENTO "
                  f"(entrenamiento.py)")
    lineas.append(f"  umbral absoluto: {config.FACTOR_DIVERGENCIA_BASE} veces la "
                  f"línea base = "
                  f"{config.FACTOR_DIVERGENCIA_BASE * config.LINEA_BASE_SUMA:.4f}")
    lineas.append(f"  umbral de razón: {config.FACTOR_DIVERGENCIA_RATIO}x entre "
                  f"épocas, y solo si la pérdida pasa de "
                  f"{config.PERDIDA_MINIMA_RATIO} (D11) Y queda por encima de "
                  f"la línea base, {config.LINEA_BASE_SUMA:.4f} (D56)")
    lineas.append("=" * 78)
    lineas.append("  red        T  sem  ép.  detector                         "
                  "   entrenamiento      prueba")
    lineas.append("                                                           "
                  "  antes  marcada   antes  marcada")
    hubo = False
    for nombre, _, _, _ in REDES_M1:
        for perilla in PERILLAS_M1:
            for semilla in SEMILLAS_M1:
                caso = crudo.get(f"m1/{nombre}/T{perilla}/s{semilla}/"
                                 f"{dispositivo}")
                if caso is None or not caso["divergio"]:
                    continue
                hubo = True
                prueba = caso["perdidas"]
                entre = caso.get("perdidas_entrenamiento") or []
                def par(serie):
                    antes = f"{serie[-2]:7.4f}" if len(serie) >= 2 else "      —"
                    ahora = f"{serie[-1]:8.4f}" if serie else "       —"
                    return antes, ahora
                e_antes, e_ahora = par(entre)
                p_antes, p_ahora = par(prueba)
                motivo = caso["motivo"]
                corto = ("no finita" if "no finita" in motivo
                         else "sobre 10x la línea base" if "línea base" in motivo
                         else "razón entre épocas" if "multiplicó" in motivo
                         else motivo)
                lineas.append(
                    f"  {nombre[:9]:<9s} {perilla:4d} {semilla:3d} "
                    f"{len(prueba):4d}  {corto:<33s} {e_antes} {e_ahora} "
                    f"{p_antes} {p_ahora}")
    if not hubo:
        lineas.append("  ninguna red divergió en la medición 1")


def medicion2(crudo: dict, lineas: list) -> None:
    """CPU contra GPU, con las dos semillas que Miguel vio en pantalla."""
    for dispositivo in (config.DISPOSITIVO_CPU, config.DISPOSITIVO_GPU):
        for nombre, modulo, indice, variante in REDES_M1[:2]:
            for semilla in SEMILLAS_M2:
                clave = (f"m2/{nombre}/T{PERILLA_M2}/s{semilla}/"
                         f"{dispositivo}")
                if clave in crudo:
                    continue
                inicio = time.perf_counter()
                crudo[clave] = corrida_una_red(PERILLA_M2, modulo, indice,
                                                variante, semilla, EPOCAS_M2,
                                                dispositivo)
                _propios[clave] = crudo[clave]
                guardar_crudo()
                print(f"  {clave}: {time.perf_counter() - inicio:.0f} s",
                      flush=True)

    lineas.append("")
    lineas.append("=" * 78)
    lineas.append("MEDICIÓN 2 — CPU contra GPU")
    lineas.append(f"  suma · T={PERILLA_M2} · {EPOCAS_M2} épocas · "
                  f"semillas {SEMILLAS_M2}")
    lineas.append("=" * 78)
    lineas.append("  red                semilla    CPU           GPU")
    lineas.append("                                despega  final   despega  final")
    for nombre, _, _, _ in REDES_M1[:2]:
        for semilla in SEMILLAS_M2:
            celdas = []
            for dispositivo in (config.DISPOSITIVO_CPU,
                                config.DISPOSITIVO_GPU):
                caso = crudo.get(f"m2/{nombre}/T{PERILLA_M2}/s{semilla}/"
                                 f"{dispositivo}")
                if caso is None:
                    celdas.append("   —      —  ")
                    continue
                d = despegue(caso["perdidas"])
                final = caso["perdidas"][-1] if caso["perdidas"] else float("nan")
                celdas.append(f"{(str(d) if d else 'no'):>6s}  {final:5.3f}")
            lineas.append(f"  {nombre:<18s} {semilla:<7d}  {celdas[0]}   "
                          f"{celdas[1]}")


def medicion3(crudo: dict, dispositivo: str, lineas: list) -> None:
    """El módulo Recorte: la tasa se elige una vez y lo que se mueve es T."""
    for tasa in TASAS_M3:
        for perilla in PERILLAS_M3:
            for semilla in SEMILLAS_M3:
                clave = f"m3/tasa{tasa}/T{perilla}/s{semilla}/{dispositivo}"
                if clave in crudo:
                    continue
                inicio = time.perf_counter()
                crudo[clave] = corrida_recorte(perilla, semilla, tasa,
                                                EPOCAS_M3, dispositivo)
                _propios[clave] = crudo[clave]
                guardar_crudo()
                print(f"  {clave}: {time.perf_counter() - inicio:.0f} s",
                      flush=True)

    lineas.append("")
    lineas.append("=" * 78)
    lineas.append("MEDICIÓN 3 — el módulo Recorte (§2.3)")
    lineas.append(f"  suma · {EPOCAS_M3} épocas · semillas {SEMILLAS_M3} · "
                  f"descenso de gradiente estocástico · {dispositivo}")
    lineas.append(f"  umbral de recorte: {config.UMBRAL_RECORTE} "
                  f"(el provisional de config.py)")
    lineas.append("=" * 78)
    lineas.append("  tasa    T   sin recorte          con recorte        "
                  "recorta")
    lineas.append("              diverge     final    diverge    final   "
                  "pasos")
    for tasa in TASAS_M3:
        for perilla in PERILLAS_M3:
            for semilla in SEMILLAS_M3:
                caso = crudo.get(f"m3/tasa{tasa}/T{perilla}/s{semilla}/"
                                 f"{dispositivo}")
                if caso is None:
                    continue
                sin, con = caso["redes"]
                umbral = caso["umbral"]
                actuo = (sum(1 for n in con["normas"] if n > umbral)
                         / max(1, len(con["normas"])))
                def dice(red):
                    if red["divergio"]:
                        return f"ép. {red['epoca_divergencia']:<3d}"
                    return "no     "
                def final(red):
                    v = red["perdida_final"]
                    return f"{v:6.3f}" if v is not None and v == v else "   nan"
                lineas.append(
                    f"  {tasa:<5} {perilla:4d}  {dice(sin)}  {final(sin)}   "
                    f"{dice(con)}  {final(con)}   {100 * actuo:5.1f}%")

    lineas.append("")
    lineas.append("  normas del gradiente de la red SIN recorte, por lote")
    lineas.append("  tasa    T   mediana        p90            p99        "
                  "    máxima")
    for tasa in TASAS_M3:
        for perilla in PERILLAS_M3:
            todas = []
            for semilla in SEMILLAS_M3:
                caso = crudo.get(f"m3/tasa{tasa}/T{perilla}/s{semilla}/"
                                 f"{dispositivo}")
                if caso is not None:
                    todas.extend(caso["redes"][0]["normas"])
            if not todas:
                continue
            lineas.append(
                f"  {tasa:<5} {perilla:4d}  {statistics.median(todas):12.4g}  "
                f"{_percentil(todas, 0.90):12.4g}  "
                f"{_percentil(todas, 0.99):12.4g}  {max(todas):12.4g}")


def medicion4(crudo: dict, dispositivo: str, lineas: list) -> None:
    """El par del módulo Inicialización con T=100, las dos redes y diez
    semillas: qué hace el control del módulo, la RNN por defecto, que el barrido
    nunca midió.

    La RNN simple de la medición 1 no sirve de control: es la del módulo Celda,
    que no recorta el gradiente, así que difiere de la RNN por defecto en una
    cosa más que la inicialización. Se reporta al lado para ver cuánto cambia el
    recorte, leyendo sus primeras `EPOCAS_M4` épocas de lo que ya está medido en
    la medición 1, que corrió 120."""
    for semilla in SEMILLAS_M4:
        clave = f"m4/T{PERILLA_M4}/s{semilla}/{dispositivo}"
        if clave in crudo:
            continue
        inicio = time.perf_counter()
        crudo[clave] = corrida_inicializacion(PERILLA_M4, semilla, EPOCAS_M4,
                                               dispositivo)
        _propios[clave] = crudo[clave]
        guardar_crudo()
        print(f"  {clave}: {time.perf_counter() - inicio:.0f} s", flush=True)

    lineas.append("")
    lineas.append("=" * 78)
    lineas.append("MEDICIÓN 4 — el par de Inicialización, con su control")
    lineas.append(f"  suma · T={PERILLA_M4} · {EPOCAS_M4} épocas · semillas "
                  f"{SEMILLAS_M4[0]} a {SEMILLAS_M4[-1]} · {dispositivo}")
    lineas.append(f"  las dos redes recortan con umbral "
                  f"{config.UMBRAL_RECORTE_INICIALIZACION} (D73); aprende = la "
                  f"pérdida de prueba baja de {UMBRAL_APRENDE}")
    lineas.append("=" * 78)
    lineas.append("")
    lineas.append("  sem   RNN por defecto (recorta)              "
                  "IRNN (recorta)")
    lineas.append("        despega  final   |λ|máx  σmáx  recorta  "
                  "despega  final   |λ|máx  σmáx  recorta")
    for semilla in SEMILLAS_M4:
        caso = crudo.get(f"m4/T{PERILLA_M4}/s{semilla}/{dispositivo}")
        if caso is None:
            continue
        celdas = []
        for red in caso["redes"]:
            d = despegue(red["perdidas"])
            final = red["perdidas"][-1] if red["perdidas"] else float("nan")
            actuo = (sum(1 for n in red["normas"] if n > caso["umbral"])
                     / max(1, len(red["normas"])))
            texto_d = (f"ép.{red['epoca_divergencia']}*" if red["divergio"]
                       else (str(d) if d else "no"))
            celdas.append(f"{texto_d:>7s}  {final:6.4f}  {red['mayor_modulo']:6.3f}"
                          f"  {red['mayor_singular']:5.3f}  {100 * actuo:5.1f}%")
        lineas.append(f"  {semilla:<4d}  {celdas[0]}  {celdas[1]}")
    lineas.append("  (* divergió en esa época; la pérdida y el espectro son de "
                  "su última época válida)")

    lineas.append("")
    lineas.append("  resumen de las diez semillas")
    lineas.append("  red                aprenden  despegue   pérdida final     "
                  "  |λ|máx final      lotes con recorte")
    lineas.append("                      de 10    mediana   mediana   rango   "
                  "  mediana  rango")
    for indice in (0, 1):
        casos = [crudo.get(f"m4/T{PERILLA_M4}/s{s}/{dispositivo}")
                 for s in SEMILLAS_M4]
        casos = [c for c in casos if c is not None]
        if not casos:
            continue
        redes = [c["redes"][indice] for c in casos]
        despegues = [d for d in (despegue(r["perdidas"]) for r in redes)
                     if d is not None]
        finales = [r["perdidas"][-1] for r in redes if r["perdidas"]]
        modulos = [r["mayor_modulo"] for r in redes]
        recortes = [sum(1 for n in r["normas"] if n > casos[0]["umbral"])
                    / max(1, len(r["normas"])) for r in redes]
        lineas.append(
            f"  {redes[0]['etiqueta']:<18s} {len(despegues):5d}    "
            f"{(statistics.median(despegues) if despegues else float('nan')):7.1f}  "
            f"{statistics.median(finales):8.4f}  "
            f"{min(finales):.4f}–{max(finales):.4f}  "
            f"{statistics.median(modulos):8.3f}  "
            f"{min(modulos):.3f}–{max(modulos):.3f}  "
            f"{100 * statistics.median(recortes):6.1f}%  "
            f"{100 * min(recortes):.1f}–{100 * max(recortes):.1f}%")

    # El control de la medición 1: la RNN simple del módulo Celda, que no
    # recorta, con las mismas semillas y leída en su época 60. No se vuelve a
    # correr: ya está en lo crudo.
    lineas.append("")
    lineas.append(f"  para comparar, la RNN simple del módulo Celda (sin "
                  f"recorte, Adam), de la medición 1")
    lineas.append("  sem   despega  pérdida en la época 60")
    nombre = "RNN simple"
    for semilla in SEMILLAS_M4:
        caso = crudo.get(f"m1/{nombre}/T{PERILLA_M4}/s{semilla}/{dispositivo}")
        if caso is None:
            lineas.append(f"  {semilla:<4d}    —       (no está en lo crudo)")
            continue
        perdidas = caso["perdidas"][:EPOCAS_M4]
        d = despegue(perdidas)
        final = perdidas[-1] if perdidas else float("nan")
        lineas.append(f"  {semilla:<4d}  {(str(d) if d else 'no'):>7s}  "
                      f"{final:6.4f}")


def main() -> int:
    analizador = argparse.ArgumentParser(
        description="Barrido de la suma para las mediciones de la Etapa 2.")
    analizador.add_argument("--medicion", default="todas",
                            choices=("1", "2", "3", "4", "todas"))
    analizador.add_argument("--red", default=None,
                            choices=[r[0] for r in REDES_M1],
                            help="calcula solo esta red de la medición 1; las "
                                 "tablas salen igual, con todo lo que haya")
    analizador.add_argument("--parte", default="",
                            help="sufijo del archivo crudo de esta corrida, "
                                 "para repartir el barrido entre procesos")
    analizador.add_argument("--sin-tablas", action="store_true",
                            help="calcula y guarda sin escribir las tablas, "
                                 "para los procesos que solo aportan casos")
    analizador.add_argument("--dispositivo", default=config.DISPOSITIVO_GPU,
                            choices=(config.DISPOSITIVO_CPU,
                                     config.DISPOSITIVO_GPU),
                            help="el dispositivo de las mediciones 1 y 3; la 2 "
                                 "corre en los dos siempre, que es de lo que "
                                 "va")
    opciones = analizador.parse_args()

    global ruta_crudo
    if opciones.parte:
        ruta_crudo = RUTA_RESULTADOS / f"barrido_suma_{opciones.parte}.json"

    crudo = cargar_crudo()
    lineas = [f"barrido_suma.py — {time.strftime('%Y-%m-%d %H:%M')}"]
    inicio = time.perf_counter()

    if opciones.medicion in ("1", "todas"):
        medicion1(crudo, opciones.dispositivo, lineas, opciones.red)
        tabla_divergencias(crudo, opciones.dispositivo, lineas)
    if opciones.medicion in ("2", "todas"):
        medicion2(crudo, lineas)
    if opciones.medicion in ("3", "todas"):
        medicion3(crudo, opciones.dispositivo, lineas)
    if opciones.medicion in ("4", "todas"):
        medicion4(crudo, opciones.dispositivo, lineas)

    lineas.append("")
    lineas.append(f"tiempo del barrido: {time.perf_counter() - inicio:.0f} s")
    if opciones.sin_tablas:
        print(f"casos calculados; lo crudo en {ruta_crudo}")
        return 0
    texto = "\n".join(lineas)
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_TABLAS.write_text(texto + "\n")
    print(texto)
    print(f"\ntablas en {RUTA_TABLAS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
