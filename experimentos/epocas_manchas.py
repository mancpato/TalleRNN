"""epocas_manchas.py — arnés de medición para TalleRNN

Cuántas épocas necesitan las manchas solares, con qué valores de W y a partir de
qué ganancia sobre la persistencia a 12 meses se puede decir que una red
"aprendió". Las épocas (200), los valores de W y el criterio eran provisionales.
La especificación (§5.3) anticipa que la ventaja de las redes con compuerta puede
no aparecer o ser menor que la variación entre semillas, así que el criterio
sale de esta medición y no se hereda de la suma (D60) ni de los paréntesis (D143).

Es un arnés de medición para decidir un diseño, no de verificación: no tiene
criterio de aprobado sobre lo que mide. El motor ya entrena las manchas
(`entrenamiento._perdida`, `evaluar` y `cargar_manchas`), así que no se tocó.

Qué se mide. La medida es la de D5: el error cuadrático de prueba dividido entre
la varianza de la serie anterior a 1986-09. La persistencia a 12 meses se mide
con la misma medida, una vez por W (`datos.cargar_manchas(W).linea_base`). Una
red "le gana a la persistencia por p %" en una época si su medida es menor o
igual que (1 - p) por la de la persistencia; p vale 0, 10 y 20 %.

Una sola corrida de 100 épocas sirve para los cortes de 60, 80 y 100. Nada del
entrenamiento depende del total de épocas: no hay calendario de la tasa, el
conjunto de entrenamiento es fijo, la permutación de cada época sale de la
semilla, de la perilla y del número de época, y `epocas_max` solo decide cuándo
una red termina (`entrenamiento.avanzar_epoca`). Es el argumento de
`epocas_parentesis.py`. La tasa es la de la suma, Adam con 1e-3.

Cómo se construyen las redes: con `entrenamiento.crear_enjambre`, como las
construye el programa. La base (RNN simple, tanh, 64 unidades, pesos por
omisión) se entrena una sola vez por W y semilla, en el enjambre del módulo
Celda, y sus tres cifras se leen de ahí en los otros tres módulos (D85, D97: los
pesos de una red no dependen de qué otras casillas hay marcadas). Los otros
módulos entrenan solo sus redes distintas de la base. Activación es la excepción:
el enjambre pide dos redes como mínimo (`enjambre.problema_seleccion`), así que
se marcan tanh y ReLU, y la tanh de ese enjambre es el control de la medición:
tiene que repetir la serie de la RNN simple de Celda. `control_base` lo escribe
al pie.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/epocas_manchas.py
    PYTHONPATH=. python experimentos/epocas_manchas.py --cpu
    PYTHONPATH=. python experimentos/epocas_manchas.py --solo-tablas

Lo crudo se guarda en `resultados/epocas_manchas.json` a medida que sale y una
corrida nueva se salta lo que ya está. Las tablas van a
`resultados/epocas_manchas.txt` y a la consola.
"""

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import torch


def _pedir_redondeo() -> bool:
    """Pide el redondeo de subnormales al importar, antes de la primera
    operación con tensores y de que exista el grupo de hilos (D82)."""
    return bool(torch.set_flush_denormal(True))


REDONDEO_ACEPTADO = _pedir_redondeo()

_AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(_AQUI.parent))

import config
import datos
import enjambre as gen
import entrenamiento

RUTA_RESULTADOS = _AQUI / "resultados"
RUTA_CRUDO = RUTA_RESULTADOS / "epocas_manchas.json"
RUTA_TABLAS = RUTA_RESULTADOS / "epocas_manchas.txt"

PROBLEMA = "manchas"
PERILLAS = config.PERILLAS[PROBLEMA]
SEMILLAS = (0, 1, 42, 556, 6226)
EPOCAS = 100
CORTES = (60, 80, 100)
# Ganancias sobre la persistencia que se prueban como criterio.
GANANCIAS = (0.0, 0.10, 0.20)
# Diferencia máxima tolerada entre la persistencia del programa (float32) y la
# del cálculo aparte (float64) y entre la base de Celda y su control.
TOLERANCIA_PERSISTENCIA = 1e-4


# ── Lo crudo ─────────────────────────────────────────────────────────────────

def cargar_crudo() -> dict:
    return json.loads(RUTA_CRUDO.read_text()) if RUTA_CRUDO.exists() else {}


def guardar_crudo(crudo: dict) -> None:
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_CRUDO.write_text(json.dumps(crudo, indent=1, ensure_ascii=False))


# ── La persistencia, por dos rutas ───────────────────────────────────────────

def persistencia_aparte(horizonte: int = config.HORIZONTE_MANCHAS,
                        ventana: int = 12) -> tuple:
    """La medida de la persistencia calculada otra vez, sin pasar por `datos.py`
    ni por torch: lee el CSV con el módulo `csv`, se queda con los meses
    marcados definitivos, toma el primer mes de la prueba por su fecha y compara
    cada mes con el de `horizonte` meses después. Divide entre la varianza
    poblacional de la serie anterior a 1986-09. Es la segunda ruta de la
    comprobación; la primera es `datos.cargar_manchas`."""
    serie, fechas = [], []
    with open(config.RUTA_MANCHAS, newline="", encoding="utf-8") as f:
        for fila in csv.reader(f, delimiter=";"):
            if fila and fila[6].strip() == "1":
                serie.append(float(fila[3]))
                fechas.append((int(fila[0]), int(fila[1])))
    corte = fechas.index((config.ANIO_INICIO_PRUEBA_MANCHAS,
                          config.MES_INICIO_PRUEBA_MANCHAS))
    pasado = serie[:corte]
    media = sum(pasado) / len(pasado)
    varianza = sum((v - media) ** 2 for v in pasado) / len(pasado)
    errores = [(serie[destino - horizonte] - serie[destino]) ** 2
               for destino in range(max(corte, ventana - 1 + horizonte),
                                    len(serie))]
    return sum(errores) / len(errores) / varianza, len(serie), corte


def comprobar_persistencia(lineas: list) -> None:
    """Criterio 2: la persistencia de cada W coincide con el cálculo aparte. El
    control negativo es el mismo cálculo con un horizonte de 11 meses, que tiene
    que quedar fuera de la tolerancia: si no, la comparación no distinguiría
    nada."""
    aparte, meses, corte = persistencia_aparte()
    lineas.append("")
    lineas.append("PERSISTENCIA A 12 MESES — medida de D5, por dos rutas")
    lineas.append(f"  serie definitiva: {meses} meses; la prueba empieza en el "
                  f"índice {corte} (1986-09)")
    lineas.append(f"  cálculo aparte desde el CSV: {aparte:.6f}")
    for ventana in PERILLAS:
        programa = datos.cargar_manchas(ventana).linea_base
        diferencia = abs(programa - aparte)
        if diferencia > TOLERANCIA_PERSISTENCIA:
            raise RuntimeError(
                f"la persistencia con W={ventana} ({programa:.6f}) no coincide "
                f"con el cálculo aparte ({aparte:.6f})")
        lineas.append(f"  W = {ventana}: {programa:.6f} (diferencia "
                      f"{diferencia:.1e})")
    control, _, _ = persistencia_aparte(horizonte=11)
    if abs(control - aparte) <= TOLERANCIA_PERSISTENCIA:
        raise RuntimeError("el control negativo (horizonte de 11 meses) cae "
                           "dentro de la tolerancia: la comprobación no "
                           "distingue nada")
    lineas.append(f"  control negativo, horizonte de 11 meses: {control:.6f} "
                  f"(fuera de la tolerancia, como debe)")


# ── Una corrida ──────────────────────────────────────────────────────────────

def seleccion_del_modulo(modulo: str) -> tuple:
    """Las casillas que se entrenan en un módulo: todas menos la base, que se
    lee del enjambre de Celda. En Activación, las dos (ver el encabezado)."""
    n = len(gen.valores(modulo))
    if modulo == config.MODULO_CELDA or n == 2:
        return (True,) * n
    base = gen.variante_base(modulo)
    return tuple(i != base for i in range(n))


def corrida(modulo: str, perilla: int, semilla: int, dispositivo: str) -> dict:
    """Entrena las redes del módulo EPOCAS épocas y devuelve, por red, la serie
    de la medida de prueba (D5) y su divergencia."""
    enj = entrenamiento.crear_enjambre(
        PROBLEMA, perilla, modulo, semilla,
        seleccion=seleccion_del_modulo(modulo), epocas=EPOCAS,
        dispositivo=dispositivo)
    inicio = time.perf_counter()
    while not entrenamiento.terminado(enj):
        entrenamiento.avanzar_epoca(enj)
    redes = []
    for estado in enj.redes:
        divergio = estado.estado == config.ESTADO_DIVERGENTE
        redes.append({
            "variante": estado.variante,
            "etiqueta": estado.etiqueta,
            "medidas": [h["metrica_prueba"] for h in estado.historial],
            "divergio": divergio,
            "motivo": estado.motivo,
            "epoca_divergencia": len(estado.historial) if divergio else None,
        })
    return {"redes": redes, "segundos": time.perf_counter() - inicio}


def todas_las_corridas(crudo: dict, dispositivo: str) -> None:
    total = len(PERILLAS) * len(config.MODULOS) * len(SEMILLAS)
    hechas = 0
    for perilla in PERILLAS:
        for modulo in config.MODULOS:
            for semilla in SEMILLAS:
                hechas += 1
                clave = f"{modulo}/W{perilla}/s{semilla}/{dispositivo}"
                if clave in crudo:
                    continue
                reloj = time.perf_counter()
                crudo[clave] = corrida(modulo, perilla, semilla, dispositivo)
                guardar_crudo(crudo)
                print(f"  [{hechas}/{total}] {clave}: "
                      f"{time.perf_counter() - reloj:.0f} s", flush=True)


# ── Las cifras de una serie ──────────────────────────────────────────────────

def primera_epoca(medidas, tope: float, corte: int):
    """La primera época (desde uno) dentro del corte cuya medida llega a `tope`
    o menos, o None."""
    for indice, valor in enumerate(medidas[:corte]):
        if valor <= tope:
            return indice + 1
    return None


def mejor_epoca(medidas, corte: int) -> int:
    """La época de menor medida dentro del corte, la primera si hay empate."""
    recorte = medidas[:corte]
    return recorte.index(min(recorte)) + 1


def _mediana(valores):
    return statistics.median(valores) if valores else None


def _casos(crudo: dict, modulo: str, perilla: int, variante: int,
           dispositivo: str) -> list:
    """Lo anotado de una red, una por semilla. La base se lee siempre del
    enjambre de Celda."""
    origen = config.MODULO_CELDA if variante == gen.variante_base(modulo) \
        and modulo != config.MODULO_CELDA else modulo
    variante_origen = 0 if origen == config.MODULO_CELDA and \
        modulo != config.MODULO_CELDA else variante
    salida = []
    for semilla in SEMILLAS:
        caso = crudo.get(f"{origen}/W{perilla}/s{semilla}/{dispositivo}")
        if caso is None:
            continue
        for red in caso["redes"]:
            if red["variante"] == variante_origen:
                salida.append(red)
    return salida


# ── Las tablas ───────────────────────────────────────────────────────────────

ANCHO_MODULO = 16
ANCHO_RED = 14
ANCHO_GANANCIA = 12   # "5/5" y la mediana de la época
ANCHO_CIFRA = 9


def _fila(casos: list, persistencia: float, corte: int) -> str:
    """Las cifras de una red en un corte: por cada ganancia, de cuántas semillas
    llega y la mediana de la época en que llega por primera vez; cuántas
    divergen; la mediana de la medida en la mejor época y en la última, y la
    mediana de la mejor época. De una red divergida se leen las épocas que
    corrió; la divergencia cuenta solo si cae dentro del corte."""
    texto = ""
    for ganancia in GANANCIAS:
        tope = persistencia * (1.0 - ganancia)
        epocas = [primera_epoca(c["medidas"], tope, corte) for c in casos]
        llegan = [e for e in epocas if e is not None]
        mediana = _mediana(llegan)
        texto += (f"{len(llegan)}/{len(casos)}".rjust(5)
                  + ("—" if mediana is None else f"{mediana:.0f}").rjust(7))
    divergen = sum(1 for c in casos if c["epoca_divergencia"] is not None
                   and c["epoca_divergencia"] <= corte)
    texto += str(divergen).rjust(5)
    mejores = [min(c["medidas"][:corte]) for c in casos]
    ultimas = [c["medidas"][min(corte, len(c["medidas"])) - 1] for c in casos]
    epocas_mejores = [mejor_epoca(c["medidas"], corte) for c in casos]
    texto += f"{_mediana(mejores):.3f}".rjust(ANCHO_CIFRA)
    texto += f"{_mediana(ultimas):.3f}".rjust(ANCHO_CIFRA)
    texto += f"{_mediana(epocas_mejores):.0f}".rjust(ANCHO_CIFRA)
    return texto


def tabla(crudo: dict, perilla: int, corte: int, dispositivo: str,
          lineas: list) -> None:
    persistencia = datos.cargar_manchas(perilla).linea_base
    ancho = (ANCHO_MODULO + ANCHO_RED + len(GANANCIAS) * ANCHO_GANANCIA + 5
             + 3 * ANCHO_CIFRA)
    lineas.append("")
    lineas.append("=" * ancho)
    lineas.append(f"MANCHAS · W = {perilla} · corte {corte} épocas de {EPOCAS}"
                  f" · semillas {', '.join(str(s) for s in SEMILLAS)} · "
                  f"{dispositivo}")
    lineas.append(f"  persistencia a 12 meses: {persistencia:.4f} (medida de D5)")
    lineas.append("  0 %, 10 %, 20 % = de cuántas semillas la red mejora la "
                  "persistencia en ese porcentaje de su error, y mediana de la "
                  "primera época")
    lineas.append("  div = en cuántas diverge · mejor, última = mediana de la "
                  "medida en la mejor época y en la última · ép. = mediana de "
                  "la mejor época")
    lineas.append("=" * ancho)
    encabezado = "módulo".ljust(ANCHO_MODULO) + "red".ljust(ANCHO_RED)
    segunda = " " * (ANCHO_MODULO + ANCHO_RED)
    for ganancia in GANANCIAS:
        encabezado += f"{ganancia:.0%}".rjust(12)
        segunda += "n".rjust(5) + "ép.".rjust(7)
    segunda += "div".rjust(5) + "mejor".rjust(ANCHO_CIFRA) \
        + "última".rjust(ANCHO_CIFRA) + "ép.".rjust(ANCHO_CIFRA)
    lineas.append("  " + encabezado)
    lineas.append("  " + segunda)
    for modulo in config.MODULOS:
        etiqueta_modulo = config.ETIQUETAS_MODULO[modulo]
        for variante, valor in enumerate(gen.valores(modulo)):
            casos = _casos(crudo, modulo, perilla, variante, dispositivo)
            if not casos:
                continue
            lineas.append("  " + etiqueta_modulo.ljust(ANCHO_MODULO)
                          + valor.etiqueta.ljust(ANCHO_RED)
                          + _fila(casos, persistencia, corte))
            etiqueta_modulo = ""


def divergencias(crudo: dict, dispositivo: str, lineas: list) -> None:
    """Las divergencias una por una, con la época y el motivo (criterio de
    D56). No dependen del corte. La tanh de Activación no entra: es la copia de
    la base."""
    sueltas = []
    for perilla in PERILLAS:
        for modulo in config.MODULOS:
            for semilla in SEMILLAS:
                caso = crudo.get(f"{modulo}/W{perilla}/s{semilla}/{dispositivo}")
                if caso is None:
                    continue
                for red in caso["redes"]:
                    if (red["epoca_divergencia"] is not None
                            and not (modulo == config.MODULO_ACTIVACION
                                     and red["variante"] == 0)):
                        sueltas.append(
                            f"  W = {perilla} · {config.ETIQUETAS_MODULO[modulo]}"
                            f" · {red['etiqueta']} · semilla {semilla}: época "
                            f"{red['epoca_divergencia']}, {red['motivo']}")
    lineas.append("")
    lineas.append("DIVERGENCIAS, una por una")
    lineas.extend(sueltas or ["  ninguna"])


def ultima_peor_que_mejor(crudo: dict, dispositivo: str, lineas: list) -> None:
    """En cuántas corridas la medida de la última época es peor (mayor) que la
    de la mejor, con el corte de 100 épocas y por W. Una corrida es una red con
    una semilla; la base cuenta una vez."""
    lineas.append("")
    lineas.append("ÚLTIMA ÉPOCA PEOR QUE LA MEJOR — con el corte de "
                  f"{max(CORTES)} épocas; una corrida es una red con una "
                  "semilla")
    total_peor, total = 0, 0
    for perilla in PERILLAS:
        peor, cuantas = 0, 0
        for modulo in config.MODULOS:
            for variante in range(len(gen.valores(modulo))):
                if (modulo != config.MODULO_CELDA
                        and variante == gen.variante_base(modulo)):
                    continue
                for caso in _casos(crudo, modulo, perilla, variante,
                                   dispositivo):
                    cuantas += 1
                    if caso["medidas"][-1] > min(caso["medidas"]):
                        peor += 1
        total_peor += peor
        total += cuantas
        lineas.append(f"  W = {perilla}: {peor} de {cuantas}")
    lineas.append(f"  en total: {total_peor} de {total}")


def control_base(crudo: dict, dispositivo: str, lineas: list) -> None:
    """El control de la medición: la tanh del enjambre de Activación repite la
    serie de la RNN simple del enjambre de Celda. Lo hace por motivos
    independientes (la base se construye igual, los datos y la permutación son
    los mismos y la GPU repite la corrida); si una serie difiere, las filas de
    la base de los otros módulos, que se leen de Celda, no son comparables."""
    lineas.append("")
    lineas.append("CONTROL — la tanh del enjambre de Activación frente a la RNN "
                  "simple de Celda")
    distintas = 0
    mayor = 0.0
    for perilla in PERILLAS:
        for semilla in SEMILLAS:
            a = crudo.get(f"{config.MODULO_CELDA}/W{perilla}/s{semilla}/"
                          f"{dispositivo}")
            b = crudo.get(f"{config.MODULO_ACTIVACION}/W{perilla}/s{semilla}/"
                          f"{dispositivo}")
            if a is None or b is None:
                continue
            serie_a = a["redes"][0]["medidas"]
            serie_b = b["redes"][0]["medidas"]
            if serie_a != serie_b:
                distintas += 1
                if len(serie_a) == len(serie_b):
                    mayor = max(mayor, max(abs(x - y)
                                           for x, y in zip(serie_a, serie_b)))
                lineas.append(f"  W = {perilla}, semilla {semilla}: DIFIEREN "
                              f"(longitudes {len(serie_a)} y {len(serie_b)})")
    lineas.append(f"  series distintas: {distintas}; mayor diferencia entre "
                  f"las que difieren: {mayor:.2e}")


def tabla_tiempo(crudo: dict, lineas: list) -> None:
    segundos = [caso["segundos"] for caso in crudo.values()]
    if not segundos:
        return
    lineas.append("")
    lineas.append(f"TIEMPO — {len(segundos)} corridas de enjambre, "
                  f"{sum(segundos) / 60:.1f} minutos en total, mediana "
                  f"{statistics.median(segundos):.0f} s por corrida")


def escribir_tablas(crudo: dict, dispositivo: str) -> None:
    lineas = [f"epocas_manchas — redondeo de subnormales: "
              f"{'aceptado' if REDONDEO_ACEPTADO else 'NO aceptado'}"]
    comprobar_persistencia(lineas)
    for perilla in PERILLAS:
        for corte in CORTES:
            tabla(crudo, perilla, corte, dispositivo, lineas)
    divergencias(crudo, dispositivo, lineas)
    ultima_peor_que_mejor(crudo, dispositivo, lineas)
    control_base(crudo, dispositivo, lineas)
    tabla_tiempo(crudo, lineas)
    texto = "\n".join(lineas) + "\n"
    print(texto)
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_TABLAS.write_text(texto)
    print(f"tablas en {RUTA_TABLAS}")


def main() -> int:
    analizador = argparse.ArgumentParser(description=__doc__)
    analizador.add_argument("--cpu", action="store_true", help="fuerza la CPU")
    analizador.add_argument("--solo-tablas", action="store_true",
                            help="rehace las tablas con lo que ya está medido")
    opciones = analizador.parse_args()
    dispositivo = config.DISPOSITIVO_CPU
    if not opciones.cpu and torch.cuda.is_available():
        dispositivo = config.DISPOSITIVO_GPU
    print(f"epocas_manchas — {dispositivo}", flush=True)
    crudo = cargar_crudo()
    if not opciones.solo_tablas:
        todas_las_corridas(crudo, dispositivo)
    escribir_tablas(crudo, dispositivo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
