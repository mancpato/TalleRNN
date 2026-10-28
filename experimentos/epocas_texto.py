"""epocas_texto.py — arnés de medición para TalleRNN

Cuántas épocas necesita el texto, con qué valores de T y a partir de qué pérdida
se puede decir que una red "aprendió", y si 64 unidades bastan para que se vea
su lección (spec §3.1). Las épocas (30), los valores de T y el criterio eran
provisionales. Como en la suma, los paréntesis y las manchas, se mide antes de
decidir: el umbral ha quedado siempre por encima de lo que logra un atajo (D60),
y en el texto los atajos son los modelos de 1, 2 y 3 caracteres de
`atajo_texto.py`.

Es un arnés de medición para decidir un diseño, no de verificación: no tiene
criterio de aprobado sobre lo que mide. El motor ya entrena el texto con la
pérdida de todos los pasos y anota por época la pérdida de prueba en bits por
carácter y la de entrenamiento en nats (`entrenamiento._entrenar_una_epoca`), así
que no se tocó.

Una sola corrida de 100 épocas sirve para los cortes de 60, 80 y 100. Nada del
entrenamiento depende del total de épocas: no hay calendario de la tasa, las
ventanas de cada época salen de la semilla, de T y del número de época
(`datos.generador_texto`), y `epocas_max` solo decide cuándo una red termina
(`entrenamiento.avanzar_epoca`). La tasa es la de los demás problemas, Adam con
1e-3.

Cómo se construyen las redes: con `entrenamiento.crear_enjambre`, como las
construye el programa, y con la misma regla de `epocas_manchas.py`: la base (RNN
simple, tanh, 64 unidades, pesos por omisión) se entrena una sola vez por T y
semilla, en el enjambre de Celda, y se lee de ahí en los otros tres módulos
(D85, D97). Activación entrena tanh y ReLU porque el enjambre pide dos redes como
mínimo, y esa tanh es el control de la medición: tiene que repetir la serie de la
RNN simple de Celda (`control_base`).

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/epocas_texto.py
    PYTHONPATH=. python experimentos/epocas_texto.py --cpu
    PYTHONPATH=. python experimentos/epocas_texto.py --solo-tablas

Lo crudo se guarda en `resultados/epocas_texto.json` a medida que sale y una
corrida nueva se salta lo que ya está. Las tablas van a
`resultados/epocas_texto.txt` y a la consola.
"""

import argparse
import json
import math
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
sys.path.insert(1, str(_AQUI))

import atajo_texto
import config
import datos
import enjambre as gen
import entrenamiento

RUTA_RESULTADOS = _AQUI / "resultados"
RUTA_CRUDO = RUTA_RESULTADOS / "epocas_texto.json"
RUTA_TABLAS = RUTA_RESULTADOS / "epocas_texto.txt"

PROBLEMA = "texto"
PERILLAS = config.PERILLAS[PROBLEMA]
SEMILLAS = (0, 1, 42, 556, 6226)
EPOCAS = 100
CORTES = (60, 80, 100)
ORDENES = atajo_texto.ORDENES
CORTE_DISPERSION = 60
LN2 = math.log(2.0)


# ── Lo crudo ─────────────────────────────────────────────────────────────────

def cargar_crudo() -> dict:
    return json.loads(RUTA_CRUDO.read_text()) if RUTA_CRUDO.exists() else {}


def guardar_crudo(crudo: dict) -> None:
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_CRUDO.write_text(json.dumps(crudo, indent=1, ensure_ascii=False))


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
    de la pérdida de prueba en bits por carácter, la de entrenamiento en bits
    por carácter y su divergencia."""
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
            "prueba": [h["metrica_prueba"] for h in estado.historial],
            "entrenamiento": [h["perdida_entrenamiento"] / LN2
                              for h in estado.historial],
            "divergio": divergio,
            "motivo": estado.motivo,
            "epoca_divergencia": len(estado.historial) if divergio else None,
        })
    return {"redes": redes, "segundos": time.perf_counter() - inicio}


def todas_las_corridas(crudo: dict, dispositivo: str) -> None:
    total = len(PERILLAS) * len(config.MODULOS) * len(SEMILLAS)
    hechas = 0
    for perilla in PERILLAS:
        for semilla in SEMILLAS:
            for modulo in config.MODULOS:
                hechas += 1
                clave = f"{modulo}/T{perilla}/s{semilla}/{dispositivo}"
                if clave in crudo:
                    continue
                reloj = time.perf_counter()
                crudo[clave] = corrida(modulo, perilla, semilla, dispositivo)
                guardar_crudo(crudo)
                print(f"  [{hechas}/{total}] {clave}: "
                      f"{time.perf_counter() - reloj:.0f} s", flush=True)


# ── Las cifras de una serie ──────────────────────────────────────────────────

def primera_epoca(serie, tope: float, corte: int):
    """La primera época (desde uno) dentro del corte cuya pérdida de prueba baja
    de `tope`, o None."""
    for indice, valor in enumerate(serie[:corte]):
        if valor < tope:
            return indice + 1
    return None


def mejor_epoca(serie, corte: int) -> int:
    recorte = serie[:corte]
    return recorte.index(min(recorte)) + 1


def _mediana(valores):
    return statistics.median(valores) if valores else None


def _casos(crudo: dict, modulo: str, perilla: int, variante: int,
           dispositivo: str) -> list:
    """Lo anotado de una red, una por semilla. La base se lee siempre del
    enjambre de Celda."""
    es_base_ajena = (modulo != config.MODULO_CELDA
                     and variante == gen.variante_base(modulo))
    origen = config.MODULO_CELDA if es_base_ajena else modulo
    variante_origen = 0 if es_base_ajena else variante
    salida = []
    for semilla in SEMILLAS:
        caso = crudo.get(f"{origen}/T{perilla}/s{semilla}/{dispositivo}")
        if caso is None:
            continue
        for red in caso["redes"]:
            if red["variante"] == variante_origen:
                salida.append(red)
    return salida


# ── Las tablas ───────────────────────────────────────────────────────────────

ANCHO_MODULO = 16
ANCHO_RED = 14
ANCHO_CIFRA = 8


def _fila(casos: list, atajos: dict, corte: int) -> str:
    """Las cifras de una red en un corte: por cada atajo, de cuántas semillas la
    pérdida de prueba baja de él y la mediana de la primera época en que lo
    hace; cuántas divergen; las medianas de la pérdida de prueba en la mejor
    época y en la última, y la de la pérdida de entrenamiento de la última, todas
    en bits por carácter. De una red divergida se leen las épocas que corrió; la
    divergencia cuenta solo si cae dentro del corte."""
    texto = ""
    for orden in ORDENES:
        epocas = [primera_epoca(c["prueba"], atajos[orden]["bits"], corte)
                  for c in casos]
        llegan = [e for e in epocas if e is not None]
        mediana = _mediana(llegan)
        texto += (f"{len(llegan)}/{len(casos)}".rjust(5)
                  + ("-" if mediana is None else f"{mediana:.0f}").rjust(5))
    divergen = sum(1 for c in casos if c["epoca_divergencia"] is not None
                   and c["epoca_divergencia"] <= corte)
    texto += str(divergen).rjust(4)
    mejores = [min(c["prueba"][:corte]) for c in casos]
    ultimas = [c["prueba"][min(corte, len(c["prueba"])) - 1] for c in casos]
    entrenadas = [c["entrenamiento"][min(corte, len(c["entrenamiento"])) - 1]
                  for c in casos]
    for valores in (mejores, ultimas, entrenadas):
        texto += f"{_mediana(valores):.3f}".rjust(ANCHO_CIFRA)
    return texto


def tabla(crudo: dict, perilla: int, corte: int, atajos: dict,
          dispositivo: str, lineas: list) -> None:
    ancho = (ANCHO_MODULO + ANCHO_RED + len(ORDENES) * 10 + 4
             + 3 * ANCHO_CIFRA + 2)
    lineas.append("")
    lineas.append("=" * ancho)
    lineas.append(f"TEXTO · T = {perilla} · corte {corte} épocas de {EPOCAS} · "
                  f"semillas {', '.join(str(s) for s in SEMILLAS)} · "
                  f"{dispositivo}")
    lineas.append("  atajos (bits por carácter): "
                  + " · ".join(f"{o} car. {atajos[o]['bits']:.4f}"
                               for o in ORDENES))
    lineas.append("  n/5 y ép. = de cuántas semillas la pérdida de prueba baja "
                  "del atajo, y mediana de la primera época")
    lineas.append("  div = en cuántas diverge · mejor, última = mediana de la "
                  "pérdida de prueba en la mejor época y en la última · entr. "
                  "= pérdida de entrenamiento de la última")
    lineas.append("=" * ancho)
    encabezado = "módulo".ljust(ANCHO_MODULO) + "red".ljust(ANCHO_RED)
    segunda = " " * (ANCHO_MODULO + ANCHO_RED)
    for orden in ORDENES:
        encabezado += f"{orden} car.".rjust(10)
        segunda += "n".rjust(5) + "ép.".rjust(5)
    segunda += "div".rjust(4) + "mejor".rjust(ANCHO_CIFRA) \
        + "última".rjust(ANCHO_CIFRA) + "entr.".rjust(ANCHO_CIFRA)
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
                          + _fila(casos, atajos, corte))
            etiqueta_modulo = ""


def dispersion(crudo: dict, dispositivo: str, lineas: list) -> None:
    """Mínimo, mediana y máximo sobre las cinco semillas de la mejor pérdida de
    prueba en el corte de CORTE_DISPERSION épocas, por módulo, red y T."""
    lineas.append("")
    lineas.append(f"DISPERSIÓN ENTRE SEMILLAS — mejor pérdida de prueba, corte "
                  f"{CORTE_DISPERSION} épocas; mín / mediana / máx (bits)")
    for perilla in PERILLAS:
        lineas.append("")
        lineas.append(f"  T = {perilla}")
        for modulo in config.MODULOS:
            etiqueta = config.ETIQUETAS_MODULO[modulo]
            for variante, valor in enumerate(gen.valores(modulo)):
                casos = _casos(crudo, modulo, perilla, variante, dispositivo)
                if not casos:
                    continue
                mejores = sorted(min(c["prueba"][:CORTE_DISPERSION])
                                 for c in casos)
                lineas.append(
                    "  " + etiqueta.ljust(16) + valor.etiqueta.ljust(14)
                    + f"{mejores[0]:.3f} / {statistics.median(mejores):.3f} / "
                      f"{mejores[-1]:.3f}")
                etiqueta = ""


def no_bajan_del_atajo_de_3(crudo: dict, atajos_por_t: dict, dispositivo: str,
                            lineas: list) -> None:
    """En cuántas corridas la red no baja del atajo de 3 caracteres con ninguna
    época del corte. Una corrida es una red con una semilla y la base cuenta
    una vez."""
    lineas.append("")
    lineas.append("CORRIDAS QUE NO BAJAN DEL ATAJO DE 3 CARACTERES")
    for corte in CORTES:
        total_no, total = 0, 0
        partes = []
        for perilla in PERILLAS:
            tope = atajos_por_t[perilla][3]["bits"]
            no, cuantas = 0, 0
            for modulo in config.MODULOS:
                for variante in range(len(gen.valores(modulo))):
                    if (modulo != config.MODULO_CELDA
                            and variante == gen.variante_base(modulo)):
                        continue
                    for caso in _casos(crudo, modulo, perilla, variante,
                                       dispositivo):
                        cuantas += 1
                        if min(caso["prueba"][:corte]) >= tope:
                            no += 1
            total_no += no
            total += cuantas
            partes.append(f"T={perilla}: {no} de {cuantas}")
        lineas.append(f"  corte {corte}: " + " · ".join(partes)
                      + f" · en total {total_no} de {total}")


def ciento_veintiocho_contra_sesenta_y_cuatro(crudo: dict, dispositivo: str,
                                              lineas: list) -> None:
    """Si la red de 128 unidades baja claramente más que la de 64: mediana y
    rango de la mejor pérdida de prueba de cada una, por T y corte, y si los dos
    rangos se enciman."""
    lineas.append("")
    lineas.append("128 UNIDADES CONTRA 64 — mejor pérdida de prueba (bits); "
                  "mediana [mín, máx] de las cinco semillas")
    tabla_unidades = gen.valores(config.MODULO_UNIDADES)
    nombres = [v.etiqueta for v in tabla_unidades]
    v64, v128 = nombres.index("64 unidades"), nombres.index("128 unidades")
    for corte in CORTES:
        for perilla in PERILLAS:
            a = sorted(min(c["prueba"][:corte]) for c in _casos(
                crudo, config.MODULO_UNIDADES, perilla, v64, dispositivo))
            b = sorted(min(c["prueba"][:corte]) for c in _casos(
                crudo, config.MODULO_UNIDADES, perilla, v128, dispositivo))
            if not a or not b:
                continue
            enciman = max(a[0], b[0]) <= min(a[-1], b[-1])
            lineas.append(
                f"  corte {corte}, T = {perilla}: 64 → "
                f"{statistics.median(a):.3f} [{a[0]:.3f}, {a[-1]:.3f}] · "
                f"128 → {statistics.median(b):.3f} [{b[0]:.3f}, {b[-1]:.3f}] · "
                f"diferencia de medianas "
                f"{statistics.median(a) - statistics.median(b):+.3f} · "
                f"{'se enciman' if enciman else 'NO se enciman'}")


def control_base(crudo: dict, dispositivo: str, lineas: list) -> None:
    """El control de la medición: la tanh del enjambre de Activación repite la
    serie de la RNN simple del enjambre de Celda. Si una serie difiere, las
    filas de la base de los otros módulos, que se leen de Celda, no son
    comparables."""
    lineas.append("")
    lineas.append("CONTROL — la tanh del enjambre de Activación frente a la RNN "
                  "simple de Celda")
    distintas, mayor = 0, 0.0
    for perilla in PERILLAS:
        for semilla in SEMILLAS:
            a = crudo.get(f"{config.MODULO_CELDA}/T{perilla}/s{semilla}/"
                          f"{dispositivo}")
            b = crudo.get(f"{config.MODULO_ACTIVACION}/T{perilla}/s{semilla}/"
                          f"{dispositivo}")
            if a is None or b is None:
                continue
            serie_a, serie_b = a["redes"][0]["prueba"], b["redes"][0]["prueba"]
            if serie_a != serie_b:
                distintas += 1
                if len(serie_a) == len(serie_b):
                    mayor = max(mayor, max(abs(x - y)
                                           for x, y in zip(serie_a, serie_b)))
    lineas.append(f"  series distintas: {distintas}; mayor diferencia entre las "
                  f"que difieren: {mayor:.2e} bits")


def divergencias(crudo: dict, dispositivo: str, lineas: list) -> None:
    sueltas = []
    for perilla in PERILLAS:
        for modulo in config.MODULOS:
            for semilla in SEMILLAS:
                caso = crudo.get(f"{modulo}/T{perilla}/s{semilla}/{dispositivo}")
                if caso is None:
                    continue
                for red in caso["redes"]:
                    if (red["epoca_divergencia"] is not None
                            and not (modulo == config.MODULO_ACTIVACION
                                     and red["variante"] == 0)):
                        sueltas.append(
                            f"  T = {perilla} · "
                            f"{config.ETIQUETAS_MODULO[modulo]} · "
                            f"{red['etiqueta']} · semilla {semilla}: época "
                            f"{red['epoca_divergencia']}, {red['motivo']}")
    lineas.append("")
    lineas.append("DIVERGENCIAS, una por una")
    lineas.extend(sueltas or ["  ninguna"])


def tabla_tiempo(crudo: dict, lineas: list) -> None:
    segundos = [caso["segundos"] for caso in crudo.values()]
    if not segundos:
        return
    lineas.append("")
    lineas.append(f"TIEMPO — {len(segundos)} corridas de enjambre, "
                  f"{sum(segundos) / 60:.1f} minutos en total, mediana "
                  f"{statistics.median(segundos):.0f} s por corrida")


def escribir_tablas(crudo: dict, dispositivo: str) -> None:
    lineas = [f"epocas_texto — redondeo de subnormales: "
              f"{'aceptado' if REDONDEO_ACEPTADO else 'NO aceptado'}"]
    atajos_por_t = atajo_texto.calcular()
    atajo_texto.tabla(atajos_por_t, lineas)
    for perilla in PERILLAS:
        for corte in CORTES:
            tabla(crudo, perilla, corte, atajos_por_t[perilla], dispositivo,
                  lineas)
    dispersion(crudo, dispositivo, lineas)
    no_bajan_del_atajo_de_3(crudo, atajos_por_t, dispositivo, lineas)
    ciento_veintiocho_contra_sesenta_y_cuatro(crudo, dispositivo, lineas)
    divergencias(crudo, dispositivo, lineas)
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
    print(f"epocas_texto — {dispositivo}", flush=True)
    crudo = cargar_crudo()
    if not opciones.solo_tablas:
        todas_las_corridas(crudo, dispositivo)
    escribir_tablas(crudo, dispositivo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
