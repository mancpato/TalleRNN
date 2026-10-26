"""epocas_suma.py — arnés de medición para TalleRNN

Cuántas épocas necesita la suma. El programa entrena 60 (D49) y las lecciones
de los cuatro módulos están medidas con 60, pero con T=200 la LSTM aprende hacia
la época 56, al borde. Aquí se entrena 100 épocas y se mira qué cambiaría con 60,
con 80 y con 100, para que la decisión de subir o no se tome sobre números y no
sobre la impresión de que "le falta un poco".

Es un arnés de medición para decidir un diseño, no de verificación: no tiene
criterio de aprobado sobre lo que mide. El programa no cambia.

Por qué una sola corrida de 100 épocas sirve para los tres cortes. Nada del
entrenamiento depende del total de épocas: no hay calendario de la tasa, los
datos y la permutación de cada época salen de la semilla y del número de época,
y `epocas_max` solo decide cuándo una red se da por terminada
(`entrenamiento.avanzar_epoca`). Así que las primeras 60 épocas de una corrida
de 100 son, bit a bit, las de una corrida de 60. Comprobado leyendo el código
antes de medir; si algún día entra un calendario de la tasa, esta suposición
deja de valer y las tablas de aquí dejan de decir lo que dicen.

Cómo se construyen las redes. Como las construye el programa y no de otra
manera: `entrenamiento.crear_enjambre` con el módulo entero y todas sus casillas
marcadas, que es lo que el alumno ve al abrir. Así cada red es la base cambiada
solo en el valor de su módulo (D85, D88, D97) y el enjambre comparte datos,
permutación y semilla. Las redes de un módulo se entrenan juntas, en la misma
corrida, igual que en el programa.

Las cuatro redes de la base —la RNN simple de Celda, la de 64 unidades de
Unidades, la de "por omisión" de Inicialización y la de tanh de Activación— son
la misma red y se entrenan cuatro veces, una por módulo. No se reaprovecha
ninguna: cada tabla dice lo que esa corrida midió, sin que haya que creerse que
dos filas son la misma.

Y de paso esas cuatro corridas son el control de la medición, porque tienen que
dar lo mismo por tres motivos independientes: la base se construye igual en los
cuatro módulos, el enjambre comparte datos y permutación, y la GPU repite la
corrida. En la medición de las 100 épocas dieron la misma pérdida final con
cinco decimales en los quince pares de perilla y semilla, y la misma época de
aprendizaje en todos. Si una tabla difiere de otra en la fila de la base, lo que
falla es uno de esos tres motivos y las demás filas tampoco son comparables.

Qué se anota de cada red: la serie de pérdidas de prueba de todas sus épocas, de
la que sale la época en que aprende (D60), y si divergió y en cuál (D56).

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/epocas_suma.py
    PYTHONPATH=. python experimentos/epocas_suma.py --cpu
    PYTHONPATH=. python experimentos/epocas_suma.py --solo-tablas

Lo crudo se guarda en `resultados/epocas_suma.json` a medida que sale y una
corrida nueva se salta lo que ya está: son sesenta corridas de enjambre y cerca
de una hora, y una interrupción no debería tirar lo hecho. Las tablas se
escriben en `resultados/epocas_suma.txt` y en la consola. Ese directorio va al
`.gitignore` porque es regenerable (D47).
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch


def _pedir_redondeo() -> bool:
    """Pide que las operaciones en float32 redondeen a cero los subnormales, y
    devuelve si PyTorch lo aceptó.

    Se llama al importar el módulo y no en `main` por lo que explica D82:
    `torch.set_flush_denormal` cambia el modo del hilo que lo llama y de ningún
    otro, y los hilos de trabajo de PyTorch heredan el modo del hilo que los
    creó, así que pedirlo cuando el grupo de hilos ya existe deja sin redondear
    la mayor parte del trabajo. El programa lo pide igual, así que medir sin él
    mediría otra cosa."""
    return bool(torch.set_flush_denormal(True))


REDONDEO_ACEPTADO = _pedir_redondeo()

_AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(_AQUI.parent))

import config
import enjambre as gen
import entrenamiento

RUTA_RESULTADOS = _AQUI / "resultados"
RUTA_CRUDO = RUTA_RESULTADOS / "epocas_suma.json"
RUTA_TABLAS = RUTA_RESULTADOS / "epocas_suma.txt"

PROBLEMA = "suma"
# Los tres valores de la perilla con que se decide: T=50 es la dependencia media
# y T=100 y T=200 las dos largas, que son donde el número de épocas se nota. T=10
# no entra: ahí todas las redes que aprenden lo hacen en las primeras quince
# épocas y ningún corte las separa.
PERILLAS = (50, 100, 200)
# Las mismas cinco de `celdas_suma.py`, para que el corte en 60 épocas de las
# redes de Celda se pueda comparar con `resultados/celdas_suma.txt`.
SEMILLAS = (0, 1, 42, 556, 6226)
EPOCAS = 100
# Los tres números de épocas que se comparan. El primero es el de hoy (D49).
CORTES = (60, 80, 100)


# ── Lo crudo, que sobrevive a una interrupción ───────────────────────────────

def cargar_crudo() -> dict:
    return json.loads(RUTA_CRUDO.read_text()) if RUTA_CRUDO.exists() else {}


def guardar_crudo(crudo: dict) -> None:
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_CRUDO.write_text(json.dumps(crudo, indent=1, ensure_ascii=False))


# ── Una corrida: un módulo entero con una perilla y una semilla ──────────────

def aprendio(perdidas, corte: int):
    """La primera época en que la pérdida de prueba baja del umbral sin pasar
    del corte, o None. Es el criterio de D60, el mismo del resumen del programa,
    y las épocas se cuentan desde uno."""
    for indice, valor in enumerate(perdidas[:corte]):
        if valor < config.UMBRAL_APRENDE:
            return indice + 1
    return None


def corrida(modulo: str, perilla: int, semilla: int,
            dispositivo: str) -> dict:
    """Entrena las redes de un módulo las EPOCAS épocas y devuelve, por red, su
    serie de pérdidas de prueba y su divergencia.

    Todas las casillas van marcadas: es el enjambre que el programa carga al
    entrar en el módulo. Si alguna vez un módulo tuviera más valores que el tope
    del dispositivo, `crear_enjambre` lo rechazaría en lugar de medir un
    enjambre recortado sin decirlo."""
    seleccion = tuple(True for _ in gen.valores(modulo))
    enj = entrenamiento.crear_enjambre(PROBLEMA, perilla, modulo, semilla,
                                       seleccion=seleccion, epocas=EPOCAS,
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
            "perdidas": [h["perdida_prueba"] for h in estado.historial],
            "divergio": divergio,
            "motivo": estado.motivo,
            # La época en que divergió es la última que llegó a correr: de esa
            # época no se guarda copia de los pesos, pero sí sus cifras (D12).
            "epoca_divergencia": len(estado.historial) if divergio else None,
        })
    return {"redes": redes, "segundos": time.perf_counter() - inicio}


def todas_las_corridas(crudo: dict, dispositivo: str) -> None:
    """Las sesenta corridas de enjambre, salteando las que ya están en lo
    crudo."""
    total = len(PERILLAS) * len(config.MODULOS) * len(SEMILLAS)
    hechas = 0
    for perilla in PERILLAS:
        for modulo in config.MODULOS:
            for semilla in SEMILLAS:
                hechas += 1
                clave = f"{modulo}/T{perilla}/s{semilla}/{dispositivo}"
                if clave in crudo:
                    continue
                reloj = time.perf_counter()
                crudo[clave] = corrida(modulo, perilla, semilla, dispositivo)
                guardar_crudo(crudo)
                print(f"  [{hechas}/{total}] {clave}: "
                      f"{time.perf_counter() - reloj:.0f} s", flush=True)


# ── Las tablas ───────────────────────────────────────────────────────────────

ANCHO_MODULO = 16
ANCHO_RED = 14
ANCHO_BLOQUE = 20


def _mediana(valores):
    return statistics.median(valores) if valores else None


def _casos(crudo: dict, modulo: str, perilla: int, variante: int,
           dispositivo: str) -> list:
    """Lo anotado de una red, una por semilla, de las corridas que estén."""
    salida = []
    for semilla in SEMILLAS:
        caso = crudo.get(f"{modulo}/T{perilla}/s{semilla}/{dispositivo}")
        if caso is None:
            continue
        for red in caso["redes"]:
            if red["variante"] == variante:
                salida.append(red)
    return salida


def _bloque(casos: list, corte: int) -> str:
    """Las tres cifras de un corte: cuántas de las cinco aprenden, cuántas
    divergen y la mediana de la época en que aprenden.

    Una red que divergió después del corte no cuenta como divergida en ese
    corte: a esa altura de la corrida todavía estaba entrenando."""
    aprenden = [aprendio(c["perdidas"], corte) for c in casos]
    cuantas = [e for e in aprenden if e is not None]
    divergen = sum(1 for c in casos
                   if c["epoca_divergencia"] is not None
                   and c["epoca_divergencia"] <= corte)
    mediana = _mediana(cuantas)
    texto_mediana = "—" if mediana is None else f"{mediana:.0f}"
    return (f"{len(cuantas)}/{len(casos)}".rjust(5)
            + str(divergen).rjust(5) + texto_mediana.rjust(10))


def tabla_de_perilla(crudo: dict, perilla: int, dispositivo: str,
                     lineas: list) -> None:
    """Una tabla por valor de la perilla: una fila por red de cada módulo y un
    bloque de tres cifras por corte."""
    ancho = ANCHO_MODULO + ANCHO_RED + len(CORTES) * ANCHO_BLOQUE
    lineas.append("")
    lineas.append("=" * ancho)
    lineas.append(f"SUMA · T = {perilla} · {EPOCAS} épocas · semillas "
                  f"{', '.join(str(s) for s in SEMILLAS)} · {dispositivo}")
    lineas.append("  aprende = la pérdida de prueba baja de "
                  f"{config.UMBRAL_APRENDE:g} en alguna época (D60)")
    lineas.append(f"  corte = cuántas épocas tendría la corrida; la de "
                  f"{max(CORTES)} contiene las de "
                  + " y ".join(str(c) for c in CORTES[:-1]))
    lineas.append("  apr = de cuántas semillas aprende · div = en cuántas "
                  "diverge · ép. = mediana de la época")
    lineas.append("=" * ancho)

    encabezado = "módulo".ljust(ANCHO_MODULO) + "red".ljust(ANCHO_RED)
    segunda = " " * (ANCHO_MODULO + ANCHO_RED)
    for corte in CORTES:
        encabezado += f"corte {corte}".rjust(ANCHO_BLOQUE)
        segunda += "apr".rjust(5) + "div".rjust(5) + "ép.".rjust(10)
    lineas.append("  " + encabezado)
    lineas.append("  " + segunda)

    for modulo in config.MODULOS:
        etiqueta_modulo = config.ETIQUETAS_MODULO[modulo]
        for variante, valor in enumerate(gen.valores(modulo)):
            casos = _casos(crudo, modulo, perilla, variante, dispositivo)
            if not casos:
                continue
            fila = (etiqueta_modulo.ljust(ANCHO_MODULO)
                    + valor.etiqueta.ljust(ANCHO_RED))
            for corte in CORTES:
                fila += _bloque(casos, corte)
            lineas.append("  " + fila)
            etiqueta_modulo = ""

    divergencias = []
    for modulo in config.MODULOS:
        for variante, valor in enumerate(gen.valores(modulo)):
            for semilla in SEMILLAS:
                caso = crudo.get(
                    f"{modulo}/T{perilla}/s{semilla}/{dispositivo}")
                if caso is None:
                    continue
                for red in caso["redes"]:
                    if (red["variante"] == variante
                            and red["epoca_divergencia"] is not None):
                        divergencias.append(
                            f"  {config.ETIQUETAS_MODULO[modulo]} · "
                            f"{valor.etiqueta} · semilla {semilla}: época "
                            f"{red['epoca_divergencia']}, {red['motivo']}")
    if divergencias:
        lineas.append("")
        lineas.append("  divergencias, una por una (criterio de D56)")
        lineas.extend(divergencias)


def tabla_tiempo(crudo: dict, lineas: list) -> None:
    """Cuánto costó la medición: las corridas de enjambre que hay y su tiempo
    total."""
    segundos = [caso["segundos"] for caso in crudo.values()]
    if not segundos:
        return
    lineas.append("")
    lineas.append(f"TIEMPO — {len(segundos)} corridas de enjambre, "
                  f"{sum(segundos) / 60:.1f} minutos en total, mediana "
                  f"{statistics.median(segundos):.0f} s por corrida")


def escribir_tablas(crudo: dict, dispositivo: str) -> None:
    lineas = [f"epocas_suma — redondeo de subnormales: "
              f"{'aceptado' if REDONDEO_ACEPTADO else 'NO aceptado'}"]
    for perilla in PERILLAS:
        tabla_de_perilla(crudo, perilla, dispositivo, lineas)
    tabla_tiempo(crudo, lineas)
    texto = "\n".join(lineas) + "\n"
    print(texto)
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_TABLAS.write_text(texto)
    print(f"tablas en {RUTA_TABLAS}")


# ── Arranque ─────────────────────────────────────────────────────────────────

def main() -> int:
    analizador = argparse.ArgumentParser(description=__doc__)
    analizador.add_argument("--cpu", action="store_true",
                            help="fuerza la CPU")
    analizador.add_argument("--solo-tablas", action="store_true",
                            help="rehace las tablas con lo que ya está medido")
    opciones = analizador.parse_args()

    dispositivo = config.DISPOSITIVO_CPU
    if not opciones.cpu and torch.cuda.is_available():
        dispositivo = config.DISPOSITIVO_GPU
    print(f"epocas_suma — {dispositivo} · redondeo de subnormales: "
          f"{'aceptado' if REDONDEO_ACEPTADO else 'NO aceptado'}")

    crudo = cargar_crudo()
    if not opciones.solo_tablas:
        todas_las_corridas(crudo, dispositivo)
    escribir_tablas(crudo, dispositivo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
