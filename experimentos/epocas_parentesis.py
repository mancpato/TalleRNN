"""epocas_parentesis.py — arnés de medición para TalleRNN

Cuántas épocas necesitan los paréntesis, con qué valores de la perilla y a
partir de qué acierto se puede decir que una red "aprendió". Cuando se escribió,
las tres cosas eran provisionales: `config.EPOCAS["parentesis"]` decía 40 sin
que ninguna medición lo respaldara, los valores de L venían de D4, que los
eligió por cómo se generan las cadenas y no por lo que las redes hacen con
ellas, y el umbral de 0.05 de la suma (D60) no tiene equivalente con entropía
cruzada binaria. Aquí se entrena 100 épocas y se mira qué cambiaría con 60, con
80 y con 100, y qué separa a las redes si el corte del acierto se pone en 90 %,
en 95 % o en 99 %.

Lo que se decidió con esta tabla: 60 épocas (D144) y los tres valores de L de
antes, ya no por construcción sino por lo que cada uno enseña (D145). El umbral
salió en el 90 %, pero no de aquí: lo fija `atajos_parentesis.py`, midiendo
cuánto acierta el atajo del problema (D143).

Es un arnés de medición para decidir un diseño, no de verificación: no tiene
criterio de aprobado sobre lo que mide. El programa no cambia; de hecho no hizo
falta tocar el motor, que ya entrena los paréntesis con un logit y entropía
cruzada binaria (D7), anota el acierto de prueba de cada época y evalúa en cada
época el conjunto de longitud 2L (spec §5.2).

Por qué una sola corrida de 100 épocas sirve para los tres cortes. Nada del
entrenamiento depende del total de épocas: no hay calendario de la tasa, el
conjunto de los paréntesis es fijo y la permutación de cada época sale de la
semilla, de la perilla y del número de época, y `epocas_max` solo decide cuándo
una red se da por terminada (`entrenamiento.avanzar_epoca`). Así que las
primeras 60 épocas de una corrida de 100 son las de una corrida de 60. Es el
mismo argumento de `epocas_suma.py`, comprobado otra vez en el código antes de
medir; si algún día entra un calendario de la tasa, deja de valer.

La tasa es la única que hay, Adam con 1e-3 (`config.TASA_ADAM`): la
especificación la pone igual en los cuatro problemas y en `config.py` no hay
ninguna propia de los paréntesis, así que no hay dos tasas que comparar.

Cómo se construyen las redes. Como las construye el programa:
`entrenamiento.crear_enjambre` con el módulo entero y todas sus casillas
marcadas, que es lo que el alumno ve al abrir. Cada red es la base cambiada solo
en el valor de su módulo (D85, D88, D97) y el enjambre comparte datos,
permutación y semilla. Las redes de un módulo se entrenan juntas, en la misma
corrida.

Las cuatro redes de la base —la RNN simple de Celda, la de 64 unidades de
Unidades, la de "por omisión" de Inicialización y la de tanh de Activación— son
la misma red y se entrenan cuatro veces, una por módulo (D85, D97). No se
reaprovecha ninguna, y de paso esas cuatro corridas son el control de la
medición: tienen que dar lo mismo por tres motivos independientes —la base se
construye igual en los cuatro módulos, el enjambre comparte datos y permutación,
y la GPU repite la corrida—. Si una tabla difiere de otra en la fila de la base,
lo que falla es uno de esos tres motivos y las demás filas tampoco son
comparables. `comparar_bases` lo escribe al pie de las tablas.

Qué se anota de cada red, época por época: el acierto de prueba, la entropía
cruzada de prueba y el acierto sobre cadenas de longitud 2L. De ahí sale la
época en que el acierto cruza cada umbral y, en la mejor época de acierto en L,
el acierto en L y en 2L con que se compara la generalización en longitud. El
acierto en 2L de la mejor época es el que esos pesos dieron: el motor lo evalúa
en la misma época (`_entrenar_una_epoca`), así que no hay que recargar pesos de
ninguna copia. Y si divergió, en qué época (D56).

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/epocas_parentesis.py
    PYTHONPATH=. python experimentos/epocas_parentesis.py --cpu
    PYTHONPATH=. python experimentos/epocas_parentesis.py --solo-tablas

Lo crudo se guarda en `resultados/epocas_parentesis.json` a medida que sale y
una corrida nueva se salta lo que ya está: son sesenta corridas de enjambre y
una interrupción no debería tirar lo hecho. Las tablas se escriben en
`resultados/epocas_parentesis.txt` y en la consola.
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
RUTA_CRUDO = RUTA_RESULTADOS / "epocas_parentesis.json"
RUTA_TABLAS = RUTA_RESULTADOS / "epocas_parentesis.txt"

PROBLEMA = "parentesis"
# Los tres valores del control de los paréntesis, tal como están hoy (D4).
PERILLAS = config.PERILLAS[PROBLEMA]
# Las mismas cinco semillas de la suma, para que las dos mediciones se puedan
# leer una al lado de la otra.
SEMILLAS = (0, 1, 42, 556, 6226)
EPOCAS = 100
# Los tres números de épocas que se comparan. Las 40 que `config.py` traía
# entonces no entran: eran provisionales y no las respaldaba ninguna medición,
# y el de la suma es 60 (D134). El corte de 60 es el que se eligió (D144).
CORTES = (60, 80, 100)
# Los tres aciertos de prueba con que se prueba el criterio de "aprendió". No
# hay uno heredado: el de la suma es un umbral sobre el error cuadrático (D60) y
# aquí la métrica es el acierto, cuya línea base es 50 % (spec §5.2).
UMBRALES = (0.90, 0.95, 0.99)


# ── Lo crudo, que sobrevive a una interrupción ───────────────────────────────

def cargar_crudo() -> dict:
    return json.loads(RUTA_CRUDO.read_text()) if RUTA_CRUDO.exists() else {}


def guardar_crudo(crudo: dict) -> None:
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_CRUDO.write_text(json.dumps(crudo, indent=1, ensure_ascii=False))


# ── Una corrida: un módulo entero con una perilla y una semilla ──────────────

def epoca_umbral(aciertos, umbral: float, corte: int):
    """La primera época en que el acierto de prueba llega al umbral sin pasar
    del corte, o None. Las épocas se cuentan desde uno."""
    for indice, valor in enumerate(aciertos[:corte]):
        if valor >= umbral:
            return indice + 1
    return None


def mejor_epoca(aciertos, corte: int):
    """La época de mayor acierto de prueba en L dentro del corte, la primera si
    hay empate. Es la que da el par de aciertos con que se compara L contra 2L:
    con otra época la comparación mezclaría dos momentos del entrenamiento."""
    recorte = aciertos[:corte]
    if not recorte:
        return None
    return recorte.index(max(recorte)) + 1


def corrida(modulo: str, perilla: int, semilla: int,
            dispositivo: str) -> dict:
    """Entrena las redes de un módulo las EPOCAS épocas y devuelve, por red, sus
    series de acierto en L, entropía cruzada de prueba y acierto en 2L, y su
    divergencia.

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
            "aciertos": [h["metrica_prueba"] for h in estado.historial],
            "entropias": [h["perdida_prueba"] for h in estado.historial],
            "aciertos_doble": [h["acierto_doble"] for h in estado.historial],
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
                clave = f"{modulo}/L{perilla}/s{semilla}/{dispositivo}"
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
ANCHO_UMBRAL = 13   # "5/5" y la mediana de la época
ANCHO_CIFRA = 9


def _mediana(valores):
    return statistics.median(valores) if valores else None


def _casos(crudo: dict, modulo: str, perilla: int, variante: int,
           dispositivo: str) -> list:
    """Lo anotado de una red, una por semilla, de las corridas que estén."""
    salida = []
    for semilla in SEMILLAS:
        caso = crudo.get(f"{modulo}/L{perilla}/s{semilla}/{dispositivo}")
        if caso is None:
            continue
        for red in caso["redes"]:
            if red["variante"] == variante:
                salida.append(red)
    return salida


def _fila(casos: list, corte: int) -> str:
    """Las cifras de una red en un corte: por cada umbral, de cuántas semillas
    llega y la mediana de la época en que llega; cuántas divergen; y las
    medianas del acierto en L, del acierto en 2L y de la entropía cruzada, las
    tres en la mejor época de acierto en L de cada semilla.

    Una red que divergió después del corte no cuenta como divergida en ese
    corte: a esa altura de la corrida todavía estaba entrenando. De una red
    divergida sí se leen sus épocas: las que corrió antes de divergir son las
    mismas que habría corrido sin divergir."""
    texto = ""
    for umbral in UMBRALES:
        epocas = [epoca_umbral(c["aciertos"], umbral, corte) for c in casos]
        llegan = [e for e in epocas if e is not None]
        mediana = _mediana(llegan)
        texto += (f"{len(llegan)}/{len(casos)}".rjust(5)
                  + ("—" if mediana is None else f"{mediana:.0f}").rjust(8))

    divergen = sum(1 for c in casos
                   if c["epoca_divergencia"] is not None
                   and c["epoca_divergencia"] <= corte)
    texto += str(divergen).rjust(5)

    en_l, en_doble, entropias = [], [], []
    for caso in casos:
        epoca = mejor_epoca(caso["aciertos"], corte)
        if epoca is None:
            continue
        en_l.append(caso["aciertos"][epoca - 1])
        en_doble.append(caso["aciertos_doble"][epoca - 1])
        entropias.append(caso["entropias"][epoca - 1])
    for valores, decimales in ((en_l, 3), (en_doble, 3), (entropias, 4)):
        mediana = _mediana(valores)
        texto += ("—" if mediana is None
                  else f"{mediana:.{decimales}f}").rjust(ANCHO_CIFRA)
    return texto


def tabla(crudo: dict, perilla: int, corte: int, dispositivo: str,
          lineas: list) -> None:
    """Una tabla por valor de la perilla y corte de épocas: una fila por red de
    cada módulo."""
    ancho = (ANCHO_MODULO + ANCHO_RED + len(UMBRALES) * ANCHO_UMBRAL
             + 5 + 3 * ANCHO_CIFRA)
    lineas.append("")
    lineas.append("=" * ancho)
    lineas.append(f"PARÉNTESIS · L = {perilla} · corte {corte} épocas de "
                  f"{EPOCAS} · semillas "
                  f"{', '.join(str(s) for s in SEMILLAS)} · {dispositivo}")
    lineas.append(f"  línea base: acierto {config.LINEA_BASE_PARENTESIS_ACIERTO:.0%}"
                  f", entropía cruzada ln 2 = "
                  f"{config.LINEA_BASE_PARENTESIS_ENTROPIA:.4f}")
    lineas.append("  90 %, 95 %, 99 % = de cuántas semillas el acierto de "
                  "prueba llega, y mediana de la época")
    lineas.append("  div = en cuántas diverge · ac L, ac 2L, ent = medianas en "
                  "la mejor época de acierto en L")
    lineas.append("=" * ancho)

    encabezado = "módulo".ljust(ANCHO_MODULO) + "red".ljust(ANCHO_RED)
    segunda = " " * (ANCHO_MODULO + ANCHO_RED)
    for umbral in UMBRALES:
        encabezado += f"{umbral:.0%}".rjust(ANCHO_UMBRAL)
        segunda += "n".rjust(5) + "ép.".rjust(8)
    encabezado += " " * 5 + "medianas".rjust(3 * ANCHO_CIFRA)
    segunda += "div".rjust(5) + ("ac L".rjust(ANCHO_CIFRA)
                                 + "ac 2L".rjust(ANCHO_CIFRA)
                                 + "ent".rjust(ANCHO_CIFRA))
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
                          + _fila(casos, corte))
            etiqueta_modulo = ""


def divergencias(crudo: dict, perilla: int, dispositivo: str,
                 lineas: list) -> None:
    """Las divergencias de un valor de la perilla, una por una, con la época en
    que ocurrieron (criterio de D56). No dependen del corte, así que van una
    sola vez por perilla."""
    sueltas = []
    for modulo in config.MODULOS:
        for variante, valor in enumerate(gen.valores(modulo)):
            for semilla in SEMILLAS:
                caso = crudo.get(
                    f"{modulo}/L{perilla}/s{semilla}/{dispositivo}")
                if caso is None:
                    continue
                for red in caso["redes"]:
                    if (red["variante"] == variante
                            and red["epoca_divergencia"] is not None):
                        sueltas.append(
                            f"  {config.ETIQUETAS_MODULO[modulo]} · "
                            f"{valor.etiqueta} · semilla {semilla}: época "
                            f"{red['epoca_divergencia']}, {red['motivo']}")
    if sueltas:
        lineas.append("")
        lineas.append(f"  divergencias con L = {perilla}, una por una "
                      "(criterio de D56)")
        lineas.extend(sueltas)


def generalizacion(crudo: dict, dispositivo: str, lineas: list) -> None:
    """En cuántas corridas el acierto con cadenas de longitud 2L queda por
    debajo del acierto en L, que es la lección de §5.2: la red no aprendió la
    regla, sino algo que funciona hasta la longitud que vio.

    Una corrida es un par de red y semilla, y la comparación se hace en la mejor
    época de acierto en L con el corte de 100 épocas, que es la corrida
    completa."""
    corte = max(CORTES)
    lineas.append("")
    lineas.append(f"GENERALIZACIÓN EN LONGITUD — en cuántas corridas el "
                  f"acierto en 2L queda por debajo del de L")
    lineas.append(f"  en la mejor época de acierto en L, con el corte de "
                  f"{corte} épocas; una corrida es una red con una semilla")
    totales_debajo, totales = 0, 0
    for perilla in PERILLAS:
        debajo, cuantas, caidas = 0, 0, []
        for modulo in config.MODULOS:
            for variante in range(len(gen.valores(modulo))):
                for caso in _casos(crudo, modulo, perilla, variante,
                                   dispositivo):
                    epoca = mejor_epoca(caso["aciertos"], corte)
                    if epoca is None:
                        continue
                    cuantas += 1
                    caida = (caso["aciertos"][epoca - 1]
                             - caso["aciertos_doble"][epoca - 1])
                    caidas.append(caida)
                    if caida > 0.0:
                        debajo += 1
        if not cuantas:
            continue
        totales_debajo += debajo
        totales += cuantas
        lineas.append(f"  L = {perilla}: {debajo} de {cuantas} corridas; "
                      f"mediana de la caída {_mediana(caidas):+.3f}, "
                      f"peor {max(caidas):+.3f}")
    if totales:
        lineas.append(f"  en total: {totales_debajo} de {totales} corridas")


def comparar_bases(crudo: dict, dispositivo: str, lineas: list) -> None:
    """El control de la medición: la red base se entrena cuatro veces, una por
    módulo, y las cuatro corridas tienen que dar la misma serie de aciertos. Si
    no la dan, las filas de dos tablas distintas no son comparables y el motivo
    está en uno de los tres que el encabezado del módulo enumera."""
    lineas.append("")
    lineas.append("CONTROL — la red base, entrenada cuatro veces, una por "
                  "módulo")
    bases = {config.MODULO_CELDA: 0, config.MODULO_UNIDADES: 2,
             config.MODULO_INICIALIZACION: 0, config.MODULO_ACTIVACION: 0}
    for perilla in PERILLAS:
        for semilla in SEMILLAS:
            series = []
            for modulo, variante in bases.items():
                casos = [
                    red for red in
                    crudo.get(f"{modulo}/L{perilla}/s{semilla}/{dispositivo}",
                              {}).get("redes", [])
                    if red["variante"] == variante]
                if casos:
                    series.append((modulo, casos[0]["aciertos"]))
            if len(series) < 2:
                continue
            referencia = series[0][1]
            distintas = [modulo for modulo, serie in series[1:]
                         if serie != referencia]
            if distintas:
                lineas.append(f"  L = {perilla}, semilla {semilla}: DIFIEREN "
                              f"de {series[0][0]}: {', '.join(distintas)}")
    lineas.append("  (sin líneas arriba, las cuatro coinciden en todas las "
                  "perillas y semillas)")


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
    lineas = [f"epocas_parentesis — redondeo de subnormales: "
              f"{'aceptado' if REDONDEO_ACEPTADO else 'NO aceptado'}"]
    for perilla in PERILLAS:
        for corte in CORTES:
            tabla(crudo, perilla, corte, dispositivo, lineas)
        divergencias(crudo, perilla, dispositivo, lineas)
    generalizacion(crudo, dispositivo, lineas)
    comparar_bases(crudo, dispositivo, lineas)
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
    print(f"epocas_parentesis — {dispositivo} · redondeo de subnormales: "
          f"{'aceptado' if REDONDEO_ACEPTADO else 'NO aceptado'}")

    crudo = cargar_crudo()
    if not opciones.solo_tablas:
        todas_las_corridas(crudo, dispositivo)
    escribir_tablas(crudo, dispositivo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
