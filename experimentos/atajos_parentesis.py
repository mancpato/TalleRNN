"""atajos_parentesis.py — arnés de medición y verificación para TalleRNN

Cuánto acierto da, sola, cada cifra que se puede sacar de una cadena de
paréntesis sin aprender nada. Hace dos cosas a la vez:

Mide el atajo. La profundidad media a lo largo de la cadena distingue algo las
clases y se acepta, porque aprovecharla exige contar y acumular a lo largo de
toda la cadena, que es la habilidad que el problema mide (D3). Pero el umbral de
"aprendió" tiene que quedar por encima de lo que ese atajo logra solo, como en
la suma el umbral de 0.05 quedó por debajo del error de recordar solo la marca
cercana (D60). Así que hay que medirlo antes de fijarlo.

Verifica que no haya fuga. La profundidad final y el número de paréntesis que
abren tienen que quedar en el 50 %, que es adivinar: las dos clases acaban en
profundidad cero por construcción —la balanceada nunca baja de cero y la no
balanceada se recupera de su violación hasta volver a cero—, así que las dos
tienen exactamente L/2 paréntesis que abren y ninguna de las dos cifras puede
decir nada. Si alguna se despega del 50 %, los datos delatan la clase y el
problema deja de medir la dependencia larga que existe para medir, como pasó con
la profundidad máxima antes de igualarla (D2).

El criterio de aprobado, fijado antes de medir: la profundidad final y el número
de paréntesis que abren quedan entre el 48 % y el 52 % en las tres longitudes y
las cinco semillas. El atajo de la profundidad media no tiene criterio: es lo
que se mide para decidir.

Los dos controles del aparato. Un clasificador de una variable con su umbral
ajustado puede engañar de dos maneras opuestas, y hace falta una variable que
cace cada una:

- La profundidad mínima de la cadena clasifica al 100 % por construcción: vale
  -1 en toda cadena no balanceada, porque ahí está su violación, y cero o más en
  toda balanceada. Si el buscador de umbral no la encuentra, no encontraría
  tampoco el atajo que se está midiendo y un 50 % no significaría nada.
- Una variable sorteada al azar, independiente de la clase, tiene que quedar en
  el 50 % en prueba. Es el control de que ajustar el umbral en el conjunto de
  entrenamiento no se filtra al de prueba: con diez mil cadenas, el mejor umbral
  sobre ruido acierta algo más de la mitad en entrenamiento y nada en prueba. Si
  también subiera en prueba, los aciertos de los otros tres estarían inflados por
  el ajuste y no por la cifra.

Cómo se ajusta el umbral. Sobre el conjunto de entrenamiento, el óptimo exacto y
no una búsqueda: los valores se ordenan y se prueban todos los cortes posibles
entre dos valores distintos, con las dos orientaciones —por encima del corte
está la clase balanceada, o por debajo—, con sumas acumuladas de las etiquetas.
Después ese umbral y esa orientación se aplican al conjunto de prueba, que es el
único número que se reporta. Las dos orientaciones hacen falta porque el atajo
no dice de antemano hacia qué lado cae cada clase.

Las cadenas no se generan aquí: salen de `datos.cargar_parentesis`, las mismas
que ven las redes, y de sus tensores de entrada se recuperan los movimientos
—abre vale +1 y cierra -1— con los dos canales de D99. Medir sobre cadenas
construidas aparte mediría otro problema.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/atajos_parentesis.py

Todo es CPU y cuesta segundos, así que no hay crudo que guardar ni corrida que
reanudar. La tabla se escribe en `resultados/atajos_parentesis.txt` y en la
consola.
"""

import statistics
import sys
from pathlib import Path

import torch

_AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(_AQUI.parent))

import config
import datos

RUTA_RESULTADOS = _AQUI / "resultados"
RUTA_TABLAS = RUTA_RESULTADOS / "atajos_parentesis.txt"

# Las tres longitudes del control (D4) y las cinco semillas con que se midió
# `epocas_parentesis.py`, para que las dos mediciones hablen de las mismas
# cadenas.
PERILLAS = config.PERILLAS["parentesis"]
SEMILLAS = (0, 1, 42, 556, 6226)

# El criterio de aprobado de las dos cifras que no pueden decir nada. La banda
# es estrecha porque esas dos cifras no tienen ruido: valen lo mismo en toda
# cadena de las dos clases, así que su acierto es exactamente el de predecir
# siempre la clase mayoritaria, que con las clases mitad y mitad es el 50 %.
MINIMO_SIN_FUGA = 0.48
MAXIMO_SIN_FUGA = 0.52

# La banda del control de la variable al azar es más ancha, y no por aflojarla:
# esa variable sí tiene ruido muestral. Con 2 000 cadenas de prueba y clases
# mitad y mitad, la desviación estándar del acierto es la raíz de 0.25/2000, es
# decir 1.1 puntos, así que con quince casos uno a dos puntos del 50 % es lo
# normal y no dice nada. La banda se pone en tres desviaciones y media, unos
# cuatro puntos. Lo que este control tiene que cazar es que ajustar el umbral en
# entrenamiento se filtre al conjunto de prueba, y eso no se ve como un caso
# bajo: se ve como un sesgo hacia arriba en todos, que es lo que la comparación
# entre entrenamiento y prueba de abajo mide.
MINIMO_AZAR = 0.46
MAXIMO_AZAR = 0.54

# Los tres umbrales entre los que se elige el de "aprendió", y el margen que
# tiene que dejar sobre el mejor acierto del atajo.
UMBRALES_CANDIDATOS = (0.90, 0.95, 0.99)
MARGEN_SOBRE_EL_ATAJO = 0.05


# ── Las cifras que se sacan de una cadena ────────────────────────────────────

def movimientos(entrada: torch.Tensor) -> torch.Tensor:
    """Los movimientos de cada cadena a partir de la entrada que ve la red: +1
    donde abre un paréntesis y -1 donde cierra. El canal 0 marca el que abre
    (D99)."""
    return torch.where(entrada[:, :, 0] > 0.5, 1, -1)


def cifras_de_las_cadenas(entrada: torch.Tensor, g: torch.Generator) -> dict:
    """Las cinco variables de una sola cifra por cadena: el atajo que se mide,
    las dos que no pueden decir nada y los dos controles del aparato.

    La profundidad es la suma acumulada de los movimientos, es decir cuántos
    paréntesis quedan abiertos después de cada símbolo."""
    pasos = movimientos(entrada)
    profundidad = pasos.cumsum(dim=1).to(torch.float64)
    return {
        "profundidad media": profundidad.mean(dim=1),
        "profundidad final": profundidad[:, -1],
        "paréntesis que abren": (pasos > 0).sum(dim=1).to(torch.float64),
        "profundidad mínima": profundidad.min(dim=1).values,
        "variable al azar": torch.rand(entrada.shape[0], generator=g,
                                       dtype=torch.float64),
    }


# ── El clasificador de una variable ──────────────────────────────────────────

def ajustar_umbral(valores: torch.Tensor, etiquetas: torch.Tensor) -> tuple:
    """El umbral y la orientación que más aciertan sobre estos datos, y ese
    acierto. Devuelve `(umbral, mayor_es_balanceada, acierto)`.

    Es el óptimo exacto sobre todos los cortes posibles, no una búsqueda: los
    valores se ordenan y, para cada frontera entre dos valores distintos, el
    número de aciertos sale de las sumas acumuladas de las etiquetas. Cortar
    dentro de un grupo de valores iguales no se permite, porque ese umbral no se
    podría aplicar después: separaría cadenas que tienen la misma cifra.

    La orientación `mayor_es_balanceada` dice que las cadenas con el valor por
    encima del umbral se predicen balanceadas; la contraria, que se predicen no
    balanceadas. Las dos se prueban porque el atajo no dice de antemano hacia
    qué lado cae cada clase."""
    n = valores.numel()
    orden = torch.argsort(valores)
    ordenados = valores[orden]
    balanceadas = (etiquetas[orden] == config.CLASE_BALANCEADA).to(torch.float64)
    total_balanceadas = float(balanceadas.sum())

    # Fronteras donde el valor cambia: k es cuántas cadenas quedan por debajo.
    cambia = ordenados[1:] != ordenados[:-1]
    fronteras = torch.nonzero(cambia, as_tuple=True)[0] + 1
    if fronteras.numel() == 0:
        # Una sola cifra para todas las cadenas: no hay nada que cortar y lo
        # mejor que se puede hacer es predecir siempre la clase mayoritaria.
        mejor = max(total_balanceadas, n - total_balanceadas) / n
        return float(ordenados[0]), True, mejor

    acumuladas = balanceadas.cumsum(dim=0)
    # Con la orientación "mayor es balanceada": aciertan las no balanceadas que
    # quedan por debajo del corte y las balanceadas que quedan por encima.
    debajo_balanceadas = acumuladas[fronteras - 1]
    aciertos_mayor = ((fronteras.to(torch.float64) - debajo_balanceadas)
                      + (total_balanceadas - debajo_balanceadas))
    aciertos = torch.maximum(aciertos_mayor, n - aciertos_mayor)
    indice = int(torch.argmax(aciertos))
    k = int(fronteras[indice])
    umbral = float((ordenados[k - 1] + ordenados[k]) / 2.0)
    mayor_es_balanceada = bool(aciertos_mayor[indice] >= n - aciertos_mayor[indice])
    return umbral, mayor_es_balanceada, float(aciertos[indice]) / n


def acierto(valores: torch.Tensor, etiquetas: torch.Tensor, umbral: float,
            mayor_es_balanceada: bool) -> float:
    """El acierto de un umbral ya fijado sobre otro conjunto."""
    prediccion = (valores > umbral) if mayor_es_balanceada else (valores <= umbral)
    clase = torch.where(prediccion, config.CLASE_BALANCEADA,
                        config.CLASE_NO_BALANCEADA)
    return float((clase == etiquetas).to(torch.float64).mean())


def medir(perilla: int, semilla: int) -> dict:
    """El acierto en prueba de cada variable, con su umbral ajustado en
    entrenamiento. Las cadenas son las que ven las redes."""
    d = datos.cargar_parentesis(semilla, perilla)
    # El azar de la variable de control sale de su propio generador, sembrado
    # con la semilla del conjunto, para que la medición se repita igual.
    g = torch.Generator().manual_seed(semilla)
    entrenamiento = cifras_de_las_cadenas(d.entrada_entrenamiento, g)
    prueba = cifras_de_las_cadenas(d.entrada_prueba, g)

    salida = {}
    for nombre in entrenamiento:
        umbral, orientacion, en_entrenamiento = ajustar_umbral(
            entrenamiento[nombre], d.objetivo_entrenamiento)
        salida[nombre] = {
            "umbral": umbral,
            "mayor_es_balanceada": orientacion,
            "entrenamiento": en_entrenamiento,
            "prueba": acierto(prueba[nombre], d.objetivo_prueba, umbral,
                              orientacion),
        }
    return salida


# ── La tabla ─────────────────────────────────────────────────────────────────

VARIABLES_MEDIDAS = ("profundidad media",)
VARIABLES_SIN_FUGA = ("profundidad final", "paréntesis que abren")
CONTROLES = ("profundidad mínima", "variable al azar")
ANCHO_NOMBRE = 24


def tabla(medido: dict, lineas: list) -> None:
    """Una fila por variable y por longitud, con la mediana y el máximo del
    acierto en prueba sobre las cinco semillas."""
    lineas.append("")
    lineas.append("=" * 78)
    lineas.append("PARÉNTESIS · acierto de un clasificador de una sola cifra "
                  "de la cadena")
    lineas.append(f"  semillas {', '.join(str(s) for s in SEMILLAS)} · umbral "
                  "ajustado en entrenamiento, acierto en prueba")
    lineas.append("  la línea base es 50 %, que es adivinar")
    lineas.append("=" * 78)
    lineas.append("  " + "cifra de la cadena".ljust(ANCHO_NOMBRE)
                  + "L".rjust(5) + "mediana".rjust(12) + "máximo".rjust(12)
                  + "  papel")

    papeles = [(VARIABLES_MEDIDAS, "el atajo (D3): se mide"),
               (VARIABLES_SIN_FUGA, "no puede decir nada"),
               (CONTROLES[:1], "control: clasifica al 100 %"),
               (CONTROLES[1:], "control: sin información")]
    for nombres, papel in papeles:
        for nombre in nombres:
            etiqueta = nombre
            for perilla in PERILLAS:
                valores = [medido[(perilla, s)][nombre]["prueba"]
                           for s in SEMILLAS]
                lineas.append(
                    "  " + etiqueta.ljust(ANCHO_NOMBRE)
                    + str(perilla).rjust(5)
                    + f"{statistics.median(valores):.1%}".rjust(12)
                    + f"{max(valores):.1%}".rjust(12)
                    + ("  " + papel if etiqueta else ""))
                etiqueta = ""
        lineas.append("")


def revisar_fuga(medido: dict, lineas: list) -> bool:
    """Comprueba el criterio de las dos cifras que no pueden decir nada, en
    todas las longitudes y semillas. Devuelve si pasa."""
    fuera = []
    for nombre in VARIABLES_SIN_FUGA:
        for perilla in PERILLAS:
            for semilla in SEMILLAS:
                valor = medido[(perilla, semilla)][nombre]["prueba"]
                if not MINIMO_SIN_FUGA <= valor <= MAXIMO_SIN_FUGA:
                    fuera.append(f"  {nombre} · L = {perilla} · semilla "
                                 f"{semilla}: {valor:.1%}")
    lineas.append(f"FUGA EN LOS DATOS — criterio: la profundidad final y los "
                  f"paréntesis que abren entre {MINIMO_SIN_FUGA:.0%} y "
                  f"{MAXIMO_SIN_FUGA:.0%}")
    if fuera:
        lineas.append(f"  FALLA en {len(fuera)} de "
                      f"{len(VARIABLES_SIN_FUGA) * len(PERILLAS) * len(SEMILLAS)} "
                      f"casos:")
        lineas.extend(fuera)
        return False
    lineas.append(f"  pasa en los "
                  f"{len(VARIABLES_SIN_FUGA) * len(PERILLAS) * len(SEMILLAS)} "
                  f"casos")
    return True


def revisar_controles(medido: dict, lineas: list) -> bool:
    """Los dos controles del aparato: la profundidad mínima tiene que clasificar
    al 100 % y la variable al azar quedar en la banda del 50 % que su ruido
    muestral permite. Sin los dos, un 50 % no distingue entre "esta cifra no
    dice nada" y "el buscador de umbral no funciona"."""
    lineas.append("")
    lineas.append("CONTROLES DEL APARATO")
    bien = True
    for perilla in PERILLAS:
        for semilla in SEMILLAS:
            caso = medido[(perilla, semilla)]
            minima = caso["profundidad mínima"]["prueba"]
            azar = caso["variable al azar"]["prueba"]
            if minima < 1.0:
                lineas.append(f"  FALLA la profundidad mínima · L = {perilla} · "
                              f"semilla {semilla}: {minima:.1%}, y tiene que "
                              f"ser 100 %")
                bien = False
            if not MINIMO_AZAR <= azar <= MAXIMO_AZAR:
                lineas.append(f"  FALLA la variable al azar · L = {perilla} · "
                              f"semilla {semilla}: {azar:.1%} en prueba")
                bien = False
    if bien:
        lineas.append(f"  pasan los dos en las tres longitudes y las cinco "
                      f"semillas: la profundidad mínima clasifica al 100 % y la "
                      f"variable al azar se queda entre {MINIMO_AZAR:.0%} y "
                      f"{MAXIMO_AZAR:.0%}, que es el 50 % más tres "
                      f"desviaciones y media de su ruido muestral")
    # El azar en entrenamiento, para que se vea cuánto infla el ajuste del
    # umbral: es la diferencia que el control descarta.
    en_entrenamiento = [medido[(p, s)]["variable al azar"]["entrenamiento"]
                        for p in PERILLAS for s in SEMILLAS]
    en_prueba = [medido[(p, s)]["variable al azar"]["prueba"]
                 for p in PERILLAS for s in SEMILLAS]
    lineas.append(f"  la variable al azar, mediana: "
                  f"{statistics.median(en_entrenamiento):.1%} en entrenamiento, "
                  f"donde se ajustó el umbral, y "
                  f"{statistics.median(en_prueba):.1%} en prueba")
    return bien


def elegir_umbral(medido: dict, lineas: list):
    """El umbral de "aprendió" de los paréntesis: el menor de los candidatos que
    queda al menos el margen por encima del mejor acierto del atajo, sobre todas
    las longitudes y semillas. Es el análogo de D60, que en la suma puso el
    umbral por debajo de lo que logra el atajo de recordar solo la marca
    cercana."""
    peor = max(medido[(p, s)]["profundidad media"]["prueba"]
               for p in PERILLAS for s in SEMILLAS)
    lineas.append("")
    lineas.append("EL UMBRAL DE \"APRENDIÓ\"")
    lineas.append(f"  mejor acierto del atajo de la profundidad media, sobre "
                  f"las tres longitudes y las cinco semillas: {peor:.1%}")
    lineas.append(f"  hace falta {MARGEN_SOBRE_EL_ATAJO:.0%} de margen, así que "
                  f"el umbral tiene que llegar a {peor + MARGEN_SOBRE_EL_ATAJO:.1%}")
    elegido = None
    for candidato in UMBRALES_CANDIDATOS:
        cumple = candidato >= peor + MARGEN_SOBRE_EL_ATAJO
        lineas.append(f"    {candidato:.0%}: "
                      + ("vale" if cumple else "no deja el margen"))
        if cumple and elegido is None:
            elegido = candidato
    if elegido is None:
        lineas.append("  ninguno de los candidatos deja el margen")
    else:
        lineas.append(f"  umbral: {elegido:.0%}")
    return elegido


def main() -> int:
    print("atajos_parentesis — cpu")
    medido = {}
    for perilla in PERILLAS:
        for semilla in SEMILLAS:
            medido[(perilla, semilla)] = medir(perilla, semilla)
            print(f"  L = {perilla}, semilla {semilla}: listo", flush=True)

    lineas = ["atajos_parentesis — el acierto de las cifras que se sacan de la "
              "cadena sin aprender"]
    tabla(medido, lineas)
    sin_fuga = revisar_fuga(medido, lineas)
    controles = revisar_controles(medido, lineas)
    elegido = elegir_umbral(medido, lineas)

    lineas.append("")
    lineas.append("=" * 78)
    if sin_fuga and controles:
        lineas.append("TODO PASA" + (f" · umbral de \"aprendió\": {elegido:.0%}"
                                     if elegido else ""))
    else:
        lineas.append("FALLA — mira las líneas de arriba")
    lineas.append("=" * 78)

    texto = "\n".join(lineas) + "\n"
    print(texto)
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_TABLAS.write_text(texto)
    print(f"tabla en {RUTA_TABLAS}")
    return 0 if sin_fuga and controles else 1


if __name__ == "__main__":
    sys.exit(main())
