"""atajo_manchas.py — arnés de medición para TalleRNN

Dos cosas que la medición de `epocas_manchas.py` dejó por responder, antes de
fijar el criterio de "aprendió" de las manchas:

1. Qué logra un atajo lineal: la regresión por mínimos cuadrados, con término
   independiente, del valor de dentro de 12 meses sobre los W valores de la
   ventana. Se ajusta en el tramo de entrenamiento y se mide en el de prueba con
   la medida de D5, al lado de la persistencia. En la suma y en los paréntesis el
   umbral de "aprendió" se puso por encima de lo que logra un atajo (D60,
   D143); aquí todas las redes le ganan a la persistencia entre las épocas 1 y 3,
   así que hace falta un atajo más fuerte con que compararlas.
   Se miden dos: sin regularizar, y con ridge. El peso de ridge se elige en la
   parte final del tramo de entrenamiento (el último `FRACCION_VALIDACION` de
   sus ventanas, en orden cronológico, ajustando con lo anterior) y nunca en la
   prueba; con el peso elegido se reajusta con todo el entrenamiento. El término
   independiente no se penaliza.
2. La dispersión entre semillas: del `.json` de `epocas_manchas.py`, sin volver a
   entrenar, el mínimo, la mediana y el máximo sobre las cinco semillas de la
   medida en la mejor época y en la última del corte de 60 épocas, por módulo,
   red y W.

Comprobación del atajo, por dos rutas independientes. La primera ajusta con
`numpy.linalg.lstsq` sobre los tensores de `datos.cargar_manchas`. La segunda
rehace las ventanas desde el CSV con el módulo `csv`, sin pasar por `datos.py`, y
resuelve las ecuaciones normales con `numpy.linalg.solve` en float64. El control
negativo es la segunda ruta con horizonte de 11 meses, que tiene que quedar
fuera de la tolerancia.

Es un arnés de medición, no de verificación de la interfaz. Se corre desde la
raíz, con el entorno activado:

    PYTHONPATH=. python experimentos/atajo_manchas.py

Escribe `resultados/atajo_manchas.txt` y lo imprime.
"""

import csv
import sys
from pathlib import Path

import numpy as np

_AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(_AQUI.parent))

import config
import datos
import enjambre as gen
import epocas_manchas as em

RUTA_TABLAS = em.RUTA_RESULTADOS / "atajo_manchas.txt"
CORTE = 60
FRACCION_VALIDACION = 0.2
# Pesos de ridge que se prueban, en la escala de la serie normalizada.
PESOS_RIDGE = tuple(10.0 ** k for k in range(-3, 6))
# Diferencia máxima entre las dos rutas del atajo sin regularizar.
TOLERANCIA_ATAJO = 1e-3


# ── El atajo, primera ruta: tensores del programa ────────────────────────────

def _ajustar(x: np.ndarray, y: np.ndarray, peso: float):
    """Mínimos cuadrados con término independiente; con `peso` > 0, ridge sin
    penalizar el término. Con peso cero usa `lstsq`, que da la solución de
    norma mínima si la matriz es singular."""
    if peso == 0.0:
        a = np.hstack((x, np.ones((x.shape[0], 1))))
        sol = np.linalg.lstsq(a, y, rcond=None)[0]
        return sol[:-1], sol[-1]
    media_x, media_y = x.mean(axis=0), y.mean()
    xc, yc = x - media_x, y - media_y
    beta = np.linalg.solve(xc.T @ xc + peso * np.eye(x.shape[1]), xc.T @ yc)
    return beta, media_y - media_x @ beta


def _medida(beta, sesgo, x, y, varianza: float) -> float:
    return float(((x @ beta + sesgo - y) ** 2).mean()) / varianza


def atajo(ventana: int) -> dict:
    """La medida de prueba del atajo lineal de una ventana, sin regularizar y
    con ridge, y el peso de ridge elegido."""
    d = datos.cargar_manchas(ventana)
    x = d.entrada_entrenamiento.squeeze(2).double().numpy()
    y = d.objetivo_entrenamiento.double().numpy()
    xp = d.entrada_prueba.squeeze(2).double().numpy()
    yp = d.objetivo_prueba.double().numpy()
    v = d.varianza_referencia

    corte = int(round(x.shape[0] * (1.0 - FRACCION_VALIDACION)))
    elegido, mejor_val = None, None
    for peso in PESOS_RIDGE:
        beta, sesgo = _ajustar(x[:corte], y[:corte], peso)
        val = _medida(beta, sesgo, x[corte:], y[corte:], v)
        if mejor_val is None or val < mejor_val:
            elegido, mejor_val = peso, val

    sin = _medida(*_ajustar(x, y, 0.0), xp, yp, v)
    con = _medida(*_ajustar(x, y, elegido), xp, yp, v)
    sin_entrenamiento = _medida(*_ajustar(x, y, 0.0), x, y, v)
    return {"persistencia": d.linea_base, "sin": sin, "ridge": con,
            "peso": elegido, "entrenamiento": sin_entrenamiento}


# ── El atajo, segunda ruta: el CSV y las ecuaciones normales ─────────────────

def atajo_aparte(ventana: int, horizonte: int = config.HORIZONTE_MANCHAS) -> float:
    """El atajo lineal sin regularizar rehecho desde el CSV: meses definitivos,
    normalización con la media y la desviación poblacional de la serie anterior
    a 1986-09, ventanas que terminan en i y objetivo en i + horizonte, reparto
    por la fecha del objetivo, y las ecuaciones normales resueltas con `solve`."""
    serie, fechas = [], []
    with open(config.RUTA_MANCHAS, newline="", encoding="utf-8") as f:
        for fila in csv.reader(f, delimiter=";"):
            if fila and fila[6].strip() == "1":
                serie.append(float(fila[3]))
                fechas.append((int(fila[0]), int(fila[1])))
    corte = fechas.index((config.ANIO_INICIO_PRUEBA_MANCHAS,
                          config.MES_INICIO_PRUEBA_MANCHAS))
    s = np.array(serie, dtype=np.float64)
    media, desv = s[:corte].mean(), s[:corte].std()
    s = (s - media) / desv
    filas_e, y_e, filas_p, y_p = [], [], [], []
    for i in range(ventana - 1, len(s) - horizonte):
        destino = i + horizonte
        destino_en_prueba = destino >= corte
        (filas_p if destino_en_prueba else filas_e).append(
            np.append(s[i - ventana + 1: i + 1], 1.0))
        (y_p if destino_en_prueba else y_e).append(s[destino])
    a, b = np.array(filas_e), np.array(y_e)
    sol = np.linalg.solve(a.T @ a, a.T @ b)
    ap, bp = np.array(filas_p), np.array(y_p)
    return float(((ap @ sol - bp) ** 2).mean()) / float(s[:corte].var())


def comprobar(lineas: list, resultados: dict) -> None:
    """Criterio 2: las dos rutas coinciden en los cuatro W. Control negativo:
    la segunda ruta con horizonte de 11 meses tiene que alejarse en cada W."""
    lineas.append("")
    lineas.append("COMPROBACIÓN DEL ATAJO — lstsq sobre los tensores del programa "
                  "contra las ecuaciones normales desde el CSV")
    for ventana in em.PERILLAS:
        otra = atajo_aparte(ventana)
        control = atajo_aparte(ventana, horizonte=11)
        diferencia = abs(resultados[ventana]["sin"] - otra)
        if diferencia > TOLERANCIA_ATAJO:
            raise RuntimeError(f"el atajo con W={ventana} no coincide: "
                               f"{resultados[ventana]['sin']:.6f} contra {otra:.6f}")
        if abs(control - otra) <= TOLERANCIA_ATAJO:
            raise RuntimeError(f"el control negativo con W={ventana} cae dentro "
                               f"de la tolerancia")
        lineas.append(f"  W = {ventana}: {resultados[ventana]['sin']:.6f} contra "
                      f"{otra:.6f} (diferencia {diferencia:.1e}); control con "
                      f"horizonte 11: {control:.6f}")


def tabla_atajo(lineas: list, resultados: dict) -> None:
    lineas.append("")
    lineas.append("ATAJO LINEAL — medida de D5 en el tramo de prueba")
    lineas.append("  ridge: peso elegido en el último "
                  f"{FRACCION_VALIDACION:.0%} del entrenamiento; 'entren.' es "
                  "la medida del ajuste sin regularizar sobre su propio "
                  "entrenamiento")
    lineas.append("  W      persistencia   lineal sin reg.   entren.   "
                  "ridge    peso")
    for ventana, r in resultados.items():
        lineas.append(f"  {ventana:<5d}  {r['persistencia']:>10.4f}   "
                      f"{r['sin']:>14.4f}   {r['entrenamiento']:>7.4f}   "
                      f"{r['ridge']:>6.4f}   {r['peso']:g}")


# ── La dispersión entre semillas ─────────────────────────────────────────────

def tabla_dispersion(crudo: dict, dispositivo: str, lineas: list,
                     resultados: dict) -> list:
    """Mínimo, mediana y máximo sobre las cinco semillas de la medida en la mejor
    época y en la última, con el corte de CORTE épocas. Devuelve las redes cuyo
    atajo lineal más fuerte de su W queda por debajo de la mejor medida de la
    peor de sus semillas, es decir, a las que el atajo le gana aunque se mire su
    mejor época."""
    lineas.append("")
    lineas.append(f"DISPERSIÓN ENTRE SEMILLAS — corte {CORTE} épocas; mín / "
                  "mediana / máx")
    por_debajo = []
    for ventana in em.PERILLAS:
        r = resultados[ventana]
        mejor_atajo = min(r["sin"], r["ridge"])
        lineas.append("")
        lineas.append(f"  W = {ventana} · persistencia {r['persistencia']:.4f} · "
                      f"atajo lineal {r['sin']:.4f} / ridge {r['ridge']:.4f}")
        lineas.append("  " + "módulo".ljust(16) + "red".ljust(14)
                      + "mejor época".center(26) + "última (ép. 60)".center(26))
        for modulo in config.MODULOS:
            etiqueta = config.ETIQUETAS_MODULO[modulo]
            for variante, valor in enumerate(gen.valores(modulo)):
                casos = em._casos(crudo, modulo, ventana, variante, dispositivo)
                mejores = sorted(min(c["medidas"][:CORTE]) for c in casos)
                ultimas = sorted(c["medidas"][CORTE - 1] for c in casos)
                med = lambda v: v[len(v) // 2]
                lineas.append(
                    "  " + etiqueta.ljust(16) + valor.etiqueta.ljust(14)
                    + f"{mejores[0]:.3f} / {med(mejores):.3f} / "
                      f"{mejores[-1]:.3f}".ljust(26)
                    + f"{ultimas[0]:.3f} / {med(ultimas):.3f} / "
                      f"{ultimas[-1]:.3f}")
                etiqueta = ""
                if (modulo == config.MODULO_ACTIVACION and variante == 0):
                    continue  # la base ya salió; sin duplicar en el reporte
                if (modulo != config.MODULO_CELDA
                        and variante == gen.variante_base(modulo)):
                    continue
                if mejores[-1] > mejor_atajo:
                    por_debajo.append((ventana, modulo, valor.etiqueta,
                                       mejores[-1], mejor_atajo))
    return por_debajo


def main() -> int:
    crudo = em.cargar_crudo()
    dispositivo = config.DISPOSITIVO_GPU
    resultados = {w: atajo(w) for w in em.PERILLAS}
    lineas = ["atajo_manchas"]
    tabla_atajo(lineas, resultados)
    comprobar(lineas, resultados)
    por_debajo = tabla_dispersion(crudo, dispositivo, lineas, resultados)
    lineas.append("")
    lineas.append("REDES A LAS QUE EL ATAJO LINEAL MÁS FUERTE DE SU W LE "
                  "GANA, AUN CON LA MEJOR ÉPOCA DE SU PEOR SEMILLA")
    for ventana, modulo, red, mediana, atajo_fuerte in por_debajo:
        lineas.append(f"  W = {ventana} · {config.ETIQUETAS_MODULO[modulo]} · "
                      f"{red}: {mediana:.3f} (peor semilla) contra "
                      f"{atajo_fuerte:.3f}")
    if not por_debajo:
        lineas.append("  ninguna")
    texto = "\n".join(lineas) + "\n"
    print(texto)
    RUTA_TABLAS.write_text(texto)
    return 0


if __name__ == "__main__":
    sys.exit(main())
