"""
experimentos/verificar_texto.py — TalleRNN
Arnés de lo que el programa decide del texto sin que se vea si está mal: el
umbral de "aprendió" (el atajo de 3 caracteres de la T cargada), lo que cuesta
calcularlo al cargar, y la época en que una red aprende y recae.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/verificar_texto.py

Las dos primeras son fallas silenciosas: un umbral de otra T, o de otro orden de
n-grama, deja a las redes aprender antes o después sin que nada lo muestre.

Las rutas son independientes de verdad, y el criterio se fijó antes de correr:

- el umbral del programa (`app.motor.atajo_texto`, de `ngramas.py`) contra la
  cifra de 3 caracteres que `experimentos/resultados/epocas_texto.txt` trae
  escrita desde la medición, leída aquí del texto del archivo; coinciden a 1e-4
  bits, que es lo que el archivo redondea. Control: el umbral de otra T no
  coincide con el de esta;
- el costo de calcularlo, medido al cargar el enjambre de cada T, no pasa de un
  segundo, la primera vez (que elige los alfas) y las siguientes;
- "aprendió" y la recaída, contra series escritas a mano a los dos lados del
  umbral. Controles: la misma serie desplazada de modo que su mínimo quede 0.01
  bits por encima del umbral no aprende; la que cruza y se queda abajo no lleva
  la marca de recaída.
"""

import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as orq
import config
import enjambre as gen
import estados
import visualizador

TOLERANCIA_UMBRAL = 1e-4
LIMITE_SEGUNDOS = 1.0
SEMILLA = 42
RUTA_TABLA = Path(__file__).resolve().parent / "resultados" / "epocas_texto.txt"
CABEZA = re.compile(r"^\s+(\d+)\s+[\d.]+ \([^)]*\)\s+[\d.]+ \([^)]*\)\s+"
                    r"([\d.]+) \(")

# Cuánto tarda `_cargar_lo_del_texto` en cada carga, que es lo que la interfaz
# esperaría al cambiar de problema o de T.
TIEMPOS_UMBRAL = []
_original = orq._cargar_lo_del_texto


def _medido():
    inicio = time.perf_counter()
    _original()
    TIEMPOS_UMBRAL.append(time.perf_counter() - inicio)


orq._cargar_lo_del_texto = _medido


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    marca = "ok  " if veredicto else "FALLA"
    print(f"  [{marca}] {etiqueta}{(' — ' + detalle) if detalle else ''}")
    return veredicto


def _cargar(perilla: int) -> None:
    """Carga un enjambre de Celda del texto en la CPU con el motor del programa,
    sin ventana y sin hilos."""
    orq.motor.dispositivo = config.DISPOSITIVO_CPU
    orq.motor.seleccion = {m: gen.seleccion_defecto(m, config.DISPOSITIVO_CPU)
                           for m in config.MODULOS}
    orq.motor.problema, orq.motor.perilla = "texto", perilla
    orq.motor.modulo, orq.motor.semilla = config.MODULO_CELDA, SEMILLA
    orq.cargar_enjambre()
    visualizador.vaciar_peticiones()


def _atajos_del_archivo() -> dict:
    """Las cifras de 3 caracteres de la tabla de `epocas_texto.txt`, {T: bits}."""
    medidos = {}
    for linea in RUTA_TABLA.read_text().splitlines():
        m = CABEZA.match(linea)
        if m and int(m.group(1)) not in medidos:
            medidos[int(m.group(1))] = float(m.group(2))
    return medidos


# ── 1. El umbral y lo que cuesta ────────────────────────────────────────────

def verificar_umbral() -> bool:
    print("\n1. el umbral de 3 caracteres, contra epocas_texto.txt, y su costo")
    bien = True
    archivo = _atajos_del_archivo()
    bien &= _linea("la tabla del archivo trae los tres T",
                   sorted(archivo) == sorted(config.PERILLAS["texto"]),
                   str(archivo))
    umbrales = {}
    for T in config.PERILLAS["texto"]:
        _cargar(T)
        umbral = orq.motor.atajo_texto
        umbrales[T] = umbral
        bien &= _linea(
            f"T = {T}: {umbral:.4f}",
            abs(umbral - archivo[T]) <= TOLERANCIA_UMBRAL,
            f"diferencia {abs(umbral - archivo[T]):.1e} con {archivo[T]}")
    control = abs(umbrales[25] - archivo[100])
    bien &= _linea("control: el umbral de T = 25 no es el de T = 100",
                   control > TOLERANCIA_UMBRAL, f"diferencia {control:.4f}")
    bien &= _linea("se calculó una vez por carga, y en otro problema "
                   "no se calcula",
                   len(TIEMPOS_UMBRAL) == len(config.PERILLAS["texto"]))
    for T, segundos in zip(config.PERILLAS["texto"], TIEMPOS_UMBRAL):
        bien &= _linea(f"calcular el umbral al cargar T = {T}: {segundos:.2f} s",
                       segundos <= LIMITE_SEGUNDOS,
                       "la primera vez, eligiendo los alfas"
                       if T == config.PERILLAS["texto"][0] else "con los alfas guardados")
    orq.motor.problema, orq.motor.perilla = "suma", 10
    orq._cargar_lo_del_texto()
    bien &= _linea("en otro problema no hay umbral del texto",
                   orq.motor.atajo_texto is None)
    return bien


# ── 2. Aprendió y la recaída ────────────────────────────────────────────────

def _serie(valores) -> list:
    return [{"epoca": epoca, "metrica_prueba": medida,
             "perdida_prueba": medida * 0.6931471805599453, "segundos": 1.0}
            for epoca, medida in enumerate(valores, start=1)]


def verificar_aprendio() -> bool:
    print("\n2. aprendió en la primera época bajo el umbral, y la recaída")
    _cargar(100)
    u = orq.motor.atajo_texto
    cruza = [4.4, 3.4, u + 0.02, u - 0.01, u - 0.03, u - 0.02]
    desplazada = [v + (u + 0.01 - min(cruza)) for v in cruza]
    recae = [4.4, 3.4, u + 0.02, u - 0.01, u - 0.03, u + 0.02]
    orq.motor.series = [_serie(cruza), _serie(desplazada), _serie(recae)]
    orq.motor.tiempos = [[1.0], [1.0], [1.0]]
    orq.motor.divergencias = {}
    estados.app.estado = estados.TERMINADO
    filas = orq.resumen_redes()
    bien = _linea("la que cruza aprende en la época del cruce (la 4)",
                  filas[0]["aprendio"] == 4, f"dice {filas[0]['aprendio']}")
    bien &= _linea("control: la misma serie con su mínimo 0.01 bits por encima "
                   "del umbral no aprende", filas[1]["aprendio"] is None,
                   f"dice {filas[1]['aprendio']}")
    bien &= _linea("la que cruza y vuelve arriba lleva la marca de recaída",
                   filas[2]["aprendio"] == 4 and filas[2]["recaida"] is True)
    bien &= _linea("control: la que se queda abajo no la lleva",
                   filas[0]["recaida"] is False)
    cuenta = orq.contadores()
    bien &= _linea("los contadores no cambian con la recaída",
                   (cuenta["aprendio"], cuenta["no_aprendio"]) == (2, 1))
    return bien


def main() -> int:
    resultados = [verificar_umbral(), verificar_aprendio()]
    print("\nTODO BIEN" if all(resultados) else "\nHAY FALLAS")
    return 0 if all(resultados) else 1


if __name__ == "__main__":
    sys.exit(main())
