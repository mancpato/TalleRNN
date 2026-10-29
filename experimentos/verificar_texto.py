"""
experimentos/verificar_texto.py — TalleRNN
Arnés de lo que el programa decide y dibuja del texto sin que se vea si está
mal: el umbral de "aprendió" (el atajo de 3 caracteres de la T cargada), lo que
cuesta calcularlo al cargar, la época en que una red aprende y recae, la curva
de entrenamiento del panel de curvas, el texto que escribe cada red, la ventana
y la continuación del libro, y qué símbolos del vocabulario dibuja la fuente.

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
  la marca de recaída;
- la curva de entrenamiento que el panel dibuja (`app.curvas_del_texto`),
  contra la pérdida que el motor anotó en nats, pasada a bits aquí con log2(e),
  a 1e-6. Control: la de prueba pasada a bits no coincide;
- el texto que escribe cada red, calculado dos veces por el hilo visual con los
  mismos pesos y la misma muestra: tiene que salir idéntico. Control: con los
  pesos de la época cero sale otro;
- la probabilidad del primer carácter escrito, que el hilo visual saca de la
  red reconstruida desde la copia de los pesos, contra la que da la red viva
  del enjambre en la última posición de la ventana, a 1e-6; y el carácter más
  probable de la línea de la muestra, contra el máximo de la red viva. Control:
  la probabilidad del mismo carácter en la penúltima posición no coincide;
- la ventana y la continuación del libro que el programa arma desde el tramo de
  prueba, contra la entrada y el objetivo de prueba del motor. Control: la
  continuación de la muestra siguiente no es la de ésta;
- el corte en renglones: ningún renglón pasa del ancho, y unidos con un espacio
  dan el texto entero, así que no se partió ninguna palabra. Control: cortar
  por el carácter, como hace Dear PyGui, sí parte alguna;
- todo símbolo del vocabulario cae en el latín-1 imprimible, que es lo que
  dibuja la fuente por omisión, o tiene una sustitución declarada que sí cae.
  Control: un vocabulario con una flecha no pasa.
"""

import math
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as orq
import config
import enjambre as gen
import entrenamiento
import estados
import visual
import visualizador

TOLERANCIA_UMBRAL = 1e-4
TOLERANCIA_CURVA = 1e-6
TOLERANCIA_PROBABILIDAD = 1e-6
EPOCAS = 2
ANCHO_RENGLON = 40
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


# ── 3. La curva de entrenamiento ────────────────────────────────────────────

def verificar_curva_de_entrenamiento() -> bool:
    print("\n3. la curva de entrenamiento del panel, contra la pérdida anotada")
    _cargar(25)
    enj = orq.motor.enjambre
    for _ in range(EPOCAS):
        entrenamiento.avanzar_epoca(enj)
    # Lo que el drenaje de la cola deja en el motor: las cifras de cada época
    # tal como el hilo de entrenamiento las anota.
    orq.motor.series = [list(e.historial) for e in enj.redes]
    prueba, entrena = orq.curvas_del_texto()
    log2_e = math.log2(math.e)
    peor, control = 0.0, math.inf
    for indice, estado in enumerate(enj.redes):
        anotada = [(h["epoca"], h["perdida_entrenamiento"] * log2_e)
                   for h in estado.historial]
        de_prueba = [(h["epoca"], h["perdida_prueba"] * log2_e)
                     for h in estado.historial]
        if [e for e, _ in entrena[indice]] != [e for e, _ in anotada]:
            return _linea(f"{estado.etiqueta}: las épocas de la curva son las "
                          f"anotadas", False)
        peor = max(peor, max(abs(a - b) for (_, a), (_, b)
                             in zip(entrena[indice], anotada)))
        control = min(control, max(abs(a - b) for (_, a), (_, b)
                                   in zip(entrena[indice], de_prueba)))
    bien = _linea(f"la punteada es la de entrenamiento en bits, en "
                  f"{len(enj.redes)} redes y {EPOCAS} épocas",
                  peor <= TOLERANCIA_CURVA, f"peor diferencia {peor:.1e}")
    bien &= _linea("control: la de prueba en bits no coincide",
                   control > TOLERANCIA_CURVA,
                   f"menor de las peores diferencias {control:.4f}")
    return bien


# ── 4. El texto que escribe cada red ────────────────────────────────────────

def verificar_generado() -> bool:
    print("\n4. el texto que escribe cada red, y su primer carácter")
    _cargar(25)
    enj = orq.motor.enjambre
    for _ in range(EPOCAS):
        entrenamiento.avanzar_epoca(enj)
    orq.motor.muestra = 5
    uno = visualizador.calcular_paquete(orq._peticion(enj.epoca))
    otro = visualizador.calcular_paquete(orq._peticion(enj.epoca))
    cero = visualizador.calcular_paquete(orq._peticion(0))
    textos = [r.generado["indices"] for r in uno.sondas]
    bien = _linea(f"cada red escribe {config.LARGO_GENERADO} caracteres",
                  all(len(t) == config.LARGO_GENERADO for t in textos))
    bien &= _linea("mismos pesos y misma muestra: el mismo texto dos veces",
                   textos == [r.generado["indices"] for r in otro.sondas])
    distintos = sum(a != r.generado["indices"]
                    for a, r in zip(textos, cero.sondas))
    bien &= _linea("control: con los pesos de la época cero, otro texto",
                   distintos == len(textos),
                   f"{distintos} de {len(textos)} redes distintas")

    d = enj.datos_problema
    ventana = d.entrada_prueba[orq.motor.muestra]
    peor, control, peor_max = 0.0, math.inf, 0.0
    for resultado, estado in zip(uno.sondas, enj.redes):
        estado.red.eval()
        with torch.no_grad():
            prob = torch.softmax(estado.red(ventana.unsqueeze(0))[0].double(),
                                 dim=-1)
        estado.red.train()
        primero = resultado.generado["indices"][0]
        peor = max(peor, abs(resultado.generado["prob_primero"]
                             - float(prob[-1, primero])))
        control = min(control, abs(resultado.generado["prob_primero"]
                                   - float(prob[-2, primero])))
        if estado.indice == uno.seleccionada:
            indice, p = uno.detalle.mas_probable
            peor_max = max(abs(p - float(prob[-1].max())),
                           0.0 if indice == int(prob[-1].argmax()) else 1.0)
    bien &= _linea("la probabilidad del primer carácter es la de la red viva "
                   "en la última posición", peor <= TOLERANCIA_PROBABILIDAD,
                   f"peor diferencia {peor:.1e}")
    bien &= _linea("control: en la penúltima posición no coincide",
                   control > TOLERANCIA_PROBABILIDAD,
                   f"menor diferencia {control:.1e}")
    bien &= _linea("el carácter más probable de la línea de la muestra es el "
                   "de la red viva", peor_max <= TOLERANCIA_PROBABILIDAD,
                   f"diferencia {peor_max:.1e}")
    return bien


# ── 5. La ventana y la continuación del libro ───────────────────────────────

def verificar_libro() -> bool:
    print("\n5. la ventana y la continuación del libro, contra la prueba del "
          "motor")
    bien = True
    for T in (25, 100):
        _cargar(T)
        d = orq.motor.enjambre.datos_problema
        voc = d.vocabulario
        malas = 0
        for m in range(config.N_LOTE_SONDA):
            ventana = "".join(voc[i] for i in d.entrada_prueba[m].tolist())
            libro = orq.continuacion_del_libro(m)
            malas += (orq.ventana_del_texto(m) != ventana
                      or libro[0] != voc[int(d.objetivo_prueba[m, -1])]
                      or len(libro) != config.LARGO_GENERADO
                      # Lo que la ventana siguiente lee es la continuación.
                      or libro[1:T + 1] != "".join(
                          voc[i] for i in d.entrada_prueba[m + 1].tolist()))
        bien &= _linea(f"T = {T}: ventana y continuación de las "
                       f"{config.N_LOTE_SONDA} muestras", malas == 0,
                       f"{malas} mal")
    control = orq.continuacion_del_libro(4) == orq.continuacion_del_libro(5)
    bien &= _linea("control: la continuación de la muestra siguiente es otra",
                   not control)
    return bien


# ── 6. El corte en renglones y los símbolos que dibuja la fuente ───────────

def _sin_dibujar(vocabulario) -> list:
    """Los símbolos que no caen en el latín-1 imprimible ni tienen una
    sustitución que caiga."""
    def imprimible(c):
        return 0x20 <= ord(c) <= 0x7E or 0xA0 <= ord(c) <= 0xFF
    return [c for c in vocabulario
            if not imprimible(c)
            and not (c in config.SUSTITUCIONES_TEXTO
                     and all(imprimible(x)
                             for x in config.SUSTITUCIONES_TEXTO[c]))]


def verificar_renglones_y_fuente() -> bool:
    print("\n6. el corte en renglones y los símbolos que dibuja la fuente")
    _cargar(25)
    largos, partidas_a_mano, parten = 0, 0, 0
    for m in range(config.N_LOTE_SONDA):
        texto = visual.texto_para_pantalla(orq.continuacion_del_libro(m))
        renglones = visual.renglones_de_texto(texto, ANCHO_RENGLON)
        largos += any(len(r) > ANCHO_RENGLON for r in renglones)
        partidas_a_mano += " ".join(renglones) != texto
        a_mano = [texto[i:i + ANCHO_RENGLON]
                  for i in range(0, len(texto), ANCHO_RENGLON)]
        parten += any(a[-1] != " " and b[0] != " " for a, b
                      in zip(a_mano, a_mano[1:]))
    bien = _linea(f"ningún renglón pasa de {ANCHO_RENGLON} caracteres",
                  largos == 0, f"{largos} muestras con alguno")
    bien &= _linea("unidos con un espacio dan el texto entero",
                   partidas_a_mano == 0, f"{partidas_a_mano} muestras no")
    bien &= _linea("control: cortar por el carácter parte palabras",
                   parten > 0, f"en {parten} de {config.N_LOTE_SONDA} muestras")
    vocabulario = orq.motor.vocabulario
    faltan = _sin_dibujar(vocabulario)
    sustituidos = [c for c in vocabulario if c in config.SUSTITUCIONES_TEXTO]
    bien &= _linea(f"los {len(vocabulario)} símbolos se dibujan o tienen "
                   f"sustitución", not faltan,
                   "sustituidos: " + ", ".join(
                       f"U+{ord(c):04X} por {config.SUSTITUCIONES_TEXTO[c]!r}"
                       for c in sustituidos))
    bien &= _linea("control: un vocabulario con una flecha no pasa",
                   _sin_dibujar(tuple(vocabulario) + ("\u2192",)) == ["\u2192"])
    return bien


def main() -> int:
    resultados = [verificar_umbral(), verificar_aprendio(),
                  verificar_curva_de_entrenamiento(), verificar_generado(),
                  verificar_libro(), verificar_renglones_y_fuente()]
    print("\nTODO BIEN" if all(resultados) else "\nHAY FALLAS")
    return 0 if all(resultados) else 1


if __name__ == "__main__":
    sys.exit(main())
