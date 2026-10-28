"""
experimentos/verificar_manchas.py — TalleRNN
Arnés de lo que la interfaz dice de las manchas solares sin que se vea si está
mal: la serie real que dibuja la vista de la predicción, lo que esa vista dice
que predice cada red, el atajo lineal contra el que se juzga "aprendió" y la
época en que una red aprende y recae.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/verificar_manchas.py

Las cuatro son fallas silenciosas: una serie desplazada un mes, una predicción
de otra red o de otra época, o un atajo de otra W se dibujan igual de
plausibles que los buenos.

Las rutas son independientes de verdad:

- la serie real, contra el CSV leído aquí con el módulo `csv`, mes a mes por su
  fecha, sin `datos.py`;
- la predicción de la vista sale del hilo visual, que reconstruye cada red desde
  la copia de sus pesos en la CPU; la referencia es la red viva del enjambre,
  llamada sobre el tramo de prueba y devuelta a número de manchas aquí;
- el atajo de `datos.py` (torch) contra el de `experimentos/atajo_manchas.py`
  (numpy), con su propia elección del peso de ridge;
- "aprendió" y la recaída, contra series escritas a mano a los dos lados del
  atajo;
- la época que dice el rótulo de la vista de la predicción mientras el hilo
  visual se pone al día, contra la red viva con los pesos de esa época y no con
  los de la última.

Y un control negativo por pregunta, cada uno un caso que TIENE que fallar:

- el CSV desplazado un mes;
- la predicción de la red con los pesos de la época cero;
- el atajo de otra W;
- la misma serie sin la caída final, que no puede llevar la marca de recaída;
- la predicción de la época anterior a la que el rótulo dice.
"""

import csv
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(1, str(Path(__file__).resolve().parent))

import app as orq
import atajo_manchas
import config
import entrenamiento
import enjambre as gen
import estados
import visualizador

# El criterio se fija aquí y antes de correr nada. La serie del CSV tiene un
# decimal y vuelve de la escala normalizada en float32, así que dos centésimas
# de mancha separan el redondeo de un error. La predicción, de la red viva a su
# copia en la CPU, igual: las dos rutas hacen la misma cuenta en el mismo
# dispositivo, y el control con los pesos de la época cero se aleja decenas de
# manchas. El atajo, a una millonésima de la medida de D5: son dos bibliotecas
# resolviendo el mismo sistema en float64.
TOLERANCIA_SERIE = 0.02
TOLERANCIA_PREDICCION = 0.02
TOLERANCIA_ATAJO = 1e-6
VENTANA = 36
SEMILLA = 42
EPOCAS = 2
# Cuántas épocas se publican de golpe en la prueba del rótulo.
ATRASO_EPOCAS = 8


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    marca = "ok  " if veredicto else "FALLA"
    print(f"  [{marca}] {etiqueta}{(' — ' + detalle) if detalle else ''}")
    return veredicto


def _cargar(problema: str = "manchas", perilla: int = VENTANA) -> None:
    """Carga un enjambre de Celda en la CPU con el motor del programa, sin
    ventana y sin hilos."""
    orq.motor.dispositivo = config.DISPOSITIVO_CPU
    orq.motor.seleccion = {m: gen.seleccion_defecto(m, config.DISPOSITIVO_CPU)
                           for m in config.MODULOS}
    orq.motor.problema, orq.motor.perilla = problema, perilla
    orq.motor.modulo, orq.motor.semilla = config.MODULO_CELDA, SEMILLA
    orq.cargar_enjambre()
    visualizador.vaciar_peticiones()


# ── 1. La serie real ────────────────────────────────────────────────────────

def _csv_por_fecha() -> dict:
    """Los meses definitivos del CSV, {(año, mes): valor}, leídos aquí."""
    valores = {}
    with open(config.RUTA_MANCHAS, newline="", encoding="utf-8") as f:
        for fila in csv.reader(f, delimiter=";"):
            if fila and fila[6].strip() == "1":
                valores[(int(fila[0]), int(fila[1]))] = float(fila[3])
    return valores


def _desplazar(fecha, meses: int):
    anio, mes = fecha
    total = anio * 12 + (mes - 1) + meses
    return total // 12, total % 12 + 1


def verificar_serie() -> bool:
    print("\n1. la serie real de la vista contra el CSV")
    _cargar()
    del_csv = _csv_por_fecha()
    fechas, real = orq.motor.fechas_serie, orq.motor.serie_real
    peor = max(abs(v - del_csv[f]) for f, v in zip(fechas, real))
    bien = _linea("coincide mes a mes", peor <= TOLERANCIA_SERIE,
                  f"{len(real)} meses, peor diferencia {peor:.4f}")
    bien &= _linea("empieza en 1986-09, el primer mes de la prueba",
                   fechas[0] == (config.ANIO_INICIO_PRUEBA_MANCHAS,
                                 config.MES_INICIO_PRUEBA_MANCHAS))
    control = max(abs(v - del_csv[_desplazar(f, -1)])
                  for f, v in zip(fechas, real))
    bien &= _linea("control: el CSV un mes antes no coincide",
                   control > TOLERANCIA_SERIE, f"peor diferencia {control:.1f}")
    return bien


# ── 2. La predicción de cada red ────────────────────────────────────────────

def verificar_prediccion() -> bool:
    print("\n2. lo que la vista dice que predice cada red, contra la red viva")
    _cargar()
    enj = orq.motor.enjambre
    for _ in range(EPOCAS):
        entrenamiento.avanzar_epoca(enj)
    paquete = visualizador.calcular_paquete(orq._peticion(enj.epoca))
    orq.motor.filas_sonda[paquete.epoca] = paquete.sondas
    epoca, _, _, predicciones = orq.prediccion_vigente()

    d = enj.datos_problema
    bien = _linea("es de la última época", epoca == EPOCAS)
    for indice, estado in enumerate(enj.redes):
        estado.red.eval()
        with torch.no_grad():
            viva = (estado.red(d.entrada_prueba) * d.desviacion
                    + d.media).tolist()
        estado.red.train()
        peor = max(abs(a - b) for a, b in zip(predicciones[indice], viva))
        bien &= _linea(f"{estado.etiqueta}: coincide mes a mes",
                       peor <= TOLERANCIA_PREDICCION,
                       f"peor diferencia {peor:.2e} manchas")

    # El control: la misma red con los pesos de antes de entrenar, que es lo que
    # la vista enseñaría si tomara la copia equivocada.
    estado = enj.redes[0]
    estado.red.load_state_dict(estado.copias[0])
    with torch.no_grad():
        inicial = (estado.red(d.entrada_prueba) * d.desviacion
                   + d.media).tolist()
    estado.red.load_state_dict(estado.copias[-1])
    control = max(abs(a - b) for a, b in zip(predicciones[0], inicial))
    bien &= _linea("control: los pesos de la época cero no coinciden",
                   control > TOLERANCIA_PREDICCION,
                   f"peor diferencia {control:.1f} manchas")
    return bien


# ── 3. El atajo lineal ──────────────────────────────────────────────────────

def verificar_atajo() -> bool:
    print("\n3. el atajo con ridge de datos.py contra el de atajo_manchas.py")
    bien = True
    medidos = {}
    for ventana in config.PERILLAS["manchas"]:
        _cargar(perilla=ventana)
        programa = orq.motor.atajo_manchas
        arnes = atajo_manchas.atajo(ventana)["ridge"]
        medidos[ventana] = arnes
        bien &= _linea(f"W = {ventana}: {programa:.4f}",
                       abs(programa - arnes) <= TOLERANCIA_ATAJO,
                       f"diferencia {abs(programa - arnes):.1e}")
        bien &= _linea(f"W = {ventana}: es la segunda recta del panel 2",
                       orq.motor.referencias[1][0] == programa)
    _cargar(perilla=12)
    control = abs(orq.motor.atajo_manchas - medidos[132])
    bien &= _linea("control: el atajo de W = 12 no es el de W = 132",
                   control > TOLERANCIA_ATAJO, f"diferencia {control:.4f}")
    return bien


# ── 4. Aprendió y la recaída ────────────────────────────────────────────────

def _serie(valores) -> list:
    return [{"epoca": epoca, "metrica_prueba": medida,
             "perdida_prueba": medida, "segundos": 1.0}
            for epoca, medida in enumerate(valores, start=1)]


def verificar_aprendio() -> bool:
    print("\n4. aprendió en la primera época bajo el atajo, y la recaída")
    _cargar(perilla=132)
    atajo = orq.motor.atajo_manchas
    recae = _serie([0.45, atajo + 0.01, atajo - 0.01, atajo - 0.03,
                    atajo + 0.02])
    aguanta = _serie([0.45, atajo + 0.01, atajo - 0.01, atajo - 0.03,
                      atajo - 0.02])
    nunca = _serie([0.45, 0.40, atajo + 0.001])
    orq.motor.series = [recae, aguanta, nunca]
    orq.motor.tiempos = [[1.0], [1.0], [1.0]]
    orq.motor.divergencias = {}
    estados.app.estado = estados.TERMINADO
    filas = orq.resumen_redes()
    bien = _linea("aprende en la primera época bajo el atajo",
                  filas[0]["aprendio"] == 3 and filas[1]["aprendio"] == 3)
    bien &= _linea("la que vuelve por encima lleva la marca",
                   filas[0]["recaida"] is True)
    bien &= _linea("control: la que se queda abajo no la lleva",
                   filas[1]["recaida"] is False)
    bien &= _linea("la que se queda encima del atajo no aprendió",
                   filas[2]["aprendio"] is None)
    cuenta = orq.contadores()
    bien &= _linea("los contadores no cambian con la recaída",
                   (cuenta["aprendio"], cuenta["no_aprendio"]) == (2, 1))
    bien &= _linea("la mejor red es la de menor medida",
                   cuenta["mejor"]["etiqueta"] == orq.motor.etiquetas[1])
    return bien


# ── 5. El rótulo de la vista mientras el hilo visual se pone al día ─────────

def verificar_rotulo_al_ponerse_al_dia() -> bool:
    """Se publican de golpe las peticiones de todas las épocas, como pasa al
    terminar el entrenamiento con el hilo visual atrasado (D30), y se mira, cada
    vez que llega algo nuevo, si lo que `prediccion_vigente` da junto a su época
    es lo que esa época predijo: la red viva con los pesos de la copia de esa
    época, calculada aquí sin pasar por el hilo visual. Tiene que verse al menos
    un estado intermedio, o la prueba no vería nada del atraso."""
    print("\n5. el rótulo de la vista mientras el hilo visual se pone al día")
    _cargar()
    visualizador.arrancar_hilo()
    enj = orq.motor.enjambre
    for _ in range(ATRASO_EPOCAS):
        entrenamiento.avanzar_epoca(enj)
    token = estados.app.token_visual
    for epoca in range(1, ATRASO_EPOCAS + 1):
        orq._publicar_peticion(epoca, token)

    d = enj.datos_problema
    estado = enj.redes[0]

    def con_los_pesos_de(epoca: int) -> list:
        estado.red.load_state_dict(estado.copias[epoca])
        estado.red.eval()
        with torch.no_grad():
            salida = (estado.red(d.entrada_prueba) * d.desviacion
                      + d.media).tolist()
        estado.red.train()
        return salida

    vistas, peor, peor_control = [], 0.0, None
    limite = time.perf_counter() + 120
    ultima = -1
    while ultima < ATRASO_EPOCAS and time.perf_counter() < limite:
        orq.procesar_paquetes()
        vigente = orq.prediccion_vigente()
        if vigente is not None and vigente[0] != ultima:
            epoca, _, _, predicciones = vigente
            ultima = epoca
            vistas.append(epoca)
            propia = con_los_pesos_de(epoca)
            peor = max(peor, max(abs(a - b) for a, b in
                                 zip(predicciones[0], propia)))
            if epoca >= 1:
                anterior = con_los_pesos_de(epoca - 1)
                dif = max(abs(a - b) for a, b in zip(predicciones[0], anterior))
                peor_control = dif if peor_control is None \
                    else min(peor_control, dif)
        time.sleep(0.002)
    estado.red.load_state_dict(estado.copias[-1])
    bien = _linea("llegó hasta la última época", ultima == ATRASO_EPOCAS)
    bien &= _linea("se vio al menos un estado intermedio",
                   any(e < ATRASO_EPOCAS for e in vistas),
                   f"épocas vistas {vistas}")
    bien &= _linea("en cada una, la predicción es la de la época del rótulo",
                   peor <= TOLERANCIA_PREDICCION,
                   f"peor diferencia {peor:.2e} manchas")
    bien &= _linea("control: la de la época anterior no coincide",
                   peor_control is not None
                   and peor_control > TOLERANCIA_PREDICCION,
                   f"menor diferencia {peor_control:.2f} manchas")
    visualizador.detener_hilo(5)
    return bien


def main() -> int:
    resultados = [verificar_serie(), verificar_prediccion(), verificar_atajo(),
                  verificar_aprendio(), verificar_rotulo_al_ponerse_al_dia()]
    print("\nTODO BIEN" if all(resultados) else "\nHAY FALLAS")
    return 0 if all(resultados) else 1


if __name__ == "__main__":
    sys.exit(main())
