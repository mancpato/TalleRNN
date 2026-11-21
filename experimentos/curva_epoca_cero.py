"""
experimentos/curva_epoca_cero.py — TalleRNN
Arnés de la curva discontinua de la época cero en la gráfica de la señal de
error (D172): que lo dibujado es la fila guardada de la época cero de la red
seleccionada, que no cambia con los pesos, que sigue a la selección y que no
aparece antes de la primera época.

Se corre desde la raíz del repositorio, con el entorno activado; abre la ventana
del programa y entrena la suma con T=50, semilla 42 y módulo Celda:

    PYTHONPATH=. python experimentos/curva_epoca_cero.py [--cpu]

Por qué existe. Una curva discontinua del color de la seleccionada se ve igual
de plausible si sale de la fila de otra red, o de una sonda recalculada con los
pesos de la época actual: la falla sería silenciosa.

Las dos rutas son independientes:

- lo dibujado se lee de la lista de dibujo de los mapas: los segmentos de línea
  del grosor de la curva punteada que caen dentro de la gráfica;
- lo esperado es la fila tal como se copió del historial de la sonda nada más
  cargar el enjambre, interpolada aquí entre pasos y puesta en píxeles con el
  rango que sale de las filas del historial —las de la época dibujada de todas
  las redes y la copiada de la época cero—, sin pasar por la interfaz. Un punto
  bien dibujado cae sobre esa recta salvo por el redondeo de los píxeles, y si
  la interfaz dejara la curva de la época cero fuera del rango, la escala no
  coincidiría y el punto tampoco.

Con un ajuste afín libre en la y en lugar del rango, la primera versión de este
arnés no distinguía la fila de la GRU de la de la LSTM: en la época cero tienen
casi la misma forma y solo difieren en el nivel, que el ajuste absorbe.

El factor del renglón de la leyenda se compara con un ajuste de `numpy.polyfit`
sobre la misma fila copiada, no con `visual.factor_por_paso`.

Controles negativos, cada uno un caso que TIENE que fallar:

- la fila de la época cero de cada una de las otras redes;
- la fila de la época actual de la seleccionada, en las épocas 30 y 60: es lo
  que se dibujaría si la curva se recalculara con los pesos;
- el factor de la fila de la época 60 de la seleccionada, que tiene que dar otra
  cifra que el de la época cero.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Las opciones del programa que el arnés pasa tal cual (--cpu); el resto de
# `sys.argv` no es del programa.
sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a == "--cpu"]

import dearpygui.dearpygui as dpg
import numpy as np

import main
import app as orq
import config
import estados
import ui
import visual

PERILLA = 50
# Cuánto puede separarse del ajuste un punto bien dibujado, y cuánto tiene que
# separarse al menos el peor punto de una fila que no es la dibujada. Fijados
# antes de correr: un punto bien dibujado solo arrastra el redondeo de la
# conversión a píxeles, centésimas de píxel; una fila ajena se separa píxeles.
TOLERANCIA_PX = 0.25
SEPARACION_CONTROL_PX = 1.0
EPOCA_CAMBIO_A_GRU = 10
EPOCA_VUELTA_A_RNN = 13
EPOCAS_DE_LA_CURVA = (1, 30, 60)
FACTOR_MIN, FACTOR_MAX = 0.55, 0.61


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    print(f"  [{'✓' if veredicto else '✗'}] {etiqueta}"
          + (f" — {detalle}" if detalle else ""))
    return veredicto


def _fotograma() -> None:
    """Una vuelta del bucle de `main.main`, en el mismo orden."""
    orq.procesar_cambio(entre_fases=main._fotograma)
    dpg.run_callbacks(dpg.get_callback_queue())
    estados.actualizar_aviso()
    orq.procesar_eventos()
    orq.procesar_paquetes()
    ui.sincronizar_controles()
    ui.sincronizar_hover()
    ui.sincronizar_mapas()
    ui.sincronizar_vistas()
    ui.sincronizar_panel2()
    ui.sincronizar_panel3()
    ui.sincronizar_panel4()
    ui.sincronizar_aviso()
    dpg.render_dearpygui_frame()


def _hasta(condicion, limite: int = 20000) -> None:
    for _ in range(limite):
        _fotograma()
        if condicion():
            return
    raise RuntimeError("la condición no se cumplió en el límite de fotogramas")


def _lo_dibujado():
    """(puntos de la curva discontinua en píxeles, sus colores, textos de la
    lista de los mapas, área de la gráfica)."""
    ancho, alto = ui._medida_mapas
    _, gt = visual.areas_mapas(ancho, alto, len(orq.motor.etiquetas))
    puntos, colores, textos = [], set(), []
    for item in dpg.get_item_children(ui.TAG_DIBUJO_MAPAS, 2):
        tipo = dpg.get_item_info(item)["type"]
        conf = dpg.get_item_configuration(item)
        if tipo.endswith("mvDrawText"):
            textos.append(conf["text"])
            continue
        if not tipo.endswith("mvDrawLine"):
            continue
        if abs(conf["thickness"] - config.GROSOR_CURVA_PUNTEADA) > 1e-6:
            continue
        p1, p2 = conf["p1"], conf["p2"]
        if not all(gt.y0 - 0.01 <= p[1] <= gt.y1 + 0.01 for p in (p1, p2)):
            continue
        puntos += [(p1[0], p1[1]), (p2[0], p2[1])]
        colores.add(tuple(round(c * 255) for c in conf["color"][:3]))
    return puntos, colores, textos, gt


def _logs(fila):
    return [math.log10(v) if v > 0 else -math.inf for v in fila]


def _rango(epoca: int, fila_cero):
    """El suelo y el techo del eje vertical, desde las filas del historial."""
    series = [[(0, v) for v in _logs(_fila_h(epoca, i))
               if v >= config.PISO_MAPA_GRADIENTE]
              for i in range(len(orq.motor.etiquetas))]
    series.append([(0, v) for v in _logs(fila_cero)
                   if v >= config.PISO_MAPA_GRADIENTE])
    return visual.rango_vertical(series,
                                 suelo_minimo=config.PISO_MAPA_GRADIENTE)


def _peor_separacion(puntos, gt, fila, suelo: float, techo: float) -> float:
    """El peor punto dibujado, en píxeles, respecto a la fila `fila` puesta en la
    gráfica con el rango (suelo, techo). Infinito si algún punto cae en un tramo
    que la fila no tiene (un cero exacto)."""
    pasos = len(fila)
    logs = _logs(fila)
    distancias = []
    for x, y in puntos:
        posicion = (x - gt.x0) / (gt.x1 - gt.x0) * pasos - 0.5
        i = min(max(int(math.floor(posicion)), 0), pasos - 2)
        f = posicion - i
        a, b = logs[i], logs[i + 1]
        if not (math.isfinite(a) and math.isfinite(b)):
            return math.inf
        valor = a + f * (b - a)
        esperada = gt.y1 - (valor - suelo) / (techo - suelo) * (gt.y1 - gt.y0)
        distancias.append(abs(esperada - y))
    return max(distancias)


def _factor_polyfit(fila) -> float:
    t = [i + 1 for i, v in enumerate(fila) if v > 0]
    y = [math.log10(v) for v in fila if v > 0]
    return 10 ** (-np.polyfit(t, y, 1)[0])


def _fila_h(epoca: int, indice: int):
    for resultado in orq.motor.filas_sonda[epoca]:
        if resultado.indice == indice:
            return tuple(resultado.sonda["h"])
    raise RuntimeError(f"la red {indice} no tiene fila en la época {epoca}")


def main_arnes() -> int:
    main._redondear_subnormales()
    orq.leer_linea_de_comandos()
    dpg.create_context()
    dpg.configure_app(manual_callback_management=True)
    ui.construir_ventana_raiz(entre_fases=main._fotograma)
    dpg.create_viewport(title="arnés de la época cero", width=config.ANCHO_DEF,
                        height=config.ALTO_DEF, min_width=config.ANCHO_MIN,
                        min_height=config.ALTO_MIN)
    dpg.set_viewport_resize_callback(
        lambda sender, datos, extra: ui.al_redimensionar(datos[0], datos[1]))
    dpg.setup_dearpygui()
    dpg.show_viewport()
    orq.arrancar(entre_fases=main._fotograma)

    orq.pedir_perilla(PERILLA)
    _hasta(lambda: orq.motor.perilla_cargada == PERILLA
           and 0 in orq.motor.filas_sonda and ui._clave_mapas is not None
           and ui._clave_mapas[4] == 0)
    if orq.motor.semilla != 42 or orq.motor.modulo != config.MODULO_CELDA:
        raise RuntimeError("el arnés espera la semilla 42 y el módulo Celda")
    etiquetas = orq.motor.etiquetas
    rnn = next(i for i, e in enumerate(etiquetas) if "RNN" in e)
    gru = next(i for i, e in enumerate(etiquetas) if "GRU" in e)
    copia_cero = {i: _fila_h(0, i) for i in range(len(etiquetas))}
    print(f"[arnés] {', '.join(etiquetas)}; dispositivo {orq.motor.dispositivo}")

    ok = True
    print("5. Antes de la primera época")
    orq.fijar_seleccionada(rnn)
    _hasta(lambda: ui._clave_mapas[2] == rnn)
    puntos, _, textos, _ = _lo_dibujado()
    ok &= _linea("sin curva discontinua en la época 0", not puntos,
                 f"{len(puntos)} puntos")
    ok &= _linea("sin renglón de la época 0 en la leyenda",
                 not any("época 0" in t for t in textos))

    # Lo que se mira en cada repintado: con qué fila casa lo dibujado.
    vistos = {}       # (época, seleccionada) → (peor sep. propia, controles, textos)

    def mirar():
        clave = ui._clave_mapas
        epoca, sel = clave[4], clave[2]
        if epoca < 1 or (epoca, sel) in vistos:
            return
        puntos, colores, textos, gt = _lo_dibujado()
        rango = _rango(epoca, copia_cero[sel])
        propia = (_peor_separacion(puntos, gt, copia_cero[sel], *rango)
                  if puntos else math.nan)
        otras = {i: _peor_separacion(puntos, gt, copia_cero[i], *rango)
                 for i in copia_cero if i != sel} if puntos else {}
        actual = (_peor_separacion(puntos, gt, _fila_h(epoca, sel), *rango)
                  if puntos else math.nan)
        vistos[(epoca, sel)] = (len(puntos), colores, propia, otras, actual,
                                textos)

    orq.iniciar()
    cambio_hecho = vuelta_hecha = False
    while True:
        _fotograma()
        mirar()
        epoca = ui._clave_mapas[4]
        if not cambio_hecho and epoca >= EPOCA_CAMBIO_A_GRU:
            orq.fijar_seleccionada(gru)
            cambio_hecho = True
        elif cambio_hecho and not vuelta_hecha and epoca >= EPOCA_VUELTA_A_RNN:
            orq.fijar_seleccionada(rnn)
            vuelta_hecha = True
        if (estados.en_estado(estados.TERMINADO)
                and epoca == orq.motor.epocas_max and ui._clave_mapas[2] == rnn
                and (epoca, rnn) in vistos):
            break

    # En reposo de entrenamiento —terminado, sin hilo— la selección cambia de
    # nuevo: a la GRU y otra vez a la RNN simple.
    ultima = orq.motor.epocas_max
    for indice in (gru, rnn):
        vistos.pop((ultima, indice), None)
        orq.fijar_seleccionada(indice)
        _hasta(lambda: ui._clave_mapas[2] == indice)
        mirar()

    def casa(epoca, sel, con_actual=False):
        n, colores, propia, otras, actual, _ = vistos[(epoca, sel)]
        color = tuple(orq.motor.colores[sel][:3])
        bien = (n > 0 and colores == {color} and propia <= TOLERANCIA_PX
                and all(v > SEPARACION_CONTROL_PX for v in otras.values()))
        if con_actual:
            bien &= actual > SEPARACION_CONTROL_PX
        detalle = (f"{n} puntos, peor {propia:.3f} px; otras redes "
                   + ", ".join(f"{etiquetas[i]} {v:.1f}"
                               for i, v in otras.items())
                   + (f"; fila actual {actual:.1f} px" if con_actual else ""))
        return bien, detalle

    print("1. Los puntos son la fila de la época cero de la seleccionada")
    epocas_rnn = sorted(e for e, s in vistos if s == rnn)
    malas = [e for e in epocas_rnn if not casa(e, rnn)[0]]
    ok &= _linea(f"RNN simple en {len(epocas_rnn)} repintados",
                 not malas, f"fallan {malas[:5]}" if malas else "")
    ok &= _linea("detalle en la época 1", *casa(1, rnn))

    print("2. Igual en las épocas 1, 30 y 60, sin recalcular")
    for epoca in EPOCAS_DE_LA_CURVA:
        if (epoca, rnn) not in vistos:
            ok &= _linea(f"época {epoca}", False, "no se repintó sola")
            continue
        bien, detalle = casa(epoca, rnn, con_actual=epoca > 1)
        ok &= _linea(f"época {epoca}", bien, detalle)
    fila_ahora = _fila_h(0, rnn)
    ok &= _linea("la fila del historial no cambió en 60 épocas",
                 fila_ahora == copia_cero[rnn])

    print("3. El factor de la época cero de la RNN simple")
    textos = vistos[(ultima, rnn)][5]
    renglon = [t for t in textos if "época 0" in t]
    esperado = _factor_polyfit(copia_cero[rnn])
    control = _factor_polyfit(_fila_h(ultima, rnn))
    escrito = (float(renglon[0].split("×")[1].split()[0])
               if len(renglon) == 1 else math.nan)
    ok &= _linea("un renglón de la época 0", len(renglon) == 1,
                 renglon[0] if renglon else "ninguno")
    ok &= _linea("escrito = polyfit de la fila de la época 0",
                 escrito == round(esperado, 2),
                 f"×{escrito} contra ×{esperado:.4f}")
    ok &= _linea(f"entre ×{FACTOR_MIN} y ×{FACTOR_MAX}",
                 FACTOR_MIN <= escrito <= FACTOR_MAX)
    ok &= _linea("control: la fila de la época 60 da otra cifra",
                 round(control, 2) != escrito, f"×{control:.2f}")

    print("4. Al seleccionar la GRU la curva es la de la GRU")
    durante = sorted(e for e, s in vistos if s == gru and e < ultima)
    ok &= _linea(f"entrenando, épocas {durante}",
                 bool(durante) and all(casa(e, gru)[0] for e in durante),
                 casa(durante[0], gru)[1] if durante else "no se repintó")
    ok &= _linea("terminado, GRU", *casa(ultima, gru))
    ok &= _linea("terminado, de vuelta a la RNN simple",
                 *casa(ultima, rnn))

    orq.cerrar()
    dpg.destroy_context()
    print("[arnés] " + ("todo pasa" if ok else "HAY FALLOS"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main_arnes())
