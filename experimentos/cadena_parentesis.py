"""
experimentos/cadena_parentesis.py — TalleRNN
Arnés de la cadena de los paréntesis en pantalla (D173): la fila de símbolos
debajo de las vistas con eje de pasos y el renglón de la cadena debajo de la
línea de la muestra.

Se corre desde la raíz del repositorio, con el entorno activado; abre la ventana
del programa con el ancho que se le pida (el mínimo si no se le pide ninguno):

    PYTHONPATH=. python experimentos/cadena_parentesis.py [ancho] [--cpu]

Por qué existe. Una fila de paréntesis es plausible en pantalla aunque sea la de
otra muestra, aunque esté corrida media columna o aunque el símbolo de color no
sea el de la violación: la falla sería silenciosa.

Las dos rutas son independientes:

- lo dibujado se lee de la lista de dibujo de las vistas: los textos de un solo
  carácter "(" o ")", ordenados por su x;
- lo esperado se decodifica aquí desde el canal del paréntesis que CIERRA del
  tensor de la muestra, y no desde el que abre, que es el que lee
  `datos.cadena_parentesis`; la primera violación sale de un bucle que cuenta
  la profundidad a mano. La columna de cada paso se toma del área de los
  mapas (`visual.areas_mapas`), no de la de las vistas.

Controles negativos, cada uno un caso que TIENE que fallar:

- la cadena de la muestra siguiente del lote;
- una cadena balanceada: ningún símbolo de color. Su contraparte es la no
  balanceada, que tiene que llevar exactamente uno.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ANCHO = next((int(a) for a in sys.argv[1:] if a.isdigit()), None)
sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a == "--cpu"]

import dearpygui.dearpygui as dpg

import main
import app as orq
import config
import estados
import ui
import visual

LONGITUDES = (20, 40, 80)
# Fijados antes de correr: el centro de un símbolo a lo más a 1 px del centro de
# su columna en los mapas (criterio 2, D117).
TOLERANCIA_CENTRO_PX = 1.0
VISTAS = (config.VISTA_ESTADO, config.VISTA_COMPUERTAS,
          config.VISTA_PROFUNDIDAD, config.VISTA_MATRIZ)
ROJO = tuple(config.COLOR_DIVERGENTE[:3])


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    print(f"  [{'✓' if veredicto else '✗'}] {etiqueta}"
          + (f" — {detalle}" if detalle else ""))
    return veredicto


def _fotograma() -> None:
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
            for _ in range(5):
                _fotograma()
            return
    raise RuntimeError("la condición no se cumplió en el límite de fotogramas")


def _a_mano(muestra: int) -> str:
    """La cadena desde el canal del paréntesis que cierra."""
    entrada = orq.motor.lote_sonda[0][muestra]
    return "".join(")" if cierra > 0.5 else "("
                   for cierra in entrada[:, 1].tolist())


def _violacion_a_mano(cadena: str):
    profundidad = 0
    for paso, simbolo in enumerate(cadena):
        profundidad += 1 if simbolo == "(" else -1
        if profundidad < 0:
            return paso
    return None


def _simbolos_dibujados():
    """[(x del centro, símbolo, color en 0-255)] de la lista de las vistas."""
    salida = []
    for item in dpg.get_item_children(ui.TAG_DIBUJO_VISTAS, 2):
        if not dpg.get_item_info(item)["type"].endswith("mvDrawText"):
            continue
        conf = dpg.get_item_configuration(item)
        if conf["text"] in ("(", ")"):
            salida.append((conf["pos"][0] + config.ANCHO_CHAR_ROTULO / 2,
                           conf["text"],
                           tuple(round(c * 255) for c in conf["color"][:3])))
    return sorted(salida)


def _repintar() -> None:
    ui._clave_vistas = None
    for _ in range(5):
        _fotograma()


def main_arnes() -> int:
    main._redondear_subnormales()
    orq.leer_linea_de_comandos()
    dpg.create_context()
    dpg.configure_app(manual_callback_management=True)
    ui.construir_ventana_raiz(entre_fases=main._fotograma)
    dpg.create_viewport(title="arnés de la cadena",
                        width=ANCHO or config.ANCHO_MIN,
                        height=config.ALTO_MIN, min_width=config.ANCHO_MIN,
                        min_height=config.ALTO_MIN, x_pos=0, y_pos=0)
    dpg.set_viewport_resize_callback(
        lambda sender, datos, extra: ui.al_redimensionar(datos[0], datos[1]))
    dpg.setup_dearpygui()
    dpg.show_viewport()
    # La interfaz se construye con el ancho de arranque y solo se ajusta al
    # redimensionar, que no llega al crear la ventana con otro tamaño.
    ui.al_redimensionar(dpg.get_viewport_width(), dpg.get_viewport_height())
    orq.arrancar(entre_fases=main._fotograma)
    orq.pedir_problema("parentesis")
    _hasta(lambda: orq.motor.problema == "parentesis"
           and orq.motor.paquete is not None)
    print(f"[arnés] ventana de {dpg.get_viewport_client_width()}×"
          f"{dpg.get_viewport_client_height()} px; dispositivo "
          f"{orq.motor.dispositivo}; semilla {orq.motor.semilla}")
    if orq.motor.semilla != 42:
        raise RuntimeError("el arnés espera la semilla 42")
    lstm = next(i for i, e in enumerate(orq.motor.etiquetas) if "LSTM" in e)

    ok = True
    for longitud in LONGITUDES:
        if orq.motor.perilla_cargada != longitud:
            orq.pedir_perilla(longitud)
            _hasta(lambda: orq.motor.perilla_cargada == longitud
                   and orq.motor.paquete is not None)
        orq.fijar_seleccionada(lstm)
        _hasta(lambda: orq.motor.paquete.seleccionada == lstm)
        ancho_mapas, alto_mapas = ui._medida_mapas
        mapa = visual.areas_mapas(ancho_mapas, alto_mapas,
                                  len(orq.motor.etiquetas))[0][0]
        columna = (mapa.x1 - mapa.x0) / longitud
        dibuja = columna >= config.ANCHO_CHAR_ROTULO
        print(f"L={longitud}: columna de {columna:.2f} px; la fila "
              f"{'se dibuja' if dibuja else 'no se dibuja'}")

        # Una no balanceada —la muestra con que abre el problema (D156)— y una
        # balanceada, buscada aquí con la cadena decodificada a mano.
        no_balanceada = orq.motor.muestra
        balanceada = next(i for i in range(config.N_LOTE_SONDA)
                          if _violacion_a_mano(_a_mano(i)) is None)
        for muestra in (no_balanceada, balanceada):
            orq.fijar_muestra(muestra)
            _hasta(lambda: orq.motor.paquete.muestra == muestra)
            esperada = _a_mano(muestra)
            otra = _a_mano((muestra + 1) % config.N_LOTE_SONDA)
            violacion = _violacion_a_mano(esperada)
            for vista in VISTAS:
                ui._vista = vista
                if vista == config.VISTA_MATRIZ:
                    orq.pedir_matriz()
                    _hasta(lambda: orq.motor.matriz is not None
                           and orq.motor.matriz.muestra == muestra
                           and not orq.motor.matriz_pedida)
                _repintar()
                dibujados = _simbolos_dibujados()
                cadena = "".join(s for _, s, _ in dibujados)
                nombre = f"L={longitud} muestra {muestra} {vista}"
                if not dibuja:
                    ok &= _linea(f"{nombre}: sin fila", not dibujados)
                    continue
                centros = max((abs(x - (mapa.x0 + (i + 0.5) * columna))
                               for i, (x, _, _) in enumerate(dibujados)),
                              default=float("inf"))
                rojos = [i for i, (_, _, c) in enumerate(dibujados)
                         if c == ROJO]
                ok &= _linea(
                    f"{nombre}", cadena == esperada and cadena != otra
                    and centros <= TOLERANCIA_CENTRO_PX
                    and rojos == ([] if violacion is None else [violacion]),
                    f"{len(cadena)} símbolos, iguales {cadena == esperada}, "
                    f"control otra muestra igual {cadena == otra}, peor "
                    f"centro {centros:.2f} px, de color {rojos} (a mano "
                    f"{violacion})")
            # El renglón de la cadena: entero, sin corte dentro, y cabe.
            renglones = dpg.get_value(ui.TAG_TEXTO_CADENA).split("\n")
            ancho_texto = ui._ancho_texto_muestra
            ok &= _linea(
                f"L={longitud} muestra {muestra}: renglón de la cadena",
                any(r.endswith(esperada) for r in renglones)
                and "".join(renglones).replace(config.TEXTO_CADENA, "")
                .replace(" ", "") == esperada
                and all(len(r) * config.ANCHO_CHAR_ROTULO <= ancho_texto
                        for r in renglones),
                f"{len(renglones)} renglón(es) de "
                f"{[len(r) for r in renglones]} caracteres en {ancho_texto} "
                f"px")
        ui._vista = config.VISTA_MATRIZ

    orq.cerrar()
    dpg.destroy_context()
    print("[arnés] " + ("todo pasa" if ok else "HAY FALLOS"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main_arnes())
