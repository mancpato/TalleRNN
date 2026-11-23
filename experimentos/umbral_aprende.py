"""
experimentos/umbral_aprende.py — TalleRNN
Arnés de la recta del umbral de "aprendió" en el panel de curvas (D176): que en
los cuatro problemas se dibuja a la altura del valor con que
`app._aprendio_en_esta_epoca` juzga a una red, con su trazo propio.

Se corre desde la raíz del repositorio, con el entorno activado; abre la ventana
del programa:

    PYTHONPATH=. python experimentos/umbral_aprende.py [--cpu]

Por qué existe. Una recta punteada a una altura plausible no dice de dónde
salió su valor: con el umbral escrito en dos sitios, la recta y el resumen
podrían separarse sin que nada en pantalla lo delatara.

Las dos rutas son independientes:

- el valor esperado se busca por bisección sobre `_aprendio_en_esta_epoca`, la
  función del criterio, preguntándole en qué cifra deja de decir que no; no se
  lee ninguna constante ni `app.umbral_aprende`;
- la altura dibujada se lee de la lista de dibujo del panel 2, en los segmentos
  con el trazo del umbral, y se pasa a valor con la recta que forman los rótulos
  del eje vertical de la gráfica de arriba, leídos también de la lista.

Control negativo: el umbral de otro problema, puesto en la misma gráfica, no
cae a la altura de la recta dibujada.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a == "--cpu"]

import dearpygui.dearpygui as dpg
import numpy as np

import main
import app as orq
import config
import estados
import ui

# Una perilla de cada problema, y la tolerancia fijada antes de correr: la recta
# y los rótulos salen de la misma conversión a píxeles, así que solo los separa
# el redondeo, centésimas de píxel. La separación mínima del control es la de
# dos rectas que se distinguen a la vista.
PERILLAS = {"suma": 10, "parentesis": 40, "manchas": 36, "texto": 50}
TOLERANCIA_PX = 0.5
SEPARACION_CONTROL_PX = 2.0
GRIS = tuple(config.COLOR_REFERENCIA[:3])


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
            for _ in range(8):
                _fotograma()
            return
    raise RuntimeError("la condición no se cumplió en el límite de fotogramas")


def _umbral_por_biseccion() -> float:
    """La cifra en que `_aprendio_en_esta_epoca` cambia de respuesta. Se le
    dan las dos cifras con el mismo valor, para no tener que saber cuál mira."""
    def aprende(v):
        return orq._aprendio_en_esta_epoca(
            {"perdida_prueba": v, "metrica_prueba": v})
    bajo, alto = 0.0, 20.0
    if aprende(bajo) == aprende(alto):
        raise RuntimeError("el criterio no cambia de respuesta entre 0 y 20")
    for _ in range(80):
        medio = (bajo + alto) / 2
        if aprende(medio) == aprende(bajo):
            bajo = medio
        else:
            alto = medio
    return (bajo + alto) / 2


def _lo_dibujado():
    """(y de la recta del umbral, recta valor→y de los rótulos del eje de la
    gráfica de arriba, colores del trazo del umbral)."""
    lineas, textos = [], []
    for item in dpg.get_item_children(ui.TAG_DIBUJO_PANEL2, 2):
        tipo = dpg.get_item_info(item)["type"]
        conf = dpg.get_item_configuration(item)
        if tipo.endswith("mvDrawLine"):
            lineas.append(conf)
        elif tipo.endswith("mvDrawText"):
            textos.append(conf)
    # El marco de cada gráfica: su borde izquierdo es una línea vertical. La de
    # arriba es la de menor y.
    bordes = sorted((c for c in lineas
                     if abs(c["p1"][0] - c["p2"][0]) < 1e-6
                     and abs(c["p2"][1] - c["p1"][1]) > 20
                     and tuple(round(v * 255) for v in c["color"][:3])
                     == tuple(config.COLOR_BORDE[:3])),
                    key=lambda c: min(c["p1"][1], c["p2"][1]))
    arriba = bordes[0]
    x0 = arriba["p1"][0]
    y0, y1 = sorted((arriba["p1"][1], arriba["p2"][1]))
    # Los rótulos del eje vertical de esa gráfica: números que acaban junto al
    # borde izquierdo, a la altura de la gráfica.
    puntos = []
    for c in textos:
        try:
            valor = float(c["text"])
        except ValueError:
            continue
        fin = c["pos"][0] + len(c["text"]) * config.ANCHO_CHAR_ROTULO
        centro = c["pos"][1] + config.ALTO_LINEA_ROTULO / 2
        if fin <= x0 and y0 - 1 <= centro <= y1 + 1:
            puntos.append((valor, centro))
    if len(puntos) < 2:
        raise RuntimeError(f"solo {len(puntos)} rótulos en el eje de arriba")
    pendiente, ordenada = np.polyfit([v for v, _ in puntos],
                                     [y for _, y in puntos], 1)
    # Los segmentos del umbral: horizontales, con su grosor, dentro del área.
    umbral = [c for c in lineas
              if abs(c["thickness"] - config.GROSOR_UMBRAL) < 1e-6
              and abs(c["p1"][1] - c["p2"][1]) < 1e-6
              and x0 <= min(c["p1"][0], c["p2"][0])
              and y0 <= c["p1"][1] <= y1]
    alturas = sorted({round(c["p1"][1], 3) for c in umbral})
    colores = {tuple(round(v * 255) for v in c["color"][:3]) for c in umbral}
    return alturas, (pendiente, ordenada), colores, len(umbral)


def main_arnes() -> int:
    main._redondear_subnormales()
    orq.leer_linea_de_comandos()
    dpg.create_context()
    dpg.configure_app(manual_callback_management=True)
    ui.construir_ventana_raiz(entre_fases=main._fotograma)
    dpg.create_viewport(title="arnés del umbral", width=config.ANCHO_DEF,
                        height=config.ALTO_DEF, min_width=config.ANCHO_MIN,
                        min_height=config.ALTO_MIN)
    dpg.set_viewport_resize_callback(
        lambda sender, datos, extra: ui.al_redimensionar(datos[0], datos[1]))
    dpg.setup_dearpygui()
    dpg.show_viewport()
    orq.arrancar(entre_fases=main._fotograma)

    medidos = {}
    for problema, perilla in PERILLAS.items():
        if orq.motor.problema != problema:
            orq.pedir_problema(problema)
            _hasta(lambda: orq.motor.problema == problema
                   and orq.motor.paquete is not None)
        if orq.motor.perilla_cargada != perilla:
            orq.pedir_perilla(perilla)
            _hasta(lambda: orq.motor.perilla_cargada == perilla
                   and orq.motor.paquete is not None)
        ui._clave_panel2 = None
        for _ in range(8):
            _fotograma()
        medidos[problema] = (_umbral_por_biseccion(), *_lo_dibujado())

    ok = True
    nombres = list(PERILLAS)
    for numero, problema in enumerate(nombres):
        valor, alturas, (m, b), colores, segmentos = medidos[problema]
        otro = nombres[(numero + 1) % len(nombres)]
        valor_otro = medidos[otro][0]
        print(f"{problema}, perilla {PERILLAS[problema]}: umbral del criterio "
              f"{valor:.4f}")
        if len(alturas) != 1:
            ok &= _linea("una sola recta con el trazo del umbral", False,
                         f"alturas {alturas}")
            continue
        y = alturas[0]
        propia = abs(m * valor + b - y)
        ajena = abs(m * valor_otro + b - y)
        ok &= _linea("la recta está a la altura del umbral del criterio",
                     propia <= TOLERANCIA_PX,
                     f"{segmentos} segmentos en y={y:.2f}, diferencia "
                     f"{propia:.3f} px")
        ok &= _linea("su trazo es el gris de las rectas", colores == {GRIS},
                     f"{colores}")
        ok &= _linea(f"control: el umbral de {otro} ({valor_otro:.4f}) no cae "
                     f"ahí", ajena > SEPARACION_CONTROL_PX,
                     f"diferencia {ajena:.1f} px")

    orq.cerrar()
    dpg.destroy_context()
    print("[arnés] " + ("todo pasa" if ok else "HAY FALLOS"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main_arnes())
