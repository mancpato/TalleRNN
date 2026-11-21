"""verificar_ejes.py — TalleRNN

Comprueba que todo eje logarítmico del programa lleva al menos dos marcas
rotuladas y que sus rótulos no se enciman, en cualquier rango de datos y con la
ventana en cualquiera de sus tamaños.

Los ejes logarítmicos del programa son dos y los dos salen de la misma
función, `visual.marcas_eje_y_log`: el de la norma del gradiente por época, en
el panel de curvas, y el de la señal de error g_t del paso, en el panel del
gradiente. Así que lo que se verifica es esa función.

Por qué un arnés y no mirar la pantalla. Un eje con una marca o con ninguna sí
se ve, y de hecho así se encontró: Miguel lo vio en dos corridas concretas. Lo
que no se ve mirando es si queda algún otro rango de datos donde vuelva a
pasar, y el criterio es "en cualquier rango". Eso es un barrido sobre una
función pura, que es lo que hay aquí.

El control negativo es la versión anterior de la función, que está copiada
abajo como `marcas_de_antes` y no se usa para nada más. En el barrido tiene que
fallar en una parte apreciable de los rangos; si no fallara en ninguno, la
prueba no distinguiría la corrección de lo que había antes.

Los dos casos que Miguel vio se siguen entrenando y se siguen reportando, pero
ya no son criterio. Salieron de los módulos Celda y Recorte tal como eran antes
de la especificación 1.0 —dos redes, la LSTM con 32 unidades, el Recorte con
descenso de gradiente—, y ninguno de los dos se puede reproducir ahora: el
Recorte no existe y Celda es otro enjambre. Lo que queda como criterio es el
barrido, que cubre esos dos rangos y mil trescientos más.

Los altos en píxeles de las dos gráficas están medidos con la ventana abierta
en sus tres tamaños, en esta máquina y con esta pantalla, y el barrido va desde
justo por debajo del más pequeño hasta bastante por encima del más grande, así
que no depende de haber acertado el alto al píxel.

Se corre desde la raíz del repositorio, con el entorno activado:

    python experimentos/verificar_ejes.py
"""

import math
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import config                                                    # noqa: E402
import entrenamiento                                             # noqa: E402
import sonda                                                     # noqa: E402
import visual                                                    # noqa: E402

SEMILLA = 42
ALTO_LINEA = config.ALTO_LINEA_ROTULO

# El alto de las dos gráficas logarítmicas con la ventana en sus tres tamaños,
# medido abriendo la ventana y leyendo lo que miden `ui._medir_panel2` y
# `ui._medir_panel1`. La ventana grande se pidió de 2560×1440 y el escritorio la
# dejó en 1920×1016, que es la pantalla de esta máquina.
#
# Los seis números cambiaron dos veces. Con el panel 1 de §A.2 la gráfica de la
# norma del gradiente creció y la de la señal de error se encogió, porque la
# segunda pasó a compartir su panel con las vistas de la red seleccionada. Con
# §A.3 las dos crecieron: la fila de abajo pasó a llevarse solo el alto que su
# contenido pide y el panel de curvas perdió su renglón de texto de arriba.
# Están medidos en el módulo Celda, que es con el que la aplicación abre.
#
# Por eso el barrido empieza en 20 px: es lo que mide la señal de error con la
# ventana en su tamaño mínimo, y es el suelo que
# `config.ALTO_MINIMO_GRAFICA_GT` le garantiza justamente para que su eje siga
# llevando dos marcas rotuladas.
ALTOS_MEDIDOS = {
    "mínima (1100×720)":   {"norma": 102, "señal": 20},
    "omisión (1280×800)":  {"norma": 135, "señal": 37},
    "grande (1920×1016)":  {"norma": 226, "señal": 80},
}

# El barrido: anchos de banda en décadas y dónde cae el suelo. Va desde la banda
# más estrecha que el programa puede dar hasta las treinta décadas de una red
# que explota, con suelos repartidos por todo el recorrido que g_t puede tomar.
#
# La más estrecha son 0.02 décadas y no menos, y el número sale de
# `visual.rango_vertical`: cuando todos los valores son iguales —una gráfica con
# un solo punto, que es lo que hay en la primera época— pone un margen de
# `MARGEN_MINIMO_Y_PANEL2` a cada lado, así que la banda mide el doble de ese
# margen. Por debajo de eso no hay rango de datos que el programa produzca, y
# ahí tres cifras significativas no alcanzan para distinguir dos rótulos.
ANCHOS_DECADAS = (2 * config.MARGEN_MINIMO_Y_PANEL2, 0.05, 0.1, 0.264, 0.5,
                  1.0, 1.312, 2.0, 3.0, 5.0, 8.0, 12.0, 24.0, 30.0)
SUELOS = (-30.0, -24.0, -12.0, -6.0, -1.0, -0.656, -0.3, 0.0, 0.5, 3.0, 12.0)
ALTOS_BARRIDO = (20, 30, 45, 58, 70, 100, 127, 200, 400)


# ── El control negativo: la función de antes ────────────────────────────────

def marcas_de_antes(suelo: float, techo: float, alto: float,
                    alto_linea: float) -> tuple:
    """La versión anterior de `visual.marcas_eje_y_log`, copiada tal cual y
    solo para que sirva de control negativo.

    Lo que le faltaba eran dos cosas: anclar la marca por década únicamente en
    el 1, nunca en el 2 ni en el 5, y no tener nada que ofrecer cuando la banda
    es más estrecha que un escalón de la serie 1, 2, 5. Su criterio de que los
    rótulos caben daba además verdadero con una sola marca, así que un eje con
    una marca se consideraba resuelto."""
    def candidatos(mantisas, cada: int):
        marcas = []
        decada = math.floor(suelo) - 1
        while decada <= math.ceil(techo):
            if (decada - math.floor(suelo)) % cada == 0:
                for m in mantisas:
                    valor = math.log10(m) + decada
                    if suelo <= valor <= techo:
                        marcas.append(valor)
            decada += 1
        return tuple(marcas)

    def caben(marcas) -> bool:
        if len(marcas) < 2:
            return True
        separacion = min(b - a for a, b in zip(marcas, marcas[1:]))
        return (separacion / (techo - suelo) * alto
                >= alto_linea + config.HUECO_ETIQUETA_EJE_Y)

    opciones = [candidatos((1.0, 2.0, 5.0), 1)]
    opciones += [candidatos((1.0,), cada) for cada in range(1, 20)]
    ultima = ()
    for marcas in opciones:
        if not marcas:
            continue
        ultima = marcas
        if caben(marcas):
            return marcas
    return ultima


# ── Qué se le exige a un eje ────────────────────────────────────────────────

def revisar(marcas, suelo: float, techo: float, alto: float) -> str:
    """Qué falla en estas marcas, o la cadena vacía si no falla nada.

    Dos cosas y las dos del criterio: al menos dos marcas rotuladas, y sus
    rótulos sin encimarse. El rótulo va centrado en su marca, así que dos
    seguidas necesitan el alto de una línea más el hueco; es la misma cuenta que
    hace la función y por eso aquí se escribe aparte, con los números a la
    vista, en lugar de llamarla."""
    if len(marcas) < 2:
        return f"solo {len(marcas)} marca(s)"
    if any(not math.isfinite(m) for m in marcas):
        return "alguna marca no es un número finito"
    if any(not (suelo <= m <= techo) for m in marcas):
        return "alguna marca cae fuera de la banda"
    if list(marcas) != sorted(marcas):
        return "las marcas no van en orden"
    separacion = min(b - a for a, b in zip(marcas, marcas[1:]))
    pixeles = separacion / (techo - suelo) * alto
    minimo = ALTO_LINEA + config.HUECO_ETIQUETA_EJE_Y
    if pixeles < minimo:
        return (f"dos rótulos a {pixeles:.1f} px, y hacen falta {minimo}")
    etiquetas = [visual.etiqueta_eje_y_log(m) for m in marcas]
    if len(set(etiquetas)) != len(etiquetas):
        return f"dos marcas con el mismo rótulo: {etiquetas}"
    return ""


# ── Los dos casos que Miguel vio, reproducidos ──────────────────────────────

def _entrenar(perilla: int, epocas: int):
    enj = entrenamiento.crear_enjambre("suma", perilla, config.MODULO_CELDA,
                                       SEMILLA, epocas=10_000,
                                       dispositivo=config.DISPOSITIVO_CPU)
    for _ in range(epocas):
        entrenamiento.avanzar_epoca(enj)
    return enj


def caso_norma_del_gradiente() -> tuple:
    """El rango del eje de la norma del gradiente en el panel de curvas, con el
    módulo Celda, T=10 y la semilla 42, al acabar la época 47. Es donde Miguel
    vio una sola marca, el 1.00.

    El rango se calcula como lo calcula `ui._dibujar_panel2`: sobre las series
    de todas las redes y sin ninguna recta de referencia, porque el entorno no
    recorta el gradiente en ningún módulo."""
    enj = _entrenar(10, 47)
    series = [[(c["epoca"], visual.a_escala_log(c["norma_gradiente"]))
               for c in estado.historial] for estado in enj.redes]
    return visual.rango_vertical(series, [], suelo_minimo=None)


def caso_senal_de_error() -> tuple:
    """El rango del eje de la señal de error en el panel del gradiente, con el
    módulo Celda, T=10 y la semilla 42, al terminar la corrida.

    Miguel vio el eje sin ninguna marca en el módulo Recorte, que ya no existe;
    esto entrena el enjambre que sí hay y reporta el rango que da.

    Se calcula como lo calcula `ui._dibujar_panel1`: sobre los valores que
    quedan dentro del piso del color del mapa, con ese piso como suelo
    mínimo."""
    enj = _entrenar(10, config.EPOCAS["suma"])
    filas = sonda.sondear_enjambre(enj)
    puntos = [[(t + 1, visual.a_escala_log_sin_piso(v))
               for t, v in enumerate(f["h"].tolist())] if f else []
              for f in filas]
    visibles = [[(paso, valor) for paso, valor in serie
                 if valor >= config.PISO_MAPA_GRADIENTE] for serie in puntos]
    return visual.rango_vertical(visibles,
                                 suelo_minimo=config.PISO_MAPA_GRADIENTE)


# ── El informe ──────────────────────────────────────────────────────────────

def main() -> int:
    bien = True

    print("=" * 78)
    print("LOS EJES LOGARÍTMICOS: AL MENOS DOS MARCAS, SIN ENCIMARSE")
    print("=" * 78)

    print("\n1. DOS CASOS ENTRENADOS DE VERDAD (se reportan, no son criterio)")
    casos = (("norma del gradiente, Celda, T=10, época 47",
              "norma", caso_norma_del_gradiente()),
             ("señal de error, Celda, T=10, al terminar",
              "señal", caso_senal_de_error()))
    for titulo, grafica, (suelo, techo) in casos:
        print(f"\n   {titulo}")
        print(f"   la banda va de {10 ** suelo:.4g} a {10 ** techo:.4g} "
              f"({techo - suelo:.3f} décadas)")
        # El control negativo pide que la función de antes falle en el caso, no
        # en los tres tamaños de ventana: con la ventana grande a la gráfica de
        # la norma ya le caben cuatro marcas y la de antes las encontraba. Lo
        # que Miguel vio fue el eje con una marca o con ninguna, y eso es lo que
        # tiene que quedar demostrado que pasaba.
        fallaba_antes = False
        for ventana, altos in ALTOS_MEDIDOS.items():
            alto = altos[grafica]
            antes = marcas_de_antes(suelo, techo, alto, ALTO_LINEA)
            ahora = visual.marcas_eje_y_log(suelo, techo, alto, ALTO_LINEA)
            falla = revisar(ahora, suelo, techo, alto)
            control_falla = revisar(antes, suelo, techo, alto)
            fallaba_antes = fallaba_antes or bool(control_falla)
            bien = bien and not falla     # la función de ahora sí es criterio
            print(f"     ventana {ventana:<20} {alto:>4} px | antes "
                  f"{len(antes)} marca(s) [{control_falla or 'pasaba'}] | "
                  f"ahora {len(ahora)}: "
                  + ", ".join(visual.etiqueta_eje_y_log(m) for m in ahora)
                  + f" {'✓' if not falla else '✗'}")
            if falla:
                print(f"       FALLA ahora: {falla}")
        print(f"     la función de antes "
              f"{'fallaba aquí' if fallaba_antes else 'no fallaba aquí'}")

    print(f"\n2. BARRIDO: {len(ANCHOS_DECADAS)} anchos de banda × "
          f"{len(SUELOS)} suelos × {len(ALTOS_BARRIDO)} altos")
    fallos, total = [], 0
    for ancho in ANCHOS_DECADAS:
        for suelo in SUELOS:
            techo = suelo + ancho
            for alto in ALTOS_BARRIDO:
                total += 1
                marcas = visual.marcas_eje_y_log(suelo, techo, alto,
                                                 ALTO_LINEA)
                falla = revisar(marcas, suelo, techo, alto)
                if falla:
                    fallos.append((suelo, techo, alto, falla, marcas))
    print(f"   {total} rangos probados, {len(fallos)} fallan")
    for suelo, techo, alto, falla, marcas in fallos[:15]:
        print(f"     de {suelo:+.3f} a {techo:+.3f} en {alto:>4} px: {falla}"
              f"  {[visual.etiqueta_eje_y_log(m) for m in marcas]}")
    bien = bien and not fallos

    print("\n3. CONTROL NEGATIVO DEL BARRIDO: LA FUNCIÓN DE ANTES")
    antes_fallos = 0
    for ancho in ANCHOS_DECADAS:
        for suelo in SUELOS:
            for alto in ALTOS_BARRIDO:
                marcas = marcas_de_antes(suelo, suelo + ancho, alto,
                                         ALTO_LINEA)
                if revisar(marcas, suelo, suelo + ancho, alto):
                    antes_fallos += 1
    print(f"   {antes_fallos} de {total} fallaban con la función de antes "
          f"({antes_fallos / total * 100:.0f} %)")
    # Si la de antes no fallara en ninguno, el barrido no distinguiría nada.
    bien = bien and antes_fallos > 0

    print("\n" + "=" * 78)
    print("TODO PASA" if bien else "ALGO NO PASA")
    print("=" * 78)
    # El veredicto va también en el código de salida: un arnés que falla con
    # cero se lee como éxito en cualquier guion que lo corra.
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
