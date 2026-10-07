"""
visual.py — TalleRNN
Las funciones puras de dibujo: geometría de las gráficas, rangos de los ejes,
marcas y etiquetas, recorte de una curva contra la banda visible, paso de
coordenadas de datos a píxeles y troceado de una línea en guiones.

No importa `torch` ni `dearpygui`, y esa frontera es lo que permite ejercer
todo esto desde la consola sin abrir ventana y sin cargar PyTorch. Aquí no se
dibuja: se calcula dónde va cada cosa, y quien llama a Dear PyGui es `ui.py`.

Buena parte está portada de TalleCNN, donde el panel de curvas se calibró en
pantalla a lo largo de varias subtareas. Lo que cambia para TalleRNN va dicho
en el comentario de cada función.
"""

import math
from typing import NamedTuple

import config


class AreaGrafica(NamedTuple):
    """El rectángulo donde se dibuja una gráfica, en píxeles dentro de la lista
    de dibujo y con los márgenes ya descontados. Quien dibuja no vuelve a
    sumarlos."""
    x0: float
    y0: float
    x1: float
    y1: float


def dos_areas(ancho: int, alto: int) -> tuple:
    """Las dos gráficas del panel, la de la pérdida arriba y la del gradiente
    abajo, dentro de una lista de dibujo de `ancho` por `alto`.

    Devuelve (área de arriba, área de abajo). Lanza RuntimeError si no cabe
    alguna de las dos con ancho y alto positivos: es la misma guarda que en
    TalleCNN, y existe porque un área de alto cero o negativo no da ningún error
    al dibujar, simplemente sale una gráfica al revés o aplastada contra el
    borde.

    El reparto del alto deja una separación entre las dos: ahí van el eje
    horizontal de la de arriba con sus etiquetas y el título de la de abajo."""
    separacion = config.SEPARACION_GRAFICAS_PANEL2
    alto_util = alto - separacion
    alto_arriba = int(alto_util * config.PROP_GRAFICA_PERDIDA)
    alto_abajo = alto_util - alto_arriba

    x0 = config.MARGEN_IZQ_PANEL2
    x1 = ancho - config.MARGEN_DER_PANEL2
    arriba_y0 = config.MARGEN_SUP_PANEL2
    arriba_y1 = alto_arriba - config.MARGEN_INF_PANEL2
    abajo_y0 = alto_arriba + separacion + config.MARGEN_SUP_PANEL2
    abajo_y1 = alto - config.MARGEN_INF_PANEL2

    if x1 <= x0 or arriba_y1 <= arriba_y0 or abajo_y1 <= abajo_y0:
        raise RuntimeError(
            f"las dos gráficas del panel de curvas no caben en una lista de "
            f"{ancho}×{alto} px: quedarían de {x1 - x0:.0f} px de ancho y "
            f"{arriba_y1 - arriba_y0:.0f} y {abajo_y1 - abajo_y0:.0f} px de "
            f"alto")
    return (AreaGrafica(x0, arriba_y0, x1, arriba_y1),
            AreaGrafica(x0, abajo_y0, x1, abajo_y1))


def rango_vertical(series, referencias=(), suelo_minimo=0.0) -> tuple:
    """El suelo y el techo del eje vertical, siguiendo a las curvas.

    `series` son las mismas secuencias de (época, valor) que se van a dibujar,
    cada una acompañada de si su red divergió: pares (puntos, divergió).
    `referencias` son valores sueltos que tienen que caber siempre, como las dos
    rectas de la suma o el umbral de recorte; entran en el rango aunque no haya
    ninguna curva, que es lo que permite dibujar las rectas desde el reposo,
    antes de la primera época.

    Una red divergente se dibuja pero no entra en el cálculo. Su pérdida
    explotada arrastraría el techo y aplastaría a la otra contra el suelo, y lo
    que el alumno tiene que ver en el módulo Recorte es precisamente la
    trayectoria de la que sigue entrenando. Su curva se sigue viendo, recortada
    en el borde.

    Los valores que no son finitos se saltan: la época en que una red diverge
    llega al historial con la pérdida en NaN o en infinito, porque el bucle del
    par anota las cifras antes de mirar si divergió.

    `suelo_minimo` es cero para la pérdida, que no puede ser negativa, y None
    para la escala logarítmica, donde los valores son logaritmos y el suelo baja
    de cero."""
    valores = [valor
               for puntos, divergio in series if not divergio
               for _, valor in puntos if math.isfinite(valor)]
    valores += [v for v in referencias if math.isfinite(v)]
    if not valores:
        suelo = 0.0 if suelo_minimo is None else suelo_minimo
        return suelo, suelo + 1.0
    minimo, maximo = min(valores), max(valores)
    diferencia = maximo - minimo
    margen = (diferencia * config.MARGEN_RANGO_Y_PANEL2 if diferencia > 0
              else config.MARGEN_MINIMO_Y_PANEL2)
    suelo, techo = minimo - margen, maximo + margen
    if suelo_minimo is not None:
        suelo = max(suelo_minimo, suelo)
    if techo <= suelo:
        techo = suelo + config.MARGEN_MINIMO_Y_PANEL2
    return suelo, techo


def a_escala_log(valor: float) -> float:
    """log10 del valor, con un piso. En la gráfica de la norma del gradiente
    todo pasa por aquí antes de calcular el rango, de recortar y de pasar a
    píxeles, y desde ese punto todo es lineal en ese espacio: así el rango, el
    recorte y la conversión a píxeles no necesitan saber que hay otra escala.
    Solo las etiquetas vuelven a la escala original.

    El piso existe porque una norma puede ser cero —el gradiente se desvaneció
    del todo, que es justo lo que este panel tiene que poder enseñar— y log10(0)
    no es un número. Un valor que no es finito se deja pasar tal cual, para que
    el recorte lo trate como lo que es: un corte en la curva."""
    if not math.isfinite(valor):
        return valor
    return math.log10(max(valor, config.PISO_ESCALA_LOG))


def marcas_eje_x(rango: int) -> tuple:
    """Las marcas enteras del eje de épocas, de 0 al rango inclusive.

    El paso se redondea a 1, 2, 5 o 10 por la potencia de diez que toque, para
    que las marcas caigan en números que se leen. El paso nunca es menor que 1,
    porque las épocas son enteras."""
    if rango <= 0:
        raise RuntimeError(f"marcas_eje_x necesita un rango positivo: {rango}")
    bruto = rango / config.MARCAS_OBJETIVO_EJE_X
    potencia = 10 ** math.floor(math.log10(bruto))
    fraccion = bruto / potencia
    if fraccion < 1.5:
        redondo = 1
    elif fraccion < 3.5:
        redondo = 2
    elif fraccion < 7.5:
        redondo = 5
    else:
        redondo = 10
    paso = max(1, int(round(redondo * potencia)))
    return tuple(range(0, rango + 1, paso))


def marcas_eje_y(suelo: float, techo: float, divisiones: int) -> tuple:
    """Las marcas del eje vertical: `divisiones` + 1 valores repartidos por
    igual entre el suelo y el techo."""
    paso = (techo - suelo) / divisiones
    return tuple(suelo + paso * i for i in range(divisiones + 1))


def etiqueta_eje_y(valor: float, paso: float) -> str:
    """La etiqueta de una marca del eje vertical en escala lineal, con tantos
    decimales como haga falta para que dos marcas seguidas no salgan iguales.

    Los decimales salen del paso entre marcas y no de la magnitud del valor,
    porque el fallo que se quiere evitar es que las cinco marcas se rotulen
    igual, y eso pasa cuando la banda es estrecha, no cuando los valores son
    pequeños. El máximo acota el ancho de la etiqueta, y con él el margen
    izquierdo del panel; por debajo de una banda de unas diezmilésimas las
    etiquetas vuelven a repetirse, y se acepta a sabiendas."""
    if valor == 0:
        return "0"
    if paso <= 0:
        raise RuntimeError(f"etiqueta_eje_y necesita un paso positivo: {paso}")
    decimales = min(config.DECIMALES_MAX_ETIQUETA_Y,
                    max(config.DECIMALES_ETIQUETA_Y,
                        math.ceil(-math.log10(paso)) + 1))
    return f"{valor:.{decimales}f}"


def etiqueta_eje_y_log(exponente: float) -> str:
    """La etiqueta de una marca del eje vertical en escala logarítmica: la marca
    vive en espacio de logaritmos y la etiqueta dice el valor en la escala
    original, con tres cifras significativas.

    Por debajo de una centésima pasa a notación exponencial sin ceros de relleno
    en el exponente: el relleno sumaría un carácter que el margen izquierdo no
    tiene. Aquí la exponencial sí hace falta, porque la norma del gradiente de
    una RNN simple con T grande llega a valores diminutos, que es lo que la
    gráfica existe para enseñar."""
    valor = 10 ** exponente
    if valor < 0.01:
        mantisa, exp = f"{valor:.2e}".split("e")
        return f"{mantisa}e{int(exp)}"
    return f"{valor:#.3g}".rstrip(".")


def _recortar_segmento(p0, p1, suelo: float, techo: float):
    """Recorta el segmento entre dos puntos contra la banda [suelo, techo].

    Devuelve (punto inicial, punto final, empieza dentro, acaba dentro), o None
    si el segmento queda entero fuera. La época del cruce se interpola
    linealmente."""
    (e0, v0), (e1, v1) = p0, p1
    if (v0 < suelo and v1 < suelo) or (v0 > techo and v1 > techo):
        return None

    def cruce(limite):
        if v1 == v0:
            return e0
        return e0 + (limite - v0) * (e1 - e0) / (v1 - v0)

    a, empieza = (e0, v0), suelo <= v0 <= techo
    if not empieza:
        limite = suelo if v0 < suelo else techo
        a = (cruce(limite), limite)
    b, acaba = (e1, v1), suelo <= v1 <= techo
    if not acaba:
        limite = suelo if v1 < suelo else techo
        b = (cruce(limite), limite)
    return a, b, empieza, acaba


def recortar_por_banda(puntos, suelo: float, techo: float) -> tuple:
    """Parte una curva en los tramos que caben en la banda [suelo, techo].

    `puntos` son pares (época, valor) en espacio de datos, no de píxeles.
    Devuelve una tupla de tramos, cada uno una tupla de pares, todos dentro de
    la banda. Un segmento que cruza un borde se corta en el cruce; uno que queda
    entero fuera parte la curva en dos.

    Un valor que no es finito también parte la curva, y sin punto de cruce. No
    es un caso teórico: la época en que una red diverge llega al historial con
    la pérdida en NaN o en infinito, porque el bucle del par anota las cifras
    antes de mirar si divergió. Interpolar contra un NaN daría un cruce con una
    coordenada que no es un número, y esa coordenada llegaría a la lista de
    dibujo.

    Solo se recorta en el eje de los valores. En el de las épocas no hace falta:
    el rango horizontal es el número de épocas de la corrida, así que ninguna
    época dibujada se sale por los lados."""
    tramos = []
    actual = []
    previo = None
    for punto in puntos:
        if not math.isfinite(punto[1]):
            if actual:
                tramos.append(tuple(actual))
            actual = []
            previo = None
            continue
        if previo is None:
            if suelo <= punto[1] <= techo:
                actual = [punto]
        else:
            trozo = _recortar_segmento(previo, punto, suelo, techo)
            if trozo is None:
                if actual:
                    tramos.append(tuple(actual))
                actual = []
            else:
                a, b, empieza, acaba = trozo
                if not empieza or not actual:
                    if actual:
                        tramos.append(tuple(actual))
                    actual = [a]
                actual.append(b)
                if not acaba:
                    tramos.append(tuple(actual))
                    actual = []
        previo = punto
    if actual:
        tramos.append(tuple(actual))
    return tuple(tramos)


def punto_a_pixel(epoca: float, valor: float, area: AreaGrafica,
                  rango_x: int, suelo: float, techo: float) -> tuple:
    """De coordenadas de datos a píxeles dentro de la lista de dibujo. La x
    crece a la derecha y la y crece hacia abajo, así que el suelo de la banda
    cae en el borde inferior del área y el techo en el superior."""
    x = area.x0 + (epoca / rango_x) * (area.x1 - area.x0)
    y = area.y1 - ((valor - suelo) / (techo - suelo)) * (area.y1 - area.y0)
    return x, y


def trocear_en_guiones(puntos_px, largo: float, hueco: float) -> list:
    """Parte una polilínea en píxeles en los segmentos de una línea punteada.

    Devuelve una lista de pares (inicio, fin). Recorre la polilínea midiendo
    distancia y va alternando tramo dibujado y tramo en blanco, así que los
    guiones salen del mismo largo en los tramos rectos y en los curvos, y una
    línea horizontal de referencia se puntea igual que una curva."""
    if largo <= 0 or hueco <= 0:
        raise RuntimeError(
            f"trocear_en_guiones necesita largo y hueco positivos: "
            f"{largo}, {hueco}")
    segmentos = []
    recorrido = 0.0        # distancia acumulada dentro del ciclo guion+hueco
    for (x0, y0), (x1, y1) in zip(puntos_px, puntos_px[1:]):
        dx, dy = x1 - x0, y1 - y0
        distancia = math.hypot(dx, dy)
        if distancia == 0:
            continue
        posicion = 0.0
        while posicion < distancia:
            ciclo = recorrido % (largo + hueco)
            if ciclo < largo:
                paso = min(largo - ciclo, distancia - posicion)
                t0 = posicion / distancia
                t1 = (posicion + paso) / distancia
                segmentos.append(((x0 + dx * t0, y0 + dy * t0),
                                  (x0 + dx * t1, y0 + dy * t1)))
            else:
                paso = min(largo + hueco - ciclo, distancia - posicion)
            posicion += paso
            recorrido += paso
    return segmentos
