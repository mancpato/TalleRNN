"""
visual.py — TalleRNN
Las funciones puras de dibujo: geometría de las gráficas, rangos de los ejes,
marcas y etiquetas, recorte de una curva contra la banda visible, paso de
coordenadas de datos a píxeles y troceado de una línea en guiones.

No importa `torch` ni `dearpygui`, y esa frontera es lo que permite ejercer
todo esto desde la consola sin abrir ventana y sin cargar PyTorch. Sí importa
`numpy`, que hace falta para componer los píxeles de la textura del mapa de
calor y que no arrastra ninguna de las dos. Aquí no se dibuja: se calcula dónde
va cada cosa, y quien llama a Dear PyGui es `ui.py`.

Buena parte está portada de TalleCNN, donde el panel de curvas se calibró en
pantalla a lo largo de varias subtareas. Lo que cambia para TalleRNN va dicho
en el comentario de cada función.
"""

import math
from typing import NamedTuple

import numpy as np

import config


class AreaGrafica(NamedTuple):
    """El rectángulo donde se dibuja una gráfica, en píxeles dentro de la lista
    de dibujo y con los márgenes ya descontados. Quien dibuja no vuelve a
    sumarlos."""
    x0: float
    y0: float
    x1: float
    y1: float


def dos_areas(ancho: int, alto: int, filas_leyenda: int = 1,
              filas_rectas: int = 2) -> tuple:
    """Las dos gráficas del panel, la de la pérdida arriba y la del gradiente
    abajo, dentro de una lista de dibujo de `ancho` por `alto`.

    Devuelve (área de arriba, área de abajo). Lanza RuntimeError si no cabe
    alguna de las dos con ancho y alto positivos: es la misma guarda que en
    TalleCNN, y existe porque un área de alto cero o negativo no da ningún error
    al dibujar, simplemente sale una gráfica al revés o aplastada contra el
    borde.

    El reparto del alto deja una separación entre las dos: ahí van el eje
    horizontal de la de arriba con sus etiquetas y el título de la de abajo.

    Los dos márgenes superiores son distintos, y no es un descuido. Encima de
    cada área va una banda con su título y sus leyendas, y la de arriba lleva
    dos filas —el título con la leyenda de las redes, y debajo las dos
    rectas de referencia con su valor y su nombre— mientras la de abajo lleva
    una sola. Las leyendas están fuera del área porque dentro las tapaban las
    curvas: con T=100 la curva de la RNN simple corre pegada a la línea base de
    punta a punta, justo por donde pasaban el título y los rótulos de las
    rectas.

    `filas_leyenda` es cuántas filas se llevan los nombres de las redes, que con
    cuatro redes de nombre largo no caben en una. Cada fila de más le quita a la
    gráfica de arriba el alto de un renglón, y quien las cuenta es quien va a
    dibujarlas: aquí solo se descuenta el alto, para que el área y la banda digan
    lo mismo. `filas_rectas` es cuántas rectas de referencia lleva la gráfica de
    arriba, una por renglón: `MARGEN_SUP_PANEL2` cuenta dos, y cada una de más
    le quita a la gráfica un renglón, como en la suma, que lleva tres (D176)."""
    if filas_leyenda < 1:
        raise ValueError(f"la leyenda de las redes ocupa al menos una fila; se "
                         f"pidieron {filas_leyenda}")
    separacion = config.SEPARACION_GRAFICAS_PANEL2
    alto_util = alto - separacion
    alto_arriba = int(alto_util * config.PROP_GRAFICA_PERDIDA)

    x0 = config.MARGEN_IZQ_PANEL2
    x1 = ancho - config.MARGEN_DER_PANEL2
    arriba_y0 = (config.MARGEN_SUP_PANEL2
                 + (filas_leyenda - 1) * config.ALTO_LINEA_ROTULO
                 + max(filas_rectas - 2, 0) * config.ALTO_LINEA_ROTULO)
    arriba_y1 = alto_arriba - config.MARGEN_INF_PANEL2
    abajo_y0 = alto_arriba + separacion + config.MARGEN_SUP_GRAFICA_BAJA
    abajo_y1 = alto - config.MARGEN_INF_PANEL2

    if x1 <= x0 or arriba_y1 <= arriba_y0 or abajo_y1 <= abajo_y0:
        raise RuntimeError(
            f"las dos gráficas del panel de curvas no caben en una lista de "
            f"{ancho}×{alto} px: quedarían de {x1 - x0:.0f} px de ancho y "
            f"{arriba_y1 - arriba_y0:.0f} y {abajo_y1 - abajo_y0:.0f} px de "
            f"alto")
    return (AreaGrafica(x0, arriba_y0, x1, arriba_y1),
            AreaGrafica(x0, abajo_y0, x1, abajo_y1))


def tres_areas(ancho: int, alto: int, filas_leyenda: int = 1,
               filas_rectas: int = 2) -> tuple:
    """Las tres gráficas del panel de curvas de los paréntesis, dentro de una
    lista de dibujo de `ancho` por `alto`: el acierto de prueba arriba, la
    entropía cruzada de prueba en medio y la norma del gradiente abajo (D150).

    Devuelve las tres áreas de arriba abajo. Lanza RuntimeError si alguna no
    cabe con ancho y alto positivos, igual que `dos_areas` y por la misma razón:
    un área de alto cero o negativo no da ningún error al dibujar, sale una
    gráfica al revés o aplastada contra el borde.

    El reparto y los márgenes son los de `dos_areas`, con una separación más: la
    primera lleva encima la banda del título y de la leyenda de las redes, que
    crece con `filas_leyenda`, y las otras dos la banda corta del título y su
    recta de referencia. Entre cada par de gráficas queda el hueco donde van el
    eje de épocas de la de arriba y el título de la de abajo.

    Las proporciones salen de `config.PROP_TRES_GRAFICAS` y tienen que sumar
    uno; la guarda está porque si no sumaran, la última se quedaría con lo que
    sobrara o se saldría de la lista sin que nada avisara."""
    if filas_leyenda < 1:
        raise ValueError(f"la leyenda de las redes ocupa al menos una fila; se "
                         f"pidieron {filas_leyenda}")
    proporciones = config.PROP_TRES_GRAFICAS
    if abs(sum(proporciones) - 1.0) > 1e-9:
        raise RuntimeError(
            f"las proporciones de las tres gráficas tienen que sumar uno; "
            f"suman {sum(proporciones)}")
    separacion = config.SEPARACION_GRAFICAS_PANEL2
    alto_util = alto - 2 * separacion

    x0 = config.MARGEN_IZQ_PANEL2
    x1 = ancho - config.MARGEN_DER_PANEL2
    areas = []
    cima = 0
    for numero, proporcion in enumerate(proporciones):
        # La última se estira hasta el borde en lugar de medir su proporción,
        # para que el redondeo de las dos primeras no deje una franja muerta
        # abajo ni se la coma al eje de la última.
        fondo = (alto if numero == len(proporciones) - 1
                 else cima + int(alto_util * proporcion) + separacion)
        y0 = cima + (config.MARGEN_SUP_PANEL2
                     + max(filas_rectas - 2, 0) * config.ALTO_LINEA_ROTULO
                     + (filas_leyenda - 1) * config.ALTO_LINEA_ROTULO
                     if numero == 0 else config.MARGEN_SUP_GRAFICA_BAJA)
        y1 = fondo - config.MARGEN_INF_PANEL2
        if x1 <= x0 or y1 <= y0:
            raise RuntimeError(
                f"las tres gráficas del panel de curvas no caben en una lista "
                f"de {ancho}×{alto} px: la {numero + 1} quedaría de "
                f"{x1 - x0:.0f} px de ancho y {y1 - y0:.0f} px de alto")
        areas.append(AreaGrafica(x0, y0, x1, y1))
        cima = fondo
    return tuple(areas)


def rango_vertical(series, referencias=(), suelo_minimo=0.0) -> tuple:
    """El suelo y el techo del eje vertical, siguiendo a las curvas.

    `series` son las mismas secuencias de (época, valor) que se van a dibujar.
    `referencias` son valores sueltos que tienen que caber siempre, como el
    umbral de recorte; entran en el rango aunque no haya ninguna curva, que es
    lo que permite dibujar las rectas desde el reposo, antes de la primera
    época.

    Una red que divergió entra en el cálculo como cualquier otra, con los
    valores que tenga. Antes se excluía entera, y con eso la norma del
    gradiente de la IRNN en Inicialización con T=200 desaparecía: divergió en la
    época 58, sus cincuenta y siete épocas anteriores valían entre 5 y 30, y el
    eje se quedaba en el umbral de recorte, 1.00, con toda la curva fuera por
    arriba como una fila de triángulos. Lo que esa curva muestra —el gradiente
    creciendo hasta reventar— es justo la lección del módulo Recorte. El eje es
    logarítmico, así que un valor grande no aplasta a la otra curva.

    Los valores que no son finitos se saltan: la época en que una red diverge
    llega al historial con la pérdida en NaN o en infinito, porque el bucle del
    par anota las cifras antes de mirar si divergió.

    `suelo_minimo` es cero para la pérdida, que no puede ser negativa, y None
    para la escala logarítmica, donde los valores son logaritmos y el suelo baja
    de cero."""
    valores = [valor
               for puntos in series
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


def a_escala_log_sin_piso(valor: float) -> float:
    """log10 del valor sin aplastarlo contra ningún piso: el logaritmo de
    verdad si el valor es positivo, menos infinito si es cero exacto, y el
    valor tal cual si no es finito.

    Existe aparte de `a_escala_log` porque la curva de la señal de error del
    panel del gradiente y la de la norma del gradiente del panel de curvas
    quieren cosas distintas del piso. En la de la norma, el eje sigue a las
    curvas y no tiene ninguna referencia que lo fije por abajo, así que un
    valor diminuto sin piso estiraría el eje decenas de décadas y aplastaría
    todo lo demás; ahí el piso del valor hace de tope. En la de la señal de
    error el eje tiene su piso fijado por fuera —el del color del mapa, D43—,
    así que aplastar el valor aquí solo conseguía que la curva corriera pegada
    a ese piso en lugar de salirse de él: con T=100 en la época 21 corría sobre
    el piso del paso 1 al 42, que es lo que Miguel vio en pantalla. Lo que se
    sale por abajo se marca en el borde, como las pérdidas que se salen por
    arriba (D37), y para marcarlo hay que saber que se salió.

    Menos infinito y no un número muy pequeño para el cero exacto: así el cero
    parte la curva en lugar de unirla con una recta que bajaría a un valor que
    no se midió, y queda distinguible del resto para pintarle su marca en el
    rosa del mapa (D41, D79)."""
    if not math.isfinite(valor):
        return valor
    if valor <= 0.0:
        return -math.inf
    return math.log10(valor)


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
    la pérdida en NaN o en infinito, porque el bucle anota las cifras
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


def techo_perdida(linea_base: float) -> float:
    """El techo del eje de la pérdida: un poco más que la línea base del
    problema.

    El eje de la pérdida es fijo en toda la corrida y no sigue a las curvas, al
    revés que el de la norma del gradiente. La razón se vio en pantalla: con la
    semilla 6226 y T=100 ninguna red baja de la línea base, y un
    eje que sigue a las curvas se ajustaba al intervalo de 0.1628 a 0.1700, con
    lo que el ruido de la pérdida llenaba la gráfica y se leía como si las redes
    oscilaran. Con el eje fijo, esa corrida se ve como lo que es: dos curvas
    pegadas a la línea base que no se mueven.

    Lo que se sale por arriba no se pierde: el dibujo lo marca en el borde
    superior, para que una pérdida que explota en el módulo Recorte se vea aunque
    su valor no quepa."""
    if linea_base <= 0:
        raise RuntimeError(
            f"techo_perdida necesita una línea base positiva: {linea_base}")
    return linea_base * config.FACTOR_TECHO_PERDIDA


def marcas_eje_y_lineal(suelo: float, techo: float) -> tuple:
    """Las marcas del eje vertical en escala lineal, repartidas por igual."""
    paso = (techo - suelo) / config.DIVISIONES_REJILLA_PANEL2
    return tuple(suelo + paso * i
                 for i in range(config.DIVISIONES_REJILLA_PANEL2 + 1))


def _escalera_por_decadas(suelo: float, techo: float, mantisas,
                          cada: int) -> tuple:
    """Las marcas de la forma mantisa por diez elevado a la década que caen
    dentro de [suelo, techo], tomando una década de cada `cada`.

    `mantisas` suele ser (1, 2, 5), que son los números redondos de una escala
    logarítmica, o una sola de ellas cuando lo que hace falta es una marca por
    década o menos. Que la mantisa pueda ser el 2 o el 5 y no solo el 1 no es
    un adorno: con un rango de 0.114 a 2.34, que es el que la norma del
    gradiente tuvo en Celda con T=10 en la época 47, la única potencia de diez
    que cae dentro es el 1 y el eje se quedaba con una sola marca. Anclando en
    el 2 caen el 0.2 y el 2, que son dos marcas separadas por una década
    entera."""
    marcas = []
    decada = math.floor(suelo) - 1
    while decada <= math.ceil(techo):
        if (decada - math.floor(suelo)) % cada == 0:
            for m in mantisas:
                valor = math.log10(m) + decada
                if suelo <= valor <= techo:
                    marcas.append(valor)
        decada += 1
    return tuple(sorted(marcas))


def _escaleras_lineales(suelo: float, techo: float) -> list:
    """Las escaleras de números redondos en la escala original, de la más densa
    a la más espaciada, para una banda donde no cae ninguna potencia de diez ni
    su mitad ni su quinto.

    Hacen falta porque una banda puede ser más estrecha que un escalón de la
    serie 1, 2, 5: la señal de error de Recorte con T=10 al terminar la corrida
    iba de 0.2207 a 0.4052, y entre el 0.2 y el 0.5 no hay ningún número de esa
    serie, así que el eje se quedaba sin ninguna marca. En una banda tan
    estrecha la escala logarítmica y la lineal casi coinciden —un dieciseisavo
    de década—, así que los redondos de la lineal son redondos a la vista: el
    0.25, el 0.30, el 0.35.

    El paso sale de la misma serie 1, 2, 5 por la potencia de diez que toque,
    tomada sobre el ancho de la banda, y solo se devuelven las escaleras con al
    menos dos marcas. Las marcas vuelven en espacio de logaritmos, que es donde
    vive el eje."""
    bajo, arriba = 10.0 ** suelo, 10.0 ** techo
    if not (math.isfinite(bajo) and math.isfinite(arriba)) or bajo <= 0.0:
        return []
    ancho = arriba - bajo
    if ancho <= 0.0:
        return []

    base = math.floor(math.log10(ancho))
    pasos = sorted(m * 10.0 ** p
                   for p in range(base - 2, base + 2)
                   for m in (1.0, 2.0, 5.0))
    escaleras = []
    for paso in pasos:
        primera = math.ceil(bajo / paso) * paso
        if primera > arriba:
            continue
        cuantas = int((arriba - primera) / paso) + 1
        valores = [primera + i * paso for i in range(cuantas)]
        valores = [math.log10(v) for v in valores if v > 0.0]
        if len(valores) >= 2:
            escaleras.append(tuple(valores))
    return escaleras


def marcas_eje_y_log(suelo: float, techo: float, alto: float,
                     alto_linea: float) -> tuple:
    """Las marcas del eje vertical en escala logarítmica: números redondos que
    caigan dentro del rango y que quepan rotulados en `alto` píxeles sin
    encimarse, y nunca menos de dos.

    Repartir las marcas por igual, que es lo que vale para la escala lineal, da
    en la logarítmica valores que no se leen: con un rango de 0.1 a 0.4 salían
    0.103, 0.211 y 0.431, que es lo que Miguel vio en pantalla. En logarítmica
    las marcas tienen que caer en números redondos, y los redondos son las
    potencias de diez y sus mitades y quintos.

    Cuáles de ellas se quedan lo decide el alto que hay, no un número fijo de
    marcas, y es el mismo criterio que el eje de los pasos aplica al ancho
    (D62). Un tope por conteo no sirve, porque lo que encima dos rótulos no es
    cuántos son sino lo juntos que caen: en la gráfica de la señal de error con
    T=10 y semilla 42, las ocho marcas de 1.00 a 5.00e-3 cabían bajo un tope de
    ocho y se escribían unas sobre otras, porque esa gráfica tiene unas decenas
    de píxeles de alto. Y en la serie 1, 2, 5 las marcas no están repartidas por
    igual —de 1 a 2 hay 0.301 décadas y de 2 a 5 hay 0.398—, así que lo que se
    mide es la separación más corta entre dos seguidas.

    Por qué nunca menos de dos, que es lo que esta versión arregla. Un eje con
    una sola marca no dice la escala: con el 1.00 solo, el alumno no sabe si de
    ahí al borde de arriba hay media década o cuatro. Y uno sin ninguna no dice
    nada. Los dos casos salieron en pantalla y están medidos: la norma del
    gradiente en Celda con T=10 en la época 47, de 0.114 a 2.34, daba una sola
    marca; la señal de error en Recorte con T=10 al terminar, de 0.2207 a
    0.4052, no daba ninguna. Lo que faltaba eran dos cosas: poder anclar la
    marca por década en el 2 o en el 5 y no solo en el 1, y poder bajar a los
    redondos de la escala lineal cuando la banda es más estrecha que un escalón
    de la serie.

    El orden en que se prueban las escaleras va de la más densa a la más
    espaciada y se devuelve la primera que sirva, así que el eje lleva todas las
    marcas que caben y ni una más. Si ninguna sirve entera, se queda con los dos
    extremos de la más densa, que es el par de redondos más separado que la
    banda admite; y si ni eso, con los dos bordes de la banda."""
    if techo <= suelo:
        raise RuntimeError(
            f"marcas_eje_y_log necesita techo mayor que suelo: {suelo}, {techo}")
    if alto <= 0 or alto_linea <= 0:
        raise RuntimeError(
            f"marcas_eje_y_log necesita alto y alto de línea positivos: "
            f"{alto}, {alto_linea}")

    def sirven(marcas) -> bool:
        """Si estas marcas se pueden rotular: que los rótulos no se toquen y que
        no haya dos iguales.

        Lo primero es geometría: el rótulo va centrado en su marca, así que dos
        seguidas necesitan el alto de una línea más un hueco.

        Lo segundo es que un rótulo repetido no rotula nada. `etiqueta_eje_y_log`
        escribe tres cifras significativas, y en una banda estrecha una escalera
        densa puede caber de sobra y aun así escribir el mismo número dos veces:
        con una banda de 0.02 décadas —la más estrecha que `rango_vertical`
        devuelve, la de una gráfica con un solo punto— en 400 píxeles salían
        1.00, 1.00, 1.01, 1.01, 1.02… Se rechaza la escalera y se prueba la
        siguiente, que es más espaciada y sí distingue, en lugar de escribir más
        dígitos: el ancho de la etiqueta es lo que fija el margen izquierdo del
        panel."""
        separacion = min(b - a for a, b in zip(marcas, marcas[1:]))
        pixeles = separacion / (techo - suelo) * alto
        if pixeles < alto_linea + config.HUECO_ETIQUETA_EJE_Y:
            return False
        rotulos = [etiqueta_eje_y_log(m) for m in marcas]
        return len(set(rotulos)) == len(rotulos)

    escaleras = [_escalera_por_decadas(suelo, techo, (1.0, 2.0, 5.0), 1)]
    for cada in range(1, 20):
        for ancla in (1.0, 2.0, 5.0):
            escaleras.append(
                _escalera_por_decadas(suelo, techo, (ancla,), cada))
    escaleras += _escaleras_lineales(suelo, techo)

    con_dos = [m for m in escaleras if len(m) >= 2]
    for marcas in con_dos:
        if sirven(marcas):
            return marcas

    # Ninguna escalera entera sirve, así que la banda es más corta de lo que
    # piden dos rótulos seguidos de la escalera más espaciada. Quedan dos
    # recursos, en este orden: los dos extremos de la escalera más densa, que
    # son el par de redondos más separado que la banda admite; y los dos bordes
    # de la banda, que dan la separación máxima que existe —el alto entero— a
    # cambio de rotular dos números que no son redondos. Se prefiere lo
    # primero mientras quepa, porque un eje rotulado en 0.500 y 2.00 se lee
    # mejor que uno rotulado en 0.221 y 4.53; pero un eje cuyos dos rótulos se
    # tocan no se lee de ninguna manera, y eso es lo que el segundo recurso
    # evita.
    for par in ([(con_dos[0][0], con_dos[0][-1])] if con_dos else []) \
            + [(suelo, techo)]:
        if sirven(par):
            return par
    return (suelo, techo)


def factor_por_paso(serie):
    """La tasa de decaimiento de g_t, como el factor por el que se multiplica la
    señal de error en cada paso HACIA ATRÁS: 10 elevado a MENOS la pendiente del
    ajuste por mínimos cuadrados de log10 g_t contra t.

    Devuelve (factor, primer paso ajustado, último paso ajustado), o None si no
    hay con qué ajustar.

    El signo va hacia atrás y no hacia adelante, y es el sentido en que viaja la
    señal: la pérdida nace al final de la secuencia y retrocede paso a paso.
    Así, un factor de 0.57 quiere decir que al retroceder un paso la señal se
    queda en el 57 % de lo que era, que es el gradiente desvaneciéndose, y un
    factor de 1.00 quiere decir que llega igual de lejos a todos los pasos, que
    es lo que hace la LSTM cuando resuelve el problema. Es el factor de las
    flechas de la novena página de BasicRNA.

    Al revés —10 elevado a más la pendiente— decía lo mismo con el número
    invertido, ×1.74 donde la señal se multiplica por 0.57, y eso se leía como
    si la señal creciera (D44).

    Los ceros exactos se excluyen del ajuste, porque su logaritmo no existe; por
    eso la función devuelve el primer y el último paso que entraron, para que la
    pantalla pueda decir sobre qué tramo se ajustó. `serie` son los valores de
    g_t en orden, empezando por el paso 1."""
    puntos = [(t + 1, math.log10(v)) for t, v in enumerate(serie)
              if math.isfinite(v) and v > 0.0]
    if len(puntos) < 2:
        return None
    n = len(puntos)
    media_t = sum(t for t, _ in puntos) / n
    media_y = sum(y for _, y in puntos) / n
    covarianza = sum((t - media_t) * (y - media_y) for t, y in puntos)
    varianza = sum((t - media_t) ** 2 for t, _ in puntos)
    if varianza == 0:
        return None
    return 10 ** (-covarianza / varianza), puntos[0][0], puntos[-1][0]


# ── La paleta del mapa de gradiente ──────────────────────────────────────────

def _interpolar_paleta(puntos_control, n: int):
    """Una tabla de n colores interpolando linealmente entre los puntos de
    control, cada uno (R, G, B) de 0 a 255. Devuelve un array (n, 3) de floats
    de 0 a 1, que es como Dear PyGui quiere los píxeles de una textura."""
    control = np.array(puntos_control, dtype=np.float32) / 255.0
    posiciones = np.linspace(0.0, 1.0, len(control))
    destino = np.linspace(0.0, 1.0, n)
    return np.stack([np.interp(destino, posiciones, control[:, canal])
                     for canal in range(3)], axis=1)


def tabla_color_gradiente(n: int = 256):
    """La tabla de color del mapa de gradiente, del piso de la escala al techo.

    Va de un morado muy oscuro a un amarillo claro, pasando por azul, verde y
    naranja. Es una rampa que crece en claridad de punta a punta, así que el
    orden de los valores se lee sin tener que consultar la leyenda y se sigue
    leyendo en una copia en blanco y negro o para quien no distingue el rojo del
    verde; una rampa de un solo tono no daría tanto contraste entre dos valores
    cercanos."""
    return _interpolar_paleta(config.PALETA_GRADIENTE, n)


def mapa_a_rgba(filas, piso: float, techo: float, ancho: int, alto: int):
    """Convierte las filas de la sonda en los píxeles de la textura del mapa de
    calor.

    `filas` es una lista con una entrada por época, de la cero hacia abajo: una
    secuencia de g_t, o None si esa época no tiene fila —la época en que una red
    diverge no la tiene, porque de ella no se guarda copia de los pesos—.
    Devuelve un array (alto, ancho, 4) de floats de 0 a 1 del tamaño de la
    textura entera.

    Los datos se reparten por toda la textura repitiendo cada valor en el bloque
    de píxeles que le toca, en lugar de ocupar una esquina y dejar el resto sin
    usar. Es lo que hace que cada paso se vea como una columna nítida. Dibujar
    la esquina y recortar con coordenadas de textura dejaba al borde derecho e
    izquierdo del mapa pegados a píxeles sin pintar, y al estirar la imagen el
    dibujo los mezclaba: con T=10 los dos bordes salían grises y borrosos, que
    es lo que Miguel vio en pantalla. Con la textura llena, el estirado solo
    interpola dentro de un bloque de valores iguales y entre bloques vecinos,
    así que cada columna conserva su color salvo en una fracción pequeña de su
    ancho.

    Las épocas que todavía no se han entrenado quedan transparentes y no de un
    color: así se ven del fondo de la gráfica y el mapa crece hacia abajo a la
    vista, en lugar de aparecer sobre un bloque que no significa nada.

    Un g_t que vale exactamente cero lleva un color propio, el de la leyenda, y
    no el del piso de la escala. Cero exacto quiere decir que el gradiente que
    llega a ese paso es cero en todas sus componentes y en las 64 muestras: cayó
    por debajo de lo que la precisión sencilla puede representar y la red ya no
    recibe de ahí ninguna corrección. Es una cosa distinta de ser pequeño, y por
    eso no es el extremo de la rampa (D41, D79). Que el color marque eso y no un
    desbordamiento de la medida es lo que la norma en doble precisión de
    `sonda._normas` garantiza.

    El valor se mete en la escala antes de pasar a color, así que lo que queda
    por debajo del piso o por encima del techo se dibuja con el color del
    extremo. Cuánto satura con el rango elegido está medido y escrito en
    `config.PISO_MAPA_GRADIENTE`."""
    tabla = tabla_color_gradiente()
    color_cero = np.array(config.COLOR_CERO_EXACTO[:3],
                          dtype=np.float32) / 255.0
    n_filas = len(filas)
    n_pasos = max((len(f) for f in filas if f is not None), default=0)
    if n_filas == 0 or n_pasos == 0:
        return np.zeros((alto, ancho, 4), dtype=np.float32)

    # Primero el mapa en su tamaño propio, una celda por paso y por época.
    celdas = np.zeros((n_filas, n_pasos, 4), dtype=np.float32)
    for indice, fila in enumerate(filas):
        if fila is None:
            continue
        valores = np.asarray(fila, dtype=np.float64)
        n = min(len(valores), n_pasos)
        if n == 0:
            continue
        valores = valores[:n]

        es_cero = valores <= 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            logaritmos = np.log10(np.where(es_cero, 1.0, valores))
        posicion = np.clip((logaritmos - piso) / (techo - piso), 0.0, 1.0)
        indices = (posicion * (len(tabla) - 1)).astype(np.int32)

        celdas[indice, :n, :3] = tabla[indices]
        celdas[indice, :n, 3] = 1.0
        # Los no finitos no son dibujables y se dejan transparentes: no debería
        # haberlos, porque de la época en que una red diverge no se guarda copia
        # y por tanto no se sondea, pero un hueco transparente es mejor que un
        # color falso.
        no_finitos = ~np.isfinite(valores)
        celdas[indice, :n][es_cero & ~no_finitos, :3] = color_cero
        celdas[indice, :n][no_finitos, 3] = 0.0

    # Y después, el mismo mapa repartido por toda la textura: cada píxel toma el
    # valor de la celda que le cae debajo, sin promediar ninguna con su vecina.
    columnas = np.minimum((np.arange(ancho) * n_pasos) // ancho, n_pasos - 1)
    renglones = np.minimum((np.arange(alto) * n_filas) // alto, n_filas - 1)
    return celdas[renglones[:, None], columnas[None, :]]


def filas_de_texto_de_los_mapas(redes: int) -> int:
    """Cuántos renglones de texto van entre el último mapa y la gráfica de la
    señal de error: a la izquierda el título de la gráfica, que ocupa dos, y a
    su derecha el factor por paso de cada red, uno por renglón.

    Los factores van uno por renglón y no varios en el mismo: en la misma fila
    no caben con la ventana en su tamaño mínimo, y dos factores juntos se leían
    como una sola cadena. Con más redes que renglones reservados, las que no
    caben se quedan fuera antes que taparse unas a otras, y por eso el tope está
    aquí y no en quien dibuja.

    La banda mide lo que pida la más alta de las dos cosas, y nunca menos de los
    dos renglones del título. Antes el título gastaba una fila propia encima de
    los factores, así que la banda medía siempre una más.

    Detrás de los factores de la época actual va uno más, el de la curva
    discontinua de la época cero de la red seleccionada (D172), y su renglón se
    reserva siempre, también antes de la época 1, cuando todavía no se dibuja:
    reservarlo solo cuando aparece movería los mapas al terminar la primera
    época y otra vez al recargar el enjambre."""
    return max(2, min(redes, config.FILAS_FACTOR_PANEL1) + 1)


def alto_de_las_tiras(redes: int) -> int:
    """Lo que ocupan, debajo de la gráfica de la señal de error, las tiras de lo
    que cada red deja por debajo del piso: una por red, con su separación, y la
    que las separa del área de la gráfica.

    Es alto que depende del número de redes, así que no puede ser un margen
    constante y se suma aparte."""
    return (config.SEPARACION_ANTES_TIRAS + redes * config.ALTO_TIRA
            + max(redes - 1, 0) * config.SEPARACION_TIRAS)


def _alto_fijo_de_los_mapas(redes: int) -> int:
    """Lo que la lista de los mapas gasta en lo que no se puede encoger, de
    arriba abajo: la banda de títulos del panel, una separación por hueco entre
    mapas —ahí va el nombre de la red de abajo—, la separación antes de la
    gráfica de g_t, las filas de texto que van sobre ella, las tiras de lo que
    queda bajo el piso y el margen de abajo, donde van las etiquetas del eje de
    los pasos.

    Lo calculan `areas_mapas`, para repartir lo que sobra, y
    `alto_minimo_mapas`, para decir cuánto hace falta; de ahí que esté aquí y no
    dentro de la primera."""
    return (config.MARGEN_SUP_MAPAS
            + (redes - 1) * config.SEPARACION_ENTRE_MAPAS
            + config.SEPARACION_MAPAS
            + filas_de_texto_de_los_mapas(redes) * config.ALTO_LINEA_ROTULO
            + alto_de_las_tiras(redes)
            + config.MARGEN_INF_MAPAS)


def alto_minimo_mapas(redes: int) -> int:
    """El alto más pequeño con el que la lista de los mapas dibuja algo: lo que
    gasta en texto y márgenes, más un mapa del alto mínimo por red, más la
    gráfica de la señal de error.

    Lo usa quien reparte el alto del panel 1 para no dejar los mapas sin
    dibujar: por debajo de esto `areas_mapas` no devuelve áreas, y el panel se
    quedaría con la mitad de arriba en blanco y un mensaje en la consola. Con
    cuatro redes y el selector entre h_t y c_t en pantalla, en la ventana en su
    tamaño mínimo, es lo que decide que los mapas se dibujen y las vistas se
    encojan en lugar de lo contrario (spec §8.1)."""
    return (_alto_fijo_de_los_mapas(redes) + redes * config.ALTO_MINIMO_MAPA
            + config.ALTO_MINIMO_GRAFICA_GT)


def areas_mapas(ancho: int, alto: int, redes: int) -> tuple:
    """Las áreas de la lista de los mapas: un mapa por red, uno encima de otro,
    y debajo la gráfica de g_t de la época actual.

    Devuelve (tupla de mapas en el orden de las redes, gráfica). Todos los mapas
    miden lo mismo y empiezan y acaban en la misma x, que es lo que hace que el
    mismo paso de dos redes caiga en la misma columna; esa alineación es la
    razón de ser de la disposición (D39).

    El alto de cada mapa sale de repartir el alto de los mapas entre las redes
    que hay, así que con tres redes cada mapa mide dos tercios de lo que medía
    con dos. Encima de cada mapa cabe una fila de texto con el nombre de su red,
    y encima del primero dos: el título con el estado que se mira y la leyenda
    de la escala de color.

    Lanza RuntimeError si alguna no cabe, como la geometría del panel de
    curvas: un área de alto cero o negativo no da ningún error al dibujar,
    simplemente sale una gráfica al revés o aplastada contra el borde."""
    if redes < 1:
        raise RuntimeError(f"el panel del gradiente necesita al menos una red; "
                           f"llegaron {redes}")
    entre = config.SEPARACION_ENTRE_MAPAS
    disponible = alto - _alto_fijo_de_los_mapas(redes)

    # Lo que queda se reparte entre los mapas y la gráfica, y la gráfica no baja
    # de su mínimo aunque la proporción se lo quite: con muchas redes los mapas
    # se la comerían entera.
    alto_mapas = int(disponible * config.PROP_MAPAS_SOBRE_SENAL)
    alto_gt = disponible - alto_mapas
    if alto_gt < config.ALTO_MINIMO_GRAFICA_GT:
        alto_gt = min(config.ALTO_MINIMO_GRAFICA_GT, disponible)
        alto_mapas = disponible - alto_gt
    alto_util = alto_mapas // redes

    x0 = config.MARGEN_IZQ_PANEL1
    x1 = ancho - config.MARGEN_DER_PANEL1
    if (x1 <= x0 or alto_util < config.ALTO_MINIMO_MAPA
            or alto_gt < config.ALTO_MINIMO_GRAFICA_GT):
        raise RuntimeError(
            f"los mapas y la señal de error no caben en una lista de "
            f"{ancho}×{alto} px con {redes} redes: quedarían de {x1 - x0:.0f} "
            f"px de ancho, los mapas de {alto_util} px de alto y la gráfica de "
            f"{alto_gt} px")

    primero_y0 = config.MARGEN_SUP_MAPAS
    mapas = [AreaGrafica(x0, primero_y0 + i * (alto_util + entre), x1,
                         primero_y0 + i * (alto_util + entre) + alto_util)
             for i in range(redes)]
    gt_y0 = mapas[-1].y1 + config.SEPARACION_MAPAS + \
        filas_de_texto_de_los_mapas(redes) * config.ALTO_LINEA_ROTULO
    gt_y1 = gt_y0 + alto_gt
    return tuple(mapas), AreaGrafica(x0, gt_y0, x1, gt_y1)


def tiras_bajo_el_piso(serie, piso: float) -> tuple:
    """Los tramos de pasos en que una señal de error queda por debajo del piso
    de la escala, como una tupla de `(primer paso, último paso, es cero)` con
    los pasos contados desde cero.

    `serie` son los valores ya en escala logarítmica, uno por paso, tal como la
    curva los dibuja: menos infinito donde g_t vale cero exacto. Un paso cuenta
    como tira si su valor no llega al piso, y la tira dice además si ahí la
    señal es cero exacto, que es una cosa distinta de ser pequeña (D41, D79) y
    se pinta del rosa del mapa.

    Por tramos y no paso a paso, y los tramos no mezclan el cero con lo que solo
    es pequeño: lo que la tira tiene que dejar ver es qué parte de la secuencia
    tiene cada red apagada y dónde se apagó del todo. Con T=200 y la señal bajo
    el piso en todos los pasos, paso a paso serían doscientos rectángulos por
    red y por repintado donde con uno se dice lo mismo."""
    tramos = []
    inicio = None
    cero_tramo = False
    for paso, valor in enumerate(serie):
        es_cero = valor == -math.inf
        dentro = valor < piso
        if dentro and inicio is not None and es_cero == cero_tramo:
            continue                      # sigue el tramo que ya venía
        if inicio is not None:
            tramos.append((inicio, paso - 1, cero_tramo))
            inicio = None
        if dentro:
            inicio, cero_tramo = paso, es_cero
    if inicio is not None:
        tramos.append((inicio, len(serie) - 1, cero_tramo))
    return tuple(tramos)


def _distancia_a_segmento(x: float, y: float, a, b) -> float:
    """Distancia del punto (x, y) al segmento a–b, no a la recta que lo
    contiene: la proyección se recorta a los extremos. Un segmento de largo
    cero es un punto. Portada de TalleCNN."""
    (ax, ay), (bx, by) = a, b
    dx, dy = bx - ax, by - ay
    largo2 = dx * dx + dy * dy
    if largo2 == 0:
        return math.hypot(x - ax, y - ay)
    t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / largo2))
    return math.hypot(x - (ax + t * dx), y - (ay + t * dy))


def curva_en_punto(polilineas, x: float, y: float, tolerancia: float):
    """El índice de la red cuya curva pasa más cerca de (x, y), o `None` si
    ninguna queda a `tolerancia` píxeles o menos.

    `polilineas` es una secuencia de pares `(índice de la red, puntos)` con los
    puntos en píxeles de la lista de dibujo: exactamente los que el panel de
    curvas acaba de dibujar. Es el mismo principio que `mapa_en_punto` aplicado
    a las curvas (D147 de TalleCNN): la búsqueda recorre la misma geometría que
    se dibujó y no una versión recalculada que pudiera discrepar en silencio.

    La distancia es al segmento y no al vértice: entre dos épocas hay decenas de
    píxeles de curva sin ningún vértice, y midiendo solo a los vértices esa
    curva no respondería al ratón. Con dos curvas a la misma distancia gana la
    que aparece antes en la secuencia. Un tramo de un solo punto —la primera
    época— cuenta como ese punto.

    Lanza RuntimeError con una tolerancia negativa, que no dejaría acertar nunca
    y lo haría sin avisar."""
    if tolerancia < 0:
        raise RuntimeError(
            f"curva_en_punto necesita una tolerancia no negativa: "
            f"{tolerancia}")
    mejor, mejor_d = None, None
    for indice, puntos in polilineas:
        if not puntos:
            continue
        if len(puntos) == 1:
            d = math.hypot(x - puntos[0][0], y - puntos[0][1])
        else:
            d = min(_distancia_a_segmento(x, y, a, b)
                    for a, b in zip(puntos, puntos[1:]))
        if d <= tolerancia and (mejor_d is None or d < mejor_d):
            mejor, mejor_d = indice, d
    return mejor


def mapa_en_punto(areas, x: float, y: float):
    """El índice del mapa que contiene el punto (x, y), o `None` si no lo
    contiene ninguno: el hueco entre dos mapas, la banda de los títulos y todo
    lo que queda fuera dan `None`.

    Es la función del clic que selecciona una red (spec §8.7), y recorre LAS
    MISMAS áreas que se dibujaron en lugar de volver a calcularlas. Es la
    disciplina de `celda_en_punto` de TalleCNN (D71 de allí): con una sola
    fuente de rectángulos, un error de colocación no puede esconderse detrás de
    un dibujo correcto, porque el dibujo y el clic estarían mal en el mismo
    sitio y se vería.

    Intervalos semiabiertos, x0 <= x < x1 y y0 <= y < y1: con intervalos
    cerrados, la fila y1 de un mapa pertenecería también al siguiente cuando la
    separación entre los dos fuera cero, y cuál ganara dependería del orden del
    recorrido.

    El marco de la red seleccionada se dibuja un píxel por fuera del área y no
    entra aquí: lo que se compara es el rectángulo del mapa, igual para todas
    las redes, y no un borde que solo una tiene."""
    for indice, area in enumerate(areas):
        if area.x0 <= x < area.x1 and area.y0 <= y < area.y1:
            return indice
    return None


def y_de_fila(area: AreaGrafica, epoca: int, filas: int) -> float:
    """La y en píxeles del centro de la franja que le toca a una época en un
    mapa de calor.

    El mapa tiene una fila por época más la de la época cero, y la de la época
    cero es la de arriba: la época n cae en la franja n contando desde arriba
    desde cero. El centro y no el borde, porque es donde va la marca de la
    divergencia y donde se alinea la etiqueta del eje; una marca en el borde se
    leería como si fuera de la fila de al lado."""
    if filas < 1:
        raise RuntimeError(f"un mapa necesita al menos una fila: {filas}")
    if not 0 <= epoca < filas:
        raise RuntimeError(
            f"la época {epoca} no cae en un mapa de {filas} filas")
    return area.y0 + (epoca + 0.5) * (area.y1 - area.y0) / filas


def matriz_a_rgba(filas, piso: float, techo: float, lado_textura: int):
    """Convierte la matriz de memoria en los píxeles de su textura.

    `filas` es la matriz como una secuencia de T filas de T valores: la fila t
    dice cuánto depende el estado del paso t de la entrada de cada paso s. El
    eje horizontal es s y el vertical t, con t creciendo hacia abajo, así que la
    diagonal va de la esquina de arriba a la izquierda a la de abajo a la
    derecha y el triángulo vacío queda arriba a la derecha.

    El triángulo s > t se pinta de un gris propio y no del color del piso: ahí
    la entrada no había ocurrido y la derivada es cero por construcción, no
    porque se haya medido que la red no recuerda. Son dos cosas distintas y el
    dibujo no debe confundirlas.

    Los datos se reparten por toda la textura repitiendo cada valor en el bloque
    que le toca, como en el mapa de gradiente, para que cada celda salga nítida
    en lugar de mezclarse con su vecina al estirar la imagen."""
    tabla = tabla_color_gradiente()
    sin_medir = np.array(config.COLOR_SIN_MEDIR[:3], dtype=np.float32) / 255.0
    n = len(filas)
    if n == 0:
        return np.zeros((lado_textura, lado_textura, 4), dtype=np.float32)

    valores = np.asarray([list(f) for f in filas], dtype=np.float64)
    celdas = np.zeros((n, n, 4), dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        logaritmos = np.log10(np.where(valores > 0.0, valores, 1.0))
    posicion = np.clip((logaritmos - piso) / (techo - piso), 0.0, 1.0)
    indices = (posicion * (len(tabla) - 1)).astype(np.int32)
    celdas[:, :, :3] = tabla[indices]
    celdas[:, :, 3] = 1.0

    # El triángulo de arriba a la derecha, s > t, y los ceros exactos del
    # triángulo medido, que son el olvido total.
    arriba = np.triu(np.ones((n, n), dtype=bool), 1)
    celdas[arriba, :3] = sin_medir
    ceros = (valores <= 0.0) & ~arriba
    celdas[ceros, :3] = np.array(config.COLOR_CERO_EXACTO[:3],
                                 dtype=np.float32) / 255.0

    paso = np.minimum((np.arange(lado_textura) * n) // lado_textura, n - 1)
    return celdas[paso[:, None], paso[None, :]]


def marcas_que_caben(pasos: int, ancho: float, ancho_char: float) -> tuple:
    """Las marcas del eje de los pasos que caben rotuladas en `ancho` píxeles,
    de uno a `pasos` inclusive.

    Elige el paso de la serie 1, 2, 5 por década que deje al menos un carácter
    de hueco entre dos etiquetas seguidas. Hace falta porque el eje de los pasos
    de una matriz vive en un área estrecha: con T=100 en un área de 150 px, las
    marcas cada diez pasos salían pegadas y se leían como un solo número
    —"102030405060708090100"—, que es lo que Miguel vio en pantalla.

    Devuelve siempre al menos la primera y la última, que son las que dicen
    dónde empieza y acaba la secuencia."""
    if pasos < 1:
        raise RuntimeError(f"un eje de pasos necesita al menos uno: {pasos}")
    if pasos == 1:
        return (1,)
    ancho_etiqueta = (len(str(pasos)) + 1) * ancho_char
    cabes = max(2, int(ancho // ancho_etiqueta))
    for potencia in range(0, 6):
        for mantisa in (1, 2, 5):
            paso = mantisa * 10 ** potencia
            if pasos / paso + 1 <= cabes:
                marcas = list(range(paso, pasos + 1, paso))
                if 1 not in marcas:
                    marcas.insert(0, 1)
                if pasos not in marcas and pasos - marcas[-1] >= paso:
                    # El último solo se añade si queda a un paso entero del
                    # anterior; si no, las dos etiquetas se pegarían.
                    marcas.append(pasos)
                return tuple(marcas)
    return (1, pasos)


def marcas_de_anios(fechas, ancho: float, ancho_char: float,
                    pasos_anios) -> tuple:
    """Las marcas del eje de fechas de la vista de la predicción: pares
    (índice del mes en la serie, año rotulado), en los eneros de los años
    múltiplos del paso.

    El paso es el menor de `pasos_anios` que deja al menos dos caracteres de
    hueco entre dos rótulos seguidos, por lo mismo que el eje de los pasos
    (`marcas_que_caben`): con casi cuarenta años en un área estrecha, un rótulo
    por año se pegaba al siguiente. `fechas` son pares (año, mes) seguidos, mes
    a mes, uno por punto de la serie."""
    if not fechas:
        return ()
    por_mes = ancho / len(fechas)
    elegido = pasos_anios[-1]
    for paso in pasos_anios:
        if 12 * paso * por_mes >= 6 * ancho_char:
            elegido = paso
            break
    return tuple((indice, str(anio)) for indice, (anio, mes) in enumerate(fechas)
                 if mes == 1 and anio % elegido == 0)


def eje_de_la_serie(maximo: float, factor: float, divisiones: int) -> tuple:
    """El techo y las marcas del eje vertical de la vista de la predicción, de
    cero a un poco más del máximo de la serie real, en números redondos de
    manchas: `(techo, marcas)`.

    El paso es el menor de la serie 1, 1.5, 2, 2.5, 3 y 5 por potencia de diez que
    reparte el eje en a lo sumo `divisiones` tramos, y el techo es el primer
    múltiplo del paso por encima de `maximo * factor`. El 1.5 está porque sin él,
    con dos tramos, el máximo de la serie de prueba (284.5) subía el techo a 400
    y la curva ocupaba dos tercios del alto; el 3, por lo mismo con un tramo. Redondos porque son número de manchas y un eje
    rotulado "57.3" no ayuda a leer ninguna."""
    if maximo <= 0 or divisiones < 1:
        raise RuntimeError(f"eje_de_la_serie: máximo {maximo}, divisiones "
                           f"{divisiones}")
    alto = maximo * factor
    potencia = 10 ** math.floor(math.log10(alto / divisiones))
    for mantisa in (1, 1.5, 2, 2.5, 3, 5, 10):
        paso = mantisa * potencia
        if alto / paso <= divisiones:
            break
    techo = math.ceil(alto / paso) * paso
    marcas = tuple(paso * i for i in range(int(round(techo / paso)) + 1))
    return techo, marcas


def partir_en_renglones(partes, separador: str, ancho: float,
                        ancho_char: float) -> tuple:
    """Reparte las partes de una línea de texto en renglones que caben en
    `ancho` píxeles, sin partir ninguna por dentro.

    Existe porque el ajuste de línea de Dear PyGui corta por donde le toca el
    píxel y no por donde la línea se puede cortar: en la línea que caracteriza
    la muestra dejaba "LSTM predice 0." en un renglón y "1131" en el siguiente,
    y un número partido en dos se lee como dos números. Aquí los cortes solo
    caen en los separadores, que es donde la línea ya se dividía a la vista.

    Una parte más larga que el ancho se queda sola en su renglón y se sale por
    la derecha: con eso se pierde su final, mientras que partirla daría un
    número falso, que es peor. Con la ventana en su tamaño mínimo no pasa, que
    la parte más larga de la suma —"RNN simple predice 0.1131"— mide la tercera
    parte del panel.

    Las partes llegan ya compuestas y el ancho de un carácter es el de la fuente
    por omisión al tamaño de los rótulos, que es de paso fijo."""
    if ancho_char <= 0:
        raise RuntimeError(
            f"partir_en_renglones necesita un ancho de carácter positivo: "
            f"{ancho_char}")
    caracteres = max(1, int(ancho // ancho_char))
    renglones, actual = [], ""
    for parte in partes:
        if not actual:
            actual = parte
        elif len(actual) + len(separador) + len(parte) <= caracteres:
            actual += separador + parte
        else:
            renglones.append(actual)
            actual = parte
    if actual:
        renglones.append(actual)
    return tuple(renglones)


def texto_para_pantalla(texto: str) -> str:
    """El texto del Quijote listo para la fuente por omisión de Dear PyGui, que
    llega hasta el final del latín-1 y nada más: el salto de línea se escribe ¶
    y la raya, con dos guiones (`config.SUSTITUCIONES_TEXTO`). El salto de línea
    se sustituye además porque partiría el renglón por donde no toca."""
    return "".join(config.SUSTITUCIONES_TEXTO.get(c, c) for c in texto)


def renglones_de_texto(texto: str, caracteres: int) -> tuple:
    """Reparte un texto en renglones de a lo sumo `caracteres`, cortando solo
    entre dos palabras.

    Se hace antes de darle el texto a Dear PyGui porque su ajuste de línea
    corta por donde cae el píxel y parte las palabras. El espacio donde cae el
    corte no se escribe; los demás sí, también uno al principio. Una palabra más larga que el renglón entero sí se
    parte, porque no cabe de ninguna otra manera; con ciento veinte caracteres
    sorteados por una red recién iniciada, que no escribe espacios, pasa."""
    if caracteres < 1:
        raise RuntimeError(f"renglones_de_texto necesita al menos un carácter "
                           f"por renglón: {caracteres}")
    # `abierto` dice si el renglón en curso ya tiene algo, aunque sea una
    # palabra vacía: un texto que empieza con espacio, o dos espacios seguidos,
    # dan palabras vacías, y ese espacio es un carácter del libro que se
    # conserva. Solo se pierde el espacio donde cae el corte.
    renglones, actual, abierto = [], "", False
    for palabra in texto.split(" "):
        candidato = actual + " " + palabra if abierto else palabra
        if len(candidato) <= caracteres:
            actual, abierto = candidato, True
            continue
        if abierto:
            renglones.append(actual)
        while len(palabra) > caracteres:
            renglones.append(palabra[:caracteres])
            palabra = palabra[caracteres:]
        actual, abierto = palabra, True
    if actual:
        renglones.append(actual)
    return tuple(renglones)


def tabla_color_divergente(n: int = 256):
    """La tabla de color de un valor con signo: azul para los negativos, blanco
    para el cero y rojo para los positivos.

    Es la que usa la vista del estado, donde el signo importa: una unidad que
    sostiene un valor negativo guarda tanto como una que sostiene uno positivo,
    y una rampa de claridad creciente las pintaría como si una fuera más
    intensa. Con el blanco en el cero, lo que se ve es la magnitud a los dos
    lados."""
    return _interpolar_paleta(config.PALETA_DIVERGENTE, n)


def mapa_valores_a_rgba(filas, minimo: float, maximo: float, ancho: int,
                        alto: int, divergente: bool = False):
    """Convierte un mapa de valores —el estado o una compuerta, con una fila por
    paso y una columna por unidad— en los píxeles de su textura, transpuesto
    para que en pantalla la unidad vaya en vertical y el paso en horizontal.

    Se transpone aquí y no al calcularlo porque los dos mapas que llegan vienen
    con la forma natural del recorrido, un paso por fila, y los tres mapas del
    panel comparten el eje de los pasos en horizontal: así una columna es un
    paso en la matriz de memoria, en el estado y en las compuertas, y el alumno
    compara mirando.

    `divergente` elige la paleta: la de signo para el estado y la de claridad
    creciente para una compuerta, cuyos valores van de cero a uno y no tienen
    signo. Lo que cae fuera del rango se dibuja con el color del extremo.

    Los datos se reparten por toda la textura repitiendo cada valor en el bloque
    que le toca, como en los otros mapas, para que cada celda salga nítida."""
    tabla = tabla_color_divergente() if divergente else tabla_color_gradiente()
    if not filas or not filas[0]:
        return np.zeros((alto, ancho, 4), dtype=np.float32)
    valores = np.asarray([list(f) for f in filas], dtype=np.float64).T
    unidades, pasos = valores.shape
    if maximo <= minimo:
        maximo = minimo + 1.0
    posicion = np.clip((valores - minimo) / (maximo - minimo), 0.0, 1.0)
    indices = (posicion * (len(tabla) - 1)).astype(np.int32)

    celdas = np.zeros((unidades, pasos, 4), dtype=np.float32)
    celdas[:, :, :3] = tabla[indices]
    celdas[:, :, 3] = 1.0
    columnas = np.minimum((np.arange(ancho) * pasos) // ancho, pasos - 1)
    renglones = np.minimum((np.arange(alto) * unidades) // alto, unidades - 1)
    return celdas[renglones[:, None], columnas[None, :]]


def area_de_vista(ancho: int, alto: int, abajo: int = 0) -> AreaGrafica:
    """El área de una vista que dibuja una sola cosa: la matriz de memoria de la
    red seleccionada, o su estado.

    Ocupa todo lo que hay, a lo ancho y a lo alto, y eso es lo que alinea su eje
    de los pasos con el de los mapas: empieza y acaba en la misma x porque usa
    los mismos márgenes del panel (spec §8.3). Antes la matriz pedía ser vez y
    media más ancha que alta y se centraba en el panel (D61); con la alineación,
    el ancho lo fija el panel y el alto es lo que queda, así que la proporción
    deja de poder elegirse: con T=200 y la ventana en su tamaño mínimo la matriz
    sale cuatro veces más ancha que alta.

    `abajo` es el alto que se reserva además debajo del área, el de la fila de
    los paréntesis de la muestra cuando se dibuja (D173): lo pierde la vista.

    Lanza RuntimeError si no cabe, como la geometría de los mapas: un área de
    alto cero o negativo no da ningún error al dibujar."""
    lado_x = ancho - config.MARGEN_IZQ_PANEL1 - config.MARGEN_DER_PANEL1
    lado_y = alto - config.MARGEN_SUP_VISTAS - config.MARGEN_INF_VISTAS - abajo
    if lado_x <= 0 or lado_y <= 0:
        raise RuntimeError(
            f"la vista no cabe en una lista de {ancho}×{alto} px: quedaría de "
            f"{lado_x}×{lado_y} px")
    return AreaGrafica(config.MARGEN_IZQ_PANEL1, config.MARGEN_SUP_VISTAS,
                       config.MARGEN_IZQ_PANEL1 + lado_x,
                       config.MARGEN_SUP_VISTAS + lado_y)


def cabe_fila_de_simbolos(ancho_area: float, pasos: int,
                          ancho_char: float) -> bool:
    """¿Se dibuja la fila de los paréntesis de la muestra debajo de una vista?
    Solo si la columna de cada paso mide al menos un carácter de la fuente
    (D173): con columnas más estrechas los símbolos se encimarían y una fila de
    paréntesis encimados no se puede leer ni contar."""
    if pasos < 1:
        return False
    return ancho_area / pasos >= ancho_char


def dos_areas_apiladas(ancho: int, alto: int, abajo: int = 0) -> tuple:
    """Las dos áreas de la vista de las compuertas: las dos que la celda de la
    red seleccionada tiene, una encima de la otra y del mismo tamaño.

    Apiladas y no lado a lado, que es como estaban. Lado a lado cada una se
    quedaba con media anchura y su eje de los pasos no coincidía con el de los
    mapas, que es la alineación por la que existe esta disposición (spec §8.3);
    apiladas, las dos ocupan el ancho entero y una columna es el mismo paso en
    los mapas, en la señal de error y en las dos compuertas. Es la misma razón
    por la que los mapas van uno encima de otro (D39).

    En el hueco entre las dos va el nombre de la de abajo, igual que entre dos
    mapas. `abajo` es el alto de más que se reserva debajo de la de abajo, como
    en `area_de_vista`. Lanza RuntimeError si no caben."""
    lado_x = ancho - config.MARGEN_IZQ_PANEL1 - config.MARGEN_DER_PANEL1
    disponible_alto = (alto - config.MARGEN_SUP_VISTAS
                       - config.MARGEN_INF_VISTAS
                       - config.SEPARACION_COMPUERTAS - abajo)
    lado_y = disponible_alto // 2
    if lado_x <= 0 or lado_y <= 0:
        raise RuntimeError(
            f"las dos compuertas no caben en una lista de {ancho}×{alto} px: "
            f"quedarían de {lado_x}×{lado_y} px")
    x0 = config.MARGEN_IZQ_PANEL1
    y0 = config.MARGEN_SUP_VISTAS
    segunda_y0 = y0 + lado_y + config.SEPARACION_COMPUERTAS
    return (AreaGrafica(x0, y0, x0 + lado_x, y0 + lado_y),
            AreaGrafica(x0, segunda_y0, x0 + lado_x, segunda_y0 + lado_y))


# ── El plano de los eigenvalores ─────────────────────────────────────────────
#
# El plano es cuadrado y su escala es fija: el círculo unitario mide lo mismo en
# los dos planos y no cambia durante la corrida, así que una nube que se abre al
# entrenar se ve abrirse en lugar de quedarse quieta mientras el eje se estira.
# Lo que se sale del área se marca en el borde y no desaparece, como la pérdida
# que se sale por arriba en el panel de curvas (D37).


def dos_planos_lado_a_lado(ancho: int, alto: int) -> tuple:
    """Los dos planos complejos de la vista del espectro, lado a lado y
    cuadrados, con la columna de las cifras reservada a su derecha.

    Cuadrados porque los dos ejes son las dos partes del mismo número complejo:
    con un área más ancha que alta el círculo unitario saldría elipse y la
    distancia al círculo sería una cosa distinta en cada dirección.

    El lado es el mayor que cabe a lo ancho y a lo alto, y los dos planos miden
    lo mismo, así que un eigenvalor de la izquierda y uno de la derecha se
    comparan sin corregir nada.

    Las cifras van en una columna a la derecha y no en filas debajo, y eso es lo
    que permite que el plano sea grande: en esta vista lo escaso es el alto —el
    que le toca de su mitad del panel 1— y lo que sobra es el ancho. Con cuatro
    filas de texto debajo, el círculo unitario se quedaba en 24 píxeles de radio
    y la nube de eigenvalores de la RNN por defecto, que llega a 0.587, ocupaba
    14.

    Lanza RuntimeError si el lado que queda no llega al mínimo, o si la columna
    de las cifras no cabe a lo alto: un plano de veinte píxeles no es un dibujo
    pequeño, es un dibujo que no se puede leer, y quien llama dibuja entonces
    solo las cifras."""
    disponible_ancho = (ancho - config.MARGEN_IZQ_ESPECTRO
                        - config.MARGEN_DER_ESPECTRO
                        - config.SEPARACION_PLANOS
                        - config.SEPARACION_CIFRAS
                        - config.ANCHO_CIFRAS_ESPECTRO)
    # El renglón del título va encima de los dos planos (D174), y su alto lo
    # pierden ellos.
    disponible_alto = (alto - config.MARGEN_SUP_ESPECTRO
                       - config.ALTO_TITULO_ESPECTRO
                       - config.MARGEN_INF_ESPECTRO)
    alto_cifras = config.FILAS_CIFRAS_ESPECTRO * config.ALTO_LINEA_ROTULO
    lado = min(disponible_ancho // 2, disponible_alto)
    if lado < config.LADO_MINIMO_PLANO or alto_cifras > disponible_alto:
        raise RuntimeError(
            f"los dos planos no caben en una lista de {ancho}×{alto} px: "
            f"quedarían de {lado} px de lado, el mínimo legible es "
            f"{config.LADO_MINIMO_PLANO}, y las cifras piden {alto_cifras} px "
            f"de alto de los {disponible_alto} que hay")
    x0 = config.MARGEN_IZQ_ESPECTRO
    y0 = config.MARGEN_SUP_ESPECTRO + config.ALTO_TITULO_ESPECTRO
    return (AreaGrafica(x0, y0, x0 + lado, y0 + lado),
            AreaGrafica(x0 + lado + config.SEPARACION_PLANOS, y0,
                        x0 + 2 * lado + config.SEPARACION_PLANOS, y0 + lado))


def centro_y_escala(area: AreaGrafica, radio: float) -> tuple:
    """El centro del plano en píxeles y cuántos píxeles mide una unidad.

    El cero va en el centro del área y `radio` unidades llegan justo al borde,
    así que el círculo unitario ocupa la fracción 1/radio del semilado. Lo
    devuelve una sola función porque lo necesitan todos los que dibujan en el
    plano y dos cuentas iguales en dos sitios se separan en cuanto una se
    toca."""
    if radio <= 0:
        raise RuntimeError(f"el radio del plano tiene que ser positivo: "
                           f"{radio}")
    semilado = (area.x1 - area.x0) / 2.0
    return (area.x0 + semilado, area.y0 + (area.y1 - area.y0) / 2.0,
            semilado / radio)


def pixel_del_plano(real: float, imaginario: float, area: AreaGrafica,
                    radio: float) -> tuple:
    """De un número complejo a píxeles dentro del área, como (x, y, dentro).

    La parte imaginaria crece hacia arriba, que es como se dibuja el plano
    complejo, y en píxeles la y crece hacia abajo: de ahí el signo.

    Un punto que cae fuera del área se devuelve pegado al borde, en la dirección
    en que se fue, y con `dentro` en falso para que quien dibuja lo marque de
    otra manera. No desaparece: un eigenvalor que se sale es exactamente lo que
    hay que ver, porque es la matriz que amplifica."""
    cx, cy, escala = centro_y_escala(area, radio)
    dx, dy = real * escala, -imaginario * escala
    semilado = (area.x1 - area.x0) / 2.0
    fuera = max(abs(dx), abs(dy))
    if fuera > semilado and fuera > 0:
        factor = semilado / fuera
        return cx + dx * factor, cy + dy * factor, False
    return cx + dx, cy + dy, True


def cumulos_del_plano(eigenvalores, area: AreaGrafica, radio: float,
                      paso: float = 1.0) -> tuple:
    """Los eigenvalores agrupados por dónde caen en pantalla: una tupla de
    (x, y, cuenta, dentro), con x e y en el centro de cada grupo.

    Hace falta porque un punto no dice cuántos eigenvalores hay debajo. La IRNN
    empieza con sus 64 en el uno, todos en el mismo sitio, y sin la cuenta el
    plano se leería como si tuviera un solo eigenvalor —justo lo contrario de lo
    que su inicialización hace, que es poner la identidad.

    `paso` es a qué distancia en píxeles dos eigenvalores cuentan como el mismo
    punto, y quien dibuja le pasa el diámetro del punto: dos marcas más cerca
    que eso se solapan en pantalla y se ven como una, así que son una. Agrupar
    por píxel exacto no basta: la IRNN entrenada da dos grupos a tres píxeles
    uno de otro, y sus dos cuentas se escriben una encima de la otra.

    El agrupamiento es por cercanía al PRIMER punto de cada grupo y en el orden
    en que llegan los eigenvalores, que vienen ordenados por módulo. Al primero
    y no al centro del grupo: comparando contra el centro, el grupo se arrastra
    tras cada punto nuevo y una nube suelta acaba encadenada en un grupo grande
    que no está en ningún sitio. Así cada grupo cabe en un círculo de radio
    `paso`, que es lo que se ve como un punto."""
    grupos = []        # cada uno: [x del primero, y del primero, cuenta, dentro]
    for real, imaginario in eigenvalores:
        x, y, dentro = pixel_del_plano(real, imaginario, area, radio)
        for grupo in grupos:
            if math.hypot(x - grupo[0], y - grupo[1]) <= paso:
                grupo[2] += 1
                grupo[3] = grupo[3] and dentro
                break
        else:
            grupos.append([x, y, 1, dentro])
    return tuple((g[0], g[1], g[2], g[3]) for g in grupos)


def circulo_en_guiones(cx: float, cy: float, radio_px: float, largo: float,
                       hueco: float, lados: int = 96) -> list:
    """Los segmentos de un círculo punteado, como pares (inicio, fin).

    Se arma como una polilínea cerrada de `lados` lados y se trocea con la misma
    función que las rectas de referencia del panel de curvas, así que los
    guiones del círculo miden lo mismo que los de una recta y los dos se leen
    como la misma clase de línea. Punteado para que no se confunda con el
    círculo unitario, que va continuo."""
    if radio_px <= 0:
        return []
    puntos = [(cx + radio_px * math.cos(2 * math.pi * k / lados),
               cy + radio_px * math.sin(2 * math.pi * k / lados))
              for k in range(lados + 1)]
    return trocear_en_guiones(puntos, largo, hueco)


def radio_del_punto(area: AreaGrafica) -> float:
    """El radio con que se dibuja un eigenvalor, que crece con el plano hasta
    un tope.

    Con un radio fijo el dibujo falla por los dos lados: en el plano pequeño de
    la ventana en su tamaño mínimo, la nube de 64 eigenvalores de la RNN por
    defecto sale como una mancha uniforme, y en el plano grande de una ventana
    maximizada los puntos se pierden. Es también la distancia a la que dos
    eigenvalores cuentan como el mismo punto."""
    lado = area.x1 - area.x0
    return max(config.RADIO_MINIMO_EIGENVALOR,
               min(config.RADIO_EIGENVALOR,
                   lado / config.DIVISOR_RADIO_EIGENVALOR))


def rotulos_de_las_cuentas(area: AreaGrafica, cumulos_cero, cumulos_actual,
                           radio: float) -> tuple:
    """Qué cúmulos llevan escrito cuántos eigenvalores tienen, y dónde va cada
    número: una tupla de (x, y, cuenta).

    Vive aquí y no en el dibujo porque es geometría y porque así se puede medir
    sin abrir ventana: que la nube de la RNN por defecto no lleve ninguna
    cuenta y que la IRNN lleve la suya es una condición sobre las corridas, no
    sobre el color de los píxeles.

    Tres reglas, y cada una está porque su caso se vio en pantalla:

    - solo los cúmulos de `config.MINIMO_CUMULO_ROTULADO` o más. En la nube de
      la RNN por defecto hay siempre pares y tríos que se tocan, y rotularlos
      llena el plano de números que no dicen nada;
    - la cuenta de la época cero no se escribe si la de la época actual dice lo
      mismo en el mismo sitio. Antes de entrenar las dos épocas son la misma, y
      los 64 de la IRNN llevaban dos "×64" pegados, uno a cada lado del punto;
    - ninguna cuenta se escribe encima de otra. Juntas se leen como un número
      que no existe: "×9" y "×8" se leían "×98"."""
    puntos = [(x, y) for grupos in (cumulos_cero, cumulos_actual)
              for x, y, _, _ in grupos]
    salida, ocupado = [], []
    for grupos, es_actual in ((cumulos_actual, True), (cumulos_cero, False)):
        for x, y, cuenta, dentro in grupos:
            if cuenta < config.MINIMO_CUMULO_ROTULADO or not dentro:
                continue
            if not es_actual and any(
                    otra == cuenta and math.hypot(x - ox, y - oy) <= radio
                    for ox, oy, otra, _ in cumulos_actual):
                continue
            ancho = len(config.TEXTO_CUMULO.format(cuenta=cuenta)) \
                * config.ANCHO_CHAR_ROTULO
            caja = _sitio_de_la_cuenta(area, x, y, radio, ancho, puntos,
                                        ocupado)
            if caja is None:
                continue
            ocupado.append(caja)
            salida.append((caja[0], caja[1], cuenta))
    return tuple(salida)


def _sitio_de_la_cuenta(area: AreaGrafica, x: float, y: float, radio: float,
                        ancho: float, puntos, ocupado):
    """Dónde cabe la cuenta de un cúmulo: la caja (x0, y0, x1, y1) del sitio
    que menos tape, o None si no hay ninguno libre.

    Se prueban ocho direcciones a dos distancias y se toma la primera que no
    tape nada; si todas tapan algún punto, la que tape menos. Tapar un punto se
    admite cuando no queda sitio, porque callar cuántos eigenvalores hay debajo
    es peor: en la IRNN entrenada son más de cincuenta en el mismo punto,
    rodeados de los demás. Pisar otra cuenta no se admite nunca."""
    altura = config.ALTO_LINEA_ROTULO
    mejor, mejor_tapados = None, None
    for lejos in (0.0, config.SALTO_CUENTA_LEJOS):
        hueco = radio + 3 + lejos
        for dx, dy in ((1, 0), (-1, 0), (0, -1), (0, 1),
                       (0.7, -0.7), (-0.7, -0.7), (0.7, 0.7), (-0.7, 0.7)):
            cx0 = x + dx * hueco - (ancho if dx < 0 else 0) \
                - (ancho / 2 if dx == 0 else 0)
            cy0 = y + dy * hueco - (altura if dy < 0 else 0) \
                - (altura / 2 if dy == 0 else 0)
            caja = (cx0, cy0, cx0 + ancho, cy0 + altura)
            if caja[0] < area.x0 or caja[2] > area.x1:
                continue
            if caja[1] < area.y0 or caja[3] > area.y1:
                continue
            if any(not (caja[2] < otra[0] or caja[0] > otra[2]
                        or caja[3] < otra[1] or caja[1] > otra[3])
                   for otra in ocupado):
                continue
            tapados = sum(
                1 for px, py in puntos
                if caja[0] - radio <= px <= caja[2] + radio
                and caja[1] - radio <= py <= caja[3] + radio
                and not (abs(px - x) < 0.5 and abs(py - y) < 0.5))
            if tapados == 0:
                return caja
            if mejor_tapados is None or tapados < mejor_tapados:
                mejor, mejor_tapados = caja, tapados
    return mejor
