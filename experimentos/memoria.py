"""
experimentos/memoria.py — TalleRNN
Arnés de medición de la subtarea §2.6: la matriz de memoria.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/memoria.py

Qué es la matriz de memoria. Para una muestra, es una tabla M de T por T donde
M[t, s] mide cuánto depende el estado del paso t de lo que entró en el paso s:

    M[t, s] = || d estado_t / d entrada_s ||_F ,   s <= t

La derivada de un estado (un vector de tantas componentes como unidades) respecto
a la entrada de un paso (un vector de tantas componentes como canales) es una
matriz jacobiana, y la norma que se toma es la de Frobenius, es decir la raíz de
la suma de los cuadrados de todas sus entradas. Para s > t la entrada todavía no
había ocurrido y la derivada es cero por construcción, no por medición; la imagen
lo pinta de gris.

Qué la distingue de la sonda. La sonda (`sonda.py`) mide el gradiente de la
pérdida respecto al estado de cada paso: una fila de T valores que dice hasta
dónde llega la señal de error hacia atrás. La matriz de memoria no usa la pérdida
ni el objetivo: mide cuánta información de cada entrada sigue presente en cada
estado, hacia adelante. Tiene la forma de una matriz de atención, y es el puente
hacia esa parte del taller.

Cómo se calcula, y por qué así. Hacen falta las T columnas de la jacobiana de
cada estado, y para eso se usa la autodiferenciación hacia atrás una vez por
paso t, no una vez por componente: la muestra se repite en el lote tantas veces
como unidades tiene el estado, al elemento k del lote se le pide el gradiente de
la componente k del estado y, como el gradiente se pide respecto a la secuencia
entera, una sola llamada devuelve las T columnas. Son T llamadas por matriz en
lugar de T por el número de unidades. Las muestras de un lote no interactúan, así
que las copias no se estorban.

Por qué la función que calcula la matriz no recibe una red. Recibe una función
que convierte la secuencia en la lista de estados por paso, así que sirve para la
RNN simple, para los dos estados de la LSTM y, más adelante, para una red con
atención, que no tiene un estado oculto de la misma clase. La entrada que recibe
es la que ve la capa recurrente: en el texto eso es la incrustación, y la matriz
mide la dependencia respecto a ella.

Qué comprueba y qué solo mide. La comprobación contra diferencias finitas, con su
control negativo, es una verificación con criterio fijado antes de correrla. Lo
demás —las imágenes, los cocientes y los tiempos— son mediciones para decidir un
diseño: no aprueban nada.
"""

import math
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import datos
import entrenamiento as ent
import modelos
import sonda

# ── La corrida que se mide ───────────────────────────────────────────────────

SEMILLA = 0
PASOS = 100                 # la perilla de la corrida de las imágenes
EPOCAS = 40
MUESTRAS = 3                # las tres primeras del conjunto de prueba
PASOS_DE_TIEMPO = (100, 200)
# Las dos preguntas que se le hacen a la red en la suma, y el canal de entrada
# con que se hace cada una: el canal 0 lleva el número y el 1 la marca
# (`datos.DatosSuma`). "completo" es la matriz de la corrida anterior.
VARIANTES = (("completo", None), ("numero", (0,)))
CANAL_NUMERO = 0
REPETICIONES_TIEMPO = 2
DIRECTORIO = Path(__file__).resolve().parent / "imagenes_memoria"

# ── La comprobación contra diferencias finitas ───────────────────────────────
# Criterio fijado antes de correrla: el error relativo máximo entre las dos
# rutas, sobre las entradas con s <= t y valor por encima de PISO_COMPARACION,
# queda por debajo de TOLERANCIA; y el control negativo —la misma matriz con las
# columnas corridas un paso, que es la hipótesis de que la dependencia está
# desplazada— la supera por más de cien veces. En doble precisión y con
# diferencias centradas, el error de truncamiento de la referencia es del orden
# de 1e-12, así que la tolerancia no es ajustada a lo que salió.

UNIDADES_PRUEBA = 4
PASOS_PRUEBA = 6
CANALES_PRUEBA = 2
EPSILON = 1e-6
TOLERANCIA = 1e-6
PISO_COMPARACION = 1e-8
FACTOR_CONTROL = 100.0

# ── La imagen ────────────────────────────────────────────────────────────────

LADO_CELDA = 5              # píxeles por entrada de la matriz
MARGEN_IZQUIERDO = 62
MARGEN_SUPERIOR = 46
MARGEN_INFERIOR = 78
MARGEN_DERECHO = 104
DECADAS_MAX = 20            # tope del rango de la escala, en décadas
# La escala de color es fija y es la que salió de la corrida del commit 3ae47d3,
# redondeada a dos decimales: así las imágenes de las dos corridas se comparan
# una contra otra y no cada una contra sí misma. Lo que caiga por debajo del
# piso se pinta del color del piso, y el arnés cuenta cuántas entradas son.
ESCALA_LOG10 = (-19.38, 0.62)
GRIS_SIN_DATO = (82, 82, 86)
FONDO = (250, 250, 250)
TINTA = (24, 24, 28)
TINTA_MARCA = (176, 32, 32)
RUTAS_FUENTE = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
# Nueve anclas de la paleta viridis, interpoladas linealmente. Es una paleta de
# luminosidad creciente: el orden de los colores se sigue viendo en una copia en
# gris y no depende de distinguir rojo de verde.
PALETA = ((68, 1, 84), (72, 40, 120), (62, 74, 137), (49, 104, 142),
          (38, 130, 142), (31, 158, 137), (53, 183, 121), (109, 205, 89),
          (253, 231, 37))

# ── Los cocientes de la consola ──────────────────────────────────────────────
# El cociente de una marca en el renglón t es M[t, s_marca] dividido entre la
# mediana de M[t, s] sobre las columnas no marcadas con s <= t. Un renglón con
# menos de MIN_COLUMNAS columnas no marcadas no da mediana que signifique algo y
# se salta.
#
# Junto a ese cociente se imprime uno local, que compara la marca solo con las
# columnas no marcadas a VENTANA_LOCAL pasos o menos de ella. Hace falta porque
# el cociente de arriba no separa dos cosas: que la columna sea de una marca y
# que sea reciente. En una red sin entrenar, donde no hay ninguna columna, el
# cociente de una marca en la segunda mitad llega a 1e7 solo porque la mediana
# incluye columnas antiguas, ya desvanecidas; el local se queda en 1.5.

MIN_COLUMNAS = 3
VENTANA_LOCAL = 10


# ── La matriz ────────────────────────────────────────────────────────────────

def matriz_de_memoria(estados_de_la_secuencia, entrada: torch.Tensor,
                      componentes: int, canales=None) -> torch.Tensor:
    """La matriz de memoria de una muestra, de la forma (T, T) y en la CPU.

    `estados_de_la_secuencia` recibe un lote de secuencias ya en el espacio que
    ve la capa recurrente, de la forma (muestras, T, dimensión), y devuelve la
    lista de los T estados, cada uno (muestras, componentes). `entrada` es la
    secuencia de una sola muestra, (T, dimensión). `componentes` es el número de
    componentes del estado, y es lo único que esta función necesita saber de la
    red.

    `canales` dice qué componentes de la entrada entran en la norma, y por
    omisión son todas: la matriz del vector completo. Restringirlas cambia la
    pregunta que se le hace a la red. En la suma, con el vector completo la
    pregunta es cuánto depende el estado de todo lo que pasó en el paso s, y ahí
    entra la marca: el estado es sensible a ella en cualquier paso, porque una
    marca en un paso no marcado sumaría su número. Con el canal del número solo,
    la pregunta es cuánto depende el estado del número que hubo en s, que es lo
    que la red tiene que recordar de los pasos marcados y olvidar de los demás.

    La muestra se repite `componentes` veces en el lote y al elemento k se le
    pide el gradiente de la componente k del estado: por eso basta una llamada a
    `autograd.grad` por paso t para tener la jacobiana completa de ese paso. El
    gradiente se pide respecto a la secuencia entera, así que en una llamada
    vienen las T columnas; las de s > t salen cero, que es lo que valen."""
    if entrada.dim() != 2:
        raise ValueError(f"la entrada es la de una muestra, (T, dimensión); "
                         f"llegó {tuple(entrada.shape)}")
    if componentes < 1:
        raise ValueError(f"el estado necesita al menos una componente; se pidió "
                         f"{componentes}")

    pasos, dimension = entrada.shape
    elegidos = (list(range(dimension)) if canales is None
                else sorted({int(c) for c in canales}))
    if not elegidos or elegidos[0] < 0 or elegidos[-1] >= dimension:
        raise ValueError(f"los canales {canales} no caben en una entrada de "
                         f"dimensión {dimension}")

    x = entrada.unsqueeze(0).repeat(componentes, 1, 1).requires_grad_(True)
    estados = estados_de_la_secuencia(x)
    if len(estados) != pasos:
        raise ValueError(f"la función devolvió {len(estados)} estados para una "
                         f"secuencia de {pasos} pasos")

    # El elemento k del lote lleva el cotangente e_k, así que su gradiente es el
    # renglón k de la jacobiana.
    cotangente = torch.eye(componentes, dtype=x.dtype, device=x.device)
    matriz = torch.zeros(pasos, pasos, dtype=torch.float64)
    for t, estado in enumerate(estados):
        gradiente, = torch.autograd.grad(estado, x, grad_outputs=cotangente,
                                         retain_graph=True)
        # gradiente es (componentes, T, dimensión): la norma de Frobenius de la
        # jacobiana del paso t respecto al paso s suma sobre las componentes del
        # estado y sobre los canales elegidos de la entrada.
        matriz[t] = (gradiente[:, :, elegidos].double()
                     .pow(2).sum(dim=(0, 2)).sqrt().cpu())
    return matriz


def estados_de(red: modelos.RedRecurrente, cual: str):
    """Arma la función que `matriz_de_memoria` necesita: de la secuencia ya
    incrustada a la lista de estados por paso.

    `cual` es "h" para el estado oculto y "c" para la celda de la LSTM. La RNN
    simple y la IRNN van por la capa de PyTorch llamada con secuencias de
    longitud uno, y la LSTM por `sonda.paso_lstm`, que escribe el paso con las
    cuatro compuertas a la vista y entrega los dos estados del mismo recorrido
    (D16). Aquí la derivada es respecto a la entrada y no respecto a un estado
    intermedio, así que no hay la ambigüedad que obligó a escribir ese paso;
    se reutiliza porque ya está verificado contra la capa."""
    if cual not in ("h", "c"):
        raise ValueError(f"estado desconocido: {cual!r}; son 'h' o 'c'")
    if cual == "c" and red.tipo != modelos.TIPO_LSTM:
        raise ValueError(f"solo la LSTM tiene celda; esta red es {red.tipo!r}")

    def recorrido(x: torch.Tensor) -> list:
        pasos = x.shape[1]
        if red.tipo == modelos.TIPO_LSTM:
            forma = (x.shape[0], red.unidades)
            h = torch.zeros(forma, dtype=x.dtype, device=x.device)
            c = torch.zeros(forma, dtype=x.dtype, device=x.device)
            ocultos, celdas = [], []
            for t in range(pasos):
                h, c, _ = sonda.paso_lstm(red.recurrente, x[:, t, :], h, c)
                ocultos.append(h)
                celdas.append(c)
            return celdas if cual == "c" else ocultos
        h = None
        ocultos = []
        for t in range(pasos):
            previo = None if h is None else h.unsqueeze(0)
            _, estado = red.paso(x[:, t:t + 1, :], previo)
            h = estado[0]
            ocultos.append(h)
        return ocultos

    return recorrido


def estados_de_una_red(red: modelos.RedRecurrente) -> tuple:
    """Los estados que una red ofrece: ("h",) o ("h", "c") en la LSTM."""
    return ("h", "c") if red.tipo == modelos.TIPO_LSTM else ("h",)


# ── Verificación contra diferencias finitas ──────────────────────────────────

def _estados_por_la_capa_completa(red: modelos.RedRecurrente,
                                 x: torch.Tensor) -> torch.Tensor:
    """Los estados de todos los pasos pidiéndole la secuencia entera a la capa,
    de una sola llamada y sin derivar nada.

    Es la ruta de la referencia, y es independiente de la que construye la
    matriz: aquella llama la capa paso a paso y deriva con autodiferenciación;
    ésta llama la capa una vez y deriva con diferencias finitas. En la RNN
    simple la salida de la capa en cada paso es el estado oculto de ese paso."""
    with torch.no_grad():
        salida, _ = red.recurrente(x)
    return salida[0]


def _matriz_por_diferencias_finitas(red: modelos.RedRecurrente,
                                    entrada: torch.Tensor,
                                    canales=None) -> torch.Tensor:
    """La referencia: la misma matriz con diferencias centradas, perturbando una
    componente de una entrada a la vez. `canales` es el mismo subconjunto que
    recibe `matriz_de_memoria`, y por omisión son todas."""
    pasos, dimension = entrada.shape
    elegidos = (range(dimension) if canales is None
                else sorted({int(c) for c in canales}))
    base = entrada.unsqueeze(0)
    matriz = torch.zeros(pasos, pasos, dtype=torch.float64)
    for s in range(pasos):
        for j in elegidos:
            mas, menos = base.clone(), base.clone()
            mas[0, s, j] += EPSILON
            menos[0, s, j] -= EPSILON
            derivada = (_estados_por_la_capa_completa(red, mas)
                        - _estados_por_la_capa_completa(red, menos)) / (2 * EPSILON)
            # derivada es (T, unidades): la columna j de la jacobiana de cada t.
            matriz[:, s] += derivada.double().pow(2).sum(dim=1)
    return matriz.sqrt()


def _error_relativo(medida: torch.Tensor, referencia: torch.Tensor) -> float:
    """El peor error relativo sobre el triángulo que la matriz sí mide y por
    encima del piso. Las entradas diminutas quedan fuera porque ahí la
    diferencia finita es casi todo redondeo."""
    pasos = referencia.shape[0]
    indices = torch.tril(torch.ones(pasos, pasos, dtype=torch.bool))
    cuenta = indices & (referencia > PISO_COMPARACION)
    if not bool(cuenta.any()):
        raise ValueError("la referencia no tiene ninguna entrada por encima del "
                         "piso; la comparación no distinguiría nada")
    return float(((medida[cuenta] - referencia[cuenta]).abs()
                  / referencia[cuenta]).max())


def _comprobar(red: modelos.RedRecurrente, entrada: torch.Tensor, canales,
               nombre: str) -> tuple:
    """Una comparación contra diferencias finitas: devuelve (error relativo,
    control negativo) y lo imprime."""
    medida = matriz_de_memoria(estados_de(red, "h"), entrada, UNIDADES_PRUEBA,
                               canales)
    referencia = _matriz_por_diferencias_finitas(red, entrada, canales)
    error = _error_relativo(medida, referencia)
    # Control negativo: la misma matriz con las columnas corridas un paso. Si la
    # comparación no la rechaza, no distingue una matriz correcta de una
    # desplazada y no prueba nada.
    control = _error_relativo(torch.roll(medida, shifts=1, dims=1), referencia)
    vacio = float(medida.triu(diagonal=1).abs().max())
    print(f"   {nombre:<22} error {error:9.3e}   control (columnas corridas) "
          f"{control:9.3e}   mayor valor con s > t {vacio:.1e}")
    return error, control, vacio


def verificar() -> bool:
    """Compara la matriz contra diferencias finitas en una RNN simple con tanh
    de 4 unidades y 6 pasos, en doble precisión, con sus controles negativos.

    Se comprueban las dos preguntas: la del vector de entrada completo y la de
    un subconjunto de sus componentes. El subconjunto lleva un control negativo
    más: su matriz comparada contra la referencia del vector completo, que la
    comprobación tiene que rechazar. Sin él, una función que ignorara el
    argumento `canales` y midiera siempre el vector completo pasaría.

    El tamaño es pequeño a propósito: la referencia cuesta dos pasadas por cada
    componente de cada entrada. No se usa ReLU porque con el codo en cero las
    diferencias centradas promedian dos derivadas distintas en las unidades cuyo
    estado es del orden de la perturbación."""
    print("\n0. La matriz contra diferencias finitas (RNN simple con tanh, "
          f"{UNIDADES_PRUEBA} unidades, T={PASOS_PRUEBA}, doble precisión)")
    print(f"   criterio fijado antes: error relativo < {TOLERANCIA:g}, y cada "
          f"control negativo lo supera por más de {FACTOR_CONTROL:g} veces")

    torch.manual_seed(SEMILLA)
    red = modelos.RedRecurrente(modelos.TIPO_RNN, CANALES_PRUEBA,
                                UNIDADES_PRUEBA, 1).double()
    red.train()
    entrada = torch.randn(PASOS_PRUEBA, CANALES_PRUEBA, dtype=torch.float64)

    error_completo, control_completo, vacio_completo = _comprobar(
        red, entrada, None, "vector completo")
    error_canal, control_canal, vacio_canal = _comprobar(
        red, entrada, (CANAL_NUMERO,), f"canal {CANAL_NUMERO} solo")

    # El control negativo propio del subconjunto: la matriz del canal solo
    # contra la referencia del vector completo.
    cruzado = _error_relativo(
        matriz_de_memoria(estados_de(red, "h"), entrada, UNIDADES_PRUEBA,
                          (CANAL_NUMERO,)),
        _matriz_por_diferencias_finitas(red, entrada, None))
    print(f"   {'control cruzado':<22} el canal solo contra la referencia del "
          f"vector completo: {cruzado:.3e}")

    piso = FACTOR_CONTROL * TOLERANCIA
    pasa = (error_completo < TOLERANCIA and error_canal < TOLERANCIA
            and control_completo > piso and control_canal > piso
            and cruzado > piso
            and vacio_completo == 0.0 and vacio_canal == 0.0)
    print(f"   {'PASA' if pasa else 'NO PASA'}")
    return pasa


# ── Los cocientes ────────────────────────────────────────────────────────────

def marcas_de(entrada: torch.Tensor) -> list:
    """Las posiciones marcadas de una muestra de la suma: los pasos donde el
    canal de la marca vale uno (spec §4.1)."""
    return [int(i) for i in torch.nonzero(entrada[:, 1] > 0.5).flatten()]


def cocientes(matriz: torch.Tensor, marcas: list, marca: int) -> tuple:
    """Para una marca: su cociente en el último renglón y el mínimo de ese mismo
    cociente desde el renglón de la marca hasta el último.

    El cociente compara la columna de la marca contra la mediana de las columnas
    no marcadas del mismo renglón: dice cuántas veces más depende el estado de lo
    que entró en la marca que de una entrada cualquiera que no importa. El mínimo
    sobre los renglones dice si la dependencia se sostiene en todo el trayecto o
    se desvanece y reaparece."""
    pasos = matriz.shape[0]
    valores = {}
    for t in range(marca, pasos):
        columnas = [s for s in range(t + 1) if s not in marcas]
        if len(columnas) < MIN_COLUMNAS:
            continue
        mediana = float(torch.median(matriz[t, columnas]))
        if mediana <= 0.0:
            continue
        valores[t] = float(matriz[t, marca]) / mediana
    if not valores:
        return None, None
    return valores.get(pasos - 1), min(valores.values())


def cociente_local(matriz: torch.Tensor, marcas: list, marca: int,
                   renglon: int) -> float:
    """El cociente de una marca en un renglón, pero contra la mediana de las
    columnas no marcadas que están a VENTANA_LOCAL pasos o menos de ella.

    Las columnas vecinas entraron casi al mismo tiempo, así que lo que queda al
    dividir es lo que la marca aporta por ser marca, sin la cercanía."""
    pasos = matriz.shape[0]
    columnas = [s for s in range(max(0, marca - VENTANA_LOCAL),
                                 min(renglon + 1, marca + VENTANA_LOCAL + 1))
                if s not in marcas]
    if len(columnas) < MIN_COLUMNAS:
        return None
    mediana = float(torch.median(matriz[renglon, columnas]))
    if mediana <= 0.0:
        return None
    return float(matriz[renglon, marca]) / mediana


# ── La imagen ────────────────────────────────────────────────────────────────

def _fuente(tamanio: int):
    for ruta in RUTAS_FUENTE:
        if Path(ruta).exists():
            return ImageFont.truetype(ruta, tamanio)
    return ImageFont.load_default()


def _color(fraccion: float) -> tuple:
    """El color de la paleta en una fracción de 0 a 1, interpolando entre las
    dos anclas vecinas."""
    f = min(max(fraccion, 0.0), 1.0) * (len(PALETA) - 1)
    i = min(int(f), len(PALETA) - 2)
    peso = f - i
    a, b = PALETA[i], PALETA[i + 1]
    return tuple(int(round(a[k] + peso * (b[k] - a[k]))) for k in range(3))


def _escala(matrices: list) -> tuple:
    """El rango de la escala de color, común a todas las imágenes: del mayor
    valor de todas las matrices hacia abajo, con un tope de DECADAS_MAX décadas
    para que un solo valor diminuto no aplaste el resto del dibujo."""
    altos, bajos = [], []
    for matriz in matrices:
        positivos = matriz[torch.tril(torch.ones_like(matriz, dtype=torch.bool))]
        positivos = positivos[positivos > 0]
        if positivos.numel():
            altos.append(float(positivos.max()))
            bajos.append(float(positivos.min()))
    if not altos:
        raise ValueError("ninguna matriz tiene un valor positivo que dibujar")
    techo = max(altos)
    piso = max(min(bajos), techo / 10 ** DECADAS_MAX)
    return math.log10(piso), math.log10(techo)


def dibujar(matriz: torch.Tensor, marcas: list, titulo: str, pie: str,
            rango: tuple, ruta: Path) -> None:
    """Escribe la imagen de una matriz: log10 del valor en color, el paso de la
    entrada (s) en el eje horizontal, el paso del estado (t) en el vertical y
    hacia abajo, las posiciones marcadas señaladas bajo el eje de s, y la barra
    de color con el rango.

    Los pasos se numeran de 1 a T, como en la especificación. Las entradas con
    s > t se pintan de gris: no son una medición que valga cero, es que la
    entrada no había ocurrido."""
    pasos = matriz.shape[0]
    bajo, alto = rango
    lado = pasos * LADO_CELDA
    ancho = MARGEN_IZQUIERDO + lado + MARGEN_DERECHO
    altura = MARGEN_SUPERIOR + lado + MARGEN_INFERIOR

    imagen = Image.new("RGB", (ancho, altura), FONDO)
    lienzo = ImageDraw.Draw(imagen)
    fuente = _fuente(13)
    chica = _fuente(11)

    # El mapa, celda por celda.
    valores = matriz.clamp(min=0).numpy()
    for t in range(pasos):
        for s in range(pasos):
            if s > t:
                color = GRIS_SIN_DATO
            else:
                v = float(valores[t, s])
                fraccion = 0.0 if v <= 0 else (math.log10(v) - bajo) / (alto - bajo)
                color = _color(fraccion)
            x0 = MARGEN_IZQUIERDO + s * LADO_CELDA
            y0 = MARGEN_SUPERIOR + t * LADO_CELDA
            lienzo.rectangle((x0, y0, x0 + LADO_CELDA - 1, y0 + LADO_CELDA - 1),
                             fill=color)
    lienzo.rectangle((MARGEN_IZQUIERDO - 1, MARGEN_SUPERIOR - 1,
                      MARGEN_IZQUIERDO + lado, MARGEN_SUPERIOR + lado),
                     outline=TINTA)

    lienzo.text((MARGEN_IZQUIERDO - 1, 8), titulo, font=fuente, fill=TINTA)
    lienzo.text((MARGEN_IZQUIERDO - 1, 26), pie, font=chica, fill=TINTA)

    # Marcas de los ejes cada diez pasos, en numeración de 1 a T.
    for paso in range(9, pasos, 10):
        x = MARGEN_IZQUIERDO + paso * LADO_CELDA + LADO_CELDA // 2
        lienzo.line((x, MARGEN_SUPERIOR + lado, x, MARGEN_SUPERIOR + lado + 4),
                    fill=TINTA)
        lienzo.text((x - 7, MARGEN_SUPERIOR + lado + 6), f"{paso + 1}",
                    font=chica, fill=TINTA)
        y = MARGEN_SUPERIOR + paso * LADO_CELDA + LADO_CELDA // 2
        lienzo.line((MARGEN_IZQUIERDO - 5, y, MARGEN_IZQUIERDO - 1, y), fill=TINTA)
        lienzo.text((MARGEN_IZQUIERDO - 28, y - 6), f"{paso + 1}", font=chica,
                    fill=TINTA)

    lienzo.text((MARGEN_IZQUIERDO + lado // 2 - 60,
                 MARGEN_SUPERIOR + lado + 44),
                "s — paso de la entrada", font=chica, fill=TINTA)
    lienzo.text((4, MARGEN_SUPERIOR + lado // 2 - 18), "t\n(estado)",
                font=chica, fill=TINTA)

    # Las dos posiciones marcadas: un triángulo bajo el eje de s y su número.
    for marca in marcas:
        x = MARGEN_IZQUIERDO + marca * LADO_CELDA + LADO_CELDA // 2
        y = MARGEN_SUPERIOR + lado + 2
        lienzo.polygon(((x, y), (x - 5, y + 9), (x + 5, y + 9)), fill=TINTA_MARCA)
        lienzo.text((x - 9, y + 22), f"{marca + 1}", font=chica, fill=TINTA_MARCA)

    # La barra de color, con el rango de log10 en sus extremos y su mitad.
    barra_x = MARGEN_IZQUIERDO + lado + 26
    for pixel in range(lado):
        fraccion = 1 - pixel / max(lado - 1, 1)
        lienzo.line((barra_x, MARGEN_SUPERIOR + pixel,
                     barra_x + 15, MARGEN_SUPERIOR + pixel),
                    fill=_color(fraccion))
    lienzo.rectangle((barra_x, MARGEN_SUPERIOR, barra_x + 15,
                      MARGEN_SUPERIOR + lado - 1), outline=TINTA)
    for fraccion, etiqueta in ((1.0, alto), (0.5, (alto + bajo) / 2), (0.0, bajo)):
        y = MARGEN_SUPERIOR + int((1 - fraccion) * (lado - 1))
        lienzo.text((barra_x + 19, y - 6), f"{etiqueta:+.1f}", font=chica,
                    fill=TINTA)
    lienzo.text((barra_x - 4, MARGEN_SUPERIOR + lado + 8), "log10 M",
                font=chica, fill=TINTA)

    ruta.parent.mkdir(parents=True, exist_ok=True)
    imagen.save(ruta)


# ── Las compuertas de la LSTM ────────────────────────────────────────────────

def compuertas_lstm(red: modelos.RedRecurrente,
                    entrada: torch.Tensor) -> tuple:
    """Las compuertas de entrada y de olvido de una LSTM en cada paso de una
    muestra: dos tensores (T, unidades). No deriva nada.

    `sonda.paso_lstm` devuelve solo la compuerta de salida, que es la que hace
    falta para rehacer el estado oculto a partir de una celda cambiada; aquí
    hacen falta las otras dos. Se calculan con la misma fórmula y los mismos
    pesos de la capa, no con una copia. El orden de las cuatro compuertas en los
    pesos de PyTorch es entrada, olvido, candidato y salida.

    Lo que miden. La compuerta de olvido dice qué fracción de la celda sobrevive
    de un paso al siguiente, así que su media sobre las unidades y los pasos dice
    cuánto conserva la red; la de entrada dice cuánto de lo que acaba de llegar
    se escribe en la celda, y comparar su media en los pasos marcados contra los
    no marcados dice si la red aprendió a escribir solo cuando importa."""
    if red.tipo != modelos.TIPO_LSTM:
        raise ValueError(f"solo la LSTM tiene compuertas; esta red es "
                         f"{red.tipo!r}")
    capa = red.recurrente
    unidades = capa.hidden_size
    x = red.entrada_recurrente(entrada.unsqueeze(0))
    h = torch.zeros(1, unidades, dtype=x.dtype, device=x.device)
    c = torch.zeros(1, unidades, dtype=x.dtype, device=x.device)
    entradas, olvidos = [], []
    with torch.no_grad():
        for paso in range(x.shape[1]):
            puertas = (x[:, paso, :] @ capa.weight_ih_l0.T + capa.bias_ih_l0
                       + h @ capa.weight_hh_l0.T + capa.bias_hh_l0)
            i = torch.sigmoid(puertas[:, :unidades])
            f = torch.sigmoid(puertas[:, unidades:2 * unidades])
            candidato = torch.tanh(puertas[:, 2 * unidades:3 * unidades])
            o = torch.sigmoid(puertas[:, 3 * unidades:])
            c = f * c + i * candidato
            h = o * torch.tanh(c)
            entradas.append(i[0])
            olvidos.append(f[0])
    return torch.stack(entradas).cpu(), torch.stack(olvidos).cpu()


def correlacion_de_rangos(a: torch.Tensor, b: torch.Tensor) -> float:
    """La correlación de rangos de Spearman: el coeficiente de Pearson de los
    rangos de las dos series.

    Va sobre rangos y no sobre los valores porque la pregunta es si las columnas
    de números mayores salen más intensas, no si la relación es lineal: M[T, s]
    cae varios órdenes de magnitud con la distancia y una correlación sobre los
    valores mediría sobre todo esa caída. Los empates no se promedian: los
    números de la suma salen de una distribución continua y no hay empates."""
    if a.numel() != b.numel():
        raise ValueError(f"las dos series deben tener el mismo tamaño; llegaron "
                         f"{a.numel()} y {b.numel()}")
    if a.numel() < 3:
        raise ValueError("con menos de tres puntos la correlación no significa "
                         "nada")
    rango_a = torch.argsort(torch.argsort(a)).double()
    rango_b = torch.argsort(torch.argsort(b)).double()
    rango_a = rango_a - rango_a.mean()
    rango_b = rango_b - rango_b.mean()
    return float((rango_a @ rango_b)
                 / (rango_a.norm() * rango_b.norm()))


# ── La corrida de las imágenes ───────────────────────────────────────────────

def _copia_en_cpu(copia: dict) -> dict:
    """La copia de pesos traída a la CPU. La matriz se calcula en la CPU aunque
    el entrenamiento haya ido en la GPU: es la misma razón que la sonda, que ahí
    es más lenta porque son T llamadas seguidas con un lote pequeño y lo que
    domina es lanzar cada operación."""
    return {clave: valor.detach().cpu() for clave, valor in copia.items()}


def _cifra(valor) -> str:
    return "—" if valor is None else f"{valor:.3g}"


def _entrenar(dispositivo: str):
    """La corrida de la que salen todas las cifras: el par del módulo Celda en
    la suma, entrenado hasta el final."""
    par = ent.crear_par("suma", PASOS, config.MODULO_CELDA, SEMILLA,
                        epocas=EPOCAS, dispositivo=dispositivo)
    inicio = time.perf_counter()
    while not ent.terminado(par):
        ent.avanzar_epoca(par)
    print(f"   entrenadas {par.epoca} épocas en "
          f"{time.perf_counter() - inicio:.1f} s")
    for estado in par.redes:
        ultima = estado.historial[-1] if estado.historial else {}
        print(f"     {estado.etiqueta:<12} {estado.estado:<10} "
              f"J {ultima.get('perdida_entrenamiento', float('nan')):.5g}  "
              f"métrica {ultima.get('metrica_prueba', float('nan')):.5g}  "
              f"(línea base {par.linea_base_metrica:.5g})")
    return par


def _todas_las_matrices(par, entradas: torch.Tensor) -> tuple:
    """Las matrices de las dos redes, los dos momentos, las tres muestras, cada
    estado y las dos variantes de canales. Devuelve además las redes
    reconstruidas, que las compuertas necesitan."""
    momentos = (("inicial", 0, "antes de entrenar"),
                (f"epoca{par.epoca:02d}", -1, f"al final de la época {par.epoca}"))
    calculadas, redes = [], {}
    for estado in par.redes:
        for nombre_momento, indice, texto_momento in momentos:
            if not estado.copias or abs(indice) > len(estado.copias):
                print(f"   {estado.etiqueta}: sin copia de pesos en "
                      f"{texto_momento}; se salta")
                continue
            red = sonda.reconstruir("suma", estado.red.tipo,
                                    _copia_en_cpu(estado.copias[indice]))
            redes[(red.tipo, nombre_momento)] = red
            for cual in estados_de_una_red(red):
                for muestra in range(MUESTRAS):
                    for variante, canales in VARIANTES:
                        matriz = matriz_de_memoria(estados_de(red, cual),
                                                   entradas[muestra],
                                                   red.unidades, canales)
                        calculadas.append({
                            "tipo": red.tipo, "etiqueta": estado.etiqueta,
                            "momento": nombre_momento, "texto": texto_momento,
                            "estado": cual, "muestra": muestra,
                            "variante": variante, "matriz": matriz,
                            "marcas": marcas_de(entradas[muestra])})
    return calculadas, redes


def _dibujar_todas(calculadas: list) -> None:
    """Escribe una imagen por matriz, con la escala fija. Antes borra las
    imágenes de corridas anteriores: sus nombres pueden ser de otra versión del
    arnés y quedarían mezcladas con las nuevas."""
    DIRECTORIO.mkdir(parents=True, exist_ok=True)
    for vieja in DIRECTORIO.glob("memoria_*.png"):
        vieja.unlink()
    nombre_variante = {"completo": "vector completo",
                       "numero": "canal del número"}
    for c in calculadas:
        nombre = (f"memoria_{c['tipo']}_{c['momento']}_m{c['muestra']}_"
                  f"{c['estado']}_{c['variante']}.png")
        titulo = (f"{c['etiqueta']} — {c['texto']} — muestra {c['muestra']} — "
                  f"estado {c['estado']} — {nombre_variante[c['variante']]}")
        pie = (f"suma T={PASOS}, semilla {SEMILLA}; marcas en los pasos "
               f"{', '.join(str(m + 1) for m in c['marcas'])}; "
               f"gris: s > t, la entrada no había ocurrido")
        dibujar(c["matriz"], c["marcas"], titulo, pie, ESCALA_LOG10,
                DIRECTORIO / nombre)


def _tabla_de_cocientes(calculadas: list) -> None:
    print(f"\n   cocientes: M[T, marca] entre la mediana de las columnas no "
          f"marcadas del mismo renglón;")
    print(f"   'mínimo' es el menor de ese cociente desde el renglón de la "
          f"marca hasta T;")
    print(f"   'local' es el de t=T comparando solo con las columnas a "
          f"{VENTANA_LOCAL} pasos o menos de la marca")
    print(f"\n   {'red':<12} {'momento':<10} {'est':<4} {'canales':<9} "
          f"{'muestra':>7} {'marca':>6} {'en t=T':>10} {'mínimo':>10} "
          f"{'local':>8}")
    print("   " + "-" * 83)
    for c in calculadas:
        for marca in c["marcas"]:
            final, minimo = cocientes(c["matriz"], c["marcas"], marca)
            local = cociente_local(c["matriz"], c["marcas"], marca,
                                   c["matriz"].shape[0] - 1)
            print(f"   {c['etiqueta']:<12} {c['momento']:<10} {c['estado']:<4} "
                  f"{c['variante']:<9} {c['muestra']:>7} {marca + 1:>6} "
                  f"{_cifra(final):>10} {_cifra(minimo):>10} "
                  f"{_cifra(local):>8}")


def _ceros_y_piso(calculadas: list) -> None:
    """Cuenta dos cosas por matriz: los ceros exactos y las entradas por debajo
    del piso de la escala fija, que la imagen no puede distinguir del piso.

    Las dos se cuentan solo en el triángulo que la matriz sí mide, s <= t: el
    otro vale cero por construcción y no es una medición."""
    piso = 10 ** ESCALA_LOG10[0]
    print(f"\n   ceros exactos y entradas por debajo del piso de la escala "
          f"(10^{ESCALA_LOG10[0]:.2f}), sobre las")
    print(f"   {PASOS * (PASOS + 1) // 2} entradas con s <= t de cada matriz")
    hubo = False
    for c in calculadas:
        triangulo = torch.tril(torch.ones_like(c["matriz"], dtype=torch.bool))
        ceros = int(((c["matriz"] == 0) & triangulo).sum())
        bajos = int(((c["matriz"] < piso) & triangulo).sum())
        if ceros or bajos:
            hubo = True
            print(f"     {c['etiqueta']:<12} {c['momento']:<10} "
                  f"{c['estado']:<4} {c['variante']:<9} muestra {c['muestra']}:"
                  f" {ceros} ceros, {bajos} bajo el piso")
    if not hubo:
        print("     ninguna matriz tiene ceros exactos ni entradas bajo el piso")


def _correlaciones(calculadas: list, entradas: torch.Tensor) -> None:
    """La correlación de rangos entre la intensidad de una columna no marcada y
    el número que hubo en ese paso, en la LSTM entrenada y con el vector
    completo.

    Es la pregunta de si la matriz del vector completo está midiendo la marca o
    el número: con el vector completo, una columna no marcada es intensa en la
    medida en que su número habría cambiado el resultado de haber estado
    marcada."""
    print("\n2. Correlación de rangos entre M[T, s] de las columnas no "
          "marcadas y el número del paso s")
    print("   (LSTM entrenada, matriz del vector completo)")
    print(f"\n   {'estado':<8} {'muestra':>7} {'columnas':>9} {'Spearman':>10}")
    print("   " + "-" * 38)
    for c in calculadas:
        if (c["tipo"] != modelos.TIPO_LSTM or c["momento"] == "inicial"
                or c["variante"] != "completo"):
            continue
        ultimo = c["matriz"].shape[0] - 1
        columnas = [s for s in range(ultimo + 1) if s not in c["marcas"]]
        numeros = entradas[c["muestra"]][columnas, CANAL_NUMERO]
        rho = correlacion_de_rangos(c["matriz"][ultimo, columnas], numeros)
        print(f"   {c['estado']:<8} {c['muestra']:>7} {len(columnas):>9} "
              f"{rho:>10.3f}")


def _medir_compuertas(redes: dict, entradas: torch.Tensor,
                      epoca_final: str) -> None:
    """Las dos compuertas de la LSTM, antes de entrenar y al final: el olvido
    promediado sobre las unidades y los pasos, y la entrada separada entre los
    pasos marcados y los no marcados."""
    print("\n3 y 4. Las compuertas de la LSTM, por muestra")
    print("   olvido: media sobre las unidades y los pasos; entrada: media "
          "sobre las unidades,")
    print("   separando los pasos marcados de los demás")
    print(f"\n   {'momento':<10} {'muestra':>7} {'olvido':>9} "
          f"{'entrada marcados':>18} {'entrada no marcados':>20}")
    print("   " + "-" * 68)
    for momento in ("inicial", epoca_final):
        red = redes.get((modelos.TIPO_LSTM, momento))
        if red is None:
            print(f"   {momento}: sin copia de pesos; se salta")
            continue
        for muestra in range(MUESTRAS):
            x = entradas[muestra]
            marcas = marcas_de(x)
            compuerta_entrada, compuerta_olvido = compuertas_lstm(red, x)
            no_marcados = [s for s in range(x.shape[0]) if s not in marcas]
            print(f"   {momento:<10} {muestra:>7} "
                  f"{float(compuerta_olvido.mean()):>9.4f} "
                  f"{float(compuerta_entrada[marcas].mean()):>18.4f} "
                  f"{float(compuerta_entrada[no_marcados].mean()):>20.4f}")


def medir_imagenes(dispositivo: str) -> None:
    print(f"\n1. Las matrices de la corrida: suma, módulo "
          f"{config.MODULO_CELDA}, T={PASOS}, semilla {SEMILLA}, {EPOCAS} "
          f"épocas, entrenamiento en {dispositivo}")

    par = _entrenar(dispositivo)
    entradas = par.datos_problema.entrada_prueba[:MUESTRAS].detach().cpu()
    calculadas, redes = _todas_las_matrices(par, entradas)

    datos_rango = _escala([c["matriz"] for c in calculadas])
    print(f"\n   escala de color fija para todas las imágenes: log10 de "
          f"{ESCALA_LOG10[0]:+.2f} a {ESCALA_LOG10[1]:+.2f} (la de 3ae47d3)")
    print(f"   lo que estas matrices abarcan: de {datos_rango[0]:+.2f} a "
          f"{datos_rango[1]:+.2f}")

    _dibujar_todas(calculadas)
    print(f"   {len(calculadas)} imágenes en {DIRECTORIO}")

    _tabla_de_cocientes(calculadas)
    _ceros_y_piso(calculadas)
    _correlaciones(calculadas, entradas)
    _medir_compuertas(redes, entradas, f"epoca{par.epoca:02d}")


# ── El tiempo de una matriz ──────────────────────────────────────────────────

def _esperar(dispositivo: str) -> None:
    if dispositivo == config.DISPOSITIVO_GPU:
        torch.cuda.synchronize()


def medir_tiempos() -> None:
    """Lo que cuesta una matriz de una muestra, en CPU y en GPU, para las dos
    redes del módulo Celda y en dos longitudes. Con una matriz de calentamiento
    que no se cuenta, por lo mismo que en `costo.py`: la primera paga la
    inicialización de cuDNN y la reserva de memoria."""
    print(f"\n5. Tiempo de una matriz de una muestra (media de "
          f"{REPETICIONES_TIEMPO}, tras una de calentamiento)")
    dispositivos = [config.DISPOSITIVO_CPU]
    if torch.cuda.is_available():
        dispositivos.append(config.DISPOSITIVO_GPU)

    print(f"\n   {'T':>5} {'red':<6} {'estado':<7} "
          + "  ".join(f"{d:>9}" for d in dispositivos))
    print("   " + "-" * (22 + 11 * len(dispositivos)))
    for pasos in PASOS_DE_TIEMPO:
        d = datos.cargar_suma(SEMILLA, pasos)
        entrada = d.entrada_prueba[0]
        for tipo in (modelos.TIPO_RNN, modelos.TIPO_LSTM):
            torch.manual_seed(SEMILLA)
            red_base = modelos.construir("suma", tipo)
            for cual in estados_de_una_red(red_base):
                tiempos = []
                for dispositivo in dispositivos:
                    red = red_base.to(dispositivo)
                    red.train()
                    x = entrada.to(dispositivo)
                    funcion = estados_de(red, cual)
                    matriz_de_memoria(funcion, x, red.unidades)   # calentamiento
                    _esperar(dispositivo)
                    inicio = time.perf_counter()
                    for _ in range(REPETICIONES_TIEMPO):
                        matriz_de_memoria(funcion, x, red.unidades)
                    _esperar(dispositivo)
                    tiempos.append((time.perf_counter() - inicio)
                                   / REPETICIONES_TIEMPO)
                print(f"   {pasos:>5} {tipo:<6} {cual:<7} "
                      + "  ".join(f"{t:8.3f} s" for t in tiempos))


def main() -> int:
    print("=" * 72)
    print("memoria.py — la matriz de memoria, para §2.6")
    print("=" * 72)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}, CUDA de torch "
              f"{torch.version.cuda}")
    else:
        print("no hay GPU disponible; todo se mide en la CPU")

    if not verificar():
        print("\nla matriz no pasó su comprobación; no se mide nada más")
        return 1

    dispositivo = (config.DISPOSITIVO_GPU if torch.cuda.is_available()
                   else config.DISPOSITIVO_CPU)
    medir_imagenes(dispositivo)
    medir_tiempos()
    print("\n" + "=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
