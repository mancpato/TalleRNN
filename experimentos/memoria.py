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
                      componentes: int) -> torch.Tensor:
    """La matriz de memoria de una muestra, de la forma (T, T) y en la CPU.

    `estados_de_la_secuencia` recibe un lote de secuencias ya en el espacio que
    ve la capa recurrente, de la forma (muestras, T, dimensión), y devuelve la
    lista de los T estados, cada uno (muestras, componentes). `entrada` es la
    secuencia de una sola muestra, (T, dimensión). `componentes` es el número de
    componentes del estado, y es lo único que esta función necesita saber de la
    red.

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

    pasos = entrada.shape[0]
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
        # jacobiana del paso t respecto al paso s suma sobre componentes y
        # dimensión.
        matriz[t] = gradiente.double().pow(2).sum(dim=(0, 2)).sqrt().cpu()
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
                                    entrada: torch.Tensor) -> torch.Tensor:
    """La referencia: la misma matriz con diferencias centradas, perturbando una
    componente de una entrada a la vez."""
    pasos, canales = entrada.shape
    base = entrada.unsqueeze(0)
    matriz = torch.zeros(pasos, pasos, dtype=torch.float64)
    for s in range(pasos):
        for j in range(canales):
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


def verificar() -> bool:
    """Compara la matriz contra diferencias finitas en una RNN simple con tanh
    de 4 unidades y 6 pasos, en doble precisión, con un control negativo.

    El tamaño es pequeño a propósito: la referencia cuesta dos pasadas por cada
    componente de cada entrada. No se usa ReLU porque con el codo en cero las
    diferencias centradas promedian dos derivadas distintas en las unidades cuyo
    estado es del orden de la perturbación."""
    print("\n0. La matriz contra diferencias finitas (RNN simple con tanh, "
          f"{UNIDADES_PRUEBA} unidades, T={PASOS_PRUEBA}, doble precisión)")
    print(f"   criterio fijado antes: error relativo < {TOLERANCIA:g}, y el "
          f"control negativo lo supera por más de {FACTOR_CONTROL:g} veces")

    torch.manual_seed(SEMILLA)
    red = modelos.RedRecurrente(modelos.TIPO_RNN, CANALES_PRUEBA,
                                UNIDADES_PRUEBA, 1).double()
    red.train()
    entrada = torch.randn(PASOS_PRUEBA, CANALES_PRUEBA, dtype=torch.float64)

    medida = matriz_de_memoria(estados_de(red, "h"), entrada, UNIDADES_PRUEBA)
    referencia = _matriz_por_diferencias_finitas(red, entrada)

    error = _error_relativo(medida, referencia)
    # Control negativo: la misma matriz con las columnas corridas un paso. Si la
    # comparación no la rechaza, no distingue una matriz correcta de una
    # desplazada y no prueba nada.
    control = _error_relativo(torch.roll(medida, shifts=1, dims=1), referencia)
    triangulo_vacio = float(medida.triu(diagonal=1).abs().max())

    print(f"   error relativo máximo      {error:.3e}")
    print(f"   control negativo (columnas corridas un paso) {control:.3e}")
    print(f"   mayor valor con s > t      {triangulo_vacio:.3e}  (debe ser 0)")
    pasa = (error < TOLERANCIA and control > FACTOR_CONTROL * TOLERANCIA
            and triangulo_vacio == 0.0)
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


# ── La corrida de las imágenes ───────────────────────────────────────────────

def _copia_en_cpu(copia: dict) -> dict:
    """La copia de pesos traída a la CPU. La matriz se calcula en la CPU aunque
    el entrenamiento haya ido en la GPU: es la misma razón que la sonda, que ahí
    es más lenta porque son T llamadas seguidas con un lote pequeño y lo que
    domina es lanzar cada operación."""
    return {clave: valor.detach().cpu() for clave, valor in copia.items()}


def medir_imagenes(dispositivo: str) -> None:
    print(f"\n1 y 2. Las matrices de la corrida: suma, módulo "
          f"{config.MODULO_CELDA}, T={PASOS}, semilla {SEMILLA}, {EPOCAS} "
          f"épocas, entrenamiento en {dispositivo}")

    par = ent.crear_par("suma", PASOS, config.MODULO_CELDA, SEMILLA,
                        epocas=EPOCAS, dispositivo=dispositivo)
    inicio = time.perf_counter()
    while not ent.terminado(par):
        cifras = ent.avanzar_epoca(par)
    print(f"   entrenadas {par.epoca} épocas en "
          f"{time.perf_counter() - inicio:.1f} s")
    for estado in par.redes:
        ultima = estado.historial[-1] if estado.historial else {}
        print(f"     {estado.etiqueta:<12} {estado.estado:<10} "
              f"J {ultima.get('perdida_entrenamiento', float('nan')):.5g}  "
              f"métrica {ultima.get('metrica_prueba', float('nan')):.5g}  "
              f"(línea base {par.linea_base_metrica:.5g})")

    entradas = par.datos_problema.entrada_prueba[:MUESTRAS].detach().cpu()
    momentos = (("inicial", 0, "antes de entrenar"),
                (f"epoca{par.epoca:02d}", -1, f"al final de la época {par.epoca}"))

    # Todas las matrices primero: la escala de color es común a todas, así que no
    # se puede dibujar ninguna hasta tener la última.
    calculadas = []
    for estado in par.redes:
        for nombre_momento, indice, texto_momento in momentos:
            if not estado.copias or abs(indice) > len(estado.copias):
                print(f"   {estado.etiqueta}: sin copia de pesos en "
                      f"{texto_momento}; se salta")
                continue
            red = sonda.reconstruir("suma", estado.red.tipo,
                                    _copia_en_cpu(estado.copias[indice]))
            for cual in estados_de_una_red(red):
                for muestra in range(MUESTRAS):
                    matriz = matriz_de_memoria(estados_de(red, cual),
                                               entradas[muestra], red.unidades)
                    calculadas.append({
                        "tipo": red.tipo, "etiqueta": estado.etiqueta,
                        "momento": nombre_momento, "texto": texto_momento,
                        "estado": cual, "muestra": muestra, "matriz": matriz,
                        "marcas": marcas_de(entradas[muestra])})

    rango = _escala([c["matriz"] for c in calculadas])
    print(f"\n   escala común a todas las imágenes: log10 de {rango[0]:+.2f} a "
          f"{rango[1]:+.2f}")
    print(f"   imágenes en {DIRECTORIO}")

    print(f"\n   cocientes: M[T, marca] entre la mediana de las columnas no "
          f"marcadas del mismo renglón;")
    print(f"   'mínimo' es el menor de ese cociente desde el renglón de la "
          f"marca hasta T;")
    print(f"   'local' es el de t=T comparando solo con las columnas a "
          f"{VENTANA_LOCAL} pasos o menos de la marca")
    print(f"\n   {'red':<12} {'momento':<10} {'est':<4} {'muestra':>7} "
          f"{'marca':>6} {'en t=T':>10} {'mínimo':>10} {'local':>8}")
    print("   " + "-" * 73)
    for c in calculadas:
        nombre = (f"memoria_{c['tipo']}_{c['momento']}_m{c['muestra']}_"
                  f"{c['estado']}.png")
        titulo = (f"{c['etiqueta']} — {c['texto']} — muestra {c['muestra']} — "
                  f"estado {c['estado']}")
        pie = (f"suma T={PASOS}, semilla {SEMILLA}; marcas en los pasos "
               f"{', '.join(str(m + 1) for m in c['marcas'])}; "
               f"gris: s > t, la entrada no había ocurrido")
        dibujar(c["matriz"], c["marcas"], titulo, pie, rango,
                DIRECTORIO / nombre)
        for marca in c["marcas"]:
            final, minimo = cocientes(c["matriz"], c["marcas"], marca)
            local = cociente_local(c["matriz"], c["marcas"], marca,
                                   c["matriz"].shape[0] - 1)
            print(f"   {c['etiqueta']:<12} {c['momento']:<10} {c['estado']:<4} "
                  f"{c['muestra']:>7} {marca + 1:>6} "
                  f"{_cifra(final):>10} {_cifra(minimo):>10} "
                  f"{_cifra(local):>8}")


def _cifra(valor) -> str:
    return "—" if valor is None else f"{valor:.3g}"


# ── El tiempo de una matriz ──────────────────────────────────────────────────

def _esperar(dispositivo: str) -> None:
    if dispositivo == config.DISPOSITIVO_GPU:
        torch.cuda.synchronize()


def medir_tiempos() -> None:
    """Lo que cuesta una matriz de una muestra, en CPU y en GPU, para las dos
    redes del módulo Celda y en dos longitudes. Con una matriz de calentamiento
    que no se cuenta, por lo mismo que en `costo.py`: la primera paga la
    inicialización de cuDNN y la reserva de memoria."""
    print(f"\n3. Tiempo de una matriz de una muestra (media de "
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
