"""
experimentos/verificar_resumen.py — TalleRNN
Arnés de lo que el resumen dice de cada red: la marca de la recaída, cuál es la
mejor red, con qué muestra abre el panel de una muestra y qué posiciones lleva
el triángulo debajo de la matriz de memoria.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/verificar_resumen.py

Por qué existe. Las cuatro son fallas silenciosas, y tres de ellas estuvieron en
pantalla sin que nada avisara:

- la recaída no existía: una red que llegaba al 96 % en la época 27 y terminaba
  en el 66.8 % enseñaba "época 27" al lado del 66.8 %, que se lee como que el
  66.8 % cumple el umbral del 90 %;
- la mejor red se elegía por la menor pérdida también en los paréntesis, donde
  "aprendió" se juzga por el acierto: la línea decía "GRU con 0.0269 de pérdida
  de prueba" mientras la tabla de al lado daba aciertos, y con dos redes de
  acierto parecido la de menor entropía cruzada no tiene que ser la de mayor
  acierto;
- el triángulo de debajo de la matriz de memoria salía con la regla de la suma
  —los pasos donde el canal de la marca vale uno—, que en los paréntesis es el
  canal del paréntesis que cierra: debajo de la matriz salían decenas de
  triángulos, y también en una cadena balanceada, que no tiene que llevar
  ninguno;
- la muestra inicial era la cero, que con la semilla 42 está balanceada, así que
  el problema abría sin ninguna violación que mirar;
- y en la tabla del resumen dos campos quedaban pegados —"67%no aprendió"—
  porque la guarda que exigía el hueco solo miraba los rótulos de las columnas y
  no lo que escriben.

Ninguna se ve mal mirando la ventana sin saber qué tiene que haber: un número al
lado de una época, un nombre de red y unos triángulos en la primera mitad de la
cadena son plausibles en cualquier caso.

Las rutas son independientes de verdad:

- la recaída y los contadores, contra series escritas a mano aquí, donde se sabe
  en qué época cruza el umbral y en qué época vuelve, sin pasar por el
  entrenamiento;
- la mejor red, contra el máximo y el mínimo calculados con `max` y `min` de
  Python sobre esas mismas series, y con las dos cifras puestas en desacuerdo a
  propósito: la red de más acierto es la de MÁS entropía cruzada, así que las
  dos direcciones no pueden coincidir por casualidad;
- la muestra inicial y las marcas del paquete, contra un bucle de Python que
  cuenta los paréntesis a mano, sin `cumsum` y sin `datos.py`.

Y un control negativo por pregunta, cada uno un caso que TIENE que fallar:

- la misma serie sin la caída final: si marcara recaída, la marca no distinguiría
  nada y la llevarían todas las redes que aprendieron;
- el mismo par de redes en la suma: la mejor tiene que ser la OTRA, porque allí
  la dirección es la contraria. Si saliera la misma, la elección no estaría
  mirando el problema;
- un lote cuyas cadenas son todas balanceadas: la regla tiene que caer en la
  muestra cero y no inventar una violación;
- la regla de la suma sobre la misma cadena: es lo que el programa daba antes, y
  el paquete tiene que dar otra cosa. Es el control que caza la regresión exacta.
"""

import sys
from pathlib import Path

import torch

# La raíz va delante de la carpeta del guion: `experimentos/memoria.py` es el
# arnés de medición de la matriz y tiene el mismo nombre que el módulo del
# cálculo, que es el que hace falta aquí.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as orq
import config
import datos
import estados
import memoria
import modelos
import sonda
import visualizador

# El criterio se fija aquí y antes de correr nada. Son igualdades exactas: todo
# lo que este arnés compara son enteros, booleanos y cuál de dos redes gana, así
# que no hay tolerancia que elegir.
SEMILLA = 42
LONGITUD = 20
UNIDADES = 16
# El umbral de "aprendió" de los paréntesis, para escribir las series a mano a
# los dos lados sin copiar el número.
UMBRAL = config.UMBRAL_APRENDE_PARENTESIS
# Lo que el panel de resumen tiene de ancho en la ventana mínima, en caracteres.
# Es el presupuesto que los dos juegos de columnas de la tabla tienen que
# repartirse, y lo fija el ancho del panel, no quien escribe las constantes.
ANCHO_PANEL4 = 61


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    marca = "ok  " if veredicto else "FALLA"
    print(f"  [{marca}] {etiqueta}{(' — ' + detalle) if detalle else ''}")
    return veredicto


# ── Las rutas de referencia ─────────────────────────────────────────────────

def _primera_violacion_a_mano(entrada: torch.Tensor):
    """El primer paso en que la cadena se hunde por debajo de cero, contado con
    un bucle de Python que lee los dos canales. Es la ruta independiente: no usa
    `cumsum` ni `datos.py`."""
    nivel = 0
    for paso in range(entrada.shape[0]):
        abre = float(entrada[paso, 0]) > 0.5
        cierra = float(entrada[paso, 1]) > 0.5
        if abre == cierra:
            raise RuntimeError(
                f"el paso {paso} tiene los dos canales en {abre}: la entrada "
                f"de los paréntesis lleva un canal por símbolo y exactamente "
                f"uno encendido (D99)")
        nivel += 1 if abre else -1
        if nivel < 0:
            return paso
    return None


def _serie(valores) -> list:
    """Una serie de épocas de los paréntesis escrita a mano, de la que solo
    importa el acierto de prueba. La entropía cruzada se pone en desacuerdo con
    el acierto a propósito —baja cuando el acierto baja— para que ninguna
    comparación pueda acertar mirando la cifra equivocada."""
    return [{"epoca": epoca, "metrica_prueba": acierto,
             "perdida_prueba": acierto, "acierto_doble": 0.5,
             "segundos": 1.0}
            for epoca, acierto in enumerate(valores)]


def _montar_motor(problema: str, series, etiquetas, divergencias=None) -> None:
    """Deja el motor con lo mínimo que `resumen_redes` y `contadores` leen, sin
    datos, sin redes y sin hilos. Es lo que permite ejercer el resumen con
    series escritas a mano."""
    orq.motor.problema = problema
    orq.motor.series = list(series)
    orq.motor.etiquetas = tuple(etiquetas)
    orq.motor.colores = tuple((0, 0, 0, 255) for _ in etiquetas)
    orq.motor.parametros = tuple(0 for _ in etiquetas)
    orq.motor.tamanios = tuple(0 for _ in etiquetas)
    orq.motor.tiempos = [[1.0] for _ in etiquetas]
    orq.motor.divergencias = dict(divergencias or {})
    orq.motor.seleccionada = 0
    estados.app.estado = estados.TERMINADO


# ── 1. La recaída ───────────────────────────────────────────────────────────

def verificar_recaida() -> bool:
    """Una red que cruza el umbral y vuelve lleva la marca y conserva su época;
    una que cruza y se queda arriba no la lleva; y los contadores no cambian.

    Las tres redes van en el mismo enjambre porque los contadores reparten las
    redes entre los cuatro casos y la cuenta solo se puede mirar entera."""
    print("\n1. la marca de la recaída y los contadores")
    # La que recae: cruza el umbral en la época 2 y termina por debajo. Es el
    # caso de Miguel con L=80 y la semilla 42: la ortogonal aprende en la 27 y
    # termina en el 66.8 %.
    recae = _serie([0.50, 0.70, UMBRAL + 0.06, 0.80, UMBRAL - 0.232])
    # El control negativo: la misma serie sin la caída. Si marcara recaída, la
    # marca no distinguiría nada.
    aguanta = _serie([0.50, 0.70, UMBRAL + 0.06, 0.80, UMBRAL + 0.10])
    nunca = _serie([0.50, 0.60, 0.65, 0.68, 0.698])
    _montar_motor("parentesis", [recae, aguanta, nunca],
                  ("la que recae", "la que aguanta", "la que no aprende"))
    filas = orq.resumen_redes()

    bien = _linea("la que recae lleva la marca",
                  filas[0]["recaida"] is True,
                  f"terminó en {100 * filas[0]['metrica']:.1f} %")
    bien &= _linea("y conserva la época en que aprendió",
                   filas[0]["aprendio"] == 2,
                   f"época {filas[0]['aprendio']}")
    bien &= _linea("control negativo: la que aguanta NO la lleva",
                   filas[1]["recaida"] is False
                   and filas[1]["aprendio"] == 2)
    bien &= _linea("la que nunca cruzó no aprendió ni recayó",
                   filas[2]["aprendio"] is None
                   and filas[2]["recaida"] is False)

    cuenta = orq.contadores()
    bien &= _linea("los contadores no cambian: la recaída cuenta en aprendió",
                   (cuenta["aprendio"], cuenta["no_aprendio"],
                    cuenta["divergio"], cuenta["todavia_no"]) == (2, 1, 0, 0),
                   f"aprendió {cuenta['aprendio']}, no aprendió "
                   f"{cuenta['no_aprendio']}, divergió {cuenta['divergio']}, "
                   f"todavía no {cuenta['todavia_no']}")

    # En la suma la dirección es la otra, y la recaída tiene que valer igual:
    # una pérdida que baja del umbral y vuelve a subir.
    baja_y_sube = [{"epoca": e, "perdida_prueba": p, "metrica_prueba": p,
                    "segundos": 1.0}
                   for e, p in enumerate([1.0, 0.2,
                                          config.UMBRAL_APRENDE / 2, 0.3])]
    _montar_motor("suma", [baja_y_sube], ("la de la suma",))
    fila = orq.resumen_redes()[0]
    bien &= _linea("en la suma la recaída es la pérdida que vuelve a subir",
                   fila["recaida"] is True and fila["aprendio"] == 2)
    return bien


# ── 2. La mejor red ─────────────────────────────────────────────────────────

def verificar_mejor_red() -> bool:
    """En los paréntesis la mejor es la de mayor acierto; en la suma, con las
    mismas series, la de menor pérdida. Las dos cifras están en desacuerdo a
    propósito, así que no pueden señalar a la misma red."""
    print("\n2. cuál es la mejor red")
    # La segunda red tiene MÁS acierto y, por como `_serie` escribe la pérdida,
    # también más pérdida. Así la elección por acierto y la elección por pérdida
    # señalan a redes distintas.
    floja = _serie([0.50, 0.60])
    buena = _serie([0.50, 0.95])
    etiquetas = ("la floja", "la buena")

    _montar_motor("parentesis", [floja, buena], etiquetas)
    mejor = orq.contadores()["mejor"]
    aciertos = [f[-1]["metrica_prueba"] for f in (floja, buena)]
    bien = _linea("en los paréntesis gana la de mayor acierto",
                  mejor["etiqueta"] == etiquetas[aciertos.index(max(aciertos))],
                  f"{mejor['etiqueta']} con {100 * orq.metrica_de(mejor):.1f} %")

    # El control negativo: el mismo par en la suma tiene que dar la OTRA red.
    _montar_motor("suma", [floja, buena], etiquetas)
    otra = orq.contadores()["mejor"]
    perdidas = [f[-1]["perdida_prueba"] for f in (floja, buena)]
    bien &= _linea("control negativo: en la suma gana la de menor pérdida, "
                   "que es la otra",
                   otra["etiqueta"] == etiquetas[perdidas.index(min(perdidas))]
                   and otra["etiqueta"] != mejor["etiqueta"],
                   f"{otra['etiqueta']} con {orq.metrica_de(otra):.4f}")

    # Y una divergida no puede ser la mejor aunque su cifra sea la más alta.
    _montar_motor("parentesis", [floja, buena], etiquetas, {1: (1, "prueba")})
    con_divergida = orq.contadores()["mejor"]
    bien &= _linea("una red divergida no es la mejor",
                   con_divergida["etiqueta"] == etiquetas[0])
    return bien


# ── 3. La muestra con que abre el panel de una muestra ──────────────────────

def verificar_muestra_inicial(entrada, objetivo) -> bool:
    """En los paréntesis abre en la primera cadena no balanceada, y la respuesta
    se comprueba contra el bucle de Python: la muestra elegida tiene violación y
    todas las anteriores no."""
    print("\n3. la muestra con que abren los paréntesis")
    orq.motor.problema = "parentesis"
    indice = orq._muestra_inicial(entrada, objetivo)
    a_mano = [_primera_violacion_a_mano(entrada[i])
              for i in range(entrada.shape[0])]
    primera = next((i for i, v in enumerate(a_mano) if v is not None), 0)

    bien = _linea("es la primera no balanceada del lote de sonda",
                  indice == primera,
                  f"muestra {indice}, a mano {primera}; la cero "
                  f"{'tiene' if a_mano[0] is not None else 'no tiene'} "
                  f"violación")
    bien &= _linea("la elegida tiene violación y las anteriores no",
                   a_mano[indice] is not None
                   and all(v is None for v in a_mano[:indice]),
                   f"violación en el paso {a_mano[indice]}")

    # El control negativo: un lote de puras cadenas balanceadas no puede dar una
    # muestra con violación, así que cae en la cero.
    balanceadas = torch.stack([entrada[i] for i, v in enumerate(a_mano)
                               if v is None][:4])
    bien &= _linea("control negativo: con el lote todo balanceado cae en la "
                   "cero",
                   orq._muestra_inicial(balanceadas, None) == 0,
                   f"{balanceadas.shape[0]} cadenas, ninguna con violación")

    # Y en la suma la regla sigue siendo la de D69, la de la suma que se aleja de
    # la media, sin mirar ningún paréntesis: con un objetivo escrito a mano, la
    # primera que se aleja más de la distancia fijada.
    orq.motor.problema = "suma"
    a_mano = torch.tensor([config.MEDIA_SUMA,
                           config.MEDIA_SUMA - config.DISTANCIA_MUESTRA_INICIAL
                           / 2,
                           config.MEDIA_SUMA - config.DISTANCIA_MUESTRA_INICIAL
                           * 2])
    bien &= _linea("en la suma la regla sigue siendo la de la suma (D69)",
                   orq._muestra_inicial(entrada, a_mano) == 2,
                   f"muestra {orq._muestra_inicial(entrada, a_mano)} de tres, "
                   f"con la media en {config.MEDIA_SUMA}")
    return bien


# ── 4. Las marcas del paquete de la matriz de memoria ───────────────────────

def verificar_marcas_de_la_matriz(entrada) -> bool:
    """El paquete de la matriz de memoria trae una sola marca en la primera
    violación, y ninguna en una cadena balanceada.

    Se le pide al hilo visual como lo pide el programa, con una petición armada
    igual, porque el fallo estaba justo en que esta función no pasaba por la
    regla de las marcas y se quedaba con la de la suma."""
    print("\n4. los triángulos de debajo de la matriz de memoria")
    torch.manual_seed(SEMILLA)
    red = modelos.construir("parentesis", modelos.TIPO_RNN, unidades=UNIDADES)
    copia = {k: v.detach().clone() for k, v in red.state_dict().items()}
    entrada_red = visualizador.EntradaRed(
        indice=0, etiqueta="la de prueba", tipo=modelos.TIPO_RNN, copia=copia,
        unidades=UNIDADES, epoca=1, activacion=modelos.ACTIVACION_TANH)

    def pedir(indice):
        peticion = visualizador.PeticionMatriz(
            epoca=1, muestra=indice, seleccionada=0, problema="parentesis",
            red=entrada_red, entrada=entrada[indice],
            canales=memoria.canales_del_problema("parentesis"))
        return visualizador.calcular_matrices(peticion)

    violaciones = [_primera_violacion_a_mano(entrada[i])
                   for i in range(entrada.shape[0])]
    con = next(i for i, v in enumerate(violaciones) if v is not None)
    sin = next(i for i, v in enumerate(violaciones) if v is None)

    paquete = pedir(con)
    bien = _linea("la matriz no falló", paquete.resultado.error is None,
                  paquete.resultado.error or "")
    bien &= _linea("una cadena no balanceada trae una sola marca, la primera "
                   "violación",
                   paquete.marcas == (violaciones[con],),
                   f"marcas {paquete.marcas}, a mano {violaciones[con]}")
    vacio = pedir(sin)
    bien &= _linea("una cadena balanceada no trae ninguna",
                   vacio.marcas == (),
                   f"marcas {vacio.marcas}")

    # El control negativo: la regla de la suma sobre esa misma cadena da una
    # marca por cada paréntesis que cierra. Es lo que el paquete traía antes, y
    # tiene que dar otra cosa que lo que trae ahora.
    de_la_suma = tuple(memoria.marcas_de(entrada[con]))
    bien &= _linea("control negativo: la regla de la suma da otra cosa",
                   len(de_la_suma) > 1 and paquete.marcas != de_la_suma,
                   f"la de la suma daría {len(de_la_suma)} marcas")
    bien &= _linea("y en la balanceada también, donde no tiene que haber "
                   "ninguna",
                   len(tuple(memoria.marcas_de(entrada[sin]))) > 1)
    return bien


# ── 5. La tabla del panel de resumen ────────────────────────────────────────

def verificar_tabla() -> bool:
    """Ningún campo de la tabla se pega al de su izquierda, y la guarda que lo
    exige distingue de verdad.

    Es la tercera vez que esta tabla deja dos campos pegados —"prueba %2L %",
    "pasafactors/época" y "67%no aprendió"—, y las tres se vieron en pantalla y
    no al escribir las constantes. Lo que se comprueba aquí es lo que no se ve
    mirando: que con los anchos de hoy ninguna de las dos tablas tiene un campo
    que llene su columna."""
    print("\n5. la tabla del panel de resumen")
    import ui
    bien = True
    for problema, anchos, largos in (
            ("suma", config.ANCHOS_TABLA_PANEL4,
             config.VALORES_MAS_LARGOS_TABLA_PANEL4),
            ("parentesis", config.ANCHOS_TABLA_PANEL4_PARENTESIS,
             config.VALORES_MAS_LARGOS_TABLA_PANEL4_PARENTESIS)):
        orq.motor.problema = problema
        rotulos, _ = ui._columnas_del_problema()
        bien &= _linea(f"{problema}: las columnas suman el ancho del panel",
                       sum(anchos) == ANCHO_PANEL4,
                       f"{sum(anchos)} de {ANCHO_PANEL4}")
        # La fila con el campo más largo de cada columna: entre dos campos tiene
        # que quedar al menos un espacio, y eso se lee en la fila ya compuesta.
        # Las columnas alineadas a la derecha dejan su hueco al principio, así
        # que lo que tiene que ser un espacio es el primer carácter de cada una.
        fila = ui._fila_de_columnas(largos, anchos)
        inicios = [sum(anchos[:i]) for i in range(2, len(anchos))]
        bien &= _linea(f"{problema}: con los valores más largos nada se pega",
                       all(fila[i] == " " for i in inicios),
                       repr(fila))
        bien &= _linea(f"{problema}: y con los rótulos tampoco",
                       all(ui._fila_de_columnas(rotulos, anchos)[i] == " "
                           for i in inicios))

    # El control negativo: los anchos de antes, con la columna de "aprendió"
    # midiendo justo lo que mide "no aprendió". La guarda tiene que rechazarlos.
    orq.motor.problema = "parentesis"
    guardados = config.ANCHOS_TABLA_PANEL4_PARENTESIS
    config.ANCHOS_TABLA_PANEL4_PARENTESIS = (2, 12, 7, 5, 11, 6, 5, 6, 7)
    try:
        ui._columnas_del_problema()
        bien &= _linea("control negativo: la guarda rechaza 'aprendió' en "
                       "once", False, "no lanzó")
    except RuntimeError:
        bien &= _linea("control negativo: la guarda rechaza 'aprendió' en "
                       "once", True)
    finally:
        config.ANCHOS_TABLA_PANEL4_PARENTESIS = guardados
    return bien


def main() -> int:
    print("=" * 72)
    print("verificar_resumen.py — la recaída, la mejor red, la muestra "
          "inicial y las marcas")
    print("=" * 72)
    d = datos.cargar_parentesis(SEMILLA, LONGITUD)
    entrada, objetivo = sonda.lote_de_sonda(d, "parentesis")

    bien = verificar_recaida()
    bien &= verificar_mejor_red()
    bien &= verificar_muestra_inicial(entrada, objetivo)
    bien &= verificar_marcas_de_la_matriz(entrada)
    bien &= verificar_tabla()

    print("\n" + "=" * 72)
    print("RESUMEN: " + ("todo pasa" if bien else "HAY FALLAS"))
    print("=" * 72)
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
