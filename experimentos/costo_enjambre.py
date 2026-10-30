"""costo_enjambre.py — arnés de medición desechable para TalleRNN

¿Cuántas redes puede entrenar TalleRNN a la vez en un tiempo usable en clase?
Lo mide en la suma, con el tamaño de época de `config.py`, por puntos que se
piden por separado:

  1. una época de entrenamiento por red, por tipo de red, por T y por
     dispositivo;
  2. lo que el hilo visual calcula en cada época por red —la sonda, el estado,
     las compuertas y los eigenvalores—, donde corre hoy, que es la CPU (D19);
  3. la matriz de memoria por red, que va a petición y en reposo (D26, D58);
  4. enjambres de verdad: el hilo de entrenamiento y el hilo visual a la vez,
     con el código de la aplicación, durante diez épocas;
  5. los subnormales: el tiempo de una época y la pérdida al final de las
     épocas medidas, con los subnormales de float32 redondeados a cero y sin
     redondear, que es la prueba de por qué el punto 1 salió como salió;
  6. una corrida completa del peor caso, la RNN tanh de 128 unidades con T=200
     en la CPU, cronometrando cada una de sus sesenta épocas;
  7. los paréntesis con su perilla más larga, módulo a módulo y en los dos
     dispositivos, que es lo que §9.4 pide revisar en la etapa de ese problema;
  8. lo mismo para las manchas;
  9. lo mismo para el texto.

Los puntos 1 a 6 miden la suma; el 7 mide los paréntesis, el 8 las manchas y el
9 el texto.

No es un arnés de verificación: no tiene criterio de aprobado y lo que se
decida con las tablas lo decide Miguel.

Importa las funciones de la aplicación y no las copia. Lo único que fuerza son
condiciones que la interfaz no ofrece, como hace `experimentos/barrido_suma.py`
(D47):

  - los tamaños de red. `modelos.construir` los lee de `config`, así que para
    medir una RNN de 128 o una LSTM de 64 el arnés cambia la constante antes de
    construir y la deja como estaba después. Con eso el camino entero de la
    aplicación —`crear_par`, `sonda.reconstruir`, `visualizador.calcular_paquete`—
    funciona con el tamaño que se está midiendo, en lugar de medir una red que
    el programa no sabría reconstruir;
  - la segunda capa recurrente, que no existe en `modelos`: se sustituye la capa
    de la red ya construida. El entrenamiento la acepta; lo que el hilo visual
    haga con ella es parte de lo que hay que medir;
  - un par con más de dos redes, que es justo lo que la revisión pregunta.

Se corre desde la raíz del repositorio, con el entorno activado:

    python experimentos/costo_enjambre.py --punto 1
    python experimentos/costo_enjambre.py --punto 5 --redondeo
    python experimentos/costo_enjambre.py --solo-tablas

`--redondeo` pide que los subnormales de float32 se redondeen a cero y guarda
lo medido en claves aparte, así que las dos condiciones del punto 5 son dos
corridas y no dos ramas de la misma: el redondeo no se puede encender a mitad
de un proceso sin dejar sin redondear parte del trabajo, por lo que explica
`_pedir_redondeo`.

Lo crudo se va guardando en `resultados/costo_enjambre.json` según sale y una
corrida nueva se salta lo que ya está: la medición entera pasa de media hora y
una interrupción no debería tirar lo hecho. Ese directorio va al `.gitignore`
porque es regenerable (D47).
"""

import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

import torch
from torch import nn


def _pedir_redondeo() -> bool:
    """Pide que las operaciones en float32 redondeen a cero los subnormales, y
    devuelve si PyTorch lo aceptó.

    Por qué se llama aquí, al importar el módulo, y no en `main`.
    `torch.set_flush_denormal` cambia el modo de redondeo del hilo que lo
    llama y de ningún otro, y los hilos de trabajo de PyTorch heredan el modo
    del hilo que los creó. Pedirlo cuando el grupo de hilos ya existe deja sin
    redondear todo el trabajo que hacen ellos, que en esta máquina es la mayor
    parte: medido en un tensor de 100 000 000 de componentes subnormales con
    cuatro hilos, pedido después quedan 75 000 000 sin redondear —tres cuartos,
    uno por cada hilo que no es el principal— y pedido antes quedan cero. Por
    eso se lee `sys.argv` a mano en lugar de esperar al analizador de
    argumentos: cualquier operación con tensores que corriera antes crearía el
    grupo de hilos y la medición ya no mediría lo que dice medir."""
    return bool(torch.set_flush_denormal(True))


REDONDEO = "--redondeo" in sys.argv
REDONDEO_ACEPTADO = _pedir_redondeo() if REDONDEO else None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as orq
import config
import entrenamiento
import espectro
import inspeccion
import memoria
import modelos
import sonda
import visualizador

RUTA_RESULTADOS = Path(__file__).resolve().parent / "resultados"
RUTA = RUTA_RESULTADOS / "costo_enjambre.json"
SEMILLA = 42
PROBLEMA = "suma"

# Las cinco redes que se miden. `capas` es el número de capas recurrentes y
# solo la variante de dos capas se aparta de lo que `modelos` sabe construir.
TIPOS = [
    ("RNN tanh 64",   modelos.TIPO_RNN,  64,  1),
    ("RNN tanh 128",  modelos.TIPO_RNN,  128, 1),
    ("RNN tanh 64x2", modelos.TIPO_RNN,  64,  2),
    ("LSTM 32",       modelos.TIPO_LSTM, 32,  1),
    ("LSTM 64",       modelos.TIPO_LSTM, 64,  1),
]
PERILLAS = (10, 100, 200)
EPOCAS_MEDIDAS = 5        # medianas sobre cinco, tras una de calentamiento
# Cuántas épocas corre cada enjambre de los paréntesis del punto 7. Diez, como
# el punto 4: la mediana de diez épocas no la mueve un pico, y una corrida
# entera por módulo y por dispositivo serían catorce corridas de sesenta.
EPOCAS_ENJAMBRE_PARENTESIS = 10
EPOCAS_ENJAMBRE_MANCHAS = 10
EPOCAS_ENJAMBRE_TEXTO = 10


# ── Lo crudo, que sobrevive a una interrupción ──────────────────────────────

def cargar() -> dict:
    return json.loads(RUTA.read_text()) if RUTA.exists() else {}


def guardar(crudo: dict) -> None:
    RUTA_RESULTADOS.mkdir(exist_ok=True)
    RUTA.write_text(json.dumps(crudo, indent=1, ensure_ascii=False))


def sufijo() -> str:
    """Lo que distingue la clave de una medición con el redondeo de la misma
    medición sin él, para que las dos quepan en el mismo archivo."""
    return "|ftz" if REDONDEO else ""


# ── Construir una red del tamaño que se mide ────────────────────────────────

class tamanio_de_red:
    """Deja `config` diciendo el tamaño que se va a medir, y lo devuelve a su
    valor al salir.

    Hace falta porque `modelos.construir` lee las unidades de `config` y porque
    `sonda.reconstruir` vuelve a construir la red desde cero para el hilo
    visual: si la constante no acompañara, el hilo visual no sabría reconstruir
    la red que se está midiendo. Es la misma clase de forzado que el arnés de
    las celdas hace con el tamaño de la LSTM.

    Desde la especificación 1.0 todas las celdas llevan las unidades de la base
    (D87), así que la constante que se cambia es una sola y el tipo de celda no
    entra en la cuenta."""

    def __init__(self, tipo: str, unidades: int):
        self.tipo, self.unidades = tipo, unidades

    def __enter__(self):
        self.antes = config.UNIDADES_BASE
        config.UNIDADES_BASE = self.unidades
        return self

    def __exit__(self, *_):
        config.UNIDADES_BASE = self.antes


def poner_segunda_capa(red, unidades: int, dispositivo: str):
    """Cambia la capa recurrente de una RNN ya construida por una de dos capas.

    `modelos` no construye redes de más de una capa, y esto no lo añade al
    programa: es el arnés montando la variante que se quiere medir, como el
    barrido monta su LSTM con otro sesgo de olvido."""
    red.recurrente = nn.RNN(config.DIM_ENTRADA[PROBLEMA], unidades,
                            num_layers=2, batch_first=True,
                            nonlinearity="tanh").to(dispositivo)
    return red


def construir_red(tipo: str, unidades: int, capas: int, dispositivo: str):
    """Una red del tipo que se mide, ya en su dispositivo."""
    with tamanio_de_red(tipo, unidades):
        red = modelos.construir(PROBLEMA, tipo).to(dispositivo)
    if capas > 1:
        poner_segunda_capa(red, unidades, dispositivo)
    return red


def estado_de(red, etiqueta: str,
              indice: int = 0) -> entrenamiento.EstadoRed:
    """Un `EstadoRed` como el que arma `crear_enjambre` para el módulo Celda:
    optimizador Adam, y con la copia de la época cero ya guardada."""
    return entrenamiento.EstadoRed(
        indice=indice, variante=indice, etiqueta=etiqueta,
        color=config.COLOR_BASE, red=red,
        optimizador=torch.optim.Adam(red.parameters(), lr=config.TASA_ADAM),
        copias=[entrenamiento.copiar_pesos(red)])


def enjambre_de(perilla: int, dispositivo: str, redes, epocas: int = 10_000):
    """El enjambre de la aplicación con las redes que se le digan en lugar de
    las del módulo. Los datos, la línea base y el orden por época siguen siendo
    los de `crear_enjambre`, así que cada época mueve exactamente los mismos
    datos que movería en el programa."""
    enj = entrenamiento.crear_enjambre(PROBLEMA, perilla, config.MODULO_CELDA,
                                       SEMILLA, epocas=epocas,
                                       dispositivo=dispositivo)
    enj.redes = tuple(redes)
    return enj


def sincronizar(dispositivo: str) -> None:
    """La GPU encola el trabajo y vuelve antes de hacerlo: sin esto, un tiempo
    medido en la GPU es el de encolar y no el de calcular."""
    if dispositivo != config.DISPOSITIVO_CPU and torch.cuda.is_available():
        torch.cuda.synchronize()


def mediana_de(medir, veces: int = EPOCAS_MEDIDAS) -> float:
    """Llama `medir()` una vez de calentamiento y `veces` más, y devuelve la
    mediana de esas últimas en segundos."""
    medir()
    tiempos = []
    for _ in range(veces):
        t0 = time.perf_counter()
        medir()
        tiempos.append(time.perf_counter() - t0)
    return statistics.median(tiempos)


# ── 1. Una época de entrenamiento, por red ──────────────────────────────────

def punto1(crudo: dict) -> None:
    """Tiempo de una época de UNA red, con el bucle de la aplicación.

    Se mide con `entrenamiento.avanzar_epoca` sobre un enjambre de una sola
    red, que es el mismo camino que recorre el programa: los mismos lotes, la
    misma evaluación de prueba al final de la época y la misma copia de los
    pesos. El bucle entrena sus redes una tras otra dentro de la época, así que
    el tiempo de N redes es la suma de los suyos y por eso se mide de una en
    una."""
    for dispositivo in dispositivos():
        for nombre, tipo, unidades, capas in TIPOS:
            for perilla in PERILLAS:
                clave = f"1|{dispositivo}|{nombre}|{perilla}"
                if clave in crudo:
                    continue
                red = construir_red(tipo, unidades, capas, dispositivo)
                enj = enjambre_de(perilla, dispositivo,
                                  [estado_de(red, nombre)])

                def una_epoca():
                    enj.redes[0].estado = config.ESTADO_ACTIVA
                    entrenamiento.avanzar_epoca(enj)
                    sincronizar(dispositivo)

                crudo[clave] = {
                    "segundos": mediana_de(una_epoca),
                    "parametros": modelos.contar_parametros(red),
                }
                guardar(crudo)
                print(f"  {clave}: {crudo[clave]['segundos']:.3f} s")


# ── 2. Lo que el hilo visual calcula en cada época ──────────────────────────

def punto2(crudo: dict) -> None:
    """Tiempo del paquete de una época para UNA red, en la CPU, que es donde
    corre hoy (D19).

    Dos cifras. La primera es `visualizador.calcular_paquete` entero, que es lo
    que el hilo visual hace de verdad: reconstruir la red desde la copia de los
    pesos y calcular la sonda, el estado, las compuertas, la predicción y el
    espectro (D58). La segunda es el desglose, midiendo cada pieza por separado
    sobre una red ya construida.

    Si una red no se puede sondear, el paquete lo dice en su campo `error` y
    aquí se guarda tal cual: que el camino de hoy no admita cierta red es parte
    de lo que la revisión pregunta."""
    dispositivo = visualizador.DISPOSITIVO_VISUAL
    for nombre, tipo, unidades, capas in TIPOS:
        for perilla in PERILLAS:
            clave = f"2|{nombre}|{perilla}"
            if clave in crudo:
                continue
            red = construir_red(tipo, unidades, capas, dispositivo)
            enj = enjambre_de(perilla, dispositivo,
                              [estado_de(red, nombre)])
            entrada, objetivo = sonda.lote_de_sonda(enj.datos_problema,
                                                    PROBLEMA)
            copia = entrenamiento.copiar_pesos(red)
            entrada_red = visualizador.EntradaRed(
                0, nombre, tipo, copia, red.unidades, red.activacion,
                epoca=1, copia_cero=copia)
            peticion = visualizador.PeticionVisual(
                epoca=1, problema=PROBLEMA, redes=(entrada_red,),
                detalle=entrada_red, entrada=entrada, objetivo=objetivo,
                muestra=0, seleccionada=0)

            # El paquete entero, con el tamaño de red puesto en config para que
            # `sonda.reconstruir` sepa rehacer esta red.
            with tamanio_de_red(tipo, unidades):
                paquete = visualizador.calcular_paquete(peticion)
                error = paquete.sondas[0].error
                completo = (None if error else
                            mediana_de(lambda: visualizador.calcular_paquete(
                                peticion)))

            # Y el desglose, pieza por pieza, sobre la red ya construida.
            muestra = entrada[0]
            piezas = {}
            piezas["sonda"] = _intentar(lambda: sonda.calcular(
                red, entrada, objetivo, PROBLEMA))
            piezas["estado"] = _intentar(lambda: inspeccion.estados_por_paso(
                red, muestra))
            piezas["compuertas"] = (
                _intentar(lambda: inspeccion.compuertas_de(red, muestra))
                if tipo != modelos.TIPO_RNN else 0.0)
            piezas["eigenvalores"] = _intentar(
                lambda: espectro.espectro_de_la_red(red))
            with tamanio_de_red(tipo, unidades):
                piezas["reconstruir"] = _intentar(
                    lambda: sonda.reconstruir(PROBLEMA, tipo, copia))

            crudo[clave] = {"completo": completo, "error": error,
                            "piezas": piezas}
            guardar(crudo)
            print(f"  {clave}: completo="
                  f"{'ERROR' if error else f'{completo:.3f} s'} | "
                  + " ".join(f"{k}={v if isinstance(v, str) else f'{v:.3f}'}"
                             for k, v in piezas.items()))


def _intentar(medir):
    """La mediana de `medir`, o el texto del error si la llamada no funciona
    con esta red. No se traga el fallo en silencio: lo devuelve para que la
    tabla lo enseñe."""
    try:
        return mediana_de(medir)
    except Exception as e:
        return f"ERROR {type(e).__name__}"


# ── 3. La matriz de memoria, a petición ─────────────────────────────────────

def punto3(crudo: dict) -> None:
    """Tiempo de la matriz de memoria de UNA red, en la CPU y para una muestra,
    que es como se pide (D26).

    Se mide con `visualizador.calcular_matrices`, el camino de la aplicación,
    que calcula todos los estados que la red tenga: uno en la RNN y los dos de
    la LSTM."""
    dispositivo = visualizador.DISPOSITIVO_VISUAL
    for nombre, tipo, unidades, capas in TIPOS:
        for perilla in (100, 200):
            clave = f"3|{nombre}|{perilla}"
            if clave in crudo:
                continue
            red = construir_red(tipo, unidades, capas, dispositivo)
            enj = enjambre_de(perilla, dispositivo,
                              [estado_de(red, nombre)])
            entrada, _ = sonda.lote_de_sonda(enj.datos_problema, PROBLEMA)
            peticion = visualizador.PeticionMatriz(
                epoca=1, muestra=0, seleccionada=0, problema=PROBLEMA,
                red=visualizador.EntradaRed(
                    0, nombre, tipo, entrenamiento.copiar_pesos(red),
                    red.unidades, red.activacion, epoca=1),
                entrada=entrada[0],
                canales=memoria.canales_del_problema(PROBLEMA))
            with tamanio_de_red(tipo, unidades):
                paquete = visualizador.calcular_matrices(peticion)
                error = paquete.resultado.error
                segundos = (None if error else mediana_de(
                    lambda: visualizador.calcular_matrices(peticion), veces=3))
            crudo[clave] = {"segundos": segundos, "error": error}
            guardar(crudo)
            print(f"  {clave}: "
                  f"{'ERROR' if error else f'{segundos:.2f} s'}")


# ── 4. Enjambres de verdad ──────────────────────────────────────────────────

def punto4(crudo: dict) -> None:
    """Un enjambre como lo correría la aplicación: el hilo de entrenamiento
    avanzando épocas y el hilo visual calculando su paquete, a la vez.

    Usa el bucle de entrenamiento de `app` tal cual, con el motor apuntando al
    par del arnés, y el hilo visual de `visualizador` con sus dos colas. El
    hilo principal hace lo que hace el bucle de dibujo: drenar las dos colas.
    Lo que se mide es el tiempo por época del enjambre, cuántas épocas de
    atraso lleva el hilo visual cuando el entrenamiento acaba la décima, y
    cuánto tarda en ponerse al día."""
    perilla, epocas = 200, 10
    casos = [(config.DISPOSITIVO_GPU, n) for n in (2, 4, 8)
             if torch.cuda.is_available()]
    casos += [(config.DISPOSITIVO_CPU, n) for n in (2, 4)]

    for dispositivo, n_redes in casos:
        clave = f"4|{dispositivo}|{n_redes}"
        if clave in crudo:
            continue
        crudo[clave] = _un_enjambre(dispositivo, n_redes, perilla, epocas)
        guardar(crudo)
        r = crudo[clave]
        print(f"  {clave}: {r['por_epoca']:.2f} s/época | atraso "
              f"{r['atraso']} épocas | al día en {r['al_dia']:.1f} s")


def punto7(crudo: dict) -> None:
    """El costo de los PARÉNTESIS con la perilla más larga, módulo a módulo.

    Los puntos de arriba miden la suma, que es el problema con que se decidió el
    tope del enjambre (D83). Los paréntesis se revisan en su etapa, como pide la
    especificación §9.4, y se revisan por módulo y no por número de redes porque
    es el módulo lo que el alumno elige: cada uno trae las redes que trae, y la
    de la LSTM del módulo Celda no cuesta lo que la RNN simple de 16 unidades
    del módulo Unidades.

    El enjambre es el del programa, el que `entrenamiento.crear_enjambre`
    construye para ese módulo, y no redes iguales puestas a mano. Cada caso mide
    su propia base en la misma corrida y justo antes (D101), que aquí es la red
    base del problema entrenando sola.

    Lo que sale es el tiempo por época y la proyección a las épocas del
    problema, para ponerla frente al límite de D81."""
    perilla = max(config.PERILLAS["parentesis"])
    epocas = EPOCAS_ENJAMBRE_PARENTESIS
    dispositivos = ([config.DISPOSITIVO_GPU] if torch.cuda.is_available()
                    else []) + [config.DISPOSITIVO_CPU]
    for dispositivo in dispositivos:
        for modulo in config.MODULOS:
            clave = f"7|{dispositivo}|{modulo}"
            if clave in crudo:
                continue
            crudo[clave] = _un_enjambre_de_modulo(dispositivo, modulo, perilla,
                                                  epocas)
            guardar(crudo)
            r = crudo[clave]
            print(f"  {clave}: {r['n_redes']} redes · {r['por_epoca']:.2f} "
                  f"s/época | una red sola {r['una_red']:.2f} | atraso "
                  f"{r['atraso']} épocas | al día en {r['al_dia']:.1f} s")


def punto8(crudo: dict) -> None:
    """El costo de las MANCHAS con la perilla más larga, W = 132, módulo a
    módulo: lo mismo que el punto 7 para los paréntesis, con el paquete visual
    de las manchas, que además predice todo el tramo de prueba (D160). Lo que
    sale se pone frente al límite de D81 (§9.4)."""
    perilla = max(config.PERILLAS["manchas"])
    epocas = EPOCAS_ENJAMBRE_MANCHAS
    dispositivos = ([config.DISPOSITIVO_GPU] if torch.cuda.is_available()
                    else []) + [config.DISPOSITIVO_CPU]
    for dispositivo in dispositivos:
        for modulo in config.MODULOS:
            clave = f"8|{dispositivo}|{modulo}"
            if clave in crudo:
                continue
            crudo[clave] = _un_enjambre_de_modulo(dispositivo, modulo, perilla,
                                                  epocas, "manchas")
            guardar(crudo)
            r = crudo[clave]
            print(f"  {clave}: {r['n_redes']} redes · {r['por_epoca']:.2f} "
                  f"s/época | una red sola {r['una_red']:.2f} | atraso "
                  f"{r['atraso']} épocas | al día en {r['al_dia']:.1f} s")


def punto9(crudo: dict) -> None:
    """El costo del TEXTO con la perilla más larga, T = 100, módulo a módulo:
    lo mismo que el punto 7 para los paréntesis. El texto calcula en cada paso
    una salida de tantos símbolos como tiene el vocabulario, y su paquete visual
    escribe además el texto generado de todas las redes (D166), así que su
    época puede costar más que la de los otros problemas (§9.4)."""
    perilla = max(config.PERILLAS["texto"])
    epocas = EPOCAS_ENJAMBRE_TEXTO
    dispositivos = ([config.DISPOSITIVO_GPU] if torch.cuda.is_available()
                    else []) + [config.DISPOSITIVO_CPU]
    for dispositivo in dispositivos:
        for modulo in config.MODULOS:
            clave = f"9|{dispositivo}|{modulo}"
            if clave in crudo:
                continue
            crudo[clave] = _un_enjambre_de_modulo(dispositivo, modulo, perilla,
                                                  epocas, "texto")
            guardar(crudo)
            r = crudo[clave]
            print(f"  {clave}: {r['n_redes']} redes · {r['por_epoca']:.2f} "
                  f"s/época | una red sola {r['una_red']:.2f} | atraso "
                  f"{r['atraso']} épocas | al día en {r['al_dia']:.1f} s")


def _un_enjambre_de_modulo(dispositivo: str, modulo: str, perilla: int,
                           epocas: int, problema: str = "parentesis") -> dict:
    """Una corrida corta del enjambre de un módulo de los paréntesis, de las
    manchas o del texto, con su base medida justo antes y en la misma corrida (D101)."""
    base = _base_de_la_red_base(problema, perilla, dispositivo, epocas)
    enj = entrenamiento.crear_enjambre(problema, perilla, modulo, SEMILLA,
                                       epocas=epocas, dispositivo=dispositivo)
    medido = _medir_corrida(enj, problema, perilla, epocas)
    return {**base, **medido, "n_redes": len(enj.redes),
            "etiquetas": [e.etiqueta for e in enj.redes]}


def _base_de_la_red_base(problema: str, perilla: int, dispositivo: str,
                         epocas: int) -> dict:
    """Lo que cuesta UNA red sola, la base del problema, con el hilo visual
    parado y en la misma corrida que el enjambre que se va a medir.

    Es `_base_del_caso` para un problema cualquiera: aquélla construye la LSTM
    de 64 que el punto 4 mide, y aquí la red es la base del problema, que es
    contra la que se compara el enjambre de un módulo. Sin una base medida en la
    misma corrida, la comparación mide la carga de la máquina de ese día y no el
    enjambre (D101)."""
    enj = entrenamiento.crear_enjambre(
        problema, perilla, config.MODULO_CELDA, SEMILLA, epocas=10_000,
        dispositivo=dispositivo)
    sola = enj.redes[0]
    enj.redes = (sola,)
    tiempos = []
    for _ in range(epocas):
        t0 = time.perf_counter()
        entrenamiento.avanzar_epoca(enj)
        sincronizar(dispositivo)
        tiempos.append(time.perf_counter() - t0)
    return {"una_red": statistics.median(tiempos),
            "red_base": sola.etiqueta}


def _base_del_caso(dispositivo: str, perilla: int, epocas: int) -> dict:
    """Lo que cuestan por separado UNA red y el paquete visual de UNA red, en
    la misma corrida y justo antes del enjambre que se va a medir.

    Por qué aquí y no leyéndolo de los puntos 1 y 2. Esta máquina es un
    escritorio: el tiempo por época de la misma red varía casi al doble entre
    dos corridas según lo que tenga abierto el navegador. Comparar el enjambre
    de hoy contra una red sola medida otro día no mide el enjambre, mide la
    diferencia de carga entre los dos días: con la base del punto 1 la columna
    de la diferencia daba +63 % con dos redes y +181 % con cuatro, y midiendo
    las dos cosas seguidas sale −22 % y −20 % en la misma máquina.

    La base se mide con el hilo visual parado y sin nada en sus colas, que es
    lo que "por separado" quiere decir."""
    with tamanio_de_red(modelos.TIPO_LSTM, 64):
        red = modelos.construir(PROBLEMA, modelos.TIPO_LSTM).to(dispositivo)
        enj = enjambre_de(perilla, dispositivo, [estado_de(red, "base")],
                          epocas=10_000)
        tiempos = []
        for _ in range(epocas):
            t0 = time.perf_counter()
            entrenamiento.avanzar_epoca(enj)
            sincronizar(dispositivo)
            tiempos.append(time.perf_counter() - t0)
        una_red = statistics.median(tiempos)

        # El paquete visual de una red, por el camino del hilo visual y en la
        # CPU, que es donde corre (D19).
        copia = {n: v.to(visualizador.DISPOSITIVO_VISUAL)
                 for n, v in entrenamiento.copiar_pesos(red).items()}
        entrada, objetivo = sonda.lote_de_sonda(enj.datos_problema, PROBLEMA)
        entrada_red = visualizador.EntradaRed(
            0, "base", modelos.TIPO_LSTM, copia, red.unidades,
            red.activacion, epoca=1, copia_cero=copia)
        peticion = visualizador.PeticionVisual(
            epoca=1, problema=PROBLEMA, redes=(entrada_red,),
            detalle=entrada_red,
            entrada=entrada.to(visualizador.DISPOSITIVO_VISUAL),
            objetivo=objetivo.to(visualizador.DISPOSITIVO_VISUAL),
            muestra=0, seleccionada=0)
        paquete = mediana_de(lambda: visualizador.calcular_paquete(peticion),
                             veces=epocas)
    return {"una_red": una_red, "paquete": paquete}


def _un_enjambre(dispositivo: str, n_redes: int, perilla: int,
                 epocas: int) -> dict:
    """Una corrida de `epocas` épocas con `n_redes` LSTM de 64, con los dos
    hilos de la aplicación trabajando a la vez.

    Antes de la corrida mide su propia base —una red sola y el paquete visual
    de una red— para que la diferencia entre las dos cosas se mida en la misma
    máquina y en el mismo rato; ver `_base_del_caso`."""
    base = _base_del_caso(dispositivo, perilla, epocas)
    with tamanio_de_red(modelos.TIPO_LSTM, 64):
        redes = [estado_de(modelos.construir(PROBLEMA, modelos.TIPO_LSTM)
                           .to(dispositivo), f"red {i}", indice=i)
                 for i in range(n_redes)]
        enj = enjambre_de(perilla, dispositivo, redes, epocas=epocas)
        return {**base, **_medir_corrida(enj, PROBLEMA, perilla, epocas)}


def _medir_corrida(enj, problema: str, perilla: int, epocas: int) -> dict:
    """Las `epocas` épocas de un enjambre ya armado, con los dos hilos de la
    aplicación trabajando a la vez.

    Está aparte de quien arma el enjambre porque hay dos maneras de armarlo: el
    punto 4 pone tantas LSTM iguales como quiere medir, y el punto 7 usa el
    enjambre de un módulo tal como lo construye el programa."""
    # El motor de la aplicación apuntando a este enjambre: es lo que
    # `_bucle_entrenamiento` y `_peticion` leen.
    orq.motor.enjambre = enj
    orq.motor.problema = problema
    orq.motor.perilla = perilla
    orq.motor.muestra = 0
    orq.motor.seleccionada = 0
    entrada, objetivo = sonda.lote_de_sonda(enj.datos_problema, problema)
    orq.motor.lote_sonda = (entrada.to(visualizador.DISPOSITIVO_VISUAL),
                            objetivo.to(visualizador.DISPOSITIVO_VISUAL))
    # En las manchas el paquete visual predice además todo el tramo de prueba,
    # y esa entrada la pone el programa en `cargar_enjambre`: sin ella la
    # medición no incluiría lo que la vista de la predicción cuesta.
    orq.motor.serie_entrada = (
        enj.datos_problema.entrada_prueba.to(visualizador.DISPOSITIVO_VISUAL)
        if problema == "manchas" else None)
    orq._ultima_clave_publicada = None

    visualizador.arrancar_hilo()
    parada = threading.Event()
    hilo = threading.Thread(
        target=orq._bucle_entrenamiento, args=(parada, 1), daemon=True)

    tiempos, paquetes = [], 0
    t_inicio = ultima = time.perf_counter()
    hilo.start()
    while hilo.is_alive() or not orq.cola_eventos.empty():
        paquetes += _drenar_paquetes()
        evento = _siguiente_evento()
        if evento is None:
            # Un respiro antes de volver a mirar las colas. Sin él este
            # hilo gira a toda velocidad y le roba el intérprete al hilo
            # visual, que es el que se está midiendo: medido, un paquete
            # que tarda un segundo tardaba más de cien. El bucle de dibujo
            # de la aplicación hace lo mismo sin pedirlo, porque entre dos
            # drenajes pinta un fotograma.
            time.sleep(0.005)
            continue
        if evento[0] == "epoca_fin":
            ahora = time.perf_counter()
            tiempos.append(ahora - ultima)
            ultima = ahora
    t_entrenamiento = time.perf_counter() - t_inicio
    paquetes += _drenar_paquetes()
    atraso = epocas - paquetes

    # Lo que el hilo visual tarda en ponerse al día desde que el
    # entrenamiento acabó.
    t0 = time.perf_counter()
    while paquetes < epocas and time.perf_counter() - t0 < 600:
        paquetes += _drenar_paquetes()
        time.sleep(0.005)
    al_dia = time.perf_counter() - t0

    parada.set()
    hilo.join(10)
    orq.motor.enjambre = None
    return {
        "por_epoca": statistics.median(tiempos),
        "total_entrenamiento": t_entrenamiento,
        "atraso": atraso,
        "al_dia": al_dia,
        "epocas": len(tiempos),
        "paquetes": paquetes,
    }


def _drenar_paquetes() -> int:
    """Saca de la cola los paquetes que el hilo visual haya terminado, como
    hace `app.procesar_paquetes` en el bucle de dibujo."""
    import queue
    cuenta = 0
    while True:
        try:
            visualizador.cola_paquetes.get_nowait()
        except queue.Empty:
            return cuenta
        cuenta += 1


def _siguiente_evento():
    import queue
    try:
        return orq.cola_eventos.get(timeout=0.05)
    except queue.Empty:
        return None


# ── 5. Los subnormales, que es lo que explica el punto 1 ────────────────────

# El menor float32 normal. Por debajo de él están los subnormales, que esta CPU
# —un i5-7400— puede tardar mucho más en operar que un número normal.
MINIMO_NORMAL_FLOAT32 = 2.0 ** -126

# Las componentes del tensor del control de muchos hilos. Tiene que ser grande
# para que PyTorch reparta la operación entre sus hilos de trabajo: con cuatro
# millones la hace en el hilo principal y el control no distinguiría nada.
COMPONENTES_CONTROL = 64_000_000


def control_del_redondeo() -> dict:
    """Si el redondeo de los subnormales está activo de verdad, y no solo
    pedido. Es el control de la prueba del punto 5 y se mide en las dos
    condiciones: sin el redondeo tiene que dar lo contrario que con él, o no
    distingue nada.

    Tres cosas. La primera es lo que devolvió `torch.set_flush_denormal`. La
    segunda es una operación en float32 cuyo resultado exacto es subnormal,
    1e-40 por uno, en el hilo principal: con el redondeo tiene que dar cero
    exacto. La tercera es la misma operación en un tensor lo bastante grande
    para que PyTorch la reparta entre sus hilos de trabajo, con la cuenta de
    cuántas componentes se quedaron sin redondear, más la aceleración de cuatro
    hilos frente a uno. Hace falta la tercera porque el tiempo de una época se
    gasta en esos hilos y no en el principal, y porque el redondeo solo los
    alcanza si se pidió antes de que existieran (`_pedir_redondeo`); la
    aceleración está para que conste que la operación del control se reparte y
    que, por tanto, la cuenta mide lo que dice medir."""
    una = torch.tensor([1e-40], dtype=torch.float32)
    un_hilo = float(una * 1.0)

    grande = torch.full((COMPONENTES_CONTROL,), 1e-40, dtype=torch.float32)
    antes = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        t0 = time.perf_counter()
        torch.mul(grande, 1.0, out=grande)
        con_un_hilo = time.perf_counter() - t0
        torch.set_num_threads(antes)
        grande.fill_(1e-40)
        t0 = time.perf_counter()
        torch.mul(grande, 1.0, out=grande)
        con_todos = time.perf_counter() - t0
        sin_redondear = int((grande != 0).sum())
    finally:
        torch.set_num_threads(antes)
        del grande

    return {
        "aceptado": REDONDEO_ACEPTADO,
        "un_hilo": un_hilo,
        "sin_redondear": sin_redondear,
        "componentes": COMPONENTES_CONTROL,
        "hilos": antes,
        "aceleracion": con_un_hilo / con_todos if con_todos else None,
    }


def _epocas_y_perdida(nombre: str, tipo: str, unidades: int, capas: int,
                      perilla: int) -> dict:
    """La mediana del tiempo de una época y la pérdida de entrenamiento al
    final de las épocas medidas, en la CPU.

    Siembra antes de construir la red, y en esto se aparta del punto 1, que la
    construye con el azar en el estado en que esté. Aquí hace falta: las dos
    condiciones —con el redondeo y sin él— tienen que partir de los mismos
    pesos para que sus pérdidas se puedan comparar, y construir una red consume
    números aleatorios del estado global de PyTorch.

    Las épocas son las de `mediana_de`: una de calentamiento y cinco medidas,
    seis en total, y la pérdida que devuelve es la de la última."""
    dispositivo = config.DISPOSITIVO_CPU
    torch.manual_seed(SEMILLA)
    red = construir_red(tipo, unidades, capas, dispositivo)
    enj = enjambre_de(perilla, dispositivo, [estado_de(red, nombre)])

    def una_epoca():
        # El bucle marca la red como terminada al llegar a su tope de épocas y
        # como divergente si la pérdida se va; aquí se la devuelve a activa
        # porque lo que se mide es el tiempo de la época, no la corrida.
        enj.redes[0].estado = config.ESTADO_ACTIVA
        entrenamiento.avanzar_epoca(enj)

    segundos = mediana_de(una_epoca)
    historial = enj.redes[0].historial
    return {
        "segundos": segundos,
        "perdida": historial[-1]["perdida_entrenamiento"],
        "epocas": len(historial),
        "norma_gradiente": historial[-1]["norma_gradiente"],
    }


def punto5(crudo: dict) -> None:
    """El tiempo de una época en la CPU con los subnormales redondeados a cero
    y sin redondear, con la pérdida de entrenamiento de las dos.

    Qué pregunta responde. En el punto 1, al pasar de T=100 a T=200 el tiempo
    de una época se multiplicó por 4.3 en la RNN tanh de 64 unidades, por 10.9
    en la de 128 y en la de dos capas, y solo por 2.0 en la LSTM de 64; en la
    GPU no pasa nada parecido. La hipótesis es que el gradiente de las RNN tanh
    se desvanece con T=200 hasta los subnormales de float32 —por debajo de
    2^-126— y que en esta CPU cada operación con un subnormal cuesta mucho más
    que una con un número normal; con T=100 el gradiente más pequeño anda por
    1e-24, que es normal, y la LSTM decae demasiado despacio para llegar ahí.
    Si es eso, redondear los subnormales a cero tiene que quitar casi todo el
    crecimiento en las tres RNN tanh y dejar la LSTM como estaba.

    El criterio quedó fijado antes de medir y lo comprueba `tabla_subnormales`.

    Por qué también la pérdida. El redondeo cambia los números y no solo el
    tiempo: con la misma semilla y las mismas seis épocas, la diferencia entre
    las dos pérdidas dice cuánto cambia lo que la red aprende al tirar los
    subnormales. Si cambiara mucho, el redondeo no serviría para el programa
    aunque fuera más rápido.

    Mide las cinco redes y las tres perillas, no solo las cuatro redes y las
    dos perillas de la prueba: las que sobran son para que la tabla del límite
    tenga la columna del redondeo completa, y cuestan segundos."""
    clave_control = f"5|control{sufijo()}"
    if clave_control not in crudo:
        crudo[clave_control] = control_del_redondeo()
        guardar(crudo)
        c = crudo[clave_control]
        print(f"  control: aceptado={c['aceptado']} un_hilo={c['un_hilo']:.3g} "
              f"sin_redondear={c['sin_redondear']}/{c['componentes']} "
              f"({c['hilos']} hilos, aceleración {c['aceleracion']:.2f}x)")

    for nombre, tipo, unidades, capas in TIPOS:
        for perilla in PERILLAS:
            clave = f"5|{nombre}|{perilla}{sufijo()}"
            if clave in crudo:
                continue
            crudo[clave] = _epocas_y_perdida(nombre, tipo, unidades, capas,
                                             perilla)
            guardar(crudo)
            r = crudo[clave]
            print(f"  {clave}: {r['segundos']:.3f} s | pérdida "
                  f"{r['perdida']:.6g} | |g| {r['norma_gradiente']:.3g}")


# ── 6. Una corrida completa del peor caso ───────────────────────────────────

# El peor caso del punto 1 en la CPU por tiempo de época: 20.77 s con T=200.
PEOR_CASO = ("RNN tanh 128", modelos.TIPO_RNN, 128, 1, 200)


def punto6(crudo: dict) -> None:
    """La RNN tanh de 128 unidades con T=200, en la CPU y con las sesenta
    épocas de la suma (D49), cronometrando cada época.

    Para qué. Las medianas de los puntos 1 y 5 salen de seis épocas del
    principio del entrenamiento, con los pesos casi en la inicialización. Si el
    gradiente se desvanece más —o menos— a medida que la red entrena, el tiempo
    por época no es constante y una corrida completa no dura sesenta veces la
    mediana del principio. Esto lo mide en lugar de suponerlo, y de paso dice
    qué número hay que usar en la tabla del límite."""
    nombre, tipo, unidades, capas, perilla = PEOR_CASO
    clave = f"6|{nombre}|{perilla}{sufijo()}"
    if clave in crudo:
        return

    dispositivo = config.DISPOSITIVO_CPU
    torch.manual_seed(SEMILLA)
    red = construir_red(tipo, unidades, capas, dispositivo)
    enj = enjambre_de(perilla, dispositivo, [estado_de(red, nombre)],
                      epocas=config.EPOCAS[PROBLEMA])

    tiempos = []
    while not entrenamiento.terminado(enj):
        t0 = time.perf_counter()
        entrenamiento.avanzar_epoca(enj)
        tiempos.append(time.perf_counter() - t0)
        cifras = enj.redes[0].historial[-1]
        print(f"    época {enj.epoca:>3}: {tiempos[-1]:7.2f} s  "
              f"pérdida {cifras['perdida_entrenamiento']:.6g}  "
              f"|g| {cifras['norma_gradiente']:.3g}")

    estado = enj.redes[0]
    crudo[clave] = {
        "tiempos": tiempos,
        "perdidas": [c["perdida_entrenamiento"] for c in estado.historial],
        "normas": [c["norma_gradiente"] for c in estado.historial],
        "estado": estado.estado,
        "motivo": estado.motivo,
    }
    guardar(crudo)
    print(f"  {clave}: {sum(tiempos) / 60:.1f} min en {len(tiempos)} épocas, "
          f"mediana {statistics.median(tiempos):.2f} s/época")


# ── Tablas ──────────────────────────────────────────────────────────────────

def dispositivos() -> list:
    d = [config.DISPOSITIVO_CPU]
    if torch.cuda.is_available():
        d.insert(0, config.DISPOSITIVO_GPU)
    return d


def _cifra(v, ancho=8, decimales=3):
    if v is None:
        return "—".rjust(ancho)
    if isinstance(v, str):
        return v[:ancho].rjust(ancho)
    return f"{v:.{decimales}f}".rjust(ancho)


def tablas(crudo: dict) -> None:
    print("\n" + "=" * 78)
    print("1. UNA ÉPOCA DE ENTRENAMIENTO, POR RED (segundos, mediana de 5)")
    print("=" * 78)
    for dispositivo in dispositivos():
        print(f"\n  {dispositivo.upper()}")
        print("  red             par.  " +
              "".join(f"   T={p:<5}" for p in PERILLAS))
        for nombre, _, _, _ in TIPOS:
            fila = [crudo.get(f"1|{dispositivo}|{nombre}|{p}") for p in PERILLAS]
            pars = next((f["parametros"] for f in fila if f), None)
            print(f"  {nombre:<15} {pars or '—':>5} " +
                  "".join(_cifra(f["segundos"] if f else None) for f in fila))

    print("\n" + "=" * 78)
    print("2. PAQUETE DEL HILO VISUAL POR RED Y ÉPOCA, EN LA CPU (segundos)")
    print("=" * 78)
    print("  red              T     completo    sonda   estado  compuer.  eigen"
          "  reconst.")
    for nombre, _, _, _ in TIPOS:
        for p in PERILLAS:
            f = crudo.get(f"2|{nombre}|{p}")
            if not f:
                continue
            pz = f["piezas"]
            print(f"  {nombre:<15} {p:>4} " +
                  _cifra(f["completo"]) +
                  "".join(_cifra(pz.get(k)) for k in
                          ("sonda", "estado", "compuertas", "eigenvalores",
                           "reconstruir")) +
                  (f"   {f['error'][:40]}" if f["error"] else ""))

    print("\n" + "=" * 78)
    print("3. MATRIZ DE MEMORIA POR RED, A PETICIÓN, EN LA CPU (segundos)")
    print("=" * 78)
    print("  red                T=100     T=200")
    for nombre, _, _, _ in TIPOS:
        fila = [crudo.get(f"3|{nombre}|{p}") for p in (100, 200)]
        print(f"  {nombre:<15}" +
              "".join(_cifra(f["segundos"] if f else None, 9, 2) for f in fila)
              + (f"   {fila[0]['error'][:40]}"
                 if fila[0] and fila[0]["error"] else ""))

    print("\n" + "=" * 78)
    print("4. ENJAMBRES REALES: LSTM 64, T=200, 10 ÉPOCAS, LOS DOS HILOS")
    print("=" * 78)
    # La base de cada caso es la que ese caso midió en su propia corrida: una
    # red sola y el paquete visual de una red, seguidas y en la misma máquina.
    # Los puntos 1 y 2 quedan solo para los casos guardados antes de que la
    # base se midiera así, y entonces la fila lo dice.
    uno_t = {d: (crudo.get(f"1|{d}|LSTM 64|200") or {}).get("segundos")
             for d in dispositivos()}
    uno_v = (crudo.get("2|LSTM 64|200") or {}).get("completo")
    print("  cada fila trae su propia base: una red sola y un paquete visual,\n"
          "  medidos seguidos y justo antes del enjambre de esa fila")
    print("\n  disp. redes  s/época   una red   paquete   suma indiv.   dif."
          "   atraso   al día")
    for dispositivo in dispositivos():
        for n in (2, 4, 8):
            f = crudo.get(f"4|{dispositivo}|{n}")
            if not f:
                continue
            propia = "una_red" in f
            t1 = f.get("una_red", uno_t.get(dispositivo))
            pv = f.get("paquete", uno_v)
            suma = (n * (t1 + pv)) if (t1 and pv) else None
            dif = ((f["por_epoca"] - suma) / suma * 100) if suma else None
            print(f"  {dispositivo:<5} {n:>5} " + _cifra(f["por_epoca"], 8, 2)
                  + _cifra(t1, 10, 2) + _cifra(pv, 10, 2)
                  + _cifra(suma, 13, 2)
                  + (f"{dif:>+7.0f}%" if dif is not None else "      —")
                  + f"{f['atraso']:>8}" + _cifra(f["al_dia"], 9, 1)
                  + ("" if propia else "   base de los puntos 1 y 2"))

    _proyeccion(crudo, uno_v)


def _proyeccion(crudo: dict, uno_v) -> None:
    """Una corrida completa, 60 épocas con T=200, sacada de lo medido en el
    punto 4 y del punto 1 para los tamaños de enjambre que no se midieron
    enteros."""
    print("\n" + "=" * 78)
    print("PROYECCIÓN: CORRIDA COMPLETA DE 60 ÉPOCAS, T=200, LSTM 64")
    print("=" * 78)
    print("  disp. redes   por época      60 épocas    atraso visual al final")
    for dispositivo in dispositivos():
        t1 = (crudo.get(f"1|{dispositivo}|LSTM 64|200") or {}).get("segundos")
        for n in (2, 4, 8):
            medido = crudo.get(f"4|{dispositivo}|{n}")
            if medido:
                por_epoca, origen = medido["por_epoca"], "medido"
            elif t1 and uno_v:
                por_epoca, origen = max(n * t1, n * uno_v), "proyectado"
            else:
                continue
            total = por_epoca * 60
            # El hilo visual atiende las épocas en orden y no se salta ninguna
            # (D30): si tarda más por época que el entrenamiento, el atraso
            # crece sin parar.
            visual_epoca = n * uno_v if uno_v else None
            atraso = (max(0.0, (visual_epoca - por_epoca)) * 60 / por_epoca
                      if visual_epoca else None)
            print(f"  {dispositivo:<5} {n:>5} " + _cifra(por_epoca, 10, 2)
                  + " s " + _cifra(total / 60, 10, 1) + " min"
                  + (f"{atraso:>12.1f} épocas" if atraso is not None
                     else "          —")
                  + f"   ({origen})")


# El límite que Miguel fijó: una corrida completa de TalleRNN no dura más que
# el peor caso de TalleCNN en la CPU, que son los 28.6 minutos proyectados para
# EMNIST-Letters con el módulo Filtros a 30 épocas (§2.6 de TalleCNNspec.md).
LIMITE_MINUTOS = 28.6

# El criterio de la prueba de los subnormales, fijado antes de medir.
FACTOR_MAXIMO_CON_REDONDEO = 2.2   # T=200 sobre T=100, en las tres RNN tanh
CAMBIO_MAXIMO_CONTROL = 0.10       # lo que la LSTM de 64 puede cambiar
RNN_TANH = ("RNN tanh 64", "RNN tanh 128", "RNN tanh 64x2")
CONTROL_NEGATIVO = "LSTM 64"


def _epoca_cpu(crudo: dict, nombre: str, perilla: int, redondeo: bool):
    """El tiempo de una época de esta red en la CPU, del punto 5 si está y del
    punto 1 si no. Se prefiere el punto 5 porque mide las dos condiciones por
    el mismo camino y sembrando antes de construir, así que son comparables
    entre sí; el punto 1 solo tiene la condición sin redondeo."""
    marca = "|ftz" if redondeo else ""
    f = crudo.get(f"5|{nombre}|{perilla}{marca}")
    if f:
        return f["segundos"]
    if redondeo:
        return None
    f = crudo.get(f"1|cpu|{nombre}|{perilla}")
    return f["segundos"] if f else None


def tabla_subnormales(crudo: dict) -> None:
    """La prueba del punto 5 contra su criterio."""
    print("\n" + "=" * 78)
    print("5. UNA ÉPOCA EN LA CPU, CON LOS SUBNORMALES REDONDEADOS Y SIN ELLOS")
    print("=" * 78)
    print(f"  el menor float32 normal es {MINIMO_NORMAL_FLOAT32:.6g}; "
          "por debajo están los subnormales")

    print("\n  CONTROL DEL REDONDEO")
    print("  condición      aceptado   1e-40x1 en el hilo principal   "
          "sin redondear de " + str(COMPONENTES_CONTROL))
    for redondeo, etiqueta in ((False, "sin redondeo"), (True, "con redondeo")):
        c = crudo.get(f"5|control{'|ftz' if redondeo else ''}")
        if not c:
            print(f"  {etiqueta:<15}  — (no medido)")
            continue
        print(f"  {etiqueta:<15}{str(c['aceptado']):>8}   "
              f"{c['un_hilo']:>27.6g}   {c['sin_redondear']:>16}"
              f"   ({c['hilos']} hilos, {c['aceleracion']:.2f}x)")

    print("\n  TIEMPO DE UNA ÉPOCA (segundos, mediana de 5 tras una de "
          "calentamiento)")
    print("  red              sin: T=100   T=200  factor | "
          "con: T=100   T=200  factor | cambio en T=200")
    for nombre, _, _, _ in TIPOS:
        sin = [_epoca_cpu(crudo, nombre, p, False) for p in (100, 200)]
        con = [_epoca_cpu(crudo, nombre, p, True) for p in (100, 200)]
        f_sin = sin[1] / sin[0] if all(sin) else None
        f_con = con[1] / con[0] if all(con) else None
        cambio = ((con[1] - sin[1]) / sin[1] * 100
                  if (con[1] and sin[1]) else None)
        print(f"  {nombre:<15}" + "".join(_cifra(v, 9, 3) for v in sin)
              + (f"{f_sin:>7.2f}x" if f_sin else "       —") + " |"
              + "".join(_cifra(v, 9, 3) for v in con)
              + (f"{f_con:>7.2f}x" if f_con else "       —") + " |"
              + (f"{cambio:>+14.1f} %" if cambio is not None else "    —"))

    print("\n  PÉRDIDA DE ENTRENAMIENTO AL FINAL DE LAS ÉPOCAS MEDIDAS "
          f"(semilla {SEMILLA})")
    print("  red               T    sin redondeo   con redondeo      "
          "diferencia relativa")
    for nombre, _, _, _ in TIPOS:
        for perilla in PERILLAS:
            a = crudo.get(f"5|{nombre}|{perilla}")
            b = crudo.get(f"5|{nombre}|{perilla}|ftz")
            if not a and not b:
                continue
            pa = a["perdida"] if a else None
            pb = b["perdida"] if b else None
            rel = (abs(pb - pa) / abs(pa) * 100) if (pa and pb) else None
            print(f"  {nombre:<15} {perilla:>4}" + _cifra(pa, 16, 8)
                  + _cifra(pb, 15, 8)
                  + (f"{rel:>22.2e} %" if rel is not None else "        —"))

    _veredicto(crudo)


def _veredicto(crudo: dict) -> None:
    """Las dos ramas del criterio, comprobadas tal como se fijaron antes de
    medir. Si no se cumple ninguna, se dice y no se explica más allá de lo
    medido."""
    print("\n  CRITERIO, FIJADO ANTES DE MEDIR")
    factores, cambios = {}, {}
    for nombre in RNN_TANH + (CONTROL_NEGATIVO,):
        sin = [_epoca_cpu(crudo, nombre, p, False) for p in (100, 200)]
        con = [_epoca_cpu(crudo, nombre, p, True) for p in (100, 200)]
        if all(con):
            factores[nombre] = con[1] / con[0]
        if con[1] and sin[1]:
            cambios[nombre] = (con[1] - sin[1]) / sin[1]

    falta = [n for n in RNN_TANH + (CONTROL_NEGATIVO,)
             if n not in factores or n not in cambios]
    if falta:
        print("    sin medir todavía: " + ", ".join(falta))
        return

    rnn_bajo_tope = {n: factores[n] <= FACTOR_MAXIMO_CON_REDONDEO
                     for n in RNN_TANH}
    control_quieto = abs(cambios[CONTROL_NEGATIVO]) < CAMBIO_MAXIMO_CONTROL
    rnn_sin_cambio = {n: abs(cambios[n]) < CAMBIO_MAXIMO_CONTROL
                      for n in RNN_TANH}

    for n in RNN_TANH:
        print(f"    {n:<15} con redondeo, T=200 sobre T=100: "
              f"{factores[n]:.2f}x (tope {FACTOR_MAXIMO_CON_REDONDEO}) "
              f"{'✓' if rnn_bajo_tope[n] else '✗'}"
              f" | cambia {cambios[n] * 100:+.1f} % en T=200")
    print(f"    {CONTROL_NEGATIVO:<15} cambia {cambios[CONTROL_NEGATIVO] * 100:+.1f} %"
          f" en T=200 (tope ±{CAMBIO_MAXIMO_CONTROL * 100:.0f} %) "
          f"{'✓' if control_quieto else '✗'}")

    if all(rnn_bajo_tope.values()) and control_quieto:
        print("    → HIPÓTESIS CONFIRMADA")
    elif all(rnn_sin_cambio.values()):
        print("    → HIPÓTESIS DESCARTADA")
    else:
        print("    → NI UNA NI OTRA: se reporta lo medido y nada más")


def tabla_corrida(crudo: dict) -> None:
    """La corrida completa del peor caso frente a la mediana de seis épocas."""
    nombre, _, _, _, perilla = PEOR_CASO
    print("\n" + "=" * 78)
    print(f"6. CORRIDA COMPLETA: {nombre}, T={perilla}, CPU, "
          f"{config.EPOCAS[PROBLEMA]} ÉPOCAS")
    print("=" * 78)
    for redondeo, etiqueta in ((False, "sin redondeo"), (True, "con redondeo")):
        f = crudo.get(f"6|{nombre}|{perilla}{'|ftz' if redondeo else ''}")
        if not f:
            print(f"  {etiqueta}: no medido")
            continue
        tiempos = f["tiempos"]
        corta = _epoca_cpu(crudo, nombre, perilla, redondeo)
        promedio = sum(tiempos) / len(tiempos)
        print(f"  {etiqueta}: {sum(tiempos) / 60:.1f} min en {len(tiempos)} "
              f"épocas | por época mín {min(tiempos):.2f} / mediana "
              f"{statistics.median(tiempos):.2f} / promedio {promedio:.2f} / "
              f"máx {max(tiempos):.2f} s")
        print(f"      primeras 6 épocas {statistics.median(tiempos[:6]):.2f} s,"
              f" últimas 6 {statistics.median(tiempos[-6:]):.2f} s"
              + (f" | mediana de 6 del punto 5: {corta:.2f} s; el promedio de "
                 f"la corrida la deja en {(promedio - corta) / corta * 100:+.0f} %"
                 if corta else ""))
        print(f"      pérdida de la última época {f['perdidas'][-1]:.6g}"
              f" | la red terminó {f['estado']}"
              + (f" ({f['motivo']})" if f["motivo"] else ""))


def _por_epoca_cpu(crudo: dict, nombre: str, perilla: int, redondeo: bool):
    """El tiempo por época de UNA red en la CPU contando los dos hilos: el de
    entrenamiento más lo que el hilo visual calcula para esa red.

    Se suman porque así salió medido: en el punto 4, el enjambre real de dos y
    de cuatro LSTM quedó un 1 % por debajo de la suma de las partes, así que en
    la CPU los dos hilos se estorban y no se solapan. Devuelve además si el
    paquete visual de esta red se pudo calcular: el de la RNN de dos capas no,
    porque la reconstrucción desde la copia de los pesos no la admite, y
    entonces el número es solo el del entrenamiento."""
    entrena = _epoca_cpu(crudo, nombre, perilla, redondeo)
    paquete = crudo.get(f"2|{nombre}|{perilla}") or {}
    sin_visual = paquete.get("error") is not None
    if entrena is None:
        return None, sin_visual
    return entrena + (paquete.get("completo") or 0.0), sin_visual


def tabla_limite(crudo: dict) -> None:
    """Lo que cabe: la duración de una corrida completa para cada red, cada
    número de redes y cada perilla, contra el límite de Miguel.

    Qué se suma en cada columna. En la CPU el entrenamiento y el hilo visual se
    suman, porque así salió medido en el punto 4. En la GPU cuenta solo el
    entrenamiento, porque el hilo visual corre a la vez en la CPU y no le quita
    tiempo a la tarjeta. Las redes se entrenan una tras otra dentro de la época
    (D71), así que N redes cuestan N veces una.

    La columna del redondeo usa el tiempo de entrenamiento con los subnormales
    redondeados y el del hilo visual sin redondear, que es el que está medido:
    el paquete visual son 0.14 s como máximo contra épocas de segundos, así que
    lo que esa mezcla puede falsear es menos de un 3 %."""
    nombre_peor, _, _, _, perilla_peor = PEOR_CASO
    epocas = config.EPOCAS[PROBLEMA]

    print("\n" + "=" * 78)
    print(f"LO QUE CABE: UNA CORRIDA DE {epocas} ÉPOCAS, EN MINUTOS "
          f"(límite {LIMITE_MINUTOS} min)")
    print("=" * 78)
    print("  «!» pasa del límite. «*» sin el hilo visual, que esta red no "
          "admite hoy.")
    sustituto = _sustituto_de_la_corrida(crudo)
    _aviso_de_la_sobreestimacion(crudo)
    print("\n  red              T   redes        GPU   CPU sin red.   "
          "CPU con red.")
    for nombre, _, _, _ in TIPOS:
        for perilla in PERILLAS:
            for n in (2, 4, 8):
                gpu = (crudo.get(f"1|cuda|{nombre}|{perilla}") or {}).get(
                    "segundos")
                celdas = [n * gpu * epocas / 60.0 if gpu else None]
                falta_visual = False
                for redondeo in (False, True):
                    por_epoca, sin_visual = _por_epoca_cpu(
                        crudo, nombre, perilla, redondeo)
                    if (sustituto and nombre == nombre_peor
                            and perilla == perilla_peor
                            and sustituto[redondeo] is not None):
                        por_epoca = sustituto[redondeo] + (
                            crudo.get(f"2|{nombre}|{perilla}") or {}
                        ).get("completo", 0.0)
                    falta_visual = falta_visual or sin_visual
                    celdas.append(n * por_epoca * epocas / 60.0
                                  if por_epoca else None)
                print(f"  {nombre:<15}{perilla:>4}{n:>8}  "
                      + "".join(_celda_limite(v) for v in celdas)
                      + ("  *" if falta_visual else ""))
            print()


def _aviso_de_la_sobreestimacion(crudo: dict) -> None:
    """Dice de qué celdas de la columna sin redondeo no hay que fiarse, y por
    cuánto.

    El tiempo por época de una RNN tanh con T=200 no es constante a lo largo del
    entrenamiento: la corrida completa del peor caso lo midió cayendo de unos 20
    s a unos 4 entre las épocas 25 y 27, cuando los subnormales desaparecen del
    cálculo. Una columna proyectada con la mediana de seis épocas del principio
    sobreestima en todas esas celdas. En la red que tiene corrida completa la
    tabla ya usa el promedio real; en las otras dos RNN tanh con T=200 no hay
    corrida completa, así que lo que la tabla dice es un techo."""
    nombre, _, _, _, perilla = PEOR_CASO
    f = crudo.get(f"6|{nombre}|{perilla}")
    corta = _epoca_cpu(crudo, nombre, perilla, False)
    if not f or not corta:
        return
    factor = corta / (sum(f["tiempos"]) / len(f["tiempos"]))
    otras = [n for n in RNN_TANH if n != nombre]
    print(f"  OJO: en {', '.join(otras)} con T=200, la columna sin redondeo "
          f"está proyectada con la\n       mediana de seis épocas del "
          f"principio. En {nombre} eso sobreestimaba por {factor:.2f},\n"
          f"       porque el tiempo por época se derrumba a mitad del "
          f"entrenamiento; esas dos\n       celdas son un techo y no una "
          f"duración medida.")


def _celda_limite(minutos) -> str:
    if minutos is None:
        return "         —"
    return f"{minutos:>9.1f}" + ("!" if minutos > LIMITE_MINUTOS else " ")


def _sustituto_de_la_corrida(crudo: dict):
    """Si la corrida completa del punto 6 contradice la mediana de seis épocas
    del peor caso, el tiempo por época que la tabla del límite debe usar en su
    lugar. Devuelve `None` cuando no hay corrida completa o cuando las dos
    cifras concuerdan dentro del 10 %.

    El número que sustituye es el PROMEDIO por época de la corrida y no su
    mediana, porque lo que la tabla proyecta es cuánto dura la corrida entera:
    el total dividido entre las épocas es el promedio por definición. La
    distinción no es formal aquí. En la RNN tanh de 128 con T=200 el tiempo por
    época se derrumba a mitad del entrenamiento, así que la mediana cae del lado
    rápido y multiplicarla por sesenta daría menos de la mitad de lo que la
    corrida tardó de verdad."""
    nombre, _, _, _, perilla = PEOR_CASO
    sustituto, contradice = {}, False
    for redondeo in (False, True):
        f = crudo.get(f"6|{nombre}|{perilla}{'|ftz' if redondeo else ''}")
        corta = _epoca_cpu(crudo, nombre, perilla, redondeo)
        if not f:
            sustituto[redondeo] = None
            continue
        larga = sum(f["tiempos"]) / len(f["tiempos"])
        sustituto[redondeo] = larga
        if corta and abs(larga - corta) / corta > 0.10:
            contradice = True
            print(f"  AVISO: en {nombre} con T={perilla} "
                  f"{'con' if redondeo else 'sin'} redondeo, la corrida "
                  f"completa sale a {larga:.2f} s/época de promedio y la "
                  f"mediana de seis épocas da {corta:.2f} s. La tabla usa la "
                  f"de la corrida completa.")
    return sustituto if contradice else None


def tabla_parentesis(crudo: dict) -> None:
    """La tabla del punto 7: el costo de los paréntesis por módulo, frente al
    límite de tiempo de D81."""
    _tabla_por_modulo(crudo, "7|", "parentesis", "PARÉNTESIS", "L")


def tabla_manchas(crudo: dict) -> None:
    """La tabla del punto 8: lo mismo para las manchas."""
    _tabla_por_modulo(crudo, "8|", "manchas", "MANCHAS", "W")


def tabla_texto(crudo: dict) -> None:
    """La tabla del punto 9: lo mismo para el texto."""
    _tabla_por_modulo(crudo, "9|", "texto", "TEXTO", "T")


def _tabla_por_modulo(crudo: dict, prefijo: str, problema: str, nombre: str,
                      simbolo: str) -> None:
    filas = [(k, v) for k, v in crudo.items() if k.startswith(prefijo)]
    if not filas:
        return
    perilla = max(config.PERILLAS[problema])
    epocas = config.EPOCAS[problema]
    limite = LIMITE_MINUTOS * 60
    print("\n" + "=" * 86)
    print(f"{nombre} · {simbolo} = {perilla} · el enjambre de cada módulo, con "
          f"los dos hilos (§9.4)")
    print(f"  la base es la red base del problema sola, medida en la misma "
          f"corrida (D101)")
    print(f"  proyección = tiempo por época × {epocas} épocas; el límite son "
          f"{limite / 60:.1f} minutos (D81)")
    print("=" * 86)
    # La columna de la red sola no es "cuánto encarece el hilo visual", que es
    # lo que miden los puntos 1 a 4: aquí el enjambre tiene más redes que la
    # base, así que el cociente dice cuántas veces cuesta el enjambre de ese
    # módulo lo que cuesta una sola red de ese problema, medida en la misma
    # corrida (D101).
    print(f"  {'dispositivo':<12}{'módulo':<16}{'redes':>6}{'s/época':>10}"
          f"{'una sola':>10}{'veces':>8}{'proyección':>13}{'¿cabe?':>8}{'al día':>9}")
    for clave, r in sorted(filas):
        _, dispositivo, modulo = clave.split("|")
        proyeccion = r["por_epoca"] * epocas
        veces = r["por_epoca"] / r["una_red"]
        print(f"  {dispositivo:<12}{modulo:<16}{r['n_redes']:>6}"
              f"{r['por_epoca']:>10.2f}{r['una_red']:>10.2f}"
              f"{veces:>7.1f}×{proyeccion / 60:>11.1f} m"
              f"{'sí' if proyeccion < limite else 'NO':>8}"
              f"{r['al_dia']:>7.1f} s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--punto", type=int, choices=(1, 2, 3, 4, 5, 6, 7, 8, 9))
    p.add_argument("--solo-tablas", action="store_true")
    # Se lee al importar el módulo, no aquí; está declarado para que el
    # analizador no lo rechace y para que `--help` lo liste.
    p.add_argument("--redondeo", action="store_true",
                   help="redondea a cero los subnormales de float32")
    args = p.parse_args()

    crudo = cargar()
    if not args.solo_tablas:
        for numero, funcion in ((1, punto1), (2, punto2), (3, punto3),
                                (4, punto4), (5, punto5), (6, punto6),
                                (7, punto7), (8, punto8), (9, punto9)):
            if args.punto in (None, numero):
                print(f"\n── punto {numero} ──")
                funcion(crudo)
    if args.punto in (None, 1, 2, 3, 4):
        tablas(crudo)
    tabla_subnormales(crudo)
    tabla_corrida(crudo)
    tabla_limite(crudo)
    tabla_parentesis(crudo)
    tabla_manchas(crudo)
    tabla_texto(crudo)
    visualizador.detener_hilo(5)


if __name__ == "__main__":
    main()
