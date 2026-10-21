"""
experimentos/verificar_enjambre.py — TalleRNN
Arnés del motor del enjambre: comprueba que cada red es la base cambiada solo en
lo que su valor cambia, que las reglas de las casillas rechazan lo que no se
puede entrenar, que el mapa de gradiente no queda con huecos aunque a media
corrida se cambien la red seleccionada y la muestra, que una red que diverge se
detiene sin arrastrar a las demás, y que el tiempo por época es el de cada red.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/verificar_enjambre.py

Las cinco son de fallo silencioso. Una red generada con otros pesos entrena
igual de bien y su curva es igual de plausible; una casilla que no se rechaza
deja un enjambre que cabe o no cabe sin que nada lo diga; una fila que falta en
el mapa se ve como una franja sin pintar, que es lo mismo que se ve mientras la
sonda llega; una divergencia que contamina a las demás redes da números que
siguen pareciendo números; y un tiempo por época repartido entre las redes
escribe en cada columna un valor creíble. Cada una lleva su control negativo, y
el control es siempre un caso que tiene que fallar: otra semilla, el tope de
verdad, un paquete tirado a mano, la tasa de `config` que no revienta, o el
tiempo del enjambre repartido en partes iguales.

Lo que el arnés fuerza y la interfaz no ofrece: un tope de dispositivo más bajo
que el número de valores de Celda —ningún módulo de esta versión llega al tope,
así que sin forzarlo el rechazo por máximo no se podría probar—, una tasa de
aprendizaje absurda en una sola red, y menos épocas de las sesenta de la suma.
"""

import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app as orq
import config
import enjambre as gen
import entrenamiento
import estados
import sonda
import visualizador

SEMILLA = 42
SEMILLA_CONTROL = 777
PERILLA = 10
EPOCAS = 6

# Criterios, fijados antes de correr.
TASA_ABSURDA = 1e6
TOPE_FORZADO = 2            # por debajo de los tres valores de Celda
PLAZO_PAQUETES = 120.0      # segundos que se espera al hilo visual
PERILLA_TIEMPO = 100        # con T=10 las tres redes tardan casi lo mismo
EPOCAS_TIEMPO = 3
TOLERANCIA_TIEMPO = 0.35    # fracción en que pueden diferir dos medidas


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    marca = "ok  " if veredicto else "FALLA"
    print(f"  [{marca}] {etiqueta}{(' — ' + detalle) if detalle else ''}")
    return veredicto


def _iguales(uno: torch.Tensor, otro: torch.Tensor) -> bool:
    """Bit a bit, no "parecidos": `torch.equal` compara forma y valores
    exactos."""
    return bool(torch.equal(uno, otro))


# ── 1. Cada red es la base cambiada solo en su valor ─────────────────────────

def verificar_generacion() -> bool:
    """La RNN simple del enjambre es la base, y la GRU y la LSTM llevan la capa
    de salida de la base (D85, D88).

    Las dos rutas son distintas: `enjambre.pesos_de_la_base` siembra y construye
    una RNN simple por su cuenta, y `crear_enjambre` carga los datos, construye
    las tres redes y las mueve al dispositivo. Que las dos den el mismo punto de
    partida es lo que hace de la RNN simple la base de verdad y no una red
    parecida."""
    print("\nGeneración: cada red es la base cambiada solo en su valor")
    base = gen.pesos_de_la_base("suma", SEMILLA)
    otra_base = gen.pesos_de_la_base("suma", SEMILLA_CONTROL)
    enj = entrenamiento.crear_enjambre("suma", PERILLA, config.MODULO_CELDA,
                                       SEMILLA,
                                       dispositivo=config.DISPOSITIVO_CPU)
    por_etiqueta = {e.etiqueta: e for e in enj.redes}

    rnn = por_etiqueta["RNN simple"].red.state_dict()
    bien = _linea(
        "la RNN simple del enjambre es bit a bit la base",
        set(rnn) == set(base) and all(_iguales(rnn[n], base[n]) for n in base),
        f"{len(base)} tensores")
    bien &= _linea(
        "control negativo: con otra semilla la base no coincide",
        any(not _iguales(rnn[n], otra_base[n]) for n in base),
        f"semilla de control {SEMILLA_CONTROL}")

    for etiqueta in ("GRU", "LSTM"):
        pesos = por_etiqueta[etiqueta].red.state_dict()
        bien &= _linea(
            f"la capa de salida de la {etiqueta} es bit a bit la de la base",
            all(_iguales(pesos[n], base[n])
                for n in base if n.startswith("salida.")),
            ", ".join(n for n in base if n.startswith("salida.")))
        bien &= _linea(
            f"control negativo: con otra semilla la salida de la {etiqueta} no "
            f"coincide",
            any(not _iguales(pesos[n], otra_base[n])
                for n in base if n.startswith("salida.")))

    # Y la parte que SÍ cambia tiene que cambiar: si la capa recurrente de la
    # GRU fuera igual a la de la base, el módulo no compararía nada.
    gru = por_etiqueta["GRU"].red.recurrente.weight_hh_l0
    bien &= _linea(
        "la capa recurrente de la GRU no es la de la base",
        gru.shape != base["recurrente.weight_hh_l0"].shape,
        f"{tuple(gru.shape)} contra "
        f"{tuple(base['recurrente.weight_hh_l0'].shape)}")

    # Los pesos de una red no dependen de cuántas casillas haya marcadas: se
    # siembra antes de construir cada una. Sin esto, desmarcar la GRU movería
    # los pesos iniciales de la LSTM y el alumno vería cambiar una red que no
    # tocó.
    sin_gru = entrenamiento.crear_enjambre(
        "suma", PERILLA, config.MODULO_CELDA, SEMILLA,
        seleccion=(True, False, True), dispositivo=config.DISPOSITIVO_CPU)
    lstm_sola = sin_gru.redes[1].red.state_dict()
    lstm_con_gru = por_etiqueta["LSTM"].red.state_dict()
    bien &= _linea(
        "la LSTM es la misma con la GRU marcada y sin ella",
        all(_iguales(lstm_sola[n], lstm_con_gru[n]) for n in lstm_sola),
        f"índices {[e.indice for e in sin_gru.redes]}, variantes "
        f"{[e.variante for e in sin_gru.redes]}")

    # En el texto se copia además la incrustación (D88).
    texto = entrenamiento.crear_enjambre(
        "texto", config.PERILLAS["texto"][0], config.MODULO_CELDA, SEMILLA,
        dispositivo=config.DISPOSITIVO_CPU)
    vocabulario = len(texto.datos_problema.vocabulario)
    base_texto = gen.pesos_de_la_base("texto", SEMILLA, vocabulario)
    bien &= _linea(
        "en el texto, la incrustación de la LSTM es la de la base",
        all(_iguales(texto.redes[2].red.state_dict()[n], base_texto[n])
            for n in base_texto if n.startswith("incrustacion.")),
        f"vocabulario de {vocabulario} símbolos")
    return bien


# ── 2. Las reglas de las casillas ────────────────────────────────────────────

def verificar_casillas() -> bool:
    """Las reglas viven en el motor y rechazan con un aviso lo que no se puede
    entrenar: menos de dos redes y más del tope del dispositivo.

    El tope se fuerza porque Celda no llega a él: con tres valores y un tope de
    cuatro en la CPU, el rechazo por máximo no se podría probar nunca. El
    control negativo de cada regla es el caso de al lado: con el tope de verdad,
    el mismo clic se acepta."""
    print("\nCasillas: mínimo dos redes y máximo el tope del dispositivo")
    modulo = config.MODULO_CELDA
    cpu = config.DISPOSITIVO_CPU
    bien = _linea(
        "las tres marcadas se aceptan",
        gen.problema_seleccion(modulo, (True, True, True), cpu) == "",
        f"tope de la CPU: {config.tope_enjambre(cpu)}")
    bien &= _linea(
        "dejar una sola marcada se rechaza por mínimo",
        gen.problema_seleccion(modulo, (True, False, False), cpu) == "minimo")
    bien &= _linea(
        "ninguna marcada se rechaza por mínimo",
        gen.problema_seleccion(modulo, (False, False, False), cpu) == "minimo")

    antes = config.TOPE_ENJAMBRE_CPU
    try:
        config.TOPE_ENJAMBRE_CPU = TOPE_FORZADO
        bien &= _linea(
            f"con el tope forzado a {TOPE_FORZADO}, las tres se rechazan por "
            f"máximo",
            gen.problema_seleccion(modulo, (True, True, True), cpu)
            == "maximo")
        bien &= _linea(
            f"con el tope forzado a {TOPE_FORZADO}, dos se aceptan",
            gen.problema_seleccion(modulo, (True, True, False), cpu) == "")
    finally:
        config.TOPE_ENJAMBRE_CPU = antes
    bien &= _linea(
        "control negativo: con el tope de verdad, las tres se aceptan",
        gen.problema_seleccion(modulo, (True, True, True), cpu) == "")

    # Una selección mal formada es un fallo de programa y lanza.
    for mala in ((True, True), (True, True, 1), [True, True, True]):
        try:
            gen.problema_seleccion(modulo, mala, cpu)
            bien &= _linea(f"una selección mal formada lanza: {mala!r}", False,
                           "no lanzó")
        except RuntimeError:
            bien &= _linea(f"una selección mal formada lanza: {mala!r}", True)

    # Y generar con una selección rechazada también lanza: la interfaz la filtra
    # antes, así que llegar ahí es un fallo de programa.
    try:
        gen.generar("suma", modulo, SEMILLA, (True, False, False), cpu)
        bien &= _linea("generar con una selección rechazada lanza", False,
                       "no lanzó")
    except RuntimeError:
        bien &= _linea("generar con una selección rechazada lanza", True)
    return bien


def verificar_casillas_en_el_motor() -> bool:
    """El clic en una casilla, por la función del motor: la que deja menos de
    dos se rechaza con su aviso y no cambia la selección, y la que pasa del tope
    forzado también."""
    print("\nCasillas: el clic en el motor avisa y no cambia nada")
    _arrancar_motor()
    bien = True
    try:
        inicial = orq.motor.seleccion[config.MODULO_CELDA]
        bien &= _linea("el enjambre nace con las tres marcadas",
                       inicial == (True, True, True), f"{inicial}")

        cambio = orq.fijar_casilla(2, False)
        bien &= _linea("desmarcar la LSTM se acepta y deja dos redes",
                       cambio and len(orq.motor.enjambre.redes) == 2,
                       f"{orq.motor.seleccion[config.MODULO_CELDA]}, "
                       f"{[e.etiqueta for e in orq.motor.enjambre.redes]}")

        estados.app.aviso_texto = ""
        cambio = orq.fijar_casilla(1, False)
        bien &= _linea(
            "desmarcar la segunda se rechaza por mínimo, con aviso",
            not cambio and estados.app.aviso_texto == estados.MSG_MINIMO_REDES
            and len(orq.motor.enjambre.redes) == 2,
            f"aviso {estados.app.aviso_texto!r}")

        orq.fijar_casilla(2, True)
        antes = config.TOPE_ENJAMBRE_CPU
        try:
            config.TOPE_ENJAMBRE_CPU = TOPE_FORZADO
            orq.fijar_casilla(2, False)
            estados.app.aviso_texto = ""
            cambio = orq.fijar_casilla(2, True)
            bien &= _linea(
                f"con el tope forzado a {TOPE_FORZADO}, marcar la tercera se "
                f"rechaza, con aviso",
                not cambio
                and estados.app.aviso_texto.startswith("Máximo")
                and len(orq.motor.enjambre.redes) == 2,
                f"aviso {estados.app.aviso_texto!r}")
        finally:
            config.TOPE_ENJAMBRE_CPU = antes

        estados.app.aviso_texto = ""
        cambio = orq.fijar_casilla(2, True)
        bien &= _linea(
            "control negativo: con el tope de verdad, el mismo clic se acepta",
            cambio and len(orq.motor.enjambre.redes) == 3,
            f"{[e.etiqueta for e in orq.motor.enjambre.redes]}")

        # La red seleccionada vuelve a ser la base al regenerar (spec §8.7).
        bien &= _linea("tras regenerar, la seleccionada es la base",
                       orq.motor.seleccionada
                       == gen.indice_de_la_base(config.MODULO_CELDA,
                                                orq.motor.enjambre.seleccion),
                       f"índice {orq.motor.seleccionada}, "
                       f"{orq.etiqueta_seleccionada()}")
    finally:
        _parar_motor()
    return bien


# ── 3. El mapa no queda con huecos ───────────────────────────────────────────

def _arrancar_motor(perilla: int = PERILLA, epocas: int = EPOCAS) -> None:
    """Deja el motor con un enjambre cargado en la CPU y el hilo visual vivo.

    Las épocas se bajan de las sesenta de la suma, que es lo que el arnés fuerza
    y la interfaz no ofrece: lo que se comprueba aquí no depende de cuántas
    sean, y sesenta épocas por tres redes son varios minutos por caso."""
    config.EPOCAS["suma"] = epocas
    orq.motor.dispositivo = config.DISPOSITIVO_CPU
    orq.motor.perilla = perilla
    orq.motor.seleccion = {m: gen.seleccion_defecto(m, config.DISPOSITIVO_CPU)
                           for m in config.MODULOS}
    visualizador.arrancar_hilo()
    orq.cargar_enjambre()


def _parar_motor() -> None:
    orq._detener_hilo()
    estados.reiniciar()


def _bombear(segundos: float = 0.0) -> None:
    """Lo que el bucle de dibujo hace en cada fotograma: drenar las dos colas.
    Con `segundos` se queda haciéndolo ese rato."""
    limite = time.perf_counter() + segundos
    while True:
        orq.procesar_eventos()
        orq.procesar_paquetes()
        if time.perf_counter() >= limite:
            return
        time.sleep(0.01)


def _esperar_al_hilo_visual(epocas: int) -> bool:
    """Espera a que lleguen las filas de todas las épocas, hasta el plazo."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < PLAZO_PAQUETES:
        _bombear(0.05)
        if len(orq.motor.filas_sonda) > epocas:
            return True
    return False


def _huecos(epocas: int) -> dict:
    """Qué épocas le faltan a cada red en el mapa, de la cero a la última.

    Una red que divergió no tiene fila de la época en que divergió ni de las
    siguientes, y eso no es un hueco: es donde su mapa se acaba. Lo que se busca
    es un agujero ANTES de ese final."""
    faltan = {}
    for estado in orq.motor.enjambre.redes:
        suyas = sorted(epoca for epoca, filas in orq.motor.filas_sonda.items()
                       if any(r.indice == estado.indice and r.sonda is not None
                              for r in filas))
        ultima = max(suyas) if suyas else -1
        faltan[estado.etiqueta] = [e for e in range(ultima + 1)
                                   if e not in suyas]
    return faltan


def verificar_filas_del_mapa() -> bool:
    """Al terminar una corrida, cada red tiene una fila por época, de la cero a
    la última y sin huecos, aunque a media corrida se cambien la red
    seleccionada y la muestra.

    Cambiarlas vuelve a pedir la época actual, así que el hilo visual atiende
    peticiones de más; lo que se comprueba es que ninguna de las que llevan fila
    se pierde por el camino. El control negativo es tirar un paquete a mano: la
    comprobación tiene que verlo."""
    print("\nEl mapa: una fila por época y por red, sin huecos")
    _arrancar_motor()
    bien = True
    try:
        orq.iniciar()
        cambiado = False
        while not estados.en_estado(estados.TERMINADO):
            _bombear(0.05)
            if not cambiado and estados.app.epoca >= 2:
                # A media corrida: otra red seleccionada y otra muestra.
                orq.fijar_seleccionada(2)
                orq.fijar_muestra(orq.motor.muestra + 3)
                cambiado = True
        bien &= _linea("la corrida llega a terminada", cambiado,
                       f"época {estados.app.epoca}")
        bien &= _linea("el hilo visual entrega todas las filas",
                       _esperar_al_hilo_visual(EPOCAS),
                       f"{len(orq.motor.filas_sonda)} filas de {EPOCAS + 1}")

        faltan = _huecos(EPOCAS)
        bien &= _linea("ninguna red tiene huecos",
                       not any(faltan.values()),
                       f"filas por red: " + ", ".join(
                           f"{k}: {EPOCAS + 1 - len(v)}" for k, v in
                           faltan.items()))
        bien &= _linea(
            "están todas las épocas, de la cero a la última",
            sorted(orq.motor.filas_sonda) == list(range(EPOCAS + 1)),
            f"{sorted(orq.motor.filas_sonda)}")

        # Control negativo: si se tira la fila de una época, la comprobación
        # tiene que encontrar el hueco. Sin esto, un `_huecos` que devolviera
        # siempre vacío pasaría.
        del orq.motor.filas_sonda[2]
        faltan = _huecos(EPOCAS)
        bien &= _linea("control negativo: tirar la fila de la época 2 se ve",
                       all(v == [2] for v in faltan.values()),
                       f"{faltan}")
    finally:
        _parar_motor()
    return bien


# ── 4. La red seleccionada se ve sin esperar a la época siguiente ────────────

def verificar_cambio_de_seleccionada() -> bool:
    """Cambiar la red seleccionada pide la época actual, así que su detalle
    llega sin esperar a la época siguiente.

    El control negativo es el estado de antes del cambio: el paquete que había
    traía el detalle de la otra red. Si el detalle no cambiara, la pantalla
    seguiría enseñando la red anterior con el nombre de la nueva."""
    print("\nLa red seleccionada: su detalle llega sin esperar otra época")
    _arrancar_motor()
    bien = True
    try:
        bien &= _linea("al abrir, la seleccionada es la base",
                       orq.motor.seleccionada == 0,
                       f"{orq.etiqueta_seleccionada()}")
        _esperar_al_hilo_visual(0)
        antes = orq.detalle_vigente()
        bien &= _linea("el detalle que hay es el de la base",
                       antes is not None and antes.indice == 0,
                       f"{antes.etiqueta if antes else None}")

        epoca_antes = max(orq.motor.filas_sonda, default=0)
        orq.fijar_seleccionada(2)
        t0 = time.perf_counter()
        while (time.perf_counter() - t0 < PLAZO_PAQUETES
               and (orq.detalle_vigente() is None
                    or orq.detalle_vigente().indice != 2)):
            _bombear(0.02)
        ahora = orq.detalle_vigente()
        bien &= _linea(
            "tras cambiarla, llega el detalle de la nueva sin avanzar de época",
            ahora is not None and ahora.indice == 2
            and max(orq.motor.filas_sonda, default=0) == epoca_antes,
            f"{ahora.etiqueta if ahora else None}, época "
            f"{max(orq.motor.filas_sonda, default=0)} en "
            f"{time.perf_counter() - t0:.2f} s")
        bien &= _linea(
            "y trae lo que es de esa red: compuertas y sin espectro",
            ahora is not None and bool(ahora.compuertas)
            and ahora.espectro is None,
            f"compuertas {list(ahora.compuertas or {})}, espectro "
            f"{ahora.espectro is not None}")
        bien &= _linea(
            "control negativo: el detalle de antes era el de la base, sin "
            "compuertas y con espectro",
            not antes.compuertas and antes.espectro is not None)
    finally:
        _parar_motor()
    return bien


# ── 5. Una red que diverge no arrastra a las demás ───────────────────────────

def verificar_divergencia_en_el_motor() -> bool:
    """Una red forzada a diverger se detiene, el motor la marca con su época y
    su motivo, su mapa se queda en su última época válida y las demás llegan al
    final.

    El control negativo es la misma corrida sin forzar nada: ahí no debe
    marcarse ninguna."""
    print("\nDivergencia: la red que revienta se marca y las demás siguen")
    _arrancar_motor()
    bien = True
    try:
        estado = orq.motor.enjambre.redes[0]
        estado.optimizador = torch.optim.Adam(estado.red.parameters(),
                                              lr=TASA_ABSURDA)
        orq.iniciar()
        while not estados.en_estado(estados.TERMINADO):
            _bombear(0.05)
        _esperar_al_hilo_visual(EPOCAS)

        bien &= _linea(
            "el motor marca la red con su época y su motivo",
            0 in orq.motor.divergencias,
            f"{orq.motor.divergencias}")
        bien &= _linea(
            "las demás terminan sus épocas",
            all(len(orq.motor.series[i]) == EPOCAS for i in (1, 2)),
            ", ".join(f"{orq.motor.etiquetas[i]}: "
                      f"{len(orq.motor.series[i])} épocas" for i in (1, 2)))

        faltan = _huecos(EPOCAS)
        suyas = [e for e, filas in orq.motor.filas_sonda.items()
                 if any(r.indice == 0 and r.sonda is not None for r in filas)]
        bien &= _linea(
            "el mapa de la divergida acaba antes y no tiene huecos",
            not faltan[orq.motor.etiquetas[0]] and max(suyas) < EPOCAS,
            f"llega a la época {max(suyas)} de {EPOCAS}")
        fila = next(f for f in orq.resumen_redes() if f["divergio"])
        bien &= _linea("el resumen la da por divergida, con su motivo",
                       bool(fila["motivo"]), f"{fila['motivo']!r}")
    finally:
        _parar_motor()

    _arrancar_motor()
    try:
        orq.iniciar()
        while not estados.en_estado(estados.TERMINADO):
            _bombear(0.05)
        bien &= _linea(
            "control negativo: sin forzar nada, no diverge ninguna",
            not orq.motor.divergencias, f"{orq.motor.divergencias}")
    finally:
        _parar_motor()
    return bien


# ── 6. El tiempo por época es el de cada red ─────────────────────────────────

def _tiempos_de_una(indice: int, perilla: int) -> float:
    """La mediana del tiempo por época de UNA red entrenada sola, por la ruta
    del arnés: es la segunda medición, independiente de la que el enjambre
    reporta."""
    # El mínimo son dos redes, así que se marca también la base y se deja
    # terminada: lo que se mide es la otra. Con la base misma, la segunda
    # marcada es la GRU y es la que se queda quieta.
    acompanante = 1 if indice == 0 else 0
    seleccion = tuple(i in (indice, acompanante) for i in range(3))
    enj = entrenamiento.crear_enjambre("suma", perilla, config.MODULO_CELDA,
                                       SEMILLA, seleccion=seleccion,
                                       epocas=EPOCAS_TIEMPO + 1,
                                       dispositivo=config.DISPOSITIVO_CPU)
    sola = [e for e in enj.redes if e.variante == indice][0]
    for otra in enj.redes:
        if otra is not sola:
            otra.estado = config.ESTADO_TERMINADA
    entrenamiento.avanzar_epoca(enj)        # calentamiento
    tiempos = []
    for _ in range(EPOCAS_TIEMPO):
        sola.estado = config.ESTADO_ACTIVA
        entrenamiento.avanzar_epoca(enj)
        tiempos.append(sola.historial[-1]["segundos"])
    return statistics.median(tiempos)


def verificar_tiempo_por_red() -> bool:
    """El tiempo que el resumen da de cada red es el de esa red y no el del
    enjambre repartido.

    Las dos rutas son distintas: una es el enjambre entrenando sus tres redes en
    la misma época, de donde sale lo que el panel escribe; la otra es cada red
    entrenada sola, con las demás marcadas como terminadas. Tienen que coincidir
    dentro de la tolerancia.

    El control negativo es el reparto en partes iguales, que es lo que el panel
    escribía antes (D71): el total de la época dividido entre tres tiene que
    quedar FUERA de la tolerancia en alguna red. Si cayera dentro en todas, esta
    prueba no distinguiría las dos formas de contar."""
    print(f"\nEl tiempo por época, por red (T={PERILLA_TIEMPO}, CPU)")
    enj = entrenamiento.crear_enjambre("suma", PERILLA_TIEMPO,
                                       config.MODULO_CELDA, SEMILLA,
                                       epocas=EPOCAS_TIEMPO + 1,
                                       dispositivo=config.DISPOSITIVO_CPU)
    entrenamiento.avanzar_epoca(enj)        # calentamiento
    for _ in range(EPOCAS_TIEMPO):
        entrenamiento.avanzar_epoca(enj)
    del_enjambre = {e.etiqueta: statistics.median(
        c["segundos"] for c in e.historial[1:]) for e in enj.redes}
    total = sum(del_enjambre.values())
    repartido = total / len(del_enjambre)

    bien = True
    fuera_el_reparto = False
    for estado in enj.redes:
        solo = _tiempos_de_una(estado.variante, PERILLA_TIEMPO)
        suyo = del_enjambre[estado.etiqueta]
        cerca = abs(suyo - solo) / solo <= TOLERANCIA_TIEMPO
        bien &= _linea(
            f"{estado.etiqueta}: lo que da el enjambre es lo que tarda sola",
            cerca, f"{suyo:.3f} s en el enjambre, {solo:.3f} s sola")
        if abs(repartido - solo) / solo > TOLERANCIA_TIEMPO:
            fuera_el_reparto = True

    bien &= _linea(
        "los tiempos de las tres redes no son el mismo número",
        len({round(v, 3) for v in del_enjambre.values()}) > 1,
        ", ".join(f"{k}: {v:.3f} s" for k, v in del_enjambre.items()))
    bien &= _linea(
        "control negativo: el reparto en partes iguales no cuadra",
        fuera_el_reparto,
        f"el total de la época es {total:.3f} s y repartido da "
        f"{repartido:.3f} s en las tres")
    return bien


def main() -> int:
    epocas_antes = config.EPOCAS["suma"]
    print("=" * 72)
    print("verificar_enjambre.py — el motor del enjambre")
    print("=" * 72)
    try:
        bien = verificar_generacion()
        bien &= verificar_casillas()
        bien &= verificar_casillas_en_el_motor()
        bien &= verificar_filas_del_mapa()
        bien &= verificar_cambio_de_seleccionada()
        bien &= verificar_divergencia_en_el_motor()
        bien &= verificar_tiempo_por_red()
    finally:
        config.EPOCAS["suma"] = epocas_antes
        visualizador.detener_hilo(config.TIMEOUT_JOIN_VISUAL_S)
    print("\n" + "=" * 72)
    print("ENJAMBRE: " + ("todo pasa" if bien else "HAY FALLAS"))
    print("=" * 72)
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
