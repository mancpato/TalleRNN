"""verificar_redondeo.py — TalleRNN

Comprueba que el programa redondea a cero los subnormales de float32 en todos
sus hilos, que es lo que `main._redondear_subnormales` pide, y que hacerlo no
cambia lo que las redes aprenden.

Por qué hace falta un arnés y no basta mirar la pantalla. Esto no se ve: el
modo de redondeo es estado por hilo del procesador, y si no llega a uno de los
hilos lo único que pasa es que ese hilo va lento y que los tiempos de una
máquina no cuadran con los de otra. Es el caso de fallo silencioso del que
habla la regla de verificación.

Dónde está la trampa, que es la razón de ser de la primera comprobación.
`torch.set_flush_denormal` cambia el modo del hilo que lo llama y de ningún
otro; los hilos nuevos lo heredan del hilo que los creó. Así que un programa
que lo pidiera después de levantar sus hilos —o después de la primera operación
que PyTorch reparte entre sus hilos de trabajo— lo tendría puesto solo en el
hilo principal, y la cuarta parte del trabajo se redondearía. Se mide, no se
argumenta: en un tensor de 100 000 000 de componentes subnormales con cuatro
hilos de trabajo, pedido después quedan 75 000 000 sin redondear y pedido antes
quedan cero.

El control negativo de todo lo de aquí es la misma batería en un proceso que no
pide el redondeo: se lanza sola, con `--sin-redondeo`. Sin ella la prueba no
distinguiría nada, porque un cero puede salir de que el redondeo funcione o de
que la operación de prueba no diera un subnormal.

Se corre desde la raíz del repositorio, con el entorno activado:

    python experimentos/verificar_redondeo.py
"""

import subprocess
import sys
import threading
from pathlib import Path

import torch

# El redondeo, antes de importar el resto y antes de la primera operación con
# tensores, igual que en `main`. Se lee `sys.argv` a mano porque esperar al
# analizador de argumentos ya sería tarde.
REDONDEO = "--sin-redondeo" not in sys.argv
if REDONDEO:
    torch.set_flush_denormal(True)

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import config                                                    # noqa: E402
import entrenamiento                                             # noqa: E402
import modelos                                                   # noqa: E402
import sonda                                                     # noqa: E402

# Un float32 subnormal exacto y representable: 1e-40, menor que el 2^-126 que
# es el float32 normal más pequeño.
SUBNORMAL = 1e-40
MINIMO_NORMAL = 2.0 ** -126

# Las componentes del tensor con que se mira a los hilos de trabajo. Tiene que
# ser grande: con cuatro millones PyTorch hace la operación en el hilo que la
# pide y la comprobación no vería a los demás.
COMPONENTES = 100_000_000

SEMILLA = 42
EPOCAS_CONTROL = 3        # las que se comparan bit a bit
EPOCAS_TIEMPO = 5         # las de la mediana, tras una de calentamiento
# El tope del cociente del tiempo por época de T=200 sobre el de T=100 con el
# redondeo puesto, fijado antes de medir. Sin el redondeo ese cociente pasa de
# seis, porque con T=200 el gradiente se desvanece hasta los subnormales y cada
# operación con uno cuesta mucho más; con el redondeo tiene que quedarse cerca
# del dos que la secuencia del doble de larga justifica.
FACTOR_MAXIMO = 2.2


# ── 1. Una operación con resultado subnormal, en cada hilo que calcula ───────

def _da_cero_en_este_hilo() -> float:
    """Una multiplicación en float32 cuyo resultado exacto es subnormal. Con el
    redondeo tiene que dar cero exacto; sin él, 1e-40."""
    return float(torch.tensor([SUBNORMAL], dtype=torch.float32) * 1.0)


def _sin_redondear_en_los_hilos_de_trabajo() -> tuple:
    """Cuántas componentes se quedan sin redondear cuando la operación la
    reparte PyTorch entre sus hilos de trabajo, y la aceleración de todos los
    hilos frente a uno.

    La aceleración no es adorno: si la operación corriera en un solo hilo, la
    cuenta de componentes hablaría solo del hilo que la pide y la comprobación
    no diría nada de los demás."""
    import time
    grande = torch.full((COMPONENTES,), SUBNORMAL, dtype=torch.float32)
    antes = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        t0 = time.perf_counter()
        torch.mul(grande, 1.0, out=grande)
        un_hilo = time.perf_counter() - t0

        torch.set_num_threads(antes)
        grande.fill_(SUBNORMAL)
        t0 = time.perf_counter()
        torch.mul(grande, 1.0, out=grande)
        todos = time.perf_counter() - t0

        return int((grande != 0).sum()), (un_hilo / todos if todos else 0.0)
    finally:
        torch.set_num_threads(antes)
        del grande


def _en_un_hilo(nombre: str) -> float:
    """El resultado de la operación dentro de un hilo creado como el programa
    crea los suyos: `threading.Thread` lanzado desde el hilo principal.

    Se reproduce la forma de crearlos en lugar de instrumentar los hilos que
    corren, porque la pregunta es la misma y tiene una sola respuesta: el hilo
    de entrenamiento lo crea `app._arrancar_hilo` y el visual
    `visualizador.arrancar_hilo`, los dos con esta misma llamada y los dos desde
    el hilo principal, después de que `main` haya pedido el redondeo. Lo que se
    comprueba es que un hilo así hereda el modo."""
    resultado = {}
    hilo = threading.Thread(
        target=lambda: resultado.update(
            valor=_da_cero_en_este_hilo(),
            trabajo=_sin_redondear_en_los_hilos_de_trabajo()[0]),
        name=nombre, daemon=True)
    hilo.start()
    hilo.join()
    return resultado


def comprobar_hilos() -> dict:
    """La operación subnormal en los cuatro sitios donde el programa calcula."""
    sin_redondear, aceleracion = _sin_redondear_en_los_hilos_de_trabajo()
    return {
        "principal": _da_cero_en_este_hilo(),
        "trabajo_sin_redondear": sin_redondear,
        "trabajo_componentes": COMPONENTES,
        "aceleracion": aceleracion,
        "entrenamiento": _en_un_hilo("hilo-entrenamiento"),
        "visual": _en_un_hilo("hilo-visual"),
    }


# ── 2. El tiempo por época ──────────────────────────────────────────────────

def _enjambre(perilla: int, epocas: int):
    """Un enjambre del módulo Celda con la semilla fija, en la CPU, por el
    camino de la aplicación."""
    return entrenamiento.crear_enjambre("suma", perilla, config.MODULO_CELDA,
                                        SEMILLA, epocas=epocas,
                                        dispositivo=config.DISPOSITIVO_CPU)


def tiempos_alternando() -> dict:
    """Los tiempos por época de la RNN simple con T=100 y con T=200, medidos
    alternando una y otra dentro de la misma corrida, y la mediana de los
    cocientes de cada vuelta.

    Devuelve {"t100", "t200", "factor"}: las dos primeras son las medianas de
    cada perilla y están para el informe; la que es criterio es "factor".

    Por qué alternando, que es lo que D101 enseñó en
    `experimentos/costo_enjambre.py`. Esta máquina es un escritorio y el tiempo
    por época de la misma red varía casi al doble entre dos momentos según lo
    que tenga abierto. Midiendo primero las cinco épocas de T=100 y después las
    cinco de T=200, cualquier deriva de la máquina entre las dos tandas se iba
    entera al cociente: con el mismo código, el factor salió entre 1.95 y 2.38
    en seis corridas de un mismo día y el criterio, que está en 2.2, pasó en
    tres y falló en tres. Alternando, las dos medidas de cada vuelta comparten
    el momento, y lo que se compara es el cociente de cada vuelta y no el de dos
    tandas distintas.

    De una sola red y no del enjambre, porque es lo que el redondeo cambia: la
    RNN con tangente hiperbólica es la que desvanece su gradiente hasta los
    subnormales, y mezclarla con la GRU y la LSTM diluiría la diferencia que se
    quiere medir. El tiempo sale del campo que el bucle cronometra por red."""
    import statistics
    enjambres = {perilla: _enjambre(perilla, 10_000) for perilla in (100, 200)}
    for enj in enjambres.values():
        entrenamiento.avanzar_epoca(enj)      # calentamiento
    tiempos = {100: [], 200: []}
    cocientes = []
    for _ in range(EPOCAS_TIEMPO):
        vuelta = {}
        for perilla, enj in enjambres.items():
            entrenamiento.avanzar_epoca(enj)
            vuelta[perilla] = enj.redes[0].historial[-1]["segundos"]
            tiempos[perilla].append(vuelta[perilla])
        cocientes.append(vuelta[200] / vuelta[100])
    return {"t100": statistics.median(tiempos[100]),
            "t200": statistics.median(tiempos[200]),
            "factor": statistics.median(cocientes),
            "cocientes": cocientes}


# ── 3. La pérdida, que no debe cambiar ──────────────────────────────────────

def perdidas_de_control() -> list:
    """La pérdida de entrenamiento de las primeras épocas del módulo Celda con
    T=100, una por red y por época, para comparar bit a bit entre las dos
    condiciones."""
    enj = _enjambre(100, EPOCAS_CONTROL)
    salida = []
    for _ in range(EPOCAS_CONTROL):
        for cifras in entrenamiento.avanzar_epoca(enj):
            salida.append(cifras["perdida_entrenamiento"])
    return salida


# ── 4. Lo que se reporta sin ser criterio ───────────────────────────────────

def pasos_con_gt_cero() -> dict:
    """Cuántos pasos de la RNN simple dan g_t exactamente cero con T=200,
    semilla 42 y los pesos de la época cero.

    Es lo que el rosa del mapa marca (D79, y la explicación que D41 deja a
    ésta): el gradiente que llega a ese paso es cero en todas sus componentes y
    en las 64 muestras. Con el redondeo tiene que haber más, porque lo que antes
    era un subnormal diminuto ahora es cero; cuántos más es lo que se reporta."""
    enj = _enjambre(200, 10_000)
    entrada, objetivo = sonda.lote_de_sonda(enj.datos_problema, "suma")
    salida = {}
    for estado in enj.redes:
        red = sonda.reconstruir("suma", estado.red.tipo, estado.copias[0])
        gt = sonda.calcular(red, entrada, objetivo, "suma")["h"].tolist()
        salida[estado.etiqueta] = {
            "ceros": sum(1 for v in gt if v == 0.0),
            "pasos": len(gt),
            "primero_no_cero": next((t + 1 for t, v in enumerate(gt)
                                     if v != 0.0), None),
        }
    return salida


# ── La batería y su informe ─────────────────────────────────────────────────

def bateria() -> dict:
    return {
        "redondeo": REDONDEO,
        "hilos": comprobar_hilos(),
        "tiempos": tiempos_alternando(),
        "perdidas": perdidas_de_control(),
        "gt_cero": pasos_con_gt_cero(),
    }


def main() -> int:
    import json
    propia = bateria()
    if not REDONDEO:
        # Esta corrida es el control negativo que lanzó la otra: devuelve lo
        # medido por la salida estándar y no imprime informe.
        print("JSON " + json.dumps(propia))
        return 0

    hecho = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--sin-redondeo"],
        capture_output=True, text=True, cwd=RAIZ)
    linea = next((l for l in hecho.stdout.splitlines()
                  if l.startswith("JSON ")), None)
    if linea is None:
        raise RuntimeError(
            f"el control negativo no devolvió nada. Su salida de error fue:\n"
            f"{hecho.stderr[-2000:]}")
    control = json.loads(linea[5:])
    return informe(propia, control)


def informe(con: dict, sin: dict) -> int:
    print("=" * 78)
    print("EL REDONDEO DE LOS SUBNORMALES DE FLOAT32")
    print("=" * 78)
    print(f"  el float32 normal más pequeño es {MINIMO_NORMAL:.6g}; "
          f"la prueba usa {SUBNORMAL:.0e}")

    print("\n1. UNA OPERACIÓN DE RESULTADO SUBNORMAL EN CADA HILO QUE CALCULA")
    print("   hilo                             con redondeo   sin redondeo (control)")
    filas = [
        ("principal", con["hilos"]["principal"], sin["hilos"]["principal"]),
        ("entrenamiento", con["hilos"]["entrenamiento"]["valor"],
         sin["hilos"]["entrenamiento"]["valor"]),
        ("visual", con["hilos"]["visual"]["valor"],
         sin["hilos"]["visual"]["valor"]),
    ]
    bien = True
    for nombre, a, b in filas:
        ok = a == 0.0 and b != 0.0
        bien = bien and ok
        print(f"   {nombre:<30} {a:>12.6g} {b:>14.6g}   "
              f"{'✓' if ok else '✗'}")

    for etiqueta, clave in (("de trabajo, desde el principal", None),
                            ("de trabajo, desde un hilo", "entrenamiento")):
        a = (con["hilos"]["trabajo_sin_redondear"] if clave is None
             else con["hilos"][clave]["trabajo"])
        b = (sin["hilos"]["trabajo_sin_redondear"] if clave is None
             else sin["hilos"][clave]["trabajo"])
        total = con["hilos"]["trabajo_componentes"]
        ok = a == 0 and b == total
        bien = bien and ok
        print(f"   {etiqueta:<30} {a:>12} {b:>14}   "
              f"{'✓' if ok else '✗'}  (de {total}, sin redondear)")
    # La aceleración que importa es la del control, no la de la corrida con
    # redondeo: es en el control donde las componentes sobreviven, así que es
    # ahí donde hay que demostrar que el trabajo pasó por los hilos de trabajo
    # y que por tanto la cuenta de cero del otro lado dice algo de ellos. Con
    # el redondeo la multiplicación la limita la memoria y cuatro hilos no
    # ganan nada, así que su aceleración no probaría nada.
    print(f"   la operación del control se reparte entre los hilos: "
          f"{sin['hilos']['aceleracion']:.2f}x con todos frente a uno, "
          f"con {torch.get_num_threads()} hilos")

    print(f"\n2. TIEMPO POR ÉPOCA DE LA RNN SIMPLE, CPU, SEMILLA {SEMILLA}")
    print(f"   las dos perillas se miden alternando dentro de la misma "
          f"corrida, y el factor\n   es la mediana de los cocientes de las "
          f"{EPOCAS_TIEMPO} vueltas (D101)")
    factor = con["tiempos"]["factor"]
    ok_factor = factor <= FACTOR_MAXIMO
    bien = bien and ok_factor
    print(f"   con redondeo: T=100 {con['tiempos']['t100']:.3f} s, T=200 "
          f"{con['tiempos']['t200']:.3f} s, factor {factor:.2f}x "
          f"(tope {FACTOR_MAXIMO}) {'✓' if ok_factor else '✗'}")
    print("   sus cocientes vuelta a vuelta: "
          + ", ".join(f"{c:.2f}" for c in con["tiempos"]["cocientes"]))
    print(f"   sin redondeo (control): T=100 {sin['tiempos']['t100']:.3f} s, "
          f"T=200 {sin['tiempos']['t200']:.3f} s, factor "
          f"{sin['tiempos']['factor']:.2f}x")

    print(f"\n3. CONTROL: LA PÉRDIDA DE LAS PRIMERAS {EPOCAS_CONTROL} ÉPOCAS "
          f"DE CELDA CON T=100")
    iguales = con["perdidas"] == sin["perdidas"]
    bien = bien and iguales
    print(f"   {len(con['perdidas'])} valores, idénticos bit a bit: "
          f"{'sí ✓' if iguales else 'NO ✗'}")
    if not iguales:
        for a, b in zip(con["perdidas"], sin["perdidas"]):
            if a != b:
                print(f"     {a!r} contra {b!r}")

    print("\nSE REPORTA, SIN SER CRITERIO: PASOS CON g_t CERO, T=200, "
          f"SEMILLA {SEMILLA}, ÉPOCA 0")
    for etiqueta in con["gt_cero"]:
        a, b = con["gt_cero"][etiqueta], sin["gt_cero"][etiqueta]
        print(f"   {etiqueta:<12} con redondeo {a['ceros']:>3} de {a['pasos']}"
              f" (el primero que no es cero, el {a['primero_no_cero']})"
              f" | sin redondeo {b['ceros']:>3} de {b['pasos']}")

    print("\n" + "=" * 78)
    print("TODO PASA" if bien else "ALGO NO PASA")
    print("=" * 78)
    # El veredicto va también en el código de salida: un arnés que falla con
    # cero se lee como éxito en cualquier guion que lo corra.
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
