"""receta_irnn.py — arnés de medición para TalleRNN

La receta IRNN cambia cuatro cosas a la vez respecto a la RNN simple: ReLU en
lugar de tanh, matriz recurrente igual a la identidad, los dos sesgos de la capa
recurrente en cero y los pesos de entrada de una gaussiana de desviación 0.001
(D10). Este arnés la desarma y entrena en la suma una sola red por corrida, en
nueve configuraciones, para ver cuál de esas partes hace el trabajo.

Es un arnés de medición para decidir un diseño, no de verificación: no tiene
criterio de aprobado sobre lo que se mide, y lo que se decida con las tablas lo
deciden Miguel y Claude web. Lo único que aquí sí tiene criterio es la
construcción de las nueve redes y los dos controles de la corrida, porque sin
ellos las tablas no dirían de qué red son.

La base de la que todo parte: RNN simple de 64 unidades, una capa, pesos por
omisión de PyTorch, Adam con tasa 1e-3, sin recorte, 60 épocas. Cada
configuración es una copia de esa base construida con la semilla, cambiada solo
en lo que dice su fila:

      #  activación  matriz recurrente  sesgos y entrada
      1  tanh        por omisión        por omisión       (la base)
      2  tanh        identidad          por omisión
      3  tanh        ortogonal          por omisión
      4  tanh        por omisión        ceros y pequeña
      5  tanh        identidad          ceros y pequeña
      6  ReLU        por omisión        por omisión
      7  ReLU        identidad          por omisión
      8  ReLU        por omisión        ceros y pequeña
      9  ReLU        identidad          ceros y pequeña  (la receta IRNN)

Cómo se construye cada una, que es lo que hay que mirar al leerlo. La red se
construye con `modelos.construir` del tipo que le toca por su activación —el
tipo IRNN es la misma capa con ReLU—, se le carga encima el estado de la base
para borrar cualquier inicialización que ese tipo traiga, y solo entonces se
aplica la fila. Así "lo que su fila no toca es bit a bit igual a la base" es
cierto por construcción y no por suerte, y la configuración 9 reproduce la
receta IRNN de hoy salvo en el orden en que consume el azar. Lo que la fila
cambia sale de un generador propio derivado de (semilla, T, número de
configuración), así que la ortogonal y la gaussiana estrecha se repiten.

Las corridas usan el código de entrenamiento de la aplicación
—`entrenamiento.crear_par` y `entrenamiento.avanzar_epoca`— con el módulo
Celda, que es Adam sin recorte. Lo que el arnés fuerza son dos condiciones que
la interfaz no ofrece, como hace `experimentos/barrido_suma.py` (D47): la red
de la configuración en lugar de la RNN simple del par, y la LSTM del par
marcada como terminada para no entrenar una red que no se va a mirar. Los
datos, la línea base y la permutación de cada época siguen siendo los de
`crear_par`, así que las nueve configuraciones de un (T, semilla) ven las
mismas muestras en el mismo orden.

La sonda y el estado van en la CPU aunque el entrenamiento vaya en la GPU, como
en el programa (D19), y el factor por paso sale del ajuste de log10 g_t contra t
con la norma en doble precisión (D44, D79) sobre el lote de sonda (D14).

Se corre desde la raíz del repositorio, con el entorno activado:

    python experimentos/receta_irnn.py
    python experimentos/receta_irnn.py --dispositivo cpu
    python experimentos/receta_irnn.py --solo-tablas

Lo crudo se guarda en `resultados/receta_irnn.json` a medida que sale y una
corrida nueva se salta los casos que ya están: las 135 corridas pasan de media
hora y una interrupción no debería tirar lo hecho. Las tablas se escriben en
`resultados/receta_irnn.txt` y en la consola. Ese directorio va al `.gitignore`
porque es regenerable (D47).
"""

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn


def _pedir_redondeo() -> bool:
    """Pide que las operaciones en float32 redondeen a cero los subnormales, y
    devuelve si PyTorch lo aceptó.

    Por qué se llama aquí, al importar el módulo, y no en `main`.
    `torch.set_flush_denormal` cambia el modo de redondeo del hilo que lo llama
    y de ningún otro, y los hilos de trabajo de PyTorch heredan el modo del hilo
    que los creó, así que pedirlo cuando el grupo de hilos ya existe deja sin
    redondear la mayor parte del trabajo. El programa lo pide en `main` antes de
    la primera operación con tensores y antes de levantar ningún hilo (D82); un
    módulo que se importa no tiene más sitio equivalente que su propio cuerpo,
    antes de que ninguna otra línea toque un tensor."""
    return bool(torch.set_flush_denormal(True))


REDONDEO_ACEPTADO = _pedir_redondeo()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import datos
import entrenamiento
import inspeccion
import modelos
import sonda
import visual

RUTA_RESULTADOS = Path(__file__).resolve().parent / "resultados"
RUTA_CRUDO = RUTA_RESULTADOS / "receta_irnn.json"
RUTA_TABLAS = RUTA_RESULTADOS / "receta_irnn.txt"

PROBLEMA = "suma"
PERILLAS = (10, 100, 200)
SEMILLAS = (0, 1, 42, 556, 6226)

# Umbral de saturación del estado oculto de una tanh. 0.95 está donde la
# derivada de la tanh ya vale 0.0975, la décima parte de la que tiene en el
# origen: una unidad ahí deja pasar hacia atrás la décima parte de la señal que
# dejaría pasar una unidad en reposo. Es la cifra que dice si una configuración
# arranca con las unidades pegadas a los extremos.
UMBRAL_SATURACION = 0.95

# La desviación de los pesos de entrada se comprueba contra 0.001 con esta
# tolerancia relativa, fijada antes de medir. Los pesos de entrada de la suma
# son 64 × 2 = 128 números, y la desviación muestral de 128 normales tiene un
# error relativo típico de 1/sqrt(2 × 127) = 6.3 %, así que un cuarto deja
# holgura de sobra sin dejar pasar la desviación por omisión, que es 0.073 y
# está setenta veces más arriba.
TOLERANCIA_DESVIACION = 0.25

# Lo que la ortogonal tiene que cumplir: el mayor valor absoluto de Q^T Q - I.
# En precisión sencilla el propio redondeo deja unos 5e-7, así que el umbral no
# puede ser más estrecho que esto; la matriz por omisión da 0.74 y queda fuera
# con cuatro órdenes de magnitud de margen.
TOLERANCIA_ORTOGONAL = 1e-6

# Los valores de las dos columnas que distinguen las nueve configuraciones.
MATRIZ_OMISION = "por omisión"
MATRIZ_IDENTIDAD = "identidad"
MATRIZ_ORTOGONAL = "ortogonal"
ENTRADA_OMISION = "por omisión"
ENTRADA_PEQUENA = "ceros y pequeña"

# Los nombres del estado de la red que cada cosa de la fila cambia. Son las
# claves del `state_dict`, y de aquí sale qué tiene que quedar bit a bit igual
# a la base en cada configuración.
NOMBRE_MATRIZ = "recurrente.weight_hh_l0"
NOMBRES_ENTRADA = ("recurrente.weight_ih_l0", "recurrente.bias_ih_l0",
                   "recurrente.bias_hh_l0")


@dataclass(frozen=True)
class Receta:
    """Una de las nueve configuraciones: su número, su activación y lo que su
    fila cambia respecto a la base."""
    numero: int
    activacion: str
    matriz: str
    entrada: str

    @property
    def tipo(self) -> str:
        """El tipo de celda con que se construye la capa. El tipo IRNN de
        `modelos` no es otra arquitectura: es la misma capa recurrente con ReLU
        en lugar de tanh, y la inicialización que trae se borra al cargarle el
        estado de la base."""
        return (modelos.TIPO_IRNN if self.activacion == "ReLU"
                else modelos.TIPO_RNN)

    @property
    def tocados(self) -> tuple:
        """Los tensores que esta fila cambia. Todos los demás tienen que quedar
        bit a bit iguales a los de la base."""
        nombres = []
        if self.matriz != MATRIZ_OMISION:
            nombres.append(NOMBRE_MATRIZ)
        if self.entrada != ENTRADA_OMISION:
            nombres.extend(NOMBRES_ENTRADA)
        return tuple(nombres)

    @property
    def etiqueta(self) -> str:
        return f"{self.activacion} · {self.matriz} · {self.entrada}"


RECETAS = (
    Receta(1, "tanh", MATRIZ_OMISION,   ENTRADA_OMISION),
    Receta(2, "tanh", MATRIZ_IDENTIDAD, ENTRADA_OMISION),
    Receta(3, "tanh", MATRIZ_ORTOGONAL, ENTRADA_OMISION),
    Receta(4, "tanh", MATRIZ_OMISION,   ENTRADA_PEQUENA),
    Receta(5, "tanh", MATRIZ_IDENTIDAD, ENTRADA_PEQUENA),
    Receta(6, "ReLU", MATRIZ_OMISION,   ENTRADA_OMISION),
    Receta(7, "ReLU", MATRIZ_IDENTIDAD, ENTRADA_OMISION),
    Receta(8, "ReLU", MATRIZ_OMISION,   ENTRADA_PEQUENA),
    Receta(9, "ReLU", MATRIZ_IDENTIDAD, ENTRADA_PEQUENA),
)


# ── Lo crudo, que sobrevive a una interrupción ───────────────────────────────

def cargar_crudo() -> dict:
    return json.loads(RUTA_CRUDO.read_text()) if RUTA_CRUDO.exists() else {}


def guardar_crudo(crudo: dict) -> None:
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_CRUDO.write_text(json.dumps(crudo, indent=1, ensure_ascii=False))


# ── Construir las nueve redes ───────────────────────────────────────────────

def pesos_base(semilla: int) -> dict:
    """El estado de la base: la RNN simple de 64 unidades construida tras
    sembrar la semilla, que es lo primero que `entrenamiento.crear_par`
    construye en el módulo Celda.

    Es una ruta de construcción independiente de la del par: aquí se siembra y
    se construye, allí se cargan además los datos y se construye después la
    LSTM. Que las dos dan el mismo punto de partida lo comprueba
    `comprobar_construccion`, y es lo que hace de la configuración 1 la base de
    verdad y no una red parecida."""
    torch.manual_seed(semilla)
    red = modelos.construir(PROBLEMA, modelos.TIPO_RNN)
    return {nombre: tensor.detach().clone()
            for nombre, tensor in red.state_dict().items()}


def aplicar(red: modelos.RedRecurrente, receta: Receta,
            g: torch.Generator) -> None:
    """Cambia en la red lo que la fila de la receta dice, y nada más.

    La identidad se escribe con `torch.eye` y los sesgos con `zero_`, así que
    son exactos; la ortogonal y la gaussiana estrecha salen del generador que se
    le pasa, para que la configuración se repita con la misma semilla y la misma
    T. La desviación de la gaussiana es la misma constante que usa la IRNN del
    programa (D10)."""
    capa = red.recurrente
    with torch.no_grad():
        if receta.matriz == MATRIZ_IDENTIDAD:
            capa.weight_hh_l0.copy_(torch.eye(
                red.unidades, dtype=capa.weight_hh_l0.dtype))
        elif receta.matriz == MATRIZ_ORTOGONAL:
            nn.init.orthogonal_(capa.weight_hh_l0, generator=g)
        elif receta.matriz != MATRIZ_OMISION:
            raise RuntimeError(f"matriz recurrente desconocida: {receta.matriz!r}")

        if receta.entrada == ENTRADA_PEQUENA:
            capa.bias_ih_l0.zero_()
            capa.bias_hh_l0.zero_()
            capa.weight_ih_l0.normal_(
                0.0, config.DESVIACION_ENTRADA_IRNN, generator=g)
        elif receta.entrada != ENTRADA_OMISION:
            raise RuntimeError(f"entrada desconocida: {receta.entrada!r}")


def construir_receta(receta: Receta, semilla: int, perilla: int,
                     dispositivo: str) -> modelos.RedRecurrente:
    """La red de una configuración, ya en su dispositivo: la base con lo que su
    fila cambia.

    Se construye en la CPU y se mueve después, como hace `crear_par`, para que
    los pesos iniciales sean los mismos en los dos dispositivos."""
    red = modelos.construir(PROBLEMA, receta.tipo)
    red.load_state_dict(pesos_base(semilla))
    aplicar(red, receta, datos.generador(semilla, perilla,
                                         f"receta/{receta.numero}"))
    return red.to(dispositivo)


def par_de_una_red(receta: Receta, perilla: int, semilla: int, epocas: int,
                   dispositivo: str):
    """El par del módulo Celda con su RNN simple sustituida por la red de la
    configuración y su LSTM marcada como terminada.

    Lo que queda entrena exactamente como entrenaría en el programa: mismos
    datos, misma permutación por época, Adam con la tasa de `config` y sin
    recorte. La copia de la época cero se rehace, porque `crear_par` guardó la
    de la red que se acaba de sustituir."""
    par = entrenamiento.crear_par(PROBLEMA, perilla, config.MODULO_CELDA,
                                  semilla, epocas=epocas,
                                  dispositivo=dispositivo)
    red = construir_receta(receta, semilla, perilla, dispositivo)
    estado = par.redes[0]
    estado.etiqueta = f"{receta.numero} · {receta.etiqueta}"
    estado.red = red
    estado.optimizador = torch.optim.Adam(red.parameters(),
                                          lr=config.TASA_ADAM)
    estado.copias = [{nombre: tensor.detach().clone()
                      for nombre, tensor in red.state_dict().items()}]
    par.redes[1].estado = config.ESTADO_TERMINADA
    return par, estado


# ── Las comprobaciones de construcción ──────────────────────────────────────

def _iguales(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Igualdad bit a bit, en la CPU. `torch.equal` compara valores, y con NaN
    diría que no son iguales dos copias del mismo tensor; en la construcción no
    hay NaN, pero la comparación se hace sobre la representación para que lo que
    se afirma sea lo que se midió."""
    x, y = a.detach().cpu(), b.detach().cpu()
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    return bool(torch.equal(x.view(torch.int32) if x.dtype == torch.float32
                            else x,
                            y.view(torch.int32) if y.dtype == torch.float32
                            else y))


def _desviacion_orden_ortogonal(matriz: torch.Tensor) -> float:
    """El mayor valor absoluto de Q^T Q - I, en doble precisión. La matriz sigue
    siendo la de precisión sencilla que la red lleva: lo que se mide es cuánto
    se aparta de ortogonal esa matriz, no la de doble precisión que nadie
    usa."""
    q = matriz.detach().cpu().double()
    identidad = torch.eye(q.shape[0], dtype=torch.float64)
    return float((q.T @ q - identidad).abs().max())


def comprobar_construccion(dispositivo: str, lineas: list) -> bool:
    """Las cinco comprobaciones de construcción, cada una con su control
    negativo, sobre las nueve configuraciones por las tres T y las cinco
    semillas. Devuelve si todas pasaron.

    Sin esto las tablas no dirían de qué red son: una configuración que no
    aplicara su fila, o una base que no fuera la red del programa, saldrían
    como un resultado y no como un error. Cada comprobación lleva el caso que
    debe fallar, porque una comprobación que no puede fallar no distingue
    nada."""
    fallos = []
    pasadas = {}

    def anotar(nombre: str, bien: bool, detalle: str = "") -> None:
        pasadas[nombre] = pasadas.get(nombre, 0) + 1
        if not bien:
            fallos.append(f"{nombre}: {detalle}")

    for perilla in PERILLAS:
        for semilla in SEMILLAS:
            # La base por la ruta de este arnés y la red 0 del par del programa,
            # que es la otra ruta. El par se crea en la CPU: lo que se compara
            # son los pesos iniciales, que `crear_par` sortea en la CPU antes de
            # mover la red.
            base = pesos_base(semilla)
            par = entrenamiento.crear_par(
                PROBLEMA, perilla, config.MODULO_CELDA, semilla,
                epocas=1, dispositivo=config.DISPOSITIVO_CPU)
            del_programa = par.redes[0].red.state_dict()

            iguales = all(_iguales(base[n], del_programa[n]) for n in base)
            anotar("base = RNN simple del módulo Celda", iguales,
                   f"T={perilla} semilla={semilla}")

            # Control negativo: la base de otra semilla no puede coincidir con
            # la red de esta. Si coincidiera, la comparación no estaría mirando
            # los pesos.
            otra = pesos_base(SEMILLAS[(SEMILLAS.index(semilla) + 1)
                                       % len(SEMILLAS)])
            distinta = any(not _iguales(otra[n], del_programa[n]) for n in base)
            anotar("control: otra semilla da otra red", distinta,
                   f"T={perilla} semilla={semilla}")

            for receta in RECETAS:
                red = construir_receta(receta, semilla, perilla, dispositivo)
                estado = red.state_dict()
                donde = f"#{receta.numero} T={perilla} semilla={semilla}"

                intactos = [n for n in base if n not in receta.tocados]
                anotar("lo que la fila no toca es igual a la base",
                       all(_iguales(estado[n], base[n]) for n in intactos),
                       donde)

                # Control negativo de la anterior: lo que la fila SÍ toca tiene
                # que haber cambiado. Sin él, una `aplicar` que no hiciera nada
                # pasaría la comprobación de arriba con todo igual a la base. La
                # configuración 1 no toca nada y no entra en la cuenta: un `all`
                # sobre ninguna condición vale verdadero y no comprobaría nada.
                if receta.tocados:
                    anotar("control: lo que la fila toca cambió",
                           all(not _iguales(estado[n], base[n])
                               for n in receta.tocados),
                           donde)

                if receta.matriz == MATRIZ_IDENTIDAD:
                    identidad = torch.eye(
                        red.unidades, dtype=estado[NOMBRE_MATRIZ].dtype)
                    anotar("la identidad es exacta",
                           _iguales(estado[NOMBRE_MATRIZ], identidad), donde)
                elif receta.matriz == MATRIZ_ORTOGONAL:
                    desviacion = _desviacion_orden_ortogonal(
                        estado[NOMBRE_MATRIZ])
                    anotar("la ortogonal cumple Q^T Q = I a 1e-6",
                           desviacion <= TOLERANCIA_ORTOGONAL,
                           f"{donde}: {desviacion:.2e}")
                else:
                    # Control negativo de las dos de arriba: la matriz por
                    # omisión no es la identidad ni es ortogonal.
                    identidad = torch.eye(
                        red.unidades, dtype=estado[NOMBRE_MATRIZ].dtype)
                    anotar("control: la matriz por omisión no es la identidad",
                           not _iguales(estado[NOMBRE_MATRIZ], identidad),
                           donde)
                    anotar("control: la matriz por omisión no es ortogonal",
                           _desviacion_orden_ortogonal(estado[NOMBRE_MATRIZ])
                           > TOLERANCIA_ORTOGONAL, donde)

                ceros = all(float(estado[n].abs().max()) == 0.0
                            for n in ("recurrente.bias_ih_l0",
                                      "recurrente.bias_hh_l0"))
                desviacion = float(estado["recurrente.weight_ih_l0"].std())
                cerca = abs(desviacion - config.DESVIACION_ENTRADA_IRNN) <= (
                    TOLERANCIA_DESVIACION * config.DESVIACION_ENTRADA_IRNN)
                if receta.entrada == ENTRADA_PEQUENA:
                    anotar("los sesgos son cero", ceros, donde)
                    anotar("la desviación de la entrada está cerca de 0.001",
                           cerca, f"{donde}: {desviacion:.6f}")
                else:
                    # Control negativo: con la entrada por omisión los sesgos no
                    # son cero y la desviación no se acerca a 0.001.
                    anotar("control: con la entrada por omisión los sesgos no "
                           "son cero", not ceros, donde)
                    anotar("control: con la entrada por omisión la desviación "
                           "no es 0.001", not cerca,
                           f"{donde}: {desviacion:.6f}")

    lineas.append("")
    lineas.append("=" * 78)
    lineas.append("COMPROBACIONES DE CONSTRUCCIÓN")
    lineas.append(f"  nueve configuraciones × T {PERILLAS} × semillas "
                  f"{SEMILLAS}")
    lineas.append("=" * 78)
    for nombre in sorted(pasadas):
        malas = sum(1 for f in fallos if f.startswith(nombre + ":"))
        marca = "✓" if malas == 0 else "✗"
        lineas.append(f"  {marca} {nombre}: {pasadas[nombre] - malas} de "
                      f"{pasadas[nombre]}")
    for fallo in fallos[:20]:
        lineas.append(f"      FALLO {fallo}")
    return not fallos


# ── Una corrida ─────────────────────────────────────────────────────────────

def aprendio(perdidas) -> int:
    """La primera época en que la pérdida de prueba baja del umbral, o None. Es
    el criterio de D60, el mismo que el resumen del programa, y las épocas se
    cuentan desde uno."""
    for indice, valor in enumerate(perdidas):
        if valor < config.UMBRAL_APRENDE:
            return indice + 1
    return None


def _red_de_la_copia(estado, indice: int) -> modelos.RedRecurrente:
    """La red reconstruida en la CPU a partir de una de sus copias de pesos. La
    sonda y el estado van en la CPU aunque el entrenamiento vaya en la GPU, como
    en el programa (D19)."""
    copia = {nombre: tensor.to(config.DISPOSITIVO_CPU)
             for nombre, tensor in estado.copias[indice].items()}
    return sonda.reconstruir(PROBLEMA, estado.red.tipo, copia)


def factor_por_paso(par, estado, indice: int) -> dict:
    """El factor por paso de una copia de los pesos: la sonda sobre el lote de
    sonda (D14), la norma en doble precisión (D79) y el ajuste de log10 g_t
    contra t (D44).

    `epoca` es de qué época son los pesos; la copia 0 es la de antes de
    entrenar y la última es la de la última época válida, porque de la época en
    que una red diverge no se guarda copia (D12)."""
    entrada, objetivo = sonda.lote_de_sonda(par.datos_problema, PROBLEMA)
    red = _red_de_la_copia(estado, indice)
    serie = sonda.calcular(red, entrada.to(config.DISPOSITIVO_CPU),
                           objetivo.to(config.DISPOSITIVO_CPU),
                           PROBLEMA)["h"].tolist()
    epoca = indice if indice >= 0 else len(estado.copias) + indice
    ajuste = visual.factor_por_paso(serie)
    ceros = sum(1 for v in serie if v == 0.0)
    if ajuste is None:
        return {"factor": None, "desde": None, "hasta": None, "ceros": ceros,
                "epoca": epoca}
    factor, desde, hasta = ajuste
    return {"factor": factor, "desde": desde, "hasta": hasta, "ceros": ceros,
            "epoca": epoca}


def fraccion_saturada(par, estado) -> float:
    """Fracción de componentes del estado oculto con |h| por encima del umbral,
    con los pesos de la época cero, sobre el lote de sonda y todos los pasos.

    Mide con cuántas unidades pegadas a los extremos de la tanh arranca la
    configuración, que es por donde la señal de error se apaga antes de empezar
    a entrenar. El estado sale de `inspeccion.estados_por_paso`, que es donde
    vive ese cálculo (D52), y esa función trabaja con una muestra a la vez, así
    que el lote se recorre muestra por muestra."""
    entrada, _ = sonda.lote_de_sonda(par.datos_problema, PROBLEMA)
    red = _red_de_la_copia(estado, 0)
    grandes, total = 0, 0
    for muestra in entrada.to(config.DISPOSITIVO_CPU):
        h = inspeccion.estados_por_paso(red, muestra)["h"]
        grandes += int((h.abs() > UMBRAL_SATURACION).sum())
        total += h.numel()
    return grandes / total


def corrida(receta: Receta, perilla: int, semilla: int, epocas: int,
            dispositivo: str) -> dict:
    """Entrena una configuración y devuelve lo que se anota de ella."""
    par, estado = par_de_una_red(receta, perilla, semilla, epocas, dispositivo)
    inicio = time.perf_counter()

    factor_cero = factor_por_paso(par, estado, 0)
    saturada = (fraccion_saturada(par, estado) if receta.activacion == "tanh"
                else None)

    while not entrenamiento.terminado(par):
        entrenamiento.avanzar_epoca(par)

    divergio = estado.estado == config.ESTADO_DIVERGENTE
    perdidas = [h["perdida_prueba"] for h in estado.historial]
    return {
        "perdidas": perdidas,
        "perdidas_entrenamiento": [h["perdida_entrenamiento"]
                                   for h in estado.historial],
        "aprendio": aprendio(perdidas),
        "divergio": divergio,
        "motivo": estado.motivo,
        "epoca_divergencia": len(estado.historial) if divergio else None,
        "factor_epoca_cero": factor_cero,
        "factor_ultima": factor_por_paso(par, estado, -1),
        "fraccion_saturada": saturada,
        "segundos": time.perf_counter() - inicio,
    }


def todas_las_corridas(crudo: dict, epocas: int, dispositivo: str) -> None:
    """Las 135 corridas, salteando las que ya están en lo crudo."""
    for perilla in PERILLAS:
        for receta in RECETAS:
            for semilla in SEMILLAS:
                clave = f"{receta.numero}/T{perilla}/s{semilla}/{dispositivo}"
                if clave in crudo:
                    continue
                reloj = time.perf_counter()
                crudo[clave] = corrida(receta, perilla, semilla, epocas,
                                       dispositivo)
                guardar_crudo(crudo)
                print(f"  {clave}: {time.perf_counter() - reloj:.0f} s",
                      flush=True)


# ── Las tablas ──────────────────────────────────────────────────────────────

def _mediana(valores):
    return statistics.median(valores) if valores else None


def _celda(valor, ancho: int, decimales: int, prefijo: str = "") -> str:
    """Un número en su columna, o el guion de los números que no hay, con el
    mismo ancho que el número: con un guion sin rellenar las columnas de la fila
    se corren hacia la izquierda y la tabla deja de leerse por columnas."""
    if valor is None:
        return "—".rjust(ancho)
    return (prefijo + format(valor, f".{decimales}f")).rjust(ancho)


def tabla_recetas(lineas: list) -> None:
    lineas.append("")
    lineas.append("LAS NUEVE CONFIGURACIONES")
    lineas.append("  #  activación  matriz recurrente  sesgos y entrada")
    for receta in RECETAS:
        cola = ("  (la base)" if receta.numero == 1
                else "  (la receta IRNN)" if receta.numero == 9 else "")
        lineas.append(f"  {receta.numero}  {receta.activacion:<10s}  "
                      f"{receta.matriz:<17s}  {receta.entrada}{cola}")


def tabla_de_perilla(crudo: dict, perilla: int, epocas: int, dispositivo: str,
                     lineas: list) -> None:
    """Una tabla de la suma con esta T: una fila por configuración, con lo que
    se anotó de sus cinco semillas."""
    lineas.append("")
    lineas.append("=" * 100)
    lineas.append(f"SUMA · T = {perilla} · {epocas} épocas · semillas "
                  f"{', '.join(str(s) for s in SEMILLAS)} · {dispositivo}")
    lineas.append(f"  aprende = la pérdida de prueba baja de "
                  f"{config.UMBRAL_APRENDE} en alguna época (D60)")
    lineas.append("  ×paso = factor por el que se multiplica la señal de error "
                  "en cada paso hacia atrás (D44)")
    lineas.append(f"  saturada = fracción de |h| > {UMBRAL_SATURACION} en la "
                  f"época 0, lote de sonda, todos los pasos")
    lineas.append("  las medianas son sobre las cinco semillas; la de la época "
                  "de aprendizaje, sobre las que aprendieron")
    lineas.append("=" * 100)
    lineas.append("  #  configuración                           aprenden  época"
                  "  divergen    pérdida     ×ép.0   ×última   (ép.)  saturada")

    notas = []
    for receta in RECETAS:
        casos = [crudo.get(f"{receta.numero}/T{perilla}/s{s}/{dispositivo}")
                 for s in SEMILLAS]
        casos = [c for c in casos if c is not None]
        if not casos:
            continue
        epocas_aprendio = [c["aprendio"] for c in casos
                           if c["aprendio"] is not None]
        divergen = sum(1 for c in casos if c["divergio"])
        finales = [c["perdidas"][-1] for c in casos if c["perdidas"]]
        finitas = [v for v in finales if v == v and abs(v) != float("inf")]
        factores_cero = [c["factor_epoca_cero"]["factor"] for c in casos
                         if c["factor_epoca_cero"]["factor"] is not None]
        factores_ultima = [c["factor_ultima"]["factor"] for c in casos
                           if c["factor_ultima"]["factor"] is not None]
        epocas_ultima = [c["factor_ultima"]["epoca"] for c in casos]
        saturadas = [c["fraccion_saturada"] for c in casos
                     if c["fraccion_saturada"] is not None]

        marca = "" if len(finitas) == len(finales) else "*"
        if marca:
            notas.append(f"  * configuración {receta.numero}: "
                         f"{len(finales) - len(finitas)} de {len(finales)} "
                         f"acabaron con pérdida de prueba no finita; la "
                         f"mediana es de las demás")
        lineas.append(
            f"  {receta.numero}  {receta.etiqueta:<38s}"
            f"{f'{len(epocas_aprendio)} de {len(casos)}':>9s}"
            f"{_celda(_mediana(epocas_aprendio), 7, 0)}"
            f"{divergen:>10d}"
            f"{_celda(_mediana(finitas), 11, 5)}{marca:<1s}"
            f"{_celda(_mediana(factores_cero), 9, 4, '×')}"
            f"{_celda(_mediana(factores_ultima), 10, 4, '×')}"
            f"{_celda(_mediana(epocas_ultima), 8, 0)}"
            f"{_celda(_mediana(saturadas), 10, 4)}")
    lineas.extend(notas)

    divergencias = []
    for receta in RECETAS:
        for s in SEMILLAS:
            caso = crudo.get(f"{receta.numero}/T{perilla}/s{s}/{dispositivo}")
            if caso and caso["divergio"]:
                divergencias.append(
                    f"  #{receta.numero} semilla {s}: época "
                    f"{caso['epoca_divergencia']}, {caso['motivo']}")
    if divergencias:
        lineas.append("")
        lineas.append("  divergencias, una por una (criterio de D56)")
        lineas.extend(divergencias)


def tabla_controles(crudo: dict, dispositivo: str, lineas: list) -> bool:
    """Los dos controles de la corrida: la base aprende T=10 en las cinco
    semillas y no aprende T=100 en más de una. Devuelve si los dos pasaron.

    Son controles y no resultados: si la base no se comporta como en el barrido
    de la suma, lo que las tablas digan de las otras ocho configuraciones no se
    puede leer, porque no se sabría si la diferencia es de la configuración o
    del montaje."""
    def cuantas_aprenden(perilla: int):
        casos = [crudo.get(f"1/T{perilla}/s{s}/{dispositivo}")
                 for s in SEMILLAS]
        presentes = [c for c in casos if c is not None]
        return (sum(1 for c in presentes if c["aprendio"] is not None),
                len(presentes))

    diez, n_diez = cuantas_aprenden(10)
    cien, n_cien = cuantas_aprenden(100)
    bien_diez = n_diez == len(SEMILLAS) and diez == len(SEMILLAS)
    bien_cien = n_cien == len(SEMILLAS) and cien <= 1

    lineas.append("")
    lineas.append("=" * 78)
    lineas.append("CONTROLES DE LA CORRIDA — la base, configuración 1")
    lineas.append("=" * 78)
    lineas.append(f"  {'✓' if bien_diez else '✗'} aprende T=10 en las cinco "
                  f"semillas: {diez} de {n_diez}")
    lineas.append(f"  {'✓' if bien_cien else '✗'} no aprende T=100 en más de "
                  f"una: {cien} de {n_cien}")
    return bien_diez and bien_cien


def tabla_tiempo(crudo: dict, dispositivo: str, lineas: list) -> None:
    segundos = [c["segundos"] for c in crudo.values() if "segundos" in c]
    if not segundos:
        return
    lineas.append("")
    lineas.append(f"TIEMPO — {len(segundos)} corridas, "
                  f"{sum(segundos) / 60:.1f} minutos en total, mediana "
                  f"{statistics.median(segundos):.1f} s por corrida")


# ── Arranque ────────────────────────────────────────────────────────────────

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dispositivo", default=config.DISPOSITIVO_GPU,
                   choices=(config.DISPOSITIVO_GPU, config.DISPOSITIVO_CPU))
    p.add_argument("--solo-tablas", action="store_true")
    args = p.parse_args()

    epocas = config.EPOCAS[PROBLEMA]
    lineas = []
    lineas.append(f"receta_irnn — redondeo de subnormales: "
                  f"{'aceptado' if REDONDEO_ACEPTADO else 'NO ACEPTADO'}")

    crudo = cargar_crudo()
    if not args.solo_tablas:
        if not comprobar_construccion(args.dispositivo, lineas):
            print("\n".join(lineas))
            print("\nLa construcción no pasa: no se entrena nada.")
            return 1
        print("\n".join(lineas), flush=True)
        todas_las_corridas(crudo, epocas, args.dispositivo)

    tabla_recetas(lineas)
    for perilla in PERILLAS:
        tabla_de_perilla(crudo, perilla, epocas, args.dispositivo, lineas)
    controles = tabla_controles(crudo, args.dispositivo, lineas)
    tabla_tiempo(crudo, args.dispositivo, lineas)

    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_TABLAS.write_text("\n".join(lineas) + "\n")
    print("\n".join(lineas))
    print(f"\nTablas en {RUTA_TABLAS}")
    return 0 if controles else 1


if __name__ == "__main__":
    sys.exit(main())
