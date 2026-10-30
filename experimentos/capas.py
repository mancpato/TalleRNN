"""capas.py — arnés de medición para TalleRNN

¿Tiene el módulo Capas una lección que enseñar? La especificación (§4.5) lo deja
"por ver": extender la sonda, la matriz de memoria y el espectro a varias capas
es lo caro de la etapa F, y antes de gastarlo se mide si apilar capas cambia algo
de lo que las redes aprenden.

Qué mide. La RNN simple con tanh y 64 unidades (la base) con 1, 2 y 3 capas, en
siete casos: suma con T = 50 y 100, paréntesis con L = 40 y 80, manchas con
W = 66 y 132, y texto con T = 100. Cinco semillas (0, 1, 42, 556, 6226) y las
épocas de `config.EPOCAS`. Por red y caso anota de cuántas semillas aprende con
el criterio de su problema y la mediana de la época en que lo hace, la mejor
medida de prueba (mediana, mínima y máxima) y las divergencias, una por una.

Cómo se construyen las redes: por el camino del enjambre y no por uno aparte.
`enjambre.construir_red_de_valor` recibe un `Valor` con su número de capas, y
con él la red de 1 capa es la base bit a bit y las de más capas copian de la base
lo que coincide en forma —la primera capa y la de salida—, mientras que las de
encima nacen de la semilla, sembrada otra vez (D97, D131). Los datos, la línea
base y el orden por época son los de `entrenamiento.crear_enjambre`, así que cada
época mueve exactamente lo mismo que movería en el programa; lo único que se
sustituye son las redes. El hilo visual no interviene: no admite redes de varias
capas.

"Aprendió" es el criterio de cada problema, el mismo que usa `app`:
  suma        pérdida de prueba por debajo de `config.UMBRAL_APRENDE` (D60)
  paréntesis  acierto de prueba de al menos `config.UMBRAL_APRENDE_PARENTESIS`
              (D143)
  manchas     medida de prueba por debajo del atajo lineal de su W (D158)
  texto       bits por carácter por debajo del atajo de 3 caracteres (D164)
La mejor medida es la menor, salvo en los paréntesis, donde es el mayor acierto.

Antes de la corrida larga el arnés comprueba, con el criterio fijado aquí:
  a) la red de 1 capa repite, época por época, la pérdida de prueba de la RNN
     simple del módulo Celda con la misma semilla y perilla, a menos de
     `TOLERANCIA_IGUAL`; con otra semilla no (control negativo). Se comprueba en
     la CPU y en el dispositivo de la corrida.
  b) la primera capa (`_l0`) y la capa de salida de las redes de 2 y 3 capas son
     las de la base; la segunda capa (`_l1`) no lo es, y es la misma en la red de
     2 que en la de 3 capas y cambia con la semilla. Una red con una pieza ajena
     que no es de una capa superior sigue dando error (control negativo de la
     guarda de D131).
Si algo falla no se corre nada más.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/capas.py
    PYTHONPATH=. python experimentos/capas.py --largos     # solo los cuatro largos
    PYTHONPATH=. python experimentos/capas.py --un-caso    # una corrida por problema
    PYTHONPATH=. python experimentos/capas.py --solo-tablas

Lo crudo se guarda en `resultados/capas.json` a medida que sale y una corrida
nueva se salta lo que ya está. Las tablas van a `resultados/capas.txt` y a la
consola.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn


def _pedir_redondeo() -> bool:
    """Pide el redondeo de subnormales al importar, antes de la primera
    operación con tensores y de que exista el grupo de hilos (D82)."""
    return bool(torch.set_flush_denormal(True))


REDONDEO_ACEPTADO = _pedir_redondeo()

_AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(_AQUI.parent))
sys.path.insert(1, str(_AQUI))

import config
import enjambre as gen
import entrenamiento
import modelos
import ngramas

RUTA_RESULTADOS = _AQUI / "resultados"
RUTA_CRUDO = RUTA_RESULTADOS / "capas.json"
RUTA_TABLAS = RUTA_RESULTADOS / "capas.txt"

SEMILLAS = (0, 1, 42, 556, 6226)
CAPAS = (1, 2, 3)

# Los siete casos, en el orden de la tabla. Los cuatro primeros de LARGOS son los
# de la perilla más larga de cada problema (el texto solo tiene uno); en ellos se
# espera la lección, y son los que cuestan más.
CASOS = (("suma", 50), ("suma", 100), ("parentesis", 40), ("parentesis", 80),
         ("manchas", 66), ("manchas", 132), ("texto", 100))
LARGOS = (("suma", 100), ("parentesis", 80), ("manchas", 132), ("texto", 100))

TOLERANCIA_IGUAL = 1e-6          # criterio a): pérdida de prueba, absoluta
SEPARACION_CONTROL = 1e-3        # el control de a) tiene que quedar por encima
CASO_DE_LA_COMPROBACION = ("suma", 50)
SEMILLA_DE_LA_COMPROBACION = 42
EPOCAS_COMPROBACION_GPU = 20
EPOCAS_COMPROBACION_CPU = 5

NOMBRE_PROBLEMA = {"suma": "SUMA", "parentesis": "PARÉNTESIS",
                   "manchas": "MANCHAS", "texto": "TEXTO"}
SIMBOLO_PERILLA = {"suma": "T", "parentesis": "L", "manchas": "W", "texto": "T"}


# ── Lo crudo ─────────────────────────────────────────────────────────────────

def cargar_crudo() -> dict:
    return json.loads(RUTA_CRUDO.read_text()) if RUTA_CRUDO.exists() else {}


def guardar_crudo(crudo: dict) -> None:
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_CRUDO.write_text(json.dumps(crudo, indent=1, ensure_ascii=False))


# ── Las redes, por el camino del enjambre ────────────────────────────────────

def valor_de(capas: int) -> gen.Valor:
    """El valor de un módulo Capas que todavía no existe: la RNN simple de la
    base con `capas` capas. Lleva el color de la paleta de Celda, que el arnés
    no dibuja."""
    return gen.Valor(f"c{capas}", f"{capas} capa" + ("s" if capas > 1 else ""),
                     str(capas), config.PALETA_CELDA[capas - 1],
                     modelos.TIPO_RNN, config.UNIDADES_BASE, capas=capas)


def enjambre_de_capas(problema: str, perilla: int, semilla: int,
                      dispositivo: str, capas: tuple, epocas: int):
    """El enjambre de la aplicación con una RNN simple por cada número de capas
    de `capas`, construidas con `enjambre.construir_red_de_valor`. Se arma sobre
    el de Celda, y de él salen los datos; las redes se sustituyen."""
    enj = entrenamiento.crear_enjambre(problema, perilla, config.MODULO_CELDA,
                                       semilla, epocas=epocas,
                                       dispositivo=dispositivo)
    vocabulario = (len(enj.datos_problema.vocabulario)
                   if problema == "texto" else 0)
    base = gen.pesos_de_la_base(problema, semilla, vocabulario)
    redes = []
    for indice, n in enumerate(capas):
        valor = valor_de(n)
        red = gen.construir_red_de_valor(problema, valor, n == 1, semilla,
                                         base, vocabulario).to(dispositivo)
        redes.append(entrenamiento.EstadoRed(
            indice=indice, variante=indice, etiqueta=valor.etiqueta,
            color=valor.color, red=red,
            optimizador=torch.optim.Adam(red.parameters(),
                                         lr=config.TASA_ADAM),
            copias=[entrenamiento.copiar_pesos(red)]))
    enj.redes = tuple(redes)
    return enj


def entrenar(enj) -> None:
    while not entrenamiento.terminado(enj):
        entrenamiento.avanzar_epoca(enj)


def umbral_de(problema: str, enj) -> float:
    """Con qué se compara la medida de prueba para decir que una red aprendió:
    el umbral de su problema. Es una cifra por (problema, perilla) y no por red."""
    d = enj.datos_problema
    if problema == "suma":
        return config.UMBRAL_APRENDE
    if problema == "parentesis":
        return config.UMBRAL_APRENDE_PARENTESIS
    if problema == "manchas":
        return float(d.atajo_lineal)
    return float(ngramas.atajos(d, len(d.vocabulario), (3,))[3]["bits"])


def aprendio(problema: str, cifras: dict, umbral: float) -> bool:
    """El criterio de `app._aprendio_en_esta_epoca` para una época."""
    if problema == "suma":
        return cifras["perdida_prueba"] < umbral
    if problema == "parentesis":
        return cifras["metrica_prueba"] >= umbral
    return cifras["metrica_prueba"] < umbral


def corrida(problema: str, perilla: int, semilla: int, dispositivo: str) -> dict:
    """Entrena las redes de 1, 2 y 3 capas en un caso y devuelve, por red, la
    serie de su medida de prueba, la época en que aprendió y su divergencia."""
    epocas = config.EPOCAS[problema]
    inicio = time.perf_counter()
    enj = enjambre_de_capas(problema, perilla, semilla, dispositivo, CAPAS,
                            epocas)
    umbral = umbral_de(problema, enj)
    entrenar(enj)
    redes = []
    for estado in enj.redes:
        divergio = estado.estado == config.ESTADO_DIVERGENTE
        primera = next((i + 1 for i, h in enumerate(estado.historial)
                        if aprendio(problema, h, umbral)), None)
        redes.append({
            "capas": CAPAS[estado.indice],
            "medidas": [h["metrica_prueba"] for h in estado.historial],
            "perdidas": [h["perdida_prueba"] for h in estado.historial],
            "aprendio": primera,
            "parametros": modelos.contar_parametros(estado.red),
            "divergio": divergio,
            "motivo": estado.motivo,
            "epoca_divergencia": len(estado.historial) if divergio else None,
        })
    return {"umbral": umbral, "redes": redes,
            "segundos": time.perf_counter() - inicio}


def todas_las_corridas(crudo: dict, casos: tuple, semillas: tuple,
                       dispositivo: str) -> None:
    total = len(casos) * len(semillas)
    hechas = 0
    for problema, perilla in casos:
        for semilla in semillas:
            hechas += 1
            clave = f"{problema}/{perilla}/s{semilla}/{dispositivo}"
            if clave in crudo:
                continue
            crudo[clave] = corrida(problema, perilla, semilla, dispositivo)
            guardar_crudo(crudo)
            print(f"  [{hechas}/{total}] {clave}: "
                  f"{crudo[clave]['segundos']:.0f} s", flush=True)


# ── Las comprobaciones a) y b) ───────────────────────────────────────────────

def _serie_de_celda(problema, perilla, semilla, dispositivo, epocas) -> list:
    """La pérdida de prueba, por época, de la RNN simple del enjambre de Celda
    tal como lo arma el programa."""
    enj = entrenamiento.crear_enjambre(problema, perilla, config.MODULO_CELDA,
                                       semilla, epocas=epocas,
                                       dispositivo=dispositivo)
    entrenar(enj)
    return [h["perdida_prueba"] for h in enj.redes[0].historial]


def _serie_de_una_capa(problema, perilla, semilla, dispositivo, epocas) -> list:
    enj = enjambre_de_capas(problema, perilla, semilla, dispositivo, (1,),
                            epocas)
    entrenar(enj)
    return [h["perdida_prueba"] for h in enj.redes[0].historial]


def comprobar_a(dispositivo: str) -> list:
    """El criterio a), en la CPU y en el dispositivo de la corrida. Devuelve las
    líneas del informe, cada una con ✓ o ✗."""
    problema, perilla = CASO_DE_LA_COMPROBACION
    semilla = SEMILLA_DE_LA_COMPROBACION
    lineas = []
    pruebas = [(config.DISPOSITIVO_CPU, EPOCAS_COMPROBACION_CPU)]
    if dispositivo != config.DISPOSITIVO_CPU:
        pruebas.append((dispositivo, EPOCAS_COMPROBACION_GPU))
    for disp, epocas in pruebas:
        celda = _serie_de_celda(problema, perilla, semilla, disp, epocas)
        una = _serie_de_una_capa(problema, perilla, semilla, disp, epocas)
        otra = _serie_de_una_capa(problema, perilla, 0, disp, epocas)
        if not (len(celda) == len(una) == len(otra) == epocas):
            raise RuntimeError(
                f"a) en {disp}: las series no tienen {epocas} épocas "
                f"({len(celda)}, {len(una)}, {len(otra)})")
        dif = max(abs(x - y) for x, y in zip(celda, una))
        control = max(abs(x - y) for x, y in zip(celda, otra))
        lineas.append(
            f"{'✓' if dif <= TOLERANCIA_IGUAL else '✗'} a) {disp}, "
            f"{problema} {SIMBOLO_PERILLA[problema]}={perilla}, semilla "
            f"{semilla}, {epocas} épocas: la red de 1 capa difiere de la RNN "
            f"simple de Celda en {dif:.2e} como máximo (criterio "
            f"{TOLERANCIA_IGUAL:.0e})")
        lineas.append(
            f"{'✓' if control > SEPARACION_CONTROL else '✗'}    control: con "
            f"la semilla 0 la diferencia es {control:.2e} (tiene que pasar de "
            f"{SEPARACION_CONTROL:.0e})")
    return lineas


def _iguales(a: dict, b: dict, nombres) -> bool:
    return all(torch.equal(a[n], b[n]) for n in nombres)


def comprobar_b() -> list:
    """El criterio b), en la CPU y con la suma: la construcción no depende del
    problema ni del dispositivo."""
    problema, _ = CASO_DE_LA_COMPROBACION
    semilla = SEMILLA_DE_LA_COMPROBACION
    base = gen.pesos_de_la_base(problema, semilla)
    redes = {n: gen.construir_red_de_valor(problema, valor_de(n), n == 1,
                                           semilla, base) for n in CAPAS}
    otra = gen.construir_red_de_valor(problema, valor_de(2), False, 0,
                                      gen.pesos_de_la_base(problema, 0))
    lineas = []

    def anotar(bien: bool, texto: str) -> None:
        lineas.append(f"{'✓' if bien else '✗'} {texto}")

    de_l0 = [n for n in base if n.startswith("recurrente.") and n.endswith("_l0")]
    de_salida = [n for n in base if n.startswith("salida.")]
    for n in (2, 3):
        e = redes[n].state_dict()
        anotar(_iguales(e, base, de_l0),
               f"b) {n} capas: las {len(de_l0)} piezas de _l0 son las de la base")
        anotar(_iguales(e, base, de_salida),
               f"b) {n} capas: la capa de salida es la de la base")
    # Control de b): sin copiar, la capa de salida de la red apilada NO sale como
    # la de la base, porque nn.RNN gasta más azar antes de sortearla. Si saliera
    # igual, que sea la de la base no probaría que se copió.
    sin_copiar = {}
    torch.manual_seed(semilla)
    sin_copiar = modelos.construir(problema, modelos.TIPO_RNN,
                                   capas=2).state_dict()
    anotar(not _iguales(sin_copiar, base, de_salida),
           "   control: sin copiar, la capa de salida de 2 capas no es la de la "
           "base")
    l1 = [n for n in redes[2].state_dict() if n.endswith("_l1")]
    anotar(len(l1) == 4 and not any(n in base for n in l1),
           f"b) la base no trae piezas _l1 ({len(l1)} en la red de 2 capas)")
    hh0 = base["recurrente.weight_hh_l0"]
    anotar(not torch.equal(redes[2].state_dict()["recurrente.weight_hh_l1"], hh0),
           "b) 2 capas: la matriz recurrente de _l1 no es la de _l0 de la base")
    anotar(_iguales(redes[2].state_dict(), redes[3].state_dict(), l1),
           "b) la capa _l1 de la red de 2 capas es la misma que la de la de 3 "
           "(sale de la semilla y no de otra cosa)")
    anotar(not _iguales(redes[2].state_dict(), otra.state_dict(), l1),
           "   control: con otra semilla la capa _l1 cambia")
    # La guarda de D131: una pieza ajena que no es de una capa superior es error.
    # Cada caso: (dónde se cuelga la pieza, cómo se llama). Ninguno es una capa
    # recurrente de encima de la primera, aunque el segundo lo imite en su sufijo
    # y el tercero cuelgue de la capa recurrente.
    for donde, nombre in (("", "otra_pieza"), ("", "otra_pieza_l1"),
                          ("recurrente", "weight_ih_l0_x")):
        ajena = modelos.construir(problema, modelos.TIPO_RNN)
        dueno = ajena.recurrente if donde else ajena
        dueno.register_parameter(nombre, nn.Parameter(torch.zeros(1)))
        try:
            gen._cargar_lo_que_no_cambia(ajena, base)
            dio_error = False
        except RuntimeError:
            dio_error = True
        anotar(dio_error, f"b) control de la guarda: la pieza ajena "
                          f"{(donde + '.' if donde else '') + nombre!r} da error")
    return lineas


def comprobar(dispositivo: str) -> tuple:
    """Las comprobaciones a) y b): (si todas pasaron, sus líneas)."""
    lineas = comprobar_b() + comprobar_a(dispositivo)
    print("COMPROBACIONES")
    for linea in lineas:
        print("  " + linea)
    return all(not linea.startswith("✗") for linea in lineas), lineas


# ── Las tablas ───────────────────────────────────────────────────────────────

def _casos_de(crudo: dict, problema: str, perilla: int, dispositivo: str):
    """Lo anotado de cada semilla del caso, las que estén."""
    salida = []
    for semilla in SEMILLAS:
        caso = crudo.get(f"{problema}/{perilla}/s{semilla}/{dispositivo}")
        if caso is not None:
            salida.append((semilla, caso))
    return salida


def _mejor(problema: str, red: dict) -> float:
    medidas = red["medidas"]
    return max(medidas) if problema == "parentesis" else min(medidas)


def _criterio(problema: str, umbral: float) -> str:
    if problema == "suma":
        return f"pérdida de prueba < {umbral}"
    if problema == "parentesis":
        return f"acierto de prueba ≥ {umbral:.0%}"
    if problema == "manchas":
        return f"medida de prueba < {umbral:.4f}, el atajo lineal"
    return f"bits por carácter < {umbral:.4f}, el atajo de 3 caracteres"


def tabla_de_un_caso(crudo: dict, problema: str, perilla: int,
                     dispositivo: str, lineas: list) -> None:
    casos = _casos_de(crudo, problema, perilla, dispositivo)
    epocas = config.EPOCAS[problema]
    lineas.append("")
    lineas.append("=" * 90)
    lineas.append(f"{NOMBRE_PROBLEMA[problema]} · {SIMBOLO_PERILLA[problema]} = "
                  f"{perilla} · {epocas} épocas · semillas "
                  f"{', '.join(str(s) for s, _ in casos)} · {dispositivo}")
    if not casos:
        lineas.append("  (sin medir)")
        return
    lineas.append(f"  aprendió: {_criterio(problema, casos[0][1]['umbral'])}")
    medida = "acierto" if problema == "parentesis" else "medida"
    lineas.append(f"  mejor = {medida} de prueba en su mejor época: mediana "
                  f"[mínima, máxima] entre semillas; ép. = mediana de la "
                  f"primera época que cumple el criterio")
    lineas.append("=" * 90)
    lineas.append(f"  {'red':<10}{'parám.':>8}{'aprende':>9}{'ép.':>6}"
                  f"{'mejor':>10}{'mín':>9}{'máx':>9}{'div':>5}")
    divergencias = []
    for n in CAPAS:
        redes = [(s, [r for r in c["redes"] if r["capas"] == n][0])
                 for s, c in casos]
        aprendieron = [r["aprendio"] for _, r in redes
                       if r["aprendio"] is not None]
        mejores = [_mejor(problema, r) for _, r in redes]
        divergieron = [(s, r) for s, r in redes if r["divergio"]]
        divergencias += [(n, s, r) for s, r in divergieron]
        lineas.append(
            f"  {str(n) + (' capa' if n == 1 else ' capas'):<10}"
            f"{redes[0][1]['parametros']:>8}"
            f"{len(aprendieron):>6}/{len(redes)}"
            f"{(statistics.median(aprendieron) if aprendieron else float('nan')):>6.0f}"
            f"{statistics.median(mejores):>10.4f}{min(mejores):>9.4f}"
            f"{max(mejores):>9.4f}{len(divergieron):>5}")
    for n, s, r in divergencias:
        lineas.append(f"  divergencia: {n} capa{'s' if n > 1 else ''}, semilla "
                      f"{s}, época {r['epoca_divergencia']}: {r['motivo']}")


def escribir_tablas(crudo: dict, dispositivo: str, comprobaciones: list) -> None:
    lineas = [f"capas — RNN simple, tanh, {config.UNIDADES_BASE} unidades, "
              f"1, 2 y 3 capas · {dispositivo}"]
    if comprobaciones:
        lineas.append("")
        lineas.append("COMPROBACIONES")
        lineas += ["  " + c for c in comprobaciones]
    for problema, perilla in CASOS:
        tabla_de_un_caso(crudo, problema, perilla, dispositivo, lineas)
    completos = [c for c in CASOS
                 if len(_casos_de(crudo, *c, dispositivo)) == len(SEMILLAS)]
    lineas.append("")
    lineas.append(f"CASOS COMPLETOS: {len(completos)} de {len(CASOS)}")
    segundos = sum(c["segundos"] for c in crudo.values())
    lineas.append(f"TIEMPO — {len(crudo)} corridas, {segundos / 60:.1f} minutos "
                  f"en total")
    texto = "\n".join(lineas) + "\n"
    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    RUTA_TABLAS.write_text(texto)
    print(texto)


def main() -> int:
    analizador = argparse.ArgumentParser(description=__doc__)
    analizador.add_argument("--cpu", action="store_true", help="fuerza la CPU")
    analizador.add_argument("--largos", action="store_true",
                            help="solo los cuatro casos largos")
    analizador.add_argument("--un-caso", action="store_true",
                            help="una corrida por problema, la semilla 42, "
                                 "para estimar el total")
    analizador.add_argument("--solo-tablas", action="store_true",
                            help="rehace las tablas con lo que ya está medido")
    opciones = analizador.parse_args()
    dispositivo = config.DISPOSITIVO_CPU
    if not opciones.cpu and torch.cuda.is_available():
        dispositivo = config.DISPOSITIVO_GPU
    print(f"capas — {dispositivo}", flush=True)
    crudo = cargar_crudo()
    comprobaciones = []
    if opciones.solo_tablas and RUTA_TABLAS.exists():
        # Las comprobaciones de la última corrida, tal como quedaron escritas.
        previas = RUTA_TABLAS.read_text().split("\n")
        if "COMPROBACIONES" in previas:
            for linea in previas[previas.index("COMPROBACIONES") + 1:]:
                if not linea.startswith("  "):
                    break
                comprobaciones.append(linea.strip())
    if not opciones.solo_tablas:
        bien, comprobaciones = comprobar(dispositivo)
        if not bien:
            print("\nUna comprobación falló; no se corre nada más.")
            return 1
        if opciones.un_caso:
            # Una sola corrida por problema, la del caso más largo de cada uno,
            # y en un archivo aparte para que no cuente como lo medido.
            return estimar(dispositivo)
        casos = LARGOS if opciones.largos else CASOS
        todas_las_corridas(crudo, casos, SEMILLAS, dispositivo)
    escribir_tablas(crudo, dispositivo, comprobaciones)
    return 0


def estimar(dispositivo: str) -> int:
    """Una corrida de cada problema (la perilla más larga y la semilla 42), sin
    guardar nada, y la proyección del total a las 105 corridas: cada corrida
    mide las tres redes de un caso y semilla, y el total son siete casos por
    cinco semillas. Los casos de la misma familia cuestan casi lo mismo, así que
    se proyecta con el costo del largo de cada familia y se dice que es un
    techo para el corto."""
    familias = {"suma": ((50, 100), 100), "parentesis": ((40, 80), 80),
                "manchas": ((66, 132), 132), "texto": ((100,), 100)}
    total = 0.0
    for problema, (perillas, largo) in familias.items():
        t = corrida(problema, largo, SEMILLA_DE_LA_COMPROBACION,
                    dispositivo)["segundos"]
        print(f"  {problema} {SIMBOLO_PERILLA[problema]}={largo}: {t:.0f} s por "
              f"corrida", flush=True)
        total += t * len(perillas) * len(SEMILLAS)
    print(f"\nProyección de las {len(CASOS) * len(SEMILLAS)} corridas, con el "
          f"costo del caso largo para el corto (un techo): {total / 60:.0f} "
          f"minutos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
