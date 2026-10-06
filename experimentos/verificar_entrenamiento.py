"""
experimentos/verificar_entrenamiento.py — TalleRNN
Arnés de la subtarea §1.3: comprueba que el par entrena de forma reproducible,
que en el módulo Recorte lo único que difiere entre las dos redes es el recorte,
que una red que diverge deja de entrenar sin arrastrar a la otra, y que la copia
de los pesos de una época no se mueve cuando la red sigue entrenando.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/verificar_entrenamiento.py

Las cuatro son de fallo silencioso: una corrida que no se repite, dos redes que
difieren en más de una cosa, una divergencia que contamina a la otra red o una
copia que comparte memoria con la red viva corren limpio y dan números
plausibles. Cada una lleva su control negativo, y el control es siempre un caso
que tiene que fallar: otra semilla, un umbral que sí actúa, una tasa que no
revienta, o los pesos vivos que sí cambian.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import entrenamiento as ent

SEMILLA_A = 1234
SEMILLA_B = 9876
EPOCAS = 2
PERILLA_SUMA = 10

# Criterios, fijados antes de correr.
UMBRAL_INOFENSIVO = 1e9     # tan alto que el recorte no puede actuar
UMBRAL_QUE_ACTUA = 0.01     # por debajo de las normas que se ven en la suma
TASA_ABSURDA = 1e6          # revienta la red A en la primera época


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    marca = "ok  " if veredicto else "FALLA"
    print(f"  [{marca}] {etiqueta}{(' — ' + detalle) if detalle else ''}")
    return veredicto


def _corrida(semilla: int, modulo: str, **extra) -> list:
    """Entrena un par completo y devuelve la pérdida de entrenamiento de cada
    red en cada época."""
    par = ent.crear_par("suma", PERILLA_SUMA, modulo, semilla,
                        epocas=EPOCAS, **extra)
    historia = []
    while not ent.terminado(par):
        historia.append([c["perdida_entrenamiento"] for c in ent.avanzar_epoca(par)])
    return historia


def _pesos_iguales(uno: dict, otro: dict) -> bool:
    if set(uno) != set(otro):
        return False
    return all(torch.equal(uno[n], otro[n]) for n in uno)


# ── 1. La corrida se repite ──────────────────────────────────────────────────

def verificar_reproducibilidad() -> bool:
    print("\nReproducibilidad: suma T=10, módulo Celda, dos épocas")
    una = _corrida(SEMILLA_A, config.MODULO_CELDA)
    dos = _corrida(SEMILLA_A, config.MODULO_CELDA)
    otra = _corrida(SEMILLA_B, config.MODULO_CELDA)

    bien = _linea("misma semilla, pérdidas idénticas época a época",
                  una == dos,
                  f"{[[round(v, 6) for v in e] for e in una]}")
    bien &= _linea("control negativo, otra semilla da pérdidas distintas",
                   una != otra,
                   f"con otra semilla: {[[round(v, 6) for v in e] for e in otra]}")
    return bien


# ── 2. En Recorte, lo único que difiere es el recorte ────────────────────────

def verificar_solo_el_recorte() -> bool:
    print("\nMódulo Recorte: las dos redes difieren solo en el recorte")
    bien = True
    for umbral, debe_coincidir in ((UMBRAL_INOFENSIVO, True),
                                   (UMBRAL_QUE_ACTUA, False)):
        par = ent.crear_par("suma", PERILLA_SUMA, config.MODULO_RECORTE,
                            SEMILLA_A, epocas=EPOCAS, umbral_recorte=umbral)
        partida = _pesos_iguales(par.redes[0].copias[0], par.redes[1].copias[0])
        while not ent.terminado(par):
            ent.avanzar_epoca(par)
        final = _pesos_iguales(par.redes[0].red.state_dict(),
                               par.redes[1].red.state_dict())

        if debe_coincidir:
            bien &= _linea("parten de pesos idénticos", partida)
            bien &= _linea(
                f"con umbral {umbral:g}, que nunca actúa, acaban con pesos "
                f"idénticos", final)
        else:
            bien &= _linea(
                f"control negativo: con umbral {umbral:g}, que sí actúa, acaban "
                f"distintas", not final)
            if final:
                print("    la prueba no distingue: el recorte no cambió nada")
    return bien


# ── 3. Una red diverge y la otra sigue ───────────────────────────────────────

def _correr_con_tasas(tasas) -> tuple:
    par = ent.crear_par("suma", PERILLA_SUMA, config.MODULO_RECORTE, SEMILLA_A,
                        epocas=EPOCAS, tasas_sgd=tasas)
    while not ent.terminado(par):
        ent.avanzar_epoca(par)
    return par


def verificar_divergencia() -> bool:
    print("\nDivergencia: la red que revienta no arrastra a la otra")
    par = _correr_con_tasas((TASA_ABSURDA, config.TASA_SGD_RECORTE))
    a, b = par.redes
    bien = _linea(
        f"con tasa {TASA_ABSURDA:g} en la red A, A queda divergente",
        a.estado == config.ESTADO_DIVERGENTE,
        f"estado {a.estado!r}, motivo {a.motivo!r}, {len(a.historial)} época(s)")
    bien &= _linea(
        "la red B termina sus épocas",
        b.estado == config.ESTADO_TERMINADA and len(b.historial) == EPOCAS,
        f"estado {b.estado!r}, {len(b.historial)} época(s) de {EPOCAS}")
    bien &= _linea(
        "de la época divergente no queda copia de pesos",
        len(a.copias) == len(a.historial),
        f"{len(a.copias)} copias y {len(a.historial)} épocas: la de antes de "
        f"entrenar más las válidas")

    sana = _correr_con_tasas(config.TASA_SGD_RECORTE)
    bien &= _linea(
        f"control negativo: con la tasa provisional {config.TASA_SGD_RECORTE:g}, "
        f"ninguna diverge",
        all(e.estado == config.ESTADO_TERMINADA for e in sana.redes),
        ", ".join(f"{e.etiqueta}: {e.estado}" for e in sana.redes))
    return bien


# ── 4. La copia de pesos no se mueve ─────────────────────────────────────────

def verificar_copias() -> bool:
    print("\nCopia de pesos: la de una época no cambia al entrenar la siguiente")
    par = ent.crear_par("suma", PERILLA_SUMA, config.MODULO_CELDA, SEMILLA_A,
                        epocas=EPOCAS)
    ent.avanzar_epoca(par)

    estado = par.redes[0]
    copia_epoca_1 = estado.copias[1]
    # Referencia propia, clonada aparte: si se comparara la copia contra sí
    # misma, la prueba no podría fallar.
    referencia = {n: t.clone() for n, t in copia_epoca_1.items()}
    vivos_antes = {n: t.detach().clone() for n, t in estado.red.state_dict().items()}

    ent.avanzar_epoca(par)

    bien = _linea("la copia de la época 1 sigue igual elemento a elemento",
                  _pesos_iguales(copia_epoca_1, referencia),
                  f"{len(referencia)} tensores")
    bien &= _linea("control negativo: los pesos vivos de la red sí cambiaron",
                   not _pesos_iguales(estado.red.state_dict(), vivos_antes))
    bien &= _linea("hay una copia por época más la de antes de entrenar",
                   len(estado.copias) == EPOCAS + 1,
                   f"{len(estado.copias)} copias tras {EPOCAS} épocas")
    return bien


def main() -> int:
    print("=" * 72)
    print("verificar_entrenamiento.py — el par de §1.3")
    print("=" * 72)
    bien = verificar_reproducibilidad()
    bien &= verificar_solo_el_recorte()
    bien &= verificar_divergencia()
    bien &= verificar_copias()
    print("\n" + "=" * 72)
    print("ENTRENAMIENTO: " + ("todo pasa" if bien else "HAY FALLAS"))
    print("=" * 72)
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
