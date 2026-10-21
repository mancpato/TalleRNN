"""
experimentos/verificar_entrenamiento.py — TalleRNN
Arnés del bucle del enjambre: comprueba que la corrida se repite con la misma
semilla, que una red que diverge deja de entrenar sin arrastrar a las demás, que
su fila queda marcada y sin copia de pesos, y que la copia de los pesos de una
época no se mueve cuando la red sigue entrenando.

Lo de la generación del enjambre —que cada red es la base cambiada solo en lo
que su valor cambia, y las reglas de las casillas— lo comprueba
`experimentos/verificar_enjambre.py`.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/verificar_entrenamiento.py

Las tres son de fallo silencioso: una corrida que no se repite, una divergencia
que contamina a las demás redes o una copia que comparte memoria con la red viva
corren limpio y dan números plausibles. Cada una lleva su control negativo, y el
control es siempre un caso que tiene que fallar: otra semilla, la tasa de
`config` que no revienta, o los pesos vivos que sí cambian.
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

# Criterio, fijado antes de correr: una tasa con la que la red revienta en la
# primera época. El programa no ofrece cambiar la tasa —Adam con 1e-3 es el
# entorno y no una variable (spec §2)—, así que el arnés la fuerza cambiando el
# optimizador de una red después de construir el enjambre.
TASA_ABSURDA = 1e6
RED_QUE_REVIENTA = 0


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    marca = "ok  " if veredicto else "FALLA"
    print(f"  [{marca}] {etiqueta}{(' — ' + detalle) if detalle else ''}")
    return veredicto


def _corrida(semilla: int) -> list:
    """Entrena un enjambre completo y devuelve la pérdida de entrenamiento de
    cada red en cada época."""
    enj = ent.crear_enjambre("suma", PERILLA_SUMA, config.MODULO_CELDA, semilla,
                             epocas=EPOCAS, dispositivo=config.DISPOSITIVO_CPU)
    historia = []
    while not ent.terminado(enj):
        historia.append([c["perdida_entrenamiento"]
                         for c in ent.avanzar_epoca(enj)])
    return historia


def _pesos_iguales(uno: dict, otro: dict) -> bool:
    if set(uno) != set(otro):
        return False
    return all(torch.equal(uno[n], otro[n]) for n in uno)


# ── 1. La corrida se repite ──────────────────────────────────────────────────

def verificar_reproducibilidad() -> bool:
    print("\nReproducibilidad: suma T=10, módulo Celda, dos épocas")
    una = _corrida(SEMILLA_A)
    dos = _corrida(SEMILLA_A)
    otra = _corrida(SEMILLA_B)

    bien = _linea("misma semilla, pérdidas idénticas época a época",
                  una == dos,
                  f"{[[round(v, 6) for v in e] for e in una]}")
    bien &= _linea("control negativo, otra semilla da pérdidas distintas",
                   una != otra,
                   f"con otra semilla: {[[round(v, 6) for v in e] for e in otra]}")
    return bien


# ── 2. Una red diverge y las demás siguen ────────────────────────────────────

def _correr(tasa_de_una=None):
    """Un enjambre entrenado hasta el final; con `tasa_de_una` se le cambia el
    optimizador a una sola red para que reviente.

    Cambiar el optimizador y no el valor de `config` es a propósito: lo que se
    quiere probar es que UNA red divergente no arrastra a las otras, y para eso
    las otras tienen que entrenar con la tasa de verdad."""
    enj = ent.crear_enjambre("suma", PERILLA_SUMA, config.MODULO_CELDA,
                             SEMILLA_A, epocas=EPOCAS,
                             dispositivo=config.DISPOSITIVO_CPU)
    if tasa_de_una is not None:
        estado = enj.redes[RED_QUE_REVIENTA]
        estado.optimizador = torch.optim.Adam(estado.red.parameters(),
                                              lr=tasa_de_una)
    while not ent.terminado(enj):
        ent.avanzar_epoca(enj)
    return enj


def verificar_divergencia() -> bool:
    print("\nDivergencia: la red que revienta no arrastra a las demás")
    enj = _correr(TASA_ABSURDA)
    reventada = enj.redes[RED_QUE_REVIENTA]
    demas = [e for e in enj.redes if e.indice != RED_QUE_REVIENTA]

    bien = _linea(
        f"con tasa {TASA_ABSURDA:g} en {reventada.etiqueta}, queda divergente",
        reventada.estado == config.ESTADO_DIVERGENTE,
        f"estado {reventada.estado!r}, motivo {reventada.motivo!r}, "
        f"{len(reventada.historial)} época(s)")
    bien &= _linea(
        "las demás terminan sus épocas",
        all(e.estado == config.ESTADO_TERMINADA and len(e.historial) == EPOCAS
            for e in demas),
        ", ".join(f"{e.etiqueta}: {e.estado}, {len(e.historial)} época(s)"
                  for e in demas))
    bien &= _linea(
        "de la época divergente no queda copia de pesos",
        len(reventada.copias) == len(reventada.historial),
        f"{len(reventada.copias)} copias y {len(reventada.historial)} épocas: "
        f"la de antes de entrenar más las válidas")

    sana = _correr()
    bien &= _linea(
        f"control negativo: con la tasa de config, {config.TASA_ADAM:g}, "
        f"ninguna diverge",
        all(e.estado == config.ESTADO_TERMINADA for e in sana.redes),
        ", ".join(f"{e.etiqueta}: {e.estado}" for e in sana.redes))
    return bien


# ── 3. La copia de pesos no se mueve ─────────────────────────────────────────

def verificar_copias() -> bool:
    print("\nCopia de pesos: la de una época no cambia al entrenar la siguiente")
    enj = ent.crear_enjambre("suma", PERILLA_SUMA, config.MODULO_CELDA,
                             SEMILLA_A, epocas=EPOCAS,
                             dispositivo=config.DISPOSITIVO_CPU)
    ent.avanzar_epoca(enj)

    estado = enj.redes[0]
    copia_epoca_1 = estado.copias[1]
    # Referencia propia, clonada aparte: si se comparara la copia contra sí
    # misma, la prueba no podría fallar.
    referencia = {n: t.clone() for n, t in copia_epoca_1.items()}
    vivos_antes = {n: t.detach().clone()
                   for n, t in estado.red.state_dict().items()}

    ent.avanzar_epoca(enj)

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
    print("verificar_entrenamiento.py — el bucle del enjambre")
    print("=" * 72)
    bien = verificar_reproducibilidad()
    bien &= verificar_divergencia()
    bien &= verificar_copias()
    print("\n" + "=" * 72)
    print("ENTRENAMIENTO: " + ("todo pasa" if bien else "HAY FALLAS"))
    print("=" * 72)
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
