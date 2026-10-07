"""
experimentos/costo.py — TalleRNN
Arnés de medición de la subtarea §2.5: cuánto cuesta una época y cuánto la
sonda, en CPU y en GPU, y si una corrida en GPU se repite.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/costo.py

Es un arnés de medición para decidir un diseño, no de verificación: no fija
criterios ni aprueba nada. Lo que se decide con él es dónde conviene hacer los
barridos de la Etapa 2 y si la sonda puede calcularse en cada época.

Dos cuidados al medir en GPU, y sin ellos las cifras no significan nada. El
primero es sincronizar: las llamadas a CUDA vuelven antes de que el cálculo
termine, así que hay que esperar a la tarjeta antes de parar el reloj. El
segundo es calentar: la primera época paga la inicialización de cuDNN y la
reserva de memoria, que no se repiten, así que se corre una época y se tira.
"""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import entrenamiento as ent
import sonda

SEMILLA = 0
EPOCAS_MEDIDAS = 2
CASOS = (("suma", 200), ("texto", 100))


def _esperar(dispositivo: str) -> None:
    if dispositivo == config.DISPOSITIVO_GPU:
        torch.cuda.synchronize()


def _cronometrar(funcion, dispositivo: str, repeticiones: int) -> float:
    """Tiempo medio de `funcion`, en segundos, esperando a la tarjeta."""
    _esperar(dispositivo)
    inicio = time.perf_counter()
    for _ in range(repeticiones):
        funcion()
    _esperar(dispositivo)
    return (time.perf_counter() - inicio) / repeticiones


def medir_tiempos() -> None:
    print("\n1. Tiempo por época y de la sonda, las dos redes del módulo Celda")
    print("   (una época de calentamiento que no se cuenta, y después la media")
    print(f"    de {EPOCAS_MEDIDAS} épocas)")
    dispositivos = [config.DISPOSITIVO_CPU]
    if torch.cuda.is_available():
        dispositivos.append(config.DISPOSITIVO_GPU)

    for problema, perilla in CASOS:
        print(f"\n   {problema}, perilla {perilla}")
        tiempos = {}
        for dispositivo in dispositivos:
            par = ent.crear_par(problema, perilla, config.MODULO_CELDA, SEMILLA,
                                epocas=EPOCAS_MEDIDAS + 1,
                                dispositivo=dispositivo)
            ent.avanzar_epoca(par)                      # calentamiento
            epoca = _cronometrar(lambda: ent.avanzar_epoca(par), dispositivo,
                                 EPOCAS_MEDIDAS)
            sondeo = _cronometrar(lambda: sonda.sondear_par(par, 0),
                                  dispositivo, EPOCAS_MEDIDAS)
            tiempos[dispositivo] = (epoca, sondeo)
            print(f"     {dispositivo:<5} época {epoca:8.3f} s   sonda "
                  f"{sondeo:7.3f} s   ({100 * sondeo / epoca:.1f} % de la época)")
        if len(tiempos) == 2:
            cpu = tiempos[config.DISPOSITIVO_CPU]
            gpu = tiempos[config.DISPOSITIVO_GPU]
            print(f"     la GPU hace la época {cpu[0] / gpu[0]:.2f} veces la "
                  f"velocidad de la CPU, y la sonda {cpu[1] / gpu[1]:.2f}")


def _perdidas(dispositivo: str) -> list:
    par = ent.crear_par("suma", 100, config.MODULO_CELDA, SEMILLA,
                        epocas=EPOCAS_MEDIDAS, dispositivo=dispositivo)
    historia = []
    while not ent.terminado(par):
        historia.extend(c["perdida_entrenamiento"] for c in ent.avanzar_epoca(par))
    return historia


def medir_determinismo() -> None:
    print(f"\n2. Determinismo: dos corridas de {EPOCAS_MEDIDAS} épocas en la "
          f"suma con T=100 y semilla {SEMILLA}")
    for dispositivo in (config.DISPOSITIVO_CPU, config.DISPOSITIVO_GPU):
        if dispositivo == config.DISPOSITIVO_GPU and not torch.cuda.is_available():
            continue
        una, otra = _perdidas(dispositivo), _perdidas(dispositivo)
        iguales = una == otra
        peor = max(abs(a - b) for a, b in zip(una, otra))
        print(f"   {dispositivo:<5} {'idénticas' if iguales else 'DIFIEREN'}; "
              f"mayor diferencia de pérdida {peor:.3e}")
        if not iguales:
            print(f"         una: {[f'{v:.9f}' for v in una]}")
            print(f"         otra: {[f'{v:.9f}' for v in otra]}")


def main() -> int:
    print("=" * 72)
    print("costo.py — CPU contra GPU, para §2.5")
    print("=" * 72)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}, CUDA de torch "
              f"{torch.version.cuda}")
    else:
        print("no hay GPU disponible; solo se mide la CPU")
    medir_tiempos()
    medir_determinismo()
    print("\n" + "=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
