"""
experimentos/par.py — TalleRNN
Arnés de consola de la subtarea §1.5: entrena el par de un módulo y va
imprimiendo, época a época y red a red, lo que hace falta para decidir las
constantes que quedan abiertas. Es la herramienta de toda la Etapa 2.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/par.py --problema suma --modulo celda \\
        --perilla 10 --semilla 0

Sin `--epocas` usa las provisionales de `config.py`.

Qué hay en cada fila. La pérdida de entrenamiento y la métrica de prueba de esa
red en esa época, la línea base del problema en las unidades de la métrica, el
estado de la red, y la sonda del gradiente en el primer y el último paso de la
secuencia, calculada sobre la copia de pesos de esa misma época. La fila de la
época cero es la de antes de entrenar: no tiene pérdida de entrenamiento, pero
sí métrica y sonda, y es la que separa lo que produce la arquitectura
inicializada de lo que produce el entrenamiento (spec §5).

La columna g_1 es la norma del gradiente de la pérdida respecto al estado
oculto del primer paso, y g_T la del último. En la LSTM son las del estado
oculto, no las de la celda, porque son las que se comparan con la RNN simple.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import entrenamiento as ent
import sonda

ANCHO_RED = 15


def _argumentos() -> argparse.Namespace:
    analizador = argparse.ArgumentParser(
        description="Entrena el par de un módulo y reporta por época.")
    analizador.add_argument("--problema", required=True,
                            choices=sorted(config.PERILLAS))
    analizador.add_argument("--modulo", required=True, choices=config.MODULOS)
    analizador.add_argument("--perilla", type=int, required=True,
                            help="longitud de la dependencia; los valores del "
                                 "control están en config.PERILLAS")
    analizador.add_argument("--semilla", type=int, default=0)
    analizador.add_argument("--epocas", type=int, default=0,
                            help="por omisión, las provisionales de config.py")
    analizador.add_argument("--dispositivo",
                            default=config.DISPOSITIVO_POR_OMISION,
                            choices=(config.DISPOSITIVO_CPU,
                                     config.DISPOSITIVO_GPU),
                            help="cpu por omisión; con cuda las corridas dejan "
                                 "de ser bit a bit reproducibles")
    return analizador.parse_args()


def _cabecera(par: ent.Par, epocas: int) -> None:
    print(f"problema {par.problema}  módulo {par.modulo}  perilla "
          f"{par.perilla}  semilla {par.semilla}  épocas {epocas}"
          + (f"  dispositivo {par.dispositivo}"
             if par.dispositivo != config.DISPOSITIVO_CPU else ""))
    print(f"redes: A = {par.redes[0].etiqueta}, B = {par.redes[1].etiqueta}")
    print(f"métrica de prueba: {par.nombre_metrica}; línea base "
          f"{par.linea_base_metrica:.6g}")
    print(f"g_1 y g_T: norma del gradiente respecto al estado oculto en el "
          f"primer y el último paso")
    print()
    print(f"{'época':>5}  {'red':<{ANCHO_RED}}  {'J entren.':>11}  "
          f"{'métrica':>11}  {'base':>11}  {'g_1':>11}  {'g_T':>11}  estado")
    print("-" * 94)


def _numero(valor, formato: str = "{:11.5g}") -> str:
    return "          —" if valor is None else formato.format(valor)


def _fila(epoca: int, estado: ent.EstadoRed, par: ent.Par,
          perdida, metrica, medida) -> None:
    g_primero = g_ultimo = None
    if medida is not None:
        g_primero = float(medida["h"][0])
        g_ultimo = float(medida["h"][-1])
    print(f"{epoca:>5}  {estado.etiqueta:<{ANCHO_RED}}  {_numero(perdida)}  "
          f"{_numero(metrica)}  {par.linea_base_metrica:11.5g}  "
          f"{_numero(g_primero, '{:11.4e}')}  {_numero(g_ultimo, '{:11.4e}')}  "
          f"{estado.estado}")


def main() -> int:
    args = _argumentos()
    inicio = time.perf_counter()

    par = ent.crear_par(args.problema, args.perilla, args.modulo, args.semilla,
                        epocas=args.epocas, dispositivo=args.dispositivo)
    epocas = par.epocas_max
    _cabecera(par, epocas)

    # Época cero: los pesos con que arranca cada red, antes de entrenar.
    medidas = sonda.sondear_par(par, 0)
    for estado, medida in zip(par.redes, medidas):
        _, metrica = ent.evaluar(par, estado.red, par.entrada_prueba,
                                 par.objetivo_prueba)
        _fila(0, estado, par, None, metrica, medida)
    print()

    while not ent.terminado(par):
        activas_antes = [e for e in par.redes if e.estado == config.ESTADO_ACTIVA]
        cifras = ent.avanzar_epoca(par)
        medidas = sonda.sondear_par(par, par.epoca)
        por_red = dict(zip((id(e) for e in activas_antes), cifras))
        for estado, medida in zip(par.redes, medidas):
            c = por_red.get(id(estado))
            if c is None:
                continue        # ya había terminado antes de esta época
            _fila(par.epoca, estado, par, c["perdida_entrenamiento"],
                  c["metrica_prueba"], medida)
        print()

    print(f"terminado en {time.perf_counter() - inicio:.1f} s")
    for estado in par.redes:
        cola = estado.historial[-1] if estado.historial else None
        extra = ""
        if cola and "acierto_doble" in cola:
            extra = f", acierto con el doble de longitud {cola['acierto_doble']:.4f}"
        motivo = f" ({estado.motivo})" if estado.motivo else ""
        print(f"  {estado.etiqueta:<{ANCHO_RED}} {estado.estado}{motivo}, "
              f"{len(estado.historial)} época(s){extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
