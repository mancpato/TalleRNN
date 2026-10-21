"""
experimentos/verificar_modelos.py — TalleRNN
Arnés de los modelos: comprueba que las tres celdas tienen el número de
parámetros que su forma obliga, que la LSTM nace como la construye PyTorch y no
con el sesgo de su compuerta de olvido en uno, y que una RNN con ReLU de dos
unidades resuelve la suma exactamente con los pesos que se derivan a mano.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/verificar_modelos.py

Las tres verificaciones son de fallo silencioso —un conteo equivocado, un sesgo
que no es el que se cree o una red que calcula algo plausible pero falso corren
limpio y no se ven en pantalla— y cada una lleva su control negativo:

1. Los conteos. Son dos rutas independientes: `modelos.contar_parametros`
   recorre la red construida, y aquí se escribe la fórmula de la forma de cada
   celda —una matriz por compuerta, una, tres o cuatro— sin mirar la red. El
   control negativo es la misma red con una unidad más: tiene que dar un número
   distinto. Sin él, un `contar_parametros` que devolviera una constante pasaría
   la prueba.
2. La LSTM recién construida. Lo que se comprueba es que el sesgo total de su
   compuerta de olvido NO es uno en todas las unidades, porque desde la
   especificación 1.0 la LSTM va como PyTorch la construye: con 64 unidades el
   sesgo en uno no cambia lo que aprende en la suma, medido en
   `experimentos/celdas_suma.py`, y así la regla es la misma para las tres
   celdas. El control negativo es poner ese sesgo en uno a mano: entonces la
   prueba tiene que fallar, y si no fallara no distinguiría nada.
3. La prueba funcional. El control negativo es el mismo cálculo con la matriz
   recurrente igual a la identidad, que rompe la acumulación y tiene que fallar
   por un margen grande.
"""

import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import datos
import modelos

SEMILLA = 1234

# Cuántas matrices recurrentes apila cada celda: una la RNN simple, tres la GRU
# —reinicio, actualización y candidato— y cuatro la LSTM —entrada, olvido,
# candidato y salida—. Es la ruta independiente del conteo: de aquí sale el
# número esperado, sin preguntarle nada a la red construida.
PUERTAS = {
    modelos.TIPO_RNN: 1,
    modelos.TIPO_GRU: 3,
    modelos.TIPO_LSTM: 4,
}

# Criterios, fijados antes de correr.
TOLERANCIA_FUNCIONAL = 1e-4
MARGEN_CONTROL_NEGATIVO = 0.1
SESGO_DE_CONTROL = 1.0


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    marca = "ok  " if veredicto else "FALLA"
    print(f"  [{marca}] {etiqueta}{(' — ' + detalle) if detalle else ''}")
    return veredicto


# ── 1. Parámetros totales ────────────────────────────────────────────────────

def _parametros_esperados(problema: str, tipo: str, unidades: int,
                          vocabulario: int) -> int:
    """El conteo escrito a mano desde la forma de la red, sin mirarla.

    Por cada compuerta de la celda: una matriz de entrada (unidades × dimensión
    de entrada), una recurrente (unidades × unidades) y dos sesgos de
    `unidades`, porque PyTorch guarda uno para la entrada y otro para el estado.
    Más la capa de salida, y en el texto la incrustación."""
    if problema == "texto":
        dim_entrada = config.DIM_INCRUSTACION
        dim_salida = vocabulario
        incrustacion = vocabulario * config.DIM_INCRUSTACION
    else:
        dim_entrada = config.DIM_ENTRADA[problema]
        dim_salida = config.DIM_SALIDA[problema]
        incrustacion = 0
    puertas = PUERTAS[tipo]
    recurrente = puertas * (unidades * dim_entrada + unidades * unidades
                            + 2 * unidades)
    salida = dim_salida * unidades + dim_salida
    return recurrente + salida + incrustacion


def verificar_conteos(vocabulario: int) -> bool:
    print("\nParámetros totales, con capa de salida e incrustación")
    bien = True
    for problema in ("suma", "parentesis", "manchas", "texto"):
        for tipo in modelos.TIPOS:
            torch.manual_seed(SEMILLA)
            vocab = vocabulario if problema == "texto" else 0
            red = modelos.construir(problema, tipo, vocab)
            esperado = _parametros_esperados(problema, tipo, red.unidades,
                                             vocabulario)
            obtenido = modelos.contar_parametros(red)
            bien &= _linea(f"{problema}, {tipo}: {esperado}",
                           obtenido == esperado,
                           f"salieron {obtenido}")

            # Control negativo: una unidad más tiene que cambiar el número.
            unidades = red.unidades + 1
            dim_entrada = (config.DIM_INCRUSTACION if problema == "texto"
                           else config.DIM_ENTRADA[problema])
            dim_salida = (vocabulario if problema == "texto"
                          else config.DIM_SALIDA[problema])
            otra = modelos.RedRecurrente(
                tipo, dim_entrada, unidades, dim_salida,
                problema in config.PROBLEMAS_TODOS_LOS_PASOS, vocab)
            conteo_otra = modelos.contar_parametros(otra)
            bien &= _linea(
                f"{problema}, {tipo}: control negativo, con {unidades} unidades "
                f"no da {esperado}",
                conteo_otra != esperado,
                f"con una unidad más salen {conteo_otra}")
    return bien


# ── 2. La LSTM recién construida ─────────────────────────────────────────────

def _sesgo_de_olvido(red: modelos.RedRecurrente) -> torch.Tensor:
    """El sesgo TOTAL de la compuerta de olvido, que es la suma de los dos que
    PyTorch guarda: el de la entrada y el del estado se suman antes de pasar por
    la sigmoide, así que mirar uno solo no dice lo que la compuerta ve.

    El orden de las cuatro compuertas en los pesos de PyTorch es entrada,
    olvido, candidato y salida."""
    unidades = red.unidades
    capa = red.recurrente
    return (capa.bias_ih_l0[unidades:2 * unidades]
            + capa.bias_hh_l0[unidades:2 * unidades])


def verificar_olvido() -> bool:
    """La LSTM va con la inicialización de PyTorch: el sesgo de su compuerta de
    olvido no está puesto en uno.

    Reemplaza a la comprobación de D48, que exigía justo lo contrario. Con 64
    unidades el sesgo en uno no cambia lo que la LSTM aprende en la suma, así
    que la regla pasa a ser la misma para las tres celdas (spec §4.1).

    Qué distingue esta prueba, que es lo que importa de ella. Con la
    inicialización por omisión los dos sesgos salen de una uniforme entre
    −1/√H y 1/√H, así que su suma cae en un intervalo alrededor del cero y es
    distinta en cada unidad. El control negativo pone el sesgo en uno a mano
    sobre la misma red: ahí la prueba tiene que fallar."""
    print("\nLa compuerta de olvido de la LSTM, sin tocar")
    bien = True
    for problema in ("suma", "parentesis", "manchas"):
        torch.manual_seed(SEMILLA)
        red = modelos.construir(problema, modelos.TIPO_LSTM)
        total = _sesgo_de_olvido(red)
        constante = bool(torch.allclose(
            total, torch.full_like(total, SESGO_DE_CONTROL)))
        bien &= _linea(
            f"{problema}: el sesgo total del olvido NO está en "
            f"{SESGO_DE_CONTROL}",
            not constante,
            f"de {float(total.min()):.4f} a {float(total.max()):.4f} en las "
            f"{red.unidades} unidades")

        # Control negativo: puesto a mano en uno, la prueba de arriba falla.
        with torch.no_grad():
            unidades = red.unidades
            red.recurrente.bias_ih_l0[unidades:2 * unidades] = SESGO_DE_CONTROL
            red.recurrente.bias_hh_l0[unidades:2 * unidades] = 0.0
        forzado = _sesgo_de_olvido(red)
        bien &= _linea(
            f"{problema}: control negativo, con el sesgo puesto en "
            f"{SESGO_DE_CONTROL} la prueba distingue",
            bool(torch.allclose(forzado, torch.full_like(
                forzado, SESGO_DE_CONTROL))),
            f"de {float(forzado.min()):.4f} a {float(forzado.max()):.4f}")
    return bien


# ── 3. La solución exacta de la suma con dos unidades ReLU ───────────────────

def _red_a_mano(recurrente_identidad: bool) -> modelos.RedRecurrente:
    """La red de dos unidades ReLU que resuelve la suma, con los pesos escritos
    a mano:

        a_t = ReLU(x_t + m_t - 1)        la primera unidad, sin recurrencia:
                                         vale x_t donde hay marca y 0 donde no
        s_t = ReLU(s_{t-1} + a_{t-1})    la segunda acumula la primera con un
                                         paso de retraso
        y   = a_T + s_T                  la salida suma las dos, para incluir
                                         el último paso

    La capa recurrente se cambia por una con ReLU después de construir la red,
    porque el programa solo construye capas con tangente hiperbólica: la ReLU
    entra con el módulo Activación, y esta comprobación es de aritmética y no
    del programa. Es lo que un arnés puede forzar y la interfaz no ofrece.

    Con `recurrente_identidad` se pone la identidad en lugar de la matriz
    correcta: la segunda unidad deja de recibir a la primera y la acumulación se
    rompe. Es el control negativo."""
    red = modelos.RedRecurrente(modelos.TIPO_RNN, dim_entrada=2, unidades=2,
                                dim_salida=1)
    red.recurrente = nn.RNN(2, 2, batch_first=True, nonlinearity="relu")
    recurrente = (torch.eye(2) if recurrente_identidad
                  else torch.tensor([[0.0, 0.0], [1.0, 1.0]]))
    with torch.no_grad():
        red.recurrente.weight_ih_l0.copy_(torch.tensor([[1.0, 1.0], [0.0, 0.0]]))
        red.recurrente.bias_ih_l0.copy_(torch.tensor([-1.0, 0.0]))
        red.recurrente.weight_hh_l0.copy_(recurrente)
        red.recurrente.bias_hh_l0.zero_()
        red.salida.weight.copy_(torch.tensor([[1.0, 1.0]]))
        red.salida.bias.zero_()
    return red


def verificar_funcional() -> bool:
    print("\nLa suma resuelta a mano, 2000 muestras de prueba con T=200")
    d = datos.cargar_suma(SEMILLA, 200)
    entrada, objetivo = d.entrada_prueba, d.objetivo_prueba

    with torch.no_grad():
        error = float((_red_a_mano(False)(entrada) - objetivo).abs().max())
        error_control = float((_red_a_mano(True)(entrada) - objetivo).abs().max())

    bien = _linea(
        f"error absoluto máximo menor que {TOLERANCIA_FUNCIONAL}",
        error < TOLERANCIA_FUNCIONAL,
        f"salió {error:.3e}")
    bien &= _linea(
        f"control negativo, con la identidad el error pasa de "
        f"{MARGEN_CONTROL_NEGATIVO}",
        error_control > MARGEN_CONTROL_NEGATIVO,
        f"salió {error_control:.4f}")
    if error_control <= MARGEN_CONTROL_NEGATIVO:
        print("    la prueba no distingue: con la matriz equivocada también "
              "acierta")
    return bien


def main() -> int:
    print("=" * 72)
    print("verificar_modelos.py — las tres celdas")
    print("=" * 72)

    corpus = datos.cargar_texto(SEMILLA, config.PERILLAS["texto"][0])
    vocabulario = len(corpus.vocabulario)
    print(f"\nVocabulario medido en el corpus: {vocabulario} símbolos; es el que "
          f"entra\nen el conteo del texto, no una constante escrita a mano.")

    bien = verificar_conteos(vocabulario)
    bien &= verificar_olvido()
    bien &= verificar_funcional()

    print("\n" + "=" * 72)
    print("MODELOS: " + ("todo pasa" if bien else "HAY FALLAS"))
    print("=" * 72)
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
