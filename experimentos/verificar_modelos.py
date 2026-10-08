"""
experimentos/verificar_modelos.py — TalleRNN
Arnés de la subtarea §1.2: comprueba que las redes tienen el número de
parámetros que la especificación les asigna, que la IRNN nace con la
inicialización que la define, y que una RNN con ReLU de dos unidades resuelve
la suma exactamente con los pesos que la especificación deriva a mano.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/verificar_modelos.py

Las tres verificaciones son de fallo silencioso —un conteo equivocado, una
matriz que no es la identidad o una red que calcula algo plausible pero falso
corren limpio y no se ven en pantalla— y cada una lleva su control negativo:

1. Los conteos. El control negativo es la misma red con una unidad más en la
   capa recurrente: tiene que dar un número distinto del esperado. Sin él, un
   `contar_parametros` que devolviera una constante pasaría la prueba.
2. La IRNN recién construida. El control negativo es la RNN simple del mismo
   problema: su matriz recurrente no es la identidad ni sus sesgos son cero, así
   que no debe pasar la prueba que la IRNN pasa.
3. La prueba funcional. El control negativo es el mismo cálculo con la matriz
   recurrente igual a la identidad, que rompe la acumulación y tiene que fallar
   por un margen grande.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import datos
import modelos

SEMILLA = 1234

# Parámetros totales de cada red, capa de salida e incrustación incluidas. Son
# los de la tabla de la especificación (§3.1), recalculados con el vocabulario
# real del corpus y con la LSTM del texto en 36 unidades.
CONTEOS = {
    ("suma", modelos.TIPO_RNN): 4417,
    ("suma", modelos.TIPO_LSTM): 4641,
    ("suma", modelos.TIPO_IRNN): 4417,
    ("parentesis", modelos.TIPO_RNN): 4417,
    ("parentesis", modelos.TIPO_LSTM): 4641,
    ("parentesis", modelos.TIPO_IRNN): 4417,
    ("manchas", modelos.TIPO_RNN): 4353,
    ("manchas", modelos.TIPO_LSTM): 4513,
    ("manchas", modelos.TIPO_IRNN): 4353,
    ("texto", modelos.TIPO_RNN): 12700,
    ("texto", modelos.TIPO_LSTM): 12652,
    ("texto", modelos.TIPO_IRNN): 12700,
}

# Criterios, fijados antes de correr.
TOLERANCIA_FUNCIONAL = 1e-4
MARGEN_CONTROL_NEGATIVO = 0.1


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    marca = "ok  " if veredicto else "FALLA"
    print(f"  [{marca}] {etiqueta}{(' — ' + detalle) if detalle else ''}")
    return veredicto


# ── 1. Parámetros totales ────────────────────────────────────────────────────

def verificar_conteos(vocabulario: int) -> bool:
    print("\nParámetros totales, con capa de salida e incrustación")
    bien = True
    for (problema, tipo), esperado in CONTEOS.items():
        torch.manual_seed(SEMILLA)
        vocab = vocabulario if problema == "texto" else 0
        red = modelos.construir(problema, tipo, vocab)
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
            f"{problema}, {tipo}: control negativo, con {unidades} unidades no "
            f"da {esperado}",
            conteo_otra != esperado,
            f"con una unidad más salen {conteo_otra}")
    return bien


# ── 2. La IRNN recién construida ─────────────────────────────────────────────

def _es_identidad(matriz: torch.Tensor) -> bool:
    return bool(torch.equal(matriz, torch.eye(matriz.shape[0], dtype=matriz.dtype)))


def _sesgos_en_cero(capa) -> bool:
    return (bool(torch.equal(capa.bias_ih_l0, torch.zeros_like(capa.bias_ih_l0)))
            and bool(torch.equal(capa.bias_hh_l0, torch.zeros_like(capa.bias_hh_l0))))


def verificar_irnn() -> bool:
    print("\nIRNN recién construida: identidad y sesgos en cero")
    bien = True
    for problema in ("suma", "parentesis", "manchas"):
        torch.manual_seed(SEMILLA)
        irnn = modelos.construir(problema, modelos.TIPO_IRNN)
        matriz = irnn.recurrente.weight_hh_l0
        bien &= _linea(
            f"{problema}: la matriz recurrente es exactamente la identidad",
            _es_identidad(matriz),
            f"{tuple(matriz.shape)}, traza {float(matriz.trace()):.1f} de "
            f"{matriz.shape[0]}")
        bien &= _linea(f"{problema}: los dos sesgos son exactamente cero",
                       _sesgos_en_cero(irnn.recurrente))

        # Control negativo: la RNN simple del mismo problema no puede pasarlas.
        torch.manual_seed(SEMILLA)
        rnn = modelos.construir(problema, modelos.TIPO_RNN)
        bien &= _linea(
            f"{problema}: control negativo, la RNN simple no cumple ninguna de "
            f"las dos",
            not _es_identidad(rnn.recurrente.weight_hh_l0)
            and not _sesgos_en_cero(rnn.recurrente))
    return bien


# ── 3. La solución exacta de la suma con dos unidades ReLU ───────────────────

def _red_a_mano(recurrente_identidad: bool) -> modelos.RedRecurrente:
    """La red de dos unidades ReLU que resuelve la suma, con los pesos de la
    especificación (§3.2) escritos a mano:

        a_t = ReLU(x_t + m_t - 1)        la primera unidad, sin recurrencia:
                                         vale x_t donde hay marca y 0 donde no
        s_t = ReLU(s_{t-1} + a_{t-1})    la segunda acumula la primera con un
                                         paso de retraso
        y   = a_T + s_T                  la salida suma las dos, para incluir
                                         el último paso

    Con `recurrente_identidad` se pone la identidad en lugar de la matriz
    correcta: la segunda unidad deja de recibir a la primera y la acumulación se
    rompe. Es el control negativo."""
    red = modelos.RedRecurrente(modelos.TIPO_IRNN, dim_entrada=2, unidades=2,
                                dim_salida=1)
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


def verificar_olvido() -> bool:
    """El sesgo total de la compuerta de olvido de la LSTM, que D48 pone en uno.

    Lo que se comprueba es la SUMA de los dos sesgos que PyTorch guarda para esa
    compuerta, porque es la que la compuerta ve: el de la entrada y el del
    estado se suman antes de pasar por la sigmoide. Comprobar solo uno de los dos
    dejaría pasar una inicialización que puso uno en uno y dejó el otro con el
    valor que la inicialización por omisión le diera.

    El control negativo son las otras tres compuertas: entrada, candidato y
    salida tienen que seguir con la inicialización de PyTorch, que reparte los
    sesgos en un intervalo alrededor del cero. Si salieran también en uno, esta
    comprobación no distinguiría entre tocar la compuerta de olvido y tocarlas
    todas, y lo segundo cambiaría la red entera sin que nada avise."""
    print("\nLa compuerta de olvido de la LSTM")
    bien = True
    for problema in ("suma", "parentesis", "manchas"):
        red = modelos.construir(problema, modelos.TIPO_LSTM)
        unidades = red.unidades
        capa = red.recurrente
        total = (capa.bias_ih_l0[unidades:2 * unidades]
                 + capa.bias_hh_l0[unidades:2 * unidades])
        bien &= _linea(
            f"{problema}: el sesgo total del olvido es "
            f"{config.SESGO_OLVIDO_LSTM} en las {unidades} unidades",
            bool(torch.allclose(total, torch.full_like(
                total, config.SESGO_OLVIDO_LSTM))),
            f"de {float(total.min()):.4f} a {float(total.max()):.4f}")

        # El control negativo: las otras tres compuertas, sin tocar.
        otras = torch.cat([
            capa.bias_ih_l0[:unidades] + capa.bias_hh_l0[:unidades],
            capa.bias_ih_l0[2 * unidades:] + capa.bias_hh_l0[2 * unidades:]])
        bien &= _linea(
            f"{problema}: control negativo, las otras tres compuertas NO están "
            f"en {config.SESGO_OLVIDO_LSTM}",
            not bool(torch.allclose(otras, torch.full_like(
                otras, config.SESGO_OLVIDO_LSTM))),
            f"de {float(otras.min()):.4f} a {float(otras.max()):.4f}")

    # Y que la RNN simple no tiene compuerta que tocar.
    red = modelos.construir("suma", modelos.TIPO_RNN)
    try:
        red.inicializar_olvido()
        bien &= _linea("la RNN simple rechaza la inicialización del olvido",
                       False, "no lanzó")
    except RuntimeError:
        bien &= _linea("la RNN simple rechaza la inicialización del olvido",
                       True)
    return bien


def main() -> int:
    print("=" * 72)
    print("verificar_modelos.py — los modelos de §1.2")
    print("=" * 72)

    corpus = datos.cargar_texto(SEMILLA, config.PERILLAS["texto"][0])
    vocabulario = len(corpus.vocabulario)
    print(f"\nVocabulario medido en el corpus: {vocabulario} símbolos; es el que "
          f"entra\nen el conteo del texto, no una constante escrita a mano.")

    bien = verificar_conteos(vocabulario)
    bien &= verificar_irnn()
    bien &= verificar_olvido()
    bien &= verificar_funcional()

    print("\n" + "=" * 72)
    print("MODELOS: " + ("todo pasa" if bien else "HAY FALLAS"))
    print("=" * 72)
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
