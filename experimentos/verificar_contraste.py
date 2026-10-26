"""
experimentos/verificar_contraste.py — TalleRNN
Arnés de los colores: comprueba que todo texto que se escribe del color de una
red se lee sobre el fondo de su panel, en los cuatro módulos.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/verificar_contraste.py

Por qué un arnés y no mirar la pantalla. Que un texto "se lee" es justo lo que
no se juzga mirando: depende de la pantalla, del brillo y de la vista de quien
mira, y el que eligió el color ya sabe qué dice. El contraste es un número que
no depende de nada de eso, así que se mide.

Qué se mide. El cociente de contraste de WCAG 2: (L1 + 0.05) / (L2 + 0.05),
donde L es la luminancia relativa del color, la suma de sus tres componentes
linealizadas con los pesos 0.2126, 0.7152 y 0.0722. El criterio es 3 a 1, que es
el que WCAG pide para el texto grande y para los elementos de interfaz; los
rótulos de las redes van en el tamaño de los rótulos del programa y no son texto
corrido.

Contra qué fondo. Contra `config.COLOR_FONDO`, que es el de los cuatro paneles y
el de la banda de arriba, y contra `config.COLOR_FONDO_GRAFICA`, que es el del
interior de las gráficas y es más claro: un texto claro se lee peor sobre el
fondo más claro, así que el que manda es el peor de los dos.

Qué textos entran. Los de las tablas de los módulos, que son los nombres de las
redes en el rótulo de su mapa, en la leyenda de la señal de error, en la leyenda
del panel de curvas y en su fila de la tabla del resumen; el rojo de la
divergencia, que sustituye al color de la red cuando explotó; y el gris oscuro
del texto corriente, que es el de las cifras de las casillas.

El control negativo es el degradado que el módulo Unidades tenía antes, cuyo
extremo claro —`#B5D4F4`— daba 1.39 a 1: si pasara, el arnés no distinguiría un
color legible de uno que no lo es.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import enjambre as gen

# Criterio, fijado antes de medir.
CONTRASTE_MINIMO = 3.0

# El control negativo: el extremo claro del degradado que el módulo Unidades
# tenía antes de medirse, y el siguiente. Están aquí escritos a mano y no leídos
# de `config` precisamente porque ya no están en `config`.
CONTROL_NEGATIVO = (("el azul claro de 16 unidades", (181, 212, 244, 255)),
                    ("el azul medio de 32 unidades", (133, 183, 235, 255)))


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    marca = "ok  " if veredicto else "FALLA"
    print(f"  [{marca}] {etiqueta}{(' — ' + detalle) if detalle else ''}")
    return veredicto


def luminancia(color) -> float:
    """La luminancia relativa de un color de 0 a 255, como la define WCAG 2:
    cada componente se lleva de la escala de la pantalla a la escala lineal de
    la luz y se suman con los pesos del ojo.

    La cuarta componente, si viene, no entra: la opacidad no es del color sino
    de cómo se mezcla con lo que hay detrás, y de eso se ocupa `mezclar`."""
    partes = []
    for valor in color[:3]:
        proporcion = valor / 255.0
        partes.append(proporcion / 12.92 if proporcion <= 0.04045
                      else ((proporcion + 0.055) / 1.055) ** 2.4)
    return 0.2126 * partes[0] + 0.7152 * partes[1] + 0.0722 * partes[2]


def contraste(color, fondo) -> float:
    """El cociente de contraste entre dos colores, el mayor entre el menor.
    Va de 1 —el mismo color— a 21, el negro sobre el blanco."""
    uno, otro = luminancia(color), luminancia(fondo)
    claro, oscuro = max(uno, otro), min(uno, otro)
    return (claro + 0.05) / (oscuro + 0.05)


def mezclar(color, fondo, alfa: int):
    """El color que se ve cuando se escribe `color` con esa opacidad sobre
    `fondo`. Dear PyGui mezcla en la escala de la pantalla, componente a
    componente, así que aquí se hace igual."""
    proporcion = alfa / 255.0
    return tuple(round(proporcion * c + (1 - proporcion) * f)
                 for c, f in zip(color[:3], fondo[:3]))


# ── Los textos de color que el programa escribe ──────────────────────────────

def _textos_de_color() -> list:
    """Todos los pares (de qué es, color) que el programa escribe con el color
    de una red o con uno de los dos colores de estado.

    Los de las redes salen de las tablas de `enjambre.py` y no de una lista
    escrita aquí: así un módulo nuevo entra solo, y un color que alguien cambie
    se mide sin que haya que acordarse de este archivo."""
    salida = []
    for modulo in config.MODULOS:
        for valor in gen.valores(modulo):
            salida.append((f"{config.ETIQUETAS_MODULO[modulo]} · "
                           f"{valor.etiqueta}", valor.color))
    salida.append(("el rojo de la divergencia", config.COLOR_DIVERGENTE))
    salida.append(("el gris del texto corriente", config.COLOR_TEXTO))
    salida.append(("el gris de los rótulos", config.COLOR_ATENUADO))
    return salida


def _fondos() -> list:
    return [("el fondo de los paneles", config.COLOR_FONDO),
            ("el fondo de las gráficas", config.COLOR_FONDO_GRAFICA)]


def verificar_textos() -> bool:
    """Cada texto de color contra el peor de los dos fondos."""
    print(f"\nTexto de color sobre el fondo, criterio {CONTRASTE_MINIMO} a 1")
    print("  (se mide contra el fondo de los paneles y el de las gráficas, y "
          "manda el peor)")
    bien = True
    for etiqueta, color in _textos_de_color():
        peor = min(contraste(color, fondo) for _, fondo in _fondos())
        bien &= _linea(f"{etiqueta}: {_hex(color)}",
                       peor >= CONTRASTE_MINIMO, f"{peor:.2f} a 1")
    return bien


def verificar_control() -> bool:
    """El control negativo: los dos colores que el módulo Unidades tenía y que
    no se leían tienen que quedar por debajo del criterio."""
    print("\nControl negativo: el degradado anterior de Unidades")
    bien = True
    for etiqueta, color in CONTROL_NEGATIVO:
        peor = min(contraste(color, fondo) for _, fondo in _fondos())
        bien &= _linea(f"{etiqueta}: {_hex(color)} NO llega al criterio",
                       peor < CONTRASTE_MINIMO, f"{peor:.2f} a 1")
    return bien


def _hex(color) -> str:
    return "#{:02X}{:02X}{:02X}".format(*color[:3])


def informar_opacidad() -> None:
    """Se reporta sin ser criterio: a qué contraste quedaría cada texto si se
    escribiera con menos opacidad, que es lo que el programa hacía con las filas
    que no son la seleccionada.

    Está aquí porque es el número que decidió quitar esa atenuación: con el azul
    de la base, que es el color fijado de la red de referencia (spec §8.7), no
    hay ninguna opacidad que se note y deje el texto por encima del criterio."""
    print("\nSE REPORTA, SIN SER CRITERIO: el contraste con menos opacidad")
    print("   color                          255   230   200   130")
    fondo = config.COLOR_FONDO
    for etiqueta, color in _textos_de_color():
        cifras = "".join(
            f"{contraste(mezclar(color, fondo, alfa), fondo):>6.2f}"
            for alfa in (255, 230, 200, 130))
        print(f"   {etiqueta[:28]:<28} {cifras}")


def main() -> int:
    print("=" * 72)
    print("verificar_contraste.py — que todo texto de color se lea")
    print("=" * 72)
    bien = verificar_textos()
    bien &= verificar_control()
    informar_opacidad()
    print("\n" + "=" * 72)
    print("CONTRASTE: " + ("todo pasa" if bien else "HAY FALLAS"))
    print("=" * 72)
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
