"""
experimentos/verificar_datos.py — TalleRNN
Arnés de la subtarea §1.1: comprueba la reproducibilidad de los conjuntos y
reporta las mediciones de los tres problemas que ya tienen código (suma,
manchas y texto).

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/verificar_datos.py

Dos partes, y solo la primera tiene criterio de aprobado:

1. Reproducibilidad, con control negativo. Construir dos veces con la misma
   semilla y la misma perilla debe dar tensores idénticos; con otra semilla,
   distintos. El segundo caso es el control: si dos semillas distintas dieran
   lo mismo, la primera comprobación no distinguiría nada y pasaría siempre.

   Las manchas no entran en el control negativo y el arnés lo dice: su
   construcción no usa el azar —la serie es un archivo y la partición es por
   fecha—, así que dos semillas distintas tienen que dar lo mismo. Pedirle que
   difiera sería pedirle que falle. De ellas se comprueba solo el determinismo.

2. Mediciones, sin criterio: números que se reportan para decidir después.
"""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import datos


SEMILLA_A = 1234
SEMILLA_B = 9876

# Longitudes con que se ejercitan los paréntesis: las del control más 160, que
# es el doble de la mayor y la que usará la prueba de generalización en
# longitud (spec §4.2).
LONGITUDES_PARENTESIS = tuple(config.PERILLAS["parentesis"]) + (160,)


def _iguales(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and bool(torch.equal(a, b))


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    marca = "ok  " if veredicto else "FALLA"
    print(f"  [{marca}] {etiqueta}{(' — ' + detalle) if detalle else ''}")
    return veredicto


# ── 1. Reproducibilidad ──────────────────────────────────────────────────────

def verificar_suma() -> bool:
    print("\nSuma")
    bien = True
    for pasos in config.PERILLAS["suma"]:
        uno = datos.cargar_suma(SEMILLA_A, pasos)
        dos = datos.cargar_suma(SEMILLA_A, pasos)
        otra = datos.cargar_suma(SEMILLA_B, pasos)

        bien &= _linea(
            f"T={pasos}: misma semilla, tensores idénticos",
            _iguales(uno.entrada_entrenamiento, dos.entrada_entrenamiento)
            and _iguales(uno.objetivo_entrenamiento, dos.objetivo_entrenamiento)
            and _iguales(uno.entrada_prueba, dos.entrada_prueba)
            and _iguales(uno.objetivo_prueba, dos.objetivo_prueba))
        bien &= _linea(
            f"T={pasos}: control negativo, otra semilla difiere",
            not _iguales(uno.entrada_entrenamiento, otra.entrada_entrenamiento))
        bien &= _linea(
            f"T={pasos}: entrenamiento y prueba no comparten semilla derivada",
            not _iguales(uno.entrada_entrenamiento[: config.N_PRUEBA_SINTETICOS],
                         uno.entrada_prueba))
    return bien


def _acumulado(entrada: torch.Tensor) -> torch.Tensor:
    """Profundidad tras cada símbolo, recorriendo la cadena desde la entrada que
    verá la red. Es la ruta independiente de las comprobaciones: la cadena se
    construyó con la tabla de conteos, y aquí se recorre símbolo a símbolo sin
    saber nada de aquella."""
    movimientos = torch.where(entrada[:, :, 0] > 0.5, 1, -1)
    return movimientos.cumsum(dim=1)


def _primera_violacion(acumulado: torch.Tensor) -> torch.Tensor:
    """Posición del primer símbolo que deja la profundidad en negativo, por
    cadena. Devuelve -1 en las cadenas que nunca bajan de cero."""
    negativo = acumulado < 0
    hay = negativo.any(dim=1)
    primera = negativo.to(torch.long).argmax(dim=1)
    return torch.where(hay, primera, torch.full_like(primera, -1))


def verificar_parentesis() -> bool:
    print("\nParéntesis — reproducibilidad")
    bien = True
    for longitud in LONGITUDES_PARENTESIS:
        uno = datos.cargar_parentesis(SEMILLA_A, longitud)
        dos = datos.cargar_parentesis(SEMILLA_A, longitud)
        otra = datos.cargar_parentesis(SEMILLA_B, longitud)
        bien &= _linea(
            f"L={longitud}: misma semilla, tensores idénticos",
            _iguales(uno.entrada_entrenamiento, dos.entrada_entrenamiento)
            and _iguales(uno.objetivo_entrenamiento, dos.objetivo_entrenamiento)
            and _iguales(uno.entrada_prueba, dos.entrada_prueba)
            and _iguales(uno.objetivo_prueba, dos.objetivo_prueba))
        bien &= _linea(
            f"L={longitud}: control negativo, otra semilla difiere",
            not _iguales(uno.entrada_entrenamiento, otra.entrada_entrenamiento))
        bien &= _linea(
            f"L={longitud}: entrenamiento y prueba no comparten semilla derivada",
            not _iguales(uno.entrada_entrenamiento[: config.N_PRUEBA_SINTETICOS],
                         uno.entrada_prueba))
    return bien


def verificar_estructura_parentesis(conjuntos: dict) -> bool:
    """Las cuatro comprobaciones que pide la especificación (§4.2), sobre el
    conjunto de entrenamiento de cada longitud."""
    print("\nParéntesis — las cuatro comprobaciones de §4.2")
    bien = True
    for longitud, d in conjuntos.items():
        entrada = d.entrada_entrenamiento
        etiquetas = d.objetivo_entrenamiento
        acum = _acumulado(entrada)

        es_positivo = etiquetas == config.CLASE_BALANCEADA
        es_negativo = etiquetas == config.CLASE_NO_BALANCEADA
        n_pos = int(es_positivo.sum())
        n_neg = int(es_negativo.sum())
        esperado = config.N_ENTRENAMIENTO // 2

        bien &= _linea(
            f"L={longitud}: clases exactamente mitad y mitad",
            n_pos == esperado and n_neg == esperado,
            f"{n_pos} balanceadas, {n_neg} no balanceadas, se esperaban "
            f"{esperado} de cada una")

        minimo_neg = acum[es_negativo].min(dim=1).values
        minimo_pos = acum[es_positivo].min(dim=1).values
        bien &= _linea(
            f"L={longitud}: ninguna no balanceada lo está",
            bool((minimo_neg < 0).all()),
            f"máximo de los mínimos: {int(minimo_neg.max())}, debe ser menor que 0")
        bien &= _linea(
            f"L={longitud}: control negativo, ninguna balanceada pasa esa prueba",
            bool((minimo_pos == 0).all()) and bool((acum[es_positivo][:, -1] == 0).all()),
            f"{int((minimo_pos < 0).sum())} balanceadas bajarían de cero; "
            f"deben ser 0")

        bien &= _linea(
            f"L={longitud}: toda no balanceada termina en profundidad cero",
            bool((acum[es_negativo][:, -1] == 0).all()),
            "mismo número de paréntesis de cada tipo que una balanceada")

        violaciones = _primera_violacion(acum[es_negativo])
        bien &= _linea(
            f"L={longitud}: toda primera violación cae en la primera mitad",
            bool((violaciones >= 0).all()) and bool((violaciones < longitud // 2).all()),
            f"la más tardía en la posición {int(violaciones.max())}, "
            f"con L/2 = {longitud // 2}")
    return bien


def verificar_manchas() -> bool:
    print("\nManchas solares")
    bien = True
    lineas_base = {}
    for ventana in config.PERILLAS["manchas"]:
        uno = datos.cargar_manchas(ventana)
        dos = datos.cargar_manchas(ventana)
        lineas_base[ventana] = uno.linea_base
        bien &= _linea(
            f"W={ventana}: dos cargas dan tensores idénticos",
            _iguales(uno.entrada_entrenamiento, dos.entrada_entrenamiento)
            and _iguales(uno.objetivo_prueba, dos.objetivo_prueba))
    valores = list(lineas_base.values())
    bien &= _linea(
        "la persistencia no depende de W",
        all(v == valores[0] for v in valores),
        " ".join(f"W={w}:{v:.9f}" for w, v in lineas_base.items()))
    print("  [n/a ] control negativo: las manchas no usan el azar; dos semillas "
          "distintas deben dar lo mismo")
    return bien


def verificar_texto() -> bool:
    print("\nTexto")
    bien = True
    for pasos in config.PERILLAS["texto"]:
        corpus = datos.cargar_texto(SEMILLA_A, pasos)

        g_uno = datos.generador_texto(SEMILLA_A, pasos, epoca=0)
        g_dos = datos.generador_texto(SEMILLA_A, pasos, epoca=0)
        g_otra = datos.generador_texto(SEMILLA_B, pasos, epoca=0)
        g_epoca = datos.generador_texto(SEMILLA_A, pasos, epoca=1)

        ent_uno, obj_uno = corpus.muestrear_entrenamiento(g_uno)
        ent_dos, _ = corpus.muestrear_entrenamiento(g_dos)
        ent_otra, _ = corpus.muestrear_entrenamiento(g_otra)
        ent_epoca, _ = corpus.muestrear_entrenamiento(g_epoca)

        bien &= _linea(
            f"T={pasos}: misma semilla y época, ventanas idénticas",
            _iguales(ent_uno, ent_dos))
        bien &= _linea(
            f"T={pasos}: control negativo, otra semilla difiere",
            not _iguales(ent_uno, ent_otra))
        bien &= _linea(
            f"T={pasos}: otra época difiere",
            not _iguales(ent_uno, ent_epoca))
        bien &= _linea(
            f"T={pasos}: el objetivo es la entrada desplazada un carácter",
            _iguales(ent_uno[:, 1:], obj_uno[:, :-1]))

        otra_carga = datos.cargar_texto(SEMILLA_B, pasos)
        bien &= _linea(
            f"T={pasos}: el conjunto de prueba no depende de la semilla",
            _iguales(corpus.entrada_prueba, otra_carga.entrada_prueba))
    return bien


# Semillas con que se mide el error del predictor que no mira las marcas, y la
# tolerancia con que se compara contra la fórmula. Son cinco conjuntos de
# entrenamiento, 50.000 muestras en total, porque con 2.000 el ruido de la
# medición llega a cuatro milésimas y la comprobación no distinguiría nada.
SEMILLAS_SIN_MARCAS = (11, 22, 33, 44, 55)
TOLERANCIA_SIN_MARCAS = 0.004


def _error_sin_marcas(pasos: int) -> float:
    """El error cuadrático medio, medido, del mejor predictor que suma los
    números de la secuencia sin mirar el canal de la marca.

    Es la ruta independiente de la fórmula de `datos.linea_base_suma_sin_marcas`:
    aquella la deduce de las varianzas, y esta la mide ajustando el predictor
    sobre los tensores que la red va a ver de verdad. Si las dos coinciden, la
    deducción describe estos datos y no otros.

    Lo que el predictor ve son dos números por secuencia: la suma de los valores
    de la primera mitad y la de la segunda, más una constante. No es una
    elección arbitraria: una marca cae en cada mitad, así que promediar cada
    mitad es lo mejor que se puede hacer sin saber dónde están las marcas. El
    canal 1, que es el de la marca, no entra.

    Se ajusta con una semilla y se mide con otras cinco, para que el error no
    sea el del conjunto en que se ajustó."""
    mitad = pasos // 2

    def rasgos(entrada):
        valores = entrada[:, :, 0]
        return torch.stack([valores[:, :mitad].sum(1),
                            valores[:, mitad:].sum(1),
                            torch.ones(valores.shape[0])], dim=1)

    ajuste = datos.cargar_suma(SEMILLA_A, pasos)
    coeficientes = torch.linalg.lstsq(
        rasgos(ajuste.entrada_entrenamiento),
        ajuste.objetivo_entrenamiento.unsqueeze(1)).solution

    errores = []
    for semilla in SEMILLAS_SIN_MARCAS:
        d = datos.cargar_suma(semilla, pasos)
        prediccion = (rasgos(d.entrada_entrenamiento) @ coeficientes).squeeze(1)
        errores.append((prediccion - d.objetivo_entrenamiento) ** 2)
    return float(torch.cat(errores).mean())


def verificar_linea_base_sin_marcas() -> bool:
    """La segunda línea base de la suma, 1/6 - 1/(3T), contra el error medido.

    El criterio se fija antes de medir: la diferencia entre la fórmula y el
    error medido tiene que quedar por debajo de TOLERANCIA_SIN_MARCAS, cuatro
    milésimas, que es unas tres veces el ruido del promedio de 50.000 muestras.

    El control negativo es la comparación contra la otra línea base, 1/6: el
    error medido tiene que quedar LEJOS de ella, porque si las dos rectas
    estuvieran dentro de la tolerancia, esta comprobación pasaría con cualquiera
    de las dos y no distinguiría nada. Solo se aplica donde distingue, es decir
    donde las dos rectas están separadas más que la tolerancia: con T de 100 en
    adelante la diferencia entre ellas baja de las cuatro milésimas, y el arnés
    lo dice en lugar de callarlo. Que se junten no es un defecto de la
    medición: es la lección del panel, que con la dependencia larga sumar sin
    seleccionar ya no ayuda."""
    print("\nSuma — la línea base de sumar sin mirar las marcas")
    bien = True
    for pasos in config.PERILLAS["suma"]:
        formula = datos.linea_base_suma_sin_marcas(pasos)
        medido = _error_sin_marcas(pasos)
        separacion = abs(config.LINEA_BASE_SUMA - formula)
        bien &= _linea(
            f"T={pasos}: la fórmula da {formula:.5f} y lo medido {medido:.5f}",
            abs(medido - formula) < TOLERANCIA_SIN_MARCAS,
            f"diferencia {abs(medido - formula):.5f} < {TOLERANCIA_SIN_MARCAS}")
        if separacion > TOLERANCIA_SIN_MARCAS:
            bien &= _linea(
                f"T={pasos}: control negativo, lo medido no es 1/6",
                abs(medido - config.LINEA_BASE_SUMA) > TOLERANCIA_SIN_MARCAS,
                f"dista {abs(medido - config.LINEA_BASE_SUMA):.5f} de "
                f"{config.LINEA_BASE_SUMA:.5f}")
        else:
            print(f"  [  —  ] T={pasos}: sin control negativo, las dos rectas "
                  f"distan {separacion:.5f} y la tolerancia es "
                  f"{TOLERANCIA_SIN_MARCAS}")
    return bien


# ── 2. Mediciones ────────────────────────────────────────────────────────────

def medir_suma() -> None:
    print("\nSuma — error cuadrático medio de predecir 1 en el conjunto de prueba")
    print(f"  línea base teórica: {config.LINEA_BASE_SUMA:.6f}")
    for pasos in (10, 200):
        d = datos.cargar_suma(SEMILLA_A, pasos)
        ecm = float(((d.objetivo_prueba - 1.0) ** 2).mean())
        print(f"  T={pasos:<4} n={d.objetivo_prueba.numel():<5} ECM={ecm:.6f}")


def _kolmogorov_smirnov(a: torch.Tensor, b: torch.Tensor) -> float:
    """Estadístico de Kolmogórov-Smirnov entre dos muestras: la mayor diferencia
    entre sus funciones de distribución acumuladas. Cero significa
    distribuciones idénticas. Sirve igual para enteros y para cantidades
    continuas. Se calcula aquí porque el entorno no lleva scipy.

    Con cinco mil muestras por clase, el valor crítico al 5 % está en
    1.36 × raíz(2/5000) ≈ 0.027: por debajo de eso la diferencia es ruido de
    muestreo."""
    ordenada_a = a.double().sort().values
    ordenada_b = b.double().sort().values
    puntos = torch.cat((ordenada_a, ordenada_b))
    fa = torch.searchsorted(ordenada_a, puntos, right=True).double() / a.numel()
    fb = torch.searchsorted(ordenada_b, puntos, right=True).double() / b.numel()
    return float((fa - fb).abs().max())


def _resumen(nombre: str, pos: torch.Tensor, neg: torch.Tensor) -> None:
    print(f"    {nombre}, balanceadas:    "
          f"media={float(pos.double().mean()):.4f} "
          f"desviación={float(pos.double().std(unbiased=False)):.4f}")
    print(f"    {nombre}, no balanceadas: "
          f"media={float(neg.double().mean()):.4f} "
          f"desviación={float(neg.double().std(unbiased=False)):.4f}")
    print(f"    Kolmogórov-Smirnov entre las dos: "
          f"{_kolmogorov_smirnov(pos, neg):.4f}")


def medir_parentesis(conjuntos: dict, tiempos: dict) -> None:
    print("\nParéntesis — por longitud, sobre el conjunto de entrenamiento")
    print("  (el KS es ruido de muestreo por debajo de 0.027, el valor crítico")
    print("   al 5 % con cinco mil muestras por clase)")
    for longitud, d in conjuntos.items():
        acum = _acumulado(d.entrada_entrenamiento)
        es_positivo = d.objetivo_entrenamiento == config.CLASE_BALANCEADA
        es_negativo = d.objetivo_entrenamiento == config.CLASE_NO_BALANCEADA

        violaciones = _primera_violacion(acum[es_negativo])
        n_neg = violaciones.numel()
        conteo = torch.bincount(violaciones, minlength=longitud // 2)
        reparto = " ".join(f"p={p}:{int(conteo[p])}"
                           for p in range(0, longitud // 2, 2))
        empiezan_cerrando = float((violaciones == 0).sum()) / n_neg

        print(f"\n  L={longitud}")
        primera, repetida = tiempos[longitud]
        print(f"    construcción: {primera:.3f} s la primera vez (incluye la "
              f"tabla de conteos), {repetida:.3f} s con la tabla ya hecha")
        # Con L grande la cola de alturas improbables es larguísima y no dice
        # nada; se imprimen las que pesan algo y se resume el resto.
        corte = 5e-4
        gruesas = [(h, w) for h, w in zip(d.alturas, d.pesos_alturas) if w >= corte]
        finas = [w for w in d.pesos_alturas if w < corte]
        alturas = " ".join(f"h={h}:{w:.4f}" for h, w in gruesas)
        print(f"    distribución de h con que se construyó: {alturas}")
        if finas:
            plural = "alturas más" if len(finas) > 1 else "altura más"
            print(f"      y {len(finas)} {plural} con peso menor que "
                  f"{corte}, que suman {sum(finas):.6f}")
        print(f"    h excluidas por no admitir no balanceadas: "
              f"{d.alturas_excluidas if d.alturas_excluidas else 'ninguna'}")
        _resumen("profundidad máxima", acum[es_positivo].max(dim=1).values,
                 acum[es_negativo].max(dim=1).values)
        print(f"    distribución de p: {reparto}")
        print(f"    empiezan con ')': {empiezan_cerrando:.4f}")
        _resumen("profundidad media a lo largo de la cadena",
                 acum[es_positivo].double().mean(dim=1),
                 acum[es_negativo].double().mean(dim=1))


def medir_manchas() -> None:
    print("\nManchas solares — por ventana")
    for ventana in config.PERILLAS["manchas"]:
        d = datos.cargar_manchas(ventana)
        primera = d.fechas_objetivo_prueba[0]
        ultima = d.fechas_objetivo_prueba[-1]
        print(f"  W={ventana:<4} entrenamiento={d.objetivo_entrenamiento.numel():<5} "
              f"prueba={d.objetivo_prueba.numel():<4} "
              f"objetivos de prueba {primera[0]}-{primera[1]:02d} a "
              f"{ultima[0]}-{ultima[1]:02d}  persistencia={d.linea_base:.6f}")
    d = datos.cargar_manchas(config.PERILLAS["manchas"][0])
    print(f"  normalización con la serie anterior a "
          f"{config.ANIO_INICIO_PRUEBA_MANCHAS}-{config.MES_INICIO_PRUEBA_MANCHAS:02d}: "
          f"media={d.media:.4f} desviación={d.desviacion:.4f}")
    print(f"  denominador de la métrica (varianza de esa misma serie, ya "
          f"normalizada): {d.varianza_referencia:.6f}")


def medir_texto() -> None:
    print("\nTexto")
    d = datos.cargar_texto(SEMILLA_A, config.PERILLAS["texto"][0])
    print(f"  caracteres del texto limpio: {d.n_caracteres_limpios}")
    print(f"  entrenamiento: {d.corpus_entrenamiento.numel()}  "
          f"prueba: {d.corpus_prueba.numel()}")
    print(f"  tamaño del vocabulario: {len(d.vocabulario)}")
    print(f"  línea base: {d.linea_base:.6f} bits por carácter")
    nombres = [{"\n": "\\n", "\t": "\\t", " ": "espacio"}.get(c, c)
               for c in d.vocabulario]
    print("  vocabulario, en orden:")
    for i in range(0, len(nombres), 16):
        print("    " + " ".join(f"{n:<8}" for n in nombres[i:i + 16]).rstrip())


def main() -> int:
    print("=" * 72)
    print("verificar_datos.py — reproducibilidad y mediciones de §1.1")
    print("=" * 72)
    # Un solo conjunto por longitud, que sirve a las comprobaciones y a las
    # mediciones. Se construyen antes que nada para cronometrar la primera vez
    # de cada longitud, que es la que paga la tabla de conteos; la segunda
    # medida aísla el muestreo, porque la tabla queda en caché.
    conjuntos, tiempos = {}, {}
    for L in LONGITUDES_PARENTESIS:
        inicio = time.perf_counter()
        conjuntos[L] = datos.cargar_parentesis(SEMILLA_A, L)
        primera = time.perf_counter() - inicio
        inicio = time.perf_counter()
        datos.cargar_parentesis(SEMILLA_B, L)
        tiempos[L] = (primera, time.perf_counter() - inicio)

    print("\n--- 1. Reproducibilidad y estructura (con criterio de aprobado) ---")
    bien = verificar_suma()
    bien &= verificar_linea_base_sin_marcas()
    bien &= verificar_parentesis()
    bien &= verificar_estructura_parentesis(conjuntos)
    bien &= verificar_manchas()
    bien &= verificar_texto()

    print("\n--- 2. Mediciones (solo se reportan) ---")
    medir_suma()
    medir_parentesis(conjuntos, tiempos)
    medir_manchas()
    medir_texto()

    print("\n" + "=" * 72)
    print("REPRODUCIBILIDAD: " + ("todo pasa" if bien else "HAY FALLAS"))
    print("=" * 72)
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
