"""
experimentos/verificar_espectro.py — TalleRNN
Arnés del espectro de la matriz recurrente: comprueba que los eigenvalores y el
mayor valor singular que `espectro.py` calcula son los de esa matriz, y que los
que la pantalla enseña son los de la época y la red que dice.

Se corre desde la raíz del repositorio, con el entorno activado:

    PYTHONPATH=. python experimentos/verificar_espectro.py

Las tres comprobaciones son de fallo silencioso. Unos eigenvalores mal
calculados salen igual de plausibles: 64 números complejos dentro de un disco
no se distinguen a ojo de otros 64. Un espectro leído de la copia de pesos
equivocada —la de otra época o la de la otra red— dibuja una nube igual de
razonable, y el único síntoma sería que la vista y la realidad discrepan en el
tercer decimal. Y en el módulo Recorte las dos redes parten de pesos idénticos
(D9), así que sus dos planos tienen que salir idénticos: si difieren, la vista
está leyendo pesos que no son.

Las dos rutas de cada comprobación son distintas de verdad:

- los eigenvalores los da `torch.linalg.eigvals`, y se comprueban con el menor
  valor singular de W - λI, que viene de una descomposición distinta. Ese menor
  valor singular es cero exactamente cuando λ es eigenvalor, así que lo que se
  mide es si la matriz desplazada es singular, sin volver a pedir eigenvalores a
  nadie.
- el mayor valor singular lo da `torch.linalg.svdvals`, y se comprueba con la
  iteración de la potencia sobre WᵀW, que no descompone nada: multiplica y
  normaliza.

Cada una lleva su control negativo, y el control es siempre un caso que tiene
que fallar: un número que no es eigenvalor, un valor singular escalado, o la
copia de pesos de otra época.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import entrenamiento as ent
import espectro
import modelos
import sonda
import visualizador

SEMILLA = 42
PERILLA = 10
EPOCAS = 3

# Criterios, fijados antes de correr. El primero es sobre el menor valor
# singular de W - λI, que es cero en el eigenvalor exacto y se queda en el error
# de redondeo de la descomposición; el desplazamiento del control es cien mil
# veces mayor que ese umbral, así que no hay zona gris entre los dos.
TOLERANCIA_EIGENVALOR = 1e-8
DESPLAZAMIENTO_CONTROL = 1e-3
TOLERANCIA_SINGULAR = 1e-9
FACTOR_CONTROL_SINGULAR = 1.01
# Lo que la pantalla escribe: tres decimales. Dos cifras que coinciden a tres
# decimales se escriben igual.
TOLERANCIA_PANTALLA = 5e-4


def _linea(etiqueta: str, veredicto: bool, detalle: str = "") -> bool:
    marca = "ok  " if veredicto else "FALLA"
    print(f"  [{marca}] {etiqueta}{(' — ' + detalle) if detalle else ''}")
    return veredicto


def _menor_valor_singular_desplazada(matriz: torch.Tensor,
                                     real: float, imaginario: float) -> float:
    """El menor valor singular de W - λI, con λ = real + i·imaginario.

    Es cero exactamente cuando λ es eigenvalor de W: la matriz desplazada tiene
    núcleo no trivial, y el menor valor singular es la distancia de esa matriz a
    las singulares. La ruta es otra que la de `eigvals`, así que un error de
    aquella no se repetiría aquí."""
    unidades = matriz.shape[0]
    identidad = torch.eye(unidades, dtype=torch.complex128)
    desplazada = matriz.to(torch.complex128) - complex(real, imaginario) * identidad
    return float(torch.linalg.svdvals(desplazada)[-1])


def _mayor_singular_por_potencia(matriz: torch.Tensor,
                                 vueltas: int = 2000) -> float:
    """El mayor valor singular por iteración de la potencia sobre WᵀW.

    No descompone nada: multiplica un vector por WᵀW y lo normaliza, y la norma
    converge al cuadrado del mayor valor singular. El vector de partida es fijo
    para que el arnés dé lo mismo en cada corrida, y es el de unos y no uno al
    azar porque tiene componente en todas las direcciones."""
    doble = matriz.double()
    v = torch.ones(doble.shape[1], dtype=torch.float64)
    v = v / v.norm()
    for _ in range(vueltas):
        v = doble.T @ (doble @ v)
        norma = v.norm()
        if norma == 0:
            return 0.0
        v = v / norma
    return float((doble @ v).norm())


def verificar_el_calculo() -> bool:
    """Los eigenvalores y el mayor valor singular de una matriz recurrente son
    los de esa matriz, por dos rutas distintas."""
    print("\nEl cálculo: eigenvalores y mayor valor singular de la matriz")
    bien = True
    for tipo in (modelos.TIPO_RNN, modelos.TIPO_IRNN):
        torch.manual_seed(SEMILLA)
        red = modelos.construir("suma", tipo)
        matriz = espectro.matriz_recurrente(red)
        resultado = espectro.espectro_de_la_matriz(matriz)

        peor = max(_menor_valor_singular_desplazada(matriz, re, im)
                   for re, im in resultado["eigenvalores"])
        bien &= _linea(
            f"{tipo}: los {len(resultado['eigenvalores'])} eigenvalores "
            f"anulan W - λI",
            peor < TOLERANCIA_EIGENVALOR,
            f"el peor menor valor singular es {peor:.2e}, el umbral "
            f"{TOLERANCIA_EIGENVALOR:.0e}")

        # Control negativo: el mismo λ desplazado un milésimo deja de ser
        # eigenvalor, así que la matriz desplazada deja de ser singular.
        re, im = resultado["eigenvalores"][0]
        control = _menor_valor_singular_desplazada(
            matriz, re + DESPLAZAMIENTO_CONTROL, im)
        bien &= _linea(
            f"{tipo}: control negativo, λ + {DESPLAZAMIENTO_CONTROL} no lo "
            f"anula",
            control > TOLERANCIA_EIGENVALOR,
            f"menor valor singular {control:.2e}")

        potencia = _mayor_singular_por_potencia(matriz)
        diferencia = abs(potencia - resultado["mayor_singular"])
        bien &= _linea(
            f"{tipo}: el mayor valor singular coincide con la iteración de la "
            f"potencia",
            diferencia < TOLERANCIA_SINGULAR,
            f"{resultado['mayor_singular']:.9f} contra {potencia:.9f}")
        bien &= _linea(
            f"{tipo}: control negativo, la potencia no da el valor escalado",
            abs(potencia - resultado["mayor_singular"]
                * FACTOR_CONTROL_SINGULAR) > TOLERANCIA_SINGULAR)

        # El mayor módulo es el del primero, porque se devuelven ordenados.
        modulos = [abs(complex(re, im))
                   for re, im in resultado["eigenvalores"]]
        bien &= _linea(
            f"{tipo}: el mayor módulo es el del primer eigenvalor",
            abs(max(modulos) - resultado["mayor_modulo"]) < TOLERANCIA_SINGULAR
            and modulos[0] == max(modulos),
            f"{resultado['mayor_modulo']:.6f}")

    # La IRNN arranca con la identidad, así que sus 64 eigenvalores valen uno y
    # su mayor valor singular también. Es el caso con respuesta conocida de
    # antemano, y el que la pantalla tiene que escribir como 1.000.
    torch.manual_seed(SEMILLA)
    irnn = modelos.construir("suma", modelos.TIPO_IRNN)
    suyo = espectro.espectro_de_la_red(irnn)
    bien &= _linea(
        "la IRNN recién construida tiene todos sus eigenvalores en el uno",
        all(abs(re - 1.0) < 1e-12 and abs(im) < 1e-12
            for re, im in suyo["eigenvalores"])
        and abs(suyo["mayor_singular"] - 1.0) < 1e-12,
        f"{len(suyo['eigenvalores'])} eigenvalores, mayor valor singular "
        f"{suyo['mayor_singular']:.6f}")

    # La LSTM no tiene una sola matriz recurrente y eso no es un error.
    torch.manual_seed(SEMILLA)
    lstm = modelos.construir("suma", modelos.TIPO_LSTM)
    bien &= _linea("la LSTM no da espectro, y no lanza al pedirlo",
                   espectro.espectro_de_la_red(lstm) is None)
    return bien


def verificar_lo_que_llega_a_la_pantalla() -> bool:
    """El espectro que el paquete del hilo visual trae es el de la copia de
    pesos de esa época y esa red, a los tres decimales que la pantalla
    escribe."""
    print("\nEl camino hasta la pantalla: el espectro es el de su época")
    par = ent.crear_par("suma", PERILLA, config.MODULO_INICIALIZACION,
                        SEMILLA, epocas=EPOCAS)
    while not ent.terminado(par):
        ent.avanzar_epoca(par)

    entrada, objetivo = sonda.lote_de_sonda(par.datos_problema, "suma")
    bien = True
    for epoca in (0, EPOCAS):
        peticion = visualizador.PeticionVisual(
            epoca=epoca, problema="suma",
            redes=tuple(visualizador.EntradaRed(
                indice=i, etiqueta=e.etiqueta, tipo=e.red.tipo,
                copia={n: t.to("cpu") for n, t in e.copias[epoca].items()})
                for i, e in enumerate(par.redes)),
            entrada=entrada.to("cpu"), objetivo=objetivo.to("cpu"))
        paquete = visualizador.calcular_paquete(peticion)

        for resultado in paquete.resultados:
            estado = par.redes[resultado.indice]
            # La otra ruta: el espectro calculado aquí, directamente de la copia
            # de pesos de esa época, sin pasar por el hilo visual.
            matriz = estado.copias[epoca]["recurrente.weight_hh_l0"].cpu()
            aparte = espectro.espectro_de_la_matriz(matriz)
            for clave in ("mayor_modulo", "mayor_singular"):
                bien &= _linea(
                    f"época {epoca}, {estado.etiqueta}: {clave}",
                    abs(resultado.espectro[clave] - aparte[clave])
                    < TOLERANCIA_PANTALLA,
                    f"{resultado.espectro[clave]:.6f} contra "
                    f"{aparte[clave]:.6f}")

            # Control negativo: la copia de otra época tiene que discrepar. Si
            # no discrepara, esta comprobación no distinguiría una época de
            # otra y el panel podría estar dibujando pesos viejos.
            otra = EPOCAS if epoca == 0 else 0
            matriz_otra = estado.copias[otra]["recurrente.weight_hh_l0"].cpu()
            de_otra = espectro.espectro_de_la_matriz(matriz_otra)
            bien &= _linea(
                f"época {epoca}, {estado.etiqueta}: control negativo, la "
                f"época {otra} da otra cifra",
                abs(resultado.espectro["mayor_singular"]
                    - de_otra["mayor_singular"]) > TOLERANCIA_PANTALLA,
                f"{resultado.espectro['mayor_singular']:.6f} contra "
                f"{de_otra['mayor_singular']:.6f}")
    return bien


def verificar_recorte_parte_igual() -> bool:
    """En el módulo Recorte las dos redes parten de pesos idénticos (D9), así
    que en la época cero sus dos espectros son el mismo. El control negativo es
    Inicialización, donde las dos redes son distintas por construcción."""
    print("\nRecorte: los dos planos de la época cero son el mismo")
    bien = True
    for modulo, iguales_esperado in ((config.MODULO_RECORTE, True),
                                     (config.MODULO_INICIALIZACION, False)):
        par = ent.crear_par("suma", PERILLA, modulo, SEMILLA, epocas=EPOCAS)
        espectros = [espectro.espectro_de_la_matriz(
            e.copias[0]["recurrente.weight_hh_l0"].cpu()) for e in par.redes]
        iguales = all(
            abs(espectros[0][clave] - espectros[1][clave]) < TOLERANCIA_PANTALLA
            for clave in ("mayor_modulo", "mayor_singular"))
        etiqueta = ("las dos redes de Recorte dan las mismas cifras"
                    if iguales_esperado
                    else "control negativo: en Inicialización no coinciden")
        bien &= _linea(
            etiqueta, iguales == iguales_esperado,
            f"mayor módulo {espectros[0]['mayor_modulo']:.6f} y "
            f"{espectros[1]['mayor_modulo']:.6f}")
    return bien


def main() -> int:
    print("=" * 72)
    print("verificar_espectro.py — los eigenvalores de la matriz recurrente")
    print("=" * 72)
    bien = verificar_el_calculo()
    bien &= verificar_lo_que_llega_a_la_pantalla()
    bien &= verificar_recorte_parte_igual()
    print("\n" + "=" * 72)
    print("ESPECTRO: " + ("todo pasa" if bien else "HAY FALLAS"))
    print("=" * 72)
    return 0 if bien else 1


if __name__ == "__main__":
    sys.exit(main())
