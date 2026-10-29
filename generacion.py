"""
generacion.py — TalleRNN
Las muestras de texto que escribe una red del texto: lee la ventana de una
muestra y sigue escribiendo, carácter a carácter, sorteando cada uno de la
distribución que la red da para el siguiente (spec §5.4, D166).

Con temperatura uno se sortea de la misma distribución que mide la pérdida en
bits, así que lo que la vista enseña y lo que la curva cuenta hablan de lo
mismo. La semilla del sorteo es la misma en cada época y en cada red: lo que
cambia de una época a la siguiente es la red y no la suerte.

La ventana se lee una sola vez con la capa entera, y después cada carácter
sorteado entra por `RedRecurrente.paso` con el estado que dejó el anterior: así
generar ciento veinte caracteres cuesta ciento veinte pasos y no ciento veinte
ventanas.

Este módulo no entrena, no dibuja y no conoce la interfaz; lo llama el hilo
visual con la red reconstruida desde la copia de los pesos.
"""

import torch

import modelos


@torch.no_grad()
def generar(red: modelos.RedRecurrente, ventana: torch.Tensor, largo: int,
            semilla: int, temperatura: float) -> dict:
    """Los `largo` caracteres que la red escribe detrás de `ventana`, una
    secuencia de índices del vocabulario de forma (T,).

    Devuelve {"indices": tupla de índices, "prob_primero": la probabilidad que
    la red dio al primer carácter sorteado}. Esa probabilidad es la de la última
    posición de la ventana, y el arnés la compara con la que da la red viva."""
    if largo < 1:
        raise ValueError(f"hay que generar al menos un carácter; se pidieron "
                         f"{largo}")
    if not temperatura > 0:
        raise ValueError(f"la temperatura tiene que ser positiva; llegó "
                         f"{temperatura}")
    if ventana.dim() != 1 or ventana.numel() < 1:
        raise ValueError(f"la ventana es una secuencia de índices (T,); llegó "
                         f"{tuple(ventana.shape)}")
    if red.incrustacion is None:
        raise ValueError("solo una red del texto, con incrustación, escribe "
                         "texto")

    azar = torch.Generator(device="cpu")
    azar.manual_seed(semilla)
    salida, estado = red.recurrente(red.entrada_recurrente(ventana.unsqueeze(0)))
    indices, prob_primero = [], None
    for numero in range(largo):
        logits = red.salida(salida[:, -1, :])[0]
        prob = torch.softmax(logits.double() / temperatura, dim=-1)
        siguiente = int(torch.multinomial(prob.cpu(), 1, generator=azar))
        if numero == 0:
            prob_primero = float(prob[siguiente])
        indices.append(siguiente)
        if numero + 1 < largo:
            x = torch.tensor([[siguiente]], device=ventana.device)
            salida, estado = red.paso(red.entrada_recurrente(x), estado)
    return {"indices": tuple(indices), "prob_primero": prob_primero}
