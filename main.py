"""
main.py — TalleRNN
El arranque y el bucle de dibujo. Crea el contexto de Dear PyGui, construye la
interfaz, levanta los dos hilos con el primer enjambre cargado y ejecuta el
bucle a mano, un fotograma a la vez.

El bucle no entrena. En cada fotograma recoge lo que el hilo de entrenamiento
publicó —las cifras de la época, una divergencia, el fin de la corrida— y los
paquetes que el hilo visual devolvió, y después pinta lo que ese estado dice.
Entrenar dentro del bucle fue el diseño que TalleCNN descartó: una época es mucho más
larga que un fotograma, así que la ventana quedaría quieta toda la época.

La cola de callbacks se gestiona a mano, y eso no es un detalle. Por omisión
Dear PyGui ejecuta los callbacks en un hilo propio; está medido en TalleCNN, con
una impresión del nombre del hilo. Con un hilo propio, un clic podría rehacer el
par mientras este bucle lo está leyendo para dibujarlo. Gestionándola a mano los
callbacks corren aquí, en este hilo y en el punto del fotograma que se decide
abajo. El precio es que un callback lento congela el dibujo mientras corre, y de
ahí que Detener ceda fotogramas mientras espera al hilo de entrenamiento.
"""

import dearpygui.dearpygui as dpg
import torch

import app
import config
import estados
import ui


def _redondear_subnormales() -> None:
    """Pide que las operaciones en float32 redondeen a cero los subnormales,
    los números menores que 2^-126 en valor absoluto.

    Por qué. Medido con `experimentos/costo_enjambre.py`: en la CPU, el
    gradiente de una RNN tanh con T=200 se desvanece hasta los subnormales, y en
    un i5-7400 cada operación con un subnormal cuesta mucho más que una con un
    número normal. Una época de la RNN tanh de 128 unidades pasaba de 1.90 s con
    T=100 a 19.89 s con T=200, y con el redondeo pasa a 3.81 s; la corrida
    completa de sesenta épocas baja de 11.0 a 3.9 minutos. Lo que se paga por
    ello es nada: con la misma semilla, la pérdida de las sesenta épocas sale
    idéntica bit a bit con el redondeo y sin él, porque lo que se tira son
    componentes del gradiente de 1e-40 frente a pesos del orden de la décima.

    Por qué aquí, lo primero de todo, y no donde se construye el enjambre.
    `torch.set_flush_denormal` cambia el modo de redondeo del hilo que lo llama
    y de ningún otro, y los hilos nuevos heredan el modo del hilo que los creó.
    Llamarlo una vez que los hilos existen deja sin redondear lo que hagan
    ellos, que es la mayor parte: medido en un tensor de 100 000 000 de
    componentes subnormales con cuatro hilos de trabajo, pedido después quedan
    75 000 000 sin redondear —tres cuartos, uno por cada hilo que no es el
    principal— y pedido antes quedan cero. Desde aquí lo heredan los cuatro
    sitios donde se calcula: este hilo, que construye el enjambre; el hilo de
    entrenamiento; el hilo visual; y los hilos de trabajo de PyTorch, que se
    crean solos en la primera operación que se reparte.

    Si PyTorch no lo acepta se avisa y se sigue sin redondeo, como con la GPU
    que no calcula: el programa funciona igual, solo más despacio en la CPU con
    T grande. Lo que no se hace es seguir en silencio, porque entonces los
    tiempos de una máquina no se podrían comparar con los de otra.

    En Linux está comprobado por `experimentos/verificar_redondeo.py`. En
    Windows no: hasta donde se sabe, allí un hilo nuevo no hereda el modo del
    que lo crea, y eso se mira en la etapa de portabilidad."""
    if torch.set_flush_denormal(True):
        print("[subnormales] redondeados a cero en todo el proceso")
    else:
        print("[subnormales] PyTorch no acepta redondearlos: en la CPU, una "
              "época con la perilla en su extremo puede tardar varias veces "
              "más de lo medido")


def _fotograma():
    """Dibuja un fotograma suelto, para que la ventana siga contestando mientras
    algo largo bloquea el bucle: cargar el enjambre o esperar a que el hilo de
    entrenamiento acabe la época que tiene a medias. Sin esto, el gestor de
    ventanas da la ventana por colgada y la marca como que no responde (I36 de
    TalleCNN).

    Solo dibuja: no ejecuta la cola de callbacks. Los clics que el alumno haga
    durante la espera se quedan en la cola y corren en la primera vuelta del
    bucle, cuando la espera ya terminó. Ejecutarlos aquí dejaría que un clic
    rehiciera el enjambre a media carga, que es la carrera que la gestión
    callbacks cierra."""
    dpg.render_dearpygui_frame()


def main():
    # El redondeo de los subnormales, antes de cualquier otra cosa: tiene que
    # ir delante de la primera operación con tensores —que es la prueba del
    # dispositivo, dentro de `leer_linea_de_comandos`— y delante de los dos
    # hilos, que heredan el modo de este.
    _redondear_subnormales()

    # Las opciones de la línea de comandos antes de nada más: deciden el
    # dispositivo, y el enjambre se construye con él.
    app.leer_linea_de_comandos()

    dpg.create_context()
    dpg.configure_app(manual_callback_management=True)

    ui.construir_ventana_raiz(entre_fases=_fotograma)

    dpg.create_viewport(title=config.TITULO_VENTANA,
                        width=config.ANCHO_DEF, height=config.ALTO_DEF,
                        min_width=config.ANCHO_MIN,
                        min_height=config.ALTO_MIN)
    # Tres parámetros y no dos: es la firma con que esto está verificado en
    # TalleCNN, y el ancho y el alto llegan dentro del segundo.
    dpg.set_viewport_resize_callback(
        lambda sender, datos, extra: ui.al_redimensionar(datos[0], datos[1]))

    dpg.setup_dearpygui()
    dpg.set_viewport_clear_color(config.COLOR_FONDO)
    dpg.show_viewport()

    # El enjambre se carga con la ventana ya visible, cediendo un fotograma
    # entre fases. La primera vez bloquea un segundo largo, porque es donde
    # PyTorch acaba de calentarse.
    app.arrancar(entre_fases=_fotograma)

    # El orden del fotograma está fijado y cada paso está donde está por algo:
    #
    #   procesar_cambio       atiende el cambio de problema, perilla, módulo o
    #                         semilla que un clic dejó anotado en el fotograma
    #                         anterior. Va lo primero, por delante incluso de
    #                         ejecutar los clics, y ese orden es lo que hace
    #                         visible el aviso de que se están preparando los
    #                         datos: en el fotograma N el clic solo anota y
    #                         avisa, el resto del fotograma N se dibuja con el
    #                         aviso en pantalla, y al principio del N+1 esto
    #                         rehace el enjambre y bloquea. Detrás de los
    #                         callbacks, el clic y la carga caerían en el
    #                         mismo fotograma y la ventana se quedaría quieta
    #                         sin haber llegado a dibujar el aviso;
    #   run_callbacks         ejecuta lo que el alumno pulsó desde la última
    #                         vuelta. Va por delante de todo lo que pinta,
    #                         porque los callbacks mueven estado —arrancan,
    #                         detienen, reanudan—, y así este fotograma pinta su
    #                         efecto en lugar del siguiente;
    #   actualizar_aviso      el reloj del aviso;
    #   procesar_eventos      mueve la época y las cifras con lo que llegó del
    #                         hilo de entrenamiento, y dispara las transiciones;
    #   procesar_paquetes     guarda las filas del gradiente que el hilo visual
    #                         devolvió, y va después de mover la época;
    #   sincronizar_hover     consulta una vez por fotograma qué curva está
    #                         bajo el cursor, antes de que los paneles pinten,
    #                         para que el resalte se vea en este fotograma y no
    #                         en el siguiente (D146 de TalleCNN);
    #   las siete de ui       pintan lo que todo lo anterior dejó. Los mapas
    #                         antes que las vistas, que es el orden en que se
    #                         leen en pantalla.
    #
    # Cambiar este orden no rompe nada visiblemente: solo desfasa un fotograma
    # lo que se aplica, que es la clase de error que no se encuentra mirando la
    # pantalla.
    while dpg.is_dearpygui_running():
        app.procesar_cambio(entre_fases=_fotograma)
        dpg.run_callbacks(dpg.get_callback_queue())
        estados.actualizar_aviso()
        app.procesar_eventos()
        app.procesar_paquetes()
        ui.sincronizar_controles()
        ui.sincronizar_hover()
        ui.sincronizar_mapas()
        ui.sincronizar_vistas()
        ui.sincronizar_panel2()
        ui.sincronizar_panel3()
        ui.sincronizar_panel4()
        ui.sincronizar_aviso()
        dpg.render_dearpygui_frame()

    # El cierre no depende de Dear PyGui, y es deliberado: con la gestión manual
    # de callbacks, un callback de salida se encolaría como cualquier otro y la
    # cola solo se vacía dentro del bucle de arriba, que para entonces ya se
    # rompió. Nadie lo sacaría y el cierre ordenado de los dos hilos no
    # llegaría a correr. Llamarlo aquí es la línea siguiente de este hilo en
    # cuanto el bucle termina.
    app.cerrar()
    dpg.destroy_context()


if __name__ == "__main__":
    main()
