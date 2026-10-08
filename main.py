"""
main.py — TalleRNN
El arranque y el bucle de dibujo. Crea el contexto de Dear PyGui, construye la
interfaz, levanta los dos hilos con el primer par cargado y ejecuta el bucle a
mano, un fotograma a la vez.

El bucle no entrena. En cada fotograma recoge lo que el hilo de entrenamiento
publicó —las cifras de la época, una divergencia, el fin del par— y los paquetes
que el hilo visual devolvió, y después pinta lo que ese estado dice. Entrenar
dentro del bucle fue el diseño que TalleCNN descartó: una época es mucho más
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

import app
import config
import estados
import ui


def _fotograma():
    """Dibuja un fotograma suelto, para que la ventana siga contestando mientras
    algo largo bloquea el bucle: cargar el par o esperar a que el hilo de
    entrenamiento acabe la época que tiene a medias. Sin esto, el gestor de
    ventanas da la ventana por colgada y la marca como que no responde (I36 de
    TalleCNN).

    Solo dibuja: no ejecuta la cola de callbacks. Los clics que el alumno haga
    durante la espera se quedan en la cola y corren en la primera vuelta del
    bucle, cuando la espera ya terminó. Ejecutarlos aquí dejaría que un clic
    rehiciera el par a media carga, que es la carrera que la gestión manual de
    callbacks cierra."""
    dpg.render_dearpygui_frame()


def main():
    # Las opciones de la línea de comandos antes de nada: deciden el
    # dispositivo, y el par se construye con él.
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

    # El par se carga con la ventana ya visible, cediendo un fotograma entre
    # fases. La primera vez bloquea un segundo largo, porque es donde PyTorch
    # acaba de calentarse.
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
    #                         rehace el par y bloquea. Detrás de los callbacks,
    #                         el clic y la carga caerían en el mismo fotograma y
    #                         la ventana se quedaría quieta sin haber llegado a
    #                         dibujar el aviso;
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
    #   las siete de ui       pintan lo que todo lo anterior dejó.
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
        ui.sincronizar_estado()
        ui.sincronizar_panel1()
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
