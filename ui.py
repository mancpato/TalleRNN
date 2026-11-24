"""
ui.py — TalleRNN
La construcción de la interfaz y la respuesta a los controles: la ventana raíz,
la barra global, la fila de módulos con el botón de entrenar, y la rejilla de
cuatro paneles. Construye y pregunta; no calcula nada y no cambia el estado por
su cuenta. La dirección de las dependencias es ui → app → estados.

Cómo se sincronizan los controles, que es la disciplina del proyecto: se
repintan desde el estado una vez por fotograma, con una caché de lo último que
se pintó para no llamar a Dear PyGui con lo que ya estaba puesto. La alternativa
—que cada control se corrija a sí mismo dentro de su callback— tiene dos
fuentes de verdad y se desincroniza en cuanto un control cambia por un camino
que no es su callback, que es justo lo que pasa aquí: la perilla y el módulo los
puede devolver a su sitio un cambio de problema.

Por qué los módulos son botones y no pestañas. Es una limitación medida de Dear
PyGui 2.3.1, no una preferencia: una pestaña no se puede deshabilitar
—`configure_item(pestaña, enabled=False)` se rechaza con `SystemError` desde el
binario, aunque la lectura de la configuración diga que la clave existe (I30 de
TalleCNN)—, y aquí hace falta que se vean apagados mientras el enjambre
entrena. Un botón deshabilitado cumple las dos cosas por construcción.

Y por qué apagarlos no es la barrera. Dear PyGui no bloquea la interacción de un
control deshabilitado: el control sigue respondiendo (I27 de TalleCNN). Lo
apagado es una señal para el alumno; la barrera de verdad está en `app`, en las
funciones de petición, y lo que el clic dejara en el widget lo deshace la
sincronización del fotograma siguiente.
"""

import math

import dearpygui.dearpygui as dpg

import app as orq
import config
import estados
import visual


# La función que dibuja un fotograma suelto, que `main` registra al construir la
# ventana. La necesitan Detener y Reiniciar: paran el hilo de entrenamiento, que
# puede tardar lo que le falte de la época en curso, y mientras esperan ceden
# fotogramas para que la ventana siga contestando.
_entre_fases = None

# Lo último que se pintó en cada control. Todo esto es reconstruible desde el
# motor: es memoria de lo pintado, no una segunda fuente de verdad.
_pintado = {}

# El ancho de la ventana, que `al_redimensionar` deja aquí para quien necesita
# empujar algo contra el borde derecho: los dos textos de la barra global y el
# logo. Nace en cero porque esa función corre al construir la ventana.
_ancho_ventana = 0

# El ancho del logo ya escalado, o el del hueco que se le reserva mientras su
# archivo no exista. Lo deja `construir_barra_global`.
_ancho_logo = 0


# ── Geometría ────────────────────────────────────────────────────────────────

def calcular_geometria(ancho: int, alto: int) -> dict:
    """Las dimensiones de los cuatro paneles para un tamaño de ventana dado.
    Función pura: no toca Dear PyGui.

    Del alto de la ventana se descuentan dos bandas fijas, la barra global y la
    fila de módulos, y lo que queda se reparte entre las dos filas de paneles.
    Esas dos bandas son alto que los cuatro paneles dejan de tener: aquí se
    reparte todo lo que sobra y no hay holgura de la que tirar.

    La fila de abajo se lleva los píxeles que pide su contenido, no una
    proporción, y todo lo que sobra va a la de arriba. Los dos lados son de
    distinta naturaleza: abajo hay texto y controles, que ocupan lo que ocupan y
    no mejoran con más sitio, y arriba dibujos que se leen mejor cuanto más
    altos sean. En una ventana más baja que la mínima la de abajo se quedaría
    con todo, así que se le deja a la de arriba al menos la mitad; no puede
    pasar, porque el tamaño mínimo de la ventana lo impide, y la guarda está
    para que si alguien baja ese mínimo el panel 1 no desaparezca."""
    alto_disponible = alto - config.BARRA_H - config.ALTO_MODULOS - 2
    ancho_izquierda = int(ancho * config.PROP_HORIZONTAL)
    alto_inferior = min(config.ALTO_FILA_INFERIOR, alto_disponible // 2)
    return {
        "ancho_izq": ancho_izquierda,
        "ancho_der": ancho - ancho_izquierda,
        "alto_sup": alto_disponible - alto_inferior,
        "alto_inf": alto_inferior,
    }


# ── Temas ────────────────────────────────────────────────────────────────────

def construir_tema_global() -> int:
    """El tema claro de la suite, el mismo de TalleCNN para que las dos
    herramientas se vean como una."""
    with dpg.theme() as tema:
        with dpg.theme_component(dpg.mvAll):
            for col in (dpg.mvThemeCol_WindowBg, dpg.mvThemeCol_ChildBg,
                        dpg.mvThemeCol_ScrollbarBg, dpg.mvThemeCol_TitleBg):
                dpg.add_theme_color(col, config.COLOR_FONDO,
                                    category=dpg.mvThemeCat_Core)
            for col in (dpg.mvThemeCol_Border, dpg.mvThemeCol_Separator):
                dpg.add_theme_color(col, config.COLOR_BORDE,
                                    category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Text, config.COLOR_TEXTO,
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (220, 226, 232, 255),
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered,
                                (200, 210, 220, 255),
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive,
                                (180, 194, 208, 255),
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Button, config.COLOR_BOTON,
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered,
                                (55, 138, 221, 255),
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive,
                                (24, 95, 165, 255),
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_PopupBg, (230, 236, 242, 255),
                                category=dpg.mvThemeCat_Core)

        # Cómo se ve un control apagado. Dear PyGui aplica a los controles
        # deshabilitados el componente declarado con `enabled_state=False`, y
        # si no se declara, uno apagado se dibuja exactamente igual que uno
        # vivo: en TalleCNN el dado y el botón de reiniciar eran
        # indistinguibles en pantalla hasta que se escribió esto.
        #
        # Un componente por tipo y no el comodín `mvAll`: el comodín no
        # distingue el estado, así que declarado con `enabled_state=False` no se
        # aplica y un control apagado sigue recibiendo el componente de los
        # vivos. Está medido en TalleCNN, leyendo el color de los píxeles.
        #
        # Los colores de paso del ratón se igualan a los de reposo, y no es
        # adorno: es lo único que se puede hacer contra I27 desde aquí. Como
        # Dear PyGui no bloquea la interacción de un control apagado, al menos
        # se le quita la señal de que reacciona.
        for nombre in config.TIPOS_DESHABILITABLES:
            tipo = getattr(dpg, nombre, None)
            if tipo is None:
                raise RuntimeError(
                    f"config.TIPOS_DESHABILITABLES nombra {nombre!r}, que no "
                    f"existe en esta versión de Dear PyGui. La lista guarda "
                    f"nombres porque config.py no puede importar la "
                    f"biblioteca, así que un nombre mal escrito no falla al "
                    f"cargar el módulo: falla aquí, donde se resuelve.")
            with dpg.theme_component(tipo, enabled_state=False):
                for col in (dpg.mvThemeCol_Text, dpg.mvThemeCol_TextDisabled):
                    dpg.add_theme_color(col, config.COLOR_ATENUADO,
                                        category=dpg.mvThemeCat_Core)
                for col in (dpg.mvThemeCol_FrameBg,
                            dpg.mvThemeCol_FrameBgHovered,
                            dpg.mvThemeCol_FrameBgActive,
                            dpg.mvThemeCol_Button,
                            dpg.mvThemeCol_ButtonHovered,
                            dpg.mvThemeCol_ButtonActive):
                    dpg.add_theme_color(col, config.COLOR_DESHABILITADO_FONDO,
                                        category=dpg.mvThemeCat_Core)
    return tema


def construir_tema_raiz() -> int:
    """Sin relleno ni espaciado en la ventana raíz, que es lo que quita la barra
    de desplazamiento."""
    with dpg.theme() as tema:
        with dpg.theme_component(dpg.mvWindowAppItem):
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 0, 0,
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 0, 0,
                                category=dpg.mvThemeCat_Core)
    return tema


def construir_tema_aviso() -> int:
    """El tema de la franja de avisos. Se aplica a la ventana hija que la
    contiene y nunca a un grupo interior: el color de fondo de una ventana hija
    no afecta a un grupo."""
    with dpg.theme() as tema:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg,
                                config.COLOR_NOTIF_FONDO,
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Border,
                                config.COLOR_NOTIF_BORDE,
                                category=dpg.mvThemeCat_Core)
    return tema


def construir_tema_modulo_activo() -> int:
    """El color del botón del módulo activo. Los tres estados del botón llevan
    el mismo color: pulsar el módulo que ya está activo no hace nada, así que
    iluminarlo al pasar por encima prometería una respuesta que no llega.

    Se declara DOS VECES, una para el botón habilitado y otra para el
    deshabilitado, y las dos hacen falta. Dear PyGui aplica a cada control el
    componente declarado para su estado, y uno declarado para el estado
    equivocado no se aplica: el color simplemente no llega a la pantalla, sin
    error y sin aviso. Estos botones se apagan mientras el enjambre entrena,
    justo cuando el alumno está mirando, así que con un solo componente el
    módulo activo se distinguiría en reposo y dejaría de distinguirse al
    entrenar. En TalleCNN quedó una incidencia abierta por esto mismo (I29) con
    la causa sin establecer; esto es la causa más probable, inferida de su
    documentación y no comprobada en pantalla."""
    with dpg.theme() as tema:
        for habilitado in (True, False):
            with dpg.theme_component(dpg.mvButton, enabled_state=habilitado):
                for col in (dpg.mvThemeCol_Button,
                            dpg.mvThemeCol_ButtonHovered,
                            dpg.mvThemeCol_ButtonActive):
                    dpg.add_theme_color(col, config.COLOR_MODULO_ACTIVO,
                                        category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_Text, config.COLOR_FONDO,
                                    category=dpg.mvThemeCat_Core)
    return tema


def construir_tema_modulo_inactivo() -> int:
    """El aspecto normal de un botón, para los dos módulos que no están
    activos.

    Existe para no depender de que desenlazar un tema funcione. Quitar el tema
    del activo pasando cero es lo que parece natural, pero si no surtiera efecto
    el botón que fue activo se quedaría coloreado y habría dos resaltados a la
    vez; enlazando siempre un tema explícito, cada botón tiene exactamente el
    aspecto que se le declara.

    Solo declara el estado habilitado. Para el deshabilitado no declara nada a
    propósito, y así el botón inactivo y apagado recibe el atenuado del tema
    global, que es lo que tiene que verse mientras el enjambre entrena."""
    with dpg.theme() as tema:
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, config.COLOR_BOTON,
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered,
                                (55, 138, 221, 255),
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive,
                                (24, 95, 165, 255),
                                category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Text, config.COLOR_TEXTO,
                                category=dpg.mvThemeCat_Core)
    return tema


# ── Respuesta a los controles ────────────────────────────────────────────────
# Los callbacks corren en el hilo del bucle de dibujo, no en uno propio de Dear
# PyGui, porque el programa gestiona la cola de callbacks a mano. Eso es lo que
# permite que un callback llame al motor directamente: ya está dentro del
# fotograma. El precio es que un callback lento congela el dibujo mientras
# corre, y de ahí que Detener ceda fotogramas mientras espera al hilo.

def cb_boton_principal(sender, app_data):
    """El botón principal despacha según el estado, que es lo que su etiqueta ya
    dice."""
    if estados.en_estado(estados.REPOSO):
        orq.iniciar()
    elif estados.en_estado(estados.ENTRENANDO):
        orq.detener(entre_fases=_entre_fases)
    elif estados.en_estado(estados.DETENIDO):
        orq.reanudar()
    elif estados.en_estado(estados.TERMINADO):
        orq.reiniciar(entre_fases=_entre_fases)


def cb_boton_reiniciar(sender, app_data):
    """El botón de reiniciar, que solo se ve con la corrida detenida a medias:
    vuelve al reposo con un enjambre nuevo y la misma configuración, que es lo
    que deja tocar otra vez la perilla, el módulo, la semilla y las
    casillas."""
    orq.reiniciar(entre_fases=_entre_fases)


def _cb_combo_problema(sender, app_data):
    """El selector de problema. `app_data` es la etiqueta que se ve en
    pantalla, y lo que el motor quiere es la clave."""
    for clave, etiqueta in config.ETIQUETAS_PROBLEMA.items():
        if etiqueta == app_data:
            orq.pedir_problema(clave)
            return


def _cb_combo_perilla(sender, app_data):
    """La perilla de la longitud de la dependencia. Los valores son los del
    control del problema, así que es un desplegable y no un deslizador: entre
    ellos no hay nada que elegir."""
    orq.pedir_perilla(int(app_data))


def _cb_dado(sender, app_data):
    """El dado de la semilla. Solo pide la semilla nueva; rehacer el enjambre
    ocurre al principio del fotograma siguiente, para que el aviso llegue a
    dibujarse antes de que el bucle se bloquee."""
    orq.pedir_semilla()


def _cb_boton_modulo(sender, app_data, user_data):
    """Un botón de módulo. La clave viaja en `user_data` y no en un cierre sobre
    la variable del bucle que crea los botones: un cierre capturaría la variable
    y no su valor, así que todos acabarían pidiendo el último módulo de la
    lista. Es un fallo mudo —todos los botones responden y todos hacen lo
    mismo—, así que se evita por construcción."""
    orq.pedir_modulo(user_data)


# ── Construcción ─────────────────────────────────────────────────────────────

def _texto_semilla(semilla: int) -> str:
    """Un solo sitio para el formato de la semilla, que usan la construcción y
    la sincronización."""
    return f"semilla: {semilla}"


def construir_barra_global(ancho: int) -> None:
    """La barra global, en tres renglones: arriba el selector de problema, la
    perilla y la semilla con su dado, y a la derecha la base en notación
    compacta; en medio, la línea que dice qué resuelve el problema y, a la
    derecha, el dispositivo; abajo, la que dice si la perilla fuerza la
    dependencia o solo pone contexto a la vista (D175). Pegado al borde derecho
    y ocupando el alto de los dos primeros renglones, el logo (spec §8.2).

    Dónde va el logo y qué lo mueve de sitio. Estaba a la derecha de la fila de
    los botones de módulo, que es donde la especificación lo ponía; esa fila la
    necesita ahora la línea que dice qué varía el módulo, y la esquina de arriba
    a la derecha de esta barra queda libre para él. De paso cabe más alto, porque
    aquí hay dos renglones y allí había uno. Cuando no cabe se esconde, en lugar
    de salirse por el borde: lo decide `_ajustar_espaciadores_banda`.

    Por qué dos renglones. En uno, al angostar la ventana, lo último de la fila
    se salía del borde y desaparecía sin aviso: lo primero que se perdía era el
    dispositivo, que es justo lo que el alumno no puede deducir de nada de lo que
    ve. Con dos renglones sobra sitio en la ventana mínima: medido, los controles
    acaban en el píxel 472 y la notación de la base mide 553, así que al primer
    renglón le quedan 59 píxeles libres, y al segundo, que lleva la línea del
    problema y el dispositivo, 192.

    Se construye una vez y vive toda la sesión; ni esta barra ni la fila de
    módulos se rehacen nunca. El motivo es un fallo mudo: un control reconstruido
    nace con su valor por omisión mientras la caché de lo pintado sigue creyendo
    haber pintado el anterior, así que la sincronización se salta la escritura y
    la interfaz queda desfasada sin error y sin nada que mirar.

    Los valores de los controles son los reales, leídos del motor, y no valores
    de adorno. Hoy coincidirían con los de `config` y dejarían de coincidir en
    cuanto alguien cambie una constante por omisión."""
    global _ancho_logo
    textura, _ancho_logo = _cargar_logo()
    with dpg.child_window(tag=config.TAG_BARRA, width=ancho,
                          height=config.BARRA_H, border=True,
                          no_scrollbar=True):
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=16)
            with dpg.group(tag="grp_barra_izquierda"):
                dpg.add_spacer(height=4)
                with dpg.group(horizontal=True):
                    dpg.add_text("problema:", color=config.COLOR_ATENUADO)
                    dpg.add_combo(
                        [config.ETIQUETAS_PROBLEMA[p]
                         for p in config.PROBLEMAS_DISPONIBLES],
                        tag="combo_problema", width=150,
                        default_value=config.ETIQUETAS_PROBLEMA[
                            orq.motor.problema],
                        callback=_cb_combo_problema)
                    dpg.add_spacer(width=12)
                    dpg.add_text(f"{config.NOMBRE_PERILLA[orq.motor.problema]}:",
                                 tag="txt_nombre_perilla",
                                 color=config.COLOR_ATENUADO)
                    dpg.add_combo(
                        [str(v) for v in config.PERILLAS[orq.motor.problema]],
                        tag="combo_perilla", width=70,
                        default_value=str(orq.motor.perilla),
                        callback=_cb_combo_perilla)
                    dpg.add_spacer(width=12)
                    dpg.add_text(_texto_semilla(orq.motor.semilla),
                                 tag="txt_semilla", color=config.COLOR_TEXTO)
                    dpg.add_spacer(width=6)
                    dpg.add_button(tag="btn_dado", label="Dado", width=52,
                                   height=22, callback=_cb_dado)
                    # Los dos espaciadores que empujan a la derecha lo de cada
                    # renglón nacen con el mínimo y los mide
                    # `_ajustar_espaciadores_barra`: su ancho depende del de la
                    # ventana y del texto que llevan detrás, y las dos cosas
                    # cambian mientras el programa corre.
                    dpg.add_spacer(width=24, tag="sp_base")
                    # Nace vacío: la notación lee el módulo activo, y la
                    # sincronización la escribe en el primer fotograma.
                    dpg.add_text("", tag="txt_base",
                                 color=config.COLOR_ATENUADO)
                with dpg.group(horizontal=True):
                    # Qué resuelve el problema, junto a su selector. Es una
                    # prueba: se verá en pantalla si una línea basta.
                    dpg.add_text(config.TEXTO_PROBLEMA.get(
                        orq.motor.problema, ""), tag="txt_que_problema",
                        color=config.COLOR_TEXTO)
                    dpg.add_spacer(width=24, tag="sp_dispositivo")
                    # En qué dispositivo se está calculando. El alumno tiene que
                    # poder saberlo sin mirar la consola: en la GPU la corrida no
                    # se repite dígito a dígito (D50).
                    dpg.add_text(orq.texto_dispositivo(),
                                 tag="txt_dispositivo",
                                 color=config.COLOR_ATENUADO)
            # El logo, pegado al borde derecho y centrado en el alto de la
            # barra. El espaciador que lo empuja y si cabe o no los decide
            # `_ajustar_espaciadores_banda`; nace oculto para que no se vea
            # fuera de sitio en el primer fotograma, antes de que esa función
            # haya medido nada.
            dpg.add_spacer(width=config.SEPARACION_LOGO, tag="sp_logo")
            if textura is not None:
                with dpg.group():
                    dpg.add_spacer(height=config.MARGEN_LOGO_BARRA
                                   - config.RELLENO_BARRA)
                    dpg.add_image(textura, tag="img_logo", width=_ancho_logo,
                                  height=config.ALTO_LOGO, show=False)
        # El tercer renglón, debajo de los dos primeros y en una posición fija
        # (D175): si la dependencia la fuerza la perilla o si solo pone
        # contexto a la vista. Fuera del grupo de los dos primeros, para que su
        # ancho no cuente en el sitio del logo, que va a su derecha y solo
        # ocupa el alto de esos dos.
        dpg.add_text(config.TEXTO_DEPENDENCIA.get(orq.motor.problema, ""),
                     tag="txt_dependencia",
                     pos=config.POS_RENGLON_DEPENDENCIA,
                     color=config.COLOR_TEXTO)


def _cargar_logo():
    """La textura del logo escalada al alto que la barra global le deja, como
    `(etiqueta de la textura, ancho)`, o `(None, 0)` si el archivo todavía no
    existe.

    El archivo lo hace Claude en la web y puede no estar: entonces no se dibuja
    nada y no se avisa de nada ni por pantalla ni por consola. Es un adorno, y un
    programa que se queja de que le falta un adorno enseña a ignorar sus avisos.

    Sin archivo no se le reserva sitio, al revés que cuando el logo vivía en la
    fila de los botones de módulo. Aquí el sitio se lo quitaría a la notación
    compacta de la base, que la sí se lee, y el logo ya aparece y desaparece solo
    según lo ancha que esté la ventana.

    Un archivo que esté pero no se pueda leer sí se dice por consola: ahí hay
    algo roto que alguien puso, y callarlo deja el hueco vacío sin explicación.
    Se escala guardando la proporción, como el de TalleCNN."""
    if not config.RUTA_LOGO.exists():
        return None, 0
    try:
        from PIL import Image
        import numpy as np
        imagen = Image.open(config.RUTA_LOGO).convert("RGBA")
        ancho_original, alto_original = imagen.size
        ancho = max(1, int(config.ALTO_LOGO * ancho_original / alto_original))
        imagen = imagen.resize((ancho, config.ALTO_LOGO), Image.LANCZOS)
        datos = np.asarray(imagen).flatten().astype("float32") / 255.0
    except Exception as e:
        print(f"[logo] {config.RUTA_LOGO} existe pero no se pudo cargar: {e}")
        return None, 0
    with dpg.texture_registry():
        textura = dpg.add_static_texture(ancho, config.ALTO_LOGO, datos)
    return textura, ancho


def construir_fila_modulos() -> None:
    """La fila de los botones de módulo y, a su derecha, la línea que dice qué
    varía el módulo activo.

    Esa línea estaba en el panel de controles (D111) y sube aquí, al sitio que
    deja el logo al irse a la barra global: así queda pegada a los botones que la
    cambian, y el panel de controles se queda con la otra mitad del principio del
    enjambre, la línea de lo que es igual en todas las redes (spec §2, §8.5). Es
    una prueba, como las otras dos líneas de texto de la banda.

    El botón principal ya no está aquí: se fue al panel 3 con los demás
    controles de la corrida, que es su sitio en la disposición de la suite
    (spec §8.5). Mientras el panel 3 era de inspección no tenía dónde ir.

    El tema del módulo activo no se enlaza aquí aunque se sepa cuál es: lo hace
    la sincronización en el primer fotograma, para que el resaltado tenga un solo
    escritor. Enlazarlo también aquí dejaría su caché creyendo que no ha pintado
    nada, y a partir de ahí las dos vías podrían discrepar sin que nada avise."""
    global _tema_modulo_activo, _tema_modulo_inactivo
    _tema_modulo_activo = construir_tema_modulo_activo()
    _tema_modulo_inactivo = construir_tema_modulo_inactivo()

    with dpg.group(horizontal=True, tag="grp_modulos"):
        dpg.add_spacer(width=16)
        for clave in config.MODULOS:
            dpg.add_button(tag=f"btn_modulo_{clave}",
                           label=config.ETIQUETAS_MODULO[clave],
                           width=120, height=config.ALTO_MODULOS - 4,
                           callback=_cb_boton_modulo, user_data=clave)
            dpg.add_spacer(width=4)
        dpg.add_spacer(width=12)
        # Un grupo con un espaciador encima para centrar el texto en el alto de
        # los botones: un texto suelto en una fila horizontal se pega al borde
        # de arriba y queda descolgado de ellos.
        with dpg.group():
            dpg.add_spacer(height=(config.ALTO_MODULOS
                                   - config.ALTO_LINEA_ROTULO) // 2)
            dpg.add_text(config.TEXTO_MODULO.get(orq.motor.modulo, ""),
                         tag="txt_que_modulo", color=config.COLOR_TEXTO)


# ── El panel 3: los controles del módulo ─────────────────────────────────────
# El botón principal con su segundo Reiniciar, una casilla por valor del módulo
# y, debajo, la línea de lo que queda fijo de la base (spec §8.5). La de qué
# varía el módulo está en la fila de los botones de módulo (D125).
#
# Cada casilla lleva, en este orden: la casilla con el nombre de su valor, el
# cuadro del color de su red, su pérdida de prueba de la última época y la marca
# de que aprendió o divergió. El clic en la casilla marca y desmarca; el clic en
# el cuadro del color selecciona esa red, que es lo que §8.7 pide del clic "en
# su casilla". Son dos gestos distintos porque son dos cosas distintas, y la
# casilla no puede ser las dos.
#
# Las reglas —mínimo dos redes, máximo el tope del dispositivo— viven en el
# motor, en `enjambre.problema_seleccion`, y los rechazos salen por la zona de
# avisos del panel 4 (D158 a D163 de TalleCNN). Las casillas nacen
# deshabilitadas y solo se habilitan en reposo, pero eso es una señal y no la
# barrera: deshabilitar no bloquea el clic (I27), así que quien lo rechaza es
# `app.fijar_casilla`.
#
# Los nombres de los valores se rellenan con espacios a un ancho fijo en
# caracteres para que el cuadro, la pérdida y la marca de todas las filas caigan
# en la misma columna. La fuente por omisión es de paso fijo, así que rellenar
# con espacios alinea exactamente.

TAG_DIBUJO_CUADRO = "cuadro_casilla_{i}"
TAG_HANDLERS_CUADRO = "handlers_cuadro_{i}"
# Tantas casillas como valores puede tener un módulo de esta versión. Se crean
# todas al construir el panel y se muestran las que el módulo activo tenga: un
# widget reconstruido nace con su valor por omisión mientras la caché de lo
# pintado cree haber pintado el anterior, y entonces la sincronización se salta
# la escritura y la interfaz queda desfasada sin error (D101 de TalleCNN).
CASILLAS_MAX = config.TOPE_ENJAMBRE_GPU


def _cb_casilla(sender, app_data, user_data) -> None:
    """Un clic en una casilla: marca o desmarca ese valor y rehace el enjambre.

    Lo que el motor rechace —menos de dos redes, más que el tope, estar fuera
    del reposo— deja el widget cambiado y el estado como estaba, y la
    sincronización del fotograma siguiente lo devuelve a su sitio. Por eso la
    casilla se repinta comparando contra el widget y no contra una caché (D162
    de TalleCNN)."""
    orq.fijar_casilla(user_data, bool(app_data), entre_fases=_entre_fases)


def _cb_clic_cuadro(sender, app_data, user_data) -> None:
    """Un clic en el cuadro de color de una casilla: selecciona esa red (spec
    §8.7).

    No hace nada si esa casilla está desmarcada: ahí no hay ninguna red que
    seleccionar, y el cuadro se dibuja en gris para decirlo."""
    filas = orq.valores_del_modulo()
    if not 0 <= user_data < len(filas):
        return
    indice = filas[user_data]["indice"]
    if indice is None:
        return
    orq.fijar_seleccionada(indice)


def construir_panel3() -> None:
    """Monta los controles del módulo dentro del panel 3: el botón principal con
    su segundo Reiniciar, las casillas y, debajo, la línea de lo que es igual en
    todas las redes. La otra mitad de esa pareja —qué varía el módulo— está en
    la fila de los botones de módulo.

    Se construyen todas las casillas que un módulo de esta versión puede tener,
    y se muestran las que el módulo activo use. Ni este panel ni la barra ni la
    fila de módulos se rehacen nunca, por el fallo mudo de D101 de TalleCNN."""
    with dpg.group(parent=config.TAG_PANEL3):
        dpg.add_spacer(height=2)
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=8)
            dpg.add_button(tag="btn_principal",
                           label=estados.ETIQUETA_BOTON[estados.app.estado],
                           width=config.ANCHO_BOTON_PRINCIPAL,
                           height=config.ALTO_MODULOS - 4,
                           callback=cb_boton_principal)
            dpg.add_spacer(width=6)
            # Visible solo cuando la corrida está detenida a medias, y nace
            # oculto. Sin él, detener encierra al alumno: la perilla, el módulo,
            # la semilla y las casillas solo se tocan en reposo, y desde
            # detenido lo único que ofrece el botón principal es continuar, así
            # que para cambiar de corrida habría que esperar a que se agoten las
            # épocas. Cuando la corrida termina no hace falta, porque ahí el
            # botón principal ya es Reiniciar y hace esto mismo (D31).
            dpg.add_button(tag="btn_reiniciar", label="Reiniciar", width=100,
                           height=config.ALTO_MODULOS - 4, show=False,
                           callback=cb_boton_reiniciar)
        for i in range(CASILLAS_MAX):
            with dpg.group(horizontal=True, tag=f"grp_casilla_{i}",
                           show=False):
                dpg.add_spacer(width=8)
                dpg.add_checkbox(tag=f"chk_casilla_{i}", label="",
                                 default_value=False, enabled=False,
                                 callback=_cb_casilla, user_data=i)
                dpg.add_spacer(width=4)
                _construir_cuadro_color(i)
                dpg.add_spacer(width=8)
                dpg.add_text("", tag=f"txt_casilla_{i}",
                             color=config.COLOR_TEXTO)
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=8)
            dpg.add_text("", tag="txt_base_fija", color=config.COLOR_ATENUADO)


def _construir_cuadro_color(i: int) -> None:
    """El cuadro de color de una casilla: una lista de dibujo pequeña con un
    rectángulo relleno, centrado en el alto de un renglón de texto.

    Es una lista de dibujo y no un texto coloreado porque es donde se hace clic
    para seleccionar la red, y un rectángulo de dibujo no es un widget con
    manejadores propios: el manejador va sobre la lista, como el de los mapas.
    El color lo escribe la sincronización; nace en gris."""
    lado = config.LADO_CUADRO_COLOR
    alto = config.ALTO_LIENZO_CUADRO
    y0 = (alto - lado) // 2
    with dpg.drawlist(width=lado, height=alto,
                      tag=TAG_DIBUJO_CUADRO.format(i=i)):
        dpg.draw_rectangle((0, y0), (lado, y0 + lado),
                           color=config.COLOR_ATENUADO,
                           fill=config.COLOR_ATENUADO,
                           tag=f"rect_casilla_{i}")
    with dpg.item_handler_registry(tag=TAG_HANDLERS_CUADRO.format(i=i)):
        dpg.add_item_clicked_handler(callback=_cb_clic_cuadro, user_data=i)
    dpg.bind_item_handler_registry(TAG_DIBUJO_CUADRO.format(i=i),
                                   TAG_HANDLERS_CUADRO.format(i=i))


def _texto_de_casilla(fila) -> str:
    """Lo que dice una casilla a la derecha de su cuadro: su cifra de prueba de
    la última época y, detrás, si aprendió, si recayó o si divergió.

    La cifra es la misma que la tabla del resumen, por la misma función: el
    acierto en los paréntesis y la pérdida en los demás. La casilla daba antes
    la entropía cruzada también en los paréntesis, donde "aprendió" se juzga por
    el acierto, así que decía 0.0269 al lado de un panel que decía 66.8 % de la
    misma red (D154).

    Una red divergida no da cifra: son los números de unos pesos que
    explotaron, y ponerlos al lado de los de las otras invita a compararlos como
    si significaran algo (spec §8.6). Una casilla desmarcada no dice nada: no
    tiene red."""
    if fila is None:
        return ""
    ancho = config.ANCHO_PERDIDA_CASILLA
    if fila["divergio"]:
        # Donde iría la cifra va el guion de los números que no hay, y la
        # marca dice qué pasó. Escribir "divergió" en las dos columnas era
        # decirlo dos veces en la misma línea.
        return (config.TEXTO_SIN_DATO.rjust(ancho)
                + "   " + config.TEXTO_MARCA_DIVERGIO)
    cifra = _texto_de_prueba(fila)
    # Las tres marcas se excluyen: una red que recayó aprendió antes, y aquí
    # importa lo que su cifra de hoy dice, que es lo que está escrito al lado
    # (D155). La palabra entera cabe porque esta línea no va en columnas, y es
    # la que explica el signo de admiración de la tabla del resumen.
    if fila["recaida"]:
        marca = config.TEXTO_MARCA_RECAIDA
    elif fila["aprendio"] is not None:
        marca = config.TEXTO_MARCA_APRENDIO
    else:
        marca = ""
    return cifra.rjust(ancho) + "   " + marca


def sincronizar_panel3() -> None:
    """Repinta las casillas del módulo activo y la línea de abajo, una vez por
    fotograma y con caché.

    El valor de cada casilla se compara contra el widget y no contra la caché:
    un clic que el motor rechazó cambió el widget y no el estado, y una caché
    sobre el estado no se enteraría de que hay que devolverlo a su sitio (D162
    de TalleCNN). Una casilla no se arrastra, así que leer el widget no pelea
    con la mano del alumno.

    Las casillas solo se habilitan en reposo, porque marcar rehace el enjambre
    (D31). Es una señal: la barrera está en `app.fijar_casilla`."""
    if not dpg.does_item_exist("chk_casilla_0"):
        return
    en_reposo = estados.en_reposo()
    filas = orq.valores_del_modulo()
    for i in range(CASILLAS_MAX):
        hay = i < len(filas)
        _escribir(f"show/casilla_{i}", hay,
                  lambda v, n=i: dpg.configure_item(f"grp_casilla_{n}",
                                                    show=v))
        if not hay:
            continue
        fila = filas[i]
        seleccionada = (fila["indice"] is not None
                        and fila["indice"] == orq.motor.seleccionada)
        # La marca de la seleccionada va delante del nombre y mide lo mismo que
        # su hueco, así que las columnas no se mueven al cambiar de red. Es la
        # misma marca que la tabla del panel 4 (spec §8.7): el borde del cuadro
        # de color solo se nota si se busca, y la red seleccionada es lo que
        # gobierna las cuatro vistas del panel 1.
        marca = (config.MARCA_SELECCIONADA if seleccionada
                 else config.MARCA_NO_SELECCIONADA)
        etiqueta = marca + fila["etiqueta"].ljust(config.ANCHO_NOMBRE_CASILLA)
        _escribir(f"label/casilla_{i}", etiqueta,
                  lambda v, n=i: dpg.configure_item(f"chk_casilla_{n}",
                                                    label=v))
        _escribir(f"enabled/casilla_{i}", en_reposo,
                  lambda v, n=i: dpg.configure_item(f"chk_casilla_{n}",
                                                    enabled=v))
        if dpg.get_value(f"chk_casilla_{i}") != fila["marcada"]:
            dpg.set_value(f"chk_casilla_{i}", fila["marcada"])
        # El cuadro va del color de su red si está marcada, y en gris si no:
        # un color que no está en ninguna curva ni en ningún mapa diría que hay
        # una red donde no la hay.
        color = (fila["color"] if fila["marcada"]
                 else config.COLOR_DESHABILITADO_FONDO)
        _escribir(f"color/casilla_{i}", (tuple(color), seleccionada),
                  lambda v, n=i: _pintar_cuadro(n, v[0], v[1]))
        _escribir(f"txt/casilla_{i}", _texto_de_casilla(fila["fila"]),
                  lambda v, n=i: dpg.set_value(f"txt_casilla_{n}", v))
        # La pérdida va a plena opacidad en todas las casillas, como las filas
        # de la tabla del panel 4 (D141).
        base = (config.COLOR_DIVERGENTE
                if fila["fila"] and fila["fila"]["divergio"]
                else config.COLOR_TEXTO)
        _escribir(f"colortxt/casilla_{i}", tuple(base),
                  lambda v, n=i: dpg.configure_item(
                      f"txt_casilla_{n}", color=v))
    _escribir("txt_base_fija",
              config.TEXTO_BASE_FIJA.format(texto=orq.texto_base_fija()),
              lambda v: dpg.set_value("txt_base_fija", v))


def _pintar_cuadro(i: int, color, seleccionada: bool) -> None:
    """Pinta el cuadro de color de una casilla, con un borde más grueso si su
    red es la seleccionada: es el mismo resalte que el marco del mapa y la curva
    más gruesa, para que la red seleccionada se reconozca en los cuatro paneles
    (spec §8.7)."""
    dpg.configure_item(f"rect_casilla_{i}", fill=color, color=(
        config.COLOR_TEXTO if seleccionada else color),
        thickness=(2.0 if seleccionada else 1.0))


def construir_panel(tag: str, ancho: int, alto: int, titulo: str) -> None:
    """Un panel con su título y nada más. Los cuatro se llenan en las etapas de
    dibujo; hasta entonces el único contenido es la línea de estado del panel de
    las curvas."""
    with dpg.child_window(tag=tag, width=ancho, height=alto, border=True,
                          no_scrollbar=True, no_scroll_with_mouse=True):
        dpg.add_spacer(height=8)
        dpg.add_text(f" {titulo}", color=config.COLOR_TEXTO)
        dpg.add_separator()


def construir_zona_aviso(tag_padre: str, ancho: int) -> None:
    """La franja de avisos, al pie del panel del resumen. Nace oculta; la
    muestra la sincronización en el fotograma siguiente a un aviso."""
    tema = construir_tema_aviso()
    with dpg.group(parent=tag_padre):
        with dpg.child_window(tag="cw_aviso", width=ancho - 20, height=32,
                              border=True, no_scrollbar=True,
                              show=False) as ventana:
            dpg.add_spacer(height=4)
            dpg.add_text("", tag="txt_aviso", color=config.COLOR_NOTIF_TEXTO)
    dpg.bind_item_theme(ventana, tema)


def construir_ventana_raiz(entre_fases=None) -> dict:
    """Construye la interfaz entera: tema, barra global, fila de módulos y la
    rejilla de cuatro paneles. Devuelve lo que `main` necesita conservar.

    `entre_fases` es la función que dibuja un fotograma suelto; se guarda aquí
    porque la necesitan los callbacks que paran el hilo de entrenamiento."""
    global _entre_fases
    _entre_fases = entre_fases

    dpg.bind_theme(construir_tema_global())
    tema_raiz = construir_tema_raiz()

    g = calcular_geometria(config.ANCHO_DEF, config.ALTO_DEF)

    with dpg.window(tag="ventana_raiz", no_title_bar=True, no_move=True,
                    no_resize=True, no_scrollbar=True,
                    no_scroll_with_mouse=True, pos=(0, 0),
                    width=config.ANCHO_DEF,
                    height=config.ALTO_DEF) as ventana_raiz:
        dpg.bind_item_theme(ventana_raiz, tema_raiz)

        construir_barra_global(config.ANCHO_DEF)
        # Entre la barra y los paneles. Su alto lo descuenta
        # `calcular_geometria`: si esta llamada se mueve o se quita, hay que
        # mover también ese descuento o los paneles quedarán mal repartidos.
        construir_fila_modulos()

        with dpg.group(horizontal=True):
            construir_panel(config.TAG_PANEL1, g["ancho_izq"], g["alto_sup"],
                            config.TITULO_PANEL1)
            construir_panel(config.TAG_PANEL2, g["ancho_der"], g["alto_sup"],
                            config.TITULO_PANEL2)
        with dpg.group(horizontal=True):
            construir_panel(config.TAG_PANEL3, g["ancho_izq"], g["alto_inf"],
                            config.TITULO_PANEL3)
            construir_panel(config.TAG_PANEL4, g["ancho_der"], g["alto_inf"],
                            config.TITULO_PANEL4)

    construir_panel2()
    construir_mapas()
    construir_vistas()
    construir_panel3()
    construir_panel4()

    construir_zona_aviso(config.TAG_PANEL4, g["ancho_der"])

    # El mismo ajuste que al redimensionar, para el tamaño con que la ventana
    # nace: sin esto, las líneas que parten por el ancho del panel esperarían
    # al primer cambio de tamaño para saber dónde partir.
    al_redimensionar(config.ANCHO_DEF, config.ALTO_DEF)

    dpg.set_primary_window("ventana_raiz", True)
    return {"ventana_raiz": ventana_raiz}


_tema_modulo_activo = None
_tema_modulo_inactivo = None


# ── Sincronización ───────────────────────────────────────────────────────────

def _escribir(clave: str, valor, accion) -> None:
    """Llama a `accion(valor)` solo si el valor cambió desde la última vez.

    La sincronización corre sesenta veces por segundo y casi nada cambia entre
    un fotograma y el siguiente; sin esta caché serían unas veinte llamadas a
    Dear PyGui por fotograma para reescribir lo que ya estaba puesto."""
    if _pintado.get(clave, object()) == valor:
        return
    _pintado[clave] = valor
    accion(valor)


def _sincronizar_barra() -> None:
    """La barra global, desde el motor. Los controles se apagan mientras el
    programa no está en reposo, porque todos rehacen el enjambre.

    El desplegable de la perilla se compara también contra lo que el widget
    tiene puesto, y no solo contra la caché: a este lo puede cambiar la mano del
    alumno, así que la caché sola no basta para detectar que hay que devolverlo
    a su sitio cuando el motor ignoró el cambio."""
    en_reposo = estados.en_reposo()
    for tag in ("combo_problema", "combo_perilla", "btn_dado"):
        _escribir(f"enabled/{tag}", en_reposo,
                  lambda v, t=tag: dpg.configure_item(t, enabled=v))

    etiqueta = config.ETIQUETAS_PROBLEMA[orq.motor.problema]
    if dpg.get_value("combo_problema") != etiqueta:
        dpg.set_value("combo_problema", etiqueta)

    valores = [str(v) for v in config.PERILLAS[orq.motor.problema]]
    _escribir("items/combo_perilla", tuple(valores),
              lambda v: dpg.configure_item("combo_perilla", items=list(v)))
    if dpg.get_value("combo_perilla") != str(orq.motor.perilla):
        dpg.set_value("combo_perilla", str(orq.motor.perilla))

    _escribir("txt_nombre_perilla",
              f"{config.NOMBRE_PERILLA[orq.motor.problema]}:",
              lambda v: dpg.set_value("txt_nombre_perilla", v))
    _escribir("txt_semilla", orq.motor.semilla,
              lambda v: dpg.set_value("txt_semilla", _texto_semilla(v)))
    _escribir("txt_que_problema",
              config.TEXTO_PROBLEMA.get(orq.motor.problema, ""),
              lambda v: dpg.set_value("txt_que_problema", v))
    _escribir("txt_dependencia",
              config.TEXTO_DEPENDENCIA.get(orq.motor.problema, ""),
              lambda v: dpg.set_value("txt_dependencia", v))
    _escribir("txt_base", orq.texto_base(),
              lambda v: dpg.set_value("txt_base", v))
    _escribir("txt_dispositivo", orq.texto_dispositivo(),
              lambda v: dpg.set_value("txt_dispositivo", v))
    _ajustar_espaciadores_banda()


def _cabe_el_logo() -> bool:
    """Si el logo cabe a la derecha de la barra global sin comerse sitio a la
    notación compacta de la base, que es el texto más largo de los dos renglones.

    Lo que se compara es el ancho de la ventana contra tres cosas que no cambian
    al mostrar u ocultar la imagen: dónde acaba el último control del primer
    renglón, cuánto mide la notación de la base y cuánto mide el logo. Por eso
    la decisión no oscila; en TalleCNN, donde el ancho del logo se restaba
    siempre, era por lo mismo (D105 de allí).

    Que se esconda en lugar de dibujarse cortado es deliberado: el nombre de la
    herramienta está también en el título de la ventana, así que esconderlo no
    quita nada, y un logo partido por el borde parece un fallo de dibujo. El
    logo es lo primero que se va al angostar la ventana, y con el módulo Celda
    hace falta una ventana de unos 1 390 píxeles de ancho para que quepa, medido
    abriendo el programa: con la mínima, 1 100, y con la de arranque, 1 280, no
    se ve."""
    if not (_ancho_ventana and dpg.does_item_exist("btn_dado")
            and dpg.does_item_exist("img_logo")):
        return False
    estado = dpg.get_item_state("btn_dado")
    if "rect_max" not in estado:
        return False
    ancho_base = len(dpg.get_value("txt_base") or "") * config.ANCHO_CHAR_ROTULO
    libre = (_ancho_ventana - config.MARGEN_DER_BANDA - _ancho_logo
             - config.SEPARACION_LOGO - ancho_base - estado["rect_max"][0])
    return libre >= config.SEPARACION_MINIMA


def _ajustar_espaciadores_banda() -> None:
    """Empuja contra el borde derecho lo que va pegado a él en la barra global:
    la notación de la base en el primer renglón, el dispositivo en el segundo y,
    a la derecha de los dos y ocupando el alto de la barra, el logo.

    Cómo se mide. De cada renglón se lee dónde acaba lo último que va por la
    izquierda —el botón del dado, la línea del problema— y el espaciador se
    queda con lo que sobra hasta el borde derecho menos lo que mide el texto de
    la derecha. El ancho del texto sale de contar caracteres, porque la fuente es
    de paso fijo. El borde derecho de los textos no es el de la ventana cuando el
    logo está puesto: entonces es el borde izquierdo del logo.

    El espaciador nunca baja de su mínimo, y eso es deliberado: con una ventana
    estrecha, un espaciador negativo empujaría el texto fuera del borde y lo que
    se perdería sería justo lo que no se puede deducir de nada, el dispositivo.
    Es el mismo fallo que en TalleCNN sacaba el logo de la ventana al angostarla
    (I25 de allí). Aquí, cuando no cabe, el texto se queda pegado a lo de su
    izquierda en lugar de desaparecer, y el que desaparece es el logo.

    El espaciador del logo se mide contra dónde acaba de verdad la columna de los
    dos renglones y no contra dónde debería acabar: entre que se escribe un
    espaciador y que Dear PyGui le da tamaño al grupo pasa un fotograma, y
    midiendo lo que hay el desfase se corrige solo en el siguiente. No oscila,
    porque mover el logo no cambia el ancho de esa columna.

    Todo se mide cada vez y no se guarda nada: el ancho de la ventana y los
    textos de la derecha cambian mientras el programa corre, y el único efecto de
    pasarse es poner unos anchos que ya estaban puestos."""
    if not _ancho_ventana:
        return
    cabe = _cabe_el_logo()
    _escribir("show/img_logo", cabe,
              lambda v: (dpg.configure_item("img_logo", show=v)
                         if dpg.does_item_exist("img_logo") else None))

    derecho = _ancho_ventana - config.MARGEN_DER_BANDA
    if cabe:
        derecho -= _ancho_logo + config.SEPARACION_LOGO
    for tag_spacer, tag_izquierda, ancho_derecha in (
            ("sp_base", "btn_dado",
             len(dpg.get_value("txt_base") or "") * config.ANCHO_CHAR_ROTULO),
            ("sp_dispositivo", "txt_que_problema",
             len(dpg.get_value("txt_dispositivo") or "")
             * config.ANCHO_CHAR_ROTULO)):
        if not (dpg.does_item_exist(tag_spacer)
                and dpg.does_item_exist(tag_izquierda)):
            continue
        estado = dpg.get_item_state(tag_izquierda)
        if "rect_max" not in estado:
            continue
        hueco = int(derecho - ancho_derecha - estado["rect_max"][0])
        _escribir(f"ancho/{tag_spacer}", max(hueco, config.SEPARACION_MINIMA),
                  lambda v, s=tag_spacer: dpg.configure_item(s, width=v))

    if not dpg.does_item_exist("grp_barra_izquierda"):
        return
    estado = dpg.get_item_state("grp_barra_izquierda")
    hueco = config.SEPARACION_LOGO
    if cabe and "rect_max" in estado:
        # Con el logo escondido el espaciador vuelve a su mínimo: un espaciador
        # ancho al final de la fila ensancharía el contenido de la barra por
        # detrás de un logo que no está.
        hueco = max(int(_ancho_ventana - config.MARGEN_DER_BANDA - _ancho_logo
                        - estado["rect_max"][0]), config.SEPARACION_LOGO)
    _escribir("ancho/sp_logo", hueco,
              lambda v: dpg.configure_item("sp_logo", width=v))


def _sincronizar_modulos() -> None:
    """Los botones de módulo: apagados fuera del reposo, y el activo con su
    color propio. Y la línea de qué varía el módulo, que va con ellos en su
    fila."""
    en_reposo = estados.en_reposo()
    for clave in config.MODULOS:
        tag = f"btn_modulo_{clave}"
        _escribir(f"enabled/{tag}", en_reposo,
                  lambda v, t=tag: dpg.configure_item(t, enabled=v))
    _escribir("modulo_activo", orq.motor.modulo, _pintar_modulo_activo)
    _escribir("txt_que_modulo", config.TEXTO_MODULO.get(orq.motor.modulo, ""),
              lambda v: dpg.set_value("txt_que_modulo", v))


def _pintar_modulo_activo(clave: str) -> None:
    """Enlaza a cada botón de módulo el tema que le toca: el del activo a uno y
    el de aspecto normal a los demás. Es el único escritor del resaltado, y
    enlaza siempre un tema explícito en lugar de desenlazar el anterior; el
    porqué está en `construir_tema_modulo_inactivo`."""
    for otra in config.MODULOS:
        dpg.bind_item_theme(
            f"btn_modulo_{otra}",
            _tema_modulo_activo if otra == clave else _tema_modulo_inactivo)


def sincronizar_controles() -> None:
    """Repinta los controles desde el estado, una vez por fotograma. La llama el
    bucle de dibujo después de procesar los eventos del hilo, así que una
    transición nacida de un evento se ve en el mismo fotograma."""
    _sincronizar_barra()
    _sincronizar_modulos()
    _escribir("btn_principal", estados.ETIQUETA_BOTON[estados.app.estado],
              lambda v: dpg.configure_item("btn_principal", label=v))
    # El botón principal se apaga mientras no hay enjambre cargado; con uno,
    # los cuatro estados tienen una acción que ofrecer.
    _escribir("enabled/btn_principal", orq.motor.enjambre is not None,
              lambda v: dpg.configure_item("btn_principal", enabled=v))
    _escribir("show/btn_reiniciar", estados.en_estado(estados.DETENIDO),
              lambda v: dpg.configure_item("btn_reiniciar", show=v))


def sincronizar_aviso() -> None:
    """Pinta el aviso que el estado tenga registrado y muestra u oculta su
    franja. El texto lo escribe `estados.avisar` y el reloj lo lleva
    `estados.actualizar_aviso`."""
    def pintar(texto):
        dpg.set_value("txt_aviso", texto)
        dpg.configure_item("cw_aviso", show=bool(texto))
    _escribir("txt_aviso", estados.app.aviso_texto, pintar)


# ── El panel de curvas ───────────────────────────────────────────────────────
# Dos gráficas, una encima de otra: arriba la pérdida de prueba de todas las
# redes con las rectas de referencia del problema, abajo la mediana por época de
# la norma del gradiente respecto a todos los parámetros, en escala logarítmica
# (spec §8.4). La curva de la red seleccionada va más gruesa.
#
# Todo lo que el dibujo lee sale del motor y nada del enjambre: las series las
# acumula el hilo principal con lo que llega del hilo de entrenamiento, así que
# aquí no hay ninguna lista creciendo por debajo mientras se recorre.
#
# Lo que la interfaz recuerda haber pintado es privado de este bloque y
# reconstruible desde el motor.

TAG_DIBUJO_PANEL2 = "dibujo_panel2"
TAG_HANDLERS_PANEL2 = "handlers_panel2"

_clave_panel2 = None       # la clave con que se pintó, o None
_medida_panel2 = None      # (ancho, alto) con que se pintó
# Las polilíneas de la gráfica de la pérdida tal como se dibujaron, como pares
# (índice de la red, puntos en píxeles), con el token de vigencia del enjambre
# con que se dibujaron. Son las que el clic y el cursor recorren: el dibujo y la
# búsqueda leen la misma geometría (D147 de TalleCNN). Se guardan las de la
# pérdida y no las del gradiente porque son las de arriba, las que se miran.
_polilineas_panel2 = (None, ())
# Qué red está bajo el cursor, o None. Es una preferencia de visualización y
# vive aquí y no en el motor: no cambia nada de lo que se calcula y solo la mira
# este panel, que es el único que la dibuja. La selección sí vive en el motor,
# porque la miran los cuatro paneles y el hilo visual.
_red_hover = None


def construir_panel2() -> None:
    """Monta la lista de dibujo del panel de las curvas, debajo de su cabecera.

    El panel ya no lleva su renglón de texto de arriba —"época 60/60 · RNN
    simple: 0.0074 · ..."—: la época se dice con el número grande que va entre
    las dos gráficas y las pérdidas de cada red están en la tabla del panel 4,
    que es donde se comparan en columna. Ese renglón crecía con el número de
    redes y con cuatro se partía en dos, y las dos cosas que decía estaban
    mejor dichas en otro sitio.

    La lista de dibujo se crea una sola vez, con un tamaño de un píxel que el
    sincronizador corrige en el primer fotograma, y no se destruye nunca. Es la
    lección de TalleCNN: lo que se destruye y se recrea con el mismo nombre es
    lo que acaba lanzando "Alias already exists" o colocado en el sitio
    equivocado. Lo que se vacía y se vuelve a llenar es su contenido.

    El manejador del clic se crea aquí, una vez y junto con la lista, como el de
    los mapas: un clic en una curva selecciona su red (D148 de TalleCNN)."""
    dpg.add_drawlist(width=1, height=1, tag=TAG_DIBUJO_PANEL2,
                     parent=config.TAG_PANEL2)
    with dpg.item_handler_registry(tag=TAG_HANDLERS_PANEL2):
        dpg.add_item_clicked_handler(callback=_cb_clic_panel2)
    dpg.bind_item_handler_registry(TAG_DIBUJO_PANEL2, TAG_HANDLERS_PANEL2)


def _polilineas_vigentes():
    """Las polilíneas del panel de curvas si se dibujaron para el enjambre que
    hay ahora, o una tupla vacía.

    Entre que el enjambre cambia y el repintado siguiente, las guardadas son del
    anterior y sus índices pueden no existir ya. Es la misma guarda que las
    áreas de los mapas usan para el clic."""
    token, polilineas = _polilineas_panel2
    if token != estados.app.token_visual:
        return ()
    return polilineas


def _cb_clic_panel2(sender, app_data) -> None:
    """Un clic en la lista de curvas: si cayó cerca de una curva, selecciona su
    red (spec §8.7).

    Es lo mismo que el clic en un mapa, con la misma disciplina: la geometría es
    la que se dibujó y un clic lejos de toda curva no hace nada (D148 de
    TalleCNN). La tolerancia existe porque una curva mide dos píxeles de grosor
    y nadie acierta un píxel con el ratón."""
    polilineas = _polilineas_vigentes()
    if not polilineas:
        return
    x, y = dpg.get_drawing_mouse_pos()
    indice = visual.curva_en_punto(polilineas, x, y,
                                   config.TOLERANCIA_HOVER_PANEL2)
    if indice is None or indice >= len(orq.motor.etiquetas):
        return
    orq.fijar_seleccionada(indice)


def sincronizar_hover() -> None:
    """Consulta una vez por fotograma qué curva está bajo el cursor y lo anota
    si cambió. La llama el bucle de dibujo antes de que los paneles pinten, para
    que el resalte se vea en el mismo fotograma (D146 de TalleCNN).

    Solo se lee el punto con el ratón encima de la lista de curvas: así el punto
    que `get_drawing_mouse_pos` devuelve es de esa lista y no de otra. Fuera de
    ella no hay ninguna curva debajo, que es lo que apaga el resalte al salir.

    Escribir solo cuando cambia no es un ahorro: es lo que evita que el panel se
    repinte entero en cada fotograma en que el ratón se mueve un píxel dentro de
    la misma curva."""
    global _red_hover
    nuevo = None
    polilineas = _polilineas_vigentes()
    if (polilineas and dpg.does_item_exist(TAG_DIBUJO_PANEL2)
            and dpg.is_item_hovered(TAG_DIBUJO_PANEL2)):
        x, y = dpg.get_drawing_mouse_pos()
        indice = visual.curva_en_punto(polilineas, x, y,
                                       config.TOLERANCIA_HOVER_PANEL2)
        if indice is not None and indice < len(orq.motor.etiquetas):
            nuevo = indice
    if nuevo != _red_hover:
        _red_hover = nuevo


def _medir_panel2():
    """El tamaño que le toca a la lista de dibujo, como (ancho, alto), o None
    si todavía no se puede medir.

    El alto no sale del tamaño del panel. El panel lleva encima una cabecera
    —espaciador, título y separador— y la línea de estado, y restar desde el
    alto del panel entero daría una lista más alta que el hueco que le queda;
    como el panel no tiene barra de desplazamiento, lo que sobrara se recortaría
    por abajo sin aviso, y abajo viven el eje horizontal y sus etiquetas. Se
    mide desde donde la lista empieza de verdad: el borde inferior del panel
    menos el borde superior de la lista. Así, si mañana la cabecera mide otra
    cosa, esto lo sigue solo.

    No hay realimentación: se lee el borde superior de la lista, que depende de
    lo que tiene encima y no de su propio alto, así que configurarla no mueve la
    medida que decidió configurarla.

    En el primer fotograma la lista todavía no tiene posición concedida y esto
    devuelve None. No es un error: es el desfase de siempre, y la comparación
    del sincronizador lo recoge al fotograma siguiente."""
    if not (dpg.does_item_exist(config.TAG_PANEL2)
            and dpg.does_item_exist(TAG_DIBUJO_PANEL2)):
        return None
    estado_panel = dpg.get_item_state(config.TAG_PANEL2)
    estado_dibujo = dpg.get_item_state(TAG_DIBUJO_PANEL2)
    if "rect_min" not in estado_dibujo or "rect_size" not in estado_panel:
        return None
    ancho = int(estado_panel["rect_size"][0]) - config.MARGEN_INTERIOR_PANEL2
    fondo = estado_panel["pos"][1] + estado_panel["rect_size"][1]
    alto = int(fondo - estado_dibujo["rect_min"][1]) - config.MARGEN_INTERIOR_PANEL2
    if ancho <= 0 or alto <= 0:
        return None
    return ancho, alto


def _clave_de_panel2():
    """Lo que, si cambia, obliga a repintar. Cuatro campos y ninguno sobra:

    - la vigencia del canal visual, que sube al rehacer el enjambre y al
      reiniciar. Es lo que borra las curvas al volver al reposo y lo que recoge
      un cambio de perilla, de módulo, de semilla, de problema o de casillas,
      porque todos rehacen el enjambre y con él las rectas de referencia;
    - cuántas épocas lleva cada red, que es lo que crece época a época. Con el
      número de puntos basta: una serie solo crece por el final;
    - qué red divergió y en qué época, que añade su marca vertical y pinta su
      nombre en rojo en la leyenda;
    - el número de épocas de la corrida, que fija el eje horizontal;
    - cuál es la red seleccionada, que va con la curva más gruesa;
    - cuál está bajo el cursor, que va con la más gruesa de las tres;
    - la época que lleva la corrida, que es el número grande de entre las dos
      gráficas. Va aparte del número de puntos de las series porque una época
      que todavía no ha cerrado ninguna red ya movió el número."""
    return (estados.app.token_visual,
            tuple(len(s) for s in orq.motor.series),
            tuple(sorted((i, e) for i, (e, _) in orq.motor.divergencias.items())),
            orq.motor.epocas_max,
            orq.motor.seleccionada,
            _red_hover,
            estados.app.epoca)


def sincronizar_panel2() -> None:
    """Redimensiona y repinta el panel de curvas, una vez por fotograma. Si no
    cambió ni la medida ni la clave, no llama a Dear PyGui.

    Redibuja la lista entera cuando algo cambia, y no por partes: son dos
    gráficas con una curva por red y unos cientos de guiones, y solo cuando hay
    una época nueva o la ventana cambia de tamaño. Es lo que evita tener que
    vigilar que los ejes y las curvas no se separen."""
    global _clave_panel2, _medida_panel2, _polilineas_panel2

    if not dpg.does_item_exist(TAG_DIBUJO_PANEL2):
        return
    if orq.motor.enjambre is None or orq.motor.epocas_max <= 0:
        return

    medida = _medir_panel2()
    clave = _clave_de_panel2()
    if medida is None:
        return                      # se reintenta al fotograma siguiente
    if medida == _medida_panel2 and clave == _clave_panel2:
        return

    ancho, alto = medida
    # La medida y la clave se anotan antes de dibujar: si el dibujo no cabe y
    # avisa, el aviso sale una vez por medida y no uno por fotograma.
    _medida_panel2 = medida
    _clave_panel2 = clave
    dpg.configure_item(TAG_DIBUJO_PANEL2, width=ancho, height=alto)
    dpg.delete_item(TAG_DIBUJO_PANEL2, children_only=True)

    # Cuántas filas se llevan los nombres de las redes, para descontarle a la
    # gráfica de arriba lo que la banda de leyendas crezca. El ancho con que se
    # cuentan es el que el área va a tener, que sale de los mismos márgenes.
    filas_leyenda = max(1, len(_renglones_de_leyenda(
        ancho - config.MARGEN_IZQ_PANEL2 - config.MARGEN_DER_PANEL2)))
    # Tres gráficas en los paréntesis y dos en la suma (D150). Quién reparte el
    # alto depende de cuántas son, y de ahí en adelante el dibujo es el mismo.
    reparto = (visual.tres_areas if orq.motor.problema == "parentesis"
               else visual.dos_areas)
    # Las rectas de la gráfica de arriba llevan un renglón cada una en la banda
    # de encima; la suma lleva tres desde que dibuja su umbral (D176).
    try:
        areas = reparto(ancho, alto, filas_leyenda,
                        len(orq.motor.referencias))
    except RuntimeError as e:
        # Sin áreas no hay curvas dibujadas, así que tampoco hay dónde hacer
        # clic ni qué resaltar.
        _polilineas_panel2 = (None, ())
        print(f"[panel2] no se puede dibujar: {e}")
        return
    _polilineas_panel2 = (estados.app.token_visual, _dibujar_panel2(areas))


# ── El dibujo del panel de curvas ────────────────────────────────────────────
# El orden en que se crean las primitivas es el orden en que Dear PyGui las
# pinta, de abajo arriba: el fondo, la rejilla, los ejes, las etiquetas, las
# rectas de referencia, las marcas de divergencia y, encima de todo, las curvas
# de las redes. Las leyendas y los títulos no van dentro del área sino en
# una banda encima: dentro, las curvas los tapaban.

def _texto(x, y, texto, color, parent) -> None:
    """Una línea de texto al tamaño de los rótulos, que es el único tamaño al
    que el ancho y el alto de un carácter están medidos. A cualquier otro,
    centrar y alinear dejaría de tener fundamento."""
    dpg.draw_text((x, y), texto, color=color, size=config.TAM_TEXTO_ROTULO,
                  parent=parent)


def _marco(area, rango_x: int, suelo: float, techo: float, marcas_y,
           etiqueta_y, parent, con_eje_x: bool = True) -> None:
    """El fondo, la rejilla, los dos ejes y sus etiquetas. Lo comparten todas
    las gráficas, que solo difieren en dónde caen las marcas del eje vertical y
    en cómo se rotulan.

    Las marcas llegan ya calculadas porque no se eligen igual en las dos
    escalas: en lineal se reparten por igual, y en logarítmica caen en la serie
    1, 2, 5 por década, que es la que da números que se leen.

    `con_eje_x` dice si el marco rotula el eje horizontal. La gráfica de la
    señal de error no lo rotula aquí: su eje son los pasos, que es el mismo de
    los mapas de encima, y el panel lo dibuja una sola vez al pie de todo, con
    las marcas centradas en la columna de cada paso. Dibujarlo también aquí
    escribía los mismos números dos veces en el mismo panel, y encima en dos
    sitios distintos de la columna: el marco los pone en el borde derecho de la
    columna y los mapas en su centro."""
    ancho_char = config.ANCHO_CHAR_ROTULO
    alto_linea = config.ALTO_LINEA_ROTULO
    sep = config.SEPARACION_ETIQUETA_EJE

    dpg.draw_rectangle((area.x0, area.y0), (area.x1, area.y1),
                       color=config.COLOR_FONDO_GRAFICA,
                       fill=config.COLOR_FONDO_GRAFICA, parent=parent)

    marcas_x = visual.marcas_eje_x(rango_x)
    for valor in marcas_y:
        _, y = visual.punto_a_pixel(0, valor, area, rango_x, suelo, techo)
        if y <= area.y0 or y >= area.y1:
            continue           # ahí va un borde del marco, no una línea más
        dpg.draw_line((area.x0, y), (area.x1, y),
                      color=config.COLOR_REJILLA_PANEL2, parent=parent)
    for epoca in marcas_x[1:]:
        x, _ = visual.punto_a_pixel(epoca, suelo, area, rango_x, suelo, techo)
        dpg.draw_line((x, area.y0), (x, area.y1),
                      color=config.COLOR_REJILLA_PANEL2, parent=parent)

    dpg.draw_line((area.x0, area.y0), (area.x0, area.y1),
                  color=config.COLOR_BORDE, parent=parent)
    dpg.draw_line((area.x0, area.y1), (area.x1, area.y1),
                  color=config.COLOR_BORDE, parent=parent)

    # Las del eje vertical, alineadas a la derecha junto al eje y centradas en
    # su marca; las del horizontal, centradas bajo la suya. El ancho para
    # alinear sale de la cadena ya compuesta y no del peor caso: con el peor
    # caso, las etiquetas cortas quedarían despegadas del eje.
    for valor in marcas_y:
        texto = etiqueta_y(valor)
        _, y = visual.punto_a_pixel(0, valor, area, rango_x, suelo, techo)
        _texto(area.x0 - sep - len(texto) * ancho_char, y - alto_linea / 2,
               texto, config.COLOR_ATENUADO, parent)
    if not con_eje_x:
        return
    for epoca in marcas_x:
        texto = str(epoca)
        x, _ = visual.punto_a_pixel(epoca, suelo, area, rango_x, suelo, techo)
        _texto(x - len(texto) * ancho_char / 2, area.y1 + sep,
               texto, config.COLOR_ATENUADO, parent)


def _recta(area, valor: float, rango_x: int, suelo: float, techo: float,
           color, parent, umbral: bool = False) -> None:
    """Una recta horizontal de referencia, punteada y a lo ancho del área, sin
    rótulo: su nombre va en la banda de leyendas de encima, porque dentro del
    área las curvas lo tapaban.

    La del umbral de "aprendió" va con un patrón de puntos más grueso y las
    demás con guiones, las dos en el gris de las rectas (D176): el umbral es un
    criterio y no una línea base, y en la suma con T=10 las tres rectas caen a
    pocos píxeles una de otra.

    Si el valor cae fuera de la banda visible no se dibuja: una línea pegada al
    borde se confundiría con el eje."""
    if valor is None or not (suelo <= valor <= techo):
        return
    largo, hueco, grosor = _patron_de_recta(umbral)
    _, y = visual.punto_a_pixel(0, valor, area, rango_x, suelo, techo)
    for inicio, fin in visual.trocear_en_guiones(
            [(area.x0, y), (area.x1, y)], largo, hueco):
        dpg.draw_line(inicio, fin, color=color, thickness=grosor,
                      parent=parent)


def _patron_de_recta(umbral: bool) -> tuple:
    """(largo del guion, hueco, grosor) de una recta de referencia: puntos
    para el umbral de "aprendió" y guiones para las líneas base. Lo usan la
    recta y su muestra en la leyenda, que tienen que verse iguales."""
    if umbral:
        return (config.LARGO_PUNTO_UMBRAL, config.HUECO_PUNTO_UMBRAL,
                config.GROSOR_UMBRAL)
    return config.LARGO_GUION, config.HUECO_GUION, 1.0


def _marca_divergencia(area, epoca: int, rango_x: int, suelo: float,
                       techo: float, parent) -> None:
    """La marca de que una red divergió: una línea vertical punteada en rojo, de
    arriba abajo del área. Quién divergió lo dice la leyenda, que pinta su
    nombre en el mismo rojo; escribirlo también aquí dejaba dos rótulos encima
    de las curvas cuando varias redes divergían en la misma época."""
    if not (0 <= epoca <= rango_x):
        return
    x, _ = visual.punto_a_pixel(epoca, suelo, area, rango_x, suelo, techo)
    for inicio, fin in visual.trocear_en_guiones(
            [(x, area.y0), (x, area.y1)], config.LARGO_GUION,
            config.HUECO_GUION):
        dpg.draw_line(inicio, fin, color=config.COLOR_DIVERGENTE,
                      parent=parent)


def _curva(area, puntos, rango_x: int, suelo: float, techo: float, color,
           parent, grosor: float = None) -> None:
    """La curva de una red, recortada contra la banda visible, con una marca
    triangular en el borde superior en cada punto que se pasa del techo.

    La marca existe porque el eje de la pérdida tiene el techo fijo por fuera de
    los datos, en un poco más de la línea base (D37): sin ella, una pérdida que
    explota desaparecería del dibujo, o —peor— se quedaría aplastada contra el
    borde como una línea plana que se lee como un valor constante que nadie
    midió.

    Por abajo no hay marca. La tuvo, en el panel de la señal de error, con un
    renglón de triángulos por red (D84), y ahí ese renglón se cambió por una
    tira por red debajo del área, que es la que ahora dice qué pasos quedan bajo
    el piso. En el panel de curvas no hace falta ninguna de las dos cosas: el
    suelo de la pérdida es cero y una pérdida no es negativa.

    `grosor` es con qué grosor va la línea; sin él, el de una curva corriente.
    La curva de la red seleccionada va más gruesa y la que está bajo el cursor
    aún más (spec §8.4, §8.7).

    Un tramo de un solo punto se dibuja como un círculo: una polilínea de un
    punto no dibuja nada, y la primera época es la que el alumno mira antes que
    ninguna.

    Devuelve los tramos que dibujó, en píxeles, para que quien busque la curva
    bajo el ratón recorra la misma geometría que se pintó (D147 de TalleCNN).
    Son los tramos visibles y no la curva entera: donde la curva se sale de la
    banda no hay nada dibujado, y ahí señalarla no debe seleccionarla."""
    tramos_px = []
    for tramo in visual.recortar_por_banda(puntos, suelo, techo):
        pixeles = [visual.punto_a_pixel(e, v, area, rango_x, suelo, techo)
                   for e, v in tramo]
        tramos_px.append(pixeles)
        if len(pixeles) == 1:
            dpg.draw_circle(pixeles[0], config.RADIO_PUNTO_CURVA,
                            color=color, fill=color, parent=parent)
        else:
            dpg.draw_polyline(pixeles, color=color,
                              thickness=grosor or config.GROSOR_CURVA,
                              parent=parent)

    lado = config.LADO_MARCA_FUERA
    for epoca, valor in puntos:
        if math.isnan(valor):
            continue           # una época que divergió no marca nada
        if math.isfinite(valor) and valor > techo:
            x, _ = visual.punto_a_pixel(epoca, suelo, area, rango_x, suelo,
                                        techo)
            dpg.draw_triangle((x, area.y0), (x - lado, area.y0 + lado),
                              (x + lado, area.y0 + lado), color=color,
                              fill=color, parent=parent)
    return tramos_px


def _curva_punteada(area, puntos, rango_x: int, suelo: float, techo: float,
                    color, parent) -> None:
    """Una curva punteada, recortada contra la banda visible como `_curva`. Es
    la pérdida de entrenamiento del texto, que va en el color de su red y no se
    selecciona con el ratón: lo que se selecciona es la de prueba. La usa
    también la señal de error para la curva de la época cero de la red
    seleccionada (D172)."""
    for tramo in visual.recortar_por_banda(puntos, suelo, techo):
        pixeles = [visual.punto_a_pixel(e, v, area, rango_x, suelo, techo)
                   for e, v in tramo]
        if len(pixeles) == 1:
            dpg.draw_circle(pixeles[0], config.RADIO_PUNTO_CURVA,
                            color=color, parent=parent)
            continue
        for inicio, fin in visual.trocear_en_guiones(
                pixeles, config.LARGO_GUION, config.HUECO_GUION):
            dpg.draw_line(inicio, fin, color=color,
                          thickness=config.GROSOR_CURVA_PUNTEADA,
                          parent=parent)


# Lo que una entrada de leyenda ocupa además de su texto: el trazo de muestra,
# el hueco entre el trazo y el texto, y el hueco hasta la entrada siguiente.
LARGO_TRAZO_LEYENDA = 16
HUECO_TRAZO_TEXTO = 5
HUECO_ENTRE_LEYENDAS = 18


def _ancho_de_leyenda(entrada) -> float:
    """Lo que mide una entrada de leyenda, trazo y huecos incluidos. El texto se
    mide contando caracteres, porque la fuente es de paso fijo."""
    return (len(entrada[0]) * config.ANCHO_CHAR_ROTULO + LARGO_TRAZO_LEYENDA
            + HUECO_TRAZO_TEXTO + HUECO_ENTRE_LEYENDAS)


def _repartir_leyenda(entradas, ancho: float) -> list:
    """Las entradas de una leyenda repartidas en los renglones que hagan falta
    para que ninguna se salga de `ancho`. Devuelve una lista de renglones.

    Hace falta desde el módulo Unidades. Con las tres redes de Celda la leyenda
    del panel de curvas cabía en un renglón en la ventana mínima; con las cuatro
    de Unidades, cuyos nombres son más largos, no cabe: medido, pide 464 píxeles
    y el panel deja 360, así que las dos últimas redes se dibujaban fuera de la
    lista y no se veían. Una leyenda a la que le faltan redes es peor que una
    leyenda alta: dice que hay dos curvas cuando hay cuatro.

    Un renglón lleva al menos una entrada aunque no quepa, porque partir el
    nombre de una red no arreglaría nada."""
    renglones = []
    actual, usado = [], 0.0
    for entrada in entradas:
        mide = _ancho_de_leyenda(entrada)
        if actual and usado + mide > ancho:
            renglones.append(actual)
            actual, usado = [], 0.0
        actual.append(entrada)
        usado += mide
    if actual:
        renglones.append(actual)
    return renglones


def _renglones_de_leyenda(ancho_area: float) -> list:
    """La leyenda de las redes del panel de curvas, repartida en los renglones
    que su ancho pida: una entrada por red con su color, y una más que dice qué
    marca la divergencia cuando alguna divergió.

    La calculan dos sitios con el mismo ancho y tiene que dar lo mismo en los
    dos: quien reparte el alto del panel, antes de dibujar nada, y quien dibuja
    la banda. Por eso vive aquí y no dentro del dibujo.

    El nombre de una red divergida va en rojo, como en todos los paneles, y su
    trazo conserva el color de la red: la curva que quedó dibujada es de ese
    color y la leyenda tiene que poder reconocerla (D35)."""
    divergidas = set(orq.motor.divergencias)
    redes = [(etiqueta,
              config.COLOR_DIVERGENTE if i in divergidas
              else orq.motor.colores[i],
              False, orq.motor.colores[i])
             for i, etiqueta in enumerate(orq.motor.etiquetas)]
    if divergidas:
        redes.append((config.TEXTO_DIVERGIO, config.COLOR_DIVERGENTE, True))
    # En el texto las curvas punteadas son la pérdida de entrenamiento de cada
    # red, en su color; la leyenda lo dice una vez con un trazo punteado gris.
    if redes and orq.motor.problema == "texto":
        redes.append((config.TEXTO_LEYENDA_ENTRENAMIENTO,
                      config.COLOR_ATENUADO, True))
    if not redes:
        return []
    return _repartir_leyenda(redes, ancho_area - config.ANCHO_TITULO_PANEL2)


def _banda_leyenda(x, y, entradas, parent) -> float:
    """Una fila de leyenda: por cada entrada, un trazo de muestra y su texto, en
    el color que se le diga. Devuelve la x en que acaba, para poner otra cosa
    detrás.

    Cada entrada es (texto, color, punteado). El trazo se dibuja punteado cuando
    lo que representa es una recta de referencia y continuo cuando es la curva
    de una red, para que el trazo de la leyenda y lo que hay en la gráfica se
    reconozcan entre sí. `punteado` puede ser además un patrón (largo, hueco,
    grosor), que es como va la muestra del umbral de "aprendió" (D176)."""
    largo_trazo = LARGO_TRAZO_LEYENDA
    for entrada in entradas:
        texto, color, punteado = entrada[:3]
        # El cuarto campo, si viene, es el color del trazo cuando no es el del
        # texto. Pasa con una red que divergió: su nombre va en rojo, como en
        # todos los paneles, pero su curva sigue siendo de su color (D35) y la
        # muestra de la leyenda tiene que ser reconocible en la gráfica.
        color_trazo = entrada[3] if len(entrada) > 3 else color
        medio = y + config.ALTO_LINEA_ROTULO / 2 - 1
        if isinstance(punteado, tuple):
            largo, hueco, grosor = punteado
            for inicio, fin in visual.trocear_en_guiones(
                    [(x, medio), (x + largo_trazo, medio)], largo, hueco):
                dpg.draw_line(inicio, fin, color=color_trazo,
                              thickness=grosor, parent=parent)
        elif punteado:
            for inicio, fin in visual.trocear_en_guiones(
                    [(x, medio), (x + largo_trazo, medio)], 4.0, 3.0):
                dpg.draw_line(inicio, fin, color=color_trazo, parent=parent)
        else:
            dpg.draw_line((x, medio), (x + largo_trazo, medio),
                          color=color_trazo,
                          thickness=config.GROSOR_CURVA, parent=parent)
        x += largo_trazo + HUECO_TRAZO_TEXTO
        _texto(x, y, texto, color, parent)
        x += len(texto) * config.ANCHO_CHAR_ROTULO + HUECO_ENTRE_LEYENDAS
    return x


def _dibujar_panel2(areas) -> tuple:
    """Dibuja las gráficas del panel de curvas con lo que haya en el motor, y
    devuelve las polilíneas de la de arriba —pares de índice de red y puntos en
    píxeles— para el clic y el cursor.

    Son dos en la suma, la pérdida de prueba y la norma del gradiente, y tres en
    los paréntesis, con el acierto arriba, la entropía cruzada en medio y el
    gradiente abajo (D150). Las polilíneas son siempre de la de arriba: es la
    que se mira, y las dos cosas que el ratón hace sobre ella —seleccionar una
    red y resaltar la que tiene debajo— no cambian según el problema.

    Las escalas verticales de las gráficas de arriba son lineales y fijas, y las
    dos cosas son decisiones. Lineal porque en logarítmica las dos rectas de la
    suma —1/6 y 1/6 - 1/(3T), que con T=10 valen 0.1667 y 0.1333— quedan a una
    décima de década y no se distinguen, y la lección del panel es la meseta en
    esas rectas y el despegue (D34). Fija porque un eje que sigue a las curvas
    convierte el ruido en oscilación cuando ninguna red baja (D37). La del
    gradiente sí es logarítmica y sí sigue a las curvas: ahí el recorrido es de
    varios órdenes de magnitud y no hay ninguna referencia que fije el techo."""
    dl = TAG_DIBUJO_PANEL2
    rango_x = orq.motor.epocas_max
    divergidas = set(orq.motor.divergencias)
    # Las curvas se dibujan en un orden y no en cualquiera: primero las demás y
    # al final la seleccionada y la del cursor, para que la que hay que mirar
    # quede encima de las que la cruzan.
    orden = sorted(range(len(orq.motor.series)),
                   key=lambda i: (i == orq.motor.seleccionada,
                                  i == _red_hover))

    # La época sale del campo que trae cada registro y nunca de su posición en
    # la lista: una red que divergió tiene la lista más corta, y usar la
    # posición le desplazaría la curva.
    def serie_de(campo, transformar=None):
        return [[(c["epoca"],
                  c[campo] if transformar is None else transformar(c[campo]))
                 for c in serie]
                for serie in orq.motor.series]

    series_gradiente = serie_de("norma_gradiente", visual.a_escala_log)

    if orq.motor.problema == "parentesis":
        area_arriba, area_entropia, area_gradiente = areas
        polilineas = _grafica_lineal(
            area_arriba, serie_de("metrica_prueba"), rango_x,
            config.SUELO_ACIERTO_PANEL2, config.TECHO_ACIERTO_PANEL2,
            orq.motor.referencias, config.TITULO_GRAFICA_ACIERTO, True,
            divergidas, orden, dl)
        _grafica_lineal(
            area_entropia, serie_de("perdida_prueba"), rango_x, 0.0,
            visual.techo_perdida(orq.motor.linea_base),
            orq.motor.referencias_entropia, config.TITULO_GRAFICA_ENTROPIA,
            False, divergidas, orden, dl)
    elif orq.motor.problema == "manchas":
        # La medida de D5 y no la pérdida: es la que se compara con la
        # persistencia y con el atajo, que son las dos rectas (D159). Las dos
        # difieren solo en dividir entre la varianza de la serie anterior a
        # 1986-09, que en la escala normalizada vale uno salvo el redondeo.
        area_arriba, area_gradiente = areas
        polilineas = _grafica_lineal(
            area_arriba, serie_de("metrica_prueba"), rango_x, 0.0,
            visual.techo_perdida(orq.motor.referencias[0][0]),
            orq.motor.referencias, config.TITULO_GRAFICA_MANCHAS, True,
            divergidas, orden, dl)
    elif orq.motor.problema == "texto":
        # Las dos pérdidas en bits por carácter, la de prueba continua y la de
        # entrenamiento punteada en el color de su red (spec §5.4). El techo es
        # el de D37 sobre la línea base, que aquí es el atajo de 1 carácter
        # (D167). La de entrenamiento se dibuja antes, para que la de prueba,
        # que es la que se compara con las rectas, quede encima.
        area_arriba, area_gradiente = areas
        prueba, entrenamiento = orq.curvas_del_texto()
        techo = visual.techo_perdida(orq.motor.referencias[0][0])
        for indice in orden:
            _curva_punteada(area_arriba, entrenamiento[indice], rango_x, 0.0,
                            techo, orq.motor.colores[indice], dl)
        polilineas = _grafica_lineal(
            area_arriba, prueba, rango_x, 0.0, techo, orq.motor.referencias,
            config.TITULO_GRAFICA_TEXTO, True, divergidas, orden, dl)
    else:
        area_arriba, area_gradiente = areas
        polilineas = _grafica_lineal(
            area_arriba, serie_de("perdida_prueba"), rango_x, 0.0,
            visual.techo_perdida(orq.motor.linea_base), orq.motor.referencias,
            config.TITULO_GRAFICA_PERDIDA, True, divergidas, orden, dl)

    _grafica_log(area_gradiente, series_gradiente, rango_x,
                 config.TITULO_GRAFICA_GRADIENTE, divergidas, orden, dl)
    _numero_de_la_epoca(area_arriba, dl)
    return polilineas


def _grafica_lineal(area, series, rango_x: int, suelo: float, techo: float,
                    referencias, titulo: str, con_leyenda: bool, divergidas,
                    orden, parent) -> tuple:
    """Una gráfica de eje vertical lineal y fijo: el marco con su rejilla, las
    rectas de referencia, las marcas de las redes que divergieron y una curva
    por red. Devuelve sus polilíneas en píxeles, por si quien la pide las
    necesita para el ratón.

    `con_leyenda` dice si encima va la leyenda de las redes, que solo lleva la
    gráfica de arriba: los colores son los mismos en todas, así que repetirla
    gastaría una fila de cada una para decir lo que ya está dicho.

    Los títulos, las leyendas y los rótulos de las rectas no van dentro del área
    sino en una banda encima: dentro los tapaban las curvas, que es lo que
    Miguel vio en pantalla con T=100, donde la curva de la RNN simple corre
    pegada a la línea base de punta a punta (D38)."""
    alto_linea = config.ALTO_LINEA_ROTULO
    _marco(area, rango_x, suelo, techo,
           visual.marcas_eje_y_lineal(suelo, techo),
           lambda v: visual.etiqueta_eje_y(
               v, (techo - suelo) / config.DIVISIONES_REJILLA_PANEL2),
           parent)
    for valor, _, umbral in referencias:
        _recta(area, valor, rango_x, suelo, techo,
               config.COLOR_REFERENCIA, parent, umbral=umbral)
    for indice in sorted(divergidas):
        epoca, _ = orq.motor.divergencias[indice]
        _marca_divergencia(area, epoca, rango_x, suelo, techo, parent)
    polilineas = []
    for indice in orden:
        for tramo in _curva(area, series[indice], rango_x, suelo, techo,
                            orq.motor.colores[indice], parent,
                            grosor=_grosor_con_cursor(indice)):
            polilineas.append((indice, tramo))

    # Las redes pueden llevarse más de una fila, y por eso la primera se cuenta
    # desde abajo: la banda crece hacia arriba y las filas de las rectas se
    # quedan donde estaban, pegadas al área. El alto que la banda necesita ya lo
    # descontó el reparto de áreas con el mismo número de filas.
    renglones = _renglones_de_leyenda(area.x1 - area.x0) if con_leyenda else []
    fila2 = area.y0 - len(referencias) * alto_linea - 1
    # Al menos una fila aunque no haya ninguna red, que es el mismo número con
    # que se repartió el alto: así el título cae donde el área lo espera.
    fila1 = fila2 - max(1, len(renglones)) * alto_linea - 1
    _texto(area.x0, fila1, titulo, config.COLOR_ATENUADO, parent)
    for numero, renglon in enumerate(renglones):
        ancho_renglon = sum(_ancho_de_leyenda(e) for e in renglon)
        _banda_leyenda(max(area.x0 + config.ANCHO_TITULO_PANEL2,
                           area.x1 - ancho_renglon),
                       fila1 + numero * alto_linea, renglon, parent)
    # Una fila por recta y no las dos en la misma: juntas no caben en el ancho
    # del panel y la segunda se cortaba por la derecha, que es lo que Miguel
    # vio en pantalla ("sumar todo sin mirar las ma").
    for numero, (valor, rotulo, umbral) in enumerate(referencias):
        if not rotulo or valor is None:
            continue
        _banda_leyenda(area.x0, fila2 + numero * alto_linea,
                       [(f"{valor:.4f} {rotulo}", config.COLOR_REFERENCIA,
                         _patron_de_recta(umbral) if umbral else True)],
                       parent)

    if not any(series):
        texto = config.TEXTO_PANEL2_SIN_DATOS
        _texto((area.x0 + area.x1) / 2
               - len(texto) * config.ANCHO_CHAR_ROTULO / 2,
               (area.y0 + area.y1) / 2 - alto_linea / 2,
               texto, config.COLOR_ATENUADO, parent)
    return tuple(polilineas)


def _grafica_log(area, series, rango_x: int, titulo: str, divergidas, orden,
                 parent) -> None:
    """La gráfica de la norma del gradiente: eje logarítmico que sigue a las
    curvas y sin ninguna recta de referencia.

    Sin recta porque el entorno no recorta el gradiente en ningún módulo (spec
    §3.2), así que no hay ningún umbral que marcar. El eje incluye los valores
    finitos de una red que divergió, porque el gradiente creciendo hasta
    reventar es justo lo que hay que ver y la escala es logarítmica, así que un
    valor grande no aplasta a las otras curvas (D77)."""
    suelo, techo = visual.rango_vertical(series, suelo_minimo=None)
    _marco(area, rango_x, suelo, techo,
           visual.marcas_eje_y_log(suelo, techo, area.y1 - area.y0,
                                   config.ALTO_LINEA_ROTULO),
           visual.etiqueta_eje_y_log, parent)
    for indice in sorted(divergidas):
        epoca, _ = orq.motor.divergencias[indice]
        _marca_divergencia(area, epoca, rango_x, suelo, techo, parent)
    for indice in orden:
        _curva(area, series[indice], rango_x, suelo, techo,
               orq.motor.colores[indice], parent,
               grosor=_grosor_con_cursor(indice))
    _texto(area.x0, area.y0 - 2 * config.ALTO_LINEA_ROTULO - 1, titulo,
           config.COLOR_ATENUADO, parent)


def _numero_de_la_epoca(area_perdida, parent) -> None:
    """La época que lleva la corrida, como número grande entre las dos gráficas
    y pegado al borde derecho, con la palabra "época" encima.

    Dónde cabe y por qué ahí. El hueco entre las dos gráficas lo ocupan, arriba,
    las etiquetas del eje de épocas de la de arriba, y abajo el título de la de
    abajo, que empieza por la izquierda y mide 266 píxeles; a la derecha de ese
    título queda sitio libre hasta el borde, y es donde va el número. Así no
    tapa nada y queda en la mitad del panel, a la altura de los ojos cuando se
    mira la corrida avanzar.

    El ancho del número se calcula y no se mide: `get_text_size` mide al tamaño
    de la fuente y no al del dibujo, y la fuente por omisión es de paso fijo y
    escala con el tamaño, así que un carácter mide lo que mide a 13 por la razón
    de los dos tamaños. Es una inferencia y no una medición; lo que la hace
    segura es que el número se alinea por la derecha dentro de un hueco con
    margen de sobra, así que errar unos píxeles no corta nada."""
    ancho_char = (config.ANCHO_CHAR_ROTULO * config.TAM_TEXTO_EPOCA
                  / config.TAM_TEXTO_ROTULO)
    texto = str(estados.app.epoca)
    x_derecha = area_perdida.x1
    y_rotulo = area_perdida.y1 + config.ALTO_LINEA_ROTULO + 6
    _texto(x_derecha - len(config.TEXTO_ROTULO_EPOCA)
           * config.ANCHO_CHAR_ROTULO, y_rotulo, config.TEXTO_ROTULO_EPOCA,
           config.COLOR_ATENUADO, parent)
    dpg.draw_text((x_derecha - len(texto) * ancho_char,
                   y_rotulo + config.ALTO_LINEA_ROTULO),
                  texto, color=config.COLOR_TEXTO,
                  size=config.TAM_TEXTO_EPOCA, parent=parent)


# ── El panel 1, arriba: los mapas y la señal de error ────────────────────────
# Un mapa de calor por red, uno encima de otro con el eje de los pasos alineado,
# y debajo una gráfica con g_t de la época actual de todas (spec §6.2, §6.3) y,
# discontinua, la de la época cero de la seleccionada (D172).
#
# El panel 1 tiene dos listas de dibujo, ésta y la de las vistas de la red
# seleccionada, con la fila de controles de las vistas entre las dos. Las dos
# usan los márgenes laterales del panel y no unos propios, y eso es lo que
# alinea el eje de los pasos de punta a punta del panel: una columna es el mismo
# paso en los mapas, en la señal de error y en las vistas que tienen el paso en
# horizontal (spec §8.3). Cuánto alto se lleva cada lista lo reparte
# `_medir_panel1`.
#
# Un clic en un mapa selecciona su red (spec §8.7). El clic va sobre la lista de
# dibujo entera y no sobre cada mapa, porque un mapa es una primitiva de dibujo
# y no un widget con manejadores propios; qué mapa se tocó lo resuelve
# `visual.mapa_en_punto` sobre las mismas áreas que se dibujaron, como el clic
# en una celda de TalleCNN (D146 a D148 de allí).
#
# Los mapas van en el orden de las casillas, con el eje de los pasos alineado,
# porque la lección es dónde se apaga la señal a lo largo de t: con los ejes en
# la misma vertical, el mismo paso de dos redes cae en la misma columna y se
# compara mirando (D39). La época cero —la sonda con los pesos de antes de
# entrenar— es la fila de arriba, y cada época nueva agrega una fila debajo
# (D40). El mapa de la red seleccionada lleva el marco más grueso (spec §8.7).
#
# Cada mapa se dibuja como una textura y no como una rejilla de rectángulos. Con
# T=200 y doscientas épocas, la rejilla serían cuarenta mil rectángulos por red
# y por repintado; la textura es un solo dibujo. Las texturas se crean una vez,
# tantas como redes caben en el dispositivo más generoso y con el mayor tamaño
# que cualquier problema puede necesitar, y de cada una se dibuja solo el trozo
# que toca: recrear una textura con el mismo nombre es lo que en TalleCNN
# lanzaba "Alias already exists" (I26).

TAG_DIBUJO_MAPAS = "dibujo_mapas"
TAG_SELECTOR_ESTADO = "selector_estado_lstm"
TAG_HANDLERS_MAPAS = "handlers_mapas"
TAGS_TEXTURA_MAPA = tuple(f"textura_mapa_{i}"
                          for i in range(config.TEXTURAS_MAPA))

_clave_mapas = None
_medida_mapas = None
# Las áreas de los mapas tal como se dibujaron la última vez, con el token de
# vigencia del enjambre con que se dibujaron. Son las que el clic recorre: el
# dibujo y el clic leen la misma geometría, que es la disciplina de D71 de
# TalleCNN. El token hace falta porque entre que el enjambre cambia y el
# repintado siguiente, las guardadas son del enjambre anterior y pueden tener
# más áreas que redes hay.
_areas_dibujadas = (None, ())
# Qué estado de la LSTM se está mirando, el oculto o la celda. Es una
# preferencia de visualización y vive aquí y no en el motor: no cambia nada de
# lo que se calcula, porque el hilo visual manda los dos estados en cada paquete
# y el selector solo elige cuál se dibuja. Por eso cambiarlo muestra toda la
# historia en el otro estado y no solo las épocas que siguen.
_estado_mirado = config.ESTADO_OCULTO


def _cb_selector_estado(sender, app_data) -> None:
    """El selector entre el estado oculto y la celda, que solo tiene sentido
    cuando hay una LSTM. No pide nada al hilo visual: las filas de los dos
    estados ya están guardadas, así que al cambiarlo el mapa se redibuja entero
    con la historia completa en el otro estado."""
    global _estado_mirado
    for clave, etiqueta in config.ETIQUETAS_ESTADO.items():
        if etiqueta == app_data:
            _estado_mirado = clave
            return


def _cb_clic_mapas(sender, app_data) -> None:
    """Un clic en la lista de los mapas: si cayó dentro de un mapa, selecciona
    su red (spec §8.7).

    El punto se traduce a índice con `visual.mapa_en_punto` sobre las áreas que
    se dibujaron, no sobre unas recalculadas aquí: con una sola fuente de
    geometría, el dibujo y el clic no pueden discrepar sin que se vea.

    Un clic fuera de todo mapa —el hueco entre dos, la banda de los títulos, la
    gráfica de la señal de error— no hace nada. Avisar de un clic en el vacío
    convertiría el uso normal del panel en ruido.

    Lo que el cambio de red arrastra lo hace el motor: `fijar_seleccionada` pide
    al hilo visual el detalle de la red nueva para la época actual, para que las
    vistas cambien sin esperar a la época siguiente, y recalcula la matriz de
    memoria si había una (D58, D95). Aquí no hay que marcar nada como sucio: la
    clave de los dos repintados lleva la red seleccionada.

    Qué se ve y cuándo. El marco grueso salta al mapa nuevo en este mismo
    fotograma, porque los callbacks corren antes de que el fotograma pinte. Las
    vistas tardan lo que tarde el detalle en volver del hilo visual, unas
    décimas de segundo, y mientras tanto dicen que no hay época: dibujar el
    detalle de la red anterior con el nombre de la nueva sería mentir, y es lo
    que `app.detalle_vigente` impide."""
    token, areas = _areas_dibujadas
    if token != estados.app.token_visual or not areas:
        return
    x, y = dpg.get_drawing_mouse_pos()
    indice = visual.mapa_en_punto(areas, x, y)
    if indice is None or indice >= len(orq.motor.etiquetas):
        return
    orq.fijar_seleccionada(indice)


def construir_mapas() -> None:
    """Monta el selector de estado y la lista de dibujo de los mapas dentro del
    panel 1, y crea las texturas de los mapas.

    El selector nace oculto y lo muestra la sincronización cuando alguna red del
    enjambre es una LSTM, que es el único caso en que hay dos estados entre los
    que elegir: la RNN simple y la GRU solo tienen el oculto.

    El manejador del clic se crea aquí, una sola vez y junto con la lista: la
    lista no se destruye nunca —de ella solo se borran los hijos—, así que el
    manejador le sobrevive a todos los repintados (D124 de TalleCNN)."""
    with dpg.texture_registry():
        vacia = [0.0] * (config.ANCHO_TEXTURA_MAPA
                         * config.ALTO_TEXTURA_MAPA * 4)
        for tag in TAGS_TEXTURA_MAPA:
            dpg.add_dynamic_texture(config.ANCHO_TEXTURA_MAPA,
                                    config.ALTO_TEXTURA_MAPA, vacia, tag=tag)
    with dpg.group(parent=config.TAG_PANEL1, horizontal=True):
        dpg.add_spacer(width=8)
        dpg.add_combo(list(config.ETIQUETAS_ESTADO.values()),
                      tag=TAG_SELECTOR_ESTADO, width=150, show=False,
                      default_value=config.ETIQUETAS_ESTADO[_estado_mirado],
                      callback=_cb_selector_estado)
    dpg.add_drawlist(width=1, height=1, tag=TAG_DIBUJO_MAPAS,
                     parent=config.TAG_PANEL1)
    with dpg.item_handler_registry(tag=TAG_HANDLERS_MAPAS):
        dpg.add_item_clicked_handler(callback=_cb_clic_mapas)
    dpg.bind_item_handler_registry(TAG_DIBUJO_MAPAS, TAG_HANDLERS_MAPAS)


def _medir_panel1(redes: int):
    """El ancho del panel 1 y el alto que le toca a cada una de sus dos listas
    de dibujo: `(ancho, alto de los mapas, alto de las vistas)`, o `None`
    mientras Dear PyGui no sepa decir dónde está alguna de las dos.

    Lo que se mide y lo que se calcula. Del panel se leen su ancho y su borde
    inferior, y de las dos listas, dónde empieza cada una. Lo que queda entre la
    primera y el borde de abajo se reparte entre las dos, y antes se descuenta
    lo que gastan los widgets que van en medio: la fila con el selector de
    vistas, el selector de muestra y el botón de la matriz, y la línea que
    caracteriza la muestra, que puede ocupar uno o dos renglones según el ancho.

    Ese descuento se mide y no se escribe como constante: sale de dónde empieza
    la segunda lista menos dónde acaba la primera, y no depende del alto que las
    listas tengan, así que el reparto no se persigue a sí mismo de un fotograma
    al siguiente. Lo mismo vale para el selector entre h_t y c_t, que aparece y
    desaparece con las LSTM del enjambre y mueve la primera lista 25 píxeles
    hacia abajo: lo que se lee es dónde está, no dónde debería estar.

    Los dos suelos, y en qué orden mandan. A las vistas se les garantiza
    `ALTO_MINIMO_VISTAS` aunque la proporción les dé menos, porque por debajo de
    eso la columna de cifras del espectro no cabe y la vista pierde la mitad de
    lo que dice. Pero si con eso los mapas se quedan por debajo de lo que
    `visual.alto_minimo_mapas` pide, manda ese otro suelo y las vistas se
    encogen: unos mapas sin alto no se dibujan en absoluto —`areas_mapas` no
    devuelve áreas— y la mitad de arriba del panel se quedaría en blanco,
    mientras que unas vistas cortas siguen dibujando (spec §8.1). Solo se llega
    ahí con cuatro redes, el selector entre h_t y c_t en pantalla y la ventana
    en su tamaño mínimo, que es una combinación que ningún módulo de esta
    versión produce: los de cuatro valores no llevan LSTM."""
    if not (dpg.does_item_exist(config.TAG_PANEL1)
            and dpg.does_item_exist(TAG_DIBUJO_MAPAS)
            and dpg.does_item_exist(TAG_DIBUJO_VISTAS)):
        return None
    estado_panel = dpg.get_item_state(config.TAG_PANEL1)
    arriba = dpg.get_item_state(TAG_DIBUJO_MAPAS)
    abajo = dpg.get_item_state(TAG_DIBUJO_VISTAS)
    if ("rect_size" not in estado_panel or "rect_min" not in arriba
            or "rect_size" not in arriba or "rect_min" not in abajo):
        return None

    ancho = int(estado_panel["rect_size"][0]) - config.MARGEN_INTERIOR_PANEL2
    fondo = estado_panel["pos"][1] + estado_panel["rect_size"][1]
    tope_arriba = arriba["rect_min"][1]
    entre_listas = (abajo["rect_min"][1] - tope_arriba
                    - arriba["rect_size"][1])
    total = int(fondo - tope_arriba - entre_listas
                - config.MARGEN_INTERIOR_PANEL2)
    if ancho <= 0 or total <= 0:
        return None

    # El renglón de la cadena de los paréntesis (D173) está entre las dos listas
    # y su alto lo pierden las vistas, no los mapas: la proporción se aplica al
    # total que habría sin él. Se mide como lo demás, desde dónde empieza hasta
    # dónde empieza la lista de las vistas; oculto, en los demás problemas, no
    # cuenta y el reparto es el de siempre.
    alto_cadena = 0
    if dpg.does_item_exist(TAG_GRUPO_CADENA) \
            and dpg.is_item_shown(TAG_GRUPO_CADENA):
        estado_cadena = dpg.get_item_state(TAG_TEXTO_CADENA)
        if "rect_min" in estado_cadena:
            alto_cadena = max(0, int(abajo["rect_min"][1]
                                     - estado_cadena["rect_min"][1]))
    alto_mapas = int((total + alto_cadena) * config.PROP_MAPAS_Y_SENAL)
    alto_vistas = total - alto_mapas
    if alto_vistas < config.ALTO_MINIMO_VISTAS:
        alto_vistas = min(config.ALTO_MINIMO_VISTAS, total)
        alto_mapas = total - alto_vistas
    minimo_mapas = visual.alto_minimo_mapas(max(redes, 1))
    if alto_mapas < minimo_mapas:
        alto_mapas = min(minimo_mapas, total)
        alto_vistas = total - alto_mapas
    if alto_mapas <= 0 or alto_vistas <= 0:
        return None
    return ancho, alto_mapas, alto_vistas


def _filas_de(indice: int, estado: str) -> list:
    """Las filas del mapa de una red, de la época cero hacia abajo, en el estado
    que se pida.

    Una época sin fila deja un hueco en None, y hay dos motivos para que falte:
    la época en que la red divergió, de la que no se guarda copia de los pesos
    porque con pesos que no son finitos la sonda no da nada que dibujar, y una
    época cuyo paquete todavía no ha vuelto del hilo visual. Los dos se ven
    igual, como una franja sin pintar, y el segundo dura lo que tarde la sonda.

    Si la red no tiene el estado que se pide —la celda solo existe en la LSTM—
    se devuelven sus filas del estado oculto, que es lo único que tiene."""
    filas = []
    for epoca in range(orq.motor.epocas_max + 1):
        resultados = orq.motor.filas_sonda.get(epoca)
        if resultados is None:
            filas.append(None)
            continue
        fila = None
        for resultado in resultados:
            if resultado.indice != indice or resultado.sonda is None:
                continue
            fila = resultado.sonda.get(estado) or resultado.sonda["h"]
        filas.append(fila)
    return filas


def _hay_celda() -> bool:
    """¿Alguna red del enjambre tiene estado de celda? Solo la LSTM lo tiene, y
    es lo que decide si el selector se muestra."""
    for resultados in orq.motor.filas_sonda.values():
        for resultado in resultados:
            if resultado.sonda is not None and resultado.sonda.get("c"):
                return True
    return False


def _estado_de_la_red(indice: int) -> str:
    """El estado que se dibuja de esa red: el que el selector pide si la red lo
    tiene, y el oculto si no.

    El selector es uno para todo el enjambre y la celda solo existe en la LSTM
    (spec §6.2), así que con el selector en la celda la RNN simple y la GRU
    siguen dibujando lo único que tienen. Lo que no pueden es decir que están
    dibujando la celda, y eso es lo que esta función arregla: de ella salen el
    rótulo de cada mapa, el renglón de cada red en la leyenda de la señal de
    error y el título y la escala de las vistas."""
    if _estado_mirado == config.ESTADO_CELDA and not orq.tiene_celda(indice):
        return config.ESTADO_OCULTO
    return _estado_mirado


def _estados_de_las_redes() -> tuple:
    """(el estado que dibuja cada red, si no todas dibujan el mismo).

    Cuando todas dibujan el mismo, el estado se dice una sola vez, en el título
    de encima de los mapas; cuando no, el título deja de nombrarlo y lo dice el
    rótulo de cada mapa. Así no se repite cuatro veces lo que vale para todas, y
    nunca queda una red rotulada con un estado que no es el suyo."""
    suyos = [_estado_de_la_red(indice)
             for indice in range(len(orq.motor.etiquetas))]
    # Sin redes no hay estado de ninguna, y quien pide el título necesita uno:
    # va el del selector, que es lo que el enjambre siguiente dibujará.
    if not suyos:
        return [_estado_mirado], False
    return suyos, len(set(suyos)) > 1


def _nombre_de_la_red(indice: int, mezcla: bool, breve: bool = False) -> str:
    """Cómo se rotula una red en el panel 1: su etiqueta, y detrás el estado que
    dibuja cuando no todas dibujan el mismo.

    `breve` escribe el estado con su letra, h o c, en lugar de con su nombre. Lo
    usa la leyenda de la señal de error, donde el renglón de cada red lleva
    además su factor por paso y los pasos sobre los que se ajustó: con el nombre
    entero mide 68 caracteres y en la ventana mínima le caben 67, así que se
    salía del panel por la derecha. Las letras no se quedan sin explicar: son
    las que el selector de arriba y el rótulo de cada mapa dicen con todas sus
    palabras, y el mapa de cada red está justo encima de su renglón."""
    if not mezcla:
        return orq.motor.etiquetas[indice]
    suyo = _estado_de_la_red(indice)
    return config.TEXTO_RED_Y_ESTADO.format(
        etiqueta=orq.motor.etiquetas[indice],
        estado=suyo if breve else config.ETIQUETAS_ESTADO[suyo])


def _clave_de_los_mapas():
    """Lo que obliga a repintar los mapas: la vigencia del enjambre, cuántas
    redes tiene, cuál está seleccionada, qué épocas tienen ya su fila, qué red
    divergió y en qué época, el número de épocas de la corrida, los pasos de la
    secuencia y qué estado se está mirando.

    Las épocas con fila van como el número de filas y la mayor, y no como el
    conjunto entero: las filas llegan en orden, así que esos dos números
    cambian en cuanto llega una nueva. La época actual entra con ellos, porque
    es la de la última fila y es la que la gráfica de abajo dibuja."""
    return (estados.app.token_visual,
            len(orq.motor.etiquetas),
            orq.motor.seleccionada,
            len(orq.motor.filas_sonda),
            max(orq.motor.filas_sonda, default=-1),
            tuple(sorted((i, e) for i, (e, _) in orq.motor.divergencias.items())),
            orq.motor.epocas_max,
            orq.motor.perilla_cargada,
            _estado_mirado)


def sincronizar_mapas() -> None:
    """Redimensiona y repinta los mapas y la señal de error, una vez por
    fotograma, y muestra el selector de estado cuando hay una LSTM en el
    enjambre."""
    global _clave_mapas, _medida_mapas, _areas_dibujadas

    if not dpg.does_item_exist(TAG_DIBUJO_MAPAS):
        return
    if orq.motor.enjambre is None or orq.motor.epocas_max <= 0:
        return

    _escribir("show/selector_estado", _hay_celda(),
              lambda v: dpg.configure_item(TAG_SELECTOR_ESTADO, show=v))

    medida = _medir_panel1(len(orq.motor.etiquetas))
    clave = _clave_de_los_mapas()
    if medida is None:
        return
    ancho, alto, _ = medida
    if (ancho, alto) == _medida_mapas and clave == _clave_mapas:
        return

    _medida_mapas = (ancho, alto)
    _clave_mapas = clave
    dpg.configure_item(TAG_DIBUJO_MAPAS, width=ancho, height=alto)
    dpg.delete_item(TAG_DIBUJO_MAPAS, children_only=True)

    try:
        areas, area_gt = visual.areas_mapas(ancho, alto,
                                            len(orq.motor.etiquetas))
    except RuntimeError as e:
        # Sin áreas no hay nada dibujado, así que tampoco hay dónde hacer clic:
        # las guardadas se borran para que un clic no seleccione por una
        # geometría que ya no está en pantalla.
        _areas_dibujadas = (None, ())
        print(f"[mapas] no se puede dibujar: {e}")
        return
    _areas_dibujadas = (estados.app.token_visual, areas)
    _dibujar_mapas(areas, area_gt)


def _dibujar_un_mapa(area, indice: int, filas, parent) -> None:
    """Un mapa de calor: la textura de la red con su eje de épocas y la fila de
    la divergencia marcada.

    La textura se rellena entera con los datos de esta corrida, repitiendo cada
    valor en el bloque de píxeles que le toca, y se dibuja completa. Así los dos
    bordes del mapa salen nítidos: dejar los datos en una esquina y recortar con
    coordenadas de textura los pegaba a píxeles sin pintar, y el estirado los
    mezclaba hasta dejarlos grises y borrosos (D46).

    El marco de la red seleccionada va más grueso, que es como se resalta aquí
    (spec §8.7): pintarla de otro color le quitaría el suyo, que es lo que dice
    de qué red es.

    La fila de la divergencia se marca con una línea encima de la imagen y no
    pintándola en la textura: la textura se estira para llenar el área, así que
    una fila pintada de rojo se difuminaría con sus vecinas, y una línea
    dibujada sale nítida."""
    alto_datos = orq.motor.epocas_max + 1
    # El piso y el techo de la escala de color son comunes a todas las redes y
    # fijos durante la corrida; de dónde salen sus dos valores está medido y
    # escrito en `config.PISO_MAPA_GRADIENTE` (D43).
    pixeles = visual.mapa_a_rgba(filas, config.PISO_MAPA_GRADIENTE,
                                 config.TECHO_MAPA_GRADIENTE,
                                 config.ANCHO_TEXTURA_MAPA,
                                 config.ALTO_TEXTURA_MAPA)
    dpg.set_value(TAGS_TEXTURA_MAPA[indice], pixeles.reshape(-1))

    dpg.draw_rectangle((area.x0, area.y0), (area.x1, area.y1),
                       color=config.COLOR_FONDO_GRAFICA,
                       fill=config.COLOR_FONDO_GRAFICA, parent=parent)
    dpg.draw_image(TAGS_TEXTURA_MAPA[indice], (area.x0, area.y0),
                   (area.x1, area.y1), uv_min=(0.0, 0.0), uv_max=(1.0, 1.0),
                   parent=parent)
    # El marco va por FUERA del área, como el de las vistas del panel de una
    # muestra (D62). Encima se comía la primera y la última fila: con 61 épocas
    # en poco más de cien píxeles, una fila mide píxel y medio, así que el
    # borde de un píxel tapaba la fila de la última época y el mapa parecía no
    # tenerla.
    seleccionada = indice == orq.motor.seleccionada
    dpg.draw_rectangle(
        (area.x0 - 1, area.y0 - 1), (area.x1 + 1, area.y1 + 1),
        color=(orq.motor.colores[indice] if seleccionada
               else config.COLOR_BORDE),
        thickness=(config.GROSOR_MARCO_SELECCIONADA if seleccionada
                   else config.GROSOR_MARCO_MAPA),
        parent=parent)

    # El eje de las épocas, a la izquierda: unas pocas marcas con su número, en
    # el centro de la franja de su fila. Una marca que caería pegada a la
    # anterior se salta: el mapa mide medio centenar de píxeles de alto con la
    # ventana en su tamaño mínimo, y las siete marcas de una corrida de sesenta
    # épocas, a catorce píxeles cada una, se leían como un borrón.
    anterior = None
    for epoca in visual.marcas_eje_x(orq.motor.epocas_max):
        y = visual.y_de_fila(area, epoca, alto_datos)
        if anterior is not None and y - anterior < config.ALTO_LINEA_ROTULO + 2:
            continue
        anterior = y
        texto = str(epoca)
        _texto(area.x0 - config.SEPARACION_ETIQUETA_EJE
               - len(texto) * config.ANCHO_CHAR_ROTULO,
               y - config.ALTO_LINEA_ROTULO / 2, texto,
               config.COLOR_ATENUADO, parent)

    if indice in orq.motor.divergencias:
        epoca, _ = orq.motor.divergencias[indice]
        y = visual.y_de_fila(area, epoca, alto_datos)
        for inicio, fin in visual.trocear_en_guiones(
                [(area.x0, y), (area.x1, y)], config.LARGO_GUION,
                config.HUECO_GUION):
            dpg.draw_line(inicio, fin, color=config.COLOR_DIVERGENTE,
                          thickness=2.0, parent=parent)


def _dibujar_mapas(areas, area_gt) -> None:
    """Los mapas de todas las redes y la gráfica de g_t de la época actual.

    El estado que se dibuja es el que diga el selector, y para la red que no
    tiene celda es siempre el oculto. Cambiar el selector no pide nada al hilo
    visual: los dos estados vienen en cada paquete, así que el mapa se redibuja
    con toda su historia en el otro estado."""
    dl = TAG_DIBUJO_MAPAS
    alto_linea = config.ALTO_LINEA_ROTULO
    pasos = orq.motor.perilla_cargada
    primera = areas[0]

    suyos, mezcla = _estados_de_las_redes()
    filas_por_red = [_filas_de(indice, suyos[indice])
                     for indice in range(len(areas))]

    # La banda de encima: qué se está mirando y qué significa el color. El
    # estado se nombra aquí solo si es el mismo en todas; si no, lo dice el
    # rótulo de cada mapa.
    # El estado que el título nombra es el que se DIBUJA y no el que el selector
    # pide: en un enjambre sin LSTM el selector se oculta pero conserva el valor
    # que traía del módulo Celda, así que con la celda elegida el título decía
    # "respecto a celda c" sobre cuatro mapas del estado oculto, que es lo único
    # que esas redes tienen. Cuando todas dibujan el mismo, `suyos` lo da ya
    # corregido por `_estado_de_la_red`; cuando no, el título no lo nombra.
    # En el texto el título dice además que la pérdida es la del último
    # carácter, porque la sonda no usa la de todos los pasos (spec §5.4).
    texto = orq.motor.problema == "texto"
    titulo = ((config.TITULO_MAPAS_MEZCLA_TEXTO if texto
               else config.TITULO_MAPAS_MEZCLA) if mezcla
              else (config.TITULO_MAPAS_TEXTO if texto
                    else config.TITULO_MAPAS).format(
                  estado=suyos[0]))
    _texto(primera.x0, primera.y0 - 2 * alto_linea - 2, titulo,
           config.COLOR_ATENUADO, dl)
    _leyenda_color(primera, dl)

    for indice, (area, filas) in enumerate(zip(areas, filas_por_red)):
        _dibujar_un_mapa(area, indice, filas, dl)
        etiqueta = _nombre_de_la_red(indice, mezcla)
        color = (config.COLOR_DIVERGENTE if indice in orq.motor.divergencias
                 else orq.motor.colores[indice])
        _texto(area.x0, area.y0 - alto_linea - 1, etiqueta, color, dl)

    # ── La gráfica de g_t de la época actual ─────────────────────────────────
    epoca, series, epocas = _sondas_de_la_epoca(filas_por_red)

    # Todos los pasos entran, también los que valen cero y los que caen por
    # debajo del piso del mapa, y el logaritmo va sin aplastar contra ningún
    # piso. Antes los ceros se descartaban y los pequeños se aplastaban, así que
    # la curva corría pegada al piso en lugar de salirse de él: con T=100 en la
    # época 21, la de la RNN simple del paso 1 al 42, que se lee como un valor
    # constante que nadie midió. Lo que se sale por abajo lo dicen las tiras de
    # debajo del área.
    # El paso t va al CENTRO de su columna y no a su borde derecho: la columna
    # del paso t del mapa va de (t-1)/T a t/T del ancho, así que su centro cae
    # en (t-0.5)/T, y es ahí donde tiene que caer el punto de la curva para que
    # la columna sea el mismo paso en los mapas y en la señal (spec §8.3). Con
    # T=200 la diferencia es de un píxel y medio y no se ve; con T=10 son
    # veintinueve píxeles en la ventana mínima, media columna, y el paso 1 de la
    # curva caía sobre la frontera entre las columnas 1 y 2 de los mapas.
    puntos = [[(t + 0.5, visual.a_escala_log_sin_piso(v))
               for t, v in enumerate(fila)] if fila else []
              for fila in series]
    # La curva discontinua de la época cero de la red seleccionada (D172), con
    # los mismos puntos que la de la época actual: centro de la columna y
    # logaritmo sin piso, así que el cero exacto y lo que baja del piso la
    # parten igual que a las otras.
    fila_cero = _fila_de_la_epoca_cero(filas_por_red, epoca)
    puntos_cero = ([(t + 0.5, visual.a_escala_log_sin_piso(v))
                    for t, v in enumerate(fila_cero)] if fila_cero else [])
    # El piso del eje es el del color del mapa (D43), así que la curva y el mapa
    # dicen lo mismo en la misma escala. El rango se calcula sobre lo que queda
    # dentro y no sobre todo: con los valores de fuera, el margen del techo
    # salía proporcional a un recorrido que no se dibuja y dejaba vacía la parte
    # de arriba de la gráfica.
    # La curva de la época cero entra en el rango como una curva más: si no,
    # su tramo de arriba —en la época cero la señal es la mayor cerca del final
    # de la secuencia— se saldría por el techo.
    visibles = [[(paso, valor) for paso, valor in serie
                 if valor >= config.PISO_MAPA_GRADIENTE]
                for serie in puntos + [puntos_cero]]
    suelo, techo = visual.rango_vertical(
        visibles, suelo_minimo=config.PISO_MAPA_GRADIENTE)
    _marco(area_gt, pasos, suelo, techo,
           visual.marcas_eje_y_log(suelo, techo, area_gt.y1 - area_gt.y0,
                                   alto_linea),
           visual.etiqueta_eje_y_log, dl, con_eje_x=False)
    for indice, p in enumerate(puntos):
        _curva(area_gt, p, pasos, suelo, techo, orq.motor.colores[indice], dl,
               grosor=_grosor_de(indice))
    # Después de las de la época actual, para que la curva gruesa de la
    # seleccionada no la tape donde las dos pasan juntas. Se recorta contra la
    # banda como las demás, así que donde g_t baja del piso se interrumpe en el
    # cruce y no corre por el piso: el hueco dice que ahí la señal queda fuera
    # de la escala visible, no que valga cero. Las tiras siguen siendo solo de
    # la época actual.
    if puntos_cero:
        _curva_punteada(area_gt, puntos_cero, pasos, suelo, techo,
                        orq.motor.colores[orq.motor.seleccionada], dl)
    _tiras_bajo_el_piso(area_gt, puntos, pasos, dl)
    _eje_de_los_pasos(area_gt, pasos, visual.alto_de_las_tiras(len(areas)), dl)

    # El factor por paso de cada red, un renglón por red encima de la gráfica.
    # Es la tasa de decaimiento de la especificación, dicha como factor y no
    # como pendiente: es por cuánto se multiplica la señal al retroceder un
    # paso, así que menor que uno quiere decir que se apaga. Los ceros exactos
    # quedan fuera del ajuste, así que el rótulo dice sobre qué pasos se ajustó
    # (D42, D44).
    #
    # Cada renglón empieza por el nombre de su red, y el nombre va en rojo si
    # divergió, como en todos los paneles; el trazo de muestra conserva el color
    # de la red para que la leyenda y la curva se reconozcan entre sí.
    entradas = []
    for indice, fila in enumerate(series):
        if not fila:
            continue
        ajuste = visual.factor_por_paso(fila)
        if ajuste is None:
            continue
        factor, inicio, fin = ajuste
        color = orq.motor.colores[indice]
        # La época solo la dice la red cuya época no es la actual, que es la
        # que divergió y se quedó en su última época válida (D78). En las demás
        # sería el mismo número repetido, y ya está en grande en el panel de
        # curvas.
        plantilla = (config.TEXTO_FACTOR_PASO_EPOCA if epocas[indice] != epoca
                     else config.TEXTO_FACTOR_PASO)
        entradas.append((plantilla.format(
            red=_nombre_de_la_red(indice, mezcla, breve=True),
            epoca=epocas[indice],
            factor=factor, inicio=inicio, fin=fin),
            config.COLOR_DIVERGENTE if indice in orq.motor.divergencias
            else color, False, color))
    # Una leyenda por renglón y no varias en el mismo: juntas se leían como una
    # sola cadena, "(t=1 a 100)×1.00", y el factor de cada red es lo que hay
    # que comparar entre ellas. Caben las cuatro filas que la geometría reserva,
    # que son las cuatro redes para las que el panel se diseña; con más, las que
    # no caben se quedan fuera antes que taparse unas a otras.
    #
    # El título va a la izquierda de la leyenda y en dos renglones, y la leyenda
    # empieza detrás de él. Antes gastaba una fila entera encima, y esa fila es
    # alto que con la ventana en su tamaño mínimo les hace falta a los mapas.
    filas_banda = visual.filas_de_texto_de_los_mapas(len(areas))
    y_banda = area_gt.y0 - filas_banda * alto_linea - 1
    ancho_titulo = (max(len(linea) for linea in config.TITULO_GRAFICA_GT)
                    * config.ANCHO_CHAR_ROTULO + 12)
    for numero, linea in enumerate(config.TITULO_GRAFICA_GT):
        _texto(area_gt.x0, y_banda + numero * alto_linea, linea,
               config.COLOR_ATENUADO, dl)
    visibles_leyenda = entradas[:config.FILAS_FACTOR_PANEL1]
    # El renglón de la curva de la época cero va detrás de los de la época
    # actual, con un trazo discontinuo como el de su curva, y con el factor por
    # paso ajustado sobre esa misma fila: el número que se compara con los de
    # encima es el de la red recién inicializada. Su renglón está reservado en
    # `visual.filas_de_texto_de_los_mapas`.
    ajuste_cero = visual.factor_por_paso(fila_cero) if fila_cero else None
    if ajuste_cero is not None:
        seleccionada = orq.motor.seleccionada
        factor, inicio, fin = ajuste_cero
        color = orq.motor.colores[seleccionada]
        visibles_leyenda.append((config.TEXTO_FACTOR_PASO_EPOCA.format(
            red=_nombre_de_la_red(seleccionada, mezcla, breve=True),
            epoca=0, factor=factor, inicio=inicio, fin=fin),
            config.COLOR_DIVERGENTE if seleccionada in orq.motor.divergencias
            else color, True, color))
    for numero, entrada in enumerate(visibles_leyenda):
        _banda_leyenda(area_gt.x0 + ancho_titulo,
                       y_banda + numero * alto_linea, [entrada], dl)

    if not any(series):
        texto = config.TEXTO_SIN_FILAS
        _texto((area_gt.x0 + area_gt.x1) / 2
               - len(texto) * config.ANCHO_CHAR_ROTULO / 2,
               (area_gt.y0 + area_gt.y1) / 2 - alto_linea / 2, texto,
               config.COLOR_ATENUADO, dl)


def _fila_de_la_epoca_cero(filas_por_red, epoca: int):
    """La fila de la época cero de la red seleccionada, la que dibuja la curva
    discontinua de la señal de error, o None si no toca dibujarla (D172).

    Es la fila guardada en el historial de la sonda y no una recalculada: lo que
    la curva enseña es cómo llegaba la señal con los pesos de antes de
    entrenar, y esos pesos ya no existen. Solo la de la seleccionada, porque
    con una curva más por red la gráfica tendría el doble de curvas en el mismo
    alto, que en la ventana mínima son veinte píxeles (D109).

    No hay curva antes de la época 1: en la época cero la fila de la época cero
    es la actual y la curva discontinua iría debajo de la continua."""
    seleccionada = orq.motor.seleccionada
    if epoca < 1 or seleccionada is None \
            or not 0 <= seleccionada < len(filas_por_red):
        return None
    filas = filas_por_red[seleccionada]
    return filas[0] if filas else None


def _sondas_de_la_epoca(filas_por_red):
    """La fila de la sonda que le toca a cada red, como `(época del enjambre,
    filas, época de cada fila)`.

    A cada red le toca la de la época más avanzada que tenga. Normalmente es la
    del enjambre; cuando una red divergió, de esa época no se guardó copia de
    los pesos (D12) y le toca la última que tenga, que es su último estado sano.
    Cuál es se devuelve, porque el rótulo de esa red tiene que decirlo: con una
    red divergida las épocas no son la misma para todas (D78).

    Lo usan la gráfica de la señal de error, que dibuja esas filas, y la tabla
    del panel 4, que escribe el factor por paso que sale de ellas. De ahí que
    esté aquí y no dentro de la primera: dos sitios que decidieran por su cuenta
    qué fila le toca a cada red se separarían en cuanto uno se tocara."""
    epoca = max(orq.motor.filas_sonda, default=0)
    series, epocas = [], []
    for filas in filas_por_red:
        fila = filas[epoca] if epoca < len(filas) else None
        suya = epoca
        if fila is None:
            for anterior in range(epoca, -1, -1):
                if filas[anterior] is not None:
                    fila, suya = filas[anterior], anterior
                    break
        series.append(fila)
        epocas.append(suya)
    return epoca, series, epocas


def _factores_por_paso():
    """El factor por paso de cada red y la época de la que sale, como una lista
    de `(factor, época)` con una entrada por red; `(None, época)` donde todavía
    no hay fila de la sonda o donde el ajuste no se puede hacer.

    Es por cuánto se multiplica la señal de error al retroceder un paso, 10
    elevado a menos la pendiente del ajuste de log10 g_t contra t, sin los ceros
    exactos (D42, D44). Lo escriben la leyenda de la gráfica de la señal de
    error, que además dice sobre qué pasos se ajustó, y la tabla del panel 4,
    que solo lo da como cifra.

    Vive aquí y no en el motor porque sale de las filas de la sonda tal como la
    interfaz las lee por estado —el oculto o la celda, según el selector—, y lo
    que el motor guarda es el paquete entero."""
    filas_por_red = [_filas_de(indice, _estado_de_la_red(indice))
                     for indice in range(len(orq.motor.etiquetas))]
    _, series, epocas = _sondas_de_la_epoca(filas_por_red)
    salida = []
    for fila, suya in zip(series, epocas):
        ajuste = visual.factor_por_paso(fila) if fila else None
        salida.append((ajuste[0] if ajuste else None, suya))
    return salida


def _eje_de_los_pasos(area, pasos: int, bajar: float, parent) -> None:
    """El eje de los pasos del panel 1, una sola vez y al pie de todo: debajo de
    la gráfica de la señal de error y de sus tiras.

    Una sola vez porque todo lo que hay encima comparte las columnas —los mapas,
    la señal de error y las vistas que tienen pasos—, así que un eje al pie los
    rotula todos (D39, spec §8.3). Estaba dibujado dos veces, debajo del último
    mapa y debajo de la gráfica, y las dos veces en sitios distintos de la
    columna: una en su centro y otra en su borde derecho.

    Las marcas van en el CENTRO de la columna de su paso, que es donde está el
    paso en un mapa de calor: la columna del paso t va de (t-1)/T a t/T del
    ancho. El paso cero no se rotula, porque no hay ninguna columna cero."""
    if pasos < 1:
        return
    ancho = area.x1 - area.x0
    y = area.y1 + bajar + config.SEPARACION_ETIQUETA_EJE
    for paso in visual.marcas_eje_x(pasos):
        if paso == 0:
            continue
        x = area.x0 + (paso - 0.5) / pasos * ancho
        texto = str(paso)
        _texto(x - len(texto) * config.ANCHO_CHAR_ROTULO / 2, y, texto,
               config.COLOR_ATENUADO, parent)


def _tiras_bajo_el_piso(area, puntos, pasos: int, parent) -> None:
    """Las tiras de lo que cada red deja por debajo del piso de la escala: una
    por red, debajo del área de la gráfica, del color de su red y en el rosa del
    cero exacto donde g_t vale cero (D41, D79).

    Sustituyen a los triángulos del borde inferior (D84), que decían lo mismo y
    no se leían: con T=200 en la época cero las tres redes caen bajo el piso en
    casi todos los pasos, y tres filas de triángulos de cinco píxeles, uno por
    paso, formaban una banda continua en la que no se distinguía ni qué red ni
    dónde. Una tira es una franja llena, y de un vistazo se ve qué tramo de la
    secuencia tiene cada red apagado.

    Una tira por red y en el orden de las redes, cada una en su propio renglón:
    varias redes se apagan en los mismos pasos muy a menudo, y en un solo
    renglón la que se dibujara después taparía entera a la anterior.

    Los tramos los calcula `visual.tiras_bajo_el_piso` sobre los mismos puntos
    que la curva dibuja, así que la tira y la curva no pueden discrepar sobre
    qué pasos quedan fuera."""
    if pasos < 1:
        return
    ancho = area.x1 - area.x0
    y = area.y1 + config.SEPARACION_ANTES_TIRAS
    for indice, serie in enumerate(puntos):
        valores = [valor for _, valor in serie]
        for inicio, fin, es_cero in visual.tiras_bajo_el_piso(
                valores, config.PISO_MAPA_GRADIENTE):
            x0 = area.x0 + inicio / pasos * ancho
            x1 = area.x0 + (fin + 1) / pasos * ancho
            color = (config.COLOR_CERO_EXACTO if es_cero
                     else orq.motor.colores[indice])
            dpg.draw_rectangle((x0, y), (x1, y + config.ALTO_TIRA),
                               color=color, fill=color, parent=parent)
        y += config.ALTO_TIRA + config.SEPARACION_TIRAS


def _grosor_de(indice: int) -> float:
    """El grosor con que se dibuja la curva de una red por su selección: la
    seleccionada va más gruesa que las demás (spec §8.4, §8.7)."""
    return (config.GROSOR_CURVA_SELECCIONADA
            if indice == orq.motor.seleccionada else config.GROSOR_CURVA)


def _grosor_con_cursor(indice: int) -> float:
    """El grosor en el panel de curvas, donde además de la selección cuenta el
    cursor: la red que está debajo es la más gruesa de las tres.

    El cursor gana a la selección cuando son la misma red: lo que el alumno
    quiere ver mientras mueve el ratón es cuál está señalando.

    Solo lo usa el panel de curvas, y es deliberado. El resalte podría
    verse también en la gráfica de la señal de error, que dibuja una curva por
    red, pero esa gráfica vive en el panel 1 con los mapas, y repintarla cada
    vez que el ratón pasa de una curva a otra obliga a rellenar las texturas de
    todos los mapas, que es lo caro del fotograma. La selección sí se resalta en
    los cuatro paneles, porque dura hasta el clic siguiente y se repinta una
    vez."""
    if indice == _red_hover:
        return config.GROSOR_CURVA_HOVER
    return _grosor_de(indice)


def _leyenda_color(area, parent) -> None:
    """La leyenda de la escala de color, a la derecha de la banda de títulos: una
    barra con la rampa, el valor de sus dos extremos y el cuadro del cero
    exacto.

    Dice los extremos en potencias de diez y no en logaritmos, porque lo que el
    color representa es g_t y no su logaritmo. El cero exacto va aparte, con su
    color propio, porque no es el extremo de la rampa sino otra cosa: el
    gradiente que llega a ese paso es cero en todas sus componentes (D41,
    D79)."""
    alto_barra = 10
    ancho_barra = 90
    # En la segunda fila de la banda y no en la del título: el título llega
    # casi hasta la mitad del panel —"gradiente de la pérdida respecto a estado
    # oculto h" mide 343 píxeles— y con la ventana en su tamaño mínimo la
    # leyenda se le metía debajo. En esta fila solo está el nombre de la red de
    # arriba, que es corto y va pegado a la izquierda.
    y = area.y0 - config.ALTO_LINEA_ROTULO - 1
    texto_cero = config.TEXTO_LEYENDA_CERO
    x = (area.x1 - ancho_barra - 120
         - len(texto_cero) * config.ANCHO_CHAR_ROTULO)

    # La rampa, en tramos de un píxel de ancho para que el degradado se vea sin
    # depender de cómo estire la imagen el dibujo.
    tabla = visual.tabla_color_gradiente(ancho_barra)
    for columna in range(ancho_barra):
        color = tuple(int(v * 255) for v in tabla[columna]) + (255,)
        dpg.draw_line((x + columna, y), (x + columna, y + alto_barra),
                      color=color, parent=parent)
    dpg.draw_rectangle((x, y), (x + ancho_barra, y + alto_barra),
                       color=config.COLOR_BORDE, parent=parent)
    piso = f"1e{int(config.PISO_MAPA_GRADIENTE)}"
    _texto(x - config.SEPARACION_ETIQUETA_EJE
           - len(piso) * config.ANCHO_CHAR_ROTULO,
           y - 2, piso, config.COLOR_ATENUADO, parent)
    _texto(x + ancho_barra + config.SEPARACION_ETIQUETA_EJE, y - 2, "1",
           config.COLOR_ATENUADO, parent)

    x_cero = x + ancho_barra + 30
    dpg.draw_rectangle((x_cero, y), (x_cero + alto_barra, y + alto_barra),
                       color=config.COLOR_CERO_EXACTO,
                       fill=config.COLOR_CERO_EXACTO, parent=parent)
    _texto(x_cero + alto_barra + 5, y - 2, texto_cero,
           config.COLOR_ATENUADO, parent)


# ── El panel 1, abajo: las vistas de la red seleccionada ─────────────────────
# Cuatro vistas de la RED SELECCIONADA que un selector elige y que usan la
# mitad de abajo del panel 1: la matriz de memoria, el estado por unidad, las
# compuertas de su celda y el espectro de su matriz recurrente (spec §7, D94).
# Las tres primeras tienen el paso en horizontal y lo llevan alineado con los
# mapas de arriba —la matriz, por su eje de la entrada (s)— y señalan las marcas
# de la muestra debajo, así que una columna es el mismo paso en todo el panel
# (D57, spec §8.3). El espectro es el único que no tiene pasos: sus dos ejes son
# las dos partes de un número complejo.
#
# El selector lleva siempre las cuatro, también las que la red seleccionada no
# tiene, y entonces la vista dice por qué está vacía: la RNN simple no tiene
# compuertas, y la GRU y la LSTM no tienen una sola matriz recurrente. Así el
# selector no cambia de opciones al cambiar de red, que es lo que hacía perder
# de vista lo que se estaba mirando.
#
# De una red y no de todas, y ése es el reparto de la pantalla: lo que es curva
# o número se dibuja para todas las redes, y lo que es mapa, solo para la
# seleccionada (spec §7). Para comparar dos redes se cambia la seleccionada —con
# un clic en su mapa— y lo que se mira cambia entero, con las escalas fijas
# durante la corrida para que el mismo color siga significando lo mismo.
#
# Qué separa cada una. La matriz de memoria dice cuánta información de cada
# entrada sigue presente en cada estado, y es la que distingue olvidar por
# distancia de no saber qué guardar (D25). El estado dice qué tiene la red en la
# cabeza en cada paso. Las compuertas dicen cómo lo consigue: en la LSTM, la de
# entrada y la de olvido; en la GRU, la de reinicio y la de actualización. El
# espectro dice qué puede hacer su matriz recurrente con la señal en un paso y a
# la larga, y lo que dice cada marca está en la cabecera de `espectro.py`.
#
# El estado y las compuertas se calculan en cada época, en el mismo paquete que
# la sonda, y se ven en vivo mientras el enjambre entrena; solo la matriz de
# memoria es a petición y en reposo, porque cuesta de uno a diez segundos (D58).
# Las dos primeras van por unidad y nunca promediadas: en el arnés de la matriz
# la media de la compuerta de olvido fue 0.59 mientras la matriz mostraba que
# casi no olvida, porque la media mezcla las unidades que guardan con las que no
# (D59).

TAG_DIBUJO_VISTAS = "dibujo_vistas"
TAG_BOTON_MATRIZ = "btn_matriz"
TAG_SELECTOR_MUESTRA = "selector_muestra"
TAG_GRUPO_CADENA = "grupo_cadena"
TAG_TEXTO_CADENA = "txt_cadena"
TAG_SELECTOR_VISTA = "selector_vista"
TAG_TEXTO_MUESTRA = "txt_muestra"
# Dos texturas bastan: la matriz y el estado dibujan una sola cosa, las
# compuertas dos, y el espectro no dibuja ninguna —sus puntos y sus círculos son
# primitivas—. Se crean una vez y nunca se recrean (I26).
TAGS_TEXTURA_VISTA = ("textura_vista_0", "textura_vista_1")

_clave_vistas = None
_medida_vistas = None
_vista = config.VISTA_MATRIZ
# Cuántos píxeles de ancho tiene la línea de la muestra para repartirse en
# renglones. Lo fija `al_redimensionar`, que es quien conoce el tamaño de la
# ventana, y nace en cero porque esa función corre al construirla.
_ancho_texto_muestra = 0
# La cadena de paréntesis que se dibuja en la fila de debajo de las vistas con
# eje de pasos, o None cuando no se dibuja: fuera de los paréntesis, o con
# columnas más estrechas que un carácter (D173). La fija `sincronizar_vistas`
# antes de repartir las áreas, porque de ella depende el alto que la vista
# cede, y la leen las funciones que dibujan debajo del área.
_simbolos = None


def _bajada_de_simbolos() -> int:
    """Lo que baja todo lo que va debajo del área de una vista con eje de pasos
    cuando se dibuja la fila de los paréntesis."""
    return config.ALTO_FILA_SIMBOLOS if _simbolos else 0


def _cb_boton_matriz(sender, app_data) -> None:
    """El botón que pide la matriz. La barrera de estado está en `app`, no en
    que el botón esté apagado: un control apagado sigue recibiendo el clic
    (I27)."""
    orq.pedir_matriz()


def _cb_selector_muestra(sender, app_data) -> None:
    """El selector de la muestra, entre las del lote de la sonda. Confirma al
    soltar y no durante el arrastre: cada confirmación pide un cálculo, y
    arrastrando se pedirían decenas de los que solo el primero se atendería,
    con lo que el control acababa diciendo una muestra y el dibujo otra."""
    orq.fijar_muestra(dpg.get_value(TAG_SELECTOR_MUESTRA))


def _cb_selector_vista(sender, app_data) -> None:
    """El selector de la vista. No pide nada: las cuatro se dibujan con lo que
    ya hay en el motor, y lo que una red no tiene lo dice su vista."""
    global _vista
    for clave, etiqueta in config.ETIQUETAS_VISTA.items():
        if etiqueta == app_data:
            _vista = clave
            return


def construir_vistas() -> None:
    """Monta los controles de la vista y la lista de dibujo de las vistas, las
    dos dentro del panel 1 y debajo de la lista de los mapas, y crea las dos
    texturas.

    El orden en que se crean es el orden en que se colocan, así que esto va
    detrás de `construir_mapas`: la fila de controles queda entre las dos listas
    de dibujo y la línea de la muestra debajo de ella.

    Las texturas se crean una sola vez con el mayor tamaño que cualquier vista
    puede necesitar y de cada una se dibuja lo que toca: recrear una textura con
    el mismo nombre es lo que en TalleCNN lanzaba "Alias already exists". El
    mayor es el de la matriz, T por T; el estado y las compuertas son T por
    unidades, y las unidades nunca pasan de los pasos máximos."""
    lado = config.LADO_TEXTURA_MATRIZ
    with dpg.texture_registry():
        vacia = [0.0] * (lado * lado * 4)
        for tag in TAGS_TEXTURA_VISTA:
            dpg.add_dynamic_texture(lado, lado, vacia, tag=tag)
    with dpg.group(parent=config.TAG_PANEL1, horizontal=True):
        dpg.add_spacer(width=8)
        # Las del problema con que arranca; el sincronizador las cambia si el
        # alumno cambia de problema.
        dpg.add_combo([config.ETIQUETAS_VISTA[v] for v in
                       config.VISTAS_DEL_PROBLEMA[config.PROBLEMA_DEFECTO]],
                      tag=TAG_SELECTOR_VISTA,
                      width=config.ANCHO_SELECTOR_VISTA,
                      default_value=config.ETIQUETAS_VISTA[_vista],
                      callback=_cb_selector_vista)
        dpg.add_spacer(width=10)
        dpg.add_text("muestra:", color=config.COLOR_ATENUADO)
        # Confirma al soltar, no durante el arrastre: ver su callback.
        dpg.add_slider_int(tag=TAG_SELECTOR_MUESTRA, width=120, min_value=0,
                           max_value=config.N_LOTE_SONDA - 1, default_value=0,
                           callback=None)
        with dpg.item_handler_registry(tag="handlers_muestra"):
            dpg.add_item_deactivated_after_edit_handler(
                callback=_cb_selector_muestra)
        dpg.bind_item_handler_registry(TAG_SELECTOR_MUESTRA,
                                       "handlers_muestra")
        dpg.add_spacer(width=10)
        dpg.add_button(tag=TAG_BOTON_MATRIZ,
                       label=config.TEXTO_BOTON_MATRIZ, width=150, height=22,
                       callback=_cb_boton_matriz)
    with dpg.group(parent=config.TAG_PANEL1):
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=8)
            # Sin `wrap`: la línea llega ya repartida en renglones por
            # `visual.partir_en_renglones`, que solo corta entre dos partes.
            # El ajuste de Dear PyGui cortaba por donde le tocaba el píxel y
            # partía el número de la predicción en dos.
            dpg.add_text("", tag=TAG_TEXTO_MUESTRA, color=config.COLOR_TEXTO)
        # La cadena de los paréntesis, en un renglón propio (D173). El grupo
        # entero se oculta en los demás problemas: oculto no ocupa sitio, y el
        # espaciador solo, visible, ocuparía un renglón vacío.
        with dpg.group(horizontal=True, tag=TAG_GRUPO_CADENA, show=False):
            dpg.add_spacer(width=8)
            dpg.add_text("", tag=TAG_TEXTO_CADENA, color=config.COLOR_TEXTO)
    dpg.add_drawlist(width=1, height=1, tag=TAG_DIBUJO_VISTAS,
                     parent=config.TAG_PANEL1)


def _areas_de_la_vista(ancho: int, alto: int, bajada: int) -> tuple:
    """Las áreas de la vista que se mira con `bajada` píxeles reservados debajo
    para la fila de los paréntesis: dos apiladas en la de compuertas y una en
    las demás. Lanza RuntimeError si no caben.

    La de compuertas de una red sin compuertas solo escribe que no las tiene, y
    si las dos áreas no caben le basta una, con None en el lugar de la segunda:
    en la ventana mínima, con las cuatro RNN simples de Unidades, las dos
    quedaban en alto negativo y la vista se quedaba vacía con un aviso en la
    consola (D108)."""
    if _vista == config.VISTA_COMPUERTAS:
        try:
            return visual.dos_areas_apiladas(ancho, alto, bajada)
        except RuntimeError:
            detalle = orq.detalle_vigente()
            if detalle is not None and detalle.compuertas:
                raise
            return (visual.area_de_vista(ancho, alto, bajada), None)
    return (visual.area_de_vista(ancho, alto, bajada),)


def _clave_de_las_vistas():
    """Lo que obliga a repintar las vistas: la vigencia del enjambre, qué vista
    se mira, qué red está seleccionada, de qué época y qué muestra es lo que
    hay, si hay un cálculo de matriz en marcha, y qué estado se mira en la
    LSTM.

    De qué época son los pesos del espectro no hace falta mirarlo aparte: viene
    en el mismo paquete que el estado y las compuertas, así que la época del
    paquete ya lo dice (D98)."""
    paquete = orq.motor.paquete
    matriz = orq.motor.matriz
    return (estados.app.token_visual, _vista, orq.motor.seleccionada,
            orq.motor.muestra,
            paquete.epoca if paquete else None,
            paquete.muestra if paquete else None,
            paquete.seleccionada if paquete else None,
            matriz.epoca if matriz else None,
            matriz.muestra if matriz else None,
            matriz.seleccionada if matriz else None,
            orq.motor.matriz_pedida,
            _estado_mirado)


def sincronizar_vistas() -> None:
    """Redimensiona y repinta la vista que se está mirando, y pone sus controles
    en su sitio.

    El selector lleva siempre las cuatro vistas y no se le quitan las que la red
    seleccionada no tiene: lo que no tiene lo dice la vista, como el espectro ya
    hacía con la GRU y la LSTM. Antes, al pasar de una red con compuertas a una
    sin ellas, la de compuertas desaparecía de la lista y el selector saltaba
    solo a la matriz de memoria: el alumno cambiaba de red para comparar lo
    mismo y se encontraba mirando otra cosa."""
    global _clave_vistas, _medida_vistas, _vista, _simbolos

    if not dpg.does_item_exist(TAG_DIBUJO_VISTAS):
        return

    # El selector ofrece las vistas del problema que corre: la de la
    # profundidad solo existe en los paréntesis, porque en los demás la cantidad
    # que lee no existe. Si la vista que se estaba mirando no está en el
    # problema nuevo, se cae a la primera de las que sí están.
    vistas = config.VISTAS_DEL_PROBLEMA[orq.motor.problema]
    if _vista not in vistas:
        _vista = vistas[0]
    etiquetas = [config.ETIQUETAS_VISTA[v] for v in vistas]
    _escribir("items/selector_vista", tuple(etiquetas),
              lambda v: dpg.configure_item(TAG_SELECTOR_VISTA, items=list(v)))
    if dpg.get_value(TAG_SELECTOR_VISTA) != config.ETIQUETAS_VISTA[_vista]:
        dpg.set_value(TAG_SELECTOR_VISTA, config.ETIQUETAS_VISTA[_vista])

    # El botón de la matriz solo sirve en su vista y con el enjambre detenido.
    # Apagarlo no es la barrera —un control apagado sigue recibiendo el clic
    # (I27)—, es la señal.
    _escribir("show/btn_matriz", _vista == config.VISTA_MATRIZ,
              lambda v: dpg.configure_item(TAG_BOTON_MATRIZ, show=v))
    _escribir("enabled/btn_matriz",
              orq.motor.enjambre is not None
              and not estados.en_estado(estados.ENTRENANDO),
              lambda v: dpg.configure_item(TAG_BOTON_MATRIZ, enabled=v))
    if dpg.get_value(TAG_SELECTOR_MUESTRA) != orq.motor.muestra:
        dpg.set_value(TAG_SELECTOR_MUESTRA, orq.motor.muestra)
    # La línea se reparte en renglones aquí y no con el ajuste de Dear PyGui,
    # que partía el número de la predicción por dentro. El ancho lo deja
    # `al_redimensionar`, que es quien sabe cuánto mide el panel.
    _escribir("txt_muestra",
              "\n".join(visual.partir_en_renglones(
                  orq.partes_de_la_muestra(), config.SEPARADOR_PARTES,
                  _ancho_texto_muestra, config.ANCHO_CHAR_ROTULO)),
              lambda v: dpg.set_value(TAG_TEXTO_MUESTRA, v))
    # La cadena entera en su renglón, siempre en los paréntesis. Si no cabe en
    # el ancho se parte aquí y no con el ajuste de Dear PyGui, que cortaría por
    # el píxel: el rótulo en un renglón y la cadena entera en el siguiente, así
    # que nunca se corta dentro de la cadena.
    cadena = orq.cadena_de_la_muestra()
    _escribir("show/cadena", cadena is not None,
              lambda v: dpg.configure_item(TAG_GRUPO_CADENA, show=v))
    _escribir("txt_cadena",
              "\n".join(visual.partir_en_renglones(
                  [config.TEXTO_CADENA, cadena], " ", _ancho_texto_muestra,
                  config.ANCHO_CHAR_ROTULO)) if cadena else "",
              lambda v: dpg.set_value(TAG_TEXTO_CADENA, v))

    medida = _medir_panel1(len(orq.motor.etiquetas))
    clave = _clave_de_las_vistas()
    if medida is None:
        return
    ancho, _, alto = medida
    if (ancho, alto) == _medida_vistas and clave == _clave_vistas:
        return

    # La fila de los paréntesis debajo de las vistas con eje de pasos, si cada
    # columna mide al menos un carácter (D173). Se decide antes de repartir las
    # áreas, porque su alto lo cede la vista.
    pasos = orq.motor.perilla_cargada
    _simbolos = (cadena if cadena and len(cadena) == pasos
                 and visual.cabe_fila_de_simbolos(
                     ancho - config.MARGEN_IZQ_PANEL1
                     - config.MARGEN_DER_PANEL1, pasos,
                     config.ANCHO_CHAR_ROTULO) else None)

    _medida_vistas = (ancho, alto)
    _clave_vistas = clave
    dpg.configure_item(TAG_DIBUJO_VISTAS, width=ancho, height=alto)
    dpg.delete_item(TAG_DIBUJO_VISTAS, children_only=True)

    # El espectro no reparte áreas aquí: las suyas son dos planos cuadrados con
    # su columna de cifras al lado, y decide por su cuenta qué dibuja cuando no
    # caben.
    if _vista == config.VISTA_ESPECTRO:
        _dibujar_vista_espectro(ancho, alto)
        return

    # Si con la fila la vista no cabe, la fila cede y la vista se dibuja con el
    # alto que queda: una vista corta que se dibuja es mejor que una vacía con
    # un aviso en la consola (D108), y la cadena sigue escrita entera en su
    # renglón. Pasa en la ventana mínima, donde los mapas ya están en su mínimo
    # y lo que falta lo pierden las vistas (D173).
    try:
        areas = _areas_de_la_vista(ancho, alto, _bajada_de_simbolos())
    except RuntimeError as e:
        if not _simbolos:
            print(f"[vistas] no se puede dibujar: {e}")
            _aviso_de_vista_sin_sitio(ancho, alto)
            return
        _simbolos = None
        try:
            areas = _areas_de_la_vista(ancho, alto, 0)
        except RuntimeError as e:
            print(f"[vistas] no se puede dibujar: {e}")
            _aviso_de_vista_sin_sitio(ancho, alto)
            return
    if _vista == config.VISTA_MATRIZ:
        _dibujar_vista_matriz(areas[0], ancho)
    elif _vista == config.VISTA_ESTADO:
        _dibujar_vista_estado(areas[0], ancho)
    elif _vista == config.VISTA_PROFUNDIDAD:
        _dibujar_vista_profundidad(areas[0], ancho)
    elif _vista == config.VISTA_PREDICCION:
        _dibujar_vista_prediccion(areas[0])
    elif _vista == config.VISTA_GENERADO:
        _dibujar_vista_generado(areas[0])
    else:
        _dibujar_vista_compuertas(areas[0], areas[1], ancho)


def _aviso_de_vista_sin_sitio(ancho: int, alto: int) -> None:
    """Escribe dentro de la lista de las vistas que hay que agrandar la ventana,
    donde iría el título de la vista, cuando la vista no cabe (D177). Pasa en la
    ventana mínima, por ejemplo con las dos compuertas de la LSTM en los
    paréntesis con L=80. Si ni ese renglón cabe, la lista se queda como estaba,
    en blanco: un aviso cortado por el borde se leería peor que nada."""
    x = config.MARGEN_IZQ_PANEL1
    y = config.MARGEN_SUP_VISTAS - 2 * config.ALTO_LINEA_ROTULO - 2
    texto = config.TEXTO_VISTA_NO_CABE
    if (x + len(texto) * config.ANCHO_CHAR_ROTULO > ancho
            or y + config.ALTO_LINEA_ROTULO > alto):
        return
    _texto(x, y, texto, config.COLOR_ATENUADO, TAG_DIBUJO_VISTAS)


def _eje_de_pasos(area, pasos: int, marcas, parent) -> None:
    """El eje de los pasos de una vista: unas pocas marcas numeradas debajo y un
    triángulo bajo cada posición marcada de la muestra.

    Las marcas numeradas son las que caben rotuladas en el ancho del área, no
    una cada tantos pasos: con T=100 en un área estrecha, una cada diez salían
    pegadas y se leían como un solo número.

    El triángulo de una marca en el primer paso o en el último se sale un poco
    del área, y se deja: ahí hay margen y no hay nada que tapar, mientras
    moverlo hacia dentro lo pondría bajo una columna que no es la suya.

    En los paréntesis, cuando la columna mide al menos un carácter, entre el
    área y el triángulo va la fila con la cadena de la muestra, un símbolo
    centrado en la columna de su paso (D173). El de la primera violación va en
    el color de su triángulo y sale de las mismas marcas, así que el símbolo de
    color y el triángulo no pueden caer en pasos distintos; una cadena
    balanceada no trae marcas y no lleva ninguno de color. Liga la curva de la
    profundidad leída con los símbolos que la producen."""
    if pasos < 1:
        return
    lado = (area.x1 - area.x0) / pasos
    bajada = 0
    if _simbolos and len(_simbolos) == pasos:
        bajada = _bajada_de_simbolos()
        for paso, simbolo in enumerate(_simbolos):
            _texto(area.x0 + (paso + 0.5) * lado
                   - config.ANCHO_CHAR_ROTULO / 2, area.y1 + 2, simbolo,
                   config.COLOR_DIVERGENTE if paso in marcas
                   else config.COLOR_TEXTO, parent)
    y1 = area.y1 + bajada
    for marca in marcas:
        x = area.x0 + (marca + 0.5) * lado
        alto = config.LADO_MARCA_FUERA
        dpg.draw_triangle((x, y1 + 1), (x - alto, y1 + 1 + alto),
                          (x + alto, y1 + 1 + alto),
                          color=config.COLOR_DIVERGENTE,
                          fill=config.COLOR_DIVERGENTE, parent=parent)
    for paso in visual.marcas_que_caben(pasos, area.x1 - area.x0,
                                        config.ANCHO_CHAR_ROTULO):
        texto = str(paso)
        x = area.x0 + (paso - 0.5) * lado
        _texto(x - len(texto) * config.ANCHO_CHAR_ROTULO / 2,
               y1 + config.SEPARACION_ETIQUETA_EJE + 6, texto,
               config.COLOR_ATENUADO, parent)


def _nombres_de_los_ejes(area, texto: str, parent) -> None:
    """La línea que dice qué es cada eje de una vista, debajo de las marcas
    numeradas del eje de los pasos.

    La llevan las tres vistas que tienen pasos, y ninguna la tenía: en la matriz
    no había forma de saber que las filas son el paso del estado y las columnas
    el de la entrada. El espectro no la lleva, porque sus ejes están dichos por
    el plano mismo.

    Los dos ejes van en la misma línea porque el nombre del vertical, escrito en
    vertical, pediría una letra por renglón —Dear PyGui no rota el texto— y de
    lado no cabe en el margen izquierdo, que mide lo que miden tres dígitos.

    El alto que esta línea necesita lo reserva `MARGEN_INF_VISTAS`. Antes el
    margen era de veinte píxeles y no daba ni para las marcas del eje: esta
    línea se dibujaba por debajo del borde de la lista y, como el panel no tiene
    barra de desplazamiento, se recortaba sin aviso."""
    _texto(area.x0, area.y1 + _bajada_de_simbolos()
           + config.SEPARACION_ETIQUETA_EJE + 6
           + config.ALTO_LINEA_ROTULO, texto, config.COLOR_ATENUADO, parent)


def _marco_vista(area, parent) -> None:
    """El marco de una vista, por FUERA del área y no encima.

    Un píxel por fuera, porque encima tapaba la primera y la última columna: con
    T=100 en un área estrecha cada columna mide dos píxeles, y el marco se
    comía la mitad de las dos de los extremos. Una marca en el primer paso o en
    el último se quedaba sin verse."""
    dpg.draw_rectangle((area.x0 - 1, area.y0 - 1), (area.x1 + 1, area.y1 + 1),
                       color=config.COLOR_BORDE, parent=parent)


def _nombre_en_matriz(area, pasos: int, etiqueta: str, color, parent) -> None:
    """El nombre de la red dentro de su propia matriz, en el triángulo vacío de
    arriba a la derecha.

    Ahí no hay nada que tapar —ese triángulo es el de s > t, donde la entrada
    todavía no había ocurrido— y así el nombre va pegado a lo que nombra, en
    lugar de en una banda de la que hay que acordarse (D61)."""
    ancho = len(etiqueta) * config.ANCHO_CHAR_ROTULO
    x = area.x1 - ancho - 8
    y = area.y0 + 6
    # Con pocos pasos el triángulo vacío es pequeño y el nombre no cabe dentro;
    # entonces va encima del área, que es donde cabe.
    if ancho > (area.x1 - area.x0) * 0.45 or pasos < 6:
        _texto(area.x0, area.y0 - config.ALTO_LINEA_ROTULO - 1, etiqueta,
               color, parent)
        return
    _texto(x, y, etiqueta, color, parent)


def _dibujar_vista_matriz(area, ancho: int) -> None:
    """La matriz de memoria de la red seleccionada, o el aviso de que todavía no
    hay ninguna."""
    dl = TAG_DIBUJO_VISTAS
    alto_linea = config.ALTO_LINEA_ROTULO
    paquete = orq.motor.matriz
    resultado = paquete.resultado if paquete else None

    if resultado is None or paquete.seleccionada != orq.motor.seleccionada:
        texto = (config.TEXTO_VISTA_CALCULANDO if orq.motor.matriz_pedida
                 else config.TEXTO_VISTA_SIN_MATRIZ)
        _texto(area.x0, area.y0 - alto_linea - 1, texto,
               config.COLOR_ATENUADO, dl)
        _marco_vista(area, dl)
        return

    # Si la red no tiene el estado que el selector pide —la celda solo existe en
    # la LSTM— se dibuja el oculto, que es lo único que tiene, y el título lo
    # dice.
    suyo = _estado_de_la_red(resultado.indice)
    filas = None
    if resultado.matrices is not None:
        filas = (resultado.matrices.get(suyo)
                 or resultado.matrices.get("h"))

    _texto(area.x0, area.y0 - 2 * alto_linea - 2,
           config.TITULO_VISTA_MATRIZ.format(
               estado=suyo),
           config.COLOR_ATENUADO, dl)
    _leyenda_barra(ancho - config.MARGEN_DER_PANEL1, area.y0,
                   config.PISO_MATRIZ_MEMORIA, config.TECHO_MATRIZ_MEMORIA,
                   False, dl, potencias=True)

    dpg.draw_rectangle((area.x0, area.y0), (area.x1, area.y1),
                       color=config.COLOR_FONDO_GRAFICA,
                       fill=config.COLOR_FONDO_GRAFICA, parent=dl)
    if filas:
        pixeles = visual.matriz_a_rgba(filas, config.PISO_MATRIZ_MEMORIA,
                                       config.TECHO_MATRIZ_MEMORIA,
                                       config.LADO_TEXTURA_MATRIZ)
        dpg.set_value(TAGS_TEXTURA_VISTA[0], pixeles.reshape(-1))
        dpg.draw_image(TAGS_TEXTURA_VISTA[0], (area.x0, area.y0),
                       (area.x1, area.y1), uv_min=(0.0, 0.0),
                       uv_max=(1.0, 1.0), parent=dl)
    _marco_vista(area, dl)
    # El nombre de la red lleva de qué época son sus pesos: la matriz se calcula
    # con su última copia, y la de una red que divergió es de una época anterior
    # (D12, D78).
    etiqueta = config.TEXTO_RED_Y_EPOCA.format(etiqueta=resultado.etiqueta,
                                               epoca=resultado.epoca)
    color = orq.motor.colores[resultado.indice]
    if resultado.error:
        etiqueta = f"{etiqueta}: sin matriz, ver consola"
        color = config.COLOR_DIVERGENTE
    if filas:
        _nombre_en_matriz(area, len(filas), etiqueta, color, dl)
        _eje_de_pasos(area, len(filas), paquete.marcas, dl)
        _eje_de_estados(area, len(filas), dl)
    else:
        _texto(area.x0, area.y0 - alto_linea - 1, etiqueta, color, dl)
    _nombres_de_los_ejes(area, config.TEXTO_EJES_MATRIZ, dl)


def _eje_de_estados(area, pasos: int, parent) -> None:
    """El eje vertical de la matriz, que es el paso del estado. Lleva las mismas
    marcas que el horizontal, las que caben en el alto."""
    lado = (area.y1 - area.y0) / pasos
    for paso in visual.marcas_que_caben(pasos, area.y1 - area.y0,
                                        config.ALTO_LINEA_ROTULO):
        texto = str(paso)
        y = area.y0 + (paso - 0.5) * lado
        _texto(area.x0 - config.SEPARACION_ETIQUETA_EJE
               - len(texto) * config.ANCHO_CHAR_ROTULO,
               y - config.ALTO_LINEA_ROTULO / 2, texto,
               config.COLOR_ATENUADO, parent)


def _dibujar_mapa_unidades(area, indice_textura: int, filas, minimo: float,
                           maximo: float, divergente: bool, marcas,
                           parent, con_eje: bool = True) -> None:
    """Un mapa de unidad contra paso: el estado o una compuerta. La unidad va en
    vertical y el paso en horizontal, igual que en la matriz de memoria y que en
    los mapas de gradiente, así que una columna es el mismo paso en todo el
    panel.

    `con_eje` dice si lleva debajo las marcas numeradas de los pasos y los
    triángulos de la muestra. La compuerta de arriba de la vista de compuertas
    no las lleva: en el hueco que la separa de la de abajo solo cabe el nombre
    de ésta, y el eje de los pasos va una sola vez bajo la de abajo, como bajo
    el último mapa de gradiente."""
    dpg.draw_rectangle((area.x0, area.y0), (area.x1, area.y1),
                       color=config.COLOR_FONDO_GRAFICA,
                       fill=config.COLOR_FONDO_GRAFICA, parent=parent)
    if filas:
        pixeles = visual.mapa_valores_a_rgba(
            filas, minimo, maximo, config.LADO_TEXTURA_MATRIZ,
            config.LADO_TEXTURA_MATRIZ, divergente)
        dpg.set_value(TAGS_TEXTURA_VISTA[indice_textura],
                      pixeles.reshape(-1))
        dpg.draw_image(TAGS_TEXTURA_VISTA[indice_textura],
                       (area.x0, area.y0), (area.x1, area.y1),
                       uv_min=(0.0, 0.0), uv_max=(1.0, 1.0), parent=parent)
    _marco_vista(area, parent)
    if filas:
        if con_eje:
            _eje_de_pasos(area, len(filas), marcas, parent)
        # El eje de las unidades: solo los extremos, porque son muchas y su
        # número no dice nada por sí mismo.
        unidades = len(filas[0])
        _texto(area.x0 - config.SEPARACION_ETIQUETA_EJE
               - config.ANCHO_CHAR_ROTULO, area.y0 - 2, "1",
               config.COLOR_ATENUADO, parent)
        texto = str(unidades)
        _texto(area.x0 - config.SEPARACION_ETIQUETA_EJE
               - len(texto) * config.ANCHO_CHAR_ROTULO,
               area.y1 - config.ALTO_LINEA_ROTULO, texto,
               config.COLOR_ATENUADO, parent)


def _dibujar_vista_estado(area, ancho: int) -> None:
    """El estado de la red seleccionada por unidad y por paso, en vivo.

    En la LSTM se dibuja el estado que diga el selector de encima de los mapas,
    el oculto o la celda; la RNN simple y la GRU solo tienen el oculto. El rango
    es simétrico alrededor del cero, porque la paleta pone el blanco ahí."""
    dl = TAG_DIBUJO_VISTAS
    alto_linea = config.ALTO_LINEA_ROTULO
    paquete = orq.motor.paquete
    detalle = orq.detalle_vigente()
    if detalle is None or detalle.estado is None:
        _texto(area.x0, area.y0 - alto_linea - 1,
               config.TEXTO_VISTA_SIN_EPOCA, config.COLOR_ATENUADO, dl)
        _marco_vista(area, dl)
        return

    # El estado que se dibuja es el de esta red y no el que el selector pide:
    # con el selector en la celda y una red que no la tiene, lo que hay es el
    # oculto, y entonces el título y la escala tienen que ser los del oculto. Con
    # la escala del selector, el oculto de una RNN simple se dibujaba contra el
    # tope de la celda, casi siete veces mayor, y salía todo blanco.
    suyo = _estado_de_la_red(detalle.indice)
    filas = detalle.estado.get(suyo) or detalle.estado.get("h")
    # El rango es común a todas las redes, para que un color signifique lo mismo
    # en todas; simétrico, porque el blanco de la paleta está en el cero; y fijo
    # durante la corrida, para que lo sea también entre dos épocas. El tope de
    # cada estado y lo que satura con él están en `config` (D70).
    tope = config.TOPE_ESTADO[suyo]
    minimo, maximo = -tope, tope

    _texto(area.x0, area.y0 - 2 * alto_linea - 2,
           config.TITULO_VISTA_ESTADO.format(
               estado=suyo),
           config.COLOR_ATENUADO, dl)
    _leyenda_barra(ancho - config.MARGEN_DER_PANEL1, area.y0,
                   minimo, maximo, True, dl)
    _dibujar_mapa_unidades(area, 0, filas, minimo, maximo, True,
                           paquete.marcas, dl)
    _texto(area.x0, area.y0 - alto_linea - 1,
           config.TEXTO_RED_Y_EPOCA.format(etiqueta=detalle.etiqueta,
                                           epoca=detalle.epoca),
           orq.motor.colores[detalle.indice], dl)
    _nombres_de_los_ejes(area, config.TEXTO_EJES_UNIDADES, dl)


def _dibujar_vista_compuertas(area_a, area_b, ancho: int) -> None:
    """Las dos compuertas de la red seleccionada, por unidad y por paso, una
    encima de la otra: en la LSTM la de entrada y la de olvido, en la GRU la de
    reinicio y la de actualización.

    Apiladas y no lado a lado, para que las dos lleven el eje de los pasos
    alineado con los mapas de arriba; el porqué está en
    `visual.dos_areas_apiladas`. El nombre de cada una va encima de su mapa, y
    el eje de los pasos una sola vez, bajo la de abajo.

    Las cuatro van de cero a uno, que es el recorrido de una sigmoide, así que
    el rango es fijo y no sigue a los datos: una compuerta cerrada se ve igual
    de oscura en todas las épocas y en todas las corridas. Lo que hay que buscar
    es si alguna unidad abre la de entrada en las marcas y si alguna conserva el
    estado en toda la secuencia —la de olvido cerca de uno en la LSTM, la de
    actualización cerca de uno en la GRU, que es la que conserva en la
    parametrización de PyTorch.

    Si la red seleccionada no tiene compuertas, la vista lo dice y no se queda
    en blanco: el selector lleva las cuatro vistas para todas las redes, así que
    el alumno puede llegar aquí con la RNN simple seleccionada."""
    dl = TAG_DIBUJO_VISTAS
    alto_linea = config.ALTO_LINEA_ROTULO
    paquete = orq.motor.paquete
    detalle = orq.detalle_vigente()
    compuertas = detalle.compuertas if detalle is not None else None
    if not compuertas:
        texto = (config.TEXTO_VISTA_SIN_COMPUERTAS.format(
            etiqueta=orq.etiqueta_seleccionada())
            if detalle is not None else config.TEXTO_VISTA_SIN_EPOCA)
        _texto(area_a.x0, area_a.y0 - alto_linea - 1, texto,
               config.COLOR_ATENUADO, dl)
        for area in (area_a, area_b):
            if area is not None:
                _marco_vista(area, dl)
        return

    _texto(area_a.x0, area_a.y0 - 2 * alto_linea - 2,
           config.TITULO_VISTA_COMPUERTAS.format(red=detalle.etiqueta,
                                                 epoca=detalle.epoca),
           config.COLOR_ATENUADO, dl)
    _leyenda_barra(ancho - config.MARGEN_DER_PANEL1, area_a.y0,
                   0.0, 1.0, False, dl)
    for indice, (clave, area) in enumerate(
            zip(compuertas, (area_a, area_b))):
        _dibujar_mapa_unidades(area, indice, compuertas[clave], 0.0, 1.0,
                               False, paquete.marcas, dl,
                               con_eje=area is area_b)
        _texto(area.x0, area.y0 - alto_linea - 1,
               config.ETIQUETAS_COMPUERTA[clave], config.COLOR_TEXTO, dl)
    _nombres_de_los_ejes(area_b, config.TEXTO_EJES_UNIDADES, dl)


def _leyenda_barra(x_derecha: float, y_area: float, minimo: float,
                   maximo: float, divergente: bool, parent,
                   potencias: bool = False) -> None:
    """La barra de la escala de color de una vista, con sus dos extremos
    rotulados, en la fila del título y pegada a la derecha.

    Se coloca por el borde derecho de la lista de dibujo, que desde que las
    vistas ocupan el ancho entero es también el borde derecho del área.

    `potencias` escribe los extremos como potencias de diez, que es lo que valen
    en la matriz de memoria, donde el color representa el logaritmo. En las otras
    dos vistas el color representa el valor tal cual."""
    alto_barra = 10
    ancho_barra = 70
    y = y_area - 2 * config.ALTO_LINEA_ROTULO - 1
    izquierda = (f"1e{int(minimo)}" if potencias else f"{minimo:.2f}")
    derecha = (f"1e{int(maximo)}" if potencias else f"{maximo:.2f}")
    x = x_derecha - ancho_barra - len(derecha) * config.ANCHO_CHAR_ROTULO - 10

    tabla = (visual.tabla_color_divergente(ancho_barra) if divergente
             else visual.tabla_color_gradiente(ancho_barra))
    for columna in range(ancho_barra):
        color = tuple(int(v * 255) for v in tabla[columna]) + (255,)
        dpg.draw_line((x + columna, y), (x + columna, y + alto_barra),
                      color=color, parent=parent)
    dpg.draw_rectangle((x, y), (x + ancho_barra, y + alto_barra),
                       color=config.COLOR_BORDE, parent=parent)
    _texto(x - config.SEPARACION_ETIQUETA_EJE
           - len(izquierda) * config.ANCHO_CHAR_ROTULO, y - 2, izquierda,
           config.COLOR_ATENUADO, parent)
    _texto(x + ancho_barra + config.SEPARACION_ETIQUETA_EJE, y - 2, derecha,
           config.COLOR_ATENUADO, parent)

# ── La quinta vista: la profundidad leída (spec §5.2) ────────────────────────
# Solo en los paréntesis. Una curva por red con lo que su sonda lineal lee en el
# estado paso a paso, y encima de todas la profundidad real de la cadena en
# negro. Es la única vista que dibuja TODAS las redes aunque viva en el selector
# de vistas: sigue la regla de §5 de que lo que es curva se dibuja para todas, y
# comparar dos redes es justo lo que esta vista existe para permitir (D152).
#
# Qué enseña. Los paréntesis obligan a llevar un contador, y esta vista pregunta
# si está en el estado y si se puede leer con una operación lineal. Si está, la
# curva de la red sigue a la negra y su R² es alto; si la red se queda sin sitio
# donde ponerlo, la curva se aplana aunque la negra siga subiendo. El R² es de
# cadenas que no entraron en el ajuste, y el rótulo de la leyenda lo dice.


def _marcas_de_profundidad(suelo: float, techo: float) -> tuple:
    """Las marcas del eje vertical de esa vista, en números enteros.

    Enteras porque la profundidad lo es: cuenta paréntesis abiertos, y un eje
    rotulado "3.5" invita a leer medio paréntesis. El paso es el menor entero
    que deja a lo sumo las divisiones de la rejilla del panel de curvas, para
    que con L=80 y profundidades de cuarenta no salga una marca por unidad."""
    rango = max(1.0, techo - suelo)
    paso = max(1, math.ceil(rango / config.DIVISIONES_REJILLA_PANEL2))
    primera = math.ceil(suelo / paso) * paso
    return tuple(range(int(primera), int(techo) + 1, paso))


def _puntos_por_paso(valores) -> list:
    """Una serie por paso en las coordenadas que `_curva` espera, que son las
    del panel de curvas: la primera es la época, y aquí es el paso.

    Cada valor se coloca en el CENTRO de la columna de su paso, en t + 0.5 con
    t contado desde cero, que es donde los mapas de encima ponen la columna de
    ese paso. Sin el medio, la curva saldría corrida media columna a la
    izquierda respecto a los mapas y al triángulo de la primera violación, que
    es justo la alineación que el panel 1 existe para mantener (spec §8.3)."""
    return [(paso + 0.5, valor) for paso, valor in enumerate(valores)]


def _leyenda_de_profundidad(r2_por_red, ancho: float) -> list:
    """Las entradas de la leyenda de esa vista, siempre en UNA fila: la curva
    negra primero y detrás cada red con su R², en el orden de las casillas.

    Una fila y no las que haga falta, al revés que la leyenda del panel de
    curvas. La vista tiene dos renglones encima del área, uno para el título y
    otro para esto, y los reparte `visual.area_de_vista` sin saber cuántas redes
    hay; una leyenda de dos renglones se dibujaba encima del título y las dos
    cosas se leían superpuestas, que es lo que se vio en la ventana mínima con
    cuatro redes.

    Para que quepa hay dos formas y se usa la más larga de las dos que entre en
    el ancho: con el nombre de cada red delante de su R², o solo el R² en el
    color de su red, que es el mismo color que esa red tiene en su mapa, en su
    curva y en su casilla (D35). Con cuatro redes de nombre largo la primera no
    cabe en la ventana mínima y la segunda sí."""
    largas = [(config.TEXTO_PROFUNDIDAD_REAL, config.COLOR_PROFUNDIDAD_REAL,
               False, config.COLOR_PROFUNDIDAD_REAL)]
    cortas = [(config.TEXTO_PROFUNDIDAD_REAL_BREVE,
               config.COLOR_PROFUNDIDAD_REAL, False,
               config.COLOR_PROFUNDIDAD_REAL)]
    for indice, r2 in enumerate(r2_por_red):
        etiqueta = orq.motor.etiquetas[indice]
        color = orq.motor.colores[indice]
        apagado = config.COLOR_ATENUADO if r2 is None else color
        if r2 is None:
            largas.append((config.TEXTO_R2_SIN_DATO.format(etiqueta=etiqueta),
                           apagado, False, color))
            cortas.append((config.TEXTO_R2_BREVE_SIN_DATO, apagado, False,
                           color))
            continue
        largas.append((config.TEXTO_R2_LEYENDA.format(etiqueta=etiqueta,
                                                      r2=r2),
                       color, False, color))
        cortas.append((config.TEXTO_R2_BREVE.format(r2=r2), color, False,
                       color))
    if sum(_ancho_de_leyenda(e) for e in largas) <= ancho:
        return largas
    return cortas


def _dibujar_vista_profundidad(area, ancho: int) -> None:
    """La profundidad real de la muestra y la que lee cada red, paso a paso.

    El eje vertical lo fija la profundidad REAL de la muestra, con un margen
    arriba y abajo, y no el conjunto de todas las lecturas: una red recién
    inicializada lee valores que no tienen nada que ver con contar paréntesis, y
    un eje que los abarcara aplastaría la curva negra contra la mitad del área y
    dejaría de verse cuál de las otras la sigue. Lo que se sale por arriba lleva
    su triángulo en el borde, como en el panel de curvas.

    El eje de los pasos es el de los mapas de encima, y debajo va el triángulo
    de la primera violación de la cadena cuando la hay (D153)."""
    dl = TAG_DIBUJO_VISTAS
    alto_linea = config.ALTO_LINEA_ROTULO
    vigente = orq.profundidad_vigente()
    if vigente is None:
        _texto(area.x0, area.y0 - alto_linea - 1,
               config.TEXTO_PROFUNDIDAD_SIN_SONDA, config.COLOR_ATENUADO, dl)
        _marco_vista(area, dl)
        return
    epoca, real, lecturas = vigente
    pasos = len(real)

    suelo = min(real) - config.MARGEN_PROFUNDIDAD
    techo = max(real) + config.MARGEN_PROFUNDIDAD
    _marco(area, pasos, suelo, techo, _marcas_de_profundidad(suelo, techo),
           lambda v: str(int(v)), dl, con_eje_x=False)

    # Primero las redes y la negra encima: la real es la referencia contra la
    # que se miran las demás, y donde dos curvas coinciden es ella la que tiene
    # que quedar a la vista.
    #
    # El estado que se dibuja de cada red es el que esa red tenga, no el que el
    # selector pida: con el selector en la celda y una red que no la tiene, lo
    # que hay es el oculto, igual que en la vista del estado.
    r2_por_red = []
    for indice in range(len(orq.motor.etiquetas)):
        suya = lecturas[indice]
        leida = (suya.get(_estado_de_la_red(indice)) or suya.get("h")
                 if suya else None)
        r2_por_red.append(leida["r2"] if leida else None)
        if leida is not None:
            _curva(area, _puntos_por_paso(leida["lectura"]), pasos,
                   suelo, techo, orq.motor.colores[indice], dl,
                   grosor=_grosor_de(indice))
    _curva(area, _puntos_por_paso(real), pasos, suelo, techo,
           config.COLOR_PROFUNDIDAD_REAL, dl,
           grosor=config.GROSOR_PROFUNDIDAD_REAL)

    # Como el título de los mapas: nombra el estado que se LEE y no el que el
    # selector pide, que en un enjambre sin LSTM no son el mismo.
    suyos, mezcla = _estados_de_las_redes()
    titulo = (config.TITULO_VISTA_PROFUNDIDAD_MEZCLA if mezcla
              else config.TITULO_VISTA_PROFUNDIDAD.format(
                  estado=suyos[0]))
    _texto(area.x0, area.y0 - 2 * alto_linea - 2, titulo,
           config.COLOR_ATENUADO, dl)
    _banda_leyenda(area.x0, area.y0 - alto_linea - 1,
                   _leyenda_de_profundidad(r2_por_red, area.x1 - area.x0), dl)
    _eje_de_pasos(area, pasos, orq.motor.paquete.marcas, dl)
    _nombres_de_los_ejes(area, config.TEXTO_EJES_PROFUNDIDAD, dl)
    _texto(area.x1 - len(config.TEXTO_ROTULO_EPOCA_VISTA.format(epoca=epoca))
           * config.ANCHO_CHAR_ROTULO,
           area.y1 + _bajada_de_simbolos() + config.SEPARACION_ETIQUETA_EJE
           + 6 + config.ALTO_LINEA_ROTULO,
           config.TEXTO_ROTULO_EPOCA_VISTA.format(epoca=epoca),
           config.COLOR_ATENUADO, dl)


def _leyenda_de_prediccion(predicciones, ancho: float) -> list:
    """Las entradas de la leyenda de la vista de la predicción, en UNA fila: la
    serie real primero y detrás cada red con su nombre, en el orden de las
    casillas. Una fila por lo mismo que la de la profundidad: la vista tiene un
    solo renglón para ella.

    Si los nombres no caben, que es lo que pasa con las cuatro redes de
    Unidades en la ventana mínima, quedan la serie real y el trazo de cada red
    en su color, sin nombre: el color es el mismo que esa red lleva en la
    leyenda del panel de curvas, en su mapa y en su casilla (D35). Una red sin
    predicción —la que divergió— va con el nombre apagado."""
    largas = [(config.TEXTO_SERIE_REAL, config.COLOR_PROFUNDIDAD_REAL, False,
               config.COLOR_PROFUNDIDAD_REAL)]
    cortas = [(config.TEXTO_SERIE_REAL_BREVE, config.COLOR_PROFUNDIDAD_REAL,
               False, config.COLOR_PROFUNDIDAD_REAL)]
    for indice, suya in enumerate(predicciones):
        etiqueta = orq.motor.etiquetas[indice]
        color = orq.motor.colores[indice]
        texto = etiqueta if suya is not None else f"{etiqueta} -"
        apagado = color if suya is not None else config.COLOR_ATENUADO
        largas.append((texto, apagado, False, color))
        cortas.append(("" if suya is not None else "-", apagado, False, color))
    if sum(_ancho_de_leyenda(e) for e in largas) <= ancho:
        return largas
    return cortas


def _dibujar_vista_prediccion(area) -> None:
    """La serie real del tramo de prueba de las manchas y lo que predice cada
    red, mes a mes, en número de manchas (spec §5.3).

    Dibuja todas las redes y no solo la seleccionada, como la de la profundidad
    (D160): es una curva por red, y lo que se compara es cuál sigue a la serie.
    La seleccionada va más gruesa. El eje vertical lo fija la serie REAL, de
    cero a un poco más de su máximo, y no las predicciones: una red recién
    inicializada predice cerca de la media y una que divergió, cualquier cosa;
    un eje que las abarcara aplastaría la curva negra. Lo que se sale por arriba
    lleva su triángulo en el borde.

    El eje horizontal son los meses que se predicen, de 1986-09 al último mes
    definitivo, con un rótulo en enero de cada tantos años. No es el eje de los
    pasos de los mapas de encima —una ventana de W meses no es un tramo de la
    serie—, así que esta vista, como la del espectro, no se alinea con ellos.
    El pie nombra la fuente de los datos, el WDC-SILSO (D161), y a la derecha de
    qué época son las predicciones (D78)."""
    dl = TAG_DIBUJO_VISTAS
    alto_linea = config.ALTO_LINEA_ROTULO
    vigente = orq.prediccion_vigente()
    if vigente is None or not vigente[2]:
        _texto(area.x0, area.y0 - alto_linea - 1,
               config.TEXTO_PREDICCION_SIN_DATO, config.COLOR_ATENUADO, dl)
        _marco_vista(area, dl)
        return
    epoca, fechas, real, predicciones = vigente
    meses = len(real)

    # Tantos tramos como rótulos quepan uno encima de otro con su hueco: en la
    # ventana mínima con cuatro redes el área mide unas decenas de píxeles, y
    # con los cinco tramos del panel de curvas los rótulos se tapaban.
    caben = int((area.y1 - area.y0)
                // (alto_linea + config.HUECO_ETIQUETA_EJE_Y))
    techo, marcas_y = visual.eje_de_la_serie(
        max(real), config.FACTOR_TECHO_PREDICCION,
        max(1, min(config.DIVISIONES_REJILLA_PANEL2, caben)))
    _marco(area, meses, 0.0, techo, marcas_y, lambda v: f"{v:.0f}", dl,
           con_eje_x=False)
    # Primero las redes, la seleccionada al final, y la negra encima de todas:
    # es la referencia contra la que se miran las demás.
    orden = sorted(range(len(predicciones)),
                   key=lambda i: i == orq.motor.seleccionada)
    for indice in orden:
        if predicciones[indice] is not None:
            _curva(area, _puntos_por_paso(predicciones[indice]), meses, 0.0,
                   techo, orq.motor.colores[indice], dl,
                   grosor=_grosor_de(indice))
    _curva(area, _puntos_por_paso(real), meses, 0.0, techo,
           config.COLOR_PROFUNDIDAD_REAL, dl,
           grosor=config.GROSOR_PROFUNDIDAD_REAL)

    _texto(area.x0, area.y0 - 2 * alto_linea - 2,
           config.TITULO_VISTA_PREDICCION, config.COLOR_ATENUADO, dl)
    _banda_leyenda(area.x0, area.y0 - alto_linea - 1,
                   _leyenda_de_prediccion(predicciones, area.x1 - area.x0), dl)

    ancho_char = config.ANCHO_CHAR_ROTULO
    for indice, anio in visual.marcas_de_anios(
            fechas, area.x1 - area.x0, ancho_char,
            config.PASOS_ANIOS_PREDICCION):
        x, _ = visual.punto_a_pixel(indice + 0.5, 0.0, area, meses, 0.0,
                                    techo)
        dpg.draw_line((x, area.y1), (x, area.y1 + 4),
                      color=config.COLOR_BORDE, parent=dl)
        _texto(x - len(anio) * ancho_char / 2,
               area.y1 + config.SEPARACION_ETIQUETA_EJE + 6, anio,
               config.COLOR_ATENUADO, dl)
    y_pie = (area.y1 + config.SEPARACION_ETIQUETA_EJE + 6
             + config.ALTO_LINEA_ROTULO)
    _texto(area.x0, y_pie, config.TEXTO_FUENTE_MANCHAS,
           config.COLOR_ATENUADO, dl)
    rotulo = config.TEXTO_ROTULO_EPOCA_VISTA.format(epoca=epoca)
    _texto(area.x1 - len(rotulo) * ancho_char, y_pie, rotulo,
           config.COLOR_ATENUADO, dl)


def _bloques_de_texto(nombres_y_textos, ancho_texto: int, renglones: int):
    """Los renglones de cada muestra de la vista del texto generado, recortados
    a `renglones` por muestra. Devuelve una lista con los renglones de cada una,
    ya sustituidos y cortados entre palabras (`visual.renglones_de_texto`)."""
    bloques = []
    for _, texto in nombres_y_textos:
        if texto is None:
            bloques.append(None)
            continue
        partidos = visual.renglones_de_texto(visual.texto_para_pantalla(texto),
                                             ancho_texto)
        bloques.append(partidos[:renglones])
    return bloques


def alto_de_las_muestras(area) -> tuple:
    """Dónde empiezan las muestras de la vista del texto generado y cuánto alto
    tienen, como (y de arriba, alto). Empiezan en el renglón que las demás
    vistas dan a su leyenda y acaban en el fondo de la lista: esta vista no
    tiene eje debajo, así que el margen que las demás le reservan es suyo."""
    y0 = area.y0 - config.ALTO_LINEA_ROTULO - 1
    fondo = area.y1 + config.MARGEN_INF_VISTAS - config.MARGEN_FONDO_GENERADO
    return y0, fondo - y0


def renglones_por_muestra(alto: float, muestras: int) -> int:
    """Cuántos renglones le tocan a cada muestra de la vista del texto generado
    en `alto` píxeles: el alto que queda debajo del título, repartido por igual
    entre el libro y las redes, con su hueco entre dos. Puede dar cero, y
    entonces no cabe ni un renglón entero por muestra."""
    por_muestra = ((alto + config.HUECO_ENTRE_GENERADOS)
                   / max(1, muestras) - config.HUECO_ENTRE_GENERADOS)
    return max(0, int(por_muestra // config.ALTO_LINEA_ROTULO))


def _dibujar_vista_generado(area) -> None:
    """Cómo sigue el libro detrás de la ventana de la muestra elegida y cómo lo
    sigue cada red, todas, una debajo de otra (D166). El nombre va a la
    izquierda, en el color de su red, y el texto a su derecha, en renglones
    cortados entre palabras antes de dárselos a Dear PyGui. El libro va primero,
    en el color de la serie real de las otras vistas, porque es contra lo que se
    lee lo demás.

    Cada muestra recibe los mismos renglones, los que quepan; lo que no cabe se
    pierde por el final de esa muestra y no por el de la vista, para que en la
    ventana mínima se vean todas las redes aunque sea con un renglón. La vista
    no se alinea con los pasos de los mapas: lo que escribe la red va después de
    la ventana, fuera del eje. De qué época son los textos (D78) va a la derecha
    del título y no al pie, que en la ventana mínima es alto que les falta a las
    muestras."""
    dl = TAG_DIBUJO_VISTAS
    alto_linea = config.ALTO_LINEA_ROTULO
    ancho_char = config.ANCHO_CHAR_ROTULO
    y_titulo = area.y0 - 2 * alto_linea - 2
    _texto(area.x0, y_titulo,
           config.TITULO_VISTA_GENERADO.format(
               largo=config.LARGO_GENERADO,
               temperatura=config.TEMPERATURA_GENERADO),
           config.COLOR_ATENUADO, dl)
    vigente = orq.generado_vigente()
    if vigente is None:
        _texto(area.x0, area.y0 - alto_linea - 1,
               config.TEXTO_GENERADO_SIN_DATO, config.COLOR_ATENUADO, dl)
        return
    epoca, libro, textos = vigente

    nombres = [(config.TEXTO_EL_LIBRO, config.COLOR_PROFUNDIDAD_REAL)]
    nombres += [(orq.motor.etiquetas[i], orq.motor.colores[i])
                for i in range(len(textos))]
    columna = max(len(n) for n, _ in nombres) + config.HUECO_NOMBRE_GENERADO
    ancho_texto = max(1, int((area.x1 - area.x0) // ancho_char) - columna)
    y0, alto = alto_de_las_muestras(area)
    renglones = renglones_por_muestra(alto, len(nombres))
    bloques = _bloques_de_texto(
        [(None, libro)] + [(None, t) for t in textos], ancho_texto,
        max(1, renglones))

    y = y0
    for (nombre, color), bloque in zip(nombres, bloques):
        _texto(area.x0, y, nombre,
               color if bloque is not None else config.COLOR_ATENUADO, dl)
        if bloque is None:
            _texto(area.x0 + columna * ancho_char, y,
                   config.TEXTO_GENERADO_DIVERGIO, config.COLOR_ATENUADO, dl)
        else:
            for numero_renglon, renglon in enumerate(bloque):
                _texto(area.x0 + columna * ancho_char,
                       y + numero_renglon * alto_linea, renglon,
                       config.COLOR_TEXTO, dl)
        y += max(1, renglones) * alto_linea + config.HUECO_ENTRE_GENERADOS

    rotulo = config.TEXTO_ROTULO_EPOCA_VISTA.format(epoca=epoca)
    _texto(area.x1 - len(rotulo) * ancho_char, y_titulo, rotulo,
           config.COLOR_ATENUADO, dl)


# ── La cuarta vista: los eigenvalores ───────────────────────────────────────
# Dos planos complejos de la RED SELECCIONADA: a la izquierda los eigenvalores
# de su matriz recurrente con los pesos de la época cero, a la derecha con los
# de su época actual, cada uno con el círculo unitario y un círculo punteado de
# radio igual a su mayor valor singular (spec §7.4). Lo que dice cada cosa está
# en la cabecera de `espectro.py`; aquí solo está dónde va dibujada.
#
# Es una vista más de la red seleccionada y no una parte del panel del resumen,
# que es donde estaba (D64): bajó aquí con las otras tres (D92). Es la única que
# no alinea nada con los mapas, porque es la única que no tiene pasos.
#
# No lleva frase que explique los eigenvalores ni los valores singulares: eso lo
# explica la página de BasicRNA y TalleRNN solo los muestra. La leyenda sí está,
# porque sin ella las tres marcas no se distinguen (D68).


def _dibujar_vista_espectro(ancho: int, alto: int) -> None:
    """La vista entera: los dos planos y, a su derecha, la columna con la
    leyenda y las cifras.

    Si no cabe se dibuja solo la columna. Es preferible a dibujar dos cuadrados
    de treinta píxeles donde no se distingue un punto de otro, y a no dibujar
    nada: las cifras son la mitad de la lección y caben siempre.

    Con la GRU o la LSTM seleccionadas no hay nada que dibujar y se dice: sus
    pesos recurrentes son las compuertas apiladas y ninguna gobierna sola lo que
    la red conserva (D65). El selector sigue ofreciendo la vista, así que es el
    texto el que tiene que explicar el hueco.

    Encima de todo va el título con la pregunta que la vista responde (D174), y
    lo demás empieza un renglón más abajo."""
    dl = TAG_DIBUJO_VISTAS
    _texto(config.MARGEN_IZQ_ESPECTRO, config.MARGEN_SUP_ESPECTRO,
           config.TITULO_VISTA_ESPECTRO, config.COLOR_ATENUADO, dl)
    arriba = config.MARGEN_SUP_ESPECTRO + config.ALTO_TITULO_ESPECTRO
    if not orq.hay_vista_de_espectro():
        _texto(config.MARGEN_IZQ_ESPECTRO, arriba,
               config.TEXTO_VISTA_SIN_MATRIZ_UNICA.format(
                   etiqueta=orq.etiqueta_seleccionada()),
               config.COLOR_ATENUADO, dl)
        return

    fila = orq.espectro_para_dibujar()
    if fila is None or (fila["actual"] is None and fila["inicial"] is None):
        _texto(config.MARGEN_IZQ_ESPECTRO, arriba,
               config.TEXTO_VISTA_SIN_ESPECTRO, config.COLOR_ATENUADO, dl)
        return

    color = orq.motor.colores[orq.motor.seleccionada]
    try:
        area_cero, area_actual = visual.dos_planos_lado_a_lado(ancho, alto)
    except RuntimeError as e:
        print(f"[vistas] sin los dos planos: {e}")
        _texto(config.MARGEN_IZQ_ESPECTRO, arriba,
               config.TEXTO_VISTA_SIN_SITIO, config.COLOR_ATENUADO, dl)
        _columna_del_espectro(fila, color, config.MARGEN_IZQ_ESPECTRO,
                              arriba + config.ALTO_LINEA_ROTULO, dl)
        return

    # El nombre de la red va en el plano de la izquierda y la época de los pesos
    # en el pie de cada uno: el de la izquierda es siempre la cero y el de la
    # derecha la de la red, que en una red divergida es su última válida (D78).
    _dibujar_plano(area_cero, fila["inicial"], False, color,
                   fila["etiqueta"] if not fila["divergio"] else "",
                   config.TEXTO_PLANO_EPOCA_CERO, dl)
    if fila["divergio"]:
        _texto(area_cero.x0 + 4, area_cero.y0 + 2, fila["etiqueta"],
               config.COLOR_DIVERGENTE, dl)
    _dibujar_plano(area_actual, fila["actual"], True, color, "",
                   config.TEXTO_PLANO_EPOCA_ACTUAL.format(
                       epoca=fila["epoca"]), dl)
    _columna_del_espectro(fila, color, area_actual.x1
                          + config.SEPARACION_CIFRAS, area_cero.y0, dl)


def _columna_del_espectro(fila, color, x: float, y: float, parent) -> None:
    """La columna de la derecha: la leyenda de las tres marcas y las dos cifras
    de la red, cada una con su rótulo y el recorrido de la época cero a la
    actual debajo.

    El rótulo no se repite, que es lo que no cabría en el ancho, y la cifra va
    del color de su red: en esta columna el color es lo único que dice de quién
    es, porque el nombre está dentro de su plano."""
    alto = config.ALTO_LINEA_ROTULO
    _leyenda_espectro(x, y, parent)
    inicial, actual = fila["inicial"], fila["actual"]
    for numero, (clave, rotulo) in enumerate(
            (("mayor_modulo", config.TEXTO_ROTULO_MODULO),
             ("mayor_singular", config.TEXTO_ROTULO_SINGULAR))):
        fila_rotulo = y + (2 + 3 * numero) * alto
        _texto(x, fila_rotulo, rotulo, config.COLOR_ATENUADO, parent)
        if inicial is None or actual is None:
            continue
        _texto(x + config.SANGRIA_CIFRAS_ESPECTRO, fila_rotulo + alto,
               config.TEXTO_CIFRA_ESPECTRO.format(
                   inicial=inicial[clave], actual=actual[clave]),
               color, parent)


def _leyenda_espectro(x: float, y: float, parent) -> None:
    """Las dos primeras filas de la columna: qué es cada marca, con una muestra
    delante de cada nombre.

    Con muestra y no solo con palabras, como las leyendas del panel de curvas
    (D38): lo que hay que poder distinguir es un círculo hueco de uno lleno y
    una línea continua de una punteada, y eso se dice dibujándolo."""
    alto = config.ALTO_LINEA_ROTULO
    centro = y + alto / 2
    radio_cero = config.RADIO_EIGENVALOR_CERO
    dpg.draw_circle((x + radio_cero, centro), radio_cero,
                    color=config.COLOR_ATENUADO, parent=parent)
    siguiente = x + 2 * radio_cero + 4
    _texto(siguiente, y, config.TEXTO_LEYENDA_EIG_CERO, config.COLOR_ATENUADO,
           parent)
    siguiente += (len(config.TEXTO_LEYENDA_EIG_CERO)
                  * config.ANCHO_CHAR_ROTULO + 10)
    dpg.draw_circle((siguiente + config.RADIO_EIGENVALOR, centro),
                    config.RADIO_EIGENVALOR, color=config.COLOR_ATENUADO,
                    fill=config.COLOR_ATENUADO, parent=parent)
    _texto(siguiente + 2 * config.RADIO_EIGENVALOR + 4, y,
           config.TEXTO_LEYENDA_EIG_AHORA, config.COLOR_ATENUADO, parent)

    centro2 = y + alto + alto / 2
    largo = config.LARGO_TRAZO_LEYENDA_ESPECTRO
    for p0, p1 in visual.trocear_en_guiones(
            [(x, centro2), (x + largo, centro2)],
            config.LARGO_GUION, config.HUECO_GUION):
        dpg.draw_line(p0, p1, color=config.COLOR_ATENUADO, parent=parent)
    _texto(x + largo + 5, y + alto, config.TEXTO_LEYENDA_SINGULAR,
           config.COLOR_ATENUADO, parent)


def _dibujar_plano(area, espectro_de, lleno: bool, color, etiqueta: str,
                   rotulo_epoca: str, parent) -> None:
    """Un plano complejo con los eigenvalores de UNA época: el fondo, los dos
    ejes, el círculo unitario, el del mayor valor singular, los eigenvalores y,
    dentro del propio plano, el nombre de la red y de qué época son sus pesos.

    El orden importa. Los círculos primero y los puntos después, para que un
    eigenvalor que caiga sobre una línea se vea encima de ella; y las cuentas de
    los cúmulos las últimas, cuando ya se sabe dónde está cada punto, porque una
    cuenta no puede taparlos.

    `lleno` dice si los puntos van llenos o huecos, que es lo que distingue el
    plano de la época cero del de la actual, y lo dice la leyenda.

    El nombre y la época van dentro, en las dos esquinas de la izquierda. Ahí no
    hay nada que tapar: el círculo unitario no llega a las esquinas, y el
    nombre pegado a su propio plano se lee sin contar de izquierda a
    derecha (D74)."""
    cx, cy, escala = visual.centro_y_escala(area, config.RADIO_PLANO_ESPECTRO)
    dpg.draw_rectangle((area.x0, area.y0), (area.x1, area.y1),
                       color=config.COLOR_FONDO_GRAFICA,
                       fill=config.COLOR_FONDO_GRAFICA, parent=parent)
    dpg.draw_line((area.x0, cy), (area.x1, cy),
                  color=config.COLOR_EJES_PLANO, parent=parent)
    dpg.draw_line((cx, area.y0), (cx, area.y1),
                  color=config.COLOR_EJES_PLANO, parent=parent)
    dpg.draw_circle((cx, cy), escala, color=config.COLOR_CIRCULO_UNITARIO,
                    thickness=config.GROSOR_CIRCULO_UNITARIO, parent=parent)

    if espectro_de is not None:
        _circulo_singular(area, cx, cy, escala,
                          espectro_de["mayor_singular"], color, parent)
        radio = visual.radio_del_punto(area)
        cumulos = visual.cumulos_del_plano(
            espectro_de["eigenvalores"], area, config.RADIO_PLANO_ESPECTRO,
            radio)
        _puntos_del_plano(area, cumulos, radio, color, lleno, parent)
        # Las cuentas se piden con el cúmulo en el hueco que le toca por su
        # relleno y el otro vacío: `visual.rotulos_de_las_cuentas` esquiva los
        # puntos de los dos, y aquí solo hay una época por plano.
        _cuentas_de_los_cumulos(
            area, {False: cumulos if not lleno else (),
                   True: cumulos if lleno else ()}, radio, color, parent)

    _marco_vista(area, parent)
    if etiqueta:
        _texto(area.x0 + 4, area.y0 + 2, etiqueta, color, parent)
    _texto(area.x0 + 4, area.y1 - config.ALTO_LINEA_ROTULO - 2, rotulo_epoca,
           config.COLOR_ATENUADO, parent)


def _circulo_singular(area, cx: float, cy: float, escala: float,
                      singular: float, color, parent) -> None:
    """El círculo punteado del mayor valor singular, cuando cabe en el área.

    Cuando no cabe no se dibuja: queda la marca del borde y la cifra. Un círculo
    pegado al borde sería un radio falso, y en los dos planos saldría del mismo
    tamaño aunque los dos valores no se parezcan —2.763 y 2.274 en
    Inicialización con T=100—, que es leer lo contrario de lo que pasa."""
    radio_px = singular * escala
    semilado = (area.x1 - area.x0) / 2.0
    if radio_px > semilado:
        _marca_fuera(area.x1, cy, cx, cy, color, parent)
        return
    for p0, p1 in visual.circulo_en_guiones(cx, cy, radio_px,
                                            config.LARGO_GUION,
                                            config.HUECO_GUION):
        dpg.draw_line(p0, p1, color=color, parent=parent)


def _puntos_del_plano(area, cumulos, radio: float, color, lleno: bool,
                      parent) -> None:
    """Los eigenvalores de una época, ya agrupados por dónde caen.

    Lleno es la época actual y hueco la cero, los dos del color de su red: el
    color dice de qué red son y el relleno de qué época."""
    cx, cy, _ = visual.centro_y_escala(area, config.RADIO_PLANO_ESPECTRO)
    radio_marca = radio if lleno else radio + config.CRECE_RADIO_HUECO
    for x, y, _, dentro in cumulos:
        if not dentro:
            _marca_fuera(x, y, cx, cy, color, parent)
        elif lleno:
            dpg.draw_circle((x, y), radio_marca, color=color, fill=color,
                            parent=parent)
        else:
            dpg.draw_circle((x, y), radio_marca, color=color, parent=parent)


def _cuentas_de_los_cumulos(area, cumulos, radio: float, color,
                            parent) -> None:
    """Escribe cuántos eigenvalores hay debajo de un punto, donde `visual` haya
    decidido que cabe.

    Sin esto, los 64 eigenvalores que la IRNN empieza teniendo en el uno se
    leerían como uno solo. Qué cúmulos llevan cuenta y dónde va cada número lo
    decide `visual.rotulos_de_las_cuentas`, que es geometría y se puede medir
    sin abrir ventana."""
    for x, y, cuenta in visual.rotulos_de_las_cuentas(
            area, cumulos[False], cumulos[True], radio):
        _texto(x, y, config.TEXTO_CUMULO.format(cuenta=cuenta), color, parent)


def _marca_fuera(x: float, y: float, cx: float, cy: float, color,
                 parent) -> None:
    """La marca de lo que se sale del plano: un triángulo en el borde que apunta
    hacia donde se fue.

    Es la misma idea que la marca del borde superior del panel de curvas (D37):
    un eigenvalor fuera del círculo unitario es exactamente lo que hay que ver,
    porque es la matriz que amplifica, y no puede desaparecer por quedarse fuera
    de la escala. La lleva también el círculo del mayor valor singular cuando no
    cabe, y entonces es lo único que queda de él: su cifra está en la columna."""
    dx, dy = x - cx, y - cy
    norma = math.hypot(dx, dy) or 1.0
    ux, uy = dx / norma, dy / norma
    lado = config.LADO_MARCA_FUERA
    base_x, base_y = x - ux * lado, y - uy * lado
    dpg.draw_triangle((x, y),
                      (base_x - uy * lado * 0.7, base_y + ux * lado * 0.7),
                      (base_x + uy * lado * 0.7, base_y - ux * lado * 0.7),
                      color=color, fill=color, parent=parent)


# ── El panel de resumen ──────────────────────────────────────────────────────
# Cómo acabó cada red: su pérdida de prueba final, la época en que aprendió, sus
# parámetros y lo que tarda una de sus épocas (spec §8.6). Es texto y no dibujo,
# así que son etiquetas que se reescriben desde el motor, con la misma
# disciplina que los controles, y el panel no tiene lista de dibujo: la vista de
# los eigenvalores, que era lo único que dibujaba, bajó al panel 1 como la
# cuarta vista de la red seleccionada (D92).
#
# Una fila por red y una columna por cifra, y no al revés. Con dos redes las dos
# disposiciones cabían; con ocho, una columna por red no cabe en el ancho del
# panel. Las columnas se alinean rellenando cada campo a un ancho fijo, porque
# la fuente por omisión de Dear PyGui es de paso fijo: cada carácter mide lo
# mismo, así que un campo rellenado cae exactamente bajo su rótulo.
#
# El tratamiento del divergente es el de TalleCNN: donde iría su pérdida dice
# que divergió, en rojo, y no lleva época de aprendizaje. Sus parámetros y su
# tiempo por época se quedan, porque esos no son números de unos pesos que
# explotaron: son consecuencia de su valor, igual que en las demás.

TAG_TABLA_PANEL4 = "tabla_panel4"
# Tantas filas como redes caben en el dispositivo más generoso. Se crean todas
# al construir el panel y se muestran las que haya: un widget reconstruido nace
# con su valor por omisión mientras la caché de lo pintado cree haber pintado el
# anterior, y entonces la sincronización se salta la escritura.
TAGS_FILA_PANEL4 = tuple(f"p4_fila{i}"
                         for i in range(config.TOPE_ENJAMBRE_GPU))


def construir_panel4() -> None:
    """Monta los contadores y la tabla del resumen. Debajo solo queda la zona de
    avisos, que `construir_ventana_raiz` añade después.

    Los contadores van encima de la tabla y en dos renglones: los cuatro de cómo
    acabó cada red en el primero y la mejor red en el segundo. Los cinco en el
    mismo medirían cien caracteres y el panel tiene sitio para sesenta y uno en
    la ventana mínima."""
    with dpg.group(parent=config.TAG_PANEL4, tag=TAG_TABLA_PANEL4):
        dpg.add_spacer(height=4)
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=8)
            dpg.add_text("", tag="p4_contadores", color=config.COLOR_TEXTO)
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=8)
            dpg.add_text("", tag="p4_mejor", color=config.COLOR_ATENUADO)
        dpg.add_spacer(height=4)
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=8)
            # Vacíos: los escribe el sincronizador con los del problema que
            # corra, que no es el mismo en la suma y en los paréntesis.
            dpg.add_text("", tag="p4_rotulos", color=config.COLOR_ATENUADO)
        for tag in TAGS_FILA_PANEL4:
            with dpg.group(horizontal=True):
                dpg.add_spacer(width=8)
                dpg.add_text("", tag=tag, show=False,
                             color=config.COLOR_TEXTO)


def _columnas_del_problema() -> tuple:
    """Los rótulos y los anchos de las columnas de la tabla, como (rótulos,
    anchos), para el problema que corre.

    Son dos juegos y no uno porque los paréntesis cambian lo que la tabla dice:
    la columna de prueba da el acierto en lugar de la pérdida, porque es la
    cifra de su criterio de "aprendió", y entra una columna más con el acierto
    en cadenas del doble de largo (D151). Los dos juegos suman los mismos 61
    caracteres, que es lo que el panel tiene de ancho en la ventana mínima."""
    if orq.motor.problema == "parentesis":
        columnas = (config.ROTULOS_TABLA_PANEL4_PARENTESIS,
                    config.ANCHOS_TABLA_PANEL4_PARENTESIS)
        largos = config.VALORES_MAS_LARGOS_TABLA_PANEL4_PARENTESIS
    else:
        columnas = config.ROTULOS_TABLA_PANEL4, config.ANCHOS_TABLA_PANEL4
        largos = config.VALORES_MAS_LARGOS_TABLA_PANEL4
    rotulos, anchos = columnas
    # Todas las columnas menos las dos primeras se alinean a la derecha, y
    # `_fila_de_columnas` les deja un carácter libre para que ningún campo se
    # pegue al de su izquierda. Lo que esta guarda comprueba es lo otro: que
    # dentro de ese ancho el campo cabe entero y no se corta.
    #
    # Comprueba los rótulos y también los valores, y lo segundo hacía falta: la
    # guarda anterior solo miraba los rótulos, y la fila de una red que no había
    # aprendido decía "67%no aprendió", porque "no aprendió" mide once y su
    # columna medía once. El fallo no se ve al escribir las constantes —solo
    # aparece en pantalla, y allí se lee como una palabra rara y no como un
    # error—, así que se declara contra qué comprobarlas.
    for numero, (rotulo, largo, ancho) in enumerate(zip(rotulos, largos,
                                                        anchos)):
        if numero < 2:
            continue
        for campo, que in ((rotulo, "rótulo"), (largo, "valor más largo")):
            if len(campo) >= ancho:
                raise RuntimeError(
                    f"el {que} {campo!r} de la tabla del panel 4 mide "
                    f"{len(campo)} y su columna {ancho}: hace falta al menos "
                    f"un hueco para que no se pegue al campo de su izquierda")
    return columnas


def _fila_de_columnas(campos, anchos) -> str:
    """Una fila de la tabla, con cada campo rellenado al ancho de su columna.

    Los dos primeros se alinean a la izquierda —la marca de la red seleccionada
    y el nombre— y los demás a la derecha, que es donde se leen los números unos
    debajo de otros. Un campo más largo que su columna se corta: desbordarla
    correría todo lo que va detrás y la tabla dejaría de estar alineada, que es
    lo único que esta fila tiene que conseguir.

    A las columnas alineadas a la derecha les deja un carácter libre: un campo
    que ocupara su ancho entero quedaría pegado al de su izquierda y los dos se
    leerían como uno solo, que es lo que pasaba con el acierto en 2L y la
    columna de "aprendió" —"67%no aprendió"—. Así el hueco no depende de haber
    acertado con los anchos; lo que sí depende de ellos es que el campo quepa
    entero, y eso lo comprueba la guarda de `_columnas_del_problema`."""
    partes = []
    for numero, (texto, ancho) in enumerate(zip(campos, anchos)):
        if numero < 2:
            partes.append(str(texto)[:ancho].ljust(ancho))
        else:
            partes.append(str(texto)[:ancho - 1].rjust(ancho))
    return "".join(partes)


def _fila_panel4(fila: dict, factor, seleccionada: bool) -> str:
    """Las cifras de una red, en una sola fila ya alineada: la marca de la
    seleccionada, el nombre, cómo le fue en la prueba, la época en que aprendió,
    los parámetros, cuántos números pasa de un paso al siguiente, el factor por
    paso y el tiempo por época (spec §8.6). En los paréntesis, entre la prueba y
    la época de aprendizaje va además el acierto con cadenas del doble de largo
    (D151).

    Las dos últimas columnas son las consecuencias del valor de cada red que §2
    pide que se vean: con las mismas 64 unidades, la LSTM pasa 128 números y las
    otras dos 64, y el factor dice cuánto de la señal de error le llega al paso
    anterior.

    Una red divergente no da ninguna cifra de prueba ni época de aprendizaje:
    son las de unos pesos que explotaron, y ponerlas al lado de las de las otras
    invita a compararlas como si significaran algo. Sus parámetros y su tamaño
    sí se quedan, porque no son números de unos pesos: son consecuencia de su
    valor. Su factor por paso también, porque sale de la sonda de su última
    época válida (D12, D78)."""
    parentesis = orq.motor.problema == "parentesis"
    anchos = _columnas_del_problema()[1]
    if fila["divergio"]:
        prueba, aprendio = config.TEXTO_DIVERGIO, config.TEXTO_SIN_DATO
        doble = config.TEXTO_SIN_DATO
    else:
        prueba = _texto_de_prueba(fila)
        doble = _texto_de_porcentaje(fila["acierto_doble"],
                                     config.TEXTO_ACIERTO_DOBLE_TABLA)
        aprendio = _texto_aprendio(fila)
    tiempo = (config.TEXTO_SIN_DATO if fila["tiempo"] is None
              else _numero_en_ancho(fila["tiempo"], anchos[-1]))
    texto_factor = (config.TEXTO_SIN_DATO if factor is None
                    else _numero_en_ancho(factor, anchos[-2], "×"))
    marca = (config.MARCA_SELECCIONADA if seleccionada
             else config.MARCA_NO_SELECCIONADA)
    campos = ([marca, fila["etiqueta"], prueba]
              + ([doble] if parentesis else [])
              + [aprendio, fila["parametros"], fila["tamanio"],
                 texto_factor, tiempo])
    return _fila_de_columnas(campos, anchos)


def _texto_de_prueba(fila: dict) -> str:
    """La cifra de prueba de una red: el acierto en los paréntesis y la pérdida
    en los demás problemas.

    El acierto porque es la cifra del criterio de "aprendió" de ese problema
    (D143), y el alumno tiene que poder comparar la columna con el umbral del
    90 % que la gráfica dibuja. La entropía cruzada no se pierde: es la gráfica
    de en medio del panel de curvas, con su línea de ln 2.

    La escriben los tres sitios que describen a una red con un número —la
    casilla del panel de controles, la tabla del resumen y la línea de la mejor
    red—, y por eso es una función y no el formato de cada uno: antes la tabla
    daba el acierto y las otras dos la entropía cruzada, así que la misma red
    era "66.8 %" en un panel y "0.0269 de pérdida" en el de al lado (D154).
    Cuál es la cifra lo decide el motor, en `app.metrica_de`."""
    if orq.motor.problema == "parentesis":
        return _texto_de_porcentaje(orq.metrica_de(fila),
                                    config.TEXTO_ACIERTO_TABLA)
    valor = orq.metrica_de(fila)
    return config.TEXTO_SIN_DATO if valor is None else f"{valor:.4f}"


def _numero_en_ancho(valor: float, ancho: int, prefijo: str = "") -> str:
    """Un número con los decimales que caben en su columna, de dos a cero.

    El factor por paso y el tiempo por época van en columnas de seis caracteres
    de las que uno es el hueco, así que "×0.98" y "12.34" caben con dos
    decimales y un tiempo de tres cifras no: en lugar de cortarlo a "123.4"
    —que es un número distinto del que mide— se escribe con un decimal. Baja
    hasta cero decimales, que es lo que hace falta a partir de diez mil
    segundos."""
    for decimales in (2, 1, 0):
        texto = f"{prefijo}{valor:.{decimales}f}"
        if len(texto) < ancho:
            return texto
    return texto


def _texto_de_porcentaje(valor, plantilla: str) -> str:
    """Una fracción de cero a uno escrita como porcentaje con la plantilla que
    le toque, o el texto de los números que todavía no hay."""
    if valor is None:
        return config.TEXTO_SIN_DATO
    return plantilla.format(acierto=100.0 * valor)


def _texto_aprendio(fila: dict) -> str:
    """Qué dice la columna "aprendió" de una red, que son tres cosas y no dos.

    Sin ninguna época no se afirma nada y va el texto de los números que todavía
    no hay, igual que la pérdida de prueba de la misma tabla: antes decía "no
    aprendió" desde antes de empezar, y eso se leía como un resultado de una
    corrida que no había corrido. Mientras la corrida avanza y la red no ha
    bajado del umbral dice "todavía no", porque le quedan épocas por delante.
    "No aprendió" es el veredicto, y solo cabe cuando la corrida terminó
    (D80).

    La época en que aprendió se conserva aunque la red la haya perdido después;
    lo que cambia es que lleva la marca de la recaída, porque "época 9" junto al
    80.7 % con que terminó se lee como que el 80.7 % cumple el umbral (D155)."""
    if fila["aprendio"] is not None:
        plantilla = (config.TEXTO_APRENDIO_RECAIDA if fila["recaida"]
                     else config.TEXTO_APRENDIO)
        return plantilla.format(epoca=fila["aprendio"])
    if fila["epocas"] == 0:
        return config.TEXTO_SIN_DATO
    return (config.TEXTO_NO_APRENDIO if fila["termino"]
            else config.TEXTO_TODAVIA_NO)


def _texto_mejor_red(mejor) -> str:
    """La línea de la mejor red del enjambre: su nombre y su cifra de prueba.

    En los paréntesis dice el acierto y no la entropía cruzada, igual que la
    tabla y las casillas, porque el acierto es la cifra del criterio de
    "aprendió" de ese problema y la que se compara con el umbral del 90 % que la
    gráfica dibuja (D154). Cuál es la mejor también lo decide esa cifra, en
    `app.contadores`: el mayor acierto en los paréntesis y la menor pérdida en
    los demás."""
    if mejor is None:
        return config.TEXTO_MEJOR_RED_SIN_DATO
    if orq.motor.problema == "parentesis":
        return config.TEXTO_MEJOR_RED_PARENTESIS.format(
            etiqueta=mejor["etiqueta"],
            acierto=100.0 * orq.metrica_de(mejor))
    if orq.motor.problema == "manchas":
        return config.TEXTO_MEJOR_RED_MANCHAS.format(
            etiqueta=mejor["etiqueta"], medida=orq.metrica_de(mejor))
    if orq.motor.problema == "texto":
        return config.TEXTO_MEJOR_RED_TEXTO.format(
            etiqueta=mejor["etiqueta"], bits=orq.metrica_de(mejor))
    return config.TEXTO_MEJOR_RED.format(etiqueta=mejor["etiqueta"],
                                         perdida=orq.metrica_de(mejor))


def sincronizar_panel4() -> None:
    """Reescribe los contadores y la tabla del resumen desde el motor, una vez
    por fotograma y con caché: si nada cambió, no llama a Dear PyGui."""
    if not dpg.does_item_exist("p4_rotulos"):
        return
    if orq.motor.enjambre is None:
        return

    rotulos, anchos = _columnas_del_problema()
    _escribir("p4_rotulos", _fila_de_columnas(rotulos, anchos),
              lambda v: dpg.set_value("p4_rotulos", v))

    cuenta = orq.contadores()
    _escribir("p4_contadores", config.TEXTO_CONTADORES.format(**{
        clave: cuenta[clave] for clave in
        ("aprendio", "divergio", "no_aprendio", "todavia_no")}),
        lambda v: dpg.set_value("p4_contadores", v))
    _escribir("p4_mejor", _texto_mejor_red(cuenta["mejor"]),
              lambda v: dpg.set_value("p4_mejor", v))

    filas = orq.resumen_redes()
    factores = _factores_por_paso()
    for numero, tag in enumerate(TAGS_FILA_PANEL4):
        hay = numero < len(filas)
        _escribir(f"show/{tag}", hay,
                  lambda v, t=tag: dpg.configure_item(t, show=v))
        if not hay:
            continue
        fila = filas[numero]
        seleccionada = numero == orq.motor.seleccionada
        factor = factores[numero][0] if numero < len(factores) else None
        _escribir(tag, _fila_panel4(fila, factor, seleccionada),
                  lambda v, t=tag: dpg.set_value(t, v))
        # El color de su red, y el rojo de la divergencia por encima: el rojo
        # no está en ninguna paleta, así que no le quita el sitio a nadie.
        # Todas las filas van a plena opacidad, también las que no son la
        # seleccionada: a esa la señala su marca delante (D121), y bajarle la
        # opacidad a las demás dejaba su texto por debajo del contraste que se
        # lee (D141).
        base = (config.COLOR_DIVERGENTE if fila["divergio"] else fila["color"])
        _escribir(f"color/{tag}", tuple(base),
                  lambda v, t=tag: dpg.configure_item(t, color=v))


# ── Redimensionado ───────────────────────────────────────────────────────────

def al_redimensionar(ancho: int, alto: int) -> None:
    """Reaplica las proporciones de los paneles al tamaño nuevo de la ventana.
    Se dispara muchas veces por segundo al arrastrar el borde, así que aquí no
    se dibuja nada: solo se reconfiguran los contenedores."""
    g = calcular_geometria(ancho, alto)
    dpg.configure_item(config.TAG_BARRA, width=ancho, height=config.BARRA_H)
    dpg.configure_item(config.TAG_PANEL1, width=g["ancho_izq"],
                       height=g["alto_sup"])
    dpg.configure_item(config.TAG_PANEL2, width=g["ancho_der"],
                       height=g["alto_sup"])
    dpg.configure_item(config.TAG_PANEL3, width=g["ancho_izq"],
                       height=g["alto_inf"])
    dpg.configure_item(config.TAG_PANEL4, width=g["ancho_der"],
                       height=g["alto_inf"])
    dpg.configure_item("cw_aviso", width=g["ancho_der"] - 20)
    # Dónde parte la línea que caracteriza la muestra. No usa el ajuste de Dear
    # PyGui, que corta por donde le toca el píxel: se parte entre sus partes, y
    # lo que cambia aquí es el ancho con que se parte. Se pone aquí y no al
    # construirla porque depende del ancho de la ventana, y ese ancho cambia
    # mientras el programa corre. El ancho de la ventana se guarda por lo mismo:
    # lo necesitan los espaciadores que empujan a la derecha la notación de la
    # base, el dispositivo y el logo.
    global _ancho_ventana, _ancho_texto_muestra
    _ancho_ventana = ancho
    _ancho_texto_muestra = g["ancho_izq"] - config.MARGEN_TEXTO_PANEL
