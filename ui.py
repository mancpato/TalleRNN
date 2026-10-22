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

# Cuántos píxeles de ancho tiene la línea que resume la corrida para repartirse
# en renglones. Lo fija `al_redimensionar`, que es quien conoce el tamaño de la
# ventana, y nace en cero porque esa función corre al construirla.
_ancho_texto_estado = 0


# ── Geometría ────────────────────────────────────────────────────────────────

def calcular_geometria(ancho: int, alto: int) -> dict:
    """Las dimensiones de los cuatro paneles para un tamaño de ventana dado.
    Función pura: no toca Dear PyGui.

    Del alto de la ventana se descuentan dos bandas fijas, la barra global y la
    fila de módulos, y lo que queda se reparte entre las dos filas de paneles.
    Esas dos bandas son alto que los cuatro paneles dejan de tener: aquí se
    reparte todo lo que sobra y no hay holgura de la que tirar."""
    alto_disponible = alto - config.BARRA_H - config.ALTO_MODULOS - 2
    ancho_izquierda = int(ancho * config.PROP_HORIZONTAL)
    alto_superior = int(alto_disponible * config.PROP_VERTICAL)
    return {
        "ancho_izq": ancho_izquierda,
        "ancho_der": ancho - ancho_izquierda,
        "alto_sup": alto_superior,
        "alto_inf": alto_disponible - alto_superior,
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
    """La barra global: el selector de problema, la perilla, la semilla con su
    dado y el texto de las arquitecturas del enjambre.

    Se construye una vez y vive toda la sesión; ni esta barra ni la fila de
    módulos se rehacen nunca. El motivo es un fallo mudo: un control reconstruido
    nace con su valor por omisión mientras la caché de lo pintado sigue creyendo
    haber pintado el anterior, así que la sincronización se salta la escritura y
    la interfaz queda desfasada sin error y sin nada que mirar.

    Los valores de los controles son los reales, leídos del motor, y no valores
    de adorno. Hoy coincidirían con los de `config` y dejarían de coincidir en
    cuanto alguien cambie una constante por omisión."""
    with dpg.child_window(tag=config.TAG_BARRA, width=ancho,
                          height=config.BARRA_H, border=True,
                          no_scrollbar=True):
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=16)
            with dpg.group():
                # Centrado vertical dentro de una barra de 60 px: sin esto los
                # controles se pegan al borde de arriba.
                dpg.add_spacer(height=(config.BARRA_H - 24) // 2)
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
                    dpg.add_spacer(width=16)
                    # Nace vacío: las arquitecturas se leen del enjambre, que
                    # todavía no existe cuando se construye la ventana. Lo
                    # rellena la sincronización en cuanto está cargado.
                    dpg.add_text("", tag="txt_arquitecturas",
                                 color=config.COLOR_ATENUADO)
                    dpg.add_spacer(width=16)
                    # Qué dispositivo se está usando. El alumno tiene que poder
                    # saberlo sin mirar la consola: en la GPU la corrida no se
                    # repite dígito a dígito (D50).
                    dpg.add_text(orq.texto_dispositivo(),
                                 tag="txt_dispositivo",
                                 color=config.COLOR_ATENUADO)


def construir_fila_modulos() -> None:
    """La fila de los botones de módulo y, a su derecha, el botón principal.

    El botón va aquí y no en un panel porque mientras el panel de abajo a la
    izquierda sea de inspección los controles de la corrida no tienen panel
    propio; vuelven al panel 3 con la disposición nueva (spec §8.1).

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
        dpg.add_spacer(width=24)
        dpg.add_button(tag="btn_principal",
                       label=estados.ETIQUETA_BOTON[estados.app.estado],
                       width=config.ANCHO_BOTON_PRINCIPAL,
                       height=config.ALTO_MODULOS - 4,
                       callback=cb_boton_principal)
        dpg.add_spacer(width=6)
        # Visible solo cuando la corrida está detenida a medias, y nace oculto.
        # Sin él, detener encierra al alumno: la perilla, el módulo, la semilla
        # y las casillas solo se tocan en reposo, y desde detenido lo único que
        # ofrece el botón principal es continuar, así que para cambiar de
        # corrida habría que esperar a que se agoten las épocas. Cuando la
        # corrida termina no hace falta, porque ahí el botón principal ya es
        # Reiniciar y hace esto mismo (D31).
        dpg.add_button(tag="btn_reiniciar", label="Reiniciar", width=100,
                       height=config.ALTO_MODULOS - 4, show=False,
                       callback=cb_boton_reiniciar)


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
    _escribir("txt_arquitecturas", orq.texto_arquitecturas(),
              lambda v: dpg.set_value("txt_arquitecturas", v))
    _escribir("txt_dispositivo", orq.texto_dispositivo(),
              lambda v: dpg.set_value("txt_dispositivo", v))


def _sincronizar_modulos() -> None:
    """Los botones de módulo: apagados fuera del reposo, y el activo con su
    color propio."""
    en_reposo = estados.en_reposo()
    for clave in config.MODULOS:
        tag = f"btn_modulo_{clave}"
        _escribir(f"enabled/{tag}", en_reposo,
                  lambda v, t=tag: dpg.configure_item(t, enabled=v))
    _escribir("modulo_activo", orq.motor.modulo, _pintar_modulo_activo)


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


def sincronizar_estado() -> None:
    """La línea de texto del panel de curvas: la época y la pérdida de prueba de
    cada red, repartida en renglones que no parten ningún número."""
    _escribir("txt_estado",
              "\n".join(visual.partir_en_renglones(
                  orq.partes_del_estado(), config.SEPARADOR_PARTES,
                  _ancho_texto_estado, config.ANCHO_CHAR_ROTULO)),
              lambda v: dpg.set_value("txt_estado", v))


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

_clave_panel2 = None       # la clave con que se pintó, o None
_medida_panel2 = None      # (ancho, alto) con que se pintó


def construir_panel2() -> None:
    """Monta, dentro del panel de las curvas y debajo de su cabecera, la línea
    de estado y la lista de dibujo.

    La línea de estado va aquí arriba y no en otro panel: dice la época y la
    pérdida de cada red con sus cifras exactas, que es lo que la gráfica no
    puede decir, y deja la época a la vista aunque todavía no haya curvas.

    La lista de dibujo se crea una sola vez, con un tamaño de un píxel que el
    sincronizador corrige en el primer fotograma, y no se destruye nunca. Es la
    lección de TalleCNN: lo que se destruye y se recrea con el mismo nombre es
    lo que acaba lanzando "Alias already exists" o colocado en el sitio
    equivocado. Lo que se vacía y se vuelve a llenar es su contenido."""
    with dpg.group(parent=config.TAG_PANEL2):
        dpg.add_spacer(height=4)
        # El espaciador de la izquierda no es adorno: sin él la primera letra
        # de la línea queda sobre el borde del panel, que es lo que Miguel vio
        # en pantalla. El título del panel se separa con un espacio dentro de su
        # propia cadena; aquí la cadena viene del motor y la separación tiene
        # que estar en la disposición.
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=8)
            # Sin `wrap`: la línea llega ya repartida en renglones por
            # `visual.partir_en_renglones`, que solo corta entre dos partes.
            # El ajuste de Dear PyGui cortaba por donde le tocaba el píxel y
            # partía la pérdida de la última red en dos.
            dpg.add_text("", tag="txt_estado", wrap=-1,
                         color=config.COLOR_TEXTO)
    dpg.add_drawlist(width=1, height=1, tag=TAG_DIBUJO_PANEL2,
                     parent=config.TAG_PANEL2)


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
    - cuál es la red seleccionada, que va con la curva más gruesa."""
    return (estados.app.token_visual,
            tuple(len(s) for s in orq.motor.series),
            tuple(sorted((i, e) for i, (e, _) in orq.motor.divergencias.items())),
            orq.motor.epocas_max,
            orq.motor.seleccionada)


def sincronizar_panel2() -> None:
    """Redimensiona y repinta el panel de curvas, una vez por fotograma. Si no
    cambió ni la medida ni la clave, no llama a Dear PyGui.

    Redibuja la lista entera cuando algo cambia, y no por partes: son dos
    gráficas con una curva por red y unos cientos de guiones, y solo cuando hay
    una época nueva o la ventana cambia de tamaño. Es lo que evita tener que
    vigilar que los ejes y las curvas no se separen."""
    global _clave_panel2, _medida_panel2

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

    try:
        area_perdida, area_gradiente = visual.dos_areas(ancho, alto)
    except RuntimeError as e:
        print(f"[panel2] no se puede dibujar: {e}")
        return
    _dibujar_panel2(area_perdida, area_gradiente)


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
           etiqueta_y, parent) -> None:
    """El fondo, la rejilla, los dos ejes y sus etiquetas. Lo comparten todas
    las gráficas, que solo difieren en dónde caen las marcas del eje vertical y
    en cómo se rotulan.

    Las marcas llegan ya calculadas porque no se eligen igual en las dos
    escalas: en lineal se reparten por igual, y en logarítmica caen en la serie
    1, 2, 5 por década, que es la que da números que se leen."""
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
    for epoca in marcas_x:
        texto = str(epoca)
        x, _ = visual.punto_a_pixel(epoca, suelo, area, rango_x, suelo, techo)
        _texto(x - len(texto) * ancho_char / 2, area.y1 + sep, texto,
               config.COLOR_ATENUADO, parent)


def _recta(area, valor: float, rango_x: int, suelo: float, techo: float,
           color, parent) -> None:
    """Una recta horizontal de referencia, punteada y a lo ancho del área, sin
    rótulo: su nombre va en la banda de leyendas de encima, porque dentro del
    área las curvas lo tapaban.

    Si el valor cae fuera de la banda visible no se dibuja: una línea pegada al
    borde se confundiría con el eje."""
    if not (suelo <= valor <= techo):
        return
    _, y = visual.punto_a_pixel(0, valor, area, rango_x, suelo, techo)
    for inicio, fin in visual.trocear_en_guiones(
            [(area.x0, y), (area.x1, y)], config.LARGO_GUION,
            config.HUECO_GUION):
        dpg.draw_line(inicio, fin, color=color, parent=parent)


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
           parent, color_cero=None, fila_marca: int = 0,
           grosor: float = None) -> None:
    """La curva de una red, recortada contra la banda visible, con una marca
    triangular en el borde en cada punto cuyo valor se sale: apuntando arriba
    los que se pasan del techo y abajo los que no llegan al suelo.

    La marca existe porque los dos ejes tienen el suyo fijo por fuera de los
    datos: el de la pérdida va de cero a un poco más de la línea base (D37) y
    el de la señal de error tiene el piso del color del mapa (D43). Sin ella,
    una pérdida que explota o una señal de error que se desvanece por debajo del
    piso desaparecerían del dibujo, o —peor— se quedarían aplastadas contra el
    borde como una línea plana que se lee como un valor constante que nadie
    midió.

    `color_cero` es el color de la marca de un valor que es menos infinito, que
    es lo que `visual.a_escala_log_sin_piso` devuelve para un cero exacto. La
    pasa el panel del gradiente con el rosa del mapa, para que el paso donde
    g_t vale cero se marque igual en la curva y en el mapa (D41, D79); donde no
    se pasa, un cero se marca con el color de su red como cualquier otro valor
    que se sale.

    `fila_marca` es en qué renglón del borde inferior van las marcas de esta
    curva: el cero pegado al borde, el uno justo encima, y así. Varias redes se
    salen por abajo en los mismos pasos muy a menudo —con T=200 en la época 3,
    la RNN simple en los pasos 1 a 153 y la LSTM en los 1 a 51— y la que se
    dibuja después tapaba entera a la anterior, rosa del cero exacto incluido.
    Un renglón por red las deja todas a la vista (D84). Arriba no hace falta:
    ahí lo que se sale es una pérdida que explota, que le pasa a una red y no a
    todas.

    `grosor` es con qué grosor va la línea; sin él, el de una curva corriente.
    La curva de la red seleccionada va más gruesa (spec §8.4).

    Un tramo de un solo punto se dibuja como un círculo: una polilínea de un
    punto no dibuja nada, y la primera época es la que el alumno mira antes que
    ninguna."""
    for tramo in visual.recortar_por_banda(puntos, suelo, techo):
        pixeles = [visual.punto_a_pixel(e, v, area, rango_x, suelo, techo)
                   for e, v in tramo]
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
        x, _ = visual.punto_a_pixel(epoca, suelo, area, rango_x, suelo, techo)
        if math.isfinite(valor) and valor > techo:
            dpg.draw_triangle((x, area.y0), (x - lado, area.y0 + lado),
                              (x + lado, area.y0 + lado), color=color,
                              fill=color, parent=parent)
        elif valor < suelo:
            de_cero = color_cero is not None and valor == -math.inf
            relleno = color_cero if de_cero else color
            base = area.y1 - fila_marca * lado
            dpg.draw_triangle((x, base), (x - lado, base - lado),
                              (x + lado, base - lado), color=relleno,
                              fill=relleno, parent=parent)


def _banda_leyenda(x, y, entradas, parent) -> float:
    """Una fila de leyenda: por cada entrada, un trazo de muestra y su texto, en
    el color que se le diga. Devuelve la x en que acaba, para poner otra cosa
    detrás.

    Cada entrada es (texto, color, punteado). El trazo se dibuja punteado cuando
    lo que representa es una recta de referencia y continuo cuando es la curva
    de una red, para que el trazo de la leyenda y lo que hay en la gráfica se
    reconozcan entre sí."""
    largo_trazo = 16
    for entrada in entradas:
        texto, color, punteado = entrada[:3]
        # El cuarto campo, si viene, es el color del trazo cuando no es el del
        # texto. Pasa con una red que divergió: su nombre va en rojo, como en
        # todos los paneles, pero su curva sigue siendo de su color (D35) y la
        # muestra de la leyenda tiene que ser reconocible en la gráfica.
        color_trazo = entrada[3] if len(entrada) > 3 else color
        medio = y + config.ALTO_LINEA_ROTULO / 2 - 1
        if punteado:
            for inicio, fin in visual.trocear_en_guiones(
                    [(x, medio), (x + largo_trazo, medio)], 4.0, 3.0):
                dpg.draw_line(inicio, fin, color=color_trazo, parent=parent)
        else:
            dpg.draw_line((x, medio), (x + largo_trazo, medio),
                          color=color_trazo,
                          thickness=config.GROSOR_CURVA, parent=parent)
        x += largo_trazo + 5
        _texto(x, y, texto, color, parent)
        x += len(texto) * config.ANCHO_CHAR_ROTULO + 18
    return x


def _dibujar_panel2(area_perdida, area_gradiente) -> None:
    """Dibuja las dos gráficas del panel de curvas con lo que haya en el motor.

    La escala vertical de la pérdida es lineal y fija, de cero a un poco más de
    la línea base del problema, y las dos cosas son decisiones. Lineal porque en
    logarítmica las dos rectas de la suma —1/6 y 1/6 - 1/(3T), que con T=10
    valen 0.1667 y 0.1333— quedan a una décima de década y no se distinguen, y
    la lección del panel es la meseta en esas rectas y el despegue (D34). Fija
    porque un eje que sigue a las curvas convierte el ruido en oscilación cuando
    ninguna red baja (D37). La del gradiente sí es logarítmica y sí sigue a las
    curvas: ahí el recorrido es de varios órdenes de magnitud y no hay ninguna
    referencia que fije el techo."""
    dl = TAG_DIBUJO_PANEL2
    rango_x = orq.motor.epocas_max
    divergidas = set(orq.motor.divergencias)
    alto_linea = config.ALTO_LINEA_ROTULO

    # La época sale del campo que trae cada registro y nunca de su posición en
    # la lista: una red que divergió tiene la lista más corta, y usar la
    # posición le desplazaría la curva.
    series_perdida = [[(c["epoca"], c["perdida_prueba"]) for c in serie]
                      for serie in orq.motor.series]
    series_gradiente = [[(c["epoca"], visual.a_escala_log(c["norma_gradiente"]))
                         for c in serie]
                        for serie in orq.motor.series]

    # ── Arriba: la pérdida de prueba ─────────────────────────────────────────
    referencias = orq.motor.referencias
    suelo = 0.0
    techo = visual.techo_perdida(orq.motor.linea_base)
    _marco(area_perdida, rango_x, suelo, techo,
           visual.marcas_eje_y_lineal(suelo, techo),
           lambda v: visual.etiqueta_eje_y(
               v, (techo - suelo) / config.DIVISIONES_REJILLA_PANEL2),
           dl)
    for valor, _ in referencias:
        _recta(area_perdida, valor, rango_x, suelo, techo,
               config.COLOR_REFERENCIA, dl)
    for indice in sorted(divergidas):
        epoca, _ = orq.motor.divergencias[indice]
        _marca_divergencia(area_perdida, epoca, rango_x, suelo, techo, dl)
    for indice, puntos in enumerate(series_perdida):
        _curva(area_perdida, puntos, rango_x, suelo, techo,
               orq.motor.colores[indice], dl, grosor=_grosor_de(indice))

    # La banda de leyendas, encima del área y no dentro: el título y las redes
    # en la primera fila, las rectas de referencia en la segunda. Dentro las
    # tapaban las curvas, que es lo que Miguel vio en pantalla (D38).
    fila1 = area_perdida.y0 - 3 * alto_linea - 2
    fila2 = area_perdida.y0 - 2 * alto_linea - 1
    _texto(area_perdida.x0, fila1, config.TITULO_GRAFICA_PERDIDA,
           config.COLOR_ATENUADO, dl)
    redes = [(etiqueta,
              config.COLOR_DIVERGENTE if i in divergidas
              else orq.motor.colores[i],
              False, orq.motor.colores[i])
             for i, etiqueta in enumerate(orq.motor.etiquetas)]
    if divergidas:
        redes.append((config.TEXTO_DIVERGIO, config.COLOR_DIVERGENTE, True))
    ancho_redes = sum(len(e[0]) * config.ANCHO_CHAR_ROTULO + 39
                      for e in redes)
    _banda_leyenda(max(area_perdida.x0 + 150, area_perdida.x1 - ancho_redes),
                   fila1, redes, dl)
    # Una fila por recta y no las dos en la misma: juntas no caben en el ancho
    # del panel y la segunda se cortaba por la derecha, que es lo que Miguel
    # vio en pantalla ("sumar todo sin mirar las ma").
    for numero, (valor, rotulo) in enumerate(referencias):
        if not rotulo:
            continue
        _banda_leyenda(area_perdida.x0, fila2 + numero * alto_linea,
                       [(f"{valor:.4f} {rotulo}", config.COLOR_REFERENCIA,
                         True)], dl)

    if not any(series_perdida):
        texto = config.TEXTO_PANEL2_SIN_DATOS
        _texto((area_perdida.x0 + area_perdida.x1) / 2
               - len(texto) * config.ANCHO_CHAR_ROTULO / 2,
               (area_perdida.y0 + area_perdida.y1) / 2 - alto_linea / 2,
               texto, config.COLOR_ATENUADO, dl)

    # ── Abajo: la norma del gradiente ────────────────────────────────────────
    # Sin recta de referencia: el entorno no recorta el gradiente en ningún
    # módulo (spec §3.2), así que no hay ningún umbral que marcar. El eje
    # incluye los valores finitos de una red que divergió, porque el gradiente
    # creciendo hasta reventar es justo lo que hay que ver y la escala es
    # logarítmica, así que un valor grande no aplasta a las otras curvas (D77).
    suelo_g, techo_g = visual.rango_vertical(series_gradiente,
                                             suelo_minimo=None)
    _marco(area_gradiente, rango_x, suelo_g, techo_g,
           visual.marcas_eje_y_log(suelo_g, techo_g,
                                   area_gradiente.y1 - area_gradiente.y0,
                                   alto_linea),
           visual.etiqueta_eje_y_log, dl)
    for indice in sorted(divergidas):
        epoca, _ = orq.motor.divergencias[indice]
        _marca_divergencia(area_gradiente, epoca, rango_x, suelo_g, techo_g, dl)
    for indice, puntos in enumerate(series_gradiente):
        _curva(area_gradiente, puntos, rango_x, suelo_g, techo_g,
               orq.motor.colores[indice], dl, grosor=_grosor_de(indice))

    _texto(area_gradiente.x0, area_gradiente.y0 - 2 * alto_linea - 1,
           config.TITULO_GRAFICA_GRADIENTE, config.COLOR_ATENUADO, dl)

# ── El panel 1, arriba: los mapas y la señal de error ────────────────────────
# Un mapa de calor por red, uno encima de otro con el eje de los pasos alineado,
# y debajo una gráfica con g_t de la época actual de todas (spec §6.2, §6.3).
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

    alto_mapas = int(total * config.PROP_MAPAS_Y_SENAL)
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
    primera, ultima = areas[0], areas[-1]

    filas_por_red = [_filas_de(indice, _estado_mirado)
                     for indice in range(len(areas))]

    # La banda de encima: qué se está mirando y qué significa el color.
    _texto(primera.x0, primera.y0 - 2 * alto_linea - 2,
           config.TITULO_MAPAS.format(
               estado=config.ETIQUETAS_ESTADO[_estado_mirado]),
           config.COLOR_ATENUADO, dl)
    _leyenda_color(primera, dl)

    for indice, (area, filas) in enumerate(zip(areas, filas_por_red)):
        _dibujar_un_mapa(area, indice, filas, dl)
        etiqueta = orq.motor.etiquetas[indice]
        color = (config.COLOR_DIVERGENTE if indice in orq.motor.divergencias
                 else orq.motor.colores[indice])
        _texto(area.x0, area.y0 - alto_linea - 1, etiqueta, color, dl)

    # El eje de los pasos va una sola vez, bajo el mapa de abajo: todos los
    # mapas comparten las columnas, así que repetirlo sería decir lo mismo
    # varias veces y robar alto a los de arriba.
    for paso in visual.marcas_eje_x(pasos):
        if paso == 0:
            continue
        x = ultima.x0 + (paso - 0.5) / pasos * (ultima.x1 - ultima.x0)
        texto = str(paso)
        _texto(x - len(texto) * config.ANCHO_CHAR_ROTULO / 2,
               ultima.y1 + config.SEPARACION_ETIQUETA_EJE, texto,
               config.COLOR_ATENUADO, dl)

    # ── La gráfica de g_t de la época actual ─────────────────────────────────
    epoca = max(orq.motor.filas_sonda, default=0)
    series, epocas = [], []
    for filas in filas_por_red:
        fila = filas[epoca] if epoca < len(filas) else None
        suya = epoca
        if fila is None:
            # Si la época actual no tiene fila —la red divergió ahí— se dibuja
            # la última que tenga, que es su último estado sano. Cuál es se
            # guarda, porque el rótulo de esa curva tiene que decirlo: con una
            # red divergida las curvas son de épocas distintas (D78).
            for anterior in range(epoca, -1, -1):
                if filas[anterior] is not None:
                    fila, suya = filas[anterior], anterior
                    break
        series.append(fila)
        epocas.append(suya)

    # Todos los pasos entran, también los que valen cero y los que caen por
    # debajo del piso del mapa, y el logaritmo va sin aplastar contra ningún
    # piso. Antes los ceros se descartaban y los pequeños se aplastaban, así que
    # la curva corría pegada al piso en lugar de salirse de él: con T=100 en la
    # época 21, la de la RNN simple del paso 1 al 42, que se lee como un valor
    # constante que nadie midió. Lo que se sale por abajo lo marca `_curva` en
    # el borde (D84).
    puntos = [[(t + 1, visual.a_escala_log_sin_piso(v))
               for t, v in enumerate(fila)] if fila else []
              for fila in series]
    # El piso del eje es el del color del mapa (D43), así que la curva y el mapa
    # dicen lo mismo en la misma escala. El rango se calcula sobre lo que queda
    # dentro y no sobre todo: con los valores de fuera, el margen del techo
    # salía proporcional a un recorrido que no se dibuja y dejaba vacía la parte
    # de arriba de la gráfica.
    visibles = [[(paso, valor) for paso, valor in serie
                 if valor >= config.PISO_MAPA_GRADIENTE]
                for serie in puntos]
    suelo, techo = visual.rango_vertical(
        visibles, suelo_minimo=config.PISO_MAPA_GRADIENTE)
    _marco(area_gt, pasos, suelo, techo,
           visual.marcas_eje_y_log(suelo, techo, area_gt.y1 - area_gt.y0,
                                   alto_linea),
           visual.etiqueta_eje_y_log, dl)
    for indice, p in enumerate(puntos):
        _curva(area_gt, p, pasos, suelo, techo, orq.motor.colores[indice], dl,
               color_cero=config.COLOR_CERO_EXACTO, fila_marca=indice,
               grosor=_grosor_de(indice))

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
        entradas.append((config.TEXTO_FACTOR_PASO.format(
            red=orq.motor.etiquetas[indice], epoca=epocas[indice],
            factor=factor, inicio=inicio, fin=fin),
            config.COLOR_DIVERGENTE if indice in orq.motor.divergencias
            else color, False, color))
    # Una leyenda por renglón y no varias en el mismo: juntas se leían como una
    # sola cadena, "(t=1 a 100)×1.00", y el factor de cada red es lo que hay
    # que comparar entre ellas. Caben las cuatro filas que la geometría reserva,
    # que son las cuatro redes para las que el panel se diseña; con más, las que
    # no caben se quedan fuera antes que taparse unas a otras.
    visibles_leyenda = entradas[:config.FILAS_FACTOR_PANEL1]
    for numero, entrada in enumerate(visibles_leyenda):
        _banda_leyenda(area_gt.x0,
                       area_gt.y0 - (len(visibles_leyenda) - numero)
                       * alto_linea - 1,
                       [entrada], dl)
    # El título, encima de todos los factores: la geometría reserva una fila
    # más que factores haya, y ésta es la de arriba.
    _texto(area_gt.x0,
           area_gt.y0 - (len(visibles_leyenda) + 1) * alto_linea - 1,
           config.TITULO_GRAFICA_GT, config.COLOR_ATENUADO, dl)

    if not any(series):
        texto = config.TEXTO_SIN_FILAS
        _texto((area_gt.x0 + area_gt.x1) / 2
               - len(texto) * config.ANCHO_CHAR_ROTULO / 2,
               (area_gt.y0 + area_gt.y1) / 2 - alto_linea / 2, texto,
               config.COLOR_ATENUADO, dl)


def _grosor_de(indice: int) -> float:
    """El grosor con que se dibuja la curva de una red: la seleccionada va más
    gruesa, en éste y en el panel de curvas (spec §8.4)."""
    return (config.GROSOR_CURVA_SELECCIONADA
            if indice == orq.motor.seleccionada else config.GROSOR_CURVA)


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
        dpg.add_combo(list(config.ETIQUETAS_VISTA.values()),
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
    dpg.add_drawlist(width=1, height=1, tag=TAG_DIBUJO_VISTAS,
                     parent=config.TAG_PANEL1)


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
    global _clave_vistas, _medida_vistas

    if not dpg.does_item_exist(TAG_DIBUJO_VISTAS):
        return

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

    medida = _medir_panel1(len(orq.motor.etiquetas))
    clave = _clave_de_las_vistas()
    if medida is None:
        return
    ancho, _, alto = medida
    if (ancho, alto) == _medida_vistas and clave == _clave_vistas:
        return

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

    try:
        if _vista == config.VISTA_COMPUERTAS:
            areas = visual.dos_areas_apiladas(ancho, alto)
        else:
            areas = (visual.area_de_vista(ancho, alto),)
    except RuntimeError as e:
        print(f"[vistas] no se puede dibujar: {e}")
        return
    if _vista == config.VISTA_MATRIZ:
        _dibujar_vista_matriz(areas[0], ancho)
    elif _vista == config.VISTA_ESTADO:
        _dibujar_vista_estado(areas[0], ancho)
    else:
        _dibujar_vista_compuertas(areas[0], areas[1], ancho)


def _eje_de_pasos(area, pasos: int, marcas, parent) -> None:
    """El eje de los pasos de una vista: unas pocas marcas numeradas debajo y un
    triángulo bajo cada posición marcada de la muestra.

    Las marcas numeradas son las que caben rotuladas en el ancho del área, no
    una cada tantos pasos: con T=100 en un área estrecha, una cada diez salían
    pegadas y se leían como un solo número.

    El triángulo de una marca en el primer paso o en el último se sale un poco
    del área, y se deja: ahí hay margen y no hay nada que tapar, mientras
    moverlo hacia dentro lo pondría bajo una columna que no es la suya."""
    if pasos < 1:
        return
    lado = (area.x1 - area.x0) / pasos
    for marca in marcas:
        x = area.x0 + (marca + 0.5) * lado
        alto = config.LADO_MARCA_FUERA
        dpg.draw_triangle((x, area.y1 + 1), (x - alto, area.y1 + 1 + alto),
                          (x + alto, area.y1 + 1 + alto),
                          color=config.COLOR_DIVERGENTE,
                          fill=config.COLOR_DIVERGENTE, parent=parent)
    for paso in visual.marcas_que_caben(pasos, area.x1 - area.x0,
                                        config.ANCHO_CHAR_ROTULO):
        texto = str(paso)
        x = area.x0 + (paso - 0.5) * lado
        _texto(x - len(texto) * config.ANCHO_CHAR_ROTULO / 2,
               area.y1 + config.SEPARACION_ETIQUETA_EJE + 6, texto,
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
    _texto(area.x0, area.y1 + config.SEPARACION_ETIQUETA_EJE + 6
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

    filas = None
    if resultado.matrices is not None:
        # Si la red no tiene el estado que se mira —la celda solo existe en la
        # LSTM— se dibuja el oculto, que es lo único que tiene.
        filas = (resultado.matrices.get(_estado_mirado)
                 or resultado.matrices.get("h"))

    _texto(area.x0, area.y0 - 2 * alto_linea - 2,
           config.TITULO_VISTA_MATRIZ.format(
               estado=config.ETIQUETAS_ESTADO[_estado_mirado]),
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

    filas = detalle.estado.get(_estado_mirado) or detalle.estado.get("h")
    # El rango es común a todas las redes, para que un color signifique lo mismo
    # en todas; simétrico, porque el blanco de la paleta está en el cero; y fijo
    # durante la corrida, para que lo sea también entre dos épocas. El tope de
    # cada estado y lo que satura con él están en `config` (D70).
    tope = config.TOPE_ESTADO[_estado_mirado]
    minimo, maximo = -tope, tope

    _texto(area.x0, area.y0 - 2 * alto_linea - 2,
           config.TITULO_VISTA_ESTADO.format(
               estado=config.ETIQUETAS_ESTADO[_estado_mirado]),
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
    texto el que tiene que explicar el hueco."""
    dl = TAG_DIBUJO_VISTAS
    if not orq.hay_vista_de_espectro():
        _texto(config.MARGEN_IZQ_ESPECTRO, config.MARGEN_SUP_ESPECTRO,
               config.TEXTO_VISTA_SIN_MATRIZ_UNICA.format(
                   etiqueta=orq.etiqueta_seleccionada()),
               config.COLOR_ATENUADO, dl)
        return

    fila = orq.espectro_para_dibujar()
    if fila is None or (fila["actual"] is None and fila["inicial"] is None):
        _texto(config.MARGEN_IZQ_ESPECTRO, config.MARGEN_SUP_ESPECTRO,
               config.TEXTO_VISTA_SIN_ESPECTRO, config.COLOR_ATENUADO, dl)
        return

    color = orq.motor.colores[orq.motor.seleccionada]
    try:
        area_cero, area_actual = visual.dos_planos_lado_a_lado(ancho, alto)
    except RuntimeError as e:
        print(f"[vistas] sin los dos planos: {e}")
        _texto(config.MARGEN_IZQ_ESPECTRO, config.MARGEN_SUP_ESPECTRO,
               config.TEXTO_VISTA_SIN_SITIO, config.COLOR_ATENUADO, dl)
        _columna_del_espectro(fila, color, config.MARGEN_IZQ_ESPECTRO,
                              config.MARGEN_SUP_ESPECTRO
                              + config.ALTO_LINEA_ROTULO, dl)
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
    """Monta la tabla del resumen. Debajo de ella solo queda la zona de avisos,
    que `construir_ventana_raiz` añade después."""
    with dpg.group(parent=config.TAG_PANEL4, tag=TAG_TABLA_PANEL4):
        dpg.add_spacer(height=4)
        with dpg.group(horizontal=True):
            dpg.add_spacer(width=8)
            dpg.add_text(_fila_de_columnas(config.ROTULOS_TABLA_PANEL4),
                         tag="p4_rotulos", color=config.COLOR_ATENUADO)
        for tag in TAGS_FILA_PANEL4:
            with dpg.group(horizontal=True):
                dpg.add_spacer(width=8)
                dpg.add_text("", tag=tag, show=False,
                             color=config.COLOR_TEXTO)


def _fila_de_columnas(campos) -> str:
    """Una fila de la tabla, con cada campo rellenado al ancho de su columna.

    El primero se alinea a la izquierda, que es el nombre de la red, y los demás
    a la derecha, que es donde se leen los números unos debajo de otros. Un
    campo más largo que su columna se corta: desbordarla correría todo lo que va
    detrás y la tabla dejaría de estar alineada, que es lo único que esta fila
    tiene que conseguir."""
    anchos = config.ANCHOS_TABLA_PANEL4
    partes = []
    for numero, (texto, ancho) in enumerate(zip(campos, anchos)):
        recortado = str(texto)[:ancho]
        partes.append(recortado.ljust(ancho) if numero == 0
                      else recortado.rjust(ancho))
    return "".join(partes)


def _fila_panel4(fila: dict) -> str:
    """Las cifras de una red, en una sola fila ya alineada.

    Una red divergente no da pérdida ni época de aprendizaje: son los de unos
    pesos que explotaron, y ponerlos al lado de los de las otras invita a
    compararlos como si significaran algo."""
    if fila["divergio"]:
        perdida, aprendio = config.TEXTO_DIVERGIO, config.TEXTO_SIN_DATO
    else:
        perdida = (config.TEXTO_SIN_DATO if fila["perdida"] is None
                   else f"{fila['perdida']:.4f}")
        aprendio = _texto_aprendio(fila)
    tiempo = (config.TEXTO_SIN_DATO if fila["tiempo"] is None
              else f"{fila['tiempo']:.2f}")
    return _fila_de_columnas((fila["etiqueta"], perdida, aprendio,
                              f"{fila['parametros']:,}", tiempo))


def _texto_aprendio(fila: dict) -> str:
    """Qué dice la columna "aprendió" de una red, que son tres cosas y no dos.

    Sin ninguna época no se afirma nada y va el texto de los números que todavía
    no hay, igual que la pérdida de prueba de la misma tabla: antes decía "no
    aprendió" desde antes de empezar, y eso se leía como un resultado de una
    corrida que no había corrido. Mientras la corrida avanza y la red no ha
    bajado del umbral dice "todavía no", porque le quedan épocas por delante.
    "No aprendió" es el veredicto, y solo cabe cuando la corrida terminó
    (D80)."""
    if fila["aprendio"] is not None:
        return config.TEXTO_APRENDIO.format(epoca=fila["aprendio"])
    if fila["epocas"] == 0:
        return config.TEXTO_SIN_DATO
    return (config.TEXTO_NO_APRENDIO if fila["termino"]
            else config.TEXTO_TODAVIA_NO)


def sincronizar_panel4() -> None:
    """Reescribe el resumen desde el motor, una vez por fotograma y con caché:
    si nada cambió, no llama a Dear PyGui."""
    if not dpg.does_item_exist("p4_rotulos"):
        return
    if orq.motor.enjambre is None:
        return

    filas = orq.resumen_redes()
    for numero, tag in enumerate(TAGS_FILA_PANEL4):
        hay = numero < len(filas)
        _escribir(f"show/{tag}", hay,
                  lambda v, t=tag: dpg.configure_item(t, show=v))
        if not hay:
            continue
        fila = filas[numero]
        _escribir(tag, _fila_panel4(fila),
                  lambda v, t=tag: dpg.set_value(t, v))
        # El color de su red, y el rojo de la divergencia por encima: el rojo
        # no está en ninguna paleta, así que no le quita el sitio a nadie.
        _escribir(f"color/{tag}",
                  config.COLOR_DIVERGENTE if fila["divergio"]
                  else fila["color"],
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
    # Dónde parte cada línea que se ajusta al ancho de su panel. Ninguna de las
    # dos usa el ajuste de Dear PyGui, que corta por donde le toca el píxel:
    # las dos se parten entre sus partes, y lo que cambia aquí es el ancho con
    # que se parten. Se pone aquí y no al construirlas porque depende del ancho
    # de la ventana, y ese ancho cambia mientras el programa corre.
    global _ancho_texto_estado, _ancho_texto_muestra
    _ancho_texto_estado = g["ancho_der"] - config.MARGEN_TEXTO_PANEL
    _ancho_texto_muestra = g["ancho_izq"] - config.MARGEN_TEXTO_PANEL
