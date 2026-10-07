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
TalleCNN)—, y aquí hace falta que los tres se vean apagados mientras el par
entrena. Un botón deshabilitado cumple las dos cosas por construcción.

Y por qué apagarlos no es la barrera. Dear PyGui no bloquea la interacción de un
control deshabilitado: el control sigue respondiendo (I27 de TalleCNN). Lo
apagado es una señal para el alumno; la barrera de verdad está en `app`, en las
funciones de petición, y lo que el clic dejara en el widget lo deshace la
sincronización del fotograma siguiente.
"""

import dearpygui.dearpygui as dpg

import app as orq
import config
import estados


# La función que dibuja un fotograma suelto, que `main` registra al construir la
# ventana. La necesitan Detener y Reiniciar: paran el hilo de entrenamiento, que
# puede tardar lo que le falte de la época en curso, y mientras esperan ceden
# fotogramas para que la ventana siga contestando.
_entre_fases = None

# Lo último que se pintó en cada control. Todo esto es reconstruible desde el
# motor: es memoria de lo pintado, no una segunda fuente de verdad.
_pintado = {}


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

    Se declara con el estado habilitado por omisión, que es el que tienen estos
    botones en reposo. Si algún día se quisiera resaltar el activo también
    mientras el par entrena, con los tres apagados, habría que declarar aquí
    `enabled_state=False`: un tema del estado equivocado no se aplica y no
    avisa, el color simplemente no llega a la pantalla."""
    with dpg.theme() as tema:
        with dpg.theme_component(dpg.mvButton):
            for col in (dpg.mvThemeCol_Button, dpg.mvThemeCol_ButtonHovered,
                        dpg.mvThemeCol_ButtonActive):
                dpg.add_theme_color(col, config.COLOR_MODULO_ACTIVO,
                                    category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Text, config.COLOR_FONDO,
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
    vuelve al reposo con un par nuevo y la misma configuración, que es lo que
    deja tocar otra vez la perilla, el módulo y la semilla."""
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
    """El dado de la semilla. Solo pide la semilla nueva; rehacer el par ocurre
    al principio del fotograma siguiente, para que el aviso llegue a dibujarse
    antes de que el bucle se bloquee."""
    orq.pedir_semilla()


def _cb_boton_modulo(sender, app_data, user_data):
    """Un botón de módulo. La clave viaja en `user_data` y no en un cierre sobre
    la variable del bucle que crea los tres botones: un cierre capturaría la
    variable y no su valor, así que los tres acabarían pidiendo el último módulo
    de la lista. Es un fallo mudo —los tres botones responden y todos hacen lo
    mismo—, así que se evita por construcción."""
    orq.pedir_modulo(user_data)


# ── Construcción ─────────────────────────────────────────────────────────────

def _texto_semilla(semilla: int) -> str:
    """Un solo sitio para el formato de la semilla, que usan la construcción y
    la sincronización."""
    return f"semilla: {semilla}"


def construir_barra_global(ancho: int) -> None:
    """La barra global: el selector de problema, la perilla, la semilla con su
    dado y el texto de las dos arquitecturas.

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
                    # Nace vacío: las arquitecturas se leen del par, que todavía
                    # no existe cuando se construye la ventana. Lo rellena la
                    # sincronización en cuanto el par está cargado.
                    dpg.add_text("", tag="txt_arquitecturas",
                                 color=config.COLOR_ATENUADO)


def construir_fila_modulos() -> None:
    """La fila de los tres módulos y, a su derecha, el botón principal.

    El botón va aquí y no en un panel porque en TalleRNN el panel de abajo a la
    izquierda es de inspección y no de controles (spec §2), así que los
    controles de la corrida no tienen panel propio.

    El tema del módulo activo no se enlaza aquí aunque se sepa cuál es: lo hace
    la sincronización en el primer fotograma, para que el resaltado tenga un solo
    escritor. Enlazarlo también aquí dejaría su caché creyendo que no ha pintado
    nada, y a partir de ahí las dos vías podrían discrepar sin que nada avise."""
    global _tema_modulo_activo
    _tema_modulo_activo = construir_tema_modulo_activo()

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
                       width=120, height=config.ALTO_MODULOS - 4,
                       callback=cb_boton_principal)
        dpg.add_spacer(width=6)
        # Visible solo cuando la corrida está detenida a medias, y nace oculto.
        # Sin él, detener encierra al alumno: la perilla, el módulo y la semilla
        # solo se tocan en reposo, y desde detenido lo único que ofrece el botón
        # principal es reanudar, así que para cambiar de corrida habría que
        # esperar a que se agoten las épocas. Cuando el par termina no hace
        # falta, porque ahí el botón principal ya es Reiniciar y hace esto
        # mismo.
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

    # La línea de estado va en el panel de las curvas porque es su contenido
    # futuro: la pérdida de las dos redes con la línea base del problema
    # (spec §6).
    with dpg.group(parent=config.TAG_PANEL2):
        dpg.add_spacer(height=6)
        dpg.add_text("", tag="txt_estado", color=config.COLOR_TEXTO)

    construir_zona_aviso(config.TAG_PANEL4, g["ancho_der"])

    dpg.set_primary_window("ventana_raiz", True)
    return {"ventana_raiz": ventana_raiz}


_tema_modulo_activo = None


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
    """La barra global, desde el motor. Los cuatro controles se apagan mientras
    el par no está en reposo, porque los cuatro rehacen el par.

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


def _sincronizar_modulos() -> None:
    """Los tres botones de módulo: apagados fuera del reposo, y el activo con su
    color propio."""
    en_reposo = estados.en_reposo()
    for clave in config.MODULOS:
        tag = f"btn_modulo_{clave}"
        _escribir(f"enabled/{tag}", en_reposo,
                  lambda v, t=tag: dpg.configure_item(t, enabled=v))
    _escribir("modulo_activo", orq.motor.modulo, _pintar_modulo_activo)


def _pintar_modulo_activo(clave: str) -> None:
    """Enlaza el tema del activo y lo quita de los otros dos. Es el único
    escritor del resaltado."""
    for otra in config.MODULOS:
        tag = f"btn_modulo_{otra}"
        if otra == clave:
            dpg.bind_item_theme(tag, _tema_modulo_activo)
        else:
            dpg.bind_item_theme(tag, 0)


def sincronizar_controles() -> None:
    """Repinta los controles desde el estado, una vez por fotograma. La llama el
    bucle de dibujo después de procesar los eventos del hilo, así que una
    transición nacida de un evento se ve en el mismo fotograma."""
    _sincronizar_barra()
    _sincronizar_modulos()
    _escribir("btn_principal", estados.ETIQUETA_BOTON[estados.app.estado],
              lambda v: dpg.configure_item("btn_principal", label=v))
    # El botón principal se apaga mientras no hay par cargado; con un par, los
    # cuatro estados tienen una acción que ofrecer.
    _escribir("enabled/btn_principal", orq.motor.par is not None,
              lambda v: dpg.configure_item("btn_principal", enabled=v))
    _escribir("show/btn_reiniciar", estados.en_estado(estados.DETENIDO),
              lambda v: dpg.configure_item("btn_reiniciar", show=v))


def sincronizar_estado() -> None:
    """La línea de texto de los paneles: la época, la pérdida de prueba de cada
    red y la línea base."""
    _escribir("txt_estado", orq.texto_estado(),
              lambda v: dpg.set_value("txt_estado", v))


def sincronizar_aviso() -> None:
    """Pinta el aviso que el estado tenga registrado y muestra u oculta su
    franja. El texto lo escribe `estados.avisar` y el reloj lo lleva
    `estados.actualizar_aviso`."""
    def pintar(texto):
        dpg.set_value("txt_aviso", texto)
        dpg.configure_item("cw_aviso", show=bool(texto))
    _escribir("txt_aviso", estados.app.aviso_texto, pintar)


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
