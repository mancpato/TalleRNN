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
import visual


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

    Se declara DOS VECES, una para el botón habilitado y otra para el
    deshabilitado, y las dos hacen falta. Dear PyGui aplica a cada control el
    componente declarado para su estado, y uno declarado para el estado
    equivocado no se aplica: el color simplemente no llega a la pantalla, sin
    error y sin aviso. Estos botones se apagan mientras el par entrena, que es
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
    global, que es lo que tiene que verse mientras el par entrena."""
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

    construir_panel2()

    construir_zona_aviso(config.TAG_PANEL4, g["ancho_der"])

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
    """Enlaza a cada botón de módulo el tema que le toca: el del activo a uno y
    el de aspecto normal a los otros dos. Es el único escritor del resaltado, y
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


# ── El panel de curvas ───────────────────────────────────────────────────────
# Dos gráficas, una encima de otra: arriba la pérdida de prueba de las dos redes
# con las rectas de referencia del problema, abajo la mediana por época de la
# norma del gradiente respecto a todos los parámetros, en escala logarítmica
# (spec §6).
#
# Todo lo que el dibujo lee sale del motor y nada del par: las series las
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
        dpg.add_text("", tag="txt_estado", color=config.COLOR_TEXTO)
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

    - la vigencia del canal visual, que sube al rehacer el par y al reiniciar.
      Es lo que borra las curvas al volver al reposo y lo que recoge un cambio
      de perilla, de módulo, de semilla o de problema, porque los cuatro rehacen
      el par y con él las rectas de referencia;
    - cuántas épocas lleva cada red, que es lo que crece época a época. Con el
      número de puntos basta: una serie solo crece por el final;
    - qué red divergió y en qué época, que añade su marca vertical y pinta su
      nombre en rojo en la leyenda;
    - el número de épocas de la corrida, que fija el eje horizontal."""
    return (estados.app.token_visual,
            tuple(len(s) for s in orq.motor.series),
            tuple(sorted((i, e) for i, (e, _) in orq.motor.divergencias.items())),
            orq.motor.epocas_max)


def sincronizar_panel2() -> None:
    """Redimensiona y repinta el panel de curvas, una vez por fotograma. Si no
    cambió ni la medida ni la clave, no llama a Dear PyGui.

    Redibuja la lista entera cuando algo cambia, y no por partes: son dos
    gráficas con dos curvas cada una y unos cientos de guiones, y solo cuando
    hay una época nueva o la ventana cambia de tamaño. Es lo que evita tener que
    vigilar que los ejes y las curvas no se separen."""
    global _clave_panel2, _medida_panel2

    if not dpg.does_item_exist(TAG_DIBUJO_PANEL2):
        return
    if orq.motor.par is None or orq.motor.epocas_max <= 0:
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


# ── El dibujo ────────────────────────────────────────────────────────────────
# El orden en que se crean las primitivas es el orden en que Dear PyGui las
# pinta, de abajo arriba: el fondo, la rejilla, los ejes, las etiquetas, las
# rectas de referencia, las marcas de divergencia y, encima de todo, las curvas
# de las dos redes.

def _marco(area, rango_x: int, suelo: float, techo: float, etiqueta_y,
           titulo: str) -> None:
    """El fondo, la rejilla, los dos ejes, sus etiquetas y el título de una
    gráfica. Lo comparten las dos, que solo difieren en cómo se rotula el eje
    vertical."""
    dl = TAG_DIBUJO_PANEL2
    tam = config.TAM_TEXTO_ROTULO
    ancho_char = config.ANCHO_CHAR_ROTULO
    alto_linea = config.ALTO_LINEA_ROTULO
    sep = config.SEPARACION_ETIQUETA_EJE

    dpg.draw_rectangle((area.x0, area.y0), (area.x1, area.y1),
                       color=config.COLOR_FONDO_GRAFICA,
                       fill=config.COLOR_FONDO_GRAFICA, parent=dl)

    marcas_y = visual.marcas_eje_y(suelo, techo,
                                   config.DIVISIONES_REJILLA_PANEL2)
    marcas_x = visual.marcas_eje_x(rango_x)
    # La rejilla salta la primera marca de cada eje: ahí van los ejes mismos.
    for valor in marcas_y[1:]:
        _, y = visual.punto_a_pixel(0, valor, area, rango_x, suelo, techo)
        dpg.draw_line((area.x0, y), (area.x1, y),
                      color=config.COLOR_REJILLA_PANEL2, parent=dl)
    for epoca in marcas_x[1:]:
        x, _ = visual.punto_a_pixel(epoca, suelo, area, rango_x, suelo, techo)
        dpg.draw_line((x, area.y0), (x, area.y1),
                      color=config.COLOR_REJILLA_PANEL2, parent=dl)

    dpg.draw_line((area.x0, area.y0), (area.x0, area.y1),
                  color=config.COLOR_BORDE, parent=dl)
    dpg.draw_line((area.x0, area.y1), (area.x1, area.y1),
                  color=config.COLOR_BORDE, parent=dl)

    # Las del eje vertical, alineadas a la derecha junto al eje y centradas en
    # su marca; las del horizontal, centradas bajo la suya. El ancho para
    # alinear se calcula sobre la cadena ya compuesta y no sobre el peor caso:
    # con el peor caso, las etiquetas cortas quedarían despegadas del eje.
    paso_y = (techo - suelo) / config.DIVISIONES_REJILLA_PANEL2
    for valor in marcas_y:
        texto = etiqueta_y(valor, paso_y)
        _, y = visual.punto_a_pixel(0, valor, area, rango_x, suelo, techo)
        dpg.draw_text((area.x0 - sep - len(texto) * ancho_char,
                       y - alto_linea / 2),
                      texto, color=config.COLOR_ATENUADO, size=tam, parent=dl)
    for epoca in marcas_x:
        texto = str(epoca)
        x, _ = visual.punto_a_pixel(epoca, suelo, area, rango_x, suelo, techo)
        dpg.draw_text((x - len(texto) * ancho_char / 2, area.y1 + sep),
                      texto, color=config.COLOR_ATENUADO, size=tam, parent=dl)

    dpg.draw_text((area.x0 + sep, area.y0 + 2), titulo,
                  color=config.COLOR_ATENUADO, size=tam, parent=dl)


def _recta(area, valor: float, rango_x: int, suelo: float, techo: float,
           rotulo: str, color, debajo: bool = False) -> None:
    """Una recta horizontal de referencia, punteada y a lo ancho del área, con
    su rótulo a la izquierda.

    `debajo` pone el rótulo bajo la línea en lugar de encima. Lo necesita la
    segunda recta de la suma: cuando T crece, las dos referencias se acercan
    —con T=200 quedan a dos píxeles— y los dos rótulos se pisarían. Uno encima y
    otro debajo nunca se solapan, por juntas que estén las líneas.

    Si el valor cae fuera de la banda visible no se dibuja nada: una línea en el
    borde se confundiría con el eje."""
    if not (suelo <= valor <= techo):
        return
    dl = TAG_DIBUJO_PANEL2
    _, y = visual.punto_a_pixel(0, valor, area, rango_x, suelo, techo)
    for inicio, fin in visual.trocear_en_guiones(
            [(area.x0, y), (area.x1, y)], config.LARGO_GUION,
            config.HUECO_GUION):
        dpg.draw_line(inicio, fin, color=color, parent=dl)
    desplazamiento = 2 if debajo else -config.ALTO_LINEA_ROTULO
    dpg.draw_text((area.x0 + config.SEPARACION_ETIQUETA_EJE, y + desplazamiento),
                  rotulo, color=color, size=config.TAM_TEXTO_ROTULO, parent=dl)


def _marca_divergencia(area, epoca: int, rango_x: int, suelo: float,
                       techo: float, etiqueta: str, fila: int) -> None:
    """La marca de que una red divergió: una línea vertical punteada en roja, de
    arriba abajo del área, con el nombre de la red y la palabra en el mismo
    rojo.

    `fila` desplaza el rótulo hacia abajo, para que cuando las dos redes
    divergen en la misma época —que es lo corriente en el módulo Recorte— los
    dos nombres no se escriban uno encima del otro."""
    if not (0 <= epoca <= rango_x):
        return
    dl = TAG_DIBUJO_PANEL2
    x, _ = visual.punto_a_pixel(epoca, suelo, area, rango_x, suelo, techo)
    for inicio, fin in visual.trocear_en_guiones(
            [(x, area.y0), (x, area.y1)], config.LARGO_GUION,
            config.HUECO_GUION):
        dpg.draw_line(inicio, fin, color=config.COLOR_DIVERGENTE, parent=dl)
    texto = f"{etiqueta}: {config.TEXTO_DIVERGIO}"
    # El rótulo se escribe a la izquierda de la línea si no cabe a la derecha.
    ancho_texto = len(texto) * config.ANCHO_CHAR_ROTULO
    destino = x + config.SEPARACION_ETIQUETA_EJE
    if destino + ancho_texto > area.x1:
        destino = x - config.SEPARACION_ETIQUETA_EJE - ancho_texto
    dpg.draw_text((destino, area.y0 + 2 + fila * config.ALTO_LINEA_ROTULO),
                  texto, color=config.COLOR_DIVERGENTE,
                  size=config.TAM_TEXTO_ROTULO, parent=dl)


def _curva(area, puntos, rango_x: int, suelo: float, techo: float,
           color) -> None:
    """La curva de una red, recortada contra la banda visible.

    Un tramo de un solo punto se dibuja como un círculo: una polilínea de un
    punto no dibuja nada, así que la primera época no se vería. Es el caso que
    el alumno mira primero."""
    dl = TAG_DIBUJO_PANEL2
    for tramo in visual.recortar_por_banda(puntos, suelo, techo):
        pixeles = [visual.punto_a_pixel(e, v, area, rango_x, suelo, techo)
                   for e, v in tramo]
        if len(pixeles) == 1:
            dpg.draw_circle(pixeles[0], config.RADIO_PUNTO_CURVA,
                            color=color, fill=color, parent=dl)
        else:
            dpg.draw_polyline(pixeles, color=color,
                              thickness=config.GROSOR_CURVA, parent=dl)


def _leyenda(area, divergidas) -> None:
    """La leyenda, arriba a la derecha del área de la pérdida: un trazo del
    color de cada red y su nombre según el módulo. El nombre de una red que
    divergió va en rojo.

    Los nombres salen del motor y no de una lista fija, porque cambian con el
    módulo: RNN simple y LSTM en Celda, RNN por defecto e IRNN en
    Inicialización, sin recorte y con recorte en Recorte."""
    dl = TAG_DIBUJO_PANEL2
    tam = config.TAM_TEXTO_ROTULO
    ancho_char = config.ANCHO_CHAR_ROTULO
    alto_linea = config.ALTO_LINEA_ROTULO
    largo_trazo = 18

    etiquetas = orq.motor.etiquetas
    ancho = max(len(e) for e in etiquetas) * ancho_char + largo_trazo + 10
    x = area.x1 - ancho
    for fila, etiqueta in enumerate(etiquetas):
        y = area.y0 + 4 + fila * alto_linea
        color = config.COLORES_RED[fila]
        dpg.draw_line((x, y + alto_linea / 2 - 2),
                      (x + largo_trazo, y + alto_linea / 2 - 2),
                      color=color, thickness=config.GROSOR_CURVA, parent=dl)
        color_texto = (config.COLOR_DIVERGENTE if fila in divergidas
                       else config.COLOR_TEXTO)
        dpg.draw_text((x + largo_trazo + 6, y), etiqueta, color=color_texto,
                      size=tam, parent=dl)


def _dibujar_panel2(area_perdida, area_gradiente) -> None:
    """Dibuja las dos gráficas del panel con lo que haya en el motor.

    La escala vertical de la pérdida es lineal y no logarítmica, y es una
    decisión, no un descuido: con escala logarítmica las dos rectas de la suma
    —1/6 y 1/6 - 1/(3T), que con T=10 valen 0.1667 y 0.1333— quedan a una
    décima de década y no se distinguen, y la lección del panel es justo la
    meseta en esas rectas y el despegue (D34). La del gradiente sí es
    logarítmica: ahí el recorrido es de varios órdenes de magnitud, que es lo
    que una RNN simple con T grande tiene que poder enseñar."""
    rango_x = orq.motor.epocas_max
    divergidas = set(orq.motor.divergencias)

    # Las dos series de cada gráfica. La época sale del campo que trae cada
    # registro y nunca de su posición en la lista: una red que divergió tiene la
    # lista más corta, y usar la posición le desplazaría la curva.
    series_perdida = [[(c["epoca"], c["perdida_prueba"]) for c in serie]
                      for serie in orq.motor.series]
    series_gradiente = [[(c["epoca"], visual.a_escala_log(c["norma_gradiente"]))
                         for c in serie]
                        for serie in orq.motor.series]
    marcadas_perdida = [(s, i in divergidas)
                        for i, s in enumerate(series_perdida)]
    marcadas_gradiente = [(s, i in divergidas)
                          for i, s in enumerate(series_gradiente)]

    # ── Arriba: la pérdida de prueba ─────────────────────────────────────────
    # Las rectas de referencia entran en el rango aunque no haya ninguna curva:
    # así se ven desde el reposo, antes de la primera época, y el alumno sabe
    # adónde tiene que llegar la red antes de que empiece.
    referencias = orq.motor.referencias
    suelo, techo = visual.rango_vertical(
        marcadas_perdida, [v for v, _ in referencias], suelo_minimo=0.0)
    _marco(area_perdida, rango_x, suelo, techo, visual.etiqueta_eje_y,
           config.TITULO_GRAFICA_PERDIDA)
    for fila, (valor, rotulo) in enumerate(referencias):
        if rotulo:
            _recta(area_perdida, valor, rango_x, suelo, techo, rotulo,
                   config.COLOR_REFERENCIA, debajo=(fila > 0))
    for fila, indice in enumerate(sorted(divergidas)):
        epoca, _ = orq.motor.divergencias[indice]
        _marca_divergencia(area_perdida, epoca, rango_x, suelo, techo,
                           orq.motor.etiquetas[indice], fila)
    for indice, puntos in enumerate(series_perdida):
        _curva(area_perdida, puntos, rango_x, suelo, techo,
               config.COLORES_RED[indice])
    _leyenda(area_perdida, divergidas)

    # Sin ninguna época todavía, el marco y las rectas se quedan y se dice por
    # qué: un panel vacío sin explicación se lee como un fallo de dibujo.
    if not any(series_perdida):
        texto = config.TEXTO_PANEL2_SIN_DATOS
        dpg.draw_text(
            ((area_perdida.x0 + area_perdida.x1) / 2
             - len(texto) * config.ANCHO_CHAR_ROTULO / 2,
             (area_perdida.y0 + area_perdida.y1) / 2
             - config.ALTO_LINEA_ROTULO / 2),
            texto, color=config.COLOR_ATENUADO,
            size=config.TAM_TEXTO_ROTULO, parent=TAG_DIBUJO_PANEL2)

    # ── Abajo: la norma del gradiente ────────────────────────────────────────
    # El umbral de recorte se marca solo en los módulos que recortan: en Celda
    # ninguna de las dos redes recorta, en Inicialización las dos con el mismo
    # umbral, y en Recorte solo una, que es de lo que va el módulo.
    umbrales = [umbral for recorta, umbral in orq.motor.recortes if recorta]
    umbral = visual.a_escala_log(umbrales[0]) if umbrales else None
    suelo_g, techo_g = visual.rango_vertical(
        marcadas_gradiente, [umbral] if umbral is not None else [],
        suelo_minimo=None)
    _marco(area_gradiente, rango_x, suelo_g, techo_g,
           lambda v, paso: visual.etiqueta_eje_y_log(v),
           config.TITULO_GRAFICA_GRADIENTE)
    if umbral is not None:
        _recta(area_gradiente, umbral, rango_x, suelo_g, techo_g,
               config.TEXTO_UMBRAL_RECORTE, config.COLOR_REFERENCIA)
    for fila, indice in enumerate(sorted(divergidas)):
        epoca, _ = orq.motor.divergencias[indice]
        _marca_divergencia(area_gradiente, epoca, rango_x, suelo_g, techo_g,
                           orq.motor.etiquetas[indice], fila)
    for indice, puntos in enumerate(series_gradiente):
        _curva(area_gradiente, puntos, rango_x, suelo_g, techo_g,
               config.COLORES_RED[indice])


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
