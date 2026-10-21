# TalleRNN — Plan de trabajo

Versión 1.0 · 20 de octubre de 2026 · Miguel Ángel Norzagaray Cosío

Plan de arranque: no se mantiene al día. El avance va en el "Dónde estamos" del `CLAUDE.md` del proyecto y en `PROGRESO.md`. La especificación de referencia es `RNN_Spec.md`, versión 1.0.

Las etapas se nombran con letras y las subtareas con la letra y un número (§A.1), para no confundirlas con la numeración del plan anterior, que usan los encabezados de `DECISIONES.md` y las entradas de `PROGRESO.md`.

## Cómo se trabaja

- Se construye y se ve correr. Los ajustes salen de lo que Miguel ve en pantalla, y cada etapa cierra con un hito que se ve al abrir el programa.
- Un arnés de medición entra solo cuando algo no se puede juzgar en pantalla, como el costo de una corrida frente al límite de tiempo (§9.4 de la especificación).
- Los detalles visuales se corrigen dentro del siguiente prompt funcional, nunca en prompts solo de retoques. Desde la Etapa C solo se corrige lo que impide leer la pantalla; lo cosmético se junta para la Etapa G.
- La documentación no lleva más tiempo que el desarrollo.

## De dónde se parte

- La suma funciona completa con el par de redes: los cuatro paneles, la sonda, la matriz de memoria, el estado y las compuertas, el espectro y el resumen (hitos 4 y 5 de `PROGRESO.md`).
- El programa ya construye la GRU, y `inspeccion.py` y `espectro.py` la aceptan (`b44264f`).
- La receta IRNN desarmada y las tres celdas están medidas en la suma (`experimentos/receta_irnn.py`, `experimentos/celdas_suma.py`). Lo que había que medir sin interfaz está medido.

## Etapa A — El enjambre en la suma, con el módulo Celda

El par se cambia por el enjambre, con la maquinaria de TalleCNN (§10 de la especificación), en un solo problema y con un solo módulo.

**§A.1 El motor del enjambre.** La generación del enjambre del módulo Celda a partir de la base, con las reglas de §2. Las casillas con sus reglas en el motor y el tope por dispositivo. El entrenamiento de las N redes en cada época, con la divergencia por red. El hilo visual, con la sonda de todas las redes y las vistas de la seleccionada. Lo que en el código supone exactamente dos redes sale aquí, al hacerlo, y no en un inventario aparte.

El primer prompt es de sesión nueva de Claude Code. Lleva en sus lecturas la especificación nueva y los módulos del enjambre de TalleCNN junto con los de TalleRNN, y las líneas "Decisión:" que dejan sin efecto lo que la especificación reemplaza.

**§A.2 Panel 1.** Los mapas de todas las redes, uno encima del otro; la señal de error de la época actual de todas; y abajo, las vistas de la red seleccionada con su selector de cuatro vistas. El espectro pasa del panel 4 al panel 1.

**§A.3 Paneles 2, 3 y 4, y la barra global.** Las curvas de todas las redes, con la seleccionada resaltada. El panel 3 de controles, con las casillas y sus colores. El panel 4 con los contadores y la tabla por red. La selección con un clic. La barra global con la notación de la base.

**Hito A.** En la suma, con el módulo Celda, el enjambre de RNN simple, GRU y LSTM entrena, se detiene y continúa. Se ven sus tres mapas, sus curvas y su resumen, y con un clic se cambia la red cuyo detalle se ve. Miguel lo recorre con T pequeña y grande.

## Etapa B — Los otros módulos en la suma

**§B.1 Unidades:** 16, 32, 64 y 128, con su degradado de color.

**§B.2 Inicialización:** la matriz recurrente por omisión, ortogonal o identidad, con tanh.

**§B.3 Activación:** tanh y ReLU.

**Hito B.** Miguel recorre los cuatro módulos en la suma, con T pequeña y grande. Un módulo cuya lección no se vea en pantalla se quita (§4 de la especificación).

## Etapa C — Paréntesis

Los datos ya existen. Al verlo correr se fijan las épocas, la tasa, los valores de L y su vista propia con varias redes (§5.2 de la especificación). El costo se revisa frente al límite de tiempo con `experimentos/costo_enjambre.py`.

**Hito C.** Los paréntesis corren en los cuatro módulos y Miguel los recorre.

## Etapa D — Manchas solares

Como la Etapa C, con su vista propia (§5.3 de la especificación).

**Hito D.** Las manchas corren en los cuatro módulos y Miguel las recorre.

## Etapa E — Texto

Como la Etapa C, con su vista propia (§5.4 de la especificación). Aquí se ve también si 64 unidades bastan o si el texto pasa a ser una arquitectura documentada (§3.1).

**Hito E.** El texto corre en los cuatro módulos y Miguel lo recorre.

## Etapa F — Capas

Se decide de qué capa son el mapa de gradiente y las vistas de la red seleccionada. Se extienden la sonda, la matriz de memoria y el espectro a varias capas, y se mide si tres capas caben en el límite de tiempo en la CPU (§4.5 de la especificación).

**Hito F.** El módulo Capas corre en los cuatro problemas y Miguel lo recorre. Si su lección no se ve, se quita.

## Etapa G — Homogeneización y distribución

- La pasada cosmética, con lo que se juntó desde la Etapa C.
- El `environment.yml` con las versiones fijadas.
- Windows en la PCU, y Linux y Windows en la laptop. En Windows se comprueba que el redondeo de subnormales alcanza a todos los hilos.
- El paquete para alumnos: un archivo comprimido que se descarga, un programa de configuración, y listo en pocos pasos.

**Hito G.** TalleRNN corre en las dos máquinas y en los dos sistemas, y un alumno lo instala desde el paquete.
