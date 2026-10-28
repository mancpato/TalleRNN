# PROGRESO.md — TalleRNN

Una entrada por hito.

### Hito D — Las manchas solares en los cuatro módulos — 2026-10-28

- Qué quedó: las manchas corren en los cuatro módulos con W = 12, 36, 66 y 132
  y 60 épocas. El panel de curvas dibuja la medida de D5 con la persistencia y
  el atajo lineal con ridge, la tabla da esa medida, "aprendió" es bajar del
  atajo, la línea de la muestra dice el mes que se predice y una sexta vista
  dibuja la serie real contra la predicción de cada red, con la fuente al pie.
  En el cierre se comprobó que el rótulo de esa vista dice la época que dibuja
  mientras el hilo visual se pone al día, y se midió el costo: el peor caso es
  el módulo Celda en la CPU, 3.17 s por época y 3.2 minutos proyectados a 60
  épocas contra los 28.6 del límite.
- Línea base: los trece `verificar_*.py` pasan, el nuevo `verificar_manchas.py`
  con un control negativo por pregunta; la suma y los paréntesis salen igual en
  reposo, píxel a píxel, en cuatro casos.
- Medido por: Claude Code, en el escritorio de Miguel con GPU y con `--cpu`; el
  hilo visual tarda 7.0 s en ponerse al día con W = 132 y cuatro redes en la GPU.
- Abierto: "aprendió" separa poco en las manchas, porque casi todas las redes
  bajan del atajo entre las épocas 1 y 14; lo que las separa es hasta dónde
  bajan. En la ventana mínima la vista de la predicción queda en unos cuarenta
  píxeles de alto y su leyenda pierde los nombres de las redes con cuatro redes.
- Decisiones: D157 a D161.

### Hito C — Los paréntesis en los cuatro módulos — 2026-10-27

- Qué quedó: los paréntesis corren en los cuatro módulos y se ven enteros. El
  panel de curvas lleva sus tres gráficas, la tabla del resumen da el acierto y
  el acierto con cadenas del doble de largo, la línea de la muestra dice si la
  cadena está balanceada y dónde cae su primera violación, y una quinta vista
  enseña la profundidad que cada red lee en su estado con su R². En el cierre se
  arreglaron cuatro cosas del recorrido de Miguel: el triángulo de debajo de la
  matriz de memoria salía con la regla de la suma, que en los paréntesis marca
  cada paréntesis que cierra, y ahora las cuatro vistas con eje de pasos
  preguntan por la misma función; el título del mapa nombra el estado que se
  dibuja y no el que el selector pide, que en un enjambre sin LSTM no son el
  mismo; las tres cifras que describen una red —la casilla, la tabla y la mejor
  red— son el acierto en los paréntesis, y con él se elige la mejor; una red que
  aprendió y vuelve a bajar del umbral lo dice con la marca de la recaída; el
  problema abre en la primera cadena no balanceada; y la tabla deja un hueco
  entre columnas por construcción, con la guarda mirando también los valores.
- Línea base: los doce arneses de `experimentos/verificar_*.py` pasan enteros,
  sin ✗ conocidos y sin mutaciones. `verificar_profundidad.py` cubre la
  profundidad, la primera violación y el R² de la sonda lineal, con la
  profundidad barajada entre cadenas como control; `verificar_resumen.py` es
  nuevo y cubre la recaída, cuál es la mejor red, la muestra con que abre el
  problema, las marcas que viajan en el paquete de la matriz y los huecos de la
  tabla, cada una con su control negativo. Lo de pantalla se miró abriendo el
  programa en la ventana mínima con cuatro redes, en la GPU y con `--cpu`.
- Medido por: Claude Code, en PC-Norzagaray con Linux y una RTX 3060, en GPU y
  con `--cpu`. El punto 7 de `experimentos/costo_enjambre.py` mide el enjambre
  de cada módulo con L = 80 y la base de una red sola en la misma corrida: el
  peor caso es el módulo Celda en la CPU, 10.16 s por época, que proyecta 10.2
  minutos a 60 épocas contra el límite de 28.6 (D81); en la GPU ningún módulo
  pasa de 0.9 minutos. `experimentos/epocas_parentesis.py` entrenó los cuatro
  módulos 100 épocas con L = 20, 40 y 80 y cinco semillas, sesenta corridas de
  enjambre en 52.0 minutos. Lo de pantalla lo recorrió Miguel en los tres
  valores de L.
- Abierto: nadie ha decidido todavía qué se enseña en clase con los R² de la
  sonda de profundidad. Con L = 80 la lección del módulo Inicialización sale al
  revés que en la suma y la red de 16 unidades aprende donde las de 64 y 128 no.
  La corrida completa de 60 épocas con la ventana abierta está vista con los
  módulos Celda e Inicialización, no con los otros dos. De antes siguen el mapa
  del gradiente de la LSTM, que cambia poco entre el estado oculto y la celda;
  el logo, que no cabe en la ventana de arranque; los mapas de cinco píxeles de
  alto en la ventana mínima con cuatro redes; y la RNN de dos capas, que el hilo
  visual no admite.
- Decisiones: D142 a D156.
