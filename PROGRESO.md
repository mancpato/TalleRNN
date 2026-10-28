# PROGRESO.md — TalleRNN

Una entrada por hito.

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

### Hito B — Los otros tres módulos en la suma — 2026-10-26

- Qué quedó: los cuatro módulos de esta versión corren en la suma. Unidades
  entrena la misma RNN simple con 16, 32, 64 y 128 unidades; Inicialización, con
  la matriz recurrente de PyTorch, una ortogonal sorteada con la semilla y la
  identidad; y Activación, con tangente hiperbólica y con ReLU. La capa
  recurrente elige su activación y ésa viaja con la copia de los pesos al hilo
  visual, que es la única de las tres cosas que describen una red que
  `load_state_dict` no caza. Lo que una red copia de la base pasa a ser todo lo
  que en ella tiene la misma forma. La banda de arriba se repartió de otro modo:
  el dispositivo se escribe solo "GPU" o "CPU", el logo pasó a la esquina de
  arriba a la derecha de la barra global y la línea de qué varía el módulo subió
  a la fila de los botones. El selector entre el estado oculto y la celda cambia
  solo lo de las LSTM, y cada mapa, cada renglón de la leyenda y cada vista dicen
  qué estado dibujan. Los colores de las redes se eligieron para que su nombre se
  lea escrito con ellos.
- Línea base: los diez arneses de `experimentos/verificar_*.py` pasan enteros,
  sin ✗ conocidos y sin mutaciones. `verificar_sonda.py` y `verificar_memoria.py`
  cubren la ReLU con las componentes del codo fuera de la referencia;
  `verificar_modelos.py` tiene fila por red de los cuatro módulos;
  `verificar_contraste.py` mide los quince colores de texto del programa contra
  los dos fondos, con el degradado anterior de Unidades como control negativo; y
  el criterio de tiempo de `verificar_redondeo.py` dejó de medir las dos perillas
  en tandas separadas. Con arneses desechables: las redes de cada módulo
  entrenan, se detienen y continúan en los dos dispositivos; el hilo visual
  rehace cada una desde su copia y le calcula la sonda, el estado, las
  compuertas, el espectro y la matriz de memoria, con la copia rehecha con la
  otra activación como control; una ReLU forzada diverge y la otra sigue; y con
  el selector en la celda, las filas que el panel 1 dibuja de la LSTM son las de
  la sonda de c y las de las demás las de h.
- Medido por: Claude Code, en PC-Norzagaray con Linux y una RTX 3060, en GPU y
  con `--cpu`. `experimentos/epocas_suma.py` entrenó los cuatro módulos 100
  épocas con T=50, 100 y 200 y cinco semillas, sesenta corridas de enjambre en
  56.2 minutos; su corte en 60 épocas reproduce los seis números de las redes de
  Celda de `celdas_suma.txt`. Lo de pantalla lo recorrió Miguel en la suma por
  los cuatro módulos.
- Abierto: el mapa del gradiente de la LSTM cambia muy poco entre el estado
  oculto y la celda, 0.4 décadas de las 12.5 de la escala de color, así que al
  mover el selector solo se ve moverse la gráfica de la señal de error. Con la
  ventana en su tamaño de arranque el logo no cabe y no se ve. En la ventana
  mínima los mapas quedan en cinco píxeles de alto con cuatro redes. El hilo
  visual no admite la RNN de dos capas. Las épocas de los otros tres problemas y
  los valores de sus perillas siguen provisionales.
- Decisiones: D123 a D141.
