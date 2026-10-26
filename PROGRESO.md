# PROGRESO.md — TalleRNN

Una entrada por hito.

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

### Hito A — El enjambre en la suma, con el módulo Celda — 2026-10-23

- Qué quedó: el par de redes es un enjambre y la ventana está completa. En la
  suma y con el módulo Celda entrenan a la vez la RNN simple, la GRU y la LSTM,
  las tres de 64 unidades y cada una copia de la base cambiada solo en su celda;
  el panel 1 junta los mapas de las tres redes, la señal de error de la época
  actual y las cuatro vistas de la red seleccionada —matriz de memoria, estado,
  compuertas y espectro— con el eje de los pasos alineado de punta a punta; el
  panel 2 dibuja las curvas de todas con la seleccionada y la del cursor
  resaltadas y la época en grande; el panel 3 lleva el botón principal y una
  casilla por valor; y el panel 4, los contadores, la mejor red y la tabla de
  seis columnas. Una red se selecciona con un clic en su mapa, en su curva o en
  el cuadro de su casilla y se resalta en los cuatro paneles. Salieron del
  programa el módulo Recorte, el de Inicialización de la versión 0.3, la receta
  IRNN y el recorte del gradiente.
- Línea base: los nueve arneses de `experimentos/verificar_*.py` pasan enteros,
  sin ✗ conocidos y sin mutaciones. Con arneses desechables: la alineación del
  eje de los pasos da la misma x en los mapas, la señal y las vistas con pasos,
  en los tres tamaños de ventana y con tres y cuatro redes, con la matriz
  centrada de antes como control; el clic acierta en los tres caminos y no hace
  nada en el vacío; la cadena de la selección trae el detalle de la red pedida y
  cada vista dibuja lo que esa celda tiene; la matriz de memoria se recalcula al
  cambiar de red en reposo y no antes de pedirla; las tiras bajo el piso cubren
  los 149, 136 y 140 pasos de 200 que cada red deja fuera en la época cero; una
  divergencia inyectada sale sin números, en rojo y con su época; y una corrida
  de ocho épocas con la ventana abierta no lanza ninguna excepción.
- Medido por: Claude Code, en PC-Norzagaray con Linux y una RTX 3060, en GPU y
  con `--cpu`. Lo de pantalla lo recorrió Miguel en la suma con T=10 y T=200, en
  los dos dispositivos y con las 60 épocas completas.
- Abierto: en la ventana mínima los mapas quedan en doce píxeles de alto con
  tres redes y en cinco con cuatro, con 61 épocas dentro. El hilo visual no
  admite la RNN de dos capas. Las épocas de los otros tres problemas y los
  valores de sus perillas siguen provisionales.
- Decisiones: D102 a D122.
