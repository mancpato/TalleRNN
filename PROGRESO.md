# PROGRESO.md — TalleRNN

Una entrada por hito.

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

### Hito 5 — La inspección y el resumen, con la suma — 2026-10-08

- Qué quedó: la suma completa en pantalla. El panel de una muestra tiene tres
  vistas de la misma muestra con el eje de los pasos compartido y las dos marcas
  señaladas: la matriz de memoria, el estado de cada red por unidad y por paso, y
  las compuertas de entrada y de olvido de la LSTM; el estado y las compuertas se
  calculan en cada época y se ven en vivo, y junto al selector de muestra hay una
  línea con sus marcas, su objetivo y lo que predice cada red. El panel de
  resumen dice la pérdida final, la época en que aprendió cada red, los
  parámetros y el tiempo por época, con el tratamiento del divergente de
  TalleCNN. El detector de divergencia por razón entre épocas pide ahora que la
  pérdida nueva quede por encima de la línea base.
- Línea base: los cuatro arneses de verificación pasan enteros. Con el detector
  nuevo, de las trece divergencias de la IRNN del barrido quedan cinco: las ocho
  de T=25, que rebotaban de 1e-4 a 1e-3 después de resolver el problema, ya no se
  marcan, y las cinco de T=200, con la pérdida de entrenamiento entre 4 y 2123,
  siguen marcadas. Con arneses desechables: las tres vistas dibujan, el estado
  cambia de una época a la siguiente, las compuertas quedan entre cero y uno, la
  muestra mostrada es siempre la del control después de mover el selector dos
  veces seguidas, una marca en el primer paso se dibuja entera, y en los tres
  paneles ningún texto se sale ni se encima con la ventana en su tamaño mínimo.
- Medido por: Claude Code, en PC-Norzagaray con Linux y una RTX 3060, en GPU. En
  Celda con T=100 y semilla 42, al cabo de las sesenta épocas, la LSTM aprendió
  en la época 36 y terminó en 0.0030, y la RNN simple no aprendió y terminó en
  0.1620 contra una línea base de 0.1667. En esa LSTM entrenada, cinco de sus
  treinta y dos unidades abren la compuerta de entrada más del doble en las
  marcas que fuera —la unidad 14, veinte veces más: 0.772 contra 0.037—, y
  ninguna tiene la de olvido por encima de 0.9 en todos los pasos: la que más
  conserva es esa misma unidad 14, con media 0.985 y mínimo 0.82. Lo que se ve en
  pantalla lo revisa Miguel.
- Abierto: el módulo Recorte, que con las tres tasas medidas no explota en ningún
  T porque en la suma el gradiente se desvanece al crecer T en lugar de crecer.
  Las épocas de los otros tres problemas, su tasa del descenso de gradiente
  estocástico y el umbral de recorte siguen provisionales en `config.py`.
- Decisiones: D56 a D62.
