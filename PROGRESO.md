# PROGRESO.md — TalleRNN

Una entrada por hito.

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

### Hito 4 — El mapa de gradiente, con la suma — 2026-10-07

- Qué quedó: el panel del gradiente, que es el centro de la herramienta. Un mapa
  de calor por red, uno encima del otro con el eje de los pasos alineado, con la
  época cero arriba, la escala de color común y fija, el cero exacto en su color
  propio y la fila de la divergencia marcada; debajo, g_t de la época actual de
  las dos redes en escala logarítmica con el factor por paso de cada una; y el
  selector entre el estado oculto y la celda para la LSTM, que al cambiarlo
  muestra toda la historia en el otro estado. Con él, cuatro correcciones del
  panel de curvas que Miguel vio en pantalla: la escala de la pérdida fija, los
  rótulos fuera del área, las marcas de la norma en la serie 1, 2, 5 y ningún
  texto encimado.
- Línea base: los cuatro arneses de verificación del repositorio pasan enteros.
  La marca de la divergencia se verificó con un arnés desechable, porque en
  pantalla es difícil de provocar: con la red sin recorte explotada en la época
  1, los 69 guiones de la marca caen todos en el mapa de esa red y en el centro
  de la fila de su época, y ninguno en el mapa de la que sigue entrenando; el
  control negativo, sin ninguna divergencia, no dibuja ninguna marca. También
  con arneses desechables: que ningún rótulo cae dentro del área por donde pasan
  las curvas, que las marcas del eje de la norma son 1, 2 o 5 por década, y que
  el mapa no se queda atrás del entrenamiento ni en CPU ni en GPU.
- Medido por: Claude Code, en PC-Norzagaray con Linux y una RTX 3060. En la suma
  con el módulo Celda y T=100, de las 41 filas del mapa: con semilla 0 la RNN
  simple tiene el primer paso en cero exacto en 16 y en el piso de la escala en
  22, nunca encendido, mientras la LSTM lo tiene encendido en 19; con semilla
  6226 la LSTM lo tiene a media escala en 40 de 41 y encendido en ninguna, así
  que su principio queda apagado toda la corrida. Con T=10 las dos redes lo
  tienen encendido en las 41. Lo que se ve en pantalla lo revisa Miguel.
- Abierto: la tasa del descenso de gradiente estocástico, el umbral de recorte y
  las épocas por problema siguen provisionales en `config.py`, y los cierran las
  mediciones de §2.1 a §2.4. Los otros tres problemas entran uno por uno
  después, cada uno con sus mediciones y sus paneles (D24).
- Decisiones: D37 a D43.
