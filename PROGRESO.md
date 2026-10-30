# PROGRESO.md — TalleRNN

Una entrada por hito.

### Hito E — El texto en los cuatro módulos — 2026-10-30

- Qué quedó: el texto corre en los cuatro módulos con T = 25, 50 y 100 y 60
  épocas. El panel de curvas da la pérdida de prueba en bits por carácter, con
  la de entrenamiento punteada y las rectas de la frecuencia de cada carácter y
  del atajo de 3 caracteres; "aprendió" es bajar de ese atajo; el mapa es el
  gradiente de la pérdida del último carácter; una vista propia enseña el texto
  que escribe cada red junto a la continuación del libro, y la línea de la
  muestra da el carácter más probable. El `README.md` explica el texto y sus
  experimentos.
- Línea base: los catorce `verificar_*.py` pasan, el nuevo `verificar_texto.py`
  con un control negativo por pregunta; la suma, los paréntesis y las manchas
  salen igual en reposo, píxel a píxel, en siete casos.
- Medido por: Claude Code, en el escritorio de Miguel con GPU y con `--cpu`. El
  punto 9 de `experimentos/costo_enjambre.py` mide el enjambre de cada módulo
  con T = 100 y la base de una red sola en la misma corrida: el peor caso es el
  módulo Celda en la CPU, 12.91 s por época y 12.9 minutos proyectados a 60
  épocas contra los 28.6 del límite (D81); en la GPU ningún módulo pasa de 1.0
  minutos.
- Abierto: todas las redes generan con la misma semilla, así que con pesos
  parecidos escriben textos parecidos; en la ventana mínima con cuatro redes
  cada muestra del texto generado tiene un renglón de los dos que piden 120
  caracteres. Con T = 100 la RNN simple y la GRU quedan en la primera posición
  a 0.29 y 0.23 bits del atajo de 2 caracteres, sin explicar.
- Decisiones: D162 a D167.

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
