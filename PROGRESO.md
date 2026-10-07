# PROGRESO.md — TalleRNN

Una entrada por hito.

### Hito 3 — El esqueleto, con la suma — 2026-10-07

- Qué quedó: la primera pantalla de TalleRNN. Barra global con el selector de
  problema, la perilla de la longitud de la dependencia, la semilla con su dado
  y las dos arquitecturas con sus unidades y sus parámetros; los tres botones de
  módulo; Entrenar, Detener, Reanudar y Reiniciar; los dos hilos conectados, el
  de entrenamiento llamando al bucle del par y mandando la copia de los pesos al
  cerrar cada época, y el visual calculando la sonda de las dos redes en la CPU.
  La rejilla de cuatro paneles está vacía salvo una línea con la época, la
  pérdida de prueba de cada red y la línea base. La GPU es una opción de la
  línea de comandos, `--gpu`, sin control en la interfaz.
- Línea base: los cuatro arneses de verificación del repositorio pasan enteros
  (datos, modelos, entrenamiento y sonda). El canal visual se verificó con un
  arnés desechable con su control negativo: un paquete con el token de un par
  anterior no entra como fila, y uno del par vigente sí. Ningún fallo conocido
  abierto; sin pruebas de mutación.
- Medido por: Claude Code, en PC-Norzagaray con Linux y una RTX 3060. Una época
  de la suma en la CPU tarda 0.6 s con T=10, 2.2 s con T=100 y 10.5 s con
  T=200; crear el par, 0.8 s la primera vez. En GPU, el par entrena y la sonda
  se calcula en la CPU con las seis filas de las cinco primeras épocas. Lo que
  se ve en pantalla lo revisa Miguel.
- Abierto: los paneles están vacíos y la sonda no se dibuja todavía; lo cierra
  la Etapa 4. Siguen provisionales en `config.py` la tasa del descenso de
  gradiente estocástico, el umbral de recorte y las épocas por problema, y con
  los valores de hoy las dos redes del módulo Recorte divergen juntas en la
  primera época con cualquier tasa alta, porque el umbral absoluto de
  divergencia son diez veces la línea base. Los otros tres problemas entran uno
  por uno después (D24).
- Decisiones: D24 a D32.

### Hito 1 — Núcleo de cálculo, sin interfaz — 2026-10-06

- Qué quedó: los cuatro problemas como tensores con su línea base, las tres
  redes con el conteo de parámetros de la especificación, el bucle del par con
  divergencia y copia de pesos, la sonda del gradiente paso a paso, y el arnés
  de consola `experimentos/par.py` que reporta por época. Nada de interfaz.
- Línea base: los cuatro arneses de verificación pasan enteros (datos, modelos,
  entrenamiento y sonda), cada verificación con su control negativo; ningún
  fallo conocido abierto; sin pruebas de mutación.
- Medido por: Miguel, en la PC de la universidad con Linux, leyendo las tablas
  de `experimentos/par.py` en la suma con el módulo Celda y semilla 0; los
  arneses, en la misma máquina. Con T=10 las dos redes bajan de 1/6; con T=100
  la RNN simple se queda en 1/6 las cuarenta épocas y la LSTM despega en la
  época 23 y termina en 0.003.
- Abierto: la escala de la perilla en la suma, las épocas por problema y la
  tasa del descenso de gradiente estocástico con su umbral de recorte siguen
  como valores provisionales en `config.py`, y los cierra la Etapa 2.
- Decisiones: D1 a D16.
