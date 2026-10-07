# PROGRESO.md — TalleRNN

Una entrada por hito.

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
