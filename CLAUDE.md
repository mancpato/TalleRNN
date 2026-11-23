# CLAUDE.md — TalleRNN

La forma de trabajar está en `~/.claude/CLAUDE.md` y vale aquí. Este
archivo solo lleva lo propio del proyecto. Apunta, no explica: lo que ya
explican los comentarios del código no se repite aquí.

## Qué es

Un enjambre de hasta ocho redes recurrentes entrena en paralelo y las redes
difieren en el valor de un solo hiperparámetro: el tipo de celda, el número de
unidades, la inicialización de la matriz recurrente o la activación. Cuatro
problemas (suma, paréntesis, manchas solares, texto), cada uno con una perilla
de longitud de la dependencia. Para los cursos de IA del DASC. El alumno debe
ver cómo el gradiente se desvanece hacia los primeros pasos en la RNN simple y
no en las redes con compuerta, y cuándo eso importa y cuándo no.

## Pila y cómo se ejecuta

- Python 3.11, PyTorch 2.5.1, Dear PyGui 2.3.1 (las del
  environment.yml de TalleCNN).
- Entorno: conda, entorno `tallernn`.
- Ejecutar: `python main.py` con el entorno activado, sin `-u`. Usa la GPU si
  hay y calcula; `--cpu` la fuerza a la CPU. Nunca `conda run` sin
  `--no-capture-output`.
- Arneses: `PYTHONPATH=. python experimentos/<arnés>.py`, desde la raíz del
  repositorio.
- GPU si existe y calcula, CPU si no; `--cpu` fuerza la CPU (D50). El tope del
  enjambre es ocho redes en la GPU y cuatro en la CPU (D83).

## Archivos

Los que aún no existen se crean en su etapa del plan.

```
main.py           arranque, contexto dpg y bucle de dibujo manual
config.py         constantes: tamaños, perillas, épocas, tasas, colores, topes
estados.py        estado de la aplicación; no importa torch
app.py            orquestación entre interfaz y estados; lanza los hilos
ui.py             construcción de la interfaz y respuesta a controles
visual.py         funciones puras de dibujo (paletas, geometría); sin torch ni dpg
visualizador.py   hilo visual: redes desde la copia de pesos; paquete visual
memoria.py        la matriz de memoria: qué entrada sigue presente en cada estado
inspeccion.py     el estado y las compuertas de una muestra, paso a paso
generacion.py     el texto que escribe una red del texto detrás de una ventana
profundidad.py    la sonda lineal de la profundidad de los paréntesis y su R²
espectro.py       eigenvalores y mayor valor singular de la matriz recurrente
datos.py          los cuatro problemas como tensores, con sus líneas base
ngramas.py        atajos de n-gramas del texto; el de 3 caracteres es el umbral de "aprendió"
modelos.py        RNN simple, GRU, LSTM, salida, incrustación, conteo
enjambre.py       tablas de los módulos, reglas de las casillas, generación
entrenamiento.py  bucle del enjambre, divergencia, norma del gradiente, copias
sonda.py          gradiente paso a paso respecto a h_t y c_t
experimentos/     arneses de medición y de verificación
datos/            CSV de SILSO, el Quijote y ATRIBUCION.md
recursos/         el logo; su archivo lo hace Claude en la web
```

## Fronteras

- `ui` → `app` → `estados`, nunca al revés.
- `estados.py` nunca importa torch.
- El hilo de entrenamiento nunca toca `dpg` ni el estado de la aplicación.
- Los paquetes visuales se descartan por el token de vigencia; la muestra y la
  red seleccionada van en la clave pero no invalidan nada (D98).
- Sin DataLoader con procesos: los datos son tensores en memoria.
- La sonda llama la capa paso a paso; nunca un hook sobre la salida de la
  capa completa.
- El cálculo de la matriz de memoria está en `memoria.py` y solo ahí, el del
  estado y las compuertas en `inspeccion.py`, el de los eigenvalores y el mayor
  valor singular en `espectro.py`, y el de la sonda lineal de la profundidad en
  `profundidad.py` (D149); el arnés de `experimentos/` los importa (D52).
- Los atajos de n-gramas del texto, y con ellos el umbral de "aprendió", se
  calculan en `ngramas.py` y solo ahí; `experimentos/atajo_texto.py` lo importa
  y lo comprueba por otra ruta (D164).
- Las tablas de los módulos y las reglas de las casillas viven en
  `enjambre.py`, no en la interfaz.
- Qué posiciones de la muestra llevan el triángulo de debajo de las vistas lo
  dice una sola función, `visualizador._marcas_de_la_muestra`, y por ahí pasan
  tanto el paquete de cada época como el de la matriz de memoria: la matriz
  preguntaba por su cuenta y en los paréntesis daba la regla de la suma.
- Con qué cifra se describe una red —la casilla del panel 3, la tabla del panel
  4 y la línea de la mejor red— lo dice `app.metrica_de`, y la dirección con que
  se comparan dos, `app.mejora` (D154).
- La sonda se calcula de todas las redes en cada época, y con ella la sonda
  lineal de la profundidad en los paréntesis (D152), la predicción del tramo
  de prueba en las manchas (D160) y el texto que escribe cada red en el texto,
  en `generacion.py` (D166); el estado, las compuertas,
  la predicción y el espectro, solo de la seleccionada, y viajan aparte en el
  mismo paquete (D58, D98). Solo la matriz de memoria se pide a mano y en
  reposo (D53).
- Problema, perilla, módulo, semilla y casillas solo cambian en reposo; la red
  seleccionada y la muestra, en cualquier momento.
- La red seleccionada vive en el motor, porque la miran los cuatro paneles y el
  hilo visual; la red bajo el cursor vive en `ui.py`, porque solo la dibuja el
  panel de curvas (D118). Lo mismo con el estado que se mira en la LSTM y la
  vista elegida: son preferencias de visualización y no cambian ningún cálculo.
- Todas las redes comparten datos, permutación por época y semilla; un módulo
  cambia una sola cosa entre ellas, y lo que su valor no toca se copia de la
  base (D85, D88).
- El hilo visual trabaja solo con la copia de los pesos; nunca toca las
  redes que entrenan.
- Una red termina divergente o terminada; no hay parada por
  convergencia.

## Conductas verificadas de las bibliotecas

Heredadas de TalleCNN, verificadas allí:

- Dear PyGui: `enabled=False` no bloquea la interacción; el control
  sigue respondiendo (I27 de TalleCNN).
- Dear PyGui: una pestaña no se puede deshabilitar; `configure_item(tab,
  enabled=False)` lanza `SystemError` (I30). Por eso los módulos son
  botones.
- Dear PyGui: tocarlo sin `create_context()` aborta con SIGSEGV y sin
  traceback.
- `python -u` cambia la conducta del programa, no solo la consola (A15).
- `fork()` con un hilo vivo hereda el cerrojo del búfer de stdout (I19).
  TalleRNN no crea procesos.
- GNOME avisa "no responde" si una carga larga no cede un fotograma
  entre fases (I36).

Verificadas en TalleRNN, con un arnés desechable:

- Dear PyGui devuelve los colores normalizados de cero a uno y no en la escala
  de 0 a 255 en que se le pasaron: `get_item_configuration` de una primitiva de
  dibujo da `(0.886, 0.294, 0.290, 1.0)` donde se escribió `(226, 75, 74,
  255)`. Un arnés que compare sin deshacer la escala no encuentra nada y
  concluye que no se dibujó, que es lo que pasó al verificar la marca de la
  divergencia.

- Dear PyGui: su fuente por omisión es de paso fijo y mide 7 píxeles por
  carácter al tamaño 13, que es el de los rótulos; está medido con
  `get_text_size`. El proyecto traía un 6.0 heredado de TalleCNN, y con él todo
  lo que se centra o se alinea por la derecha se calculaba un 14 % más estrecho
  de lo que ocupa: con la ventana en su tamaño mínimo, el título del mapa de
  gradiente se metía debajo de su leyenda.
- Dear PyGui: el ajuste de línea de un texto (`wrap`) corta por donde cae el
  píxel y no respeta ni palabras ni números. En la línea que caracteriza la
  muestra dejaba "LSTM predice 0." en un renglón y "1131" en el siguiente, que
  se lee como dos números. Lo que se tiene que poder partir en dos renglones se
  parte antes de dárselo.
- `torch.set_num_threads` es GLOBAL y no del hilo que lo llama, al revés que
  `torch.set_flush_denormal`: pedir un hilo desde el hilo visual se lo deja en
  uno también al de entrenamiento, comprobado leyendo `get_num_threads` desde
  los dos a la vez. Así que no se le puede dar al hilo visual menos hilos de
  cálculo que al de entrenamiento. En esta máquina los dos corren con cuatro
  hilos intra-op sobre cuatro núcleos, y aun así el hilo visual no encarece la
  época: medido en el mismo proceso y alternando variantes, de +0 % a +3 % con
  dos redes.
- `torch.set_flush_denormal(True)` cambia el modo de redondeo del hilo que lo
  llama y de ningún otro, y los hilos de trabajo de PyTorch heredan el modo del
  hilo que los creó. Pedirlo cuando el grupo de hilos ya existe deja sin
  redondear todo el trabajo que hacen ellos: medido en un tensor de 100 000 000
  de componentes subnormales con cuatro hilos, pedido después quedan 75 000 000
  sin redondear —tres cuartos exactos, uno por cada hilo que no es el
  principal— y pedido antes de la primera operación con tensores quedan cero.
  Por eso `experimentos/costo_enjambre.py` lo pide al importarse, leyendo
  `sys.argv` a mano.

- `nn.RNN` guarda la activación fuera de los pesos, así que una red con
  tangente hiperbólica y una con ReLU tienen exactamente el mismo `state_dict`.
  `load_state_dict` carga sin una queja los pesos de una en la otra, y la red
  resultante corre limpia midiendo algo que no es lo que se pidió. El tipo de
  celda y el número de unidades sí los caza, porque cambian la forma de los
  tensores. Por eso la activación viaja con la copia de los pesos al hilo visual
  (D130), y lo comprueba un control negativo: la misma copia rehecha con la otra
  activación tiene que dar otra sonda.

- Dear PyGui: una ventana hija no deja para su contenido todo el alto que se le
  pide: mete un relleno propio de unos cuatro píxeles por arriba y otros tantos
  por abajo. El logo, puesto a 52 píxeles dentro de una barra de 60, se dibujaba
  cortado por el borde de abajo; con 48 y dos de espaciador cabe entero. Lo que
  quepa dentro de una ventana hija se cuenta descontando ese relleno.

- Dear PyGui: crear la ventana con un tamaño distinto del de arranque no
  dispara el callback de redimensionado, y la interfaz se queda con la
  geometría de `ANCHO_DEF`: un arnés que abra la ventana mínima y no llame a
  `ui.al_redimensionar` mide el panel 1 a 756 píxeles en lugar de 648.

- Dear PyGui: su fuente por omisión llega hasta el final del latín-1 y nada
  más. El punto medio y el signo de multiplicar se dibujan; la raya larga sale
  como una interrogación, que es lo que el panel de resumen enseñaba donde
  todavía no hay número, y la flecha tampoco está.

- `nn.GRU` escribe el paso con la compuerta de actualización pesando el estado
  ANTERIOR y no lo nuevo: `h_t = (1 - z_t) · n_t + z_t · h_{t-1}`. Así lo escribe
  también el artículo que define la GRU, el de Cho y otros (2014,
  arXiv:1406.1078), en su ecuación (7); el que lo escribe al revés, con z
  pesando el candidato, es el de Chung y otros (2014, arXiv:1412.3555), en su
  ecuación (5). La misma frase —"el sesgo de z en uno"— significa lo contrario
  en los dos sitios: con la orientación de PyTorch y la de Cho deja la compuerta
  conservando el estado, como la de olvido de la LSTM abierta. Medido: con el
  sesgo en uno la media de z sale 0.73 y con la inicialización por omisión 0.50.
  Comprobado en los dos artículos, que antes se atribuían al revés.
- `nn.GRU` aplica la compuerta de reinicio a la suma completa del estado, el
  sesgo `b_hn` incluido, y no solo al producto por la matriz:
  `n_t = tanh(W_in x_t + b_in + r_t · (W_hn h_{t-1} + b_hn))`. Los artículos la
  aplican al estado ANTES de la matriz —`U (r · h_{t-1})` en la ecuación (8) de
  Cho y otros y en la fórmula sin numerar de Chung y otros—, y de ahí sale la
  lectura natural con los pesos de PyTorch, que deja `b_hn` fuera del reinicio.
  Escribir el paso así da otro estado: en una muestra de la suma con T=200 la
  diferencia máxima fue 0.058, mientras que la versión correcta reproduce la
  capa con un error de 3e-8. Lo comprueban las comprobaciones de construcción de
  `experimentos/celdas_suma.py`, con esa versión equivocada como control. La
  primera versión del artículo de Cho y otros (arXiv:1406.1078v1) sí la aplicaba
  después de la matriz, que es lo que hace PyTorch; la tercera la cambió.

Verificadas en TalleRNN, con `experimentos/verificar_sonda.py`:

- Un gancho sobre la salida de la capa recurrente completa da exactamente
  cero en todos los pasos menos el último: para la autodiferenciación la
  capa es una sola operación y las salidas intermedias no están en el
  camino por donde llegó la pérdida. Es la razón de ser de la sonda.
- `nn.LSTM` devuelve h_t y c_t como dos salidas de la misma operación, no
  una derivada de la otra, aunque h_t = o_t · tanh(c_t). El gradiente que
  la autodiferenciación da respecto al c_t devuelto es solo la parcial:
  omite el camino de c_t a h_t dentro del paso, y en el último paso ese
  camino es el único, así que sale cero. Para la derivada total hay que
  escribir el paso con las compuertas a la vista (D16).
- El estado que una capa recurrente devuelve y una vista suya tomada
  aparte no son el mismo nodo del grafo: si se guarda la vista y se le
  pasa al paso siguiente el tensor entero, la vista queda fuera del
  camino y `autograd.grad` falla sobre ella.
- cuDNN no retropropaga una capa recurrente que está en modo de
  evaluación: lanza `RuntimeError: cudnn RNN backward can only be called
  in training mode`. Solo pasa en la GPU; en la CPU el mismo código
  funciona. Por eso la sonda deja la red en modo de entrenamiento (D18).
- La sonda es más lenta en la GPU que en la CPU, al revés que la época:
  0.29 s contra 0.20 s en la suma con T=200. Son T llamadas seguidas con
  un lote de 64, así que lo que domina es lanzar cada operación y no
  calcularla.
- Con ReLU, las diferencias finitas no sirven de referencia en las
  unidades cuyo estado es del orden de la perturbación: la función tiene
  un codo en cero y la diferencia centrada promedia dos derivadas
  distintas. En la IRNN recién construida fueron 90 componentes de 5120.

## Documentos

- `DECISIONES.md` — una línea por decisión; no se poda.
- `PROGRESO.md` — una entrada por hito.
- `RNN_Spec.md` y `RNN_Plan.md` — versión 1.0, de arranque; no se mantienen al
  día. Las decisiones D1 a D84 se refieren a la especificación 0.3, que está en
  el commit `6ef2eb9`.
## Dónde estamos

- Dónde estamos: etapa G, con las preguntas en los títulos del panel 1 (D174),
  el tercer renglón de la barra global (D175) y el umbral de "aprendió" en los
  cuatro problemas (D176, `experimentos/umbral_aprende.py`), sobre la época cero
  (D172) y la cadena de los paréntesis (D173). Último commit: el de D174 a D176.
- Lo siguiente: que Miguel mire en pantalla las tres mejoras de la etapa G y el
  texto en los cuatro módulos.
- Abierto: la raya del diálogo se escribe con dos guiones y el salto de línea
  con ¶ (`config.SUSTITUCIONES_TEXTO`); la semilla del sorteo es una constante,
  la misma en todas las redes, así que con pesos parecidos las redes escriben
  textos parecidos. Con cuatro redes en la ventana mínima cada muestra tiene
  16.8 píxeles, un renglón de los dos que piden 120 caracteres, medido por
  Claude Code. El paquete de una época del texto cuesta 0.26 s en la CPU con
  cuatro redes y T = 100, y el hilo visual se pone al día 0.3 s después de
  terminar, medido por Claude Code. Los atajos de 1 a 5 caracteres dan 4.40,
  3.32, 2.77 a 2.79, 2.34 a 2.39 y 2.16 a 2.22 bits por carácter, y la pérdida
  de prueba sigue bajando de la época 60 a la 100 (D165). Con
  `experimentos/contexto_texto.py`, con T = 100 la RNN simple y la GRU quedan en
  k = 1 a 0.29 y 0.23 bits del atajo de 2 caracteres, hallazgo que no se ha
  explicado.
  En las manchas "aprendió" separa poco, porque casi todas las redes
  bajan del atajo entre las épocas 1 y 14 y la diferencia está en cuánto bajan:
  con W = 132 y la semilla 42, 0.221 la RNN simple, 0.165 la GRU y 0.154 la
  LSTM. Con W = 66 y 132 los intervalos de la mejor medida entre cinco semillas
  de la RNN simple y los de la GRU y la LSTM no se enciman, y los de la GRU y la
  LSTM sí, medido por Claude Code con `atajo_manchas.txt`. Con W = 132 y cuatro
  redes en la GPU el hilo visual tarda 7.0 s en ponerse al día al terminar, y
  el rótulo de la vista de la predicción dice la época que dibuja. En la ventana mínima la vista de la predicción queda en unos
  cuarenta píxeles de alto y su leyenda pierde los nombres de las redes con
  cuatro redes. Nadie ha decidido todavía qué se enseña en clase con el R² de la
  sonda de profundidad —con la semilla 42 y 60 épocas, la celda de la LSTM llega
  a 0.89, 0.91 y 0.87 con L = 20, 40 y 80, su estado oculto a 0.81, 0.75 y 0.75,
  la GRU a 0.77, 0.75 y 0.93 y la RNN simple a 0.38, 0.54 y 0.31, medido por
  Claude Code— ni si la vista necesita alguna cifra más. El criterio de
  "aprendió" vive en `app._aprendio_en_esta_epoca`; el texto no tiene el suyo
  medido, así que de sus redes no se dice que ninguna aprendió ni que recayó, y
  sus épocas y los valores de su perilla siguen provisionales en `config.py`. Las
  manchas y el texto arrancan en la muestra cero. Con L=80 la lección
  del módulo Inicialización sale al revés que en la suma —la matriz ortogonal y
  la identidad llegan al 90 % en cuatro semillas de cinco y la de por omisión en
  ninguna— y con esa misma longitud la red de 16 unidades aprende y las de 64 y
  128 no; las dos cosas están en `experimentos/resultados/epocas_parentesis.txt`
  y hay que decidir qué se enseña con ellas. El costo de los paréntesis cabe
  sobrado en el límite de D81: el peor caso es el módulo Celda en la CPU, 10.16 s
  por época y 10.2 minutos proyectados a 60 épocas contra los 28.6 del límite,
  medido por el punto 7 de `experimentos/costo_enjambre.py` con la base de una
  red sola en la misma corrida (D101) y con el programa de Miguel abierto en la
  misma máquina. De antes sigue abierto esto: el mapa del gradiente de la LSTM
  cambia muy poco entre el estado oculto y la celda —0.4 décadas de las 12.5 de
  la escala de color, un 3 % de la rampa, medido por Claude Code—, así que al
  mover el selector solo se ve moverse la gráfica de la señal de error (D129).
  Con la ventana en su tamaño de arranque, 1 280 píxeles, el logo no cabe y no se
  ve; aparece a partir de unos 1 390, medido por Claude Code abriendo el programa
  a varios anchos. Lo que lo cambia es `config.ALTO_LOGO`. En la ventana mínima
  los mapas del panel 1 quedan en cuatro píxeles de alto —el mínimo— y lo que
  falta lo pierden las vistas: en la suma con Celda la lista de vistas queda en
  113 de los 140 de su mínimo, y el espectro, sin planos (D108); en los
  paréntesis con L=80 y Celda, en 87, y ahí las dos compuertas de la LSTM no
  caben ni sin la fila de paréntesis: la vista queda vacía con un aviso en la
  consola. En la misma ventana el título del texto generado queda pegado a su
  rótulo "época N", y con épocas de dos cifras se le encima un carácter; para
  el carácter de separación faltan 8 píxeles. Al cambiar de módulo en los
  paréntesis, un fotograma avisa en la consola que la vista no cabe. Con
  1 280×800 cada mapa de Celda mide 19 píxeles (24 antes de D174 a D176) y los
  planos del espectro 118 de lado; aparecen a partir de unos 744 píxeles de
  alto de ventana. Medido por Claude Code; el reparto se ajusta
  con `config.ALTO_FILA_INFERIOR` y `config.PROP_MAPAS_Y_SENAL`. El resalte del
  cursor es solo del panel de curvas (D118). Las corridas completas de 60 épocas
  con la ventana abierta vistas por Claude Code son las de los módulos Celda e
  Inicialización en los paréntesis con L=80; las de los otros dos módulos y las
  de la suma solo las ha visto Miguel. El hilo visual no admite la RNN de dos
  capas: `sonda.reconstruir` no acepta su copia de pesos. El tiempo por época de
  una RNN tanh con T=200 no es constante a lo largo del entrenamiento, así que
  las proyecciones de `experimentos/costo_enjambre.py` hechas con la mediana de
  seis épocas son un techo donde no hay corrida completa. A eso se suma que esta
  máquina es un escritorio y el tiempo por época de la misma red varía casi al
  doble entre dos corridas según lo que tenga abierto el navegador: por eso los
  puntos 4 y 7 miden su propia base en la misma corrida (D101) y el criterio de
  tiempo de `verificar_redondeo.py` mide las dos perillas alternando (D138). Con
  la base medida a la vez, el hilo visual no encarece la época: −4 % con dos y
  con cuatro redes en la CPU, y de −34 % a −41 % en la GPU, donde el
  entrenamiento y el hilo visual se solapan. Las demás tablas del límite de
  tiempo siguen cruzando números de corridas distintas, así que son
  orientativas; rehacerlas con una base medida a la vez es trabajo de la etapa
  que decida el enjambre de verdad.
