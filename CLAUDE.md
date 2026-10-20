# CLAUDE.md — TalleRNN

La forma de trabajar está en `~/.claude/CLAUDE.md` y vale aquí. Este
archivo solo lleva lo propio del proyecto. Apunta, no explica: lo que ya
explican los comentarios del código no se repite aquí.

## Qué es

Dos redes recurrentes entrenan en paralelo y difieren en una sola cosa:
el tipo de celda, la inicialización o el recorte del gradiente. Cuatro
problemas (suma, paréntesis, manchas solares, texto), cada uno con una
perilla de longitud de la dependencia. Para los cursos de IA del DASC.
El alumno debe ver cómo el gradiente se desvanece hacia los primeros
pasos en la RNN simple y no en la LSTM, y cuándo eso importa y cuándo no.

## Pila y cómo se ejecuta

- Python 3.11, PyTorch 2.5.1, Dear PyGui 2.3.1 (las del
  environment.yml de TalleCNN).
- Entorno: conda, entorno `tallernn`.
- Ejecutar: `python main.py` con el entorno activado, sin `-u`. Usa la GPU si
  hay y calcula; `--cpu` la fuerza a la CPU. Nunca `conda run` sin
  `--no-capture-output`.
- Arneses: `python experimentos/par.py`, desde la raíz del repositorio.
- GPU si existe y calcula, CPU si no; `--cpu` fuerza la CPU (D50).

## Archivos

Los que aún no existen se crean en su etapa del plan.

```
main.py           arranque, contexto dpg y bucle de dibujo manual
config.py         constantes: tamaños, perillas, épocas, tasas, umbrales
estados.py        estado de la aplicación; no importa torch
app.py            orquestación entre interfaz y estados; lanza los hilos
ui.py             construcción de la interfaz y respuesta a controles
visual.py         funciones puras de dibujo (paletas, geometría); sin torch ni dpg
visualizador.py   hilo visual: redes desde la copia de pesos; paquete visual
memoria.py        la matriz de memoria: qué entrada sigue presente en cada estado
inspeccion.py     el estado y las compuertas de una muestra, paso a paso
espectro.py       eigenvalores y mayor valor singular de la matriz recurrente
datos.py          los cuatro problemas como tensores, con sus líneas base
modelos.py        RNN simple, LSTM, IRNN, GRU, salida, incrustación, conteo
entrenamiento.py  bucle del par, divergencia, norma del gradiente, copia de pesos
sonda.py          gradiente paso a paso respecto a h_t y c_t
experimentos/     arneses de medición (par.py y los de la Etapa 2)
datos/            CSV de SILSO, el Quijote y ATRIBUCION.md
```

## Fronteras

- `ui` → `app` → `estados`, nunca al revés.
- `estados.py` nunca importa torch.
- El hilo de entrenamiento nunca toca `dpg` ni el estado de la aplicación.
- Los paquetes visuales se filtran por la clave completa (token y época),
  no solo por el token.
- Sin DataLoader con procesos: los datos son tensores en memoria.
- La sonda llama la capa paso a paso; nunca un hook sobre la salida de la
  capa completa.
- El cálculo de la matriz de memoria está en `memoria.py` y solo ahí, el del
  estado y las compuertas en `inspeccion.py`, y el de los eigenvalores y el
  mayor valor singular en `espectro.py`; el arnés de `experimentos/` los
  importa (D52).
- El estado, las compuertas y el espectro de la matriz recurrente viajan en el
  paquete de cada época; solo la matriz de memoria se pide a mano y en reposo
  (D58).
- Problema, perilla, módulo y semilla solo cambian en reposo.
- Las dos redes comparten datos, permutación por época y semilla; un
  módulo cambia una sola cosa entre ellas.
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
- `torch.set_flush_denormal(True)` cambia el modo de redondeo del hilo que lo
  llama y de ningún otro, y los hilos de trabajo de PyTorch heredan el modo del
  hilo que los creó. Pedirlo cuando el grupo de hilos ya existe deja sin
  redondear todo el trabajo que hacen ellos: medido en un tensor de 100 000 000
  de componentes subnormales con cuatro hilos, pedido después quedan 75 000 000
  sin redondear —tres cuartos exactos, uno por cada hilo que no es el
  principal— y pedido antes de la primera operación con tensores quedan cero.
  Por eso `experimentos/costo_enjambre.py` lo pide al importarse, leyendo
  `sys.argv` a mano.

- Dear PyGui: su fuente por omisión llega hasta el final del latín-1 y nada
  más. El punto medio y el signo de multiplicar se dibujan; la raya larga sale
  como una interrogación, que es lo que el panel de resumen enseñaba donde
  todavía no hay número, y la flecha tampoco está.

- `nn.GRU` escribe el paso con la compuerta de actualización pesando el estado
  ANTERIOR y no lo nuevo: `h_t = (1 - z_t) · n_t + z_t · h_{t-1}`. El artículo que
  define la GRU lo escribe al revés, con z pesando el candidato, así que la
  misma frase —"el sesgo de z en uno"— significa lo contrario en los dos sitios:
  en PyTorch deja la compuerta conservando el estado, como la de olvido de la
  LSTM abierta. Medido: con el sesgo en uno la media de z sale 0.73 y con la
  inicialización por omisión 0.50.
- `nn.GRU` aplica la compuerta de reinicio a la suma completa del estado, el
  sesgo `b_hn` incluido, y no solo al producto por la matriz:
  `n_t = tanh(W_in x_t + b_in + r_t · (W_hn h_{t-1} + b_hn))`. Escribir el paso
  con `b_hn` fuera del reinicio, que es la lectura natural de la fórmula del
  artículo, da otro estado: en una muestra de la suma con T=200 la diferencia
  máxima fue 0.058, mientras que la versión correcta reproduce la capa con un
  error de 3e-8. Lo comprueban las comprobaciones de construcción de
  `experimentos/celdas_suma.py`, con esa versión equivocada como control.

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
- `RNN_Spec.md` y `RNN_Plan.md` — de arranque, no se mantienen al día.

## Dónde estamos

- Dónde estamos: medidas las celdas del módulo Celda en la suma.
  `experimentos/celdas_suma.py` entrena una red por corrida en seis
  configuraciones —la RNN simple de la base, la GRU y la LSTM con la
  inicialización de PyTorch y con el sesgo de su compuerta de conservación en
  uno, y la receta IRNN con recorte— por T de 10, 100 y 200 y cinco semillas,
  todas de 64 unidades (D87) y con la capa de salida de la base (D88). Para
  medirlas, `modelos.py` construye GRU, `inspeccion.py` calcula sus compuertas
  de reinicio y de actualización y `espectro.py` ya no da por hecho que todo lo
  que no es LSTM tiene una sola matriz recurrente. Las 90 corridas terminaron en
  17.6 minutos en la GPU y las tablas están en
  `experimentos/resultados/celdas_suma.txt`; la interpretación la hacen Miguel y
  Claude web.
- Lo siguiente: la especificación nueva del rediseño de los módulos, donde entra
  el enjambre de hasta ocho redes en la GPU y cuatro en la CPU (D83), se decide
  con qué celdas y con qué inicialización queda el módulo Celda, y se resuelve
  qué ocupa el lugar del módulo Inicialización, que D86 deja sin efecto.
  Después, seguir el paso 7 de la ruta de D24, el recorrido por los módulos con
  T pequeña y grande (D63), y luego los otros tres problemas uno por uno, cada
  uno con sus mediciones (§2.2 y §2.4) y sus paneles; el primero pide decidir
  con qué empezar.
- Abierto: el tiempo por época de una RNN tanh con T=200 no es constante a lo
  largo del entrenamiento —sin redondeo, en la de 128 unidades caía de unos 20 s
  a unos 4 entre las épocas 25 y 27—, así que las proyecciones de
  `experimentos/costo_enjambre.py` hechas con la mediana de seis épocas son un
  techo donde no hay corrida completa. El hilo visual no admite la RNN de dos
  capas: `sonda.reconstruir` no acepta su copia de pesos. El módulo Recorte, que
  con las tres tasas medidas no explota en ningún T porque en la suma el
  gradiente se desvanece al crecer T en lugar de crecer. Las épocas de los otros
  tres problemas, su tasa del descenso de gradiente y el umbral de recorte de
  ese módulo siguen provisionales en `config.py`. Ninguna RNN simple medida
  resuelve la suma con T=200: ni las nueve configuraciones de
  `experimentos/receta_irnn.py` sin recorte ni la receta IRNN con recorte, que
  con T=200 aprende en dos semillas de cinco y diverge en dos. La GRU sí, en las
  cinco semillas y con las dos inicializaciones. `config.UNIDADES_LSTM` sigue con
  los tamaños de D6 aunque D87 pida 64 unidades en todas las celdas: el cambio
  entra con el rediseño, y mientras tanto el arnés las fuerza al construir.
  `verificar_modelos.py` no tiene fila para la GRU, porque su tabla sale de la
  especificación y la especificación no la tiene.
