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
datos.py          los cuatro problemas como tensores, con sus líneas base
modelos.py        RNN simple, LSTM, IRNN, salida, incrustación, conteo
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
- El cálculo de la matriz de memoria está en `memoria.py` y solo ahí, y el del
  estado y las compuertas en `inspeccion.py`; el arnés de `experimentos/` los
  importa (D52).
- El estado y las compuertas viajan en el paquete de cada época; solo la matriz
  de memoria se pide a mano y en reposo (D58).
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

- Dónde estamos: cerrado el hito 5 en su versión para la suma, sobre el commit
  `6b91e40`. El panel de una muestra tiene sus tres vistas —matriz de memoria,
  estado por unidad y compuertas de la LSTM—, el panel de resumen dice cómo acabó
  cada red, y el detector de divergencia ya no marca a una red que rebota por
  debajo de la línea base.
- Lo siguiente: el paso 6 de la ruta de D24, los otros tres problemas uno por
  uno, cada uno con sus mediciones (§2.2 y §2.4) y sus paneles. El primero pide
  decidir con qué empezar.
- Abierto: el módulo Recorte, que con las tres tasas medidas no explota en ningún
  T porque en la suma el gradiente se desvanece al crecer T en lugar de crecer.
  Las épocas de los otros tres problemas, su tasa del descenso de gradiente y el
  umbral de recorte siguen provisionales en `config.py`.
