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

- Python 3.11, PyTorch 2.5.1, Dear PyGui 2.3.1 (las de TalleCNN; se
  confirman en §0.1 del plan).
- Entorno: conda, entorno `tallernn`.
- Ejecutar: `python <arranque>.py` con el entorno activado, sin `-u`.
  Nunca `conda run` sin `--no-capture-output`. El nombre del archivo de
  arranque se fija en §0.2.
- Arneses: `python experimentos/par.py`, desde la raíz del repositorio.
- CPU por defecto; la GPU es opción explícita.

## Archivos

Planeados; la lista definitiva sale del inventario de §0.2 del plan.

```
config.py         constantes: tamaños, perillas, épocas, tasas, umbrales
estados.py        estado de la aplicación; no importa torch
app.py            orquestación entre interfaz y estados; lanza el hilo
ui.py             construcción de la interfaz y respuesta a controles
visual.py         dibujo de los cuatro paneles a partir del paquete visual
datos.py          los cuatro problemas como tensores, con sus líneas base
modelos.py        RNN simple, LSTM, IRNN, salida, incrustación, conteo
entrenamiento.py  bucle del par, divergencia, norma del gradiente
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
- Problema, perilla, módulo y semilla solo cambian en reposo.
- Las dos redes comparten datos, permutación por época y semilla; un
  módulo cambia una sola cosa entre ellas.

## Conductas verificadas de las bibliotecas

Heredadas de TalleCNN, verificadas allí:

- Dear PyGui: un tema deshabilitado con el comodín `dpg.mvAll` y
  `enabled_state=False` no se aplica; hay que declararlo por tipo.
- `python -u` cambia la conducta del programa, no solo la consola.
- `fork()` con un hilo vivo hereda el cerrojo del búfer de stdout.
  TalleRNN no crea procesos.
- GNOME avisa "no responde" si una carga larga no cede un fotograma entre
  fases.

## Documentos

- `PROGRESO.md` — bitácora: decisiones que tocan varios archivos, lo
  observado y lo que quedó sin ejercitar.
- `TalleRNNspec.md` y `TalleRNN_Plan.md` — de arranque, no se mantienen
  al día.

## Dónde estamos

- Último commit: ninguno todavía.
- Lo siguiente: §0.1 del plan, repositorio y entorno.
