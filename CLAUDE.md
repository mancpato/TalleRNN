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
- Ejecutar: `python main.py` con el entorno activado, sin `-u`. Nunca
  `conda run` sin `--no-capture-output`.
- Arneses: `python experimentos/par.py`, desde la raíz del repositorio.
- CPU por defecto; la GPU es opción explícita.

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

## Documentos

- `DECISIONES.md` — una línea por decisión; no se poda.
- `PROGRESO.md` — una entrada por hito.
- `RNN_Spec.md` y `RNN_Plan.md` — de arranque, no se mantienen al día.

## Dónde estamos

- Dónde estamos: cerrada la subtarea §1.2 sobre el commit `5de7e15`.
  Las tres redes se construyen con el número de parámetros de la
  especificación y `experimentos/verificar_modelos.py` pasa entero: la
  solución a mano de la suma da un error máximo de 1.2e-07 con T=200.
- Lo siguiente: §1.3 del plan, el entrenamiento del par.
- Abierto: en los paréntesis, la profundidad media a lo largo de la
  cadena distingue las clases (D3); se acepta y no se corrige. La tabla
  de §3.1 de `RNN_Spec.md` da los conteos del texto con el vocabulario
  estimado y ya no corresponde (D6).
