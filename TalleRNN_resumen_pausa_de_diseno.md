# TalleRNN — Resumen de la pausa de diseño

16 de octubre de 2026 · preparado en Claude web con Miguel Ángel Norzagaray Cosío

## Para qué es este documento

Arranca una sesión nueva de Claude web. Recoge lo que se decidió, lo que se midió y lo que quedó abierto en la pausa de diseño que siguió al recorrido de la suma (el paso 7 de la ruta de D24). Con él se escribe en la sesión nueva una especificación de arranque nueva y su plan. `RNN_Spec.md` (v0.3) y `RNN_Plan.md` ya no describen la herramienta en lo central: hablan de dos redes y de tres módulos que cambian varias cosas a la vez.

Las reglas de trabajo están en `CLAUDE_web.md`, en el `CLAUDE.md` global y en el `CLAUDE.md` del proyecto; no se repiten aquí.

Quién vio o midió cada cosa:

- "Medido": lo midió Claude Code en la PCU (PC-Norzagaray: Intel i5-7400 de 4 núcleos, 32 GB, RTX 3060, Linux, PyTorch 2.5.1, Dear PyGui 2.3.1).
- "Visto": lo vio Miguel en pantalla.
- "Leído en capturas": lo leyó Claude web en las capturas de Miguel, a veces contando píxeles.
- "Inferido": no está medido.

## Estado del repositorio

- Último commit conocido: `6ef2eb9` (triángulos bajo el piso de la curva de la señal de error, y ejes logarítmicos con al menos dos marcas). Antes: `f93d44c` (redondeo de subnormales), `9d20967` (arnés de costo del enjambre y D81), `804f28e` (norma de g_t sin subdesbordamiento y tres correcciones de lectura).
- La suma está completa con el par de redes: los cuatro paneles, los tres módulos, la sonda, la matriz de memoria, la inspección y el resumen (hitos 4 y 5 de `PROGRESO.md`, y el paso 6 de la ruta de D24).
- Miguel recorrió la suma en los tres módulos con T pequeña y grande (paso 7, D63). Ahí empezó la pausa.

## Por qué hubo que parar

Al recorrer la suma salió que cada módulo cambiaba más de un hiperparámetro, y que la base cambiaba de un módulo a otro:

- Celda cambiaba el tipo de celda y las unidades: RNN simple de 64 contra LSTM de 32, para igualar parámetros (§3.1 de la especificación, D6).
- Inicialización cambiaba cuatro cosas: la activación, la matriz recurrente, los sesgos y la escala de los pesos de entrada (D10). Además entrenaba con recorte.
- Recorte cambiaba una sola cosa dentro del par, pero entrenaba con SGD, y los otros dos módulos con Adam.

La misma RNN, con la misma semilla y T=10, aprendió en la época 15 en Celda, en la 11 en Inicialización y no aprendió en Recorte (visto). Se llamaba distinto en cada módulo: "RNN simple", "RNN por defecto" y "sin recorte". Un alumno no podría explicar esa diferencia con lo que muestra la pantalla.

Además, la herramienta entrenaba siempre dos redes por una suposición de costo que la medición desmintió (ver más abajo).

## Decisiones de esta sesión

Decididas por Miguel:

1. **El principio de la suite rige en TalleRNN**, como en TalleRNA, TalleRNAmulti y TalleCNN: redes idénticas que difieren en un único hiperparámetro, para ver su efecto en el entrenamiento. No se aceptan entrenamientos con más de un hiperparámetro modificado. Todavía no está en `DECISIONES.md`; va en la especificación nueva.
2. **Enjambres en lugar de pares**: hasta 8 redes en GPU y hasta 4 en CPU, como TalleCNN (D83, sin implementar).
3. **Límite de tiempo**: una corrida completa no dura más que el peor caso de TalleCNN, unos 28.6 minutos en la CPU (D81; §2.6 de `TalleCNNspec.md`).
4. **Los subnormales se redondean a cero en todo el proceso** (D82, implementado en `f93d44c`). Modifica la explicación de D41: el rosa del mapa marca un gradiente que es cero en todas sus componentes en la aritmética que usa el programa, que redondea a cero lo que baja de 2⁻¹²⁶.
5. **Triángulos en el borde inferior** para los valores de la curva de la señal de error que bajan del piso de 1e-12, en rosa si son cero (D84, implementado en `6ef2eb9`).
6. Dos decisiones del commit `804f28e`:
   - la norma de g_t se calcula sin subdesbordamiento, y el rosa marca solo gradientes que son cero de verdad;
   - la fila "aprendió" del resumen distingue "todavía no", durante la corrida, de "no aprendió", al terminar.

   Son D79 (la norma de g_t, calculada en doble precisión) y D80 (la fila "aprendió"). D82 precisa D79.

Aceptado por Miguel como punto de partida, sin decidir en detalle: el borrador de módulos de más abajo, con su base.

## El principio, en reglas

Tres reglas, propuestas por Claude web a partir de TalleCNN, para escribirlas en la especificación nueva:

1. Hay una configuración base, completa y visible en pantalla, que es la misma para todas las redes del enjambre y para todos los módulos.
2. Un módulo es un hiperparámetro, y las redes difieren solo en su valor. Lo que ese hiperparámetro no toca empieza igual en todas; esto generaliza D9.
3. Lo que resulta de cambiar el hiperparámetro, como el número de parámetros o el tiempo por época, se muestra pero no cuenta como segunda diferencia.

Cinco convenciones de la suite, leídas en `TalleCNNspec.md` y en los README de TalleRNA y TalleRNAmulti:

- **La base fija se escribe en la barra global**, en notación compacta y con el optimizador: `Conv(8)→Pool→Conv(16)→Pool→FC(64)→10 · Adam` (§3.1).
- **El optimizador es el entorno, no una variable**: Adam en toda la aplicación, con la misma tasa en todos los módulos (§4.4).
- **Si cambiar un hiperparámetro arrastra otro, el otro se fija**: en el módulo Filtros se conserva la proporción 1:2 entre capas (§6.2).
- **Cada modelo se rotula por su valor** ("kernel 5×5"), y lo que resulta de ese valor se muestra como consecuencia en el panel 4 (§10.1).
- **Las excepciones se declaran**: Variantes abandona a propósito la variable única, y la especificación pide decírselo al alumno (§6.5); TalleRNA tiene un módulo Experimentos con combinaciones fijas.

## Borrador de módulos (punto de partida, sin medir)

Base: RNN tanh de 64 unidades, Adam, sin recorte, con los pesos por omisión de PyTorch. Cada módulo tiene casillas para elegir sus valores, con un mínimo de dos, como en TalleCNN.

| Módulo | Valores | Precedente en la suite | Lección que se espera (sin medir) |
|---|---|---|---|
| Celda | RNN simple, GRU y LSTM, las tres de 64 unidades | Pooling de TalleCNN | La LSTM conserva y la RNN simple no; la GRU, por ver |
| Unidades | 16, 32, 64 y 128 | Filtros de TalleCNN | Más unidades no alargan la memoria: el factor por paso al nacer es 1/√3 sin importar las unidades. La RNN de 128 tiene casi los parámetros de la LSTM de 64 |
| Inicialización | La matriz recurrente por omisión, ortogonal e identidad, con tanh | Inicialización de TalleRNA | Si iniciar cerca de uno basta sin cambiar la activación |
| Activación | tanh y ReLU, las dos que admite `nn.RNN` | Activación de TalleRNA | Saturación contra explosión. TalleCNN no repitió este módulo porque TalleRNA lo cubre; en una red recurrente su papel es otro |
| Capas | 1, 2 y 3 | Profundidad y Topología | Por ver. El hilo visual no admite hoy más de una capa |

Fuera del borrador:

- **Recorte.** Con Adam como entorno fijo, y sin explosión en la suma, no tiene qué enseñar. La falta de explosión se midió con SGD. Se reconsidera cuando se midan los otros problemas.
- **La receta IRNN** (ReLU, matriz identidad, sesgos en cero y pesos de entrada pequeños) cambia cuatro cosas. Sugerencia de Claude web, no decidida: perderla, y que Inicialización y Activación cuenten cada mitad, salvo que la inicialización con tanh no enseñe nada. La alternativa es un módulo declarado como excepción, al estilo de Variantes.

Sin decidir: si el sesgo de olvido en uno de la LSTM (D48) es parte de cómo se define "LSTM" en la herramienta, escrito en su rótulo, como "None (stride=2)" en el Pooling de TalleCNN. Es la propuesta de Claude web. D48 midió que con ese sesgo la LSTM aprende la suma con T=100 en diez de diez semillas, contra cuatro sin él.

## Lo que se midió en esta sesión

### Costo de entrenar más de dos redes

Arnés `experimentos/costo_enjambre.py`, en la suma, con 10 000 muestras en lotes de 128.

- En la GPU, el tiempo de una época por red casi no depende del tipo ni de T: de 0.17 a 0.26 s.
- En la CPU sí depende, y mucho más sin el redondeo de los subnormales (ver la sección siguiente).
- El hilo visual calcula en cada época, por red, la sonda, el estado, las compuertas y los eigenvalores, siempre en la CPU. Le toma de 0.07 a 0.14 s por red con T=200. Nunca se atrasó mientras se entrenaba, ni con 8 redes en GPU ni con 4 en CPU.
- La matriz de memoria cuesta de 0.8 a 12.5 s por red; el caso más caro es la LSTM de 64 con T=200, con sus dos estados.
- En la GPU, el entrenamiento y el hilo visual corren a la vez y sus tiempos no se suman. En la CPU sí se suman (diferencia medida de −1 %).

Duración de una corrida de 60 épocas, con el redondeo:

- GPU: nada pasa de 2.1 minutos, ni con 8 redes y T=200.
- CPU con 4 redes: cabe todo. El peor caso es la RNN de dos capas con T=200: 19.1 minutos.
- CPU con 8 redes: cabe todo con T de hasta 100. Con T=200 caben solo la RNN tanh de 64 (20.2 minutos) y la LSTM de 32 (18.8 minutos).

Solo la suma está medida. Paréntesis, manchas y, sobre todo, texto pueden cambiar las cuentas. El arnés queda para repetir la medición, también en la Victus.

### Los subnormales

En la CPU, al pasar de T=100 a T=200, el tiempo por época de las RNN tanh se multiplicaba por entre 5 y 10, y el de la LSTM de 64 por 2. La causa, medida: el gradiente desvanecido de las RNN tanh llega a los subnormales de float32 (por debajo de 2⁻¹²⁶), y en el i5-7400 cada operación con un subnormal es mucho más lenta que una normal. Con el redondeo a cero, los factores bajan a entre 1.95 y 2.00, y la pérdida sale idéntica bit a bit, también en una corrida completa de 60 épocas.

Sin el redondeo, el tiempo por época no es constante. La RNN tanh de 128 con T=200 tarda de 19 a 23 s por época hasta la época 24, se derrumba entre la 25 y la 27, y se queda en 3.9 s. Con el redondeo tarda 3.9 s de principio a fin.

Con T=200, semilla 42 y los pesos de la época cero, los pasos con g_t cero de la RNN simple pasaron de 14 a 45, de 200, con el redondeo.

`torch.set_flush_denormal(True)` solo cambia el hilo que lo llama, y en Linux los hilos nuevos heredan el modo del hilo que los crea. Por eso se pide lo primero de `main()`; lo verifica `experimentos/verificar_redondeo.py`. En Windows no está verificado.

### La norma de g_t

El rosa de la época cero con T=100 no era un gradiente cero. Sus componentes valían de 1e-24 a 2e-23, números normales de float32. Lo que daba cero era la norma calculada en float32: los cuadrados de las componentes se redondeaban a cero. Corregido en `804f28e`.

## Lo que se reutiliza de TalleCNN

Su maquinaria del enjambre costó mucho trabajo y ya funciona. Se reutiliza, no se rediseña:

- la generación del enjambre por módulo, con el tope por dispositivo y la misma semilla para todos (§5);
- la selección de valores con casillas: el mínimo de dos, el rechazo al pasar del tope, y las reglas viviendo en el motor y no en la interfaz (D158 a D163);
- el hilo visual: sus dos colas, la clave que viaja sin interpretarse, la clave de petición separada de la de repintado, el cierre ordenado de los hilos y el aviso si el hilo visual muere (§13.3 a §13.6);
- la gestión manual de callbacks de Dear PyGui (D118);
- la selección de un modelo con clic en su curva o en su celda (D146 a D148);
- las paletas por módulo, sin usar un mismo color en dos papeles (§11, D85).

**Una diferencia que no se copia.** El hilo visual de TalleCNN drena su cola y se queda solo con la última petición (D46). El de TalleRNN no descarta ninguna, porque cada época es una fila del mapa de gradiente (D30).

Sugerencia de reparto con varias redes, por analogía con TalleCNN, que calcula el Grad-CAM de todos los modelos y los feature maps solo del seleccionado:

- la sonda se calcula para todas las redes, porque cada una necesita su fila en el mapa;
- el estado, las compuertas, los eigenvalores y la matriz de memoria se calculan solo para la red seleccionada.

El primer prompt funcional del rediseño lleva en sus lecturas los módulos del enjambre de TalleCNN junto con los de TalleRNN.

## Lo abierto, en orden

1. **Medir el borrador de módulos en la suma, sin interfaz**, como hizo el plan original antes de construir paneles. La pregunta por cada módulo es si su lección aparece: la GRU, las unidades de 16 a 128, la inicialización ortogonal y la identidad con tanh, y ReLU con la inicialización por omisión. Capas va aparte (punto 4).
2. **La interfaz para varias redes.** Los paneles están hechos para dos: dos mapas de gradiente apilados, dos matrices de memoria, dos planos de eigenvalores, y una fila de triángulos por red bajo la curva (D84). Falta decidir:
   - dónde van las casillas del módulo: en TalleCNN están en el panel 3, que aquí es de inspección;
   - cómo se selecciona una red;
   - la paleta de cada módulo;
   - qué se calcula y se dibuja solo para la red seleccionada;
   - el resumen con hasta 8 columnas;
   - la barra global con la base.

   Dos correcciones de lectura de las vistas actuales esperan al rediseño:
   - la cuenta "×64" del plano de eigenvalores queda más cerca de otro punto que del suyo;
   - el rótulo de la matriz de memoria va dentro de la matriz en una red y fuera en la otra; D61 dice que va dentro.
3. **Los otros tres problemas, revisados con el principio.** El texto se dimensionó para igualar parámetros (§2.4 del plan), y eso pierde su razón de ser. Sus tamaños, sus épocas y la tasa de aprendizaje siguen provisionales en `config.py`.
4. **Capas.** El hilo visual no admite redes de dos capas en tres sitios: `sonda.reconstruir`, `sonda.recorrer` y `memoria.estados_de`. Además, `espectro.espectro_de_la_red` devuelve en silencio los eigenvalores de la primera capa, sin avisar que hay otra.
5. **Windows.** Hay que verificar que el redondeo alcanza a todos los hilos. Hasta donde sabe Claude web, sin haberlo verificado, en Windows un hilo nuevo no hereda el modo de punto flotante del que lo crea. Si PyTorch no acepta el redondeo, el programa avisa solo por consola y sigue.
6. **Qué partes del código suponen exactamente dos redes.** Sale dentro del primer prompt funcional del rediseño, no como inventario aparte.

## Lo que se vio en el recorrido de la suma

- **Celda.** Con T=10 aprenden las dos: la RNN simple en la época 15 y la LSTM en la 8. Con T=100, la LSTM aprende en la época 36 y termina en 0.0030; la RNN simple no aprende y termina en 0.1620, contra 0.1667 de la línea base. Lo midió Claude Code (hito 5) y Miguel lo vio igual.
- **La hipótesis de §4.1 de la especificación quedó vista por Miguel:** la compuerta de entrada de la LSTM se abre en las marcas. En la unidad 14 vale 0.772 en las marcas contra 0.037 fuera, y su compuerta de olvido está cerca de uno, con media 0.985 (medido).
- **Inicialización, con el diseño viejo.** Con T=100, la IRNN aprende en la época 25 y termina en 0.0014; la RNN por defecto no aprende y termina en 0.1504. Con la semilla 42, la IRNN aprendió antes que la LSTM de Celda, aunque es una sola semilla.
- **Recorte, con el diseño viejo.** No explota en la suma con ningún T. Con T=10 ninguna de las dos redes aprende con SGD; con T=200 las dos dan lo mismo.

## Hallazgos para clase

- **El factor por paso al nacer.** Con la inicialización de PyTorch, las entradas de la matriz recurrente son uniformes entre −1/√H y 1/√H, con H el número de unidades. Su varianza es 1/(3H), y el radio del disco de eigenvalores es √(H · 1/(3H)) = 1/√3 ≈ 0.58, sin importar H (cuenta). El panel 1 da ×0.58 en la época cero (medido). De t=10 a t=1 hay 9 pasos hacia atrás: 0.58⁹ ≈ 0.007. Con T=100 hay 99: 0.58⁹⁹ ≈ 4e-24. Comparando los factores de la época 60 con T=100, una diferencia de 0.77 contra 1.00 son once órdenes de magnitud en 99 pasos.
- **El mismo producto en los dos sentidos.** La matriz de memoria mide ∂h_t/∂x_s, y el gradiente que llega al paso s es ∂L/∂h_s. Aquí h_t es el estado en el paso t, x_s la entrada del paso s y L la pérdida. Los dos contienen ∂h_t/∂h_s = (D_t W)(D_{t−1} W)⋯(D_{s+1} W), con W la matriz recurrente y D_k la diagonal de derivadas de tanh en el paso k. Que la red olvide hacia adelante y que la señal no llegue hacia atrás es el mismo producto que se encoge (cuenta).
- **La matriz de memoria en la época cero depende solo de la distancia t − s.** Da las mismas cifras en todas las filas, con T=10 y con T=100, y en dos muestras distintas (leído en capturas). Inferido: con los pesos iniciales, la red se comporta casi como un sistema lineal.
  - La RNN simple escribe fuerte, con la diagonal en unos 0.65, y olvida rápido, entre 0.5 y 0.55 por paso.
  - La LSTM escribe débil, con unos 0.12; inferido, porque dos compuertas medio abiertas dan la cuarta parte. Olvida despacio, unos 0.8 por paso, algo más que σ(1) ≈ 0.73 del sesgo de olvido; σ es la función logística.
  - Las dos curvas se cruzan entre 4 y 5 pasos de distancia (leído en capturas).
  - Con T=100, la banda de la RNN simple llega al piso de 1e-3 a 10 pasos de la diagonal, y la de la LSTM a unos 22, como se había predicho (leído en capturas).
- **Los eigenvalores no cuentan toda la historia.** Con T=100, la RNN por defecto termina con su mayor módulo en 1.450 y su mayor valor singular en 2.763, y aun así su factor por paso es ×0.94 (visto). Son tres números que miden tres cosas distintas.
- **La señal llega por escalones antes de que la red aprenda.** En la LSTM con T=100, la señal que llega al primer paso fue (leído en capturas):
  - unos 1e-8.5 en las épocas 0 a 15;
  - unos 1e-2.5 en la época 21, con la pérdida saliéndose por arriba de la escala;
  - unos 1e-5.5 de la época 22 a la 28;
  - entre 1e-4 y 1e-3 de la 30 a la 34;
  - unos 1e-1 desde la 35, cuando la pérdida cae.
- **La norma del gradiente de la LSTM sube unas veinte veces cuando la red aprende** (visto). Inferido: el gradiente respecto a los pesos suma lo que aporta cada paso, y desde que la señal llega a los cien pasos, aportan los cien. No es la explosión que buscaba el módulo Recorte.
- **Los subnormales.** En la CPU, el gradiente que ya no sirve para nada es el que más tiempo cuesta, y redondearlo a cero no cambia lo que la red aprende (medido). Inferido: sin el redondeo, el tiempo por época es un termómetro indirecto del desvanecimiento. `experimentos/costo_enjambre.py` lo demuestra sin abrir la herramienta.
- **La norma que se subdesborda.** Un gradiente cuyas componentes valen 1e-24 está formado por floats normales, pero la raíz de la suma de sus cuadrados, calculada en float32, da cero (medido).

## Para empezar la sesión nueva

Archivos que conviene subir: este resumen, `CLAUDE_web.md`, el `CLAUDE.md` del proyecto, `DECISIONES.md`, `PROGRESO.md`, `RNN_Spec.md`, `RNN_Plan.md` y `TalleCNNspec.md`.

Lo primero es escribir con Miguel la especificación de arranque nueva de TalleRNN a partir de este resumen, y su plan. El plan empieza por la medición del borrador de módulos (punto 1 de lo abierto).
