# TalleRNN

Visualizador interactivo de enjambres de redes neuronales recurrentes, para uso
didáctico. Parte de la SuiteRNA, junto con TalleRNA, TalleRNAmulti y TalleCNN.
Desarrollado en el Departamento Académico de Sistemas Computacionales (DASC),
Universidad Autónoma de Baja California Sur (UABCS).
<img src="TalleRNN.png" alt="Pantalla de ejemplo" width="700">

## Descripción

TalleRNN entrena a la vez un grupo de redes recurrentes, el **enjambre**, que son idénticas salvo en un solo hiperparámetro, y muestra en pantalla qué le pasa al gradiente dentro de cada una.

La pregunta central es esta: cuando la red tiene que recordar algo de muchos pasos atrás, ¿le llega la señal de error a esos pasos? En la RNN simple la señal se desvanece hacia los primeros pasos; en las redes con compuerta (GRU y LSTM), no. El programa deja ver cuándo eso importa y cuándo no.

Está pensado para alumnos y para profesores que empiezan con estas redes, cada uno en su propia máquina, solo o en pareja. Este archivo no sigue un recorrido único: está organizado por **preguntas**, y cada pregunta dice cómo configurar el programa, qué mirar, qué se espera ver y por qué pasa.

## Requisitos

- Python 3.11
- PyTorch 2.5.1
- Dear PyGui 2.3.1

GPU opcional: el programa usa la GPU si hay una con CUDA que funcione, y si no, la CPU; `python main.py --cpu` obliga a usar la CPU. En la GPU caben hasta 8 redes en el enjambre; en la CPU, hasta 4.

## Hardware y tiempos

El límite de diseño es que una corrida completa de TalleRNN no dure más que el peor caso de TalleCNN en la CPU, 28.6 minutos. Las corridas de la tabla de abajo caben en ese límite.

### Expectativas de tiempo

Corrida completa de 60 épocas con la perilla más larga de cada problema. El rango va del módulo más barato (Activación, 2 redes) al más caro (Celda en la CPU, Unidades en la GPU):

| Problema | CPU | GPU |
|---|---|---|
| Paréntesis, L=80 | 3.0–10.2 min | 0.4–0.9 min |
| Manchas solares, W=132 | 1.1–3.2 min | 0.1–0.2 min |
| Texto, T=100 | 4.2–12.9 min | 0.5–1.0 min |
| Suma, T=200, cuatro LSTM de 64 unidades | 23.2 min | 1.2 min (2.3 min con 8) |

En la suma no se midió el enjambre de cada módulo. La fila de la suma es un enjambre de cuatro LSTM, más redes y más caras que las de cualquier módulo de la suma, así que sirve de techo.

Cada cifra es el tiempo por época medido durante 10 épocas, con el entrenamiento y los cálculos de las vistas corriendo a la vez, multiplicado por 60. Medido con `experimentos/costo_enjambre.py` (puntos 4, 7, 8 y 9) en: Intel Core i5-7400 de 4 núcleos, 31 GB de RAM, NVIDIA RTX 3060 de 12 GB, Ubuntu 22.04, PyTorch 2.5.1+cu121. Con lo medido guardado, `python experimentos/costo_enjambre.py --solo-tablas` escribe las tablas completas. En un escritorio, el tiempo por época de la misma red puede variar casi al doble entre dos corridas según lo que esté abierto al mismo tiempo.

## Instalación

```bash
conda env create -f environment.yml
conda activate tallernn
```

`environment.yml` instala Python 3.11, PyTorch 2.5.1 con CUDA 12.1, NumPy, Pillow y Dear PyGui 2.3.1.

## Datos

Los datos vienen en la carpeta `datos/` y no se descarga nada. La suma y los paréntesis se generan al arrancar; las manchas solares y el texto se leen de esa carpeta.

- La serie de manchas solares es del WDC-SILSO, Royal Observatory of Belgium, Bruselas, publicada bajo la licencia CC BY-NC 4.0.
- El Quijote es la edición de Project Gutenberg, de dominio público.

Los detalles están en `datos/ATRIBUCION.md`.

## Uso

```
conda activate tallernn
python main.py
```

Sin GPU:

```
python main.py --cpu
```

El tamaño de ventana recomendado es 1 428×909 píxeles. La ventana se puede achicar hasta 1 100×720, para que quepa en pantallas de 768 píxeles de alto; ahí algunas vistas del panel 1 no caben, y en lugar de dibujarse escriben "agranda la ventana para ver esta vista".

## Interfaz

| Panel | Contenido |
|-------|-----------|
| 1 — Gradiente en el tiempo | Mapas de la señal de error de cada red, la señal de error de la época actual y las vistas de la red seleccionada |
| 2 — Curvas | Medida de prueba de cada red con sus líneas de referencia y el umbral de «aprendió», y la norma del gradiente |
| 3 — Controles | Botón principal y una casilla por red, con su medida y si aprendió, recayó o divergió |
| 4 — Resumen | Cuántas redes aprendieron, la mejor red y una tabla por red |

### Cómo leer la pantalla

**Arriba.** El problema con su perilla, la semilla y el botón **Dado** para sortear otra. Debajo, qué resuelve el problema y, en el tercer renglón, si la perilla fuerza la dependencia o solo fija el contexto. A la derecha, la base en notación compacta con los valores del módulo, y el dispositivo. Después, los botones de los módulos y una línea que dice qué varía el módulo elegido.

**Panel 1, gradiente en el tiempo.**

- **Mapas.** Hay uno por red. Cada fila es una época, de la 0 (antes de entrenar) hacia abajo, y cada columna un paso de la secuencia. El color es el tamaño de la señal de error en ese paso: amarillo es 1, morado oscuro es 10⁻¹² o menos, y **rosa es cero exacto**. Donde una red se ve oscura o rosa a la izquierda, a sus primeros pasos no les llega señal de error, así que el entrenamiento no tiene cómo mejorar lo que la red hace con ellos.
- **Selector entre el estado oculto h y la celda c.** Solo cambia lo de la LSTM, que es la única con dos estados. En los mapas la diferencia entre h y c es pequeña y casi no se ve; se nota en la gráfica de la señal de error.
- **Señal de error de la época actual.** Una curva por red, en escala logarítmica, con el mismo eje de pasos que los mapas. La leyenda da el **factor por paso** de cada red (ver más abajo). La curva discontinua es la de la época 0 de la red seleccionada, para comparar lo que la red hace ahora con lo que hacía al nacer. Las tiras bajo la gráfica marcan los pasos donde la señal de cada red queda por debajo del piso de la escala.
- **Vistas de la red seleccionada,** con su selector. Debajo del selector va la muestra que se está mirando y lo que predice la red; la muestra se puede cambiar en cualquier momento. Los triángulos bajo las vistas marcan los pasos que la red debe recordar: las dos marcas de la suma, o la primera violación de los paréntesis. En los paréntesis la cadena va escrita en el renglón "cadena:" y, si cabe, alineada con los pasos debajo de las vistas.

Cada vista lleva en su título la pregunta que responde. Los nombres técnicos, para buscar en la literatura, son estos:

| Vista | Pregunta en pantalla | Nombre técnico |
| --- | --- | --- |
| mapas y señal de error | ¿Hasta qué paso llega la señal de error? | norma del gradiente de la pérdida respecto al estado oculto en cada paso, g_t = ‖∂L/∂h_t‖, en la retropropagación a través del tiempo |
| matriz de memoria | ¿Cómo influye cada entrada en los estados posteriores? | norma de la jacobiana del estado del paso t respecto a la entrada del paso s, ‖∂h_t/∂x_s‖ |
| estado por unidad | ¿Cómo cambia cada unidad a lo largo de la muestra? | activaciones del estado oculto (o de la celda) por unidad y por paso |
| compuertas | ¿Cuánto abre cada compuerta en cada paso? | valores de las compuertas, entre 0 y 1, por unidad y por paso: entrada y olvido en la LSTM, reinicio y actualización en la GRU |
| espectro | ¿Cómo cambió el espectro de la matriz recurrente desde la época 0? | eigenvalores de la matriz recurrente W y su mayor valor singular |
| profundidad leída (paréntesis) | ¿Se puede recuperar del estado la profundidad de los paréntesis? | sonda lineal sobre el estado, con su R² medido en cadenas que no entraron al ajuste |
| predicción (manchas) | ¿Sigue la predicción al ciclo en los años que la red no vio? | predicción sobre el tramo de prueba contra la serie real |
| texto generado (texto) | ¿Qué escribe la red al seguir el libro? | muestreo autorregresivo con temperatura 1 |

Detalles de algunas vistas:

- **Matriz de memoria.** Cuesta unos segundos, así que no se calcula sola: hay que pulsar **Calcular la matriz** con el enjambre en reposo o detenido. Vale la pena pulsarlo: es la única vista que dice qué guarda la red. Cada fila es un estado (t) y cada columna una entrada (s); el triángulo gris de arriba a la derecha es donde la entrada todavía no había ocurrido.
- **Espectro.** Dos planos complejos: la matriz recurrente al nacer y ahora. Los puntos son los eigenvalores, el círculo gris continuo es el círculo unitario y el círculo punteado tiene por radio el mayor valor singular. Ese círculo no es parte del espectro: dice cuánto puede estirar la matriz en un solo paso, mientras que los eigenvalores dicen qué pasa a la larga. Qué son unos y otros lo explica BasicRNA. Solo existe en la RNN simple; la GRU y la LSTM apilan varias matrices y la vista lo dice.
- **Profundidad leída.** Una curva por red con la profundidad que se lee de su estado, encima de la profundidad real. La lectura es lineal y la misma en todos los pasos, como la de un contador. Su **R²** es la fracción de la variación de la profundidad real que la lectura explica: 1 es una lectura perfecta y 0 es no leer nada mejor que la profundidad media. Se mide en cadenas que no entraron al ajuste, así que una R² alta no sale de ajustar de más. Una lectura no lineal podría recuperar más de lo que esta vista muestra.
- **Texto generado.** No es de la red seleccionada sino de todas. En cada época, cada red lee la ventana de la muestra elegida y escribe los 120 caracteres que siguen, sorteando cada uno con las probabilidades que ella misma da. Arriba va lo que de verdad sigue en el libro, rotulado "el libro". El salto de línea se escribe ¶ y la raya del diálogo, --.

**Panel 2, curvas.** La medida de prueba de cada red con sus líneas de referencia, y la norma del gradiente respecto a todos los parámetros. La recta punteada de puntos finos es el **umbral de «aprendió»**, con el mismo trazo en los cuatro problemas. El número grande es la época actual.

**Panel 3, controles.** El botón principal (Entrenar enjambre, Detener, Continuar, Reiniciar) y las casillas. Cada casilla da la medida actual de su red y si aprendió, recayó o divergió. Debajo, lo que es igual en todas las redes.

**Panel 4, resumen.** Cuántas redes aprendieron, divergieron, no aprendieron o todavía no; la mejor red, y una tabla por red con estas columnas:

- la medida de prueba (en los paréntesis, el acierto con L y con 2L);
- la época en que aprendió (un **!** quiere decir que después recayó);
- los parámetros;
- cuántos números pasan de un paso al siguiente (la LSTM pasa h y c);
- el factor por paso;
- los segundos por época.

**Seleccionar una red.** Clic en su mapa, en su curva o en el cuadro de color de su casilla. La seleccionada lleva la marca **»**.

## Módulos

Un **módulo** elige qué hiperparámetro cambia entre las redes del enjambre. Cada red es una copia de la base con ese único cambio; todo lo demás, incluida la semilla y el orden de los datos, es igual en todas. Lo que resulta del cambio, como el número de parámetros, se muestra en el panel 4 pero no cuenta como segunda diferencia.

| Módulo | Valores | Qué cambia |
| --- | --- | --- |
| Celda | RNN simple, GRU, LSTM | el tipo de celda recurrente |
| Unidades | 16, 32, 64, 128 | el número de unidades de la RNN simple |
| Inicialización | por omisión, ortogonal, identidad | la matriz recurrente con que empieza la red |
| Activación | tanh, ReLU | la función de activación |

Las casillas del panel 3 permiten dejar fuera alguna red del módulo.

## Problemas disponibles

Cada problema tiene una **perilla** y líneas de referencia en las curvas, para que "no aprendió" se vea como una curva pegada a una recta conocida.

La perilla no significa lo mismo en todos. En la suma y en los paréntesis **fuerza la dependencia**: la red no puede resolver el problema sin recordar algo de por lo menos T/2 o L/2 pasos atrás. En las manchas y en el texto solo fija el **contexto disponible**: cuántos pasos tiene la red a la vista, sin obligarla a usarlos todos. El tercer renglón de la barra de arriba lo recuerda en cada problema. La suma y el texto usan la misma letra, T, con estos dos sentidos distintos.

**Suma.** La red lee T pares (un número y una marca) y al final debe dar la suma de los dos números marcados. Una marca cae en cada mitad de la secuencia. Perilla: T = 10, 25, 50, 100 y 200. Referencias: predecir la media (error 1/6 ≈ 0.167) y sumar todo sin mirar las marcas (1/6 − 1/(3T), que con T=10 es 0.133).

**Paréntesis.** La red lee L paréntesis y al final dice si la cadena está balanceada. En las cadenas no balanceadas, la profundidad baja de cero en la primera mitad y después la cadena se recupera: la red tiene que recordar esa violación hasta el final. Perilla: L = 20, 40 y 80. Referencias: acierto del 50 % y entropía cruzada ln 2. La tabla da además el acierto con cadenas de longitud 2L.

**Manchas solares.** La red ve W meses de la serie mensual de manchas solares y predice el valor 12 meses después. Perilla: W = 12, 36, 66 y 132 (el ciclo solar dura unos 132 meses). La medida es el error cuadrático dividido entre la varianza de la serie anterior a septiembre de 1986, cuando empieza el tramo de prueba. Referencias: la persistencia (predecir que en un año habrá lo mismo que hoy, 0.479) y una regresión lineal sobre la misma ventana.

**Texto.** La red lee T caracteres del Quijote y, en cada paso, predice el carácter que sigue. Perilla: T = 25, 50 y 100. El vocabulario tiene 92 símbolos (letras mayúsculas y minúsculas, con y sin acento, dígitos, signos de puntuación, el espacio y el salto de línea). La medida es la pérdida de prueba en **bits por carácter**: cuántas preguntas de sí o no harían falta, en promedio, para adivinar el carácter siguiente. Adivinar al azar entre 92 símbolos cuesta log₂ 92 ≈ 6.52 bits. Referencias: predecir con la **frecuencia de cada carácter**, sin mirar nada de lo anterior (4.40 bits), y el **atajo de 3 caracteres**, que predice cada carácter con los dos anteriores contando en el texto de entrenamiento qué suele venir después de cada par. En las curvas, la línea punteada del color de cada red es su pérdida de entrenamiento, también en bits; si se separa mucho por debajo de la de prueba, la red se está aprendiendo el texto de entrenamiento y no el idioma. El mapa del panel 1 es el gradiente de la pérdida del **último carácter** de la ventana, el único que depende de los T caracteres leídos.

## Arquitectura base

La **base** es una RNN simple con activación tanh, 64 unidades y una capa, con los pesos iniciales que da PyTorch. Entrena con Adam (tasa 0.001), lotes de 128 y 60 épocas.

## Tres cosas para leer cualquier corrida

### La época 0

La época 0 es la red antes de entrenar. Es la fila de arriba de cada mapa; mide menos de un píxel de alto, así que se ve mejor en la curva discontinua de la señal de error, que es la época 0 de la red seleccionada.

La RNN simple nace con un factor de ×0.58 por paso. No es casualidad: con la inicialización de PyTorch, cada peso de la matriz recurrente es uniforme entre −1/√H y 1/√H, donde H es el número de unidades, y los eigenvalores de esa matriz caen en un disco de radio √(1/3) ≈ 0.58, cualquiera que sea H. Con 64 unidades o con 16, la red nace apagando la señal casi al mismo ritmo.

Las redes con compuerta no nacen distintas. En la suma con T=10 y la semilla 42, antes de entrenar, el programa da ×0.58 para la RNN simple, ×0.60 para la GRU y ×0.58 para la LSTM. Lo que separa a las redes con compuerta es lo que aprenden: después de 60 épocas, en esa misma corrida, la RNN simple queda en ×0.99, la GRU en ×1.01 y la LSTM en ×1.00. Con T=10 a las tres les basta.

Ese radio es una referencia teórica y no una predicción exacta del factor que da el programa. El factor sale de ajustar la curva medida de la señal de error, y esa curva incluye, en cada paso, las derivadas de la activación, que dependen de las entradas del problema. Por eso el factor al nacer no siempre es 0.58: en las manchas con W=12 y la semilla 42, la RNN simple nace con ×0.52. Que la diferencia venga de que tanh se satura con los valores de la serie es una lectura, no una medición.

### El factor por paso

El **factor por paso** es por cuánto se multiplica la señal de error al retroceder un paso, ajustado sobre toda la curva de la época. Un factor de 0.58 quiere decir que cada paso hacia atrás la señal se queda en el 58 %: diez pasos atrás llega la 0.58¹⁰ ≈ 0.004 parte, y cien pasos atrás, nada que se pueda usar.

- **Menor que 1:** la señal se apaga hacia los primeros pasos.
- **Cerca de 1:** llega casi igual a todos los pasos.
- **Mayor que 1:** crece hacia los primeros pasos. Un poco mayor que 1 no es una falla: en los paréntesis con L=20, la semilla 1852 y el módulo Inicialización, en una corrida, la matriz por omisión nace con ×0.58 y termina en ×1.07, la ortogonal en ×1.20 y la identidad en ×1.17, y las tres aprenden. Cuando el crecimiento se descontrola, el entrenamiento explota: es lo que se ve con la ReLU en la suma con T grande (pregunta 8).

Dos precauciones al leer la gráfica:

- **Se compara la inclinación, no la altura.** La altura de la curva en el último paso depende de cuánto se equivoca la red en su salida, y eso baja al entrenar. Una curva actual más baja que la discontinua de la época 0 no quiere decir que llegue menos señal; lo que dice cuánto se apaga es la inclinación. Esto es una lectura de cómo se calcula la señal, no una medición.
- **Los pasos en cero no entran al ajuste.** Con T grande, los primeros pasos de la RNN simple valen cero exacto (rosa en el mapa) y no tienen logaritmo. Por eso la leyenda dice sobre qué pasos se ajustó, por ejemplo "(t=39 a 200)".

### El mapa de gradiente y la matriz de memoria

Las dos vistas miran el mismo producto de derivadas, recorrido en sentidos opuestos, y responden preguntas distintas:

- **El mapa de gradiente** dice hasta qué paso llega la señal de error desde la salida: **qué pasos puede aprender a usar** la red.
- **La matriz de memoria** dice cuánto depende cada estado de cada entrada anterior: **qué guarda** la red. Es una sensibilidad, no un contenido: dice cuánto cambiaría el estado si cambiara esa entrada, no qué número tiene guardado.

Que la señal llegue no quiere decir que la red guarde lo que importa. En la suma con T=50 y el módulo Celda, en una corrida con la semilla 42, la GRU entrenada tiene un factor de ×1.00 y la LSTM de ×0.99: la señal llega igual a todos los pasos, marcados o no. Solo la matriz de memoria muestra que la red guarda los dos números marcados y no los demás (pregunta 11).

## Qué quiere decir "aprendió"

"Aprendió" es un criterio de trabajo, distinto en cada problema: la red aprendió en la primera época en que su medida de prueba pasa un umbral, y el umbral está puesto del lado difícil de un atajo, una forma barata de acertar algo sin resolver el problema.

| Problema | Aprendió si | Atajo que tiene que superar |
| --- | --- | --- |
| Suma | pérdida de prueba menor que 0.05 | recordar solo la marca cercana y adivinar la otra: error 1/12 ≈ 0.083 |
| Paréntesis | acierto de prueba de al menos 90 % | mirar solo la profundidad media de la cadena: de 64 a 69 % |
| Manchas | error normalizado menor que el del atajo lineal de su W (0.334, 0.275, 0.287 y 0.255 con W = 12, 36, 66 y 132) | una regresión lineal con penalización sobre los mismos W meses |
| Texto | bits por carácter menos que el atajo de 3 caracteres (de 2.77 a 2.79 según T) | predecir cada carácter con los dos anteriores |

En la suma y en los paréntesis el criterio separa bien a las redes. En las manchas y en el texto separa poco: casi todas lo cumplen en las primeras épocas, y lo que distingue a las redes es hasta dónde bajan.

Dos casos más:

- **Recayó.** La red aprendió y, al final de la corrida, su medida volvió al lado equivocado del umbral. La tabla conserva la época en que aprendió y le pone un **!**; la casilla dice "recayó". Ejemplo: en los paréntesis con L=80, la semilla 42 y el módulo Celda, la LSTM aprende en la época 9 y termina en 80.7 %.
- **Aprendió y después divergió.** Una red puede aprender y luego explotar. Cuenta como "divergió". Ejemplo, en una corrida: los paréntesis con L=40, la semilla 4224 y el módulo Unidades, con la red de 16 unidades.

## Preguntas

Cada pregunta tiene la misma forma: **configuración** (problema, perilla, módulo, semilla), **qué mirar**, **qué se espera** con la medición que lo respalda, y una nota **para el profesor** que explica qué pasa en la red y por qué.

Una corrida es una sola semilla, y una semilla prueba poco. Repite cada experimento con el **Dado** y cuenta cuántas veces pasa cada cosa. Salvo que se diga otra cosa, las cifras son de cinco semillas (0, 1, 42, 556 y 6226), con 60 épocas, medidas en la GPU con los arneses de la carpeta `experimentos/`; "aprende en la época N" es la mediana de las semillas que aprendieron. Las cifras de "una corrida" son de una sola semilla vista en pantalla.

### Columna vertebral: el módulo Celda en los cuatro problemas

Estas cinco preguntas, en orden, muestran cuándo importa la diferencia entre celdas (suma con T grande, paréntesis con L=80) y cuándo no (manchas con W chica, texto).

**1. Antes de entrenar, ¿en qué se parecen las tres celdas?**

- Configuración: Suma, T=10, Celda, semilla 42, en reposo (sin pulsar Entrenar).
- Mira: la leyenda de la señal de error y la columna "factor" del panel 4.
- Se espera: ×0.58 en la RNN simple, ×0.60 en la GRU y ×0.58 en la LSTM.
- Para el profesor: las compuertas no protegen la señal por el solo hecho de existir. Al nacer, las tres redes la apagan casi igual; la GRU y la LSTM tienen que *aprender* a conservarla. Es la tercera de las ideas con que el alumno debe salir (la primera y la segunda son las de la pregunta 2). Después de entrenar con T=10, las tres quedan cerca de ×1.

**2. ¿Pueden aprender las tres redes cuando los números marcados están muy separados?**

- Configuración: Suma, Celda; primero T=10, después T=100.
- Mira: las curvas del panel 2 contra el umbral, y los mapas.
- Se espera: con T=10 aprenden las tres (la GRU hacia la época 6, la LSTM hacia la 9 y la RNN simple hacia la 15). Con T=100 la RNN simple no aprende en ninguna semilla de cinco; la GRU y la LSTM aprenden en las cinco, hacia las épocas 12 y 28. El mapa de la RNN simple queda oscuro y rosa a la izquierda.
- Experimento del límite: T=200. La GRU aprende en las cinco semillas, hacia la época 16; la LSTM solo en tres de cinco, hacia la 56.
- Para el profesor: con una dependencia corta, la RNN simple aprende igual que las redes con compuerta. Con una larga, se queda en la recta de "sumar todo sin mirar las marcas", porque la señal de error no llega a la primera marca: donde el mapa está en rosa, el optimizador no recibe ninguna información sobre esos pasos. La curva pegada a esa recta no es pereza de la red: es lo mejor que se puede hacer sin usar la marca.

**3. ¿Y si lo que hay que recordar es que algo ya falló?**

- Configuración: Paréntesis, Celda; L=20, después L=40 y L=80.
- Mira: el acierto en el panel 2 y los mapas.
- Se espera: con L=20 aprenden las tres en pocas épocas. Con L=40 aprenden las tres, la RNN simple más tarde (hacia la época 11, contra la 4 de las otras dos). Con L=80 la RNN simple no aprende en ninguna semilla y se queda alrededor de 75 %; la GRU y la LSTM aprenden en las cinco, hacia la época 8.
- Para el profesor: es la misma lección de la suma con otra clase de memoria. Aquí no hay que guardar un número sino un hecho: que la cuenta de paréntesis bajó de cero en algún momento de la primera mitad. El 75 % de la RNN simple está por encima del atajo de la profundidad media (64 a 69 %), así que algo cuenta, pero no lo bastante lejos.
  Un detalle del problema: la primera violación se sortea entre las posiciones pares menores que L/2. Con L=20 son cinco posiciones (0, 2, 4, 6 y 8), así que una de cada cinco cadenas no balanceadas empieza con ")", y su primer símbolo ya dice la clase. Es una cuenta hecha a mano, no una medición. Con L más grande la proporción baja.

**4. ¿Ayudan las compuertas a predecir las manchas solares?**

- Configuración: Manchas, Celda; W=12, después W=66 o W=132.
- Mira: el error normalizado en el panel 2 y la vista de la predicción.
- Se espera: con W=12 las tres redes quedan juntas, alrededor de 0.27. Con W=66 y W=132 la GRU y la LSTM bajan a 0.15–0.16 y la RNN simple se queda en 0.19–0.20, y la diferencia es mayor que lo que varía entre semillas. En una corrida con W=132 y la semilla 42: 0.221 la RNN simple, 0.165 la GRU y 0.154 la LSTM.
- Para el profesor: aquí W no obliga a nada; solo pone meses a la vista. La ventaja de las compuertas aparece cuando la ventana cubre buena parte del ciclo, que es cuando hay algo lejano que vale la pena usar. Todas las redes le ganan pronto a la persistencia y al atajo lineal, así que "aprendió" separa poco; lo que importa es hasta dónde baja cada una.

**5. Si la señal de error se apaga, ¿la red no aprende?**

- Configuración: Texto, Celda, T=50 o T=100.
- Mira: el factor por paso de la RNN simple y su curva en el panel 2.
- Se espera: la RNN simple tiene un factor bajo (×0.64 en una corrida con T=50) y aun así aprende. Las tres aprenden con los tres valores de T. La GRU termina más abajo que la RNN simple (con T=100, 2.33 contra 2.45 bits).
- Para el profesor: el texto es el caso en que el desvanecimiento no importa. Las redes usan los últimos 10 a 25 caracteres (`experimentos/contexto_texto.py`): la pérdida de la RNN simple baja de 3.61 bits tras leer un carácter a 2.48 tras leer cinco y a 2.40 tras leer diez, y de la posición 25 en adelante se queda entre 2.39 y 2.42. Lo que hace falta para predecir el carácter siguiente está a pocos pasos, y hasta ahí la señal todavía llega. Que esa sea la razón es una lectura de esas cifras, no una medición directa. Un factor bajo dice que la red no *puede* aprender a usar lo lejano, no que no pueda aprender.

### Ramas

Estas preguntas son independientes; se pueden hacer en cualquier orden después de la columna vertebral.

**6. ¿Basta con aumentar las unidades para recordar información lejana?**

- Configuración: Suma, Unidades, T=100; después T=50. Paréntesis, Unidades, L=80. Texto, Unidades, cualquier T.
- Mira: las curvas y la columna "par." del panel 4.
- Se espera: en la suma con T=100 y T=200 no aprende ninguna, tampoco la de 128 unidades, que tiene 17 025 parámetros, casi los 17 473 de la LSTM de 64. Con T=50 aprenden más seguido las chicas: 16 y 32 unidades en cuatro semillas de cinco, 64 en una y 128 en ninguna. En los paréntesis con L=80, la de 16 y la de 32 aprenden en una semilla de cinco y las de 64 y 128 en ninguna. En el texto es al revés: la de 16 no aprende en ninguna semilla y la de 128 termina de 0.19 a 0.23 bits más abajo que la de 64.
- Para el profesor: más unidades dan más capacidad, no más alcance. Todas las RNN simples nacen con el mismo factor de ×0.58, cualquiera que sea su tamaño (ver "La época 0"), así que la señal se apaga igual en todas. Donde el problema pide memoria lejana, el tamaño no ayuda; donde pide capacidad cercana, como el texto, sí. Por qué en la suma con T=50 aprenden más las chicas no está explicado.

**7. ¿Empezar conservando el gradiente garantiza que la red aprenda?**

- Configuración: Suma, Inicialización, T=50 y T=100. Paréntesis, Inicialización, L=80.
- Mira: la curva discontinua de la época 0 contra la actual, y el espectro al nacer y ahora.
- Se espera: al nacer, con T=100, el factor es 0.59 con la matriz por omisión, 0.95 con la ortogonal y 0.98 con la identidad: las dos últimas casi conservan la señal. En la suma con T=50 la ortogonal aprende en cuatro semillas de cinco, la de por omisión en una y la identidad en ninguna. Con T=100 no aprende ninguna. En los paréntesis con L=80, la ortogonal y la identidad aprenden en cuatro semillas de cinco y la de por omisión en ninguna.
- Para el profesor: depende del problema. En la suma con T=100, empezar conservando la señal no basta: el entrenamiento la vuelve a apagar, y al final los factores de las tres quedan en el mismo intervalo. En los paréntesis con L=80, sí ayuda. Con esta herramienta no se puede decir qué separa los dos casos; es una buena pregunta abierta para discutir.

**8. ¿Qué gana y qué arriesga la ReLU?**

- Configuración: Suma, Activación, T=50, después T=100. Paréntesis, Activación, L=40 y L=80.
- Mira: las curvas, la norma del gradiente en el panel 2 y los contadores del panel 4.
- Se espera: en la suma con T=50 la ReLU aprende en las cinco semillas y la tanh en una. Con T=100 la ReLU aprende en una semilla y diverge en dos, a veces justo cuando su pérdida empezaba a bajar; la tanh no diverge. En los paréntesis con L=40 la ReLU aprende hacia la época 5 y la tanh hacia la 11; con L=80 la ReLU aprende en dos semillas de cinco y la tanh en ninguna. En los paréntesis no diverge ninguna.
- Para el profesor: en la RNN simple, la señal de error pasa de un paso al anterior multiplicada por Wᵀ D_t, donde W es la matriz recurrente y D_t es la matriz diagonal con las derivadas de la activación en ese paso. Las derivadas de la tanh son menores o iguales que 1, pero eso no basta para que la señal no crezca: la matriz recurrente puede amplificarla. La ReLU no tiene tope: deja pasar la señal sin achicarla, que ayuda con dependencias medianas, pero también la deja crecer. Que en estas corridas la ReLU explote y la tanh no es lo que se midió, no algo que la tanh garantice.

**9. ¿Cuál activación predice mejor los ciclos que no vio?**

- Configuración: Manchas, Activación; W=12 y W=66, con varias semillas.
- Mira: el error normalizado y la vista de la predicción.
- Se espera: en una corrida con W=66 y la semilla 4224, la ReLU termina en 0.207 y la tanh en 0.259; en otra con W=12 y la semilla 42, 0.2804 contra 0.2813. Ninguna diverge.
- Para el profesor: una diferencia grande en una semilla puede desaparecer en otra. Es la pregunta para enseñar a usar el Dado: repite con cinco semillas y cuenta cuántas veces gana cada una antes de concluir.

**10. ¿Aprender cadenas de longitud L permite reconocer las de 2L?**

- Configuración: Paréntesis, L=20, cualquier módulo.
- Mira: la columna "2L" del panel 4 contra "ac. L".
- Se espera: no en general. En las 180 corridas medidas (todas las redes, longitudes y semillas), el acierto con 2L queda por debajo del acierto con L. Con L=20 las redes llegan al 100 % con L, y con 2L la mediana va de 40 % (LSTM) a 81 % (identidad). Cambia mucho con la semilla y con la red: en una corrida con Celda y la semilla 42, 45 %, 68 % y 30 %, dos por debajo del azar; en otra con Inicialización y la semilla 1852, 61 %, 29 % y 88 %.
- Para el profesor: la red aprende algo que funciona hasta la longitud que vio, no la regla. Un acierto inferior al 50 % muestra que la regla de decisión aprendida puede funcionar peor que adivinar al azar cuando se duplica la longitud; no permite concluir por sí solo qué representación interna usa la red.

**11. ¿Dónde guarda la red lo que necesita?**

- Configuración: Suma, Celda, T=50. Entrena las 60 épocas y pulsa **Calcular la matriz** con cada red seleccionada.
- Mira: la matriz de memoria y los triángulos de las dos marcas.
- Se espera: en la GRU y la LSTM, las columnas de los dos pasos marcados quedan encendidas hasta el final: la red guarda justo esos dos números. En la RNN simple se enciende una banda junto a la diagonal que se apaga con la distancia: olvida en pocos pasos y no distingue marcados de no marcados. Compara con el mapa de gradiente: en la GRU y la LSTM la señal llega igual a todos los pasos (en una corrida con la semilla 42, ×1.00 la GRU y ×0.99 la LSTM), y la selección solo se ve en la matriz.
- Para el profesor: es la diferencia entre "puede aprender a usar ese paso" (el mapa) y "lo guardó" (la matriz). Antes de entrenar, la matriz de cualquier red sale casi toda apagada salvo junto a la diagonal: no ha aprendido a guardar nada.

**12. ¿Lleva la red la cuenta de los paréntesis?**

- Configuración: Paréntesis, Celda, L=20 y L=80, vista "profundidad leída". Con la LSTM, prueba el selector en "celda c".
- Mira: las curvas contra la profundidad real, y el R² de la leyenda.
- Se espera: con la semilla 42 y 60 épocas, el R² de la celda c de la LSTM es 0.89, 0.91 y 0.87 con L = 20, 40 y 80; el de su estado oculto h, 0.81, 0.75 y 0.75; el de la GRU, 0.77, 0.75 y 0.93; el de la RNN simple, 0.38, 0.54 y 0.31. Con L=80 la RNN simple se separa de la profundidad real donde la cadena baja de cero.
- Para el profesor: la celda de la LSTM puede acumular sin pasar por tanh, y por eso lleva la cuenta mejor que su estado oculto, que sí pasa por tanh. La línea dibujada es de una cadena; el R² es de muchas. Un R² bajo dice que la cuenta no se lee *linealmente* del estado, no que la red no la tenga de otra forma.

**13. ¿Entrenar más épocas salva a la RNN simple?**

- Configuración: esta pregunta no se puede hacer en el programa, que entrena 60 épocas fijas; las cifras son del arnés `experimentos/epocas_suma.py`, que entrenó 100.
- Se espera: en la suma con T=100 y T=200, la RNN simple tampoco aprende con 100 épocas. Con T=50 sí cambia: la RNN simple pasa de aprender en una semilla de cinco a aprender en tres.
- Para el profesor: donde el mapa está en rosa, el optimizador no recibe información sobre esos pasos, y más épocas no le dan ninguna. Donde la señal llega débil pero llega (T=50), más tiempo sí ayuda.

**14. ¿Qué escribe una red que no aprendió, y una que sí?**

- Configuración: Texto, Unidades, T=50, vista "texto generado". Mira la vista en varias épocas.
- Se espera: la red de 16 unidades no aprende en ninguna semilla (se queda entre 2.95 y 2.97 bits); compara su texto con el de la de 128 y los dos con "el libro".
- Para el profesor: todas las redes usan el mismo sorteo, así que dos redes que dan probabilidades parecidas empiezan escribiendo lo mismo y se separan en el primer carácter donde sus probabilidades difieren lo bastante. Ninguna red baja del atajo de 5 caracteres (con T=100 da 2.16 bits, y la mejor red se queda en 2.23): mejorar eso es el tema de las herramientas de la suite que siguen, con atención.

### Por problema y por módulo

Dónde está cada combinación:

| | Celda | Unidades | Inicialización | Activación |
| --- | --- | --- | --- | --- |
| Suma | 1, 2, 11 | 6 | 7 | 8 |
| Paréntesis | 3, 12 | 6 | 7, 10 | 8 |
| Manchas | 4 | (casi no cambia nada) | (la identidad se acerca a las de compuerta) | 9 |
| Texto | 5 | 6, 14 | (diferencias de 0.01 a 0.02 bits) | (la ReLU queda de 0.02 a 0.06 bits arriba) |

## Capas, medido sin interfaz

Este experimento no tiene módulo en el programa; se midió con `experimentos/capas.py`. Se comparó la RNN simple con tanh y 64 unidades de 1, 2 y 3 capas apiladas (cada capa recibe la salida de la anterior), con cinco semillas y 60 épocas, medido en la GPU. La primera capa nace como la de la red base y las de encima, de la semilla. Cada celda dice de cuántas semillas de cinco aprende la red y, entre paréntesis, su mejor medida (mediana de las semillas):

| Caso (unidad de la medida) | 1 capa | 2 capas | 3 capas |
|---|---|---|---|
| Suma, T=50 (pérdida; menos es mejor) | 1 de 5 (0.0996) | 2 de 5 (0.0908) | 4 de 5 (0.0035) |
| Suma, T=100 (pérdida) | 0 de 5 (0.1656) | 0 de 5 (0.1572) | 0 de 5 (0.1528) |
| Paréntesis, L=40 (acierto; más es mejor) | 5 de 5 (0.999) | 5 de 5 (0.999) | 5 de 5 (0.999) |
| Paréntesis, L=80 (acierto) | 0 de 5 (0.7555) | 0 de 5 (0.7195) | 0 de 5 (0.7130) |
| Manchas, W=66 (error; menos es mejor) | 5 de 5 (0.1914) | 5 de 5 (0.1820) | 5 de 5 (0.1797) |
| Manchas, W=132 (error) | 5 de 5 (0.2031) | 5 de 5 (0.2064) | 5 de 5 (0.1931) |
| Texto, T=100 (bits por carácter; menos es mejor) | 5 de 5 (2.4533) | 5 de 5 (2.2780) | 5 de 5 (2.2121) |

1. **Con las dependencias largas, apilar no salva.** En la suma con T=100 y en los paréntesis con L=80 no aprende ninguna semilla con 1, 2 ni 3 capas. La red de 3 capas pasa 192 números de un paso al siguiente (64 por capa), más que los 128 de la LSTM de 64 unidades, y aun así no aprende. Ninguna red diverge en ningún caso.
2. **Donde las capas sí ayudan.** En el texto con T=100 la pérdida baja de 2.45 a 2.28 y a 2.21 bits, y en la suma con T=50 aprenden 1, 2 y 4 semillas de cinco; esta última diferencia sale de solo cinco semillas. En las manchas y en los paréntesis con L=40 aprenden todas con cualquier número de capas, y las diferencias de la tabla son pequeñas.
3. **Lectura.** Lo que las capas mejoran, la suma con T=50 y el texto, parece capacidad de la red y no alcance de la señal de error: donde el problema depende de un paso lejano, tener más capas no hace llegar la señal. Esto es una lectura de la tabla, no una medición directa. Las capas, además, traen más parámetros (4 417 con 1 capa y 21 057 con 3 en la suma), así que la tabla no separa el efecto de apilar del de tener más parámetros.
4. **Por qué no es un módulo.** Con las dependencias largas ninguna semilla aprende con ninguna cantidad de capas, que es la lección que ya da el módulo Unidades.

## Organización modular

```text
/TalleRNN
├── main.py            (Arranque, contexto de Dear PyGui y bucle de dibujo)
├── config.py          (Constantes: tamaños, perillas, épocas, tasas, colores, topes)
├── estados.py         (Estado de la aplicación; no usa PyTorch)
├── app.py             (Orquestación entre interfaz y estados; lanza los hilos)
├── ui.py              (Construcción de la interfaz y respuesta a los controles)
├── visual.py          (Funciones de dibujo: paletas y geometría)
├── visualizador.py    (Hilo visual: calcula las vistas desde una copia de los pesos)
├── memoria.py         (Matriz de memoria: qué entrada sigue presente en cada estado)
├── inspeccion.py      (Estado y compuertas de una muestra, paso a paso)
├── generacion.py      (Texto que escribe una red del texto tras una ventana)
├── profundidad.py     (Sonda lineal de la profundidad de los paréntesis y su R²)
├── espectro.py        (Eigenvalores y mayor valor singular de la matriz recurrente)
├── datos.py           (Los cuatro problemas como tensores, con sus líneas base)
├── ngramas.py         (Atajos de n-gramas del texto y el umbral de «aprendió»)
├── modelos.py         (RNN simple, GRU, LSTM, capa de salida y conteo de parámetros)
├── enjambre.py        (Tablas de los módulos, reglas de las casillas, creación del enjambre)
├── entrenamiento.py   (Bucle del enjambre, divergencia, norma del gradiente)
├── sonda.py           (Señal de error paso a paso respecto a h_t y c_t)
├── experimentos/      (Arneses de medición y de verificación, y sus resultados)
├── datos/             (Serie de SILSO, el Quijote y su atribución)
└── recursos/          (El logo)
```

## Licencia

El código es MIT; ver `LICENSE`. Los datos de `datos/` conservan su propia licencia: la serie de manchas solares es CC BY-NC 4.0 y el Quijote es de dominio público. Los detalles están en `datos/ATRIBUCION.md`.

## Autor

Prof. Miguel Ángel Norzagaray Cosío — DASC/UABCS
Con apoyo en diseño, codificación y documentación de Claude.
