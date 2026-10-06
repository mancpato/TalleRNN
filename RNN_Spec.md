# TalleRNN — Especificación (borrador v0.3)

26 de septiembre de 2026 · Miguel Ángel Norzagaray Cosío

## 1. Propósito

TalleRNN hace observable cómo viaja la información a través del tiempo en una red recurrente, y por qué una red con compuertas (LSTM) recuerda lo que una RNN simple olvida. El fenómeno central es el desvanecimiento del gradiente al propagarse hacia atrás en el tiempo (retropropagación a través del tiempo, BPTT).

La herramienta respeta la firma de la suite: dos redes entrenan en paralelo y difieren en una sola cosa. Cada problema tiene una perilla, la longitud de la dependencia, que hace aparecer y desaparecer la ventaja de la red con compuertas. Así la misma pantalla enseña cuándo gana la LSTM y cuándo no, sin presentarla como superior en general.

El alumno debe salir con tres ideas:

1. La RNN simple aprende dependencias cortas igual que la LSTM.
2. Al alargar la dependencia, la RNN simple se queda en la línea base porque la señal de error no llega a los primeros pasos.
3. Las compuertas no son la única salida: con otra inicialización, la RNN simple también resuelve el problema de la suma (§3).

Cada problema se lee en tres niveles, uno por panel: si la red aprende (curvas), qué pasa con el gradiente durante la retropropagación (mapa de calor) y qué representa por dentro (inspección).

## 2. Qué se hereda de TalleCNN y qué no

Se hereda el esqueleto: Python, PyTorch y Dear PyGui; el hilo de entrenamiento separado de la interfaz, que nunca toca la interfaz ni el estado de la aplicación; las colas de eventos y de paquetes visuales con su clave (token y época); la frontera de módulos interfaz → aplicación → estados, con estados sin importar torch; la barra global con semilla y dado; los botones de módulo; el hilo visual, que calcula lo que se dibuja a partir de una copia de los pesos; el tratamiento del modelo divergente en el panel de resumen; Detener y Reanudar.

No se heredan Grad-CAM, la galería de mapas de características ni el carrete de imágenes. Tampoco los procesos de carga de datos: los cuatro problemas caben en memoria como tensores, así que TalleRNN baraja e indexa sin DataLoader con procesos. Con eso desaparecería la clase de problemas de fork, forkserver, calentamiento y spawn en Windows que costó TalleCNN (inferido, sin medir).

Tampoco hace falta ajustar un tope de modelos según el hardware: siempre son dos.

La disposición de paneles y el tratamiento del divergente se contrastaron con TalleCNN en el inventario del plan (§0.2): se conservan la rejilla de 2 por 2 y sus proporciones; el Panel 3, que en TalleCNN tiene los controles del módulo, aquí es de inspección.

## 3. Modelo de comparación y módulos

Siempre entrenan dos redes, A y B, con los mismos datos y el mismo orden de lotes, a partir de la misma semilla. Cada módulo fija qué es lo único que cambia entre ellas. La perilla del problema (§4) es global: afecta a las dos por igual y es lo que el alumno mueve entre corridas.

Misma semilla no quiere decir mismo punto de partida. Cuando las dos redes son de tipos distintos, cada una consume números aleatorios a su manera y sus pesos iniciales no se corresponden. Lo que la semilla garantiza es que la corrida completa se puede repetir.

| Módulo | Red A | Red B | Qué debe ver el alumno |
| --- | --- | --- | --- |
| Celda | RNN simple (tanh), 64 unidades | LSTM, 32 unidades | Con perilla pequeña, las dos curvas bajan de la línea base. Con perilla grande, la RNN simple se queda en ella y su mapa de gradiente se apaga hacia los primeros pasos |
| Inicialización | RNN simple (tanh), inicialización por defecto | IRNN: RNN simple con ReLU, matriz recurrente identidad, sesgos en cero y pesos de entrada pequeños (Le, Jaitly y Hinton, 2015) | En la suma, la IRNN resuelve lo que la RNN por defecto no resuelve |
| Recorte | RNN simple sin recorte de gradiente | La misma con recorte | Al crecer T, la norma del gradiente de la red sin recorte crece hasta que diverge; la red con recorte sigue entrenando |

Los dos primeros módulos preguntan cómo conservar una dependencia larga. El tercero es de otra clase: pregunta qué pasa cuando el gradiente crece en lugar de desvanecerse. La interfaz no debe presentarlos como la misma comparación.

### 3.1 Celda: número de parámetros

Las dos redes tienen casi el mismo número total de parámetros (capa recurrente y capa de salida), para que la ventaja de la LSTM no se pueda atribuir a su tamaño. El total de cada red se muestra en el resumen.

| Problema | RNN simple, 64 unidades | LSTM |
| --- | --- | --- |
| Suma y paréntesis (entrada de dimensión 2) | 4,417 | 4,641 (32 unidades) |
| Manchas solares (entrada de dimensión 1) | 4,353 | 4,513 (32 unidades) |
| Texto (§4.4) | 11,728 | 11,580 (35 unidades) |

### 3.2 Inicialización

Las dos redes entrenan con el mismo recorte de gradiente, con el mismo umbral. La IRNN es inestable en las primeras épocas sin recorte, y si solo una de las dos lo lleva, difieren en dos cosas. El valor exacto de los pesos de entrada de la IRNN se toma del artículo original.

Predicción para la suma, escrita antes de medir: la IRNN debería rivalizar con la LSTM incluso en T=200. La razón es que existe una solución exacta con dos unidades ReLU y una matriz recurrente cercana a la identidad. Con estado (a_t, s_t) y entrada (x_t, m_t):

$$
a_t = \mathrm{ReLU}(x_t + m_t - 1), \qquad s_t = \mathrm{ReLU}(s_{t-1} + a_{t-1}), \qquad y = s_T + a_T
$$

La primera unidad no tiene recurrencia y vale x_t cuando hay marca y 0 cuando no. La segunda acumula a la primera con un paso de retraso, y la salida suma las dos para incluir el último paso. La matriz recurrente es [[0, 0], [1, 1]]: difiere de la identidad en una entrada de la diagonal y en un acoplamiento. Se verificó numéricamente con T=200 y 2,000 secuencias; el error máximo fue del orden del épsilon de la máquina. Si al medir la IRNN no se acerca a la LSTM, eso también es información (apunta a los pesos de entrada, al sesgo o al optimizador).

Panel de inspección de este módulo: los eigenvalores de la matriz recurrente en el plano complejo, con el círculo unitario, al inicio y en la época actual. La frase que los acompaña: en la parte lineal de la red, los eigenvalores dentro del círculo hacen que el gradiente se encoja paso a paso y los de fuera que crezca; la IRNN empieza con todos en 1. Con tanh, las derivadas de la activación encogen el gradiente además de la matriz (§5), así que los eigenvalores no cuentan toda la historia.

### 3.3 Recorte

Las dos redes entrenan con descenso de gradiente estocástico (SGD) en lugar de Adam, con una tasa fija, elegida una vez y documentada. Es el régimen en que se introdujo el recorte de gradiente; Adam normaliza el tamaño del paso y enmascara buena parte de la explosión. Lo que el alumno mueve es T, no la tasa: la explosión debe aparecer por longitud, no por un hiperparámetro ajustado para producirla. Si con la tasa elegida no aparece en ningún T del control, el módulo se revisa, no se fuerza.

El umbral de recorte es fijo y se muestra en pantalla.

### 3.4 Descartados

El módulo LSTM contra GRU (casi siempre empata), la ablación de la LSTM con compuerta de olvido fija en 1 (en la suma empata con la LSTM completa, porque una celda que nunca olvida es un acumulador) y el módulo sin recurrencia (siempre queda en la línea base; sirve como demostración inicial en clase, no como módulo).

## 4. Problemas

Cuatro problemas. Cada uno tiene una perilla que controla la longitud de la dependencia y una línea base calculable, para que "no aprendió" se vea como una curva pegada a una recta conocida.

| Problema | Tipo | Perilla | Línea base | Qué se inspecciona |
| --- | --- | --- | --- | --- |
| Suma | Regresión al final de la secuencia | Longitud T | ECM de predecir la media: 1/6 ≈ 0.167 | Estado oculto y compuerta de entrada en las dos marcas |
| Paréntesis balanceados | Clasificación al final | Longitud L | Acierto 50 %; entropía cruzada ln 2 ≈ 0.693 | Sonda lineal de la profundidad |
| Manchas solares | Predicción a 12 meses | Ventana W de meses de contexto | Persistencia a 12 meses | Predicción contra la serie real en el tramo de prueba |
| Texto | Predicción del siguiente carácter | Longitud T del contexto | Entropía de las frecuencias de caracteres, en bits por carácter | Muestras de texto generadas |

### 4.1 Suma (Hochreiter y Schmidhuber, 1997)

Cada muestra es una secuencia de T pares: un número uniforme en [0, 1] y una marca que vale 1 en dos posiciones y 0 en las demás. La salida es la suma de los dos números marcados. La primera marca cae en la primera mitad y la segunda en la segunda, como en el original, así que la distancia entre ellas crece con T.

La línea base es el error de predecir siempre la media de la suma, que es 1. Ese error es la varianza de la suma de dos uniformes independientes: 2 × 1/12 = 1/6.

Propuesta de valores de T: 10, 25, 50, 100, 200. El T donde la RNN simple deja de bajar de la línea base depende de la inicialización y del optimizador; la escala del control se fija después de medirlo. En el módulo Recorte puede hacer falta llegar a 500.

En el panel de inspección, la compuerta de entrada de la LSTM debería abrirse en las dos posiciones marcadas. Es una hipótesis verificable en pantalla.

### 4.2 Paréntesis balanceados (Dyck-1)

La red lee una cadena de paréntesis de longitud L y al final dice si está balanceada. Todas las cadenas tienen la misma longitud L, así que la longitud no puede servir de atajo. Las dos clases van en proporción igual.

Los negativos tienen el mismo número de paréntesis de cada tipo que los positivos, así que terminan con profundidad cero. Su primera violación (el primer prefijo que cierra más de los que abrió) ocurre en la primera mitad de la cadena, y después la cadena se recupera. Esa violación es la dependencia larga: la red tiene que recordar durante el resto de la cadena que algo ya falló. Como en la suma, la distancia crece con L.

Los negativos se construyen directamente con esa forma, no generando cadenas al azar y descartando, para no sesgar el conjunto con un descarte agresivo. El algoritmo concreto se decide al implementar. Al implementarlo se comprueba una vez, para cada L del control: que las clases van 50/50, que ningún negativo está balanceado, que todas las primeras violaciones caen en la primera mitad, y que la profundidad máxima tiene una distribución parecida en las dos clases. No se pide que la frecuencia de cada símbolo por posición sea igual en las dos clases: los negativos tienen más cierres al principio por definición, y esa diferencia es justamente la señal.

Líneas base: 50 % de acierto y entropía cruzada ln 2 ≈ 0.693. Las dos van en el panel de curvas, porque un modelo puede tener 50 % de acierto con una entropía cruzada menor que ln 2 (confianza mal calibrada), y eso se discute en clase.

Inspección: una sonda lineal, es decir, una regresión lineal de la profundidad real sobre el estado oculto, posición por posición. Se dibuja la profundidad real superpuesta a la que recupera la sonda, con el coeficiente R² de cada red. Se espera una diferencia mecánica: una unidad tanh de la RNN simple solo cuenta hasta una profundidad pequeña antes de saturarse en ±1, mientras que la celda de la LSTM acumula sin pasar por tanh y puede contar más.

Generalización en longitud: además de la prueba con longitud L, se evalúa con longitud 2L y se reporta en el resumen. Es la lección de que la red no aprendió la regla, sino algo que funciona hasta la longitud que vio.

Queda como extensión Dyck-2, con dos tipos de paréntesis, que exige una pila y no solo un contador.

### 4.3 Manchas solares (serie mensual SILSO)

Serie del promedio mensual del número total de manchas, publicada por el SIDC de Bélgica, con datos mensuales desde 1749 ([SILSO](https://www.sidc.be/SILSO/infosnmtot)); son unos 3,300 valores. Se usan solo los valores definitivos (el archivo marca los provisionales). El ciclo de unos 11 años son unos 132 pasos.

La red ve una ventana de W meses y predice el valor 12 meses después. Predecir el mes siguiente sería casi suavizar la serie: la persistencia es muy difícil de superar y el ciclo nunca se pone a prueba. Propuesta de ventanas: 12, 36, 66 y 132 meses.

- La partición es temporal, nunca barajada, y se hace por la fecha del valor a predecir. El tramo de prueba empieza con el ciclo 22 (1986) y llega al último valor definitivo: unos 470 objetivos de prueba. Todos los objetivos de entrenamiento son anteriores.
- Las ventanas de prueba sí pueden incluir valores del periodo de entrenamiento, porque son datos del pasado.
- La normalización usa solo estadísticas del entrenamiento.
- La métrica es el error cuadrático dividido entre la varianza del entrenamiento, para comparar corridas con distintas ventanas.
- La línea base es la persistencia a 12 meses (predecir que dentro de un año habrá lo mismo que hoy), evaluada sobre exactamente los mismos objetivos de prueba.

Es el problema donde la ventaja de la LSTM puede no aparecer, o ser menor que la variación entre semillas. Eso cumple el principio de la suite de mostrar un caso donde la arquitectura especializada no gana; el dado sirve para mostrar en clase cuánto varía el resultado entre semillas.

Licencia: los datos de SILSO se publican bajo CC BY-NC 4.0 ([política de datos](https://www.sidc.be/SILSO/datafiles)). El uso no comercial en clase cabe. El archivo se distribuye con el programa junto con un archivo de atribución al WDC-SILSO, Royal Observatory of Belgium, con el enlace a la licencia.

### 4.4 Texto carácter a carácter

La red lee T caracteres y predice el siguiente, al estilo del char-RNN de Karpathy. El corpus es el Quijote en su edición de Project Gutenberg (texto de dominio público; revisar las condiciones de Gutenberg para redistribuir su archivo). El último 10 % del libro se reserva para prueba.

En cada época se muestrean 10,000 ventanas nuevas del 90 % de entrenamiento, así que la red recorre todo el corpus a lo largo de las épocas sin que el tope de 10,000 limite lo que ve. Con la pérdida en todos los pasos, cada ventana aporta T predicciones. Con redes de unos 11,000 parámetros no se espera que memoricen el libro; el panel de curvas muestra pérdida de entrenamiento y de prueba para comprobarlo.

Los caracteres entran por una capa de incrustación (embedding) de dimensión 16, igual en las dos redes. Con un vocabulario de unos 80 símbolos (a confirmar con el corpus), eso deja a la RNN simple de 64 unidades con 11,728 parámetros y a la LSTM de 35 con 11,580 (§3.1).

Es el problema más vistoso: en el panel de inspección se ve a la red pasar de basura a palabras. La línea base es la entropía de las frecuencias de caracteres, en bits por carácter. El mismo corpus puede reutilizarse en TalleAttn, lo que da continuidad a la suite.

A diferencia de los otros tres problemas, aquí el entrenamiento usa la pérdida en todos los pasos. Para que el mapa de gradiente sea comparable con el de los otros problemas, la sonda (§5) usa solo la pérdida del último carácter, y la pantalla lo dice junto al mapa: "gradiente de la pérdida del último carácter".

## 5. Visualización central: el gradiente a través del tiempo

La visualización central es la norma del gradiente de la pérdida respecto al estado oculto en cada paso t, para las dos redes lado a lado. Es el equivalente del Grad-CAM de TalleCNN: muestra hasta dónde llega la señal de error.

$$
g_t = \left\| \frac{\partial L}{\partial h_t} \right\|_2, \qquad t = 1, \dots, T
$$

Aquí L es la pérdida de toda la secuencia y h_t se trata como variable intermedia: g_t es el gradiente que llega a h_t desde todos los pasos posteriores, no solo el directo.

En la RNN simple con tanh, el gradiente pasa de un paso al anterior multiplicado por la matriz jacobiana D_t W, donde W es la matriz recurrente y D_t es diagonal con las derivadas de tanh. El gradiente que llega a un paso lejano es un producto de muchas de esas matrices. Por eso los eigenvalores de W no cuentan toda la historia (§3.2).

Se dibuja como un mapa de calor por red: el eje horizontal es el paso t, el vertical la época, y el color es log10 de g_t. La escala es la misma para las dos redes y fija durante la corrida, con un piso fijo. En la RNN simple se espera una franja que se apaga hacia los primeros pasos hasta quedar en el piso; en la LSTM, una franja más pareja. Una curva de g_t de la época actual, en escala logarítmica, acompaña a cada mapa, junto con la tasa de decaimiento observada (la pendiente de log g_t). Esa tasa no es el radio espectral de la matriz recurrente: incluye las derivadas de la activación.

La LSTM tiene dos estados, h_t y la celda c_t, y el camino por donde el gradiente viaja lejos es principalmente la celda. Para la LSTM, un selector junto a su mapa cambia entre el gradiente respecto a h_t (el que se compara con la RNN simple) y respecto a c_t (el que explica por qué la LSTM conserva la señal).

La sonda se calcula antes de la primera época, así que la primera fila del mapa muestra el flujo del gradiente antes de entrenar, con los pesos iniciales. Eso separa lo que produce la arquitectura inicializada de lo que produce el entrenamiento.

### 5.1 Cómo se calcula

Para la autodiferenciación, la capa recurrente de PyTorch completa, con cuDNN o sin él, es una sola operación: recibe la secuencia y devuelve todas las salidas. La recurrencia ocurre dentro de esa operación. Si la pérdida depende solo de la última salida, el gradiente respecto a las salidas intermedias es exactamente cero. Un gancho (hook) sobre la salida de la capa no sirve.

Se entrena con la capa completa, que es rápida. Al final de cada época se pasa un lote de sonda fijo de 64 muestras del conjunto de prueba, llamando a la misma capa T veces con secuencias de longitud 1 y pasándole el estado del paso anterior. Así cada estado intermedio (h_t, y c_t en la LSTM) es un tensor propio en el grafo y se retiene su gradiente. Corre en el hilo visual, con la copia de los pesos que el hilo de entrenamiento manda al final de cada época, y sin paso del optimizador. g_t es la media de las normas sobre las 64 muestras; con una sola muestra sería demasiado ruidoso.

El costo de la sonda se mide contra el de la época en la PCU. Si domina, se calcula cada N épocas en lugar de cada época.

Control negativo, una sola vez al implementar, con T=10: el camino paso a paso debe dar gradientes distintos de cero en los primeros pasos, y el gancho sobre la salida de la capa completa debe dar ceros.

La sonda es determinista y se recalcula; no se guarda. Si se detiene la corrida a mitad de época, esa época no tiene fila en el mapa.

## 6. Paneles

Propuesta de cuatro paneles, a contrastar con la disposición real de TalleCNN.

| Panel | Contenido |
| --- | --- |
| 1. Gradiente en el tiempo | Los dos mapas de calor de §5, con su curva de la época actual y la tasa de decaimiento. Para la LSTM, selector entre h_t y c_t |
| 2. Curvas de entrenamiento | Pérdida y métrica de prueba de las dos redes por época, con las líneas base del problema como rectas horizontales. Debajo, la norma del gradiente respecto a todos los parámetros (mediana de los lotes de cada época), en escala logarítmica, con el umbral de recorte marcado cuando aplica |
| 3. Inspección | Suma: estado oculto de una muestra con las dos marcas señaladas, y la compuerta de entrada de la LSTM. Paréntesis: profundidad real y la recuperada por la sonda lineal, con su R². Manchas: predicción y serie real en el tramo de prueba. Texto: muestras generadas por las dos redes. En el módulo Inicialización, además, los eigenvalores de la matriz recurrente (§3.2) |
| 4. Resumen | Como en TalleCNN: métrica final, parámetros, tiempo por época y el tratamiento del divergente. Además, la época en que cada red superó la línea base por primera vez y, en paréntesis, el acierto con longitud 2L |

La norma del gradiente respecto a todos los parámetros complementa al mapa de calor: el mapa muestra cómo se desvanece el gradiente a lo largo del tiempo; la curva muestra cuándo explota en conjunto. No son fenómenos simétricos, y verlos juntos en el módulo Recorte es parte de la lección.

Barra global: selector de problema, control de la perilla (T, L o W, según el problema), semilla con dado y texto de las dos arquitecturas con su número de unidades. Cambiar de problema o de perilla regenera los datos y solo se permite en reposo, igual que el dado.

## 7. Datos, entrenamiento y cómputo

Los problemas sintéticos se generan como tensores en memoria: 10,000 muestras de entrenamiento (el mismo tope que TalleCNN) y un conjunto de prueba que no se recorta. Los dos dependen solo de la semilla y de la perilla: repetir las dos reproduce los mismos datos. Las manchas solares y el texto se leen de archivos incluidos.

- El orden de los lotes es una permutación nueva en cada época, generada con un generador sembrado y compartida por las dos redes. Eso elimina la diferencia por orden de lotes que en TalleCNN llegó a ~1.2 puntos porcentuales entre modelos idénticos.
- El estado inicial h_0 (y c_0) es cero en las dos redes.
- La pérdida se calcula al final de la secuencia en suma, paréntesis y manchas; en todos los pasos en el texto.
- Valores de partida: una capa recurrente, Adam con tasa 1e-3 (SGD en el módulo Recorte), lotes de 64 a 128, sin recorte salvo en los módulos Inicialización y Recorte.
- El número de épocas es fijo por problema y se fija al medir.

Divergencia: cuando una red diverge, deja de entrenar y la otra sigue. Su mapa de calor conserva las filas de las épocas válidas y marca la fila de la divergencia; en el resumen recibe el tratamiento de TalleCNN (sin números, marca roja). Es el momento central del módulo Recorte. Una red es divergente si su pérdida es NaN o infinita, si supera 10 veces la línea base del problema, o si se multiplica por 10 de una época a la siguiente; el umbral es inicial y se revisa en la Etapa 2. No hay estados de convergido ni de no convergido: las dos redes corren las épocas fijadas, y una red atascada en la línea base termina normal y conserva sus números.

CPU por defecto. Con redes tan pequeñas la GPU probablemente no gana, y en CPU las corridas son reproducibles entre máquinas: un alumno puede repetir en casa lo que vio en clase. La GPU queda como opción explícita, con aviso de que reaparece la no determinación de cuDNN que se vio en TalleCNN. Los tiempos se miden en la PCU.

## 8. Decisiones abiertas

Todas se resuelven midiendo o al implementar:

1. Escala de la perilla en la suma: en qué T se separan las dos redes.
2. Número de épocas por problema.
3. Tasa de SGD del módulo Recorte y umbral de recorte, con el protocolo de §3.3.
4. Tamaño del vocabulario del corpus y, con él, el tamaño exacto de la LSTM en el texto.
5. Costo de la sonda contra el de la época, en la PCU.
6. Algoritmo de construcción de negativos en paréntesis, con las comprobaciones de §4.2.

## 9. Cambios respecto a v0.2

- IRNN: se corrige la solución exacta de la suma (la matriz recurrente no es la identidad, sino [[0, 0], [1, 1]]), con la fórmula completa y verificada numéricamente. Las dos redes del módulo Inicialización llevan el mismo recorte.
- Recorte: SGD con tasa fija, T como lo único que se mueve, y la curva de la norma del gradiente respecto a todos los parámetros en el panel 2.
- Celda: parámetros totales iguales, con la tabla por problema; en el texto, incrustación de dimensión 16 y LSTM de 35 unidades.
- Gradiente: selector h_t / c_t para la LSTM, lote de sonda de 64 muestras, la época cero como "antes de entrenar" y la aclaración sobre el jacobiano D_t W.
- Paréntesis: longitud fija, negativos construidos directamente, comprobaciones del generador, R² de la sonda y generalización a 2L.
- Manchas solares: tramo de prueba desde el ciclo 22 (unos 470 objetivos), solo valores definitivos, línea base sobre los mismos objetivos.
- Texto: ventanas nuevas en cada época, último 10 % para prueba, aviso en pantalla de que el gradiente es el del último carácter.
- CPU por defecto; tratamiento de la divergencia.
