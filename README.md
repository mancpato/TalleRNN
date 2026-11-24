# TalleRNN

TalleRNN es parte de la SuiteRNA, junto con TalleRNA, TalleRNAmulti y TalleCNN. Entrena a la vez un grupo de redes recurrentes, el **enjambre**, que son idénticas salvo en un solo hiperparámetro, y muestra en pantalla qué le pasa al gradiente dentro de cada una.

La pregunta central es esta: cuando la red tiene que recordar algo de muchos pasos atrás, ¿le llega la señal de error a esos pasos? En la RNN simple la señal se desvanece hacia los primeros pasos; en las redes con compuerta (GRU y LSTM), no. El programa deja ver cuándo eso importa y cuándo no.

## Usar

```
conda activate tallernn
python main.py
```

Sin GPU:

```
python main.py --cpu
```

Requiere Python 3.11, PyTorch 2.5.1 y Dear PyGui 2.3.1. En la GPU caben hasta ocho redes en el enjambre; en la CPU, hasta cuatro. En la CPU, las corridas con secuencias largas tardan: tres redes con T=200 en la suma tardan unos 20 minutos en una PC de escritorio, y las tres redes del módulo Celda en el texto con T=100, unos 13 minutos; en la GPU, menos de uno.

El tamaño de ventana recomendado es 1 428×909 píxeles. La ventana se puede achicar hasta 1 100×720, para que quepa en pantallas de 768 píxeles de alto; ahí algunas vistas del panel 1 no caben, y en lugar de dibujarse piden que se agrande la ventana.

## La red base y los módulos

La **base** es una RNN simple con activación tanh, 64 unidades y una capa, con los pesos iniciales que da PyTorch. Entrena con Adam (tasa 0.001), lotes de 128 y 60 épocas.

Un **módulo** elige qué hiperparámetro cambia entre las redes del enjambre. Cada red es una copia de la base con ese único cambio; todo lo demás, incluida la semilla y el orden de los datos, es igual en todas.

| Módulo | Valores | Qué cambia |
| --- | --- | --- |
| Celda | RNN simple, GRU, LSTM | el tipo de celda recurrente |
| Unidades | 16, 32, 64, 128 | el número de unidades de la RNN simple |
| Inicialización | por omisión, ortogonal, identidad | la matriz recurrente con que empieza la red |
| Activación | tanh, ReLU | la función de activación |

Las casillas del panel 3 permiten dejar fuera alguna red del módulo.

## Los problemas

Cada problema tiene una **perilla** que alarga la dependencia que la red debe recordar, y líneas de referencia en las curvas para que "no aprendió" se vea como una curva pegada a una recta conocida.

**Suma.** La red lee T pares (un número y una marca) y al final debe dar la suma de los dos números marcados. Perilla: T = 10, 25, 50, 100 y 200. Referencias: predecir la media (error 1/6 ≈ 0.167) y sumar todo sin mirar las marcas. *Aprendió*: la pérdida de prueba baja de 0.05, por debajo de lo que logra recordar uno solo de los dos números marcados (1/12 ≈ 0.083).

**Paréntesis.** La red lee L paréntesis y al final dice si la cadena está balanceada. En las cadenas no balanceadas, la profundidad baja de cero en la primera mitad y después la cadena se recupera: la red tiene que recordar esa violación. Perilla: L = 20, 40 y 80. Referencias: acierto del 50 % y entropía cruzada ln 2. *Aprendió*: acierto de prueba de al menos 90 %; el atajo de mirar solo la profundidad media logra entre 64 y 69 %. La tabla da además el acierto con cadenas de longitud 2L.

**Manchas solares.** La red ve W meses de la serie mensual de manchas solares y predice el valor 12 meses después. Perilla: W = 12, 36, 66 y 132 (el ciclo solar dura unos 132 meses). La medida es el error cuadrático dividido entre la varianza de la serie anterior a septiembre de 1986, cuando empieza el tramo de prueba. Referencias: la persistencia (predecir que en un año habrá lo mismo que hoy, 0.479) y una regresión lineal sobre la misma ventana (de 0.255 a 0.334 según W). *Aprendió*: bajar del atajo lineal.

**Texto.** La red lee T caracteres del Quijote y, en cada paso, predice el carácter que sigue. Perilla: T = 25, 50 y 100. El vocabulario tiene 92 símbolos (letras mayúsculas y minúsculas, con y sin acento, dígitos, signos de puntuación, el espacio y el salto de línea). La medida es la pérdida de prueba en **bits por carácter**: cuántas preguntas de sí o no harían falta, en promedio, para adivinar el carácter siguiente. Adivinar al azar entre 92 símbolos cuesta log₂ 92 ≈ 6.52 bits. Referencias: predecir con la **frecuencia de cada carácter**, sin mirar nada de lo anterior (4.40 bits), y el **atajo de 3 caracteres**, que predice cada carácter con los dos anteriores contando en el texto de entrenamiento qué suele venir después de cada par (de 2.77 a 2.79 bits según T). *Aprendió*: bajar de ese atajo. En las curvas, la línea punteada del color de cada red es su pérdida de entrenamiento, también en bits por carácter; si se separa mucho por debajo de la de prueba, la red se está aprendiendo el texto de entrenamiento y no el idioma. El mapa del panel 1 es el gradiente de la pérdida del **último carácter** de la ventana, el único que depende de los T caracteres leídos.

## Cómo leer la pantalla

**Arriba.** El problema con su perilla, la semilla y el botón **Dado** para sortear otra. Debajo, qué resuelve el problema. A la derecha, la base y los valores del módulo, y el dispositivo. Después, los botones de los módulos.

**Panel 1, gradiente en el tiempo.**

- **Mapas.** Hay uno por red. Cada fila es una época y cada columna un paso de la secuencia. El color es el tamaño del gradiente de la pérdida respecto al estado de la red en ese paso: amarillo es 1, morado oscuro es 10⁻¹² o menos, y **rosa es cero exacto**. Donde una red se ve oscura o rosa a la izquierda, a sus primeros pasos no les llega señal de error, así que el entrenamiento no tiene cómo mejorar lo que la red hace con ellos.
- **Selector entre el estado oculto h y la celda c.** Solo cambia lo de la LSTM.
- **Señal de error de la época actual.** El **factor por paso** es cuánto se multiplica la señal en cada paso hacia atrás: un factor de 0.58 sostenido durante 200 pasos deja la señal en cero. Las tiras bajo la gráfica marcan los pasos donde la señal de cada red queda por debajo del piso de la escala.
- **Vistas de la red seleccionada.**
  - **Matriz de memoria.** Dice cuánto depende el estado de cada paso de la entrada de cada paso anterior. Se calcula con su botón, con el enjambre detenido.
  - **Estado por unidad.**
  - **Compuertas,** en la GRU y la LSTM.
  - **Espectro de la matriz recurrente,** al nacer y ahora.
  - **La vista propia del problema:** la profundidad que lee cada red en los paréntesis, o la predicción contra la serie real en las manchas.
  - **Texto generado,** en el texto. Esta vista no es de la red seleccionada sino de todas. En cada época, cada red lee la ventana de la muestra elegida y escribe los 120 caracteres que siguen, sorteando cada uno con las probabilidades que ella misma da. Arriba va lo que de verdad sigue en el libro, rotulado "el libro". El salto de línea se escribe ¶ y la raya del diálogo, --. En la línea de la muestra se ven los últimos caracteres de la ventana, el que sigue y el que la red seleccionada da como más probable, con su probabilidad.

  Los triángulos rojos marcan los pasos que la red debe recordar.

**Panel 2, curvas.** La medida de prueba de cada red con sus líneas de referencia, y la norma del gradiente. El número grande es la época actual.

**Panel 3, controles.** El botón principal (Entrenar enjambre, Detener, Continuar, Reiniciar) y las casillas. Cada casilla da la medida actual de su red y si aprendió o recayó.

**Panel 4, resumen.** Cuántas redes aprendieron, divergieron o no aprendieron; la mejor red, y una tabla por red con estas columnas:

- la medida de prueba;
- la época en que aprendió (un **!** quiere decir que después recayó);
- los parámetros;
- cuántos números pasan de un paso al siguiente (la LSTM pasa h y c);
- el factor por paso;
- los segundos por época.

**Seleccionar una red.** Clic en su mapa, en su curva o en su casilla. La seleccionada lleva la marca **»**.

## Experimentos sugeridos

Una corrida es una sola semilla, y una semilla prueba poco. Repite cada experimento con el **Dado** y cuenta cuántas veces pasa cada cosa. Las cifras de abajo son de cinco semillas (0, 1, 42, 556 y 6226), medidas en la GPU; "aprende en la época N" es la mediana de las semillas que aprendieron.

### Suma

1. **La lección central (Celda, T=10 y T=100).** Con T=10 aprenden las tres: la GRU en la época 6, la LSTM en la 9 y la RNN simple en la 15. Con T=100 la RNN simple no aprende en ninguna semilla, y la GRU y la LSTM aprenden en todas (épocas 12 y 28). Mira el mapa de la RNN simple: oscuro y rosa a la izquierda, con un factor por paso muy por debajo de 1.
2. **El límite (Celda, T=200).** La GRU aprende en las cinco semillas hacia la época 16; la LSTM, solo en tres de cinco, hacia la 56.
3. **Más épocas no salvan a la RNN simple.** Con T=100 y T=200, entrenar 100 épocas en lugar de 60 no cambia qué redes aprenden. Lo que limita es que la señal llegue a los pasos marcados, no el tiempo de entrenamiento: donde el mapa está en rosa, el optimizador no recibe ninguna información sobre esos pasos.
4. **Unidades.** Con T=100 y T=200 no aprende ninguna, ni la de 128 unidades, que tiene 17 025 parámetros, casi los 17 473 de la LSTM de Celda. Con T=50 aprenden más seguido las chicas: 16 y 32 unidades en cuatro semillas de cinco, 64 en una, 128 en ninguna. Cuenta tú con el Dado.
5. **Inicialización.** Al nacer, el factor por paso es 0.58 con la matriz por omisión, 0.96 con la ortogonal y 0.90 con la identidad: las dos últimas casi conservan la señal. Con T=50 la ortogonal aprende en cuatro semillas de cinco, la de omisión en una y la identidad en ninguna. Con T=100 no aprende ninguna, y al final del entrenamiento los factores de las tres quedan en el mismo intervalo: el entrenamiento borra la diferencia con que nacieron. Conservar la señal al nacer no es lo que decide.
6. **Activación.** Con T=25 y T=50 la ReLU aprende antes que la tanh (con T=50, en las cinco semillas contra una). Con T=100 la ReLU diverge en dos o tres semillas de cinco, a veces justo cuando su pérdida empezaba a bajar. La tanh no diverge.
7. **Matriz de memoria y espectro (Celda, T=200, entrenada).** En la GRU y la LSTM, las columnas de los dos pasos marcados quedan encendidas hasta el final: la red guarda justo esos dos números. En la RNN simple solo se enciende la diagonal: olvida en pocos pasos. En el espectro de la RNN simple, el mayor eigenvalor puede pasar de módulo 1 y aun así la señal se apaga: lo que la apaga son las derivadas de tanh, no solo la matriz.

### Paréntesis

1. **Celda.** Con L=80 la RNN simple no aprende (se queda alrededor de 70 %), y la GRU y la LSTM aprenden en las cinco semillas. Con L=20 y L=40 aprenden todas; la diferencia es la velocidad.
2. **Generalización (columna 2L).** En todas las redes y semillas medidas, el acierto con cadenas del doble de largo queda por debajo del acierto en L; entrenadas con L=20, quedan cerca del azar. La red aprende algo que funciona hasta la longitud que vio, no la regla.
3. **Profundidad leída.** Con L=80, la GRU y la celda c de la LSTM siguen la profundidad real, y la RNN simple se separa justo donde la cadena baja de cero. Pon el selector en "celda c": la LSTM lleva la cuenta en su celda mejor que en h. Con L=20 la RNN simple cuenta bien casi siempre y se separa solo en los picos de profundidad. La línea dibujada es de una cadena; el R² de la leyenda es de muchas.
4. **Inicialización, L=80.** La ortogonal y la identidad aprenden en cuatro semillas de cinco; la de omisión, en ninguna. Una matriz que conserva la señal ayuda con dependencias medianas, aunque en la suma con T=100 no alcance. La identidad es la que mejor lee la profundidad de las tres, y la que peor generaliza a 2L.
5. **Activación.** Con L=20 y L=40 la ReLU aprende mucho antes que la tanh. Aquí no diverge.
6. **Recaída.** Una red puede aprender y después perderlo: con L=80 y la semilla 42, la LSTM aprende en la época 9 y termina en 80.7 %.

### Manchas solares

1. **Celda.** Con W=12 las tres redes quedan juntas (alrededor de 0.27). Con W=66 y W=132 la GRU y la LSTM bajan a 0.15-0.16 y la RNN simple se queda en 0.19-0.20, y la diferencia es mayor que lo que varía entre semillas. La ventaja de las compuertas aparece cuando la ventana cubre buena parte del ciclo.
2. **Todas aprenden.** Todas las redes le ganan a la persistencia y a la regresión lineal en pocas épocas; aquí lo que importa es hasta dónde baja cada una. Mira la vista de la predicción.
3. **Los otros módulos.** El número de unidades casi no cambia nada. La identidad se acerca a las redes con compuerta. La ReLU y la tanh quedan parecidas, y nadie diverge.

### Texto

Las cifras son de 60 épocas. "Termina en X bits" es la mediana de la mejor pérdida de prueba de las cinco semillas.

1. **Celda.** Las tres aprenden con los tres valores de T. La GRU termina más abajo que la RNN simple con los tres (con T=100, 2.33 contra 2.45 bits), y la diferencia es mayor que lo que varía entre semillas. La LSTM se separa de la RNN simple solo con T=100 (2.42 contra 2.45); con T=25 y T=50 sus resultados se enciman.
2. **La perilla.** Con T=100, la pérdida de cada posición de la ventana dice cuánto mejora la predicción a medida que la red lee más caracteres. La de la RNN simple baja de 3.61 bits tras leer un carácter a 2.48 tras leer cinco y a 2.40 tras leer diez, y de la posición 25 en adelante se queda entre 2.39 y 2.42; la de la GRU, de 3.56 a 2.40 y 2.27, y después entre 2.24 y 2.30. Así lo leemos, sin haberlo medido directamente: la red aprovecha solo los últimos caracteres. Y por eso, también como lectura, en el texto el desvanecimiento del gradiente no le cuesta a la RNN simple: lo que necesita para predecir está a pocos pasos, y hasta ahí la señal de error todavía llega.
3. **Unidades.** La de 16 unidades no aprende en ninguna semilla con ningún T: se queda entre 2.94 y 3.01 bits, arriba del atajo. La de 128 termina de 0.19 a 0.23 bits más abajo que la de 64, y aprende antes (en la época 8 a 11, contra la 13 a 19). Es al revés que en la suma, donde con T=50 aprendían más seguido las redes chicas.
4. **Inicialización y Activación.** Las diferencias son pequeñas: la ortogonal queda a menos de 0.01 bits de la de por omisión, la identidad de 0.01 a 0.02 bits arriba, y la ReLU de 0.02 a 0.06 bits arriba de la tanh, más cuanto más largo es T. Ninguna red diverge, en ningún módulo ni con ningún T.
5. **El texto generado.** Cada red sortea cada carácter con las probabilidades que da, sin favorecer al más probable (temperatura 1). Todas las redes usan el mismo sorteo, así que dos redes que dan probabilidades parecidas empiezan escribiendo lo mismo y se separan en el primer carácter donde sus probabilidades difieren lo bastante. Compara el texto de una red que no aprendió con el de una que sí, y los dos con "el libro".
6. **Lo que falta.** Ninguna red baja del atajo de 5 caracteres, que predice cada carácter con los cuatro anteriores: con T=100 ese atajo da 2.16 bits, y la mejor red, la de 128 unidades, se queda en 2.23.

### Capas, medido sin interfaz

Este experimento no tiene módulo en el programa; se midió con `experimentos/capas.py` y su tabla completa está en `experimentos/resultados/capas.txt`. Se comparó la RNN simple con tanh y 64 unidades de 1, 2 y 3 capas apiladas (cada capa recibe la salida de la anterior), con cinco semillas y 60 épocas, medido en la GPU. La primera capa nace como la de la red base y las de encima, de la semilla. Cada celda dice de cuántas semillas de cinco aprende la red y, entre paréntesis, su mejor medida (mediana de las semillas):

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
2. **Donde las capas sí ayudan.** En el texto con T=100 la pérdida baja de 2.45 a 2.28 y a 2.21 bits, y en la suma con T=50 aprenden 1, 2 y 4 semillas de cinco; esta última diferencia sale de solo cinco semillas, y hay que repetirla con el Dado antes de fiarse de ella. En las manchas y en los paréntesis con L=40 aprenden todas con cualquier número de capas, y las diferencias de la tabla son pequeñas.
3. **Lectura.** Lo que las capas mejoran, la suma con T=50 y el texto, parece capacidad de la red y no alcance de la señal de error: donde el problema depende de un paso lejano, tener más capas no hace llegar la señal. Esto es una lectura de la tabla, no una medición directa. Las capas, además, traen más parámetros (4 417 con 1 capa y 21 057 con 3 en la suma), así que la tabla no separa el efecto de apilar del de tener más parámetros.
4. **Por qué no es un módulo.** Con las dependencias largas ninguna semilla aprende con ninguna cantidad de capas, que es la lección que ya da el módulo Unidades.

## Datos y atribución

- La serie de manchas solares es del WDC-SILSO, Royal Observatory of Belgium, Bruselas, publicada bajo la licencia CC BY-NC 4.0.
- El Quijote es la edición de Project Gutenberg, de dominio público.

Los detalles están en `datos/ATRIBUCION.md`.
