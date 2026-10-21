# TalleRNN — Especificación

Versión 1.0 · 20 de octubre de 2026 · Miguel Ángel Norzagaray Cosío

Especificación de arranque: no se mantiene al día. El avance va en el "Dónde estamos" del `CLAUDE.md` del proyecto y en `PROGRESO.md`, y lo que se aparte de este documento va a `DECISIONES.md`. Las referencias a "la especificación" en las decisiones D1 a D84 son a la versión 0.3, en el commit `6ef2eb9`.

## 1. Propósito

TalleRNN hace observable cómo viaja la información a través del tiempo en una red recurrente, y por qué unas redes conservan lo que otras olvidan. El fenómeno central es el desvanecimiento del gradiente al retropropagar a través del tiempo. La señal de error que llega a un paso lejano es un producto de muchos factores, uno por cada paso intermedio, y si esos factores son menores que uno, la señal se apaga.

Como en el resto de la suite, un enjambre de redes entrena a la vez, y las redes difieren en un solo hiperparámetro (§2). Son hasta ocho redes en la GPU y hasta cuatro en la CPU. Cada problema tiene una perilla, la longitud de la dependencia, que hace aparecer y desaparecer las diferencias entre las redes. La misma pantalla enseña cuándo importa una diferencia y cuándo no, sin presentar ninguna red como mejor en general.

TalleRNN está pensada para estudio personal o en parejas más que para proyectarse en clase.

El alumno debe salir con tres ideas:

1. Con una dependencia corta, la RNN simple aprende igual que las redes con compuerta.
2. Al alargar la dependencia, la RNN simple se queda en la línea base, porque la señal de error no llega a los primeros pasos.
3. Las redes con compuerta no nacen conservando la señal: al empezar, se les apaga casi como a la RNN simple. Lo que las distingue es que aprenden a conservarla.

Cada módulo agrega su propia lección (§4).

Cada problema se lee en tres niveles: si la red aprende (las curvas), hasta dónde llega la señal de error a lo largo de los pasos (el mapa de gradiente), y qué hace la red por dentro (las vistas de la red seleccionada).

## 2. El principio del enjambre

Las redes del enjambre son idénticas salvo en un hiperparámetro, para que lo que se vea se pueda atribuir a él. No se aceptan entrenamientos con más de un hiperparámetro modificado. TalleRNN aplica el principio con tres reglas:

1. Hay una configuración base, completa y visible en pantalla, que es la misma para todas las redes y en todos los módulos (§3).
2. Un módulo es un hiperparámetro, y las redes difieren solo en su valor. Cada red se construye a partir de una copia de la base hecha con la semilla, y se le cambia solo lo que su valor cambia (D85). Lo que el valor no toca empieza igual en todas. Por ejemplo, al cambiar el tipo de celda, la capa de salida se copia de la base, y en el texto también la incrustación (D88).
3. Lo que resulta de cambiar el valor se muestra, pero no cuenta como segunda diferencia: el número de parámetros, el tamaño de lo que pasa de un paso al siguiente y el tiempo por época (D87).

Convenciones que vienen de TalleRNA, TalleRNAmulti y TalleCNN:

- La base se escribe en la barra global en notación compacta, junto con los valores del módulo activo (§8.2).
- El optimizador es el entorno y no una variable: Adam en toda la aplicación, con la misma tasa en todos los módulos.
- Si cambiar un hiperparámetro arrastra a otro, el otro se fija. En el módulo Celda, las tres celdas conservan las 64 unidades de la base aunque su número de parámetros sea distinto.
- El valor de la base está entre los valores de cada módulo, para que la red de referencia esté siempre en pantalla.
- Cada red se rotula por su valor ("GRU", "128 unidades"), y lo que resulta de ese valor se muestra en el panel 4.
- Una excepción al principio se declara en pantalla, como el módulo Variantes de TalleCNN y el módulo Experimentos de TalleRNA. Esta versión de TalleRNN no tiene excepciones.

Todas las redes comparten la semilla, los datos y el orden de los lotes en cada época. Misma semilla no quiere decir mismo punto de partida: cuando dos redes tienen formas distintas, como dos celdas o dos tamaños, sus pesos iniciales no se corresponden. Lo que la semilla garantiza es que la corrida completa se puede repetir.

## 3. La red base y el entorno de entrenamiento

### 3.1 La red base

La base es una RNN simple (`nn.RNN`) con activación tanh, 64 unidades y una capa, con los pesos y sesgos que PyTorch da por omisión (D85).

Con esa inicialización, cada entrada de la matriz recurrente es uniforme entre −1/√H y 1/√H, donde H es el número de unidades. Su varianza es 1/(3H), y el radio del disco donde caen los eigenvalores es √(H · 1/(3H)) = 1/√3 ≈ 0.58, sin importar H. Por eso, al nacer, la señal de error se multiplica por algo cercano a 0.58 en cada paso hacia atrás, cualquiera que sea el número de unidades (D44). Es un número que se explica en clase.

La parte recurrente es la misma en los cuatro problemas. Lo que cambia con el problema es la entrada y la capa de salida:

| Problema | Entrada en cada paso | Salida |
| --- | --- | --- |
| Suma | dos números: el valor y la marca | un número, al final |
| Paréntesis | el símbolo leído | un logit, al final (D7) |
| Manchas | un número | un número, al final |
| Texto | incrustación de dimensión 16 | un logit por símbolo del vocabulario, en cada paso |

Si al verlo correr el texto muestra que 64 unidades no bastan para que se vea su lección, pasa a ser una arquitectura documentada, con su razón escrita, como EMNIST-Letters y SVHN en TalleCNN.

### 3.2 El entorno de entrenamiento

- Adam con sus valores por omisión y tasa 1e-3, la misma en todos los módulos. Un problema puede llevar su propia tasa solo si al verlo correr lo pide; mientras tanto, la de los otros tres problemas es provisional.
- Lotes de 128.
- Sin recorte del gradiente, sin decaimiento de pesos y sin apagado de unidades.
- Un número fijo de épocas por problema: 60 en la suma (D49); en los otros tres, provisional.

## 4. Módulos

Un módulo es un hiperparámetro de la base. Sus valores se eligen con casillas: mínimo dos, y como máximo el tope del dispositivo, hasta ocho redes en la GPU y hasta cuatro en la CPU (D83). El tope es un máximo, no una meta: ningún módulo de esta versión pasa de cuatro valores.

Los botones de módulo van en el orden de la tabla, y la aplicación abre en Celda.

| Módulo | Valores | Base | Lo que debe ver el alumno |
| --- | --- | --- | --- |
| Celda | RNN simple, GRU, LSTM | RNN simple | Con una dependencia corta aprenden las tres; con una larga, solo las de compuerta. Al nacer, la señal se apaga casi igual en las tres; las de compuerta aprenden a conservarla |
| Unidades | 16, 32, 64, 128 | 64 | Más unidades no alargan la memoria: ninguna RNN simple aprende la dependencia larga, ni la de 128, que tiene casi los parámetros de la LSTM de 64 |
| Inicialización | matriz recurrente por omisión, ortogonal, identidad | por omisión | Empezar con una matriz que conserva la señal no basta: al nacer la señal llega casi entera a los primeros pasos, y el entrenamiento la vuelve a apagar |
| Activación | tanh, ReLU | tanh | ReLU aprende antes las dependencias cortas, pero puede explotar; tanh no explota |
| Capas | 1, 2, 3 | 1 | Por ver (§4.5) |

Las lecciones de Celda, Inicialización y Activación están medidas en la suma (`experimentos/celdas_suma.py` y `experimentos/receta_irnn.py`). La de Unidades es una hipótesis y la de Capas está por ver. Un módulo cuya lección no se vea en pantalla se quita; el juicio es de Miguel.

### 4.1 Celda

Las tres celdas llevan 64 unidades (D87) y se inician como las construye PyTorch. La LSTM no lleva el sesgo de olvido en uno de D48: con 64 unidades no cambia lo que aprende en la suma (`experimentos/celdas_suma.py`), y así la regla es la misma para todas las celdas. La capa de salida se copia de la base (D88).

La GRU tiene un solo estado, h_t = (1 − z_t)·n_t + z_t·h_{t−1}, donde z_t es la compuerta de actualización, la fracción del estado anterior que se conserva, y n_t es el candidato, calculado con tanh. La LSTM tiene dos estados, el oculto h_t y la celda c_t, y lo que la celda conserva de un paso al siguiente lo decide la compuerta de olvido f_t.

El número de parámetros es distinto en las tres y se muestra en el panel 4 como consecuencia. La objeción de que una celda gana por tener más parámetros la responde el módulo Unidades.

### 4.2 Unidades

RNN simple con tanh de 16, 32, 64 y 128 unidades. Cambian el número de parámetros y el tamaño de lo que pasa de un paso al siguiente; las dos cosas se muestran como consecuencia. La RNN de 128 iguala a la LSTM de 64 en las dos: tiene casi los mismos parámetros, y pasa al paso siguiente 128 números, los mismos que h_t y c_t juntos.

### 4.3 Inicialización

Cambia solo la matriz recurrente: la de PyTorch por omisión, una ortogonal sorteada con la semilla, o la identidad. La activación es tanh, y los sesgos y los pesos de entrada se quedan como en la base. La receta IRNN, que además cambia la activación, los sesgos y la escala de la entrada, no entra (D86).

### 4.4 Activación

tanh y ReLU, los dos valores que admite `nn.RNN`. Las dos redes tienen los mismos pesos iniciales; solo cambia la activación. Una red con ReLU puede diverger: se marca y las demás siguen (§9.2).

### 4.5 Capas

Una, dos y tres capas apiladas. Entra al final, cuando los otros cuatro módulos ya funcionen en pantalla. En su etapa se decide de qué capa son el mapa de gradiente y las vistas de la red seleccionada, se extienden la sonda, la matriz de memoria y el espectro, que hoy aceptan una sola capa, y se mide si tres capas caben en el límite de tiempo en la CPU (§9.4).

### 4.6 Descartados

- **Recorte.** Con la base en tanh ninguna red diverge, así que no hay nada que recortar.
- **La receta IRNN.** Cambia cuatro cosas a la vez y, sin recorte, no aprende la dependencia larga (D86).
- **El sesgo de olvido en uno,** como valor del módulo Celda o como parte de la LSTM. Con 64 unidades no cambia lo que la LSTM aprende.
- **La LSTM con la compuerta de olvido fija en uno.** En la suma empata con la LSTM completa, porque una celda que nunca olvida es un acumulador.
- **Una red sin recurrencia.** Siempre queda en la línea base; sirve como demostración en clase, no como módulo.

## 5. Problemas

Cuatro problemas. Cada uno tiene una perilla que controla la longitud de la dependencia y una línea base calculable, para que "no aprendió" se vea como una curva pegada a una recta conocida.

| Problema | Tipo | Perilla | Línea base |
| --- | --- | --- | --- |
| Suma | Regresión al final de la secuencia | Longitud T | Error cuadrático de predecir la media: 1/6 ≈ 0.167 |
| Paréntesis balanceados | Clasificación al final | Longitud L | Acierto del 50 %; entropía cruzada ln 2 ≈ 0.693 |
| Manchas solares | Predicción a 12 meses | Ventana W de meses de contexto | Persistencia a 12 meses |
| Texto | Predicción del siguiente carácter | Longitud T del contexto | Entropía de las frecuencias de caracteres, en bits por carácter |

La suma entra primero, con el enjambre. Los otros tres entran uno por uno después, en este orden: paréntesis, manchas y texto. Esta sección fija qué es cada problema: la tarea, la perilla, la línea base y los datos. Las épocas, la tasa de aprendizaje y los valores de la perilla de los otros tres son provisionales y se ajustan al verlos correr. La vista propia de cada uno se decide en su etapa, con la regla de §7: lo que es curva o número se dibuja para todas las redes, y lo que es mapa, solo para la seleccionada.

Los problemas sintéticos se generan como tensores en memoria y dependen solo de la semilla y de la perilla. Las manchas y el texto se leen de archivos que se distribuyen con el programa en `datos/`, con su atribución en `datos/ATRIBUCION.md`.

### 5.1 Suma (Hochreiter y Schmidhuber, 1997)

La red lee una secuencia de T pares, un número y una marca, y al final da la suma de los dos números marcados. Una marca cae en cada mitad de la secuencia, así que la distancia entre ellas crece con T. Se entrena con 10 000 secuencias y se prueba con 2 000.

- Valores de T: 10, 25, 50, 100 y 200. Épocas: 60 (D49).
- Dos rectas de referencia en las curvas: 1/6, "predecir la media", y 1/6 − 1/(3T), "sumar todo sin mirar las marcas", que es el error mínimo de una red que suma los T números sin usar la marca (D33).
- Una red aprendió en la primera época en que su pérdida de prueba baja de 0.05. Ese umbral está por debajo de 1/12, el error de recordar solo la marca cercana, así que bajar de ahí exige haber usado las dos marcas (D60).

### 5.2 Paréntesis balanceados (Dyck-1)

La red lee una cadena de paréntesis de longitud L y al final dice si está balanceada. Todas las cadenas tienen la misma longitud, así que la longitud no sirve de atajo, y las dos clases van en proporción igual. La salida es un solo logit con entropía cruzada binaria (D7).

La primera violación de una cadena no balanceada ocurre en la primera mitad, y después la cadena se recupera. Esa violación es la dependencia larga: la red tiene que recordar durante el resto de la cadena que algo ya falló.

- La posición de la primera violación se sortea uniforme entre los pares menores que L/2, para que el primer símbolo no delate la clase (D1).
- La profundidad máxima se iguala por construcción entre las dos clases (D2). La profundidad media sí distingue las clases, y se acepta, porque aprovecharla exige contar a lo largo de toda la cadena (D3).
- Valores de L: 20, 40 y 80 (D4).
- Las dos líneas base van en las curvas, el acierto del 50 % y la entropía cruzada ln 2, porque un modelo puede tener 50 % de acierto con una entropía cruzada menor que ln 2, y eso se discute en clase.
- Además de la prueba con longitud L, se evalúa con longitud 2L y se reporta en el resumen: es la lección de que la red no aprendió la regla, sino algo que funciona hasta la longitud que vio.
- La vista propuesta es una sonda lineal: una regresión de la profundidad real sobre el estado oculto, paso a paso, con su coeficiente R². Se espera que una unidad tanh de la RNN simple cuente solo hasta una profundidad pequeña antes de saturarse, mientras que la celda de la LSTM acumula sin pasar por tanh.

Queda como extensión, fuera de esta versión, Dyck-2, con dos tipos de paréntesis, que exige una pila y no solo un contador.

### 5.3 Manchas solares (serie mensual SILSO)

Serie del promedio mensual del número total de manchas, publicada por el SIDC de Bélgica, con datos desde 1749; son unos 3 300 valores. Se usan solo los valores definitivos. El ciclo de unos 11 años son unos 132 pasos.

- La red ve una ventana de W meses y predice el valor 12 meses después. Predecir el mes siguiente sería casi suavizar la serie, y el ciclo nunca se pondría a prueba.
- Valores de W: 12, 36, 66 y 132.
- La partición es temporal, por la fecha del valor a predecir, y la prueba empieza con el ciclo 22.
- La línea base es la persistencia a 12 meses: predecir que dentro de un año habrá lo mismo que hoy.
- La métrica divide entre la varianza de la serie anterior a 1986-09, la misma para las cuatro ventanas (D5).
- Es el problema donde la ventaja de las redes con compuerta puede no aparecer, o ser menor que la variación entre semillas. Eso cumple el principio de la suite de mostrar un caso donde la red especializada no gana; el dado sirve para ver cuánto varía el resultado entre semillas.
- La vista propuesta es la predicción contra la serie real en el tramo de prueba.

Los datos de SILSO se publican bajo CC BY-NC 4.0. El uso no comercial en clase cabe. El archivo se distribuye con la atribución al WDC-SILSO, Royal Observatory of Belgium, y el enlace a la licencia.

### 5.4 Texto carácter a carácter

La red lee T caracteres y predice el siguiente. El corpus es el Quijote en su edición de Project Gutenberg, de dominio público, con un vocabulario de 92 símbolos. El último 10 % del libro se reserva para prueba.

- En cada época se muestrean ventanas nuevas del tramo de entrenamiento, así que la red recorre el corpus a lo largo de las épocas. Las curvas muestran la pérdida de entrenamiento y la de prueba, para ver que las redes no memorizan el libro.
- Los caracteres entran por una incrustación de dimensión 16, que se copia de la base en todas las redes (D88).
- El entrenamiento usa la pérdida de todos los pasos. Para que el mapa de gradiente sea comparable con el de los otros problemas, la sonda usa solo la pérdida del último carácter, y la pantalla lo dice junto al mapa: "gradiente de la pérdida del último carácter".
- La vista propuesta son muestras de texto generadas por las redes; su longitud y su temperatura se deciden en su etapa.
- Es el problema más vistoso: se ve a la red pasar de basura a palabras. El mismo corpus puede reutilizarse en TalleAttn.

## 6. El gradiente a través del tiempo

La vista central de TalleRNN es la norma del gradiente de la pérdida respecto al estado oculto en cada paso:

g_t = ‖∂L/∂h_t‖₂, con t = 1, …, T.

Aquí L es la pérdida de la secuencia y h_t el estado oculto en el paso t, tratado como variable intermedia: g_t es el gradiente que llega a h_t desde todos los pasos posteriores, no solo el directo. Es el equivalente del Grad-CAM de TalleCNN: muestra hasta dónde llega la señal de error.

En la RNN simple, el gradiente pasa de un paso al anterior multiplicado por la jacobiana D_t W, donde W es la matriz recurrente y D_t la diagonal con las derivadas de la activación en el paso t. El gradiente que llega a un paso lejano es un producto de muchas de esas matrices, y por eso los eigenvalores de W no cuentan toda la historia (§7.4).

### 6.1 La sonda

La sonda es el cálculo de g_t.

- Se calcula para todas las redes en cada época, y una vez antes de entrenar, en el hilo visual y en la CPU (D19), con la copia de los pesos de la época y sin paso del optimizador.
- Usa siempre las primeras 64 muestras del conjunto de prueba (D14). La pérdida se suma sobre ellas en lugar de promediarse (D13), y g_t es la media de las normas de las 64. La norma se calcula en doble precisión (D79).
- Llama la capa paso a paso: un gancho sobre la salida de la capa completa da cero en todos los pasos menos el último. La red queda en modo de entrenamiento, porque cuDNN no retropropaga una capa recurrente en modo de evaluación (D18).
- En la LSTM se calcula también respecto a la celda c_t, con la derivada total, que incluye el camino de c_t a h_t dentro del mismo paso (D16). La GRU tiene un solo estado.
- En el texto usa solo la pérdida del último carácter (§5.4).
- El cálculo vive en `sonda.py`.

g_t vale cero exactamente cuando el gradiente es cero en todas las componentes de las 64 muestras, en la aritmética del programa, que redondea a cero lo que baja de 2⁻¹²⁶ (D82).

### 6.2 El mapa

- Un mapa de calor por red: en horizontal el paso t, en vertical la época, y el color es log10 g_t.
- Los mapas de todas las redes van uno encima del otro, con el eje de los pasos alineado y dibujado una sola vez (D39).
- La época cero, antes de entrenar, es la fila de arriba, y cada época nueva agrega una fila debajo (D40). Así se separa lo que produce la arquitectura recién iniciada de lo que produce el entrenamiento.
- La escala de color es común a todas las redes y fija durante la corrida, de 1e-12 a 1e0.5 (D43).
- Un g_t que vale cero exacto se pinta de un rosa propio, fuera de la rampa, y la leyenda lo dice (D41, D79). Es distinto de ser pequeño.
- La fila de la época en que una red diverge se marca, y sus filas anteriores se conservan.
- Cada mapa lleva el rótulo del valor de su red, y el de la red seleccionada se resalta (§8.7).
- Si hay alguna LSTM, un selector cambia sus mapas entre h_t y c_t.

### 6.3 La señal de error de la época actual

Debajo de los mapas, con el mismo eje de los pasos, va g_t de la época actual de todas las redes, en escala logarítmica.

- El piso es el de la escala del mapa. Los valores que bajan de él se marcan con un triángulo en el borde inferior, en rosa si son cero, con una fila de marcas por red (D84).
- Cada red lleva su factor por paso: 10 elevado a menos la pendiente del ajuste de log10 g_t contra t, sin los ceros exactos. Dice por cuánto se multiplica la señal en cada paso hacia atrás, y se escribe en palabras: "×0.57 por paso hacia atrás" (D42, D44).
- El factor por paso no es el radio espectral de W: incluye las derivadas de la activación.

Cada época es una fila del mapa, y una fila que falte deja un hueco permanente. Por eso el hilo visual atiende todas las peticiones en orden y no descarta ninguna (D30).

## 7. Las vistas de la red seleccionada

Debajo del mapa y de la señal de error (§8.3), el panel 1 muestra el detalle de una sola red, la seleccionada, como TalleCNN muestra los mapas de características del modelo seleccionado. Un selector elige entre cuatro vistas: la matriz de memoria, el estado, las compuertas y el espectro. Las tres primeras comparten el eje de los pasos con los mapas, y señalan debajo las posiciones que importan en la muestra, como las dos marcas de la suma (D57).

- El estado, las compuertas y el espectro se calculan en cada época, en el hilo visual, y viajan en el paquete de la época (D58). La matriz de memoria se pide a mano y en reposo (D53).
- Cambiar la red seleccionada o la muestra pide además la época actual, para que el cambio se vea sin esperar a la siguiente (D58). La red seleccionada viaja por el mismo mecanismo que la muestra.
- Las escalas de las cuatro vistas son fijas durante la corrida y comunes a todas las redes. Así, al pasar de una red a otra con un clic, el mismo color significa lo mismo.
- Cada rótulo de época dice la de los pesos de su red, que en una red divergida es su última época válida (D12, D78).

### 7.1 La muestra

La muestra se elige entre las del lote de sonda. En la suma arranca en la primera cuya suma se aleje de uno en más de 0.5, para que una red que predice la media no parezca acertar (D69). Junto al selector, una línea dice las marcas de la muestra, su objetivo y lo que predice la red seleccionada.

### 7.2 La matriz de memoria

La entrada (t, s) de la matriz es la norma de Frobenius de la jacobiana del estado del paso t respecto a la entrada del paso s (D21): cuánto depende lo que la red tiene en el paso t de lo que leyó en el paso s. Es la única vista que separa olvidar por distancia de no saber qué guardar (D25). Contiene el mismo producto de jacobianas que el gradiente, recorrido en el otro sentido.

- Se calcula por muestra y no se promedia: en la suma cada muestra tiene sus marcas en otras posiciones (D20).
- Cada problema elige qué componentes de la entrada entran en la norma (D23); en la suma, el canal del número (D27).
- En la LSTM va respecto a h_t, con el mismo selector entre h_t y c_t del mapa; los dos estados se calculan de una vez (D28, D53).
- Cuesta segundos por red, así que se pide con un botón, en reposo, y se calcula en la CPU, en el hilo visual (D26, D53).
- La escala va de 1e-3 a 1e1 (D54). El triángulo s > t, donde la entrada todavía no había ocurrido, va en un gris propio, distinto del piso de la escala y del rosa del cero (D55).
- El cálculo vive en `memoria.py` y recibe una función que convierte la secuencia de entradas en la secuencia de estados, no una red (D22, D52).

### 7.3 El estado y las compuertas

- Mapas de unidad contra paso, nunca promediados: el promedio mezcla las pocas unidades que conservan con las que no (D59).
- La escala es ±1.2 para el estado oculto y ±8 para la celda de la LSTM (D70).
- Las compuertas existen en las celdas que las tienen: en la LSTM, la de entrada y la de olvido; en la GRU, la de reinicio y la de actualización.
- El cálculo vive en `inspeccion.py`.

### 7.4 El espectro

Dos planos complejos de la red seleccionada, uno con los pesos de la época cero y otro con los de la época actual. En cada uno van los eigenvalores de la matriz recurrente como puntos, el círculo unitario y el mayor valor singular como círculo punteado (D67). Todos los eigenvalores caen dentro de ese círculo, y la distancia entre la nube y él es lo que explica BasicRNA: la matriz puede estirar en un paso y encoger a la larga. Junto a los planos van las cifras del mayor módulo de los eigenvalores y del mayor valor singular.

- Si el círculo del mayor valor singular no cabe en el plano, queda su marca en el borde y la cifra (D76).
- Varios eigenvalores en el mismo punto llevan su cuenta (D75).
- No lleva frase que explique los eigenvalores, porque los explica BasicRNA. Sí lleva una leyenda con una muestra de cada marca (D68).
- Existe solo en las redes con una sola matriz recurrente: la RNN simple, con cualquier activación, número de unidades o inicialización. La LSTM y la GRU apilan varias matrices, y la vista lo dice (D65).
- El cálculo vive en `espectro.py`.

## 8. La interfaz

### 8.1 Disposición

Cuatro paneles en una rejilla de dos por dos, como el resto de la suite.

```
+----------------------------------+------------------------+
| 1  Gradiente a través del tiempo | 2  Curvas              |
|    mapas de todas las redes      |    pérdida             |
|    señal de error, época actual  |    norma del gradiente |
|    -- red seleccionada --        |                        |
|    memoria, estado, compuertas,  |                        |
|    espectro                      |                        |
+----------------------------------+------------------------+
| 3  Controles del módulo          | 4  Estadísticas        |
|    botón, casillas, colores      |    contadores, tabla   |
+----------------------------------+------------------------+
```

Si falta espacio, las vistas se dibujan más pequeñas.

### 8.2 Botones de módulo y barra global

- Arriba, una fila de botones con aspecto de pestañas, uno por módulo, y el logo a la derecha. Son botones y no pestañas porque Dear PyGui no deja deshabilitar una pestaña (I30 de TalleCNN).
- La barra global lleva el problema, la perilla y la semilla con el dado. A la derecha va la base en notación compacta, con los valores del módulo activo, el dispositivo y el tope. Por ejemplo, en el módulo Unidades:

  `RNN tanh(H) -> Lineal(1) · H = 16, 32, 64, 128 · Adam 1e-3 · lote 128 · GPU (tope 8)`

  La fuente de Dear PyGui solo cubre el latín-1, así que la flecha se escribe `->` y no se usa "∈".
- El problema, la perilla, el módulo y la semilla solo se cambian en reposo (D31).

### 8.3 Panel 1: el gradiente a través del tiempo

Arriba, los mapas de todas las redes (§6.2). Debajo, la señal de error de la época actual (§6.3). Abajo, las vistas de la red seleccionada (§7). Todo lo que tiene el paso en horizontal va alineado: una columna es el mismo paso en los mapas, en la señal de error y en el estado.

### 8.4 Panel 2: las curvas

- La pérdida de prueba de cada red por época, con las líneas base del problema como rectas horizontales. En la suma son dos (D33); en los paréntesis van la pérdida y el acierto (§5.2); en el texto, también la pérdida de entrenamiento (§5.4).
- La escala vertical es lineal y fija, de cero a 1.12 veces la línea base. Lo que se sale por arriba se marca con un triángulo en el borde superior (D34, D37).
- El eje de las épocas va de cero al número de épocas de la corrida y no se mueve (D36).
- Los títulos, las leyendas y los rótulos de las rectas van en una banda encima del área de dibujo (D38).
- Debajo, la norma del gradiente respecto a todos los parámetros, la mediana de los lotes de cada época, en escala logarítmica. Su eje incluye los valores finitos de una red divergida (D77).
- La curva de la red seleccionada va más gruesa, y la que está bajo el cursor se resalta, como en TalleCNN (D146 a D148 de TalleCNN).

### 8.5 Panel 3: los controles del módulo

- El botón principal, con las etiquetas de TalleCNN según el estado (§8.8): Entrenar enjambre, Detener, Continuar y Reiniciar. Junto a él, un segundo Reiniciar que solo se ve con la corrida detenida (D31). Detener termina la época en curso antes de parar (D32).
- Una casilla por valor del módulo. Cada una lleva el cuadro del color de su red, su pérdida de prueba de la última época y una marca verde si aprendió o roja si divergió. Mínimo dos marcadas; marcar más del tope se rechaza con un aviso. Las reglas viven en el motor, no en la interfaz (D158 a D163 de TalleCNN). Solo se cambian en reposo.
- Debajo, una línea con lo que queda fijo de la base, como en TalleRNAmulti.

### 8.6 Panel 4: las estadísticas

- Arriba, los contadores de TalleRNA con las palabras de TalleRNN: aprendió, divergió, no aprendió y todavía no (D60, D80), y la mejor red, la de menor pérdida de prueba final.
- Debajo, una tabla con una fila por red: la época en que aprendió, la pérdida final, el número de parámetros, el tamaño de lo que pasa de un paso al siguiente, el factor por paso y el tiempo por época. En los paréntesis, además, el acierto con longitud 2L (§5.2).
- Una red divergida recibe el tratamiento de TalleCNN: sin números y con la marca roja.
- Al pie, la zona de avisos de TalleCNN.

### 8.7 Selección y colores

- Una red se selecciona con un clic en su casilla, en su curva o en su mapa, en cualquier momento. La seleccionada se resalta en todos los paneles. Al abrir y al regenerar el enjambre, la seleccionada es la base.
- Cada red conserva su color en todos los paneles. Los módulos de valores en orden (Unidades, Capas) usan un degradado; los de categorías (Celda, Inicialización, Activación), colores distintos. La base lleva el mismo azul, `#378ADD`, en todos los módulos.
- El rojo `#E24B4A` queda para la divergencia, y el rosa del mapa para el cero exacto. Ningún color tiene dos papeles, como en TalleCNN.

### 8.8 Estados

Los de TalleCNN: reposo, entrenando, detenido y terminado. TalleRNN no tiene convergencia, así que la corrida está terminada cuando todas las redes agotaron sus épocas o divergieron. Las épocas son fijas por problema: no hay control de épocas máximas ni botones para agregar épocas, porque el eje vertical del mapa de gradiente son las épocas de la corrida.

## 9. Entrenamiento, divergencia y cómputo

### 9.1 Datos y azar

Los datos son tensores en memoria; no hay DataLoader con procesos. Todas las redes comparten los datos y la permutación de cada época. Lo que se sortea, como la permutación y las ventanas del texto, se sortea en la CPU y después se mueve adonde estén los datos, así que la misma semilla ve las mismas muestras en el mismo orden en cualquier dispositivo (D17).

### 9.2 Entrenamiento y divergencia

- En cada época, cada red activa recorre todos los lotes, y al final se copian sus pesos para el hilo visual. De la época en que una red diverge no se guarda copia (D12).
- Las épocas son fijas y no hay parada por convergencia: una red termina sus épocas o diverge. Una red atascada en la línea base termina normal y conserva sus números.
- Una red diverge si su pérdida es NaN o infinita, si pasa de 10 veces la línea base, o si se multiplica por 10 de una época a la siguiente y queda por encima de la línea base y de un mínimo (D11, D56). La que diverge deja de entrenar y las demás siguen.
- La norma del gradiente respecto a todos los parámetros es la mediana sobre los lotes de cada época.

### 9.3 Dispositivo y aritmética

- El entrenamiento usa la GPU si existe y calcula, comprobado con una operación al arrancar, y la CPU si no. `--cpu` fuerza la CPU, y la barra global dice cuál se usa (D50). El tope del enjambre es ocho redes en la GPU y cuatro en la CPU (D83).
- La sonda y las vistas se calculan en la CPU aunque el entrenamiento vaya en la GPU (D19).
- Los subnormales de float32 se redondean a cero en todo el proceso. `main` lo pide antes de la primera operación con tensores y antes de levantar ningún hilo, porque solo cambia el hilo que lo pide y los hilos nuevos heredan su modo (D82). No cambia lo que las redes aprenden, y evita que en la CPU el gradiente desvanecido cueste más tiempo que el útil. Si PyTorch no acepta el redondeo, el programa lo avisa por consola y sigue.

### 9.4 Límite de tiempo

Una corrida completa no dura más que el peor caso de TalleCNN en la CPU, unos 28.6 minutos (D81). Es el límite con que se decide cuántas redes y qué valores de la perilla caben en cada dispositivo. La suma cabe en todo lo medido. Cada uno de los otros problemas se revisa en su etapa, con `experimentos/costo_enjambre.py`.

## 10. Lo que se reutiliza de TalleCNN

TalleRNN usa la misma pila que TalleCNN: Python 3.11, PyTorch 2.5.1 y Dear PyGui 2.3.1, en su propio entorno de conda, `tallernn`.

Ya heredado:

- El hilo de entrenamiento separado de la interfaz, que nunca toca Dear PyGui ni el estado de la aplicación.
- La frontera interfaz → aplicación → estados, con estados sin importar torch.
- La gestión manual de los callbacks de Dear PyGui (D118 de TalleCNN).
- El tratamiento del divergente en el resumen.

Se reutiliza ahora, sin rediseñarla, la maquinaria del enjambre:

- la generación del enjambre por módulo, con el tope por dispositivo y la misma semilla para todos (§5 de TalleCNN);
- las casillas, con el mínimo de dos, el rechazo al pasar del tope y las reglas en el motor (D158 a D163 de TalleCNN);
- el hilo visual, con sus dos colas, la clave que viaja sin interpretarse, la clave de petición separada de la de repintado, el cierre ordenado de los dos hilos y el aviso si el hilo visual muere (§13.3 a §13.6 de TalleCNN);
- la selección de una red con un clic (D146 a D148 de TalleCNN);
- las paletas por módulo, sin un color en dos papeles (§11 de TalleCNN).

Una diferencia: el hilo visual de TalleCNN drena su cola y se queda con la última petición; el de TalleRNN no descarta ninguna, porque cada época es una fila del mapa (D30). Lo que sí se descarta es lo que pertenece a un enjambre que ya no existe, por la clave completa y vaciando la cola al rehacer el enjambre. Por eso la red seleccionada no viaja en la clave, como el modelo seleccionado de TalleCNN, sino como la muestra elegida (§7).

No se heredan el Grad-CAM, la galería de mapas de características, el carrete de imágenes, el deslizador de épocas, el criterio de convergencia ni el DataLoader con procesos.

Las conductas verificadas de las bibliotecas, de TalleCNN y de TalleRNN, están en el `CLAUDE.md` del proyecto.

## 11. Decisiones abiertas

- **Capas** (§4.5): de qué capa son el mapa y las vistas, la extensión del hilo visual a varias capas y el costo de tres capas en la CPU.
- **Paréntesis, manchas y texto** (§5): épocas, tasa, valores de la perilla, vista propia con varias redes y costo frente al límite de tiempo (§9.4). El texto puede pasar a arquitectura documentada (§3.1).
- **Windows:** comprobar que el redondeo de subnormales alcanza a todos los hilos.
