Para TalleRNN el criterio de elección es distinto al de TalleCNN. El enjambre compara una RNN simple contra una LSTM o GRU, así que el problema tiene que tener una perilla que haga aparecer y desaparecer la ventaja de la LSTM. Esa perilla es la longitud de la dependencia: con dependencias cortas las dos aprenden igual, y con dependencias largas la simple se queda atascada porque su gradiente se desvanece al propagarse hacia atrás en el tiempo. Un problema con esa perilla cumple además el principio de la suite de no presentar una arquitectura como superior en general: la misma pantalla enseña cuándo gana la LSTM y cuándo no.

Los problemas que se usan en la literatura y en cursos caen en cuatro familias.

**Tareas sintéticas de memoria.** Son las canónicas para estudiar este efecto, porque se diseñaron para eso.

- **El problema de la suma** (adding problem), de Hochreiter y Schmidhuber (1997), usado después por Le, Jaitly y Hinton (2015). Cada entrada es una secuencia de longitud T de pares: un número uniforme en [0, 1] y una marca que vale 1 en dos posiciones y 0 en las demás. La salida es la suma de los dos números marcados. Tiene una línea base exacta: predecir siempre 1 da un error cuadrático medio de 1/6 ≈ 0.167, que es la varianza de la suma de dos uniformes. "No aprendió" se ve como una curva de pérdida pegada a esa línea. La perilla es T: con T pequeño las dos redes bajan de la línea base, y al crecer T la simple deja de hacerlo. El T exacto donde ocurre depende de la inicialización y del optimizador, así que habría que medirlo.
- **La tarea de copia** (copy memory), de Arjovsky y colaboradores (2016). La red ve unos diez símbolos, luego T posiciones vacías, y tiene que repetirlos. También tiene línea base calculable y la misma perilla.

**Lenguajes formales.** Es la familia de las gramáticas y los autómatas.

- **La gramática de Reber incrustada**, del mismo artículo de 1997. El segundo símbolo de la cadena determina el penúltimo, y en medio hay una subcadena de longitud variable. Es la dependencia larga en su forma más pura.
- **Paréntesis balanceados** (Dyck-1 y Dyck-2) y **aⁿbⁿ**. Exigen contar, y una LSTM puede aprender a usar una celda como contador. Lo interesante para clase es que se puede mirar el estado oculto y ver si una neurona sube con cada paréntesis que abre y baja con cada uno que cierra. Eso es el equivalente de los mapas de características de TalleCNN: ver qué representa la red por dentro.

**Series temporales reales.** Dan el contacto con datos que no se fabricaron para la prueba.

- **Seno con ruido, y Mackey-Glass.** El seno es el caso donde la RNN simple basta, útil como contraejemplo. Mackey-Glass es caótica y es la prueba estándar de las redes de eco (ESN), así que serviría también al módulo de redes especiales.
- **Número mensual de manchas solares** (serie SILSO). Es clásica en series temporales, con datos desde el siglo XVIII y un ciclo de unos 11 años, es decir, unos 132 pasos a resolución mensual: una dependencia larga natural.
- **Pasajeros de aerolínea.** Es muy común en cursos, pero tiene solo 144 puntos, demasiado pocos para comparar dos redes sin que el ruido domine.

**Texto y clasificación de secuencias.** La generación de texto carácter a carácter sobre un corpus pequeño, al estilo del char-RNN de Karpathy, es vistosa: se ve a la red pasar de basura a palabras. La clasificación de reseñas (IMDB) es la más citada, pero necesita vocabulario y embeddings, es más pesada y enseña menos del fenómeno. MNIST fila por fila (28 pasos de 28) reutiliza los datos de TalleCNN y es barato, pero no separa bien las dos arquitecturas. MNIST píxel a píxel (784 pasos) sí las separa, pero es demasiado lento para verlo entrenar en vivo.

**Mi sugerencia para TalleRNN**, como punto de partida y no como decisión:

- el problema de la suma como núcleo, con T como control, porque su línea base exacta hace visible el fallo;
- un lenguaje formal, Reber incrustada o paréntesis, para la parte discreta y la inspección del estado oculto;
- una serie real, las manchas solares, para el contacto con datos.

Los tres caben enteros en memoria como tensores. Con eso TalleRNN probablemente podría entrenar sin procesos de carga, lo que según lo que te dije antes evitaría toda la clase de problemas de I19 y D186; es inferido, sin medir.

Para la visualización central, el candidato natural sería la norma del gradiente de la pérdida respecto al estado oculto en cada paso de tiempo, dibujada para las dos redes lado a lado. En la RNN simple se vería cómo decae hacia los primeros pasos. Sería el equivalente del Grad-CAM de TalleCNN.

Aquí tienes cuatro problemas prácticos donde el orden temporal de los datos es la clave del éxito, dejando en clara desventaja a un perceptrón multicapa (MLP):

**1. Mantenimiento predictivo en maquinaria (Sensores IoT)**

* **El problema:** Predecir si una turbina o motor va a fallar analizando sus sensores de temperatura y vibración en tiempo real.
* **Por qué el MLP falla:** Evalúa cada lectura como un evento independiente. Un registro aislado de 95°C podría no disparar una alarma por sí solo según los pesos de la red.
* **Ventaja de la RNN:** Tiene memoria para identificar tendencias. Detecta que una vibración anormal sostenida por 3 minutos, seguida de un aumento de temperatura en los últimos 30 segundos, es la secuencia exacta que precede a una falla mecánica.

**2. Autocompletado inteligente en el teclado del celular**

* **El problema:** Sugerir la siguiente palabra que el usuario quiere escribir.
* **Por qué el MLP falla:** Al tener una entrada de tamaño fijo, normalmente solo ve la última palabra o un número limitado de ellas. Si escribes "banco", no sabe si sugerir "de sangre", "central" o "de madera".
* **Ventaja de la RNN:** Mantiene un estado oculto que arrastra el contexto de la oración completa (o incluso de oraciones anteriores). Si escribiste "Fui al parque y me senté en el", la red sabe por la secuencia que se trata de un asiento.

**3. Reconocimiento de actividad física en pulseras (Smartwatches)**

* **El problema:** Clasificar si el usuario está corriendo, lavándose las manos o si sufrió una caída, usando los datos en 3D del acelerómetro.
* **Por qué el MLP falla:** Un punto de datos aislado (la posición y aceleración del brazo en el milisegundo *t*) no significa nada. Un brazo moviéndose hacia abajo rápido ocurre tanto al nadar como al tropezar.
* **Ventaja de la RNN:** Procesa ventanas de tiempo continuas. Aprende a distinguir la periodicidad rítmica del movimiento al caminar frente al patrón errático, repentino y sin repetición de una caída.

**4. Detección de fraudes en transacciones bancarias**

* **El problema:** Bloquear tarjetas de crédito cuando están siendo usadas por un estafador.
* **Por qué el MLP falla:** Analiza cada compra de manera aislada basándose en monto y ubicación. Una compra de $50 pesos en una gasolinera y luego una de $10,000 en una tienda de electrónica pueden parecer normales por separado.
* **Ventaja de la RNN:** Analiza la secuencia temporal. Aprende el patrón clásico de fraude: tres compras muy pequeñas y seguidas para "probar" que la tarjeta está activa, seguidas inmediatamente por un cargo altísimo en una ubicación inusual.