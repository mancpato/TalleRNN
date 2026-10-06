# TalleRNN — Plan de trabajo

26 de septiembre de 2026 · Miguel Ángel Norzagaray Cosío

El plan es de arranque: no se mantiene al día. El avance va en "Dónde estamos" del CLAUDE.md del proyecto y en `PROGRESO.md`. La especificación de referencia es `RNN_Spec.md` (v0.3).

Cada etapa cierra con un hito: algo que se ve al abrir el programa, o que imprime un arnés. Las subtareas se numeran §etapa.subtarea.

El orden sigue una idea: primero el cálculo sin interfaz y las mediciones que cierran las decisiones abiertas de la especificación (§8 de la spec), porque fijan constantes que la interfaz usa: la escala de la perilla, las épocas, los tamaños. Después se trae el esqueleto de TalleCNN, y al final los paneles, en este orden: curvas, gradiente, inspección y resumen. Las curvas van primero porque son la forma más rápida de ver en pantalla que el par entrena.

## Etapa 0 — Arranque

**§0.1 Repositorio y entorno.** Repositorio TalleRNN, hermano de TalleCNN. Entorno conda propio (`tallernn`) creado a partir del `environment.yml` de TalleCNN, para que las dos herramientas se distribuyan por separado. Directorio `datos/` con el CSV mensual de SILSO y el Quijote de Project Gutenberg, y un `ATRIBUCION.md` con la atribución y la licencia de cada uno.

**§0.2 Inventario de lo reutilizable.** Claude Code lee los módulos de TalleCNN y entrega, sin editar nada, una tabla: archivo, qué se copia tal cual, qué se adapta, qué no se usa. En la misma lectura contrasta la disposición de paneles y el tratamiento del divergente con `TalleCNNspec.md` (pendientes de §2 de la spec). Con la tabla se decide el reparto de archivos de TalleRNN y se corrige la sección "Archivos" del CLAUDE.md del proyecto.

**Hito 0.** El entorno importa torch y dearpygui; la tabla de inventario está revisada y el CLAUDE.md del proyecto tiene la lista de archivos definitiva.

## Etapa 1 — Núcleo de cálculo, sin interfaz

Todo en funciones que no conocen la interfaz; el hilo de la Etapa 3 las llamará.

**§1.1 Datos.** Los cuatro problemas como tensores en memoria, dependientes solo de la semilla y la perilla, con sus líneas base calculadas aquí.
- Suma: marcas en la primera y la segunda mitad.
- Paréntesis: negativos construidos directamente (spec §4.2). Las cuatro comprobaciones del generador se hacen una vez, con un arnés de medición, para cada L del control.
- Manchas: solo valores definitivos, partición por fecha del objetivo (prueba desde el ciclo 22), normalización con el entrenamiento, persistencia a 12 meses sobre los mismos objetivos.
- Texto: vocabulario del corpus, 90/10, ventanas nuevas en cada época.

**§1.2 Modelos.** RNN simple, LSTM, IRNN, capa de salida y la incrustación del texto. Tamaños por problema desde `config.py`. Conteo de parámetros totales, comprobado en Python contra la tabla de §3.1 de la spec.

**§1.3 Entrenamiento del par.** Sin DataLoader. Permutación nueva por época, compartida por las dos redes. Adam o SGD según el módulo, recorte según el módulo, detección de divergencia por red (NaN o infinito, pérdida mayor que 10 veces la línea base, o multiplicada por 10 de una época a la siguiente), copia de los pesos de las dos redes al final de cada época, y la mediana por época de la norma del gradiente respecto a todos los parámetros.

**§1.4 Sonda.** Gradiente paso a paso respecto a h_t, y a c_t en la LSTM, con el lote fijo de 64 muestras (spec §5.1). Es un fallo silencioso: un arnés con un control negativo, el de la spec (T=10; el camino paso a paso da gradientes distintos de cero en los primeros pasos y el hook sobre la capa completa da ceros). El resultado pasa a "Conductas verificadas" del CLAUDE.md.

**§1.5 Arnés de consola.** `experimentos/par.py`: entrena el par con un problema, un módulo y una perilla dados, e imprime por época la pérdida de cada red, la línea base y g_t en el primer y el último paso. Es la herramienta de toda la Etapa 2.

**Hito 1.** Con el arnés, en la suma y el módulo Celda: con T=10 las dos redes bajan de 1/6; con T grande la RNN simple se queda en 1/6 y la LSTM no. La sonda pasa su control negativo.

## Etapa 2 — Mediciones que cierran la especificación

Todas con el arnés de §1.5, en la PCU y en CPU. Cada una fija una constante en `config.py` y deja una línea en `PROGRESO.md`. Son arneses de medición para decidir un diseño, no de verificación.

**§2.1 Escala de T en la suma.** En qué T se separan la RNN simple y la LSTM. En la misma corrida se contrasta la predicción de la spec: la IRNN debería rivalizar con la LSTM en T=200.

**§2.2 Épocas por problema.**

**§2.3 Recorte.** Tasa de SGD y umbral de recorte, con el protocolo de §3.3 de la spec: la tasa se elige una vez y lo que se mueve es T. Si no hay explosión en ningún T del control, el módulo se revisa conmigo, no se fuerza.

**§2.4 Texto.** Tamaño del vocabulario y de la LSTM para igualar parámetros.

**§2.5 Costo.** Tiempo de la sonda contra el de la época, y CPU contra GPU, en la suma con T=200. Decide si la sonda va en cada época o cada N.

**Hito 2.** Las decisiones abiertas de la spec están cerradas y sus valores en `config.py`. Si una medición contradice la especificación (por ejemplo, que la IRNN no resuelva la suma), se decide conmigo antes de pasar a la Etapa 3.

## Etapa 3 — Esqueleto heredado de TalleCNN

Lo que se copia y lo que se adapta sale de la tabla de §0.2.

**§3.1 Estados, aplicación e interfaz.** Estados de la aplicación, hilo de entrenamiento, colas con su clave (token y época), fronteras entre módulos. Se quita lo propio de imágenes.

**§3.2 Barra global.** Selector de problema, control de la perilla con los valores de cada problema, semilla con dado, texto de las dos arquitecturas con su número de unidades. Los cambios solo se permiten en reposo. La carga cede un fotograma entre fases, como en TalleCNN.

**§3.3 Botones de los tres módulos.**

**§3.4 Hilos conectados.** El hilo de entrenamiento llama al entrenamiento de §1.3 y al final de cada época manda la copia de los pesos. El hilo visual, adaptado de `visualizador.py` de TalleCNN, reconstruye las dos redes con esa copia y calcula la sonda de §1.4. Detener y Reanudar. Cuando una red diverge, deja de entrenar y la otra sigue.

**Hito 3.** Desde la interfaz se eligen problema, módulo y perilla; el par entrena, se detiene y se reanuda. Los paneles están vacíos, salvo una línea de texto con la época y la pérdida de cada red.

Verificación: abriendo el programa. Si se toca el filtrado de paquetes por clave, un control negativo, y no más.

## Etapa 4 — Curvas y gradiente

**§4.1 Panel 2, curvas.** Pérdida y métrica de prueba por época, rectas de línea base (dos en paréntesis), pérdida de entrenamiento y de prueba en el texto, y debajo la norma del gradiente respecto a todos los parámetros, con el umbral de recorte marcado cuando aplica.

**§4.2 Panel 1, mapas de calor.** Una textura por red; escala compartida y fija con piso; fila de la época cero; fila de la divergencia marcada; curva de la época actual con la tasa de decaimiento.

**§4.3 Selector y leyendas.** Selector entre h_t y c_t para la LSTM. En el texto, la leyenda "gradiente de la pérdida del último carácter".

**Hito 4.** Es el hito central de la herramienta. En la suma, módulo Celda, con T grande: el mapa de la RNN simple se apaga hacia los primeros pasos y su curva se queda en la línea base; los de la LSTM no.

## Etapa 5 — Inspección

Los datos de inspección (activaciones, compuertas, la regresión de la sonda lineal, los eigenvalores, el texto generado) se calculan en el hilo visual, con la copia de los pesos de la época, y viajan en el paquete visual; la interfaz solo dibuja.

**§5.1 Suma.** Estado oculto de una muestra con las dos marcas señaladas, y la compuerta de entrada de la LSTM.

**§5.2 Paréntesis.** Profundidad real y la recuperada por la sonda lineal, con su R².

**§5.3 Manchas.** Predicción y serie real en el tramo de prueba.

**§5.4 Texto.** Muestras generadas por las dos redes. La longitud de la muestra y la temperatura se deciden en la subtarea.

**§5.5 Módulo Inicialización.** Eigenvalores de la matriz recurrente con el círculo unitario, al inicio y en la época actual, con la frase de §3.2 de la spec.

**Hito 5.** Cada problema muestra su inspección. Las dos hipótesis de la spec (la compuerta de entrada se abre en las marcas; la LSTM cuenta mejor que la RNN simple) se observan o se descartan, y se anota en `PROGRESO.md` quién lo observó.

## Etapa 6 — Resumen y recorrido completo

**§6.1 Panel 4.** Métrica final, parámetros totales, tiempo por época, época en que cada red superó la línea base, acierto con longitud 2L en paréntesis, y el tratamiento del divergente de TalleCNN.

**§6.2 Recorrido.** Las doce combinaciones de cuatro problemas y tres módulos, cada una con una perilla pequeña y una grande. Lo que la spec dice que "debe ver el alumno" en cada módulo se confirma o se anota.

**Hito 6.** El programa completo corre en la PCU con Linux.

## Etapa 7 — Portabilidad y distribución

Lo que salga de la prueba de TalleCNN en Windows se aplica aquí antes de empezar.

**§7.1** `environment.yml` fijado.

**§7.2** Windows nativo en la PCU; la laptop con Linux y con Windows.

**§7.3** Opción GPU, con el aviso de no determinación.

**§7.4** Paquete para alumnos: un archivo comprimido que se descarga, un programa de configuración, y listo en pocos pasos.

**Hito 7.** Corre en las dos máquinas y en los dos sistemas, y un alumno lo instala desde el paquete.
