# DECISIONES.md — TalleRNN

Una línea por decisión: lo que se aparta de la especificación o de una
decisión anterior, y lo que una sesión futura volvería a discutir. No se
poda.

## Subtarea 1.1 — los datos

- **D1** — La posición de la primera violación de una cadena no
  balanceada (p) se sortea uniforme entre los pares menores que L/2. En
  proporción a los conteos, más de la mitad de las no balanceadas
  empezaría con ")" y el primer símbolo delataría la clase.
- **D2** — La profundidad máxima se iguala por construcción entre las dos
  clases de paréntesis: se sortea primero y la cadena se condiciona a
  ella. Sin eso, la profundidad máxima sola clasificaba hasta el 77 %.
- **D3** — La profundidad media a lo largo de la cadena se acepta aunque
  distingue las clases (Kolmogórov-Smirnov de 0.27 a 0.36):
  aprovecharla exige contar y acumular a lo largo de toda la cadena, que
  es la habilidad que el problema mide.
- **D4** — La perilla de los paréntesis es 20, 40 y 80. Con L=10 la
  primera violación solo cabe en tres posiciones y el primer símbolo
  sigue delatando la clase.
- **D5** — La métrica de las manchas solares divide entre la varianza de
  la serie anterior a 1986-09, no entre la de los objetivos de
  entrenamiento de cada ventana, para que la línea base sea la misma en
  las cuatro ventanas.

## Subtarea 1.2 — los modelos

- **D6** — Tamaños de las dos redes: la RNN simple lleva 64 unidades en
  todos los módulos y problemas; la LSTM, 32 en la suma, los paréntesis y
  las manchas, y 36 en el texto. Con el vocabulario real de 92 símbolos y
  la incrustación de dimensión 16, con esos tamaños el total de
  parámetros de las dos casi coincide. La especificación proponía 35 en
  el texto, calculadas sobre un vocabulario estimado de unos 80.
- **D7** — Los paréntesis tienen una sola salida, un logit con entropía
  cruzada binaria, y no dos clases.
- **D8** — ~~La RNN simple y la LSTM usan la inicialización por defecto de
  PyTorch, sin tocar el sesgo de la compuerta de olvido~~. Reemplazada por D48:
  la LSTM pone el sesgo de la compuerta de olvido en uno. La RNN simple sigue
  con la inicialización por defecto.

## Subtarea 1.3 — el entrenamiento del par

- **D9** — En el módulo Recorte las dos redes parten de pesos idénticos:
  se construye la red A y su estado se copia a la B. Lo único que difiere
  entre ellas es el recorte; si partieran de pesos distintos, parte de lo
  que el alumno viera sería la diferencia entre dos inicializaciones.
- **D10** — La IRNN usa la desviación 0.001 solo en los pesos de entrada.
  Su capa de salida, y la incrustación cuando hay, se copian de la RNN
  simple, para que en el módulo Inicialización las dos redes difieran
  solo en la capa recurrente.
- **D11** — La divergencia por razón entre dos épocas no dispara con
  pérdidas por debajo de `PERDIDA_MINIMA_RATIO`: una pérdida que pasa de
  1e-8 a 1e-7 se multiplicó por diez y no es ninguna explosión. El umbral
  no está en la especificación; se añadió aquí y es provisional. **Modificada
  por D56**, que le añade la condición de quedar por encima de la línea base:
  este umbral solo no bastaba.
- **D12** — De la época en que una red diverge no se guarda copia de los
  pesos, así que la última copia es siempre de una época válida: con
  pesos que no son finitos la sonda no da nada que dibujar.

## Subtarea 1.4 — la sonda

- **D13** — La pérdida de la sonda se suma sobre las muestras del lote en
  lugar de promediarse, para que el valor de g_t no dependa del tamaño
  del lote de sonda. Con la media, cada muestra aportaría su gradiente
  dividido entre 64 y el mapa entero se desplazaría al cambiar el tamaño
  del lote.
- **D14** — El lote de sonda son las primeras 64 muestras del conjunto de
  prueba, siempre las mismas: si cambiaran, la fila del mapa de una época
  no sería comparable con la de la anterior.
- **D15** — ~~g_t para la celda del último paso vale cero~~. Reemplazada
  por D16.
- **D16** — El gradiente respecto a la celda es la derivada total,
  incluido el término que pasa por el estado oculto del mismo paso:
  dc_t = dh_t · o_t · (1 - tanh(c_t)^2) + dc_{t+1} · f_{t+1}. Reemplaza a
  D15, que reportaba la parcial y daba cero en el último paso. Para
  calcularla, la sonda escribe el paso de la LSTM con las cuatro
  compuertas a la vista, usando los pesos de `nn.LSTM`, porque la capa
  entrega h_t y c_t como hermanos y el camino de c_t a h_t queda fuera
  del grafo.

## Subtarea 2.5 — el costo

- **D17** — El entrenamiento acepta un dispositivo y la CPU es el valor por
  omisión. Lo que decide el azar se sortea siempre en la CPU y solo después
  se mueve adonde estén los datos: la permutación de cada época y los
  índices de las ventanas del texto. Con un generador de CUDA la misma
  semilla vería otras muestras en otro orden, y las corridas de clase y de
  la Etapa 2 dejarían de ser comparables entre dispositivos.
- **D18** — La red que reconstruye la sonda queda en modo de entrenamiento
  y no de evaluación. En la GPU, cuDNN se niega a retropropagar una capa
  recurrente en modo de evaluación, que es justo lo que la sonda necesita.
  En estas redes los dos modos calculan lo mismo, porque no llevan
  normalización por lotes ni apagado de unidades.
- **D19** — La sonda se calcula en cada época, en la CPU y en el hilo visual,
  aunque el entrenamiento vaya en la GPU. Cierra lo que §2.5 dejó planteado:
  la sonda tarda unos 0.2 s en la CPU con T=200 y es más lenta en la GPU,
  mientras que la época en la GPU es 33 veces más rápida que en la CPU.

## Subtarea 2.6 — la matriz de memoria

- **D20** — La matriz de memoria se calcula por muestra y no se promedia sobre
  un lote. En la suma, cada muestra tiene sus marcas en otras posiciones, y un
  promedio borraría las columnas que se buscan.
- **D21** — La norma de la matriz de memoria se toma respecto al vector de
  entrada completo del paso s —en la suma el número y la marca, en el texto la
  incrustación—, y es la de Frobenius de la jacobiana del estado del paso t
  respecto a esa entrada.
- **D22** — La función que calcula la matriz de memoria no recibe una red sino
  una función que convierte la secuencia de entradas en la secuencia de
  estados. Así sirve para la RNN simple, para los dos estados de la LSTM y
  después para una red con atención, que no tiene un estado oculto de la misma
  clase.
- **D23** — La función que calcula la matriz de memoria acepta qué componentes
  de la entrada entran en la norma, y por omisión son todas. Amplía a D21: cada
  problema elige qué pregunta le hace a la red. En la suma se reportan las dos,
  la del vector completo y la del canal del número, porque con el vector
  completo la red es sensible a la marca en todos los pasos —una marca en un
  paso no marcado sumaría su número— y eso tapa la selección.

## Subtarea 3.1 a 3.4 — el esqueleto, con la suma

- **D24** — Cambia el orden del plan. La aplicación se construye completa
  primero para la suma: esqueleto, curvas, mapa de gradiente, matriz de
  memoria, inspección y resumen. Las mediciones de §2.1 y §2.3 se hacen
  después del mapa de gradiente. Los otros tres problemas entran después, uno
  por uno, cada uno con sus mediciones, §2.2 y §2.4 incluidas. Miguel quiere
  ver la aplicación pronto; en TalleCNN pasaron semanas sin pantalla.
- **D25** — La matriz de memoria entra en TalleRNN, aunque la especificación no
  la tiene. Es la única vista que separa olvidar por distancia de no saber qué
  guardar, y es el puente hacia la atención (arnés de §2.6).
- **D26** — La matriz de memoria se calcula a petición, en reposo, en la CPU,
  para una muestra y en el hilo visual. En §2.6 cuesta de 1 a 10 s para las dos
  redes, de 3 a 14 veces lo que una época en la GPU.
- **D27** — En la suma, la matriz de memoria se toma respecto al canal del
  número. Con el vector completo, la sensibilidad a la marca en todos los pasos
  tapa la selección: el cociente local va de 9.5 a 17.7 con el vector completo
  y de 35 a 81 con el número.
- **D28** — En la LSTM, la matriz de memoria va respecto al estado oculto por
  omisión, con el mismo selector entre el oculto y la celda que lleva el mapa
  de gradiente. En §2.6 los dos se ven prácticamente iguales.
- **D29** — La escala de color de la matriz de memoria es común a las dos redes
  y fija durante la corrida. Su rango se decide al construir su panel.
- **D30** — El hilo visual no descarta peticiones: las atiende en orden y no se
  salta ninguna. Se aparta de TalleCNN, donde el hilo visual drenaba su cola y
  se quedaba con la última porque lo que dibujaba era el estado actual del
  enjambre. Aquí cada época es una fila del mapa de gradiente, y una fila que se
  tire deja un hueco permanente en el dibujo. Lo que sí se descarta es lo que
  pertenece a un par que ya no existe, por la clave completa y vaciando la cola
  de peticiones al rehacer el par.
- **D31** — El problema, la perilla, el módulo y la semilla solo se pueden tocar
  en reposo, y para volver al reposo con la corrida detenida a medias hay un
  botón de reiniciar que solo se ve ahí. Sin ese botón, detener encierra al
  alumno: desde detenido lo único que ofrece el botón principal es reanudar, y
  para cambiar de corrida habría que esperar a que se agoten las épocas. Cuando
  el par termina no hace falta, porque ahí el botón principal ya es Reiniciar.
- **D32** — Detener no corta la época en curso: pide la parada, el hilo termina
  la época que tiene a medias y mientras tanto el bucle cede fotogramas para que
  la ventana siga contestando. Cuesta lo que dure esa época, unos diez segundos
  en la suma con T=200 en la CPU, medido por Claude Code. La alternativa es
  pasarle el aviso de parada al bucle del par para que ceda entre lotes, que
  toca `entrenamiento.py` y deja la época a medias sin fila en el mapa.

## Subtarea 4.1 — el panel de curvas

- **D33** — En la suma, el panel de curvas dibuja dos rectas de referencia y no
  una: 1/6, rotulada "predecir la media", y 1/6 - 1/(3T), rotulada "sumar todo
  sin mirar las marcas", que se recalcula al cambiar la perilla. La segunda es
  el error mínimo de una red que suma los T números sin mirar el canal de la
  marca —varianza del objetivo 2/12, de la suma total T/12, covarianza 2/12— y
  con T=10 vale 0.1333. En la corrida de Miguel con semilla 556 las dos redes se
  detuvieron ahí, la RNN simple de la época 3 a la 12 y la LSTM de la 4 a la 5,
  y las dos redes del módulo Recorte desde la 18 hasta la 40. Se aparta de la
  especificación, que solo tiene 1/6. `experimentos/verificar_datos.py` la
  comprueba contra el error medido del predictor ajustado sobre los datos.
- **D34** — La escala vertical de las pérdidas es lineal y no logarítmica. Con
  escala logarítmica 1/6 y 0.1333 quedan a una décima de década y no se
  distinguen, y la lección del panel es la meseta en esas rectas y el despegue.
  La gráfica de la norma del gradiente sí es logarítmica, porque allí el
  recorrido es de varios órdenes de magnitud.
- **D35** — Cada red conserva su color en todos los paneles: la red A el azul y
  la red B el naranja, en los tres módulos. El mapa de gradiente y la matriz de
  memoria usarán los mismos, para que el alumno no tenga que volver a aprender
  qué curva es cuál al pasar de un panel a otro.
- **D36** — El eje de épocas va de cero al número de épocas de la corrida y no
  se mueve. Se aparta de TalleCNN, donde el eje seguía a la mayor época
  dibujada con un margen, porque allí el número de épocas podía cambiar y una
  red podía terminar antes por convergencia. Aquí las épocas son fijas y no hay
  parada por convergencia, así que el marco es el de la corrida completa y las
  curvas crecen dentro de él en lugar de reescalarse en cada época.

## Subtareas 4.2 y 4.3 — el mapa de gradiente

- **D37** — La escala vertical de las pérdidas es fija: de cero a 1.12 veces la
  línea base del problema, en toda corrida, y lo que se sale por arriba se marca
  con un triángulo en el borde superior. Antes seguía a las curvas, y Miguel lo
  vio en pantalla: con la semilla 6226 y T=100, donde ninguna red baja, el eje
  se ajustaba al intervalo de 0.1628 a 0.1700 y el ruido de la pérdida llenaba
  la gráfica, que se leía como si las redes oscilaran. La marca del borde existe
  para que una pérdida que explota no desaparezca sin dejar rastro.
- **D38** — Los títulos, las leyendas y los rótulos de las rectas de referencia
  van en una banda encima del área de dibujo y no dentro. Dentro los tapaban las
  curvas: con T=100 la curva de la RNN simple corre pegada a la línea base de
  punta a punta, justo por donde pasaban el título y el rótulo de la segunda
  recta. Cada entrada de la leyenda lleva un trazo de muestra, punteado si
  representa una recta de referencia y continuo si es la curva de una red.
- **D39** — Los dos mapas de gradiente van uno encima del otro, la red A arriba
  y la red B abajo, con el eje de los pasos alineado y dibujado una sola vez
  bajo el de abajo. La lección es dónde se apaga la señal a lo largo de t, y con
  los ejes alineados el mismo paso de las dos redes cae en la misma columna y se
  compara mirando.
- **D40** — La época cero, que es la sonda con los pesos de antes de entrenar,
  es la fila de arriba, y cada época nueva agrega una fila debajo.
- **D41** — Un g_t que vale exactamente cero se dibuja con un color propio, un
  rosa que no está en la rampa, y la leyenda lo dice. Es distinto de ser
  pequeño. ~~El gradiente cayó por debajo de lo representable en 32 bits: en la
  RNN simple con T=100 y semilla 0, el primer paso vale cero exacto en 16 de las
  41 filas, y con la semilla 6226 en 28 de 41~~. Esa explicación era falsa y las
  dos cifras se midieron con la norma en precisión sencilla, que daba cero con
  gradientes que no eran cero. Qué marca el rosa lo fija D79; el color, la
  leyenda y que sea distinto de ser pequeño siguen en pie.
- **D42** — ~~La tasa de decaimiento se muestra como factor por paso, 10 elevado
  a la pendiente del ajuste de log10 g_t contra t~~. El signo lo reemplaza D44;
  lo demás sigue en pie: se muestra como factor por paso y no como pendiente. Es el
  lenguaje de la novena página de BasicRNA, donde la señal se multiplica por un
  factor en cada flecha. El ajuste excluye los ceros exactos, porque su
  logaritmo no existe, y el rótulo dice sobre qué pasos se ajustó. Medido en la
  suma con T=100 y semilla 0: la RNN simple se queda en ×1.6 las cuarenta
  épocas y la LSTM pasa de ×1.25 a ×1.00 en la época 26, que es cuando su curva
  despega.
- **D43** — El rango de la escala de color del mapa va de 1e-12 a 1e0.5 en g_t,
  es común a las dos redes y fijo durante la corrida. Medido por Claude Code en
  tres corridas de 40 épocas de la suma con el módulo Celda (T=100 con semilla
  0, T=10 con semilla 0, y T=100 con semilla 6226): el mayor log10 g_t observado
  es 0.31, así que con el techo en 0.5 no satura nada por arriba; con el piso en
  -12 la LSTM satura el 1.0 % de sus valores y la RNN simple el 34.7 %, que es
  justo su parte apagada. Con el piso en -10 la LSTM saturaría del 6.6 al 10.2 %
  y taparía el recorrido que recorre al encenderse en las épocas 21 a 25; con el
  piso en -20 no saturaría nada, pero su recorrido útil se quedaría en el 55 %
  de la escala y la gradación se perdería.

## Correcciones del panel vistas en pantalla, y el barrido de la suma

- **D44** — El factor por paso es 10 elevado a MENOS la pendiente del ajuste de
  log10 g_t contra t: por cuánto se multiplica la señal de error en cada paso
  hacia atrás, menor que uno cuando se apaga, como el factor de las flechas de
  la novena página de BasicRNA. Reemplaza el signo de D42, que lo daba al revés
  y escribía ×1.74 donde la señal se multiplica por 0.57. En pantalla se escribe
  con palabras, "×0.57 por paso hacia atrás", para que el sentido no haya que
  deducirlo. Medido: en la suma con T=10 y semilla 42, la RNN simple recién
  inicializada da ×0.58, que es la raíz de 1/3 —el radio del disco de
  eigenvalores de su inicialización por omisión— con dos cifras.
- **D45** — Los rótulos de las dos rectas de referencia van uno por fila. Juntos
  en la misma no caben en el ancho del panel y el segundo se cortaba por la
  derecha ("sumar todo sin mirar las ma"), que es lo que Miguel vio en pantalla.
- **D46** — La textura de cada mapa se llena entera con los datos de la corrida,
  repitiendo cada valor en el bloque de píxeles que le toca, en lugar de ocupar
  una esquina y recortar con coordenadas de textura. Con el recorte, los bordes
  izquierdo y derecho del mapa quedaban pegados a píxeles sin pintar y el
  estirado los mezclaba: con T=10 los dos bordes salían grises y borrosos. Con
  la textura llena, cada paso se ve como una columna nítida.
- **D47** — Las mediciones de la Etapa 2 para la suma viven en
  `experimentos/barrido_suma.py` y su salida en `experimentos/resultados/`, que
  va al `.gitignore` porque es regenerable. Lo crudo se guarda caso a caso y una
  corrida nueva se salta lo que ya está: el barrido entero pasa de una hora y
  una interrupción no debería tirar lo hecho. El arnés fuerza tres cosas que la
  interfaz no ofrece —una variante de la LSTM con el sesgo de la compuerta de
  olvido en 1, una tasa distinta en cada red del par, y la cuenta de las normas
  del gradiente lote a lote, envolviendo la función que las mide—, y para
  entrenar una sola red de un par marca la otra como terminada; la trayectoria
  de la que queda es la misma, porque las dos redes no se tocan y la permutación
  de cada época se sortea igual.

## Paso 4 de la ruta de D24 — la matriz de memoria en pantalla

- **D48** — La LSTM inicia el sesgo total de su compuerta de olvido en uno en
  todas las unidades. Reemplaza a D8. Con el sesgo en cero la compuerta arranca
  medio abierta y la celda pierde la mitad de lo que guarda en cada paso, así
  que la red tiene que aprender a cerrarla antes de poder aprender a sumar; con
  el sesgo en uno arranca abierta en un 73 %. Medido en el barrido de 0af2244:
  con T=100 aprenden antes de la época 40 las diez semillas, contra cuatro de
  diez con la inicialización por omisión, y con T=200 las diez en 120 épocas
  contra seis. Vale para todos los problemas y se revisa al medir cada uno. Lo
  comprueba `experimentos/verificar_modelos.py`, con las otras tres compuertas
  como control negativo.
- **D49** — La suma entrena 60 épocas. Con el sesgo de olvido en uno, T=100
  despega en todas las semillas entre las épocas 26 y 40, y con T=200 la mediana
  de despegue es 56: con sesenta el alumno ve que la LSTM también tiene un
  límite en el extremo de la perilla.
- **D50** — El entrenamiento usa la GPU si existe y calcula, y la CPU si no; la
  barra global dice cuál. Una opción de la línea de comandos, `--cpu`, fuerza la
  CPU. Se aparta de la especificación, que pedía la CPU por omisión para que las
  corridas fueran reproducibles entre máquinas: en el barrido el destino de cada
  semilla fue el mismo en los dos dispositivos en los cuatro casos medidos, así
  que la velocidad no se paga con una lección distinta. No basta preguntar si hay
  GPU: eso dice que hay tarjeta y controlador, no que PyTorch pueda calcular en
  ella, así que al arrancar se hace una operación y se lee el resultado.
- **D51** — El panel 3 es el panel de una muestra. La matriz de memoria es su
  primer contenido y la inspección de la suma (§5.1 del plan) se agrega ahí en
  el paso 5. Se aparta de la especificación, que lo llamaba panel de inspección.
- **D52** — El cálculo de la matriz de memoria vive en `memoria.py`, en la raíz,
  y el arnés `experimentos/memoria.py` lo importa de ahí en lugar de tener su
  propia copia. Es donde se verificó contra diferencias finitas, y dos
  definiciones de lo mismo se separan en cuanto una se toca.
- **D53** — La matriz se pide a mano con un botón que solo funciona con el par
  detenido, y al pedirla se calculan los dos estados de la LSTM de una vez. El
  selector entre el estado oculto y la celda, que es el mismo del panel del
  gradiente, solo elige cuál se dibuja: cambiarlo no espera entre uno y diez
  segundos a que se recalcule lo que ya se podía haber calculado. Cambiar de
  muestra sí recalcula, porque la matriz en pantalla sería de otra.
- **D54** — El rango de la escala de color de la matriz va de 1e-3 a 1e1, común
  a las dos redes y fijo. Medido por Claude Code en la suma con T=50 y el módulo
  Celda, sobre tres muestras y los dos estados de la LSTM, antes de entrenar y
  después de las sesenta épocas: el mayor valor observado es 10^0.80, así que el
  techo no recorta nada; con el piso en -3 la distancia entre la mediana de las
  columnas marcadas y la de las no marcadas es del 25 al 28 % de la escala en la
  LSTM entrenada, y del 3 al 5 % en la RNN simple, que no selecciona. Con el
  piso en -4 esa distancia baja al 20-23 % y el dibujo pierde contraste. Lo que
  satura en el piso es la red sin entrenar, que olvida hasta 10^-11.
- **D55** — El triángulo s > t de la matriz se pinta de un gris propio, distinto
  del piso de la escala y del color del cero exacto. Ahí la entrada todavía no
  había ocurrido y la derivada es cero por construcción, no porque se haya
  medido que la red no recuerda; son dos cosas distintas y el dibujo no debe
  confundirlas.

## Paso 5 de la ruta de D24 — la inspección y el resumen de la suma

- **D56** — La divergencia por razón entre épocas solo cuenta si la pérdida
  nueva queda además por encima de la línea base del problema. Modifica D11 y se
  aparta de la especificación §7. En el barrido, ocho de diez IRNN con T=25 se
  marcaron como divergentes al rebotar de 1e-4 a 1e-3 después de resolver el
  problema: una red que salta pero sigue mejor que la línea base está rebotando,
  no divergiendo, y marcarla la deja en rojo y sin entrenar en un panel donde de
  hecho había ganado. El umbral de pérdida mínima no basta: con él, ese salto
  pasaba igual.
- **D57** — El panel de una muestra tiene un selector de tres vistas de la misma
  muestra: la matriz de memoria, el estado por unidad y las compuertas. Cada
  vista usa el panel entero, y la de compuertas solo existe cuando una de las
  dos redes es LSTM. Las tres comparten el eje de los pasos en horizontal y
  señalan debajo las dos marcas, así que una columna es el mismo paso en las
  tres.
- **D58** — El estado y las compuertas se calculan en cada época, en el hilo
  visual y en el mismo paquete que la sonda, para la muestra elegida, y se ven
  en vivo mientras el par entrena. Solo la matriz de memoria es a petición y en
  reposo, porque cuesta de uno a diez segundos; el estado y las compuertas no
  derivan nada y son baratos. La muestra se puede cambiar en cualquier momento:
  al cambiarla se pide además la época actual, para que el cambio se vea sin
  esperar a la época siguiente.
- **D59** — Las compuertas y el estado se muestran por unidad, como mapas de
  unidad contra paso, y nunca promediados. En el arnés de §2.6 la media de la
  compuerta de olvido de la LSTM entrenada fue 0.59, que leída sola diría que la
  red olvida casi la mitad en cada paso, mientras la matriz de memoria mostraba
  que casi no olvida: la media mezcla las unidades que guardan con las que no, y
  las que guardan son unas pocas.
- **D60** — En la suma, el resumen dice en qué época aprendió cada red: la
  primera con pérdida de prueba por debajo de 0.05, el mismo criterio del
  barrido. Se aparta de la especificación §6, que dice "superó la línea base":
  en la suma las dos redes cruzan 1/6 en las primeras épocas al llegar a la
  meseta de 1/6 - 1/(3T), y esa época no dice nada. El umbral está por debajo de
  1/12, que es el error de recordar solo la marca cercana, así que bajar de ahí
  exige haber usado las dos marcas.
- **D61** — Las matrices de memoria no son cuadradas: vez y media más anchas que
  altas, y con más alto que antes, porque la fila de abajo de la ventana pasa de
  llevarse el 35 % del alto al 42 %. Con el área cuadrada los números del eje de
  los pasos no caben y el dibujo queda pequeño; con la ventana en su tamaño
  mínimo y T=100, la matriz pasa de 102 por 102 píxeles a 249 por 166. El nombre
  de cada red va dentro de su propia matriz, en el triángulo vacío de arriba a
  la derecha, donde no hay nada que tapar. Propuesta de Miguel.
- **D62** — Las marcas numeradas del eje de los pasos son las que caben
  rotuladas en el ancho del área, no una cada tantos pasos. Con T=100 en un área
  estrecha, una cada diez salían pegadas y se leían como un solo número,
  "102030405060708090100". Y el marco de cada vista se dibuja por fuera del
  área y no encima: encima se comía la mitad de la primera y la última columna,
  que con T=100 miden dos píxeles, y una marca en el primer paso o en el último
  se quedaba sin verse.

## Paso 6 de la ruta de D24 — los eigenvalores de la matriz recurrente

- **D63** — La ruta de D24 lleva dos pasos más antes de los otros tres
  problemas: el 6 es la vista de los eigenvalores y las correcciones de lo que
  se vio en pantalla del paso 5; el 7, el recorrido de Miguel por la suma en los
  tres módulos, con T pequeña y grande. Después, paréntesis, manchas y texto.
- **D64** — La vista de los eigenvalores va en el panel de resumen y no en el de
  una muestra, como decía la especificación §6. El de una muestra es eso, de una
  muestra (D51), y los eigenvalores son de los pesos; en el de resumen se ven a
  la vez que el factor por paso del panel del gradiente.
- **D65** — La vista existe también en el módulo Recorte, que la especificación
  no menciona: sus dos redes son RNN simples y parten de los mismos pesos (D9),
  así que en la época cero los dos planos son el mismo y lo que el alumno ve es
  cómo los separa el recorte. En Celda no existe, porque la LSTM no tiene una
  sola matriz que gobierne su memoria: sus pesos recurrentes son las cuatro
  compuertas apiladas y lo que conserva la celda lo decide la compuerta de
  olvido, multiplicando elemento a elemento.
- **D66** — En Inicialización la vista compara solo la RNN simple por omisión
  contra la IRNN, como la especificación. Se descartó agregar la pareja LSTM con
  sesgo de olvido por omisión contra LSTM con sesgo uno: pide un selector de
  pareja, los eigenvalores no la explican —la LSTM no tiene una sola matriz— y
  su contraste en una sola corrida es débil.
- **D67** — El mayor valor singular se dibuja como círculo punteado y no solo
  como cifra. Todos los eigenvalores caen dentro de él, y la distancia entre la
  nube y ese círculo es lo que explica la página de BasicRNA: la matriz puede
  estirar en un paso y apagarse a la larga. Con la inicialización por omisión de
  PyTorch y 64 unidades, el círculo queda fuera del unitario y la nube dentro de
  los dos; en la IRNN los tres coinciden.
- **D68** — La vista no lleva frase que explique los eigenvalores ni los valores
  singulares; la frase de la especificación §3.2 no entra. Los explica BasicRNA y
  TalleRNN solo los muestra. Sí lleva una leyenda con una muestra de cada marca
  —círculo hueco, punto lleno y línea punteada—, porque sin ella las tres no se
  distinguen.
- **D69** — El panel de una muestra arranca en la primera muestra del lote de
  sonda cuya suma se aleje de uno en más de 0.5. La muestra cero de la suma con
  T=100 y semilla 42 suma 0.9992, casi la media, y la RNN simple —que no
  aprendió y predice cerca de la media— acertaba con 1.058: el panel enseñaba a
  las dos redes dando casi el resultado bueno. Medido por Claude Code: la regla
  la cumple el 25 % del conjunto de prueba, pero solo 9 de las 64 muestras del
  lote de sonda con la semilla 42 y 10 con la semilla 0; con las dos, la muestra
  de arranque es la 1 (suma 0.4352) y la 0 (suma 0.4140).
- **D70** — La escala de la vista del estado es fija durante la corrida, común a
  las dos redes y distinta para cada estado: ±1.2 para el oculto y ±8 para la
  celda de la LSTM. Antes seguía a los datos de cada época, así que el mismo
  color significaba una cosa en la época 3 y otra en la 40 y una unidad que
  crecía se veía igual de intensa todo el rato. Medido por Claude Code con un
  arnés desechable, en la suma con T=100 y semilla 42, al final de las 60
  épocas, en Inicialización y en Celda, sobre tres muestras: con el tope 1.2 la
  IRNN satura del 0.02 al 1.61 % de los valores del estado oculto según la
  muestra —su estado es ReLU y llega a 1.206— y las otras tres redes el 0.00 %;
  con el tope 8 la celda de la LSTM satura del 0.00 al 1.41 %. El límite que se
  fijó antes de medir era el 5 %.
- **D71** — El tiempo por época se escribe una vez y no por red: es el de la
  época del par. El bucle entrena las dos redes una tras otra dentro de la misma
  época y no las cronometra por dentro, así que la fila por red escribía dos
  veces el mismo número —la mitad del tiempo del par en cada columna— y en las
  tres capturas de Miguel las dos columnas decían 0.22 s.
- **D72** — Las tres vistas del panel de una muestra dicen qué es cada eje, en
  una línea bajo las marcas numeradas del eje de los pasos y con los dos ejes en
  la misma línea. En vertical no cabe: Dear PyGui no rota el texto, y el nombre
  del eje vertical de lado no entra en el margen izquierdo, que mide lo que
  miden tres dígitos. La línea cuesta 22 píxeles de margen inferior, y eso
  modifica las cifras de D61: con la ventana en su tamaño mínimo y T=100 la
  matriz de memoria pasa de 198 por 132 píxeles a 165 por 110.

## Paso 6, segunda vuelta — lo que salió de mirar las capturas

- **D73** — El módulo Inicialización tiene su propio umbral de recorte,
  `UMBRAL_RECORTE_INICIALIZACION`, en una constante aparte de la del módulo
  Recorte aunque hoy las dos valgan 1.0. La de Recorte es provisional y se
  recalibra cuando se revise ese módulo; si la compartieran, Inicialización
  cambiaría de comportamiento sin que nadie lo decidiera y sus mediciones
  dejarían de valer. El umbral de cada módulo vive en su receta, no en una
  constante única que `crear_par` lea.
- **D74** — En la vista de los eigenvalores, las cifras van en una columna a la
  derecha de los dos planos y no en filas debajo, y el nombre de cada red y la
  época de sus pesos van dentro de su propio plano, en las dos esquinas de la
  izquierda. En este panel lo escaso es el alto y lo que sobra es el ancho: con
  las cuatro filas de texto debajo, el plano se quedaba en 82 píxeles de lado y
  el círculo unitario en 24 de radio, con la nube de la RNN por defecto
  ocupando 14. Con la columna a un lado, y bajando el reparto vertical de la
  ventana de 0.58 a 0.55, el círculo unitario mide 37 píxeles de radio con la
  ventana en su tamaño mínimo y 48 con la de las capturas de Miguel.
- **D75** — La cuenta de cuántos eigenvalores caen en un punto se escribe a
  partir de ocho y no de dos, y se coloca en el primero de dieciséis sitios
  alrededor del punto que no pise ninguna otra cuenta; tapar algún punto se
  admite cuando no queda sitio, callar la cuenta no. Dos eigenvalores cuentan
  como el mismo punto cuando están a menos del radio del punto dibujado, y el
  grupo se mide contra su primer miembro y no contra su centro, que encadenaba
  nubes sueltas en un grupo grande. Medido por Claude Code sobre las corridas
  de las capturas, con la ventana mínima y con la suya: la nube de la RNN por
  defecto no lleva ninguna cuenta —su cúmulo mayor es de dos o tres— y la IRNN
  lleva las suyas, ×64 en la época cero y ×49 a ×62 al final, sin que ninguna
  se solape. Con el mínimo en dos, que es el control, salen de tres a diecisiete
  cuentas por nube.
- **D76** — El círculo del mayor valor singular no se dibuja cuando no cabe en
  el área: queda la marca del borde y la cifra. Precisa D67. Dibujado pegado al
  borde, los dos planos lo enseñaban del mismo tamaño aunque los dos valores no
  se parecieran —2.763 y 2.274 en Inicialización con T=100—, que es leer lo
  contrario de lo que pasa.
- **D77** — El eje de la gráfica de la norma del gradiente incluye los valores
  finitos de una red que divergió. Antes esa red se excluía entera del cálculo
  del rango, y con eso la IRNN de Inicialización con T=200 desaparecía: divergió
  en la época 58, sus cincuenta y siete épocas anteriores valían entre 2 y 20, y
  el eje se quedaba en el umbral de recorte, 1.00, con toda la curva fuera por
  arriba como una fila de triángulos. El gradiente creciendo hasta reventar es
  justo lo que el módulo Recorte tiene que mostrar, y la escala es logarítmica,
  así que un valor grande no aplasta a la otra curva.
- **D78** — Cada rótulo que dice de qué época son los pesos dice la de su red y
  no la del par: el de la curva de la señal de error, el de cada matriz de
  memoria, el de cada mapa del estado y el de cada plano de eigenvalores. Con
  una red divergida las dos van por épocas distintas —la que divergió se queda
  en su última época válida (D12)—, y un solo rótulo en el título mentía sobre
  una de las dos.

## Paso 7 de la ruta de D24 — el recorrido de Miguel por la suma

- **D79** — La norma de g_t se calcula en doble precisión y en doble precisión
  viaja hasta el dibujo, aunque el gradiente siga en la precisión sencilla en
  que la red lo calcula. Así g_t vale cero exactamente cuando el gradiente de
  todas las muestras es cero en todas sus componentes, que es lo único que el
  rosa del mapa marca ahora. Modifica D41. En precisión sencilla la norma eleva
  al cuadrado componentes que al cuadrado se redondean a cero: medido en la suma
  con T=100, semilla 42 y los pesos de la época cero, los pasos 1 a 6 de la RNN
  simple daban cero teniendo las 64 muestras componentes de 1e-24 a 2e-23, y
  antes del cero la norma ya erraba un 91 % en el paso 7 y un 4.3 % en el 10.
  Con la medida en doble precisión ese mismo caso no da cero en ningún paso y el
  factor por paso se ajusta sobre los cien pasos, ×0.58, en lugar de sobre los
  noventa y cuatro que quedaban.
- **D80** — La fila "aprendió" del resumen distingue tres cosas y no dos: sin
  ninguna época no afirma nada y escribe el guion de los números que todavía no
  hay, como la pérdida de prueba de esa misma tabla; mientras la corrida avanza,
  una red que no ha cumplido D60 dice "todavía no"; y "no aprendió" queda para
  cuando la corrida terminó. Antes decía "no aprendió" en las dos redes desde
  antes de la primera época, que se leía como el resultado de una corrida que no
  había corrido.

## Pausa de diseño tras el paso 7 — el costo de entrenar varias redes

- **D81** — Una corrida completa de TalleRNN no dura más que el peor caso de
  TalleCNN en la CPU, que son los 28.6 minutos proyectados para EMNIST-Letters
  con el módulo Filtros a 30 épocas (§2.6 de TalleCNNspec.md). Es el límite con
  que se decide cuántas redes se entrenan a la vez y con qué longitud de
  dependencia, y lo fijó Miguel. La tabla que dice qué cae dentro y qué no la
  escribe `experimentos/costo_enjambre.py`.
- **D82** — El programa redondea a cero los subnormales de float32 en todo el
  proceso. `main` lo pide antes de la primera operación con tensores y antes de
  levantar ningún hilo, porque `torch.set_flush_denormal` solo cambia el hilo
  que lo llama y los hilos nuevos heredan el modo del que los creó. Lo que se
  gana está medido en la CPU: en el módulo Recorte, que son dos RNN tanh de 64
  unidades, una época con T=200 pasa de 14.7 a 5.3 segundos y el factor de T=100
  a T=200 de 5.1 a 2.1; en una RNN tanh de 128 unidades sola, una época con
  T=200 pasa de 19.9 a 3.8 segundos y la corrida de sesenta épocas de 11.0 a 3.9
  minutos. Lo que se paga es nada: con la misma semilla la pérdida sale idéntica
  bit a bit, comprobado en las sesenta épocas del peor caso. Modifica la
  explicación de D41 y precisa D79: el rosa del mapa sigue marcando un gradiente
  que es cero en todas sus componentes, pero en la aritmética que el programa
  usa, que ahora redondea a cero lo que baja de 2^-126. Con T=200, semilla 42 y
  los pesos de la época cero, los pasos con g_t cero pasan de 14 a 45. Lo
  comprueba `experimentos/verificar_redondeo.py`, con un proceso sin redondeo
  como control negativo.
- **D83** — El enjambre tendrá hasta 8 redes en la GPU y hasta 4 en la CPU, como
  en TalleCNN. Se aparta de la especificación, que pide dos siempre (§2). Cabe
  bajo el límite de D81 en todo lo medido de la suma con el redondeo: en la GPU
  ocho redes con T=200 son 2.1 minutos, y en la CPU cuatro redes con T=200 van
  de 9.4 a 19.1 minutos según la red. No se implementa aquí; entra con el
  rediseño de los módulos.
- **D84** — En la gráfica de la señal de error, los valores por debajo del piso
  se marcan con un triángulo en el borde inferior y no con una línea plana, como
  las pérdidas que se salen por arriba (D37). El paso cuyo g_t vale cero lleva
  su triángulo en el rosa del mapa (D41, D79). La curva conserva el piso del
  color del mapa (D43), así que la curva y el mapa dicen lo mismo en la misma
  escala. Antes el valor se aplastaba contra el piso antes de dibujarlo y la
  curva corría pegada a él: con T=100 en la época 21, la de la RNN simple del
  paso 1 al 42, que se lee como un valor constante que nadie midió. Cada red
  lleva su propia fila de marcas, la primera pegada al borde y la segunda
  encima, porque las dos se salen por abajo en los mismos pasos muy a menudo y
  la que se dibujaba después tapaba entera a la otra.
- **D85** — Las mediciones del rediseño parten de una base fija: RNN simple tanh
  de 64 unidades, una capa, pesos por omisión de PyTorch, Adam con tasa 1e-3,
  sin recorte. Cada variante es una copia de esa base construida con la semilla
  y cambiada solo en sus factores, así que la diferencia entre dos filas de una
  tabla es la diferencia entre sus factores y no entre dos inicializaciones. Es
  lo que `experimentos/receta_irnn.py` monta: construye la red del tipo que
  pide su activación, le carga encima el estado de la base para borrar la
  inicialización que ese tipo traiga, y solo entonces aplica su fila. Que la
  base es la RNN simple que el módulo Celda construye con la misma semilla lo
  comprueba ese arnés bit a bit, con otra semilla como control negativo.

## Pausa de diseño — las celdas del módulo Celda

- **D86** — La receta IRNN no entra a TalleRNN, ni como módulo ni como
  excepción declarada. Sin recorte, ni la receta completa ni ninguna de sus
  partes aprende la suma con T=100 en más de una semilla de cinco, medido en
  `experimentos/receta_irnn.py` con las nueve combinaciones de activación,
  matriz recurrente y sesgos con entrada pequeña (fcaa747). Deja sin efecto el
  módulo Inicialización tal como lo describe la especificación (§3.2), que
  comparaba la RNN por defecto con la IRNN.
- **D87** — Todas las celdas del módulo Celda llevan 64 unidades. El número de
  parámetros y el tamaño de lo que pasa de un paso al siguiente son consecuencia
  de la celda: se muestran, pero no cuentan como segunda diferencia. Reemplaza
  los tamaños de D6, donde la LSTM llevaba 32 en la suma, los paréntesis y las
  manchas y 36 en el texto para que el conteo de parámetros de las dos casi
  coincidiera. `config.UNIDADES_LSTM` sigue con los tamaños de D6 hasta que el
  rediseño de los módulos los cambie; mientras tanto,
  `experimentos/celdas_suma.py` fuerza las 64 unidades al construir.
- **D88** — Lo que el tipo de celda no toca —la capa de salida, y en el texto la
  incrustación— se copia de la base, para que empiece igual en todas las redes
  del módulo. Generaliza a todas las celdas lo que D10 pedía solo para la IRNN
  del módulo Inicialización.

## Etapa A, §A.1 — el motor del enjambre

- **D89** — El sesgo de la compuerta de olvido de la LSTM en uno (D48) deja de
  regir. La LSTM va como la construye PyTorch (spec §4.1): con 64 unidades el
  sesgo en uno no cambia lo que aprende en la suma, medido en
  `experimentos/celdas_suma.py`, y así la regla de inicialización es la misma en
  las tres celdas. Con él, el programa tenía una celda inicializada a mano y dos
  por omisión, y esa diferencia habría que explicarla en clase sin que enseñe
  nada. Lo comprueba `experimentos/verificar_modelos.py`, que ahora pide que ese
  sesgo NO sea uno, con el sesgo puesto a mano como control.
- **D90** — Dejan de regir las decisiones de los módulos que la especificación
  1.0 descarta: las dos redes del Recorte con pesos idénticos (D9), la capa de
  salida de la IRNN copiada de la RNN simple (D10), el espectro del módulo
  Inicialización comparando la RNN por defecto con la IRNN (D66) y su umbral de
  recorte propio (D73). Eran del módulo Recorte, que la especificación descarta
  (§4.6), y del módulo Inicialización con la receta IRNN, que D86 deja sin
  efecto. Lo general lo cubren D85 y D88. Con ellas salen del programa el tipo
  de celda IRNN, el recorte del gradiente y el descenso de gradiente
  estocástico.
- **D91** — El azul de la red A y el naranja de la red B (D35) dejan de regir.
  Los colores van por módulo y por valor, con la base en el azul `#378ADD` en
  todos los módulos (spec §8.7): la base es la red de referencia y está en todos,
  así que su color tiene que ser el mismo para no volver a aprenderlo al cambiar
  de módulo. Celda es un módulo de categorías y sus tres valores llevan colores
  distintos, de las paletas de §11 de TalleCNN.
- **D92** — El panel 3 como panel de una muestra (D51) y el espectro en el panel
  de resumen (D64) dejan de regir. El panel 3 vuelve a ser de controles y las
  vistas de la red seleccionada, el espectro incluido, van en el panel 1 debajo
  de los mapas (spec §7, §8.1). El cambio de disposición entra en §A.2 y §A.3
  del plan; §A.1 deja las vistas donde están para no mezclar el motor con la
  pantalla en el mismo paso.
- **D93** — El tiempo por época escrito una vez para el par (D71) deja de regir:
  se mide por red. El panel 4 lo da por red (spec §8.6) y es consecuencia del
  valor de cada una, igual que el número de parámetros; el bucle cronometra
  cada red por dentro de la época en lugar de cronometrar la época entera. Lo
  comprueba `experimentos/verificar_enjambre.py` contra el tiempo de cada red
  entrenada sola, con el reparto en partes iguales como control.
- **D94** — Lo decidido para el par vale para el enjambre. Los mapas apilados
  (D39) son los de todas las redes, en el orden de las casillas. El selector de
  vistas (D57) es de la red seleccionada, con las compuertas si su celda las
  tiene. El espectro (D65) existe si la seleccionada tiene una sola matriz
  recurrente; lo que D65 decía del módulo Recorte deja de regir. Las demás
  decisiones que dicen "las dos redes" o "el par" valen para todas las redes,
  salvo las que D89 a D93 dejan sin efecto.
- **D95** — La matriz de memoria a mano (D53) es de la red seleccionada, y
  cambiar de red en reposo la recalcula, como cambiar de muestra. Cuesta
  segundos por red, así que calcular las de todas sería pagar por lo que no se
  mira: el panel dibuja una sola.
- **D96** — La ruta de D24 y sus pasos 6 y 7 (D63) los reemplazan las etapas de
  `RNN_Plan.md`, versión 1.0.
- **D97** — Cada red del enjambre se construye tras sembrar la semilla otra vez,
  y no todas tras una sola siembra. Se aparta de `generar_enjambre` de TalleCNN,
  que siembra una vez antes de construir el enjambre entero. Así los pesos de
  una red dependen solo de la semilla y de su valor, y no de cuántas casillas
  hay marcadas ni del orden en que se construyeron: con una siembra única,
  desmarcar la GRU cambiaría los pesos iniciales de la LSTM y el alumno vería
  moverse una red que no tocó. Lo comprueba `experimentos/verificar_enjambre.py`
  comparando la LSTM con la GRU marcada y sin ella.
- **D98** — El detalle de la red seleccionada —su estado, sus compuertas, lo que
  predice y su espectro— viaja en el paquete de la época aparte de la sonda, y
  con la época de su propia red. La sonda de una época es de esa época y de
  todas las redes; el detalle es de una sola y de la última época en que esa red
  tuvo pesos válidos, que no es la misma cuando esa red divergió (D12, D78).
  Mezclarlos obligaría a dibujar el detalle de una época en la fila de otra, o a
  dejar el panel vacío para siempre en cuanto la red seleccionada divergiera. La
  red seleccionada y la muestra van en la clave de la petición, para que
  cambiarlas vuelva a pedir la época actual, pero no en el token de vigencia:
  cambiarlas no invalida el enjambre ni tira ninguna fila ya calculada (spec
  §10). Los pesos de la época cero de esa red viajan en la misma petición,
  porque la vista del espectro dibuja dos planos (spec §7.4).

## Cierre de §A.1 — lo que faltaba verificar y lo que la medición decía mal

- **D99** — Cada símbolo de los paréntesis entra con dos números, un canal por
  símbolo: el primero vale uno donde hay un paréntesis que abre y el segundo
  donde hay uno que cierra (`config.DIM_ENTRADA["parentesis"] = 2`). La
  especificación solo dice "el símbolo leído" (§3.1). Con un canal la red
  tendría que leer el signo de un número y la dimensión de entrada no
  coincidiría con la de la suma, que es la que fija la tabla de parámetros.
- **D100** — Las tablas finales de los arneses de medición ya cerrados
  —`barrido_suma.txt`, `receta_irnn.txt` y `celdas_suma.txt`— se guardan en
  git. Se aparta de D47, que dejaba fuera todo `experimentos/resultados/` por
  regenerable: esos tres arneses dejaron de correr al pasar el par a enjambre,
  así que sus resultados ya no se pueden regenerar y son lo único que queda de
  lo que decidieron D48, D49, D86, D87 y D89. Lo crudo —los `.json`— sigue
  fuera.
- **D101** — El punto 4 de `experimentos/costo_enjambre.py` mide su propia base
  —una red sola y el paquete visual de una red— en la misma corrida y justo
  antes del enjambre, en lugar de leerla de los puntos 1 y 2. Esta máquina es
  un escritorio y el tiempo por época de la misma red varía casi al doble entre
  dos corridas según lo que tenga abierto el navegador: con la base de otro día
  la columna de la diferencia decía que el hilo visual encarecía la época un
  63 % con dos redes y un 181 % con cuatro, y midiendo las dos cosas seguidas el
  hilo visual no se nota. La verificación de la matriz de memoria contra
  diferencias finitas pasa a `experimentos/verificar_memoria.py`, que cubre la
  RNN simple, la GRU y los dos estados de la LSTM; estaba en
  `experimentos/memoria.py`, que dejó de correr.

## Etapa A, §A.2 — el panel 1

- **D102** — El clic en un mapa selecciona su red desde §A.2 y no desde §A.3,
  como decía `RNN_Plan.md`. Sin él la vista de las compuertas no se puede ver en
  pantalla: la red seleccionada al abrir es la base, que es una RNN simple y no
  tiene compuertas, y hasta §A.3 no habría forma de cambiarla. El clic en una
  curva y el clic en una casilla siguen en §A.3. La geometría del clic la
  resuelve `visual.mapa_en_punto` sobre las mismas áreas que se dibujaron, como
  `celda_en_punto` de TalleCNN (D71, D146 a D148 de allí).
- **D103** — La pantalla se diseña para cuatro redes como máximo, que es lo más
  que pide un módulo de esta versión (spec §4). El caso de ocho redes no se
  atiende: con cuatro y la ventana en su tamaño mínimo cada mapa mide ya seis
  píxeles de alto, y el alto que le queda a la fila de abajo da para las cinco
  filas de la tabla del resumen —la de rótulos y cuatro redes— y no para nueve.
  Cierra el pendiente de que con más de cuatro redes los factores por paso que
  no caben se quedan fuera: cuatro es el máximo, así que no se quedan fuera.
- **D104** — El selector de vistas lleva siempre las cuatro, y la vista dice lo
  que su red no tiene: la RNN simple no tiene compuertas y la GRU y la LSTM no
  tienen una sola matriz recurrente, como el espectro ya decía (D65). Precisa
  D94. Antes, la de compuertas se quitaba de la lista cuando la red
  seleccionada no las tenía y el selector saltaba solo a la matriz de memoria:
  el alumno cambiaba de red para comparar lo mismo y se encontraba mirando otra
  cosa.
- **D105** — Los márgenes de la izquierda y de la derecha son del panel 1
  entero y no de cada una de sus dos listas de dibujo, y las vistas con pasos
  los usan tal cual. Eso es lo que alinea el eje de los pasos de punta a punta
  del panel (spec §8.3); con un par de márgenes por parte, el dibujo se vería
  bien y la alineación sería falsa. Deja sin efecto la proporción 1.5 de la
  matriz de memoria y su centrado en el panel (D61): el ancho lo fija el panel y
  el alto es lo que queda, así que con T=200 y la ventana en su tamaño mínimo la
  matriz sale cuatro veces más ancha que alta. El nombre de la red dentro de su
  propia matriz, que es la otra mitad de D61, sigue en pie.
- **D106** — Las dos compuertas de la vista de compuertas van una encima de la
  otra y no lado a lado, que es como estaban por D57. Lado a lado cada una se
  quedaba con media anchura y su eje de los pasos no coincidía con el de los
  mapas. Apiladas, las dos ocupan el ancho entero, el eje de los pasos va una
  sola vez bajo la de abajo y el nombre de cada una encima de su mapa, como
  entre dos mapas de gradiente (D39).
- **D107** — La fila superior de paneles pasa de llevarse el 0.55 del alto al
  0.70, y las dos listas de dibujo del panel 1 lo reparten con
  `PROP_MAPAS_Y_SENAL` = 0.67 y un suelo de 120 píxeles para las vistas, que es
  lo que mide la columna de cifras del espectro. El alto cambió de lado al
  juntarse el panel 1: abajo quedan el panel de controles, vacío hasta §A.3, y
  el del resumen, que es su tabla desde que el espectro subió (D92). Lo que no
  cabe en la ventana mínima son los mapas: once píxeles de alto con las tres
  redes del módulo Celda, donde el selector entre h_t y c_t se lleva 19 de los
  que las dos listas reparten, y seis con las cuatro redes de un módulo que no
  lleve LSTM. El reparto lo ajusta Miguel en pantalla.
- **D108** — Entre los dos suelos manda el de los mapas. Si con el suelo de las
  vistas los mapas se quedaran por debajo de lo que
  `visual.alto_minimo_mapas` pide, se les da ese mínimo y las vistas se encogen,
  aunque el espectro pase a dibujar solo su columna de cifras. Unos mapas sin
  alto no se dibujan en absoluto —`areas_mapas` no devuelve áreas— y la mitad de
  arriba del panel se quedaría en blanco con un mensaje en la consola, mientras
  que unas vistas cortas siguen dibujando, que es lo que pide §8.1 de la
  especificación. Solo se llega ahí con cuatro redes, el selector en pantalla y
  la ventana en su tamaño mínimo, y ningún módulo de esta versión produce esa
  combinación. Precisión: el mínimo de la lista de vistas es 140 px y no 120,
  para que el espectro dibuje sus planos en el tamaño de arranque, 1 280×800,
  con el título del espectro y el tercer renglón de la barra (D174, D175).
- **D109** — La gráfica de la señal de error no baja de 20 píxeles de alto, y
  cuando la proporción le daría menos lo que se encoge son los mapas. Veinte es
  el alto más pequeño al que `experimentos/verificar_ejes.py` comprueba que un
  eje logarítmico lleva dos marcas rotuladas sin encimarse. Con cuatro redes y
  la ventana en su tamaño mínimo la proporción le daba 14, y ahí el eje se queda
  sin rótulos: un mapa de un píxel menos sigue diciendo lo mismo, un eje sin
  rótulos no.
- **D110** — Cada renglón de la leyenda de la señal de error empieza por el
  nombre de su red, antes de su factor por paso. Antes decía solo "época 60 ·
  ×0.68 por paso hacia atrás" y la red se reconocía por el color del trazo: con
  dos redes se adivinaba y con cuatro hay que ir a buscar el mapa del mismo
  color para saber de quién es el factor que se está leyendo. El nombre va en
  rojo si la red divergió, como en todos los paneles, y el trazo conserva el
  color de la red.

## Etapa A, §A.3 — los paneles 2, 3 y 4 y la banda de arriba

- **D111** — La línea que dice qué problema se resuelve va junto al selector del
  problema, en el segundo renglón de la barra global, y la que dice qué varía el
  módulo va en el panel de controles. Es una prueba: se verá en pantalla si una
  línea basta o si hace falta otra cosa. La explicación completa va en el
  `README.md` de la Etapa G, que es lo que el alumno lee antes de abrir el
  programa.
- **D112** — Los valores de la señal de error que quedan por debajo del piso se
  marcan con una tira por red debajo del área de la gráfica, del color de su red
  y en el rosa del cero exacto donde g_t vale cero. Se aparta de D84 en la forma
  y no en lo que dice. Es una prueba. Los triángulos que D84 puso decían lo
  mismo y no se leían: con T=200 en la época cero las tres redes caen bajo el
  piso en casi todos los pasos —149, 136 y 140 de 200, medido—, y tres filas de
  triángulos de cinco píxeles de lado, uno por paso, formaban una banda continua
  en la que no se distinguía ni qué red ni dónde.
- **D113** — La época actual va como número grande entre las dos gráficas del
  panel de curvas, pegada a la derecha, y la leyenda de la señal de error la
  omite salvo en una red cuya época no es la actual, que es la que divergió
  (D78). Con eso sale del programa el renglón de texto de arriba del panel de
  curvas, que decía la época y la pérdida de cada red: la época se lee de un
  vistazo desde lejos y las pérdidas están en la tabla del panel 4, que es donde
  se comparan en columna.
- **D114** — La fila de abajo se lleva los píxeles que su contenido pide y no
  una proporción del alto: `ALTO_FILA_INFERIOR`, hoy 206, y todo lo que sobra va
  a la de arriba. Los dos lados son de distinta naturaleza —abajo hay texto y
  controles, que ocupan lo que ocupan, y arriba dibujos que se leen mejor cuanto
  más altos sean—, y con una proporción había que recalcularla cada vez que el
  contenido de abajo cambiaba. Deja sin efecto el reparto de D107.
- **D115** — El clic que selecciona una red en su casilla es el clic en su
  cuadro de color, no en la casilla misma: el de la casilla es el que marca y
  desmarca, y una casilla no puede ser los dos gestos. Precisa §8.7 de la
  especificación, que pide "un clic en su casilla" sin decir dónde. El cuadro de
  una casilla desmarcada no selecciona nada, porque ahí no hay red, y se pinta
  en gris para decirlo.
- **D116** — El eje de los pasos del panel 1 se dibuja una sola vez y al pie de
  todo, debajo de la gráfica de la señal de error y de sus tiras. Estaba
  dibujado dos veces —debajo del último mapa y debajo de la gráfica— y las dos
  veces en sitios distintos de la columna: el marco de la gráfica ponía las
  marcas en el borde derecho de la columna de cada paso y los mapas en su
  centro. Con una sola vez el panel gana 20 píxeles de alto, que en la ventana
  mínima son siete por mapa: los mapas pasan de cinco a doce, medido.
- **D117** — En la gráfica de la señal de error, el paso t se dibuja en el
  CENTRO de su columna y no en su borde derecho. La columna del paso t de un
  mapa va de (t-1)/T a t/T del ancho, así que su centro cae en (t-0.5)/T, y es
  ahí donde tiene que caer el punto de la curva para que una columna sea el
  mismo paso en los mapas y en la señal (spec §8.3). Con T=200 la diferencia era
  de un píxel y medio y no se veía; con T=10 son veintinueve píxeles en la
  ventana mínima, media columna, y el paso 1 de la curva caía sobre la frontera
  entre las columnas 1 y 2 de los mapas. La alineación que §A.2 verificó era la
  de los extremos del eje, no la de cada paso.
- **D118** — El resalte de la red bajo el cursor es solo del panel de curvas, y
  la selección sigue siendo de los cuatro paneles. La gráfica de la señal de
  error también dibuja una curva por red y podría resaltarla, pero vive en el
  panel 1 con los mapas, y repintarla cada vez que el ratón pasa de una curva a
  otra obliga a rellenar las texturas de los tres mapas, que es lo caro del
  fotograma: nueve o diez milisegundos de los dieciséis que hay a sesenta
  fotogramas por segundo, medido por Claude Code cronometrando cada paso del
  fotograma. La selección se repinta una vez y dura hasta el clic siguiente.

## Cierre del hito A — el panel 4 y el resalte de la seleccionada

- **D119** — Las tres pruebas de §A.3 se quedan: la línea que dice qué resuelve
  el problema junto a su selector y la que dice qué varía el módulo en el panel
  de controles (D111), las tiras de lo que queda bajo el piso de la señal de
  error (D112) y el número grande de la época en el panel de curvas (D113).
  Miguel las juzgó en su recorrido de la suma con T=10 y T=200.
- **D120** — La tabla del panel del resumen lleva las seis columnas de §8.6. Le
  faltaban dos, el tamaño de lo que pasa de un paso al siguiente y el factor por
  paso, y no por una decisión: ninguna línea de este archivo las quitaba, y §2
  las pide como las consecuencias del valor de cada red que el alumno tiene que
  ver (regla 3, D87). El tamaño es el que hace ver que con las mismas 64
  unidades la LSTM arrastra 128 números y las otras dos 64, y en el módulo
  Unidades será lo que iguale la RNN de 128 con la LSTM de 64 (spec §4.2). El
  conteo de parámetros pierde la coma de los miles para que las seis columnas
  quepan en el ancho del panel con la ventana en su tamaño mínimo: son 61
  caracteres de los 62 que caben.
- **D121** — La red seleccionada se resalta en los paneles 3 y 4 con una marca
  de dos caracteres delante de su fila —la comilla angular, que está en el
  latín-1 que la fuente cubre— y con su fila a plena opacidad mientras las demás
  van al 130 de 255. Por opacidad y no por tono, porque el tono ya está ocupado:
  es lo que ata cada fila a la curva y al mapa de su red (spec §8.7). La marca
  mide lo mismo que su hueco, así que las columnas no se mueven al cambiar de
  red. El borde del cuadro de color de la casilla, que era el único resalte del
  panel 3, se queda: no estorba, pero solo se nota si se busca.
- **D122** — Qué fila de la sonda le toca a cada red lo decide
  `ui._sondas_de_la_epoca` y solo ahí: la de la época más avanzada que esa red
  tenga, que en una red divergida no es la del enjambre (D12, D78). Lo necesitan
  la gráfica de la señal de error, que dibuja esas filas, y la tabla del panel
  4, que escribe el factor por paso que sale de ellas; con la regla escrita dos
  veces, una red divergida acabaría con una época en la leyenda y otra en la
  tabla en cuanto una de las dos copias se tocara.

## Etapa B, §B.1 — el módulo Unidades y la banda de arriba

- **D123** — El dispositivo se escribe en la barra global solo como "GPU" o
  "CPU", sin marca, sin modelo y sin el tope de redes. Se aparta de §8.2 de la
  especificación, que pedía las tres cosas. La marca y el modelo no cambian nada
  de lo que el alumno hace, y el tope solo importa en el momento en que marca una
  casilla de más, que es cuando el aviso se lo dice con su número; el tope sigue
  donde estaba, en el motor (`config.tope_enjambre`) y en los avisos de las
  casillas. Ese renglón es el que tiene que ceder sitio para que la línea de qué
  resuelve el problema y el dispositivo quepan con un logo a la derecha.
- **D124** — El logo va en la esquina de arriba a la derecha de la barra global,
  con el alto que los dos renglones de la barra permiten, y se esconde cuando la
  ventana se angosta, como en TalleCNN (D105 de allí). Se aparta de §8.2 de la
  especificación, que lo ponía a la derecha de la fila de los botones de módulo;
  esa fila la necesita ahora la línea que dice qué varía el módulo (D125). El
  logo del proyecto es seis veces y media más ancho que alto, así que el alto se
  paga en ancho: con 48 píxeles de alto mide 308 y hace falta una ventana de
  unos 1 390 píxeles para que quepa detrás de la notación compacta de la base.
  Con la ventana en su tamaño de arranque, 1 280, no se ve; lo que lo cambia es
  `config.ALTO_LOGO`.
- **D125** — La línea que dice qué varía el módulo va en la fila de los botones
  de módulo, a la derecha de los botones, y no en el panel de controles. Deja
  sin efecto esa mitad de D111. Es una prueba, como lo era allí: así la línea
  queda pegada a los botones que la cambian, y el panel de controles se queda
  con la otra mitad del principio del enjambre, la línea de lo que es igual en
  todas las redes (spec §2, §8.5).
- **D126** — `RNN_Spec.md` y `RNN_Plan.md` no se recortan al cerrar un hito, al
  revés que la especificación anterior. Son documentos de arranque y las
  decisiones citan sus secciones por número, así que borrarles la parte de un
  hito dejaría esas citas apuntando a nada.
- **D127** — La leyenda de las redes del panel de curvas se reparte en los
  renglones que haga falta, y cada renglón de más le quita a la gráfica de la
  pérdida el alto de un renglón. Antes era siempre un renglón y lo que no cabía
  se dibujaba fuera de la lista y no se veía: con las cuatro redes de Unidades
  en la ventana mínima pide 464 píxeles y el panel deja 360, así que faltaban
  dos redes; con las tres de Celda faltaba la LSTM. Una leyenda a la que le
  faltan redes dice que hay dos curvas cuando hay cuatro, que es peor que una
  gráfica más baja. Es la misma forma que ya tiene la leyenda de la señal de
  error del panel 1, una red por renglón (D110).

## Etapa B, §B.2 y §B.3 — los módulos Inicialización y Activación

- **D128** — El estado que una red dibuja en el panel 1 es el que el selector
  pide si esa red lo tiene y el oculto si no, y de ahí salen también el título
  de su mapa, su renglón de la leyenda de la señal de error, el título de su
  vista del estado y la escala con que esa vista se pinta. Antes todo decía el
  estado del selector, así que con el selector en la celda el mapa de la RNN
  simple se rotulaba "celda c" dibujando el estado oculto, y la vista del estado
  de una red sin celda se pintaba contra el tope de la celda, 8.0 en lugar de
  1.2, y salía casi toda blanca. Cuando todas las redes dibujan el mismo estado
  se dice una sola vez, en el título de encima de los mapas; cuando no, el
  título deja de nombrarlo y lo dice el rótulo de cada mapa. En la leyenda de la
  señal de error el estado va con su letra, h o c, y no con su nombre: con el
  nombre entero el renglón mide 68 caracteres y en la ventana mínima caben 67.
- **D129** — El mapa de la LSTM sí cambia entre el estado oculto y la celda, y
  lo que no cambia es lo que se ve: la mayor diferencia entre los dos, medida
  por Claude Code sobre la suma con T=10 y con T=100 en las primeras épocas, es
  de ×2.4 a ×2.6 en razón, que son 0.4 décadas de las 12.5 que abarca la escala
  de color del mapa, un 3 % de la rampa. Por eso al mover el selector solo se ve
  moverse la gráfica de la señal de error, cuyo eje vertical sigue a los datos.
  No hay nada que corregir en el mapa; lo que se corrige es que los rótulos
  dijeran un estado que no era el suyo (D128).
- **D130** — La activación de la capa recurrente viaja con la copia de los pesos
  al hilo visual, como el tipo de celda y el número de unidades. Es la única de
  las tres que no se caza sola: una red con ReLU y una con tangente hiperbólica
  tienen exactamente los mismos pesos, así que rehacer la copia de una con la
  otra no da ningún error y la sonda sale limpia midiendo una red que no es.
  Un tipo o un número de unidades que no cuadren los rechaza `load_state_dict`.
- **D131** — Lo que una red copia de la base es todo lo que en ella tiene la
  misma forma, y no una lista de capas por nombre. Es la regla general del
  enjambre escrita en una línea (spec §2): en Celda no coincide la capa
  recurrente y sí la de salida, en Unidades no coincide ninguna de las dos, y en
  Inicialización y en Activación coinciden todas, que es justo lo que esos dos
  módulos necesitan —sus redes parten de los mismos pesos y lo que cambia se
  escribe después—. Reemplaza al filtro por prefijo, que nombraba la capa de
  salida y la incrustación.
- **D132** — La matriz ortogonal del módulo Inicialización se sortea tras
  sembrar la semilla otra vez, justo antes de escribirla, y no con el azar que
  quede después de construir la red. Es lo mismo que D97 hace con la
  construcción: así la matriz depende solo de la semilla y del valor, y no de
  cuántos números aleatorios haya consumido la red antes.
- **D133** — En la notación compacta de la barra global, la base escribe el
  símbolo de lo que el módulo varía en lugar de su valor: la H de las unidades y
  la f de la activación, que son las letras que la línea usa detrás para
  enumerar los valores. El módulo Inicialización usa la W de la matriz
  recurrente, aunque §8.2 de la especificación reserve los símbolos para los
  módulos que varían un número: con las palabras "matriz recurrente" la línea
  medía 104 caracteres y en la ventana mínima caben 85.

## Cierre del hito B — la legibilidad de los colores y el criterio de tiempo

- **D134** — La suma se queda con 60 épocas. Precisa D49 con la medición de
  `experimentos/epocas_suma.py`: con 80 y con 100 no cambia nada con T=100 ni
  con T=200 —la LSTM aprende en tres semillas de cinco a las sesenta y en las
  mismas tres a las cien, y las otras dos se quedan en la línea base las cien—,
  y lo único que más épocas añaden ahí son divergencias de la ReLU. Con T=50 sí
  cambia, y para peor: la RNN simple pasa de aprender en una semilla de cinco a
  aprender en tres, así que la lección de Celda se debilita.
- **D135** — En la suma, el caso largo de Celda para clase es T=100: la RNN
  simple no aprende en ninguna de las cinco semillas y la GRU y la LSTM aprenden
  en las cinco, así que la diferencia entre la celda simple y las de compuerta
  se ve entera. T=200 pasa a ser el experimento del límite: ahí la LSTM aprende
  solo en tres de cinco, también con cien épocas.
- **D136** — La lección del módulo Unidades deja de ser una hipótesis (spec §4).
  Medido en `experimentos/epocas_suma.py`: con T=100 y con T=200 no aprende
  ninguna de las cuatro, tampoco la de 128, que tiene casi los parámetros de la
  LSTM de 64; y con T=50 aprenden más las chicas que las grandes —16 unidades en
  cuatro semillas de cinco, 32 en cuatro, 64 en una y 128 en ninguna—. Más
  unidades no alargan la memoria, y en el caso intermedio la estorban.
- **D137** — `experimentos/resultados/epocas_suma.txt` va a git, como las tablas
  de D100. Se aparta de D47, que deja fuera todo `experimentos/resultados/` por
  regenerable: esa tabla es lo que respalda D134, D135 y D136, y regenerarla
  cuesta cincuenta y seis minutos de GPU. Lo crudo —el `.json`— sigue fuera.
- **D138** — El criterio de tiempo de `experimentos/verificar_redondeo.py` mide
  las dos perillas alternando dentro de la misma corrida y compara la mediana de
  los cocientes de cada vuelta, como D101 hizo con `costo_enjambre.py`. El tope
  de 2.2 no cambia. Midiendo primero las cinco épocas de T=100 y después las
  cinco de T=200, la deriva de la máquina entre las dos tandas se iba entera al
  cociente: con el mismo código el factor salió entre 1.95 y 2.38 en seis
  corridas de un mismo día, y el criterio pasó en tres y falló en tres.
- **D139** — El `README.md` lleva, por problema y por módulo, los experimentos
  sugeridos y lo que hay que observar en cada uno. Se escribe en la Etapa G, que
  es la del paquete para alumnos; los de la suma salen del recorrido del hito B
  y de `epocas_suma.txt`.
- **D140** — El color de una red se elige para que su nombre se lea escrito con
  él, y eso manda sobre venir de las paletas de TalleCNN (spec §8.7, D91). El
  criterio es 3 a 1 de contraste contra el fondo de los paneles, que es lo que
  WCAG 2 pide para el texto grande, y lo mide
  `experimentos/verificar_contraste.py` en los cuatro módulos. Cambian dos
  cosas: el naranja del segundo valor de Celda, Inicialización y Activación, que
  daba 2.46 a 1, pasa de #E8832A a #C2690F; y el degradado de Unidades, cuyos
  dos azules claros daban 1.39 y 1.91, deja de ir de claro a oscuro. No puede
  ir: el azul de la base está fijado y da 3.25, así que por encima de él no hay
  sitio. Va de menos a más color dentro de la banda que se lee.
- **D141** — Las filas de la tabla del panel 4 y las cifras de las casillas del
  panel 3 van todas a plena opacidad, también las de las redes que no son la
  seleccionada. Deja sin efecto esa mitad de D121; la otra mitad, la marca de
  dos caracteres delante de la fila, se queda y es la que señala la
  seleccionada. Medido: con la opacidad en 130 de 255 ningún color del programa
  llega a 3 a 1, ni siquiera el gris del texto corriente, que se queda en 2.83;
  y con el azul de la base, que da 3.25 a plena opacidad, no hay ninguna
  opacidad que se note y deje el texto por encima del criterio.

## Etapa C — la medición de los paréntesis
- **D142** — `experimentos/resultados/epocas_parentesis.txt` va a git, por el
  mismo motivo que D137 puso ahí la tabla de la suma: es lo que respalda las
  decisiones de la Etapa C y regenerarla cuesta cincuenta y dos minutos de GPU.
  Precisa el comentario del `.gitignore`, que hablaba de "los arneses ya
  cerrados": este no lo está, porque las decisiones que su tabla respalda
  todavía no se toman. Lo crudo —el `.json`— sigue fuera.
- **D143** — Una red de los paréntesis aprendió en la primera época en que su
  acierto de prueba llega al 90 % (`config.UMBRAL_APRENDE_PARENTESIS`). Es el
  análogo de D60: el umbral queda por encima de lo que logra el atajo del
  problema, que aquí es la profundidad media de la cadena (D3). Medido en
  `experimentos/atajos_parentesis.py`: un clasificador que solo mira esa cifra,
  con el mejor umbral ajustado en el conjunto de entrenamiento, acierta el
  64.1 % con L=80, el 65.5 % con L=40 y el 67.7 % con L=20 en la mediana de las
  cinco semillas, y su máximo sobre las quince corridas es 68.8 %, así que el
  90 % le deja veintiún puntos. De los tres candidatos —90 %, 95 % y 99 %— se
  elige el menor que deja cinco puntos de margen, y son los tres. Con esto el
  criterio de "aprendió" deja de ser uno solo en `app.resumen_redes`, que
  aplicaba el umbral de la suma a los cuatro problemas: ahora cada problema mira
  su cifra y en su dirección —la pérdida, que baja, en la suma; el acierto, que
  sube, en los paréntesis—, y de las manchas y el texto no se dice que ninguna
  red aprendió hasta que su etapa mida su umbral. La tabla de ese arnés no va a
  git, al revés que la de D142: regenerarla cuesta segundos de CPU.
- **D144** — Los paréntesis entrenan 60 épocas, las mismas que la suma. Precisa
  las 40 provisionales de `config.py` con la medición de
  `experimentos/epocas_parentesis.py`: con 100 ninguna lección cambia —lo que se
  mueve son filas de aprendizaje tardío, la de 16 unidades y la ortogonal con
  L=80— y aparecen dos divergencias después de la época 80, una de ellas de la
  red con tangente hiperbólica con L=40 en la época 89, que contradiría la
  lección del módulo Activación: que la que no explota es la tangente
  hiperbólica.
- **D145** — Los valores de la perilla de los paréntesis se quedan en 20, 40 y
  80, los de D4, ahora medidos y no solo elegidos por cómo se generan las
  cadenas. Cada uno enseña una cosa distinta en
  `experimentos/epocas_parentesis.py`: con L=20 aprenden las doce redes y la
  caída del acierto al pasar a cadenas del doble de largo es la mayor, 0.481 de
  mediana; con L=40 aprenden casi todas y lo que se ve es la diferencia de
  velocidad, de la época 5 de la ReLU a la 63 de las 16 unidades; y con L=80 se
  ve qué redes aprenden y cuáles no, que es donde está la lección de Celda.

## Etapa C — los paréntesis en la interfaz y su vista de la profundidad

- **D149** — La sonda de profundidad de los paréntesis es una sola lectura
  lineal por red, ajustada con todos los pasos de las cadenas de ajuste juntos,
  y no una regresión por paso. Un contador es la misma lectura en todos los
  pasos: si en el paso 40 la profundidad 3 se lee de una manera y en el 41 de
  otra, lo que hay en el estado no es un contador. Ajustar paso por paso
  reescalaría cada paso con su propio coeficiente y escondería la saturación que
  la vista existe para mostrar. Su R² se mide en las cadenas que no entraron en
  el ajuste, que son la mitad del lote de sonda: con los mismos pasos del
  ajuste, una lectura con tantos coeficientes como unidades sale alta sin que
  haya ningún contador, y lo que mediría es cuánto cabe una nube de puntos en un
  hiperplano de esa dimensión. El cálculo vive en `profundidad.py` y solo ahí,
  como el de la matriz de memoria en `memoria.py` (D52).
- **D150** — En los paréntesis el panel de curvas lleva tres gráficas y no dos:
  el acierto de prueba con las rectas del 50 % y del umbral del 90 % (D143), la
  entropía cruzada de prueba con la de ln 2, y la norma del gradiente, que es la
  que muestra las divergencias. Las dos primeras no dicen lo mismo: un modelo
  puede tener el 50 % de acierto con una entropía menor que ln 2, y eso se
  discute en clase (spec §5.2). En la suma el panel no cambia.
- **D151** — En los paréntesis la tabla del panel 4 da el acierto de prueba en
  lugar de la pérdida, porque es la cifra del criterio de "aprendió" y la que se
  compara con el umbral que la gráfica dibuja, y entra una columna más con el
  acierto en cadenas del doble de largo, que es el número de la lección de
  generalización (spec §5.2). Las nueve columnas suman los mismos 61 caracteres
  que las ocho de la suma, que es lo que el panel tiene de ancho en la ventana
  mínima.
- **D152** — La vista de la profundidad dibuja todas las redes, aunque va en el
  selector de vistas, que en lo demás es de la red seleccionada (spec §7). Sigue
  la regla de §5: lo que es curva se dibuja para todas. Sus lecturas salen del
  paquete vigente y no del historial de filas de la sonda, al revés que el mapa
  del gradiente, porque la lectura de una red es la de la cadena que se está
  mirando y una fila de una época anterior puede ser de otra muestra; de una red
  que divergió no hay lectura, y su entrada de la leyenda lo dice. Por eso el
  rótulo de la época es uno solo al pie de la vista y no uno por red, al revés
  que en las demás vistas y en el mapa (D78): ahí cada red puede ir por una
  época distinta porque cada una lleva su última copia válida, y aquí todas las
  que hay salen del mismo paquete, que es de una sola época.
- **D153** — La muestra de los paréntesis marca con el triángulo de debajo de
  las vistas su primera violación, que es el paso que la red tiene que recordar
  hasta el final, y una cadena balanceada no lleva ninguna marca. La ausencia
  del triángulo es información y no un hueco: dice que la cadena está bien
  formada, y la línea de la muestra lo escribe además en palabras.

## Cierre del hito C — una sola medida, la recaída y la muestra que abre

- **D154** — En los paréntesis, las casillas del panel de controles, la tabla
  del panel de resumen y la línea de la mejor red dan el acierto de prueba.
  Antes la tabla daba el acierto (D151) y las otras dos la entropía cruzada, así
  que la misma red era "66.8 %" en un panel y "GRU con 0.0269 de pérdida de
  prueba" en el de al lado, y ninguna de las dos se podía comparar con el umbral
  del 90 % que la gráfica dibuja. El acierto es la cifra del criterio de
  "aprendió" de ese problema (D143) y por eso es la que describe a una red.
  Cuál es la mejor también lo decide esa cifra, y con ella la dirección: en los
  paréntesis gana el mayor acierto y en los demás problemas la menor pérdida. La
  entropía cruzada no se pierde: es la gráfica de en medio del panel de curvas,
  con su línea de ln 2 (D150).
- **D155** — Una red que aprendió conserva la época en que aprendió (D60), y si
  su medida de la última época vuelve al lado equivocado del umbral, su fila lo
  dice con una marca de recaída: el signo de admiración detrás de la época en la
  tabla del resumen y la palabra "recayó" en su casilla del panel de controles,
  donde no hay columnas que respetar. Hacía falta porque la recaída existe: con
  L = 80 y la semilla 42 la LSTM del módulo Celda aprende en la época 9 y
  termina en el 80.7 %, y la ortogonal del módulo Inicialización aprende en la
  27 y termina en el 66.8 %, y "época 27" al lado del 66.8 % se lee como que el
  66.8 % cumple el umbral. Los contadores no cambian: el reparto cuenta lo que
  pasó en la corrida, y esa red bajó del umbral en una época, así que sigue en
  "aprendió". Vale en todo problema con umbral medido; donde no lo hay, ninguna
  red aprende y no puede recaer.
- **D156** — En los paréntesis el panel de una muestra abre en la primera cadena
  no balanceada del lote de sonda, y no en la cero. Es la traducción de D69 a
  este problema: lo que la muestra tiene que enseñar es la primera violación, el
  paso que la red ha de recordar hasta el final, y una cadena balanceada no
  tiene ninguna ni lleva triángulo (D153), así que con la semilla 42 el problema
  abría sin la posición que da la lección. La violación se pregunta con la misma
  función que coloca el triángulo, así que las dos coinciden por construcción.

## Etapa D — las manchas solares

- **D157** — Las manchas entrenan 60 épocas, como la suma y los paréntesis, y
  sus valores de W son los de la especificación §5.3: 12, 36, 66 y 132. De 60 a
  100 épocas la mejor medida apenas baja y ninguna de las 180 corridas diverge;
  después de su mejor época las redes oscilan alrededor de una meseta. Con W = 12
  ninguna red se separa de las demás, y con W = 66 y 132 aparece la ventaja de
  las redes con compuerta. Medido en `experimentos/epocas_manchas.py`; el atajo
  lineal y la dispersión entre semillas, en `experimentos/atajo_manchas.py`.
- **D158** — En las manchas una red aprendió en la primera época en que su
  medida de prueba (D5) queda por debajo del atajo lineal con ridge de su W:
  0.3335, 0.2749, 0.2874 y 0.2550 con W = 12, 36, 66 y 132. Es el análogo de
  D60: el umbral va del lado difícil de lo que logra un atajo, y la persistencia
  no sirve porque todas las redes le ganan entre las épocas 1 y 3. Se aparta de
  §5.3, que solo nombra la persistencia como línea base. El atajo lo calcula
  `datos.atajo_lineal_manchas` al cargar el problema, con el peso de ridge
  elegido en la parte final del tramo de entrenamiento.
- **D159** — En las manchas el panel 2 lleva dos rectas sobre la medida de D5:
  la persistencia a 12 meses y el atajo lineal de la W elegida.
- **D160** — La vista de la predicción dibuja todas las redes, como la de la
  profundidad (D152), y se calcula en el paquete de cada época.
- **D161** — La vista de la predicción nombra en su pie la fuente de los datos,
  el WDC-SILSO, Royal Observatory of Belgium.
- **D162** — El texto entrena 60 épocas con la tasa 1e-3 de todo el programa y
  conserva las 64 unidades de la base (spec §3.1): no pasa a arquitectura
  documentada. Con 60 épocas la pérdida sigue bajando hasta la 100, y se acepta.
- **D163** — Los valores de T del texto son 25, 50 y 100. Las redes usan los
  últimos 10 a 25 caracteres (`experimentos/contexto_texto.py`), así que alargar
  T no crea una dependencia que la RNN simple no alcance: el texto es el caso en
  que el desvanecimiento no importa.
- **D164** — En el texto una red aprendió al bajar del atajo de 3 caracteres de
  su T, en bits por carácter de la pérdida de prueba; la recaída es la regla de
  D155. Análogo de D60 y D158. Separa poco: solo no aprende la de 16 unidades.
  El umbral lo calcula `ngramas.py`, el mismo código que mide `atajo_texto.py`.
- **D165** — Con 60 épocas la GRU queda por debajo de la RNN simple en los tres T
  y la LSTM no se separa de ella con T = 25 y 50; con 100 épocas sí se separa. Se
  aceptan 60 épocas sabiéndolo.

## Etapa E — el texto en la interfaz

- **D166** — Las muestras del texto se generan con temperatura 1, 120
  caracteres, desde la ventana de la muestra elegida y con la misma semilla de
  sorteo en cada época, que es también la misma en todas las redes
  (`config.SEMILLA_GENERADO`, fija y no la del enjambre). La vista dibuja todas
  las redes y, encima, la continuación real del libro. Temperatura 1 porque es
  la distribución que mide la pérdida en bits; la semilla fija, para que lo que
  cambia entre épocas sea la red y no el sorteo.
- **D167** — El panel de curvas del texto lleva el atajo de 1 carácter (línea
  base de la especificación) y el de 3 caracteres (umbral de D164), en bits por
  carácter; el de 5 caracteres no entra. La pérdida de entrenamiento va
  punteada en el color de cada red, también en bits.

## Etapa F — el módulo Capas

- **D168** — En el módulo Capas la primera capa recurrente se copia de la base y
  las capas superiores nacen de la semilla, sembrada otra vez antes de construir
  (D97). La regla de copiar lo que coincide en forma (D131) admite piezas de
  capas superiores (`_l1`, `_l2`) que la base no trae, y solo esas: cualquier
  otra pieza que falte en la base sigue siendo un error. Solo la RNN simple se
  apila.
- **D169** — La vista del texto generado no lleva renglones de referencia
  (frecuencia de cada carácter, atajo de 3 caracteres). Las limitaciones de la
  red se leen en sus propias muestras, y mejorarlas es el tema de las
  herramientas de la suite que siguen (atención).
- **D170** — El módulo Capas no entra en TalleRNN. Con las dependencias largas
  (suma T = 100, paréntesis L = 80) ninguna semilla aprende con 1, 2 ni 3 capas,
  que es la lección del módulo Unidades; lo que las capas mejoran (suma T = 50,
  texto) es capacidad y no alcance de la señal de error
  (`experimentos/resultados/capas.txt`). El código de varias capas de
  `modelos.py` y `enjambre.py` se queda.
- **D171** — El README lleva la tabla de `capas.txt` como un experimento medido
  sin interfaz.

## Etapa G — mejoras

- **D172** — La curva de la época cero en la señal de error es solo de la red
  seleccionada, discontinua, en su color, desde la época 1; sale de la fila
  guardada de la época cero, sin recalcular; se interrumpe bajo el piso, sin
  tiras; su renglón de la leyenda lleva el factor por paso medido en esa fila.
  El renglón se reserva siempre, también antes de la época 1, para que los mapas
  no se muevan al terminar la primera época; el alto sale de los mapas.
- **D173** — En los paréntesis, la cadena de la muestra se dibuja alineada con
  los pasos bajo las vistas con eje de pasos cuando cada columna mide al menos
  un carácter, con la primera violación en el color de su triángulo; y se
  escribe siempre entera en un renglón bajo la línea de la muestra, partida
  antes si no cabe. La fila va entre el área y el triángulo, que baja con ella;
  si no cabe, el renglón lleva el rótulo y la cadena entera va en el siguiente.
  Precisión: la fila se omite en una vista cuando con ella esa vista no cabe, y
  la vista se dibuja con el alto que queda (D108); el renglón "cadena:" está
  siempre. La vista de compuertas de una red sin compuertas, si no le caben las
  dos áreas, escribe su aviso en una sola.
- **D174** — Cada vista del panel 1 lleva en su título la pregunta que
  responde; el nombre técnico va al README. La pregunta va al principio y detrás
  van, separados con " · ", los datos que el título ya llevaba (el estado con su
  letra, la red, la época, el largo y la temperatura). El espectro gana un
  renglón de título encima de los planos; el rótulo "señal de error / en cada
  paso" no cambia. Los textos finales de la matriz, el estado y las compuertas
  son los cortos, que caben en la ventana mínima. Precisión: el título del
  texto generado es "¿Qué escribe la red al seguir el libro?", con los datos
  detrás como los demás y al menos un carácter antes de "época N".
- **D175** — La barra global lleva un tercer renglón que distingue la
  dependencia forzada (suma, paréntesis) del contexto disponible (manchas,
  texto). La barra crece 17 px, que salen de la fila de arriba de paneles; el
  logo conserva los 48 px de los dos renglones de arriba.
- **D176** — El umbral de "aprendió" se dibuja en los cuatro problemas con el
  mismo trazo —el gris de las rectas, punteado— y el rótulo "umbral de
  «aprendió»"; su valor sale de `app.umbral_aprende`, la misma función que usa
  `_aprendio_en_esta_epoca`. En la suma es una tercera recta. Los rótulos de las
  manchas y del texto son "atajo lineal, W=<W>" y "atajo de 3 símbolos".
- **D177** — La ventana mínima se queda en 1 100×720, para que el programa
  quepa en pantallas de 768 píxeles de alto. Una vista del panel 1 que no cabe
  escribe dentro de su área "agranda la ventana para ver esta vista" en lugar de
  quedarse en blanco, porque una vista vacía se lee como una falla y la consola
  no la mira nadie; si ni ese renglón cabe, se queda en blanco. Los mapas no
  llevan el aviso. El tamaño recomendado, 1 428×909, va al README.
- **D178** — El README de TalleRNN sigue el marco de los README de la Suite
  (ficha arriba; Organización modular y Autor al final) y lleva dentro la guía de
  estudio, para cumplir D139 sin abrir otro archivo. Los tiempos de "Hardware y
  tiempos" son solo los medidos por `experimentos/costo_enjambre.py`.
