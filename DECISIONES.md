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
- **D8** — La RNN simple y la LSTM usan la inicialización por defecto de
  PyTorch, sin tocar el sesgo de la compuerta de olvido. Se revisa en la
  Etapa 2 si la LSTM no resuelve la suma con T grande.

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
  no está en la especificación; se añadió aquí y es provisional.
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
