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
