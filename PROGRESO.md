# PROGRESO.md — TalleRNN

Una entrada por hito.

### Hito 1 — Núcleo de cálculo, sin interfaz — 2026-10-06

- Qué quedó: los cuatro problemas como tensores con su línea base, las tres
  redes con el conteo de parámetros de la especificación, el bucle del par con
  divergencia y copia de pesos, la sonda del gradiente paso a paso, y el arnés
  de consola `experimentos/par.py` que reporta por época. Nada de interfaz.
- Línea base: los cuatro arneses de verificación pasan enteros (datos, modelos,
  entrenamiento y sonda), cada verificación con su control negativo; ningún
  fallo conocido abierto; sin pruebas de mutación.
- Medido por: Miguel, en la PC de la universidad con Linux, leyendo las tablas
  de `experimentos/par.py` en la suma con el módulo Celda y semilla 0; los
  arneses, en la misma máquina. Con T=10 las dos redes bajan de 1/6; con T=100
  la RNN simple se queda en 1/6 las cuarenta épocas y la LSTM despega en la
  época 23 y termina en 0.003.
- Abierto: la escala de la perilla en la suma, las épocas por problema y la
  tasa del descenso de gradiente estocástico con su umbral de recorte siguen
  como valores provisionales en `config.py`, y los cierra la Etapa 2.
- Decisiones: D1 a D16.
