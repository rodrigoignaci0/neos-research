# Síntesis Parte 2 — Procrustes + prueba causal en Qwen2.5-7B-Instruct

*Generado a partir de los datos ya guardados (sin usar GPU). Todos los números salen de los JSON/CSV copiados a /workspace/parte2_figuras/raw/.*

## 0. Convención de capas (importante)
- **Figuras 1, 2 y 4 y las tablas 2.1–2.4:** índice **0-indexado**: el índice N es la salida del bloque N+1 (el índice 0 es el primer bloque). Qwen2.5-7B tiene 28 capas (índices 0–27); el 0,5B tiene 24 (0–23).
- **Figura 3 y la réplica de Paris (2.5):** convención del paper (hidden_states[L], L0 = embeddings, L28 = última capa).
- **Equivalencia:** L_paper = índice + 1. Por eso el pico del índice **23** equivale a **L24** del paper. Las bandas de fases del paper (Caos L0–8, Organización L9–23, Cristalización L24+) quedan en índice 0 como 0–7, 8–22 y 23–27. La emergencia media del paper, L19,7, equivale a 18,7 en índice 0.

## 1. Pies de figura sugeridos
**Fig. 1 (fig1_procrustes_10tareas_fases).** Capa del pico dominante de cambio de forma (distancia Procrustes entre centroides de respuesta de capas adyacentes) frente a la capa donde el logit lens pone la clase correcta en rank 1 en ≥50 % de los prompts, para 10 tareas de Qwen2.5-7B-Instruct (4 aritméticas, 6 de recuperación). Las bandas son las 3 fases del paper, convertidas a índice 0. La línea punteada es la emergencia media del paper (L19,7). En promedio el pico precede al lens en 2.7 capas; en 7 de 10 tareas lo precede.

**Fig. 2 (fig2_causal_month_vs_city).** Prueba causal (código group.py de shape_peak) en month (28 capas medidas) y city (14 capas medidas). Arriba: Δ Procrustes. Abajo: sonda de identidad, patching de subespacio 2-D, patching de residuo completo y steering rotacional, con sus líneas base de plano aleatorio. En L9 todos los efectos causales están al nivel de la línea base. El control aparece en L22–L23. En city el Δ de las capas 8, 12, 15, 17 y 26 se calculó contra la capa medida anterior, no la adyacente (estrellas huecas).

**Fig. 3 (fig3_paris_replica_vs_paper).** Réplica de la Tabla 1 de paper_three_phases.md («The capital of France is» → " Paris", Qwen2.5-7B-Instruct, prompt crudo, convención del paper). Los cuadrados son valores numéricos de la Tabla 1; los triángulos son cotas «rank > N», no mediciones.

**Fig. 4 (fig4_escala_7B_vs_05B).** Pico Procrustes y emergencia por logit lens en profundidad normalizada ((índice+1)/nº de capas) para city, continent y ctxcolor, las tareas que ambos tamaños resuelven con acc. ≥0,87.

## 2. Tablas resumen verificadas

### 2.1 Las 10 tareas, Qwen2.5-7B-Instruct (índice 0-indexado)
| Grupo | Tarea | Prompts / clases | Acc. final | Pico Procrustes (máx.) | Lens rank 1 (≥50 %) | Lens − pico |
|---|---|---|---|---|---|---|
| Aritmética | month | 216 / 12 | 1.000 | 23 (Δ=0,308) | 23 | +0 |
| Aritmética | weekday | 126 / 7 | 0.960 | 23 (Δ=0,067) | 23 | +0 |
| Aritmética | hour | 216 / 12 | 0.949 | 23 (Δ=0,243) | 24 | +1 |
| Aritmética | letter | 468 / 26 | 0.797 | 23 (Δ=0,281) | 26 | +3 |
| Recuperación | city | 216 / 12 | 0.981 | 19 (Δ=0,055) | 23 | +4 |
| Recuperación | capital2hop | 144 / 6 | 1.000 | 16 (Δ=0,041) | 25 | +9 |
| Recuperación | continent | 144 / 6 | 0.986 | 22 (Δ=0,054) | 25 | +3 |
| Recuperación | color | 144 / 8 | 0.979 | 24 (Δ=0,075) | 23 | -1 |
| Recuperación | emotion | 144 / 8 | 0.986 | 22 (Δ=0,040) | 26 | +4 |
| Recuperación | ctxcolor | 192 / 8 | 1.000 | 19 (Δ=0,059) | 23 | +4 |

Promedios: pico = 21.4, lens = 24.1, diferencia media +2.7 capas (aritmética +1.00; recuperación +3.83). Se tomó el pico máximo de Δ. En capital2hop los picos de L2 y L16 tienen casi la misma altura (0,041), así que el máximo depende del redondeo.

### 2.2 Prueba causal month (216 prompts, acc. 1.000; row.json: shape_peak=23, onset=23, patching en meseta 0.364, steering 0.185 vs aleatorio 0.050)
| Capa (índice) | Δ Procrustes | Identidad | Patching subespacio | Patching residuo | Steering | Steering aleatorio |
|---|---|---|---|---|---|---|
| 9 | 0.007 | 0.005 | 0.024 | 0.023 | 0.082 | 0.082 |
| 19 | 0.012 | 0.051 | 0.025 | 0.072 | 0.076 | 0.076 |
| 21 | 0.019 | 0.121 | 0.050 | 0.241 | 0.071 | 0.071 |
| 22 | 0.028 | 0.245 | 0.102 | 0.633 | 0.078 | 0.066 |
| 23 | 0.308 | 1.000 | 0.306 | 0.960 | 0.185 | 0.068 |
| 24 | 0.022 | 1.000 | 0.384 | 0.961 | 0.240 | 0.093 |

### 2.3 Prueba causal city (216 prompts, acc. 0.972; shape_peak=19, onset=None; solo 14 capas medidas)
| Capa (índice) | Δ Procrustes | Identidad | Patching subespacio | Patching residuo | Steering | Steering aleatorio |
|---|---|---|---|---|---|---|
| 9 | 0.018 | 0.722 | 0.021 | 0.022 | 0.082 | 0.082 |
| 19 | 0.055 | 0.912 | 0.022 | 0.036 | 0.114 | 0.112 |
| 21 | 0.035 | 0.986 | 0.056 | 0.177 | 0.104 | 0.100 |
| 22 | 0.014 | 1.000 | 0.134 | 0.736 | 0.133 | 0.102 |
| 23 | 0.022 | 1.000 | 0.234 | 0.955 | 0.138 | 0.088 |
| 24 | 0.015 | 1.000 | 0.232 | 0.956 | 0.201 | 0.113 |

### 2.4 Escala 7B vs 0,5B (pico / lens como índice 0-indexado; entre paréntesis, profundidad normalizada (índice+1)/capas)
| Tarea | Acc. 7B | 7B pico / lens | Acc. 0,5B | 0,5B pico / lens |
|---|---|---|---|---|
| city | 0.981 | 19 / 23 (0.71 / 0.86) | 0.870 | 17 / 21 (0.75 / 0.92) |
| continent | 0.986 | 22 / 25 (0.82 / 0.93) | 0.979 | 17 / 23 (0.75 / 1.00) |
| ctxcolor | 1.000 | 19 / 23 (0.71 / 0.86) | 0.917 | 16 / 20 (0.71 / 0.88) |

### 2.5 Réplica de Paris (convención del paper, L0 = embeddings)
Rank de " Paris": 55 en L23 (p=0.0012); rank 1 en L24 (p=0.361), L25 (0.863), L26 (0.985), L27 (0.969) y L28 (0.499). La Tabla 1 del paper da rank 65 en L24 (p=0,004) y rank 1 recién en L28 (p=0,420).

## 3. Conclusiones
**Hechos medidos**
1. En las 10 tareas del 7B, el pico dominante de Procrustes cae entre los índices 16 y 24, siempre dentro de la fase de Organización (8–22) o en el inicio de Cristalización (23+). Ningún pico dominante cae en la fase de Caos.
2. La emergencia por logit lens ocurre entre los índices 23 y 26, es decir, en Cristalización. El pico precede al lens en promedio 2.7 capas: 1.00 en aritmética y 3.83 en recuperación (hasta 9 en capital2hop). En color el lens llega 1 capa antes que el pico.
3. Causalidad en month: el onset del patching de subespacio (≥0,3) cae en el índice 23 (0,306), la misma capa del pico Procrustes (Δ=0,308). En L9 el subespacio da 0,024, el residuo 0,023 y el steering 0,082, igual que el aleatorio (0,082).
4. Causalidad en city: en L9 no hay efecto (subespacio 0,021, residuo 0,022). El pico Procrustes (L19) llega con la identidad ya en 0,912, pero con patching de subespacio de 0,022. El residuo completo despega en L22 (0,736) y el subespacio nunca supera 0,234 (máx. de las capas medidas), así que no hay onset ≥0,3. En city el control causal llega unas 3 capas después del pico.
5. Concordancia con data.zip de shape_peak (comparación hecha en la Parte 1): en city, el Δ del pico y el patching coinciden con la tabla publicada (p. ej. residuo en L22: 0,736 vs 0,735; subespacio en L23: 0,234 vs 0,233). En month, el onset coincide con su barrido de steering (L23).
6. Escala: en 0,5B el pico cae en profundidad normalizada 0.71–0.75 y el lens en 0.88–1.00; en 7B, el pico en 0.71–0.82 y el lens en 0.86–0.93. La separación pico→lens se mantiene en ambos tamaños (3 tareas).
7. Réplica de Paris: la entrada de la respuesta ocurre en L23–L24 (paper), como en la Tabla 1. En nuestra réplica la cristalización es más rápida (rank 1 ya en L24, no en L28) y las probabilidades difieren (p en L28 = 0.499 vs 0,420).

**Limitaciones (no sobreinterpretar)**
- **Los 50 prompts originales del paper de 3 fases (y los 25 del experimento 3) no están disponibles.** El repositorio citado (ne-os-ai/three-phases-interpretability) pidió credenciales y no se pudo leer. Por eso el cruce con los dominios del paper (Tabla 2) NO se pudo hacer. Solo se replicó el prompt del experimento 1.
- La extensión a 12 capitales (48 prompts, 4 por clase) es una construcción propia y débil: su pico Procrustes no es claro (L8 máx., Δ=0,038), así que no se usa como evidencia.
- city se midió en 14 de 28 capas; el Δ de 5 de ellas no es entre capas adyacentes. Las pruebas causales usan un solo modelo (7B), una sola ejecución y 216 prompts por tarea, sin intervalos de confianza.
- El 0,5B falla en las tareas aritméticas (acc. 0,15–0,28), así que solo se comparó en 3 tareas.
- Que el pico preceda al lens es consistente con el paper de Chen et al., pero la relación con las fases de Rodrigo es descriptiva: no se probó que las fronteras L9/L24 sean causales (en L9 no se encontró efecto causal en las dos tareas probadas).
