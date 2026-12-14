# Parte 4 — Cirugía ROME por fases (Qwen2.5-7B) + causalidad month en Llama-3.1-8B
Fecha: 2026-12-12 (Chile). Capas 0-indexadas (L23 = L24 del paper). GPU RTX 3090 Ti Vast.ai, secuencial, GPU final 0% / 1 MiB.

## Bloque 1 — ROME rank-1 en down_proj (Qwen2.5-7B-Instruct)
12 hechos (base top-1 12/12, raw prompt "The capital of X is"): France→Lyon, Japan→Osaka, Italy→Milan, Germany→Munich, Spain→Barcelona, UK→Manchester, China→Shanghai, Egypt→Alexandria, Greece→Thessaloniki, Portugal→Porto, Canada→Toronto, Australia→Sydney.
k* = entrada a down_proj en último token del sujeto (media 5 prefijos); v* por Adam (lr 0.5, ≤20 pasos, parada NLL<0.05, wd 0.5, KL 0.0625 en "X is a", clamp 4||v0||).
C = segundo momento de 30 620 tokens (324 textos generados por el modelo, 304 para C) + λI, λ = 0.05·media(diag C).
Localidad: 20 prompts no relacionados correctos en limpio (de 22). Paráfrasis: 3 por hecho. Verificación previa: France→Lyon en L23 → top-1, P=0.889.

| capa | prof. | eficacia top1 | P(target) | paráfrasis top1 | P para | loc acc | KL loc | ΔP loc | otros hechos acc | distinct gen | ΔNLL holdout | ‖ΔW‖/‖W‖ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L5 | 0.21 | 0.917 | 0.887 | 0.333 | 0.240 | 1.000 | 0.014 | +0.007 | 0.977 | 0.90 | 0.001 | 0.063 |
| L9 | 0.36 | 0.833 | 0.815 | 0.861 | 0.666 | 0.921 | 0.143 | -0.003 | 0.697 | 0.89 | 0.000 | 0.038 |
| L16 | 0.61 | 1.000 | 0.983 | 0.361 | 0.385 | 0.875 | 0.148 | -0.009 | 0.705 | 0.90 | 0.000 | 0.047 |
| L19 | 0.71 | 1.000 | 0.970 | 0.639 | 0.522 | 0.796 | 0.215 | -0.050 | 0.545 | 0.91 | 0.001 | 0.044 |
| L22 | 0.82 | 1.000 | 0.969 | 0.861 | 0.691 | 0.838 | 0.060 | -0.042 | 0.697 | 0.84 | 0.000 | 0.033 |
| L23 | 0.86 | 0.917 | 0.793 | 0.778 | 0.573 | 0.808 | 0.089 | -0.047 | 0.735 | 0.86 | -0.000 | 0.035 |
| L26 | 0.96 | 1.000 | 0.751 | 0.472 | 0.328 | 0.983 | 0.009 | +0.003 | 0.992 | 0.87 | 0.000 | 0.019 |

## Bloque 2 — group.py month en Meta-Llama-3.1-8B-Instruct (32 capas completas, 216 prompts, acc 1.00)
Onset automático subespacio ≥0.3: L28 (idx/N 0.875; (idx+1)/N 0.91). full_norm ≥0.5: L21 (0.69). steering > aleatorio: desde L21 (0.109 vs 0.040). Pico de forma L18 (0.59): identidad 0.93 pero subspace 0.064, full 0.306. L9: todo nulo (0.024/0.025, follow = rand).
Qwen month: full ≥0.5 L22 (0.82), subespacio ≥0.3 y steering L23 (0.86).
capital2hop en Llama: NO corrido (límite de tiempo).
