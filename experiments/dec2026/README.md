# experiments/dec2026

Scripts and small result files behind [results_dec2026.md](../../results_dec2026.md). Copied from the author's local backups of 12 December 2026 (runs on a rented RTX 3090 Ti). Logs, model weights and anything containing credentials were left out.

**Layer convention:** 0-indexed over blocks (idx N = output of block N+1; paper L24 = idx 23), except the Paris traces, which use L0 = embeddings. Normalized depth = (idx+1)/N.

| Folder | Contents |
|---|---|
| \`01_procrustes_qwen/\` | \`shape_run.py\` (Procrustes shape-change + logit lens, 10 tasks) and per-task JSON results for Qwen2.5-7B-Instruct and Qwen2.5-0.5B-Instruct |
| \`02_causal_qwen/\` | \`parte1A.py\` (Paris logit-lens replication of paper Table 1 + a 12-capital extension), \`run_causal.sh\`, causal results for \`month\` and a first 14-layer \`city\` run |
| \`03_llama_and_capital2hop/\` | Qwen \`capital2hop\` and full 28-layer \`city\` causal runs, Llama-3.1-8B \`shape_run\` results (10 tasks), Llama Paris trace, comparison script \`an3.py\` and its output \`comparacion_final.txt\` |
| \`04_rome_phase_surgery/\` | \`rome_phase_surgery.py\` (phase-wise ROME sweep on Qwen2.5-7B), corpus/benchmark/results, \`resumen_parte4.md\` (Spanish summary), Llama \`month\` causal run |
| \`sintesis_parte2.md\` | Spanish synthesis of the Qwen results with figure captions (figures in \`/figures\`) |

**Dependencies not included:** \`group.py\` and \`new_concepts.py\` come from the shape_peak code release (Chen et al., 2026, arXiv:2612.08932) and are not redistributed here; \`an3.py\` also reads that release's \`data.zip\`. The shell scripts contain absolute paths of the rented machine (\`/workspace/...\`, \`/venv/main\`) and need adapting.

Some \`summary.md\` files are written in Chinese because they are produced by the upstream \`group.py\`.

Hardware/software: single RTX 3090 Ti 24 GB, bf16, Hugging Face \`transformers\`. One run per experiment, no seeds varied.
