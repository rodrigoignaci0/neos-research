# Independent Reproduction and Causal Extension of the Three-Phase Pattern (December 2026)

**Rodrigo Campos Vargas** — working notes, 14 December 2026

> **Status:** preliminary results from single runs on one GPU (RTX 3090 Ti, rented). Not peer-reviewed. Small samples, two model families, one seed per experiment. Treat every number below as a measurement from one run, not as an established effect.

## 1. What this document is (and is not)

This document reports experiments run on 12 December 2026 that (a) re-examine the three-phase pattern described in [paper_three_phases.md](./paper_three_phases.md) with causal methods, and (b) extend it to a second model family (Llama-3.1-8B-Instruct).

Much of the methodology and several headline observations **are not original to this work**:

- Chen et al. (2026), *Where the Answer Takes Shape: Shape-Change Peaks Mark Computational Boundaries in LLMs* (arXiv:2612.08932, "shape_peak"), already report that geometric shape-change peaks precede logit-lens emergence, that geometry and causal control can dissociate, and they compare Qwen and Llama. Our Procrustes / causal-patching runs use their released code (\`group.py\`, \`new_concepts.py\`) and are best described as an **independent reproduction** of parts of that work, connected to the three-phase vocabulary of paper_three_phases.md.
- Lad et al. (2024), *The Remarkable Robustness of LLMs: Stages of Inference?* (arXiv:2406.19384), already propose a multi-stage account of inference across model families.

What may be new here is limited: (i) mapping these measurements onto the Chaos / Organization / Crystallization boundaries, (ii) a small phase-wise ROME editing sweep, and (iii) a Llama causal run on the \`month\` task. All three are preliminary.

## 2. Layer indexing convention (important)

- **paper_three_phases.md** uses \`hidden_states[L]\` with **L0 = embeddings** and L28 = output of the last block (Qwen2.5-7B, 28 blocks).
- **The December 2026 scripts** (\`shape_run.py\`, \`group.py\`, \`rome_phase_surgery.py\`) are **0-indexed over blocks**: index *N* is the output of block *N+1*.
- Therefore **paper L24 = index 23**, and the paper's phase bands (L0–8, L9–23, L24+) become indices 0–7, 8–22 and 23–27.
- **Normalized depth = (idx+1)/N**, where N is the number of blocks (28 for Qwen2.5-7B, 32 for Llama-3.1-8B).
- Exception: the Paris logit-lens traces (Section 3.4) use the paper's convention (L0 = embeddings), as stated in each JSON file.

Unless stated otherwise, "idx" below means the 0-indexed convention.

## 3. Results

Models: \`Qwen/Qwen2.5-7B-Instruct\` (28 layers), \`Qwen/Qwen2.5-0.5B-Instruct\` (24 layers), \`NousResearch/Meta-Llama-3.1-8B-Instruct\` (32 layers, an ungated mirror of Meta's Llama-3.1-8B-Instruct). bf16 inference.

### 3.1 Qwen2.5-7B, \`capital2hop\` (capital → country → continent; 144 prompts, final acc 1.00)

Source: \`experiments/dec2026/03_llama_and_capital2hop/group_capital2hop/\`, \`comparacion_final.txt\`.

| idx | subspace patch | full-residual patch | steering follow | random-plane follow |
|---|---|---|---|---|
| 21 | 0.100 | 0.191 | 0.180 | 0.170 |
| **22** | **0.489** | **0.872** | **0.511** | **0.224** |
| 23 | 0.582 | 0.928 | 0.443 | 0.130 |

- Automatic causal onset (first idx with subspace patch ≥ 0.3): **idx 22** (normalized depth 0.82).
- The shape peak selected by \`group.py\` is idx 2 (the identity probe already passes 0.5 at idx 2), i.e. here the geometric peak does **not** coincide with the causal onset.
- Agreement with the data released with shape_peak (\`data.zip\`): Pearson r = 0.99999 for subspace and full-residual patching curves; r ≥ 0.997 for the identity probe and steering; random-plane follow r = 0.970.

### 3.2 Qwen2.5-7B, \`city\` (216 prompts, final acc 0.972; all 28 layers)

Source: \`03_llama_and_capital2hop/group_city_full/\` (a first 14-layer run is in \`02_causal_qwen/group_city_14layers/\` and gives the same values at shared layers).

- Full-residual patching jumps at **idx 22 (0.736)** and **idx 23 (0.955)**.
- Subspace (2-D) patching never reaches the 0.3 onset threshold: **maximum 0.234** (idx 23), so \`group.py\` reports no onset.
- Shape peak idx 19, where the identity probe is already 0.912 but subspace patching is only 0.022: geometry changes about 3 layers before causal control appears.
- At idx 9 (start of the Organization band) all causal effects are at random-baseline level (subspace 0.021, full 0.022).

### 3.3 Qwen2.5-7B, \`month\` (216 prompts, acc 1.000)

Source: \`02_causal_qwen/group_month/\`. Full-residual patch ≥ 0.5 first at idx 22 (0.633); subspace onset ≥ 0.3 at idx 23 (0.306), the same index as the Procrustes peak (Δ = 0.308); steering 0.185 vs 0.068 random at idx 23.

Combining 3.1–3.3: in Qwen2.5-7B, causal control over the answer appears at idx 22–23, i.e. normalized depth **~0.82–0.86**, at the boundary between the paper's Organization and Crystallization bands. We found **no causal effect at the L9 boundary** in the tasks tested, so the Chaos/Organization boundary remains descriptive only.

### 3.4 Llama-3.1-8B-Instruct: geometry vs logit lens (10 tasks)

Source: \`03_llama_and_capital2hop/llama_shape_run/\`, \`comparacion_final.txt\`.

| task | acc | shape peak (idx) | logit-lens rank-1 majority (idx) | shape_peak published peak | r vs published curve |
|---|---|---|---|---|---|
| month | 0.995 | 18 | 21 | 18 | 0.974 |
| weekday | 0.897 | 18 | 21 | 17 | 0.941 |
| hour | 1.000 | 16 | 23 | 16 | 0.989 |
| letter | 0.515 | 18 | 30 | 18 | 0.984 |
| city | 1.000 | 3 | 19 | 14 | 0.906 |
| capital2hop | 0.993 | 1 | 23 | 16 | 0.900 |
| continent | 0.986 | 14 | 20 | 14 | 0.961 |
| color | 1.000 | 3 | 21 | 3 | 0.980 |
| emotion | 0.972 | 2 | 31 | 2 | 0.957 |
| ctxcolor | 1.000 | 12 | 21 | 12 | 0.895 |

- The geometric peak precedes logit-lens emergence in **10/10** tasks. Caveat: in 4 tasks (city, capital2hop, color, emotion) the maximum peak is in idx 1–3, so "precedes" is trivially satisfied there and should not be read as evidence for a specific mechanism.
- Our peak matches the peak in shape_peak's released Llama data exactly in **7/10** tasks; the per-layer shape-change curves correlate at r = **0.895–0.989**.
- \`letter\` accuracy is only 0.515, so that row is weak.

### 3.5 Llama-3.1-8B, "The capital of France is" → " Paris" (paper convention, L0 = embeddings)

Source: \`03_llama_and_capital2hop/paris_trace_Meta-Llama-3.1-8B-Instruct.json\`.

- " Paris" is rank 3 at L20 (p = 0.026) and **rank 1 from L21** (p = 0.164) through L31.
- Peak probability **p = 0.973 at L25**; p is 0.705–0.813 at L29–L31.
- At the **final layer L32 it drops to rank 2** (p = 0.182; top-1 becomes " a").

The same raw-prompt trace on Qwen2.5-7B (\`02_causal_qwen/parte1A/parte1A_exp1.json\`) also shows a final-layer drop: p = 0.985 at L26, 0.969 at L27, 0.499 at L28 (still rank 1). This "last-layer degradation" is observed on single prompts only; related observations exist in the literature (e.g. Halawi et al., 2023; Stolfo et al., 2024 on confidence-regulating neurons) and it should not be treated as a new finding without a larger prompt set.

### 3.6 Llama-3.1-8B, \`month\` causal run (216 prompts, acc 0.995; all 32 layers)

Source: \`04_rome_phase_surgery/llama_group_month/\`.

- Full-residual patch ≥ 0.5 and steering above random **from idx 21** (normalized depth **0.69**; steering 0.109 vs 0.040).
- Subspace patching reaches ≥ 0.3 only at **idx 28** (depth 0.91).
- Shape peak at idx 18 (depth 0.59): identity 0.93 but subspace 0.064, full 0.306 — again geometry before causal control.
- idx 9: all effects null (0.024 / 0.025; follow = random).

Together with the Llama logit-lens results, this places Llama's crystallization at normalized depth **~0.66–0.69**, versus ~0.82–0.86 for Qwen2.5-7B. With one task in Llama this is a hint, not a measured family-level constant. \`capital2hop\` on Llama was **not** run (time limit).

### 3.7 Phase-wise ROME editing on Qwen2.5-7B (12 facts)

Source: \`04_rome_phase_surgery/\` (\`rome_phase_surgery.py\`, \`rome/rome_by_layer.csv\`, \`resumen_parte4.md\`).

Rank-1 ROME-style edit of \`down_proj\` at a single layer, 12 counterfactual capital facts (e.g. France → Lyon), 3 paraphrases per fact, 20 unrelated locality prompts. Details in \`resumen_parte4.md\` (Spanish).

| idx | depth | efficacy top-1 | paraphrase top-1 | locality acc | locality KL | other-facts acc |
|---|---|---|---|---|---|---|
| 5 | 0.21 | 0.917 | 0.333 | 1.000 | 0.014 | 0.977 |
| 9 | 0.36 | 0.833 | 0.861 | 0.921 | 0.143 | 0.697 |
| 16 | 0.61 | 1.000 | 0.361 | 0.875 | 0.148 | 0.705 |
| 19 | 0.71 | 1.000 | 0.639 | 0.796 | 0.215 | 0.545 |
| **22** | 0.82 | **1.000** | **0.861** | 0.838 | **0.060** | 0.697 |
| 23 | 0.86 | 0.917 | 0.778 | 0.808 | 0.089 | 0.735 |
| 26 | 0.96 | 1.000 | 0.472 | 0.983 | 0.009 | 0.992 |

- idx 22 gave the best balance in this sweep (efficacy 1.000, paraphrase 0.861, locality KL 0.060), i.e. editing at the causal-onset layer found in 3.1–3.3 worked best **here**.
- idx 16 reaches efficacy 1.0 but generalizes poorly to paraphrases (0.361).
- idx 5 and idx 26 cause little collateral damage but generalize poorly (paraphrase 0.333 / 0.472).
- For edits in idx 9–23, accuracy on the *other* 11 edited-fact prompts drops to **0.545–0.735** — substantial ripple damage, which is a known weakness of single-fact ROME-style edits.

This does **not** establish a "phase-guided editing rule". Hase et al. (2023) showed that causal localization does not reliably predict the best editing layer, and Golden Layers (Datta et al., 2026) proposes data-driven layer selection; a fair comparison against those baselines has not been done.

## 4. Limitations

- **Small N:** 12 facts for editing; 144–216 prompts per causal task; single prompts for the Paris traces.
- **Two model families** (Qwen2.5, Llama-3.1), one size each for the causal runs (Qwen 0.5B only for geometry).
- **Single runs / single seeds**, no confidence intervals.
- Causal tooling (\`group.py\`) and task sets come from shape_peak; we did not independently re-implement them.
- The original 50 prompts of paper_three_phases.md were not available, so its Table 2 could not be re-measured (see the erratum in that paper).

## 5. Open questions (not answered here)

1. Does phase-guided layer choice for editing beat Hase et al.-style or Golden-Layers-style selection on a standard benchmark (e.g. CounterFact) with more facts?
2. Is normalized crystallization depth a stable property of a model family (Qwen ~0.82–0.86 vs Llama ~0.66–0.69 here) across more tasks and sizes?
3. How general is the final-layer probability drop, and how does it relate to known final-layer confidence-regulation mechanisms?
4. Can signals from the Organization band (idx 8–22 in Qwen) predict hallucinations before the answer crystallizes, beyond the domain-specific probes reported in paper_hallucination_geometry.md?

## References

- Chen, Z., An, J., Jiang, F., Jain, N., et al. (2026). Where the Answer Takes Shape: Shape-Change Peaks Mark Computational Boundaries in LLMs. arXiv:2612.08932.
- Datta, S., Liu, H., & Chhabra, A. (2026). Golden Layers and Where to Find Them: Improved Knowledge Editing for Large Language Models Via Layer Gradient Analysis. arXiv:2602.20207.
- Halawi, D., Denain, J.-S., & Steinhardt, J. (2023). Overthinking the Truth: Understanding how Language Models Process False Demonstrations. arXiv:2307.09476.
- Hase, P., Bansal, M., Kim, B., & Ghandeharioun, A. (2023). Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing in Language Models. arXiv:2301.04213.
- Lad, V., Lee, J. H., Gurnee, W., & Tegmark, M. (2024). The Remarkable Robustness of LLMs: Stages of Inference? arXiv:2406.19384.
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). Locating and Editing Factual Associations in GPT. NeurIPS 35.
- Stolfo, A., Wu, B., Gurnee, W., Belinkov, Y., et al. (2024). Confidence Regulation Neurons in Language Models. arXiv:2406.16254.
