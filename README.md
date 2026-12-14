# NE-OS Research Papers

Independent AI research by **Rodrigo Campos Vargas** — [NE-OS SpA](https://ne-os.com), Chile

> **Update (14 December 2026):** added a causal follow-up to the three-phases paper ([results_dec2026.md](./results_dec2026.md)), the scripts and small result files behind it ([experiments/dec2026/](./experiments/dec2026/)), figures, and errata notes in several papers. Some earlier claims in this README were stronger than the evidence and have been corrected. See [CHANGELOG.md](./CHANGELOG.md).

---

## Recent results (December 2026)

[results_dec2026.md](./results_dec2026.md) — preliminary, single-run results on Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct:

- **Independent reproduction, not a new discovery.** Geometric "shape-change" peaks preceding logit-lens emergence, and the dissociation between geometric and causal boundaries, were already reported by Chen et al. (2026, [arXiv:2612.08932](https://arxiv.org/abs/2612.08932)). Our runs reproduce their released Qwen data closely (r ≈ 0.9999 for the patching curves).
- **Causal onset in Qwen2.5-7B** at 0-indexed layer 22–23 (normalized depth ~0.82–0.86), at the paper's Organization/Crystallization boundary. No causal effect was found at the L9 boundary.
- **Llama-3.1-8B** shows a similar progression at a shallower depth (~0.66–0.69), so the Qwen layer boundaries do not transfer as fixed numbers.
- **Final-layer drop** in single-prompt traces (e.g. Llama " Paris": p = 0.973 at L25, rank 2 at L32).
- **Phase-wise ROME editing** on 12 facts: the causal-onset layer (idx 22) gave the best efficacy/paraphrase/locality balance in this sweep. This is preliminary and has not been compared with established layer-selection methods.

Limitations: small samples, two model families, one seed, tooling partly from the shape_peak release.

---

## Papers (2026)

### [Three Phases of Internal Processing in Transformer LLMs](./paper_three_phases.md)
> Logit-lens study of Qwen2.5-7B-Instruct (with partial checks on Qwen2.5-0.5B) describing a qualitative three-phase pattern: Chaos → Semantic Organization → Crystallization. The boundaries L0–8 / L9–23 / L24+ are specific to Qwen2.5-7B; Llama-3.1-8B crystallizes at a shallower normalized depth (~0.66–0.69 vs ~0.82–0.86). Related to earlier "stages of inference" work (Lad et al., 2024).

**Status:** June 2026, revised December 2026 with an **erratum**: the domain-level numbers in Table 2 (N, mean emergence layer L19.7, 56% before L24) are internally inconsistent and could not be re-checked against raw data.

---

### [Hallucination as Geometric Collapse in the Residual Stream](./paper_hallucination_geometry.md)
> Pre-generation hallucination detection from hidden states. AUC 0.885 from 100 principal components (reported as 41× compression). LOCO-CV shows probes learn domain identity, not uncertainty — AUC drops 0.885→0.556 on held-out categories.

**Status:** Submitted — BlackboxNLP 2026 (ACL)
**OpenReview:** [openreview.net/forum?id=CPo8Gn7Mi9](https://openreview.net/forum?id=CPo8Gn7Mi9)
**Note:** the stated hidden dimension (4,096) is inconsistent with the DAMA paper (3,072) and with Gemma-2B's actual hidden size (2,048); see the erratum in the paper.

---

### [Instruction Tuning Improves P(True) Discrimination but Not Calibration](./paper_ptrue_selfknowledge.md)
> P(True) self-knowledge across four base/instruct model families. LaTeX version: [paper_ptrue_selfknowledge.tex](./paper_ptrue_selfknowledge.tex); results and table script: [ptrue_results.json](./ptrue_results.json), [ptrue_gen_tables.py](./ptrue_gen_tables.py).

---

### [RT-LI: Regional Transformer with Lateral Inhibition](./paper_rtli.md)
> Proposed architecture partitioning transformer computation into 3 parallel specialized regions (Chaos Encoder, Semantic Integrator, Crystal Decoder) connected by lateral inhibition gates, motivated by the three-phase pattern observed in Qwen2.5-7B.

**Status:** Theoretical proposal — experiments are future work (as stated in the paper). No training code or results for RT-LI are in this repository.

---

### [DAMA: Distributed Associative Memory in LLMs](./paper_dama.md)
> Hypothesis: the 100-dim uncertainty subspace decomposes into M specialized agents encoding domain-specific uncertainty. ICA experiment shows emergent domain specialization without supervision (geography AUC 0.913 from agent_4 alone).

**Status:** July 2026. **Note:** the paper specifies M = 16 agents, while ARIA uses 8; the stated hidden dimension is inconsistent across papers (see erratum).

---

### [ARIA: Adaptive Regions with Internal Awareness](./paper_aria.md)
> Proposed architecture: RT-LI + recurrent B↔C feedback + DAMA memory (8 agents × 64 dims) + Test-Time Training + curriculum learning + JEPA loss + contrastive consistency. ~258M params (design).

**Status:** Design document; training pending RT-LI validation. The referenced \`aria.py\` / \`train_aria.py\` are **not yet in this repository**.

---

### [Universal Latent Space Alignment Across LLM Families](./paper_latent_alignment.md)
> Empirical confirmation of Platonic Representation Hypothesis. Mistral/Falcon/Gemma → Qwen cos > 0.99 via 4MB linear projection.

**DOI:** [10.5281/zenodo.20757527](https://zenodo.org/record/20757527)

---

### [AION: Adaptive Inference with Orthogonal Networks](./aion_paper.md)
> 2.2B-parameter LLM with Hard Bypass: skips all transformer layers for factual queries. 99.6%/0.0% gate separation.

**DOI:** [10.5281/zenodo.20757442](https://zenodo.org/record/20757442)

---

### [RCLA: Resonance-Coded Language Architecture](./rcla_paper.md)
> Replaces transformer feed-forward layers with sparse template routing. 13.4% lower loss than transformer baseline, 1.61x faster training.

**DOI:** [10.5281/zenodo.20757444](https://zenodo.org/record/20757444)

---

## Research focus

The papers investigate the **internal geometry of transformer LLMs** — how information is organized, compressed and retrieved across layers — and whether that structure can inform architectures or detect failure modes before they show up in the output.

Current evidence for the three-phase pattern: a qualitative progression observed in Qwen2.5 (7B, 0.5B) and, in December 2026, in Llama-3.1-8B, with model-specific depths. It has **not** been shown to be universal across architectures, scales or training data. RT-LI and ARIA are proposals built on this pattern and have not been validated experimentally.

## Layer indexing convention

- The papers use \`hidden_states[L]\` with **L0 = embeddings** (Qwen2.5-7B: L0–L28).
- The December 2026 scripts are **0-indexed over blocks**: index N = output of block N+1. So **paper L24 = index 23**.
- **Normalized depth = (idx+1) / number of blocks** (28 for Qwen2.5-7B, 32 for Llama-3.1-8B).

## Repository structure

\`\`\`
README.md, CHANGELOG.md, CITATION.cff
paper_*.md, aion_paper.md, rcla_paper.md   papers (Markdown)
paper_ptrue_selfknowledge.tex              LaTeX version of the P(True) paper
ptrue_results.json, ptrue_gen_tables.py    P(True) results and table generator
results_dec2026.md                         December 2026 reproduction + causal extension
experiments/dec2026/                       scripts and small JSON/CSV results (see its README)
figures/                                   figures for the Qwen2.5 analysis (PNG + SVG)
\`\`\`

## How to cite

See [CITATION.cff](./CITATION.cff). For papers with a Zenodo DOI, please cite the DOI. If you build on the December 2026 causal results, please also cite Chen et al. (2026), arXiv:2612.08932, whose code and data they reproduce.

## License

License: TBD by author. Until a license is added, all rights are reserved by the author.

## Contact

**Rodrigo Campos Vargas** — NE-OS SpA, Santiago, Chile
GitHub: [@rodrigoignaci0](https://github.com/rodrigoignaci0)
