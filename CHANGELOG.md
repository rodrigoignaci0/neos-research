# Changelog

## 2026-12-14

### Added
- `results_dec2026.md`: independent reproduction (of parts of Chen et al., 2026, arXiv:2612.08932) and causal extension of the three-phase pattern on Qwen2.5-7B and Llama-3.1-8B, plus a preliminary phase-wise ROME editing sweep (12 facts).
- `experiments/dec2026/`: scripts and small JSON/CSV results for those experiments.
- `figures/`: four figures (PNG + SVG) from the Qwen2.5 analysis.
- `CITATION.cff`, `.gitignore`, this changelog.

### Changed
- `paper_three_phases.md`: revision note, erratum listing internal inconsistencies in Table 2 / Table 5 and the hidden-size claim, dim-203 marked exploratory, "no prior study" wording replaced, new related work (Lad et al. 2024; Chen et al. 2026; Hase et al. 2023; AlphaEdit; Golden Layers; DoLa; LayerSkip; Overthinking the Truth; Confidence Regulation Neurons), layer-indexing note. Original numbers left unchanged because the raw data were not available.
- `README.md`: removed "universal" / "confirmed across Qwen, Mistral, Gemma" claims; RT-LI status aligned with its paper (theoretical proposal); added recent results, repository structure, layer indexing, citation and license notes.
- `paper_hallucination_geometry.md`, `paper_dama.md`, `paper_aria.md`, `paper_rtli.md`: errata notes on hidden-size, agent-count and citation inconsistencies (flagged, not silently changed).
