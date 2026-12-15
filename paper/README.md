# FastMedoids Paper & Figure Reproduction

This directory contains the published preprint PDFs, vector/raster figures, source data tables, and figure-reproduction scripts for:

> **FastMedoids: Matrix-Free $k$-Medoids Clustering Across Scale, Cardinality, and Dissimilarity**  
> Han Wang (`han@hanziwww.com`), 2026

## Contents

- [`fastmedoids_paper.pdf`](fastmedoids_paper.pdf) — Full paper (30 pages: Pages 1–6 main text, Pages 7–9 References, Pages 10–30 Appendices A–F & Supplementary Figures S1–S6).
- [`fastmedoids_paper_no_appendix.pdf`](fastmedoids_paper_no_appendix.pdf) — Main paper without appendices (8 pages: Pages 1–6 main text, Pages 7–8 References).
- [`figures/`](figures/) — Main Figures 1–3, Supplementary Figures S1–S6 (`.pdf`, `.png`, `.svg`), plot source CSVs (`figures/source_data/`), and `figures/numbers.json`.
- [`src/`](src/) — Python scripts that recompute all Bradley–Terry/Elo ratings, tables, and figures directly from the archived benchmark results in [`../benchmarks/`](../benchmarks/).

## Reproducing All Figures

From the repository root:

```bash
python paper/src/make_figures.py
```

## Copyright & Licensing

- **Paper PDFs and Figures** (`fastmedoids_paper.pdf`, `fastmedoids_paper_no_appendix.pdf`, `figures/`):  
  © 2026 Han Wang. Licensed under **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)** — see [`LICENSE-PAPER`](LICENSE-PAPER) and <https://creativecommons.org/licenses/by-nc-nd/4.0/>. Both PDFs carry embedded CC BY-NC-ND 4.0 XMP rights metadata and AES-256 permissions (open to read and print; modification and extraction restricted).
- **Figure Reproduction Scripts** (`src/`):  
  © 2026 Han Wang. Licensed under the **Apache License, Version 2.0** — see [`../LICENSE`](../LICENSE) and [`../NOTICE`](../NOTICE).
