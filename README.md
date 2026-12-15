# FastMedoids (`fastmedoid` / `fast_kmedoids`)

[![Code License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg)](LICENSE)
[![Paper License: CC BY-NC-ND 4.0](https://img.shields.io/badge/Paper%20%26%20Figures-CC%20BY--NC--ND%204.0-lightgrey.svg)](paper/LICENSE-PAPER)

**FastMedoids: Matrix-Free $k$-Medoids Clustering Across Scale, Cardinality, and Dissimilarity**  
Han Wang (`han@hanziwww.com`)

FastMedoids chooses $k$ observations to represent a data set. For $n$ observations with $d$ features, it computes distances on demand in $O(nd)$ memory. It supports sample weights, Euclidean and squared Euclidean distances, Manhattan and Chebyshev distances, cosine dissimilarity, and user-supplied dissimilarities that can be asymmetric. A dense input matrix itself takes $\Theta(n^2)$ space.

The Python package `fastmedoid` runs on a Rust CPU backend with optional CUDA support. Existing code can still use `fast_kmedoids` and `GeoBanditMedoids`.

---

## Paper & Figures

- **Full Paper (30 pages, with Appendices A–F & Figs. S1–S6)**: [`paper/fastmedoids_paper.pdf`](paper/fastmedoids_paper.pdf)
- **Main Paper Only (8 pages, without appendices)**: [`paper/fastmedoids_paper_no_appendix.pdf`](paper/fastmedoids_paper_no_appendix.pdf)
- **Publication Figures & Source Data**: [`paper/figures/`](paper/figures/) (see [`paper/README.md`](paper/README.md))
- **Figure & Elo Reproduction Code**: [`paper/src/make_figures.py`](paper/src/make_figures.py)

> Both PDFs are copyrighted by Han Wang (© 2026) and distributed under **CC BY-NC-ND 4.0** with embedded XMP rights metadata and AES-256 document protection (open to read and print; modification and extraction restricted).

---

## How the search changes with the data

On the same 434,874 road locations, FastMedoids took **81.15 seconds for 200 medoids** and **29.37 seconds for 2,000**. The first run estimated the loss on a sample. The second started by dividing the points into groups and choosing a medoid within each group. The median number of distance calculations fell from 42.1 billion to 3.06 billion.

- **PAM swaps.** TriShell uses the distance from a candidate to a group of points to rule out unnecessary comparisons. With the same starting medoids, scan order and tie rule, its best-swap search makes the same choices as FastPAM1.
- **Large data sets.** A weighted sample estimates the loss. Medoids can come from outside the sample. In certified mode, DualBridge scans all candidate columns to obtain a lower bound under the paper's sampling assumptions.
- **Many medoids.** Building the initial partition takes $O(n\log k)$ distance calculations. Assigning points to their nearest two medoids can still take $O(nk)$, even in low dimension.

## Benchmark results

FastMedoids completed all 416 runs across 98 instances. Its loss was within 1% of the lowest recorded loss in 403 runs (96.9%) and within 0.1% in 359. Only three small instances have known optima.

The main comparison includes 15 methods. FastMedoids scored 1,384.8 Elo and OneBatchPAM 1,179.7 when failures and unsupported inputs counted as losses. Counting only runs that both methods finished put FastMedoids at 1,344.4 and FasterPAM at 1,290.2. FasterPAM ran only on instances with at most 5,000 points.

The largest sample had one million observations. On a Gaussian mixture of that size with 2,000 medoids, FastMedoids matched the lowest recorded loss in 136.9 seconds on the CPU and 110.5 seconds on the GPU. The largest $k$ tested was 5,000 on 25,000 observations. Ten of the eleven instances with $k\ge250$ were Gaussian mixtures.

---

## Repository Layout

| Path | Description | License |
|---|---|---|
| [`fastmedoid/`](fastmedoid/) | Unified Python API (`FastMedoid`, `AblationConfig`, backend dispatch) | Apache-2.0 |
| [`fast_kmedoids/`](fast_kmedoids/) | Backwards-compatible `GeoBanditMedoids` Python/Numba package | Apache-2.0 |
| [`rust/`](rust/) | Rust + CUDA Cargo workspace (`fastmedoid-core`, `fastmedoid-cuda`, `fastmedoid-py`) | Apache-2.0 |
| [`benchmarks/`](benchmarks/) | Benchmark & ablation harnesses + archived JSON/CSV results | Apache-2.0 |
| [`tests/`](tests/) | Unit and end-to-end test suites | Apache-2.0 |
| [`scripts/`](scripts/) | Build helpers (`build_rust.ps1`) | Apache-2.0 |
| [`paper/src/`](paper/src/) | Figure generation & Bradley–Terry/Elo rating scripts | Apache-2.0 |
| [`paper/*.pdf`](paper/), [`paper/figures/`](paper/figures/) | Protected paper PDFs (full & no-appendix), figures, source CSVs, `numbers.json` | CC BY-NC-ND 4.0 |
| [`docs/`](docs/) | Theoretical monographs, proofs, and algorithmic design documents | CC BY-NC-ND 4.0 |

---

## Quickstart

### Build the Rust/PyO3 Extension

Requires Python `>= 3.10`, Rust (`cargo`), and `maturin>=1.7,<2.0` (CUDA toolkit optional for GPU kernels):

```bash
# Install with Rust extension via maturin (CPU-only: omit --features cuda)
pip install maturin
maturin develop --release

# Windows PowerShell helper (runs cargo test + release build + maturin develop)
powershell -ExecutionPolicy Bypass -File scripts/build_rust.ps1
```

### Python Usage

```python
import numpy as np
from fastmedoid import AblationConfig, FastMedoid, get_backend_info

print(get_backend_info())

X = np.random.default_rng(42).normal(0.0, 1.0, size=(10_000, 16))
est = FastMedoid(
    n_clusters=20,
    metric="euclidean",      # "euclidean" | "sqeuclidean" | "manhattan" | "cosine" | "chebyshev" | "precomputed"
    device="cpu",            # "auto" | "cpu" | "cuda"
    backend="auto",          # "auto" | "rust" | "cuda" | "python"
    random_state=42,
    ablation=AblationConfig(),
).fit(X)

print(est.medoid_indices_, est.inertia_, est.backend_used_, est.result_.regime_used)
```

- **Weighted inputs**: `.fit(X, sample_weight=w)`
- **Non-metric / asymmetric precomputed matrices**: `FastMedoid(n_clusters=10, metric="precomputed", is_metric=False).fit(D)`
- **Legacy compatibility**: `from fast_kmedoids import GeoBanditMedoids, RegimeConfig`

---

## Testing & Reproducing Benchmarks / Figures

```bash
# Lint
python -m ruff check fastmedoid fast_kmedoids tests benchmarks

# Rust unit tests
cargo test --manifest-path rust/Cargo.toml

# Python unit tests
python -m pytest -p no:cacheprovider tests/unit -q

# Fast end-to-end tests
python -m pytest -p no:cacheprovider -c tests/e2e/pytest.ini tests/e2e -m "not slow" -q

# Reproduce all paper figures and numbers.json from archived benchmark outputs
python paper/src/make_figures.py
```

---

## Copyright & Licensing

**Copyright © 2026 Han Wang (`han@hanziwww.com`).**

This repository uses an explicit dual-license boundary to keep the software open source while protecting the copyright and integrity of the research paper and figures:

1. **Software Source Code — Apache License, Version 2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE))**  
   Applies to all code in `fastmedoid/`, `fast_kmedoids/`, `rust/`, `benchmarks/`, `tests/`, `scripts/`, `paper/src/`, `pyproject.toml`, and `rust/Cargo.toml`. Any redistribution or derivative work must preserve the copyright notices and [`NOTICE`](NOTICE) file as required by Section 4(d) of the Apache License 2.0.
2. **Paper PDFs, Figures & Technical Monographs — CC BY-NC-ND 4.0 ([`paper/LICENSE-PAPER`](paper/LICENSE-PAPER))**  
   Applies to `paper/fastmedoids_paper.pdf`, `paper/fastmedoids_paper_no_appendix.pdf`, `paper/figures/`, and `docs/`. You may share the unmodified material for non-commercial purposes with attribution to Han Wang; commercial use or distribution of modified/derivative versions requires prior written permission from the author.

---

## Citation

If you use FastMedoids in your research, please cite:

```bibtex
@article{wang2026fastmedoids,
  title   = {FastMedoids: Matrix-Free k-Medoids Clustering Across Scale, Cardinality, and Dissimilarity},
  author  = {Wang, Han},
  year    = {2026},
  url     = {https://github.com/Hanziwww/FastMedoids}
}
```

Machine-readable metadata is also provided in [`CITATION.cff`](CITATION.cff).
