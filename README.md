# FastMedoids (`fastmedoid` / `fast_kmedoids`)

[![Code License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg)](LICENSE)
[![Paper License: CC BY-NC-ND 4.0](https://img.shields.io/badge/Paper%20%26%20Figures-CC%20BY--NC--ND%204.0-lightgrey.svg)](paper/LICENSE-PAPER)

**FastMedoids: Matrix-Free $k$-Medoids Clustering Across Scale, Cardinality, and Dissimilarity**  
Han Wang (`han@hanziwww.com`)

FastMedoids is an $O(nd)$-memory $k$-medoids clustering library in **Rust, CUDA, and Python** (`fastmedoid`, with full backwards compatibility for `fast_kmedoids` / `GeoBanditMedoids`) supporting weighted Euclidean, squared Euclidean, Manhattan, Chebyshev, cosine, and arbitrary/asymmetric precomputed dissimilarities up to $n = 10^6$ and $k = 5{,}000$.

---

## Paper & Figures

- **Full Paper (30 pages, with Appendices A–F & Figs. S1–S6)**: [`paper/fastmedoids_paper.pdf`](paper/fastmedoids_paper.pdf)
- **Main Paper Only (8 pages, without appendices)**: [`paper/fastmedoids_paper_no_appendix.pdf`](paper/fastmedoids_paper_no_appendix.pdf)
- **Publication Figures & Source Data**: [`paper/figures/`](paper/figures/) (see [`paper/README.md`](paper/README.md))
- **Figure & Elo Reproduction Code**: [`paper/src/make_figures.py`](paper/src/make_figures.py)

> Both PDFs are copyrighted by Han Wang (© 2026) and distributed under **CC BY-NC-ND 4.0** with embedded XMP rights metadata and AES-256 document protection (open to read and print; modification and extraction restricted).

---

## Key Highlights

- **Universal $p$-power lift & exact TriShell pruning (Path 1)**: An isometric lift $\rho = d^{1/p}$ unifies $p=1$ metrics (`euclidean`, `manhattan`, `chebyshev`, certified precomputed) with $p=2$ pseudometrics (`sqeuclidean`, zero-norm-safe `cosine`). Radial-shell lower bounds reproduce exact `FastPAM1` trajectories in $O(nd)$ memory with sub-quadratic separation complexity.
- **Balanced sensitivity coresets & single-pass DualBridge (Path 2)**: Mixing sensitivity with uniform cluster mass removes the $\Omega(k^2 \ln n)$ lower bound of unmixed sensitivity sampling, yielding $O(\alpha^2(k \ln n + k \ln(k/\delta))/\epsilon^2)$ coresets (and $n$-independent bounds under bounded doubling dimension), followed by bipartite PAM, single-pass full-space Lagrangian dual certification (`DualBridge`), monotone snapping, and Empirical Bernstein bandit refinement.
- **Entropy-bounded high-$k$ split–merge & certified trap escape (Path 3)**: Balance-guarded divisive $D^p$-trees achieve $O(n \log k)$ splitting and $\tilde{O}(n c_d)$ complexity under doubling dimension, with globally exact $O(|C_j|d)$ algebraic 1-medoids for $\ell_2^2$/cosine and an $O(n)$ split–merge trap certificate.
- **Empirical benchmark (98 instances, 416 FastMedoids runs, 9,548 total runs across 27 configurations)**:
  - Finishes **416 / 416 runs** (**96.9%** within 1% of best-known oracle loss; **359 / 416** within 0.1%).
  - Leads a 15-method Bradley–Terry/Elo leaderboard at **1,384.8 Elo** (**+205.2 Elo** ahead of OneBatchPAM at 1,179.7; **89.6%** of pairwise games won; `#1` in 100% of 1,000 bootstrap resamples).
  - Leads Large-$n$ by **+384.7 Elo**, Large-$k$ by **+402.4 Elo**, Not-$L_2$ by **+185.5 Elo**, Real data by **+126.9 Elo**, and Stress tests by **+159.8 Elo**.
  - Solves $n = 434{,}874, k = 2{,}000$ geospatial clustering in **29.37 s** (`0.0%` gap, vs. `faiss` $k$-means + snap at `3.72%` worse in `37.46 s`), and $n = 10^6, k = 2{,}000$ planted blobs in **136.9 s (CPU)** / **110.5 s (GPU)** (`0.0%` gap).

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
