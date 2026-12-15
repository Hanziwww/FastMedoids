# FastMedoid Publication Benchmark & 4-Pillar Ablation Report

**Canonical Engine**: `fastmedoid` (`0.1.0`, Rust `fastmedoid-core` AVX2+FMA + native CUDA `fastmedoid-cuda` `sm_89`)  
**Evaluation Objective**: Strictly **Total Deviation (TD)** — $\mathrm{TD}(M) = \sum_{i=0}^{n-1} w_i \min_{m \in M} d(x_i, x_m)$ (no Silhouette-objective track)  
**Generated Timestamp (Consolidated Archive)**: `2026-12-07T11:44:12Z`  
**Consolidated Scale**: **9,548** isolated benchmark runs (**2,208** multi-seed summary entries) across **7** benchmark suites (`standard`, `hard`, `large`, `realworld`, `1m`, `scaling`, `1t`), plus **68** 4-pillar ablation entries (`benchmarks/results_ablations.json`) and **33** log-log scaling points (`benchmarks/results_ablations_scaling.csv`).

---

## 1. Executive Summary & Experimental Protocol

### 1.1 Headline Empirical Findings

- **100% Oracle-Verified Precision (`bad_diff = 0`)**: Across all **6,815** `ok` benchmark records (and **68/68** `ok` ablation runs), every solver's output medoid set was independently rescored in `float64` via `chunked_oracle_total_deviation`. Maximum relative deviation between solver-reported TD and exact `f64` oracle TD across all `6,815` runs is **`4.735e-07`** (strictly within the `1e-4` gate).
- **Decisive Victory over Fair Rust `kmedoids` (`0.5.5`)**: Against `kmedoids_fasterpam_random` (`init="random"`, avoiding $O(n^2 k)$ BUILD overhead), `fastmedoid_cpu` wins **15/15** head-to-head comparisons on `standard` (`n <= 5,000`) at **exact `0.000%` TD parity**, achieving **`1.25x–32.52x` End-to-End speedup** (**`0.99x–15.61x` Solver-Only speedup**). Against `kmedoids_fasterpam_build` (`init="build"`), `fastmedoid_cpu` is **`1.43x–560.70x` faster** (`5,000, k=250`). For `n >= 25,000`, `kmedoids` hits the $O(n^2)$ memory cap (`OOM cap`) while `fastmedoid` continues to `n = 1,000,000`.
- **RTX 4090 CUDA Acceleration on High-$d$ & 1M Scale**: On dense high-$d$ workloads (`d >= 128`), `fastmedoid_cuda` achieves **`3.62x`** speedup over 8-thread Rust CPU on `text_embeddings_d512` (`0.441s` vs `1.593s`), **`3.03x–3.06x`** on `text_embeddings_d256`, **`2.25x`** on `fashion_mnist` `sqeuclidean` (`2.119s` vs `4.760s`), **`1.46x`** on `covtype` (`581,012 x 54`: `4.888s` vs `7.113s`), and solves `n = 1,000,000` (`covtype_1m`) in **`10.84s`** (`0.000%` TD gap vs `11.18s` / `+0.73%` for `OneBatchPAM` and `287.24s` / `+5.08%` for `bandit_pam_pp_ref [Reference]`).
- **High-$k$ Breakthrough at 435k–1M Scale**: On `geospatial_highk_k2000` (`n = 434,874, k = 2,000`), `fastmedoid_cpu` achieves **`0.000%` gap** (`TD = 27,260.01`) in **`29.33s`**, outperforming `OneBatchPAM` (`+41.57%` TD gap, `38.82s`) and `coreset_fasterpam` (`+41.22%`), while `clara`, `clarans`, `sklearn_kmeans_snap`, and `bandit_pam_pp_ref [Reference]` hit `TIMEOUT`. On **`1M, k = 2,000`** (`scale_1m_highk`), `fastmedoid_cuda` finishes in **`106.53s`** (`0.000%` gap) while `clara`/`clarans` trigger `OOM_GUARD`, `bandit_pam_pp_ref [Reference]` hits `TIMEOUT` (`300s`), `pamae_ref [Reference]` loses `+77.51%` TD, and `OneBatchPAM` loses **`+301.77%` TD**.
- **Single-Thread (`1T`) Algorithmic Efficiency (`benchmarks/results_1t.json`)**: With `RAYON_NUM_THREADS=1`, `fastmedoid_cpu` outperforms `kmedoids_fasterpam_random` by **`4.05x`** (`n=5,000, k=20`) and `fastmedoid_v2_python` by **`3.41x–6.49x`** across `Regime 1 TriShell`, `Regime 2 DualBridge`, `Regime 3 SplitMerge-HighK`, and `covtype_25k`, proving that gains stem from algorithmic pruning and compiled data structures rather than thread count alone.
- **Verified 4-Pillar Ablations, Certified Guarantees, & Higham Precision (`benchmarks/results_ablations.json`, `68/68` OK)**: Removing `TriShell` increases distance evaluations up to **`13.9x`** (`manhattan`); disabling `SplitMerge-HighK` slows `(25k, k=250)` by **`20.5x`** (`94.4x` more evals); disabling trap escape on `arya_1swap_trap` degrades TD by **`+10.77%`**; `certified=True` tightens the duality gap on `gaussian_blobs` (`n=5,000`) from `97.9%` (`budget_bounded`) to **`<0.09%`** (`duality_gap = 25.52`); and Higham-repaired `auto` / `f32_centered` match exact `f64` (`+0.0000%` TD delta) on `shifted_1e5` whereas naive `f32_uncentered` suffers **`+313.06%`** (CPU) / **`+61.33%`** (CUDA) cancellation error.

### 1.2 Hardware & Software Platform

| Component | Host CPU (`fastmedoid-core`) | Target GPU (`fastmedoid-cuda`) |
|---|---|---|
| Processor / GPU | Intel Core i9-13900HX (`24C` = 8P+16E, `32T`, AVX2 + FMA) | `NVIDIA GeForce RTX 4090 Laptop GPU` (`sm_89`, `76` SMs, `64:1` FP32:FP64) |
| Threading Policy | Primary: **`8` P-core threads** (`RAYON_NUM_THREADS=8`, `OMP=8`); `1T` slice: **`1` thread** | Native `CUBLAS_PEDANTIC_MATH` (`allow_tf32=False`), fused `f64` epilogues |
| Memory / Bus | `31.78 GiB` DDR5 (`Windows-10-10.0.26200-SP0`) | `15.99 GiB` GDDR6 (`12.49–12.61 GB/s` pinned H2D PCIe) |
| Runtime / Packages | Python `3.10.14`, `fastmedoid==0.1.0` (`_fastmedoid_rs`), `numpy==2.2.6`, `scipy==1.15.3`, `kmedoids==0.5.5`, `onebatch==0.1.0`, `scikit-learn==1.7.2`, `scikit-learn-extra==0.3.1`, `faiss-cpu==1.12.0`, `pyclustering==0.10.1.2`, `torch==2.9.1+cu128`, `psutil==7.0.0` | Compiled `fastmedoid_cuda:sm89` (`cuda_ping: "fastmedoid_cuda:sm89"`) |

### 1.3 Reviewer-Proof Methodology, Guardrails & Package Fidelity Policy

1. **Dual Wall-Clock Timing (`End-to-End` vs. `Solver-Only`)**: Every benchmark record logs `dist_matrix_time_sec` ($D_{\text{build}}$), `solver_only_time_sec` ($\text{solve}$), and `wall_time_sec = dist_matrix_time_sec + solver_only_time_sec` (`End-to-End`). Matrix-based methods (`kmedoids_*`, `coreset_fasterpam`, `kmedoids_alternating`) incur $D_{\text{build}}$; feature-direct solvers (`fastmedoid_*`, `OneBatchPAM` (`onebatch`), `bandit_pam_pp_ref`, `clara`, `clarans`, `pamae_ref`) have `dist_matrix_time_sec = 0.0` (except `precomputed`).
2. **Unified `f64` Oracle Validation (`chunked_oracle_total_deviation`)**: Regardless of internal solver precision (`f32_centered`, `f64`, or approximate sampling), every returned `medoid_indices` array is validated for cardinality $k$, uniqueness, and index bounds $[0, n)$, then rescored by the exact chunked `float64` direct-difference oracle (`reported_vs_oracle_diff <= 1e-4 * max(1.0, oracle_total_deviation)`). Across all **`6,815`** `ok` benchmark records, **`bad_diff = 0`** (worst relative discrepancy **`4.735e-07`**).
3. **Multi-Seed Statistical Rigor**: All synthetic `standard` (`24` cells) and `hard` (`21` cells) workloads plus small/medium `realworld` datasets (`n <= 25,000`, `16` cells) use **`5` seeds** (`repeats=5`); large-scale `realworld` (`n >= 70,000`, `9` cells), `large` (`12` cells), `1m` (`6` cells), `scaling` (`22` cells), and `1t` (`6` cells) use **`3` seeds** (`repeats=3`). Both `mean ± std` and `median` are archived and reported.
4. **Isolated Subprocesses, Pre-Flight $O(n^2)$ Cap & Live RSS `OOM_GUARD`**: Every solver-cell execution runs in an isolated subprocess (`--isolated`, sequential across suites for uncontended CPU/GPU) with strict per-repeat timeouts (`120s` `standard`/`hard`/`realworld`, `180s` `scaling`/`1t`, `300s` `large`/`1m`). Dense $O(n^2)$ distance allocations exceeding `7.02 GiB` (`~8 GiB` / `40%` of available RAM cap on `31.78 GiB` host RAM, `max_dense_n = 5,000`) are cleanly rejected pre-flight as `skipped_o_n2_memory_cap` (`OOM cap`) without touching OS swap, while a live `psutil` monitor terminates runaway RSS growth above `16.0 GiB` as `OOM_GUARD`.
5. **External Package & `[Reference]` Fidelity Policy**: `scikit-learn-extra==0.3.1` installed cleanly (`sklearn_extra_kmedoids_pam`, `sklearn_extra_kmedoids_alternate`). Official `banditpam==6.0.2` fails to compile C++/OpenMP wheels on Windows MSVC + Python 3.10/NumPy 2.2 without disrupting the CUDA environment; therefore, compiled Numba/Rust reference implementations `bandit_pam_ref [Reference]`, `bandit_pam_pp_ref [Reference]` (NeurIPS 2023 virtual arms + cross-iteration caching), and `pamae_ref [Reference]` were used and explicitly flagged `is_reference=true` (`[Reference]`) in all JSON/CSV archives and tables. Notably, `kmedoids` (`0.5.5`) is evaluated under both fair `init="random"` (`kmedoids_fasterpam_random`) and `init="build"` (`kmedoids_fasterpam_build`).

### 1.4 4-Tier Portfolio & Consolidated Archive Status (`benchmarks/results_publication.json`)

Consolidated across all 7 suites (`benchmarks/results_publication.json`, **`9,548`** records):

| Status | Count | Share | Meaning |
|---|---:|---:|---|
| `ok` | 6,815 | 71.38% | Completed with valid distinct medoids & exact `f64` oracle verification (`bad_diff=0`) |
| `skipped_o_n2_memory_cap` | 1,705 | 17.86% | Pre-flight rejected: dense $O(n^2)$ matrix exceeds `7.02 GiB` / `max_dense_n=5,000` cap |
| `skipped_metric_unsupported` | 529 | 5.54% | `N/A`: metric unsupported by method (KMeans on `manhattan`/`chebyshev`/`precomputed`; Coreset on `sqeuclidean`/`cosine`/`precomputed`) |
| `skipped_ilp_n_cap` | 317 | 3.32% | `N/A`: `highs_ilp` exact MILP skipped above `max_ilp_n=300` |
| `TIMEOUT` | 94 | 0.98% | Terminated cleanly by isolated subprocess wall-clock timeout (`120s`/`180s`/`300s`) |
| `skipped_weights_unsupported` | 70 | 0.73% | `N/A`: non-uniform `sample_weight` unsupported on `pareto_heavy_weights` |
| `error: SubprocessError: rc=3221225477` | 12 | 0.13% | Native `0xC0000005` crash inside `onebatch==0.1.0` extension on large `cosine` cells (isolated) |
| `OOM_GUARD` | 6 | 0.06% | Terminated cleanly by live `psutil` RSS guard (`clara`/`clarans` on `1M, k=2000`) |

**4-Tier Baseline Portfolio (27 Methods Total)**:

- **Tier 1 — FastMedoid Family**: `fastmedoid_cpu` (canonical Rust AVX2+FMA `auto`), `fastmedoid_cuda` (RTX 4090 `sm_89` native CUDA `auto`), `fastmedoid_certified` (`certified=True`), `fastmedoid_v2_python` (archived Numba/Python v2 legacy reference).
- **Tier 2 — Recent Academic SOTA (2020–2025)**: `kmedoids_fasterpam_random` (`kmedoids==0.5.5`, `init="random"`), `kmedoids_fasterpam_build` (`init="build"`), `kmedoids_fastpam1`, `kmedoids_fasterclara`, `onebatch` (`OneBatchPAM` `0.1.0`, AAAI 2025), `bandit_pam_ref [Reference]` (NeurIPS 2020), `bandit_pam_pp_ref [Reference]` (NeurIPS 2023), `coreset_fasterpam` (Sensitivity Coreset + FasterPAM).
- **Tier 3 — Industry & Production Workhorses**: `faiss_kmeans_snap` (`faiss-cpu==1.12.0` + medoid snap), `sklearn_kmeans_snap` & `sklearn_minibatch_kmeans_snap` (`scikit-learn==1.7.2` + snap), `kmeans_plus_snap`, `sklearn_extra_kmedoids_pam` & `sklearn_extra_kmedoids_alternate` (`scikit-learn-extra==0.3.1`), `kmedoids_alternating` (`kmedoids.alternating`), `pyclustering_pam` (`0.10.1.2` C++ `ccore`), `pamae_ref [Reference]`.
- **Tier 4 — Classical & Exact Oracles**: `classic_pam`, `fast_pam1`, `faster_pam`, `clara`, `clarans`, `highs_ilp` (exact HiGHS MILP `OPT_k` on $n \le 300$).

---

## 2. 4-Tier Portfolio Results

### 2.1 Standard Synthetic Suite (`benchmarks/results_standard.json`, 24 Cells / 3,240 Records, 5 Seeds)

Workloads: `gaussian_blobs` ($d=16$, `repeats=5`) across `small` ($n=500, k \in \{5, 20\}$), `medium` ($n=5,000, k \in \{5, 20\}$), `high_k` ($n \in \{5,000, 25,000\}, k=250$), and `large` ($n \in \{25,000, 100,000\}, k=20$) $\times$ `{euclidean, manhattan, cosine}`.
`fastmedoid_cpu` and `fastmedoid_cuda` achieve **24/24 `0.000%` TD gap** across all 24 cells (both `mean` and `median` reported in CSV/JSON archives).

| Regime | $(n, k)$ | Metric | `fastmedoid_cpu` E2E (TD ± std, median) | `fastmedoid_cuda` E2E | `fastmedoid_certified` E2E | `fastmedoid_v2_python` E2E | `kmedoids_fasterpam_random` E2E [D+S] | `kmedoids_fasterpam_build` E2E | `onebatch` (`OneBatchPAM`) E2E / Gap | `bandit_pam_pp_ref` [Ref] E2E / Gap | `coreset_fasterpam` E2E / Gap | `clara` / `clarans` Gap |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|
| small | `500, 5` | `euclidean` | 0.006s (1,345.50 ± 15.90, med 1,347.88) | 0.241s | 0.006s | 0.008s | 0.009s [D=0.002+S=0.007] | 0.009s | 0.402s (+0.00%) | 0.041s (+0.00%) | 0.424s (+4.25%) | +5.54% / +3.14% |
| small | `500, 5` | `manhattan` | 0.011s (4,346.99 ± 58.90, med 4,350.24) | 0.015s | 0.018s | 0.007s | 0.015s [D=0.003+S=0.011] | 0.016s | 0.851s (+0.00%) | 0.084s (+0.00%) | 0.710s (+3.75%) | +5.66% / +3.58% |
| small | `500, 5` | `cosine` | 0.012s (2.2970 ± 0.3610, med 2.2830) | 0.420s | 0.010s | 0.006s | 0.038s [D=0.012+S=0.026] | 0.020s | 0.452s (+0.00%) | 0.042s (+0.00%) | 0.473s (+6.95%) | +11.65% / +4.78% |
| small | `500, 20` | `euclidean` | 0.013s (1,353.52 ± 10.97, med 1,355.58) | 0.840s | 0.017s | 0.013s | 0.017s [D=0.004+S=0.013] | 0.024s | 0.567s (+0.00%) | 0.154s (+0.29%) | 0.410s (+7.16%) | +9.74% / +6.17% |
| small | `500, 20` | `manhattan` | 0.011s (4,375.27 ± 39.23, med 4,368.99) | 0.014s | 0.012s | 0.004s | 0.016s [D=0.003+S=0.012] | 0.026s | 0.424s (+0.00%) | 0.128s (+0.60%) | 0.414s (+8.88%) | +10.31% / +4.88% |
| small | `500, 20` | `cosine` | 0.012s (2.0979 ± 0.1938, med 2.0090) | 0.312s | 0.011s | 0.005s | 0.019s [D=0.007+S=0.012] | 0.029s | 0.453s (+0.00%) | 0.126s (+5.72%) | 0.435s (+12.13%) | +21.10% / +12.13% |
| medium | `5,000, 5` | `euclidean` | 0.037s (13,013.87 ± 65.60, med 13,022.60) | 0.145s | 0.046s | 0.193s | 0.701s [D=0.321+S=0.364] | 1.792s | 0.448s (+0.06%) | 0.475s (+0.00%) | 0.356s (+2.61%) | +11.91% / +5.72% |
| medium | `5,000, 5` | `manhattan` | 0.097s (42,199.42 ± 200.03, med 42,261.53) | 0.117s | 0.109s | 0.300s | 0.760s [D=0.317+S=0.428] | 1.946s | 0.386s (+0.09%) | 0.454s (+0.00%) | 0.343s (+4.29%) | +11.70% / +5.52% |
| medium | `5,000, 5` | `cosine` | 0.065s (21.4772 ± 3.8255, med 20.7751) | 0.111s | 0.073s | 0.208s | 2.112s [D=1.083+S=1.009] | 3.337s | 1.115s (+0.21%) | 1.016s (+0.00%) | 0.792s (+6.90%) | +24.19% / +9.16% |
| medium | `5,000, 20` | `euclidean` | 0.181s (13,422.43 ± 39.38, med 13,414.25) | 0.344s | 0.210s | 0.754s | 1.408s [D=0.460+S=0.924] | 7.141s | 0.763s (+0.89%) | 2.477s (+1.06%) | 0.980s (+4.85%) | +16.08% / +8.27% |
| medium | `5,000, 20` | `manhattan` | 0.196s (43,507.95 ± 137.46, med 43,464.34) | 0.233s | 0.190s | 0.799s | 1.335s [D=0.425+S=0.887] | 7.326s | 0.834s (+0.93%) | 2.609s (+1.77%) | 0.769s (+4.19%) | +16.40% / +8.20% |
| medium | `5,000, 20` | `cosine` | 0.099s (19.8007 ± 2.0128, med 19.4755) | 0.285s | 0.091s | 0.245s | 1.004s [D=0.646+S=0.341] | 5.098s | 0.340s (+0.43%) | 1.224s (+9.39%) | 0.323s (+10.80%) | +33.90% / +16.77% |
| high_k | `5,000, 250` | `euclidean` | 0.069s (13,605.06 ± 31.30, med 13,599.64) | 0.094s | 0.073s | 0.240s | 0.592s [D=0.270+S=0.311] | 38.563s | 0.354s (+6.01%) | 11.450s (+168.94%) | 0.446s (+49.56%) | +80.99% / +14.57% |
| high_k | `5,000, 250` | `manhattan` | 0.093s (44,008.58 ± 120.21, med 44,024.24) | 0.108s | 0.097s | 0.244s | 0.659s [D=0.298+S=0.348] | 38.357s | 0.352s (+6.16%) | 11.764s (+163.22%) | 0.411s (+49.10%) | +78.88% / +14.62% |
| high_k | `5,000, 250` | `cosine` | 0.082s (20.9310 ± 0.2589, med 20.9623) | 0.106s | 0.093s | 0.630s | 0.787s [D=0.455+S=0.320] | 38.442s | 0.363s (+8.64%) | 11.501s (+1591.98%) | 0.434s (+535.20%) | +702.28% / +57.51% |
| high_k | `25,000, 250` | `euclidean` | 0.342s (67,677.96 ± 142.20, med 67,655.87) | 0.632s | 0.463s | 0.821s | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | 1.199s (+11.20%) | 73.787s (+175.16%) | 1.017s (+52.85%) | +101.85% / +17.30% |
| high_k | `25,000, 250` | `manhattan` | 0.351s (219,181.54 ± 503.70, med 219,030.42) | 0.442s | 0.346s | 0.820s | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | 1.040s (+11.17%) | 75.086s (+169.65%) | 1.078s (+43.74%) | +99.19% / +18.06% |
| high_k | `25,000, 250` | `cosine` | 0.346s (99.6598 ± 1.6460, med 99.3434) | 0.336s | 0.315s | 1.144s | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | 1.194s (+27.19%) | 72.673s (+1729.56%) | 1.116s (+533.78%) | +941.14% / +79.56% |
| large | `25,000, 20` | `euclidean` | 1.731s (65,327.96 ± 137.19, med 65,361.91) | 1.640s | 1.629s | 2.953s | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | 0.853s (+0.79%) | 7.537s (+1.42%) | 0.476s (+7.79%) | +18.45% / +9.68% |
| large | `25,000, 20` | `manhattan` | 0.686s (211,749.50 ± 367.29, med 211,752.03) | 1.010s | 0.688s | 2.563s | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | 0.823s (+0.86%) | 7.944s (+1.27%) | 0.564s (+7.31%) | +19.92% / +10.25% |
| large | `25,000, 20` | `cosine` | 0.697s (93.9606 ± 9.2499, med 92.3667) | 1.331s | 0.653s | 1.351s | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | 1.115s (+0.47%) | 7.498s (+16.20%) | 0.567s (+15.18%) | +39.48% / +22.18% |
| large | `100,000, 20` | `euclidean` | 0.584s (256,211.37 ± 1,327.82, med 256,150.26) | 0.682s | `TIMEOUT` | 1.852s | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | 3.489s (+0.72%) | 28.433s (+2.38%) | 0.588s (+9.58%) | +22.34% / +13.63% |
| large | `100,000, 20` | `manhattan` | 0.687s (830,414.06 ± 4,320.12, med 830,426.50) | 0.753s | `TIMEOUT` | 1.552s | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | 3.366s (+0.80%) | 28.903s (+3.88%) | 0.618s (+8.98%) | +23.09% / +14.58% |
| large | `100,000, 20` | `cosine` | 0.589s (361.82 ± 32.04, med 355.65) | 0.591s | `TIMEOUT` | 2.902s | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | 4.014s (+0.71%) | 28.628s (+25.32%) | 0.544s (+19.43%) | +50.81% / +27.59% |

**Representative Regime & Remaining Tier 2–4 Baselines on `standard` (End-to-End Time & TD Gap)**:

| Method | `5k, k=20` (Regime 1 Med) | `25k, k=20` (Regime 1 TriShell) | `100k, k=20` (Regime 2 DualBridge) | `25k, k=250` (Regime 3 HighK) |
|---|---|---|---|---|
| `fastmedoid_cpu` | 0.181s (+0.00%) | 1.731s (+0.00%) | 0.584s (+0.00%) | 0.342s (+0.00%) |
| `fastmedoid_cuda` | 0.344s (+0.00%) | 1.640s (+0.00%) | 0.682s (+0.00%) | 0.632s (+0.00%) |
| `fastmedoid_certified` | 0.210s (+0.00%) | 1.629s (+0.00%) | `TIMEOUT` | 0.463s (+0.00%) |
| `fastmedoid_v2_python` | 0.754s (+0.00%) | 2.953s (+0.00%) | 1.852s (+0.00%) | 0.821s (+0.00%) |
| `kmedoids_fasterpam_random` | 1.408s (+0.00%) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) |
| `kmedoids_fasterpam_build` | 7.141s (+0.00%) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) |
| `kmedoids_fastpam1` | 7.996s (+0.00%) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) |
| `kmedoids_fasterclara` | 0.630s (+16.29%) | 0.399s (+19.29%) | 0.461s (+20.79%) | 0.874s (+100.54%) |
| `onebatch` | 0.763s (+0.89%) | 0.853s (+0.79%) | 3.489s (+0.72%) | 1.199s (+11.20%) |
| `bandit_pam_ref` [Reference] | 4.079s (+0.43%) | 11.521s (+1.40%) | 45.781s (+1.16%) | `TIMEOUT` |
| `bandit_pam_pp_ref` [Reference] | 2.477s (+1.06%) | 7.537s (+1.42%) | 28.433s (+2.38%) | 73.787s (+175.16%) |
| `coreset_fasterpam` | 0.980s (+4.85%) | 0.476s (+7.79%) | 0.588s (+9.58%) | 1.017s (+52.85%) |
| `faiss_kmeans_snap` | 0.069s (+214.21%) | 0.062s (+244.82%) | 0.113s (+299.94%) | 0.263s (+182.15%) |
| `sklearn_kmeans_snap` | 0.721s (+0.00%) | 0.563s (+0.00%) | 0.687s (+0.00%) | 1.415s (+2.56%) |
| `sklearn_minibatch_kmeans_snap` | 1.417s (+0.05%) | 0.718s (+0.01%) | 1.191s (+0.00%) | 1.129s (+16.63%) |
| `kmeans_plus_snap` | 1.058s (+23.27%) | 0.509s (+25.49%) | 0.578s (+28.96%) | 1.094s (+24.30%) |
| `sklearn_extra_kmedoids_pam` | `TIMEOUT` | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) |
| `sklearn_extra_kmedoids_alternate` | 1.354s (+0.00%) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) |
| `kmedoids_alternating` | 1.271s (+232.46%) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) |
| `pyclustering_pam` | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) |
| `pamae_ref` [Reference] | 0.549s (+0.00%) | 0.523s (+2.39%) | 0.877s (+4.23%) | 0.981s (+69.34%) |
| `classic_pam` | 5.126s (+0.00%) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) |
| `fast_pam1` | 1.885s (+0.00%) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) |
| `faster_pam` | 0.113s (+0.00%) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) | OOM cap ($O(n^2)$) |
| `clara` | 0.067s (+16.08%) | 0.039s (+18.45%) | 0.081s (+22.34%) | 0.777s (+101.85%) |
| `clarans` | 0.293s (+8.27%) | 1.007s (+9.68%) | 3.119s (+13.63%) | 5.177s (+17.30%) |

**Key Observations from `standard`**:
- **Regime 1 (`TriShell`, `5k..25k`)**: `fastmedoid_cpu` solves `(5k, 20)` in `0.181s–0.196s` (`6.82x–10.11x` faster than `kmedoids_fasterpam_random`, `37.4x–51.4x` faster than `kmedoids_fasterpam_build`; `sklearn_extra_kmedoids_pam` hits `TIMEOUT` at `5k, k=20`) and `(25k, 20)` in `0.686s–1.731s` (`0.000%` gap, `1.70x–3.73x` faster than `fastmedoid_v2_python`, and `4.35x–11.58x` faster (mean E2E; `7.11x–12.35x` median E2E) than `bandit_pam_pp_ref [Reference]` at `+1.27% to +16.20%` worse TD).
- **Regime 2 (`DualBridge+CV-Bandit++`, `100k, k=20`)**: `fastmedoid_cpu`/`cuda` finish in `0.584s–0.753s` with `0.000%` TD gap across all 3 metrics, vs `OneBatchPAM` (`3.366s–4.014s`, `+0.71% to +0.80%`), `bandit_pam_pp_ref [Reference]` (`28.43s–28.90s`, `+2.38% to +25.32%`), `clara` (`+22.34% to +50.81%`), and `clarans` (`+13.63% to +27.59%`). Note `fastmedoid_certified` enforces Theorem 6's full $O(n^2)$ coreset ($m = n = 100,000$) and hits the `120s` `TIMEOUT` in `standard`, demonstrating why `auto` bounds `m <= 1024` for speed while `certified=True` is scoped to moderate $n$ (see Section 3 `A3`).
- **Regime 3 (`SplitMerge-HighK`, `25k, k=250`)**: `fastmedoid_cpu` solves in `0.342s–0.351s` (`0.000%` gap), beating `fastmedoid_v2_python` by `2.34x–3.30x`, `OneBatchPAM` (`1.04s–1.19s`, `+11.17% to +27.19%`), `pamae_ref [Reference]` (`+67.18% to +680.70%`), `clara` (`+99.20% to +941.14%`), and `bandit_pam_pp_ref [Reference]` (`72.67s–75.09s`, `+169.65% to +1,729.56%`).

### 2.2 Hard Stress & Exact HiGHS ILP Optimality Gaps (`benchmarks/results_hard.json`, 21 Cells / 2,310 Records, 5 Seeds)

`results_hard.json` evaluates **21** adversarial stress cells (5 seeds each) including two exact `highs_ilp` MILP ground-truth cells ($n \le 300$), non-Gaussian outlier mixtures, ring manifolds, Arya 1-swap traps, Pareto-weighted points (`weighted=True`), high-dimensional spaces ($d \in \{128, 1024\}$, including `chebyshev` $L_\infty$), and asymmetric precomputed dissimilarity matrices (`is_metric=False`).

#### 2.2.1 Exact HiGHS ILP Optimality Gaps (`highs_ilp` Global `OPT_k`)

| Method | `arya_1swap_trap` (`n=120`) TD ± std | Gap vs `OPT` | E2E Time | `asymmetric_precomputed` (`n=100`) TD ± std | Gap vs `OPT` | E2E Time |
|---|---:|---:|---:|---:|---:|---:|
| `fastmedoid_cpu` | 375.5230 ± 13.3931 | 12.712% | 0.0024s | 145.4102 ± 1.8136 | 0.179% | 0.0021s |
| `fastmedoid_cuda` | 375.5230 ± 13.3931 | 12.712% | 0.0032s | 145.4102 ± 1.8136 | 0.179% | 0.0027s |
| `kmedoids_fasterpam_random` | 362.8169 ± 10.3742 | 8.899% | 0.0026s | 145.6098 ± 2.0906 | 0.314% | 0.0022s |
| `kmedoids_fasterpam_build` | 417.8767 ± 0.0007 | 25.425% | 0.0025s | 145.4102 ± 1.8136 | 0.179% | 0.0012s |
| `kmedoids_fastpam1` | 417.8767 ± 0.0007 | 25.425% | 0.0009s | 145.4102 ± 1.8136 | 0.179% | 0.0005s |
| `kmedoids_fasterclara` | 374.2640 ± 15.9360 | 12.335% | 0.3455s | 151.0265 ± 3.9667 | 4.035% | 0.4419s |
| `onebatch` | 345.8760 ± 16.9418 | 3.814% | 0.3721s | 473.8435 ± 38.3247 | 226.804% | 0.4406s |
| `bandit_pam_pp_ref` [Reference] | 428.1027 ± 0.0010 | 28.494% | 0.0089s | 145.4102 ± 1.8136 | 0.179% | 0.0041s |
| `coreset_fasterpam` | 429.7776 ± 23.8436 | 28.997% | 0.3851s | N/A (metric) | N/A (metric) | N/A (metric) |
| `faiss_kmeans_snap` | 449.4352 ± 35.9031 | 34.897% | 0.0296s | N/A (metric) | N/A (metric) | N/A (metric) |
| `sklearn_kmeans_snap` | 399.2904 ± 12.4976 | 19.846% | 0.4916s | N/A (metric) | N/A (metric) | N/A (metric) |
| `sklearn_minibatch_kmeans_snap` | 402.4022 ± 5.9390 | 20.780% | 0.5893s | N/A (metric) | N/A (metric) | N/A (metric) |
| `kmeans_plus_snap` | 408.5114 ± 33.3904 | 22.614% | 0.8223s | N/A (metric) | N/A (metric) | N/A (metric) |
| `sklearn_extra_kmedoids_alternate` | 365.3064 ± 21.8076 | 9.646% | 0.5215s | 177.2109 ± 9.1194 | 22.062% | 0.4994s |
| `kmedoids_alternating` | 5,243.7273 ± 9,512.5550 | 1473.889% | 0.3256s | 443.6544 ± 32.5987 | 205.825% | 0.3346s |
| `pyclustering_pam` | 354.3459 ± 13.3931 | 6.356% | 0.0178s | 146.4372 ± 2.3935 | 0.883% | 0.0088s |
| `pamae_ref` [Reference] | 337.4043 ± 8.4708 | 1.271% | 0.3403s | 145.1512 ± 1.8586 | 0.000% | 0.3853s |
| `fast_pam1` | 417.8767 ± 0.0007 | 25.425% | 0.0019s | 145.4102 ± 1.8136 | 0.179% | 0.0010s |
| `faster_pam` | 358.5813 ± 15.8470 | 7.627% | 0.0015s | 145.2683 ± 2.0428 | 0.079% | 0.0014s |
| `clara` | 363.9516 ± 8.5161 | 9.239% | 0.0067s | 155.7615 ± 1.0718 | 7.330% | 0.0045s |
| `clarans` | 342.7610 ± 9.6785 | 2.879% | 0.0079s | 146.7117 ± 1.9233 | 1.077% | 0.0071s |
| `highs_ilp` | 333.1690 ± 0.0009 | 0.000% | 0.2704s | 145.1512 ± 1.8586 | 0.000% | 7.9940s |

#### 2.2.2 Adversarial, Weighted, High-$d$ ($d=128, 1024$) & Asymmetric Stress Cells (19 Cells)

| Dataset | $(n, k, d)$ | Metric | W | `fastmedoid_cpu` E2E / TD (Gap) | `fastmedoid_cuda` E2E | `onebatch` E2E / Gap | `bandit_pam_pp_ref` [Ref] E2E / Gap | `coreset_fasterpam` E2E / Gap | `pamae_ref` [Ref] E2E / Gap | `clarans` E2E / Gap |
|---|---|---|---:|---|---|---|---:|---:|---:|---:|
| `outlier_01pct` | `50,000, 10, 16` | `euclidean` | N | 0.268s / 106,863.1 (+0.00%) | 0.307s | 1.529s (+94.48%) | 8.540s (+279.23%) | 0.473s (+6.67%) | 0.666s (+4.18%) | 1.278s (+8.64%) |
| `outlier_01pct` | `50,000, 10, 16` | `manhattan` | N | 0.517s / 346,472.5 (+0.01%) | 0.451s | 1.461s (+29.50%) | 8.804s (+86.47%) | 0.479s (+6.47%) | 0.645s (+4.11%) | 2.740s (+7.76%) |
| `bimodal_70_30_outliers` | `50,000, 3, 16` | `euclidean` | N | 0.286s / 83,480.3 (+0.00%) | 0.291s | 1.579s (+0.03%) | 3.132s (+119.17%) | 0.443s (+6.74%) | 0.564s (+4.17%) | 0.677s (+4.67%) |
| `bimodal_70_30_outliers` | `50,000, 3, 16` | `sqeuclidean` | N | 0.188s / 144,119.8 (+0.00%) | 0.263s | 14.450s (+0.04%) | 3.326s (+69464.33%) | 0.428s (+13.51%) | 0.577s (+7.52%) | 0.812s (+11.00%) |
| `symmetric_ring_manifold` | `50,000, 20, 2` | `euclidean` | N | 0.578s / 39,521.3 (+0.52%) | 0.720s | 2.834s (+0.08%) | 12.224s (+7.24%) | 0.461s (+3.12%) | 0.563s (+1.03%) | 1.101s (+0.83%) |
| `symmetric_ring_manifold` | `50,000, 20, 3` | `euclidean` | N | 1.082s / 114,762.9 (+0.40%) | 1.036s | 2.062s (+0.05%) | 12.682s (+4.47%) | 0.476s (+2.23%) | 0.637s (+1.16%) | 0.879s (+1.52%) |
| `arya_1swap_trap` | `465, 10, 2` | `euclidean` | N | 0.011s / 1,242.44 (+0.00%) | 0.009s | 0.399s (+9.69%) | 0.045s (+20.83%) | 0.363s (+11.37%) | 0.482s (+0.00%) | 0.019s (+1.62%) |
| `arya_1swap_trap` | `4,960, 10, 2` | `euclidean` | N | 0.126s / 13,252.7 (+0.00%) | 0.108s | 0.426s (+4.85%) | 0.742s (+16.00%) | 0.399s (+11.49%) | 0.422s (+0.00%) | 0.119s (+3.23%) |
| `pareto_heavy_weights` | `25,000, 10, 16` | `euclidean` | Y | 0.473s / 145,055.7 (+0.00%) | 1.386s | 0.885s (+0.31%) | 4.355s (+0.12%) | 0.423s (+7.11%) | 0.528s (+3.63%) | 0.600s (+8.66%) |
| `pareto_heavy_weights` | `25,000, 10, 16` | `manhattan` | Y | 0.865s / 470,360.1 (+0.00%) | 1.050s | 0.989s (+0.38%) | 4.059s (+0.25%) | 0.508s (+6.32%) | 0.530s (+3.27%) | 1.231s (+8.51%) |
| `high_d_128_1024` | `25,000, 20, 128` | `euclidean` | N | 1.067s / 216,728.9 (+0.00%) | 0.458s | 1.142s (+2.82%) | 7.878s (+0.35%) | 0.620s (+3.56%) | 1.036s (+1.17%) | 0.590s (+4.65%) |
| `high_d_128_1024` | `25,000, 20, 128` | `cosine` | N | 0.511s / 116.5247 (+0.00%) | 0.296s | 0.945s (+3.72%) | 8.068s (+6.61%) | 0.544s (+7.18%) | 1.213s (+2.30%) | 0.437s (+10.75%) |
| `high_d_128_1024` | `25,000, 20, 128` | `sqeuclidean` | N | 0.593s / 1,886,726.0 (+0.00%) | 0.378s | 1.256s (+3.87%) | 8.493s (+0.85%) | 0.679s (+6.61%) | 1.065s (+2.26%) | 0.598s (+9.60%) |
| `high_d_128_1024` | `25,000, 20, 128` | `chebyshev` | N | 2.274s / 53,817.2 (+0.00%) | 2.321s | 1.453s (+1.93%) | 8.182s (+2.76%) | 0.534s (+4.03%) | 1.129s (+1.40%) | 8.559s (+4.90%) |
| `high_d_128_1024` | `25,000, 20, 1024` | `euclidean` | N | 3.034s / 654,199.7 (+0.00%) | 1.964s | 1.821s (+1.03%) | 13.487s (+1.08%) | 1.604s (+1.62%) | 5.680s (+0.45%) | 1.486s (+1.81%) |
| `high_d_128_1024` | `25,000, 20, 1024` | `cosine` | N | 2.465s / 129.7954 (+0.00%) | 1.129s | 2.363s (+2.10%) | 13.517s (+2.10%) | 0.879s (+2.68%) | 4.683s (+0.98%) | 0.891s (+3.51%) |
| `high_d_128_1024` | `25,000, 20, 1024` | `sqeuclidean` | N | 2.884s / 17,139,576.2 (+0.00%) | 1.687s | 4.127s (+2.06%) | 15.017s (+2.04%) | 1.941s (+2.53%) | 6.321s (+0.91%) | 1.313s (+3.60%) |
| `high_d_128_1024` | `25,000, 20, 1024` | `chebyshev` | N | 20.386s / 69,326.1 (+0.00%) | 21.990s | 5.155s (+1.41%) | 15.450s (+1.86%) | 1.496s (+2.36%) | 6.690s (+0.58%) | 94.484s (+2.36%) |
| `asymmetric_precomputed` | `2,000, 10, 2000` | `precomputed` | N | 0.136s / 3,486.39 (+0.40%) | 0.139s | 0.438s (+254.04%) | 0.325s (+1.44%) | N/A (metric) | 0.451s (+4.63%) | 0.111s (+2.22%) |

**Key Observations from `hard`**:
- **Trap Escape (`arya_1swap_trap`, `n=4,960`)**: `fastmedoid_cpu` (`0.126s`) and `fastmedoid_cuda` (`0.108s`) completely escape the 1-swap trap (`TD = 13,252.7149`, `0.000%` gap), whereas `kmedoids_fasterpam_build` (`3.131s`), `kmedoids_fastpam1` (`4.658s`), and `fast_pam1` (`0.836s`) remain stuck at `16,462.9835` (`+24.223%` gap), `kmedoids_fasterpam_random` averages `+4.845%` (`0.530s`), `bandit_pam_pp_ref [Reference]` averages `+15.998%`, and `kmedoids_alternating` degrades to `+1,524.302%`.
- **Outliers & Heavy Weights**: On `outlier_01pct` (`50k`), `fastmedoid_cpu`/`cuda` achieve `0.000%` (`euclidean`, `0.268s`) and `0.014%` (`manhattan`, `0.451s–0.517s`), while `kmedoids_fasterclara` (`+389.2%`), `bandit_pam_pp_ref [Reference]` (`+279.2%`), `faiss_kmeans_snap` (`+295.9%`), and `OneBatchPAM` (`+94.5%` mean gap) exhibit high variance. On `bimodal_70_30_outliers` `sqeuclidean`, `bandit_pam_pp_ref [Reference]` hits a pathological sample mean (`+69,464%`). On `pareto_heavy_weights` (`weighted=True`), `fastmedoid_cpu` achieves `0.000%` gap in `0.473s` (`euclidean`) and `0.865s` (`manhattan`), while `kmedoids_*`, `sklearn_extra_*`, and `pyclustering_pam` report `skipped_weights_unsupported`.
- **High-$d$ ($d=128, 1024$) & RTX 4090 Crossover**: `fastmedoid_cpu` and `fastmedoid_cuda` achieve **8/8 `0.000%` TD gap** across all `d=128` and `d=1024` cells. `fastmedoid_cuda` accelerates `d=128` by **`2.33x`** (`euclidean`), **`1.73x`** (`cosine`), **`1.57x`** (`sqeuclidean`) and `d=1024` by **`1.54x`** (`euclidean`), **`2.18x`** (`cosine`), **`1.71x`** (`sqeuclidean`), while `chebyshev` executes on CPU B&B (`0.000%` gap, beating `clarans` by `3.76x–4.63x` at `d=128..1024`).
- **Asymmetric Precomputed (`n=2,000, is_metric=False`)**: `fastmedoid_cpu` (`0.136s`, `0.398%` gap vs `pyclustering_pam` `5.831s` at `0.153%` and `kmedoids_fasterpam_random` `0.074s` at `0.193%`) avoids metric pruning safely, whereas `OneBatchPAM` fails badly (`+254.04%` gap; `+226.80%` vs exact ILP at `n=100`) and `kmedoids_alternating` fails (`+256.04%`).

### 2.3 Large & 1M-Scale Track (`benchmarks/results_large.json` & `benchmarks/results_1m.json`, 3 Seeds)

#### 2.3.1 `large` Suite (`benchmarks/results_large.json`, 12 Cells / 504 Records)

| $(n, k, d)$ | Metric | `fastmedoid_cpu` E2E / TD | `fastmedoid_cuda` E2E | `onebatch` E2E / Gap | `bandit_pam_pp_ref` [Ref] E2E / Gap | `pamae_ref` [Ref] E2E / Gap | `coreset_fasterpam` E2E / Gap | `clarans` E2E / Gap | `clara` E2E / Gap | `kmedoids_fasterpam_random` |
|---|---|---:|---:|---|---|---|---|---|---|---|
| `250,000, 20, 16` | `euclidean` | 1.665s / 635,615.0 (+0.00%) | 2.292s | 9.540s (+0.77%) | 72.45s (+1.96%) | 1.795s (+5.34%) | 1.000s (+11.41%) | 10.96s (+13.88%) | 0.314s (+21.47%) | OOM cap ($O(n^2)$) |
| `250,000, 20, 16` | `manhattan` | 1.606s / 2,060,533.8 (+0.00%) | 1.878s | 8.396s (+0.62%) | 73.36s (+3.18%) | 1.647s (+5.05%) | 0.937s (+10.10%) | 16.13s (+14.74%) | 0.168s (+22.01%) | OOM cap ($O(n^2)$) |
| `250,000, 20, 16` | `cosine` | 1.556s / 889.79 (+0.00%) | 1.468s | `ERR (0xC0000005)` | 72.41s (+19.44%) | 3.095s (+11.27%) | 0.962s (+21.98%) | 8.32s (+33.51%) | 0.250s (+49.73%) | OOM cap ($O(n^2)$) |
| `500,000, 20, 16` | `euclidean` | 3.804s / 1,263,080.9 (+0.00%) | 3.060s | 14.773s (+0.68%) | 142.47s (+2.65%) | 3.054s (+5.84%) | 1.493s (+10.09%) | 22.26s (+13.60%) | 0.514s (+24.46%) | OOM cap ($O(n^2)$) |
| `500,000, 20, 16` | `manhattan` | 3.500s / 4,094,743.7 (+0.00%) | 3.495s | 11.614s (+0.89%) | 146.72s (+1.54%) | 2.848s (+5.51%) | 1.718s (+10.49%) | 44.79s (+14.70%) | 0.434s (+24.99%) | OOM cap ($O(n^2)$) |
| `500,000, 20, 16` | `cosine` | 3.113s / 1,755.93 (+0.00%) | 3.861s | `ERR (0xC0000005)` | 144.75s (+29.89%) | 5.203s (+11.74%) | 1.361s (+24.49%) | 15.27s (+37.23%) | 0.437s (+54.73%) | OOM cap ($O(n^2)$) |
| `1,000,000, 20, 16` | `euclidean` | 6.695s / 2,516,866.6 (+0.00%) | 5.881s | 15.204s (+2.86%) | 294.75s (+1.94%) [partial(2/3)] | 5.247s (+6.63%) | 2.309s (+11.67%) | 41.03s (+15.23%) | 1.055s (+23.86%) | OOM cap ($O(n^2)$) |
| `1,000,000, 20, 16` | `manhattan` | 7.174s / 8,159,947.3 (+0.00%) | 6.601s | 11.767s (+3.16%) | 290.94s (+2.50%) | 4.868s (+6.83%) | 2.438s (+11.09%) | 94.71s (+14.78%) | 0.806s (+23.48%) | OOM cap ($O(n^2)$) |
| `1,000,000, 20, 16` | `cosine` | 5.922s / 3,470.30 (+0.00%) | 5.524s | `TIMEOUT` | 290.13s (+27.63%) | 9.364s (+13.95%) | 2.251s (+24.45%) | 34.86s (+33.46%) | 0.818s (+53.35%) | OOM cap ($O(n^2)$) |
| `250,000, 20, 128` | `euclidean` | 3.280s / 2,131,659.0 (+0.00%) | 3.394s | 11.006s (+4.14%) | 75.88s (+0.29%) | 7.598s (+2.99%) | 1.884s (+5.23%) | 4.82s (+6.90%) | 1.171s (+9.48%) | OOM cap ($O(n^2)$) |
| `250,000, 20, 128` | `manhattan` | 6.106s / 19,272,880.6 (+0.00%) | 6.545s | 12.484s (+3.73%) | 77.17s (+1.85%) | 7.540s (+2.78%) | 1.792s (+5.38%) | 124.91s (+6.48%) | 1.021s (+9.88%) | OOM cap ($O(n^2)$) |
| `250,000, 20, 128` | `cosine` | 2.963s / 1,120.09 (+0.00%) | 2.063s | `ERR (0xC0000005)` | 78.13s (+8.19%) | 8.023s (+5.76%) | 1.528s (+10.65%) | 3.47s (+13.55%) | 0.609s (+19.89%) | OOM cap ($O(n^2)$) |

#### 2.3.2 `1m` Stress Track (`benchmarks/results_1m.json`, 6 Cells / 252 Records)

Tests `n = 500,000` to `n = 1,000,000` across synthetic (`d=16`), high-$k$ (`1M, k=2,000`), and real-world `covtype_1m` (`1M x 54`, `euclidean` & `manhattan`), explicitly exercising `OOM_GUARD`, `TIMEOUT`, and metric `N/A` guards.

| Dataset $(n, k, d)$ | Metric | `fastmedoid_cpu` E2E / TD | `fastmedoid_cuda` E2E | `onebatch` E2E / Gap | `bandit_pam_pp_ref` [Ref] E2E / Gap | `pamae_ref` [Ref] E2E / Gap | `coreset_fasterpam` E2E / Gap | `sklearn_minibatch_kmeans_snap` E2E / Gap | `clara` E2E / Gap | `clarans` E2E / Gap |
|---|---|---:|---:|---|---|---|---|---|---|---|
| `gaussian_blobs` (`500,000, 20, 16`) | `euclidean` | 3.73s / 1,263,080.9 (+0.00%) | 3.93s | 14.81s (+0.68%) | 145.23s (+2.65%) | 3.09s (+5.84%) | 1.53s (+10.09%) | 2.79s (+0.00%) | 0.79s (+24.46%) | 23.44s (+13.60%) |
| `gaussian_blobs` (`1,000,000, 20, 16`) | `euclidean` | 8.77s / 2,516,866.6 (+0.00%) | 6.08s | 15.89s (+2.86%) | 297.46s (+1.94%) [partial(2/3)] | 6.60s (+6.63%) | 2.69s (+11.67%) | 5.17s (+0.00%) | 1.07s (+23.86%) | 38.22s (+15.23%) |
| `gaussian_blobs` (`1,000,000, 20, 16`) | `cosine` | 6.41s / 3,470.30 (+0.00%) | 6.43s | `ERR (0xC0000005)` | `TIMEOUT` | 12.07s (+13.95%) | 2.45s (+24.45%) | 4.50s (+0.01%) | 0.89s (+53.35%) | 33.15s (+33.46%) |
| `gaussian_blobs` (`1,000,000, 2000, 16`) | `euclidean` | 136.35s / 2,645,402.1 (+0.00%) | 106.53s | 79.56s (+301.77%) | `TIMEOUT` | 159.76s (+77.51%) | 135.49s (+324.78%) | 101.62s (+109.10%) | `OOM_GUARD` | `OOM_GUARD` |
| `covtype_1m` (`1,000,000, 20, 54`) | `euclidean` | 14.07s / 3,946,048.4 (+0.00%) | 10.84s | 11.18s (+0.73%) | 287.24s (+5.08%) | 11.99s (+4.15%) | 3.47s (+5.35%) | 1.91s (+6.45%) | 1.56s (+15.70%) | 30.38s (+6.28%) |
| `covtype_1m` (`1,000,000, 20, 54`) | `manhattan` | 19.99s / 8,946,472.9 (+0.00%) | 20.20s | 12.17s (+0.65%) | 284.06s (+4.00%) [partial(2/3)] | 11.71s (+3.32%) | 3.20s (+5.23%) | N/A (metric) | 2.08s (+19.26%) | 138.62s (+5.84%) |

**Note on `1m` / `large` Guardrails & External Failures**:
- All quadratic PAM baselines (`kmedoids_fasterpam_random`, `fast_pam1`) are skipped pre-flight (`OOM cap ($O(n^2)$)`).
- On `1M, k=2000`, `clara` and `clarans` hit the live `16.0 GiB` RSS `OOM_GUARD` and `bandit_pam_pp_ref [Reference]` hits the `300s` `TIMEOUT`.
- On `large` (`250k d=16`, `500k d=16`, `250k d=128`) and `1m` (`1M d=16`) with `metric="cosine"`, `onebatch==0.1.0` exited with native access violation `rc=3221225477` (`0xC0000005`); `--isolated` cleanly isolated and logged these runs.

### 2.4 Real-World Multi-Domain Suite (`benchmarks/results_realworld.json`, 7 Domains, 25 Cells / 2,354 Records)

Domains covered: **Domain 1** Vision Digits (`digits_200` exact ILP, `digits`, `mnist` `70k x 784`), **Domain 2** Vision Objects (`fashion_mnist` `70k x 784`), **Domain 3** Dense Text Embeddings (`text_embeddings_d256`, `text_embeddings_d512`), **Domain 4** Tabular ML (`vehicle`, `abalone`, `cal_housing`, `covtype` `581k x 54`), **Domain 5** Single-Cell RNA-seq (`scrna_seq`), **Domain 6** Geospatial High-$k$ (`geospatial_highk_k200` & `k2000`, `434,874 x 3`), and **Domain 7** Non-Euclidean Graph Shortest-Path (`graph_shortest_path`, A1) + Asymmetric KL/DTW (`asymmetric_kl_dtw`, `dtw_trajectory`, A3).

| Domain (`regime_tag`) | Dataset $(n, k, d)$ | Metric | `fastmedoid_cpu` E2E / TD (Gap) | `fastmedoid_cuda` E2E | `kmedoids_fasterpam_random` E2E / Gap | `onebatch` E2E / Gap | `bandit_pam_pp_ref` [Ref] E2E / Gap | `coreset_fasterpam` E2E / Gap | `faiss_kmeans_snap` E2E / Gap | `pamae_ref` [Ref] E2E / Gap | `clarans` E2E / Gap |
|---|---|---|---:|---:|---|---|---|---|---|---|---|
| `rw_exact_ilp` | `digits_200` (`200, 10, 64`) | `euclidean` | 0.006s / 1,226.20 (+0.037%) | 0.189s | 0.006s (+0.04%) | 0.376s (+0.00%) | 0.021s (+0.01%) | 0.370s (+7.76%) | 0.033s (+2.89%) | 0.418s (+0.00%) | 0.015s (+0.80%) |
| `rw_vision` | `digits` (`1,797, 10, 64`) | `euclidean` | 0.095s / 11,341.5 (+0.059%) | 0.100s | 0.192s (+0.07%) | 0.414s (+0.37%) | 0.319s (+0.96%) | 0.500s (+1.64%) | 0.041s (+2.00%) | 0.518s (+0.61%) | 0.101s (+2.86%) |
| `rw_vision` | `mnist` (`70,000, 10, 784`) | `euclidean` | 6.475s / 1,654,345.6 (+0.293%) | 4.996s | OOM cap ($O(n^2)$) | 4.801s (+0.00%) | 17.315s (+0.70%) | 2.559s (+1.66%) | 0.655s (+2.05%) | 9.906s (+1.89%) | 2.414s (+1.82%) |
| `rw_vision` | `mnist` (`70,000, 10, 784`) | `manhattan` | 17.446s / 15,766,020.9 (+0.138%) | 16.699s | OOM cap ($O(n^2)$) | 10.465s (+0.07%) | 18.887s (+0.25%) | 2.337s (+2.90%) | N/A (metric) | 9.095s (+2.05%) | `TIMEOUT` |
| `rw_vision` | `fashion_mnist` (`70,000, 10, 784`) | `euclidean` | 5.422s / 1,497,823.3 (+0.224%) | 4.607s | OOM cap ($O(n^2)$) | 4.731s (+0.04%) | 20.628s (+0.54%) | 2.530s (+2.88%) | 0.630s (+1.51%) | 9.430s (+2.59%) | 2.309s (+4.09%) |
| `rw_vision` | `fashion_mnist` (`70,000, 10, 784`) | `sqeuclidean` | 4.760s / 38,422,943.1 (+3.062%) | 2.119s | OOM cap ($O(n^2)$) | 9.288s (+0.15%) | 17.572s (+3.12%) | N/A (metric) | 0.575s (+1.47%) | 9.161s (+3.70%) | 2.384s (+7.95%) |
| `rw_embeddings` | `text_embeddings_d256` (`18,846, 20, 256`) | `cosine` | 1.169s / 12,708.6 (+0.170%) | 0.385s | OOM cap ($O(n^2)$) | 1.175s (+4.19%) | 5.858s (+0.54%) | N/A (metric) | 0.246s (+4.51%) | 1.410s (+3.16%) | 0.536s (+1.62%) |
| `rw_embeddings` | `text_embeddings_d256` (`18,846, 20, 256`) | `sqeuclidean` | 1.321s / 3,471.05 (+0.000%) | 0.431s | OOM cap ($O(n^2)$) | 1.349s (+0.77%) | 6.063s (+2.11%) | N/A (metric) | 0.172s (+1.23%) | 1.453s (+2.68%) | 0.585s (+0.60%) |
| `rw_embeddings` | `text_embeddings_d512` (`18,846, 20, 512`) | `cosine` | 1.593s / 14,055.2 (+0.000%) | 0.441s | OOM cap ($O(n^2)$) | 1.470s (+4.02%) | 6.688s (+0.71%) | N/A (metric) | 0.357s (+3.94%) | 2.049s (+2.51%) | 0.621s (+1.19%) |
| `rw_tabular` | `vehicle` (`846, 4, 18`) | `euclidean` | 0.031s / 2,246.17 (+0.000%) | 0.661s | 0.035s (+0.00%) | 0.384s (+0.03%) | 0.071s (+0.96%) | 0.428s (+2.14%) | 0.033s (+1.57%) | 0.516s (+0.08%) | 0.017s (+3.34%) |
| `rw_tabular` | `vehicle` (`846, 4, 18`) | `manhattan` | 0.038s / 7,313.86 (+0.046%) | 0.039s | 0.032s (+0.05%) | 0.456s (+0.05%) | 0.078s (+0.57%) | 0.454s (+1.97%) | N/A (metric) | 0.507s (+0.16%) | 0.025s (+1.97%) |
| `rw_tabular` | `abalone` (`4,177, 4, 8`) | `euclidean` | 0.352s / 5,368.40 (+0.018%) | 0.351s | 0.812s (+0.01%) | 0.481s (+0.04%) | 0.409s (+4.89%) | 0.419s (+0.71%) | 0.040s (+7.20%) | 0.426s (+0.26%) | 0.041s (+1.37%) |
| `rw_tabular` | `abalone` (`4,177, 4, 8`) | `manhattan` | 0.360s / 11,912.8 (+1.150%) | 0.422s | 0.785s (+0.36%) | 0.443s (+0.96%) | 0.293s (+4.27%) | 0.428s (+1.81%) | N/A (metric) | 0.423s (+0.62%) | 0.064s (+2.05%) |
| `rw_tabular` | `cal_housing` (`20,640, 10, 8`) | `euclidean` | 3.323s / 25,337.4 (+0.044%) | 3.430s | OOM cap ($O(n^2)$) | 0.976s (+0.37%) | 3.219s (+3.81%) | 0.422s (+3.59%) | 0.042s (+2.99%) | 0.489s (+2.35%) | 0.335s (+3.92%) |
| `rw_tabular` | `cal_housing` (`20,640, 10, 8`) | `manhattan` | 5.095s / 50,967.0 (+0.000%) | 5.528s | OOM cap ($O(n^2)$) | 1.416s (+0.35%) | 3.211s (+2.14%) | 0.470s (+2.85%) | N/A (metric) | 0.482s (+2.00%) | 0.621s (+3.04%) |
| `rw_tabular` | `covtype` (`581,012, 7, 54`) | `euclidean` | 7.113s / 3,158,092.8 (+0.224%) | 4.888s | OOM cap ($O(n^2)$) | 15.236s (+0.01%) | 62.803s (+1.25%) | 1.500s (+2.40%) | 0.400s (+5.16%) | 5.955s (+1.19%) | 16.552s (+2.03%) |
| `rw_tabular` | `covtype` (`581,012, 7, 54`) | `manhattan` | 11.031s / 6,956,327.5 (+0.104%) | 10.997s | OOM cap ($O(n^2)$) | 15.626s (+0.08%) | 61.606s (+0.70%) | 1.296s (+2.90%) | N/A (metric) | 6.108s (+2.61%) | 75.530s (+3.20%) |
| `rw_scrna` | `scrna_seq` (`2,700, 10, 128`) | `euclidean` | 0.245s / 32,398.6 (+0.000%) | 0.116s | 0.687s (+0.00%) | 0.422s (+0.95%) | 0.402s (+0.35%) | 0.465s (+3.35%) | 0.056s (+0.71%) | 0.666s (+1.31%) | 0.124s (+0.78%) |
| `rw_scrna` | `scrna_seq` (`2,700, 10, 128`) | `cosine` | 0.117s / 1,858.77 (+0.000%) | 0.102s | 0.324s (+0.00%) | 0.496s (+0.64%) | 0.570s (+0.64%) | N/A (metric) | 0.067s (+1.10%) | 0.577s (+1.23%) | 0.139s (+1.54%) |
| `rw_geospatial` | `geospatial_highk_k200` (`434,874, 200, 3`) | `euclidean` | 81.521s / 77,009.2 (+1.071%) | 83.579s | OOM cap ($O(n^2)$) | 18.731s (+2.99%) | `TIMEOUT` | 4.946s (+13.30%) | 2.114s (+2.55%) | 4.729s (+6.88%) | 50.728s (+4.88%) |
| `rw_geospatial` | `geospatial_highk_k200` (`434,874, 200, 3`) | `manhattan` | 95.593s / 112,406.0 (+0.000%) | 95.188s | OOM cap ($O(n^2)$) | 15.418s (+1.71%) | `TIMEOUT` | 3.683s (+12.13%) | N/A (metric) | 4.270s (+5.95%) | 55.847s (+3.10%) |
| `rw_geospatial` | `geospatial_highk_k2000` (`434,874, 2000, 3`) | `euclidean` | 29.332s / 27,260.0 (+0.000%) | 29.558s | OOM cap ($O(n^2)$) | 38.823s (+41.57%) | `TIMEOUT` | 23.323s (+41.22%) | 37.515s (+3.85%) | 41.999s (+8.18%) | `TIMEOUT` |
| `rw_graph` | `graph_shortest_path` (`2,000, 10, 2000`) | `precomputed` | 0.325s / 28,584.0 (+0.483%) | 0.325s | 0.069s (+0.17%) | 0.439s (+0.24%) | 0.319s (+3.18%) | N/A (metric) | N/A (metric) | 0.439s (+1.71%) | 0.105s (+7.40%) |
| `rw_asym` | `asymmetric_kl_dtw` (`1,000, 10, 1000`) | `precomputed` | 0.028s / 673.42 (+0.025%) | 0.028s | 0.024s (+0.00%) | 0.399s (+35.23%) | 0.127s (+0.08%) | N/A (metric) | N/A (metric) | 0.429s (+3.00%) | 0.038s (+5.78%) |
| `rw_asym` | `dtw_trajectory` (`600, 8, 600`) | `precomputed` | 0.017s / 2,897.82 (+0.203%) | 0.022s | 0.015s (+0.20%) | 0.362s (+0.12%) | 0.072s (+0.41%) | N/A (metric) | N/A (metric) | 0.580s (+0.08%) | 0.014s (+2.24%) |

**Exact HiGHS ILP Ground-Truth Check (`digits_200`, `n=200, k=10, d=64`)**: `highs_ilp` solves global `OPT_10 = 1,225.7449` in `5.595s`. `fastmedoid_cpu`/`cuda` achieve **`1,226.2023` (`0.037%` optimality gap)** in `0.0056s` (`999x` faster than `highs_ilp`), closely matching `kmedoids_fasterpam_random` (`0.041%`), `OneBatchPAM` (`0.003%`), and `pamae_ref [Reference]` (`0.003%`), while beating `faiss_kmeans_snap` (`2.886%`), `sklearn_kmeans_snap` (`2.151%`), `clara` (`4.573%`), and `coreset_fasterpam` (`7.759%`).

### 2.5 Dedicated Single-Thread (`1T`) Algorithmic-Efficiency Slice (`benchmarks/results_1t.json`, 6 Cells / 162 Records, 3 Seeds)

All solvers pinned to `threads = 1` (`RAYON_NUM_THREADS=1`, `OMP_NUM_THREADS=1`) to isolate algorithmic efficiency from multi-core parallelism.

| Workload (`regime_tag`) | $(n, k, d)$ | Metric | `fastmedoid_cpu` (`1T`) E2E / TD (Gap) | `fastmedoid_v2_python` (`1T`) E2E / Gap (vs v3) | `kmedoids_fasterpam_random` (`1T`) E2E / Gap | `onebatch` (`1T`) E2E / Gap | `bandit_pam_pp_ref` [Ref] (`1T`) E2E / Gap | `sklearn_kmeans_snap` (`1T`) E2E / Gap | `clara` / `clarans` Gap |
|---|---|---|---:|---:|---|---|---|---|---|
| `gaussian_blobs` (`1t_regime1_trishell`) | `5,000, 20, 16` | `euclidean` | 0.210s / 13,398.2 (+0.000%) | 0.934s (+0.000%, 4.44x) | 0.851s (+0.00%) | 0.673s (+0.87%) | 1.590s (+1.37%) | 0.738s (+0.00%) | +16.17% / +7.58% |
| `gaussian_blobs` (`1t_regime2_dualbridge`) | `25,000, 20, 32` | `euclidean` | 6.290s / 98,521.6 (+0.000%) | 21.436s (+0.000%, 3.41x) | OOM cap ($O(n^2)$) | 1.252s (+2.60%) | 10.219s (+0.75%) | 1.132s (+0.00%) | +15.34% / +9.04% |
| `gaussian_blobs` (`1t_regime3_highk`) | `25,000, 500, 16` | `euclidean` | 0.732s / 68,157.4 (+0.000%) | 2.569s (+0.000%, 3.51x) | OOM cap ($O(n^2)$) | 2.294s (+35.21%) | `TIMEOUT` | 2.548s (+0.96%) | +96.98% / +19.12% |
| `mnist_10k` (`1t_rw_mnist`) | `10,000, 10, 784` | `euclidean` | 26.138s / 235,302.4 (+0.062%) | 37.483s (+0.086%, 1.43x) | OOM cap ($O(n^2)$) | 1.352s (+0.55%) | 5.756s (+0.66%) | 1.982s (+1.53%) | +5.85% / +1.59% |
| `text_embeddings_10k_d256` (`1t_rw_embeddings`) | `10,000, 20, 256` | `cosine` | 6.061s / 6,651.32 (+0.086%) | 10.580s (+0.000%, 1.75x) | OOM cap ($O(n^2)$) | 1.039s (+5.93%) | 4.174s (+1.80%) | 1.357s (+6.67%) | +9.60% / +2.73% |
| `covtype_25k` (`1t_rw_covtype`) | `25,000, 7, 54` | `euclidean` | 0.798s / 136,412.3 (+0.125%) | 5.176s (+0.061%, 6.48x) | OOM cap ($O(n^2)$) | 1.338s (+0.05%) | 3.305s (+1.16%) | 0.905s (+2.69%) | +10.29% / +1.89% |

---

## 3. Streamlined 4-Pillar Ablations (`benchmarks/results_ablations.json`, 68/68 OK, 3 Seeds)

Every ablation variant (`A1`–`A6`) ran **3 repeats** at `threads = 8` (`benchmarks/results_ablations.json`, `68/68` `status == "ok"`, `bad_diff = 0`).

### 3.1 `A1`: Pillar 1 — `TriShell`, Anchor-Net, Eager Bailout & $p=2$ Cosine Lift

| Dataset $(n, k, d)$ | Metric | Variant | Mean TD ± std | Mean Time ± std | Mean Evals | $\Delta$ TD vs Full | Speedup vs Full | Regime |
|---|---|---|---:|---:|---:|---:|---:|---|
| `gaussian_blobs` (`10,000, 20, 16`) | `euclidean` | `A1_full` | 26,484.2024 ± 119.5920 | 0.3182 ± 0.2963s | 114,396,030 | +0.0000% | 1.000x | `regime1_trishell_eager_fallback` |
| `gaussian_blobs` (`10,000, 20, 16`) | `euclidean` | `A1_no_trishell` | 26,484.2024 ± 119.5920 | 0.8597 ± 0.1172s | 250,470,319 | +0.0000% | 0.370x | `regime1_batched_faster_pam` |
| `gaussian_blobs` (`10,000, 20, 16`) | `euclidean` | `A1_no_anchor_net` | 26,484.2024 ± 119.5920 | 0.4712 ± 0.3020s | 114,396,030 | +0.0000% | 0.675x | `regime1_trishell_eager_fallback` |
| `gaussian_blobs` (`10,000, 20, 16`) | `euclidean` | `A1_no_eager` | 26,484.2024 ± 119.5920 | 0.9479 ± 0.0209s | 140,490,405 | +0.0000% | 0.336x | `regime1_trishell_fast_pam1` |
| `gaussian_blobs` (`10,000, 20, 16`) | `euclidean` | `A1_no_p2_lift` | 26,484.2024 ± 119.5920 | 0.3954 ± 0.3433s | 114,396,030 | +0.0000% | 0.805x | `regime1_trishell_eager_fallback` |
| `gaussian_blobs` (`10,000, 20, 16`) | `cosine` | `A1_full` | 38.3091 ± 4.8965 | 0.4184 ± 0.0207s | 17,982,500 | +0.0000% | 1.000x | `regime1_trishell_fast_pam1` |
| `gaussian_blobs` (`10,000, 20, 16`) | `cosine` | `A1_no_trishell` | 38.3091 ± 4.8965 | 0.7109 ± 0.0103s | 229,162,395 | +0.0000% | 0.589x | `regime1_batched_faster_pam` |
| `gaussian_blobs` (`10,000, 20, 16`) | `cosine` | `A1_no_anchor_net` | 38.3091 ± 4.8965 | 0.3723 ± 0.0630s | 17,982,500 | +0.0000% | 1.124x | `regime1_trishell_fast_pam1` |
| `gaussian_blobs` (`10,000, 20, 16`) | `cosine` | `A1_no_eager` | 38.3091 ± 4.8965 | 1.0860 ± 0.1127s | 102,453,066 | +0.0000% | 0.385x | `regime1_trishell_fast_pam1` |
| `gaussian_blobs` (`10,000, 20, 16`) | `cosine` | `A1_no_p2_lift` | 38.3091 ± 4.8965 | 0.5223 ± 0.0442s | 229,162,395 | +0.0000% | 0.801x | `regime1_batched_faster_pam` |
| `gaussian_blobs` (`5,000, 20, 16`) | `manhattan` | `A1_full` | 43,420.1758 ± 35.1464 | 0.0914 ± 0.0069s | 4,897,029 | +0.0000% | 1.000x | `regime1_trishell_fast_pam1` |
| `gaussian_blobs` (`5,000, 20, 16`) | `manhattan` | `A1_no_trishell` | 43,420.1758 ± 35.1464 | 0.2313 ± 0.0298s | 68,005,142 | +0.0000% | 0.395x | `regime1_batched_faster_pam` |
| `gaussian_blobs` (`5,000, 20, 16`) | `manhattan` | `A1_no_anchor_net` | 43,420.1758 ± 35.1464 | 0.1877 ± 0.0113s | 4,897,029 | +0.0000% | 0.487x | `regime1_trishell_fast_pam1` |
| `gaussian_blobs` (`5,000, 20, 16`) | `manhattan` | `A1_no_eager` | 43,420.1758 ± 35.1464 | 0.4101 ± 0.0364s | 27,891,617 | +0.0000% | 0.223x | `regime1_trishell_fast_pam1` |
| `gaussian_blobs` (`5,000, 20, 16`) | `manhattan` | `A1_no_p2_lift` | 43,420.1758 ± 35.1464 | 0.0768 ± 0.0075s | 4,897,029 | +0.0000% | 1.190x | `regime1_trishell_fast_pam1` |

### 3.2 `A2`: Pillar 2 — `CV-Bandit++` Variance Reduction & Pre-Pruning

| Dataset $(n, k, d)$ | Metric | Variant | Mean TD ± std | Mean Time ± std | Mean Evals | $\Delta$ TD vs Full | Speedup vs Full | Guarantee Tier |
|---|---|---|---:|---:|---:|---:|---:|---|
| `gaussian_blobs` (`50,000, 20, 32`) | `euclidean` | `A2_full` | 195,837.3180 ± 120.1315 | 0.2901 ± 0.0081s | 41,440,173 | +0.0000% | 1.000x | `budget_bounded` |
| `gaussian_blobs` (`50,000, 20, 32`) | `euclidean` | `A2_no_cv_bandit` | 195,837.3180 ± 120.1315 | 0.2207 ± 0.0093s | 11,250,573 | +0.0000% | 1.314x | `budget_bounded` |
| `gaussian_blobs` (`50,000, 20, 32`) | `euclidean` | `A2_no_t0_prune` | 195,837.3180 ± 120.1315 | 0.2877 ± 0.0040s | 40,440,573 | +0.0000% | 1.008x | `budget_bounded` |
| `gaussian_blobs` (`50,000, 20, 32`) | `euclidean` | `A2_no_control_variate` | 195,837.3180 ± 120.1315 | 0.2863 ± 0.0045s | 41,440,173 | +0.0000% | 1.013x | `budget_bounded` |
| `gaussian_blobs` (`50,000, 20, 32`) | `euclidean` | `A2_no_d2_ht` | 195,837.3180 ± 120.1315 | 0.2859 ± 0.0085s | 41,440,173 | +0.0000% | 1.015x | `budget_bounded` |
| `gaussian_blobs` (`50,000, 20, 32`) | `euclidean` | `A2_no_adaptive_cont` | 195,837.3180 ± 120.1315 | 0.3868 ± 0.0696s | 41,440,173 | +0.0000% | 0.750x | `budget_bounded` |

### 3.3 `A3`: Pillar 3 — `DualBridge` & Two-Tier Guarantee Contract (`auto` vs. `certified=True`)

| Dataset $(n, k, d)$ | Variant | Mean TD ± std | Mean Time ± std | Mean Evals | $\Delta$ TD | Speedup | Tier | Dual LB | Duality Gap | Coreset $m / m_{\text{cert}}$ | Cert / Bip-$X$ / Dual-$X$ (`pool`) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `gaussian_blobs` (`50,000, 20, 64`) | `A3_auto_full` | 292,719.9738 ± 567.1220 | 0.5104 ± 0.0142s | 41,511,192 | +0.0000% | 1.000x | `budget_bounded` | 599.30 | 292,572.06 | 1,012 / 294,242,644 | N / N / N (`W`) |
| `gaussian_blobs` (`50,000, 20, 64`) | `A3_no_dual_bridge` | 292,719.9738 ± 567.1220 | 0.6667 ± 0.0352s | 52,076,892 | +0.0000% | 0.766x | `budget_bounded` | - | - | 8,748 / 294,242,644 | N / N / N (`None`) |
| `gaussian_blobs` (`50,000, 20, 64`) | `A3_no_bipartite_pam` | 292,719.9738 ± 567.1220 | 0.4793 ± 0.0190s | 41,511,192 | +0.0000% | 1.065x | `budget_bounded` | 599.30 | 292,572.06 | 1,012 / 294,242,644 | N / N / N (`W`) |
| `gaussian_blobs` (`50,000, 20, 64`) | `A3_no_boosted_seeding` | 292,719.9738 ± 567.1220 | 0.4213 ± 0.0100s | 39,586,281 | +0.0000% | 1.212x | `budget_bounded` | 608.65 | 292,562.71 | 1,011 / 294,242,644 | N / N / N (`W`) |
| `gaussian_blobs` (`5,000, 10, 64`) | `A3_auto_full` | 29,638.3912 ± 141.3526 | 0.2847 ± 0.0448s | 10,582,291 | +0.0000% | 1.000x | `budget_bounded` | 652.85 | 29,013.99 | 928 / 51,598,879 | N / Y / Y (`X`) |
| `gaussian_blobs` (`5,000, 10, 64`) | `A3_certified_full` | 29,638.3912 ± 141.3526 | 3.4668 ± 1.7161s | 453,581,730 | +0.0000% | 0.082x | `certified` | 29,641.32 | 25.52 | 5,000 / 51,598,879 | Y / Y / Y (`X`) |
| `gaussian_blobs` (`5,000, 10, 64`) | `A3_no_dual_bridge` | 29,638.3912 ± 141.3526 | 0.1270 ± 0.0099s | 6,669,335 | +0.0000% | 2.243x | `budget_bounded` | - | - | 1,971 / 51,598,879 | N / Y / N (`None`) |
| `gaussian_blobs` (`5,000, 10, 64`) | `A3_no_bipartite_pam` | 29,638.3912 ± 141.3526 | 0.1379 ± 0.0066s | 9,376,270 | +0.0000% | 2.064x | `budget_bounded` | 650.45 | 29,016.39 | 928 / 51,598,879 | N / N / Y (`X`) |
| `gaussian_blobs` (`5,000, 10, 64`) | `A3_no_boosted_seeding` | 29,638.3912 ± 141.3526 | 0.1735 ± 0.0108s | 10,231,758 | +0.0000% | 1.641x | `budget_bounded` | 653.22 | 29,013.63 | 931 / 51,598,879 | N / Y / Y (`X`) |
| `bimodal_70_30_outliers` (`5,000, 10, 32`) | `A3_auto_full` | 11,905.2603 ± 26.5282 | 0.2582 ± 0.0325s | 29,410,810 | +0.0000% | 1.000x | `budget_bounded` | 219.97 | 11,701.55 | 892 / 51,598,879 | N / Y / Y (`X`) |
| `bimodal_70_30_outliers` (`5,000, 10, 32`) | `A3_certified_full` | 11,900.2680 ± 25.3815 | 4.8906 ± 0.1449s | 1,081,983,931 | -0.0419% | 0.053x | `certified` | 11,606.47 | 309.21 | 5,000 / 51,598,879 | Y / Y / Y (`X`) |
| `bimodal_70_30_outliers` (`5,000, 10, 32`) | `A3_no_dual_bridge` | 11,901.2278 ± 25.0679 | 0.2275 ± 0.0293s | 40,951,784 | -0.0339% | 1.135x | `budget_bounded` | - | - | 1,808 / 51,598,879 | N / Y / N (`None`) |
| `bimodal_70_30_outliers` (`5,000, 10, 32`) | `A3_no_bipartite_pam` | 11,902.4350 ± 23.3912 | 0.1456 ± 0.0068s | 18,557,672 | -0.0237% | 1.773x | `budget_bounded` | 241.88 | 11,675.37 | 892 / 51,598,879 | N / N / Y (`X`) |
| `bimodal_70_30_outliers` (`5,000, 10, 32`) | `A3_no_boosted_seeding` | 11,917.3964 ± 39.8500 | 0.2351 ± 0.0383s | 28,829,647 | +0.1019% | 1.098x | `budget_bounded` | 206.78 | 11,755.81 | 846 / 51,598,879 | N / Y / Y (`X`) |

- **Contract Verification**: At `n=5,000, epsilon=0.05`, Theorem 6's sample bound is $m_{\text{cert}} = 51,598,879 > n$. Under `auto`, `DualBridge` caps the coreset at $m \approx 892\text{–}928$ (`guarantee_tier="budget_bounded"`), completing in `0.258s–0.285s` with loose dual lower bounds (`dlb = 220–653`). Setting `certified=True` enforces $m = n = 5,000$, full-$(W, X)$ Bipartite PAM, and full-$X$ dual upgrade (`is_certified_coreset=True`, `certificate_pool="X"`), tightening the duality gap to **`25.52` (`<0.09%`)** on `gaussian_blobs` and **`309.21` (`~2.6%`)** on `bimodal_70_30_outliers` (improving TD by `-0.0419%`).

### 3.4 `A4`: Pillar 3b — `Stage C` Snapping & High-$d$ $L_\infty$ Branch-and-Bound

| Dataset $(n, k, d)$ | Metric | Variant | Mean TD ± std | Mean Time ± std | Mean Evals | $\Delta$ TD vs Full | Speedup vs Full |
|---|---|---|---:|---:|---:|---:|---:|
| `gaussian_blobs` (`25,000, 20, 128`) | `chebyshev` | `A4_full` | 53,809.9951 ± 66.2124 | 2.0059 ± 0.2252s | 48,332,363 | +0.0000% | 1.000x |
| `gaussian_blobs` (`25,000, 20, 128`) | `chebyshev` | `A4_no_snapping` | 54,492.6882 ± 275.7043 | 2.2643 ± 0.9060s | 114,228,490 | +1.2687% | 0.886x |
| `gaussian_blobs` (`25,000, 20, 128`) | `chebyshev` | `A4_snap_top_r_1` | 53,809.9951 ± 66.2124 | 2.2826 ± 0.0871s | 48,332,363 | +0.0000% | 0.879x |
| `gaussian_blobs` (`25,000, 20, 128`) | `chebyshev` | `A4_snap_top_r_16` | 53,809.9951 ± 66.2124 | 1.8535 ± 0.1645s | 48,332,363 | +0.0000% | 1.082x |
| `gaussian_blobs` (`25,000, 20, 128`) | `chebyshev` | `A4_no_linf_bnb` | 53,809.9951 ± 66.2124 | 6.2873 ± 0.3557s | 48,332,363 | +0.0000% | 0.319x |
| `gaussian_blobs` (`50,000, 20, 16`) | `euclidean` | `A4_full` | 128,928.3969 ± 343.3110 | 0.2463 ± 0.0101s | 40,747,121 | +0.0000% | 1.000x |
| `gaussian_blobs` (`50,000, 20, 16`) | `euclidean` | `A4_no_snapping` | 136,193.0549 ± 1,181.7730 | 0.4990 ± 0.0541s | 172,120,607 | +5.6346% | 0.494x |
| `gaussian_blobs` (`50,000, 20, 16`) | `euclidean` | `A4_snap_top_r_1` | 128,928.3969 ± 343.3110 | 0.2901 ± 0.0079s | 40,402,954 | +0.0000% | 0.849x |
| `gaussian_blobs` (`50,000, 20, 16`) | `euclidean` | `A4_snap_top_r_16` | 128,928.3969 ± 343.3110 | 0.2864 ± 0.0110s | 41,142,121 | +0.0000% | 0.860x |
| `gaussian_blobs` (`50,000, 20, 16`) | `euclidean` | `A4_no_linf_bnb` | 128,928.3969 ± 343.3110 | 0.2560 ± 0.0184s | 40,747,121 | +0.0000% | 0.962x |

### 3.5 `A5`: Pillar 4 — `SplitMerge-HighK` & Theorem-8 Trap Escape

| Dataset $(n, k, d)$ | Variant | Mean TD ± std | Mean Time ± std | Mean Evals | $\Delta$ TD vs Full | Speedup vs Full | Regime |
|---|---|---:|---:|---:|---:|---:|---|
| `high_k_blobs` (`25,000, 250, 16`) | `A5_full` | 67,654.2243 ± 17.9329 | 0.2646 ± 0.0139s | 33,701,652 | +0.0000% | 1.000x | `regime3_high_k` |
| `high_k_blobs` (`25,000, 250, 16`) | `A5_no_high_k` | 67,654.2243 ± 17.9329 | 5.4217 ± 0.0420s | 3,180,401,069 | +0.0000% | 0.049x | `regime1_trishell_eager_fallback` |
| `high_k_blobs` (`25,000, 250, 16`) | `A5_no_knn_swap` | 67,654.2243 ± 17.9329 | 0.1436 ± 0.0128s | 29,381,715 | +0.0000% | 1.843x | `regime3_high_k` |
| `high_k_blobs` (`25,000, 250, 16`) | `A5_no_teleport` | 67,654.2243 ± 17.9329 | 0.1933 ± 0.0069s | 33,701,652 | +0.0000% | 1.369x | `regime3_high_k` |
| `high_k_blobs` (`25,000, 250, 16`) | `A5_no_trap_escape` | 67,654.2243 ± 17.9329 | 0.1980 ± 0.0114s | 33,701,652 | +0.0000% | 1.336x | `regime3_high_k` |
| `arya_1swap_trap` (`4,960, 10, 2`) | `A5_full` | 13,252.7206 ± 0.0085 | 0.0874 ± 0.0209s | 18,018,642 | +0.0000% | 1.000x | `regime1_batched_faster_pam` |
| `arya_1swap_trap` (`4,960, 10, 2`) | `A5_no_trap_escape` | 14,679.5031 ± 504.4390 | 0.0378 ± 0.0051s | 8,613,834 | +10.7660% | 2.313x | `regime1_batched_faster_pam` |

### 3.6 `A6`: Higham Precision Tiers (`auto` vs. `f64` vs. `f32_centered` vs. `f32_uncentered` on CPU & CUDA)

| Dataset $(n, k, d)$ | Metric | Variant | Device | Mean TD ± std | Mean Time ± std | Mean Evals | $\Delta$ TD vs `auto` | Speedup vs CPU `auto` |
|---|---|---|---|---:|---:|---:|---:|---:|
| `shifted_1e5` (`25,000, 20, 128`) | `euclidean` | `A6_auto` | `cpu` | 216,916.3544 ± 105.5805 | 0.4907 ± 0.0383s | 47,825,166 | +0.0000% | 1.000x |
| `shifted_1e5` (`25,000, 20, 128`) | `euclidean` | `A6_f64` | `cpu` | 216,916.3544 ± 105.5805 | 0.6424 ± 0.0297s | 47,491,833 | +0.0000% | 0.764x |
| `shifted_1e5` (`25,000, 20, 128`) | `euclidean` | `A6_f32_centered` | `cpu` | 216,916.3544 ± 105.5805 | 0.5606 ± 0.0197s | 47,825,166 | +0.0000% | 0.875x |
| `shifted_1e5` (`25,000, 20, 128`) | `euclidean` | `A6_f32_uncentered` | `cpu` | 895,990.2303 ± 439,566.1394 | 1.2336 ± 0.3825s | 223,608,503 | +313.0579% | 0.398x |
| `shifted_1e5` (`25,000, 20, 128`) | `euclidean` | `A6_cuda_auto` | `cuda` | 216,916.3544 ± 105.5805 | 0.4946 ± 0.1271s | 49,173,096 | +0.0000% | 0.992x |
| `shifted_1e5` (`25,000, 20, 128`) | `euclidean` | `A6_cuda_f64` | `cuda` | 216,916.3544 ± 105.5805 | 0.3521 ± 0.0612s | 48,839,762 | +0.0000% | 1.393x |
| `shifted_1e5` (`25,000, 20, 128`) | `euclidean` | `A6_cuda_f32_centered` | `cuda` | 216,916.3544 ± 105.5805 | 0.3439 ± 0.0125s | 49,173,096 | +0.0000% | 1.427x |
| `shifted_1e5` (`25,000, 20, 128`) | `euclidean` | `A6_cuda_f32_uncentered` | `cuda` | 349,959.4017 ± 6,849.2602 | 0.6141 ± 0.0434s | 282,204,880 | +61.3338% | 0.799x |
| `small_angle_cosine` (`10,000, 10, 128`) | `cosine` | `A6_auto` | `cpu` | 6.5081 ± 0.0246 | 0.2869 ± 0.0203s | 20,179,599 | +0.0000% | 1.000x |
| `small_angle_cosine` (`10,000, 10, 128`) | `cosine` | `A6_f64` | `cpu` | 6.5081 ± 0.0246 | 0.3608 ± 0.0353s | 20,179,599 | +0.0000% | 0.795x |
| `small_angle_cosine` (`10,000, 10, 128`) | `cosine` | `A6_f32_centered` | `cpu` | 6.5081 ± 0.0246 | 0.4427 ± 0.0324s | 20,179,599 | +0.0000% | 0.648x |
| `small_angle_cosine` (`10,000, 10, 128`) | `cosine` | `A6_f32_uncentered` | `cpu` | 6.5081 ± 0.0246 | 0.3241 ± 0.0204s | 20,179,599 | +0.0000% | 0.885x |
| `small_angle_cosine` (`10,000, 10, 128`) | `cosine` | `A6_cuda_auto` | `cuda` | 6.5081 ± 0.0246 | 0.4382 ± 0.1004s | 36,802,956 | +0.0000% | 0.655x |
| `small_angle_cosine` (`10,000, 10, 128`) | `cosine` | `A6_cuda_f64` | `cuda` | 6.5081 ± 0.0246 | 0.3456 ± 0.0508s | 36,856,388 | +0.0000% | 0.830x |
| `small_angle_cosine` (`10,000, 10, 128`) | `cosine` | `A6_cuda_f32_centered` | `cuda` | 6.5081 ± 0.0246 | 0.3013 ± 0.0143s | 36,802,956 | +0.0000% | 0.952x |
| `small_angle_cosine` (`10,000, 10, 128`) | `cosine` | `A6_cuda_f32_uncentered` | `cuda` | 6.5081 ± 0.0246 | 0.3267 ± 0.0178s | 36,971,176 | +0.0000% | 0.878x |

**Precision Verdict**: On `shifted_1e5` ($X + 10^5$, condition stress), CPU and CUDA `auto`, `f64`, and `f32_centered` match identically at **`216,916.3544 ± 105.5805`** (`+0.0000%` TD delta; CUDA `f32_centered` `0.3439s`, CPU `auto` `0.4907s` vs CPU `f64` `0.6424s`), whereas naive `f32_uncentered` suffers catastrophic cancellation (**`+313.0579%`** error on CPU, **`+61.3338%`** on CUDA). On `small_angle_cosine`, all 8 CPU/CUDA tiers agree exactly at **`6.5081 ± 0.0246`**.

---

## 4. Empirical Log-Log Scaling Verification (`benchmarks/results_ablations_scaling.csv` & `benchmarks/results_scaling.json`)

### 4.1 Pure-Regime Log-Log OLS Exponents (`benchmarks/results_ablations_scaling.csv`, 33/33 OK)

Ordinary Least Squares (OLS) fits $\log(T) = \alpha_{\text{time}} \log(x) + c$ and $\log(\text{evals}) = \alpha_{\text{evals}} \log(x) + c'$ verify Theorems 3, 6, 14, 16, and H1–H5:

| Track | Device | Theorem Reference | Axis & Range | $\alpha_{\text{time}}$ | $\alpha_{\text{evals}}$ | $R^2_{\text{time}}$ | Endpoint Mean Time |
|---|---|---|---|---:|---:|---:|---:|
| `n_scaling_trishell` | `cpu` | Theorem 3 (TriShell) | `n = 5,000 .. 25,000` | **1.4191** | **1.8178** | 0.9896 | `0.961s` |
| `n_scaling_regime2` | `cpu` | Theorems 6 & H1-H4 (DualBridge + CV-Bandit++) | `n = 10,000 .. 1,000,000` | **0.7246** | **0.7602** | 0.9689 | `7.442s` |
| `n_scaling_regime2` | `cuda` | Theorems 6 & H1-H4 (DualBridge + CV-Bandit++) | `n = 10,000 .. 1,000,000` | **0.6844** | **0.6714** | 0.9168 | `8.059s` |
| `k_scaling_high_k` | `cpu` | Theorem 16 (SplitMerge-HighK) | `k = 250 .. 5,000` | **0.8366** | **0.9303** | 0.9355 | `5.570s` |
| `d_scaling_high_d` | `cpu` | Theorems 14 & H5 (Higham GEMM & GPU Crossover) | `d = 16 .. 1,024` | **0.6192** | **-0.0053** | 0.8837 | `3.834s` |
| `d_scaling_high_d` | `cuda` | Theorems 14 & H5 (Higham GEMM & GPU Crossover) | `d = 16 .. 1,024` | **0.4157** | **-0.0016** | 0.8675 | `1.817s` |

| Track | Device | $(n, k, d)$ | Dtype | Mean Time ± std | Mean Evals | Mean TD | Regime |
|---|---|---:|---|---:|---:|---:|---|
| `n_scaling_trishell` | `cpu` | `5,000, 20, 16` | `float64` | 0.0947 ± 0.0293s | 24,978,650 | 13,398.18 | `regime1_trishell_fast_pam1` |
| `n_scaling_trishell` | `cpu` | `10,000, 20, 16` | `float64` | 0.3150 ± 0.2427s | 114,396,030 | 26,484.20 | `regime1_trishell_eager_fallback` |
| `n_scaling_trishell` | `cpu` | `15,000, 20, 16` | `float64` | 0.4675 ± 0.3384s | 201,268,227 | 39,364.65 | `regime1_trishell_fast_pam1` |
| `n_scaling_trishell` | `cpu` | `25,000, 20, 16` | `float64` | 0.9611 ± 0.7848s | 477,447,584 | 65,298.93 | `regime1_trishell_fast_pam1` |
| `n_scaling_regime2` | `cpu` | `10,000, 20, 64` | `float64` | 0.2605 ± 0.0134s | 21,024,786 | 59,567.26 | `regime2_dualbridge_cv_bandit` |
| `n_scaling_regime2` | `cpu` | `25,000, 20, 64` | `float64` | 0.3924 ± 0.0121s | 48,986,446 | 147,406.23 | `regime2_dualbridge_cv_bandit` |
| `n_scaling_regime2` | `cpu` | `100,000, 20, 64` | `float64` | 0.7892 ± 0.0179s | 82,313,998 | 582,909.77 | `regime2_dualbridge_cv_bandit` |
| `n_scaling_regime2` | `cpu` | `250,000, 20, 64` | `float32` | 1.7539 ± 0.0314s | 201,933,914 | 1,440,476.39 | `regime2_dualbridge_cv_bandit` |
| `n_scaling_regime2` | `cpu` | `500,000, 20, 64` | `float32` | 3.7703 ± 0.1591s | 404,988,751 | 2,866,481.67 | `regime2_dualbridge_cv_bandit` |
| `n_scaling_regime2` | `cpu` | `1,000,000, 20, 64` | `float32` | 7.4424 ± 0.0238s | 810,173,958 | 5,693,040.79 | `regime2_dualbridge_cv_bandit` |
| `n_scaling_regime2` | `cuda` | `10,000, 20, 64` | `float64` | 0.3853 ± 0.0287s | 40,237,569 | 59,567.26 | `regime2_dualbridge_cv_bandit` |
| `n_scaling_regime2` | `cuda` | `25,000, 20, 64` | `float64` | 0.3276 ± 0.0367s | 50,305,628 | 147,406.23 | `regime2_dualbridge_cv_bandit` |
| `n_scaling_regime2` | `cuda` | `100,000, 20, 64` | `float64` | 0.7776 ± 0.0536s | 87,705,679 | 582,909.77 | `regime2_dualbridge_cv_bandit` |
| `n_scaling_regime2` | `cuda` | `250,000, 20, 64` | `float32` | 1.7144 ± 0.0538s | 215,433,926 | 1,440,476.39 | `regime2_dualbridge_cv_bandit` |
| `n_scaling_regime2` | `cuda` | `500,000, 20, 64` | `float32` | 3.5220 ± 0.2356s | 431,622,099 | 2,866,481.67 | `regime2_dualbridge_cv_bandit` |
| `n_scaling_regime2` | `cuda` | `1,000,000, 20, 64` | `float32` | 8.0591 ± 2.0363s | 864,440,637 | 5,693,040.79 | `regime2_dualbridge_cv_bandit` |
| `k_scaling_high_k` | `cpu` | `25,000, 250, 16` | `float64` | 0.5568 ± 0.1267s | 33,701,652 | 67,654.22 | `regime3_high_k` |
| `k_scaling_high_k` | `cpu` | `25,000, 500, 16` | `float64` | 0.5324 ± 0.0114s | 56,650,372 | 68,157.40 | `regime3_high_k` |
| `k_scaling_high_k` | `cpu` | `25,000, 1000, 16` | `float64` | 1.0288 ± 0.0446s | 123,915,353 | 68,140.43 | `regime3_high_k` |
| `k_scaling_high_k` | `cpu` | `25,000, 2000, 16` | `float64` | 2.4498 ± 0.2279s | 234,178,575 | 66,876.09 | `regime3_high_k` |
| `k_scaling_high_k` | `cpu` | `25,000, 5000, 16` | `float64` | 5.5702 ± 0.2581s | 514,981,125 | 61,094.99 | `regime3_high_k` |
| `d_scaling_high_d` | `cpu` | `25,000, 20, 16` | `float64` | 0.2497 ± 0.0325s | 48,740,319 | 65,298.93 | `regime2_dualbridge_cv_bandit` |
| `d_scaling_high_d` | `cpu` | `25,000, 20, 64` | `float64` | 0.4006 ± 0.0069s | 48,986,446 | 147,406.23 | `regime2_dualbridge_cv_bandit` |
| `d_scaling_high_d` | `cpu` | `25,000, 20, 128` | `float64` | 0.5008 ± 0.0094s | 47,825,166 | 216,916.35 | `regime2_dualbridge_cv_bandit` |
| `d_scaling_high_d` | `cpu` | `25,000, 20, 256` | `float64` | 0.6827 ± 0.0193s | 49,135,820 | 315,738.07 | `regime2_dualbridge_cv_bandit` |
| `d_scaling_high_d` | `cpu` | `25,000, 20, 512` | `float64` | 1.4416 ± 0.0528s | 47,836,961 | 456,059.27 | `regime2_dualbridge_cv_bandit` |
| `d_scaling_high_d` | `cpu` | `25,000, 20, 1024` | `float64` | 3.8340 ± 1.2601s | 47,671,363 | 653,973.00 | `regime2_dualbridge_cv_bandit` |
| `d_scaling_high_d` | `cuda` | `25,000, 20, 16` | `float64` | 0.3394 ± 0.0698s | 49,240,319 | 65,298.93 | `regime2_dualbridge_cv_bandit` |
| `d_scaling_high_d` | `cuda` | `25,000, 20, 64` | `float64` | 0.3482 ± 0.0125s | 50,305,628 | 147,406.23 | `regime2_dualbridge_cv_bandit` |
| `d_scaling_high_d` | `cuda` | `25,000, 20, 128` | `float64` | 0.4577 ± 0.0048s | 49,173,096 | 216,916.35 | `regime2_dualbridge_cv_bandit` |
| `d_scaling_high_d` | `cuda` | `25,000, 20, 256` | `float64` | 0.7144 ± 0.0981s | 50,507,081 | 315,738.07 | `regime2_dualbridge_cv_bandit` |
| `d_scaling_high_d` | `cuda` | `25,000, 20, 512` | `float64` | 1.0536 ± 0.0878s | 49,168,225 | 456,059.27 | `regime2_dualbridge_cv_bandit` |
| `d_scaling_high_d` | `cuda` | `25,000, 20, 1024` | `float64` | 1.8165 ± 0.1004s | 49,020,541 | 653,973.00 | `regime2_dualbridge_cv_bandit` |

### 4.2 Multi-Method Portfolio Scaling (`benchmarks/results_scaling.json`, 22 Cells / 726 Records, 3 Seeds)

| Track (`regime_tag`) | $(n, k, d)$ | `fastmedoid_cpu` E2E / Gap | `fastmedoid_cuda` E2E | `onebatch` E2E / Gap | `coreset_fasterpam` E2E / Gap | `pamae_ref` [Ref] E2E / Gap | `sklearn_minibatch_kmeans_snap` E2E / Gap | `kmedoids_fasterclara` E2E / Gap | `clara` E2E / Gap |
|---|---|---:|---:|---|---|---|---|---|---|
| `scale_n` (`gaussian_blobs`) | `10,000, 20, 16` | 0.260s (+0.000%) | 0.411s | 0.568s (+0.98%) | 0.529s (+6.15%) | 0.491s (+1.29%) | 0.639s (+0.02%) | 0.396s (+17.61%) | 0.014s (+19.37%) |
| `scale_n` (`gaussian_blobs`) | `25,000, 20, 16` | 1.293s (+0.000%) | 1.346s | 0.872s (+0.67%) | 0.603s (+8.33%) | 0.535s (+2.64%) | 0.742s (+0.01%) | 0.418s (+19.65%) | 0.018s (+19.38%) |
| `scale_n` (`gaussian_blobs`) | `100,000, 20, 16` | 0.388s (+0.000%) | 0.762s | 2.787s (+0.76%) | 0.570s (+9.37%) | 0.899s (+4.38%) | 1.081s (+0.00%) | 0.468s (+20.84%) | 0.047s (+23.01%) |
| `scale_n` (`gaussian_blobs`) | `250,000, 20, 16` | 1.385s (+0.000%) | 1.718s | 6.271s (+0.77%) | 0.805s (+11.41%) | 1.488s (+5.34%) | 1.039s (+0.00%) | 0.633s (+21.91%) | 0.223s (+21.47%) |
| `scale_n` (`gaussian_blobs`) | `500,000, 20, 16` | 2.715s (+0.000%) | 3.405s | 9.042s (+0.68%) | 1.260s (+10.09%) | 2.740s (+5.84%) | 1.928s (+0.00%) | 1.106s (+23.65%) | 0.467s (+24.46%) |
| `scale_n` (`gaussian_blobs`) | `1,000,000, 20, 16` | 5.292s (+0.000%) | 5.683s | 17.413s (+2.86%) | 2.078s (+11.67%) | 5.049s (+6.63%) | 4.721s (+0.00%) | 3.089s (+22.97%) | 1.091s (+23.86%) |
| `scale_k` (`gaussian_blobs`) | `25,000, 20, 16` | 1.330s (+0.000%) | 1.382s | 1.058s (+0.67%) | 0.838s (+8.33%) | 1.064s (+2.64%) | 1.074s (+0.01%) | 0.649s (+19.65%) | 0.029s (+19.38%) |
| `scale_k` (`gaussian_blobs`) | `25,000, 250, 16` | 0.282s (+0.000%) | 0.313s | 1.673s (+10.89%) | 1.142s (+59.50%) | 1.378s (+65.81%) | 1.457s (+17.40%) | 1.226s (+98.85%) | 1.106s (+103.85%) |
| `scale_k` (`gaussian_blobs`) | `25,000, 1000, 16` | 1.494s (+0.000%) | 1.387s | 1.851s (+134.14%) | 3.229s (+314.32%) | 5.393s (+70.44%) | 3.753s (+146.81%) | 4.852s (+94.95%) | 41.751s (+102.49%) |
| `scale_k` (`gaussian_blobs`) | `25,000, 2000, 16` | 2.479s (+0.000%) | 2.078s | 2.138s (+271.65%) | 4.803s (+294.79%) | 15.334s (+62.86%) | 5.791s (+160.51%) | 10.465s (+85.78%) | `TIMEOUT` |
| `scale_k` (`gaussian_blobs`) | `25,000, 5000, 16` | 6.589s (+0.000%) | 5.144s | 6.325s (+250.04%) | 15.744s (+268.54%) | 61.290s (+46.17%) | 25.453s (+169.81%) | 56.606s (+59.70%) | `TIMEOUT` |
| `scale_d` (`gaussian_blobs`) | `25,000, 20, 16` | 1.285s (+0.000%) | 1.283s | 1.120s (+0.67%) | 0.729s (+8.33%) | 0.743s (+2.64%) | 0.980s (+0.01%) | 0.604s (+19.65%) | 0.029s (+19.38%) |
| `scale_d` (`gaussian_blobs`) | `25,000, 20, 64` | 0.492s (+0.000%) | 0.374s | 1.190s (+2.90%) | 0.828s (+4.82%) | 0.973s (+1.19%) | 1.047s (+0.01%) | 0.648s (+10.10%) | 0.146s (+10.43%) |
| `scale_d` (`gaussian_blobs`) | `25,000, 20, 128` | 0.973s (+0.000%) | 0.467s | 1.165s (+2.81%) | 1.032s (+3.52%) | 1.266s (+1.26%) | 1.333s (+0.01%) | 0.738s (+7.54%) | 0.181s (+7.64%) |
| `scale_d` (`gaussian_blobs`) | `25,000, 20, 512` | 2.005s (+0.000%) | 1.148s | 1.762s (+1.25%) | 1.358s (+1.74%) | 3.307s (+0.71%) | 1.726s (+0.00%) | 1.288s (+4.11%) | 0.455s (+3.89%) |
| `scale_d` (`gaussian_blobs`) | `25,000, 20, 1024` | 3.068s (+0.000%) | 2.114s | 2.100s (+1.05%) | 1.988s (+1.76%) | 5.561s (+0.43%) | 1.947s (+0.00%) | 1.726s (+2.57%) | 0.787s (+2.76%) |
| `scale_n_real` (`covtype_1m`) | `10,000, 20, 54` | 1.837s (+0.000%) | 0.896s | 1.096s (+0.23%) | 0.689s (+4.50%) | 0.793s (+2.58%) | 0.862s (+12.74%) | 0.674s (+13.46%) | 0.024s (+15.58%) |
| `scale_n_real` (`covtype_1m`) | `25,000, 20, 54` | 0.588s (+0.000%) | 0.398s | 1.185s (+0.26%) | 0.720s (+4.04%) | 0.954s (+4.00%) | 1.004s (+4.17%) | 0.620s (+15.27%) | 0.040s (+14.76%) |
| `scale_n_real` (`covtype_1m`) | `100,000, 20, 54` | 1.243s (+0.131%) | 1.131s | 4.576s (+0.04%) | 0.947s (+5.30%) | 1.858s (+3.78%) | 1.045s (+8.19%) | 0.936s (+15.12%) | 0.136s (+15.99%) |
| `scale_n_real` (`covtype_1m`) | `250,000, 20, 54` | 2.909s (+0.087%) | 3.065s | 12.063s (+0.07%) | 1.463s (+4.07%) | 3.779s (+3.58%) | 1.430s (+9.91%) | 1.458s (+15.79%) | 0.443s (+17.31%) |
| `scale_n_real` (`covtype_1m`) | `500,000, 20, 54` | 8.093s (+0.213%) | 7.022s | 14.967s (+0.07%) | 2.493s (+5.53%) | 6.828s (+3.91%) | 1.631s (+7.96%) | 2.294s (+16.00%) | 0.877s (+16.39%) |
| `scale_n_real` (`covtype_1m`) | `1,000,000, 20, 54` | 13.526s (+0.000%) | 13.789s | 18.649s (+0.73%) | 4.514s (+5.35%) | 12.619s (+4.15%) | 2.152s (+6.45%) | 4.369s (+17.28%) | 1.704s (+15.70%) |

**Scaling Takeaways & GPU Profiling Crossover (`benchmarks/results_gpu_profiling.json`)**:
- **Regime Transition Effect**: In `benchmarks/results_scaling.json`, `scale_n` transitions from Regime 1 (`TriShell` at `n=10k..25k`: `0.260s -> 1.293s`) to Regime 2 (`DualBridge+CV-Bandit++` at `n=100k..1M`: `0.388s -> 5.292s`), and `scale_k` transitions from Regime 1 (`k=20`, `1.330s`) to Regime 3 (`k=250..5,000`: `0.282s -> 6.589s` CPU, `0.313s -> 5.144s` CUDA). Within-regime exponents in Table 4.1 verify Theorem 6/H1–H4 sub-linear Regime 2 scaling (`alpha_time = 0.7246` CPU / `0.6844` CUDA) and Theorem 16 near-linear Regime 3 scaling (`alpha_time = 0.8366`).
- **High-$k$ Quality Collapse in Competitors**: At `n=25,000, k=5,000`, `OneBatchPAM` degrades to **`+250.05%` TD gap**, `coreset_fasterpam` to **`+268.54%`**, `sklearn_minibatch_kmeans_snap` to **`+169.81%`**, and `clara` hits **`TIMEOUT`** (`180s`), while `fastmedoid_cuda` finishes in **`5.144s`** (`fastmedoid_cpu` `6.589s`) at **`0.000%` TD gap**.
- **RTX 4090 Crossover**: Pedantic FP32 GEMM (`CUBLAS_PEDANTIC_MATH`, `0.0` error vs `0.03125` TF32 error) reaches `20,616.6 GFLOP/s` (`83.88x` CPU at `100k x 512`), driving `2.98x–4.41x` full-pipeline Regime 2 speedups at `d=784` while keeping low-$d$ `TriShell` and `manhattan`/`chebyshev`/`precomputed` on Rust CPU (see `docs/GPU_SUITABILITY_ANALYSIS.md`).

---

## 5. Reproducibility Index, Traceability & Honest Limitations

### 5.1 Verified Artifact Inventory

| Path | Description |
|---|---|
| `benchmarks/FASTMEDOID_BENCHMARK_REPORT.md` | This publication benchmark & ablation report (data & markdown only; zero matplotlib figures) |
| `benchmarks/run_benchmarks.py` | Isolated multi-seed 4-tier benchmark harness (`--suite`, `--isolated`, `--publication`, `--consolidate`) |
| `benchmarks/baselines_extra.py` | Unified 27-method wrapper registry, `f64` oracle, `is_reference` tagging, and metric/weight guards |
| `benchmarks/realworld_datasets.py` | Deterministic 7-domain real-world + `covtype_1m` dataset loaders |
| `benchmarks/run_ablations.py` | 4-pillar ablation (`A1`–`A6`) and pure-regime log-log scaling harness |
| `benchmarks/profile_gpu_pillars.py` | Hardware calibration & 4-pillar CPU vs. RTX 4090 CUDA crossover profiler |
| `benchmarks/results_publication.json` | Consolidated archive (`9,548` records, `2,208` summary rows, `allow_nan=False`) |
| `benchmarks/results_publication.csv` | Consolidated multi-seed summary CSV |
| `benchmarks/results_publication_records.csv` | Consolidated per-repeat records CSV |
| `benchmarks/results_standard.json` | Standard suite (`24` cells, `3,240` records, 5 seeds) |
| `benchmarks/results_standard.csv` | Standard suite summary CSV |
| `benchmarks/results_standard_records.csv` | Standard suite per-repeat records CSV |
| `benchmarks/results_hard.json` | Hard stress & exact HiGHS ILP suite (`21` cells, `2,310` records, 5 seeds) |
| `benchmarks/results_hard.csv` | Hard suite summary CSV |
| `benchmarks/results_hard_records.csv` | Hard suite per-repeat records CSV |
| `benchmarks/results_large.json` | Large suite (`12` cells, `504` records, 3 seeds) |
| `benchmarks/results_large.csv` | Large suite summary CSV |
| `benchmarks/results_large_records.csv` | Large suite per-repeat records CSV |
| `benchmarks/results_realworld.json` | 7-domain real-world suite (`25` cells, `2,354` records, 5/3 seeds) |
| `benchmarks/results_realworld.csv` | Real-world suite summary CSV |
| `benchmarks/results_realworld_records.csv` | Real-world suite per-repeat records CSV |
| `benchmarks/results_1m.json` | 1M-scale stress suite (`6` cells, `252` records, 3 seeds) |
| `benchmarks/results_1m.csv` | 1M suite summary CSV |
| `benchmarks/results_1m_records.csv` | 1M suite per-repeat records CSV |
| `benchmarks/results_scaling.json` | Multi-method `n/k/d` scaling suite (`22` cells, `726` records, 3 seeds) |
| `benchmarks/results_scaling.csv` | Scaling suite summary CSV |
| `benchmarks/results_scaling_records.csv` | Scaling suite per-repeat records CSV |
| `benchmarks/results_1t.json` | Dedicated `1T` single-thread slice (`6` cells, `162` records, 3 seeds) |
| `benchmarks/results_1t.csv` | 1T suite summary CSV |
| `benchmarks/results_1t_records.csv` | 1T suite per-repeat records CSV |
| `benchmarks/results_ablations.json` | 4-pillar ablations (`68/68` OK) + inline scaling (`33/33` OK) |
| `benchmarks/results_ablations.csv` | 4-pillar ablations summary CSV (`68` rows) |
| `benchmarks/results_ablations_scaling.csv` | Pure-regime log-log OLS scaling CSV (`33` rows) |
| `benchmarks/results_gpu_profiling.json` | Hardware calibration & 4-pillar GPU profiling JSON |
| `benchmarks/results_gpu_profiling.csv` | 4-pillar GPU profiling CSV |
| `docs/FOUNDATIONAL_THEORY_MONOGRAPH.md` | Unified mathematical theory monograph (Theorems 1–16 & H1–H5) |
| `docs/GPU_SUITABILITY_ANALYSIS.md` | Regime-selective CPU vs. RTX 4090 CUDA routing analysis |

### 5.2 Exact Reproduction Commands

Run sequentially from `d:\medoids` (with `RAYON_NUM_THREADS=8`, `OMP_NUM_THREADS=8`, `OPENBLAS_NUM_THREADS=8`, `MKL_NUM_THREADS=8` for primary 8T runs):

```powershell
D:\pymol\python.exe -u benchmarks/run_benchmarks.py --suite standard --isolated --threads 8 --repeats 5 --timeout 120 --publication --output-json benchmarks/results_standard.json --output-csv benchmarks/results_standard.csv
D:\pymol\python.exe -u benchmarks/run_benchmarks.py --suite hard --isolated --threads 8 --repeats 5 --timeout 120 --max-ilp-n 300 --publication --output-json benchmarks/results_hard.json --output-csv benchmarks/results_hard.csv
D:\pymol\python.exe -u benchmarks/run_benchmarks.py --suite large --isolated --threads 8 --repeats 3 --timeout 300 --publication --output-json benchmarks/results_large.json --output-csv benchmarks/results_large.csv
D:\pymol\python.exe -u benchmarks/run_benchmarks.py --suite realworld --isolated --threads 8 --timeout 120 --max-ilp-n 300 --publication --output-json benchmarks/results_realworld.json --output-csv benchmarks/results_realworld.csv
D:\pymol\python.exe -u benchmarks/run_benchmarks.py --suite 1m --isolated --threads 8 --repeats 3 --timeout 300 --publication --output-json benchmarks/results_1m.json --output-csv benchmarks/results_1m.csv
D:\pymol\python.exe -u benchmarks/run_benchmarks.py --suite scaling --isolated --threads 8 --repeats 3 --timeout 180 --publication --output-json benchmarks/results_scaling.json --output-csv benchmarks/results_scaling.csv
D:\pymol\python.exe -u benchmarks/run_benchmarks.py --suite 1t --isolated --threads 1 --repeats 3 --timeout 180 --publication --output-json benchmarks/results_1t.json --output-csv benchmarks/results_1t.csv
D:\pymol\python.exe benchmarks/run_benchmarks.py --consolidate --output-json benchmarks/results_publication.json --output-csv benchmarks/results_publication.csv
D:\pymol\python.exe benchmarks/run_ablations.py --repeats 3 --threads 8 --include-scaling --output-json benchmarks/results_ablations.json --output-csv benchmarks/results_ablations.csv
```

### 5.3 Honest Limitations & Caveats

1. **Reference Implementations (`is_reference=true`)**: Because `banditpam==6.0.2` does not build cleanly on Windows MSVC + Python 3.10/NumPy 2.2 without modifying the host toolchain, `bandit_pam_ref`, `bandit_pam_pp_ref`, and `pamae_ref` are compiled reference implementations and are explicitly marked `[Reference]` everywhere.
2. **`certified=True` Scaling Ceiling**: Enforcing Theorem 6's full $(1+\varepsilon)$ coreset size ($m_{\text{cert}} \propto k \log n / \varepsilon^2$) and full-$X$ $O(n^2)$ DualBridge provides tight duality certificates on moderate $n$ (`<0.09%` gap at `n=5,000` in `A3`), but naturally hits the `120s` `TIMEOUT` at `n=100,000` in `standard` (`m=100,000`).
3. **Low-$d$ High-$k$ Geospatial & Vision Gaps**: On `geospatial_highk_k200` (`434,874 x 3`, `k=200`, `euclidean`), `fastmedoid_cpu` achieves a `1.071%` gap vs `sklearn_kmeans_snap` (`0.000%`, `13.96s` vs `81.52s`), whereas at `k=2,000` (`geospatial_highk_k2000`), `sklearn_kmeans_snap` hits `TIMEOUT` while `fastmedoid_cpu` achieves `0.000%` gap in `29.33s`. On `fashion_mnist` `sqeuclidean` (`70k x 784`), `fastmedoid` (`2.119s` CUDA) has a `3.062%` TD gap vs `OneBatchPAM` (`9.288s`, `0.148%`). On small `arya_1swap_trap` (`n=120, k=10`), `fastmedoid` achieves `12.712%` vs exact `highs_ilp` `OPT` (escaping fully to `0.000%` at `n=465` and `n=4,960`).
4. **External Baseline Anomalies**: `faiss_kmeans_snap` (`faiss-cpu==1.12.0`) displays large TD gaps (`200%–3,999%`) on synthetic Gaussian blobs and `cosine` under default Faiss Kmeans clustering settings in `benchmarks/baselines_extra.py`. `onebatch==0.1.0` exited with native error `rc=3221225477` (`0xC0000005`) on `4` large `cosine` cells (`250k`, `500k`, `1M`, `250k d=128`).
5. **Hard Suite Cell Scope**: `benchmarks/results_hard.json` benchmarks `21` cells (`outlier_01pct`, `bimodal_70_30_outliers`, `symmetric_ring_manifold`, `arya_1swap_trap`, `pareto_heavy_weights`, `high_d_128_1024`, `asymmetric_precomputed`, and exact `highs_ilp` traps). Additional structural/numerical edge cases (`zero_norm_cosine` documents, Park-Jun/BUILD edge traps, and duplicate-heavy ties) are exercised in the unit/E2E test suites and `A6` precision ablations rather than as separate cells in `benchmarks/results_hard.json`.

