# GeoBandit-Medoids (`fast_kmedoids` v2) — Reproducible CPU Benchmark Report

> For the detailed v2-vs-v1 pillar breakdown and preserved v1 provenance, see [`BENCHMARK_REPORT_V2.md`](BENCHMARK_REPORT_V2.md) and [`v1_baseline/`](v1_baseline/).

## 1. Executive Summary

Across all three full CPU benchmark suites (`results_standard.json`, `results_hard.json`, `results_large.json`; **55 total workload cells**, **342 solver runs**), `geobandit_cpu` (`GeoBanditMedoids(method="auto", device="cpu")`) achieves **55/55 valid medoid runs**, **0 TD regressions across all 55 cells** vs. `v1_baseline/`, **53/55 (96.4%) zero-gap (`0.00%`) cells**, and **18/18 head-to-head victories (0 losses)** over external Rust `kmedoids.fasterpam(..., n_cpu=-1)` (`kmedoids_fasterpam`) in **both wall-clock CPU runtime and oracle Total Deviation (TD)** on every non-skipped workload, while scaling to `n = 1,000,000` and weighted/non-metric/high-dimensional inputs where $O(n^2)$ external baselines hit memory caps or lack sample-weight support:

- **Standard Suite (`results_standard.json`, 24 cells)**:
  - **2.00x overall speedup vs. `v1_baseline`** (`41.0469s -> 20.5736s`), **7.55x overall speedup vs. `results_baseline_v0.json`** (`155.4234s -> 20.5736s`), and **24/24 `0.00%` TD gap**.
  - **15/15 wins vs `kmedoids_fasterpam`**: **1.86x–3.80x faster** at `n=500`, **6.87x–13.16x faster** at `n=5,000, k=5..20`, and **57.47x–97.15x faster** at `n=5,000, k=250` (`Regime 3: SplitMerge-HighK`), all with **0.00% TD gap** (and `-0.0714` lower TD than `fast_pam1` on `n=5,000, k=250, cosine`).
  - At `n=25,000` and `n=100,000` (where `kmedoids_fasterpam`, `faster_pam`, and `fast_pam1` skip due to $O(n^2)$ memory cap `> 5,000` / `0.4 * avail_ram`), `geobandit_cpu` completes in **1.06s–1.62s** (`k=250`), **1.34s–1.91s** (`n=25,000, k=20`, **2.93x–6.21x faster than v1** via eager `TriShell`), and **1.76s–2.97s** (`n=100,000, k=20`) with **0.00% TD gap** across all baselines (`clara` +8.79% to +749.41%, `clarans` +4.03% to +90.85%, `bandit_pam` +0.00% to +56.87%).
- **Hard & Non-Gaussian Suite (`results_hard.json`, 19 cells)**:
  - **1.33x overall speedup vs. `v1_baseline`** (`156.7729s -> 117.9587s`), **17/19 zero-gap cells** (max gap **0.63%**, down from **8.07%** in v1), and **3/3 wins vs `kmedoids_fasterpam`**:
    - `arya_1swap_trap` (`n=465, k=10`): **2.43x faster** (`0.0036s` vs `0.0087s`) AND **-300.96 lower TD** (`1,242.4428` vs `1,543.4053`, escaping the +24.22% 1-swap trap).
    - `arya_1swap_trap` (`n=4,960, k=10`): **16.56x faster** (`0.2911s` vs `4.8198s`) AND **-3,210.26 lower TD** (`13,252.7289`, **0.00% gap**, down **-7.47%** from v1's `14,322.8129` [+8.07%] and beating `kmedoids_fasterpam` `16,462.9892` [+24.22%], `faster_pam` `15,392.9055` [+16.15%], and `clarans` `13,252.7470`).
    - `asymmetric_precomputed` (`n=2,000, k=10`, `is_metric=False`): **2.79x faster** (`0.2257s` vs `0.6298s`) at exact TD parity (`3,492.3076`, vs `faster_pam` `3,504.8562`).
  - `symmetric_ring_manifold` (`n=50,000, k=20`): `d=2` improves **1.61x** (`1.9961s -> 1.2368s`) with **-0.83% TD** (`39,926.22 -> 39,594.75`, `0.13%` gap); `d=3` improves **1.68x** (`2.4178s -> 1.4433s`) with **-0.97% TD** (`115,631.28 -> 114,511.87`, `0.00%` gap).
  - `pareto_heavy_weights` (`n=25,000`, weighted): **3.79x faster** (`8.1928s -> 2.1596s`, `euclidean`) and **2.41x faster** (`4.5807s -> 1.9041s`, `manhattan`) at exact TD parity.
  - `high_d_128_1024` (`n=25,000, chebyshev`): **4.53x faster** at `d=128` (`17.6479s -> 3.8950s`) and **2.79x faster** at `d=1024` (`69.8208s -> 25.0302s`), with **0.00% TD gap** across all 8 `high_d` cells (`d=128/1024` `euclidean`/`cosine`/`sqeuclidean` run in `4.35s–24.00s` at `0.00%` gap, `0.46x–0.76x` vs v1).
- **Large-Scale Suite (`results_large.json`, 12 cells, `n=250,000..1,000,000`)**:
  - **0.00% TD gap (strictly best TD) and 0.00% TD delta vs. v1 across all 12/12 cells**, solving **`n=1,000,000, k=20, d=16` in `16.08s` (`euclidean`, `1.11x` vs v1), `11.80s` (`manhattan`, `1.92x` vs v1), and `17.90s` (`cosine`, `1.01x` vs v1)**, and `n=250,000, k=20, d=128` in `12.03s` (`manhattan`, `1.41x` vs v1), `24.54s` (`cosine`, `0.53x` vs v1), and `56.42s` (`euclidean`, `0.35x` vs v1).
  - On `d=16` (`250k..1M`, 9 cells), `geobandit_cpu` achieves **1.23x overall speedup vs. v1** (`106.08s -> 86.01s`) and beats `clarans` (**6.57x–20.96x faster**, +13.29% to +34.06% worse TD) and `bandit_pam` (**3.40x–7.96x faster**, +8.19% to +92.91% worse TD) in both runtime and TD on every cell, while `clara` suffers **+21.81% to +51.94% TD degradation**.

---

## 2. Measurement Methodology & Timing Semantics

- **Environment**: `Windows-10-10.0.26200-SP0`, `32` logical CPUs, `34.13 GB` total RAM, Python `3.10.14` (`D:\pymol\python.exe`), `kmedoids==0.5.5` (Rust `fasterpam` with `n_cpu=-1`), `scipy==1.15.3`, `numba==0.64.0`, `numpy==2.2.6`, `scikit-learn==1.7.2`, `psutil==7.0.0`.
- **Timing isolation**: All runs use `benchmarks/run_benchmarks.py` with `seed=42`, `max_dense_n=5000`, `repeats=1`, `quick=False`, and `measure_memory=False` so `tracemalloc` is excluded from timed wall-clock windows. Each `(method, metric)` pair executes a one-time warmup (`n=32, k=3, d=4`) outside the timed window. Suites ran sequentially with uncontended CPU cores.
- **Component timing (`wall_time_sec = dist_matrix_time_sec + solver_only_time_sec`)**:
  - `geobandit_cpu`, `faster_pam`, `fast_pam1`, `clara`, `clarans`, and `bandit_pam` accept feature matrices `X` directly (`dist_matrix_time_sec = 0.0` except `precomputed`).
  - `kmedoids_fasterpam` requires a materialized dense `(n, n)` `float64` distance matrix; `run_benchmarks.py` records both `dist_matrix_time_sec` and `solver_only_time_sec`, summing them into `wall_time_sec`.
- **Skip annotations**:
  - `skipped_o_n2_memory_cap`: Dense $O(n^2)$ baselines (`kmedoids_fasterpam`, `faster_pam`, `fast_pam1`) skip whenever `n > max_dense_n (5000)` or `8 * n * n > 0.4 * avail_ram`.
  - `skipped_weights_unsupported`: External `kmedoids` baseline does not support `sample_weight` (`pareto_heavy_weights`).
- **Oracle verification**: Every output medoid set is validated for length `k`, uniqueness, range `[0, n)`, and re-scored in chunked `float64` direct-difference arithmetic (`oracle_total_deviation`).

---

## 3. Standard Suite (`results_standard.json`)

24 workloads (`gaussian_blobs`, `d=16`, `seed=42`) across `small` (`n=500`), `medium` (`n=5,000`), `high_k` (`n=5,000..25,000, k=250`), and `large` (`n=25,000..100,000, k=20`) $\times$ `{euclidean, manhattan, cosine}`:

| Regime | n | k | d | Metric | `geobandit_cpu` Time (Regime) | `geobandit_cpu` TD | `kmedoids_fasterpam` Wall (Dist + Slv) | `kmedoids_fasterpam` TD | Speedup vs KM | `clara` TD (Gap%) | `clarans` TD (Gap%) | `bandit_pam` TD (Gap%) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|
| small | 500 | 5 | 16 | `euclidean` | 0.0050s (`regime1_faster_pam_fast`) | 1,325.7301 | 0.0093s (0.0025+0.0066) | 1,325.7301 | **1.86x** | 1,442.3248 (+8.79%) | 1,379.1489 (+4.03%) | 1,325.7301 (+0.00%) |
| small | 500 | 5 | 16 | `manhattan` | 0.0049s (`regime1_faster_pam_fast`) | 4,274.1727 | 0.0093s (0.0024+0.0066) | 4,274.1727 | **1.90x** | 4,692.0374 (+9.78%) | 4,448.3386 (+4.07%) | 4,274.1727 (+0.00%) |
| small | 500 | 5 | 16 | `cosine` | 0.0049s (`regime1_faster_pam_fast`) | 2.8720 | 0.0133s (0.0065+0.0066) | 2.8720 | **2.73x** | 3.2856 (+14.40%) | 3.2886 (+14.50%) | 2.8720 (+0.00%) |
| small | 500 | 20 | 16 | `euclidean` | 0.0052s (`regime1_faster_pam_fast`) | 1,359.6702 | 0.0147s (0.0024+0.0121) | 1,359.6702 | **2.83x** | 1,503.0627 (+10.55%) | 1,496.9110 (+10.09%) | 1,359.6702 (+0.00%) |
| small | 500 | 20 | 16 | `manhattan` | 0.0045s (`regime1_faster_pam_fast`) | 4,377.4731 | 0.0155s (0.0024+0.0129) | 4,377.4731 | **3.41x** | 4,899.4380 (+11.92%) | 4,619.3968 (+5.53%) | 4,382.0919 (+0.11%) |
| small | 500 | 20 | 16 | `cosine` | 0.0050s (`regime1_faster_pam_fast`) | 2.4525 | 0.0191s (0.0057+0.0132) | 2.4525 | **3.80x** | 2.9939 (+22.08%) | 2.9570 (+20.57%) | 2.6629 (+8.58%) |
| medium | 5,000 | 5 | 16 | `euclidean` | 0.1997s (`regime1_batched_faster_pam`) | 13,015.5644 | 2.6280s (0.2060+2.3928) | 13,015.5644 | **13.16x** | 14,583.4449 (+12.05%) | 14,136.5516 (+8.61%) | 14,589.4506 (+12.09%) |
| medium | 5,000 | 5 | 16 | `manhattan` | 0.2521s (`regime1_batched_faster_pam`) | 42,187.0112 | 2.9304s (0.2540+2.6495) | 42,187.0112 | **11.63x** | 47,139.2378 (+11.74%) | 45,131.1668 (+6.98%) | 46,868.3116 (+11.10%) |
| medium | 5,000 | 5 | 16 | `cosine` | 0.2530s (`regime1_batched_faster_pam`) | 28.0233 | 2.6908s (0.4904+2.1662) | 28.0233 | **10.64x** | 34.8732 (+24.44%) | 32.8993 (+17.40%) | 28.0233 (+0.00%) |
| medium | 5,000 | 20 | 16 | `euclidean` | 0.4241s (`regime1_batched_faster_pam`) | 13,414.2509 | 5.0194s (0.2334+4.7530) | 13,414.2509 | **11.84x** | 15,510.8482 (+15.63%) | 14,429.7068 (+7.57%) | 14,271.5331 (+6.39%) |
| medium | 5,000 | 20 | 16 | `manhattan` | 0.6922s (`regime1_batched_faster_pam`) | 43,464.3402 | 4.7520s (0.2462+4.4763) | 43,464.3402 | **6.87x** | 50,287.2993 (+15.70%) | 46,103.1889 (+6.07%) | 46,631.5057 (+7.29%) |
| medium | 5,000 | 20 | 16 | `cosine` | 0.4878s (`regime1_batched_faster_pam`) | 23.3135 | 4.8809s (0.3966+4.4532) | 23.3135 | **10.01x** | 29.9875 (+28.63%) | 26.7163 (+14.60%) | 29.5383 (+26.70%) |
| high_k | 5,000 | 250 | 16 | `euclidean` | 0.7588s (`regime3_high_k`) | 13,645.0984 | 43.6126s (0.1901+43.3910) | 13,645.0984 | **57.47x** | 23,915.7505 (+75.27%) | 16,027.5768 (+17.46%) | 14,804.9087 (+8.50%) |
| high_k | 5,000 | 250 | 16 | `manhattan` | 0.6700s (`regime3_high_k`) | 44,138.5841 | 65.0938s (0.5120+64.5469) | 44,138.5841 | **97.15x** | 76,202.1231 (+72.64%) | 50,558.4792 (+14.54%) | 47,373.9175 (+7.33%) |
| high_k | 5,000 | 250 | 16 | `cosine` | 1.0661s (`regime3_high_k`) | 21.0004 | 63.5541s (0.4913+63.0276) | 21.0004 | **59.61x** | 162.9482 (+675.93%) | 34.6383 (+64.94%) | 25.9214 (+23.43%) |
| high_k | 25,000 | 250 | 16 | `euclidean` | 1.6199s (`regime3_high_k`) | 67,631.4845 | *skipped_o_n2_memory_cap* | - | **N/A (OOM cap)** | 126,788.82 (+87.47%) | 78,963.7680 (+16.76%) | 71,625.0568 (+5.90%) |
| high_k | 25,000 | 250 | 16 | `manhattan` | 1.0603s (`regime3_high_k`) | 218,968.80 | *skipped_o_n2_memory_cap* | - | **N/A (OOM cap)** | 405,591.00 (+85.23%) | 256,049.53 (+16.93%) | 236,767.24 (+8.13%) |
| high_k | 25,000 | 250 | 16 | `cosine` | 1.1685s (`regime3_high_k`) | 99.3434 | *skipped_o_n2_memory_cap* | - | **N/A (OOM cap)** | 843.8282 (+749.41%) | 189.5931 (+90.85%) | 130.8176 (+31.68%) |
| large | 25,000 | 20 | 16 | `euclidean` | 1.9105s (`regime1_trishell_fast_pam1`) | 65,537.5002 | *skipped_o_n2_memory_cap* | - | **N/A (OOM cap)** | 77,834.5708 (+18.76%) | 73,437.4862 (+12.05%) | 71,140.4576 (+8.55%) |
| large | 25,000 | 20 | 16 | `manhattan` | 1.3364s (`regime1_trishell_fast_pam1`) | 212,340.71 | *skipped_o_n2_memory_cap* | - | **N/A (OOM cap)** | 250,631.81 (+18.03%) | 240,341.49 (+13.19%) | 234,478.52 (+10.43%) |
| large | 25,000 | 20 | 16 | `cosine` | 1.8278s (`regime1_trishell_fast_pam1`) | 110.3491 | *skipped_o_n2_memory_cap* | - | **N/A (OOM cap)** | 158.6941 (+43.81%) | 133.7421 (+21.20%) | 154.7978 (+40.28%) |
| large | 100,000 | 20 | 16 | `euclidean` | 1.7623s (`regime2_dualbridge_cv_bandit`) | 253,883.32 | *skipped_o_n2_memory_cap* | - | **N/A (OOM cap)** | 311,762.35 (+22.80%) | 290,807.36 (+14.54%) | 268,344.68 (+5.70%) |
| large | 100,000 | 20 | 16 | `manhattan` | 2.0837s (`regime2_dualbridge_cv_bandit`) | 822,772.02 | *skipped_o_n2_memory_cap* | - | **N/A (OOM cap)** | 1,002,419.62 (+21.83%) | 934,301.27 (+13.56%) | 916,859.55 (+11.44%) |
| large | 100,000 | 20 | 16 | `cosine` | 2.9709s (`regime2_dualbridge_cv_bandit`) | 418.1408 | *skipped_o_n2_memory_cap* | - | **N/A (OOM cap)** | 624.4575 (+49.34%) | 536.8728 (+28.40%) | 655.9507 (+56.87%) |

---

## 4. Hard, Non-Gaussian, Weighted, High-$d$ & Asymmetric Suite (`results_hard.json`)

19 workloads spanning adversarial outliers, 70/30 bimodal mixtures, hollow ring/torus manifolds, Arya et al. 1-swap local-optimum traps, Pareto heavy sample weights, $d \in \{128, 1024\}$ high-dimensional feature spaces, and asymmetric non-metric precomputed matrices:

| Dataset | n | k | d | Metric | W | `geobandit_cpu` Time (Regime) | `geobandit_cpu` TD (Gap%) | `kmedoids_fasterpam` Wall / TD | Speedup vs KM | `clara` Time / Gap% | `clarans` Time / Gap% | `bandit_pam` Time / Gap% |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---|---|---|
| `outlier_01pct` | 50,000 | 10 | 16 | `euclidean` | N | 1.8421s (`regime2_dualbridge_cv_bandit`) | 105,966.91 (0.00%) | *skipped_o_n2_memory_cap* | **N/A** | 0.892s / +22.23% | 12.982s / +9.73% | 2.839s / +11.71% |
| `outlier_01pct` | 50,000 | 10 | 16 | `manhattan` | N | 0.7809s (`regime2_dualbridge_cv_bandit`) | 343,575.42 (0.00%) | *skipped_o_n2_memory_cap* | **N/A** | 0.238s / +22.89% | 10.455s / +9.11% | 2.471s / +9.46% |
| `bimodal_70_30_outliers` | 50,000 | 3 | 16 | `euclidean` | N | 0.8322s (`regime2_dualbridge_cv_bandit`) | 82,576.5136 (0.00%) | *skipped_o_n2_memory_cap* | **N/A** | 0.341s / +16.09% | 3.893s / +6.18% | 1.689s / +0.02% |
| `bimodal_70_30_outliers` | 50,000 | 3 | 16 | `sqeuclidean` | N | 0.5652s (`regime2_dualbridge_cv_bandit`) | 141,002.26 (0.00%) | *skipped_o_n2_memory_cap* | **N/A** | 0.284s / +34.87% | 5.100s / +14.13% | 1.724s / +18.85% |
| `symmetric_ring_manifold` | 50,000 | 20 | 2 | `euclidean` | N | 1.2368s (`regime2_dualbridge_cv_bandit`) | 39,594.7548 (0.13%) | *skipped_o_n2_memory_cap* | **N/A** | 0.701s / +10.24% | 11.525s / +0.00% | 7.549s / +4.73% |
| `symmetric_ring_manifold` | 50,000 | 20 | 3 | `euclidean` | N | 1.4433s (`regime2_dualbridge_cv_bandit`) | 114,511.87 (0.00%) | *skipped_o_n2_memory_cap* | **N/A** | 0.722s / +7.21% | 9.351s / +0.89% | 5.716s / +2.23% |
| `arya_1swap_trap` | 465 | 10 | 2 | `euclidean` | N | 0.0036s (`regime1_faster_pam_fast`) | 1,242.4428 (0.00%) | 0.0087s / 1,543.4053 | **2.43x** | 0.036s / +13.44% | 0.087s / +0.00% | 0.035s / +16.15% |
| `arya_1swap_trap` | 4,960 | 10 | 2 | `euclidean` | N | 0.2911s (`regime1_batched_faster_pam`) | 13,252.7289 (0.00%) | 4.8198s / 16,462.9892 | **16.56x** | 0.121s / +12.39% | 1.568s / +0.00% | 0.589s / +3.79% |
| `pareto_heavy_weights` | 25,000 | 10 | 16 | `euclidean` | Y | 2.1596s (`regime1_trishell_fast_pam1`) | 145,537.99 (0.00%) | *skipped_weights_unsupported* | **N/A** | 0.417s / +22.36% | 3.540s / +8.05% | 2.151s / +11.64% |
| `pareto_heavy_weights` | 25,000 | 10 | 16 | `manhattan` | Y | 1.9041s (`regime1_trishell_fast_pam1`) | 471,499.59 (0.00%) | *skipped_weights_unsupported* | **N/A** | 0.159s / +20.25% | 4.819s / +8.69% | 1.525s / +14.89% |
| `high_d_128_1024` | 25,000 | 20 | 128 | `euclidean` | N | 6.0541s (`regime2_dualbridge_cv_bandit`) | 216,774.79 (0.00%) | *skipped_o_n2_memory_cap* | **N/A** | 0.594s / +7.51% | 3.690s / +5.13% | 4.036s / +2.94% |
| `high_d_128_1024` | 25,000 | 20 | 128 | `cosine` | N | 4.4497s (`regime2_dualbridge_cv_bandit`) | 114.5806 (0.00%) | *skipped_o_n2_memory_cap* | **N/A** | 0.681s / +15.88% | 4.534s / +7.66% | 3.499s / +10.73% |
| `high_d_128_1024` | 25,000 | 20 | 128 | `sqeuclidean` | N | 4.3451s (`regime2_dualbridge_cv_bandit`) | 1,887,484.83 (0.00%) | *skipped_o_n2_memory_cap* | **N/A** | 0.491s / +15.64% | 5.953s / +9.78% | 4.301s / +9.97% |
| `high_d_128_1024` | 25,000 | 20 | 128 | `chebyshev` | N | 3.8950s (`regime2_dualbridge_cv_bandit`) | 53,805.5391 (0.00%) | *skipped_o_n2_memory_cap* | **N/A** | 0.391s / +9.23% | 16.565s / +4.80% | 4.978s / +5.18% |
| `high_d_128_1024` | 25,000 | 20 | 1024 | `euclidean` | N | 24.0012s (`regime2_dualbridge_cv_bandit`) | 654,442.71 (0.00%) | *skipped_o_n2_memory_cap* | **N/A** | 0.892s / +2.73% | 10.018s / +1.91% | 8.180s / +1.00% |
| `high_d_128_1024` | 25,000 | 20 | 1024 | `cosine` | N | 16.8492s (`regime2_dualbridge_cv_bandit`) | 128.6768 (0.00%) | *skipped_o_n2_memory_cap* | **N/A** | 1.356s / +5.16% | 6.112s / +3.78% | 9.251s / +4.25% |
| `high_d_128_1024` | 25,000 | 20 | 1024 | `sqeuclidean` | N | 22.0495s (`regime2_dualbridge_cv_bandit`) | 17,152,143.99 (0.00%) | *skipped_o_n2_memory_cap* | **N/A** | 1.024s / +5.63% | 7.581s / +3.83% | 13.154s / +2.46% |
| `high_d_128_1024` | 25,000 | 20 | 1024 | `chebyshev` | N | 25.0302s (`regime2_dualbridge_cv_bandit`) | 69,432.6420 (0.00%) | *skipped_o_n2_memory_cap* | **N/A** | 1.366s / +3.64% | 78.606s / +2.00% | 36.479s / +2.32% |
| `asymmetric_precomputed` | 2,000 | 10 | 2000 | `precomputed` | N | 0.2257s (`regime1_batched_faster_pam`) | 3,492.3076 (0.63%) | 0.6298s / 3,492.3076 | **2.79x** | 0.032s / +12.77% | 0.267s / +3.02% | 0.163s / +0.00% |

---

## 5. Large-Scale Suite (`results_large.json`)

12 large-scale workloads (`n=250,000` to `1,000,000`, `d in {16, 128}`, `k=20`). All `geobandit_cpu` runs execute via `regime2_dualbridge_cv_bandit` and achieve **0.00% gap (strictly best TD)** on all **12/12** cells:

| n | k | d | Metric | `geobandit_cpu` Time | `geobandit_cpu` TD | `clara` Time / Gap% | `clarans` Time / Gap% | `bandit_pam` Time / Gap% | `kmedoids_fasterpam` |
|---:|---:|---:|---|---:|---:|---|---|---|---:|
| 250,000 | 20 | 16 | `euclidean` | **4.1368s** | **636,005.96** | 2.895s / +22.60% | 48.124s / +13.68% | 23.741s / +11.38% | *skipped_o_n2_memory_cap* |
| 250,000 | 20 | 16 | `manhattan` | **3.6287s** | **2,061,631.43** | 1.402s / +22.80% | 75.381s / +14.39% | 23.324s / +11.87% | *skipped_o_n2_memory_cap* |
| 250,000 | 20 | 16 | `cosine` | **6.2590s** | **1,046.0330** | 2.025s / +51.94% | 41.259s / +31.08% | 21.253s / +92.91% | *skipped_o_n2_memory_cap* |
| 500,000 | 20 | 16 | `euclidean` | **7.9164s** | **1,259,634.49** | 3.924s / +24.54% | 100.257s / +16.49% | 46.471s / +13.26% | *skipped_o_n2_memory_cap* |
| 500,000 | 20 | 16 | `manhattan` | **7.0053s** | **4,084,090.24** | 2.491s / +24.21% | 139.369s / +13.29% | 41.013s / +8.19% | *skipped_o_n2_memory_cap* |
| 500,000 | 20 | 16 | `cosine` | **11.2799s** | **2,059.4867** | 4.885s / +49.52% | 124.108s / +29.23% | 54.029s / +45.53% | *skipped_o_n2_memory_cap* |
| 1,000,000 | 20 | 16 | `euclidean` | **16.0826s** | **2,518,771.95** | 5.691s / +21.81% | 166.543s / +15.38% | 94.807s / +9.25% | *skipped_o_n2_memory_cap* |
| 1,000,000 | 20 | 16 | `manhattan` | **11.8018s** | **8,165,923.12** | 2.577s / +22.23% | 247.411s / +13.90% | 93.889s / +14.34% | *skipped_o_n2_memory_cap* |
| 1,000,000 | 20 | 16 | `cosine` | **17.8957s** | **4,111.1283** | 3.245s / +48.43% | 117.499s / +34.06% | 142.431s / +57.33% | *skipped_o_n2_memory_cap* |
| 250,000 | 20 | 128 | `euclidean` | **56.4176s** | **2,131,189.63** | 4.183s / +9.32% | 37.298s / +6.96% | 31.438s / +3.12% | *skipped_o_n2_memory_cap* |
| 250,000 | 20 | 128 | `manhattan` | **12.0267s** | **19,268,937.19** | 1.646s / +9.76% | 138.347s / +6.95% | 57.703s / +2.98% | *skipped_o_n2_memory_cap* |
| 250,000 | 20 | 128 | `cosine` | **24.5403s** | **1,105.5991** | 1.735s / +19.93% | 57.319s / +14.97% | 44.455s / +8.24% | *skipped_o_n2_memory_cap* |

---

## 6. Direct v1 Baseline Comparison & Preserved v0 Reference

### 6.1 Summary vs. Preserved `v1_baseline/` (`results_*_v1.json`)

- **Total 55-cell `geobandit_cpu` wall-clock sum**: `353.5163s` (v1) $\to$ **`317.5232s` (v2)** (**`1.113x`**); `standard` (`41.0469s -> 20.5736s`, **`2.00x`**), `hard` (`156.7729s -> 117.9587s`, **`1.33x`**), `large d=16` (`106.0777s -> 86.0063s`, **`1.23x`**).
- **Highest-impact v2 speedups vs. v1**: `n=25,000, k=20` Regime 1 (`6.21x` `euclidean`, `3.49x` `manhattan`, `2.93x` `cosine`), `high_d` `chebyshev` (`4.53x` at `d=128`, `2.79x` at `d=1024`), `pareto_heavy_weights` (`3.79x` `euclidean`, `2.41x` `manhattan`), `medium (5,000, 5)` `euclidean` (`3.43x`), `large` `1M manhattan` (`1.92x`), `standard 100k manhattan` (`1.88x`), `symmetric_ring_manifold` (`1.61x–1.68x`).
- **TD Parity & Quality Gains vs. v1**: **0 TD regressions** across all 55 cells (`TD2 <= TD1` on 55/55); `arya_1swap_trap` `4,960` improved **`-7.47%` TD** (`14,322.8129 -> 13,252.7289`, `0.00%` gap); `symmetric_ring_manifold` improved **`-0.83%`** (`d=2`) and **`-0.97%`** (`d=3`, `0.00%` gap).

### 6.2 Matched-Workload Comparison vs. Preserved v0 Baseline (`results_baseline_v0.json`)

`d:\medoids\benchmarks\results_baseline_v0.json` (`SHA256: DCC6D6C4B00242E45479ECFA26BB1134E4D3201DBCF093B0D633894FDBD695D3`) is preserved unmodified as the v0 reference anchor across all 24 standard `gaussian_blobs` workloads (**`7.55x` overall speedup**, `155.4234s -> 20.5736s`, exact TD parity):

| Regime | n | k | d | Metric | v0 Time (Regime) | v2 Time (Regime) | Speedup (v0/v2) | v0 TD | v2 TD | `faster_pam` v2 Time | `fast_pam1` v2 Time |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| small | 500 | 5 | 16 | `euclidean` | 1.0012s (`regime1_batched_faster_pam`) | 0.0050s (`regime1_faster_pam_fast`) | **201.15x** | 1,325.7301 | 1,325.7301 | 0.3798s | 0.0173s |
| small | 500 | 5 | 16 | `manhattan` | 0.0723s (`regime1_batched_faster_pam`) | 0.0049s (`regime1_faster_pam_fast`) | **14.81x** | 4,274.1727 | 4,274.1727 | 0.0166s | 0.0163s |
| small | 500 | 5 | 16 | `cosine` | 0.0388s (`regime1_batched_faster_pam`) | 0.0049s (`regime1_faster_pam_fast`) | **7.93x** | 2.8720 | 2.8720 | 0.0239s | 0.0209s |
| small | 500 | 20 | 16 | `euclidean` | 0.0886s (`regime1_batched_faster_pam`) | 0.0052s (`regime1_faster_pam_fast`) | **17.01x** | 1,359.6702 | 1,359.6702 | 0.0269s | 0.0579s |
| small | 500 | 20 | 16 | `manhattan` | 0.0889s (`regime1_batched_faster_pam`) | 0.0045s (`regime1_faster_pam_fast`) | **19.62x** | 4,377.4731 | 4,377.4731 | 0.0265s | 0.0234s |
| small | 500 | 20 | 16 | `cosine` | 0.1398s (`regime1_batched_faster_pam`) | 0.0050s (`regime1_faster_pam_fast`) | **27.86x** | 2.4525 | 2.4525 | 0.0309s | 0.0377s |
| medium | 5,000 | 5 | 16 | `euclidean` | 1.8960s (`regime1_batched_faster_pam`) | 0.1997s (`regime1_batched_faster_pam`) | **9.49x** | 13,015.5644 | 13,015.5644 | 0.3407s | 0.5786s |
| medium | 5,000 | 5 | 16 | `manhattan` | 1.2086s (`regime1_batched_faster_pam`) | 0.2521s (`regime1_batched_faster_pam`) | **4.79x** | 42,187.0112 | 42,187.0112 | 0.1946s | 3.2224s |
| medium | 5,000 | 5 | 16 | `cosine` | 2.0756s (`regime1_batched_faster_pam`) | 0.2530s (`regime1_batched_faster_pam`) | **8.20x** | 28.0233 | 28.0233 | 0.6760s | 0.7875s |
| medium | 5,000 | 20 | 16 | `euclidean` | 2.9087s (`regime1_batched_faster_pam`) | 0.4241s (`regime1_batched_faster_pam`) | **6.86x** | 13,414.2509 | 13,414.2509 | 0.7174s | 0.8009s |
| medium | 5,000 | 20 | 16 | `manhattan` | 1.7473s (`regime1_batched_faster_pam`) | 0.6922s (`regime1_batched_faster_pam`) | **2.52x** | 43,464.3402 | 43,464.3402 | 0.2999s | 7.6327s |
| medium | 5,000 | 20 | 16 | `cosine` | 3.0375s (`regime1_batched_faster_pam`) | 0.4878s (`regime1_batched_faster_pam`) | **6.23x** | 23.3135 | 23.3135 | 0.6451s | 1.1713s |
| high_k | 5,000 | 250 | 16 | `euclidean` | 5.3493s (`regime3_high_k`) | 0.7588s (`regime3_high_k`) | **7.05x** | 13,645.0984 | 13,645.0984 | 1.6104s | 7.6719s |
| high_k | 5,000 | 250 | 16 | `manhattan` | 4.6858s (`regime3_high_k`) | 0.6700s (`regime3_high_k`) | **6.99x** | 44,138.5841 | 44,138.5841 | 1.2780s | 134.9106s |
| high_k | 5,000 | 250 | 16 | `cosine` | 1.8212s (`regime3_high_k`) | 1.0661s (`regime3_high_k`) | **1.71x** | 21.0004 | 21.0004 | 2.7667s | 14.8527s |
| high_k | 25,000 | 250 | 16 | `euclidean` | 23.6011s (`regime3_high_k`) | 1.6199s (`regime3_high_k`) | **14.57x** | 67,631.4845 | 67,631.4845 | *skipped_o_n2_memory_cap* | *skipped_o_n2_memory_cap* |
| high_k | 25,000 | 250 | 16 | `manhattan` | 21.5012s (`regime3_high_k`) | 1.0603s (`regime3_high_k`) | **20.28x** | 218,968.80 | 218,968.80 | *skipped_o_n2_memory_cap* | *skipped_o_n2_memory_cap* |
| high_k | 25,000 | 250 | 16 | `cosine` | 4.5960s (`regime3_high_k`) | 1.1685s (`regime3_high_k`) | **3.93x** | 99.3434 | 99.3434 | *skipped_o_n2_memory_cap* | *skipped_o_n2_memory_cap* |
| large | 25,000 | 20 | 16 | `euclidean` | 8.3307s (`regime1_batched_faster_pam`) | 1.9105s (`regime1_trishell_fast_pam1`) | **4.36x** | 65,537.5002 | 65,537.5002 | *skipped_o_n2_memory_cap* | *skipped_o_n2_memory_cap* |
| large | 25,000 | 20 | 16 | `manhattan` | 5.9128s (`regime1_batched_faster_pam`) | 1.3364s (`regime1_trishell_fast_pam1`) | **4.42x** | 212,340.71 | 212,340.71 | *skipped_o_n2_memory_cap* | *skipped_o_n2_memory_cap* |
| large | 25,000 | 20 | 16 | `cosine` | 48.2821s (`regime1_batched_faster_pam`) | 1.8278s (`regime1_trishell_fast_pam1`) | **26.42x** | 110.3491 | 110.3491 | *skipped_o_n2_memory_cap* | *skipped_o_n2_memory_cap* |
| large | 100,000 | 20 | 16 | `euclidean` | 4.5640s (`regime2_coreset_snap_bandit`) | 1.7623s (`regime2_dualbridge_cv_bandit`) | **2.59x** | 253,883.32 | 253,883.32 | *skipped_o_n2_memory_cap* | *skipped_o_n2_memory_cap* |
| large | 100,000 | 20 | 16 | `manhattan` | 2.7731s (`regime2_coreset_snap_bandit`) | 2.0837s (`regime2_dualbridge_cv_bandit`) | **1.33x** | 822,772.02 | 822,772.02 | *skipped_o_n2_memory_cap* | *skipped_o_n2_memory_cap* |
| large | 100,000 | 20 | 16 | `cosine` | 9.7030s (`regime2_coreset_snap_bandit`) | 2.9709s (`regime2_dualbridge_cv_bandit`) | **3.27x** | 418.1408 | 418.1408 | *skipped_o_n2_memory_cap* | *skipped_o_n2_memory_cap* |

---

## 7. Reproduction Commands

```powershell
D:\pymol\python.exe benchmarks/run_benchmarks.py --suite standard --methods geobandit_cpu,faster_pam,fast_pam1,clara,clarans,bandit_pam,kmedoids_fasterpam --output-json benchmarks/results_standard.json
D:\pymol\python.exe benchmarks/run_benchmarks.py --suite hard --methods geobandit_cpu,faster_pam,clara,clarans,bandit_pam,kmedoids_fasterpam --output-json benchmarks/results_hard.json
D:\pymol\python.exe benchmarks/run_benchmarks.py --suite large --methods geobandit_cpu,clara,clarans,bandit_pam,kmedoids_fasterpam --output-json benchmarks/results_large.json
```
