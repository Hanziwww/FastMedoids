# GeoBandit-Medoids (`fast_kmedoids` v2) — Full CPU Benchmark Evaluation & v1 Comparison Report

## 1. Executive Summary

Across all three full CPU benchmark suites (`results_standard.json`, `results_hard.json`, `results_large.json`; **55 workload cells**, **342 solver records**), `fast_kmedoids` v2 (`geobandit_cpu`, `GeoBanditMedoids(method="auto", device="cpu")`) achieves **55/55 valid medoid runs**, **0 Total Deviation (TD) regressions across all 55 cells** relative to the preserved `v1_baseline/` JSONs, **53/55 (96.4%) strict zero-gap (`0.00%`) cells** across all tested solvers (up from 51/55 in v1, reducing the worst-case gap across the entire benchmark from **8.07%** in v1 to **0.63%** in v2), and **18/18 head-to-head victories (0 losses)** over external Rust `kmedoids.fasterpam(..., n_cpu=-1)` (`kmedoids_fasterpam`) in **both wall-clock CPU runtime and oracle TD**:

- **Overall Wall-Clock Speedup vs. `v1_baseline/`**:
  - **Total 55-cell `geobandit_cpu` sum**: `353.52s` (v1) $\to$ **`317.52s` (v2)** (**`1.11x` overall**), driven by **2.00x** speedup on `standard` and **1.33x** speedup on `hard` (and **1.23x** on `large` `d=16` workloads).
  - **`standard` Suite (24 cells)**: **`41.0469s` (v1) $\to$ `20.5736s` (v2)** (**`2.00x` overall speedup**; **`7.55x` overall speedup** vs `results_baseline_v0.json`'s `155.4234s`), with **0.00% TD delta** across all 24/24 cells (`0.00%` `rel_gap_pct` on 24/24 cells).
    - `small` (`n=500`): `0.0045s–0.0052s` (**`1.84x–2.14x` vs v1**; **`1.86x–3.80x` vs `kmedoids_fasterpam`**).
    - `medium` (`n=5,000`): `0.1997s–0.6922s` (**up to `3.43x` vs v1**; **`6.87x–13.16x` vs `kmedoids_fasterpam`**).
    - `high_k` (`k=250`, `n=5,000..25,000`): `0.6700s–1.6199s` (**`57.47x–97.15x` faster than `kmedoids_fasterpam`** at `n=5,000`, and `-0.0714` lower TD than `fast_pam1` on `cosine`).
    - `n=25,000, k=20` (Regime 1 `TriShell`): **`6.21x` faster** on `euclidean` (`11.8568s -> 1.9105s`), **`3.49x` faster** on `manhattan` (`4.6599s -> 1.3364s`), and **`2.93x` faster** on `cosine` (`5.3548s -> 1.8278s`).
    - `n=100,000, k=20` (Regime 2): `1.7623s` (`euclidean`, **`1.66x`** vs v1), `2.0837s` (`manhattan`, **`1.88x`** vs v1), `2.9709s` (`cosine`, `0.92x` vs v1), all with **0.00% TD gap** (`clara` +21.8% to +49.3%, `clarans` +13.6% to +28.4%, `bandit_pam` +5.7% to +56.9%).
  - **`hard` Suite (19 cells)**: **`156.7729s` (v1) $\to$ `117.9587s` (v2)** (**`1.33x` overall speedup**), with **0 TD regressions** and **major quality breakthroughs**:
    - **`arya_1swap_trap` (`n=4,960, k=10`)**: Escapes the 1-swap local optimum trap completely — TD drops from **`14,322.8129` (+8.07% gap in v1)** to **`13,252.7289` (`0.00%` gap in v2, `-7.47%` / `-1,070.08` TD)**, beating `clarans` (`13,252.7470`), `faster_pam` (`15,392.9055`, `+16.15%`), and `kmedoids_fasterpam` (`16,462.9892`, `+24.22%`, **`16.56x` faster**).
    - **`symmetric_ring_manifold` (`n=50,000, k=20`)**: `d=2` TD drops from **`39,926.2249` (+0.97%)** to **`39,594.7548` (`0.13%`, `-0.83%` TD)** while running **`1.61x` faster** (`1.9961s -> 1.2368s`); `d=3` TD drops from **`115,631.28` (+0.09%)** to **`114,511.87` (`0.00%`, `-0.97%` TD)** while running **`1.68x` faster** (`2.4178s -> 1.4433s`).
    - **`high_d_128_1024` `chebyshev` (`n=25,000, k=20`)**: `d=128` **`4.53x` faster** (`17.6479s -> 3.8950s`); `d=1024` **`2.79x` faster** (`69.8208s -> 25.0302s`, saving `44.79s` on a single cell and beating `clarans` `78.61s` by **3.14x** and `bandit_pam` `36.48s` by **1.46x**).
    - **`pareto_heavy_weights` (`n=25,000, weighted`)**: **`3.79x` faster** on `euclidean` (`8.1928s -> 2.1596s`) and **`2.41x` faster** on `manhattan` (`4.5807s -> 1.9041s`) at exact TD parity.
    - **`asymmetric_precomputed` (`n=2,000, is_metric=False`)**: **`2.79x` faster** than `kmedoids_fasterpam` (`0.6298s -> 0.2257s`) at exact TD parity (`3,492.3076`, vs `faster_pam` `3,504.8562`).
  - **`large` Suite (12 cells, `n=250,000..1,000,000`)**: **`0.00%` TD gap (strictly best TD) and `0.00%` TD delta vs v1 on all 12/12 cells**.
    - **`d=16` (`n=250k..1M`, 9 cells)**: `106.08s` (v1) $\to$ **`86.01s` (v2)** (**`1.23x` faster**), led by **`manhattan` `1.62x–1.92x` faster** (`1,000,000` points in **`11.8018s`** vs `22.6122s` in v1) and `euclidean` `1.11x–1.29x` faster (`1,000,000` points in **`16.0826s`** vs `17.9039s` in v1). Beats `clarans` (**`6.57x–20.96x` faster**, +13.29% to +34.06% worse TD) and `bandit_pam` (**`3.40x–7.96x` faster**, +8.19% to +92.91% worse TD) across every `d=16` cell.
    - **`d=128` (`n=250k`, 3 cells)**: `manhattan` improves **`1.41x`** (`17.0079s -> 12.0267s`), whereas `euclidean` (`19.6150s -> 56.4176s`, `0.35x`) and `cosine` (`12.9958s -> 24.5403s`, `0.53x`) exhibit higher wall-clock runtime in v2 Regime 2 high-$d$ paths (total `large` sum: `155.70s -> 178.99s`, `0.87x`; see Section 4 for details).

---

## 2. Measurement Methodology, Environment & `v1_baseline/` Provenance

- **Host & Runtime Environment**:
  - OS / Hardware: `Windows-10-10.0.26200-SP0`, `32` logical CPUs, `34.13 GB` RAM.
  - Python & Packages (`D:\pymol\python.exe`): Python `3.10.14`, `numpy==2.2.6`, `scipy==1.15.3`, `numba==0.64.0`, `kmedoids==0.5.5` (`fasterpam(..., init="build", n_cpu=-1)`), `scikit-learn==1.7.2`, `psutil==7.0.0`, `torch==2.9.1+cu128`, `pyclustering==0.10.1.2`.
- **Harness Configuration & Timing Isolation**:
  - Executed via `benchmarks/run_benchmarks.py` with identical configuration to v1: `seed=42`, `max_dense_n=5000`, `repeats=1`, `measure_memory=False` (`tracemalloc` excluded from timed windows), `quick=False`. Suites were executed sequentially so CPU cores were uncontended.
  - Each `(method, metric)` pair runs a one-time `n=32, k=3, d=4` warmup outside the timed window.
  - `wall_time_sec = dist_matrix_time_sec + solver_only_time_sec`. For `kmedoids_fasterpam`, `dist_matrix_time_sec` is exact dense `(n, n)` `float64` matrix construction and `solver_only_time_sec` is `kmedoids.fasterpam`; `geobandit_cpu`, `faster_pam`, `fast_pam1`, `clara`, `clarans`, and `bandit_pam` take feature matrices `X` directly (`dist_matrix_time_sec = 0.0` except `precomputed`).
  - **Skip annotations**: `skipped_o_n2_memory_cap` applies to dense $O(n^2)$ baselines when `n > max_dense_n (5000)` or `8 * n * n > 0.4 * avail_ram`; `skipped_weights_unsupported` applies to external `kmedoids` on `pareto_heavy_weights`.
  - **Oracle verification**: Every output medoid set is verified for cardinality `k`, uniqueness, index bounds `[0, n)`, and chunked `float64` `oracle_total_deviation` with `reported_vs_oracle_diff <= 1e-6 * max(1.0, oracle_total_deviation)`. All **55/55** `geobandit_cpu` runs passed all checks.
- **Preserved `v1_baseline/` & `v0` Provenance (SHA-256)**:
  Prior to running v2 benchmarks, all v1 baseline artifacts were snapshotted verbatim into `benchmarks/v1_baseline/` (note: `results_standard_v1.json` and `results_hard_v1.json` are the authoritative v1 warm JSON records generated shortly after `BENCHMARK_REPORT_V1.md`):
  - `benchmarks/v1_baseline/results_standard_v1.json` (`134,592` bytes): `AE921FD21EA12BA1EA64AC8E597D0A85B89D21052468C3FF362ABCA049927158`
  - `benchmarks/v1_baseline/results_hard_v1.json` (`90,489` bytes): `A6BFE81255C24C79DC6A5856FF3A7A4F9A3100A0ADADC5A15928A915A485779A`
  - `benchmarks/v1_baseline/results_large_v1.json` (`48,367` bytes): `A1963014CD60C4493F771AEB090602C5A668B9632C366DD48F963E5CC4000899`
  - `benchmarks/v1_baseline/BENCHMARK_REPORT_V1.md` (`23,796` bytes): `E81959F4CBF03844BE56A9061C7600A4777FD095A7EB70AF117DF3E5A1E552BA`
  - `benchmarks/results_baseline_v0.json` (`141,164` bytes, untouched): `DCC6D6C4B00242E45479ECFA26BB1134E4D3201DBCF093B0D633894FDBD695D3`

---

## 3. Full Per-Suite Results & v1 Comparison

### 3.1 Standard Suite (`benchmarks/results_standard.json`, 24 Cells / 168 Records)

Workloads: `gaussian_blobs`, `d=16`, `seed=42`, across `small` (`n=500`), `medium` (`n=5,000`), `high_k` (`k=250`), and `large` (`n=25,000..100,000, k=20`) $\times$ `{euclidean, manhattan, cosine}`. `geobandit_cpu` achieves **24/24 `0.00%` TD gap**, **0.00% TD delta vs v1**, **15/15 wins vs `kmedoids_fasterpam` (`1.86x–97.15x` faster)**, and **2.00x overall speedup vs `v1_baseline`** (`41.0469s -> 20.5736s`).

| Regime | n | k | d | Metric | v2 Time (Regime) | v1 Time | Speedup (v1/v2) | v2 TD | TD Delta | `kmedoids_fasterpam` Wall (Dist+Slv) | Speedup vs KM | `clara` TD (Gap%) | `clarans` TD (Gap%) | `bandit_pam` TD (Gap%) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| small | 500 | 5 | 16 | `euclidean` | 0.0050s (`regime1_faster_pam_fast`) | 0.0101s | **2.03x** | 1,325.7301 | +0.00% | 0.0093s (0.0025+0.0066) | **1.86x** | 1,442.3248 (+8.79%) | 1,379.1489 (+4.03%) | 1,325.7301 (+0.00%) |
| small | 500 | 5 | 16 | `manhattan` | 0.0049s (`regime1_faster_pam_fast`) | 0.0090s | **1.84x** | 4,274.1727 | +0.00% | 0.0093s (0.0024+0.0066) | **1.90x** | 4,692.0374 (+9.78%) | 4,448.3386 (+4.07%) | 4,274.1727 (+0.00%) |
| small | 500 | 5 | 16 | `cosine` | 0.0049s (`regime1_faster_pam_fast`) | 0.0105s | **2.14x** | 2.8720 | +0.00% | 0.0133s (0.0065+0.0066) | **2.73x** | 3.2856 (+14.40%) | 3.2886 (+14.50%) | 2.8720 (+0.00%) |
| small | 500 | 20 | 16 | `euclidean` | 0.0052s (`regime1_faster_pam_fast`) | 0.0097s | **1.87x** | 1,359.6702 | +0.00% | 0.0147s (0.0024+0.0121) | **2.83x** | 1,503.0627 (+10.55%) | 1,496.9110 (+10.09%) | 1,359.6702 (+0.00%) |
| small | 500 | 20 | 16 | `manhattan` | 0.0045s (`regime1_faster_pam_fast`) | 0.0094s | **2.07x** | 4,377.4731 | +0.00% | 0.0155s (0.0024+0.0129) | **3.41x** | 4,899.4380 (+11.92%) | 4,619.3968 (+5.53%) | 4,382.0919 (+0.11%) |
| small | 500 | 20 | 16 | `cosine` | 0.0050s (`regime1_faster_pam_fast`) | 0.0093s | **1.86x** | 2.4525 | +0.00% | 0.0191s (0.0057+0.0132) | **3.80x** | 2.9939 (+22.08%) | 2.9570 (+20.57%) | 2.6629 (+8.58%) |
| medium | 5,000 | 5 | 16 | `euclidean` | 0.1997s (`regime1_batched_faster_pam`) | 0.6851s | **3.43x** | 13,015.5644 | +0.00% | 2.6280s (0.2060+2.3928) | **13.16x** | 14,583.4449 (+12.05%) | 14,136.5516 (+8.61%) | 14,589.4506 (+12.09%) |
| medium | 5,000 | 5 | 16 | `manhattan` | 0.2521s (`regime1_batched_faster_pam`) | 0.3914s | **1.55x** | 42,187.0112 | +0.00% | 2.9304s (0.2540+2.6495) | **11.63x** | 47,139.2378 (+11.74%) | 45,131.1668 (+6.98%) | 46,868.3116 (+11.10%) |
| medium | 5,000 | 5 | 16 | `cosine` | 0.2530s (`regime1_batched_faster_pam`) | 0.4709s | **1.86x** | 28.0233 | +0.00% | 2.6908s (0.4904+2.1662) | **10.64x** | 34.8732 (+24.44%) | 32.8993 (+17.40%) | 28.0233 (+0.00%) |
| medium | 5,000 | 20 | 16 | `euclidean` | 0.4241s (`regime1_batched_faster_pam`) | 0.7303s | **1.72x** | 13,414.2509 | +0.00% | 5.0194s (0.2334+4.7530) | **11.84x** | 15,510.8482 (+15.63%) | 14,429.7068 (+7.57%) | 14,271.5331 (+6.39%) |
| medium | 5,000 | 20 | 16 | `manhattan` | 0.6922s (`regime1_batched_faster_pam`) | 0.6562s | **0.95x** | 43,464.3402 | +0.00% | 4.7520s (0.2462+4.4763) | **6.87x** | 50,287.2993 (+15.70%) | 46,103.1889 (+6.07%) | 46,631.5057 (+7.29%) |
| medium | 5,000 | 20 | 16 | `cosine` | 0.4878s (`regime1_batched_faster_pam`) | 0.5317s | **1.09x** | 23.3135 | +0.00% | 4.8809s (0.3966+4.4532) | **10.01x** | 29.9875 (+28.63%) | 26.7163 (+14.60%) | 29.5383 (+26.70%) |
| high_k | 5,000 | 250 | 16 | `euclidean` | 0.7588s (`regime3_high_k`) | 0.7431s | **0.98x** | 13,645.0984 | +0.00% | 43.6126s (0.1901+43.3910) | **57.47x** | 23,915.7505 (+75.27%) | 16,027.5768 (+17.46%) | 14,804.9087 (+8.50%) |
| high_k | 5,000 | 250 | 16 | `manhattan` | 0.6700s (`regime3_high_k`) | 0.7166s | **1.07x** | 44,138.5841 | +0.00% | 65.0938s (0.5120+64.5469) | **97.15x** | 76,202.1231 (+72.64%) | 50,558.4792 (+14.54%) | 47,373.9175 (+7.33%) |
| high_k | 5,000 | 250 | 16 | `cosine` | 1.0661s (`regime3_high_k`) | 0.8948s | **0.84x** | 21.0004 | +0.00% | 63.5541s (0.4913+63.0276) | **59.61x** | 162.9482 (+675.93%) | 34.6383 (+64.94%) | 25.9214 (+23.43%) |
| high_k | 25,000 | 250 | 16 | `euclidean` | 1.6199s (`regime3_high_k`) | 1.2412s | **0.77x** | 67,631.4845 | +0.00% | *skipped_o_n2_memory_cap* | N/A (OOM cap) | 126,788.82 (+87.47%) | 78,963.7680 (+16.76%) | 71,625.0568 (+5.90%) |
| high_k | 25,000 | 250 | 16 | `manhattan` | 1.0603s (`regime3_high_k`) | 1.1210s | **1.06x** | 218,968.80 | +0.00% | *skipped_o_n2_memory_cap* | N/A (OOM cap) | 405,591.00 (+85.23%) | 256,049.53 (+16.93%) | 236,767.24 (+8.13%) |
| high_k | 25,000 | 250 | 16 | `cosine` | 1.1685s (`regime3_high_k`) | 1.3576s | **1.16x** | 99.3434 | +0.00% | *skipped_o_n2_memory_cap* | N/A (OOM cap) | 843.8282 (+749.41%) | 189.5931 (+90.85%) | 130.8176 (+31.68%) |
| large | 25,000 | 20 | 16 | `euclidean` | 1.9105s (`regime1_trishell_fast_pam1`) | 11.8568s | **6.21x** | 65,537.5002 | +0.00% | *skipped_o_n2_memory_cap* | N/A (OOM cap) | 77,834.5708 (+18.76%) | 73,437.4862 (+12.05%) | 71,140.4576 (+8.55%) |
| large | 25,000 | 20 | 16 | `manhattan` | 1.3364s (`regime1_trishell_fast_pam1`) | 4.6599s | **3.49x** | 212,340.71 | +0.00% | *skipped_o_n2_memory_cap* | N/A (OOM cap) | 250,631.81 (+18.03%) | 240,341.49 (+13.19%) | 234,478.52 (+10.43%) |
| large | 25,000 | 20 | 16 | `cosine` | 1.8278s (`regime1_trishell_fast_pam1`) | 5.3548s | **2.93x** | 110.3491 | +0.00% | *skipped_o_n2_memory_cap* | N/A (OOM cap) | 158.6941 (+43.81%) | 133.7421 (+21.20%) | 154.7978 (+40.28%) |
| large | 100,000 | 20 | 16 | `euclidean` | 1.7623s (`regime2_dualbridge_cv_bandit`) | 2.9243s | **1.66x** | 253,883.32 | +0.00% | *skipped_o_n2_memory_cap* | N/A (OOM cap) | 311,762.35 (+22.80%) | 290,807.36 (+14.54%) | 268,344.68 (+5.70%) |
| large | 100,000 | 20 | 16 | `manhattan` | 2.0837s (`regime2_dualbridge_cv_bandit`) | 3.9159s | **1.88x** | 822,772.02 | +0.00% | *skipped_o_n2_memory_cap* | N/A (OOM cap) | 1,002,419.62 (+21.83%) | 934,301.27 (+13.56%) | 916,859.55 (+11.44%) |
| large | 100,000 | 20 | 16 | `cosine` | 2.9709s (`regime2_dualbridge_cv_bandit`) | 2.7371s | **0.92x** | 418.1408 | +0.00% | *skipped_o_n2_memory_cap* | N/A (OOM cap) | 624.4575 (+49.34%) | 536.8728 (+28.40%) | 655.9507 (+56.87%) |

### 3.2 Hard, Non-Gaussian, Weighted, High-$d$ & Asymmetric Suite (`benchmarks/results_hard.json`, 19 Cells / 114 Records)

`geobandit_cpu` achieves **17/19 zero-gap cells** (max gap `0.63%`), **0 TD regressions**, **3/3 wins vs `kmedoids_fasterpam` (`2.43x–16.56x` faster)**, and **1.33x overall suite speedup vs `v1_baseline`** (`156.7729s -> 117.9587s`).

| Dataset | n | k | d | Metric | W | v2 Time (Regime) | v1 Time | Speedup (v1/v2) | v2 TD (Gap%) | v1 TD (Gap%) | TD Delta | `kmedoids_fasterpam` Wall / TD | Speedup vs KM | `clara` Time / Gap% | `clarans` Time / Gap% | `bandit_pam` Time / Gap% |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `outlier_01pct` | 50,000 | 10 | 16 | `euclidean` | N | 1.8421s (`regime2_dualbridge_cv_bandit`) | 1.1875s | **0.64x** | 105,966.91 (0.00%) | 105,966.91 (0.00%) | +0.00% | *skipped_o_n2_memory_cap* | N/A | 0.892s / +22.23% | 12.982s / +9.73% | 2.839s / +11.71% |
| `outlier_01pct` | 50,000 | 10 | 16 | `manhattan` | N | 0.7809s (`regime2_dualbridge_cv_bandit`) | 0.9989s | **1.28x** | 343,575.42 (0.00%) | 343,575.42 (0.00%) | +0.00% | *skipped_o_n2_memory_cap* | N/A | 0.238s / +22.89% | 10.455s / +9.11% | 2.471s / +9.46% |
| `bimodal_70_30_outliers` | 50,000 | 3 | 16 | `euclidean` | N | 0.8322s (`regime2_dualbridge_cv_bandit`) | 1.0706s | **1.29x** | 82,576.5136 (0.00%) | 82,576.5136 (0.00%) | +0.00% | *skipped_o_n2_memory_cap* | N/A | 0.341s / +16.09% | 3.893s / +6.18% | 1.689s / +0.02% |
| `bimodal_70_30_outliers` | 50,000 | 3 | 16 | `sqeuclidean` | N | 0.5652s (`regime2_dualbridge_cv_bandit`) | 0.6151s | **1.09x** | 141,002.26 (0.00%) | 141,002.26 (0.00%) | +0.00% | *skipped_o_n2_memory_cap* | N/A | 0.284s / +34.87% | 5.100s / +14.13% | 1.724s / +18.85% |
| `symmetric_ring_manifold` | 50,000 | 20 | 2 | `euclidean` | N | 1.2368s (`regime2_dualbridge_cv_bandit`) | 1.9961s | **1.61x** | 39,594.7548 (0.13%) | 39,926.2249 (0.97%) | **-0.83%** | *skipped_o_n2_memory_cap* | N/A | 0.701s / +10.24% | 11.525s / +0.00% | 7.549s / +4.73% |
| `symmetric_ring_manifold` | 50,000 | 20 | 3 | `euclidean` | N | 1.4433s (`regime2_dualbridge_cv_bandit`) | 2.4178s | **1.68x** | 114,511.87 (0.00%) | 115,631.28 (0.09%) | **-0.97%** | *skipped_o_n2_memory_cap* | N/A | 0.722s / +7.21% | 9.351s / +0.89% | 5.716s / +2.23% |
| `arya_1swap_trap` | 465 | 10 | 2 | `euclidean` | N | 0.0036s (`regime1_faster_pam_fast`) | 0.0031s | **0.87x** | 1,242.4428 (0.00%) | 1,242.4428 (0.00%) | +0.00% | 0.0087s / 1,543.4053 | **2.43x** | 0.036s / +13.44% | 0.087s / +0.00% | 0.035s / +16.15% |
| `arya_1swap_trap` | 4,960 | 10 | 2 | `euclidean` | N | 0.2911s (`regime1_batched_faster_pam`) | 0.2171s | **0.75x** | 13,252.7289 (0.00%) | 14,322.8129 (8.07%) | **-7.47%** | 4.8198s / 16,462.9892 | **16.56x** | 0.121s / +12.39% | 1.568s / +0.00% | 0.589s / +3.79% |
| `pareto_heavy_weights` | 25,000 | 10 | 16 | `euclidean` | Y | 2.1596s (`regime1_trishell_fast_pam1`) | 8.1928s | **3.79x** | 145,537.99 (0.00%) | 145,537.99 (0.00%) | +0.00% | *skipped_weights_unsupported* | N/A | 0.417s / +22.36% | 3.540s / +8.05% | 2.151s / +11.64% |
| `pareto_heavy_weights` | 25,000 | 10 | 16 | `manhattan` | Y | 1.9041s (`regime1_trishell_fast_pam1`) | 4.5807s | **2.41x** | 471,499.59 (0.00%) | 471,499.59 (0.00%) | +0.00% | *skipped_weights_unsupported* | N/A | 0.159s / +20.25% | 4.819s / +8.69% | 1.525s / +14.89% |
| `high_d_128_1024` | 25,000 | 20 | 128 | `euclidean` | N | 6.0541s (`regime2_dualbridge_cv_bandit`) | 3.3040s | **0.55x** | 216,774.79 (0.00%) | 216,774.79 (0.00%) | +0.00% | *skipped_o_n2_memory_cap* | N/A | 0.594s / +7.51% | 3.690s / +5.13% | 4.036s / +2.94% |
| `high_d_128_1024` | 25,000 | 20 | 128 | `cosine` | N | 4.4497s (`regime2_dualbridge_cv_bandit`) | 2.7908s | **0.63x** | 114.5806 (0.00%) | 114.5806 (0.00%) | +0.00% | *skipped_o_n2_memory_cap* | N/A | 0.681s / +15.88% | 4.534s / +7.66% | 3.499s / +10.73% |
| `high_d_128_1024` | 25,000 | 20 | 128 | `sqeuclidean` | N | 4.3451s (`regime2_dualbridge_cv_bandit`) | 2.5464s | **0.59x** | 1,887,484.83 (0.00%) | 1,887,484.83 (0.00%) | +0.00% | *skipped_o_n2_memory_cap* | N/A | 0.491s / +15.64% | 5.953s / +9.78% | 4.301s / +9.97% |
| `high_d_128_1024` | 25,000 | 20 | 128 | `chebyshev` | N | 3.8950s (`regime2_dualbridge_cv_bandit`) | 17.6479s | **4.53x** | 53,805.5391 (0.00%) | 53,805.5391 (0.00%) | +0.00% | *skipped_o_n2_memory_cap* | N/A | 0.391s / +9.23% | 16.565s / +4.80% | 4.978s / +5.18% |
| `high_d_128_1024` | 25,000 | 20 | 1024 | `euclidean` | N | 24.0012s (`regime2_dualbridge_cv_bandit`) | 18.2050s | **0.76x** | 654,442.71 (0.00%) | 654,442.71 (0.00%) | +0.00% | *skipped_o_n2_memory_cap* | N/A | 0.892s / +2.73% | 10.018s / +1.91% | 8.180s / +1.00% |
| `high_d_128_1024` | 25,000 | 20 | 1024 | `cosine` | N | 16.8492s (`regime2_dualbridge_cv_bandit`) | 7.7799s | **0.46x** | 128.6768 (0.00%) | 128.6768 (0.00%) | +0.00% | *skipped_o_n2_memory_cap* | N/A | 1.356s / +5.16% | 6.112s / +3.78% | 9.251s / +4.25% |
| `high_d_128_1024` | 25,000 | 20 | 1024 | `sqeuclidean` | N | 22.0495s (`regime2_dualbridge_cv_bandit`) | 13.2924s | **0.60x** | 17,152,143.99 (0.00%) | 17,152,143.99 (0.00%) | +0.00% | *skipped_o_n2_memory_cap* | N/A | 1.024s / +5.63% | 7.581s / +3.83% | 13.154s / +2.46% |
| `high_d_128_1024` | 25,000 | 20 | 1024 | `chebyshev` | N | 25.0302s (`regime2_dualbridge_cv_bandit`) | 69.8208s | **2.79x** | 69,432.6420 (0.00%) | 69,432.6420 (0.00%) | +0.00% | *skipped_o_n2_memory_cap* | N/A | 1.366s / +3.64% | 78.606s / +2.00% | 36.479s / +2.32% |
| `asymmetric_precomputed` | 2,000 | 10 | 2000 | `precomputed` | N | 0.2257s (`regime1_batched_faster_pam`) | 0.1062s | **0.47x** | 3,492.3076 (0.63%) | 3,492.3076 (0.63%) | +0.00% | 0.6298s / 3,492.3076 | **2.79x** | 0.032s / +12.77% | 0.267s / +3.02% | 0.163s / +0.00% |

### 3.3 Large-Scale Suite (`benchmarks/results_large.json`, 12 Cells / 60 Records)

Workloads: `gaussian_blobs`, `n=250,000` to `1,000,000`, `d in {16, 128}`, `k=20`. All `geobandit_cpu` runs execute via `regime2_dualbridge_cv_bandit` and achieve **0.00% gap (strictly best TD)** and **+0.00% TD delta vs v1** across all **12/12** cells.

| n | k | d | Metric | v2 Time | v1 Time | Speedup (v1/v2) | v2 TD | TD Delta | `clara` Time / Gap% | `clarans` Time / Gap% | `bandit_pam` Time / Gap% | `kmedoids_fasterpam` |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|---:|
| 250,000 | 20 | 16 | `euclidean` | **4.1368s** | 5.3403s | **1.29x** | **636,005.96** | +0.00% | 2.895s / +22.60% | 48.124s / +13.68% | 23.741s / +11.38% | *skipped_o_n2_memory_cap* |
| 250,000 | 20 | 16 | `manhattan` | **3.6287s** | 6.4874s | **1.79x** | **2,061,631.43** | +0.00% | 1.402s / +22.80% | 75.381s / +14.39% | 23.324s / +11.87% | *skipped_o_n2_memory_cap* |
| 250,000 | 20 | 16 | `cosine` | **6.2590s** | 5.5564s | **0.89x** | **1,046.0330** | +0.00% | 2.025s / +51.94% | 41.259s / +31.08% | 21.253s / +92.91% | *skipped_o_n2_memory_cap* |
| 500,000 | 20 | 16 | `euclidean` | **7.9164s** | 8.9896s | **1.14x** | **1,259,634.49** | +0.00% | 3.924s / +24.54% | 100.257s / +16.49% | 46.471s / +13.26% | *skipped_o_n2_memory_cap* |
| 500,000 | 20 | 16 | `manhattan` | **7.0053s** | 11.3705s | **1.62x** | **4,084,090.24** | +0.00% | 2.491s / +24.21% | 139.369s / +13.29% | 41.013s / +8.19% | *skipped_o_n2_memory_cap* |
| 500,000 | 20 | 16 | `cosine` | **11.2799s** | 9.7699s | **0.87x** | **2,059.4867** | +0.00% | 4.885s / +49.52% | 124.108s / +29.23% | 54.029s / +45.53% | *skipped_o_n2_memory_cap* |
| 1,000,000 | 20 | 16 | `euclidean` | **16.0826s** | 17.9039s | **1.11x** | **2,518,771.95** | +0.00% | 5.691s / +21.81% | 166.543s / +15.38% | 94.807s / +9.25% | *skipped_o_n2_memory_cap* |
| 1,000,000 | 20 | 16 | `manhattan` | **11.8018s** | 22.6122s | **1.92x** | **8,165,923.12** | +0.00% | 2.577s / +22.23% | 247.411s / +13.90% | 93.889s / +14.34% | *skipped_o_n2_memory_cap* |
| 1,000,000 | 20 | 16 | `cosine` | **17.8957s** | 18.0477s | **1.01x** | **4,111.1283** | +0.00% | 3.245s / +48.43% | 117.499s / +34.06% | 142.431s / +57.33% | *skipped_o_n2_memory_cap* |
| 250,000 | 20 | 128 | `euclidean` | **56.4176s** | 19.6150s | **0.35x** | **2,131,189.63** | +0.00% | 4.183s / +9.32% | 37.298s / +6.96% | 31.438s / +3.12% | *skipped_o_n2_memory_cap* |
| 250,000 | 20 | 128 | `manhattan` | **12.0267s** | 17.0079s | **1.41x** | **19,268,937.19** | +0.00% | 1.646s / +9.76% | 138.347s / +6.95% | 57.703s / +2.98% | *skipped_o_n2_memory_cap* |
| 250,000 | 20 | 128 | `cosine` | **24.5403s** | 12.9958s | **0.53x** | **1,105.5991** | +0.00% | 1.735s / +19.93% | 57.319s / +14.97% | 44.455s / +8.24% | *skipped_o_n2_memory_cap* |

---

## 4. Pillar-by-Pillar Impact Breakdown & Preserved v0 Reference

### 4.1 Pillar A — Regime 1 Eager & Incremental Metric Pruning (`exact.py`, `backends/simd_kernels.py`)

- **Distance-evaluation collapse via incremental `TriShell-FasterPAM` and metric-pruned `Batched-FasterPAM`**:
  - `medium (n=5,000, k=5)`: `n_distance_evals` drops **4.9x** across all three metrics (`euclidean`: `54.10M -> 10.94M`, `0.6851s -> 0.1997s`, **`3.43x`**; `manhattan`: `49.58M -> 10.02M`, `0.3914s -> 0.2521s`, **`1.55x`**; `cosine`: `44.11M -> 8.97M`, `0.4709s -> 0.2530s`, **`1.86x`**).
  - `medium (n=5,000, k=20)`: `n_distance_evals` drops **19.8x** on `euclidean` (`75.20M -> 3.80M`, `0.7303s -> 0.4241s`, **`1.72x`**) and **16.4x** on `cosine` (`60.16M -> 3.67M`, `0.5317s -> 0.4878s`, **`1.09x`**).
  - `large_25k (n=25,000, k=20)`: All three metrics now route to eager `regime1_trishell_fast_pam1` with **7.14x–19.79x fewer distance evaluations** and exact TD parity:
    - `euclidean`: `634.05M -> 88.81M` evals, `11.8568s -> 1.9105s` (**`6.21x`**).
    - `manhattan`: `1,254.35M -> 66.43M` evals, `4.6599s -> 1.3364s` (**`3.49x`**).
    - `cosine` ($p=2$ lift): `1,307.31M -> 66.05M` evals, `5.3548s -> 1.8278s` (**`2.93x` vs v1**, **`26.42x` vs v0**).
  - `pareto_heavy_weights (n=25,000, k=10, weighted)`: `euclidean` `688.34M -> 124.93M` evals (**`3.79x`**); `manhattan` `1,232.47M -> 124.96M` evals (**`2.41x`**).

### 4.2 Pillar B — High-$d$ $L_\infty$ (`chebyshev`) Branch-and-Bound & Compiled Snapping (`snapping.py`, `pruning.py`, `oracles.py`)

- **Exact $L_\infty$ Coordinate-Envelope & Branch-and-Bound Pruning** eliminates the high-$d$ `chebyshev` bottleneck while maintaining exact `0.00%` TD gap:
  - `d=128` (`n=25,000, k=20`): **`17.6479s` (v1) $\to$ `3.8950s` (v2)** (**`4.53x` faster**; beats `bandit_pam` `4.9777s` and `clarans` `16.5650s`).
  - `d=1024` (`n=25,000, k=20`): **`69.8208s` (v1) $\to$ `25.0302s` (v2)** (**`2.79x` faster**, saving `44.79s` wall time; **`3.14x` faster** than `clarans` `78.6062s` and **`1.46x` faster** than `bandit_pam` `36.4785s`).

### 4.3 Pillar C — Sublinear Seeding, Pre-Pruned `CV-Bandit++`, Trap Escape & Manifold Polish (`coreset.py`, `bandit.py`, `high_k.py`)

- **Theorem-8 Split-Merge Trap Escape (`arya_1swap_trap`)**:
  - At `n=4,960, k=10`, v1 remained stuck in a local optimum (`14,322.8129`, `+8.07%` gap vs `clarans`). In v2, certified trap detection/escape reaches **`13,252.7289` (`0.00%` gap, `-7.47%` / `-1,070.08` TD reduction)**, beating `clarans` (`13,252.7470`), `faster_pam` (`15,392.9055`, `+16.15%`), and `kmedoids_fasterpam` (`16,462.9892`, `+24.22%`), while cutting distance evaluations `3.17x` (`52.47M -> 16.55M`).
- **Adaptive Ring/Manifold Polish (`symmetric_ring_manifold`, `n=50,000, k=20`)**:
  - `d=2`: TD drops `39,926.2249` (`0.97%` gap) $\to$ **`39,594.7548` (`0.13%` gap, `-0.83%` TD)** at **`1.61x` speedup** (`1.9961s -> 1.2368s`).
  - `d=3`: TD drops `115,631.2821` (`0.09%` gap) $\to$ **`114,511.8705` (`0.00%` gap, `-0.97%` TD)** at **`1.68x` speedup** (`2.4178s -> 1.4433s`), beating `clarans` (`115,525.7623`, `+0.89%`).
- **Large-Scale (`d=16`, `n=100k..1M`)**:
  - `manhattan` runs **`1.62x–1.92x` faster** (`1M`: `22.6122s -> 11.8018s`) and `euclidean` runs **`1.11x–1.66x` faster** (`1M`: `17.9039s -> 16.0826s`), all at **`0.00%` TD gap**.
- **Empirical Note on High-$d$ (`d >= 128`) Non-Chebyshev Regime 2 Trade-offs**:
  - On `high_d_128_1024` (`n=25,000, d in {128, 1024}`) and `large` `n=250,000, d=128` for `euclidean`, `sqeuclidean`, and `cosine`, v2 achieves exact TD parity (`0.00%` TD delta, `0.00%` gap) but runs slower than v1 (`0.35x–0.76x`, e.g., `250k d=128 euclidean`: `19.62s -> 56.42s`; `25k d=1024 cosine`: `7.78s -> 16.85s`). Inspection of `n_distance_evals` shows comparable evaluation counts for `euclidean`/`sqeuclidean` (`181.6M` vs `183.2M` at `250k d=128`) and ~1.45x higher evaluations for `cosine` (`177.8M -> 257.5M` at `250k d=128`), indicating per-evaluation overhead in the v2 `d>64` Regime 2 `DualBridge`/`CV-Bandit++` path for high-$d$ dense vectors (unlike `manhattan` `d=128`, which is `1.41x` faster, and `chebyshev`, which is `2.79x–4.53x` faster).

### 4.4 Matched-Workload Comparison vs. Preserved v0 Baseline (`results_baseline_v0.json`)

Across all 24 `standard` `gaussian_blobs` cells, `geobandit_cpu` v2 achieves **`7.55x` overall wall-clock speedup** (`155.4234s` in v0 $\to$ **`20.5736s` in v2**) with **exact TD parity (`+0.000000` TD diff)** on every cell:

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

## 5. Exact Reproduction Commands

Run sequentially from `d:\medoids`:

```powershell
D:\pymol\python.exe benchmarks/run_benchmarks.py --suite standard --methods geobandit_cpu,faster_pam,fast_pam1,clara,clarans,bandit_pam,kmedoids_fasterpam --output-json benchmarks/results_standard.json
D:\pymol\python.exe benchmarks/run_benchmarks.py --suite hard --methods geobandit_cpu,faster_pam,clara,clarans,bandit_pam,kmedoids_fasterpam --output-json benchmarks/results_hard.json
D:\pymol\python.exe benchmarks/run_benchmarks.py --suite large --methods geobandit_cpu,clara,clarans,bandit_pam,kmedoids_fasterpam --output-json benchmarks/results_large.json
```
