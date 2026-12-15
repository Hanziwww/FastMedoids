# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Reproducible 4-pillar GPU suitability profiling for FastMedoid (Rust CPU vs RTX 4090 CUDA).

Outputs:
- `benchmarks/results_gpu_profiling.json`
- `benchmarks/results_gpu_profiling.csv`
"""

from __future__ import annotations

import csv
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from fast_kmedoids import GeoBanditMedoids
from fastmedoid import AblationConfig, FastMedoid, _fastmedoid_rs as rs


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = Path(__file__).resolve().parent / "results_gpu_profiling.json"
OUT_CSV = Path(__file__).resolve().parent / "results_gpu_profiling.csv"


def _make_gaussian(n: int, d: int, seed: int = 42, dtype: Any = np.float64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, size=(n, d)).astype(dtype)


def _make_blobs(
    n: int, k: int, d: int, std: float = 0.6, separation: float = 8.0, seed: int = 42
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, separation, size=(k, d))
    labels = np.arange(n) % k
    rng.shuffle(labels)
    X = centers[labels] + rng.normal(0.0, std, size=(n, d))
    return X.astype(np.float64)


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _warmup_gpu() -> None:
    if torch.cuda.is_available():
        a = torch.randn((512, 512), device="cuda", dtype=torch.float32)
        _ = a @ a.T
        torch.cuda.synchronize()
        X_w = _make_gaussian(256, 64, seed=7)
        FastMedoid(n_clusters=4, metric="euclidean", device="cuda", backend="cuda", random_state=7).fit(X_w)
        torch.cuda.synchronize()


def _profile_hardware_calibration() -> dict[str, Any]:
    caps = rs.capabilities()
    meta = rs.metadata()
    props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None

    hw: dict[str, Any] = {
        "os": platform.platform(),
        "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gib": round(psutil.virtual_memory().total / (1024**3), 2),
        "rust_caps": caps,
        "rust_meta": meta,
        "gpu_name": props.name if props else "unavailable",
        "gpu_sm_count": int(props.multi_processor_count) if props else 0,
        "gpu_cc": f"{props.major}.{props.minor}" if props else "none",
        "gpu_vram_gib": round(props.total_memory / (1024**3), 2) if props else 0.0,
    }

    pcie_results: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        for mib in (4, 64, 256):
            n_floats = (mib * 1024 * 1024) // 4
            host_pg = torch.empty(n_floats, dtype=torch.float32)
            host_pin = torch.empty(n_floats, dtype=torch.float32, pin_memory=True)
            dev = torch.empty(n_floats, dtype=torch.float32, device="cuda")
            n_bytes = n_floats * 4

            for name, src in (("pageable", host_pg), ("pinned", host_pin)):
                dev.copy_(src)
                _sync_cuda()
                t0 = time.perf_counter()
                for _ in range(3):
                    dev.copy_(src)
                _sync_cuda()
                dt_h2d = (time.perf_counter() - t0) / 3.0

                src.copy_(dev)
                _sync_cuda()
                t1 = time.perf_counter()
                for _ in range(3):
                    src.copy_(dev)
                _sync_cuda()
                dt_d2h = (time.perf_counter() - t1) / 3.0

                pcie_results.append(
                    {
                        "size_mib": mib,
                        "memory": name,
                        "h2d_gbps": round((n_bytes / dt_h2d) / 1e9, 2),
                        "d2h_gbps": round((n_bytes / dt_d2h) / 1e9, 2),
                    }
                )

    # TF32 vs pedantic FP32 check
    tf32_check: dict[str, Any] = {}
    if torch.cuda.is_available():
        prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        try:
            a = torch.full((64, 64), 1.0 + 2.0**-11, device="cuda", dtype=torch.float32)
            b = torch.ones((64, 64), device="cuda", dtype=torch.float32)
            exact = 64.0 * (1.0 + 2.0**-11)

            torch.backends.cuda.matmul.allow_tf32 = False
            err_pedantic = float(torch.max(torch.abs((a @ b) - exact)).item())

            torch.backends.cuda.matmul.allow_tf32 = True
            err_tf32 = float(torch.max(torch.abs((a @ b) - exact)).item())
            tf32_check = {
                "pedantic_fp32_max_err": err_pedantic,
                "tf32_max_err": err_tf32,
            }
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # GEMM calibration: (n, d) x (d, b=128)
    gemm_cal: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            b_cols = 128
            for n_rows in (5_000, 10_000, 25_000, 100_000):
                for d_dim in (16, 64, 128, 512, 784):
                    if n_rows == 100_000 and d_dim == 784:
                        continue
                    flops = 2.0 * n_rows * b_cols * d_dim
                    A_cpu = torch.randn((n_rows, d_dim), dtype=torch.float32)
                    B_cpu = torch.randn((d_dim, b_cols), dtype=torch.float32)
                    _ = A_cpu @ B_cpu
                    t0 = time.perf_counter()
                    for _ in range(3):
                        _ = A_cpu @ B_cpu
                    dt_cpu = (time.perf_counter() - t0) / 3.0

                    A_gpu = A_cpu.cuda()
                    B_gpu = B_cpu.cuda()
                    _ = A_gpu @ B_gpu
                    _sync_cuda()
                    t1 = time.perf_counter()
                    for _ in range(10):
                        _ = A_gpu @ B_gpu
                    _sync_cuda()
                    dt_gpu = (time.perf_counter() - t1) / 10.0

                    gemm_cal.append(
                        {
                            "n": n_rows,
                            "d": d_dim,
                            "b": b_cols,
                            "cpu_ms": round(dt_cpu * 1e3, 3),
                            "gpu_ms": round(dt_gpu * 1e3, 4),
                            "cpu_gflops": round((flops / dt_cpu) / 1e9, 1),
                            "gpu_gflops": round((flops / dt_gpu) / 1e9, 1),
                            "gemm_speedup": round(dt_cpu / dt_gpu, 2),
                        }
                    )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    return {
        "hardware": hw,
        "pcie_bandwidth": pcie_results,
        "tf32_check": tf32_check,
        "gemm_calibration": gemm_cal,
    }


def _time_fit(
    X: np.ndarray,
    k: int,
    metric: str,
    method: str = "auto",
    device: str = "cpu",
    backend: str = "rust",
    seed: int = 42,
    ablation: AblationConfig | None = None,
    use_v2: bool = False,
) -> dict[str, Any]:
    _sync_cuda()
    t0 = time.perf_counter()
    if use_v2:
        est = GeoBanditMedoids(
            n_clusters=k,
            metric=metric,
            method=method,
            device=device,
            random_state=seed,
        ).fit(X)
        regime = est.result_.regime_used
        td = float(est.inertia_)
        evals = int(est.result_.n_distance_evals)
    else:
        est = FastMedoid(
            n_clusters=k,
            metric=metric,
            method=method,
            device=device,
            backend=backend,
            ablation=ablation,
            random_state=seed,
        ).fit(X)
        regime = est.result_.regime_used
        td = float(est.inertia_)
        evals = int(est.result_.n_distance_evals)
    _sync_cuda()
    dt = time.perf_counter() - t0
    return {"time_s": round(dt, 4), "td": round(td, 6), "evals": evals, "regime": regime}


def _profile_pillar1() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Check exact Regime 1 crossover including n=1500, d=128
    configs = [
        ("gaussian", 1_500, 8, 128, "euclidean"),
        ("gaussian", 2_000, 20, 16, "euclidean"),
        ("gaussian", 2_000, 20, 128, "euclidean"),
        ("gaussian", 5_000, 20, 64, "euclidean"),
        ("gaussian", 5_000, 20, 128, "euclidean"),
        ("gaussian", 5_000, 20, 512, "euclidean"),
        ("gaussian", 10_000, 20, 16, "euclidean"),
        ("gaussian", 10_000, 20, 64, "euclidean"),
        ("gaussian", 10_000, 20, 128, "euclidean"),
        ("gaussian", 10_000, 20, 512, "euclidean"),
        ("gaussian", 10_000, 20, 512, "cosine"),
        ("gaussian", 10_000, 20, 512, "manhattan"),
        ("blobs", 10_000, 20, 16, "euclidean"),
        ("blobs", 10_000, 20, 64, "euclidean"),
        ("blobs", 10_000, 20, 128, "euclidean"),
        ("blobs", 20_000, 20, 16, "euclidean"),
        ("blobs", 20_000, 20, 64, "euclidean"),
        ("blobs", 20_000, 20, 128, "euclidean"),
    ]
    for kind, n, k, d, metric in configs:
        X = (
            _make_gaussian(n, d, seed=101)
            if kind == "gaussian"
            else _make_blobs(n, k, d, std=0.6, seed=101)
        )
        # Rust CPU TriShell Mode A (eager)
        t_ts0 = time.perf_counter()
        ts_raw = rs.trishell_fast_pam1(X, k, metric=metric, eager_fallback=True, seed=101)
        dt_ts = time.perf_counter() - t_ts0
        r_ts = {
            "time_s": round(dt_ts, 4),
            "td": round(float(ts_raw[2]), 6),
            "evals": int(ts_raw[4]),
        }
        # Rust CPU Batched-FasterPAM (TriShell off)
        r_bfp = _time_fit(
            X,
            k,
            metric,
            method="batched_faster_pam",
            device="cpu",
            backend="rust",
            seed=101,
            ablation=AblationConfig(use_trishell=False),
        )
        row: dict[str, Any] = {
            "pillar": "Pillar1",
            "dataset": kind,
            "n": n,
            "k": k,
            "d": d,
            "metric": metric,
            "rust_trishell_s": r_ts["time_s"],
            "rust_trishell_td": r_ts["td"],
            "rust_trishell_evals": r_ts["evals"],
            "rust_bfp_s": r_bfp["time_s"],
            "rust_bfp_td": r_bfp["td"],
        }
        if metric != "manhattan":
            r_cu = _time_fit(
                X,
                k,
                metric,
                method="batched_faster_pam",
                device="cuda",
                backend="cuda",
                seed=101,
            )
            row["cuda_bfp_s"] = r_cu["time_s"]
            row["cuda_bfp_td"] = r_cu["td"]
            best_cpu = min(r_ts["time_s"], r_bfp["time_s"])
            row["speedup_cuda_vs_best_cpu"] = round(best_cpu / max(r_cu["time_s"], 1e-6), 3)
            if n >= 5_000 and d >= 64:
                r_v2 = _time_fit(
                    X,
                    k,
                    metric,
                    method="batched_faster_pam",
                    device="cuda",
                    use_v2=True,
                    seed=101,
                )
                row["v2cuda_s"] = r_v2["time_s"]
        rows.append(row)
    return rows


def _profile_pillar2() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    configs = [
        ("gaussian_f64", 25_000, 20, 16, "euclidean", np.float64, 0.0),
        ("gaussian_f64", 25_000, 20, 64, "euclidean", np.float64, 0.0),
        ("gaussian_f64", 25_000, 20, 128, "euclidean", np.float64, 0.0),
        ("gaussian_f64", 25_000, 20, 256, "euclidean", np.float64, 0.0),
        ("gaussian_f64", 25_000, 20, 512, "euclidean", np.float64, 0.0),
        ("gaussian_f64", 25_000, 20, 784, "euclidean", np.float64, 0.0),
        ("gaussian_f64", 25_000, 20, 256, "cosine", np.float64, 0.0),
        ("gaussian_f64", 25_000, 20, 784, "cosine", np.float64, 0.0),
        ("gaussian_f64", 25_000, 20, 256, "sqeuclidean", np.float64, 0.0),
        ("gaussian_f64", 25_000, 20, 256, "manhattan", np.float64, 0.0),
        ("shifted_1e6", 25_000, 20, 128, "euclidean", np.float64, 1e6),
        ("gaussian_f64", 100_000, 20, 16, "euclidean", np.float64, 0.0),
        ("gaussian_f64", 100_000, 20, 64, "euclidean", np.float64, 0.0),
        ("gaussian_f64", 100_000, 20, 128, "euclidean", np.float64, 0.0),
        ("gaussian_f64", 100_000, 20, 512, "euclidean", np.float64, 0.0),
        ("gaussian_f64", 100_000, 20, 784, "euclidean", np.float64, 0.0),
        ("gaussian_f64", 100_000, 20, 784, "cosine", np.float64, 0.0),
        ("gaussian_f32", 250_000, 20, 128, "euclidean", np.float32, 0.0),
        ("gaussian_f32", 250_000, 20, 512, "euclidean", np.float32, 0.0),
        ("gaussian_f32", 500_000, 20, 128, "euclidean", np.float32, 0.0),
    ]
    for label, n, k, d, metric, dt, shift in configs:
        X = _make_gaussian(n, d, seed=202, dtype=dt)
        if shift != 0.0:
            X = X + shift
        r_cpu = _time_fit(X, k, metric, method="coreset", device="cpu", backend="rust", seed=202)
        row: dict[str, Any] = {
            "pillar": "Pillar2",
            "dataset": label,
            "n": n,
            "k": k,
            "d": d,
            "metric": metric,
            "rust_cpu_s": r_cpu["time_s"],
            "rust_cpu_td": r_cpu["td"],
            "rust_cpu_evals": r_cpu["evals"],
        }
        if metric != "manhattan":
            r_cu = _time_fit(X, k, metric, method="coreset", device="cuda", backend="cuda", seed=202)
            row["cuda_s"] = r_cu["time_s"]
            row["cuda_td"] = r_cu["td"]
            row["speedup_cuda_vs_cpu"] = round(r_cpu["time_s"] / max(r_cu["time_s"], 1e-6), 3)
            if (n, d, metric) in ((25_000, 256, "euclidean"), (100_000, 512, "euclidean")):
                r_v2 = _time_fit(X, k, metric, method="coreset", device="cuda", use_v2=True, seed=202)
                row["v2cuda_s"] = r_v2["time_s"]
                row["speedup_cuda_vs_v2cuda"] = round(r_v2["time_s"] / max(r_cu["time_s"], 1e-6), 2)
        rows.append(row)
    return rows


def _profile_pillar3() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for n, d in ((25_000, 128), (25_000, 784), (100_000, 784)):
        for metric in ("euclidean", "cosine"):
            X = _make_gaussian(n, d, seed=303)
            k = 20
            # Rust CPU stage breakdown via direct Rust functions
            t0 = time.perf_counter()
            meds_d1 = rs.d1_seeding(X, k, metric=metric, seed=303)
            dt_d1 = time.perf_counter() - t0

            t1 = time.perf_counter()
            co_res = rs.build_boosted_sensitivity_coreset(X, k, metric=metric, seed=303)
            dt_coreset = time.perf_counter() - t1
            w_idx = np.asarray(co_res["indices"], dtype=np.int64)
            w_wt = np.asarray(co_res["weights"], dtype=np.float64)
            rw = float(co_res["r_w"])
            eps_eff = float(co_res["epsilon_eff"])
            delta = float(co_res["delta"])

            t2 = time.perf_counter()
            bp_res = rs.bipartite_pam(X, w_idx, w_wt, k, metric=metric, seed=303)
            dt_bp = time.perf_counter() - t2
            m1 = np.asarray(bp_res[0], dtype=np.int64)

            t3 = time.perf_counter()
            db_res = rs.dual_bridge_escape_and_bound(
                X,
                w_idx,
                w_wt,
                np.ones(n, dtype=np.float64),
                m1,
                metric=metric,
                r_w=rw,
                epsilon_eff=eps_eff,
                delta=delta,
                upgrade_to_full_x=(len(w_idx) * n <= 40_000_000),
            )
            dt_db = time.perf_counter() - t3
            m_db = np.asarray(db_res["medoid_indices"], dtype=np.int64)

            d_to_m = rs.pairwise_distances(X, X[m_db], metric=metric)
            lbl_full = np.argmin(d_to_m, axis=1).astype(np.int64)
            t4 = time.perf_counter()
            r_snap = rs.snap_clusters_to_medoids(
                X,
                lbl_full,
                m_db,
                metric=metric,
                seed=303,
            )
            dt_snap = time.perf_counter() - t4
            _ = r_snap

            # End-to-end DualBridge (CV-Bandit off) Rust vs CUDA
            abl_no_bandit = AblationConfig(use_cv_bandit=False)
            r_cpu_db = _time_fit(
                X,
                k,
                metric,
                method="coreset",
                device="cpu",
                backend="rust",
                seed=303,
                ablation=abl_no_bandit,
            )
            r_cu_db = _time_fit(
                X,
                k,
                metric,
                method="coreset",
                device="cuda",
                backend="cuda",
                seed=303,
                ablation=abl_no_bandit,
            )

            # End-to-end full Regime 2 (DualBridge + CV-Bandit++) Rust vs CUDA
            r_cpu_full = _time_fit(
                X, k, metric, method="coreset", device="cpu", backend="rust", seed=303
            )
            r_cu_full = _time_fit(
                X, k, metric, method="coreset", device="cuda", backend="cuda", seed=303
            )

            rows.append(
                {
                    "pillar": "Pillar3",
                    "n": n,
                    "k": k,
                    "d": d,
                    "metric": metric,
                    "cpu_d1_seeding_s": round(dt_d1, 4),
                    "cpu_coreset_s": round(dt_coreset, 4),
                    "cpu_bipartite_pam_s": round(dt_bp, 4),
                    "cpu_dual_bridge_s": round(dt_db, 4),
                    "cpu_snap_s": round(dt_snap, 4),
                    "cpu_regime2_no_bandit_s": r_cpu_db["time_s"],
                    "cuda_regime2_no_bandit_s": r_cu_db["time_s"],
                    "speedup_db_no_bandit": round(
                        r_cpu_db["time_s"] / max(r_cu_db["time_s"], 1e-6), 2
                    ),
                    "cpu_regime2_full_s": r_cpu_full["time_s"],
                    "cuda_regime2_full_s": r_cu_full["time_s"],
                    "speedup_full_regime2": round(
                        r_cpu_full["time_s"] / max(r_cu_full["time_s"], 1e-6), 2
                    ),
                    "meds_d1_len": len(meds_d1),
                }
            )
    return rows


def _profile_pillar4() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    configs = [
        (5_000, 250, 16, "euclidean"),
        (5_000, 250, 64, "euclidean"),
        (5_000, 250, 128, "euclidean"),
        (5_000, 250, 512, "euclidean"),
        (5_000, 250, 128, "cosine"),
        (5_000, 250, 128, "manhattan"),
        (25_000, 250, 16, "euclidean"),
        (25_000, 250, 64, "euclidean"),
        (25_000, 250, 128, "euclidean"),
        (25_000, 250, 128, "cosine"),
        (25_000, 250, 128, "manhattan"),
        (25_000, 250, 512, "cosine"),
    ]
    for n, k, d, metric in configs:
        X = _make_gaussian(n, d, seed=404)
        r_cpu = _time_fit(X, k, metric, method="high_k", device="cpu", backend="rust", seed=404)
        rows.append(
            {
                "pillar": "Pillar4",
                "n": n,
                "k": k,
                "d": d,
                "metric": metric,
                "rust_cpu_s": r_cpu["time_s"],
                "rust_cpu_td": r_cpu["td"],
                "rust_cpu_evals": r_cpu["evals"],
                "regime": r_cpu["regime"],
                "gpu_verdict": "excluded_cpu_only",
            }
        )
    return rows


def main() -> None:
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    _warmup_gpu()

    print("[profile_gpu_pillars] 1/5 Hardware & PCIe/GEMM calibration...", flush=True)
    cal = _profile_hardware_calibration()

    print("[profile_gpu_pillars] 2/5 Pillar 1 (TriShell vs Batched-FasterPAM)...", flush=True)
    p1 = _profile_pillar1()

    print("[profile_gpu_pillars] 3/5 Pillar 2 (CV-Bandit++ / Regime 2)...", flush=True)
    p2 = _profile_pillar2()

    print("[profile_gpu_pillars] 4/5 Pillar 3 (DualBridge Stage Breakdown)...", flush=True)
    p3 = _profile_pillar3()

    print("[profile_gpu_pillars] 5/5 Pillar 4 (SplitMerge-HighK CPU)...", flush=True)
    p4 = _profile_pillar4()

    payload = {
        "calibration": cal,
        "pillar1": p1,
        "pillar2": p2,
        "pillar3": p3,
        "pillar4": p4,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Flatten pillar rows into CSV for tabular inspection
    all_rows = p1 + p2 + p3 + p4
    fieldnames: list[str] = []
    seen: set[str] = set()
    for r in all_rows:
        for key in r:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_rows:
            writer.writerow(r)

    print(f"[profile_gpu_pillars] Saved {OUT_JSON} and {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
