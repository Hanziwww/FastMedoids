# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit & integration tests for Milestone M4: M3 f64 guard fix, RTX 4090 sm_89 CUDA kernels,
routing/fallback contracts, Higham cancellation repair, and end-to-end GPU speedups.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np
import pytest

from fastmedoid import (
    FastMedoid,
    _fastmedoid_rs as rs,
    cuda_backend_available,
    tiled_pairwise_distances,
)


def _make_blobs(n: int, k: int, d: int, sep: float = 8.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, sep, size=(k, d))
    labels = np.arange(n) % k
    rng.shuffle(labels)
    X = centers[labels] + rng.normal(0.0, 0.5, size=(n, d))
    return np.ascontiguousarray(X, dtype=np.float64)


def _exact_td_f64(X: np.ndarray, medoids: np.ndarray, metric: str) -> float:
    D = tiled_pairwise_distances(X, X[medoids], metric=metric, device="cpu", dtype=np.float64)
    return float(np.sum(np.min(D, axis=1)))


# ---------------------------------------------------------------------------
# 1. M3 Carry-Forward Precision Fix: Materialized f32_centered DualBridge f64 parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [256, 1024])
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean"])
def test_m3_carry_forward_materialized_f32_centered_dual_bridge_f64_parity(
    n: int, metric: str
) -> None:
    d = 16
    k = 4
    X = _make_blobs(n=n, k=k, d=d, sep=4.0, seed=91) + 1e5
    co_res = rs.build_boosted_sensitivity_coreset(X, k, metric=metric, seed=91)
    w_idx = np.asarray(co_res["indices"], dtype=np.int64)
    w_wt = np.asarray(co_res["weights"], dtype=np.float64)
    rw = float(co_res["r_w"])
    eps_eff = float(co_res["epsilon_eff"])
    delta = float(co_res["delta"])
    bp_res = rs.bipartite_pam(X, w_idx, w_wt, k, metric=metric, seed=91)
    m_init = np.asarray(bp_res[0], dtype=np.int64)
    w_full = np.ones(n, dtype=np.float64)

    db_f64 = rs.dual_bridge_escape_and_bound(
        X,
        w_idx,
        w_wt,
        w_full,
        m_init,
        metric=metric,
        r_w=rw,
        epsilon_eff=eps_eff,
        delta=delta,
        upgrade_to_full_x=True,
        precision_mode="f64",
    )
    db_f32c = rs.dual_bridge_escape_and_bound(
        X,
        w_idx,
        w_wt,
        w_full,
        m_init,
        metric=metric,
        r_w=rw,
        epsilon_eff=eps_eff,
        delta=delta,
        upgrade_to_full_x=True,
        precision_mode="f32_centered",
    )

    assert np.array_equal(
        np.asarray(db_f64["medoid_indices"]), np.asarray(db_f32c["medoid_indices"])
    )
    td_f64, td_f32c = float(db_f64["total_deviation"]), float(db_f32c["total_deviation"])
    lb_f64, lb_f32c = float(db_f64["dual_lower_bound"]), float(db_f32c["dual_lower_bound"])
    lx_f64, lx_f32c = float(db_f64["L_X"]), float(db_f32c["L_X"])

    assert abs(td_f32c - td_f64) / max(abs(td_f64), 1.0) <= 1e-13
    # Under M1/M3 Higham numerical error certificate, f32_centered scales DualBridge lower bounds
    # by 1/(1 + eta_rel) (eta_rel ~ 4.8e-5 at d=16) so weak duality holds strictly.
    assert lb_f32c <= lb_f64 + 1e-12
    assert lx_f32c <= lx_f64 + 1e-12
    assert abs(lb_f32c - lb_f64) / max(abs(lb_f64), 1.0) <= 1e-4
    assert abs(lx_f32c - lx_f64) / max(abs(lx_f64), 1.0) <= 1e-4


# ---------------------------------------------------------------------------
# 2. Routing, Env Override & Non-GEMM CPU Fallback
# ---------------------------------------------------------------------------


def test_cuda_visible_devices_minus_one_and_non_gemm_fallback() -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    code = (
        "import numpy as np; "
        "import fastmedoid, fastmedoid._fastmedoid_rs as rs; "
        "assert rs.capabilities()['cuda'] is False; "
        "assert fastmedoid.cuda_backend_available() is False; "
        "X = np.random.default_rng(7).normal(size=(64, 16)); "
        "fastmedoid.FastMedoid(n_clusters=3, device='cuda', backend='auto').fit(X)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "RuntimeError" in proc.stderr

    # Non-GEMM metrics with device='cuda', backend='auto' must fall back cleanly to CPU
    X = _make_blobs(n=80, k=4, d=12, seed=17)
    for metric in ("manhattan", "chebyshev", "precomputed"):
        data = (
            tiled_pairwise_distances(X, X, metric="euclidean", device="cpu", dtype=np.float64)
            if metric == "precomputed"
            else X
        )
        est = FastMedoid(
            n_clusters=4,
            metric=metric,
            device="cuda",
            backend="auto",
            is_metric=True if metric == "precomputed" else None,
            random_state=17,
        ).fit(data)
        ref = FastMedoid(
            n_clusters=4,
            metric=metric,
            device="cpu",
            backend="rust",
            is_metric=True if metric == "precomputed" else None,
            random_state=17,
        ).fit(data)
        assert est.inertia_ == pytest.approx(ref.inertia_, rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. sm_89 CUDA Correctness, Higham Repair, Zero-Norm Cosine & TF32 Isolation
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "cosine"])
def test_cuda_sm89_equivalence_vs_rust_oracle(metric: str) -> None:
    if not cuda_backend_available():
        pytest.skip("CUDA device required")
    import torch

    X = _make_blobs(n=1200, k=10, d=128, seed=55)
    if metric == "cosine":
        X[0] = 0.0
        X[1] = 1e-17
        X[2] = X[3] + 1e-6 * np.ones(128)

    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        est_cu = FastMedoid(
            n_clusters=10, metric=metric, device="cuda", backend="cuda", random_state=55
        ).fit(X)
        assert bool(torch.backends.cuda.matmul.allow_tf32) is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    est_cpu = FastMedoid(
        n_clusters=10, metric=metric, device="cpu", backend="rust", random_state=55
    ).fit(X)
    td_exact = _exact_td_f64(X, est_cu.medoid_indices_, metric)
    assert est_cu.backend_used_ == "cuda"
    assert est_cu.inertia_ == pytest.approx(td_exact, rel=1e-4, abs=1e-3)
    assert est_cu.inertia_ <= 1.02 * est_cpu.inertia_ + 1e-2


@pytest.mark.cuda
@pytest.mark.parametrize(("offset", "metric"), [(1e5, "euclidean"), (1e6, "sqeuclidean")])
def test_cuda_higham_cancellation_repair_dc_offset(offset: float, metric: str) -> None:
    if not cuda_backend_available():
        pytest.skip("CUDA device required")
    X_base = _make_blobs(n=512, k=6, d=64, seed=71)
    X_shift = X_base + offset

    est_cu = FastMedoid(
        n_clusters=6, metric=metric, device="cuda", backend="cuda", random_state=71
    ).fit(X_shift)
    est_base = FastMedoid(
        n_clusters=6, metric=metric, device="cpu", backend="rust", random_state=71
    ).fit(X_base)

    td_exact = _exact_td_f64(X_shift, est_cu.medoid_indices_, metric)
    assert est_cu.inertia_ == pytest.approx(td_exact, rel=1e-4, abs=1e-2)
    assert est_cu.inertia_ <= 1.02 * est_base.inertia_ + 1e-2


# ---------------------------------------------------------------------------
# 4. End-to-End Speedup on RTX 4090 High-d Regime 1 & Regime 2 Workloads
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("n", "k", "d"),
    [
        (5_000, 12, 128),
        (10_000, 16, 512),
        (25_000, 20, 784),
        (25_000, 20, 1024),
    ],
)
def test_cuda_end_to_end_speedup_high_d(n: int, k: int, d: int) -> None:
    if not cuda_backend_available():
        pytest.skip("CUDA device required")
    import torch

    rng = np.random.default_rng(1234 + d)
    X = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(n, d)), dtype=np.float64)

    # Warmup GPU
    FastMedoid(n_clusters=4, device="cuda", backend="cuda", random_state=1).fit(X[:256, :64])
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    est_cu = FastMedoid(
        n_clusters=k, metric="euclidean", device="cuda", backend="cuda", random_state=42
    ).fit(X)
    torch.cuda.synchronize()
    t_cuda = time.perf_counter() - t0

    t1 = time.perf_counter()
    est_cpu = FastMedoid(
        n_clusters=k, metric="euclidean", device="cpu", backend="rust", random_state=42
    ).fit(X)
    t_rust = time.perf_counter() - t1

    assert est_cu.inertia_ <= 1.03 * est_cpu.inertia_ + 1e-2
    assert t_cuda < t_rust, f"Expected CUDA ({t_cuda:.3f}s) < Rust ({t_rust:.3f}s) for {(n, k, d)}"
