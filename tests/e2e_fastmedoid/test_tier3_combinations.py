# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 3 E2E tests: Pairwise cross-feature integration, Rust-vs-Python parity/speedup, and CUDA-vs-Rust parity/speedup."""

from __future__ import annotations

import time

import numpy as np
import pytest

import oracle_helpers as oh


# ---------------------------------------------------------------------------
# 1. Pairwise Metric x Regime x Backend Matrix (12 cases)
# ---------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.parametrize(
    ("metric", "n", "k", "d", "backend", "is_metric"),
    [
        ("euclidean", 60, 1, 6, "rust", None),       # Regime 0, k=1
        ("manhattan", 300, 5, 8, "rust", None),      # Regime 1, metric
        ("chebyshev", 300, 5, 8, "python", None),    # Regime 1, python compat
        ("sqeuclidean", 300, 5, 8, "auto", None),    # Regime 1, non-metric A2
        ("cosine", 300, 6, 16, "rust", None),        # Regime 1, cosine
        ("precomputed", 150, 4, 6, "rust", True),    # Regime 1, precomputed certified
        ("precomputed", 150, 4, 6, "rust", False),   # Regime 1, precomputed A3
        ("euclidean", 800, 6, 40, "rust", None),     # Regime 2, high-d
        ("cosine", 800, 6, 40, "python", None),      # Regime 2, high-d python
        ("euclidean", 550, 26, 8, "rust", None),     # Regime 3, high-k
        ("manhattan", 550, 26, 8, "auto", None),     # Regime 3, high-k manhattan
        ("sqeuclidean", 550, 26, 8, "rust", False),  # Regime 3, explicit A3
    ],
)
def test_t3_01_metric_x_regime_x_backend_matrix(
    fm_env,
    fm_session_warmup,
    fm_verify_estimator_fit,
    metric: str,
    n: int,
    k: int,
    d: int,
    backend: str,
    is_metric: bool | None,
):
    assert fm_session_warmup
    X, _ = oh.make_gaussian_blobs(n=n, k=k, d=d, seed=4001)
    if metric == "precomputed":
        D_or_X = (
            oh.oracle_pairwise_distances(X, metric="euclidean")
            if is_metric
            else oh.make_asymmetric_dissimilarity(n=n, seed=4001)
        )
    else:
        D_or_X = X

    cfg = fm_env.RegimeConfig(regime1_high_d_max_n=600)
    est = fm_env.FastMedoid(
        n_clusters=k,
        metric=metric,
        backend=backend,
        is_metric=is_metric,
        config=cfg,
        random_state=4001,
    )
    est.fit(D_or_X)
    fm_verify_estimator_fit(est, D_or_X, k=k, metric=metric)


# ---------------------------------------------------------------------------
# 2. Rust vs Python Exact & Algorithmic Equivalence (8 cases)
# ---------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.parametrize(
    ("metric", "k"),
    [
        ("euclidean", 1),
        ("manhattan", 6),
        ("cosine", 6),
    ],
)
def test_t3_02_rust_vs_python_exact_and_trishell_mode_b_parity(
    fm_env, fm_session_warmup, fm_verify_estimator_fit, metric: str, k: int
):
    assert fm_session_warmup
    X, _ = oh.make_gaussian_blobs(n=200, k=max(k, 4), d=8, seed=4002)
    method = "fast_pam1" if k > 1 else "auto"
    est_rs = fm_env.FastMedoid(
        n_clusters=k, metric=metric, method=method, backend="rust", random_state=4002
    ).fit(X)
    est_py = fm_env.FastMedoid(
        n_clusters=k, metric=metric, method=method, backend="python", random_state=4002
    ).fit(X)
    td_rs = fm_verify_estimator_fit(est_rs, X, k=k, metric=metric)
    td_py = fm_verify_estimator_fit(est_py, X, k=k, metric=metric)
    assert np.isclose(td_rs, td_py, rtol=1e-7, atol=1e-7)


@pytest.mark.tier3
@pytest.mark.parametrize(
    "scenario",
    [
        "trishell_mode_a",
        "dual_bridge_bandit",
        "split_merge_high_k",
        "weighted_pareto",
        "offset_1e5",
    ],
)
def test_t3_03_rust_vs_python_algorithmic_parity(
    fm_env, fm_session_warmup, fm_verify_estimator_fit, scenario: str
):
    assert fm_session_warmup
    w = None
    cfg = fm_env.RegimeConfig()
    if scenario == "trishell_mode_a":
        X, _ = oh.make_gaussian_blobs(n=350, k=6, d=8, seed=4003)
        k = 6
        cfg = fm_env.RegimeConfig(use_trishell=True, trishell_min_n=200)
    elif scenario == "dual_bridge_bandit":
        X, _ = oh.make_gaussian_blobs(n=800, k=6, d=40, seed=4003)
        k = 6
        cfg = fm_env.RegimeConfig(regime1_high_d_max_n=600)
    elif scenario == "split_merge_high_k":
        X, _ = oh.make_high_k_blobs(n=550, k=30, d=8, seed=4003)
        k = 30
    elif scenario == "weighted_pareto":
        X, _ = oh.make_gaussian_blobs(n=300, k=6, d=8, seed=4003)
        k = 6
        w = oh.make_pareto_weights(300, seed=4003)
    else:
        X, _ = oh.make_offset_data(n=250, k=5, d=16, offset=1e5, seed=4003)
        k = 5

    est_rs = fm_env.FastMedoid(
        n_clusters=k, metric="euclidean", backend="rust", config=cfg, random_state=4003
    ).fit(X, sample_weight=w)
    est_py = fm_env.FastMedoid(
        n_clusters=k, metric="euclidean", backend="python", config=cfg, random_state=4003
    ).fit(X, sample_weight=w)

    td_rs = fm_verify_estimator_fit(est_rs, X, k=k, metric="euclidean", sample_weight=w)
    td_py = fm_verify_estimator_fit(est_py, X, k=k, metric="euclidean", sample_weight=w)
    assert td_rs <= 1.03 * td_py + 1e-4


# ---------------------------------------------------------------------------
# 3. Rust CPU Speedup Over Python/Numba v2 (2 cases)
# ---------------------------------------------------------------------------


@pytest.mark.tier3
def test_t3_04_rust_cpu_speedup_over_python_v2_fast(
    fm_env, fm_session_warmup, fm_verify_estimator_fit
):
    assert fm_session_warmup
    X, _ = oh.make_gaussian_blobs(n=4000, k=16, d=32, seed=4004)
    t0 = time.perf_counter()
    est_rs = fm_env.FastMedoid(
        n_clusters=16, metric="euclidean", device="cpu", backend="rust", random_state=4004
    ).fit(X)
    t_rs = time.perf_counter() - t0

    t1 = time.perf_counter()
    est_py = fm_env.FastMedoid(
        n_clusters=16, metric="euclidean", device="cpu", backend="python", random_state=4004
    ).fit(X)
    t_py = time.perf_counter() - t1

    td_rs = fm_verify_estimator_fit(est_rs, X, k=16, metric="euclidean")
    td_py = fm_verify_estimator_fit(est_py, X, k=16, metric="euclidean")
    assert td_rs <= 1.03 * td_py + 1e-4
    assert t_rs < t_py, f"Expected Rust CPU ({t_rs:.4f}s) to beat Python v2 ({t_py:.4f}s)"


@pytest.mark.tier3
@pytest.mark.slow
def test_t3_05_rust_cpu_speedup_large_slow(fm_env, fm_session_warmup, fm_verify_estimator_fit):
    assert fm_session_warmup
    X, _ = oh.make_gaussian_blobs(n=10_000, k=20, d=32, seed=4005)
    t0 = time.perf_counter()
    est_rs = fm_env.FastMedoid(
        n_clusters=20, metric="euclidean", device="cpu", backend="rust", random_state=4005
    ).fit(X)
    t_rs = time.perf_counter() - t0

    t1 = time.perf_counter()
    est_py = fm_env.FastMedoid(
        n_clusters=20, metric="euclidean", device="cpu", backend="python", random_state=4005
    ).fit(X)
    t_py = time.perf_counter() - t1

    fm_verify_estimator_fit(est_rs, X, k=20, metric="euclidean")
    fm_verify_estimator_fit(est_py, X, k=20, metric="euclidean")
    assert t_py / max(t_rs, 1e-9) >= 2.0, (
        f"Expected >=2.0x Rust CPU speedup on n=10k, got {t_py / max(t_rs, 1e-9):.2f}x "
        f"(rust={t_rs:.3f}s, py={t_py:.3f}s)"
    )


# ---------------------------------------------------------------------------
# 4. CUDA vs Rust Equivalence & End-to-End RTX 4090 Speedup (4 cases)
# ---------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.cuda
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "cosine"])
def test_t3_06_cuda_vs_rust_equivalence_fast(
    fm_env, fm_session_warmup, fm_cuda_available: bool, fm_verify_estimator_fit, metric: str
):
    assert fm_session_warmup
    assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    X, _ = oh.make_gaussian_blobs(n=1500, k=10, d=128, seed=4006)
    est_cuda = fm_env.FastMedoid(
        n_clusters=10, metric=metric, device="cuda", backend="cuda", random_state=4006
    ).fit(X)
    est_rust = fm_env.FastMedoid(
        n_clusters=10, metric=metric, device="cpu", backend="rust", random_state=4006
    ).fit(X)

    td_cuda = fm_verify_estimator_fit(est_cuda, X, k=10, metric=metric, rtol=1e-4, atol=1e-3)
    td_rust = fm_verify_estimator_fit(est_rust, X, k=10, metric=metric)
    assert abs(td_cuda - td_rust) <= 0.02 * td_rust + 1e-2


@pytest.mark.tier3
@pytest.mark.cuda
@pytest.mark.slow
def test_t3_07_cuda_vs_rust_end_to_end_speedup_slow(
    fm_env, fm_session_warmup, fm_cuda_available: bool, fm_verify_estimator_fit
):
    assert fm_session_warmup
    assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    import torch

    X, _ = oh.make_gaussian_blobs(n=25_000, k=20, d=256, seed=4007)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    est_cuda = fm_env.FastMedoid(
        n_clusters=20, metric="euclidean", device="cuda", backend="cuda", random_state=4007
    ).fit(X)
    torch.cuda.synchronize()
    t_cuda = time.perf_counter() - t0

    t1 = time.perf_counter()
    est_rust = fm_env.FastMedoid(
        n_clusters=20, metric="euclidean", device="cpu", backend="rust", random_state=4007
    ).fit(X)
    t_rust = time.perf_counter() - t1

    td_cuda = fm_verify_estimator_fit(est_cuda, X, k=20, metric="euclidean", rtol=1e-4, atol=1e-2)
    td_rust = fm_verify_estimator_fit(est_rust, X, k=20, metric="euclidean")
    assert td_cuda <= 1.03 * td_rust + 1e-2
    assert t_cuda < t_rust, f"Expected CUDA ({t_cuda:.3f}s) < Rust CPU ({t_rust:.3f}s) on n=25k, d=256"


# ---------------------------------------------------------------------------
# 5. Ablation Toggles x Metrics & Assumption Classes + Compat Equivalence (4 cases)
# ---------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine"])
def test_t3_08_ablation_x_metric_and_a3_interactions(
    fm_env, fm_verify_estimator_fit, metric: str
):
    X, _ = oh.make_gaussian_blobs(n=240, k=5, d=10, seed=4008)
    ab = fm_env.AblationConfig()
    est = fm_env.FastMedoid(
        n_clusters=5,
        metric=metric,
        is_metric=False,
        backend="rust",
        ablation=ab,
        random_state=4008,
    ).fit(X)
    fm_verify_estimator_fit(est, X, k=5, metric=metric)


@pytest.mark.tier3
def test_t3_09_fastmedoid_python_backend_matches_geobandit_medoids(
    fm_env, fk_env, fm_verify_estimator_fit
):
    X, _ = oh.make_gaussian_blobs(n=180, k=5, d=8, seed=4009)
    est_fm = fm_env.FastMedoid(
        n_clusters=5, metric="euclidean", backend="python", random_state=4009
    ).fit(X)
    est_gb = fk_env.GeoBanditMedoids(n_clusters=5, metric="euclidean", random_state=4009).fit(X)
    td_fm = fm_verify_estimator_fit(est_fm, X, k=5, metric="euclidean")
    td_gb = fm_verify_estimator_fit(est_gb, X, k=5, metric="euclidean")
    assert np.isclose(td_fm, td_gb, rtol=1e-7, atol=1e-7)
