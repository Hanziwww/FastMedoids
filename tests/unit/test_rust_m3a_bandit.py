# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive M3a unit, parity, ablation, edge-case, and high-d CPU speedup tests for Pillar 2 (`bandit.rs`)."""

from __future__ import annotations

import time

import numpy as np
import pytest

import fast_kmedoids
import fastmedoid
from fast_kmedoids import bandit as py_bandit
from fast_kmedoids import exact as py_exact
from fast_kmedoids.metrics import VALID_METRICS
from fastmedoid import AblationConfig, has_rust_extension, rust_solver_available
from fastmedoid._v2_legacy import bandit as legacy_bandit

pytestmark = pytest.mark.skipif(
    not (has_rust_extension() and rust_solver_available()),
    reason="Compiled _fastmedoid_rs extension required for M3a tests",
)


def _make_blobs(n: int, k: int, d: int, sep: float = 7.0, seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, sep, size=(k, d))
    y = np.arange(n, dtype=np.int64) % k
    rng.shuffle(y)
    X = centers[y] + rng.normal(0.0, 0.5, size=(n, d))
    return X.astype(np.float64), y


def _eval_td(X_or_D: np.ndarray, meds: np.ndarray, metric: str, w: np.ndarray | None = None) -> float:
    if metric == "precomputed":
        d1 = np.min(X_or_D[:, meds], axis=1)
    else:
        D_sub = fast_kmedoids.tiled_pairwise_distances(
            X_or_D, X_or_D[meds], metric=metric, device="cpu", dtype=np.float64
        )
        d1 = np.min(D_sub, axis=1)
    if w is None:
        return float(np.sum(d1))
    return float(np.dot(w, d1))


# ---------------------------------------------------------------------------
# 1. PyO3 Contract, Capabilities, Contiguity/Strides, and Validation
# ---------------------------------------------------------------------------


def test_m3a_capabilities_keeps_m2_regimes_until_m3c() -> None:
    rs = fastmedoid._fastmedoid_rs
    caps = rs.capabilities()
    assert caps["regimes"] == [0, 1, 2, 3]
    for fn_name in ("safe_bandit_swap", "cv_bandit_swap", "bandit_pam", "clara", "clarans"):
        assert hasattr(rs, fn_name)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_m3a_fortran_transposed_and_strided_inputs_all_5_entrypoints(dtype: type) -> None:
    rs = fastmedoid._fastmedoid_rs
    X_raw, _ = _make_blobs(n=60, k=4, d=6, sep=6.0, seed=707)
    X_c = np.ascontiguousarray(X_raw.astype(dtype))
    X_f = np.asfortranarray(X_c)
    X_t = np.ascontiguousarray(X_c.T).T
    assert X_f.flags.f_contiguous and not X_f.flags.c_contiguous
    assert X_t.flags.f_contiguous and not X_t.flags.c_contiguous

    w_base = np.linspace(0.5, 2.5, 2 * len(X_c), dtype=np.float64)
    w_strided = w_base[::2]
    w_contig = np.ascontiguousarray(w_strided)
    init_contig = np.array([0, 1, 2, 3], dtype=np.int64)
    init_rev = np.array([3, 2, 1, 0], dtype=np.int64)[::-1]
    assert not w_strided.flags.c_contiguous
    assert not init_rev.flags.c_contiguous

    for X_alt in (X_f, X_t):
        r_sb_c = rs.safe_bandit_swap(X_c, init_contig, metric="euclidean", sample_weight=w_contig, seed=11)
        r_sb_a = rs.safe_bandit_swap(X_alt, init_rev, metric="euclidean", sample_weight=w_strided, seed=11)
        assert np.array_equal(r_sb_a[0], r_sb_c[0])
        assert r_sb_a[2] == pytest.approx(r_sb_c[2], rel=1e-12, abs=1e-12)

        r_cv_c = rs.cv_bandit_swap(X_c, init_contig, metric="euclidean", weights=w_contig, seed=11)
        r_cv_a = rs.cv_bandit_swap(X_alt, init_rev, metric="euclidean", weights=w_strided, seed=11)
        assert np.array_equal(r_cv_a[0], r_cv_c[0])
        assert r_cv_a[2] == pytest.approx(r_cv_c[2], rel=1e-12, abs=1e-12)

        r_bp_c = rs.bandit_pam(X_c, 4, metric="euclidean", sample_weight=w_contig, seed=11)
        r_bp_a = rs.bandit_pam(X_alt, 4, metric="euclidean", sample_weight=w_strided, seed=11)
        assert np.array_equal(r_bp_a[0], r_bp_c[0])
        assert r_bp_a[2] == pytest.approx(r_bp_c[2], rel=1e-12, abs=1e-12)

        r_cl_c = rs.clara(X_c, 4, metric="euclidean", sample_weight=w_contig, seed=11)
        r_cl_a = rs.clara(X_alt, 4, metric="euclidean", sample_weight=w_strided, seed=11)
        assert np.array_equal(r_cl_a[0], r_cl_c[0])
        assert r_cl_a[2] == pytest.approx(r_cl_c[2], rel=1e-12, abs=1e-12)

        r_cn_c = rs.clarans(X_c, 4, metric="euclidean", sample_weight=w_contig, seed=11)
        r_cn_a = rs.clarans(X_alt, 4, metric="euclidean", sample_weight=w_strided, seed=11)
        assert np.array_equal(r_cn_a[0], r_cn_c[0])
        assert r_cn_a[2] == pytest.approx(r_cn_c[2], rel=1e-12, abs=1e-12)


def test_m3a_validation_errors_no_panics() -> None:
    rs = fastmedoid._fastmedoid_rs
    X, _ = _make_blobs(n=40, k=3, d=4, seed=16)
    init = np.array([0, 1, 2], dtype=np.int64)
    w = np.ones(40, dtype=np.float64)

    # Identical object for weights and sample_weight succeeds; distinct objects fail
    res_same = rs.safe_bandit_swap(X, init, weights=w, sample_weight=w, seed=1)
    assert res_same[5] == "regime2_safe_bandit"
    w2 = w.copy()
    for fn in (
        lambda: rs.safe_bandit_swap(X, init, weights=w, sample_weight=w2),
        lambda: rs.cv_bandit_swap(X, init, weights=w, sample_weight=w2),
        lambda: rs.bandit_pam(X, 3, weights=w, sample_weight=w2),
        lambda: rs.clara(X, 3, weights=w, sample_weight=w2),
        lambda: rs.clarans(X, 3, weights=w, sample_weight=w2),
    ):
        with pytest.raises(ValueError, match="Pass only one"):
            fn()

    # float32 + precomputed -> ValueError (zero PanicException)
    D32 = np.zeros((4, 4), dtype=np.float32)
    for fn in (
        lambda: rs.safe_bandit_swap(D32, [0, 1], metric="precomputed"),
        lambda: rs.cv_bandit_swap(D32, [0, 1], metric="precomputed"),
        lambda: rs.bandit_pam(D32, 2, metric="precomputed"),
        lambda: rs.clara(D32, 2, metric="precomputed"),
        lambda: rs.clarans(D32, 2, metric="precomputed"),
    ):
        with pytest.raises(ValueError, match="float64"):
            fn()

    # NaN / Inf -> ValueError
    X_nan = X.copy()
    X_nan[2, 1] = np.nan
    for fn in (
        lambda: rs.safe_bandit_swap(X_nan, init),
        lambda: rs.bandit_pam(X_nan, 3),
        lambda: rs.clara(X_nan, 3),
        lambda: rs.clarans(X_nan, 3),
    ):
        with pytest.raises(ValueError):
            fn()

    # Scalar & index validation -> ValueError (not OverflowError or TypeError)
    bad_calls = [
        lambda: rs.safe_bandit_swap(X, init, delta=0.0),
        lambda: rs.safe_bandit_swap(X, init, delta=1.0),
        lambda: rs.safe_bandit_swap(X, init, delta=True),
        lambda: rs.safe_bandit_swap(X, init, tie_budget=-1),
        lambda: rs.safe_bandit_swap(X, init, max_iters=-1),
        lambda: rs.safe_bandit_swap(X, init, top_q=0),
        lambda: rs.safe_bandit_swap(X, init, tol=-1e-3),
        lambda: rs.safe_bandit_swap(X, [0, 1, 1]),
        lambda: rs.safe_bandit_swap(X, [0, 1, 99]),
        lambda: rs.safe_bandit_swap(X, [0, 1, -1]),
        lambda: rs.safe_bandit_swap(X, np.array([True, False, True])),
        lambda: rs.safe_bandit_swap(X, np.array([[0, 1], [2, 3]])),
        lambda: rs.safe_bandit_swap(X, init, metric="sqeuclidean", is_metric=True),
        lambda: rs.safe_bandit_swap(X, init, metric="cosine", is_metric=True),
        lambda: rs.bandit_pam(X, 3, batch_size=1),
        lambda: rs.clara(X, 3, n_samples=0),
        lambda: rs.clarans(X, 3, num_local=0),
    ]
    for fn in bad_calls:
        with pytest.raises(ValueError):
            fn()


def test_m3a_np_bool_and_seed_bool_validation_all_5_entrypoints() -> None:
    rs = fastmedoid._fastmedoid_rs
    X, _ = _make_blobs(n=40, k=3, d=4, seed=17)
    init = np.array([0, 1, 2], dtype=np.int64)

    for b_val in (True, False, np.bool_(True), np.bool_(False)):
        bool_calls = [
            # safe_bandit_swap
            lambda bv=b_val: rs.safe_bandit_swap(X, init, tol=bv),
            lambda bv=b_val: rs.safe_bandit_swap(X, init, delta=bv),
            lambda bv=b_val: rs.safe_bandit_swap(X, init, eb_tol=bv),
            lambda bv=b_val: rs.safe_bandit_swap(X, init, max_iters=bv),
            lambda bv=b_val: rs.safe_bandit_swap(X, init, tie_budget=bv),
            lambda bv=b_val: rs.safe_bandit_swap(X, init, top_q=bv),
            lambda bv=b_val: rs.safe_bandit_swap(X, init, seed=bv),
            # cv_bandit_swap
            lambda bv=b_val: rs.cv_bandit_swap(X, init, tol=bv),
            lambda bv=b_val: rs.cv_bandit_swap(X, init, delta=bv),
            lambda bv=b_val: rs.cv_bandit_swap(X, init, eb_tol=bv),
            lambda bv=b_val: rs.cv_bandit_swap(X, init, max_iters=bv),
            lambda bv=b_val: rs.cv_bandit_swap(X, init, tie_budget=bv),
            lambda bv=b_val: rs.cv_bandit_swap(X, init, top_q=bv),
            lambda bv=b_val: rs.cv_bandit_swap(X, init, seed=bv),
            # bandit_pam
            lambda bv=b_val: rs.bandit_pam(X, bv),
            lambda bv=b_val: rs.bandit_pam(X, 3, max_iter=bv),
            lambda bv=b_val: rs.bandit_pam(X, 3, delta=bv),
            lambda bv=b_val: rs.bandit_pam(X, 3, batch_size=bv),
            lambda bv=b_val: rs.bandit_pam(X, 3, tie_budget=bv),
            lambda bv=b_val: rs.bandit_pam(X, 3, tol=bv),
            lambda bv=b_val: rs.bandit_pam(X, 3, seed=bv),
            # clara
            lambda bv=b_val: rs.clara(X, bv),
            lambda bv=b_val: rs.clara(X, 3, n_samples=bv),
            lambda bv=b_val: rs.clara(X, 3, sample_size=bv),
            lambda bv=b_val: rs.clara(X, 3, tol=bv),
            lambda bv=b_val: rs.clara(X, 3, seed=bv),
            # clarans
            lambda bv=b_val: rs.clarans(X, bv),
            lambda bv=b_val: rs.clarans(X, 3, num_local=bv),
            lambda bv=b_val: rs.clarans(X, 3, max_neighbor=bv),
            lambda bv=b_val: rs.clarans(X, 3, tol=bv),
            lambda bv=b_val: rs.clarans(X, 3, seed=bv),
        ]
        for fn in bool_calls:
            with pytest.raises(ValueError):
                fn()

    # Negative seed raises ValueError cleanly across all 5 entrypoints
    for fn in (
        lambda: rs.safe_bandit_swap(X, init, seed=-1),
        lambda: rs.cv_bandit_swap(X, init, seed=-1),
        lambda: rs.bandit_pam(X, 3, seed=-1),
        lambda: rs.clara(X, 3, seed=-1),
        lambda: rs.clarans(X, 3, seed=-1),
    ):
        with pytest.raises(ValueError):
            fn()


# ---------------------------------------------------------------------------
# 2. Parity vs fast_kmedoids across all 6 metrics, A3, edge cases & ablations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", VALID_METRICS)
def test_m3a_parity_all_6_metrics_weights_and_a3(metric: str) -> None:
    rs = fastmedoid._fastmedoid_rs
    X, y = _make_blobs(n=200, k=4, d=6, sep=9.0, seed=41)
    if metric == "cosine":
        rng = np.random.default_rng(41)
        dirs = np.eye(4, 6, dtype=np.float64)
        X = dirs[y] + rng.normal(0.0, 0.04, size=(200, 6))
        X[0] = 0.0  # zero-norm cosine row
        data = X
        is_m = None
    elif metric == "precomputed":
        D = fast_kmedoids.tiled_pairwise_distances(X, X, metric="euclidean", device="cpu", dtype=np.float64)
        # Non-metric A3 perturbation
        D[1, 2] = 0.01
        D[2, 1] = 25.0
        D[10, 50] = 100.0
        data = D
        is_m = False
    else:
        data = X
        is_m = None

    w = np.linspace(0.4, 3.2, 200)
    w[:10] = 0.0
    # Poor init: all in cluster 0 (ensure none are index 0 if zero-norm)
    c0_idx = np.where((y == 0) & (np.arange(200) > 0))[0][:4].astype(np.int64)
    init_td = _eval_td(data, c0_idx, metric, w=w)

    res_rs = rs.cv_bandit_swap(
        data, c0_idx, metric=metric, sample_weight=w, max_iters=4, tie_budget=200, seed=42, is_metric=is_m
    )
    res_py = py_bandit.cv_bandit_swap(
        data, c0_idx, metric=metric, sample_weight=w, max_iters=4, tie_budget=200, rng=42, is_metric=is_m
    )

    assert res_rs[5] == "regime2_cv_bandit"
    td_rs_check = _eval_td(data, res_rs[0], metric, w=w)
    assert res_rs[2] == pytest.approx(td_rs_check, rel=1e-11, abs=1e-11)
    assert res_rs[2] < 0.7 * init_td
    assert res_rs[2] == pytest.approx(res_py.total_deviation, rel=1e-6, abs=1e-6)

    # Metric precomputed with is_metric=True
    if metric == "precomputed":
        D_metric = fast_kmedoids.tiled_pairwise_distances(X, X, metric="euclidean", device="cpu", dtype=np.float64)
        r_m_rs = rs.safe_bandit_swap(D_metric, c0_idx, metric="precomputed", is_metric=True, seed=42)
        r_m_py = py_bandit.safe_bandit_swap(D_metric, c0_idx, metric="precomputed", is_metric=True, rng=42)
        assert r_m_rs[2] == pytest.approx(r_m_py.total_deviation, rel=1e-8, abs=1e-8)


def test_m3a_zero_regression_edge_cases_outliers_and_ring_continuation() -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(15)

    # Zero regression from faster_pam optimum
    X_opt, _ = _make_blobs(n=120, k=4, d=5, sep=8.0, seed=12)
    pam_res = py_exact.faster_pam(X_opt, k=4, metric="euclidean", random_state=12)
    sb_opt = rs.safe_bandit_swap(X_opt, pam_res.medoid_indices, metric="euclidean", seed=12)
    assert sb_opt[3] == 0
    assert sb_opt[2] <= pam_res.total_deviation + 1e-11

    # Outlier_01pct + zero weights
    X_main = np.vstack([rng.normal(0.0, 0.3, size=(998, 6)), rng.normal(10.0, 0.3, size=(998, 6))])
    X_out = rng.normal(500.0, 0.2, size=(4, 6))
    X = np.vstack([X_main, X_out])
    w = rng.pareto(a=2.0, size=2000) + 0.5
    w[:20] = 0.0
    init_out = np.array([0, 1, 998], dtype=np.int64)
    r_out = rs.safe_bandit_swap(X, init_out, metric="euclidean", sample_weight=w, max_iters=3, tie_budget=400, seed=15)
    assert np.any(r_out[0] >= 1996)
    assert r_out[2] < 0.7 * _eval_td(X, init_out, "euclidean", w=w)

    # Symmetric ring manifold with adaptive_continuation=True
    angles = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    X_ring = np.column_stack([10.0 * np.cos(angles), 10.0 * np.sin(angles)])
    X_ring += rng.normal(0.0, 1e-5, size=X_ring.shape)
    init_ring = np.array([0, 30, 60, 90], dtype=np.int64)
    init_ring_td = _eval_td(X_ring, init_ring, "euclidean")
    r_ring = rs.cv_bandit_swap(
        X_ring, init_ring, metric="euclidean", max_iters=3, tie_budget=100, adaptive_continuation=True, seed=13
    )
    assert r_ring[2] < init_ring_td - 1e-4

    # Edge cases: k=1 small & large, k=n-1, k=n, max_iters=0, TD=0, tie_budget=0 & 1
    X_big = rng.normal(size=(4500, 4))
    r_k1_big = rs.safe_bandit_swap(X_big, [0], metric="euclidean", seed=15)
    assert r_k1_big[2] <= _eval_td(X_big, np.array([0]), "euclidean") + 1e-9

    r_kn = rs.safe_bandit_swap(X[:10], np.arange(10), metric="euclidean", seed=15)
    assert r_kn[2] == 0.0 and r_kn[6] is True

    r_0it = rs.safe_bandit_swap(X[:40], [0, 1, 2], max_iters=0, seed=15)
    assert r_0it[3] == 0 and r_0it[6] is False

    X_dup = np.repeat(np.array([[1.0, 2.0], [3.0, 4.0]]), 20, axis=0)
    r_td0 = rs.safe_bandit_swap(X_dup, [0, 1, 20], metric="euclidean", seed=15)
    assert r_td0[2] == 0.0 and r_td0[6] is True

    for tb in (0, 1):
        r_tb = rs.safe_bandit_swap(X[:150], [0, 1, 2], tie_budget=tb, seed=15)
        assert r_tb[2] == pytest.approx(_eval_td(X[:150], r_tb[0], "euclidean"), rel=1e-11, abs=1e-11)

    r_eb = rs.safe_bandit_swap(X[:300], [0, 1, 2], tie_budget=250, eb_tol=1e-4, seed=15)
    assert r_eb[2] == pytest.approx(_eval_td(X[:300], r_eb[0], "euclidean"), rel=1e-11, abs=1e-11)


def test_m3a_ablation_flags_and_f32_centered_dc_offset_higham_repair() -> None:
    rs = fastmedoid._fastmedoid_rs
    X, y = _make_blobs(n=160, k=4, d=64, sep=2.5, seed=99)
    X_dc = X + 1e5
    init = np.where(y == 0)[0][:4].astype(np.int64)
    init_td = _eval_td(X_dc, init, "euclidean")

    abl_f32c = AblationConfig(precision_mode="f32_centered")
    r_f32c = rs.cv_bandit_swap(X_dc, init, metric="euclidean", seed=21, ablation=abl_f32c)
    td_exact = _eval_td(X_dc, r_f32c[0], "euclidean")
    assert r_f32c[2] == pytest.approx(td_exact, rel=1e-6, abs=1e-6)
    assert r_f32c[2] < 0.7 * init_td

    for abl in (
        AblationConfig(use_cv_t0_prune=False),
        AblationConfig(use_cv_control_variate=False),
        AblationConfig(use_d2_ht_sampling=False),
        AblationConfig(use_adaptive_continuation=False),
    ):
        r_abl = rs.cv_bandit_swap(X_dc, init, metric="euclidean", seed=21, adaptive_continuation=True, ablation=abl)
        assert r_abl[2] < 0.75 * init_td


def test_m3a_bandit_pam_clara_clarans_parity_and_edges() -> None:
    rs = fastmedoid._fastmedoid_rs
    X, _ = _make_blobs(n=180, k=4, d=6, sep=7.0, seed=55)
    w_sparse = np.zeros(180, dtype=np.float64)
    w_sparse[:12] = 1.0  # pos_count < default clara sample_size

    for metric in ("euclidean", "manhattan", "cosine"):
        r_bp_rs = rs.bandit_pam(X, 4, metric=metric, seed=19)
        r_bp_py = py_bandit.bandit_pam(X, 4, metric=metric, rng=19)
        assert r_bp_rs[5] == "baseline_bandit_pam"
        assert r_bp_rs[2] <= 1.03 * r_bp_py.total_deviation + 1e-6

        r_cl_rs = rs.clara(X, 4, metric=metric, sample_weight=w_sparse, seed=19)
        assert r_cl_rs[5] == "baseline_clara"
        assert r_cl_rs[2] == pytest.approx(_eval_td(X, r_cl_rs[0], metric, w=w_sparse), rel=1e-11, abs=1e-11)

        r_cn_rs = rs.clarans(X, 4, metric=metric, seed=19)
        r_cn_py = py_bandit.clarans(X, 4, metric=metric, rng=19)
        assert r_cn_rs[5] == "baseline_clarans"
        assert r_cn_rs[2] <= 1.05 * r_cn_py.total_deviation + 1e-6

    # k == 1 large n clarans & k == n - 1
    X_big = np.random.default_rng(7).normal(size=(4500, 4))
    r_cn_k1 = rs.clarans(X_big, 1, metric="euclidean", max_neighbor=100, seed=7)
    assert r_cn_k1[5] == "baseline_clarans"
    r_bp_nm1 = rs.bandit_pam(X[:20], 19, metric="euclidean", seed=7)
    assert r_bp_nm1[5] == "baseline_bandit_pam"


# ---------------------------------------------------------------------------
# 3. High-d CPU Wall-Clock Speedup Check (n=25_000, d=128)
# ---------------------------------------------------------------------------


_M3A_WARMED = False


def _warmup_m3a() -> None:
    global _M3A_WARMED
    if _M3A_WARMED:
        return
    rs = fastmedoid._fastmedoid_rs
    X_w, _ = _make_blobs(n=240, k=5, d=128, sep=5.0, seed=1)
    init_w = np.arange(5, dtype=np.int64)
    for metric in ("euclidean", "cosine"):
        rs.safe_bandit_swap(X_w, init_w, metric=metric, seed=1)
        legacy_bandit.safe_bandit_swap(X_w, init_w, metric=metric, rng=1)
        rs.bandit_pam(X_w, 5, metric=metric, seed=1)
        legacy_bandit.bandit_pam(X_w, 5, metric=metric, rng=1)
        rs.clara(X_w, 5, metric=metric, seed=1)
        legacy_bandit.clara(X_w, 5, metric=metric, rng=1)
        rs.clarans(X_w, 5, metric=metric, seed=1)
        legacy_bandit.clarans(X_w, 5, metric=metric, rng=1)
    # Also warm large-n Numba paths (> 8192)
    X_wl, _ = _make_blobs(n=9000, k=5, d=128, sep=5.0, seed=2)
    for metric in ("euclidean", "cosine"):
        rs.safe_bandit_swap(X_wl, init_w, metric=metric, max_iters=1, tie_budget=64, seed=2)
        legacy_bandit.safe_bandit_swap(X_wl, init_w, metric=metric, max_iters=1, tie_budget=64, rng=2)
    _M3A_WARMED = True


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_m3a_high_d_cpu_wall_clock_speedup_vs_python_v2(metric: str) -> None:
    _warmup_m3a()
    rs = fastmedoid._fastmedoid_rs
    n, k, d = 25_000, 20, 128
    X, y = _make_blobs(n=n, k=k, d=d, sep=5.0, seed=606)
    if metric == "cosine":
        X += 0.25

    init = np.where(y == 0)[0][:k].astype(np.int64)

    t0 = time.perf_counter()
    r_rs = rs.cv_bandit_swap(X, init, metric=metric, max_iters=3, tie_budget=500, seed=10)
    t_rs = time.perf_counter() - t0

    t1 = time.perf_counter()
    r_py = legacy_bandit.cv_bandit_swap(X, init, metric=metric, max_iters=3, tie_budget=500, rng=10)
    t_py = time.perf_counter() - t1

    speedup_cv = t_py / max(t_rs, 1e-9)
    assert r_rs[2] <= 1.03 * r_py.total_deviation + 1e-6
    assert speedup_cv >= 1.5, (
        f"Expected high-d CV-Bandit++ speedup >= 1.5x on n={n}, k={k}, d={d}, metric={metric}; "
        f"got {speedup_cv:.2f}x (t_rs={t_rs:.4f}s, t_py={t_py:.4f}s)"
    )

    t2 = time.perf_counter()
    bp_rs = rs.bandit_pam(X, k, metric=metric, max_iter=3, tie_budget=500, seed=10)
    t_bp_rs = time.perf_counter() - t2

    t3 = time.perf_counter()
    bp_py = legacy_bandit.bandit_pam(X, k, metric=metric, max_iter=3, tie_budget=500, rng=10)
    t_bp_py = time.perf_counter() - t3

    speedup_bp = t_bp_py / max(t_bp_rs, 1e-9)
    assert bp_rs[2] <= 1.03 * bp_py.total_deviation + 1e-6
    assert speedup_bp >= 1.5, (
        f"Expected high-d bandit_pam speedup >= 1.5x on n={n}, k={k}, d={d}, metric={metric}; "
        f"got {speedup_bp:.2f}x (t_rs={t_bp_rs:.4f}s, t_py={t_bp_py:.4f}s)"
    )


def test_m3a_high_d_clara_clarans_speedup_vs_python_v2() -> None:
    _warmup_m3a()
    rs = fastmedoid._fastmedoid_rs
    n, k, d = 25_000, 10, 128
    X, _ = _make_blobs(n=n, k=k, d=d, sep=5.0, seed=607)

    # Warm Rust after Python warmup so BLAS/Numba threads are quiescent, then run 3x Rust then 3x Python
    _ = rs.clara(X[:512], 4, metric="euclidean", seed=1)
    t_cl_rs_list: list[float] = []
    cl_rs = None
    for rep in range(3):
        t0 = time.perf_counter()
        cl_rs = rs.clara(X, k, metric="euclidean", seed=10 + rep)
        t_cl_rs_list.append(time.perf_counter() - t0)
    t_cl_py_list: list[float] = []
    cl_py = None
    for rep in range(3):
        t1 = time.perf_counter()
        cl_py = legacy_bandit.clara(X, k, metric="euclidean", rng=10 + rep)
        t_cl_py_list.append(time.perf_counter() - t1)
    t_cl_rs = sorted(t_cl_rs_list)[1]
    t_cl_py = sorted(t_cl_py_list)[1]
    speedup_cl = t_cl_py / max(t_cl_rs, 1e-9)
    assert cl_rs is not None and cl_py is not None
    assert cl_rs[2] <= 1.03 * cl_py.total_deviation + 1e-6
    assert speedup_cl >= 1.5, (
        f"Expected high-d clara speedup >= 1.5x; got {speedup_cl:.2f}x "
        f"(t_rs={t_cl_rs:.4f}s, t_py={t_cl_py:.4f}s)"
    )

    _ = rs.clarans(X[:256], 4, metric="euclidean", max_neighbor=10, seed=1)
    t_cn_rs_list: list[float] = []
    cn_rs = None
    for rep in range(3):
        t2 = time.perf_counter()
        cn_rs = rs.clarans(X, k, metric="euclidean", seed=10 + rep)
        t_cn_rs_list.append(time.perf_counter() - t2)
    t_cn_py_list: list[float] = []
    cn_py = None
    for rep in range(3):
        t3 = time.perf_counter()
        cn_py = legacy_bandit.clarans(X, k, metric="euclidean", rng=10 + rep)
        t_cn_py_list.append(time.perf_counter() - t3)
    t_cn_rs = sorted(t_cn_rs_list)[1]
    t_cn_py = sorted(t_cn_py_list)[1]
    speedup_cn = t_cn_py / max(t_cn_rs, 1e-9)
    assert cn_rs is not None and cn_py is not None
    assert cn_rs[2] <= 1.03 * cn_py.total_deviation + 1e-6
    assert speedup_cn >= 1.5, (
        f"Expected high-d clarans speedup >= 1.5x; got {speedup_cn:.2f}x "
        f"(t_rs={t_cn_rs:.4f}s, t_py={t_cn_py:.4f}s)"
    )


def test_m3a_d1024_cosine_bandit_pam_and_cv_bandit_speedup() -> None:
    _warmup_m3a()
    rs = fastmedoid._fastmedoid_rs
    n, k, d = 5_000, 10, 1024
    X, y = _make_blobs(n=n, k=k, d=d, sep=5.0, seed=1024)
    X += 0.25
    init = np.where(y == 0)[0][:k].astype(np.int64)

    # Warm d=1024 cosine path once (Python first, then Rust so BLAS threads settle before Rust timing)
    _ = legacy_bandit.bandit_pam(X[:512], 4, metric="cosine", max_iter=2, tie_budget=200, rng=1)
    _ = rs.bandit_pam(X[:512], 4, metric="cosine", max_iter=2, tie_budget=200, seed=1)

    t_bp_rs_list: list[float] = []
    bp_rs = None
    for rep in range(3):
        t0 = time.perf_counter()
        bp_rs = rs.bandit_pam(X, k, metric="cosine", max_iter=5, tie_budget=500, seed=10 + rep)
        t_bp_rs_list.append(time.perf_counter() - t0)

    t_bp_py_list: list[float] = []
    bp_py = None
    for rep in range(3):
        t1 = time.perf_counter()
        bp_py = legacy_bandit.bandit_pam(X, k, metric="cosine", max_iter=5, tie_budget=500, rng=10 + rep)
        t_bp_py_list.append(time.perf_counter() - t1)

    t_bp_rs = sorted(t_bp_rs_list)[1]
    t_bp_py = sorted(t_bp_py_list)[1]
    speedup_bp = t_bp_py / max(t_bp_rs, 1e-9)
    assert bp_rs is not None and bp_py is not None
    assert bp_rs[2] <= 1.03 * bp_py.total_deviation + 1e-6
    assert speedup_bp >= 1.5, (
        f"Expected d=1024 cosine bandit_pam speedup >= 1.5x; got {speedup_bp:.2f}x "
        f"(t_rs={t_bp_rs:.4f}s, t_py={t_bp_py:.4f}s)"
    )

    _ = rs.cv_bandit_swap(X[:512], np.arange(4), metric="cosine", max_iters=2, tie_budget=200, seed=1)
    t_cv_rs_list: list[float] = []
    cv_rs = None
    for rep in range(3):
        t2 = time.perf_counter()
        cv_rs = rs.cv_bandit_swap(
            X, init, metric="cosine", max_iters=3, tie_budget=500, seed=10 + rep
        )
        t_cv_rs_list.append(time.perf_counter() - t2)

    t_cv_py_list: list[float] = []
    cv_py = None
    for rep in range(3):
        t3 = time.perf_counter()
        cv_py = legacy_bandit.cv_bandit_swap(
            X, init, metric="cosine", max_iters=3, tie_budget=500, rng=10 + rep
        )
        t_cv_py_list.append(time.perf_counter() - t3)

    t_cv_rs = sorted(t_cv_rs_list)[1]
    t_cv_py = sorted(t_cv_py_list)[1]
    speedup_cv = t_cv_py / max(t_cv_rs, 1e-9)
    assert cv_rs is not None and cv_py is not None
    assert cv_rs[2] <= 1.03 * cv_py.total_deviation + 1e-6
    assert speedup_cv >= 1.25, (
        f"Expected d=1024 cosine cv_bandit_swap speedup >= 1.25x; got {speedup_cv:.2f}x "
        f"(t_rs={t_cv_rs:.4f}s, t_py={t_cv_py:.4f}s)"
    )
