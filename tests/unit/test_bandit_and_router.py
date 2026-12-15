# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Milestone M4: SafeBandit++, baselines (FE-9), high-k & GeoBanditMedoids (FE-10)."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from fastmedoid._v2_legacy import bandit, exact, high_k, pruning
from fastmedoid._v2_legacy.backends import tiled_pairwise_distances
from fastmedoid._v2_legacy.backends.gemm_tiled import cuda_is_available
from fastmedoid._v2_legacy.router import GeoBanditMedoids
from fastmedoid._v2_legacy.types import MedoidResult, RegimeConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _total_deviation(
    X_or_D: np.ndarray,
    meds: np.ndarray,
    metric: str = "euclidean",
    w: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    n = X_or_D.shape[0]
    wt = np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    if metric == "precomputed":
        D_sub = np.asarray(X_or_D[:, meds], dtype=np.float64)
    else:
        D_sub = np.asarray(
            tiled_pairwise_distances(X_or_D, X_or_D[meds], metric=metric, device="cpu"),
            dtype=np.float64,
        )
    labels = np.argmin(D_sub, axis=1).astype(np.int64)
    d1 = D_sub[np.arange(n), labels]
    return float(np.dot(wt, d1)), labels


def _assert_valid_medoid_result(
    res: MedoidResult,
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    w: np.ndarray | None = None,
    rtol: float = 1e-5,
    atol: float = 1e-7,
) -> float:
    n = X_or_D.shape[0]
    assert isinstance(res, MedoidResult)
    assert res.medoid_indices.ndim == 1
    assert res.medoid_indices.shape == (k,)
    assert np.issubdtype(res.medoid_indices.dtype, np.integer)
    assert np.all((res.medoid_indices >= 0) & (res.medoid_indices < n))
    assert len(np.unique(res.medoid_indices)) == k

    assert res.labels.ndim == 1
    assert res.labels.shape == (n,)
    assert np.issubdtype(res.labels.dtype, np.integer)
    assert np.all((res.labels >= 0) & (res.labels < k))

    assert np.isfinite(res.total_deviation)
    assert res.total_deviation >= -1e-12
    assert isinstance(res.n_iter, int) and res.n_iter >= 0
    assert isinstance(res.n_distance_evals, int) and res.n_distance_evals >= 0
    assert isinstance(res.regime_used, str) and len(res.regime_used) > 0
    assert isinstance(res.converged, bool)

    ref_td, ref_labels = _total_deviation(X_or_D, res.medoid_indices, metric=metric, w=w)
    assert np.isclose(res.total_deviation, ref_td, rtol=rtol, atol=atol)

    # Labels match on all unambiguous points
    if metric == "precomputed":
        D_sub = np.asarray(X_or_D[:, res.medoid_indices], dtype=np.float64)
    else:
        D_sub = np.asarray(
            tiled_pairwise_distances(X_or_D, X_or_D[res.medoid_indices], metric=metric, device="cpu"),
            dtype=np.float64,
        )
    if k > 1:
        part = np.partition(D_sub, 1, axis=1)
        gap = part[:, 1] - part[:, 0]
        unambig = gap > max(1e-9, atol)
        assert np.array_equal(res.labels[unambig], ref_labels[unambig])
    return ref_td


def _make_blobs(n: int, k: int, d: int, spread: float = 0.5, sep: float = 8.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, sep, size=(k, d))
    y = np.arange(n, dtype=np.int64) % k
    rng.shuffle(y)
    X = centers[y] + rng.normal(0.0, spread, size=(n, d))
    return X, y


# ---------------------------------------------------------------------------
# FE-9: SafeBandit++ Refiner
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "metric",
    ["euclidean", "manhattan", "chebyshev", "sqeuclidean", "cosine", "precomputed"],
)
def test_safe_bandit_swap_improves_poor_init_all_metrics(metric: str):
    X, y = _make_blobs(n=240, k=4, d=6, spread=0.4, sep=10.0, seed=11)
    if metric == "cosine":
        # Shift clusters to distinct positive directions
        dirs = np.eye(4, 6, dtype=np.float64)
        rng = np.random.default_rng(11)
        X = dirs[y] + rng.normal(0.0, 0.05, size=(240, 6))
        data = X
    elif metric == "precomputed":
        data = tiled_pairwise_distances(X, X, metric="euclidean", device="cpu")
    else:
        data = X

    # Deliberately choose all initial medoids from cluster 0
    init_meds = np.where(y == 0)[0][:4].astype(np.int64)
    init_td, _ = _total_deviation(data, init_meds, metric=metric)

    res = bandit.safe_bandit_swap(
        data,
        init_meds,
        metric=metric,
        delta=1e-3,
        max_iters=4,
        tie_budget=250,
        rng=42,
    )
    final_td = _assert_valid_medoid_result(res, data, k=4, metric=metric)
    assert final_td < 0.7 * init_td


def test_safe_bandit_swap_zero_regression_from_exact_optimum():
    X, _ = _make_blobs(n=320, k=4, d=5, spread=0.6, sep=9.0, seed=12)
    res_opt = exact.faster_pam(X, k=4, metric="euclidean", random_state=12)
    opt_td = _assert_valid_medoid_result(res_opt, X, k=4, metric="euclidean")

    res_sb = bandit.safe_bandit_swap(
        X,
        res_opt.medoid_indices,
        metric="euclidean",
        delta=1e-3,
        max_iters=2,
        tie_budget=500,
        rng=12,
    )
    sb_td = _assert_valid_medoid_result(res_sb, X, k=4, metric="euclidean")
    assert sb_td <= opt_td + 1e-9
    assert res_sb.n_iter == 0

    # When all surviving/remaining candidates fit inside top_q, converged is certified True
    res_opt_sm = exact.faster_pam(X[:60], k=4, metric="euclidean", random_state=12)
    res_sb_sm = bandit.safe_bandit_swap(
        X[:60],
        res_opt_sm.medoid_indices,
        metric="euclidean",
        delta=1e-3,
        max_iters=2,
        tie_budget=500,
        rng=12,
    )
    assert res_sb_sm.total_deviation <= res_opt_sm.total_deviation + 1e-9
    assert res_sb_sm.converged is True


def test_safe_bandit_swap_near_tie_ring_and_tie_budget_zero():
    # (a) Noisy symmetric ring with tie_budget=100
    rng = np.random.default_rng(13)
    angles = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    X_ring = np.column_stack([10.0 * np.cos(angles), 10.0 * np.sin(angles)])
    X_ring += rng.normal(0.0, 1e-6, size=X_ring.shape)
    init_ring = np.array([0, 30, 60, 90], dtype=np.int64)
    init_td, _ = _total_deviation(X_ring, init_ring, metric="euclidean")

    res_ring = bandit.safe_bandit_swap(
        X_ring, init_ring, metric="euclidean", delta=1e-3, max_iters=3, tie_budget=100, rng=13
    )
    ring_td = _assert_valid_medoid_result(res_ring, X_ring, k=4, metric="euclidean")
    assert ring_td < init_td - 1e-6

    # (b) Exact symmetric ring with tie_budget=0 -> zero regression
    X_exact_ring = np.column_stack([5.0 * np.cos(angles[:120]), 5.0 * np.sin(angles[:120])])
    init_e = np.array([0, 1, 2], dtype=np.int64)
    init_e_td, _ = _total_deviation(X_exact_ring, init_e, metric="euclidean")
    res_e = bandit.safe_bandit_swap(
        X_exact_ring, init_e, metric="euclidean", max_iters=2, tie_budget=0, rng=13
    )
    e_td = _assert_valid_medoid_result(res_e, X_exact_ring, k=3, metric="euclidean")
    assert e_td <= init_e_td + 1e-9

    # (c) Sorted suboptimal blobs with tie_budget=0 must still recover distant clusters via HT mixture
    X_sorted, y_sorted = _make_blobs(n=240, k=3, d=6, spread=0.5, sep=10.0, seed=14)
    order = np.argsort(y_sorted)
    X_sorted = X_sorted[order]
    init_sub = np.array([0, 1, 2], dtype=np.int64)
    init_sub_td, _ = _total_deviation(X_sorted, init_sub, metric="euclidean")
    res_sub = bandit.safe_bandit_swap(
        X_sorted, init_sub, metric="euclidean", max_iters=3, tie_budget=0, rng=14
    )
    sub_td = _assert_valid_medoid_result(res_sub, X_sorted, k=3, metric="euclidean")
    assert sub_td < 0.75 * init_sub_td

    # (d) tie_budget=1 branch
    res_b1 = bandit.safe_bandit_swap(
        X_sorted, init_sub, metric="euclidean", max_iters=2, tie_budget=1, rng=14
    )
    b1_td = _assert_valid_medoid_result(res_b1, X_sorted, k=3, metric="euclidean")
    assert b1_td <= init_sub_td + 1e-9


def test_safe_bandit_swap_ht_zero_weight_td_zero_empty_cluster_k1_kn_and_outliers():
    rng = np.random.default_rng(15)
    # 0.2% outlier cluster + zero-weight points + weights/sample_weight alias parity
    X_main = np.vstack(
        [
            rng.normal(0.0, 0.3, size=(998, 6)),
            rng.normal(10.0, 0.3, size=(998, 6)),
        ]
    )
    X_out = rng.normal(500.0, 0.2, size=(4, 6))
    X = np.vstack([X_main, X_out])  # n = 2000
    w = rng.pareto(a=2.0, size=2000) + 0.5
    w[:15] = 0.0  # zero-weight points must not trigger 0/0 in HT weights

    init_meds = np.array([0, 1, 998], dtype=np.int64)  # missed outlier cluster & empty/zero-w cluster 0
    res_w = bandit.safe_bandit_swap(
        X, init_meds, metric="euclidean", weights=w, max_iters=3, tie_budget=400, rng=np.random.default_rng(15)
    )
    res_sw = bandit.safe_bandit_swap(
        X, init_meds, metric="euclidean", sample_weight=w, max_iters=3, tie_budget=400, rng=np.random.default_rng(15)
    )
    td_w = _assert_valid_medoid_result(res_w, X, k=3, metric="euclidean", w=w)
    assert np.array_equal(res_w.medoid_indices, res_sw.medoid_indices)
    assert td_w < 0.7 * _total_deviation(X, init_meds, metric="euclidean", w=w)[0]
    assert np.any(res_w.medoid_indices >= 1996)

    # TD == 0 guard (identical points)
    X_dup = np.repeat(np.array([[1.0, 2.0], [3.0, 4.0]]), 20, axis=0)
    res_dup = bandit.safe_bandit_swap(X_dup, np.array([0, 1, 20]), metric="euclidean", rng=15)
    td_dup = _assert_valid_medoid_result(res_dup, X_dup, k=3, metric="euclidean")
    assert td_dup == 0.0
    assert res_dup.converged is True

    # k == 1 (small n <= 4096 and large n > 4096)
    res_k1 = bandit.safe_bandit_swap(X[:100], np.array([0]), metric="euclidean", rng=15)
    td_k1 = _assert_valid_medoid_result(res_k1, X[:100], k=1, metric="euclidean")
    assert td_k1 <= _total_deviation(X[:100], np.array([0]))[0] + 1e-9

    X_big = rng.normal(size=(4500, 4))
    res_k1_big = bandit.safe_bandit_swap(X_big, np.array([0]), metric="euclidean", rng=15)
    _assert_valid_medoid_result(res_k1_big, X_big, k=1, metric="euclidean")

    # k == n and max_iters == 0
    res_kn = bandit.safe_bandit_swap(X[:10], np.arange(10), metric="euclidean", rng=15)
    assert _assert_valid_medoid_result(res_kn, X[:10], k=10) == 0.0
    res_zero_it = bandit.safe_bandit_swap(X[:40], np.array([0, 1, 2]), max_iters=0, rng=15)
    _assert_valid_medoid_result(res_zero_it, X[:40], k=3)
    assert res_zero_it.n_iter == 0 and res_zero_it.converged is False


def test_safe_bandit_swap_invalid_args_raise():
    X, _ = _make_blobs(n=40, k=3, d=4, seed=16)
    with pytest.raises(ValueError):
        bandit.safe_bandit_swap(X, np.array([0, 1, 2]), delta=0.0)
    with pytest.raises(ValueError):
        bandit.safe_bandit_swap(X, np.array([0, 1, 2]), delta=1.0)
    with pytest.raises(ValueError):
        bandit.safe_bandit_swap(X, np.array([0, 1, 2]), delta=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        bandit.safe_bandit_swap(X, np.array([0, 1, 2]), tie_budget=-1)
    with pytest.raises(ValueError):
        bandit.safe_bandit_swap(X, np.array([0, 1, 2]), max_iters=-1)
    with pytest.raises(ValueError):
        bandit.safe_bandit_swap(X, np.array([0, 1, 2]), top_q=0)
    with pytest.raises(ValueError):
        bandit.safe_bandit_swap(X, np.array([0, 1, 2]), tol=-1e-3)
    with pytest.raises(ValueError):
        bandit.safe_bandit_swap(X, np.array([0, 1, 1]))
    with pytest.raises(ValueError):
        bandit.safe_bandit_swap(X, np.array([0, 1, 99]))
    with pytest.raises(ValueError):
        bandit.safe_bandit_swap(
            X, np.array([0, 1, 2]), weights=np.ones(40), sample_weight=np.ones(40)
        )
    with pytest.raises(ValueError):
        bandit.safe_bandit_swap(X, np.array([0, 1, 2]), rng=1, random_state=2)


# ---------------------------------------------------------------------------
# FE-9: Randomized Baselines (bandit_pam, clara, clarans)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine"])
def test_randomized_baselines_all_metrics_and_k_boundaries(metric: str):
    X, y = _make_blobs(n=240, k=4, d=6, spread=0.35, sep=10.0, seed=21)
    if metric == "cosine":
        dirs = np.eye(4, 6, dtype=np.float64)
        X = dirs[y] + np.random.default_rng(21).normal(0.0, 0.04, size=(240, 6))
    rand_td, _ = _total_deviation(X, np.arange(4, dtype=np.int64), metric=metric)

    for fn in (bandit.bandit_pam, bandit.clara, bandit.clarans):
        res = fn(X, k=4, metric=metric, random_state=21)
        td = _assert_valid_medoid_result(res, X, k=4, metric=metric)
        assert td < 0.8 * rand_td

    # k = 1, k = n - 1, k = n on small slice
    X_sm = X[:20]
    for fn in (bandit.bandit_pam, bandit.clara, bandit.clarans):
        for k_val in (1, 19, 20):
            res_k = fn(X_sm, k=k_val, metric=metric, random_state=21)
            td_k = _assert_valid_medoid_result(res_k, X_sm, k=k_val, metric=metric)
            if k_val == 20:
                assert td_k <= 1e-10

    # CLARANS precomputed & large-n k=1 path + weighted parity
    D_sm = tiled_pairwise_distances(X_sm, X_sm, metric="euclidean", device="cpu")
    res_pre = bandit.clarans(D_sm, k=3, metric="precomputed", random_state=21)
    _assert_valid_medoid_result(res_pre, D_sm, k=3, metric="precomputed")

    w_sm = np.linspace(1.0, 3.0, 20)
    res_w = bandit.bandit_pam(X_sm, k=3, metric="euclidean", weights=w_sm, random_state=21)
    res_sw = bandit.bandit_pam(X_sm, k=3, metric="euclidean", sample_weight=w_sm, random_state=21)
    _assert_valid_medoid_result(res_w, X_sm, k=3, metric="euclidean", w=w_sm)
    assert np.array_equal(res_w.medoid_indices, res_sw.medoid_indices)


def test_randomized_baselines_determinism_and_subquadratic_memory():
    X, _ = _make_blobs(n=300, k=4, d=6, seed=22)
    for fn in (bandit.bandit_pam, bandit.clara, bandit.clarans):
        r1 = fn(X, k=4, metric="euclidean", random_state=77)
        r2 = fn(X, k=4, metric="euclidean", random_state=77)
        assert np.array_equal(r1.medoid_indices, r2.medoid_indices)
        assert r1.total_deviation == r2.total_deviation

    # Sub-quadratic memory check at n = 12_000 (an (n, n) float64 matrix would be 1.15 GB)
    rng = np.random.default_rng(23)
    X_big = rng.normal(size=(12_000, 6)).astype(np.float32)
    for fn in (bandit.clara, bandit.clarans, bandit.bandit_pam):
        tracemalloc.start()
        try:
            res = fn(X_big, k=5, metric="euclidean", random_state=23)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 48 * 1024 * 1024
        _assert_valid_medoid_result(res, X_big, k=5, metric="euclidean", rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# FE-10: High-k Pipeline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine", "sqeuclidean"])
def test_high_k_medoids_divisive_knn_and_per_cluster_1medoid_invariant(metric: str):
    X, _ = _make_blobs(n=800, k=100, d=6, spread=0.25, sep=10.0, seed=31)
    if metric == "cosine":
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / np.where(norms == 0.0, 1.0, norms)

    res = high_k.high_k_medoids(X, k=100, metric=metric, knn_k=24, rng=31)
    td = _assert_valid_medoid_result(res, X, k=100, metric=metric, rtol=1e-4, atol=1e-5)
    rand_td, _ = _total_deviation(X, np.arange(100, dtype=np.int64), metric=metric)
    assert td < 0.6 * rand_td

    # Certified metrics must satisfy per-cluster exact 1-medoid optimality against trimed_1medoid
    if metric in ("euclidean", "manhattan"):
        for c in range(100):
            members = np.where(res.labels == c)[0]
            if len(members) <= 1:
                continue
            _, best_local_cost = pruning.trimed_1medoid(
                X[members], metric=metric, is_metric=True
            )
            assigned_med = int(res.medoid_indices[c])
            d_col = tiled_pairwise_distances(
                X[members], X[assigned_med : assigned_med + 1], metric=metric, device="cpu"
            )[:, 0]
            assigned_cost = float(np.sum(d_col))
            assert assigned_cost <= best_local_cost + 1e-6


def test_high_k_medoids_boundaries_weights_duplicates_and_memory():
    X, _ = _make_blobs(n=50, k=5, d=4, seed=32)
    for k_val in (1, 49, 50):
        res_k = high_k.high_k_medoids(X, k=k_val, metric="euclidean", rng=32)
        td_k = _assert_valid_medoid_result(res_k, X, k=k_val, metric="euclidean")
        if k_val == 50:
            assert td_k <= 1e-12

    # Duplicate-heavy: u <= k and u < n with u > k
    X_u_le_k = np.repeat(X[:6], 5, axis=0)
    res_dup1 = high_k.high_k_medoids(X_u_le_k, k=10, metric="euclidean", rng=32)
    assert _assert_valid_medoid_result(res_dup1, X_u_le_k, k=10) <= 1e-12

    X_u_gt_k = np.repeat(X[:25], 3, axis=0)
    w_dup = np.linspace(0.5, 2.0, 75)
    w_dup[:5] = 0.0
    res_dup2 = high_k.high_k_medoids(X_u_gt_k, k=10, metric="euclidean", weights=w_dup, rng=32)
    res_dup2_sw = high_k.high_k_medoids(
        X_u_gt_k, k=10, metric="euclidean", sample_weight=w_dup, rng=32
    )
    _assert_valid_medoid_result(res_dup2, X_u_gt_k, k=10, w=w_dup)
    assert np.array_equal(res_dup2.medoid_indices, res_dup2_sw.medoid_indices)

    # knn_k >= k and precomputed support
    D = tiled_pairwise_distances(X, X, metric="euclidean", device="cpu")
    res_pre = high_k.high_k_medoids(D, k=12, metric="precomputed", knn_k=20, rng=32)
    _assert_valid_medoid_result(res_pre, D, k=12, metric="precomputed")

    with pytest.raises(ValueError):
        high_k.high_k_medoids(X, k=5, knn_k=0)

    # Sub-quadratic memory check at n = 10_000, k = 200
    X_big, _ = _make_blobs(n=10_000, k=200, d=6, spread=0.25, sep=10.0, seed=33)
    tracemalloc.start()
    try:
        res_big = high_k.high_k_medoids(X_big.astype(np.float32), k=200, metric="euclidean", rng=33)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 48 * 1024 * 1024
    _assert_valid_medoid_result(res_big, X_big.astype(np.float32), k=200, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# FE-10: GeoBanditMedoids Unified Router
# ---------------------------------------------------------------------------


def test_geobandit_sklearn_api_and_unfitted_error():
    est = GeoBanditMedoids(n_clusters=3)
    with pytest.raises(AttributeError):
        _ = est.medoid_indices_

    X, _ = _make_blobs(n=160, k=4, d=5, seed=41)
    fitted = est.fit(X)
    assert fitted is est
    assert est.inertia_ == est.result_.total_deviation
    assert np.array_equal(est.medoid_indices_, est.result_.medoid_indices)
    assert np.array_equal(est.labels_, est.result_.labels)
    _assert_valid_medoid_result(est.result_, X, k=3)

    labels = GeoBanditMedoids(n_clusters=3, random_state=7).fit_predict(X)
    est_ref = GeoBanditMedoids(n_clusters=3, random_state=7).fit(X)
    assert np.array_equal(labels, est_ref.labels_)


def test_geobandit_regime_routing_and_explicit_overrides():
    X_s, _ = _make_blobs(n=80, k=3, d=4, seed=42)
    X_m, _ = _make_blobs(n=3000, k=5, d=5, seed=43)
    X_hk, _ = _make_blobs(n=1000, k=100, d=5, spread=0.2, sep=10.0, seed=44)

    e_s = GeoBanditMedoids(n_clusters=3, method="auto", random_state=1).fit(X_s)
    e_m = GeoBanditMedoids(n_clusters=5, method="auto", random_state=1).fit(X_m)
    e_hk = GeoBanditMedoids(n_clusters=100, method="auto", random_state=1).fit(X_hk)

    _assert_valid_medoid_result(e_s.result_, X_s, k=3)
    _assert_valid_medoid_result(e_m.result_, X_m, k=5)
    _assert_valid_medoid_result(e_hk.result_, X_hk, k=100)
    assert "regime1" in e_s.result_.regime_used
    assert "regime1" in e_m.result_.regime_used
    assert "regime3" in e_hk.result_.regime_used

    # Regime 2 check via n > 25_000 (and via RegimeConfig threshold)
    X_r2, _ = _make_blobs(n=26_000, k=5, d=4, spread=0.5, sep=8.0, seed=45)
    e_r2 = GeoBanditMedoids(n_clusters=5, method="auto", random_state=1).fit(X_r2)
    _assert_valid_medoid_result(e_r2.result_, X_r2, k=5, rtol=1e-4, atol=1e-4)
    assert "regime2" in e_r2.result_.regime_used

    # Explicit method overrides
    for meth, expected in (
        ("exact", "regime1"),
        ("fast_pam1", "fast_pam1"),
        ("classic_pam", "classic_pam"),
        ("coreset", "regime2"),
        ("high_k", "regime3"),
        ("bandit", "bandit"),
    ):
        est = GeoBanditMedoids(n_clusters=4, method=meth, random_state=42).fit(X_s)
        _assert_valid_medoid_result(est.result_, X_s, k=4)
        assert expected in est.result_.regime_used.lower()

    # Regime 0 boundaries: k in {1, n-1, n} and duplicate u <= k
    for k_val in (1, 19, 20):
        e0 = GeoBanditMedoids(n_clusters=k_val, random_state=1).fit(X_s[:20])
        _assert_valid_medoid_result(e0.result_, X_s[:20], k=k_val)
        assert "regime0" in e0.result_.regime_used

    X_dup = np.repeat(X_s[:4], 10, axis=0)
    e_dup = GeoBanditMedoids(n_clusters=6, random_state=1).fit(X_dup)
    assert _assert_valid_medoid_result(e_dup.result_, X_dup, k=6) == 0.0
    assert e_dup.result_.regime_used == "regime0_duplicates"


def test_geobandit_is_metric_gate_asymmetric_and_weighted():
    rng = np.random.default_rng(51)
    # Triangle-inequality-violating matrix
    D_bad = np.array(
        [
            [0.0, 1.0, 10.0, 10.0],
            [1.0, 0.0, 1.0, 10.0],
            [10.0, 1.0, 0.0, 1.0],
            [10.0, 10.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    est_ok = GeoBanditMedoids(n_clusters=2, metric="precomputed", is_metric=False, random_state=51).fit(D_bad)
    _assert_valid_medoid_result(est_ok.result_, D_bad, k=2, metric="precomputed")

    with pytest.raises(ValueError):
        GeoBanditMedoids(n_clusters=2, metric="precomputed", is_metric=True).fit(D_bad)
    with pytest.raises(ValueError):
        GeoBanditMedoids(n_clusters=2, metric="sqeuclidean", is_metric=True).fit(rng.normal(size=(20, 4)))
    with pytest.raises(ValueError):
        GeoBanditMedoids(n_clusters=2, metric="cosine", is_metric=True).fit(rng.normal(size=(20, 4)))

    # Asymmetric matrix D != D^T
    D_asym = rng.uniform(0.1, 5.0, size=(30, 30))
    np.fill_diagonal(D_asym, 0.0)
    est_asym = GeoBanditMedoids(n_clusters=4, metric="precomputed", is_metric=False, random_state=51).fit(D_asym)
    _assert_valid_medoid_result(est_asym.result_, D_asym, k=4, metric="precomputed")

    # Weighted fit across methods
    X, _ = _make_blobs(n=120, k=4, d=5, seed=52)
    w = rng.uniform(0.2, 4.0, size=120)
    for meth in ("exact", "coreset", "high_k"):
        est_w = GeoBanditMedoids(n_clusters=4, method=meth, random_state=52).fit(X, sample_weight=w)
        _assert_valid_medoid_result(est_w.result_, X, k=4, w=w)


def test_geobandit_numerical_stability_determinism_and_invalid_inputs():
    rng = np.random.default_rng(61)
    # 1e5 DC offset + 0.1% outlier cluster
    X_main = np.vstack([rng.normal(0.0, 0.5, size=(999, 6)), rng.normal(12.0, 0.5, size=(999, 6))])
    X_out = rng.normal(1000.0, 0.2, size=(2, 6))
    X = np.vstack([X_main, X_out]) + 1e5
    est_off = GeoBanditMedoids(n_clusters=3, metric="euclidean", random_state=61).fit(X)
    _assert_valid_medoid_result(est_off.result_, X, k=3, rtol=1e-4, atol=1e-3)
    assert np.any(est_off.medoid_indices_ >= 1998)

    # Cosine with zero-norm vector
    X_cos = rng.normal(size=(100, 32))
    X_cos[0] = 0.0
    est_cos = GeoBanditMedoids(n_clusters=4, metric="cosine", random_state=61).fit(X_cos)
    _assert_valid_medoid_result(est_cos.result_, X_cos, k=4, metric="cosine", rtol=1e-4, atol=1e-5)
    assert 0 not in set(est_cos.medoid_indices_.tolist())

    # float32 determinism across Regimes 0-3
    X_f32 = X_main[:400].astype(np.float32)
    for cfg in (RegimeConfig(), RegimeConfig(regime1_max_n=100)):
        e1 = GeoBanditMedoids(n_clusters=4, random_state=99, config=cfg).fit(X_f32)
        e2 = GeoBanditMedoids(n_clusters=4, random_state=99, config=cfg).fit(X_f32)
        assert np.array_equal(e1.medoid_indices_, e2.medoid_indices_)
        assert e1.inertia_ == e2.inertia_

    # Invalid constructor / fit args
    with pytest.raises(ValueError):
        GeoBanditMedoids(n_clusters=3, method="bad").fit(X_f32)
    with pytest.raises(ValueError):
        GeoBanditMedoids(n_clusters=3, epsilon=0.0).fit(X_f32)
    with pytest.raises(ValueError):
        GeoBanditMedoids(n_clusters=3, device="tpu").fit(X_f32)
    with pytest.raises(ValueError):
        GeoBanditMedoids(n_clusters=3, metric="bad_metric").fit(X_f32)
    with pytest.raises(ValueError):
        GeoBanditMedoids(n_clusters=3, metric="precomputed", method="coreset").fit(np.zeros((10, 10)))
    with pytest.raises(ValueError):
        GeoBanditMedoids(n_clusters=0).fit(X_f32)
    with pytest.raises(ValueError):
        GeoBanditMedoids(n_clusters=3).fit(X_f32[:10], sample_weight=-np.ones(10))


@pytest.mark.cuda
def test_geobandit_cuda_parity():
    if not cuda_is_available():
        pytest.skip("CUDA unavailable")

    import torch

    tf32_matmul_before = torch.backends.cuda.matmul.allow_tf32
    tf32_cudnn_before = torch.backends.cudnn.allow_tf32
    try:
        X, _ = _make_blobs(n=2500, k=8, d=64, spread=0.6, sep=7.0, seed=71)
        # Regime 1 parity
        e_gpu1 = GeoBanditMedoids(n_clusters=8, metric="euclidean", device="cuda", random_state=71).fit(X)
        e_cpu1 = GeoBanditMedoids(n_clusters=8, metric="euclidean", device="cpu", random_state=71).fit(X)
        c_gpu1 = _assert_valid_medoid_result(e_gpu1.result_, X, k=8, rtol=1e-3, atol=1e-2)
        c_cpu1 = _assert_valid_medoid_result(e_cpu1.result_, X, k=8, rtol=1e-3, atol=1e-2)
        assert abs(c_gpu1 - c_cpu1) <= 0.02 * c_cpu1 + 1e-2

        # Regime 2 parity
        cfg2 = RegimeConfig(regime1_max_n=500)
        e_gpu2 = GeoBanditMedoids(
            n_clusters=8, metric="euclidean", device="cuda", random_state=71, config=cfg2
        ).fit(X)
        e_cpu2 = GeoBanditMedoids(
            n_clusters=8, metric="euclidean", device="cpu", random_state=71, config=cfg2
        ).fit(X)
        c_gpu2 = _assert_valid_medoid_result(e_gpu2.result_, X, k=8, rtol=1e-3, atol=1e-2)
        c_cpu2 = _assert_valid_medoid_result(e_cpu2.result_, X, k=8, rtol=1e-3, atol=1e-2)
        assert abs(c_gpu2 - c_cpu2) <= 0.05 * c_cpu2 + 1e-2
    finally:
        assert torch.backends.cuda.matmul.allow_tf32 == tf32_matmul_before
        assert torch.backends.cudnn.allow_tf32 == tf32_cudnn_before


def test_clara_sparse_positive_weights_regression():
    """Regression test for Reviewer Probe 1: sparse positive weights (0 < count(w > 0) < m_sub < n)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    w = np.zeros(200, dtype=np.float64)
    w[:3] = 1.0

    res = bandit.clara(X, k=3, weights=w, random_state=0)
    td = _assert_valid_medoid_result(res, X, k=3, metric="euclidean", w=w)
    oracle = exact.faster_pam(X, k=3, metric="euclidean", weights=w, random_state=0)
    assert np.isclose(td, oracle.total_deviation, rtol=1e-9, atol=1e-12)

    # Extreme case: only 1 positive weight < k < m_sub < n
    w1 = np.zeros(200, dtype=np.float64)
    w1[17] = 5.0
    res1 = bandit.clara(X, k=3, weights=w1, random_state=7)
    td1 = _assert_valid_medoid_result(res1, X, k=3, metric="euclidean", w=w1)
    assert np.isclose(td1, 0.0, atol=1e-12)


def test_high_k_stage3_knn_local_swap_no_false_positive_n2_slot_regression():
    """Regression test for Reviewer Probe 3: Stage 3 k_nn SWAP must track n2 and avoid false positives."""
    from fastmedoid._v2_legacy.exact import _PrecomputedProvider

    # Explicit 12x12 symmetric zero-diagonal precomputed matrices (k=5, knn_k=2)
    # including seed=0 where stale d2/n2 previously triggered a false-positive regressive swap.
    for seed in (0, 9, 12, 22, 58, 61):
        rng = np.random.default_rng(seed)
        A = rng.uniform(0.5, 100.0, size=(12, 12))
        D = 0.5 * (A + A.T)
        np.fill_diagonal(D, 0.0)

        res = high_k.high_k_medoids(D, k=5, metric="precomputed", knn_k=2, is_metric=False, rng=seed)
        _assert_valid_medoid_result(res, D, k=5, metric="precomputed")

        w = np.ones(12, dtype=np.float64)
        for force_local in (False, True):
            provider = _PrecomputedProvider(D)
            medoids = np.arange(5, dtype=np.int64)
            n1, n2, d1, d2 = provider.nearest_two(medoids)
            td_before = float(np.dot(w, d1))
            med_out, n1_out, n2_out, d1_out, d2_out, td_after, _ = high_k._stage3_knn_local_swap(
                provider=provider,
                medoids=medoids.copy(),
                n1=n1.copy(),
                n2=n2.copy(),
                d1=d1.copy(),
                d2=d2.copy(),
                w=w,
                X_arr=None,
                metric="precomputed",
                knn_eff=2,
                tol_f=1e-9,
                rng_gen=np.random.default_rng(seed),
                force_local_update=force_local,
            )
            _, _, d1_true, _ = provider.nearest_two(med_out)
            td_true = float(np.sum(w * d1_true))
            assert np.isclose(td_after, td_true, atol=1e-12)
            assert td_after <= td_before + 1e-12
            n1_ref, n2_ref, d1_ref, d2_ref = provider.nearest_two(med_out)
            assert np.array_equal(n1_out, n1_ref)
            assert np.array_equal(n2_out, n2_ref)
            assert np.allclose(d1_out, d1_ref, atol=1e-12)
            assert np.allclose(d2_out, d2_ref, atol=1e-12)

    # Explicit n2 == slot removal case: swapping slot 0 removes m_out=0 which was n2 for cluster 1
    D_n2 = np.full((12, 12), 50.0, dtype=np.float64)
    np.fill_diagonal(D_n2, 0.0)
    # Cluster 0: {0, 5, 6}, Cluster 1: {1, 7, 8}, Cluster 2..4: {2,9}, {3,10}, {4,11}
    for i, j, val in (
        (0, 5, 1.0),
        (0, 6, 10.0),
        (5, 6, 1.0),
        (1, 7, 2.0),
        (1, 8, 2.0),
        (7, 8, 20.0),
        (0, 7, 3.0),
        (0, 8, 3.0),  # n2[7] == 0, n2[8] == 0
        (2, 9, 1.0),
        (3, 10, 1.0),
        (4, 11, 1.0),
        (0, 1, 4.0),
        (0, 2, 5.0),
    ):
        D_n2[i, j] = D_n2[j, i] = val
    provider = _PrecomputedProvider(D_n2)
    medoids = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    w = np.ones(12, dtype=np.float64)
    n1, n2, d1, d2 = provider.nearest_two(medoids)
    assert n2[7] == 0 and n2[8] == 0
    td_before = float(np.dot(w, d1))
    med_out, _, _, _, _, td_after, _ = high_k._stage3_knn_local_swap(
        provider=provider,
        medoids=medoids.copy(),
        n1=n1.copy(),
        n2=n2.copy(),
        d1=d1.copy(),
        d2=d2.copy(),
        w=w,
        X_arr=None,
        metric="precomputed",
        knn_eff=2,
        tol_f=1e-9,
        rng_gen=np.random.default_rng(0),
        force_local_update=True,
    )
    assert td_after <= td_before + 1e-12

    # Also exercise float32 polish precision path (Finding 3)
    X_f32, _ = _make_blobs(n=400, k=40, d=16, spread=0.3, sep=8.0, seed=91)
    res_f32 = high_k.high_k_medoids(X_f32.astype(np.float32), k=40, metric="euclidean", rng=91)
    _assert_valid_medoid_result(res_f32, X_f32.astype(np.float32), k=40, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# M4: Exports, Diagnostics, RegimeConfig, Traps, A3 Gating & Edge Cases
# ---------------------------------------------------------------------------


def _make_arya_1swap_trap(n: int, k: int, d: int = 2, seed: int = 101) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gadget_pts = np.array(
        [
            [1.0, 0.0],
            [8.0, -2.0],
            [-1.0, 1.0],
            [-8.0, 5.0],
            [-5.0, 3.0],
            [-9.0, 8.0],
        ],
        dtype=np.float64,
    )
    gadget_ratios = np.array([3.0, 5.0, 7.0, 2.0, 5.0, 9.0], dtype=np.float64)
    gadget_probs = gadget_ratios / np.sum(gadget_ratios)
    n_blocks = max(1, k // 2)
    block_sizes = [n // n_blocks + (1 if i < (n % n_blocks) else 0) for i in range(n_blocks)]
    blocks = []
    for g, b_n in enumerate(block_sizes):
        counts = np.floor(gadget_probs * b_n).astype(np.int64)
        rem = b_n - int(np.sum(counts))
        if rem > 0:
            order = np.argsort(-(gadget_probs * b_n - counts))
            for idx_r in order[:rem]:
                counts[idx_r] += 1
        parts = []
        shift = np.zeros(max(2, d), dtype=np.float64)
        shift[0] = g * 1000.0
        for pt, cnt in zip(gadget_pts, counts):
            if cnt <= 0:
                continue
            row_base = np.zeros(max(2, d), dtype=np.float64)
            row_base[:2] = pt
            row_base += shift
            parts.append(row_base + rng.normal(0.0, 1e-4, size=(int(cnt), max(2, d))))
        blocks.append(np.vstack(parts))
    X = np.vstack(blocks)[:, : max(2, d)]
    perm = rng.permutation(X.shape[0])
    return X[perm].astype(np.float64)


def test_m4_public_exports_metrics_spec_and_regime_config():
    import fast_kmedoids as fk

    expected_exports = (
        "trishell_fast_pam1",
        "bipartite_pam",
        "batched_1medoid_exact",
        "cv_bandit_swap",
        "build_boosted_sensitivity_coreset",
        "d1_seeding",
        "dual_bridge_escape_and_bound",
        "CoresetResult",
        "DualBridgeResult",
        "get_metric_spec",
        "bandit_pam",
        "clara",
        "clarans",
        "coordinate_median",
        "weiszfeld_geometric_median",
    )
    for name in expected_exports:
        assert name in fk.__all__
        assert hasattr(fk, name)

    assert fk.metrics.get_metric_spec("cosine").supports_simd is True
    assert fk.metrics.get_metric_spec("cosine").is_metric is False
    assert fk.metrics.is_metric_dissimilarity("sqeuclidean") is False
    assert fk.metrics.is_metric_dissimilarity("euclidean") is True

    # MedoidResult backward-compatible 7-arg construction + default diagnostics
    r7 = fk.MedoidResult(
        medoid_indices=np.array([0], dtype=np.int64),
        labels=np.zeros(4, dtype=np.int64),
        total_deviation=0.0,
        n_iter=0,
        n_distance_evals=0,
        regime_used="test",
        converged=True,
    )
    assert r7.diagnostics == {}

    cfg = fk.RegimeConfig()
    assert cfg.regime1_max_n == 25_000
    assert cfg.batch_size == 64
    assert cfg.high_k_min_n == 500
    assert cfg.use_trishell is True
    assert cfg.trishell_min_n == 10_000
    assert cfg.use_dual_bridge is True
    assert cfg.use_cv_bandit is True
    assert cfg.small_cluster_batch_threshold == 512


def test_m4_geobandit_escapes_arya_trap_and_k_star_discrete_center_trap():
    # (1) Arya et al. 1-swap trap (n=310, k=10): classic_pam(init='build') gets +24.22% trapped;
    # GeoBanditMedoids via d1_seeding + Regime 1 escapes to exact optimum.
    X_arya = _make_arya_1swap_trap(n=310, k=10, d=2, seed=202)
    res_build = exact.classic_pam(X_arya, k=10, metric="euclidean", init="build")
    est_arya = GeoBanditMedoids(n_clusters=10, metric="euclidean", random_state=202).fit(X_arya)
    td_arya = _assert_valid_medoid_result(est_arya.result_, X_arya, k=10, metric="euclidean")
    assert td_arya < 0.85 * res_build.total_deviation

    # (2) k-star discrete-center trap in Regime 2: bipartite_pam + DualBridge + snap + CV-Bandit++
    rng = np.random.default_rng(203)
    k_star = 3
    hubs = np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]], dtype=np.float64)
    parts = []
    for j in range(k_star):
        parts.append(hubs[j : j + 1])  # single hub point
        angles = np.linspace(0.0, 2.0 * np.pi, 140, endpoint=False)
        leaves = hubs[j] + np.column_stack([np.cos(angles), np.sin(angles)]) + rng.normal(0.0, 1e-4, size=(140, 2))
        parts.append(leaves)
    X_star = np.vstack(parts)
    cfg_r2 = RegimeConfig(
        regime1_max_n=100,
        high_k_min_n=1000,
        use_trishell=True,
        use_dual_bridge=True,
        dual_bridge_full_x_max_ops=10_000_000,
        bipartite_full_x_max_ops=10_000_000,
    )
    est_star = GeoBanditMedoids(
        n_clusters=k_star, metric="euclidean", epsilon=0.1, random_state=203, config=cfg_r2
    ).fit(X_star)
    td_star = _assert_valid_medoid_result(est_star.result_, X_star, k=k_star, metric="euclidean")
    # Hubs achieve TD = 3 * 140 * 1.0 = 420.0; leaf-only would be >= 500
    assert td_star < 430.0
    diag = est_star.result_.diagnostics
    assert diag["dual_lower_bound"] <= est_star.inertia_ + 1e-7
    assert diag["duality_gap"] >= 0.0
    assert diag["certificate_pool"] in ("X", "W")
    assert "effective_epsilon" in diag and "rescaling_factor_rw" in diag
    assert "certificate_delta" in diag and "coreset_size" in diag
    assert "escaped" in diag


def test_m4_geobandit_a3_gate_diagnostics_duplicates_kn_nonreflexive_and_tiny_scale(monkeypatch):
    rng = np.random.default_rng(204)
    X, _ = _make_blobs(n=260, k=4, d=5, spread=0.5, sep=8.0, seed=204)

    # (1) Regime 2 with is_metric=False (A3) must bypass coreset and DualBridge
    from fastmedoid._v2_legacy import coreset, oracles

    def _boom(*args, **kwargs):  # pragma: no cover
        raise AssertionError("Coreset/DualBridge must not run under is_metric=False")

    monkeypatch.setattr(coreset, "build_boosted_sensitivity_coreset", _boom)
    monkeypatch.setattr(oracles, "dual_bridge_escape_and_bound", _boom)

    cfg_a3 = RegimeConfig(regime1_max_n=100, high_k_min_n=1000)
    est_a3 = GeoBanditMedoids(
        n_clusters=4, metric="euclidean", is_metric=False, random_state=204, config=cfg_a3
    ).fit(X, y=np.zeros(260))
    _assert_valid_medoid_result(est_a3.result_, X, k=4, metric="euclidean")
    assert est_a3.result_.regime_used == "regime2_cv_bandit_a3"
    assert est_a3.result_.diagnostics == {}

    monkeypatch.undo()

    # (2) Regime 2 duplicate collapsing u < n must forward diagnostics
    X_dup = np.vstack([X, X[:40]])
    w_dup = np.linspace(0.5, 2.5, len(X_dup))
    cfg_r2 = RegimeConfig(regime1_max_n=100, high_k_min_n=1000, use_dual_bridge=True)
    est_dup = GeoBanditMedoids(
        n_clusters=4, metric="euclidean", epsilon=0.1, random_state=204, config=cfg_r2
    ).fit(X_dup, sample_weight=w_dup)
    _assert_valid_medoid_result(est_dup.result_, X_dup, k=4, metric="euclidean", w=w_dup)
    assert "dual_lower_bound" in est_dup.result_.diagnostics
    assert est_dup.result_.diagnostics["dual_lower_bound"] <= est_dup.inertia_ + 1e-7

    # (3) k == n precomputed non-reflexive / nonzero diagonal parity
    n_pre = 10
    D_nr = rng.uniform(2.0, 5.0, size=(n_pre, n_pre))
    np.fill_diagonal(D_nr, 3.0)
    D_nr[0, 1] = 0.25  # off-diagonal strictly smaller than diagonal D_nr[0, 0]
    w_pre = rng.uniform(0.5, 2.0, size=n_pre)
    est_kn = GeoBanditMedoids(
        n_clusters=n_pre, metric="precomputed", is_metric=False, random_state=204
    ).fit(D_nr, sample_weight=w_pre)
    exp_labels = np.argmin(D_nr, axis=1).astype(np.int64)
    exp_td = float(np.sum(w_pre * D_nr[np.arange(n_pre), exp_labels]))
    assert np.array_equal(est_kn.labels_, exp_labels)
    assert np.isclose(est_kn.inertia_, exp_td, atol=1e-12)

    # (4) tiny-scale 1e-6 sqeuclidean with tol=0.0
    X_tiny = X[:60] * 1e-6
    est_tiny = GeoBanditMedoids(
        n_clusters=4, metric="sqeuclidean", random_state=204, config=RegimeConfig(tol=0.0)
    ).fit(X_tiny)
    _assert_valid_medoid_result(est_tiny.result_, X_tiny, k=4, metric="sqeuclidean", rtol=1e-5, atol=1e-18)

    # (5) Regime 1 trishell routing toggle & fit_predict(X, y=..., sample_weight=...)
    cfg_ts = RegimeConfig(trishell_min_n=50, use_trishell=True, high_k_min_n=1000)
    est_ts = GeoBanditMedoids(n_clusters=4, metric="sqeuclidean", random_state=204, config=cfg_ts)
    lbl_ts = est_ts.fit_predict(X, y=None, sample_weight=w_dup[:260])
    assert np.array_equal(lbl_ts, est_ts.labels_)
    assert est_ts.result_.regime_used == "regime1_trishell_fast_pam1"

    cfg_no_ts = RegimeConfig(trishell_min_n=50, use_trishell=False, high_k_min_n=1000)
    est_nts = GeoBanditMedoids(n_clusters=4, metric="sqeuclidean", random_state=204, config=cfg_no_ts).fit(
        X, sample_weight=w_dup[:260]
    )
    assert "faster_pam" in est_nts.result_.regime_used

    # (6) Regime 2 with use_dual_bridge=False and use_cv_bandit=False toggles
    cfg_no_db = RegimeConfig(
        regime1_max_n=100, high_k_min_n=1000, use_dual_bridge=False, use_cv_bandit=False
    )
    est_no_db = GeoBanditMedoids(n_clusters=4, metric="euclidean", random_state=204, config=cfg_no_db).fit(X)
    _assert_valid_medoid_result(est_no_db.result_, X, k=4, metric="euclidean")
    assert "coreset_size" in est_no_db.result_.diagnostics
    assert "dual_lower_bound" not in est_no_db.result_.diagnostics


def test_m4_bipartite_trishell_hook_direct_is_metric_false_forwarding(monkeypatch):
    from fastmedoid._v2_legacy import router as router_mod

    rng = np.random.default_rng(909)
    X = rng.normal(0.0, 1.0, size=(30, 6))
    clients = np.arange(10, dtype=np.int64)
    client_weights = np.ones(10, dtype=np.float64)
    candidates = np.arange(30, dtype=np.int64)

    for metric in ("euclidean", "sqeuclidean", "cosine"):
        recorded: dict[str, object] = {}

        def _fake_batched(*args, **kwargs):
            recorded["batched_is_metric"] = kwargs.get("is_metric")
            return MedoidResult(
                medoid_indices=np.array([0, 1, 2], dtype=np.int64),
                labels=np.zeros(len(clients), dtype=np.int64),
                total_deviation=1.0,
                n_iter=1,
                n_distance_evals=10,
                regime_used="fake",
                converged=True,
            )

        def _fake_bipartite(*args, **kwargs):
            recorded["bipartite_is_metric"] = kwargs.get("is_metric")
            recorded["bipartite_use_trishell"] = kwargs.get("use_trishell")
            return MedoidResult(
                medoid_indices=np.array([0, 1, 2], dtype=np.int64),
                labels=np.zeros(len(clients), dtype=np.int64),
                total_deviation=1.0,
                n_iter=1,
                n_distance_evals=10,
                regime_used="fake",
                converged=True,
            )

        monkeypatch.setattr(router_mod, "batched_faster_pam", _fake_batched)
        monkeypatch.setattr(router_mod, "exact_bipartite_pam", _fake_bipartite)

        router_mod._bipartite_trishell_hook(
            D_or_X=X,
            clients=clients,
            client_weights=client_weights,
            k=3,
            metric=metric,
            candidates=candidates,
            init="pam_w",
            tol=1e-9,
            max_iter=10,
            random_state=np.random.default_rng(909),
            device="cpu",
            is_metric=False,
        )
        assert recorded["batched_is_metric"] is False
        assert recorded["bipartite_is_metric"] is False
        assert recorded["bipartite_use_trishell"] is False

    # Confirm is_metric=None on euclidean still enables TriShell
    recorded_none: dict[str, object] = {}

    def _rec_bipartite_none(*args, **kwargs):
        recorded_none["is_metric"] = kwargs.get("is_metric")
        recorded_none["use_trishell"] = kwargs.get("use_trishell")
        return MedoidResult(
            medoid_indices=np.array([0, 1, 2], dtype=np.int64),
            labels=np.zeros(len(clients), dtype=np.int64),
            total_deviation=1.0,
            n_iter=1,
            n_distance_evals=10,
            regime_used="fake",
            converged=True,
        )

    monkeypatch.undo()
    monkeypatch.setattr(router_mod, "exact_bipartite_pam", _rec_bipartite_none)
    router_mod._bipartite_trishell_hook(
        D_or_X=X,
        clients=clients,
        client_weights=client_weights,
        k=3,
        metric="euclidean",
        candidates=candidates,
        init="lab",
        tol=1e-9,
        max_iter=10,
        random_state=np.random.default_rng(909),
        device="cpu",
        is_metric=None,
    )
    assert recorded_none["is_metric"] is None
    assert recorded_none["use_trishell"] is True


def test_final_high_d_routing_trishell_eager_fallback_asymmetric_and_small_n_fastpath(monkeypatch):
    rng = np.random.default_rng(777)

    # 1. regime1_high_d_threshold routing (including is_metric=False A3 preservation)
    X_hd = rng.normal(0.0, 1.0, size=(120, 48))
    cfg_hd = RegimeConfig(
        regime1_high_d_threshold=32,
        regime1_high_d_max_n=80,
        high_k_min_n=1000,
    )
    assert cfg_hd.regime1_high_d_threshold == 32
    assert cfg_hd.regime1_high_d_max_n == 80
    assert RegimeConfig().regime1_high_d_threshold == 32
    assert RegimeConfig().regime1_high_d_max_n == 10_000

    est_hd = GeoBanditMedoids(
        n_clusters=4, metric="euclidean", epsilon=0.1, random_state=777, config=cfg_hd
    ).fit(X_hd)
    _assert_valid_medoid_result(est_hd.result_, X_hd, k=4, metric="euclidean")
    assert "regime2" in est_hd.result_.regime_used

    est_hd_a3 = GeoBanditMedoids(
        n_clusters=4, metric="euclidean", is_metric=False, random_state=777, config=cfg_hd
    ).fit(X_hd)
    _assert_valid_medoid_result(est_hd_a3.result_, X_hd, k=4, metric="euclidean")
    assert est_hd_a3.result_.regime_used == "regime2_cv_bandit_a3"

    # 2. TriShell eager_fallback=False (bit-exact FastPAM1) vs eager_fallback=True on unclustered N(0,1)
    X_uncl = rng.normal(0.0, 1.0, size=(100, 16))
    r_ts_strict = exact.trishell_fast_pam1(
        X_uncl, k=5, metric="euclidean", init="lab", random_state=777, eager_fallback=False
    )
    r_fp1 = exact.fast_pam1(
        X_uncl, k=5, metric="euclidean", init="lab", random_state=777, use_trishell=False
    )
    assert r_ts_strict.regime_used == "regime1_trishell_fast_pam1"
    assert np.array_equal(r_ts_strict.medoid_indices, r_fp1.medoid_indices)
    assert np.isclose(r_ts_strict.total_deviation, r_fp1.total_deviation, atol=1e-12)

    r_ts_eager = exact.trishell_fast_pam1(
        X_uncl, k=5, metric="euclidean", init="lab", random_state=777, eager_fallback=True
    )
    _assert_valid_medoid_result(r_ts_eager, X_uncl, k=5, metric="euclidean")
    assert r_ts_eager.regime_used == "regime1_trishell_eager_fallback"

    # 3. asymmetric_precomputed parity for small-n (<=1024) and 1024 < n <= 2500
    for n_pre in (120, 1100):
        D_asym = rng.uniform(1.0, 10.0, size=(n_pre, n_pre))
        D_asym[np.triu(np.ones((n_pre, n_pre), dtype=bool), k=1)] *= 3.5
        np.fill_diagonal(D_asym, 0.0)
        est_asym = GeoBanditMedoids(
            n_clusters=6, metric="precomputed", is_metric=False, random_state=777
        ).fit(D_asym)
        ref_build = exact.batched_faster_pam(
            D_asym,
            k=6,
            metric="precomputed",
            init="build",
            batch_size=64,
            is_metric=False,
            random_state=777,
        )
        assert np.isclose(est_asym.inertia_, ref_build.total_deviation, rtol=1e-12, atol=1e-12)

    # 4. Small-n compiled fast-path (n <= 600 and 600 < n <= 1024) + is_metric=False A3 safety
    X_s = rng.normal(0.0, 2.0, size=(150, 8))
    w_s = rng.uniform(0.5, 2.0, size=150)
    est_s1 = GeoBanditMedoids(n_clusters=5, metric="manhattan", device="cpu", random_state=777).fit(
        X_s, sample_weight=w_s
    )
    est_s2 = GeoBanditMedoids(n_clusters=5, metric="manhattan", device="cpu", random_state=777).fit(
        X_s, sample_weight=w_s
    )
    _assert_valid_medoid_result(est_s1.result_, X_s, k=5, metric="manhattan", w=w_s)
    assert est_s1.result_.regime_used == "regime1_faster_pam_fast"
    assert np.array_equal(est_s1.medoid_indices_, est_s2.medoid_indices_)

    X_m = rng.normal(0.0, 2.0, size=(650, 8))
    est_m = GeoBanditMedoids(
        n_clusters=6, metric="cosine", device="cpu", random_state=777, config=RegimeConfig(high_k_min_n=1000)
    ).fit(X_m)
    _assert_valid_medoid_result(est_m.result_, X_m, k=6, metric="cosine")
    assert est_m.result_.regime_used == "regime1_faster_pam_fast"

    # A3 safety: is_metric=False must NOT invoke d1_seeding_precomputed_numba
    from fastmedoid._v2_legacy.backends import simd_kernels

    def _no_d1(*args, **kwargs):  # pragma: no cover
        raise AssertionError("d1_seeding_precomputed_numba must not run under is_metric=False")

    monkeypatch.setattr(simd_kernels, "d1_seeding_precomputed_numba", _no_d1)
    est_a3_small = GeoBanditMedoids(
        n_clusters=5, metric="euclidean", device="cpu", is_metric=False, random_state=777
    ).fit(X_s)
    _assert_valid_medoid_result(est_a3_small.result_, X_s, k=5, metric="euclidean")
    assert est_a3_small.result_.regime_used == "regime1_faster_pam_fast"
