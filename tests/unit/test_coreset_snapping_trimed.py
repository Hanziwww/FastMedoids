# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Milestone M3: coreset compression (FE-7), trimed & snapping (FE-8)."""

from __future__ import annotations

import math
import tracemalloc
import warnings

import numpy as np
import pytest
from scipy.spatial.distance import cdist

import fast_kmedoids
from fast_kmedoids import coreset, exact, pruning, snapping
from fast_kmedoids.backends import tiled_pairwise_distances


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _bruteforce_1medoid(D: np.ndarray, w: np.ndarray | None = None) -> tuple[int, float]:
    n = D.shape[0]
    wt = np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    costs = wt @ D
    idx = int(np.argmin(costs))
    return idx, float(costs[idx])


def _total_deviation(
    X_or_D: np.ndarray,
    meds: np.ndarray,
    metric: str = "euclidean",
    w: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    n = X_or_D.shape[0]
    wt = np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    if metric == "precomputed":
        D_sub = X_or_D[:, meds]
    else:
        D_sub = tiled_pairwise_distances(X_or_D, X_or_D[meds], metric=metric, device="cpu")
    labels = np.argmin(D_sub, axis=1).astype(np.int64)
    d1 = D_sub[np.arange(n), labels]
    return float(np.dot(wt, d1)), labels


# ---------------------------------------------------------------------------
# FE-7: D^1 Seeding & Sensitivity Coreset Compression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev", "sqeuclidean", "cosine"])
def test_d1_seeding_all_feature_metrics_and_edge_k(metric: str):
    rng = np.random.default_rng(101)
    X = np.vstack(
        [
            rng.normal(0.0, 0.2, size=(40, 5)),
            rng.normal(8.0, 0.2, size=(40, 5)),
            rng.normal(-8.0, 0.2, size=(40, 5)),
        ]
    )
    if metric == "cosine":
        X[0] = 0.0  # zero-norm cosine row must remain safe and finite

    centers = coreset.d1_seeding(X, k=3, metric=metric, rng=101)
    assert centers.dtype == np.int64
    assert centers.shape == (3,)
    assert len(np.unique(centers)) == 3
    assert np.all((centers >= 0) & (centers < len(X)))

    # k=1 and k=n edge cases
    c1 = coreset.d1_seeding(X, k=1, metric=metric, rng=101)
    assert c1.shape == (1,) and 0 <= c1[0] < len(X)
    cn = coreset.d1_seeding(X[:10], k=10, metric=metric, rng=101)
    assert cn.shape == (10,) and np.array_equal(np.sort(cn), np.arange(10))


def test_d1_seeding_weighted_and_sample_weight_alias():
    rng = np.random.default_rng(102)
    X = rng.normal(size=(80, 4))
    w = rng.uniform(0.1, 5.0, size=80)
    w[:5] = 0.0

    c_w = coreset.d1_seeding(X, k=4, metric="euclidean", weights=w, rng=np.random.default_rng(9))
    c_sw = coreset.d1_seeding(
        X, k=4, metric="euclidean", sample_weight=w, rng=np.random.default_rng(9)
    )
    assert np.array_equal(c_w, c_sw)
    assert len(np.unique(c_w)) == 4


def test_coreset_contract_epsilon_scaling_cap_and_memory():
    rng = np.random.default_rng(201)
    X = np.vstack([rng.normal(loc=6.0 * i, scale=0.6, size=(500, 6)) for i in range(4)])

    W_coarse, w_coarse = coreset.build_sensitivity_coreset(
        X, k=4, metric="euclidean", epsilon=0.3, rng=np.random.default_rng(201)
    )
    W_fine, w_fine = coreset.build_sensitivity_coreset(
        X, k=4, metric="euclidean", epsilon=0.05, rng=np.random.default_rng(201)
    )

    for W, w in ((W_coarse, w_coarse), (W_fine, w_fine)):
        assert W.dtype == np.int64 and w.dtype == np.float64
        assert W.ndim == 1 and w.ndim == 1 and W.shape == w.shape
        assert len(np.unique(W)) == len(W)
        assert 4 <= len(W) <= 1000
        assert np.all(w >= 0.0)
        assert np.isclose(np.sum(w), 2000.0, rtol=1e-10, atol=1e-10)

    assert len(W_fine) >= len(W_coarse)

    # Cap at m_cap = 10_000 on n = 22_000 and sub-quadratic memory check
    X_big = rng.normal(size=(22_000, 8)).astype(np.float32)
    tracemalloc.start()
    try:
        W_big, w_big = coreset.build_sensitivity_coreset(
            X_big, k=10, metric="euclidean", epsilon=0.05, rng=np.random.default_rng(202)
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert 10 <= len(W_big) <= 10_000
    assert np.isclose(np.sum(w_big), 22_000.0, rtol=1e-8)
    # Full 22k x 22k float64 matrix would be ~3.87 GB; tiled coreset stays tiny (< 32 MB peak)
    assert peak < 32 * 1024 * 1024


def test_coreset_0_1pct_outlier_offset_1e5_and_pareto_weights():
    rng = np.random.default_rng(203)
    c1 = rng.normal(0.0, 0.5, size=(999, 8))
    c2 = rng.normal(6.0, 0.5, size=(999, 8))
    outliers = np.full((2, 8), 0.0)
    outliers[:, 0] = 1000.0
    X = np.vstack([c1, c2, outliers]) + 1e5  # 1e5 DC offset

    W, w = coreset.build_sensitivity_coreset(
        X, k=3, metric="euclidean", epsilon=0.05, rng=np.random.default_rng(203)
    )
    assert np.any(W >= 1998), "Coreset must retain 0.1% distant outlier cluster"
    assert np.isclose(np.sum(w), 2000.0, rtol=1e-10)

    res_core = exact.faster_pam(X[W], k=3, metric="euclidean", weights=w, random_state=203)
    core_cost, _ = _total_deviation(X, W[res_core.medoid_indices], metric="euclidean")
    res_full = exact.faster_pam(X, k=3, metric="euclidean", random_state=203)
    full_cost, _ = _total_deviation(X, res_full.medoid_indices, metric="euclidean")
    assert core_cost <= 1.25 * full_cost + 1e-6

    # Skewed Pareto weights
    w_in = rng.pareto(a=2.0, size=2000) + 0.1
    W_p, w_p = coreset.build_sensitivity_coreset(
        X, k=3, metric="euclidean", epsilon=0.06, sample_weight=w_in, rng=np.random.default_rng(204)
    )
    assert np.isclose(np.sum(w_p), float(np.sum(w_in)), rtol=1e-10)
    assert len(np.unique(W_p)) == len(W_p)


def test_coreset_cost_zero_duplicates_small_n_and_zero_weights():
    # Small-n guard: n // 2 < k
    for n, k in ((5, 5), (6, 5), (7, 4)):
        X_s = np.random.default_rng(301).normal(size=(n, 4))
        W_s, w_s = coreset.build_sensitivity_coreset(X_s, k=k, epsilon=0.1, rng=301)
        assert k <= len(W_s) <= n
        assert len(np.unique(W_s)) == len(W_s)
        assert np.isclose(np.sum(w_s), float(n), rtol=1e-10)

    # Cost(X, A) == 0 with <= k unique points (u < k and u == k)
    X_two = np.vstack([np.zeros((40, 4)), np.ones((40, 4))])
    W_two, w_two = coreset.build_sensitivity_coreset(X_two, k=5, epsilon=0.1, rng=302)
    assert len(W_two) == 5
    assert len(np.unique(W_two)) == 5
    assert np.isclose(np.sum(w_two), 80.0, rtol=1e-10)

    # Collinear vectors under cosine (distinct rows, Cost(X, A) == 0)
    scales = np.linspace(1.0, 10.0, 100)[:, None]
    X_col = np.hstack([scales, np.zeros((100, 3))])
    W_col, w_col = coreset.build_sensitivity_coreset(
        X_col, k=3, metric="cosine", epsilon=0.1, rng=303
    )
    assert 3 <= len(W_col) <= 50
    assert np.isclose(np.sum(w_col), 100.0, rtol=1e-10)

    # Sparse positive weights (only 2 positive weights out of 60 rows, k=5)
    X_sp = np.random.default_rng(304).normal(size=(60, 4))
    w_sp = np.zeros(60, dtype=np.float64)
    w_sp[3] = 2.5
    w_sp[41] = 7.5
    W_sp, w_sp_out = coreset.build_sensitivity_coreset(
        X_sp, k=5, metric="euclidean", epsilon=0.1, weights=w_sp, rng=304
    )
    assert 5 <= len(W_sp) <= 30
    assert len(np.unique(W_sp)) == len(W_sp)
    assert np.isclose(np.sum(w_sp_out), 10.0, rtol=1e-10)


def test_coreset_invalid_inputs_raise():
    X = np.random.default_rng(401).normal(size=(30, 4))
    for bad_eps in (0.0, -0.1, np.nan, np.inf, True, "0.1"):
        with pytest.raises(ValueError):
            coreset.build_sensitivity_coreset(X, k=3, epsilon=bad_eps)  # type: ignore[arg-type]
    for bad_k in (0, -1, 31, True, 2.5):
        with pytest.raises(ValueError):
            coreset.build_sensitivity_coreset(X, k=bad_k)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        coreset.build_sensitivity_coreset(X, k=3, metric="precomputed")
    with pytest.raises(ValueError):
        coreset.build_sensitivity_coreset(X, k=3, metric="unknown_metric")
    with pytest.raises(ValueError):
        coreset.build_sensitivity_coreset(X, k=3, rng=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        coreset.build_sensitivity_coreset(
            X, k=3, weights=np.ones(30), sample_weight=np.ones(30) * 2.0
        )
    X_bad = X.copy()
    X_bad[0, 1] = np.inf
    with pytest.raises(ValueError):
        coreset.build_sensitivity_coreset(X_bad, k=3)


# ---------------------------------------------------------------------------
# FE-8: trimed_1medoid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev"])
def test_trimed_exact_parity_weighted_and_offset(metric: str):
    rng = np.random.default_rng(501)
    X = rng.normal(0.0, 1.5, size=(120, 6)) + 1e5
    w = rng.uniform(0.0, 4.0, size=120)
    w[:10] = 0.0  # zero-weight rows remain valid candidate medoids

    D_ref = cdist(X, X, metric="cityblock" if metric == "manhattan" else metric)
    _, ref_cost = _bruteforce_1medoid(D_ref, w=w)

    idx, cost = pruning.trimed_1medoid(X, metric=metric, is_metric=True, weights=w)
    assert 0 <= idx < 120
    assert np.isclose(cost, ref_cost, rtol=1e-9, atol=1e-9)
    actual_cost = float(np.dot(w, D_ref[:, idx]))
    assert np.isclose(actual_cost, ref_cost, rtol=1e-9, atol=1e-9)

    # Also test certified precomputed D
    idx_d, cost_d = pruning.trimed_1medoid(D_ref, metric="precomputed", is_metric=True, weights=w)
    assert 0 <= idx_d < 120
    assert np.isclose(cost_d, ref_cost, rtol=1e-9, atol=1e-9)


def test_trimed_strict_is_metric_gate_and_fe6_05_guards():
    X = np.random.default_rng(502).normal(size=(30, 4))

    for bad_metric in ("sqeuclidean", "cosine"):
        with pytest.raises(ValueError):
            pruning.trimed_1medoid(X, metric=bad_metric, is_metric=True)
        with pytest.raises(ValueError):
            pruning.trimed_1medoid(X, metric=bad_metric, is_metric=False)

    with pytest.raises(ValueError):
        pruning.trimed_1medoid(X, metric="euclidean", is_metric=False)
    with pytest.raises(ValueError):
        pruning.trimed_1medoid(X, metric="manhattan", is_metric=False)
    with pytest.raises(ValueError):
        pruning.trimed_1medoid(X, metric="unknown", is_metric=True)

    # Mirror test_t2_fe6_05 D_bad triangle-inequality violation
    D_bad = np.array([[0.0, 1.0, 10.0], [1.0, 0.0, 1.0], [10.0, 1.0, 0.0]])
    with pytest.raises(ValueError):
        pruning.trimed_1medoid(D_bad, metric="precomputed", is_metric=False)
    with pytest.raises(ValueError):
        pruning.trimed_1medoid(D_bad, metric="precomputed", is_metric=True)

    # Asymmetric and nonzero diagonal precomputed D must also fail is_metric=True
    D_asym = np.array([[0.0, 1.0, 2.0], [2.0, 0.0, 1.0], [2.0, 1.0, 0.0]])
    with pytest.raises(ValueError):
        pruning.trimed_1medoid(D_asym, metric="precomputed", is_metric=True)

    D_diag = np.array([[0.1, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    with pytest.raises(ValueError):
        pruning.trimed_1medoid(D_diag, metric="precomputed", is_metric=True)


def test_trimed_edge_cases_m1_m2_square_features_and_duplicates():
    # m = 1
    idx1, c1 = pruning.trimed_1medoid(np.array([[1.0, 2.0, 3.0]]), metric="euclidean")
    assert idx1 == 0 and c1 == 0.0

    # m = 2 with square (2, 2) feature array (must NOT confuse with precomputed)
    X2 = np.array([[0.0, 0.0], [3.0, 4.0]])
    idx2, c2 = pruning.trimed_1medoid(X2, metric="euclidean", weights=np.array([1.0, 3.0]))
    assert idx2 == 1 and np.isclose(c2, 5.0, atol=1e-12)

    # All identical rows
    X_same = np.tile(np.array([[2.0, -1.0, 4.0]]), (25, 1))
    idx_s, c_s = pruning.trimed_1medoid(X_same, metric="manhattan")
    assert idx_s == 0 and c_s == 0.0

    # Duplicate-heavy with weights
    rng = np.random.default_rng(503)
    base = rng.normal(size=(5, 4))
    X_dup = base[rng.integers(0, 5, size=90)]
    w_dup = rng.uniform(0.5, 2.0, size=90)
    D_dup = cdist(X_dup, X_dup, metric="euclidean")
    _, ref_cost = _bruteforce_1medoid(D_dup, w=w_dup)
    idx_d, cost_d = pruning.trimed_1medoid(X_dup, metric="euclidean", weights=w_dup)
    assert 0 <= idx_d < 90 and np.isclose(cost_d, ref_cost, rtol=1e-9, atol=1e-9)

    # Top-level lazy export parity
    assert fast_kmedoids.trimed_1medoid is pruning.trimed_1medoid


@pytest.mark.cuda
def test_trimed_cuda_cpu_parity():
    from fast_kmedoids.backends import cuda_is_available

    if not cuda_is_available():
        pytest.skip("CUDA device not available")
    X = np.random.default_rng(504).normal(size=(250, 16)).astype(np.float32)
    idx_cpu, c_cpu = pruning.trimed_1medoid(X, metric="euclidean", device="cpu")
    idx_gpu, c_gpu = pruning.trimed_1medoid(X, metric="euclidean", device="cuda")
    assert np.isclose(c_cpu, c_gpu, rtol=1e-5, atol=1e-4)
    assert 0 <= idx_gpu < 250


# ---------------------------------------------------------------------------
# FE-8: Weiszfeld Geometric Median, Coordinate Median & Snapping
# ---------------------------------------------------------------------------


def test_coordinate_median_exact_weighted_and_unweighted():
    X = np.array([[0.0, 10.0], [2.0, 4.0], [10.0, 1.0], [3.0, 2.0]])
    cm_unw = snapping.coordinate_median(X)
    # Even-m unweighted L1 median interval is [x_{(m/2-1)}, x_{(m/2)}]; verify exact L1 optimality
    for col in range(X.shape[1]):
        vals = X[:, col]
        cand_costs = np.array([np.sum(np.abs(vals - v)) for v in vals])
        cm_cost = float(np.sum(np.abs(vals - cm_unw[col])))
        assert cm_cost <= float(np.min(cand_costs)) + 1e-12
    # Odd-m unweighted L1 median is unique and matches np.median exactly
    X_odd = np.vstack([X, [[5.0, 6.0]]])
    assert np.allclose(snapping.coordinate_median(X_odd), np.median(X_odd, axis=0))

    # Weighted 1D exact L1 check against dense grid
    rng = np.random.default_rng(601)
    Xw = rng.normal(size=(35, 3))
    w = rng.uniform(0.0, 5.0, size=35)
    w[0] = 0.0
    cm_w = snapping.coordinate_median(Xw, weights=w)
    for col in range(3):
        vals = Xw[:, col]
        cand_costs = np.array([np.sum(w * np.abs(vals - v)) for v in vals])
        cm_cost = float(np.sum(w * np.abs(vals - cm_w[col])))
        assert cm_cost <= float(np.min(cand_costs)) + 1e-12


def test_weiszfeld_singularity_coincidence_and_chunking():
    # Single point
    z1 = snapping.weiszfeld_geometric_median(np.array([[1.0, -2.0, 3.0]]))
    assert np.allclose(z1, [1.0, -2.0, 3.0])

    # Coinciding points (50% exact at center) -> Vardi-Zhang must converge to exact center
    rng = np.random.default_rng(602)
    center = np.array([2.0, -3.0, 1.0, 0.5])
    X_coinc = np.vstack([center + rng.normal(0.0, 2.0, size=(40, 4)), np.tile(center, (40, 1))])
    z_c = snapping.weiszfeld_geometric_median(X_coinc)
    assert np.all(np.isfinite(z_c))
    assert np.linalg.norm(z_c - center) < 1e-6

    # Weighted large cluster exercising >4096 row chunking
    X_big = rng.normal(loc=1.5, scale=1.0, size=(5000, 4))
    w_big = rng.uniform(0.5, 2.0, size=5000)
    z_big = snapping.weiszfeld_geometric_median(X_big, weights=w_big)
    obj_z = float(np.sum(w_big * np.linalg.norm(X_big - z_big, axis=1)))
    obj_mean = float(np.sum(w_big * np.linalg.norm(X_big - np.average(X_big, axis=0, weights=w_big), axis=1)))
    assert obj_z <= obj_mean + 1e-9


@pytest.mark.parametrize(
    "metric",
    ["euclidean", "manhattan", "chebyshev", "sqeuclidean", "cosine"],
)
def test_snap_clusters_all_feature_metrics_monotonic_and_offset(metric: str):
    rng = np.random.default_rng(701)
    centers = np.array([[0.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0], [0.0, 10.0, 0.0, 0.0]])
    X = np.vstack([c + rng.normal(0.0, 0.8, size=(60, 4)) for c in centers])
    if metric != "cosine":
        X = X + 1e5  # verify offset resilience for euclidean/manhattan/chebyshev/sqeuclidean
    else:
        X[0] = 0.0  # zero-norm cosine vector safety

    w = rng.uniform(0.5, 2.0, size=len(X))
    # Peripheral initial medoids
    init_meds = np.array([59, 119, 179], dtype=np.int64)
    pre_cost, labels = _total_deviation(X, init_meds, metric=metric, w=w)

    snapped = snapping.snap_clusters_to_medoids(
        X, labels, init_meds, metric=metric, top_r=8, weights=w, rng=701
    )
    assert snapped.dtype == np.int64 and snapped.shape == (3,)
    assert len(np.unique(snapped)) == 3
    snap_cost, _ = _total_deviation(X, snapped, metric=metric, w=w)
    assert snap_cost <= pre_cost + 1e-9


def test_snap_clusters_hollow_sphere_collapsed_and_precomputed():
    # Hollow sphere S^{d-1}
    rng = np.random.default_rng(702)
    X_sph = rng.normal(size=(300, 8))
    X_sph /= np.linalg.norm(X_sph, axis=1, keepdims=True)
    labels = np.zeros(300, dtype=np.int64)
    init_meds = np.array([0], dtype=np.int64)
    pre_cost, _ = _total_deviation(X_sph, init_meds, metric="euclidean")
    snapped = snapping.snap_clusters_to_medoids(X_sph, labels, init_meds, metric="euclidean", top_r=16)
    snap_cost, _ = _total_deviation(X_sph, snapped, metric="euclidean")
    assert snap_cost <= pre_cost + 1e-9

    # Collapsed clusters -> k unique medoids
    X_col = rng.normal(size=(60, 4))
    snapped_col = snapping.snap_clusters_to_medoids(
        X_col, np.zeros(60, dtype=np.int64), np.array([0, 20, 40]), metric="euclidean"
    )
    assert snapped_col.shape == (3,) and len(np.unique(snapped_col)) == 3

    # Precomputed non-metric D_bad with is_metric=False (must NOT raise or invoke trimed)
    D_bad = np.array(
        [
            [0.0, 1.0, 10.0, 2.0],
            [1.0, 0.0, 1.0, 2.0],
            [10.0, 1.0, 0.0, 2.0],
            [2.0, 2.0, 2.0, 0.0],
        ]
    )
    snapped_bad = snapping.snap_clusters_to_medoids(
        D_bad,
        np.array([0, 0, 1, 1], dtype=np.int64),
        np.array([0, 2], dtype=np.int64),
        metric="precomputed",
        is_metric=False,
    )
    assert snapped_bad.shape == (2,) and len(np.unique(snapped_bad)) == 2
    c_bad, _ = _total_deviation(D_bad, snapped_bad, metric="precomputed")
    c_init, _ = _total_deviation(D_bad, np.array([0, 2], dtype=np.int64), metric="precomputed")
    assert c_bad <= c_init + 1e-9

    # Precomputed certified metric D with is_metric=True
    X_m = rng.normal(size=(40, 3))
    D_m = cdist(X_m, X_m, metric="euclidean")
    init_m = np.array([0, 20], dtype=np.int64)
    c_m0, lbl_m = _total_deviation(D_m, init_m, metric="precomputed")
    snapped_m = snapping.snap_clusters_to_medoids(
        D_m, lbl_m, init_m, metric="precomputed", is_metric=True
    )
    c_m1, _ = _total_deviation(D_m, snapped_m, metric="precomputed")
    assert c_m1 <= c_m0 + 1e-9


@pytest.mark.parametrize(
    "metric",
    ["euclidean", "manhattan", "chebyshev", "sqeuclidean", "cosine", "precomputed"],
)
def test_snap_clusters_zero_weight_cluster_no_error_or_warning(metric: str):
    rng = np.random.default_rng(703)
    X = rng.normal(size=(20, 4))
    w = np.zeros(20, dtype=np.float64)
    w[:10] = 1.0  # cluster 1 (indices 10..19) has all-zero weights
    labels = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    init_meds = np.array([0, 10], dtype=np.int64)
    swapped_meds = np.array([10, 0], dtype=np.int64)  # cur_m not in cluster members

    data = cdist(X, X, metric="euclidean") if metric == "precomputed" else X
    kwargs = {"is_metric": True} if metric == "precomputed" else {}

    for meds in (init_meds, swapped_meds):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            snapped = snapping.snap_clusters_to_medoids(
                data, labels, meds, metric=metric, weights=w, **kwargs
            )
        assert len(caught) == 0, f"Unexpected warnings for {metric}: {[str(c.message) for c in caught]}"
        assert snapped.dtype == np.int64 and snapped.shape == (2,)
        assert len(np.unique(snapped)) == 2
        assert np.all((snapped >= 0) & (snapped < 20))
        pre_cost, _ = _total_deviation(data, meds, metric=metric, w=w)
        post_cost, _ = _total_deviation(data, snapped, metric=metric, w=w)
        assert post_cost <= pre_cost + 1e-9


def test_weiszfeld_scale_invariance_tiny_scale():
    X_base = np.array(
        [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.2, 1.0], [10.0, 5.0], [15.0, -3.0]],
        dtype=np.float64,
    )
    scale = 1e-10
    X_tiny = X_base * scale
    z_def = snapping.weiszfeld_geometric_median(X_tiny)
    z_ref = snapping.weiszfeld_geometric_median(X_base, tol=1e-13, max_iter=500) * scale

    obj_def = float(np.sum(np.linalg.norm(X_tiny - z_def, axis=1)))
    obj_ref = float(np.sum(np.linalg.norm(X_tiny - z_ref, axis=1)))
    rel_obj_err = abs(obj_def - obj_ref) / obj_ref
    assert rel_obj_err < 1e-6


def test_coordinate_median_validates_weights_when_m1():
    X1 = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    assert np.allclose(snapping.coordinate_median(X1), [1.0, 2.0, 3.0])
    assert np.allclose(snapping.coordinate_median(X1, weights=np.array([2.5])), [1.0, 2.0, 3.0])

    for bad_w in (
        np.array([1.0, 2.0]),
        np.array([-1.0]),
        np.array([0.0]),
        np.array([np.nan]),
    ):
        with pytest.raises(ValueError):
            snapping.coordinate_median(X1, weights=bad_w)
    with pytest.raises(ValueError):
        snapping.coordinate_median(X1, weights=np.array([1.0]), sample_weight=np.array([2.0]))


# ---------------------------------------------------------------------------
# M3: Boosted Coreset (Theorem 6), Bipartite PAM, & Exact r <= 2 Snapping (Theorem 8.2)
# ---------------------------------------------------------------------------


def test_boosted_coreset_metadata_rescaling_and_early_exit():
    rng = np.random.default_rng(801)
    X = np.vstack([rng.normal(loc=8.0 * i, scale=0.7, size=(300, 6)) for i in range(4)])
    w = rng.uniform(0.5, 3.0, size=len(X))

    res_l2 = coreset.build_boosted_sensitivity_coreset(
        X, k=4, metric="euclidean", epsilon=0.05, delta=0.05, weights=w, rng=801
    )
    assert isinstance(res_l2, coreset.CoresetResult)
    assert res_l2.n_trials == 6
    assert res_l2.p_exponent == 1
    assert not res_l2.is_exact
    assert np.isclose(np.sum(res_l2.weights), float(np.sum(w)), rtol=1e-12)
    assert np.allclose(res_l2.raw_weights, res_l2.weights * res_l2.r_w, rtol=1e-12, atol=1e-12)
    assert res_l2.epsilon_eff > res_l2.epsilon  # m capped at n//2 = 600 < m_theo

    res_sq = coreset.build_boosted_sensitivity_coreset(
        X, k=4, metric="sqeuclidean", epsilon=0.25, delta=0.05, weights=w, rng=801
    )
    assert res_sq.p_exponent == 2
    assert np.isclose(np.sum(res_sq.weights), float(np.sum(w)), rtol=1e-12)
    assert np.allclose(res_sq.raw_weights, res_sq.weights * res_sq.r_w, rtol=1e-12, atol=1e-12)

    # Cost == 0 early exit must run 1 trial and return exact certificate
    X_zero = np.repeat(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), 20, axis=0)
    res_z = coreset.build_boosted_sensitivity_coreset(
        X_zero, k=3, metric="euclidean", epsilon=0.05, delta=0.05, rng=802
    )
    assert res_z.n_trials == 1
    assert res_z.is_exact is True
    assert res_z.epsilon_eff == 0.0
    assert res_z.seed_cost == 0.0
    assert np.isclose(np.sum(res_z.weights), float(len(X_zero)), rtol=1e-12)

    # Boosted d1_seeding achieves <= worst single-draw cost on multi-mode planted data
    X_multi = np.vstack([rng.normal(loc=15.0 * i, scale=0.3, size=(80, 4)) for i in range(6)])
    c_boost = coreset.d1_seeding(X_multi, k=6, metric="euclidean", rng=803, delta=0.05)
    td_boost, _ = _total_deviation(X_multi, c_boost, metric="euclidean")
    single_costs = []
    for s in range(6):
        c1 = coreset.d1_seeding(X_multi, k=6, metric="euclidean", rng=810 + s, n_trials=1)
        td_s, _ = _total_deviation(X_multi, c1, metric="euclidean")
        single_costs.append(td_s)
    assert td_boost <= max(single_costs) + 1e-9


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "sqeuclidean", "cosine", "precomputed"])
def test_bipartite_pam_eliminates_k_star_discrete_center_trap(metric: str):
    # Construct k=4 star graphs: hubs at indices 0..3, leaves at 4..n-1
    k = 4
    leaves_per_star = 30
    d = 32 if metric == "euclidean" else 8
    hubs = np.zeros((k, d), dtype=np.float64)
    leaves = []
    for i in range(k):
        hub_vec = np.zeros(d, dtype=np.float64)
        if metric == "cosine":
            # Hub at unit axis e_{2i}, leaves perturbed orthogonally along e_{2i+1}
            hub_vec[2 * i] = 1.0
            hubs[i] = hub_vec
            for j in range(leaves_per_star):
                v = np.zeros(d, dtype=np.float64)
                sign = 1.0 if (j % 2 == 0) else -1.0
                v[2 * i] = math.cos(0.45)
                v[2 * i + 1] = sign * math.sin(0.45)
                leaves.append(v)
        elif metric == "euclidean":
            hub_vec[0] = 100.0 * i
            hubs[i] = hub_vec
            for j in range(leaves_per_star):
                v = hub_vec.copy()
                # Distinct orthogonal directions (no duplicate leaves): dist(leaf, leaf) = sqrt(2) * R
                v[1 + j] += 2.0
                leaves.append(v)
        else:
            hub_vec[0] = 100.0 * i
            hubs[i] = hub_vec
            for j in range(leaves_per_star):
                v = hub_vec.copy()
                v[1 + (j % (d - 1))] += 2.0 * (1.0 if j < leaves_per_star // 2 else -1.0)
                leaves.append(v)

    X = np.vstack([hubs, np.array(leaves, dtype=np.float64)])
    n = len(X)
    W = np.arange(k, n, dtype=np.int64)  # W misses ALL hubs 0..3
    w_core = np.ones(len(W), dtype=np.float64)

    if metric == "precomputed":
        # Exact k-star metric: d(hub_i, leaf_{i,j}) = 1, d(leaf_{i,a}, leaf_{i,b}) = 2, cross-star = 50
        D = np.full((n, n), 50.0, dtype=np.float64)
        for i in range(k):
            lo = k + i * leaves_per_star
            hi = lo + leaves_per_star
            D[lo:hi, lo:hi] = 2.0
            D[i, lo:hi] = 1.0
            D[lo:hi, i] = 1.0
        np.fill_diagonal(D, 0.0)
        data = D
        opt_w_cost = float(k * leaves_per_star)
        is_m: bool | None = True
    else:
        data = X
        D_W_hubs = tiled_pairwise_distances(X[W], X[:k], metric=metric, device="cpu")
        opt_w_cost = float(np.sum(np.min(D_W_hubs, axis=1)))
        is_m = None

    # Pure-W FasterPAM suffers discrete-center trap (sqrt(2)x in L2, ~2x in L1/sqL2/cos/star-metric)
    pure_w_input = data[np.ix_(W, W)] if metric == "precomputed" else data[W]
    res_pure_w = exact.faster_pam(
        pure_w_input, k=k, metric=metric, weights=w_core, is_metric=is_m, random_state=901
    )
    min_trap_ratio = 1.35 if metric == "euclidean" else 1.5
    assert res_pure_w.total_deviation > min_trap_ratio * opt_w_cost

    # Bipartite PAM over (W, X) selects hubs in X \ W and eliminates the trap
    res_bip = coreset.bipartite_pam(
        data, clients=W, client_weights=w_core, k=k, metric=metric, is_metric=is_m, random_state=901
    )
    assert res_bip.medoid_indices.shape == (k,)
    assert len(res_bip.labels) == len(W)
    assert res_bip.total_deviation <= 1.05 * opt_w_cost + 1e-9

    # Also check k=1, k=len(candidates), and out-of-pool medoid initialization
    res_k1 = coreset.bipartite_pam(
        data, clients=W, client_weights=w_core, k=1, metric=metric, is_metric=is_m, random_state=901
    )
    assert res_k1.medoid_indices.shape == (1,) and len(res_k1.labels) == len(W)

    cand_sub = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    res_all_c = coreset.bipartite_pam(
        data,
        clients=W,
        client_weights=w_core,
        k=len(cand_sub),
        metric=metric,
        candidates=cand_sub,
        is_metric=is_m,
    )
    assert np.array_equal(res_all_c.medoid_indices, cand_sub)

    # Out-of-pool medoids (10, 11, 12, 13 not in cand_sub) must swap cleanly without -1 bugs
    res_oop = coreset.bipartite_pam(
        data,
        clients=W,
        client_weights=w_core,
        k=4,
        metric=metric,
        candidates=cand_sub,
        init=np.array([10, 11, 12, 13], dtype=np.int64),
        is_metric=is_m,
        random_state=901,
    )
    assert res_oop.medoid_indices.shape == (4,) and len(np.unique(res_oop.medoid_indices)) == 4
    assert res_oop.total_deviation <= 1.05 * opt_w_cost + 1e-9


def test_bipartite_pam_weights_zero_norm_cosine_and_trishell_hook():
    rng = np.random.default_rng(902)
    X = rng.normal(size=(50, 6))
    X[0] = 0.0
    W = np.arange(5, 50, dtype=np.int64)
    w_core = rng.uniform(0.5, 3.0, size=len(W))
    w_core[0] = 0.0

    hook_calls = 0

    def _dummy_hook(**kwargs):
        nonlocal hook_calls
        hook_calls += 1
        return exact.MedoidResult(
            medoid_indices=np.arange(kwargs["k"], dtype=np.int64),
            labels=np.zeros(len(kwargs["clients"]), dtype=np.int64),
            total_deviation=0.0,
            n_iter=0,
            n_distance_evals=0,
            regime_used="hook_mock",
            converged=True,
        )

    res_hook = coreset.bipartite_pam(
        X, clients=W, client_weights=w_core, k=3, metric="cosine", trishell_hook=_dummy_hook
    )
    assert hook_calls == 1 and res_hook.regime_used == "hook_mock"

    # is_metric=False must bypass trishell_hook (A3 invariant)
    res_no_hook = coreset.bipartite_pam(
        X,
        clients=W,
        client_weights=w_core,
        k=3,
        metric="cosine",
        is_metric=False,
        trishell_hook=_dummy_hook,
        random_state=902,
    )
    assert hook_calls == 1 and res_no_hook.regime_used == "regime2_bipartite_pam"


def test_exact_r1_sqeuclidean_and_r2_cosine_zero_norm_snapping():
    # (1) sqeuclidean exact r=1 with 1e5 DC offset and Pareto weights
    rng = np.random.default_rng(903)
    X_sq = rng.normal(0.0, 1.5, size=(120, 6)) + 1e5
    w_sq = rng.pareto(a=2.0, size=120) + 0.2
    D_sq = tiled_pairwise_distances(X_sq, X_sq, metric="sqeuclidean", device="cpu")
    opt_idx, opt_cost = _bruteforce_1medoid(D_sq, w=w_sq)

    snapped_sq = snapping.snap_clusters_to_medoids(
        X_sq, np.zeros(120, dtype=np.int64), np.array([0], dtype=np.int64), metric="sqeuclidean", top_r=1, weights=w_sq
    )
    assert int(snapped_sq[0]) == opt_idx
    snap_sq_cost = float(np.dot(w_sq, D_sq[:, snapped_sq[0]]))
    assert np.isclose(snap_sq_cost, opt_cost, rtol=1e-12, atol=1e-12)

    # (2) cosine Theorem 8(2ii) Case 1: W_{j,0} > <v_bar, x_hat_{c+}> -> zero-norm beats non-zero!
    # 6 zero-norm rows, 4 non-zero rows at +-60 deg -> W_{j,+} = 4, W_{j,0} = 6, <v_bar, x_hat> = 2.5 < 6
    X_c1 = np.vstack(
        [
            np.zeros((6, 2), dtype=np.float64),
            np.array(
                [
                    [math.cos(math.pi / 3), math.sin(math.pi / 3)],
                    [math.cos(math.pi / 3), math.sin(math.pi / 3)],
                    [math.cos(math.pi / 3), -math.sin(math.pi / 3)],
                    [math.cos(math.pi / 3), -math.sin(math.pi / 3)],
                ],
                dtype=np.float64,
            ),
        ]
    )
    D_c1 = tiled_pairwise_distances(X_c1, X_c1, metric="cosine", device="cpu")
    _, opt_c1_cost = _bruteforce_1medoid(D_c1)
    assert np.isclose(opt_c1_cost, 4.0, atol=1e-12)

    snapped_c1 = snapping.snap_clusters_to_medoids(
        X_c1, np.zeros(10, dtype=np.int64), np.array([6], dtype=np.int64), metric="cosine", top_r=1
    )
    assert snapped_c1[0] < 6  # must pick a zero-norm point!
    assert np.isclose(float(np.sum(D_c1[:, snapped_c1[0]])), opt_c1_cost, atol=1e-12)

    # (3) cosine Case 2: W_{j,0} < <v_bar, x_hat_{c+}> -> non-zero beats zero-norm
    X_c2 = np.vstack(
        [
            np.zeros((2, 2), dtype=np.float64),
            np.tile(np.array([[1.0, 0.0]]), (8, 1)),
        ]
    )
    D_c2 = tiled_pairwise_distances(X_c2, X_c2, metric="cosine", device="cpu")
    _, opt_c2_cost = _bruteforce_1medoid(D_c2)
    snapped_c2 = snapping.snap_clusters_to_medoids(
        X_c2, np.zeros(10, dtype=np.int64), np.array([0], dtype=np.int64), metric="cosine", top_r=1
    )
    assert snapped_c2[0] >= 2
    assert np.isclose(float(np.sum(D_c2[:, snapped_c2[0]])), opt_c2_cost, atol=1e-12)

    # (4) cosine Case 3: v_bar == 0 (antipodal + zero-norm, and Z_j empty antipodal)
    X_c3 = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [0.0, 0.0]], dtype=np.float64)
    D_c3 = tiled_pairwise_distances(X_c3, X_c3, metric="cosine", device="cpu")
    _, opt_c3_cost = _bruteforce_1medoid(D_c3)
    snapped_c3 = snapping.snap_clusters_to_medoids(
        X_c3, np.zeros(5, dtype=np.int64), np.array([0], dtype=np.int64), metric="cosine", top_r=1
    )
    assert np.isclose(float(np.sum(D_c3[:, snapped_c3[0]])), opt_c3_cost, atol=1e-12)

    X_c3_nz = X_c3[:4]
    D_c3_nz = tiled_pairwise_distances(X_c3_nz, X_c3_nz, metric="cosine", device="cpu")
    _, opt_c3_nz_cost = _bruteforce_1medoid(D_c3_nz)
    snapped_c3_nz = snapping.snap_clusters_to_medoids(
        X_c3_nz, np.zeros(4, dtype=np.int64), np.array([0], dtype=np.int64), metric="cosine", top_r=1
    )
    assert np.isclose(float(np.sum(D_c3_nz[:, snapped_c3_nz[0]])), opt_c3_nz_cost, atol=1e-12)


@pytest.mark.parametrize("init_mode", ["pam_w", "d1", "lab", "build", "random"])
def test_bipartite_pam_respects_disjoint_and_restricted_candidates(init_mode: str):
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0.0, 0.1, (20, 4)), rng.normal(100.0, 0.1, (20, 4))])
    W = np.arange(15, dtype=np.int64)
    cands = np.arange(20, 40, dtype=np.int64)  # len(cands) > len(W), completely disjoint from W

    res = coreset.bipartite_pam(
        X,
        clients=W,
        client_weights=np.ones(len(W), dtype=np.float64),
        k=3,
        candidates=cands,
        init=init_mode,
        random_state=42,
    )
    assert res.medoid_indices.shape == (3,)
    assert len(np.unique(res.medoid_indices)) == 3
    assert np.all(np.isin(res.medoid_indices, cands))

    # Also verify m == k, m < k, partial overlap, and non-metric precomputed stay within candidates
    W_eq = np.arange(3, dtype=np.int64)
    res_eq = coreset.bipartite_pam(
        X,
        clients=W_eq,
        client_weights=np.ones(3, dtype=np.float64),
        k=3,
        candidates=cands,
        init=init_mode,
        random_state=42,
    )
    assert np.all(np.isin(res_eq.medoid_indices, cands))

    D = tiled_pairwise_distances(X, X, metric="euclidean", device="cpu")
    D[0, 1] = 250.0  # asymmetric non-metric
    res_pre = coreset.bipartite_pam(
        D,
        clients=np.arange(15, 25, dtype=np.int64),
        client_weights=np.ones(10, dtype=np.float64),
        k=3,
        metric="precomputed",
        candidates=cands,
        init=init_mode,
        is_metric=False,
        random_state=42,
    )
    assert np.all(np.isin(res_pre.medoid_indices, cands))
