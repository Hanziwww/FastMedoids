# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Opaque-box E2E acceptance invariants across Tiers 1-4.

Covers:
- Tier 1 (6 functions / 18 items): direct happy-path contracts for `d1_seeding`,
  `build_sensitivity_coreset` (`sqeuclidean`/`chebyshev`), `coordinate_median` &
  `weiszfeld_geometric_median`, `snap_clusters_to_medoids` (`chebyshev`),
  `safe_bandit_swap` (all non-Euclidean metrics + `precomputed`), and
  `high_k_medoids` (all non-Euclidean feature metrics).
- Tier 2 (12 functions / 24 items): boundary `k in {1, n-1, n}` across all
  metrics & nonzero-diagonal `precomputed`, duplicate collapsing (`u <= k` and
  `u > k` weighted), zero/sparse weights & weight scaling, `is_metric`
  certification rejections & triangle-trap routing invariants, numerical
  stability (1e5 offsets, 1e6 outliers, 1e-6 tiny scales, cosine edge cases,
  float32 parity/determinism), weighted `trimed_1medoid`, and invalid dtypes.
- Tier 3 (4 functions / 4 items): pairwise & multi-regime integration for
  p=2 metrics, `RegimeConfig` threshold routing, weighted duplicates across all
  regimes, and `d1_seeding` -> `safe_bandit_swap`.
- Tier 4 (4 functions / 4 items, non-slow): bimodal+outlier Euclidean vs
  sqeuclidean, high-d sparse cosine with zero docs, quantized weighted Chebyshev
  sensor stream with offset, and forced Regime 2 CPU end-to-end simulation.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import oracle_utils as ou


# ---------------------------------------------------------------------------
# Tier 1: Happy-Path Public API Contracts (6 functions / 18 items)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine"])
def test_t1_ext_01_d1_seeding_all_feature_metrics(fk_env, metric: str):
    X, _ = ou.make_gaussian_blobs(n=300, k=5, d=6, spread=0.6, separation=8.0, seed=5101)
    rng1 = np.random.default_rng(5101)
    rng2 = np.random.default_rng(5101)

    c1 = fk_env.coreset.d1_seeding(X, k=5, metric=metric, rng=rng1)
    c2 = fk_env.coreset.d1_seeding(X, k=5, metric=metric, rng=rng2)

    assert isinstance(c1, np.ndarray)
    assert c1.ndim == 1 and c1.shape == (5,)
    assert np.issubdtype(c1.dtype, np.integer)
    assert np.all((c1 >= 0) & (c1 < 300))
    assert len(np.unique(c1)) == 5
    assert np.array_equal(c1, c2)

    w = np.linspace(0.5, 2.5, 300)
    cw = fk_env.coreset.d1_seeding(X, k=5, metric=metric, weights=w, rng=np.random.default_rng(5101))
    assert cw.shape == (5,) and len(np.unique(cw)) == 5
    seed_cost, _ = ou.oracle_total_deviation(X, cw, metric=metric, sample_weight=w)
    rand_cost, _ = ou.oracle_total_deviation(
        X, np.arange(5, dtype=np.int64), metric=metric, sample_weight=w
    )
    assert seed_cost < rand_cost


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ["sqeuclidean", "chebyshev"])
def test_t1_ext_02_coreset_sqeuclidean_and_chebyshev(fk_env, metric: str):
    X, _ = ou.make_gaussian_blobs(n=1000, k=5, d=6, spread=0.5, separation=10.0, seed=5102)
    W, w = fk_env.coreset.build_sensitivity_coreset(
        X, k=5, metric=metric, epsilon=0.1, rng=np.random.default_rng(5102)
    )
    W = np.asarray(W)
    w = np.asarray(w, dtype=np.float64)

    assert W.ndim == 1 and w.ndim == 1
    assert W.shape == w.shape
    assert np.issubdtype(W.dtype, np.integer)
    assert 5 <= len(W) <= 500
    assert len(np.unique(W)) == len(W)
    assert np.all((W >= 0) & (W < 1000))
    assert np.all(w >= 0.0)
    assert np.isclose(np.sum(w), 1000.0, rtol=1e-5, atol=1e-5)

    res_core = fk_env.exact.faster_pam(X[W], k=5, metric=metric, weights=w, random_state=5102)
    full_medoids = np.asarray(W[res_core.medoid_indices], dtype=np.int64)
    core_cost, _ = ou.oracle_total_deviation(X, full_medoids, metric=metric)
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(5, dtype=np.int64), metric=metric)
    assert core_cost < 0.75 * rand_cost


@pytest.mark.tier1
def test_t1_ext_03_coordinate_and_weiszfeld_medians(fk_env):
    rng = np.random.default_rng(5103)
    inliers = rng.normal(0.0, 0.25, size=(40, 3))
    outliers = np.array([[100.0, 0.0, 0.0], [120.0, 1.0, -1.0], [110.0, -1.0, 1.0]], dtype=np.float64)
    X = np.vstack([inliers, outliers])

    mean_pt = np.mean(X, axis=0)
    cm = fk_env.snapping.coordinate_median(X)
    wm = fk_env.snapping.weiszfeld_geometric_median(X)

    assert cm.shape == (3,) and np.all(np.isfinite(cm))
    assert wm.shape == (3,) and np.all(np.isfinite(wm))

    l1_cm = float(np.sum(np.abs(X - cm)))
    l1_mean = float(np.sum(np.abs(X - mean_pt)))
    assert np.allclose(cm, np.median(X, axis=0), rtol=1e-9, atol=1e-9)
    assert l1_cm < l1_mean

    l2_wm = float(np.sum(np.linalg.norm(X - wm, axis=1)))
    l2_mean = float(np.sum(np.linalg.norm(X - mean_pt, axis=1)))
    l2_cm = float(np.sum(np.linalg.norm(X - cm, axis=1)))
    assert l2_wm < l2_mean
    assert l2_wm <= l2_cm + 1e-6

    w = np.ones(len(X), dtype=np.float64)
    w[:10] = 5.0
    w[-3:] = 0.05
    w[-1] = 0.0
    w_mean = (w @ X) / float(np.sum(w))
    cm_w = fk_env.snapping.coordinate_median(X, weights=w)
    wm_w = fk_env.snapping.weiszfeld_geometric_median(X, weights=w)

    wl1_cm = float(np.sum(w * np.sum(np.abs(X - cm_w), axis=1)))
    wl1_mean = float(np.sum(w * np.sum(np.abs(X - w_mean), axis=1)))
    assert wl1_cm <= wl1_mean + 1e-9

    wl2_wm = float(np.sum(w * np.linalg.norm(X - wm_w, axis=1)))
    wl2_mean = float(np.sum(w * np.linalg.norm(X - w_mean, axis=1)))
    wl2_cm = float(np.sum(w * np.linalg.norm(X - cm_w, axis=1)))
    assert wl2_wm < wl2_mean
    assert wl2_wm <= wl2_cm + 1e-6


@pytest.mark.tier1
def test_t1_ext_04_snap_clusters_chebyshev(fk_env):
    X, y_true = ou.make_gaussian_blobs(n=240, k=4, d=5, spread=0.9, separation=10.0, seed=5104)
    periph = []
    for c in range(4):
        idx = np.where(y_true == c)[0]
        D_c = ou.oracle_pairwise_distances(X[idx], metric="chebyshev")
        periph.append(int(idx[np.argmax(D_c.sum(axis=0))]))
    init_meds = np.array(periph, dtype=np.int64)
    init_cost, labels = ou.oracle_total_deviation(X, init_meds, metric="chebyshev")

    snapped = fk_env.snapping.snap_clusters_to_medoids(
        X, labels, init_meds, metric="chebyshev", top_r=8
    )
    snapped = np.asarray(snapped, dtype=np.int64)
    assert snapped.shape == (4,) and len(np.unique(snapped)) == 4
    snapped_cost, _ = ou.oracle_total_deviation(X, snapped, metric="chebyshev")
    assert snapped_cost < init_cost - 1e-6
    assert snapped_cost < 0.75 * init_cost


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ["manhattan", "chebyshev", "sqeuclidean", "cosine", "precomputed"])
def test_t1_ext_05_safe_bandit_swap_all_metrics(fk_env, verify_medoid_result, metric: str):
    X, y_true = ou.make_gaussian_blobs(n=200, k=4, d=6, spread=0.8, separation=9.0, seed=5105)
    D_or_X = ou.oracle_pairwise_distances(X, metric="euclidean") if metric == "precomputed" else X

    c0_idx = np.where(y_true == 0)[0]
    init_meds = np.array(c0_idx[:4], dtype=np.int64)
    init_cost, _ = ou.oracle_total_deviation(D_or_X, init_meds, metric=metric)

    res = fk_env.bandit.safe_bandit_swap(
        D_or_X,
        init_meds,
        metric=metric,
        delta=1e-3,
        max_iters=5,
        tie_budget=200,
        rng=np.random.default_rng(5105),
    )
    cost = verify_medoid_result(res, D_or_X, k=4, metric=metric, rtol=1e-4, atol=1e-5)
    assert cost < 0.5 * init_cost


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ["manhattan", "chebyshev", "sqeuclidean", "cosine"])
def test_t1_ext_06_high_k_medoids_all_metrics(fk_env, verify_medoid_result, metric: str):
    X, _ = ou.make_high_k_blobs(n=400, k=40, d=6, spread=0.25, seed=5106)
    res = fk_env.high_k.high_k_medoids(
        X, k=40, metric=metric, knn_k=24, rng=np.random.default_rng(5106)
    )
    cost = verify_medoid_result(res, X, k=40, metric=metric, rtol=1e-4, atol=1e-5)
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(40, dtype=np.int64), metric=metric)
    assert cost < 0.65 * rand_cost


# ---------------------------------------------------------------------------
# Tier 2: Boundaries, Routing Invariants & Numerical Stability (12 functions / 24 items)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
@pytest.mark.parametrize("metric", ["manhattan", "chebyshev", "sqeuclidean", "cosine"])
def test_t2_ext_01_geobandit_k_boundaries_all_metrics(fk_env, verify_medoid_result, metric: str):
    X, _ = ou.make_gaussian_blobs(n=18, k=3, d=4, spread=0.7, separation=6.0, seed=5201)
    D = ou.oracle_pairwise_distances(X, metric=metric)

    for k in (1, 17, 18):
        est = fk_env.GeoBanditMedoids(n_clusters=k, metric=metric, random_state=5201).fit(X)
        cost = verify_medoid_result(est.result_, X, k=k, metric=metric, rtol=1e-4, atol=1e-5)
        if k == 18:
            assert cost <= 1e-10
        elif k == 1:
            _, opt1 = ou.oracle_exact_1medoid(D)
            assert cost <= opt1 + 1e-8
        else:
            _, bf_opt = ou.oracle_exact_bruteforce(D, k=17)
            assert cost <= bf_opt + 1e-8


@pytest.mark.tier2
def test_t2_ext_02_geobandit_precomputed_nonzero_diag_boundaries(fk_env, verify_medoid_result):
    rng = np.random.default_rng(5202)
    n = 16
    w = rng.uniform(0.5, 3.0, size=n)

    X, _ = ou.make_gaussian_blobs(n=n, k=3, d=4, seed=5202)
    D_sym = ou.oracle_pairwise_distances(X, metric="euclidean") + 0.5
    np.fill_diagonal(D_sym, rng.uniform(0.05, 0.20, size=n))

    D_asym = ou.make_asymmetric_dissimilarity(n=n, seed=5202)
    np.fill_diagonal(D_asym, rng.uniform(0.05, 0.20, size=n))

    for D in (D_sym, D_asym):
        for k in (1, 15, 16):
            est = fk_env.GeoBanditMedoids(
                n_clusters=k, metric="precomputed", is_metric=False, random_state=5202
            ).fit(D, sample_weight=w)
            cost = verify_medoid_result(est.result_, D, k=k, metric="precomputed", sample_weight=w)
            if k == 16:
                expected = float(np.sum(w * np.diag(D)))
                assert np.isclose(cost, expected, rtol=1e-9, atol=1e-9)
            elif k == 1:
                _, opt1 = ou.oracle_exact_1medoid(D, sample_weight=w)
                assert np.isclose(cost, opt1, rtol=1e-8, atol=1e-8)
            else:
                _, bf_opt = ou.oracle_exact_bruteforce(D, k=15, sample_weight=w)
                assert np.isclose(cost, bf_opt, rtol=1e-8, atol=1e-8)


@pytest.mark.tier2
def test_t2_ext_03_geobandit_duplicates_u_le_k_and_u_gt_k_weighted(fk_env, verify_medoid_result):
    rng = np.random.default_rng(5203)

    # Case A: u=3 <= k=5 with signed zeros and partial zero weights
    anchors3 = np.array(
        [
            [-0.0, 1.0, -0.0, 2.0],
            [5.0, -0.0, 3.0, 1.0],
            [-4.0, 2.0, -3.0, -0.0],
        ],
        dtype=np.float64,
    )
    X_u3 = anchors3[np.arange(24) % 3].copy()
    X_u3[0, 0] = 0.0
    X_u3[3, 0] = -0.0
    w_u3 = rng.uniform(0.5, 3.0, size=24)
    w_u3[::6] = 0.0
    est_u3 = fk_env.GeoBanditMedoids(n_clusters=5, metric="euclidean", random_state=5203).fit(
        X_u3, sample_weight=w_u3
    )
    c_u3 = verify_medoid_result(est_u3.result_, X_u3, k=5, metric="euclidean", sample_weight=w_u3)
    assert c_u3 <= 1e-12
    assert est_u3.inertia_ <= 1e-12

    # Case B: u=1 <= k=4 with mixed -0.0 / +0.0
    X_u1 = np.tile(np.array([-0.0, 2.5, -0.0, -1.5], dtype=np.float64), (16, 1))
    X_u1[::2, 0] = 0.0
    w_u1 = rng.uniform(0.2, 4.0, size=16)
    est_u1 = fk_env.GeoBanditMedoids(n_clusters=4, metric="manhattan", random_state=5203).fit(
        X_u1, sample_weight=w_u1
    )
    c_u1 = verify_medoid_result(est_u1.result_, X_u1, k=4, metric="manhattan", sample_weight=w_u1)
    assert c_u1 <= 1e-12

    # Case C: u=12 > k=5 with n=300 weighted duplicates across metrics
    X_u12 = ou.make_duplicate_heavy_data(n=300, n_unique=12, d=6, seed=5203)
    w_u12 = rng.pareto(a=1.8, size=300) + 0.5
    w_u12[::10] = 0.0
    for metric in ("euclidean", "manhattan", "cosine", "sqeuclidean"):
        D_m = ou.oracle_pairwise_distances(X_u12, metric=metric)
        _, pam_cost, _ = ou.oracle_classic_pam(D_m, k=5, sample_weight=w_u12)
        est = fk_env.GeoBanditMedoids(
            n_clusters=5, metric=metric, method="auto", random_state=5203
        ).fit(X_u12, sample_weight=w_u12)
        cost = verify_medoid_result(
            est.result_, X_u12, k=5, metric=metric, sample_weight=w_u12, rtol=1e-4, atol=1e-5
        )
        assert cost <= 1.10 * pam_cost + 1e-5


@pytest.mark.tier2
def test_t2_ext_04_geobandit_zero_and_sparse_weights_across_regimes(fk_env, verify_medoid_result):
    rng = np.random.default_rng(5204)
    X, _ = ou.make_gaussian_blobs(n=120, k=4, d=5, spread=0.6, separation=8.0, seed=5204)

    # Partial zero weights
    w_partial = rng.uniform(0.5, 3.0, size=120)
    w_partial[-20:] = 0.0
    rand_partial, _ = ou.oracle_total_deviation(
        X, np.arange(4, dtype=np.int64), metric="euclidean", sample_weight=w_partial
    )
    for method in ("auto", "coreset"):
        est = fk_env.GeoBanditMedoids(
            n_clusters=4, metric="euclidean", method=method, random_state=5204
        ).fit(X, sample_weight=w_partial)
        cost = verify_medoid_result(
            est.result_, X, k=4, metric="euclidean", sample_weight=w_partial
        )
        assert cost < 0.75 * rand_partial

    # Sparse positive weights: count(w > 0) = 2 < k = 4
    w_sparse = np.zeros(120, dtype=np.float64)
    w_sparse[10] = 3.0
    w_sparse[70] = 5.0
    for method in ("auto", "exact", "coreset", "high_k", "bandit"):
        est = fk_env.GeoBanditMedoids(
            n_clusters=4, metric="euclidean", method=method, random_state=5204
        ).fit(X, sample_weight=w_sparse)
        cost = verify_medoid_result(
            est.result_, X, k=4, metric="euclidean", sample_weight=w_sparse
        )
        assert cost <= 1e-9

    # Weight scaling invariance
    w_base = rng.uniform(0.5, 2.0, size=120)
    est_base = fk_env.GeoBanditMedoids(
        n_clusters=4, metric="euclidean", method="exact", random_state=5204
    ).fit(X, sample_weight=w_base)
    for scale in (1e-3, 1e3):
        est_s = fk_env.GeoBanditMedoids(
            n_clusters=4, metric="euclidean", method="exact", random_state=5204
        ).fit(X, sample_weight=scale * w_base)
        c_s = verify_medoid_result(
            est_s.result_,
            X,
            k=4,
            metric="euclidean",
            sample_weight=scale * w_base,
            rtol=1e-5,
            atol=1e-7 * scale,
        )
        assert np.array_equal(np.sort(est_s.medoid_indices_), np.sort(est_base.medoid_indices_))
        assert np.isclose(c_s, scale * est_base.inertia_, rtol=1e-6, atol=1e-9 * scale)


@pytest.mark.tier2
def test_t2_ext_05_is_metric_certification_rejections(fk_env):
    X, _ = ou.make_gaussian_blobs(n=60, k=3, d=4, seed=5205)

    for non_metric in ("sqeuclidean", "cosine"):
        with pytest.raises(ValueError):
            fk_env.GeoBanditMedoids(n_clusters=3, metric=non_metric, is_metric=True).fit(X)

    D_asym = ou.make_asymmetric_dissimilarity(n=20, seed=5205)
    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3, metric="precomputed", is_metric=True).fit(D_asym)

    D_nz_diag = ou.oracle_pairwise_distances(X[:20], metric="euclidean")
    np.fill_diagonal(D_nz_diag, 0.25)
    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3, metric="precomputed", is_metric=True).fit(D_nz_diag)

    # Large n=50 > 40 symmetric zero-diagonal matrix with dense triangle violations
    D_tri_bad = np.ones((50, 50), dtype=np.float64)
    D_tri_bad[:25, :25] = 10.0
    np.fill_diagonal(D_tri_bad, 0.0)
    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3, metric="precomputed", is_metric=True).fit(D_tri_bad)


@pytest.mark.tier2
def test_t2_ext_06_nonmetric_triangle_trap_is_metric_false_invariant(fk_env, verify_medoid_result):
    # Planted symmetric zero-diagonal triangle-violation trap (n=24, k=3)
    # Points 0..7 are mutually close (d=0.1) except shortcuts through 16..23 give false triangle bounds
    rng = np.random.default_rng(5206)
    n = 24
    D = np.full((n, n), 12.0, dtype=np.float64)
    for b0, b1 in ((0, 8), (8, 16), (16, 24)):
        D[b0:b1, b0:b1] = 0.2
    # Add short bridge edges that violate triangle inequality across blocks
    D[0:8, 8:16] = 0.05
    D[8:16, 0:8] = 0.05
    D += rng.uniform(0.0, 0.01, size=(n, n))
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)

    _, pam_cost, _ = ou.oracle_classic_pam(D, k=3)
    _, ilp_cost = ou.oracle_exact_ilp(D, k=3)
    for method in ("auto", "exact", "high_k", "bandit"):
        est = fk_env.GeoBanditMedoids(
            n_clusters=3, metric="precomputed", method=method, is_metric=False, random_state=5206
        ).fit(D)
        cost = verify_medoid_result(est.result_, D, k=3, metric="precomputed")
        assert cost >= ilp_cost - 1e-8
        assert cost <= pam_cost * 1.05 + 1e-8

    # Also test is_metric=False override on Euclidean across all 5 methods
    X, _ = ou.make_gaussian_blobs(n=120, k=4, d=5, spread=0.6, separation=8.0, seed=5206)
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(4, dtype=np.int64), metric="euclidean")
    for method in ("auto", "exact", "coreset", "high_k", "bandit"):
        est = fk_env.GeoBanditMedoids(
            n_clusters=4, metric="euclidean", method=method, is_metric=False, random_state=5206
        ).fit(X)
        cost = verify_medoid_result(est.result_, X, k=4, metric="euclidean")
        assert cost < 0.75 * rand_cost


@pytest.mark.tier2
@pytest.mark.parametrize("metric", ["sqeuclidean", "manhattan", "chebyshev"])
def test_t2_ext_07_offset_stability_sqeuclidean_manhattan_chebyshev(
    fk_env, verify_medoid_result, metric: str
):
    X, _ = ou.make_offset_data(
        n=300, k=4, d=12, offset=1e5, spread=0.5, separation=6.0, seed=5207
    )
    est_shifted = fk_env.GeoBanditMedoids(
        n_clusters=4, metric=metric, random_state=5207
    ).fit(X)
    c_shifted = verify_medoid_result(
        est_shifted.result_, X, k=4, metric=metric, rtol=1e-3, atol=1e-2
    )

    X_centered = X - X.mean(axis=0)
    est_centered = fk_env.GeoBanditMedoids(
        n_clusters=4, metric=metric, random_state=5207
    ).fit(X_centered)
    c_centered = verify_medoid_result(
        est_centered.result_, X_centered, k=4, metric=metric, rtol=1e-4, atol=1e-5
    )

    D_centered = ou.oracle_pairwise_distances(X_centered, metric=metric)
    _, pam_cost, _ = ou.oracle_classic_pam(D_centered, k=4)
    rand_cost, _ = ou.oracle_total_deviation(
        X_centered, np.arange(4, dtype=np.int64), metric=metric
    )
    assert c_centered <= 1.10 * pam_cost + 1e-5
    assert c_shifted <= 1.10 * pam_cost + 1e-5
    assert c_centered < 0.55 * rand_cost
    assert c_shifted <= 1.02 * c_centered + 1e-3


@pytest.mark.tier2
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "manhattan", "chebyshev"])
def test_t2_ext_08_extreme_dynamic_range_outliers_and_tiny_scale(
    fk_env, verify_medoid_result, metric: str
):
    # Extreme 1e6 outlier scale
    X_out, y_out = ou.make_outlier_cluster_data(
        n_main=198, n_outlier=2, d=6, outlier_dist=1e6, seed=5208
    )
    est_out = fk_env.GeoBanditMedoids(
        n_clusters=3, metric=metric, random_state=5208
    ).fit(X_out)
    c_out = verify_medoid_result(
        est_out.result_, X_out, k=3, metric=metric, rtol=1e-4, atol=1e-2
    )
    assert np.any(y_out[est_out.medoid_indices_] == 2)
    rand_out, _ = ou.oracle_total_deviation(X_out, np.arange(3, dtype=np.int64), metric=metric)
    assert c_out < 0.1 * rand_out

    # Tiny 1e-6 coordinate scale
    X_base, _ = ou.make_gaussian_blobs(
        n=180, k=4, d=6, spread=0.5, separation=8.0, seed=5208
    )
    X_tiny = X_base * 1e-6
    D_tiny = ou.oracle_pairwise_distances(X_tiny, metric=metric)
    _, pam_tiny, _ = ou.oracle_classic_pam(D_tiny, k=4)

    est_tiny = fk_env.GeoBanditMedoids(
        n_clusters=4,
        metric=metric,
        config=fk_env.types.RegimeConfig(tol=0.0),
        random_state=5208,
    ).fit(X_tiny)
    c_tiny = verify_medoid_result(
        est_tiny.result_, X_tiny, k=4, metric=metric, rtol=1e-4, atol=1e-18
    )
    assert c_tiny > 0.0
    assert c_tiny <= 1.05 * pam_tiny + 1e-18


@pytest.mark.tier2
def test_t2_ext_09_cosine_numerical_edge_cases(fk_env, verify_medoid_result):
    rng = np.random.default_rng(5209)
    d = 16
    u = np.zeros(d, dtype=np.float64)
    u[0] = 1.0
    v = np.zeros(d, dtype=np.float64)
    v[1] = 1.0

    rows = []
    # Exact zeros and signed zeros
    rows.extend([np.zeros(d, dtype=np.float64) for _ in range(5)])
    rows.extend([-np.zeros(d, dtype=np.float64) for _ in range(5)])
    # Sub-threshold near-zeros
    rows.extend([rng.normal(0.0, 1e-16, size=d) for _ in range(5)])
    rows.extend([rng.normal(0.0, 1e-14, size=d) for _ in range(5)])
    # Mixed extreme magnitudes in same directional cluster
    for scale in np.logspace(-8, 8, num=30):
        rows.append(scale * (u + 1e-3 * rng.normal(0.0, 1.0, size=d)))
    # Nearly collinear vectors
    for i in range(35):
        rows.append(v + (1e-6 * (i + 1)) * u)
    # Antipodal cluster (-u)
    for _ in range(35):
        rows.append(-u + 1e-3 * rng.normal(0.0, 1.0, size=d))

    X = np.vstack(rows).astype(np.float64)
    D_cos = ou.oracle_pairwise_distances(X, metric="cosine")
    _, pam_cos, _ = ou.oracle_classic_pam(D_cos, k=4)
    rand_cos, _ = ou.oracle_total_deviation(X, np.arange(4, dtype=np.int64), metric="cosine")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for method in ("auto", "exact"):
            est = fk_env.GeoBanditMedoids(
                n_clusters=4, metric="cosine", method=method, random_state=5209
            ).fit(X)
            cost = verify_medoid_result(
                est.result_, X, k=4, metric="cosine", rtol=1e-4, atol=1e-6
            )
            assert np.isfinite(cost) and np.isfinite(est.inertia_)
            assert cost <= 1.10 * pam_cos + 1e-6
            assert cost < 0.25 * rand_cos


@pytest.mark.tier2
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine"])
def test_t2_ext_10_float32_input_parity_and_determinism(fk_env, verify_medoid_result, metric: str):
    X64, _ = ou.make_gaussian_blobs(n=200, k=4, d=8, spread=0.7, separation=6.0, seed=5210)
    X32 = X64.astype(np.float32)

    e32_a = fk_env.GeoBanditMedoids(n_clusters=4, metric=metric, random_state=5210).fit(X32)
    e32_b = fk_env.GeoBanditMedoids(n_clusters=4, metric=metric, random_state=5210).fit(X32)
    e64 = fk_env.GeoBanditMedoids(n_clusters=4, metric=metric, random_state=5210).fit(X64)

    assert np.array_equal(e32_a.medoid_indices_, e32_b.medoid_indices_)
    assert e32_a.inertia_ == e32_b.inertia_

    c32 = verify_medoid_result(
        e32_a.result_, X32.astype(np.float64), k=4, metric=metric, rtol=1e-4, atol=1e-4
    )
    c64 = verify_medoid_result(
        e64.result_, X64, k=4, metric=metric, rtol=1e-4, atol=1e-4
    )
    D64 = ou.oracle_pairwise_distances(X64, metric=metric)
    _, pam_cost, _ = ou.oracle_classic_pam(D64, k=4)
    rand_cost, _ = ou.oracle_total_deviation(X64, np.arange(4, dtype=np.int64), metric=metric)
    assert c64 <= 1.15 * pam_cost + 1e-5
    assert c64 < 0.65 * rand_cost
    assert abs(c32 - c64) <= 1e-3 * max(1.0, c64)


@pytest.mark.tier2
def test_t2_ext_11_trimed_weighted_and_zero_weights(fk_env):
    rng = np.random.default_rng(5211)
    X, _ = ou.make_gaussian_blobs(n=120, k=1, d=5, spread=1.2, seed=5211)
    w = rng.pareto(a=1.3, size=120) + 0.1
    w[:30] = 0.0

    for metric in ("euclidean", "manhattan", "chebyshev"):
        D = ou.oracle_pairwise_distances(X, metric=metric)
        _, ref_cost = ou.oracle_exact_1medoid(D, sample_weight=w)
        idx, cost = fk_env.pruning.trimed_1medoid(
            X, metric=metric, is_metric=True, weights=w
        )
        assert 0 <= idx < 120
        assert np.isclose(cost, ref_cost, rtol=1e-9, atol=1e-9)
        oracle_c, _ = ou.oracle_total_deviation(
            X, np.array([idx], dtype=np.int64), metric=metric, sample_weight=w
        )
        assert np.isclose(oracle_c, ref_cost, rtol=1e-9, atol=1e-9)


@pytest.mark.tier2
def test_t2_ext_12_geobandit_invalid_dtypes_and_types(fk_env):
    X_valid, _ = ou.make_gaussian_blobs(n=20, k=3, d=4, seed=5212)

    X_str = np.array([["a", "b"], ["c", "d"], ["e", "f"], ["g", "h"]])
    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=2).fit(X_str)

    X_obj = np.empty((4, 2), dtype=object)
    X_obj[:] = None
    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=2).fit(X_obj)

    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=True).fit(X_valid)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3, random_state=False).fit(X_valid)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3, epsilon=True).fit(X_valid)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3, is_metric="yes").fit(X_valid)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3, config="bad").fit(X_valid)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3).fit(X_valid, sample_weight=np.ones(19))


# ---------------------------------------------------------------------------
# Tier 3: Cross-Feature Pairwise Integration (4 functions / 4 items)
# ---------------------------------------------------------------------------


@pytest.mark.tier3
def test_t3_15_coreset_to_bandit_p2_metrics_regimes(fk_env, verify_medoid_result):
    X_r2, _ = ou.make_gaussian_blobs(n=1500, k=5, d=8, spread=0.6, separation=7.0, seed=5315)
    X_r3, _ = ou.make_high_k_blobs(n=600, k=50, d=8, spread=0.25, seed=5315)

    for metric in ("sqeuclidean", "cosine"):
        est_r2 = fk_env.GeoBanditMedoids(
            n_clusters=5, metric=metric, method="coreset", random_state=5315
        ).fit(X_r2)
        c_r2 = verify_medoid_result(est_r2.result_, X_r2, k=5, metric=metric, rtol=1e-4, atol=1e-5)
        res_fp = fk_env.exact.faster_pam(X_r2, k=5, metric=metric, random_state=5315)
        fp_cost, _ = ou.oracle_total_deviation(X_r2, res_fp.medoid_indices, metric=metric)
        rand_r2, _ = ou.oracle_total_deviation(X_r2, np.arange(5, dtype=np.int64), metric=metric)
        assert c_r2 <= 1.15 * fp_cost + 1e-5
        assert c_r2 < 0.75 * rand_r2

        for method_r3 in ("high_k", "auto"):
            est_r3 = fk_env.GeoBanditMedoids(
                n_clusters=50, metric=metric, method=method_r3, random_state=5315
            ).fit(X_r3)
            c_r3 = verify_medoid_result(
                est_r3.result_, X_r3, k=50, metric=metric, rtol=1e-4, atol=1e-5
            )
            rand_r3, _ = ou.oracle_total_deviation(
                X_r3, np.arange(50, dtype=np.int64), metric=metric
            )
            assert c_r3 < 0.65 * rand_r3


@pytest.mark.tier3
def test_t3_16_regime_config_thresholds_trigger_all_regimes(fk_env, verify_medoid_result):
    cfg = fk_env.types.RegimeConfig(regime1_max_n=200, high_k_threshold=50)

    X_r1, _ = ou.make_gaussian_blobs(n=120, k=4, d=6, spread=0.6, separation=8.0, seed=5316)
    est_r1 = fk_env.GeoBanditMedoids(
        n_clusters=4, metric="euclidean", method="auto", config=cfg, random_state=5316
    ).fit(X_r1)
    c_r1 = verify_medoid_result(est_r1.result_, X_r1, k=4, metric="euclidean")
    rand_r1, _ = ou.oracle_total_deviation(X_r1, np.arange(4, dtype=np.int64), metric="euclidean")
    assert "regime1" in est_r1.result_.regime_used.lower()
    assert c_r1 < 0.75 * rand_r1

    X_r2, _ = ou.make_gaussian_blobs(n=400, k=4, d=6, spread=0.6, separation=8.0, seed=5316)
    est_r2 = fk_env.GeoBanditMedoids(
        n_clusters=4, metric="euclidean", method="auto", config=cfg, random_state=5316
    ).fit(X_r2)
    c_r2 = verify_medoid_result(est_r2.result_, X_r2, k=4, metric="euclidean")
    rand_r2, _ = ou.oracle_total_deviation(X_r2, np.arange(4, dtype=np.int64), metric="euclidean")
    assert "regime2" in est_r2.result_.regime_used.lower()
    assert c_r2 < 0.75 * rand_r2

    X_r3, _ = ou.make_high_k_blobs(n=600, k=50, d=6, spread=0.25, seed=5316)
    est_r3 = fk_env.GeoBanditMedoids(
        n_clusters=50, metric="euclidean", method="auto", config=cfg, random_state=5316
    ).fit(X_r3)
    c_r3 = verify_medoid_result(est_r3.result_, X_r3, k=50, metric="euclidean")
    rand_r3, _ = ou.oracle_total_deviation(X_r3, np.arange(50, dtype=np.int64), metric="euclidean")
    assert "regime3" in est_r3.result_.regime_used.lower()
    assert c_r3 < 0.65 * rand_r3


@pytest.mark.tier3
def test_t3_17_weighted_duplicates_across_all_geobandit_regimes(fk_env, verify_medoid_result):
    rng = np.random.default_rng(5317)
    anchors, _ = ou.make_gaussian_blobs(n=40, k=6, d=6, spread=0.4, separation=10.0, seed=5317)
    idx = rng.integers(0, 40, size=600)
    X = anchors[idx].copy()
    w = rng.pareto(a=1.8, size=600) + 0.5
    w[::5] = 0.0

    est_exact = fk_env.GeoBanditMedoids(
        n_clusters=6, metric="euclidean", method="exact", random_state=5317
    ).fit(X, sample_weight=w)
    exact_cost = verify_medoid_result(
        est_exact.result_, X, k=6, metric="euclidean", sample_weight=w
    )
    rand_cost, _ = ou.oracle_total_deviation(
        X, np.arange(6, dtype=np.int64), metric="euclidean", sample_weight=w
    )

    for method in ("auto", "coreset", "high_k"):
        est = fk_env.GeoBanditMedoids(
            n_clusters=6, metric="euclidean", method=method, random_state=5317
        ).fit(X, sample_weight=w)
        cost = verify_medoid_result(est.result_, X, k=6, metric="euclidean", sample_weight=w)
        assert cost <= 1.15 * exact_cost + 1e-6
        assert cost < 0.75 * rand_cost


@pytest.mark.tier3
def test_t3_18_d1_seeding_plus_safe_bandit_across_metrics(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=250, k=5, d=6, spread=0.7, separation=8.0, seed=5318)
    for metric in ("euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine"):
        init_meds = fk_env.coreset.d1_seeding(
            X, k=5, metric=metric, rng=np.random.default_rng(5318)
        )
        init_cost, _ = ou.oracle_total_deviation(X, init_meds, metric=metric)
        res = fk_env.bandit.safe_bandit_swap(
            X,
            init_meds,
            metric=metric,
            delta=1e-3,
            max_iters=3,
            tie_budget=200,
            rng=np.random.default_rng(5318),
        )
        final_cost = verify_medoid_result(res, X, k=5, metric=metric, rtol=1e-4, atol=1e-5)
        rand_cost, _ = ou.oracle_total_deviation(X, np.arange(5, dtype=np.int64), metric=metric)
        assert final_cost <= init_cost + 1e-9
        assert final_cost < 0.75 * rand_cost


# ---------------------------------------------------------------------------
# Tier 4: Real-World & Adversarial Non-Slow Workloads (4 functions / 4 items)
# ---------------------------------------------------------------------------


@pytest.mark.tier4
def test_t4_10_bimodal_trap_and_outlier_euclidean_vs_sqeuclidean(fk_env, verify_medoid_result):
    rng = np.random.default_rng(5410)
    d = 12
    n_major = 1046
    n_minor = 449
    n_out = 5

    c_major = np.zeros(d, dtype=np.float64)
    c_minor = np.zeros(d, dtype=np.float64)
    c_minor[0] = 15.0
    c_out = np.zeros(d, dtype=np.float64)
    c_out[0] = 150.0

    X = np.vstack(
        [
            c_major + rng.normal(0.0, 0.4, size=(n_major, d)),
            c_minor + rng.normal(0.0, 0.4, size=(n_minor, d)),
            c_out + rng.normal(0.0, 0.1, size=(n_out, d)),
        ]
    )
    out_start = n_major + n_minor

    # k=2: L2 medoids stay in the two dense modes rather than chasing far outliers
    est_l2_k2 = fk_env.GeoBanditMedoids(
        n_clusters=2, metric="euclidean", method="auto", random_state=5410
    ).fit(X)
    c_l2_k2 = verify_medoid_result(est_l2_k2.result_, X, k=2, metric="euclidean")
    assert not any(int(m) >= out_start for m in est_l2_k2.medoid_indices_)
    assert any(int(m) < n_major for m in est_l2_k2.medoid_indices_)
    assert any(n_major <= int(m) < out_start for m in est_l2_k2.medoid_indices_)
    rand_l2, _ = ou.oracle_total_deviation(X, np.arange(2, dtype=np.int64), metric="euclidean")
    assert c_l2_k2 < 0.65 * rand_l2

    # k=3: both euclidean and sqeuclidean capture all 3 clusters including the outliers
    for metric in ("euclidean", "sqeuclidean"):
        est_k3 = fk_env.GeoBanditMedoids(
            n_clusters=3, metric=metric, method="auto", random_state=5410
        ).fit(X)
        c_k3 = verify_medoid_result(est_k3.result_, X, k=3, metric=metric, rtol=1e-4, atol=1e-4)
        assert any(int(m) >= out_start for m in est_k3.medoid_indices_)
        rand_k3, _ = ou.oracle_total_deviation(X, np.arange(3, dtype=np.int64), metric=metric)
        assert c_k3 < 0.5 * rand_k3


@pytest.mark.tier4
def test_t4_11_high_d_sparse_cosine_with_zero_docs(fk_env, verify_medoid_result):
    rng = np.random.default_rng(5411)
    n, d, k = 1200, 128, 8
    topics = np.zeros((k, d), dtype=np.float64)
    for t in range(k):
        cols = rng.choice(d, size=18, replace=False)
        topics[t, cols] = rng.uniform(0.5, 2.0, size=18)

    y = np.arange(n) % k
    rng.shuffle(y)
    X = np.zeros((n, d), dtype=np.float64)
    for i in range(n - 10):
        base = topics[y[i]].copy()
        nz = base > 0.0
        base[nz] *= rng.uniform(0.6, 1.4, size=int(np.sum(nz)))
        scale = 10.0 ** rng.uniform(-3.0, 3.0)
        X[i] = scale * base
    # Last 10 documents are exact zero vectors
    X[n - 10 :] = 0.0

    est = fk_env.GeoBanditMedoids(
        n_clusters=k, metric="cosine", method="auto", random_state=5411
    ).fit(X)
    c_geo = verify_medoid_result(est.result_, X, k=k, metric="cosine", rtol=1e-4, atol=1e-5)

    res_clara = fk_env.bandit.clara(X, k=k, metric="cosine", random_state=5411)
    c_clara = verify_medoid_result(res_clara, X, k=k, metric="cosine", rtol=1e-4, atol=1e-5)

    assert c_geo <= 1.05 * c_clara + 1e-5
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(k, dtype=np.int64), metric="cosine")
    assert c_geo < 0.90 * rand_cost
    assert all(int(m) < n - 10 for m in est.medoid_indices_)


@pytest.mark.tier4
def test_t4_12_quantized_weighted_sensor_stream_chebyshev(fk_env, verify_medoid_result):
    rng = np.random.default_rng(5412)
    mode_centers = rng.integers(-80, 80, size=(8, 6)).astype(np.float64) * 5.0
    anchors = mode_centers[np.arange(120) % 8] + rng.integers(-4, 5, size=(120, 6)).astype(np.float64) + 1e5
    idx = rng.integers(0, 120, size=2000)
    X = anchors[idx].copy()

    w = rng.pareto(a=1.7, size=2000) + 0.2
    w[::4] = 0.0

    est = fk_env.GeoBanditMedoids(
        n_clusters=8, metric="chebyshev", method="auto", random_state=5412
    ).fit(X, sample_weight=w)
    cost = verify_medoid_result(
        est.result_, X, k=8, metric="chebyshev", sample_weight=w, rtol=1e-4, atol=1e-4
    )
    rand_cost, _ = ou.oracle_total_deviation(
        X, np.arange(8, dtype=np.int64), metric="chebyshev", sample_weight=w
    )
    assert cost < 0.75 * rand_cost


@pytest.mark.tier4
def test_t4_13_forced_regime2_large_n_simulation_cpu(fk_env, verify_medoid_result):
    cfg = fk_env.types.RegimeConfig(regime1_max_n=1000)
    X, _ = ou.make_gaussian_blobs(n=3000, k=10, d=16, spread=0.6, separation=7.0, seed=5413)

    for metric in ("euclidean", "cosine"):
        est = fk_env.GeoBanditMedoids(
            n_clusters=10,
            metric=metric,
            method="auto",
            device="cpu",
            config=cfg,
            random_state=5413,
        ).fit(X)
        cost = verify_medoid_result(est.result_, X, k=10, metric=metric, rtol=1e-4, atol=1e-5)
        assert "regime2" in est.result_.regime_used.lower()
        rand_cost, _ = ou.oracle_total_deviation(X, np.arange(10, dtype=np.int64), metric=metric)
        thresh = 0.90 if metric == "cosine" else 0.75
        assert cost < thresh * rand_cost
