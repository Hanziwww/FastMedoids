# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 2 E2E tests (Boundary, Adversarial & Error Handling) for FE-7..FE-11."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import oracle_utils as ou


# ---------------------------------------------------------------------------
# FE-7: Coreset Adversarial & Boundary Tests (6 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_fe7_01_adversarial_0_1pct_distant_outlier_cluster(fk_env):
    """0.1% outlier cluster at distance 1000 must be retained by sensitivity coreset."""
    X, y_true = ou.make_outlier_cluster_data(n_main=1998, n_outlier=2, d=8, outlier_dist=1000.0, seed=1501)
    W, w = fk_env.coreset.build_sensitivity_coreset(
        X, k=3, metric="euclidean", epsilon=0.05, rng=np.random.default_rng(1501)
    )
    # Outlier cluster (label == 2) MUST be represented in sensitivity coreset
    assert np.any(y_true[W] == 2), "Sensitivity coreset dropped the 0.1% distant outlier cluster"

    res_core = fk_env.exact.faster_pam(X[W], k=3, metric="euclidean", weights=w, random_state=1501)
    core_meds = W[res_core.medoid_indices]
    core_cost, _ = ou.oracle_total_deviation(X, core_meds, metric="euclidean")

    res_full = fk_env.exact.faster_pam(X, k=3, metric="euclidean", random_state=1501)
    full_cost, _ = ou.oracle_total_deviation(X, res_full.medoid_indices, metric="euclidean")
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(3, dtype=np.int64), metric="euclidean")
    assert core_cost < 0.75 * rand_cost
    assert core_cost <= 1.5 * full_cost + 1e-6


@pytest.mark.tier2
def test_t2_fe7_02_coreset_duplicate_heavy_data(fk_env):
    X = ou.make_duplicate_heavy_data(n=500, n_unique=12, d=6, seed=1502)
    W, w = fk_env.coreset.build_sensitivity_coreset(
        X, k=5, metric="euclidean", epsilon=0.1, rng=np.random.default_rng(1502)
    )
    assert len(W) >= 5
    assert len(np.unique(W)) == len(W)
    assert np.all(w >= 0.0)
    assert np.isclose(np.sum(w), 500.0, rtol=1e-5)


@pytest.mark.tier2
@pytest.mark.parametrize("n,k", [(5, 5), (6, 5)])
def test_t2_fe7_03_coreset_small_n_near_k(fk_env, n: int, k: int):
    X, _ = ou.make_gaussian_blobs(n=n, k=k, d=4, seed=1503)
    W, w = fk_env.coreset.build_sensitivity_coreset(
        X, k=k, metric="euclidean", epsilon=0.1, rng=np.random.default_rng(1503)
    )
    assert k <= len(W) <= n
    assert len(np.unique(W)) == len(W)
    assert np.isclose(np.sum(w), float(n), rtol=1e-5)


@pytest.mark.tier2
def test_t2_fe7_04_coreset_weighted_input_preserves_total_weight(fk_env):
    X, _ = ou.make_gaussian_blobs(n=400, k=4, d=5, seed=1504)
    weights = np.ones(400, dtype=np.float64)
    weights[:10] = 100.0  # total weight = 1000 + 390 = 1390

    W, w = fk_env.coreset.build_sensitivity_coreset(
        X, k=4, metric="euclidean", epsilon=0.1, weights=weights, rng=np.random.default_rng(1504)
    )
    assert len(np.unique(W)) == len(W)
    assert np.all(w >= 0.0)
    assert np.isclose(np.sum(w), float(np.sum(weights)), rtol=1e-5)


@pytest.mark.tier2
def test_t2_fe7_05_coreset_rejects_invalid_inputs(fk_env):
    X, _ = ou.make_gaussian_blobs(n=40, k=3, d=4, seed=1505)
    with pytest.raises(ValueError):
        fk_env.coreset.build_sensitivity_coreset(X, k=3, metric="euclidean", epsilon=0.0)
    with pytest.raises(ValueError):
        fk_env.coreset.build_sensitivity_coreset(X, k=3, metric="euclidean", epsilon=-0.1)
    with pytest.raises(ValueError):
        fk_env.coreset.build_sensitivity_coreset(X, k=0, metric="euclidean", epsilon=0.1)
    with pytest.raises(ValueError):
        fk_env.coreset.build_sensitivity_coreset(X, k=41, metric="euclidean", epsilon=0.1)

    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        fk_env.coreset.build_sensitivity_coreset(X_nan, k=3, metric="euclidean", epsilon=0.1)


@pytest.mark.tier2
def test_t2_fe7_06_coreset_non_euclidean_manhattan_and_cosine(fk_env):
    X, _ = ou.make_gaussian_blobs(n=600, k=4, d=6, seed=1506)
    for metric in ("manhattan", "cosine"):
        W, w = fk_env.coreset.build_sensitivity_coreset(
            X, k=4, metric=metric, epsilon=0.1, rng=np.random.default_rng(1506)
        )
        assert 4 <= len(W) <= 300
        assert np.isclose(np.sum(w), 600.0, rtol=1e-5)


# ---------------------------------------------------------------------------
# FE-8: trimed & Snapping Adversarial / Edge Cases (6 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_fe8_01_trimed_rejects_sqeuclidean(fk_env):
    X, _ = ou.make_gaussian_blobs(n=50, k=1, d=4, seed=1601)
    with pytest.raises(ValueError):
        fk_env.pruning.trimed_1medoid(X, metric="sqeuclidean", is_metric=True)
    with pytest.raises(ValueError):
        fk_env.pruning.trimed_1medoid(X, metric="sqeuclidean")


@pytest.mark.tier2
def test_t2_fe8_02_trimed_rejects_cosine_and_is_metric_false(fk_env):
    X, _ = ou.make_gaussian_blobs(n=50, k=1, d=4, seed=1602)
    with pytest.raises(ValueError):
        fk_env.pruning.trimed_1medoid(X, metric="cosine", is_metric=True)
    with pytest.raises(ValueError):
        fk_env.pruning.trimed_1medoid(X, metric="euclidean", is_metric=False)


@pytest.mark.tier2
def test_t2_fe8_03_trimed_singleton_pair_and_duplicates(fk_env):
    X1 = np.array([[3.0, -1.0, 2.0]])
    idx1, cost1 = fk_env.pruning.trimed_1medoid(X1, metric="euclidean", is_metric=True)
    assert idx1 == 0 and np.isclose(cost1, 0.0, atol=1e-12)

    X2 = np.array([[0.0, 0.0], [3.0, 4.0]])
    idx2, cost2 = fk_env.pruning.trimed_1medoid(X2, metric="euclidean", is_metric=True)
    assert idx2 in (0, 1) and np.isclose(cost2, 5.0, atol=1e-9)

    X_dup = ou.make_duplicate_heavy_data(n=80, n_unique=4, d=5, seed=1603)
    D_dup = ou.oracle_pairwise_distances(X_dup, metric="euclidean")
    _, ref_cost = ou.oracle_exact_1medoid(D_dup)
    idx_dup, cost_dup = fk_env.pruning.trimed_1medoid(X_dup, metric="euclidean", is_metric=True)
    assert 0 <= idx_dup < 80 and np.isclose(cost_dup, ref_cost, rtol=1e-9, atol=1e-9)


@pytest.mark.tier2
def test_t2_fe8_04_hollow_sphere_weiszfeld_snap(fk_env):
    """On S^{d-1}, continuous geometric median is at origin (empty); snap picks valid shell point."""
    X = ou.make_hollow_sphere(n=400, d=10, radius=1.0, seed=1604)
    labels = np.zeros(400, dtype=np.int64)
    init_meds = np.array([0], dtype=np.int64)
    init_cost, _ = ou.oracle_total_deviation(X, init_meds, metric="euclidean")

    snapped = fk_env.snapping.snap_clusters_to_medoids(
        X, labels, init_meds, metric="euclidean", top_r=16
    )
    snapped = np.asarray(snapped, dtype=np.int64)
    assert snapped.shape == (1,) and 0 <= snapped[0] < 400
    snap_cost, _ = ou.oracle_total_deviation(X, snapped, metric="euclidean")
    assert snap_cost <= init_cost + 1e-9

    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    _, opt_cost = ou.oracle_exact_1medoid(D)
    assert snap_cost <= opt_cost * 1.03 + 1e-6


@pytest.mark.tier2
def test_t2_fe8_05_weiszfeld_coincidence_singularity(fk_env):
    """Cluster where 50% of points sit identically at the cluster center (zero-denominator guard)."""
    rng = np.random.default_rng(1605)
    center = np.array([2.0, -3.0, 1.0, 0.5])
    X_exact = np.tile(center, (40, 1))
    X_ring = center + rng.normal(0.0, 2.0, size=(40, 4))
    X = np.vstack([X_ring, X_exact])
    labels = np.zeros(80, dtype=np.int64)
    init_meds = np.array([0], dtype=np.int64)

    snapped = fk_env.snapping.snap_clusters_to_medoids(X, labels, init_meds, metric="euclidean", top_r=8)
    snapped = np.asarray(snapped, dtype=np.int64)
    assert snapped.shape == (1,) and 0 <= snapped[0] < 80
    cost, _ = ou.oracle_total_deviation(X, snapped, metric="euclidean")
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    _, opt_cost = ou.oracle_exact_1medoid(D)
    assert np.isclose(cost, opt_cost, rtol=1e-6, atol=1e-6)


@pytest.mark.tier2
def test_t2_fe8_06_snap_unique_medoids_when_clusters_collapse(fk_env):
    X, _ = ou.make_gaussian_blobs(n=60, k=3, d=4, seed=1606)
    # Assign all points to label 0 while passing 3 medoids -> snapping must still return 3 UNIQUE indices
    labels = np.zeros(60, dtype=np.int64)
    init_meds = np.array([0, 20, 40], dtype=np.int64)
    snapped = fk_env.snapping.snap_clusters_to_medoids(X, labels, init_meds, metric="euclidean", top_r=8)
    snapped = np.asarray(snapped, dtype=np.int64)
    assert snapped.shape == (3,) and len(np.unique(snapped)) == 3


# ---------------------------------------------------------------------------
# FE-9: SafeBandit++ & Randomized Baseline Edge Cases (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_fe9_01_near_tie_symmetric_ring(fk_env, verify_medoid_result):
    X = ou.make_symmetric_ring(n=400, radius=10.0, noise=1e-6, d=2, seed=1701)
    init_meds = np.array([0, 50, 100, 150], dtype=np.int64)
    init_cost, _ = ou.oracle_total_deviation(X, init_meds, metric="euclidean")

    res = fk_env.bandit.safe_bandit_swap(
        X,
        init_meds,
        metric="euclidean",
        delta=1e-3,
        max_iters=3,
        tie_budget=100,
        rng=np.random.default_rng(1701),
    )
    cost = verify_medoid_result(res, X, k=4, metric="euclidean")
    assert cost < init_cost - 1e-6


@pytest.mark.tier2
def test_t2_fe9_02_tie_budget_zero_exact_fallback(fk_env, verify_medoid_result):
    # (a) Suboptimal initial medoids with a non-tied strictly improving swap even at tie_budget=0
    X_blobs, y_blobs = ou.make_gaussian_blobs(n=240, k=3, d=6, spread=0.6, separation=10.0, seed=1702)
    init_subopt = np.where(y_blobs == 0)[0][:3].astype(np.int64)
    init_cost_subopt, _ = ou.oracle_total_deviation(X_blobs, init_subopt, metric="euclidean")

    res_subopt = fk_env.bandit.safe_bandit_swap(
        X_blobs,
        init_subopt,
        metric="euclidean",
        delta=1e-3,
        max_iters=3,
        tie_budget=0,
        rng=np.random.default_rng(1702),
    )
    cost_subopt = verify_medoid_result(res_subopt, X_blobs, k=3, metric="euclidean")
    assert cost_subopt < init_cost_subopt - 1e-6
    assert cost_subopt < 0.75 * init_cost_subopt

    # (b) Near-tie symmetric ring falls back cleanly at tie_budget=0 without worsening cost
    X_ring = ou.make_symmetric_ring(n=120, radius=5.0, noise=0.0, d=2, seed=1702)
    init_ring = np.array([0, 1, 2], dtype=np.int64)
    init_cost_ring, _ = ou.oracle_total_deviation(X_ring, init_ring, metric="euclidean")

    res_ring = fk_env.bandit.safe_bandit_swap(
        X_ring,
        init_ring,
        metric="euclidean",
        delta=1e-3,
        max_iters=2,
        tie_budget=0,
        rng=np.random.default_rng(1702),
    )
    cost_ring = verify_medoid_result(res_ring, X_ring, k=3, metric="euclidean")
    assert cost_ring <= init_cost_ring + 1e-9


@pytest.mark.tier2
def test_t2_fe9_03_collinear_duplicates_no_medoid_collapse(fk_env, verify_medoid_result):
    X = np.repeat(np.linspace(0.0, 10.0, 10)[:, None], 10, axis=0)
    init_meds = np.array([0, 25, 50, 75], dtype=np.int64)
    init_cost, _ = ou.oracle_total_deviation(X, init_meds, metric="euclidean")
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(4, dtype=np.int64), metric="euclidean")
    res = fk_env.bandit.safe_bandit_swap(
        X, init_meds, metric="euclidean", delta=1e-3, max_iters=2, tie_budget=200, rng=np.random.default_rng(1703)
    )
    cost = verify_medoid_result(res, X, k=4, metric="euclidean")
    assert cost < init_cost - 1e-6
    assert cost < 0.5 * rand_cost


@pytest.mark.tier2
def test_t2_fe9_04_safe_bandit_invalid_arguments(fk_env):
    X, _ = ou.make_gaussian_blobs(n=50, k=3, d=4, seed=1704)
    with pytest.raises(ValueError):
        fk_env.bandit.safe_bandit_swap(X, np.array([0, 1, 2]), delta=0.0)
    with pytest.raises(ValueError):
        fk_env.bandit.safe_bandit_swap(X, np.array([0, 1, 1]))
    with pytest.raises(ValueError):
        fk_env.bandit.safe_bandit_swap(X, np.array([0, 1, 99]))
    with pytest.raises(ValueError):
        fk_env.bandit.safe_bandit_swap(X, np.array([0, 1, 2]), tie_budget=-1)


@pytest.mark.tier2
def test_t2_fe9_05_randomized_baselines_k1_and_kn(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=18, k=3, d=4, seed=1705)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    _, opt1 = ou.oracle_exact_1medoid(D)
    for fn in (fk_env.bandit.clara, fk_env.bandit.clarans, fk_env.bandit.bandit_pam):
        res1 = fn(X, k=1, metric="euclidean", random_state=1705)
        c1 = verify_medoid_result(res1, X, k=1, metric="euclidean")
        assert c1 <= opt1 * 1.10 + 1e-8

        res_n = fn(X, k=18, metric="euclidean", random_state=1705)
        c_n = verify_medoid_result(res_n, X, k=18, metric="euclidean")
        assert c_n <= 1e-10


# ---------------------------------------------------------------------------
# FE-10: High-k & GeoBanditMedoids Edge Cases (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_fe10_01_bimodal_70_30_l2_vs_sqeuclidean(fk_env, verify_medoid_result):
    """Verify distinct L2 vs L2^2 1-medoid behavior on asymmetric 70/30 bimodal cluster."""
    X, y = ou.make_bimodal_70_30(n=300, d=4, gap=12.0, seed=1801)
    est_l2 = fk_env.GeoBanditMedoids(n_clusters=1, metric="euclidean", random_state=1801).fit(X)
    est_sq = fk_env.GeoBanditMedoids(n_clusters=1, metric="sqeuclidean", random_state=1801).fit(X)

    c_l2 = verify_medoid_result(est_l2.result_, X, k=1, metric="euclidean")
    c_sq = verify_medoid_result(est_sq.result_, X, k=1, metric="sqeuclidean")

    # Under L2, 1-medoid strictly stays in the 70% majority mode (y == 0)
    assert y[est_l2.medoid_indices_[0]] == 0

    D_l2 = ou.oracle_pairwise_distances(X, metric="euclidean")
    D_sq = ou.oracle_pairwise_distances(X, metric="sqeuclidean")
    _, opt_l2 = ou.oracle_exact_1medoid(D_l2)
    _, opt_sq = ou.oracle_exact_1medoid(D_sq)
    assert c_l2 <= opt_l2 * 1.02 + 1e-6
    assert c_sq <= opt_sq * 1.02 + 1e-6


@pytest.mark.tier2
@pytest.mark.parametrize("k", [49, 50])
def test_t2_fe10_02_high_k_boundaries_n_minus_1_and_n(fk_env, verify_medoid_result, k: int):
    X, _ = ou.make_gaussian_blobs(n=50, k=5, d=4, seed=1802)
    res = fk_env.high_k.high_k_medoids(X, k=k, metric="euclidean", rng=np.random.default_rng(1802))
    cost = verify_medoid_result(res, X, k=k, metric="euclidean")
    if k == 50:
        assert cost <= 1e-12
    else:
        D = ou.oracle_pairwise_distances(X, metric="euclidean")
        _, bf_opt = ou.oracle_exact_bruteforce(D, k=49)
        assert cost <= bf_opt + 1e-8


@pytest.mark.tier2
@pytest.mark.parametrize("k", [1, 19, 20])
def test_t2_fe10_03_geobandit_k_boundaries(fk_env, verify_medoid_result, k: int):
    X, _ = ou.make_gaussian_blobs(n=20, k=4, d=4, seed=1803)
    est = fk_env.GeoBanditMedoids(n_clusters=k, metric="euclidean", random_state=1803).fit(X)
    cost = verify_medoid_result(est.result_, X, k=k, metric="euclidean")
    if k == 20:
        assert cost <= 1e-12
    elif k == 1:
        D = ou.oracle_pairwise_distances(X, metric="euclidean")
        _, opt1 = ou.oracle_exact_1medoid(D)
        assert cost <= opt1 + 1e-8
    else:
        D = ou.oracle_pairwise_distances(X, metric="euclidean")
        _, bf_opt = ou.oracle_exact_bruteforce(D, k=19)
        assert cost <= bf_opt + 1e-8


@pytest.mark.tier2
def test_t2_fe10_04_geobandit_weighted_across_regimes(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=150, k=5, d=5, seed=1804)
    rng = np.random.default_rng(1804)
    w = rng.uniform(0.1, 5.0, size=150)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    _, pam_cost, _ = ou.oracle_classic_pam(D, k=5, sample_weight=w)
    rand_cost, _ = ou.oracle_total_deviation(D, np.arange(5, dtype=np.int64), metric="precomputed", sample_weight=w)

    for method in ("exact", "coreset", "high_k"):
        est = fk_env.GeoBanditMedoids(n_clusters=5, metric="euclidean", method=method, random_state=1804).fit(
            X, sample_weight=w
        )
        cost = verify_medoid_result(est.result_, X, k=5, metric="euclidean", sample_weight=w)
        assert cost <= 1.15 * pam_cost + 1e-6
        assert cost < 0.75 * rand_cost


@pytest.mark.tier2
def test_t2_fe10_05_geobandit_unfitted_and_invalid_hyperparams(fk_env):
    est = fk_env.GeoBanditMedoids(n_clusters=3)
    with pytest.raises((AttributeError, ValueError)):
        _ = est.medoid_indices_

    X, _ = ou.make_gaussian_blobs(n=30, k=3, d=4, seed=1805)
    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3, method="nonexistent_method").fit(X)
    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3, epsilon=0.0).fit(X)


# ---------------------------------------------------------------------------
# FE-11: Combined Adversarial E2E & Benchmark CLI Guardrails (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_fe11_01_combined_outlier_plus_1e5_offset(fk_env, verify_medoid_result):
    X, y_true = ou.make_outlier_cluster_data(n_main=1998, n_outlier=2, d=8, outlier_dist=1000.0, seed=1901)
    X_shifted = X + 1e5

    est = fk_env.GeoBanditMedoids(n_clusters=3, metric="euclidean", method="auto", random_state=1901).fit(X_shifted)
    cost_shifted = verify_medoid_result(est.result_, X_shifted, k=3, metric="euclidean", rtol=1e-4, atol=1e-3)
    assert np.any(y_true[est.medoid_indices_] == 2), "Auto-router missed 0.1% outlier cluster on 1e5-offset data"
    assert np.isfinite(cost_shifted)

    X_centered = X - X.mean(axis=0)
    est_ref = fk_env.GeoBanditMedoids(n_clusters=3, metric="euclidean", method="auto", random_state=1901).fit(X_centered)
    cost_unshifted = verify_medoid_result(est_ref.result_, X_centered, k=3, metric="euclidean", rtol=1e-4, atol=1e-3)
    assert cost_shifted <= 1.05 * cost_unshifted + 1e-6

    rand_cost, _ = ou.oracle_total_deviation(X_shifted, np.arange(3, dtype=np.int64), metric="euclidean")
    assert cost_shifted < 0.75 * rand_cost


@pytest.mark.tier2
def test_t2_fe11_02_high_dim_cosine_with_zero_vector(fk_env, verify_medoid_result):
    rng = np.random.default_rng(1902)
    X = rng.normal(0.0, 1.0, size=(120, 256))
    X[0] = 0.0  # zero-norm vector
    est = fk_env.GeoBanditMedoids(n_clusters=4, metric="cosine", random_state=1902).fit(X)
    cost = verify_medoid_result(est.result_, X, k=4, metric="cosine", rtol=1e-4, atol=1e-5)
    D = ou.oracle_pairwise_distances(X, metric="cosine")
    _, pam_cost, _ = ou.oracle_classic_pam(D, k=4)
    rand_cost, _ = ou.oracle_total_deviation(D, np.arange(4, dtype=np.int64), metric="precomputed")
    assert cost <= 1.02 * pam_cost + 1e-6
    assert cost < rand_cost
    assert 0 not in set(est.medoid_indices_.tolist())


@pytest.mark.tier2
def test_t2_fe11_03_1d_skewed_exponential(fk_env, verify_medoid_result):
    rng = np.random.default_rng(1903)
    X = rng.exponential(scale=2.0, size=(300, 1))
    est = fk_env.GeoBanditMedoids(n_clusters=5, metric="manhattan", random_state=1903).fit(X)
    cost = verify_medoid_result(est.result_, X, k=5, metric="manhattan")
    D = ou.oracle_pairwise_distances(X, metric="manhattan")
    _, pam_cost, _ = ou.oracle_classic_pam(D, k=5)
    rand_cost, _ = ou.oracle_total_deviation(D, np.arange(5, dtype=np.int64), metric="precomputed")
    assert cost <= 1.05 * pam_cost + 1e-6
    assert cost < 0.75 * rand_cost


@pytest.mark.tier2
def test_t2_fe11_04_benchmark_cli_rejects_invalid_method(repo_root: Path):
    script = repo_root / "benchmarks" / "run_benchmarks.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--methods", "bogus_solver_xyz"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0


@pytest.mark.tier2
def test_t2_fe11_05_determinism_across_all_auto_regimes(fk_env):
    datasets = [
        (ou.make_gaussian_blobs(n=60, k=3, d=4, seed=1)[0], 3),
        (ou.make_gaussian_blobs(n=2200, k=5, d=6, seed=2)[0], 5),
        (ou.make_high_k_blobs(n=600, k=60, d=6, seed=3)[0], 60),
    ]
    for X, k in datasets:
        e1 = fk_env.GeoBanditMedoids(n_clusters=k, metric="euclidean", method="auto", random_state=99).fit(X)
        e2 = fk_env.GeoBanditMedoids(n_clusters=k, metric="euclidean", method="auto", random_state=99).fit(X)
        assert np.array_equal(e1.medoid_indices_, e2.medoid_indices_)
        assert e1.inertia_ == e2.inertia_
