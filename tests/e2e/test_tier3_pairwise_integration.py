# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 3 E2E tests: Cross-feature pairwise integration tests (14 tests)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import oracle_utils as ou


@pytest.mark.tier3
def test_t3_01_coreset_faster_pam_weiszfeld_snapping(fk_env):
    X, _ = ou.make_gaussian_blobs(n=3000, k=8, d=10, spread=0.7, separation=6.0, seed=3001)
    W, w = fk_env.coreset.build_sensitivity_coreset(
        X, k=8, metric="euclidean", epsilon=0.06, rng=np.random.default_rng(3001)
    )
    res_core = fk_env.exact.faster_pam(X[W], k=8, metric="euclidean", weights=w, random_state=3001)
    pre_meds = W[res_core.medoid_indices]
    pre_cost, labels = ou.oracle_total_deviation(X, pre_meds, metric="euclidean")

    snapped = fk_env.snapping.snap_clusters_to_medoids(X, labels, pre_meds, metric="euclidean", top_r=8)
    snap_cost, _ = ou.oracle_total_deviation(X, snapped, metric="euclidean")

    res_full = fk_env.exact.faster_pam(X, k=8, metric="euclidean", random_state=3001)
    full_cost, _ = ou.oracle_total_deviation(X, res_full.medoid_indices, metric="euclidean")

    assert snap_cost <= pre_cost + 1e-8
    assert snap_cost <= 1.05 * full_cost + 1e-6
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(8, dtype=np.int64), metric="euclidean")
    assert snap_cost < 0.75 * rand_cost


@pytest.mark.tier3
def test_t3_02_full_geobandit_pipeline_monotonic_stages(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=3500, k=6, d=8, spread=0.7, separation=6.0, seed=3002)
    W, w = fk_env.coreset.build_sensitivity_coreset(
        X, k=6, metric="euclidean", epsilon=0.06, rng=np.random.default_rng(3002)
    )
    res_core = fk_env.exact.faster_pam(X[W], k=6, metric="euclidean", weights=w, random_state=3002)
    m1 = W[res_core.medoid_indices]
    c1, labels1 = ou.oracle_total_deviation(X, m1, metric="euclidean")

    m2 = fk_env.snapping.snap_clusters_to_medoids(X, labels1, m1, metric="euclidean", top_r=8)
    c2, _ = ou.oracle_total_deviation(X, m2, metric="euclidean")

    res_sb = fk_env.bandit.safe_bandit_swap(
        X, m2, metric="euclidean", delta=1e-3, max_iters=3, tie_budget=500, rng=np.random.default_rng(3002)
    )
    c3 = verify_medoid_result(res_sb, X, k=6, metric="euclidean")

    res_full = fk_env.exact.faster_pam(X, k=6, metric="euclidean", random_state=3002)
    full_cost, _ = ou.oracle_total_deviation(X, res_full.medoid_indices, metric="euclidean")

    assert c2 <= c1 + 1e-8
    assert c3 <= c2 + 1e-8
    assert c3 <= 1.03 * full_cost + 1e-6
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(6, dtype=np.int64), metric="euclidean")
    assert c3 < 0.75 * rand_cost


@pytest.mark.tier3
def test_t3_03_cpu_mean_centered_gemm_plus_batched_faster_pam_offset_1e5(fk_env, verify_medoid_result):
    X, _ = ou.make_offset_data(n=600, k=5, d=32, offset=1e5, spread=0.6, separation=5.0, seed=3003)
    D_tiled = fk_env.backends.tiled_pairwise_distances(X, X, metric="euclidean", device="cpu", center=True)
    res_tiled = fk_env.exact.faster_pam(D_tiled, k=5, metric="precomputed", batch_size=32, random_state=3003)
    cost_tiled = verify_medoid_result(res_tiled, X, k=5, metric="euclidean", rtol=1e-3, atol=1e-2)

    D_f64 = ou.oracle_pairwise_distances(X, metric="euclidean")
    res_f64 = fk_env.exact.faster_pam(D_f64, k=5, metric="precomputed", batch_size=32, random_state=3003)
    cost_f64, _ = ou.oracle_total_deviation(X, res_f64.medoid_indices, metric="euclidean")

    assert abs(cost_tiled - cost_f64) <= 1e-3 * cost_f64 + 1e-3
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(5, dtype=np.int64), metric="euclidean")
    assert cost_tiled < 0.75 * rand_cost


@pytest.mark.tier3
@pytest.mark.cuda
def test_t3_04_cuda_gemm_plus_batched_faster_pam(fk_env, cuda_available, verify_medoid_result):
    assert cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    X, _ = ou.make_gaussian_blobs(n=1200, k=8, d=64, spread=0.8, separation=6.0, seed=3004)
    D_gpu = fk_env.backends.tiled_pairwise_distances(X, X, metric="euclidean", device="cuda", center=True)
    res_gpu = fk_env.exact.faster_pam(D_gpu, k=8, metric="precomputed", batch_size=64, random_state=3004)
    cost_gpu = verify_medoid_result(res_gpu, X, k=8, metric="euclidean", rtol=1e-3, atol=1e-2)

    res_cpu = fk_env.exact.faster_pam(X, k=8, metric="euclidean", batch_size=64, random_state=3004)
    cost_cpu, _ = ou.oracle_total_deviation(X, res_cpu.medoid_indices, metric="euclidean")
    assert abs(cost_gpu - cost_cpu) <= 1e-3 * cost_cpu + 1e-2
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(8, dtype=np.int64), metric="euclidean")
    assert cost_gpu < 0.75 * rand_cost


@pytest.mark.tier3
def test_t3_05_oracles_dual_ilp_fastpam1_classic_pam_asymmetric_weighted(fk_env, verify_medoid_result):
    D = ou.make_asymmetric_dissimilarity(n=18, seed=3005)
    rng = np.random.default_rng(3005)
    w = rng.uniform(0.5, 3.0, size=18)

    dual_lb = fk_env.oracles.lagrangian_dual_lower_bound(D, k=4, metric="precomputed", weights=w)
    res_ilp = fk_env.oracles.ilp_kmedoids(D, k=4, metric="precomputed", weights=w)
    res_fp1 = fk_env.exact.fast_pam1(D, k=4, metric="precomputed", init="build", weights=w)
    res_cls = fk_env.exact.classic_pam(D, k=4, metric="precomputed", init="build", weights=w)

    ilp_opt = verify_medoid_result(res_ilp, D, k=4, metric="precomputed", sample_weight=w)
    fp1_cost = verify_medoid_result(res_fp1, D, k=4, metric="precomputed", sample_weight=w)
    cls_cost = verify_medoid_result(res_cls, D, k=4, metric="precomputed", sample_weight=w)

    _, oracle_ilp_opt = ou.oracle_exact_ilp(D, 4, sample_weight=w)
    _, oracle_cls_cost, _ = ou.oracle_classic_pam(D, 4, sample_weight=w)

    assert np.isclose(res_ilp.total_deviation, oracle_ilp_opt, rtol=1e-8, atol=1e-8)
    assert np.isclose(res_cls.total_deviation, oracle_cls_cost, rtol=1e-8, atol=1e-8)
    assert dual_lb <= ilp_opt + 1e-7
    assert ilp_opt <= fp1_cost + 1e-9
    assert np.isclose(fp1_cost, cls_cost, rtol=1e-9, atol=1e-9)


@pytest.mark.tier3
def test_t3_06_high_k_medoids_with_trimed_per_cluster_verification(fk_env, verify_medoid_result):
    X, _ = ou.make_high_k_blobs(n=800, k=100, d=6, spread=0.25, seed=3006)
    res = fk_env.high_k.high_k_medoids(X, k=100, metric="euclidean", knn_k=24, rng=np.random.default_rng(3006))
    verify_medoid_result(res, X, k=100, metric="euclidean")

    # Check per-cluster 1-medoid optimality with trimed on non-trivial clusters
    for c in range(100):
        members = np.where(res.labels == c)[0]
        if len(members) <= 1:
            continue
        _, best_local_cost = fk_env.pruning.trimed_1medoid(X[members], metric="euclidean", is_metric=True)
        assigned_med = res.medoid_indices[c]
        assigned_cost = float(
            np.sum(np.linalg.norm(X[members] - X[assigned_med], axis=1))
        )
        assert assigned_cost <= best_local_cost + 1e-6


@pytest.mark.tier3
@pytest.mark.parametrize("metric", ["sqeuclidean", "cosine"])
def test_t3_07_geobandit_nonmetric_auto_router_bypasses_trimed(fk_env, verify_medoid_result, metric: str):
    X, _ = ou.make_gaussian_blobs(n=2200, k=5, d=8, spread=0.6, separation=6.0, seed=3007)
    est = fk_env.GeoBanditMedoids(n_clusters=5, metric=metric, method="auto", random_state=3007).fit(X)
    cost = verify_medoid_result(est.result_, X, k=5, metric=metric, rtol=1e-4, atol=1e-5)
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(5, dtype=np.int64), metric=metric)
    assert cost < 0.75 * rand_cost


@pytest.mark.tier3
@pytest.mark.parametrize("metric", ["manhattan", "chebyshev"])
def test_t3_08_geobandit_simd_metrics_and_snapping(fk_env, verify_medoid_result, metric: str):
    X, _ = ou.make_gaussian_blobs(n=1500, k=5, d=6, spread=0.7, separation=7.0, seed=3008)
    est = fk_env.GeoBanditMedoids(n_clusters=5, metric=metric, method="auto", random_state=3008).fit(X)
    cost = verify_medoid_result(est.result_, X, k=5, metric=metric)

    res_fp = fk_env.exact.faster_pam(X, k=5, metric=metric, random_state=3008)
    fp_cost, _ = ou.oracle_total_deviation(X, res_fp.medoid_indices, metric=metric)
    assert cost <= 1.05 * fp_cost + 1e-6
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(5, dtype=np.int64), metric=metric)
    assert cost < 0.75 * rand_cost


@pytest.mark.tier3
def test_t3_09_coreset_plus_safebandit_on_0_1pct_outlier_cluster(fk_env, verify_medoid_result):
    X, y_true = ou.make_outlier_cluster_data(n_main=2497, n_outlier=3, d=8, outlier_dist=1000.0, seed=3009)
    W, w = fk_env.coreset.build_sensitivity_coreset(
        X, k=3, metric="euclidean", epsilon=0.05, rng=np.random.default_rng(3009)
    )
    res_core = fk_env.exact.faster_pam(X[W], k=3, metric="euclidean", weights=w, random_state=3009)
    init_meds = W[res_core.medoid_indices]

    res_sb = fk_env.bandit.safe_bandit_swap(
        X, init_meds, metric="euclidean", delta=1e-3, max_iters=3, tie_budget=500, rng=np.random.default_rng(3009)
    )
    cost = verify_medoid_result(res_sb, X, k=3, metric="euclidean")
    assert np.any(y_true[res_sb.medoid_indices] == 2)

    res_full = fk_env.exact.faster_pam(X, k=3, metric="euclidean", random_state=3009)
    full_cost, _ = ou.oracle_total_deviation(X, res_full.medoid_indices, metric="euclidean")
    assert cost <= 1.05 * full_cost + 1e-6


@pytest.mark.tier3
def test_t3_10_safebandit_ring_plus_trimed_polish(fk_env, verify_medoid_result):
    X = ou.make_symmetric_ring(n=300, radius=10.0, noise=1e-5, d=2, seed=3010)
    init_meds = np.array([0, 75, 150, 225], dtype=np.int64)
    res_sb = fk_env.bandit.safe_bandit_swap(
        X, init_meds, metric="euclidean", delta=1e-3, max_iters=2, tie_budget=150, rng=np.random.default_rng(3010)
    )
    sb_cost = verify_medoid_result(res_sb, X, k=4, metric="euclidean")

    polished = []
    for c in range(4):
        members = np.where(res_sb.labels == c)[0]
        local_idx, _ = fk_env.pruning.trimed_1medoid(X[members], metric="euclidean", is_metric=True)
        polished.append(int(members[local_idx]))
    pol_arr = np.array(polished, dtype=np.int64)
    pol_cost, _ = ou.oracle_total_deviation(X, pol_arr, metric="euclidean")
    assert pol_cost <= sb_cost + 1e-7


@pytest.mark.tier3
def test_t3_11_geobandit_small_n_auto_matches_highs_ilp(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=30, k=4, d=5, spread=1.0, separation=4.0, seed=3011)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    _, ilp_opt = ou.oracle_exact_ilp(D, k=4)

    est = fk_env.GeoBanditMedoids(n_clusters=4, metric="euclidean", method="auto", random_state=3011).fit(X)
    cost = verify_medoid_result(est.result_, X, k=4, metric="euclidean")
    assert cost <= 1.02 * ilp_opt + 1e-8


@pytest.mark.tier3
def test_t3_12_weighted_coreset_plus_weighted_faster_pam(fk_env):
    X, _ = ou.make_gaussian_blobs(n=2000, k=5, d=6, spread=0.6, separation=7.0, seed=3012)
    rng = np.random.default_rng(3012)
    w_in = rng.pareto(a=2.0, size=2000) + 0.1

    W, w_core = fk_env.coreset.build_sensitivity_coreset(
        X, k=5, metric="euclidean", epsilon=0.06, weights=w_in, rng=rng
    )
    res_core = fk_env.exact.faster_pam(X[W], k=5, metric="euclidean", weights=w_core, random_state=3012)
    core_meds = W[res_core.medoid_indices]
    core_cost, _ = ou.oracle_total_deviation(X, core_meds, metric="euclidean", sample_weight=w_in)

    res_full = fk_env.exact.faster_pam(X, k=5, metric="euclidean", weights=w_in, random_state=3012)
    full_cost, _ = ou.oracle_total_deviation(X, res_full.medoid_indices, metric="euclidean", sample_weight=w_in)
    assert core_cost <= 1.08 * full_cost + 1e-6


@pytest.mark.tier3
def test_t3_13_geobandit_outperforms_or_matches_randomized_baselines(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=1500, k=6, d=8, spread=0.8, separation=6.0, seed=3013)
    est_geo = fk_env.GeoBanditMedoids(n_clusters=6, metric="euclidean", method="auto", random_state=3013).fit(X)
    c_geo = verify_medoid_result(est_geo.result_, X, k=6, metric="euclidean")

    c_clara = verify_medoid_result(fk_env.bandit.clara(X, k=6, metric="euclidean", random_state=3013), X, k=6)
    c_pj = verify_medoid_result(fk_env.exact.park_jun(X, k=6, metric="euclidean"), X, k=6)
    c_clarans = verify_medoid_result(fk_env.bandit.clarans(X, k=6, metric="euclidean", random_state=3013), X, k=6)
    c_bp = verify_medoid_result(fk_env.bandit.bandit_pam(X, k=6, metric="euclidean", random_state=3013), X, k=6)

    assert np.isfinite(c_clarans) and np.isfinite(c_bp)
    assert c_geo <= min(c_clara, c_pj) * 1.01 + 1e-6
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(6, dtype=np.int64), metric="euclidean")
    assert c_geo < 0.75 * rand_cost


@pytest.mark.tier3
def test_t3_14_docs_to_code_contract_alignment(fk_env, docs_dir: Path):
    design_text = (docs_dir / "DESIGN_PLAN.md").read_text(encoding="utf-8")
    symbol_map = [
        ("GeoBanditMedoids", fk_env.router, "GeoBanditMedoids"),
        ("MedoidResult", fk_env.types, "MedoidResult"),
        ("is_metric_dissimilarity", fk_env.metrics, "is_metric_dissimilarity"),
        ("faster_pam", fk_env.exact, "faster_pam"),
        ("fast_pam1", fk_env.exact, "fast_pam1"),
        ("classic_pam", fk_env.exact, "classic_pam"),
        ("park_jun", fk_env.exact, "park_jun"),
        ("tiled_pairwise_distances", fk_env.backends, "tiled_pairwise_distances"),
        ("build_sensitivity_coreset", fk_env.coreset, "build_sensitivity_coreset"),
        ("snap_clusters_to_medoids", fk_env.snapping, "snap_clusters_to_medoids"),
        ("trimed_1medoid", fk_env.pruning, "trimed_1medoid"),
        ("safe_bandit_swap", fk_env.bandit, "safe_bandit_swap"),
        ("high_k_medoids", fk_env.high_k, "high_k_medoids"),
    ]
    for name, mod, attr in symbol_map:
        assert name in design_text, f"{name} missing from DESIGN_PLAN.md"
        assert hasattr(mod, attr), f"{attr} missing from {mod.__name__}"
