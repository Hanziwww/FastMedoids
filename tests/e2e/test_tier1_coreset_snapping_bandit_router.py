# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 E2E tests for FE-7 (Coreset), FE-8 (Snapping/trimed), FE-9 (Bandit), FE-10 (High-k/Router), FE-11 (E2E/Benchmarks)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import oracle_utils as ou


# ---------------------------------------------------------------------------
# FE-7: Adaptive Seeding & Sensitivity Coreset Compression (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_fe7_01_sensitivity_coreset_basic_contract(fk_env):
    X, _ = ou.make_gaussian_blobs(n=1000, k=5, d=6, seed=501)
    rng = np.random.default_rng(501)

    W, w = fk_env.coreset.build_sensitivity_coreset(X, k=5, metric="euclidean", epsilon=0.1, rng=rng)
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


@pytest.mark.tier1
def test_t1_fe7_02_coreset_plus_faster_pam_quality(fk_env):
    X, _ = ou.make_gaussian_blobs(n=1200, k=5, d=8, spread=0.7, separation=6.0, seed=502)
    rng = np.random.default_rng(502)

    W, w = fk_env.coreset.build_sensitivity_coreset(X, k=5, metric="euclidean", epsilon=0.08, rng=rng)
    res_core = fk_env.exact.faster_pam(X[W], k=5, metric="euclidean", weights=w, random_state=502)
    full_medoids = np.asarray(W[res_core.medoid_indices], dtype=np.int64)
    core_cost, _ = ou.oracle_total_deviation(X, full_medoids, metric="euclidean")

    res_full = fk_env.exact.faster_pam(X, k=5, metric="euclidean", random_state=502)
    full_cost, _ = ou.oracle_total_deviation(X, res_full.medoid_indices, metric="euclidean")

    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(5, dtype=np.int64), metric="euclidean")
    assert core_cost < 0.75 * rand_cost
    assert core_cost <= 1.20 * full_cost + 1e-6


@pytest.mark.tier1
def test_t1_fe7_03_coreset_epsilon_scaling(fk_env):
    X, _ = ou.make_gaussian_blobs(n=2000, k=5, d=6, seed=503)
    W_coarse, _ = fk_env.coreset.build_sensitivity_coreset(
        X, k=5, metric="euclidean", epsilon=0.3, rng=np.random.default_rng(503)
    )
    W_fine, _ = fk_env.coreset.build_sensitivity_coreset(
        X, k=5, metric="euclidean", epsilon=0.05, rng=np.random.default_rng(503)
    )
    assert len(W_fine) >= len(W_coarse)
    assert len(W_fine) <= 1000


@pytest.mark.tier1
def test_t1_fe7_04_coreset_covers_all_clusters_vs_uniform(fk_env):
    X, y_true = ou.make_gaussian_blobs(n=1200, k=6, d=6, spread=0.3, separation=15.0, seed=504)
    W, _ = fk_env.coreset.build_sensitivity_coreset(
        X, k=6, metric="euclidean", epsilon=0.1, rng=np.random.default_rng(504)
    )
    covered_clusters = len(np.unique(y_true[W]))
    assert covered_clusters == 6


@pytest.mark.tier1
def test_t1_fe7_05_weighted_faster_pam_on_coreset_balance(fk_env):
    X, y_true = ou.make_gaussian_blobs(n=1000, k=4, d=5, spread=0.35, separation=12.0, seed=505)
    W, w = fk_env.coreset.build_sensitivity_coreset(
        X, k=4, metric="euclidean", epsilon=0.1, rng=np.random.default_rng(505)
    )
    res_core = fk_env.exact.faster_pam(X[W], k=4, metric="euclidean", weights=w, random_state=505)
    full_medoids = W[res_core.medoid_indices]
    assert len(np.unique(y_true[full_medoids])) == 4


# ---------------------------------------------------------------------------
# FE-8: Post-Coreset Full-X Snapping & trimed Pruning (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_fe8_01_trimed_1medoid_exact_euclidean(fk_env):
    X, _ = ou.make_gaussian_blobs(n=180, k=1, d=6, spread=1.5, seed=601)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    _, ref_cost = ou.oracle_exact_1medoid(D)

    idx, cost = fk_env.pruning.trimed_1medoid(X, metric="euclidean", is_metric=True)
    assert 0 <= idx < 180
    assert np.isclose(cost, ref_cost, rtol=1e-9, atol=1e-9)
    true_cost, _ = ou.oracle_total_deviation(X, np.array([idx], dtype=np.int64), metric="euclidean")
    assert np.isclose(true_cost, ref_cost, rtol=1e-9, atol=1e-9)


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ["manhattan", "chebyshev"])
def test_t1_fe8_02_trimed_1medoid_exact_manhattan_and_chebyshev(fk_env, metric: str):
    X, _ = ou.make_gaussian_blobs(n=140, k=1, d=5, spread=1.2, seed=602)
    D = ou.oracle_pairwise_distances(X, metric=metric)
    _, ref_cost = ou.oracle_exact_1medoid(D)

    idx, cost = fk_env.pruning.trimed_1medoid(X, metric=metric, is_metric=True)
    assert 0 <= idx < 140
    assert np.isclose(cost, ref_cost, rtol=1e-9, atol=1e-9)


@pytest.mark.tier1
def test_t1_fe8_03_snap_clusters_euclidean_improves_perturbed_medoids(fk_env):
    X, y_true = ou.make_gaussian_blobs(n=300, k=3, d=6, spread=0.8, separation=10.0, seed=603)
    # Deliberately pick peripheral boundary point of each cluster as suboptimal initial medoids
    periph = []
    for c in range(3):
        idx = np.where(y_true == c)[0]
        D_c = ou.oracle_pairwise_distances(X[idx], metric="euclidean")
        periph.append(int(idx[np.argmax(D_c.sum(axis=0))]))
    init_meds = np.array(periph, dtype=np.int64)
    init_cost, labels = ou.oracle_total_deviation(X, init_meds, metric="euclidean")

    snapped = fk_env.snapping.snap_clusters_to_medoids(
        X, labels, init_meds, metric="euclidean", top_r=8
    )
    snapped = np.asarray(snapped, dtype=np.int64)
    assert snapped.shape == (3,) and len(np.unique(snapped)) == 3
    snapped_cost, _ = ou.oracle_total_deviation(X, snapped, metric="euclidean")
    assert snapped_cost < init_cost - 1e-6
    assert snapped_cost < 0.7 * init_cost


@pytest.mark.tier1
def test_t1_fe8_04_snap_clusters_manhattan(fk_env):
    X, y_true = ou.make_gaussian_blobs(n=240, k=4, d=5, spread=0.9, separation=10.0, seed=604)
    periph = []
    for c in range(4):
        idx = np.where(y_true == c)[0]
        D_c = ou.oracle_pairwise_distances(X[idx], metric="manhattan")
        periph.append(int(idx[np.argmax(D_c.sum(axis=0))]))
    init_meds = np.array(periph, dtype=np.int64)
    init_cost, labels = ou.oracle_total_deviation(X, init_meds, metric="manhattan")

    snapped = fk_env.snapping.snap_clusters_to_medoids(
        X, labels, init_meds, metric="manhattan", top_r=8
    )
    snapped = np.asarray(snapped, dtype=np.int64)
    assert snapped.shape == (4,) and len(np.unique(snapped)) == 4
    snapped_cost, _ = ou.oracle_total_deviation(X, snapped, metric="manhattan")
    assert snapped_cost < init_cost - 1e-6
    assert snapped_cost < 0.7 * init_cost


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ["sqeuclidean", "cosine"])
def test_t1_fe8_05_snap_clusters_nonmetric_fallback(fk_env, metric: str):
    X, y_true = ou.make_gaussian_blobs(n=200, k=4, d=6, spread=0.7, separation=8.0, seed=605)
    periph = []
    for c in range(4):
        idx = np.where(y_true == c)[0]
        D_c = ou.oracle_pairwise_distances(X[idx], metric=metric)
        periph.append(int(idx[np.argmax(D_c.sum(axis=0))]))
    init_meds = np.array(periph, dtype=np.int64)
    init_cost, labels = ou.oracle_total_deviation(X, init_meds, metric=metric)

    snapped = fk_env.snapping.snap_clusters_to_medoids(X, labels, init_meds, metric=metric, top_r=8)
    snapped = np.asarray(snapped, dtype=np.int64)
    assert snapped.shape == (4,) and len(np.unique(snapped)) == 4
    snapped_cost, _ = ou.oracle_total_deviation(X, snapped, metric=metric)
    assert snapped_cost < init_cost - 1e-6
    assert snapped_cost < 0.7 * init_cost


# ---------------------------------------------------------------------------
# FE-9: SafeBandit++ Refiner & Randomized Baselines (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_fe9_01_safe_bandit_swap_improves_suboptimal_medoids(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=500, k=4, d=6, spread=0.8, separation=8.0, seed=701)
    # Poor initial medoids all from first 10 points
    init_meds = np.arange(4, dtype=np.int64)
    init_cost, _ = ou.oracle_total_deviation(X, init_meds, metric="euclidean")

    res = fk_env.bandit.safe_bandit_swap(
        X, init_meds, metric="euclidean", delta=1e-3, max_iters=3, tie_budget=500, rng=np.random.default_rng(701)
    )
    final_cost = verify_medoid_result(res, X, k=4, metric="euclidean")
    assert final_cost < init_cost - 1e-6
    assert final_cost < 0.7 * init_cost


@pytest.mark.tier1
def test_t1_fe9_02_safe_bandit_swap_no_regression_from_optimum(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=400, k=4, d=6, spread=0.6, separation=8.0, seed=702)
    res_opt = fk_env.exact.faster_pam(X, k=4, metric="euclidean", random_state=702)
    opt_cost = verify_medoid_result(res_opt, X, k=4, metric="euclidean")

    res_sb = fk_env.bandit.safe_bandit_swap(
        X,
        res_opt.medoid_indices,
        metric="euclidean",
        delta=1e-3,
        max_iters=2,
        tie_budget=500,
        rng=np.random.default_rng(702),
    )
    sb_cost = verify_medoid_result(res_sb, X, k=4, metric="euclidean")
    assert sb_cost <= opt_cost + 1e-7
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(4, dtype=np.int64), metric="euclidean")
    assert sb_cost < 0.75 * rand_cost


@pytest.mark.tier1
def test_t1_fe9_03_bandit_pam_baseline(fk_env, verify_medoid_result):
    X, y_true = ou.make_gaussian_blobs(n=450, k=4, d=6, spread=0.4, separation=12.0, seed=703)
    res = fk_env.bandit.bandit_pam(X, k=4, metric="euclidean", max_iter=5, random_state=703)
    cost = verify_medoid_result(res, X, k=4, metric="euclidean")
    assert len(np.unique(y_true[res.medoid_indices])) == 4
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(4, dtype=np.int64), metric="euclidean")
    assert cost < 0.75 * rand_cost


@pytest.mark.tier1
def test_t1_fe9_04_clara_baseline(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=600, k=5, d=5, spread=0.6, separation=8.0, seed=704)
    res = fk_env.bandit.clara(X, k=5, metric="euclidean", random_state=704)
    cost = verify_medoid_result(res, X, k=5, metric="euclidean")
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(5, dtype=np.int64), metric="euclidean")
    assert cost < 0.75 * rand_cost


@pytest.mark.tier1
def test_t1_fe9_05_clarans_baseline(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=300, k=4, d=5, spread=0.6, separation=8.0, seed=705)
    res = fk_env.bandit.clarans(X, k=4, metric="euclidean", random_state=705)
    cost = verify_medoid_result(res, X, k=4, metric="euclidean")
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    _, pam_cost, _ = ou.oracle_classic_pam(D, k=4)
    rand_cost, _ = ou.oracle_total_deviation(D, np.arange(4, dtype=np.int64), metric="precomputed")
    assert cost <= 1.25 * pam_cost + 1e-6
    assert cost < 0.9 * rand_cost


# ---------------------------------------------------------------------------
# FE-10: High-k Pipeline & GeoBanditMedoids Auto-Router (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_fe10_01_high_k_medoids_sqrt_n(fk_env, verify_medoid_result):
    X, _ = ou.make_high_k_blobs(n=900, k=64, d=8, spread=0.25, seed=801)
    res = fk_env.high_k.high_k_medoids(X, k=64, metric="euclidean", knn_k=24, rng=np.random.default_rng(801))
    cost = verify_medoid_result(res, X, k=64, metric="euclidean")

    # Must dramatically beat arbitrary 64 medoids
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(64, dtype=np.int64), metric="euclidean")
    assert cost < 0.6 * rand_cost


@pytest.mark.tier1
def test_t1_fe10_02_high_k_medoids_k_250(fk_env, verify_medoid_result):
    X, _ = ou.make_high_k_blobs(n=1000, k=250, d=8, spread=0.2, seed=802)
    res = fk_env.high_k.high_k_medoids(X, k=250, metric="euclidean", knn_k=16, rng=np.random.default_rng(802))
    cost = verify_medoid_result(res, X, k=250, metric="euclidean")
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(250, dtype=np.int64), metric="euclidean")
    assert cost < 0.6 * rand_cost


@pytest.mark.tier1
def test_t1_fe10_03_geobandit_fit_and_fit_predict_api(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=200, k=4, d=6, seed=803)
    est = fk_env.GeoBanditMedoids(n_clusters=4, metric="euclidean", random_state=803)
    fitted = est.fit(X)
    assert fitted is est
    assert hasattr(est, "medoid_indices_")
    assert hasattr(est, "labels_")
    assert hasattr(est, "inertia_")
    assert hasattr(est, "result_")
    cost = verify_medoid_result(est.result_, X, k=4, metric="euclidean")
    assert np.isclose(est.inertia_, est.result_.total_deviation, rtol=1e-9, atol=1e-9)
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(4, dtype=np.int64), metric="euclidean")
    assert cost < 0.75 * rand_cost

    est2 = fk_env.GeoBanditMedoids(n_clusters=4, metric="euclidean", random_state=803)
    labels = est2.fit_predict(X)
    assert labels.shape == (200,) and np.issubdtype(labels.dtype, np.integer)
    assert np.array_equal(labels, est.labels_)


@pytest.mark.tier1
def test_t1_fe10_04_geobandit_auto_router_distinct_regimes(fk_env, verify_medoid_result):
    X_small, _ = ou.make_gaussian_blobs(n=80, k=3, d=4, seed=804)
    X_large, _ = ou.make_gaussian_blobs(n=3000, k=5, d=6, seed=805)
    X_hk, _ = ou.make_high_k_blobs(n=1000, k=100, d=6, seed=806)

    e_small = fk_env.GeoBanditMedoids(n_clusters=3, metric="euclidean", method="auto", random_state=1).fit(X_small)
    e_large = fk_env.GeoBanditMedoids(n_clusters=5, metric="euclidean", method="auto", random_state=1).fit(X_large)
    e_hk = fk_env.GeoBanditMedoids(n_clusters=100, metric="euclidean", method="auto", random_state=1).fit(X_hk)

    c_small = verify_medoid_result(e_small.result_, X_small, k=3, metric="euclidean")
    c_large = verify_medoid_result(e_large.result_, X_large, k=5, metric="euclidean")
    c_hk = verify_medoid_result(e_hk.result_, X_hk, k=100, metric="euclidean")

    assert c_small < 0.75 * ou.oracle_total_deviation(X_small, np.arange(3, dtype=np.int64), metric="euclidean")[0]
    assert c_large < 0.75 * ou.oracle_total_deviation(X_large, np.arange(5, dtype=np.int64), metric="euclidean")[0]
    assert c_hk < 0.6 * ou.oracle_total_deviation(X_hk, np.arange(100, dtype=np.int64), metric="euclidean")[0]

    regimes = {e_small.result_.regime_used, e_large.result_.regime_used, e_hk.result_.regime_used}
    assert len(regimes) >= 2, f"Expected distinct auto-routed regimes, got {regimes}"


@pytest.mark.tier1
@pytest.mark.parametrize("method", ["exact", "coreset", "high_k"])
def test_t1_fe10_05_geobandit_explicit_method_overrides(fk_env, verify_medoid_result, method: str):
    X, _ = ou.make_gaussian_blobs(n=180, k=6, d=6, seed=807)
    est = fk_env.GeoBanditMedoids(n_clusters=6, metric="euclidean", method=method, random_state=807).fit(X)
    cost = verify_medoid_result(est.result_, X, k=6, metric="euclidean")
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(6, dtype=np.int64), metric="euclidean")
    assert cost < 0.75 * rand_cost

    regime = est.result_.regime_used.strip().lower()
    assert len(regime) > 0
    expected_tokens = {
        "exact": ("exact", "pam", "regime1", "regime_1"),
        "coreset": ("coreset", "bandit", "regime2", "regime_2"),
        "high_k": ("high_k", "high-k", "highk", "regime3", "regime_3"),
    }[method]
    assert any(tok in regime for tok in expected_tokens), (
        f"regime_used={est.result_.regime_used!r} does not reflect explicit method={method!r}"
    )


# ---------------------------------------------------------------------------
# FE-11: E2E Verification, Rubric Audit & Benchmarks (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_fe11_01_oracle_vs_exact_ilp_consistency(fk_env):
    for seed in (1, 2, 3):
        X, _ = ou.make_gaussian_blobs(n=15, k=3, d=4, seed=seed)
        D = ou.oracle_pairwise_distances(X, metric="euclidean")
        _, ref_opt = ou.oracle_exact_ilp(D, k=3)
        res_ilp = fk_env.oracles.ilp_kmedoids(D, k=3, metric="precomputed")
        assert np.isclose(res_ilp.total_deviation, ref_opt, rtol=1e-9, atol=1e-9)


@pytest.mark.tier1
def test_t1_fe11_02_e2e_cost_accounting_all_solvers(fk_env):
    X, _ = ou.make_gaussian_blobs(n=80, k=4, d=5, seed=902)
    solvers = [
        fk_env.exact.faster_pam(X, k=4, metric="euclidean", random_state=0),
        fk_env.exact.fast_pam1(X, k=4, metric="euclidean", random_state=0),
        fk_env.exact.classic_pam(X, k=4, metric="euclidean", random_state=0),
        fk_env.exact.park_jun(X, k=4, metric="euclidean", random_state=0),
        fk_env.bandit.clara(X, k=4, metric="euclidean", random_state=0),
        fk_env.bandit.clarans(X, k=4, metric="euclidean", random_state=0),
        fk_env.bandit.bandit_pam(X, k=4, metric="euclidean", random_state=0),
    ]
    for res in solvers:
        oracle_cost, _ = ou.oracle_total_deviation(X, res.medoid_indices, metric="euclidean")
        assert np.isclose(res.total_deviation, oracle_cost, rtol=1e-4, atol=1e-6)


@pytest.mark.tier1
def test_t1_fe11_03_benchmark_cli_help(repo_root: Path):
    script = repo_root / "benchmarks" / "run_benchmarks.py"
    assert script.is_file()
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--regimes" in proc.stdout and "--quick" in proc.stdout


@pytest.mark.tier1
def test_t1_fe11_04_benchmark_baselines_configured(repo_root: Path):
    sys.path.insert(0, str(repo_root / "benchmarks"))
    import run_benchmarks  # noqa: E402

    expected = {
        "geobandit_cpu",
        "geobandit_cuda",
        "classic_pam",
        "fast_pam1",
        "faster_pam",
        "park_jun",
        "clara",
        "clarans",
        "bandit_pam",
    }
    assert expected.issubset(set(run_benchmarks.AVAILABLE_METHODS))


@pytest.mark.tier1
def test_t1_fe11_05_all_contracted_modules_importable(fk_env):
    for sub in (
        "types",
        "metrics",
        "backends",
        "backends.gemm_tiled",
        "backends.simd_kernels",
        "exact",
        "oracles",
        "pruning",
        "coreset",
        "snapping",
        "bandit",
        "high_k",
        "router",
    ):
        mod = fk_env.module(sub)
        assert mod is not None
