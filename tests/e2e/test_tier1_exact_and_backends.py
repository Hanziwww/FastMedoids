# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 E2E tests for FE-3 (Exact Engine), FE-4 (Backends), FE-5 (Oracles/Baselines), FE-6 (Metrics/Guardrails)."""

from __future__ import annotations

import numpy as np
import pytest

import oracle_utils as ou


# ---------------------------------------------------------------------------
# FE-3: Exact PAM / FastPAM1 / FasterPAM / Batched-FasterPAM + LAB (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_fe3_01_faster_pam_well_separated_blobs(fk_env, verify_medoid_result):
    X, y_true = ou.make_gaussian_blobs(n=120, k=3, d=4, spread=0.4, separation=10.0, seed=101)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")

    res = fk_env.exact.faster_pam(D, k=3, metric="precomputed", init="lab", random_state=101)
    cost = verify_medoid_result(res, D, k=3, metric="precomputed")
    assert res.converged is True

    # Must pick 1 medoid per true cluster and match oracle Classic PAM
    assert len(np.unique(y_true[res.medoid_indices])) == 3
    _, pam_cost, _ = ou.oracle_classic_pam(D, k=3)
    assert cost <= pam_cost * 1.001 + 1e-9


@pytest.mark.tier1
def test_t1_fe3_02_fast_pam1_matches_classic_pam_trajectory(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=80, k=4, d=5, spread=1.0, separation=5.0, seed=102)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")

    res_classic = fk_env.exact.classic_pam(D, k=4, metric="precomputed", init="build", random_state=0)
    res_fp1 = fk_env.exact.fast_pam1(D, k=4, metric="precomputed", init="build", random_state=0)

    c_classic = verify_medoid_result(res_classic, D, k=4, metric="precomputed")
    c_fp1 = verify_medoid_result(res_fp1, D, k=4, metric="precomputed")

    assert np.isclose(c_fp1, c_classic, rtol=1e-10, atol=1e-10)
    assert set(res_fp1.medoid_indices.tolist()) == set(res_classic.medoid_indices.tolist())
    assert res_fp1.n_iter == res_classic.n_iter
    _, ref_cost, _ = ou.oracle_classic_pam(D, k=4)
    assert c_fp1 <= ref_cost + 1e-9


@pytest.mark.tier1
def test_t1_fe3_03_batched_faster_pam_is_1_swap_local_optimum(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=70, k=4, d=4, spread=1.2, separation=4.0, seed=103)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")

    res = fk_env.exact.faster_pam(
        D, k=4, metric="precomputed", init="lab", batch_size=16, tol=1e-10, max_iter=100, random_state=7
    )
    cost = verify_medoid_result(res, D, k=4, metric="precomputed")
    assert res.converged is True

    # Verify true 1-swap local optimality against all (m, o) swaps
    meds = res.medoid_indices
    med_set = set(meds.tolist())
    for slot in range(4):
        others = np.delete(meds, slot)
        for cand in range(70):
            if cand in med_set:
                continue
            trial = np.append(others, cand)
            trial_cost, _ = ou.oracle_total_deviation(D, trial, metric="precomputed")
            assert trial_cost >= cost - 1e-8


@pytest.mark.tier1
def test_t1_fe3_04_lab_init_vs_random_on_multicluster(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=250, k=5, d=6, spread=0.8, separation=6.0, seed=104)

    res_lab = fk_env.exact.faster_pam(X, k=5, metric="euclidean", init="lab", random_state=42)
    res_rnd = fk_env.exact.faster_pam(X, k=5, metric="euclidean", init="random", random_state=42)

    c_lab = verify_medoid_result(res_lab, X, k=5, metric="euclidean")
    c_rnd = verify_medoid_result(res_rnd, X, k=5, metric="euclidean")
    assert c_lab <= c_rnd * 1.02 + 1e-6
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(5, dtype=np.int64), metric="euclidean")
    assert c_lab < 0.75 * rand_cost


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ["manhattan", "cosine"])
def test_t1_fe3_05_faster_pam_manhattan_and_cosine_feature_input(fk_env, verify_medoid_result, metric: str):
    X, _ = ou.make_gaussian_blobs(n=100, k=4, d=6, spread=0.6, separation=6.0, seed=105)
    res = fk_env.exact.faster_pam(X, k=4, metric=metric, init="lab", random_state=105)
    cost = verify_medoid_result(res, X, k=4, metric=metric, rtol=1e-4, atol=1e-6)
    D = ou.oracle_pairwise_distances(X, metric=metric)
    _, pam_cost, _ = ou.oracle_classic_pam(D, k=4)
    rand_cost, _ = ou.oracle_total_deviation(D, np.arange(4, dtype=np.int64), metric="precomputed")
    assert cost <= pam_cost * 1.05 + 1e-6
    assert cost < 0.5 * rand_cost


# ---------------------------------------------------------------------------
# FE-4: Matrix-Free Tiled Mean-Centered GEMM & SIMD/CUDA Kernels (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean"])
def test_t1_fe4_01_tiled_pairwise_cpu_l2_and_sqeuclidean(fk_env, metric: str):
    rng = np.random.default_rng(201)
    X_a = rng.normal(0.0, 2.5, size=(80, 12))
    X_b = rng.normal(1.0, 2.5, size=(60, 12))

    got = fk_env.backends.tiled_pairwise_distances(X_a, X_b, metric=metric, device="cpu", center=True)
    ref = ou.oracle_pairwise_distances(X_a, X_b, metric=metric)

    assert got.shape == (80, 60)
    assert np.all(got >= -1e-6)
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.tier1
def test_t1_fe4_02_tiled_pairwise_cpu_cosine(fk_env):
    rng = np.random.default_rng(202)
    X_a = rng.normal(0.0, 1.0, size=(75, 16))
    X_b = rng.normal(0.0, 1.0, size=(50, 16))

    got = fk_env.backends.tiled_pairwise_distances(X_a, X_b, metric="cosine", device="cpu", center=True)
    ref = ou.oracle_pairwise_distances(X_a, X_b, metric="cosine")

    assert got.shape == (75, 50)
    assert np.all(got >= -1e-6)
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-5)


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ["manhattan", "chebyshev"])
def test_t1_fe4_03_tiled_pairwise_cpu_manhattan_and_chebyshev(fk_env, metric: str):
    rng = np.random.default_rng(203)
    X_a = rng.normal(0.0, 3.0, size=(90, 10))
    X_b = rng.normal(0.0, 3.0, size=(70, 10))

    got = fk_env.backends.tiled_pairwise_distances(X_a, X_b, metric=metric, device="cpu")
    ref = ou.oracle_pairwise_distances(X_a, X_b, metric=metric)

    assert got.shape == (90, 70)
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-5)


@pytest.mark.tier1
@pytest.mark.cuda
def test_t1_fe4_04_tiled_pairwise_cuda_non_tile_shapes(fk_env, cuda_available):
    assert cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    rng = np.random.default_rng(204)
    X_a = rng.normal(0.0, 2.0, size=(137, 67))
    X_b = rng.normal(0.5, 2.0, size=(211, 67))

    got = fk_env.backends.tiled_pairwise_distances(X_a, X_b, metric="euclidean", device="cuda", center=True)
    ref = ou.oracle_pairwise_distances(X_a, X_b, metric="euclidean")

    assert got.shape == (137, 211)
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "cosine"])
def test_t1_fe4_05_tiled_pairwise_auto_matches_cpu(fk_env, metric: str):
    rng = np.random.default_rng(205)
    X_a = rng.normal(0.0, 1.5, size=(64, 24))
    X_b = rng.normal(0.0, 1.5, size=(48, 24))

    d_cpu = fk_env.backends.tiled_pairwise_distances(X_a, X_b, metric=metric, device="cpu", center=True)
    d_auto = fk_env.backends.tiled_pairwise_distances(X_a, X_b, metric=metric, device="auto", center=True)
    assert np.allclose(d_auto, d_cpu, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# FE-5: Exact Small-n Verifiers & Classical Baselines (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_fe5_01_highs_ilp_exact_euclidean(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=14, k=3, d=4, spread=1.2, separation=3.0, seed=301)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")

    _, bf_cost = ou.oracle_exact_bruteforce(D, k=3)
    res_ilp = fk_env.oracles.ilp_kmedoids(D, k=3, metric="precomputed")
    ilp_cost = verify_medoid_result(res_ilp, D, k=3, metric="precomputed")
    assert np.isclose(ilp_cost, bf_cost, rtol=1e-9, atol=1e-9)


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ["sqeuclidean", "cosine"])
def test_t1_fe5_02_highs_ilp_exact_nonmetric(fk_env, verify_medoid_result, metric: str):
    X, _ = ou.make_gaussian_blobs(n=14, k=3, d=5, spread=1.0, separation=3.0, seed=302)
    D = ou.oracle_pairwise_distances(X, metric=metric)

    _, bf_cost = ou.oracle_exact_bruteforce(D, k=3)
    res_ilp = fk_env.oracles.ilp_kmedoids(D, k=3, metric="precomputed")
    ilp_cost = verify_medoid_result(res_ilp, D, k=3, metric="precomputed")
    assert np.isclose(ilp_cost, bf_cost, rtol=1e-9, atol=1e-9)


@pytest.mark.tier1
def test_t1_fe5_03_lagrangian_dual_lower_bound_valid(fk_env):
    X, _ = ou.make_gaussian_blobs(n=24, k=4, d=5, spread=1.2, separation=3.5, seed=303)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")

    _, ilp_opt = ou.oracle_exact_ilp(D, k=4)
    dual_lb = fk_env.oracles.lagrangian_dual_lower_bound(D, k=4, metric="precomputed")

    assert np.isfinite(dual_lb) and dual_lb > 0.0
    assert dual_lb <= ilp_opt + 1e-7
    assert (ilp_opt - dual_lb) <= 0.25 * ilp_opt


@pytest.mark.tier1
def test_t1_fe5_04_classic_pam_matches_standalone_oracle(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=50, k=4, d=5, spread=1.0, separation=4.0, seed=304)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")

    _, ref_cost, _ = ou.oracle_classic_pam(D, k=4)
    res = fk_env.exact.classic_pam(D, k=4, metric="precomputed", init="build")
    got_cost = verify_medoid_result(res, D, k=4, metric="precomputed")
    assert np.isclose(got_cost, ref_cost, rtol=1e-9, atol=1e-9)


@pytest.mark.tier1
def test_t1_fe5_05_park_jun_recovers_blobs(fk_env, verify_medoid_result):
    X, y_true = ou.make_gaussian_blobs(n=100, k=3, d=4, spread=0.4, separation=10.0, seed=305)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")

    res = fk_env.exact.park_jun(D, k=3, metric="precomputed")
    cost = verify_medoid_result(res, D, k=3, metric="precomputed")
    assert len(np.unique(y_true[res.medoid_indices])) == 3
    rand_cost, _ = ou.oracle_total_deviation(D, np.arange(3, dtype=np.int64), metric="precomputed")
    assert cost < 0.75 * rand_cost


# ---------------------------------------------------------------------------
# FE-6: Edge-Case & Numerical Guardrails / Types & Metrics (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_fe6_01_is_metric_dissimilarity_registry(fk_env):
    fn = fk_env.metrics.is_metric_dissimilarity
    assert fn("euclidean") is True
    assert fn("manhattan") is True
    assert fn("chebyshev") is True
    assert fn("sqeuclidean") is False
    assert fn("cosine") is False
    assert fn("precomputed") is False


@pytest.mark.tier1
def test_t1_fe6_02_precomputed_metric_certification_succeeds(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=40, k=3, d=4, seed=402)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")

    est = fk_env.GeoBanditMedoids(
        n_clusters=3, metric="precomputed", is_metric=True, random_state=402
    ).fit(D)
    cost = verify_medoid_result(est.result_, D, k=3, metric="precomputed")
    assert np.isclose(est.inertia_, est.result_.total_deviation, rtol=1e-9, atol=1e-9)
    _, pam_cost, _ = ou.oracle_classic_pam(D, k=3)
    rand_cost, _ = ou.oracle_total_deviation(D, np.arange(3, dtype=np.int64), metric="precomputed")
    assert cost <= pam_cost * 1.05 + 1e-6
    assert cost < 0.75 * rand_cost


@pytest.mark.tier1
def test_t1_fe6_03_medoid_result_invariants(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=90, k=4, d=5, seed=403)
    res = fk_env.exact.faster_pam(X, k=4, metric="euclidean", random_state=403)
    cost = verify_medoid_result(res, X, k=4, metric="euclidean")
    assert res.medoid_indices.dtype == np.int64
    assert res.labels.dtype == np.int64
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    _, pam_cost, _ = ou.oracle_classic_pam(D, k=4)
    rand_cost, _ = ou.oracle_total_deviation(D, np.arange(4, dtype=np.int64), metric="precomputed")
    assert cost <= pam_cost * 1.05 + 1e-6
    assert cost < 0.75 * rand_cost


@pytest.mark.tier1
def test_t1_fe6_04_deterministic_reproducibility(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=150, k=5, d=6, seed=404)
    est1 = fk_env.GeoBanditMedoids(n_clusters=5, metric="euclidean", random_state=123).fit(X)
    est2 = fk_env.GeoBanditMedoids(n_clusters=5, metric="euclidean", random_state=123).fit(X)
    cost = verify_medoid_result(est1.result_, X, k=5, metric="euclidean")
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(5, dtype=np.int64), metric="euclidean")
    assert cost < 0.75 * rand_cost
    assert np.array_equal(est1.medoid_indices_, est2.medoid_indices_)
    assert np.array_equal(est1.labels_, est2.labels_)
    assert est1.inertia_ == est2.inertia_


@pytest.mark.tier1
def test_t1_fe6_05_types_module_contracts(fk_env):
    types_mod = fk_env.types
    assert hasattr(types_mod, "MetricName")
    assert hasattr(types_mod, "MetricSpec")
    assert hasattr(types_mod, "RegimeConfig")
    assert hasattr(types_mod, "MedoidResult")

    cfg = types_mod.RegimeConfig()
    assert cfg is not None
    spec = types_mod.MetricSpec(name="euclidean", is_metric=True)
    assert spec.name == "euclidean" and spec.is_metric is True
