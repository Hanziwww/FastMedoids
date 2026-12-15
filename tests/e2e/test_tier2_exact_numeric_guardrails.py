# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 2 E2E tests (Boundary, Numerical Guardrails & Adversarial) for FE-1..FE-6."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import oracle_utils as ou


def _read_doc(docs_dir: Path, filename: str) -> str:
    path = docs_dir / filename
    assert path.is_file(), f"Missing doc: {path}"
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# FE-1: Adversarial & Consistency Rubric Checks (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_fe1_01_adversarial_failure_modes_documented(docs_dir: Path):
    text = _read_doc(docs_dir, "MATHEMATICAL_STRATEGIES.md").lower()
    assert "outlier" in text and "clara" in text
    assert "cancellation" in text or "catastrophic" in text
    assert "triangle" in text and "trimed" in text
    assert "weiszfeld" in text
    assert "tie" in text or "ring" in text


@pytest.mark.tier2
def test_t2_fe1_02_pam_vs_fastpam1_complexity_distinction(docs_dir: Path):
    text = _read_doc(docs_dir, "MATHEMATICAL_STRATEGIES.md").lower()
    assert "fastpam1" in text and "fasterpam" in text
    assert "o(k(n" in text or "o(n^2 k)" in text or "o(n^2k)" in text or "k(n-k)" in text


@pytest.mark.tier2
def test_t2_fe1_03_nonmetric_spaces_explicitly_analyzed(docs_dir: Path):
    text = _read_doc(docs_dir, "MATHEMATICAL_STRATEGIES.md").lower()
    assert "sqeuclidean" in text or "squared euclidean" in text
    assert "cosine" in text
    assert "non-metric" in text or "nonmetric" in text or "triangle inequality" in text


@pytest.mark.tier2
def test_t2_fe1_04_coreset_sample_complexity_bounds(docs_dir: Path):
    text = _read_doc(docs_dir, "MATHEMATICAL_STRATEGIES.md").lower()
    assert "sensitivity" in text
    assert "epsilon" in text or "\\epsilon" in text or "eps" in text


@pytest.mark.tier2
def test_t2_fe1_05_bandit_concentration_and_ties(docs_dir: Path):
    text = _read_doc(docs_dir, "MATHEMATICAL_STRATEGIES.md").lower()
    assert "bernstein" in text or "hoeffding" in text
    assert "virtual" in text or "tie" in text


# ---------------------------------------------------------------------------
# FE-2: Design Plan Edge-Case & Trade-Off Checks (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_fe2_01_design_plan_regime_thresholds(docs_dir: Path):
    text = _read_doc(docs_dir, "DESIGN_PLAN.md").lower()
    assert "sqrt" in text or "\\sqrt{n}" in text
    assert "250" in text


@pytest.mark.tier2
def test_t2_fe2_02_design_plan_device_fallback_contract(docs_dir: Path):
    text = _read_doc(docs_dir, "DESIGN_PLAN.md").lower()
    assert "cuda" in text and "cpu" in text
    assert "fallback" in text or "auto" in text


@pytest.mark.tier2
def test_t2_fe2_03_design_plan_asymmetric_and_weighted_semantics(docs_dir: Path):
    text = _read_doc(docs_dir, "DESIGN_PLAN.md").lower()
    assert "asymmetric" in text
    assert "weight" in text


@pytest.mark.tier2
def test_t2_fe2_04_design_plan_weiszfeld_singularity(docs_dir: Path):
    text = _read_doc(docs_dir, "DESIGN_PLAN.md").lower()
    assert "weiszfeld" in text
    assert "duplicate" in text or "zero" in text or "vardi" in text


@pytest.mark.tier2
def test_t2_fe2_05_design_plan_tradeoff_and_failure_regimes(docs_dir: Path):
    text = _read_doc(docs_dir, "DESIGN_PLAN.md").lower()
    assert "trade-off" in text or "tradeoff" in text
    assert "coreset" in text and "bandit" in text


# ---------------------------------------------------------------------------
# FE-3: Exact PAM / FastPAM1 / FasterPAM Boundary & Weighted Tests (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_fe3_01_boundary_k_eq_1(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=40, k=3, d=4, spread=1.2, seed=1101)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    ref_idx, ref_cost = ou.oracle_exact_1medoid(D)

    for fn in (fk_env.exact.faster_pam, fk_env.exact.fast_pam1):
        res = fn(D, k=1, metric="precomputed")
        cost = verify_medoid_result(res, D, k=1, metric="precomputed")
        assert res.medoid_indices.tolist() == [ref_idx]
        assert np.all(res.labels == 0)
        assert np.isclose(cost, ref_cost, atol=1e-10)


@pytest.mark.tier2
def test_t2_fe3_02_boundary_k_eq_n(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=20, k=4, d=4, seed=1102)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")

    for fn in (fk_env.exact.faster_pam, fk_env.exact.fast_pam1):
        res = fn(D, k=20, metric="precomputed")
        cost = verify_medoid_result(res, D, k=20, metric="precomputed")
        assert np.array_equal(np.sort(res.medoid_indices), np.arange(20))
        assert cost <= 1e-12


@pytest.mark.tier2
def test_t2_fe3_03_boundary_k_eq_n_minus_1(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=18, k=4, d=4, spread=1.0, seed=1103)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    _, bf_cost = ou.oracle_exact_bruteforce(D, k=17)

    for fn in (fk_env.exact.faster_pam, fk_env.exact.fast_pam1):
        res = fn(D, k=17, metric="precomputed")
        cost = verify_medoid_result(res, D, k=17, metric="precomputed")
        assert np.isclose(cost, bf_cost, rtol=1e-10, atol=1e-10)


@pytest.mark.tier2
def test_t2_fe3_04_asymmetric_dissimilarity_matrix(fk_env, verify_medoid_result):
    D = ou.make_asymmetric_dissimilarity(n=25, seed=1104)
    _, pam_cost, _ = ou.oracle_classic_pam(D, k=3)
    _, ilp_cost = ou.oracle_exact_ilp(D, k=3)

    res_fp1 = fk_env.exact.fast_pam1(D, k=3, metric="precomputed", init="build")
    res_faster = fk_env.exact.faster_pam(D, k=3, metric="precomputed", init="lab", random_state=1104)

    c_fp1 = verify_medoid_result(res_fp1, D, k=3, metric="precomputed")
    c_faster = verify_medoid_result(res_faster, D, k=3, metric="precomputed")

    assert np.isclose(c_fp1, pam_cost, rtol=1e-9, atol=1e-9)
    assert c_faster >= ilp_cost - 1e-9
    assert c_faster <= pam_cost * 1.05 + 1e-8


@pytest.mark.tier2
def test_t2_fe3_05_weighted_points_scaling_and_heavy_pull(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=60, k=3, d=4, spread=0.8, separation=6.0, seed=1105)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    w = np.ones(60, dtype=np.float64)
    w[0] = 1000.0
    w[-5:] = 0.0  # zero-weight points

    res1 = fk_env.exact.faster_pam(D, k=3, metric="precomputed", weights=w, random_state=0)
    res2 = fk_env.exact.faster_pam(D, k=3, metric="precomputed", weights=7.5 * w, random_state=0)

    c1 = verify_medoid_result(res1, D, k=3, metric="precomputed", sample_weight=w)
    c2 = verify_medoid_result(res2, D, k=3, metric="precomputed", sample_weight=7.5 * w)

    # Heavy point 0 must be chosen as a medoid and match oracle PAM quality
    assert 0 in set(res1.medoid_indices.tolist())
    assert np.isclose(c2, 7.5 * c1, rtol=1e-8, atol=1e-8)
    _, pam_cost, _ = ou.oracle_classic_pam(D, k=3, sample_weight=w)
    assert c1 <= pam_cost * 1.05 + 1e-6


# ---------------------------------------------------------------------------
# FE-4: Numerical Guardrails for Tiled GEMM & CUDA/SIMD Kernels (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_fe4_01_mean_offset_1e5_catastrophic_cancellation_cpu(fk_env):
    X, _ = ou.make_offset_data(n=120, k=4, d=16, offset=1e5, spread=0.5, separation=3.0, seed=1201)
    ref = ou.oracle_pairwise_distances(X, metric="euclidean")

    # Confirm naive uncentered f32 norm-dot-product actually loses precision on this data
    X32 = X.astype(np.float32)
    sq_naive = np.sum(X32 ** 2, axis=1, keepdims=True) + np.sum(X32 ** 2, axis=1) - 2.0 * (X32 @ X32.T)
    naive_l2 = np.sqrt(np.maximum(sq_naive, 0.0))
    assert np.max(np.abs(naive_l2 - ref)) > 0.1, "Test data did not trigger naive f32 cancellation"

    got = fk_env.backends.tiled_pairwise_distances(X, X, metric="euclidean", device="cpu", center=True)
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-3)


@pytest.mark.tier2
@pytest.mark.cuda
def test_t2_fe4_02_extreme_offset_1e6_cuda(fk_env, cuda_available):
    assert cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    X, _ = ou.make_offset_data(n=100, k=3, d=32, offset=1e6, spread=0.5, separation=4.0, seed=1202)
    ref = ou.oracle_pairwise_distances(X, metric="euclidean")

    got = fk_env.backends.tiled_pairwise_distances(X, X, metric="euclidean", device="cuda", center=True)
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-2)


@pytest.mark.tier2
def test_t2_fe4_03_cosine_zero_norm_vectors(fk_env):
    X_a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float64)
    X_b = np.array([[0.0, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float64)

    got = fk_env.backends.tiled_pairwise_distances(X_a, X_b, metric="cosine", device="cpu", center=True)
    assert got.shape == (3, 2)
    assert np.all(np.isfinite(got))
    assert np.all(got >= 0.0)
    assert np.isclose(got[2, 1], 0.0, atol=1e-6)


@pytest.mark.tier2
def test_t2_fe4_04_singleton_and_non_contiguous_slices(fk_env):
    rng = np.random.default_rng(1204)
    full = rng.normal(0.0, 2.0, size=(60, 10))
    X_slice = full[::2, ::2]  # non-contiguous (30, 5)
    X_single = full[:1, ::2]  # (1, 5)
    X_1d_feat = full[:25, :1]  # (25, 1)

    for metric in ("euclidean", "manhattan", "chebyshev"):
        got1 = fk_env.backends.tiled_pairwise_distances(X_single, X_slice, metric=metric, device="cpu")
        ref1 = ou.oracle_pairwise_distances(X_single, X_slice, metric=metric)
        assert np.allclose(got1, ref1, rtol=1e-4, atol=1e-4)

        got2 = fk_env.backends.tiled_pairwise_distances(X_1d_feat, X_1d_feat, metric=metric, device="cpu")
        ref2 = ou.oracle_pairwise_distances(X_1d_feat, X_1d_feat, metric=metric)
        assert np.allclose(got2, ref2, rtol=1e-4, atol=1e-4)


@pytest.mark.tier2
def test_t2_fe4_05_invalid_shapes_nan_and_unknown_metric(fk_env):
    A = np.ones((10, 4))
    B = np.ones((10, 5))
    with pytest.raises(ValueError):
        fk_env.backends.tiled_pairwise_distances(A, B, metric="euclidean")

    A_nan = A.copy()
    A_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        fk_env.backends.tiled_pairwise_distances(A_nan, A, metric="euclidean")

    with pytest.raises(ValueError):
        fk_env.backends.tiled_pairwise_distances(A, A, metric="minkowski_unknown")


# ---------------------------------------------------------------------------
# FE-5: Exact Oracles & Classical Baseline Edge Cases (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_fe5_01_highs_ilp_weighted_asymmetric(fk_env, verify_medoid_result):
    D = ou.make_asymmetric_dissimilarity(n=14, seed=1301)
    rng = np.random.default_rng(1301)
    w = rng.uniform(0.5, 4.0, size=14)

    _, bf_cost = ou.oracle_exact_bruteforce(D, k=3, sample_weight=w)
    res = fk_env.oracles.ilp_kmedoids(D, k=3, metric="precomputed", weights=w)
    got_cost = verify_medoid_result(res, D, k=3, metric="precomputed", sample_weight=w)
    assert np.isclose(got_cost, bf_cost, rtol=1e-9, atol=1e-9)


@pytest.mark.tier2
@pytest.mark.parametrize("k", [1, 11, 12])
def test_t2_fe5_02_highs_ilp_boundaries(fk_env, verify_medoid_result, k: int):
    X, _ = ou.make_gaussian_blobs(n=12, k=3, d=4, seed=1302)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    _, bf_cost = ou.oracle_exact_bruteforce(D, k=k)

    res = fk_env.oracles.ilp_kmedoids(D, k=k, metric="precomputed")
    got_cost = verify_medoid_result(res, D, k=k, metric="precomputed")
    assert np.isclose(got_cost, bf_cost, rtol=1e-9, atol=1e-9)


@pytest.mark.tier2
def test_t2_fe5_03_lagrangian_dual_degenerate_symmetric_ring(fk_env):
    X = ou.make_symmetric_ring(n=20, radius=10.0, noise=0.0, d=2, seed=1303)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    _, ilp_opt = ou.oracle_exact_ilp(D, k=4)
    lb = fk_env.oracles.lagrangian_dual_lower_bound(D, k=4, metric="precomputed")
    assert lb <= ilp_opt + 1e-7


@pytest.mark.tier2
def test_t2_fe5_04_classic_pam_and_park_jun_all_duplicates(fk_env, verify_medoid_result):
    X = np.tile(np.array([[1.5, -2.0, 3.0]]), (15, 1))
    D = ou.oracle_pairwise_distances(X, metric="euclidean")

    for fn in (fk_env.exact.classic_pam, fk_env.exact.park_jun):
        res = fn(D, k=4, metric="precomputed")
        cost = verify_medoid_result(res, D, k=4, metric="precomputed")
        assert len(np.unique(res.medoid_indices)) == 4
        assert cost <= 1e-12


@pytest.mark.tier2
def test_t2_fe5_05_oracles_reject_invalid_inputs(fk_env):
    D = np.zeros((6, 6), dtype=np.float64)
    with pytest.raises(ValueError):
        fk_env.oracles.ilp_kmedoids(D, k=0, metric="precomputed")
    with pytest.raises(ValueError):
        fk_env.oracles.ilp_kmedoids(D, k=7, metric="precomputed")

    D_neg = D.copy()
    D_neg[0, 1] = -1.0
    with pytest.raises(ValueError):
        fk_env.oracles.ilp_kmedoids(D_neg, k=2, metric="precomputed")

    D_nan = D.copy()
    D_nan[2, 3] = np.nan
    with pytest.raises(ValueError):
        fk_env.oracles.lagrangian_dual_lower_bound(D_nan, k=2, metric="precomputed")


# ---------------------------------------------------------------------------
# FE-6: Validation & Numerical Guardrails (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_fe6_01_reject_empty_and_bad_dimension_arrays(fk_env):
    Geo = fk_env.GeoBanditMedoids
    with pytest.raises(ValueError):
        Geo(n_clusters=1).fit(np.empty((0, 4)))
    with pytest.raises(ValueError):
        Geo(n_clusters=1).fit(np.empty((5, 0)))
    with pytest.raises(ValueError):
        Geo(n_clusters=1).fit(np.ones(10))
    with pytest.raises(ValueError):
        Geo(n_clusters=1).fit(np.ones((4, 3, 2)))
    with pytest.raises(ValueError):
        Geo(n_clusters=2, metric="precomputed").fit(np.zeros((5, 4)))


@pytest.mark.tier2
@pytest.mark.parametrize("bad_k", [0, -2, 11])
def test_t2_fe6_02_reject_invalid_k(fk_env, bad_k: int):
    X, _ = ou.make_gaussian_blobs(n=10, k=2, d=3, seed=1402)
    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=bad_k).fit(X)
    with pytest.raises(ValueError):
        fk_env.exact.faster_pam(X, k=bad_k, metric="euclidean")


@pytest.mark.tier2
def test_t2_fe6_03_reject_nan_and_inf_everywhere(fk_env):
    X, _ = ou.make_gaussian_blobs(n=20, k=3, d=4, seed=1403)
    X_nan = X.copy()
    X_nan[3, 1] = np.nan
    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3).fit(X_nan)

    X_inf = X.copy()
    X_inf[0, 0] = np.inf
    with pytest.raises(ValueError):
        fk_env.exact.faster_pam(X_inf, k=3, metric="euclidean")

    w_nan = np.ones(20)
    w_nan[5] = np.nan
    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3).fit(X, sample_weight=w_nan)


@pytest.mark.tier2
def test_t2_fe6_04_reject_negative_weights_zero_sum_and_negative_D(fk_env):
    X, _ = ou.make_gaussian_blobs(n=20, k=3, d=4, seed=1404)
    w_neg = np.ones(20)
    w_neg[2] = -0.1
    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3).fit(X, sample_weight=w_neg)

    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3).fit(X, sample_weight=np.zeros(20))

    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    D[1, 2] = -1e-2
    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3, metric="precomputed").fit(D)


@pytest.mark.tier2
def test_t2_fe6_05_unknown_metric_and_triangle_inequality_violation(fk_env, verify_medoid_result):
    assert fk_env.metrics.is_metric_dissimilarity("precomputed") is False
    with pytest.raises(ValueError):
        fk_env.metrics.is_metric_dissimilarity("hamming_invalid")

    X, _ = ou.make_gaussian_blobs(n=20, k=3, d=4, seed=1405)
    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3, metric="hamming_invalid").fit(X)

    # Construct a matrix violating triangle inequality: D[0,2] = 10 > D[0,1] + D[1,2] = 1 + 1
    D_bad = np.array([[0.0, 1.0, 10.0], [1.0, 0.0, 1.0], [10.0, 1.0, 0.0]])
    # GeoBanditMedoids with is_metric=False bypasses trimed and solves non-metric D_bad safely
    est_bad = fk_env.GeoBanditMedoids(
        n_clusters=2, metric="precomputed", is_metric=False, random_state=1405
    ).fit(D_bad)
    cost_bad = verify_medoid_result(est_bad.result_, D_bad, k=2, metric="precomputed")
    assert np.isclose(cost_bad, 1.0, atol=1e-9)

    with pytest.raises(ValueError):
        fk_env.pruning.trimed_1medoid(D_bad, metric="precomputed", is_metric=False)
