# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Milestone M2: types, metrics, tiled GEMM/SIMD backends, exact PAM, and oracles."""

from __future__ import annotations

import itertools
import math
import tracemalloc

import numpy as np
import pytest
from scipy.spatial.distance import cdist

import fast_kmedoids
from fast_kmedoids import metrics, types
from fastmedoid._v2_legacy import backends, exact, oracles


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _bruteforce_kmedoids(D: np.ndarray, k: int, w: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    n = D.shape[0]
    wt = np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    best_cost = math.inf
    best_combo = None
    for combo in itertools.combinations(range(n), k):
        cost = float(np.sum(wt * np.min(D[:, combo], axis=1)))
        if cost < best_cost:
            best_cost = cost
            best_combo = combo
    assert best_combo is not None
    return np.array(best_combo, dtype=np.int64), best_cost


def _assert_1swap_local_optimum(
    D: np.ndarray, res: types.MedoidResult, w: np.ndarray | None = None, tol: float = 1e-9
) -> None:
    n = D.shape[0]
    k = len(res.medoid_indices)
    wt = np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    meds = res.medoid_indices
    med_set = set(meds.tolist())
    td = res.total_deviation
    thresh = -tol * max(1.0, td)
    for slot in range(k):
        others = np.delete(meds, slot)
        for cand in range(n):
            if cand in med_set:
                continue
            trial = np.append(others, cand)
            trial_td = float(np.sum(wt * np.min(D[:, trial], axis=1)))
            assert (trial_td - td) >= thresh - 1e-12


# ---------------------------------------------------------------------------
# FE-6: Types, Metric Registry, Certification & Validation Guardrails
# ---------------------------------------------------------------------------


def test_types_and_top_level_exports():
    assert hasattr(types, "MetricName")
    cfg = types.RegimeConfig()
    assert cfg.regime1_max_n == 25_000
    assert cfg.batch_size == 64
    spec = types.MetricSpec(name="euclidean", is_metric=True)
    assert spec.name == "euclidean" and spec.is_metric is True
    assert fast_kmedoids.is_metric_dissimilarity("euclidean") is True

    # M3/M4 lazy attributes raise AttributeError cleanly if absent rather than breaking M2 import
    with pytest.raises(AttributeError):
        _ = fast_kmedoids.nonexistent_symbol_xyz


def test_metric_registry_and_certification_spot_checks():
    assert metrics.is_metric_dissimilarity("euclidean") is True
    assert metrics.is_metric_dissimilarity("manhattan") is True
    assert metrics.is_metric_dissimilarity("chebyshev") is True
    assert metrics.is_metric_dissimilarity("sqeuclidean") is False
    assert metrics.is_metric_dissimilarity("cosine") is False
    assert metrics.is_metric_dissimilarity("precomputed") is False

    with pytest.raises(ValueError):
        metrics.is_metric_dissimilarity("hamming_invalid")

    # Cannot force is_metric=True on non-metrics
    with pytest.raises(ValueError):
        metrics.validate_metric_certification("sqeuclidean", True)
    with pytest.raises(ValueError):
        metrics.validate_metric_certification("cosine", True)

    # Triangle inequality violation in precomputed D
    D_bad = np.array([[0.0, 1.0, 10.0], [1.0, 0.0, 1.0], [10.0, 1.0, 0.0]])
    assert metrics.validate_metric_certification("precomputed", False, D=D_bad) is False
    with pytest.raises(ValueError):
        metrics.validate_metric_certification("precomputed", True, D=D_bad)

    # Asymmetric precomputed D cannot be certified metric
    D_asym = np.array([[0.0, 1.0], [3.0, 0.0]])
    with pytest.raises(ValueError):
        metrics.validate_metric_certification("precomputed", True, D=D_asym)

    # Non-zero diagonal cannot be certified metric
    D_diag = np.array([[0.5, 1.0], [1.0, 0.5]])
    with pytest.raises(ValueError):
        metrics.validate_metric_certification("precomputed", True, D=D_diag)

    # Valid metric D passes certification (both n <= 40 exact and n > 40 spot-check)
    rng = np.random.default_rng(7)
    X_small = rng.normal(size=(15, 3))
    D_small = cdist(X_small, X_small, metric="euclidean")
    assert metrics.validate_metric_certification("precomputed", True, D=D_small) is True

    X_large = rng.normal(size=(50, 3))
    D_large = cdist(X_large, X_large, metric="euclidean")
    assert metrics.validate_metric_certification("precomputed", True, D=D_large) is True
    D_large_bad = D_large.copy()
    D_large_bad[0, 1] = D_large_bad[1, 0] = 1e6
    with pytest.raises(ValueError):
        metrics.validate_metric_certification("precomputed", True, D=D_large_bad, max_spot_checks=5000)


def test_input_validation_guardrails():
    with pytest.raises(ValueError):
        metrics.validate_features(np.empty((0, 3)))
    with pytest.raises(ValueError):
        metrics.validate_features(np.empty((3, 0)))
    with pytest.raises(ValueError):
        metrics.validate_features(np.ones(5))
    with pytest.raises(ValueError):
        metrics.validate_features(np.ones((2, 2, 2)))
    with pytest.raises(ValueError):
        X_nan = np.ones((4, 2))
        X_nan[1, 1] = np.nan
        metrics.validate_features(X_nan)

    with pytest.raises(ValueError):
        metrics.validate_dissimilarity_matrix(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        D_neg = np.zeros((3, 3))
        D_neg[0, 1] = -0.05
        metrics.validate_dissimilarity_matrix(D_neg)

    with pytest.raises(ValueError):
        metrics.validate_weights(np.array([-0.1, 1.0, 1.0]), 3)
    with pytest.raises(ValueError):
        metrics.validate_weights(np.zeros(3), 3)
    with pytest.raises(ValueError):
        metrics.validate_weights(np.array([1.0, np.inf, 1.0]), 3)

    for bad_k in (0, -1, 5, True, 2.5):
        with pytest.raises(ValueError):
            metrics.validate_k(bad_k, 4)

    for bad_rng in (True, False, np.bool_(True), 1.5, "seed"):
        with pytest.raises(ValueError):
            metrics.validate_rng(bad_rng)


def test_deduplicate_weighted_rows_signed_zero_and_order():
    X = np.array(
        [
            [1.0, -0.0],
            [2.0, 3.0],
            [1.0, 0.0],
            [2.0, 3.0],
            [-1.0, 0.0],
        ],
        dtype=np.float64,
    )
    w = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    X_u, w_u, first_idx, inverse = metrics.deduplicate_weighted_rows(X, w)
    assert first_idx.tolist() == [0, 1, 4]
    assert np.allclose(w_u, [4.0, 6.0, 5.0])
    assert X_u.shape == (3, 2)
    assert inverse.tolist() == [0, 1, 0, 1, 2]


# ---------------------------------------------------------------------------
# FE-4: Tiled GEMM (CPU & CUDA) & SIMD Kernels
# ---------------------------------------------------------------------------


def test_offset_1e5_catastrophic_cancellation_f32_vs_f64():
    rng = np.random.default_rng(42)
    X = 1e5 + rng.normal(0.0, 0.5, size=(80, 16))
    ref = cdist(X, X, metric="euclidean")

    # Uncentered f32 explicitly fails catastrophically
    d_uncentered_f32 = backends.tiled_pairwise_distances(
        X, X, metric="euclidean", device="cpu", center=False, dtype=np.float32
    )
    assert np.max(np.abs(d_uncentered_f32 - ref)) > 0.1

    # Mean-centered f32 matches f64 reference accurately
    d_centered_f32 = backends.tiled_pairwise_distances(
        X, X, metric="euclidean", device="cpu", center=True, dtype=np.float32
    )
    assert np.allclose(d_centered_f32, ref, rtol=1e-4, atol=1e-4)

    # Default CPU f64 matches cdist to ~1e-8
    d_default = backends.tiled_pairwise_distances(X, X, metric="euclidean", device="cpu", center=True)
    assert np.allclose(d_default, ref, rtol=1e-7, atol=1e-7)


def test_extreme_outlier_condition_ratio_promotes_f32():
    rng = np.random.default_rng(123)
    X = rng.normal(0.0, 1.0, size=(50, 12)).astype(np.float32)
    X[0] = np.float32(1e6)  # dynamic range > 1e4
    ref = cdist(X.astype(np.float64), X.astype(np.float64), metric="euclidean")

    got = backends.tiled_pairwise_distances(X, X, metric="euclidean", device="cpu", center=True)
    assert np.allclose(got, ref, rtol=1e-6, atol=1e-5)


def test_cosine_non_centering_and_zero_norm_safety():
    X_a = np.array(
        [
            [0.0, 0.0, 0.0],
            [1e160, 0.0, 0.0],
            [0.0, 1e-12, 0.0],
            [0.0, 1e-160, 0.0],  # below 1e-15 zero-norm threshold -> treated as zero
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    X_b = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
        ],
        dtype=np.float64,
    )

    d_center_true = backends.tiled_pairwise_distances(X_a, X_b, metric="cosine", device="cpu", center=True)
    d_center_false = backends.tiled_pairwise_distances(X_a, X_b, metric="cosine", device="cpu", center=False)
    assert np.allclose(d_center_true, d_center_false, atol=1e-14)
    assert np.all(np.isfinite(d_center_true))
    assert d_center_true[0, 0] == 0.0
    assert d_center_true[0, 1] == 1.0
    assert d_center_true[1, 0] == 1.0
    assert np.isclose(d_center_true[1, 1], 0.0, atol=1e-12)
    assert np.isclose(d_center_true[2, 2], 0.0, atol=1e-12)
    assert d_center_true[3, 0] == 0.0
    assert d_center_true[3, 2] == 1.0
    assert np.isclose(d_center_true[4, 1], 1.0 - 1.0 / math.sqrt(2.0), atol=1e-12)


def test_simd_numba_vs_numpy_and_cdist_parity():
    rng = np.random.default_rng(77)
    for d in (1, 7, 64):
        full_a = rng.normal(size=(40, max(d * 2, 2)))
        full_b = rng.normal(size=(25, max(d * 2, 2)))
        X_a = full_a[::2, :d]  # non-contiguous
        X_b = full_b[:, :d]
        X_single = full_a[:1, :d]

        for metric, cdist_name in (("manhattan", "cityblock"), ("chebyshev", "chebyshev"), ("euclidean", "euclidean")):
            got_nb = backends.simd_pairwise_distances(X_a, X_b, metric=metric, use_numba=True)
            got_np = backends.simd_pairwise_distances(X_a, X_b, metric=metric, use_numba=False)
            ref = cdist(X_a, X_b, metric=cdist_name)
            assert np.allclose(got_nb, ref, rtol=1e-12, atol=1e-12)
            assert np.allclose(got_np, ref, rtol=1e-12, atol=1e-12)

            got_s = backends.simd_pairwise_distances(X_single, X_b, metric=metric, use_numba=True)
            ref_s = cdist(X_single, X_b, metric=cdist_name)
            assert np.allclose(got_s, ref_s, rtol=1e-12, atol=1e-12)


@pytest.mark.cuda
def test_cuda_vs_cpu_parity_and_tf32_restore():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    rng = np.random.default_rng(99)
    X_a = rng.normal(0.0, 2.0, size=(137, 67))
    X_b = rng.normal(0.5, 2.0, size=(211, 67))

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        for metric in ("euclidean", "sqeuclidean", "cosine"):
            d_cpu = backends.tiled_pairwise_distances(X_a, X_b, metric=metric, device="cpu", center=True)
            d_cuda = backends.tiled_pairwise_distances(X_a, X_b, metric=metric, device="cuda", center=True)
            assert np.allclose(d_cuda, d_cpu, rtol=1e-4, atol=1e-3)
            assert torch.backends.cuda.matmul.allow_tf32 is True

        # Offset 1e6 self-distance on CUDA
        X_shift = 1e6 + rng.normal(0.0, 0.5, size=(100, 32))
        d_shift_cpu = backends.tiled_pairwise_distances(X_shift, X_shift, metric="euclidean", device="cpu", center=True)
        d_shift_cuda = backends.tiled_pairwise_distances(X_shift, X_shift, metric="euclidean", device="cuda", center=True)
        assert np.all(np.diag(d_shift_cuda) == 0.0)
        assert np.allclose(d_shift_cuda, d_shift_cpu, rtol=1e-4, atol=1e-2)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def test_fused_tile_epilogues_parity_and_memory_bound():
    rng = np.random.default_rng(2025)
    n, d, k = 400, 16, 5
    X = rng.normal(size=(n, d))
    w = rng.uniform(0.5, 2.5, size=n)
    meds = np.array([3, 40, 120, 250, 390], dtype=np.int64)
    batch = np.array([0, 1, 2, 10, 55, 200, 399], dtype=np.int64)

    for metric in ("euclidean", "manhattan", "chebyshev", "cosine"):
        D = backends.tiled_pairwise_distances(X, X, metric=metric, device="cpu")
        n1, n2, d1, d2 = backends.tiled_nearest_two_medoids(X, meds, metric=metric, device="cpu")

        sub = D[:, meds]
        n1_ref = np.argmin(sub, axis=1)
        d1_ref = sub[np.arange(n), n1_ref]
        sub_c = sub.copy()
        sub_c[np.arange(n), n1_ref] = np.inf
        n2_ref = np.argmin(sub_c, axis=1)
        d2_ref = sub_c[np.arange(n), n2_ref]
        assert np.array_equal(n1, n1_ref)
        assert np.array_equal(n2, n2_ref)
        assert np.allclose(d1, d1_ref, rtol=1e-11, atol=1e-11)
        assert np.allclose(d2, d2_ref, rtol=1e-11, atol=1e-11)

        rem = np.bincount(n1, weights=w * (d2 - d1), minlength=k).astype(np.float64)
        bslot, bcand, bdelta, dwinner = backends.tiled_batched_swap_deltas(
            X, meds, batch, n1, d1, d2, w, rem, metric=metric, device="cpu"
        )
        # Brute-force reference over (slot, cand in batch)
        td0 = float(np.sum(w * d1))
        ref_best = 0.0
        ref_pair = (-1, -1)
        for slot in range(k):
            others = np.delete(meds, slot)
            for cand in batch:
                td_new = float(np.sum(w * np.min(D[:, np.append(others, cand)], axis=1)))
                delta = td_new - td0
                if delta < ref_best - 1e-12:
                    ref_best = delta
                    ref_pair = (slot, int(cand))
        assert (bslot, bcand) == ref_pair
        assert np.isclose(bdelta, ref_best, rtol=1e-10, atol=1e-10)
        if bcand >= 0:
            assert np.allclose(dwinner, D[:, bcand], rtol=1e-11, atol=1e-11)

        c_1med = backends.tiled_1medoid_costs(X, w, metric=metric, device="cpu")
        assert np.allclose(c_1med, w @ D, rtol=1e-10, atol=1e-10)

    # Peak memory check for tiled_batched_swap_deltas: n=2000 (full D would be 32 MB)
    X_big = rng.normal(size=(2000, 16))
    w_big = np.ones(2000, dtype=np.float64)
    meds_big = np.arange(8, dtype=np.int64)
    batch_big = np.arange(8, 72, dtype=np.int64)
    ctx = backends.GpuTileContext(X_big, metric="euclidean", device="cpu")
    n1_b, _, d1_b, d2_b = backends.tiled_nearest_two_medoids(X_big, meds_big, metric="euclidean", device="cpu", ctx=ctx)
    rem_b = np.bincount(n1_b, weights=w_big * (d2_b - d1_b), minlength=8)
    tracemalloc.start()
    backends.tiled_batched_swap_deltas(
        X_big, meds_big, batch_big, n1_b, d1_b, d2_b, w_big, rem_b, metric="euclidean", device="cpu", ctx=ctx
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 4 * 1024 * 1024, f"Expected O(b*m_blk) peak << 32MB, got {peak} bytes"


# ---------------------------------------------------------------------------
# FE-3, FE-5, FE-6: Exact PAM, FastPAM1, FasterPAM, LAB, Park-Jun
# ---------------------------------------------------------------------------


def test_classic_pam_equals_fast_pam1_trajectory_symmetric_asymmetric_weighted():
    rng = np.random.default_rng(314)
    X_pts = rng.normal(size=(45, 4))
    D_sym = cdist(X_pts, X_pts, metric="euclidean")
    D_asym = rng.uniform(0.5, 10.0, size=(30, 30))
    np.fill_diagonal(D_asym, 0.0)
    w_asym = rng.uniform(0.5, 3.0, size=30)
    w_asym[:3] = 0.0  # include zero-weight ties

    for D, k, w in ((D_sym, 4, None), (D_asym, 3, w_asym)):
        res_c = exact.classic_pam(D, k=k, metric="precomputed", init="build", weights=w)
        res_f = exact.fast_pam1(D, k=k, metric="precomputed", init="build", weights=w)
        assert np.array_equal(res_c.medoid_indices, res_f.medoid_indices)
        assert np.array_equal(res_c.labels, res_f.labels)
        assert res_c.n_iter == res_f.n_iter
        assert np.isclose(res_c.total_deviation, res_f.total_deviation, rtol=1e-12, atol=1e-12)
        _assert_1swap_local_optimum(D, res_f, w=w)


def test_faster_pam_batched_1swap_optimality_and_matrix_free_parity():
    rng = np.random.default_rng(555)
    X = np.vstack(
        [
            rng.normal(0.0, 0.5, size=(25, 6)),
            rng.normal(5.0, 0.5, size=(25, 6)),
            rng.normal(-5.0, 0.5, size=(25, 6)),
        ]
    )
    w = rng.uniform(0.5, 2.0, size=75)
    for metric in ("euclidean", "manhattan", "chebyshev", "cosine", "sqeuclidean"):
        D = backends.tiled_pairwise_distances(X, X, metric=metric, device="cpu")
        for b_sz in (1, 16, 64):
            res_d = exact.batched_faster_pam(
                D, k=3, metric="precomputed", init="lab", weights=w, batch_size=b_sz, random_state=7
            )
            assert res_d.converged is True
            _assert_1swap_local_optimum(D, res_d, w=w)

        res_mf = exact.faster_pam(
            X, k=3, metric=metric, init="lab", weights=w, batch_size=16, random_state=7, matrix_free=True
        )
        assert res_mf.converged is True
        _assert_1swap_local_optimum(D, res_mf, w=w)


def test_regime0_boundaries_and_nonzero_diagonal_k_n_minus_1():
    rng = np.random.default_rng(11)
    D = rng.uniform(1.0, 5.0, size=(8, 8))
    np.fill_diagonal(D, 0.0)
    w = rng.uniform(0.5, 3.0, size=8)

    for fn in (exact.classic_pam, exact.fast_pam1, exact.faster_pam, exact.park_jun):
        r1 = fn(D, k=1, metric="precomputed", weights=w)
        _, bf1 = _bruteforce_kmedoids(D, 1, w)
        assert np.isclose(r1.total_deviation, bf1, atol=1e-12)

        r_n = fn(D, k=8, metric="precomputed", weights=w)
        assert np.array_equal(r_n.medoid_indices, np.arange(8))
        assert np.isclose(r_n.total_deviation, 0.0, atol=1e-12)

        r_nm1 = fn(D, k=7, metric="precomputed", weights=w)
        _, bf_nm1 = _bruteforce_kmedoids(D, 7, w)
        assert np.isclose(r_nm1.total_deviation, bf_nm1, atol=1e-12)

    # Arbitrary non-zero diagonal for k = n - 1 and k = n
    D_nz = D.copy()
    np.fill_diagonal(D_nz, 2.5)
    r_nz_n = exact.faster_pam(D_nz, k=8, metric="precomputed", weights=w)
    assert np.isclose(r_nz_n.total_deviation, float(np.sum(w * 2.5)), atol=1e-12)

    r_nz_nm1 = exact.faster_pam(D_nz, k=7, metric="precomputed", weights=w)
    _, bf_nz_nm1 = _bruteforce_kmedoids(D_nz, 7, w)
    assert np.isclose(r_nz_nm1.total_deviation, bf_nz_nm1, atol=1e-12)


def test_duplicates_u_le_k_and_u_gt_k():
    # u <= k: 2 unique points across 20 rows, k = 4
    X_u2 = np.vstack([np.zeros((10, 3)), np.ones((10, 3)) * 5.0])
    res = exact.faster_pam(X_u2, k=4, metric="euclidean", random_state=0)
    assert len(np.unique(res.medoid_indices)) == 4
    assert np.isclose(res.total_deviation, 0.0, atol=1e-12)

    # u > k: 6 unique clusters replicated 20x, k = 3
    rng = np.random.default_rng(19)
    anchors = rng.normal(0.0, 4.0, size=(6, 4))
    idx = np.repeat(np.arange(6), 20)
    X_rep = anchors[idx]
    w_rep = rng.uniform(0.5, 2.0, size=120)
    res_rep = exact.faster_pam(X_rep, k=3, metric="euclidean", weights=w_rep, random_state=3)
    D_rep = cdist(X_rep, X_rep, metric="euclidean")
    _assert_1swap_local_optimum(D_rep, res_rep, w=w_rep)


def test_park_jun_n8_k2_counterexample():
    X = np.array([[0.0], [0.001], [0.002], [1.0], [1.001], [1.002], [1e6], [1e6 + 0.001]])
    res_pj = exact.park_jun(X, k=2, metric="euclidean")
    assert set(res_pj.medoid_indices.tolist()) == {1, 5}
    assert np.isclose(res_pj.total_deviation, 1_999_998.002, rtol=1e-9, atol=1e-6)

    res_ilp = oracles.ilp_kmedoids(X, k=2, metric="euclidean")
    res_pam = exact.faster_pam(X, k=2, metric="euclidean", init="lab", random_state=0)
    assert np.isclose(res_ilp.total_deviation, 3.001, rtol=1e-9, atol=1e-6)
    assert np.isclose(res_pam.total_deviation, 3.001, rtol=1e-9, atol=1e-6)


# ---------------------------------------------------------------------------
# FE-5: HiGHS ILP & Lagrangian Dual Oracles
# ---------------------------------------------------------------------------


def test_ilp_oracle_vs_bruteforce_and_zero_weight_labels():
    rng = np.random.default_rng(88)
    D_asym = rng.uniform(1.0, 8.0, size=(12, 12))
    np.fill_diagonal(D_asym, 0.0)
    w = rng.uniform(0.5, 3.0, size=12)
    w[0] = 0.0
    w[-1] = 0.0  # zero-weight rows test label recomputation

    bf_meds, bf_cost = _bruteforce_kmedoids(D_asym, k=3, w=w)
    res_ilp = oracles.solve_kmedoids_ilp(D_asym, k=3, metric="precomputed", weights=w)
    assert np.isclose(res_ilp.total_deviation, bf_cost, rtol=1e-9, atol=1e-9)

    # Verify labels match exact argmin of D[:, medoids] even on w == 0 points
    expected_labels = np.argmin(D_asym[:, res_ilp.medoid_indices], axis=1)
    assert np.array_equal(res_ilp.labels, expected_labels)
    assert len(bf_meds) == 3

    # Feature input with duplicates via ILP
    X_dup = np.vstack([rng.normal(0.0, 0.5, size=(6, 3)), rng.normal(5.0, 0.5, size=(6, 3))])
    X_dup = np.vstack([X_dup, X_dup[:4]])
    res_feat = oracles.ilp_kmedoids(X_dup, k=2, metric="euclidean")
    D_dup = cdist(X_dup, X_dup, metric="euclidean")
    _, bf_dup = _bruteforce_kmedoids(D_dup, k=2)
    assert np.isclose(res_feat.total_deviation, bf_dup, rtol=1e-9, atol=1e-9)

    # max_n guard
    with pytest.raises(ValueError):
        oracles.ilp_kmedoids(np.zeros((10, 10)), k=2, metric="precomputed", max_n=8)


def test_lagrangian_dual_lower_bound_valid_and_matrix_free():
    rng = np.random.default_rng(1010)
    X = rng.normal(size=(24, 5))
    D = cdist(X, X, metric="euclidean")
    w = rng.uniform(0.5, 2.5, size=24)

    res_ilp = oracles.ilp_kmedoids(D, k=4, metric="precomputed", weights=w)
    lb_pre = oracles.lagrangian_dual_bound(D, k=4, metric="precomputed", weights=w)
    lb_mf = oracles.lagrangian_dual_lower_bound(
        X, k=4, metric="euclidean", weights=w, matrix_free=True
    )

    assert np.isfinite(lb_pre) and lb_pre > 0.0
    assert lb_pre <= res_ilp.total_deviation + 1e-7
    assert lb_mf <= res_ilp.total_deviation + 1e-7
    assert (res_ilp.total_deviation - lb_pre) <= 0.25 * res_ilp.total_deviation


# ---------------------------------------------------------------------------
# Regression Tests: Mixed-Scale CUDA Outliers & Tie-Breaking Parity
# ---------------------------------------------------------------------------


@pytest.mark.cuda
def test_cuda_mixed_scale_outlier_and_multicluster_no_cancellation():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    rng = np.random.default_rng(11)
    X = np.vstack(
        [
            rng.normal(0.0, 1e-4, size=(15, 16)),
            rng.normal(5e-3, 1e-4, size=(15, 16)),
            np.full((1, 16), 1e6),
        ]
    )
    D_ref = cdist(X, X, metric="euclidean")

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        D_gpu = backends.tiled_pairwise_distances(X, metric="euclidean", device="cuda")
        assert torch.backends.cuda.matmul.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    inlier_rel_err = np.max(np.abs(D_gpu[:30, :30] - D_ref[:30, :30])) / np.max(D_ref[:30, :30])
    assert inlier_rel_err < 1e-12

    rc = exact.faster_pam(X, 3, metric="euclidean", device="cpu", random_state=0)
    rg = exact.faster_pam(X, 3, metric="euclidean", device="cuda", random_state=0)
    rg_mf = exact.faster_pam(X, 3, metric="euclidean", device="cuda", matrix_free=True, random_state=0)
    assert np.array_equal(rg.medoid_indices, rc.medoid_indices)
    assert np.array_equal(rg_mf.medoid_indices, rc.medoid_indices)
    assert np.isclose(rg.total_deviation, rc.total_deviation, rtol=1e-12, atol=1e-12)
    assert np.isclose(rg_mf.total_deviation, rc.total_deviation, rtol=1e-12, atol=1e-12)

    # device="auto" crossover (n=512, d=16 => n^2 d >= 4e6) with outlier
    X_auto = np.vstack(
        [
            rng.normal(0.0, 1e-3, size=(256, 16)),
            rng.normal(5e-3, 1e-3, size=(255, 16)),
            np.full((1, 16), 1e6),
        ]
    )
    D_auto_ref = cdist(X_auto[:40], X_auto[:40], metric="euclidean")
    D_auto = backends.tiled_pairwise_distances(X_auto, metric="euclidean", device="auto")
    auto_rel_err = np.max(np.abs(D_auto[:40, :40] - D_auto_ref)) / np.max(D_auto_ref)
    assert auto_rel_err < 1e-12

    # Multi-cluster tight clusters at 0, 1e6, 2e6 (median-centering alone fails)
    X_mc = np.vstack(
        [
            rng.normal(0.0, 1e-4, size=(40, 16)),
            rng.normal(1e6, 1e-4, size=(35, 16)),
            rng.normal(2e6, 1e-4, size=(25, 16)),
        ]
    )
    D_mc_ref = cdist(X_mc[:40], X_mc[:40], metric="euclidean")
    D_mc_gpu = backends.tiled_pairwise_distances(X_mc, metric="euclidean", device="cuda")
    mc_rel_err = np.max(np.abs(D_mc_gpu[:40, :40] - D_mc_ref)) / np.max(D_mc_ref)
    assert mc_rel_err < 1e-12


def test_classic_pam_vs_fast_pam1_grid_and_near_tie_parity():
    # Symmetric 5x5 2D Euclidean grid (precomputed and matrix_free)
    gx, gy = np.meshgrid(np.arange(5), np.arange(5))
    X_grid = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)
    D_grid = backends.tiled_pairwise_distances(X_grid, metric="euclidean", device="cpu")

    rc = exact.classic_pam(D_grid, k=2, metric="precomputed", init="build")
    rf = exact.fast_pam1(D_grid, k=2, metric="precomputed", init="build")
    assert np.array_equal(rc.medoid_indices, rf.medoid_indices)
    assert np.array_equal(rc.labels, rf.labels)
    assert rc.n_iter == rf.n_iter

    rc_mf = exact.classic_pam(X_grid, k=2, metric="euclidean", init="build", matrix_free=True)
    rf_mf = exact.fast_pam1(X_grid, k=2, metric="euclidean", init="build", matrix_free=True)
    assert np.array_equal(rc_mf.medoid_indices, rf_mf.medoid_indices)
    assert rc_mf.n_iter == rf_mf.n_iter

    # SIMD matrix-free tie-breaking parity on Manhattan grid
    rc_l1 = exact.classic_pam(X_grid, k=2, metric="manhattan", init="build", matrix_free=True)
    rf_l1 = exact.fast_pam1(X_grid, k=2, metric="manhattan", init="build", matrix_free=True)
    assert np.array_equal(rc_l1.medoid_indices, rf_l1.medoid_indices)
    assert rc_l1.n_iter == rf_l1.n_iter

    # 1e-13 near-tie perturbed symmetric distance matrices
    rng = np.random.default_rng(77)
    for t in range(30):
        n = int(rng.integers(12, 24))
        k = int(rng.integers(2, 5))
        m = (n + 1) // 2
        base = rng.integers(1, 5, size=(m, m)).astype(np.float64)
        D_base = np.block([[base, base], [base, base]])[:n, :n]
        D = 0.5 * (D_base + D_base.T) + rng.uniform(-1e-13, 1e-13, size=(n, n))
        D = np.maximum(D, 0.0)
        np.fill_diagonal(D, 0.0)
        w = rng.uniform(0.5, 2.0, size=n) if t % 2 else None
        r_c = exact.classic_pam(D, k=k, metric="precomputed", init="build", weights=w)
        r_f = exact.fast_pam1(D, k=k, metric="precomputed", init="build", weights=w)
        assert np.array_equal(r_c.medoid_indices, r_f.medoid_indices)
        assert np.array_equal(r_c.labels, r_f.labels)
        assert r_c.n_iter == r_f.n_iter


def _make_x3_clusters() -> np.ndarray:
    c_neg = np.zeros((20, 16), dtype=np.float64)
    c_neg[:, 0] = -400.0 + np.arange(20) * 0.03
    c_mid = np.zeros((20, 16), dtype=np.float64)
    c_mid[:, 0] = np.arange(20) * 0.03
    c_pos = np.zeros((20, 16), dtype=np.float64)
    c_pos[:, 0] = 400.0 + np.arange(20) * 0.03
    return np.vstack([c_neg, c_mid, c_pos])


def _make_attack_a(spacing: float = 1e-6) -> np.ndarray:
    d = 16
    c1 = np.zeros((45, d), dtype=np.float64)
    c1[:, 1] = -1e6
    c1[:, 0] = np.arange(45) * (2.0 * spacing)
    c2 = np.zeros((45, d), dtype=np.float64)
    c2[:, 1] = 1e6
    c2[:, 0] = (np.arange(45) * 2 + 1) * spacing
    c3 = np.zeros((10, d), dtype=np.float64)
    c3[:, 0] = 2e6 + np.arange(10) * spacing
    return np.vstack([c1, c2, c3])


def _make_attack_b() -> np.ndarray:
    rng = np.random.default_rng(7)
    X = np.vstack(
        [
            rng.normal(-100.0, 0.005, (128, 16)),
            rng.normal(-100.0, 0.005, (128, 16)),
            rng.normal(100.0, 0.005, (128, 16)),
            rng.normal(100.0, 0.005, (128, 16)),
        ]
    )
    X[128:256, 1] += 0.05
    X[384:, 1] += 0.05
    return X


def test_cpu_cancellation_certified_repair_x3_attack_a_b_c3():
    # X3 with float32 inputs (dtype=None) on CPU
    X3 = _make_x3_clusters()
    X3_f32 = X3.astype(np.float32)
    D_x3_f32_ref = cdist(X3_f32.astype(np.float64), X3_f32.astype(np.float64), metric="euclidean")
    D_x3_cpu_f32 = backends.tiled_pairwise_distances(X3_f32, metric="euclidean", device="cpu")
    assert np.max(np.abs(D_x3_cpu_f32[:20, :20] - D_x3_f32_ref[:20, :20])) / np.max(D_x3_f32_ref[:20, :20]) < 1e-5
    D_x3_f64_ref = cdist(X3, X3, metric="euclidean")
    assert np.max(np.abs(D_x3_cpu_f32[:20, :20] - D_x3_f64_ref[:20, :20])) / np.max(D_x3_f64_ref[:20, :20]) < 1e-3

    # Attack A (1e-6) & A2 (1e-7) orthogonal interleaved clusters on CPU
    for spacing in (1e-6, 1e-7):
        Xa_inter = _make_attack_a(spacing=spacing)
        D_ref = cdist(Xa_inter, Xa_inter, metric="euclidean")
        D_cpu = backends.tiled_pairwise_distances(Xa_inter, metric="euclidean", device="cpu")
        assert np.max(np.abs(D_cpu[:45, :45] - D_ref[:45, :45])) / np.max(D_ref[:45, :45]) < 1e-12
        assert np.max(np.abs(D_cpu[90:, 90:] - D_ref[90:, 90:])) / np.max(D_ref[90:, 90:]) < 1e-12

    # Attack C3 cross-set duplicate clusters on CPU
    Xa_dup = np.vstack([np.zeros((64, 16)), np.full((64, 16), 1e6)])
    Xb_dup = Xa_dup + 1e-5
    D_c3_ref = cdist(Xa_dup, Xb_dup, metric="euclidean")
    D_c3_cpu = backends.tiled_pairwise_distances(Xa_dup, Xb_dup, metric="euclidean", device="cpu")
    assert np.max(np.abs(D_c3_cpu[:64, :64] - D_c3_ref[:64, :64])) / np.max(D_c3_ref[:64, :64]) < 1e-12

    # Attack B moderate-scale n=512 with device="auto"
    Xb = _make_attack_b()
    D_b_ref = cdist(Xb, Xb, metric="euclidean")
    D_b_auto = backends.tiled_pairwise_distances(Xb, metric="euclidean", device="auto")
    assert np.max(np.abs(D_b_auto[:256, :256] - D_b_ref[:256, :256])) / np.max(D_b_ref[:256, :256]) <= 1e-5
    rc = exact.faster_pam(Xb, 4, metric="euclidean", device="cpu", random_state=0)
    ra = exact.faster_pam(Xb, 4, metric="euclidean", device="auto", random_state=0)
    auto_true_td = float(np.sum(np.min(D_b_ref[:, ra.medoid_indices], axis=1)))
    cpu_true_td = float(np.sum(np.min(D_b_ref[:, rc.medoid_indices], axis=1)))
    assert auto_true_td <= cpu_true_td * (1.0 + 1e-5)
    assert abs(ra.total_deviation - auto_true_td) <= 1e-4


@pytest.mark.cuda
def test_cuda_cancellation_certified_repair_adversarial():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True

        # Reviewer X3 (-400, 0, +400, spacing 0.03) on CUDA float64 & float32 inputs
        X3 = _make_x3_clusters()
        D_x3_ref = cdist(X3, X3, metric="euclidean")
        D_x3_cuda = backends.tiled_pairwise_distances(X3, metric="euclidean", device="cuda")
        assert np.max(np.abs(D_x3_cuda[:20, :20] - D_x3_ref[:20, :20])) / np.max(D_x3_ref[:20, :20]) < 1e-12
        assert np.max(np.abs(D_x3_cuda[40:, 40:] - D_x3_ref[40:, 40:])) / np.max(D_x3_ref[40:, 40:]) < 1e-12
        assert np.max(np.abs(D_x3_cuda - D_x3_ref)) / np.max(D_x3_ref) < 1e-6

        res_x3_cpu = exact.faster_pam(X3, 3, metric="euclidean", device="cpu", random_state=0)
        res_x3_cuda = exact.faster_pam(
            X3, 3, metric="euclidean", device="cuda", matrix_free=True, random_state=0
        )
        assert abs(res_x3_cuda.total_deviation - res_x3_cpu.total_deviation) < 1e-6

        X3_f32 = X3.astype(np.float32)
        D_x3_f32_ref = cdist(X3_f32.astype(np.float64), X3_f32.astype(np.float64), metric="euclidean")
        D_x3_cuda_f32 = backends.tiled_pairwise_distances(X3_f32, metric="euclidean", device="cuda")
        assert (
            np.max(np.abs(D_x3_cuda_f32[:20, :20] - D_x3_f32_ref[:20, :20]))
            / np.max(D_x3_f32_ref[:20, :20])
            < 1e-5
        )

        # Challenger Attack B (-100, +100, std=0.005, n=512, d=16) on CUDA
        Xb = _make_attack_b()
        D_b_ref = cdist(Xb, Xb, metric="euclidean")
        D_b_cuda = backends.tiled_pairwise_distances(Xb, metric="euclidean", device="cuda")
        assert np.max(np.abs(D_b_cuda[:256, :256] - D_b_ref[:256, :256])) / np.max(D_b_ref[:256, :256]) <= 1e-12
        rb_cpu = exact.faster_pam(Xb, 4, metric="euclidean", device="cpu", random_state=0)
        rb_cuda_mf = exact.faster_pam(
            Xb, 4, metric="euclidean", device="cuda", matrix_free=True, random_state=0
        )
        cuda_true_td = float(np.sum(np.min(D_b_ref[:, rb_cuda_mf.medoid_indices], axis=1)))
        assert abs(rb_cuda_mf.total_deviation - cuda_true_td) <= 1e-4
        assert cuda_true_td <= rb_cpu.total_deviation * (1.0 + 1e-5)

        # Challenger Attack A & A2 (orthogonal interleaved) on CUDA
        for spacing in (1e-6, 1e-7):
            Xa_inter = _make_attack_a(spacing=spacing)
            D_a_ref = cdist(Xa_inter, Xa_inter, metric="euclidean")
            D_a_cuda = backends.tiled_pairwise_distances(Xa_inter, metric="euclidean", device="cuda")
            assert np.max(np.abs(D_a_cuda[:45, :45] - D_a_ref[:45, :45])) / np.max(D_a_ref[:45, :45]) <= 1e-12
            assert np.max(np.abs(D_a_cuda[90:, 90:] - D_a_ref[90:, 90:])) / np.max(D_a_ref[90:, 90:]) <= 1e-12
            ra_cpu = exact.faster_pam(Xa_inter, 3, metric="euclidean", device="cpu", random_state=0)
            ra_cuda = exact.faster_pam(
                Xa_inter, 3, metric="euclidean", device="cuda", matrix_free=True, random_state=0
            )
            assert np.isclose(ra_cuda.total_deviation, ra_cpu.total_deviation, rtol=1e-10, atol=1e-10)

        # Challenger Attack C3 (cross-set duplicate clusters) on CUDA
        Xa_dup = np.vstack([np.zeros((64, 16)), np.full((64, 16), 1e6)])
        Xb_dup = Xa_dup + 1e-5
        D_c3_ref = cdist(Xa_dup, Xb_dup, metric="euclidean")
        D_c3_cuda = backends.tiled_pairwise_distances(Xa_dup, Xb_dup, metric="euclidean", device="cuda")
        assert np.max(np.abs(D_c3_cuda[:64, :64] - D_c3_ref[:64, :64])) / np.max(D_c3_ref[:64, :64]) <= 1e-12
        assert torch.backends.cuda.matmul.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ---------------------------------------------------------------------------
# M2: Cosine SIMD/GEMM Fusion, Half-Chord Rho, & Materialized D_T Streaming
# ---------------------------------------------------------------------------


def _cosine_f64_oracle(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A64 = np.asarray(A, dtype=np.float64)
    B64 = np.asarray(B, dtype=np.float64)
    U_a, z_a = backends._prepare_cosine_unit(A64)
    U_b, z_b = backends._prepare_cosine_unit(B64)
    sim = np.clip(U_a @ U_b.T, -1.0, 1.0)
    out = np.clip(1.0 - sim, 0.0, 2.0)
    any_z = z_a[:, None] | z_b[None, :]
    out = np.where(any_z, np.where(z_a[:, None] & z_b[None, :], 0.0, 1.0), out)
    return out


def test_cosine_simd_and_half_chord_parity():
    rng = np.random.default_rng(2026)
    for d in (1, 7, 32, 64, 128):
        full_a = rng.normal(size=(50, max(d * 2, 2)))
        full_b = rng.normal(size=(30, max(d * 2, 2)))
        X_a = full_a[::2, :d].copy()
        X_a[0] = 0.0
        X_a[1, 0] = 1e160
        X_a[2, 0] = 1e-160  # below zero-norm cutoff
        X_a = full_a[::2, :d]  # test non-contiguous view too
        X_b = full_b[:, :d]
        X_b_copy = X_b.copy()
        X_b_copy[0] = 0.0

        # Non-contiguous slice + zero-norm rows
        X_a_nc = np.zeros((30, d * 2), dtype=np.float64)
        X_a_nc[:, :d] = rng.normal(size=(30, d))
        X_a_nc[0] = 0.0
        X_a_nc[2] = 0.0
        X_a_nc[2, 0] = 1e160
        X_a_nc[4] = 0.0
        X_a_nc[4, 0] = 1e-160
        X_a_view = X_a_nc[::2, :d]

        ref = _cosine_f64_oracle(X_a_view, X_b_copy)
        got_nb = backends.simd_pairwise_distances(X_a_view, X_b_copy, metric="cosine", use_numba=True)
        got_np = backends.simd_pairwise_distances(X_a_view, X_b_copy, metric="cosine", use_numba=False)
        assert np.allclose(got_nb, ref, rtol=1e-13, atol=1e-13)
        assert np.allclose(got_np, ref, rtol=1e-13, atol=1e-13)
        assert got_nb[0, 0] == 0.0 and got_nb[2, 0] == 0.0
        assert got_nb[0, 1] == 1.0 and got_nb[1, 0] == 1.0

        # Unused dummy check to ensure X_a non-contiguous works
        got_self = backends.simd_pairwise_distances(X_a, metric="cosine", use_numba=True)
        assert np.all(np.diag(got_self) == 0.0)

    # Small-angle half-chord rho satisfies M4 triangle inequality at theta = 1e-5
    # where float32 sqrt(clip(1 - dot)) loses precision or violates M4
    theta = 1e-5
    X_ang = np.array(
        [
            [1.0, 0.0, 0.0],
            [math.cos(theta), math.sin(theta), 0.0],
            [math.cos(5.0 * theta), math.sin(5.0 * theta), 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    rho_nb = backends.cosine_half_chord_pairwise(X_ang, use_numba=True)
    rho_np = backends.cosine_half_chord_pairwise(X_ang, use_numba=False)
    assert np.allclose(rho_nb, rho_np, rtol=1e-13, atol=1e-15)
    assert np.allclose(rho_nb, rho_nb.T, atol=1e-15)
    assert np.all(np.diag(rho_nb) == 0.0)
    # Exact M4 check across all triples
    tri_rhs = rho_nb[:, :, None] + rho_nb[None, :, :]
    assert np.all(rho_nb[:, None, :] <= tri_rhs + 1e-15)
    # Near-zero angle rho(0, 1) ~ theta / sqrt(2) (full float64 precision)
    assert np.isclose(rho_nb[0, 1], theta / math.sqrt(2.0), rtol=1e-10, atol=1e-15)
    assert rho_nb[3, 0] == 1.0 and rho_nb[3, 3] == 0.0


def test_cosine_fused_simd_and_gemm_epilogue_swap_parity():
    rng = np.random.default_rng(2027)
    for d in (16, 96):
        n, k = 300, 5
        X = rng.normal(size=(n, d))
        X[0] = 0.0
        X[7] = 0.0
        w = rng.uniform(0.5, 2.5, size=n)
        w[1] = 0.0
        meds = np.array([0, 15, 80, 150, 250], dtype=np.int64)
        batch = np.array([2, 7, 19, 44, 99, 200, 299], dtype=np.int64)

        D = _cosine_f64_oracle(X, X)
        np.fill_diagonal(D, 0.0)

        n1, n2, d1, d2 = backends.fused_simd_nearest_two(X, meds, metric="cosine", use_numba=True)
        sub = D[:, meds]
        n1_ref = np.argmin(sub, axis=1)
        d1_ref = sub[np.arange(n), n1_ref]
        sub_c = sub.copy()
        sub_c[np.arange(n), n1_ref] = np.inf
        n2_ref = np.argmin(sub_c, axis=1)
        d2_ref = sub_c[np.arange(n), n2_ref]
        assert np.array_equal(n1, n1_ref) and np.array_equal(n2, n2_ref)
        assert np.allclose(d1, d1_ref, rtol=1e-12, atol=1e-12)
        assert np.allclose(d2, d2_ref, rtol=1e-12, atol=1e-12)

        rem = np.bincount(n1, weights=w * (d2 - d1), minlength=k).astype(np.float64)
        td0 = float(np.sum(w * d1))
        ref_best = 0.0
        ref_pair = (-1, -1)
        for slot in range(k):
            others = np.delete(meds, slot)
            for cand in batch:
                td_new = float(np.sum(w * np.min(D[:, np.append(others, cand)], axis=1)))
                delta = td_new - td0
                if delta < ref_best - 1e-12:
                    ref_best = delta
                    ref_pair = (slot, int(cand))

        s1, c1, del1, dw1 = backends.fused_simd_swap_deltas(
            X, meds, batch, n1, d1, d2, w, rem, metric="cosine", tie_tol=1e-12, use_numba=True
        )
        assert (s1, c1) == ref_pair
        assert np.isclose(del1, ref_best, rtol=1e-11, atol=1e-11)
        if c1 >= 0:
            assert np.allclose(dw1, D[:, c1], rtol=1e-12, atol=1e-12)

        s2, c2, del2, dw2 = backends.tiled_batched_swap_deltas(
            X, meds, batch, n1, d1, d2, w, rem, metric="cosine", device="cpu", tie_tol=1e-12
        )
        assert (s2, c2) == ref_pair
        assert np.isclose(del2, ref_best, rtol=1e-11, atol=1e-11)
        if c2 >= 0:
            assert np.allclose(dw2, D[:, c2], rtol=1e-12, atol=1e-12)

        c1m_nb = backends.fused_simd_1medoid_costs(X, w, metric="cosine", use_numba=True)
        c1m_np = backends.fused_simd_1medoid_costs(X, w, metric="cosine", use_numba=False)
        assert np.allclose(c1m_nb, w @ D, rtol=1e-11, atol=1e-11)
        assert np.allclose(c1m_np, w @ D, rtol=1e-11, atol=1e-11)

        lam = rng.uniform(0.0, 2.0, size=n)
        cv_nb, sg_nb, td_nb = backends.fused_simd_lagrangian_costs(X, w, lam, k=k, metric="cosine", use_numba=True)
        cv_np, sg_np, td_np = backends.fused_simd_lagrangian_costs(X, w, lam, k=k, metric="cosine", use_numba=False)
        cv_ref = np.sum(np.minimum(0.0, w[:, None] * D - lam[:, None]), axis=0)
        assert np.allclose(cv_nb, cv_ref, rtol=1e-11, atol=1e-11)
        assert np.allclose(cv_np, cv_ref, rtol=1e-11, atol=1e-11)
        assert np.array_equal(sg_nb, sg_np)
        assert np.isclose(td_nb, td_np, rtol=1e-12, atol=1e-12)

    # Test b < 16 and n > 4096 chunked reduction path + memory bound at d=96
    X_big = rng.normal(size=(4200, 16))
    X_big[0] = 0.0
    w_big = rng.uniform(0.5, 2.0, size=4200)
    meds_b = np.array([0, 500, 1500, 3000], dtype=np.int64)
    n1_b, _, d1_b, d2_b = backends.fused_simd_nearest_two(X_big, meds_b, metric="cosine")
    rem_b = np.bincount(n1_b, weights=w_big * (d2_b - d1_b), minlength=4).astype(np.float64)
    small_batch = np.array([10, 777, 2500, 4100], dtype=np.int64)
    sc_nb, cc_nb, dc_nb, _ = backends.fused_simd_swap_deltas(
        X_big, meds_b, small_batch, n1_b, d1_b, d2_b, w_big, rem_b, metric="cosine", use_numba=True
    )
    sc_np, cc_np, dc_np, _ = backends.fused_simd_swap_deltas(
        X_big, meds_b, small_batch, n1_b, d1_b, d2_b, w_big, rem_b, metric="cosine", use_numba=False
    )
    assert (sc_nb, cc_nb) == (sc_np, cc_np)
    assert np.isclose(dc_nb, dc_np, rtol=1e-12, atol=1e-12)

    # Peak memory check for d=96 cosine BLAS + epilogue at n=2000
    X_hd = rng.normal(size=(2000, 96))
    w_hd = np.ones(2000, dtype=np.float64)
    ctx_hd = backends.GpuTileContext(X_hd, metric="cosine", device="cpu")
    meds_hd = np.arange(8, dtype=np.int64)
    batch_hd = np.arange(8, 72, dtype=np.int64)
    n1_h, _, d1_h, d2_h = backends.tiled_nearest_two_medoids(X_hd, meds_hd, metric="cosine", device="cpu", ctx=ctx_hd)
    rem_h = np.bincount(n1_h, weights=w_hd * (d2_h - d1_h), minlength=8)
    tracemalloc.start()
    backends.tiled_batched_swap_deltas(
        X_hd, meds_hd, batch_hd, n1_h, d1_h, d2_h, w_hd, rem_h, metric="cosine", device="cpu", ctx=ctx_hd
    )
    _, peak_hd = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_hd < 4 * 1024 * 1024, f"Expected < 4MB peak, got {peak_hd} bytes"


def test_precomputed_dt_streaming_and_direct_fallback_parity():
    rng = np.random.default_rng(2028)
    X = rng.normal(size=(45, 5))
    D_sym = cdist(X, X, metric="euclidean")
    D_asym = rng.uniform(0.5, 9.0, size=(45, 45))
    np.fill_diagonal(D_asym, 0.0)
    w = rng.uniform(0.5, 3.0, size=45)
    w[0] = 0.0

    for D, is_sym in ((D_sym, True), (D_asym, False)):
        prov = exact._PrecomputedProvider(D, symmetric=is_sym)
        meds = np.array([1, 10, 25, 40], dtype=np.int64)
        cands = np.array([0, 3, 15, 22, 35, 44], dtype=np.int64)
        n1, n2, d1, d2 = prov.nearest_two(meds)
        rem = exact._compute_removal_losses(n1, d1, d2, w, 4)

        slot_p, cand_p, delta_p, dw_p = prov.batched_swap_deltas(
            meds, cands, n1, d1, d2, w, rem, tie_tol=1e-12
        )

        # Direct D fallback must match D_T streaming bit-identically
        d_xc = np.zeros(len(cands), dtype=np.float64)
        delta_T = np.broadcast_to(rem[None, :], (len(cands), 4)).copy()
        backends.accumulate_fastpam_precomputed_direct(D, cands, n1, d1, d2, w, d_xc, delta_T)
        delta_T += d_xc[:, None]
        slot_d, cand_d, delta_d, _ = backends.select_best_swap_sequential(delta_T, cands, tie_tol=1e-12)
        assert (slot_p, cand_p) == (slot_d, cand_d)
        assert np.isclose(delta_p, delta_d, rtol=1e-13, atol=1e-13)
        if cand_p >= 0:
            assert np.array_equal(dw_p, D[:, cand_p])

        # Classic PAM reference
        delta_classic = np.empty((len(cands), 4), dtype=np.float64)
        backends.simd_kernels.classic_pam_swap_deltas(np.ascontiguousarray(D[:, cands].T), n1, d1, d2, w, delta_classic)
        slot_c, cand_c, delta_c, _ = backends.select_best_swap_sequential(delta_classic, cands, tie_tol=1e-12)
        assert (slot_p, cand_p) == (slot_c, cand_c)
        assert np.isclose(delta_p, delta_c, rtol=1e-12, atol=1e-12)
