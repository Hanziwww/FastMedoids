# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Standalone reference oracle sanity suite (`@pytest.mark.oracle`).

Must pass 100% independently of whether `fast_kmedoids` exists yet.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import oracle_utils as ou


@pytest.mark.oracle
def test_oracle_pairwise_distances_all_metrics():
    X_a = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, -1.0], [3.0, 0.0, 4.0]])
    X_b = np.array([[0.0, 0.0, 0.0], [-1.0, 2.0, 1.0]])

    # Euclidean
    d_l2 = ou.oracle_pairwise_distances(X_a, X_b, metric="euclidean")
    assert np.isclose(d_l2[1, 1], np.sqrt((1 - (-1)) ** 2 + 0 + (-1 - 1) ** 2))
    assert np.isclose(d_l2[2, 0], 5.0)

    # Squared Euclidean
    d_sq = ou.oracle_pairwise_distances(X_a, X_b, metric="sqeuclidean")
    assert np.allclose(d_sq, d_l2 ** 2)

    # Manhattan
    d_l1 = ou.oracle_pairwise_distances(X_a, X_b, metric="manhattan")
    assert np.isclose(d_l1[1, 1], 4.0)
    assert np.isclose(d_l1[2, 0], 7.0)

    # Chebyshev
    d_inf = ou.oracle_pairwise_distances(X_a, X_b, metric="chebyshev")
    assert np.isclose(d_inf[1, 1], 2.0)
    assert np.isclose(d_inf[2, 0], 4.0)

    # Cosine including deterministic zero-norm handling
    d_cos = ou.oracle_pairwise_distances(X_a, X_b, metric="cosine")
    assert np.all(np.isfinite(d_cos))
    assert d_cos[0, 0] == 0.0  # both zero -> 0.0
    assert d_cos[0, 1] == 1.0  # one zero -> 1.0
    assert d_cos[1, 0] == 1.0
    expected_cos_11 = 1.0 - ((-1.0 + 4.0 - 1.0) / (np.sqrt(6.0) * np.sqrt(6.0)))
    assert np.isclose(d_cos[1, 1], expected_cos_11)


@pytest.mark.oracle
def test_oracle_offset_no_catastrophic_cancellation():
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 1.0, size=(40, 16))
    shifted = base + 1e6

    d_base = ou.oracle_pairwise_distances(base, metric="euclidean")
    d_shifted = ou.oracle_pairwise_distances(shifted, metric="euclidean")
    assert np.allclose(d_shifted, d_base, rtol=1e-9, atol=1e-9)

    d_base_sq = ou.oracle_pairwise_distances(base, metric="sqeuclidean")
    d_shifted_sq = ou.oracle_pairwise_distances(shifted, metric="sqeuclidean")
    assert np.allclose(d_shifted_sq, d_base_sq, rtol=1e-9, atol=1e-9)


@pytest.mark.oracle
def test_oracle_total_deviation_chunked_vs_dense():
    X, _ = ou.make_gaussian_blobs(n=5000, k=5, d=6, seed=11)
    rng = np.random.default_rng(12)
    weights = rng.uniform(0.5, 3.0, size=5000)
    medoids = np.array([10, 500, 2000, 4100, 4999], dtype=np.int64)

    cost_chunked, lbl_chunked = ou.oracle_total_deviation(
        X, medoids, metric="euclidean", sample_weight=weights, chunk_size=1024
    )
    D_sub = ou.oracle_pairwise_distances(X, X[medoids], metric="euclidean")
    lbl_dense = np.argmin(D_sub, axis=1)
    cost_dense = float(np.sum(weights * D_sub[np.arange(5000), lbl_dense]))

    assert np.isclose(cost_chunked, cost_dense, rtol=1e-12, atol=1e-12)
    assert np.array_equal(lbl_chunked, lbl_dense)


@pytest.mark.oracle
@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev"])
def test_oracle_ilp_matches_bruteforce_metric(metric: str):
    X, _ = ou.make_gaussian_blobs(n=12, k=3, d=4, seed=21)
    D = ou.oracle_pairwise_distances(X, metric=metric)

    bf_medoids, bf_cost = ou.oracle_exact_bruteforce(D, k=3)
    ilp_medoids, ilp_cost = ou.oracle_exact_ilp(D, k=3)

    assert len(bf_medoids) == 3 and len(ilp_medoids) == 3
    assert np.isclose(ilp_cost, bf_cost, rtol=1e-10, atol=1e-10)


@pytest.mark.oracle
@pytest.mark.parametrize("metric", ["sqeuclidean", "cosine"])
def test_oracle_ilp_matches_bruteforce_nonmetric(metric: str):
    X, _ = ou.make_gaussian_blobs(n=12, k=3, d=5, seed=22)
    D = ou.oracle_pairwise_distances(X, metric=metric)

    _, bf_cost = ou.oracle_exact_bruteforce(D, k=3)
    ilp_medoids, ilp_cost = ou.oracle_exact_ilp(D, k=3)

    assert len(np.unique(ilp_medoids)) == 3
    assert np.isclose(ilp_cost, bf_cost, rtol=1e-10, atol=1e-10)


@pytest.mark.oracle
def test_oracle_ilp_matches_bruteforce_weighted_asymmetric():
    D = ou.make_asymmetric_dissimilarity(n=11, seed=31)
    rng = np.random.default_rng(32)
    w = rng.uniform(0.2, 5.0, size=11)

    _, bf_cost = ou.oracle_exact_bruteforce(D, k=3, sample_weight=w)
    ilp_medoids, ilp_cost = ou.oracle_exact_ilp(D, k=3, sample_weight=w)

    assert len(np.unique(ilp_medoids)) == 3
    assert np.isclose(ilp_cost, bf_cost, rtol=1e-10, atol=1e-10)


@pytest.mark.oracle
def test_oracle_lp_lower_bound_le_ilp_opt():
    X, _ = ou.make_gaussian_blobs(n=25, k=4, d=5, spread=1.5, separation=3.0, seed=41)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    w = np.linspace(1.0, 3.0, 25)

    lb = ou.oracle_lp_lower_bound(D, k=4, sample_weight=w)
    _, opt = ou.oracle_exact_ilp(D, k=4, sample_weight=w)

    assert lb <= opt + 1e-8
    assert lb > 0.0


@pytest.mark.oracle
def test_oracle_classic_pam_boundaries_and_optimality():
    X, _ = ou.make_gaussian_blobs(n=15, k=3, d=3, seed=51)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")

    # k = 1 exactness
    idx1, cost1 = ou.oracle_exact_1medoid(D)
    pam1, pam_cost1, _ = ou.oracle_classic_pam(D, k=1)
    assert pam1.tolist() == [idx1]
    assert np.isclose(pam_cost1, cost1, atol=1e-12)

    # k = n boundary
    pam_n, pam_cost_n, _ = ou.oracle_classic_pam(D, k=15)
    assert np.array_equal(pam_n, np.arange(15))
    assert pam_cost_n == 0.0

    # k = n - 1 exactness
    bf_nm1, bf_cost_nm1 = ou.oracle_exact_bruteforce(D, k=14)
    pam_nm1, pam_cost_nm1, _ = ou.oracle_classic_pam(D, k=14)
    assert len(np.unique(pam_nm1)) == 14
    assert np.isclose(pam_cost_nm1, bf_cost_nm1, atol=1e-10)

    # k = 3 >= ILP OPT
    _, opt3 = ou.oracle_exact_ilp(D, k=3)
    pam3, pam_cost3, _ = ou.oracle_classic_pam(D, k=3)
    assert len(np.unique(pam3)) == 3
    assert pam_cost3 >= opt3 - 1e-10


@pytest.mark.oracle
def test_oracle_validation_errors():
    D = np.zeros((5, 5), dtype=np.float64)
    with pytest.raises(ValueError):
        ou.oracle_exact_ilp(D, k=0)
    with pytest.raises(ValueError):
        ou.oracle_exact_ilp(D, k=6)
    with pytest.raises(ValueError):
        ou.oracle_total_deviation(D, np.array([0, 0], dtype=np.int64))
    with pytest.raises(ValueError):
        ou.oracle_total_deviation(D, np.array([5], dtype=np.int64))
    with pytest.raises(ValueError):
        ou.oracle_total_deviation(D, np.array([0], dtype=np.int64), sample_weight=np.array([-1, 1, 1, 1, 1]))
    D_neg = D.copy()
    D_neg[0, 1] = -0.5
    with pytest.raises(ValueError):
        ou.oracle_exact_1medoid(D_neg)
    D_nan = D.copy()
    D_nan[1, 1] = np.nan
    with pytest.raises(ValueError):
        ou.oracle_classic_pam(D_nan, k=2)


@pytest.mark.oracle
def test_oracle_all_9_generators():
    X_blobs, y_blobs = ou.make_gaussian_blobs(n=100, k=4, d=6)
    assert X_blobs.shape == (100, 6) and len(np.unique(y_blobs)) == 4

    X_off, _ = ou.make_offset_data(n=60, k=3, d=4, offset=1e5)
    assert np.abs(X_off.mean() - 1e5) < 1e3

    X_out, y_out = ou.make_outlier_cluster_data(n_main=1998, n_outlier=2, d=8, outlier_dist=1000.0)
    assert X_out.shape == (2000, 8) and int(np.sum(y_out == 2)) == 2

    X_ring = ou.make_symmetric_ring(n=200, radius=10.0, d=2)
    assert X_ring.shape == (200, 2)
    assert np.allclose(np.linalg.norm(X_ring, axis=1), 10.0, atol=1e-4)

    X_bi, y_bi = ou.make_bimodal_70_30(n=100, d=4)
    assert X_bi.shape == (100, 4) and int(np.sum(y_bi == 0)) == 70

    X_sph = ou.make_hollow_sphere(n=120, d=10, radius=1.0)
    assert X_sph.shape == (120, 10)
    assert np.allclose(np.linalg.norm(X_sph, axis=1), 1.0, atol=1e-12)

    D_asym = ou.make_asymmetric_dissimilarity(n=20)
    assert D_asym.shape == (20, 20)
    assert np.allclose(np.diag(D_asym), 0.0)
    assert not np.allclose(D_asym, D_asym.T)

    X_hk, y_hk = ou.make_high_k_blobs(n=500, k=50, d=8)
    assert X_hk.shape == (500, 8) and len(np.unique(y_hk)) == 50

    X_dup = ou.make_duplicate_heavy_data(n=100, n_unique=5, d=4)
    assert X_dup.shape == (100, 4) and len(np.unique(X_dup, axis=0)) <= 5


@pytest.mark.oracle
def test_oracle_cosine_extreme_scale_no_overflow():
    X = np.array(
        [
            [1e160, 1e160, 0.0],
            [1e160, -1e160, 0.0],
            [0.0, 0.0, 0.0],
            [1e-16, 0.0, 0.0],
            [1e-14, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        D = ou.oracle_pairwise_distances(X, metric="cosine")

    assert np.all(np.isfinite(D))
    assert np.isclose(D[0, 0], 0.0, atol=1e-12)
    assert np.isclose(D[0, 1], 1.0, atol=1e-12)
    assert np.isclose(D[0, 2], 1.0, atol=1e-12)
    assert np.isclose(D[2, 3], 0.0, atol=1e-12)
    assert np.isclose(D[2, 4], 1.0, atol=1e-12)
    assert np.isclose(D[0, 4], 1.0 - 1.0 / np.sqrt(2.0), atol=1e-12)
