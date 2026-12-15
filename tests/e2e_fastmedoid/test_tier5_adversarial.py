# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 5 white-box adversarial & contract regression tests (`test_t5_01`..`test_t5_05`)."""

from __future__ import annotations

import numpy as np
import pytest

import fastmedoid as fm
import oracle_helpers as oh
from fastmedoid import _fastmedoid_rs as rs


@pytest.mark.tier2
def test_t5_01_certified_large_epsilon_and_dual_bridge_theorem7_bounds() -> None:
    """Bug 1 & Bug 2 regression: certified=True never degrades on eps>=1; Theorem 7(1)&(3) hold."""
    rng = np.random.default_rng(10)
    X = rng.normal(size=(400, 6))

    est = fm.FastMedoid(
        n_clusters=2, method="coreset", certified=True, epsilon=10.0, random_state=0
    ).fit(X)
    diag = est.result_.diagnostics
    oh.assert_regime2_diagnostics(diag, certified_expected=True)
    assert int(diag["coreset_size"]) == len(X)
    assert float(diag["effective_epsilon"]) == pytest.approx(0.0, abs=1e-12)
    assert float(diag["dual_lower_bound"]) <= est.result_.total_deviation + 1e-9

    bc = rs.build_boosted_sensitivity_coreset(
        X, 2, metric="euclidean", epsilon=10.0, certified=True, seed=0
    )
    assert bc["is_certified_coreset"] is True
    assert bc["is_exact"] is True
    assert len(bc["indices"]) == len(X)

    # Full-X (m == n, w_core == w_full): Theorem 7(3) direct L_X <= OPT(X)
    db_full = rs.dual_bridge_escape_and_bound(
        X,
        bc["indices"],
        bc["weights"],
        np.ones(400, dtype=np.float64),
        np.array([0, 1], dtype=np.int64),
        metric="euclidean",
        r_w=bc["r_w"],
        epsilon_eff=0.5,
        is_certified_coreset=True,
        upgrade_to_full_x=True,
    )
    assert db_full["certificate_pool"] == "X"
    assert db_full["dual_lower_bound"] >= db_full["L_X"] - 1e-6
    assert db_full["dual_lower_bound"] <= db_full["total_deviation"] + 1e-9

    # Subsampled coreset (m < n): Theorem 7(1) r_w * L_X / (1 + eps_eff) preserves DL <= OPT(X)
    X_out = np.zeros((100, 2), dtype=np.float64)
    X_out[:99] = rng.normal(scale=0.1, size=(99, 2))
    X_out[99] = [100.0, 0.0]
    r_opt = rs.solve(X_out, 2, metric="euclidean", seed=0)
    bc_sub = rs.build_boosted_sensitivity_coreset(
        X_out, 2, metric="euclidean", epsilon=0.5, coreset_cap=4, seed=54
    )
    db_sub = rs.dual_bridge_escape_and_bound(
        X_out,
        bc_sub["indices"],
        bc_sub["weights"],
        np.ones(100, dtype=np.float64),
        r_opt[0],
        metric="euclidean",
        r_w=bc_sub["r_w"],
        epsilon_eff=bc_sub["epsilon_eff"],
        is_certified_coreset=False,
        upgrade_to_full_x=True,
    )
    assert db_sub["certificate_pool"] == "X"
    assert db_sub["dual_lower_bound"] <= r_opt[2] + 1e-9
    expected_lb = max(
        0.0,
        bc_sub["r_w"] * db_sub["L_W"] / (2.0 * (1.0 + bc_sub["epsilon_eff"])),
        bc_sub["r_w"] * db_sub["L_X"] / (1.0 + bc_sub["epsilon_eff"]),
    )
    assert db_sub["dual_lower_bound"] == pytest.approx(expected_lb, rel=1e-12, abs=1e-12)


@pytest.mark.tier2
def test_t5_02_certified_is_metric_false_duplicates_rejected() -> None:
    """Bug 3 regression: certified=True + is_metric=False fails consistently even when u <= k."""
    rng = np.random.default_rng(11)
    X_dup = np.repeat(rng.normal(size=(3, 4)), 10, axis=0)
    for method in ("auto", "coreset"):
        with pytest.raises(ValueError, match="certified=True"):
            fm.FastMedoid(
                n_clusters=3,
                metric="euclidean",
                method=method,
                is_metric=False,
                certified=True,
                random_state=0,
            ).fit(X_dup)


@pytest.mark.tier2
def test_t5_03_sparse_weights_lt_k_all_regimes_and_direct_solvers() -> None:
    """< k positive sample weights across Regimes 1/2/3 and direct solvers match exact 0.0 TD."""
    rng = np.random.default_rng(20)
    X = rng.normal(size=(120, 6))
    w = np.zeros(120, dtype=np.float64)
    w[[0, 10, 20]] = [100.0, 50.0, 1.0]
    for cfg in (
        fm.RegimeConfig(regime1_max_n=200),
        fm.RegimeConfig(regime1_max_n=30, high_k_min_n=500),
        fm.RegimeConfig(regime1_max_n=30, high_k_min_n=50),
    ):
        est = fm.FastMedoid(
            n_clusters=8, metric="euclidean", config=cfg, random_state=0
        ).fit(X, sample_weight=w)
        assert len(np.unique(est.medoid_indices_)) == 8
        assert est.result_.total_deviation == pytest.approx(0.0, abs=1e-9)

    r_bip = rs.bipartite_pam(
        X, np.array([0, 10, 20, 30, 40], dtype=np.int64), np.array([10.0, 5.0, 1.0, 0.0, 0.0]), k=4
    )
    assert len(np.unique(r_bip[0])) == 4 and r_bip[2] == pytest.approx(0.0, abs=1e-9)

    r_hk = rs.high_k_medoids(X, 8, metric="euclidean", sample_weight=w, random_state=0)
    assert len(np.unique(r_hk[0])) == 8 and r_hk[2] == pytest.approx(0.0, abs=1e-9)

    r_cb = rs.cv_bandit_swap(
        X, np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64), metric="euclidean", weights=w, seed=0
    )
    assert len(np.unique(r_cb[0])) == 8 and r_cb[2] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.tier2
def test_t5_04_f32_d64_dc_offset_near_collinear_cosine_and_mixed_strided() -> None:
    """Higham f32 d=64 DC=1e4, near-collinear cosine, and strided readonly pairwise_distances."""
    rng = np.random.default_rng(12)
    X32 = (1e4 + rng.normal(scale=0.5, size=(120, 64))).astype(np.float32)
    X64 = X32.astype(np.float64)
    D_euc = oh.oracle_pairwise_distances(X64, metric="euclidean")
    r = rs.solve(X32, 4, metric="euclidean", seed=0)
    ref = float(np.sum(np.min(D_euc[:, r[0]], axis=1)))
    assert r[2] == pytest.approx(ref, rel=1e-6, abs=1e-6)

    X_col32 = (
        np.ones((1, 64), dtype=np.float32)
        + rng.normal(scale=1e-4, size=(80, 64)).astype(np.float32)
    ).astype(np.float32)
    D_cos = rs.pairwise_distances(X_col32, metric="cosine")
    assert np.min(D_cos) >= -1e-12
    D_cos_ref = oh.oracle_pairwise_distances(X_col32.astype(np.float64), metric="cosine")
    assert np.allclose(D_cos, D_cos_ref, rtol=1e-5, atol=1e-6)

    big32 = np.zeros((60, 16), dtype=np.float32)
    big32[::2, ::2] = rng.normal(size=(30, 8)).astype(np.float32)
    X_s = big32[::2, ::2]
    X_s.flags.writeable = False
    X_b = rng.normal(size=(10, 8))
    for metric in ("euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine"):
        got = rs.pairwise_distances(X_s, X_b, metric=metric)
        exp = oh.oracle_pairwise_distances(X_s.astype(np.float64), X_b, metric=metric)
        assert np.allclose(got, exp, rtol=1e-4, atol=1e-4)


@pytest.mark.tier2
def test_t5_05_identical_signed_zero_nonmetric_nonzero_diag_and_empty_cluster_snap() -> None:
    """Identical/-0.0 direct solvers, asymmetric nonzero-diag precomputed D, and empty cluster snap."""
    X_sz = np.zeros((40, 4), dtype=np.float64)
    X_sz[1::2] = -0.0
    init = np.array([0, 1, 2, 3], dtype=np.int64)
    for fn in (
        lambda: rs.trishell_fast_pam1(X_sz, 4, metric="euclidean", init=init),
        lambda: rs.batched_faster_pam(X_sz, 4, metric="euclidean", init=init),
        lambda: rs.cv_bandit_swap(X_sz, init, metric="euclidean", max_iters=2, seed=0),
        lambda: rs.high_k_medoids(X_sz, 4, metric="euclidean", random_state=0),
    ):
        out = fn()
        assert len(np.unique(out[0])) == 4 and out[2] == pytest.approx(0.0, abs=1e-12)

    rng = np.random.default_rng(5)
    D_nz = rng.uniform(0.1, 10.0, size=(35, 35))
    D_nz[0, 0] = 5.0
    r_nz = rs.solve(D_nz, 4, metric="precomputed", is_metric=False, seed=0)
    ref_nz, _ = oh.oracle_total_deviation(D_nz, r_nz[0], metric="precomputed")
    assert r_nz[2] == pytest.approx(ref_nz, rel=1e-9, abs=1e-9)

    X20 = rng.normal(size=(20, 4))
    snapped = rs.snap_clusters_to_medoids(
        X20,
        np.array([0] * 10 + [2] * 10, dtype=np.int64),
        np.array([0, 5, 10], dtype=np.int64),
    )
    assert len(np.unique(snapped)) == 3
    meds_b, costs_b, exact_b = rs.batched_1medoid_exact(
        X20, np.array([0, 0, 5, 15], dtype=np.int64), np.arange(15, dtype=np.int64)
    )
    assert meds_b[0] == -1 and np.isnan(costs_b[0]) and bool(exact_b[0]) is False
