# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Milestone M2: TriShell-FastPAM, Bipartite PAM, & Batched 1-Medoid Exact."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from fast_kmedoids import backends, exact, pruning
from fastmedoid._v2_legacy import exact as legacy_exact


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pairwise_oracle(X_a: np.ndarray, X_b: np.ndarray, metric: str) -> np.ndarray:
    if metric == "euclidean":
        return cdist(X_a, X_b, metric="euclidean")
    if metric == "sqeuclidean":
        return cdist(X_a, X_b, metric="sqeuclidean")
    if metric == "manhattan":
        return cdist(X_a, X_b, metric="cityblock")
    if metric == "chebyshev":
        return cdist(X_a, X_b, metric="chebyshev")
    if metric == "cosine":
        U_a, z_a = backends._prepare_cosine_unit(np.asarray(X_a, dtype=np.float64))
        U_b, z_b = backends._prepare_cosine_unit(np.asarray(X_b, dtype=np.float64))
        sim = np.clip(U_a @ U_b.T, -1.0, 1.0)
        out = np.clip(1.0 - sim, 0.0, 2.0)
        any_z = z_a[:, None] | z_b[None, :]
        return np.where(any_z, np.where(z_a[:, None] & z_b[None, :], 0.0, 1.0), out)
    raise ValueError(metric)


def _assert_bipartite_1swap_optimum(
    D_wc: np.ndarray, res, w: np.ndarray, tol: float = 1e-9
) -> None:
    m_cli, n_cand = D_wc.shape
    meds = res.medoid_indices
    k = len(meds)
    med_set = set(meds.tolist())
    td = float(np.sum(w * np.min(D_wc[:, meds], axis=1)))
    assert np.isclose(res.total_deviation, td, rtol=1e-11, atol=1e-11)
    thresh = -tol * max(1.0, td)
    for slot in range(k):
        others = np.delete(meds, slot)
        for cand in range(n_cand):
            if cand in med_set:
                continue
            trial = np.append(others, cand)
            trial_td = float(np.sum(w * np.min(D_wc[:, trial], axis=1)))
            assert (trial_td - td) >= thresh - 1e-11


def _assert_exact_parity(res_a, res_b) -> None:
    assert np.array_equal(res_a.medoid_indices, res_b.medoid_indices)
    assert np.array_equal(res_a.labels, res_b.labels)
    assert res_a.n_iter == res_b.n_iter
    assert np.isclose(res_a.total_deviation, res_b.total_deviation, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 1. TriShell-FastPAM Bit-Exact FastPAM1 Parity (p=1 & p=2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev", "sqeuclidean", "cosine"])
@pytest.mark.parametrize("matrix_free", [False, True])
def test_trishell_bit_exact_fast_pam1_parity_all_metrics(metric: str, matrix_free: bool):
    rng = np.random.default_rng(3001)
    # Mix separated blobs, overlapping high-d core, zero-norm & small-angle cosine rows
    X = np.vstack(
        [
            rng.normal(0.0, 0.5, size=(30, 10)),
            rng.normal(6.0, 0.7, size=(30, 10)),
            rng.normal(-5.0, 1.5, size=(30, 10)),
        ]
    )
    if metric == "cosine":
        X[0] = 0.0
        X[1] = 0.0
        X[2] = np.array([1.0, 1e-5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        X[3] = np.array([1.0, 5e-5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Pareto weights with >30% zero-weight rows
    w = rng.pareto(a=2.0, size=90) + 0.1
    w[::3] = 0.0

    init_meds = np.array([5, 35, 65, 80], dtype=np.int64)
    res_tri = exact.trishell_fast_pam1(
        X, k=4, metric=metric, init=init_meds, weights=w, device="cpu", matrix_free=matrix_free
    )
    res_fp1 = exact.fast_pam1(
        X,
        k=4,
        metric=metric,
        init=init_meds,
        weights=w,
        device="cpu",
        matrix_free=matrix_free,
        use_trishell=False,
    )
    res_cls = exact.classic_pam(
        X, k=4, metric=metric, init=init_meds, weights=w, device="cpu", matrix_free=matrix_free
    )

    assert res_tri.regime_used == "regime1_trishell_fast_pam1"
    assert res_fp1.regime_used == "regime1_fast_pam1"
    _assert_exact_parity(res_tri, res_fp1)
    _assert_exact_parity(res_tri, res_cls)


def test_trishell_precomputed_certified_parity():
    rng = np.random.default_rng(3002)
    X = rng.normal(size=(55, 6))
    D = cdist(X, X, metric="euclidean")
    w = rng.uniform(0.2, 4.0, size=55)
    w[:8] = 0.0

    res_tri = exact.trishell_fast_pam1(
        D, k=5, metric="precomputed", init="build", weights=w, is_metric=True
    )
    res_fp1 = exact.fast_pam1(
        D, k=5, metric="precomputed", init="build", weights=w, is_metric=True, use_trishell=False
    )
    res_cls = exact.classic_pam(D, k=5, metric="precomputed", init="build", weights=w)

    assert res_tri.regime_used == "regime1_trishell_fast_pam1"
    _assert_exact_parity(res_tri, res_fp1)
    _assert_exact_parity(res_tri, res_cls)


# ---------------------------------------------------------------------------
# 2. Adversarial Tie-Chain, Grid, Ring, & Regime 0 / Duplicate Boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tol", [1e-9, 0.0])
def test_trishell_adversarial_tie_chain_grid_ring_and_near_ties(tol: float):
    # 5x5 grid
    gx, gy = np.meshgrid(np.arange(5), np.arange(5))
    X_grid = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)
    for metric in ("euclidean", "manhattan", "sqeuclidean"):
        rt = exact.trishell_fast_pam1(X_grid, k=3, metric=metric, init="build", tol=tol, device="cpu")
        rf = exact.fast_pam1(
            X_grid, k=3, metric=metric, init="build", tol=tol, device="cpu", use_trishell=False
        )
        rc = exact.classic_pam(X_grid, k=3, metric=metric, init="build", tol=tol, device="cpu")
        _assert_exact_parity(rt, rf)
        _assert_exact_parity(rt, rc)

    # Symmetric ring on S^1
    angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    X_ring = np.column_stack([np.cos(angles), np.sin(angles)])
    for metric in ("euclidean", "cosine"):
        rt_r = exact.trishell_fast_pam1(X_ring, k=4, metric=metric, init="build", tol=tol, device="cpu")
        rf_r = exact.fast_pam1(
            X_ring, k=4, metric=metric, init="build", tol=tol, device="cpu", use_trishell=False
        )
        _assert_exact_parity(rt_r, rf_r)

    # Planted 1e-13 near-tie symmetric metric matrix with tie-chain (k=3, n=12)
    rng = np.random.default_rng(3003)
    for t in range(15):
        n = 14
        base = rng.integers(1, 4, size=(7, 7)).astype(np.float64)
        D_base = np.block([[base, base], [base, base]])
        # Shift by +4.0 off-diagonal to guarantee triangle inequality holds strictly
        D = 0.5 * (D_base + D_base.T) + 4.0 + rng.uniform(-1e-13, 1e-13, size=(n, n))
        np.fill_diagonal(D, 0.0)
        w = rng.uniform(0.5, 2.0, size=n) if t % 2 else None
        rt_n = exact.trishell_fast_pam1(
            D, k=3, metric="precomputed", init="build", weights=w, tol=tol, is_metric=True
        )
        rf_n = exact.fast_pam1(
            D,
            k=3,
            metric="precomputed",
            init="build",
            weights=w,
            tol=tol,
            is_metric=True,
            use_trishell=False,
        )
        _assert_exact_parity(rt_n, rf_n)


def test_trishell_regime0_boundaries_and_duplicates():
    rng = np.random.default_rng(3004)
    X = rng.normal(size=(10, 4))
    w = rng.uniform(0.5, 2.0, size=10)
    for k_val in (1, 2, 8, 9, 10):
        rt = exact.trishell_fast_pam1(X, k=k_val, metric="euclidean", init="build", weights=w, device="cpu")
        rf = exact.fast_pam1(
            X, k=k_val, metric="euclidean", init="build", weights=w, device="cpu", use_trishell=False
        )
        _assert_exact_parity(rt, rf)

    # Duplicates: u <= k and u > k
    X_u2 = np.vstack([np.zeros((8, 3)), np.ones((8, 3)) * 4.0])
    r_dup = exact.trishell_fast_pam1(X_u2, k=3, metric="euclidean", random_state=0)
    assert r_dup.regime_used == "regime0_duplicates"
    assert r_dup.total_deviation == 0.0
    assert len(np.unique(r_dup.medoid_indices)) == 3

    anchors = rng.normal(size=(7, 3))
    X_rep = anchors[np.repeat(np.arange(7), 6)]
    w_rep = rng.uniform(0.5, 2.0, size=42)
    rt_rep = exact.trishell_fast_pam1(X_rep, k=3, metric="cosine", weights=w_rep, random_state=1)
    rf_rep = exact.fast_pam1(X_rep, k=3, metric="cosine", weights=w_rep, random_state=1, use_trishell=False)
    _assert_exact_parity(rt_rep, rf_rep)


# ---------------------------------------------------------------------------
# 3. Strict is_metric Gating & Routing Invariants
# ---------------------------------------------------------------------------


def test_trishell_is_metric_gating_and_routing():
    rng = np.random.default_rng(3005)
    X = rng.normal(size=(30, 4))

    # is_metric=False explicitly opts out to unpruned FastPAM1 (Assumption A3)
    for metric in ("euclidean", "manhattan", "sqeuclidean", "cosine"):
        r_opt_out = exact.fast_pam1(X, k=4, metric=metric, init="build", is_metric=False)
        assert r_opt_out.regime_used == "regime1_fast_pam1"
        r_tri_opt_out = exact.trishell_fast_pam1(X, k=4, metric=metric, init="build", is_metric=False)
        assert r_tri_opt_out.regime_used == "regime1_fast_pam1"
        r_cls = exact.classic_pam(X, k=4, metric=metric, init="build", is_metric=False)
        _assert_exact_parity(r_opt_out, r_cls)

    # Triangle-inequality-violating precomputed D_bad with is_metric=False & None
    D_bad = np.array(
        [
            [0.0, 1.0, 1.0, 100.0, 100.0, 100.0],
            [1.0, 0.0, 1.0, 100.0, 100.0, 100.0],
            [1.0, 1.0, 0.0, 100.0, 100.0, 100.0],
            [100.0, 100.0, 100.0, 0.0, 1.0, 1.0],
            [100.0, 100.0, 100.0, 1.0, 0.0, 1.0],
            [100.0, 100.0, 100.0, 1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    D_bad[0, 3] = D_bad[3, 0] = 0.01  # shortcut violating triangle inequality
    for im in (None, False):
        r_bad = exact.fast_pam1(D_bad, k=2, metric="precomputed", init="build", is_metric=im)
        assert r_bad.regime_used == "regime1_fast_pam1"
        r_cls_bad = exact.classic_pam(D_bad, k=2, metric="precomputed", init="build", is_metric=im)
        _assert_exact_parity(r_bad, r_cls_bad)

    with pytest.raises(ValueError):
        exact.fast_pam1(D_bad, k=2, metric="precomputed", is_metric=True)

    # sqeuclidean and cosine with is_metric=None auto-route to p=2 TriShell
    for m_p2 in ("sqeuclidean", "cosine"):
        r_auto = exact.fast_pam1(X, k=4, metric=m_p2, init="build", is_metric=None)
        assert r_auto.regime_used == "regime1_trishell_fast_pam1"


# ---------------------------------------------------------------------------
# 4. Theorem 2 Shell Lower Bound Soundness & Zero-Steal Eval Reduction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric,p", [("euclidean", 1), ("manhattan", 1), ("sqeuclidean", 2), ("cosine", 2)])
def test_trishell_lb_soundness_and_zero_steal_pruning(metric: str, p: int):
    rng = np.random.default_rng(3006)
    # Include straddling distances, extreme outlier scale 1e5, and zero-norm cosine rows
    X = np.vstack(
        [
            rng.normal(0.0, 1.0, size=(40, 6)),
            rng.normal(4.0, 2.0, size=(40, 6)),
            rng.normal(-3.0, 1.5, size=(39, 6)),
            np.full((1, 6), 1e4),
        ]
    )
    if metric == "cosine":
        X[0] = 0.0
        X[40] = 0.0
    w = rng.uniform(0.2, 3.0, size=120)
    w[:5] = 0.0

    D = _pairwise_oracle(X, X, metric)
    meds = np.array([10, 50, 90, 119], dtype=np.int64)
    is_med = np.zeros(120, dtype=bool)
    is_med[meds] = True
    cands = np.where(~is_med)[0]

    sub = D[:, meds]
    n1 = np.argmin(sub, axis=1)
    d1 = sub[np.arange(120), n1]
    sub_c = sub.copy()
    sub_c[np.arange(120), n1] = np.inf
    n2 = np.argmin(sub_c, axis=1)
    d2 = sub_c[np.arange(120), n2]

    if p == 1:
        rho_mat = D
    elif metric == "sqeuclidean":
        rho_mat = _pairwise_oracle(X, X, "euclidean")
    else:
        rho_mat = backends.cosine_half_chord_pairwise(X)

    rho1 = rho_mat[np.arange(120), meds[n1]]
    rho2 = rho_mat[np.arange(120), meds[n2]]
    shells = backends.trishell_pack_shells(n1, d1, d2, rho1, rho2, w, k=4)
    r_mat = np.ascontiguousarray(rho_mat[np.ix_(cands, meds)])
    lb_mat, _, _ = backends.trishell_compute_lb(r_mat, p=p, eps_scale=1e-11, shells=shells)

    # Exact Classic PAM swap deltas (k, n_cand)
    delta_T = np.empty((len(cands), 4), dtype=np.float64)
    backends.classic_pam_swap_deltas(np.ascontiguousarray(D[:, cands].T), n1, d1, d2, w, delta_T)
    assert np.all(lb_mat <= delta_T.T + 1e-11)

    # Zero-steal pruning check on gamma-separated 4 x 100 blobs
    X_sep = np.vstack(
        [
            rng.normal(loc=50.0 * c, scale=0.4, size=(100, 8))
            for c in np.eye(4, 8)
        ]
    )
    if metric == "cosine":
        X_sep = np.vstack(
            [
                rng.normal(loc=10.0 * np.eye(4, 8)[c], scale=0.05, size=(100, 8))
                for c in range(4)
            ]
        )
    r_tri = exact.trishell_fast_pam1(X_sep, k=4, metric=metric, init="lab", random_state=7, device="cpu")
    r_unp = exact.fast_pam1(
        X_sep, k=4, metric=metric, init="lab", random_state=7, device="cpu", use_trishell=False
    )
    _assert_exact_parity(r_tri, r_unp)
    # Separated clusters prune non-owner evals -> per-sweep evals << n^2 and total << unpruned FastPAM1
    assert r_tri.n_distance_evals < 0.5 * r_unp.n_distance_evals
    assert (r_tri.n_distance_evals / (r_tri.n_iter + 1)) < 0.4 * (400 * 400)


# ---------------------------------------------------------------------------
# 5. Bipartite Client-vs-Candidate Mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "sqeuclidean", "cosine"])
def test_bipartite_pam_parity_and_star_hub_trap(metric: str):
    rng = np.random.default_rng(3007)
    # Star-hub trap: 1 hub at origin (only in candidate pool X, absent from client coreset W)
    # surrounded by 30 unit-circle leaves in W
    angles = np.linspace(0.0, 2.0 * math.pi, 30, endpoint=False)
    if metric == "cosine":
        X_leaves = np.column_stack([np.ones(30), 0.3 * np.cos(angles), 0.3 * np.sin(angles), np.zeros(30)])
        hub = np.array([[1.0, 0.0, 0.0, 0.0]])
        X_leaves[0] = 0.0  # zero-norm client safety
    else:
        X_leaves = np.column_stack([np.cos(angles), np.sin(angles), np.zeros((30, 2))])
        hub = np.array([[0.0, 0.0, 0.0, 0.0]])
    X_pool = np.vstack([X_leaves, hub])
    w_cli = rng.uniform(0.5, 2.5, size=30)

    # Restricted W-only k=1 vs Bipartite (W, X_pool) k=1
    res_w_only = exact.trishell_fast_pam1(X_leaves, k=1, metric=metric, weights=w_cli)
    res_bip_1 = exact.bipartite_pam(X_leaves, X_pool, k=1, metric=metric, weights=w_cli)
    assert res_bip_1.medoid_indices.tolist() == [30]
    assert res_bip_1.total_deviation < res_w_only.total_deviation - 1e-6

    # General bipartite k=3 (m < n_cand and m > n_cand) with TriShell vs unpruned FastPAM1
    X_cli = rng.normal(size=(45, 6))
    X_cand = rng.normal(size=(65, 6))
    if metric == "cosine":
        X_cli[0] = 0.0
        X_cand[1] = 0.0
    w = rng.uniform(0.5, 2.0, size=45)
    w[2] = 0.0

    D_wc = _pairwise_oracle(X_cli, X_cand, metric)
    init_bip = np.array([0, 20, 50], dtype=np.int64)
    r_bip_tri = exact.bipartite_pam(
        X_cli, X_cand, k=3, metric=metric, weights=w, init=init_bip, use_trishell=True, device="cpu"
    )
    r_bip_unp = exact.bipartite_pam(
        X_cli, X_cand, k=3, metric=metric, weights=w, init=init_bip, use_trishell=False, device="cpu"
    )
    r_bip_fp = exact.bipartite_pam(
        X_cli, X_cand, k=3, metric=metric, weights=w, init=init_bip, method="faster_pam", batch_size=8, device="cpu"
    )
    r_bip_nm = exact.bipartite_pam(
        X_cli, X_cand, k=3, metric=metric, weights=w, init=init_bip, is_metric=False, device="cpu"
    )
    assert r_bip_tri.regime_used == "regime2_bipartite_pam"
    assert r_bip_unp.regime_used == "regime2_bipartite_pam"
    assert r_bip_nm.regime_used == "regime2_bipartite_pam"
    _assert_exact_parity(r_bip_tri, r_bip_unp)
    _assert_exact_parity(r_bip_tri, r_bip_nm)
    _assert_bipartite_1swap_optimum(D_wc, r_bip_tri, w)
    _assert_bipartite_1swap_optimum(D_wc, r_bip_fp, w)


def test_bipartite_edge_cases_k_boundaries_duplicates_precomputed_and_1d_cands():
    rng = np.random.default_rng(3008)
    X_cli = rng.normal(size=(16, 4))
    X_cand = rng.normal(size=(10, 4))
    w = rng.uniform(0.5, 2.0, size=16)
    D_wc = _pairwise_oracle(X_cli, X_cand, "euclidean")

    # k in {1, n_cand - 1, n_cand}
    for k_val in (1, 9, 10):
        rb_f = exact.bipartite_pam(X_cli, X_cand, k=k_val, metric="euclidean", weights=w)
        rb_p = exact.bipartite_pam(D_wc, None, k=k_val, metric="precomputed", weights=w)
        assert np.array_equal(rb_f.medoid_indices, rb_p.medoid_indices)
        assert np.isclose(rb_f.total_deviation, rb_p.total_deviation, rtol=1e-12, atol=1e-12)
        if k_val == 10:
            # Bipartite k == n_cand has TD > 0 when clients != candidates
            assert rb_f.total_deviation > 0.0

    # Duplicate clients with u_clients <= k must NOT return TD=0 when clients != candidates
    X_cli_dup = np.repeat(X_cli[:2], 8, axis=0)
    r_dup = exact.bipartite_pam(X_cli_dup, X_cand, k=3, metric="euclidean")
    D_dup_wc = _pairwise_oracle(X_cli_dup, X_cand, "euclidean")
    assert r_dup.total_deviation > 0.0
    _assert_bipartite_1swap_optimum(D_dup_wc, r_dup, np.ones(16))

    # 1D candidate index subset on fast_pam1 / faster_pam
    X_all = rng.normal(size=(40, 4))
    cand_subset = np.array([2, 5, 9, 14, 21, 28, 33, 39], dtype=np.int64)
    r_sub1 = exact.fast_pam1(X_all, k=3, metric="euclidean", candidates=cand_subset, init="build")
    r_sub2 = exact.faster_pam(X_all, k=3, metric="euclidean", candidates=cand_subset, random_state=0)
    assert set(r_sub1.medoid_indices.tolist()).issubset(set(cand_subset.tolist()))
    assert set(r_sub2.medoid_indices.tolist()).issubset(set(cand_subset.tolist()))
    D_all = _pairwise_oracle(X_all, X_all, "euclidean")
    td_sub1 = float(np.sum(np.min(D_all[:, r_sub1.medoid_indices], axis=1)))
    assert np.isclose(r_sub1.total_deviation, td_sub1, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 6. trimed_1medoid Small/Large & batched_1medoid_exact (CSR)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev"])
def test_trimed_small_and_large_boundary_sizes(metric: str):
    rng = np.random.default_rng(3009)
    for m in (1, 2, 15, 100, 511, 512, 513, 650):
        X = rng.normal(0.0, 1.5, size=(m, 5)) + 1e5
        w = rng.uniform(0.2, 3.0, size=m)
        if m >= 5:
            w[:3] = 0.0
        D_ref = _pairwise_oracle(X, X, metric)
        ref_costs = w @ D_ref
        ref_cost = float(np.min(ref_costs))

        idx, cost = pruning.trimed_1medoid(X, metric=metric, is_metric=True, weights=w)
        assert 0 <= idx < m
        assert np.isclose(cost, ref_cost, rtol=1e-9, atol=1e-9)
        assert np.isclose(float(ref_costs[idx]), ref_cost, rtol=1e-9, atol=1e-9)

        if m in (15, 512, 513):
            idx_d, cost_d = pruning.trimed_1medoid(D_ref, metric="precomputed", is_metric=True, weights=w)
            assert np.isclose(cost_d, ref_cost, rtol=1e-9, atol=1e-9)
            assert np.isclose(float(ref_costs[idx_d]), ref_cost, rtol=1e-9, atol=1e-9)


def test_batched_1medoid_exact_csr_and_edge_cases():
    rng = np.random.default_rng(3010)
    sizes = [0, 1, 2, 10, 100, 512, 700, 8]
    # Note: last cluster (size 8) will have all-zero weights
    n_tot = sum(sizes)
    X = rng.normal(size=(n_tot, 6)) + 1e4
    w = rng.uniform(0.5, 3.0, size=n_tot)
    perm = rng.permutation(n_tot).astype(np.int64)
    offsets = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=offsets[1:])
    w[perm[offsets[7] : offsets[8]]] = 0.0  # W_7 == 0 cluster

    for metric in ("euclidean", "manhattan", "chebyshev"):
        D_all = _pairwise_oracle(X, X, metric)
        meds, costs, handled = pruning.batched_1medoid_exact(
            X, offsets, perm, metric=metric, is_metric=True, weights=w, max_cluster_size=512, fallback_trimed=False
        )
        assert meds.dtype == np.int64 and costs.dtype == np.float64 and handled.dtype == bool
        # m_j == 0 and m_j == 700 (> 512) unhandled
        assert handled.tolist() == [False, True, True, True, True, True, False, True]
        assert meds[0] == -1 and meds[6] == -1
        # All-zero-weight cluster -> deterministic first member, cost 0.0, handled=True
        assert meds[7] == perm[offsets[7]] and costs[7] == 0.0

        for j in (1, 2, 3, 4, 5):
            members = perm[offsets[j] : offsets[j + 1]]
            sub_costs = w[members] @ D_all[np.ix_(members, members)]
            ref_c = float(np.min(sub_costs))
            assert meds[j] in set(members.tolist())
            assert np.isclose(costs[j], ref_c, rtol=1e-9, atol=1e-9)
            actual_c = float(np.dot(w[members], D_all[members, meds[j]]))
            assert np.isclose(actual_c, ref_c, rtol=1e-9, atol=1e-9)

        # fallback_trimed=True solves m_j == 700 cluster too
        meds_fb, costs_fb, handled_fb = pruning.batched_1medoid_exact(
            X, offsets, perm, metric=metric, is_metric=True, weights=w, max_cluster_size=512, fallback_trimed=True
        )
        assert handled_fb.tolist() == [False, True, True, True, True, True, True, True]
        members6 = perm[offsets[6] : offsets[7]]
        sub_c6 = w[members6] @ D_all[np.ix_(members6, members6)]
        assert np.isclose(costs_fb[6], float(np.min(sub_c6)), rtol=1e-9, atol=1e-9)
        assert meds_fb[6] in set(members6.tolist())

    # Precomputed certified D
    D_euc = _pairwise_oracle(X, X, "euclidean")
    meds_p, costs_p, handled_p = pruning.batched_1medoid_exact(
        D_euc, offsets, perm, metric="precomputed", is_metric=True, weights=w, max_cluster_size=512, fallback_trimed=True
    )
    assert handled_p.tolist() == [False, True, True, True, True, True, True, True]
    for j in range(1, 7):
        members = perm[offsets[j] : offsets[j + 1]]
        sub_c = w[members] @ D_euc[np.ix_(members, members)]
        assert np.isclose(costs_p[j], float(np.min(sub_c)), rtol=1e-9, atol=1e-9)

    # Strict is_metric gate
    for bad_m in ("sqeuclidean", "cosine"):
        with pytest.raises(ValueError):
            pruning.batched_1medoid_exact(X, offsets, perm, metric=bad_m, is_metric=True)
    with pytest.raises(ValueError):
        pruning.batched_1medoid_exact(X, offsets, perm, metric="euclidean", is_metric=False)
    with pytest.raises(ValueError):
        pruning.batched_1medoid_exact(D_euc, offsets, perm, metric="precomputed", is_metric=False)


# ---------------------------------------------------------------------------
# 7. M2 Iteration 2 Regression Tests
# ---------------------------------------------------------------------------


def test_1d_candidates_with_duplicate_rows_max_ge_and_lt_u():
    rng = np.random.default_rng(4001)
    X_base = rng.normal(size=(8, 4))
    X_dup = np.vstack([X_base, X_base, X_base, X_base])  # n=32, u=8
    w = rng.uniform(0.5, 2.5, size=32)

    # Case 1: max(cand_idx) >= u
    cands_ge = np.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=np.int64)
    # Case 2: max(cand_idx) < u
    cands_lt = np.array([0, 2, 4, 5, 7], dtype=np.int64)

    for metric in ("euclidean", "cosine"):
        D_all = _pairwise_oracle(X_dup, X_dup, metric)
        for cands in (cands_ge, cands_lt):
            r_tri = exact.fast_pam1(
                X_dup, k=3, metric=metric, candidates=cands, init="build", weights=w, device="cpu", use_trishell=True
            )
            r_unp = exact.fast_pam1(
                X_dup, k=3, metric=metric, candidates=cands, init="build", weights=w, device="cpu", use_trishell=False
            )
            assert set(r_tri.medoid_indices.tolist()).issubset(set(cands.tolist()))
            assert np.array_equal(r_tri.medoid_indices, r_unp.medoid_indices)
            assert np.isclose(r_tri.total_deviation, r_unp.total_deviation, rtol=1e-12, atol=1e-12)
            td_chk = float(np.sum(w * np.min(D_all[:, r_tri.medoid_indices], axis=1)))
            assert np.isclose(r_tri.total_deviation, td_chk, rtol=1e-12, atol=1e-12)


def test_precomputed_bipartite_and_1d_cands_forced_low_ram_tiled_fallback(monkeypatch):
    rng = np.random.default_rng(4002)
    monkeypatch.setattr(legacy_exact, "_get_avail_ram", lambda: 100)

    # 1. Bipartite precomputed m_cli < n_cand (previously IndexError)
    Xc = rng.normal(size=(6, 4))
    Xk = rng.normal(size=(20, 4))
    Dwc = _pairwise_oracle(Xc, Xk, "euclidean")
    Dcc = _pairwise_oracle(Xk, Xk, "euclidean")
    Dcc = 0.5 * (Dcc + Dcc.T)
    np.fill_diagonal(Dcc, 0.0)
    r_tri_lt = legacy_exact.bipartite_pam(
        Dwc, None, k=3, metric="precomputed", init=np.array([15, 16, 17]), is_metric=True, tol=0.0,
        use_trishell=True, _D_cc_precomputed=Dcc,
    )
    r_unp_lt = legacy_exact.bipartite_pam(
        Dwc, None, k=3, metric="precomputed", init=np.array([15, 16, 17]), is_metric=True, tol=0.0,
        use_trishell=False, _D_cc_precomputed=Dcc,
    )
    _assert_exact_parity(r_tri_lt, r_unp_lt)
    _assert_bipartite_1swap_optimum(Dwc, r_tri_lt, np.ones(6, dtype=np.float64), tol=0.0)

    # 2. Bipartite precomputed m_cli >= n_cand (previously false pruning)
    Xk_sm = Xk[:5]
    Dwc_sm = _pairwise_oracle(Xc, Xk_sm, "euclidean")
    Dcc_sm = _pairwise_oracle(Xk_sm, Xk_sm, "euclidean")
    Dcc_sm = 0.5 * (Dcc_sm + Dcc_sm.T)
    np.fill_diagonal(Dcc_sm, 0.0)
    r_tri_ge = legacy_exact.bipartite_pam(
        Dwc_sm, None, k=2, metric="precomputed", init=np.array([0, 1]), is_metric=True, tol=0.0,
        use_trishell=True, _D_cc_precomputed=Dcc_sm,
    )
    r_unp_ge = legacy_exact.bipartite_pam(
        Dwc_sm, None, k=2, metric="precomputed", init=np.array([0, 1]), is_metric=True, tol=0.0,
        use_trishell=False, _D_cc_precomputed=Dcc_sm,
    )
    _assert_exact_parity(r_tri_ge, r_unp_ge)
    _assert_bipartite_1swap_optimum(Dwc_sm, r_tri_ge, np.ones(6, dtype=np.float64), tol=0.0)

    # 3. 1D candidates precomputed under low RAM (Reviewer Finding 2)
    pts = np.array([1000, 1001, 1002, 1003, 1004, 0, 1, 2, 3, 4], dtype=np.float64)[:, None]
    D_1d = np.abs(pts - pts.T)
    r_1d_tri = legacy_exact.fast_pam1(
        D_1d, k=2, metric="precomputed", init=np.array([5, 9]), candidates=np.array([5, 6, 7, 8, 9]),
        is_metric=True, use_trishell=True,
    )
    r_1d_unp = legacy_exact.fast_pam1(
        D_1d, k=2, metric="precomputed", init=np.array([5, 9]), candidates=np.array([5, 6, 7, 8, 9]),
        is_metric=True, use_trishell=False,
    )
    _assert_exact_parity(r_1d_tri, r_1d_unp)
    assert np.isclose(r_1d_tri.total_deviation, 4993.0, atol=1e-12)


def test_1d_candidates_full_D_metric_certification():
    pts = np.array([1000, 1001, 1002, 1003, 1004, 0, 1, 2, 3, 4], dtype=np.float64)[:, None]
    D_base = np.abs(pts - pts.T)
    cands = np.array([5, 6, 7, 8, 9], dtype=np.int64)

    # Case 1: Asymmetric outside D_cc (D_cc itself is strictly metric)
    D_asym = D_base.copy()
    D_asym[0, 5] = 0.0
    D_asym[0, 6] = 1000.0
    with pytest.raises(ValueError):
        exact.fast_pam1(D_asym, k=2, metric="precomputed", candidates=cands, is_metric=True)
    r_asym_none = exact.fast_pam1(D_asym, k=2, metric="precomputed", candidates=cands, is_metric=None)
    assert r_asym_none.regime_used in {"regime1_fast_pam1", "regime2_bipartite_pam"}
    assert "trishell" not in r_asym_none.regime_used

    # Case 2: Symmetric D that violates triangle inequality outside D_cc
    D_tri = D_base.copy()
    D_tri[0, 5] = D_tri[5, 0] = 0.0
    D_tri[0, 6] = D_tri[6, 0] = 1000.0
    with pytest.raises(ValueError):
        exact.fast_pam1(D_tri, k=2, metric="precomputed", candidates=cands, is_metric=True)
    r_tri_none = exact.fast_pam1(D_tri, k=2, metric="precomputed", candidates=cands, is_metric=None)
    assert r_tri_none.regime_used in {"regime1_fast_pam1", "regime2_bipartite_pam"}
    assert "trishell" not in r_tri_none.regime_used


@pytest.mark.parametrize("tol", [0.0, 1e-9])
@pytest.mark.parametrize("matrix_free", [False, True])
def test_float32_collinear_and_duplicate_convergence_parity(tol: float, matrix_free: bool):
    rng = np.random.default_rng(123)
    X = rng.normal(size=(1200, 32)).astype(np.float32)
    X[100:300] = np.float32(2.0) * X[:200]  # non-bitwise-identical collinear cosine rows
    X[300:320] = X[:20]  # exact duplicates

    r_tri = exact.trishell_fast_pam1(
        X, k=10, metric="cosine", init="lab", tol=tol, random_state=0, device="cpu", matrix_free=matrix_free
    )
    r_fp1 = exact.fast_pam1(
        X, k=10, metric="cosine", init="lab", tol=tol, random_state=0, device="cpu",
        matrix_free=matrix_free, use_trishell=False,
    )
    assert r_tri.converged is True
    assert r_fp1.converged is True
    _assert_exact_parity(r_tri, r_fp1)


def test_unseparated_high_d_gaussian_single_pass_eval_bound_and_parity():
    rng = np.random.default_rng(42)
    n, d, k = 600, 24, 10
    X = rng.normal(size=(n, d))

    for metric in ("euclidean", "cosine"):
        r_tri = exact.trishell_fast_pam1(
            X, k=k, metric=metric, init="lab", random_state=42, device="cpu", matrix_free=True
        )
        r_fp1 = exact.fast_pam1(
            X, k=k, metric=metric, init="lab", random_state=42, device="cpu", matrix_free=True, use_trishell=False
        )
        _assert_exact_parity(r_tri, r_fp1)
        # Single-pass sweep avoids 2x (~2 * n * (n - k)) evaluation blowup on unseparated high-d data
        assert r_tri.n_distance_evals <= r_fp1.n_distance_evals + n * k
        assert r_tri.n_distance_evals <= int(1.05 * ((r_tri.n_iter + 1) * n * (n - k) + n * k))

