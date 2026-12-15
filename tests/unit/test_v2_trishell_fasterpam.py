# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit and invariant tests for Milestone M2: TriShell-FasterPAM & Metric Pruning (Theorems 9-10)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from fastmedoid._v2_legacy import exact
from fastmedoid._v2_legacy.backends import simd_kernels


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pairwise_oracle(X_a: np.ndarray, X_b: np.ndarray, metric: str) -> np.ndarray:
    X64_a = np.asarray(X_a, dtype=np.float64)
    X64_b = np.asarray(X_b, dtype=np.float64)
    if metric == "euclidean":
        return cdist(X64_a, X64_b, metric="euclidean")
    if metric == "sqeuclidean":
        return cdist(X64_a, X64_b, metric="sqeuclidean")
    if metric == "manhattan":
        return cdist(X64_a, X64_b, metric="cityblock")
    if metric == "chebyshev":
        return cdist(X64_a, X64_b, metric="chebyshev")
    if metric == "cosine":
        U_a, z_a = simd_kernels._prepare_cosine_unit(X64_a)
        U_b, z_b = simd_kernels._prepare_cosine_unit(X64_b)
        sim = np.clip(U_a @ U_b.T, -1.0, 1.0)
        out = np.clip(1.0 - sim, 0.0, 2.0)
        any_z = z_a[:, None] | z_b[None, :]
        return np.where(any_z, np.where(z_a[:, None] & z_b[None, :], 0.0, 1.0), out)
    raise ValueError(metric)


def _assert_1swap_local_optimum(
    D: np.ndarray, res, w: np.ndarray | None = None, tol: float = 1e-9, extra_slack: float = 0.0
) -> None:
    n = D.shape[0]
    w_vec = np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    meds = res.medoid_indices
    k = len(meds)
    med_set = set(meds.tolist())
    td = float(np.sum(w_vec * np.min(D[:, meds], axis=1)))
    assert np.isclose(res.total_deviation, td, rtol=1e-11, atol=1e-11)
    thresh = -tol * max(1.0, td)
    tie_tol = (min(1e-12, 0.01 * tol) if tol > 0.0 else 1e-14) * max(1.0, td)
    thresh_eff = min(thresh, -tie_tol)
    for slot in range(k):
        others = np.delete(meds, slot)
        for cand in range(n):
            if cand in med_set:
                continue
            trial = np.append(others, cand)
            trial_td = float(np.sum(w_vec * np.min(D[:, trial], axis=1)))
            assert (trial_td - td) >= thresh_eff - 1e-11 - extra_slack


# ---------------------------------------------------------------------------
# 1. Provider Attributes (.is_metric, .certified, .metric)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev", "sqeuclidean", "cosine"])
@pytest.mark.parametrize("matrix_free", [False, True])
def test_provider_exposes_is_metric_and_certified_features(metric: str, matrix_free: bool):
    rng = np.random.default_rng(101)
    X = rng.normal(size=(24, 6))

    # is_metric=None -> certified True for A1 strict metrics, False for A2 non-metrics
    prov_none, _, _ = exact._build_provider(X, metric=metric, device="cpu", is_metric=None, matrix_free=matrix_free)
    expected_cert = metric in ("euclidean", "manhattan", "chebyshev")
    assert prov_none.is_metric is None
    assert prov_none.certified is expected_cert
    assert prov_none.metric == metric

    # is_metric=False -> certified False
    prov_false, _, _ = exact._build_provider(X, metric=metric, device="cpu", is_metric=False, matrix_free=matrix_free)
    assert prov_false.is_metric is False
    assert prov_false.certified is False

    # is_metric=True -> certified True for A1, ValueError for A2
    if expected_cert:
        prov_true, _, _ = exact._build_provider(X, metric=metric, device="cpu", is_metric=True, matrix_free=matrix_free)
        assert prov_true.is_metric is True
        assert prov_true.certified is True
    else:
        with pytest.raises(ValueError):
            exact._build_provider(X, metric=metric, device="cpu", is_metric=True, matrix_free=matrix_free)


def test_provider_exposes_is_metric_and_certified_precomputed_and_backward_compat():
    rng = np.random.default_rng(102)
    X = rng.normal(size=(16, 4))
    D = cdist(X, X, metric="euclidean")

    # Backward-compatible 1- and 2-arg constructors
    p1 = exact._PrecomputedProvider(D)
    assert p1.is_metric is None and p1.certified is False and p1.metric == "precomputed"
    p2 = exact._TiledFeatureProvider(X, "euclidean", "cpu")
    assert p2.is_metric is None and p2.certified is True

    # _build_provider precomputed certification
    pb_none, _, _ = exact._build_provider(D, metric="precomputed", is_metric=None)
    assert pb_none.is_metric is None and pb_none.certified is False
    pb_true, _, _ = exact._build_provider(D, metric="precomputed", is_metric=True)
    assert pb_true.is_metric is True and pb_true.certified is True
    pb_false, _, _ = exact._build_provider(D, metric="precomputed", is_metric=False)
    assert pb_false.is_metric is False and pb_false.certified is False


# ---------------------------------------------------------------------------
# 2. Theorem 9 Part 1: Piecewise tau_eff Counterexample, S^1 Termination, Parity
# ---------------------------------------------------------------------------


def test_theorem9_part1_piecewise_tau_eff_counterexample():
    """Verify Theorem 9 Part 1 counterexample: non-accepted negative swap must NOT tighten tau_eff."""
    # Construct n=12, k=2 precomputed setup: C_0 = {0, 2}, C_1 = {1, 3..11}
    # (zero-steal on C_1 so h_est = 2*2 = 4 <= 0.5*12*2 = 12, staying in TriShell piecewise scan).
    # TD(M) = 100.0, tol = 1e-2 -> thresh = -1.0, tie_tol = 1e-10, thresh_eff = -1.0.
    # Slot 0 swap with c1=4 has delta = -1.0 + 0.5e-10 (non-accepted) and LB = -1.5 (< -1.0),
    # and slot 0 swap with c2=5 has delta = -1.0 - 0.2e-10 (accepted!) and LB = -1.0 - 0.2e-10.
    n, k = 12, 2
    D = np.full((n, n), 100.0, dtype=np.float64)
    np.fill_diagonal(D, 0.0)
    meds = np.array([0, 1], dtype=np.int64)
    w = np.ones(n, dtype=np.float64)

    n1 = np.array([0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64)
    n2 = 1 - n1
    d1 = np.array([0.0, 0.0, 10.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    d2 = np.array([1.0, 1.0, 20.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    # Sync D[:, meds] with (d1, d2)
    D[0, 1] = D[1, 0] = 1.0
    D[2, 0] = D[0, 2] = 10.0
    D[2, 1] = D[1, 2] = 20.0
    D[3:, 1] = D[1, 3:] = 2.0
    D[3:, 0] = D[0, 3:] = 5.0
    pos_idx = np.arange(n, dtype=np.int64)
    shells = simd_kernels.trishell_pack_shells_16k(pos_idx, n1, d1, d2, d1, d2, w, k)

    # C_0 = {0, 2} has rem_loss[0] = (1-0) + (20-10) = 11.0.
    # For c1=4: D[0, 4] = 1.0 (= d2[0]), D[2, 4] = 8.0 + 0.5e-10 -> delta(0, 4) = 11 + (8 + 0.5e-10 - 20) = -1.0 + 0.5e-10
    D[0, 4] = D[4, 0] = 5.0  # r_{4, 0} = 5.0 < rho1_max + rho2_max = 30.0
    # Wait: D[0, 4] is evaluated for o=0 in C_0 against d2[0]=1.0, so make D[0, 4] >= 1.0 (e.g. 5.0)!
    D[2, 4] = 8.0 + 0.5e-10
    # For c2=5: D[0, 5] = 5.0 (>= d2[0]=1.0), D[2, 5] = 8.0 - 0.2e-10 -> delta(0, 5) = -1.0 - 0.2e-10
    D[2, 5] = 8.0 - 0.2e-10
    prov_custom = exact._PrecomputedProvider(D, symmetric=False, is_metric=True, certified=True)

    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[meds] = True
    state = exact._TriShellState(
        m_cli=n,
        n_cand_total=n,
        k=k,
        p=1,
        metric="precomputed",
        is_bip=False,
        same_space=True,
        eager_fallback=True,
        eps_scale=1e-11,
        medoids=meds,
        is_medoid=is_medoid,
        n1=n1,
        n2=n2,
        d1=d1,
        d2=d2,
        td=100.0,
        removal_losses=np.array([11.0, 27.0], dtype=np.float64),
        weights=w,
        pos_idx=pos_idx,
        pos_w=w,
        rho1_all=d1,
        rho2_all=d2,
        maintain_rho=True,
        rho_cli_med=D[:, meds],
        d_cli_med=D[:, meds],
        rho_cand_med=D[:, meds],
        shells=shells,
        use_full_lb=True,
        g_lb_mat=np.zeros((k, n), dtype=np.float64),
        h_lb_mat=np.zeros((k, n), dtype=np.float64),
        g_cache=np.zeros((k, n), dtype=np.float64),
        g_state=np.ones((k, n), dtype=np.uint8),
    )

    batch = np.array([4, 5], dtype=np.int64)
    lb_batch = np.array([[-1.5, -1.0 - 0.2e-10], [5.0, 5.0]], dtype=np.float64)
    thresh_eff = -1.0
    tie_tol = 1e-10
    bs, bc, bd, _ = exact._trishell_eval_hybrid_batch(
        state,
        prov_custom,
        batch,
        lb_batch,
        thresh_eff,
        tie_tol,
        w,
        np.arange(n, dtype=np.int64),
        prov_custom.get_D_T(),
        None,
        None,
        None,
        None,
        None,
        None,
        allow_anchor=False,
    )
    assert bs == 0
    assert bc == 5
    assert np.isclose(bd, -1.0 - 0.2e-10, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("tol", [0.0, 1e-9])
def test_s1_equidistant_finite_termination_and_1swap_optimality(metric: str, tol: float):
    angles = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    X_ring = np.column_stack([np.cos(angles), np.sin(angles)])
    D = _pairwise_oracle(X_ring, X_ring, metric)

    res_ts_eag = exact.trishell_fast_pam1(
        X_ring, k=6, metric=metric, init="lab", tol=tol, max_iter=50, random_state=7, eager_fallback=True
    )
    res_bfp = exact.batched_faster_pam(
        X_ring, k=6, metric=metric, init="lab", batch_size=16, tol=tol, max_iter=50, random_state=7
    )
    assert res_ts_eag.converged is True
    assert res_bfp.converged is True
    _assert_1swap_local_optimum(D, res_ts_eag, tol=tol)
    _assert_1swap_local_optimum(D, res_bfp, tol=tol)


# ---------------------------------------------------------------------------
# 3. Theorem 9 Part 2: Persistent _TriShellState & Incremental Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric,p", [("euclidean", 1), ("manhattan", 1), ("sqeuclidean", 2), ("cosine", 2)])
def test_incremental_trishell_state_vs_full_repack_multi_swap(metric: str, p: int):
    rng = np.random.default_rng(202)
    X = np.vstack(
        [
            rng.normal(0.0, 0.4, size=(30, 8)),
            rng.normal(8.0, 0.4, size=(30, 8)),
            rng.normal(-8.0, 0.4, size=(30, 8)),
            rng.normal(16.0, 0.4, size=(30, 8)),
        ]
    )
    if metric == "cosine":
        X = np.vstack(
            [
                rng.normal(10.0 * np.eye(4, 8)[c], 0.1, size=(30, 8))
                for c in range(4)
            ]
        )
        X[0] = 0.0
        X[31] = 0.0
    n, k = X.shape[0], 4
    w = rng.uniform(0.5, 2.5, size=n)
    # Include zero-weight rows and make cluster 3 all-zero-weight initially (empty C_3^+)
    w[5:12] = 0.0
    w[90:120] = 0.0

    prov, X_f, _ = exact._build_provider(
        np.ascontiguousarray(X, dtype=np.float64), metric=metric, device="cpu", matrix_free=True
    )
    assert X_f is not None
    U64, z_m = (simd_kernels._prepare_cosine_unit(X_f) if metric == "cosine" else (None, None))
    init_meds = np.array([1, 32, 62, 95], dtype=np.int64)

    state = exact._init_trishell_state(
        prov,
        init_meds,
        w,
        p=p,
        metric=metric,
        eps_scale=1e-11,
        X_cli=X_f,
        X_cand=X_f,
        U_cli64=U64,
        z_cli=z_m,
        U_cand64=U64,
        z_cand=z_m,
        same_space=True,
        cand_to_global=None,
        D_cc_precomputed=None,
        eager_fallback=False,
    )

    # Perform 5 diverse swaps (including moving a w=0 point, reviving empty C_3^+, changing n2 only)
    D_oracle = _pairwise_oracle(X_f, X_f, metric)
    rho_oracle = D_oracle if p == 1 else (
        _pairwise_oracle(X_f, X_f, "euclidean")
        if metric == "sqeuclidean"
        else simd_kernels.cosine_half_chord_pairwise(X_f)
    )

    swaps = [(0, 15), (3, 100), (1, 6), (2, 75), (3, 45)]
    for s, c_in in swaps:
        d_win = prov.cols(np.array([c_in], dtype=np.int64)).ravel()
        non_med = np.where((~state.is_medoid) & (np.arange(n) != c_in))[0].astype(np.int64)
        non_med = np.append(non_med, np.int64(state.medoids[s]))
        exact._incremental_swap_update(
            state, prov, s, c_in, d_win, non_med, X_f, X_f, U64, z_m, U64, z_m, None, None
        )

        # Full from-scratch reference
        n1_ref, n2_ref, d1_ref, d2_ref = prov.nearest_two(state.medoids)
        assert np.array_equal(state.n1, n1_ref)
        assert np.array_equal(state.n2, n2_ref)
        assert np.allclose(state.d1, d1_ref, rtol=1e-13, atol=1e-13)
        assert np.allclose(state.d2, d2_ref, rtol=1e-13, atol=1e-13)

        rho1_ref = rho_oracle[np.arange(n), state.medoids[n1_ref]]
        rho2_ref = rho_oracle[np.arange(n), state.medoids[n2_ref]]
        shells_ref = simd_kernels.trishell_pack_shells(n1_ref, d1_ref, d2_ref, rho1_ref, rho2_ref, w, k)
        for key in ("cl_orig_idx", "cl_start", "cl_end", "cl_rho_max", "cl_rho2_max", "cl_rem_loss"):
            assert np.allclose(state.shells[key], shells_ref[key], rtol=1e-12, atol=1e-12)

        non_sorted = np.sort(non_med)
        r_ref = np.ascontiguousarray(rho_oracle[np.ix_(non_sorted, state.medoids)])
        lb_ref, _, _ = simd_kernels.trishell_compute_lb(r_ref, p, 1e-11, shells_ref)
        lb_inc = simd_kernels.trishell_aggregate_lb_batch(state.g_lb_mat, state.h_lb_mat, non_sorted)
        assert np.allclose(lb_inc, lb_ref, rtol=1e-12, atol=1e-12)


def test_prefix_suffix_lb_aggregation_no_cancellation():
    # Theorem 9 Part 2: total_g - g_lb[0] would round (-1e16 - 1.01) - (-1e16) = 0.0 > -1.01!
    g_lb_mat = np.array([[-1e16], [-1e-2], [-1.0]], dtype=np.float64)
    h_lb_mat = np.array([[0.0], [0.0], [0.0]], dtype=np.float64)
    cands = np.array([0], dtype=np.int64)
    lb_out = simd_kernels.trishell_aggregate_lb_batch(g_lb_mat, h_lb_mat, cands)
    assert np.isclose(lb_out[0, 0], -1.01, rtol=0.0, atol=1e-15)
    assert np.isclose(lb_out[1, 0], -1e16 - 1.0, rtol=1e-14, atol=0.0)
    assert np.isclose(lb_out[2, 0], -1e16 - 1e-2, rtol=1e-14, atol=0.0)


def test_low_ram_fallback_eager_and_strict(monkeypatch):
    rng = np.random.default_rng(203)
    X = rng.normal(size=(80, 5))
    D = _pairwise_oracle(X, X, "euclidean")
    monkeypatch.setattr(exact, "_get_avail_ram", lambda: 100)

    r_strict = exact.trishell_fast_pam1(X, k=4, metric="euclidean", init="build", eager_fallback=False)
    r_fp1 = exact.fast_pam1(X, k=4, metric="euclidean", init="build", use_trishell=False)
    assert np.array_equal(r_strict.medoid_indices, r_fp1.medoid_indices)

    r_eager = exact.batched_faster_pam(X, k=4, metric="euclidean", init="lab", batch_size=16, random_state=3)
    assert r_eager.converged is True
    _assert_1swap_local_optimum(D, r_eager)


# ---------------------------------------------------------------------------
# 4. Theorem 9 Part 3: Anchor-Net Slot Pruning Zero False Pruning & Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric,p", [("euclidean", 1), ("manhattan", 1), ("sqeuclidean", 2), ("cosine", 2)])
def test_anchor_net_zero_false_pruning_and_tight_cosine(metric: str, p: int):
    rng = np.random.default_rng(303)
    # Build slot 0 with m_slot >= 160 points (including tight cosine cluster) + 80 surviving candidates
    if metric == "cosine":
        base = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        c0 = base + rng.normal(0.0, 1e-5, size=(160, 6))  # tight cluster near 1e-5 angles
        c0[0] = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # zero-norm point
        c1 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]) + rng.normal(0.0, 0.05, size=(40, 6))
    else:
        c0 = rng.normal(0.0, 1.0, size=(160, 6))
        c0[10:20] = c0[0]  # duplicates
        c1 = rng.normal(30.0, 1.0, size=(40, 6))
    X = np.vstack([c0, c1])
    n = X.shape[0]
    w = rng.uniform(0.5, 2.0, size=n)
    w[5:15] = 0.0

    D = _pairwise_oracle(X, X, metric)
    meds = np.array([1, 170], dtype=np.int64)
    n1 = np.zeros(n, dtype=np.int64)
    n1[160:] = 1
    n2 = 1 - n1
    d1 = D[np.arange(n), meds[n1]]
    d2 = D[np.arange(n), meds[n2]]
    rem_losses = exact._compute_removal_losses(n1, d1, d2, w, 2)

    if p == 1:
        rho_mat = D
        X_eval, z_e = X, None
    elif metric == "sqeuclidean":
        rho_mat = _pairwise_oracle(X, X, "euclidean")
        X_eval, z_e = X, None
    else:
        rho_mat = simd_kernels.cosine_half_chord_pairwise(X)
        U64, z_e = simd_kernels._prepare_cosine_unit(X)
        X_eval = U64

    rho1 = rho_mat[np.arange(n), meds[n1]]
    rho2 = rho_mat[np.arange(n), meds[n2]]
    shells = simd_kernels.trishell_pack_shells_16k(
        np.where(w > 0.0)[0].astype(np.int64), n1, d1, d2, rho1, rho2, w, 2
    )
    surv_cands = np.arange(20, 100, dtype=np.int64)  # 80 >= 64 candidates in C_0
    r_mat = np.ascontiguousarray(rho_mat[:, meds])
    g_lb = np.zeros((2, n), dtype=np.float64)
    h_lb = np.zeros((2, n), dtype=np.float64)
    g_cache = np.zeros((2, n), dtype=np.float64)
    g_state = np.zeros((2, n), dtype=np.uint8)
    all_idx = np.arange(2, dtype=np.int64)
    simd_kernels.trishell_compute_lb_split(
        r_mat, surv_cands, p, 1e-11, shells, g_lb, h_lb, g_cache, g_state, all_idx, all_idx, np.ones(2, dtype=np.uint8), full_init=True
    )
    lb_slot = g_lb[1, surv_cands] + h_lb[0, surv_cands]

    delta_T = np.empty((len(surv_cands), 2), dtype=np.float64)
    simd_kernels.classic_pam_swap_deltas(np.ascontiguousarray(D[:, surv_cands].T), n1, d1, d2, w, delta_T)
    exact_deltas = delta_T[:, 0]

    surv_mask, lb_tight, anc_cache, ev_anc = simd_kernels.trishell_anchor_prune_slot(
        0,
        surv_cands,
        np.arange(n, dtype=np.int64),
        lb_slot,
        g_lb[1, surv_cands],
        h_lb[0, surv_cands],
        tau_eff=0.0,
        p=p,
        eps_scale=1e-11,
        removal_loss_slot=float(rem_losses[0]),
        shells=shells,
        metric=metric,
        same_space=True,
        X_cli=X_eval,
        X_cand=X_eval,
        z_cli=z_e,
        z_cand=z_e,
    )
    assert ev_anc > 0
    assert len(anc_cache) >= 1
    # Soundness: LB_tight <= exact_delta for ALL candidates (zero false pruning!)
    assert np.all(lb_tight <= exact_deltas + 1e-12)
    # Any pruned candidate must genuinely have exact_delta >= 0.0
    assert np.all(exact_deltas[~surv_mask] >= -1e-12)


def test_anchor_net_preserves_fast_pam1_bit_exact_parity():
    rng = np.random.default_rng(304)
    # Separated clusters with m_j >= 160 so anchor-net activates inside slot loop
    X = np.vstack([rng.normal(0.0, 0.5, size=(160, 6)), rng.normal(20.0, 0.5, size=(160, 6))])
    r_tri = exact.trishell_fast_pam1(
        X, k=2, metric="euclidean", init=np.array([10, 170]), matrix_free=True, eager_fallback=False
    )
    r_fp1 = exact.fast_pam1(
        X, k=2, metric="euclidean", init=np.array([10, 170]), matrix_free=True, use_trishell=False
    )
    assert np.array_equal(r_tri.medoid_indices, r_fp1.medoid_indices)
    assert np.array_equal(r_tri.labels, r_fp1.labels)
    assert r_tri.n_iter == r_fp1.n_iter
    assert np.isclose(r_tri.total_deviation, r_fp1.total_deviation, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Theorem 10: Metric-Pruned Batched-FasterPAM, float64 Safety, Owner Guard, (A3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev", "sqeuclidean", "cosine"])
@pytest.mark.parametrize("batch_size", [1, 64])
def test_batched_faster_pam_metric_pruning_speedup_and_regime_names(metric: str, batch_size: int):
    rng = np.random.default_rng(401)
    # 5 well-separated clusters x 120 points in d=24
    centers = 40.0 * np.eye(5, 24)
    if metric == "cosine":
        centers = 10.0 * np.eye(5, 24)
    X = np.vstack([rng.normal(centers[c], 0.2, size=(120, 24)) for c in range(5)])
    D = _pairwise_oracle(X, X, metric)

    res_pruned = exact.batched_faster_pam(
        X, k=5, metric=metric, init="lab", batch_size=batch_size, random_state=11, matrix_free=True
    )
    res_a3 = exact.batched_faster_pam(
        X, k=5, metric=metric, init="lab", batch_size=batch_size, random_state=11, is_metric=False, matrix_free=True
    )

    expected_regime = "regime1_batched_faster_pam" if batch_size > 1 else "regime1_faster_pam"
    assert res_pruned.regime_used == expected_regime
    assert res_a3.regime_used == expected_regime
    assert res_pruned.converged is True
    _assert_1swap_local_optimum(D, res_pruned)
    assert res_pruned.n_distance_evals < 0.5 * res_a3.n_distance_evals


def test_batched_faster_pam_1d_cands_and_bipartite_pruned():
    rng = np.random.default_rng(402)
    X = np.vstack([rng.normal(30.0 * np.eye(4, 10)[c], 0.3, size=(50, 10)) for c in range(4)])
    cands_1d = np.arange(0, 200, 2, dtype=np.int64)
    res_1d = exact.batched_faster_pam(
        X, k=4, metric="euclidean", candidates=cands_1d, batch_size=16, random_state=5
    )
    assert res_1d.regime_used == "regime1_batched_faster_pam"
    assert set(res_1d.medoid_indices.tolist()).issubset(set(cands_1d.tolist()))
    assert res_1d.converged is True

    # Bipartite feature faster_pam
    X_cli = X[:120]
    X_cand = X[80:]
    res_bip = exact.bipartite_pam(
        X_cli, X_cand, k=4, metric="cosine", method="faster_pam", batch_size=16, random_state=5
    )
    assert res_bip.regime_used == "regime1_batched_faster_pam"
    assert res_bip.converged is True


def test_high_d_float32_promoted_to_float64_and_defensive_f32_guard():
    rng = np.random.default_rng(403)
    # d=256 > 206 where float32 GEMM thr caps at 0.25, with DC offset + tight clusters
    d = 256
    c0 = np.full((150, d), 100.0, dtype=np.float32) + rng.normal(0.0, 0.01, size=(150, d)).astype(np.float32)
    c1 = np.full((150, d), -100.0, dtype=np.float32) + rng.normal(0.0, 0.01, size=(150, d)).astype(np.float32)
    X_f32 = np.vstack([c0, c1])
    D_ref = _pairwise_oracle(X_f32, X_f32, "sqeuclidean")

    res_bfp = exact.batched_faster_pam(
        X_f32, k=2, metric="sqeuclidean", init="lab", batch_size=32, random_state=9, matrix_free=True
    )
    _assert_1swap_local_optimum(D_ref, res_bfp)

    res_ts = exact.trishell_fast_pam1(
        X_f32, k=2, metric="euclidean", init="lab", random_state=9, matrix_free=True
    )
    D_euc_ref = _pairwise_oracle(X_f32, X_f32, "euclidean")
    _assert_1swap_local_optimum(D_euc_ref, res_ts)

    # Defensive guard: direct _trishell_pam_core call with raw float32 GpuTileContext
    prov_f32 = exact._TiledFeatureProvider(X_f32, metric="euclidean", device="cpu", dtype=np.dtype(np.float32))
    assert prov_f32.ctx.work_dtype == np.dtype(np.float32)
    res_guard = exact._trishell_pam_core(
        prov_f32,
        np.array([0, 150], dtype=np.int64),
        np.ones(300, dtype=np.float64),
        p=1,
        metric="euclidean",
        tol=1e-9,
        max_iter=20,
        X_cli=X_f32,
        X_cand=X_f32,
        eager_fallback=True,
    )
    assert res_guard.converged is True
    _assert_1swap_local_optimum(D_euc_ref, res_guard, extra_slack=1e-3)


@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "cosine"])
def test_owner_slot_guard_gemm_hybrid_exactness(metric: str):
    """Verify Owner-Slot Guard evaluates full [s_j:e_j) for B_own(j) even when non-owner lo_j == e_j."""
    rng = np.random.default_rng(404)
    d = 24  # > 16 triggers BLAS-3 GEMM when volume >= 8192
    # Cluster 0: m_0 at origin, 300 points in radius <= 0.5 (or small angle), second medoid m_1 far away (rho2 >= 10)
    # Candidate c in cluster 0 at distance r = 3.0: 0.5 * r = 1.5 > rho1_max = 0.5 (so non-owner lo_0 == e_0),
    # YET r = 3.0 < rho1_max + rho2_max = 10.5 so owner MUST evaluate full [s_0:e_0)!
    if metric == "cosine":
        c0 = np.zeros((300, d), dtype=np.float64)
        c0[:, 0] = 1.0
        c0[1:, 1] = rng.uniform(0.0, 0.05, size=299)
        m1 = np.zeros((1, d), dtype=np.float64)
        m1[0, 1] = 1.0  # orthogonal -> d_cos = 1.0, rho2 ~ 1.0
        cands_test = np.zeros((40, d), dtype=np.float64)
        cands_test[:, 0] = 0.9
        cands_test[:, 2] = np.sqrt(1.0 - 0.81)  # rho ~ 0.316 > 2 * rho1_max ~ 0.07, yet < rho1_max + rho2_max
        X = np.vstack([c0, m1, cands_test])
    else:
        c0 = rng.normal(0.0, 0.05, size=(300, d))
        c0[0] = 0.0
        m1 = np.full((1, d), 10.0)
        cands_test = rng.normal(0.0, 0.05, size=(40, d))
        cands_test[:, 0] = 3.0
        X = np.vstack([c0, m1, cands_test])

    n = X.shape[0]
    w = np.ones(n, dtype=np.float64)
    prov, X_f, _ = exact._build_provider(X, metric=metric, device="cpu", matrix_free=True)
    assert X_f is not None
    p = 1 if metric == "euclidean" else 2
    U64, z_m = (simd_kernels._prepare_cosine_unit(X_f) if metric == "cosine" else (None, None))
    meds = np.array([0, 300], dtype=np.int64)
    state = exact._init_trishell_state(
        prov,
        meds,
        w,
        p=p,
        metric=metric,
        eps_scale=1e-11,
        X_cli=X_f,
        X_cand=X_f,
        U_cli64=U64,
        z_cli=z_m,
        U_cand64=U64,
        z_cand=z_m,
        same_space=True,
        cand_to_global=None,
        D_cc_precomputed=None,
        eager_fallback=True,
    )
    b_cands = np.arange(301, n, dtype=np.int64)  # 40 * 300 = 12,000 >= 8192 -> triggers GEMM!
    assert state.g_cache is not None and state.g_state is not None and state.rho_cand_med is not None
    delta_vals, ev = exact._trishell_eval_slot_hybrid(
        0,
        b_cands,
        state.rho_cand_med,
        float(state.removal_losses[0]),
        1e-11,
        state.shells,
        state.g_cache,
        state.g_state,
        np.arange(n, dtype=np.int64),
        prov,
        metric=metric,
        same_space=True,
        D_T=None,
        X_cli_eval=(U64 if metric == "cosine" else X_f),
        X_cand_eval=(U64 if metric == "cosine" else X_f),
        z_cli=z_m,
        z_cand=z_m,
        U_cli64=U64,
        U_cand64=U64,
    )
    assert ev > 0

    D_oracle = _pairwise_oracle(X_f, X_f, metric)
    delta_ref = np.empty((len(b_cands), 2), dtype=np.float64)
    simd_kernels.classic_pam_swap_deltas(
        np.ascontiguousarray(D_oracle[:, b_cands].T), state.n1, state.d1, state.d2, w, delta_ref
    )
    assert np.allclose(delta_vals, delta_ref[:, 0], rtol=1e-11, atol=1e-11)


def test_assumption_a3_strict_unpruned_bypass(monkeypatch):
    rng = np.random.default_rng(405)
    # 1. Asymmetric & triangle-inequality-violating D with is_metric=False and None
    n = 40
    D_asym = rng.uniform(1.0, 10.0, size=(n, n))
    D_asym[np.triu(np.ones((n, n), dtype=bool), k=1)] *= 4.0
    np.fill_diagonal(D_asym, 0.0)
    D_asym[0, 5] = 0.001

    def _forbid_trishell(*args, **kwargs):  # pragma: no cover
        raise AssertionError("TriShell must never be called under Assumption (A3)")

    monkeypatch.setattr(simd_kernels, "trishell_pack_shells_16k", _forbid_trishell)
    monkeypatch.setattr(simd_kernels, "trishell_pack_shells", _forbid_trishell)

    for im in (None, False):
        res_p = exact.batched_faster_pam(D_asym, k=4, metric="precomputed", is_metric=im, batch_size=16, random_state=0)
        assert res_p.converged is True
        _assert_1swap_local_optimum(D_asym, res_p)

    # 2. Feature metric with explicit is_metric=False
    X = rng.normal(size=(50, 8))
    D_euc = _pairwise_oracle(X, X, "euclidean")
    res_f = exact.batched_faster_pam(X, k=4, metric="euclidean", is_metric=False, batch_size=16, random_state=0)
    assert res_f.converged is True
    _assert_1swap_local_optimum(D_euc, res_f)


# ---------------------------------------------------------------------------
# 6. Iteration 2 Regression Tests (Challenger 1D Cosine, Materialized Cosine Anchor,
#    h_val Cancellation & Mode B Finite Termination / Parity)
# ---------------------------------------------------------------------------


def test_1d_candidates_subset_cosine_non_deduplicated_crash_and_silent_corruption():
    """Challenger regression: 1D candidates subset + metric='cosine' on non-deduplicated X."""
    rng = np.random.default_rng(12345)

    # Case A: max(cands) >= len(cands) (previously raised IndexError on U_cand64/z_cand)
    X_crash = rng.normal(size=(80, 20))
    cands_crash = np.array([0, 3, 7, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70], dtype=np.int64)
    r_ts0 = exact.trishell_fast_pam1(
        X_crash, k=3, metric="cosine", init="lab", random_state=17, candidates=cands_crash, eager_fallback=False
    )
    r_ref = exact.fast_pam1(
        X_crash, k=3, metric="cosine", init="lab", random_state=17, candidates=cands_crash, use_trishell=False
    )
    assert np.array_equal(r_ts0.medoid_indices, r_ref.medoid_indices)
    assert np.array_equal(r_ts0.labels, r_ref.labels)
    assert np.isclose(r_ts0.total_deviation, r_ref.total_deviation, rtol=1e-12, atol=1e-12)

    r_ts1 = exact.trishell_fast_pam1(
        X_crash, k=3, metric="cosine", init="lab", random_state=17, candidates=cands_crash, eager_fallback=True
    )
    r_bfp = exact.batched_faster_pam(
        X_crash, k=3, metric="cosine", init="lab", batch_size=8, random_state=17, candidates=cands_crash
    )
    assert r_ts1.converged is True and r_bfp.converged is True
    assert set(r_ts1.medoid_indices.tolist()).issubset(set(cands_crash.tolist()))
    assert set(r_bfp.medoid_indices.tolist()).issubset(set(cands_crash.tolist()))

    # Case B: init < len(cands) with explicit init (previously corrupted U_cand64[global_idx])
    X_sil = rng.normal(size=(40, 10))
    cands_sil = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
    r_sil_ts = exact.trishell_fast_pam1(
        X_sil, k=3, metric="cosine", init=[1, 2, 3], tol=1e-9, candidates=cands_sil, eager_fallback=False
    )
    r_sil_ref = exact.fast_pam1(
        X_sil, k=3, metric="cosine", init=[1, 2, 3], tol=1e-9, candidates=cands_sil, use_trishell=False
    )
    assert np.array_equal(r_sil_ts.medoid_indices, r_sil_ref.medoid_indices)
    assert np.isclose(r_sil_ts.total_deviation, r_sil_ref.total_deviation, rtol=1e-12, atol=1e-12)

    r_sil_bfp = exact.batched_faster_pam(
        X_sil, k=3, metric="cosine", init=[1, 2, 3], batch_size=4, tol=1e-9, candidates=cands_sil
    )
    assert r_sil_bfp.converged is True
    D_sil = _pairwise_oracle(X_sil, X_sil, "cosine")
    td_bfp = float(np.sum(np.min(D_sil[:, r_sil_bfp.medoid_indices], axis=1)))
    assert np.isclose(r_sil_bfp.total_deviation, td_bfp, rtol=1e-12, atol=1e-12)


def test_materialized_cosine_anchor_net_half_chord_and_no_features_guard():
    """Reviewer #1 regression: materialized cosine (matrix_free=False, d=256, theta~1e-8) uses half-chord rho and true d_dim."""
    rng = np.random.default_rng(99)
    n, d = 250, 256
    base = rng.normal(size=(d,))
    base /= np.linalg.norm(base)
    X = np.zeros((n, d), dtype=np.float64)
    X[:180] = base + rng.normal(0.0, 1e-8, size=(180, d))
    X[180:] = -base + rng.normal(0.0, 1e-2, size=(70, d))

    prov, _, _ = exact._build_provider(X, metric="cosine", device="cpu", matrix_free=False)
    assert prov.is_precomputed is True
    D_T = prov.get_D_T()
    U64, z_m = simd_kernels._prepare_cosine_unit(X)
    w = np.ones(n, dtype=np.float64)
    meds = np.array([0, 200], dtype=np.int64)
    n1, n2, d1, d2 = prov.nearest_two(meds)
    rho_all = simd_kernels.cosine_half_chord_pairwise(X)
    rho1 = rho_all[np.arange(n), meds[n1]]
    rho2 = rho_all[np.arange(n), meds[n2]]
    shells = simd_kernels.trishell_pack_shells_16k(
        np.arange(n, dtype=np.int64), n1, d1, d2, rho1, rho2, w, 2
    )
    surv_cands = np.arange(1, 160, dtype=np.int64)
    r_mat = np.ascontiguousarray(rho_all[:, meds])
    g_lb = np.zeros((2, n), dtype=np.float64)
    h_lb = np.zeros((2, n), dtype=np.float64)
    g_cache = np.zeros((2, n), dtype=np.float64)
    g_state = np.zeros((2, n), dtype=np.uint8)
    all_idx = np.arange(2, dtype=np.int64)
    simd_kernels.trishell_compute_lb_split(
        r_mat, surv_cands, 2, 1e-11, shells, g_lb, h_lb, g_cache, g_state, all_idx, all_idx, np.ones(2, dtype=np.uint8), full_init=True
    )
    lb_slot = g_lb[1, surv_cands] + h_lb[0, surv_cands]
    rem0 = float(shells["cl_rem_loss"][0])

    delta_T = np.empty((len(surv_cands), 2), dtype=np.float64)
    simd_kernels.classic_pam_swap_deltas(np.ascontiguousarray(D_T[surv_cands]), n1, d1, d2, w, delta_T)
    exact_deltas = delta_T[:, 0]

    surv_mask, lb_tight, _, ev_anc = simd_kernels.trishell_anchor_prune_slot(
        0,
        surv_cands,
        np.arange(n, dtype=np.int64),
        lb_slot,
        g_lb[1, surv_cands],
        h_lb[0, surv_cands],
        tau_eff=0.0,
        p=2,
        eps_scale=1e-11,
        removal_loss_slot=rem0,
        shells=shells,
        metric="cosine",
        same_space=True,
        D_T=D_T,
        X_cli=U64,
        X_cand=U64,
        z_cli=z_m,
        z_cand=z_m,
        d_dim=d,
    )
    assert ev_anc > 0
    assert np.all(lb_tight <= exact_deltas)
    assert np.all(exact_deltas[~surv_mask] >= 0.0)

    # Without features (X_cli=None), cosine anchor pruning must safely no-op
    sm_none, lbt_none, ac_none, ev_none = simd_kernels.trishell_anchor_prune_slot(
        0,
        surv_cands,
        np.arange(n, dtype=np.int64),
        lb_slot,
        g_lb[1, surv_cands],
        h_lb[0, surv_cands],
        tau_eff=0.0,
        p=2,
        eps_scale=1e-11,
        removal_loss_slot=rem0,
        shells=shells,
        metric="cosine",
        same_space=True,
        D_T=D_T,
    )
    assert ev_none == 0 and np.all(sm_none) and len(ac_none) == 0

    # End-to-end materialized cosine run on tight cluster (CPU float64 reference)
    res_end = exact.trishell_fast_pam1(
        X, k=2, metric="cosine", init=[10, 200], device="cpu", matrix_free=False, eager_fallback=False
    )
    res_ref = exact.fast_pam1(
        X, k=2, metric="cosine", init=[10, 200], device="cpu", matrix_free=False, use_trishell=False
    )
    assert np.array_equal(res_end.medoid_indices, res_ref.medoid_indices)


@pytest.mark.parametrize("matrix_free", [False, True])
def test_h_val_zero_cancellation_and_mode_b_parity_tol_zero(matrix_free: bool):
    """Reviewer #2 regression: zero h_val cancellation, Mode B chunk consistency, and finite termination at tol=0.0."""
    rng = np.random.default_rng(7)
    n, k, d = 670, 8, 256
    Q, _ = np.linalg.qr(rng.normal(size=(d, k + 1)))
    centers = Q[:, :k].T
    orth = Q[:, k]
    X = np.zeros((n, d), dtype=np.float64)
    v0 = 0.7 * centers[0] - 0.6 * centers[1] + np.sqrt(1.0 - 0.85) * orth
    X[0] = v0
    noise = rng.normal(0.0, 1e-4, size=(114, d))
    noise -= (noise @ v0)[:, None] * v0[None, :] / np.dot(v0, v0)
    noise -= (noise @ centers[0])[:, None] * centers[0][None, :]
    X[1:115] = centers[0] + noise - 0.02 * orth
    X[115:179] = centers[0]  # 64 identical candidates spanning chunk boundaries
    X[179] = centers[0] - 1e-4 * orth
    for i in range(1, k):
        s = 180 + (i - 1) * 70
        e = s + 70
        X[s:e] = centers[i] + rng.normal(0.0, 1e-3, size=(70, d))
        X[s] = centers[i]

    w = np.ones(n, dtype=np.float64) * 0.5
    w[0] = 33.69  # forces large rem_loss[0] > td
    init = [179, 180, 250, 320, 390, 460, 530, 600]

    r_ts0 = exact.trishell_fast_pam1(
        X, k=k, metric="cosine", init=init, weights=w, tol=0.0, max_iter=20, device="cpu", matrix_free=matrix_free, eager_fallback=False
    )
    r_ts1 = exact.trishell_fast_pam1(
        X, k=k, metric="cosine", init=init, weights=w, tol=0.0, max_iter=20, device="cpu", matrix_free=matrix_free, eager_fallback=True
    )
    r_bfp = exact.batched_faster_pam(
        X, k=k, metric="cosine", init=init, weights=w, tol=0.0, max_iter=20, device="cpu", matrix_free=matrix_free, batch_size=64
    )
    expected_meds = np.array([115, 180, 250, 320, 390, 460, 530, 600], dtype=np.int64)
    for res in (r_ts0, r_ts1, r_bfp):
        assert res.converged is True
        assert res.n_iter == 1
        assert np.array_equal(res.medoid_indices, expected_meds)

    if not matrix_free:
        r_fp1 = exact.fast_pam1(
            X, k=k, metric="cosine", init=init, weights=w, tol=0.0, max_iter=20, device="cpu", matrix_free=False, use_trishell=False
        )
        assert r_fp1.converged is True and r_fp1.n_iter == 1
        assert np.array_equal(r_ts0.medoid_indices, r_fp1.medoid_indices)

    # Direct kernel-level zero-cancellation check (both Numba and pure-NumPy, precomputed and features)
    meds_chk = expected_meds
    prov, _, _ = exact._build_provider(X, metric="cosine", device="cpu", matrix_free=matrix_free)
    n1_c, n2_c, d1_c, d2_c = prov.nearest_two(meds_chk)
    w_big = w.copy()
    w_big[0] = 1e4  # extreme rem_loss[0] >> td
    rho_c = simd_kernels.cosine_half_chord_pairwise(X)
    sh_c = simd_kernels.trishell_pack_shells_16k(
        np.arange(n, dtype=np.int64), n1_c, d1_c, d2_c, rho_c[np.arange(n), meds_chk[n1_c]], rho_c[np.arange(n), meds_chk[n2_c]], w_big, k
    )
    U64_c, z_c = simd_kernels._prepare_cosine_unit(X)
    D_Tc = prov.get_D_T() if prov.is_precomputed else None
    for use_nb in (True, False):
        gc = np.zeros((k, n), dtype=np.float64)
        gs = np.zeros((k, n), dtype=np.uint8)
        dv, _ = simd_kernels.trishell_eval_slot_batch(
            0,
            np.array([116, 129, 178], dtype=np.int64),
            rho_c[:, meds_chk],
            float(sh_c["cl_rem_loss"][0]),
            1e-11,
            sh_c,
            gc,
            gs,
            np.arange(n, dtype=np.int64),
            D_T=D_Tc,
            X_cli=(None if D_Tc is not None else U64_c),
            X_cand=(None if D_Tc is not None else U64_c),
            z_cli=z_c,
            z_cand=z_c,
            metric="cosine",
            same_space=True,
            use_numba=use_nb,
            uniform_batch=True,
        )
        assert np.all(dv == 0.0)
        hv, _ = simd_kernels.trishell_eval_owner_batch(
            0,
            np.array([116, 129, 178], dtype=np.int64),
            rho_c[:, meds_chk],
            float(sh_c["cl_rem_loss"][0]),
            1e-11,
            sh_c,
            np.arange(n, dtype=np.int64),
            D_T=D_Tc,
            X_cli=(None if D_Tc is not None else U64_c),
            X_cand=(None if D_Tc is not None else U64_c),
            z_cli=z_c,
            z_cand=z_c,
            metric="cosine",
            same_space=True,
            use_numba=use_nb,
        )
        assert np.all(np.abs(hv) <= 1e-11)


# ---------------------------------------------------------------------------
# 7. Iteration 3 Regression Tests (Mode B fallback_single_pass Cycling/Parity,
#    Hybrid Dense Fallback, Chunked SIMD & Caller-Precomputed Cosine X_cli=None)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine"])
@pytest.mark.parametrize("matrix_free", [False, True])
def test_extreme_weight_duplicate_points_tol_zero_parity_and_convergence(metric: str, matrix_free: bool):
    """Challenger r2 #1: Mode B fallback_single_pass & Mode A finite termination with w=1e6/1e8 + duplicates at tol=0."""
    rng = np.random.default_rng(101)
    X = rng.normal(size=(240, 16))
    X[10:40] = X[0]
    X[50:70] = X[45]
    init = [0, 45, 100, 150, 200]
    D = _pairwise_oracle(X, X, metric)

    for w0 in (1e6, 1e8):
        w = np.ones(240, dtype=np.float64)
        w[0] = w0
        w[45] = 1e4

        r_ref = exact.fast_pam1(
            X,
            k=5,
            metric=metric,
            init=init,
            weights=w,
            tol=0.0,
            max_iter=100,
            use_trishell=False,
            matrix_free=matrix_free,
            device="cpu",
        )
        r_b = exact.trishell_fast_pam1(
            X,
            k=5,
            metric=metric,
            init=init,
            weights=w,
            tol=0.0,
            max_iter=100,
            eager_fallback=False,
            matrix_free=matrix_free,
            device="cpu",
        )
        assert r_ref.converged is True
        assert r_b.converged is True
        assert r_b.n_iter == r_ref.n_iter
        assert np.array_equal(r_b.medoid_indices, r_ref.medoid_indices)
        assert np.array_equal(r_b.labels, r_ref.labels)
        assert np.isclose(r_b.total_deviation, r_ref.total_deviation, rtol=1e-12, atol=1e-12)

        r_a = exact.trishell_fast_pam1(
            X,
            k=5,
            metric=metric,
            init=init,
            weights=w,
            tol=0.0,
            max_iter=100,
            eager_fallback=True,
            matrix_free=matrix_free,
            device="cpu",
        )
        r_bfp = exact.batched_faster_pam(
            X,
            k=5,
            metric=metric,
            init=init,
            weights=w,
            tol=0.0,
            max_iter=100,
            matrix_free=matrix_free,
            device="cpu",
        )
        assert r_a.converged is True
        assert r_bfp.converged is True
        _assert_1swap_local_optimum(D, r_a, w=w, tol=0.0)
        _assert_1swap_local_optimum(D, r_bfp, w=w, tol=0.0)


def test_hybrid_batch_dense_fallback_and_chunked_simd_no_duplicate_cycling():
    """Verify _trishell_eval_hybrid_batch dense fallback & chunked SIMD (b<16, n>4096) do not cycle on duplicates."""
    rng = np.random.default_rng(101)
    X = rng.normal(size=(240, 16))
    X[10:40] = X[0]
    X[50:70] = X[45]
    w = np.ones(240, dtype=np.float64)
    w[0] = 1e8
    w[45] = 1e4

    # Converged medoids from Mode B; verify hybrid dense fallback returns no-op (-1, -1) on duplicate batch
    r_ref = exact.fast_pam1(
        X, k=5, metric="euclidean", init=[0, 45, 100, 150, 200], weights=w, tol=0.0, use_trishell=False, device="cpu"
    )
    prov, X_f, _ = exact._build_provider(X, metric="euclidean", device="cpu", matrix_free=False)
    state = exact._init_trishell_state(
        prov,
        r_ref.medoid_indices,
        w,
        p=1,
        metric="euclidean",
        eps_scale=1e-11,
        X_cli=X_f,
        X_cand=X_f,
        U_cli64=None,
        z_cli=None,
        U_cand64=None,
        z_cand=None,
        same_space=True,
        cand_to_global=None,
        D_cc_precomputed=None,
        eager_fallback=True,
    )
    assert state.use_full_lb is True and state.g_lb_mat is not None and state.h_lb_mat is not None
    assert state.g_state is not None
    # Force dense fallback in _trishell_eval_hybrid_batch with duplicates of medoid 0
    batch = np.setdiff1d(np.arange(240, dtype=np.int64), r_ref.medoid_indices)[:64]
    lb_force = np.full((5, len(batch)), -1.0, dtype=np.float64)
    state.g_state[:, batch] = 0
    tie_tol = 1e-14 * max(1.0, state.td)
    bs, bc, _, _ = exact._trishell_eval_hybrid_batch(
        state,
        prov,
        batch,
        lb_force,
        thresh_eff=-tie_tol,
        tie_tol=tie_tol,
        weights=w,
        cand_orig_all=np.arange(240, dtype=np.int64),
        D_T=prov.get_D_T(),
        X_cli_eval=None,
        X_cand_eval=None,
        z_cli=None,
        z_cand=None,
        U_cli64=None,
        U_cand64=None,
        allow_anchor=False,
    )
    assert (bs, bc) == (-1, -1)

    # Chunked SIMD (b=8 < 16, n=4200 > 4096) with w[0]=1e8 and duplicates at tol=0.0
    X_big = rng.normal(size=(4200, 16))
    X_big[10:40] = X_big[0]
    X_big[50:70] = X_big[45]
    w_big = np.ones(4200, dtype=np.float64)
    w_big[0] = 1e8
    w_big[45] = 1e4
    for metric in ("euclidean", "cosine"):
        r_bfp = exact.batched_faster_pam(
            X_big,
            k=5,
            metric=metric,
            init=[0, 45, 100, 150, 200],
            weights=w_big,
            batch_size=8,
            tol=0.0,
            max_iter=30,
            matrix_free=True,
            device="cpu",
        )
        assert r_bfp.converged is True


def test_caller_precomputed_cosine_without_features_core_and_low_ram(monkeypatch):
    """Challenger r2 #2: caller-precomputed cosine with X_cli=None, X_cand=None converges cleanly."""
    rng = np.random.default_rng(102)
    base = np.zeros(16, dtype=np.float64)
    base[0] = 1.0
    X_tight = np.vstack(
        [
            base + rng.normal(0.0, 1e-8, size=(120, 16)),
            -base + rng.normal(0.0, 1e-2, size=(120, 16)),
        ]
    )
    U = X_tight / np.linalg.norm(X_tight, axis=1, keepdims=True)
    D = np.maximum(0.0, 1.0 - U @ U.T)
    np.fill_diagonal(D, 0.0)
    prov = exact._PrecomputedProvider(D, symmetric=True, is_metric=True, certified=True, metric="cosine")
    w = np.ones(240, dtype=np.float64)
    init = np.array([0, 120], dtype=np.int64)

    for ef in (False, True):
        res = exact._trishell_pam_core(
            prov,
            init,
            w,
            p=2,
            metric="cosine",
            tol=1e-9,
            max_iter=50,
            X_cli=None,
            X_cand=None,
            eager_fallback=ef,
        )
        assert res.converged is True
        _assert_1swap_local_optimum(D, res, w=w, tol=1e-9)

    # Low-RAM path (maintain_rho=False) also works without X_cli/X_cand
    monkeypatch.setattr(exact, "_get_avail_ram", lambda: 100)
    for ef in (False, True):
        res_lr = exact._trishell_pam_core(
            prov,
            init,
            w,
            p=2,
            metric="cosine",
            tol=1e-9,
            max_iter=50,
            X_cli=None,
            X_cand=None,
            eager_fallback=ef,
        )
        assert res_lr.converged is True
        _assert_1swap_local_optimum(D, res_lr, w=w, tol=1e-9)


# ---------------------------------------------------------------------------
# 8. Iteration 4 Regression Tests (n > 2048 Tiled Swap Deltas d > 32 / d > 64,
#    accumulate_fastpam_tile_direct, & fused_simd_swap_deltas use_numba=False)
# ---------------------------------------------------------------------------


def test_n_gt_2048_high_d_extreme_weight_no_cycling_and_parity():
    """Challenger r3 #1: n=4200, d=64 euclidean (w0=1e8, 1e10) & d=128 cosine converge with Mode B parity."""
    rng = np.random.default_rng(202)
    _ = rng.normal(size=(4200, 16))
    X_64 = rng.normal(size=(4200, 64))
    X_64[10:40] = X_64[0]
    X_64[50:70] = X_64[45]
    init = [0, 45, 100, 150, 200]

    for w0 in (1e8, 1e10):
        w = np.ones(4200, dtype=np.float64)
        w[0] = w0
        w[45] = 1e4

        r_fp1 = exact.fast_pam1(
            X_64,
            k=5,
            metric="euclidean",
            init=init,
            weights=w,
            tol=0.0,
            max_iter=20,
            use_trishell=False,
            matrix_free=True,
            device="cpu",
        )
        r_b = exact.trishell_fast_pam1(
            X_64,
            k=5,
            metric="euclidean",
            init=init,
            weights=w,
            tol=0.0,
            max_iter=20,
            eager_fallback=False,
            matrix_free=True,
            device="cpu",
        )
        r_a = exact.trishell_fast_pam1(
            X_64,
            k=5,
            metric="euclidean",
            init=init,
            weights=w,
            tol=0.0,
            max_iter=20,
            eager_fallback=True,
            matrix_free=True,
            device="cpu",
        )
        assert r_fp1.converged is True
        assert r_b.converged is True
        assert r_a.converged is True
        assert r_b.n_iter == r_fp1.n_iter
        assert np.array_equal(r_b.medoid_indices, r_fp1.medoid_indices)
        assert np.array_equal(r_b.labels, r_fp1.labels)

        for bs in (1, 8, 64):
            r_bfp = exact.batched_faster_pam(
                X_64,
                k=5,
                metric="euclidean",
                init=init,
                weights=w,
                batch_size=bs,
                tol=0.0,
                max_iter=20,
                matrix_free=True,
                device="cpu",
            )
            assert r_bfp.converged is True

    # Other d=64 metrics (sqeuclidean, manhattan, chebyshev) + d=128 cosine
    w8 = np.ones(4200, dtype=np.float64)
    w8[0] = 1e8
    w8[45] = 1e4
    for metric in ("sqeuclidean", "manhattan", "chebyshev"):
        r_m = exact.batched_faster_pam(
            X_64,
            k=5,
            metric=metric,
            init=init,
            weights=w8,
            batch_size=64,
            tol=0.0,
            max_iter=20,
            matrix_free=True,
            device="cpu",
        )
        assert r_m.converged is True

    X_128 = rng.normal(size=(4200, 128))
    X_128[10:40] = X_128[0]
    X_128[50:70] = X_128[45]
    r_128_bfp = exact.batched_faster_pam(
        X_128,
        k=5,
        metric="cosine",
        init=init,
        weights=w8,
        batch_size=64,
        tol=0.0,
        max_iter=30,
        matrix_free=True,
        device="cpu",
    )
    r_128_mb = exact.trishell_fast_pam1(
        X_128,
        k=5,
        metric="cosine",
        init=init,
        weights=w8,
        tol=0.0,
        max_iter=30,
        eager_fallback=False,
        matrix_free=True,
        device="cpu",
    )
    r_128_fp1 = exact.fast_pam1(
        X_128,
        k=5,
        metric="cosine",
        init=init,
        weights=w8,
        tol=0.0,
        max_iter=30,
        use_trishell=False,
        matrix_free=True,
        device="cpu",
    )
    assert r_128_bfp.converged is True
    assert r_128_mb.converged is True
    assert r_128_fp1.converged is True
    assert np.array_equal(r_128_mb.medoid_indices, r_128_fp1.medoid_indices)

    # Bipartite 1D candidates subset > 2048 clients with high d and extreme weight
    X_bip = X_64[:2500]
    w_bip = np.ones(2500, dtype=np.float64)
    w_bip[0] = 1e8
    w_bip[50] = 1e4
    cands_1d = np.arange(0, 2500, 2, dtype=np.int64)
    r_bip = exact.batched_faster_pam(
        X_bip,
        k=5,
        metric="euclidean",
        init=[0, 50, 100, 150, 200],
        weights=w_bip,
        batch_size=64,
        tol=0.0,
        max_iter=20,
        is_metric=False,
        candidates=cands_1d,
        device="cpu",
    )
    assert r_bip.converged is True


@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine"])
def test_fused_simd_swap_deltas_numpy_no_duplicate_cancellation(metric: str):
    """Challenger r3 #2: fused_simd_swap_deltas(use_numba=False) handles duplicate candidates at n=4300, w0=1e8."""
    rng = np.random.default_rng(888)
    X = rng.normal(size=(4300, 12))
    X[10:25] = X[0]
    X[50] = X[51] = 0.0
    w = rng.uniform(0.5, 3.0, size=4300)
    w[0] = 1e8
    w[10] = 0.0
    meds = np.array([0, 50, 200, 800, 1500, 3000], dtype=np.int64)

    D_med = simd_kernels.simd_pairwise_distances(X, X[meds], metric=metric, dtype=np.float64)
    n1 = np.argmin(D_med, axis=1)
    d1 = D_med[np.arange(4300), n1]
    tmp = D_med.copy()
    tmp[np.arange(4300), n1] = np.inf
    d2 = tmp[np.arange(4300), np.argmin(tmp, axis=1)]
    rem = np.bincount(n1, weights=w * (d2 - d1), minlength=6)

    cands = np.array([10, 11, 51], dtype=np.int64)
    bs, bc, bd, _ = simd_kernels.fused_simd_swap_deltas(
        X, meds, cands, n1, d1, d2, w, rem, metric=metric, tie_tol=1e-12, use_numba=False
    )
    assert (bs, bc, bd) == (-1, -1, 0.0)


def test_accumulate_fastpam_tile_direct_numba_numpy_parity():
    """Verify accumulate_fastpam_tile_direct matches brute-force swap deltas in both Numba and NumPy."""
    rng = np.random.default_rng(777)
    n, d, k = 120, 8, 4
    X = rng.normal(size=(n, d))
    X[10] = X[0]
    w = rng.uniform(0.5, 2.0, size=n)
    w[0] = 1e8
    meds = np.array([0, 30, 60, 90], dtype=np.int64)
    cands = np.array([10, 15, 45, 75, 105], dtype=np.int64)
    D = _pairwise_oracle(X, X, "euclidean")
    sub = D[:, meds]
    n1 = np.argmin(sub, axis=1)
    d1 = sub[np.arange(n), n1]
    sub_c = sub.copy()
    sub_c[np.arange(n), n1] = np.inf
    d2 = sub_c[np.arange(n), np.argmin(sub_c, axis=1)]

    ref = np.empty((len(cands), k), dtype=np.float64)
    simd_kernels.classic_pam_swap_deltas(
        np.ascontiguousarray(D[:, cands].T), n1, d1, d2, w, ref
    )

    for use_nb in (True, False):
        out = np.zeros((len(cands), k), dtype=np.float64)
        for r0 in range(0, n, 40):
            r1 = min(n, r0 + 40)
            simd_kernels.accumulate_fastpam_tile_direct(
                D[r0:r1, cands], r0, cands, n1, d1, d2, w, out, zero_self=True, use_numba=use_nb
            )
        assert np.allclose(out, ref, rtol=1e-12, atol=1e-11)
        assert np.allclose(out[0, 0], 0.0, rtol=0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# 9. Milestone M2B Regression & Invariant Tests (Fused Mode A, Adaptive
#    Bailout, m_surv < 4 @ n > 8192, Low-d Anchor, Direct SIMD, LB/Swap)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev", "sqeuclidean", "cosine", "precomputed"])
def test_mode_a_fused_m_surv_lt4_n_gt_8192_exact_parity(metric: str, monkeypatch):
    """M2B #1: m_surv < 4 at n > 8192 has exact parity and 0 calls to _trishell_eval_range_par_*_numba."""
    rng = np.random.default_rng(501)
    n, k, d = 8300, 12, 8
    centers = 30.0 * np.eye(k, d)
    if metric == "cosine":
        centers = np.eye(k, d)
        for j in range(k):
            centers[j] = 0.0
            centers[j, j % d] = 1.0 if j < d else -1.0
            if j >= d:
                centers[j, (j + 1) % d] = 1.0
        labels_gen = np.arange(n) % k
        X = centers[labels_gen] + rng.normal(0.0, 0.02, size=(n, d))
    else:
        labels_gen = np.arange(n) % k
        X = centers[labels_gen] + rng.normal(0.0, 0.25, size=(n, d))
    w = np.ones(n, dtype=np.float64)

    rp_calls = [0]
    orig_rpf = simd_kernels._trishell_eval_range_par_features_numba
    orig_rpp = simd_kernels._trishell_eval_range_par_precomputed_numba

    def _spy_rpf(*args, **kwargs):
        rp_calls[0] += 1
        return orig_rpf(*args, **kwargs)

    def _spy_rpp(*args, **kwargs):
        rp_calls[0] += 1
        return orig_rpp(*args, **kwargs)

    monkeypatch.setattr(simd_kernels, "_trishell_eval_range_par_features_numba", _spy_rpf)
    monkeypatch.setattr(simd_kernels, "_trishell_eval_range_par_precomputed_numba", _spy_rpp)

    is_pre = metric == "precomputed"
    if is_pre:
        D_pre = _pairwise_oracle(X, X, "euclidean")
        prov = exact._PrecomputedProvider(D_pre, symmetric=True, is_metric=True, certified=True)
        X_in = D_pre
        X_eval = None
        D_T = prov.get_D_T()
        p = 1
        z_m = None
    else:
        prov, X_f, _ = exact._build_provider(X, metric=metric, device="cpu", matrix_free=True)
        assert X_f is not None
        X_in = X_f
        p = 1 if metric in ("euclidean", "manhattan", "chebyshev") else 2
        if metric == "cosine":
            U64, z_m = simd_kernels._prepare_cosine_unit(X_f)
            X_eval = U64
        else:
            U64, z_m = None, None
            X_eval = X_f
        D_T = None

    meds = np.array([int(np.where(labels_gen == c)[0][0]) for c in range(k)], dtype=np.int64)
    # Perturb medoids to cluster boundaries so improving swaps exist
    meds_pert = np.array([int(np.where(labels_gen == c)[0][1]) for c in range(k)], dtype=np.int64)
    state = exact._init_trishell_state(
        prov,
        meds_pert,
        w,
        p=p,
        metric=("euclidean" if is_pre else metric),
        eps_scale=1e-11,
        X_cli=(None if is_pre else X_f),
        X_cand=(None if is_pre else X_f),
        U_cli64=(U64 if metric == "cosine" else None),
        z_cli=z_m,
        U_cand64=(U64 if metric == "cosine" else None),
        z_cand=z_m,
        same_space=True,
        cand_to_global=None,
        D_cc_precomputed=None,
        eager_fallback=True,
    )
    assert state.g_cache is not None and state.g_state is not None
    assert state.g_lb_mat is not None and state.h_lb_mat is not None
    assert state.rho_cand_med is not None

    # Direct kernel parity with m_surv = 2 < 4 at n = 8300 > 8192
    c_surv = np.array([int(np.where(labels_gen == 0)[0][5]), int(np.where(labels_gen == 0)[0][6])], dtype=np.int64)
    cand_orig = np.arange(n, dtype=np.int64)
    dv_slot, _ = simd_kernels.trishell_eval_slot_batch(
        0,
        c_surv,
        state.rho_cand_med,
        float(state.removal_losses[0]),
        1e-11,
        state.shells,
        state.g_cache.copy(),
        state.g_state.copy(),
        cand_orig,
        D_T=D_T,
        X_cli=X_eval,
        X_cand=X_eval,
        z_cli=z_m,
        z_cand=z_m,
        metric=("euclidean" if is_pre else metric),
        same_space=True,
        uniform_batch=False,
    )
    cols_ref = prov.cols(c_surv) if not is_pre else D_T[c_surv].T
    ref_T = np.empty((len(c_surv), k), dtype=np.float64)
    simd_kernels.classic_pam_swap_deltas(
        np.ascontiguousarray(cols_ref.T), state.n1, state.d1, state.d2, w, ref_T
    )
    assert np.allclose(dv_slot, ref_T[:, 0], rtol=1e-12, atol=1e-12)
    assert rp_calls[0] == 0

    # Fused Mode A minibatch with m_surv = 2 (both Numba and NumPy fallback, lb_batch=None)
    gc_nb = state.g_cache.copy()
    gs_nb = state.g_state.copy()
    bs_nb, bc_nb, bd_nb, _ = simd_kernels.trishell_eval_minibatch_fused(
        c_surv,
        state.rho_cand_med,
        thresh_eff=1e9,
        tie_tol=1e-12,
        eps_scale=1e-11,
        shells=state.shells,
        g_cache=gc_nb,
        g_state=gs_nb,
        cand_orig_idx=cand_orig,
        g_lb_mat=state.g_lb_mat,
        h_lb_mat=state.h_lb_mat,
        D_T=D_T,
        X_cli=X_eval,
        X_cand=X_eval,
        z_cli=z_m,
        z_cand=z_m,
        metric=("precomputed" if is_pre else metric),
        same_space=True,
        check_dense_fallback=False,
        use_numba=True,
    )
    gc_np = state.g_cache.copy()
    gs_np = state.g_state.copy()
    bs_np, bc_np, bd_np, _ = simd_kernels.trishell_eval_minibatch_fused(
        c_surv,
        state.rho_cand_med,
        thresh_eff=1e9,
        tie_tol=1e-12,
        eps_scale=1e-11,
        shells=state.shells,
        g_cache=gc_np,
        g_state=gs_np,
        cand_orig_idx=cand_orig,
        g_lb_mat=state.g_lb_mat,
        h_lb_mat=state.h_lb_mat,
        D_T=D_T,
        X_cli=X_eval,
        X_cand=X_eval,
        z_cli=z_m,
        z_cand=z_m,
        metric=("precomputed" if is_pre else metric),
        same_space=True,
        check_dense_fallback=False,
        use_numba=False,
    )
    assert (bs_nb, bc_nb) == (bs_np, bc_np)
    assert np.isclose(bd_nb, bd_np, rtol=1e-12, atol=1e-12)
    row_ref = 1 if bc_nb == c_surv[1] else 0
    assert np.isclose(bd_nb, ref_T[row_ref, bs_nb], rtol=1e-12, atol=1e-12)

    # End-to-end batched_faster_pam at n = 8300 > 8192 with batch_size = 32
    res = exact.batched_faster_pam(
        X_in,
        k=k,
        metric=metric,
        init=meds,
        batch_size=32,
        tol=1e-9,
        max_iter=15,
        is_metric=(True if is_pre else None),
        matrix_free=(not is_pre),
        device="cpu",
    )
    assert res.converged is True
    assert rp_calls[0] == 0

    # Fast exact 1-swap optimality check via batched_swap_deltas across all non-medoids
    n1_f, n2_f, d1_f, d2_f = prov.nearest_two(res.medoid_indices)
    td_f = float(np.sum(w * d1_f))
    assert np.isclose(res.total_deviation, td_f, rtol=1e-11, atol=1e-11)
    rem_f = exact._compute_removal_losses(n1_f, d1_f, d2_f, w, k)
    non_med_f = np.setdiff1d(np.arange(n, dtype=np.int64), res.medoid_indices)
    tie_tol = 1e-12 * max(1.0, td_f)
    thresh_eff = min(-1e-9 * max(1.0, td_f), -tie_tol)
    bs_chk, _, bd_chk, _ = prov.batched_swap_deltas(
        res.medoid_indices, non_med_f, n1_f, d1_f, d2_f, w, rem_f, tie_tol=tie_tol
    )
    assert bs_chk < 0 or bd_chk >= thresh_eff - 1e-11


def test_mode_a_low_d_anchor_does_not_force_hybrid_range_par(monkeypatch):
    """M2B #2: d=2, n=2500, k=10 ring/clustered Mode A triggers 0 range_par/owner_batch/nonowner_cluster calls."""
    rng = np.random.default_rng(502)
    n, k = 2500, 10
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    X = np.column_stack([10.0 * np.cos(angles), 10.0 * np.sin(angles)]) + rng.normal(0.0, 1e-4, size=(n, 2))
    D = _pairwise_oracle(X, X, "euclidean")

    counts = {"rp": 0, "own": 0, "non": 0}
    orig_rp = simd_kernels._trishell_eval_range_par_features_numba
    orig_own = simd_kernels.trishell_eval_owner_batch
    orig_non = simd_kernels.trishell_eval_nonowner_cluster

    def _spy_rp(*a, **kw):
        counts["rp"] += 1
        return orig_rp(*a, **kw)

    def _spy_own(*a, **kw):
        counts["own"] += 1
        return orig_own(*a, **kw)

    def _spy_non(*a, **kw):
        counts["non"] += 1
        return orig_non(*a, **kw)

    monkeypatch.setattr(simd_kernels, "_trishell_eval_range_par_features_numba", _spy_rp)
    monkeypatch.setattr(simd_kernels, "trishell_eval_owner_batch", _spy_own)
    monkeypatch.setattr(simd_kernels, "trishell_eval_nonowner_cluster", _spy_non)

    res = exact.batched_faster_pam(
        X, k=k, metric="euclidean", init="lab", batch_size=64, random_state=7, matrix_free=True, device="cpu"
    )
    assert res.converged is True
    assert counts == {"rp": 0, "own": 0, "non": 0}
    _assert_1swap_local_optimum(D, res)


def test_mode_a_adaptive_bailout_delayed_vs_persistent_dense():
    """M2B #3: Delayed tightening stays in TriShell; persistent dense workload bails out cleanly."""
    rng = np.random.default_rng(503)

    # (a) 10 separated clusters in d=16 manhattan, boundary medoids -> upfront_ratio in (0.55, 0.75)
    # After initial swaps snap medoids to cluster centers, ratio collapses -> stays in TriShell!
    k_a, n_per = 10, 100
    centers_a = 29.5 * np.eye(k_a, 16)
    X_a = np.vstack([rng.normal(centers_a[c], 1.2, size=(n_per, 16)) for c in range(k_a)])
    bad_init = np.array(
        [
            c * n_per + int(np.argmax(np.sum(np.abs(X_a[c * n_per : (c + 1) * n_per] - centers_a[c]), axis=1)))
            for c in range(k_a)
        ],
        dtype=np.int64,
    )
    prov_a, X_af, _ = exact._build_provider(X_a, metric="manhattan", device="cpu", matrix_free=True)
    w_a = np.ones(k_a * n_per, dtype=np.float64)
    st_a = exact._init_trishell_state(
        prov_a, bad_init, w_a, p=1, metric="manhattan", eps_scale=1e-11,
        X_cli=X_af, X_cand=X_af, U_cli64=None, z_cli=None, U_cand64=None, z_cand=None,
        same_space=True, cand_to_global=None, D_cc_precomputed=None, eager_fallback=True,
    )
    non_m = np.where(~st_a.is_medoid)[0].astype(np.int64)
    cl_sz = (st_a.shells["cl_end"] - st_a.shells["cl_start"]).astype(np.float64)
    eg, eh = simd_kernels.trishell_est_init_evals(st_a.g_lb_mat, st_a.h_lb_mat, st_a.g_state, non_m, cl_sz)
    upfront_ratio = (eg + eh) / float(len(st_a.shells["cl_orig_idx"]) * len(non_m))
    assert 0.55 < upfront_ratio < 0.75

    res_ts = exact.trishell_fast_pam1(
        X_a, k=k_a, metric="manhattan", init=bad_init, eager_fallback=True, random_state=3, matrix_free=True, device="cpu"
    )
    res_a3 = exact.batched_faster_pam(
        X_a, k=k_a, metric="manhattan", init=bad_init, is_metric=False, batch_size=64, random_state=3, matrix_free=True, device="cpu"
    )
    assert res_ts.converged is True
    assert res_ts.regime_used != "regime1_trishell_eager_fallback"
    assert res_ts.n_distance_evals < 0.4 * res_a3.n_distance_evals
    assert np.isclose(res_ts.total_deviation, res_a3.total_deviation, rtol=1e-11)

    # (b) Overlapping high-dimensional isotropic cloud -> persistent dense batches trigger adaptive bailout
    X_b = rng.normal(0.0, 1.0, size=(600, 16))
    D_b = _pairwise_oracle(X_b, X_b, "euclidean")
    init_b = np.arange(0, 600, 60, dtype=np.int64)
    res_b = exact.trishell_fast_pam1(
        X_b, k=10, metric="euclidean", init=init_b, eager_fallback=True, max_iter=50, random_state=5, matrix_free=True, device="cpu"
    )
    assert res_b.regime_used == "regime1_trishell_eager_fallback"
    assert res_b.converged is True
    assert res_b.n_iter <= 50
    _assert_1swap_local_optimum(D_b, res_b)

    res_b_cap = exact.trishell_fast_pam1(
        X_b, k=10, metric="euclidean", init=init_b, eager_fallback=True, max_iter=2, random_state=5, matrix_free=True, device="cpu"
    )
    assert res_b_cap.n_iter <= 2


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_fused_simd_swap_deltas_direct_mode_cosine_and_l2(metric: str, monkeypatch):
    """M2B #4: use_direct=True routes via fused_simd_swap_deltas(direct=True) with zero cycling at tol=0.0."""
    rng = np.random.default_rng(504)
    n, d, k = 4200, 16, 5
    X = rng.normal(size=(n, d))
    X[10:30] = X[0]
    X[50:65] = X[45]
    w = np.ones(n, dtype=np.float64)
    w[0] = 1e8
    w[45] = 1e4
    init = [0, 45, 100, 150, 200]

    direct_calls = [0]
    orig_fused = simd_kernels.fused_simd_swap_deltas

    def _spy_fused(*args, **kwargs):
        if kwargs.get("direct", False):
            direct_calls[0] += 1
        return orig_fused(*args, **kwargs)

    monkeypatch.setattr(simd_kernels, "fused_simd_swap_deltas", _spy_fused)

    res = exact.batched_faster_pam(
        X, k=k, metric=metric, init=init, weights=w, batch_size=32, tol=0.0, max_iter=20,
        is_metric=False, matrix_free=True, device="cpu",
    )
    assert res.converged is True
    assert direct_calls[0] > 0

    # Direct parity check on both b < 16 (chunked) and b >= 16 (non-chunked), Numba vs NumPy vs classic_pam
    meds = res.medoid_indices
    prov, X_f, _ = exact._build_provider(X, metric=metric, device="cpu", matrix_free=True)
    n1, _, d1, d2 = prov.nearest_two(meds)
    rem = exact._compute_removal_losses(n1, d1, d2, w, k)
    for cands in (
        np.array([10, 11, 51, 300], dtype=np.int64),
        np.concatenate([np.array([10, 51], dtype=np.int64), np.arange(500, 520, dtype=np.int64)]),
    ):
        cols = prov.cols(cands)
        ref_T = np.empty((len(cands), k), dtype=np.float64)
        simd_kernels.classic_pam_swap_deltas(np.ascontiguousarray(cols.T), n1, d1, d2, w, ref_T)
        bs_ref, bc_ref, bd_ref, _ = simd_kernels.select_best_swap_sequential(ref_T, cands, tie_tol=1e-12)
        for use_nb in (True, False):
            bs, bc, bd, dw = orig_fused(
                X_f, meds, cands, n1, d1, d2, w, rem, metric=metric, tie_tol=1e-12, use_numba=use_nb, direct=True
            )
            assert (bs, bc) == (bs_ref, bc_ref)
            assert np.isclose(bd, bd_ref, rtol=1e-12, atol=1e-11)
            if bc >= 0:
                assert dw.shape == (n,) and dw[bc] == 0.0


def test_trishell_aggregate_lb_small_and_large_batch_no_cancellation():
    """M2B #5: Small & large (m_c*k > 8192) LB aggregation cancellation + eager _incremental_swap_update parity."""
    k = 20
    n_cand = 600
    g_lb_mat = np.zeros((k, n_cand), dtype=np.float64)
    h_lb_mat = np.zeros((k, n_cand), dtype=np.float64)
    g_lb_mat[0, :] = -1e16
    g_lb_mat[10, :] = -1e-2
    g_lb_mat[19, :] = -1.0

    for m_c in (1, 3, 64, 512):
        cands = np.arange(m_c, dtype=np.int64)
        for use_nb in (True, False):
            out = simd_kernels.trishell_aggregate_lb_batch(g_lb_mat, h_lb_mat, cands, use_numba=use_nb)
            assert np.allclose(out[0], -1.01, rtol=0.0, atol=1e-15)
            assert np.allclose(out[10], -1e16 - 1.0, rtol=1e-14, atol=0.0)
            assert np.allclose(out[19], -1e16 - 1e-2, rtol=1e-14, atol=0.0)

    # Fused eager_fallback=True _incremental_swap_update parity vs from-scratch repack
    rng = np.random.default_rng(505)
    for metric, p in (("euclidean", 1), ("manhattan", 1), ("sqeuclidean", 2), ("cosine", 2)):
        X = np.vstack([rng.normal(8.0 * np.eye(4, 8)[c], 0.3, size=(30, 8)) for c in range(4)])
        if metric == "cosine":
            X[0] = 0.0
        n = X.shape[0]
        w = rng.uniform(0.5, 2.0, size=n)
        w[5:10] = 0.0
        prov, X_f, _ = exact._build_provider(X, metric=metric, device="cpu", matrix_free=True)
        assert X_f is not None
        U64, z_m = (simd_kernels._prepare_cosine_unit(X_f) if metric == "cosine" else (None, None))
        state = exact._init_trishell_state(
            prov, np.array([1, 32, 62, 95], dtype=np.int64), w, p=p, metric=metric, eps_scale=1e-11,
            X_cli=X_f, X_cand=X_f, U_cli64=U64, z_cli=z_m, U_cand64=U64, z_cand=z_m,
            same_space=True, cand_to_global=None, D_cc_precomputed=None, eager_fallback=True,
        )
        D_ora = _pairwise_oracle(X_f, X_f, metric)
        rho_ora = D_ora if p == 1 else (
            _pairwise_oracle(X_f, X_f, "euclidean") if metric == "sqeuclidean"
            else simd_kernels.cosine_half_chord_pairwise(X_f)
        )
        for s, c_in in ((0, 15), (3, 100), (1, 6), (2, 75)):
            d_win = prov.cols(np.array([c_in], dtype=np.int64)).ravel()
            non_med = np.append(
                np.where((~state.is_medoid) & (np.arange(n) != c_in))[0].astype(np.int64),
                np.int64(state.medoids[s]),
            )
            exact._incremental_swap_update(
                state, prov, s, c_in, d_win, non_med, X_f, X_f, U64, z_m, U64, z_m, None, None
            )
            n1_ref, n2_ref, d1_ref, d2_ref = prov.nearest_two(state.medoids)
            assert np.array_equal(state.n1, n1_ref)
            assert np.array_equal(state.n2, n2_ref)
            assert np.allclose(state.d1, d1_ref, rtol=1e-13, atol=1e-13)
            assert np.allclose(state.d2, d2_ref, rtol=1e-13, atol=1e-13)
            assert np.isclose(state.td, float(np.sum(w * d1_ref)), rtol=1e-12, atol=1e-12)
            rho1_ref = rho_ora[np.arange(n), state.medoids[n1_ref]]
            rho2_ref = rho_ora[np.arange(n), state.medoids[n2_ref]]
            sh_ref = simd_kernels.trishell_pack_shells(n1_ref, d1_ref, d2_ref, rho1_ref, rho2_ref, w, 4)
            for key in ("cl_orig_idx", "cl_start", "cl_end", "cl_rho_max", "cl_rho2_max", "cl_rem_loss"):
                assert np.allclose(state.shells[key], sh_ref[key], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_mode_a_bipartite_and_1d_candidates_fused_parity(metric: str):
    """M2B #6: Fused Mode A with 1D candidates subset & 2D bipartite (same_space=False, n > 8192)."""
    rng = np.random.default_rng(506)
    n_cli, k, d = 8400, 6, 8
    centers = 15.0 * np.eye(k, d)
    if metric == "cosine":
        centers = np.eye(k, d)
    labels_gen = np.arange(n_cli) % k
    X_cli = centers[labels_gen] + rng.normal(0.0, 0.08 if metric == "cosine" else 0.4, size=(n_cli, d))

    # 1. 1D candidates subset at n > 8192
    cands_1d = np.arange(0, n_cli, 20, dtype=np.int64)  # 420 candidates
    res_1d = exact.batched_faster_pam(
        X_cli, k=k, metric=metric, candidates=cands_1d, batch_size=32, random_state=9, matrix_free=True, device="cpu"
    )
    assert res_1d.converged is True
    assert set(res_1d.medoid_indices.tolist()).issubset(set(cands_1d.tolist()))
    prov_1d = exact._BipartiteFeatureProvider(X_cli, X_cli[cands_1d], metric=metric, device="cpu")
    local_meds = np.array([int(np.where(cands_1d == m)[0][0]) for m in res_1d.medoid_indices], dtype=np.int64)
    w_cli = np.ones(n_cli, dtype=np.float64)
    n1_1d, n2_1d, d1_1d, d2_1d = prov_1d.nearest_two(local_meds)
    td_1d = float(np.sum(w_cli * d1_1d))
    assert np.isclose(res_1d.total_deviation, td_1d, rtol=1e-11, atol=1e-11)
    rem_1d = exact._compute_removal_losses(n1_1d, d1_1d, d2_1d, w_cli, k)
    non_1d = np.setdiff1d(np.arange(len(cands_1d), dtype=np.int64), local_meds)
    tie_tol_1d = 1e-12 * max(1.0, td_1d)
    thresh_1d = min(-1e-9 * max(1.0, td_1d), -tie_tol_1d)
    bs_1d, _, bd_1d, _ = prov_1d.batched_swap_deltas(local_meds, non_1d, n1_1d, d1_1d, d2_1d, w_cli, rem_1d, tie_tol=tie_tol_1d)
    assert bs_1d < 0 or bd_1d >= thresh_1d - 1e-11

    # 2. 2D bipartite (same_space=False) at n_cli = 8400 > 8192
    X_cand = centers + rng.normal(0.0, 0.1 if metric == "cosine" else 0.5, size=(k, d))
    X_cand = np.vstack([X_cand] * 40)  # 240 separate candidates
    res_bip = exact.bipartite_pam(
        X_cli, X_cand, k=k, metric=metric, method="faster_pam", batch_size=32, random_state=9, device="cpu"
    )
    assert res_bip.converged is True
    prov_bip = exact._BipartiteFeatureProvider(X_cli, X_cand, metric=metric, device="cpu")
    n1_b, n2_b, d1_b, d2_b = prov_bip.nearest_two(res_bip.medoid_indices)
    td_b = float(np.sum(w_cli * d1_b))
    assert np.isclose(res_bip.total_deviation, td_b, rtol=1e-11, atol=1e-11)
    rem_b = exact._compute_removal_losses(n1_b, d1_b, d2_b, w_cli, k)
    non_b = np.setdiff1d(np.arange(len(X_cand), dtype=np.int64), res_bip.medoid_indices)
    tie_tol_b = 1e-12 * max(1.0, td_b)
    thresh_b = min(-1e-9 * max(1.0, td_b), -tie_tol_b)
    bs_b, _, bd_b, _ = prov_bip.batched_swap_deltas(res_bip.medoid_indices, non_b, n1_b, d1_b, d2_b, w_cli, rem_b, tie_tol=tie_tol_b)
    assert bs_b < 0 or bd_b >= thresh_b - 1e-11




