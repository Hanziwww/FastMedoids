# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Milestone M3: CV-Bandit++ (Theorems 4-5) & DualBridge-Medoids (Theorems 6-7)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fastmedoid._v2_legacy import bandit, coreset, exact, oracles
from fastmedoid._v2_legacy.backends import gemm_tiled, simd_kernels, tiled_pairwise_distances
from fastmedoid._v2_legacy.types import MedoidResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pairwise_matrix(X_or_D: np.ndarray, metric: str) -> np.ndarray:
    if metric == "precomputed":
        return np.asarray(X_or_D, dtype=np.float64)
    return np.asarray(
        tiled_pairwise_distances(X_or_D, X_or_D, metric=metric, device="cpu", center=True),
        dtype=np.float64,
    )


def _exact_swap_deltas(
    D: np.ndarray, medoids: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = D.shape[0]
    k = len(medoids)
    sub = D[:, medoids]
    n1 = np.argmin(sub, axis=1).astype(np.int64)
    d1 = sub[np.arange(n), n1]
    sub_cp = sub.copy()
    sub_cp[np.arange(n), n1] = np.inf
    n2 = np.argmin(sub_cp, axis=1).astype(np.int64)
    d2 = sub_cp[np.arange(n), n2]

    is_med = np.zeros(n, dtype=bool)
    is_med[medoids] = True
    non_meds = np.where(~is_med)[0].astype(np.int64)

    td_cur = float(np.dot(w, d1))
    deltas = np.empty((k, len(non_meds)), dtype=np.float64)
    for i in range(k):
        for j, c in enumerate(non_meds):
            m_new = medoids.copy()
            m_new[i] = c
            td_new = float(np.dot(w, np.min(D[:, m_new], axis=1)))
            deltas[i, j] = td_new - td_cur
    return deltas, non_meds, n1, n2, d1, d2


# ---------------------------------------------------------------------------
# Pillar 2: CV-Bandit++ (Theorems 4 & 5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "metric",
    ["euclidean", "manhattan", "chebyshev", "sqeuclidean", "cosine", "precomputed"],
)
def test_cv_decomposition_nonpositive_exact_parity(metric: str):
    rng = np.random.default_rng(1001)
    n, k = 32, 4
    X = rng.normal(size=(n, 6))
    if metric == "cosine":
        X[0] = 0.0
    if metric == "precomputed":
        # Asymmetric non-metric dissimilarity
        D = rng.uniform(0.1, 10.0, size=(n, n))
        np.fill_diagonal(D, 0.0)
        D[1, 2] = 0.01
        D[2, 1] = 9.9
    else:
        D = _pairwise_matrix(X, metric)

    w = rng.uniform(0.5, 4.0, size=n)
    w[:3] = 0.0
    medoids = np.array([1, 7, 15, 25], dtype=np.int64)
    exact_deltas, non_meds, n1, _, d1, d2 = _exact_swap_deltas(D, medoids, w)
    rem_losses = exact._compute_removal_losses(n1, d1, d2, w, k)

    for i in range(k):
        for j, c in enumerate(non_meds):
            d_oc = D[:, c]
            psi = np.where(n1 == i, np.minimum(0.0, d_oc - d2), np.minimum(0.0, d_oc - d1))
            assert np.all(psi <= 0.0)
            recon = rem_losses[i] + float(np.dot(w, psi))
            assert np.isclose(recon, exact_deltas[i, j], rtol=1e-11, atol=1e-11)


def test_ht_d2_mixture_branches_and_unbiasedness():
    rng = np.random.default_rng(1002)
    n = 25
    w = rng.uniform(0.5, 3.0, size=n)
    w[0] = 0.0
    w[1] = 1e-305  # tiny positive weight must not underflow alpha_o

    # Branch 1: TD > 0, S2 > 0
    d1 = rng.uniform(0.2, 5.0, size=n)
    d2 = d1 + rng.uniform(0.5, 8.0, size=n)
    td = float(np.dot(w, d1))
    s2 = float(np.dot(w, d2))
    p1, a1, w_tot1 = bandit._ht_d2_ref_probs(w, d1, d2, td, s2)
    assert np.isclose(float(np.sum(p1)), 1.0, atol=1e-13)
    assert a1[0] == 0.0
    assert np.all(a1 <= 3.0 + 1e-12)
    assert np.allclose(p1 * a1, w / w_tot1, rtol=1e-12, atol=0.0)

    # Exact expectation check against psi
    psi = -rng.uniform(0.0, d2, size=n)
    assert np.isclose(float(np.sum(p1 * a1 * psi)), float(np.dot(w, psi)) / w_tot1, rtol=1e-12)

    # Branch 2: TD == 0, S2 > 0
    d1_zero = np.zeros(n, dtype=np.float64)
    p2, a2, w_tot2 = bandit._ht_d2_ref_probs(w, d1_zero, d2, 0.0, s2)
    assert np.isclose(float(np.sum(p2)), 1.0, atol=1e-13)
    assert a2[0] == 0.0
    assert np.all(a2 <= 2.0 + 1e-12)
    assert np.allclose(p2 * a2, w / w_tot2, rtol=1e-12, atol=0.0)

    # Branch 3: S2 == 0
    d2_zero = np.zeros(n, dtype=np.float64)
    p3, a3, w_tot3 = bandit._ht_d2_ref_probs(w, d1_zero, d2_zero, 0.0, 0.0)
    assert np.isclose(float(np.sum(p3)), 1.0, atol=1e-13)
    assert a3[0] == 0.0
    assert np.all(a3 <= 1.0 + 1e-12)
    assert np.allclose(p3 * a3, w / w_tot3, rtol=1e-12, atol=0.0)


def test_range_collapse_adversarial_outlier_and_empty_cluster():
    # 999 points with d1 ~ 1, d2 ~ 2; 1 boundary outlier in cluster 0 with d2 = 1e4
    n, k = 1000, 3
    w = np.ones(n, dtype=np.float64)
    w[999] = 0.0  # empty positive cluster test: assign cluster 2 ONLY to zero-weight point 999
    n1 = np.zeros(n, dtype=np.int64)
    n1[500:999] = 1
    n1[999] = 2

    d1 = np.ones(n, dtype=np.float64)
    d2 = np.full(n, 2.0, dtype=np.float64)
    d2[0] = 1e4  # adversarial boundary outlier in cluster 0 (L = 10^4)
    d2[999] = 50.0

    td = float(np.dot(w, d1))
    s2 = float(np.dot(w, d2))
    _, alpha, w_tot = bandit._ht_d2_ref_probs(w, d1, d2, td, s2)
    d1_bar = td / w_tot
    d2_bar = s2 / w_tot

    pos_w = w > 0.0
    max_d2_cluster = np.zeros(k, dtype=np.float64)
    has_pos_cluster = np.zeros(k, dtype=bool)
    np.maximum.at(max_d2_cluster, n1[pos_w], d2[pos_w])
    has_pos_cluster[n1[pos_w]] = True
    R_vec = np.where(
        has_pos_cluster,
        3.0 * np.maximum(d1_bar, np.minimum(d2_bar, max_d2_cluster)),
        3.0 * d1_bar,
    )

    # Range collapse: R_i <= 3 * d2_bar << L = 10^4; empty cluster 2 gets 3 * d1_bar
    assert R_vec[0] <= 3.0 * d2_bar + 1e-12
    assert R_vec[0] < 40.0  # old SafeBandit++ would have R_0 > 2e4!
    assert np.isclose(R_vec[2], 3.0 * d1_bar, rtol=1e-12)

    # Worst-case |Z_{(i,c), o}| (when d_oc = 0) bounded by R_i for every o
    for i in range(k):
        psi_worst = np.where(n1 == i, -d2, -d1)
        z_worst = alpha * psi_worst
        assert np.all(z_worst <= 0.0)
        assert np.all(np.abs(z_worst) <= R_vec[i] + 1e-10)
        # Non-owner points bounded by 3 * d1_bar
        non_own = n1 != i
        assert np.all(np.abs(z_worst[non_own]) <= 3.0 * d1_bar + 1e-10)


def test_lazy_virtual_arms_cancellation_free_and_zero_support(monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(1004)
    n, k = 40, 4

    # (a) Cancellation stress: d1 = 1e5, d2 - d1 = 1e-7
    m_ref, m_cur = 18, 12
    d1_ref = np.full(m_ref, 1e5, dtype=np.float64)
    d2_ref = d1_ref + 1e-7
    a_ref = rng.uniform(0.5, 3.0, size=m_ref)
    n1_ref = rng.integers(0, k, size=m_ref, dtype=np.int64)
    D_sub = rng.uniform(1e5 - 2.0, 1e5 + 2.0, size=(m_ref, m_cur))
    D_sub[0, :] = d2_ref[0] + 1.0  # d_oc >= d2 -> exact zero support

    # Brute force exact Z and Z^2
    ref_sum = np.zeros((k, m_cur), dtype=np.float64)
    ref_sq = np.zeros((k, m_cur), dtype=np.float64)
    for i in range(k):
        psi = np.where(n1_ref[:, None] == i, np.minimum(0.0, D_sub - d2_ref[:, None]), np.minimum(0.0, D_sub - d1_ref[:, None]))
        z = a_ref[:, None] * psi
        ref_sum[i] = np.sum(z, axis=0)
        ref_sq[i] = np.sum(z * z, axis=0)

    for use_nb in (True, False):
        if use_nb and not bandit._has_numba():
            continue
        monkeypatch.setattr(simd_kernels, "_HAS_NUMBA", use_nb)
        s_non = np.zeros(m_cur, dtype=np.float64)
        q_non = np.zeros(m_cur, dtype=np.float64)
        s_own = np.zeros((m_cur, k), dtype=np.float64)
        q_own = np.zeros((m_cur, k), dtype=np.float64)
        bandit._cv_bandit_accumulate_tile(
            D_sub, 0, d1_ref, d2_ref, a_ref, n1_ref, s_non, q_non, s_own, q_own
        )
        assert np.allclose(s_non[:, None] + s_own, ref_sum.T, rtol=1e-11, atol=1e-11)
        assert np.allclose(q_non[:, None] + q_own, ref_sq.T, rtol=1e-11, atol=1e-11)

    # (b) Precomputed & feature kernels match brute-force across all metrics (incl. zero-norm cosine)
    if bandit._has_numba():
        monkeypatch.setattr(simd_kernels, "_HAS_NUMBA", True)
        ref_idx = rng.choice(n, size=14, replace=True).astype(np.int64)
        act_cands = np.arange(10, 30, dtype=np.int64)
        m_c = len(act_cands)
        n1_full = rng.integers(0, k, size=n, dtype=np.int64)
        a_full = rng.uniform(0.5, 3.0, size=n)

        for metric in ("manhattan", "chebyshev", "euclidean", "sqeuclidean", "cosine", "precomputed"):
            if metric == "precomputed":
                D = rng.uniform(0.1, 8.0, size=(n, n))
                np.fill_diagonal(D, 0.0)
                D[2, 5] = 0.05
                D[5, 2] = 7.9
                d1_f = rng.uniform(1.0, 4.0, size=n)
                d2_f = d1_f + rng.uniform(0.2, 3.0, size=n)
                s_non = np.zeros(m_c, dtype=np.float64)
                q_non = np.zeros(m_c, dtype=np.float64)
                s_own = np.zeros((m_c, k), dtype=np.float64)
                q_own = np.zeros((m_c, k), dtype=np.float64)
                bandit._cv_bandit_accumulate_precomputed_numba(
                    D, ref_idx, act_cands, d1_f[ref_idx], d2_f[ref_idx], a_full[ref_idx], n1_full[ref_idx],
                    s_non, q_non, s_own, q_own,
                )
                D_sub_m = D[np.ix_(ref_idx, act_cands)]
            else:
                X = rng.normal(size=(n, 8))
                if metric == "cosine":
                    X[ref_idx[0]] = 0.0
                    X[act_cands[0]] = 0.0
                D = _pairwise_matrix(X, metric)
                d1_f = rng.uniform(0.3, 2.0, size=n)
                d2_f = d1_f + rng.uniform(0.2, 2.0, size=n)
                s_non = np.zeros(m_c, dtype=np.float64)
                q_non = np.zeros(m_c, dtype=np.float64)
                s_own = np.zeros((m_c, k), dtype=np.float64)
                q_own = np.zeros((m_c, k), dtype=np.float64)
                ctx = gemm_tiled.GpuTileContext(X, metric=metric, device="cpu")
                if metric == "cosine":
                    bandit._cv_bandit_accumulate_cosine_numba(
                        ctx.U, np.ascontiguousarray(ctx.U[ref_idx]), ctx.zero_mask,
                        np.ascontiguousarray(ctx.zero_mask[ref_idx]), ref_idx, act_cands,
                        d1_f[ref_idx], d2_f[ref_idx], a_full[ref_idx], n1_full[ref_idx],
                        s_non, q_non, s_own, q_own,
                    )
                else:
                    bandit._cv_bandit_accumulate_features_numba(
                        ctx.X_raw, np.ascontiguousarray(ctx.X_raw[ref_idx]), ref_idx, act_cands,
                        d1_f[ref_idx], d2_f[ref_idx], a_full[ref_idx], n1_full[ref_idx],
                        s_non, q_non, s_own, q_own, bandit._CV_METRIC_CODES[metric],
                    )
                D_sub_m = D[np.ix_(ref_idx, act_cands)]

            for i in range(k):
                psi = np.where(
                    n1_full[ref_idx, None] == i,
                    np.minimum(0.0, D_sub_m - d2_f[ref_idx, None]),
                    np.minimum(0.0, D_sub_m - d1_f[ref_idx, None]),
                )
                z = a_full[ref_idx, None] * psi
                assert np.allclose(s_non + s_own[:, i], np.sum(z, axis=0), rtol=1e-11, atol=1e-11)
                assert np.allclose(q_non + q_own[:, i], np.sum(z * z, axis=0), rtol=1e-11, atol=1e-11)


def test_anytime_cs_empty_active_set_and_tie_budget_guards():
    rng = np.random.default_rng(1005)
    # (1) Strict local optimum -> A_r = empty -> clean return with n_iter == 0, converged=True
    X_opt = np.vstack([rng.normal(loc=20.0 * i, scale=0.1, size=(50, 4)) for i in range(3)])
    res_pam = exact.faster_pam(X_opt, k=3, metric="euclidean", random_state=1005)
    res_cv = bandit.cv_bandit_swap(
        X_opt, res_pam.medoid_indices, metric="euclidean", delta=1e-2, max_iters=3, tie_budget=150, rng=1005
    )
    assert res_cv.regime_used == "regime2_cv_bandit"
    assert res_cv.n_iter == 0
    assert res_cv.converged is True
    assert np.isclose(res_cv.total_deviation, res_pam.total_deviation, rtol=1e-12)

    # (2) Direct _cv_bandit_eb_prune empty active set guard (all arms LCB > 0)
    k, m_act = 3, 5
    act_virt = np.ones((m_act, k), dtype=bool)
    rem_mu = np.full(k, 10.0, dtype=np.float64)
    s_non = np.zeros(m_act, dtype=np.float64)
    q_non = np.zeros(m_act, dtype=np.float64)
    s_own = np.zeros((m_act, k), dtype=np.float64)
    q_own = np.zeros((m_act, k), dtype=np.float64)
    R_vec = np.ones(k, dtype=np.float64)
    mu_hat = np.zeros((m_act, k), dtype=np.float64)
    keep, ucb_bstar, min_lcb = bandit._cv_bandit_eb_prune(
        s_non, q_non, s_own, q_own, rem_mu, act_virt, R_vec, t_pulls=64, log_term=2.0, mu_hat=mu_hat
    )
    assert not np.any(keep)
    assert not np.any(act_virt)
    assert math.isinf(ucb_bstar) and math.isinf(min_lcb)

    # (3) Full-n trigger when n <= tie_budget finds exact optimum on planted suboptimal init
    X_small = np.vstack([rng.normal(loc=12.0 * i, scale=0.4, size=(20, 4)) for i in range(3)])
    init_bad = np.array([0, 1, 2], dtype=np.int64)
    res_full_n = bandit.cv_bandit_swap(
        X_small, init_bad, metric="euclidean", max_iters=5, tie_budget=200, rng=1005
    )
    res_exact = exact.faster_pam(X_small, k=3, metric="euclidean", init=init_bad, random_state=1005)
    assert res_full_n.total_deviation <= res_exact.total_deviation + 1e-9

    # (4) Bounded near-tie ring when n > tie_budget
    angles = np.linspace(0.0, 2.0 * np.pi, 400, endpoint=False)
    X_ring = np.column_stack([10.0 * np.cos(angles), 10.0 * np.sin(angles)])
    X_ring += rng.normal(0.0, 1e-5, size=X_ring.shape)
    init_ring = np.array([0, 10, 20, 30], dtype=np.int64)
    D_ring = _pairwise_matrix(X_ring, "euclidean")
    init_td = float(np.sum(np.min(D_ring[:, init_ring], axis=1)))
    res_ring = bandit.cv_bandit_swap(
        X_ring, init_ring, metric="euclidean", max_iters=3, tie_budget=64, eb_tol=1e-4, rng=1005
    )
    assert res_ring.total_deviation < init_td - 1e-4


@pytest.mark.parametrize(
    "metric",
    ["euclidean", "manhattan", "chebyshev", "sqeuclidean", "cosine", "precomputed"],
)
def test_cv_bandit_swap_all_metrics_asymmetric_weighted_and_parity(metric: str, monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(1006)
    n, k = 180, 4
    X = np.vstack([rng.normal(loc=9.0 * i, scale=0.5, size=(45, 6)) for i in range(k)])
    if metric == "cosine":
        dirs = np.eye(k, 6, dtype=np.float64)
        y = np.repeat(np.arange(k), 45)
        X = dirs[y] + rng.normal(0.0, 0.04, size=(n, 6))
        X[0] = 0.0  # zero-norm cosine row
        data = X
        is_metric = None
    elif metric == "precomputed":
        D = _pairwise_matrix(X, "euclidean")
        # Make asymmetric non-metric (A3)
        D[1, 2] = 0.01
        D[2, 1] = 25.0
        D[10, 50] = 100.0
        data = D
        is_metric = False
    else:
        data = X.astype(np.float32)  # also verify float32 path
        is_metric = None

    w = rng.pareto(a=2.0, size=n) + 0.3
    w[:4] = 0.0
    init_meds = np.array([0, 1, 2, 3], dtype=np.int64)

    res1 = bandit.cv_bandit_swap(
        data, init_meds, metric=metric, weights=w, max_iters=4, tie_budget=180, rng=42, is_metric=is_metric
    )
    res2 = bandit.cv_bandit_swap(
        data, init_meds, metric=metric, weights=w, max_iters=4, tie_budget=180, rng=42, is_metric=is_metric
    )
    assert isinstance(res1, MedoidResult)
    assert np.array_equal(res1.medoid_indices, res2.medoid_indices)
    assert res1.total_deviation == res2.total_deviation

    # Parity between fused Numba path and pure-NumPy path
    monkeypatch.setattr(simd_kernels, "_HAS_NUMBA", False)
    res_np = bandit.cv_bandit_swap(
        data, init_meds, metric=metric, weights=w, max_iters=4, tie_budget=180, rng=42, is_metric=is_metric
    )
    assert np.isclose(res1.total_deviation, res_np.total_deviation, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# Pillar 3: DualBridge-Medoids (Theorems 6 & 7)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "sqeuclidean", "cosine"])
def test_dual_bridge_certified_bounds_x_vs_w_and_ilp(metric: str):
    rng = np.random.default_rng(1101)
    n, k = 36, 4
    X = np.vstack([rng.normal(loc=5.0 * i, scale=0.8, size=(9, 5)) for i in range(k)])
    if metric == "cosine":
        dirs = np.eye(k, 5, dtype=np.float64)
        y = np.repeat(np.arange(k), 9)
        X = dirs[y] + rng.normal(0.0, 0.15, size=(n, 5))
    w = rng.uniform(0.5, 2.5, size=n)

    ilp_res = oracles.ilp_kmedoids(X, k=k, metric=metric, weights=w)
    c_res = coreset.build_boosted_sensitivity_coreset(
        X, k=k, metric=metric, epsilon=0.15, delta=0.05, weights=w, rng=1101
    )
    bip_res = coreset.bipartite_pam(
        X, clients=c_res.indices, client_weights=c_res.weights, k=k, metric=metric, random_state=1101
    )

    res_X = oracles.dual_bridge_escape_and_bound(
        X,
        coreset_indices=c_res.indices,
        coreset_weights=c_res.weights,
        full_weights=w,
        medoids_init=bip_res.medoid_indices,
        metric=metric,
        r_w=c_res.r_w,
        epsilon_eff=c_res.epsilon_eff,
        delta=c_res.delta,
        max_iter=60,
        upgrade_to_full_x=True,
    )
    res_W = oracles.dual_bridge_escape_and_bound(
        X,
        coreset_indices=c_res.indices,
        coreset_weights=c_res.weights,
        full_weights=w,
        medoids_init=bip_res.medoid_indices,
        metric=metric,
        r_w=c_res.r_w,
        epsilon_eff=c_res.epsilon_eff,
        delta=c_res.delta,
        max_iter=60,
        upgrade_to_full_x=False,
    )

    assert 0.0 <= res_X.dual_lower_bound <= ilp_res.total_deviation + 1e-7
    assert 0.0 <= res_W.dual_lower_bound <= res_X.dual_lower_bound + 1e-9
    assert np.isclose(res_X.duality_gap, max(0.0, res_X.total_deviation - res_X.dual_lower_bound), atol=1e-12)
    assert res_X.effective_epsilon == c_res.epsilon_eff
    assert res_X.rescaling_factor_rw == c_res.r_w
    assert res_X.certificate_delta == c_res.delta
    assert res_W.certificate_pool == "W"
    assert res_W.L_X is None

    # On n=400 k-star trap, single O(mn) pass L_X improves over L_W / 2^p
    if metric in ("euclidean", "sqeuclidean"):
        hubs = np.zeros((k, 6), dtype=np.float64)
        leaves = []
        for i in range(k):
            hubs[i, 0] = 50.0 * i
            for j in range(99):
                v = hubs[i].copy()
                v[1 + (j % 5)] += 2.0 * (1.0 if j < 50 else -1.0)
                leaves.append(v)
        X_star = np.vstack([hubs, np.array(leaves, dtype=np.float64)])
        W_star = np.arange(k, len(X_star), dtype=np.int64)
        w_star_full = np.ones(len(X_star), dtype=np.float64)
        w_star_core = np.full(len(W_star), float(len(X_star)) / len(W_star), dtype=np.float64)
        res_star_bip = coreset.bipartite_pam(
            X_star, clients=W_star, client_weights=w_star_core, k=k, metric=metric, random_state=1102
        )
        res_star = oracles.dual_bridge_escape_and_bound(
            X_star,
            coreset_indices=W_star,
            coreset_weights=w_star_core,
            full_weights=w_star_full,
            medoids_init=res_star_bip.medoid_indices,
            metric=metric,
            r_w=1.0,
            epsilon_eff=0.05,
            delta=0.05,
            max_iter=50,
            upgrade_to_full_x=True,
        )
        p_exp = 2 if metric == "sqeuclidean" else 1
        assert res_star.L_X is not None
        assert res_star.L_X > res_star.L_W / float(2 ** p_exp) - 1e-6


def test_dual_bridge_multi_medoid_escape_and_greedy_fill():
    rng = np.random.default_rng(1103)
    # 4 well-separated clusters; put all 4 initial medoids in cluster 0 (multi-medoid trap)
    X = np.vstack([rng.normal(loc=30.0 * i, scale=0.3, size=(25, 4)) for i in range(4)])
    n = len(X)
    w = np.ones(n, dtype=np.float64)
    W = np.arange(0, n, 2, dtype=np.int64)  # 50 coreset clients spanning all 4 clusters
    w_core = np.full(len(W), 2.0, dtype=np.float64)

    init_trapped = np.array([0, 2, 4, 6], dtype=np.int64)
    D_full = _pairwise_matrix(X, "euclidean")
    td_init = float(np.sum(np.min(D_full[:, init_trapped], axis=1)))

    res_esc = oracles.dual_bridge_escape_and_bound(
        X,
        coreset_indices=W,
        coreset_weights=w_core,
        full_weights=w,
        medoids_init=init_trapped,
        metric="euclidean",
        r_w=1.0,
        epsilon_eff=0.05,
        delta=0.05,
        max_iter=60,
        upgrade_to_full_x=True,
    )
    assert res_esc.escaped is True
    assert res_esc.total_deviation < 0.25 * td_init

    # |S^-| < k greedy fill test in _extract_sk_and_diversified and lagrangian_dual_lower_bound
    c_vec = np.array([-5.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    D_toy = np.abs(np.arange(6, dtype=np.float64)[:, None] - np.arange(6, dtype=np.float64)[None, :])
    S_k, S_k_div = oracles._extract_sk_and_diversified(
        c_vec, k_int=3, dist_fn=lambda rows, col: D_toy[rows, col]
    )
    assert len(S_k) == 3 and len(np.unique(S_k)) == 3
    assert S_k[0] == 0 and 5 in S_k  # greedy farthest-first picks index 5 (distance 5 from 0)
    assert np.array_equal(S_k, S_k_div)

    ilp_toy = oracles.ilp_kmedoids(X[:24], k=3, metric="euclidean")
    lb_toy = oracles.lagrangian_dual_lower_bound(X[:24], k=3, metric="euclidean", max_iter=80)
    assert 0.0 <= lb_toy <= ilp_toy.total_deviation + 1e-7

    # A3 non-metric guard: precomputed with is_metric=False raises when m < n, works when m == n
    D_asym = rng.uniform(0.1, 5.0, size=(20, 20))
    np.fill_diagonal(D_asym, 0.0)
    D_asym[0, 1] = 0.01
    D_asym[1, 0] = 9.0
    with pytest.raises(ValueError):
        oracles.dual_bridge_escape_and_bound(
            D_asym,
            coreset_indices=np.arange(10, dtype=np.int64),
            coreset_weights=np.full(10, 2.0),
            full_weights=np.ones(20),
            medoids_init=np.array([0, 1, 2], dtype=np.int64),
            metric="precomputed",
            is_metric=False,
        )

    res_full_a3 = oracles.dual_bridge_escape_and_bound(
        D_asym,
        coreset_indices=np.arange(20, dtype=np.int64),
        coreset_weights=np.ones(20),
        full_weights=np.ones(20),
        medoids_init=np.array([0, 1, 2], dtype=np.int64),
        metric="precomputed",
        r_w=1.0,
        epsilon_eff=0.0,
        is_metric=False,
        max_iter=40,
    )
    ilp_a3 = oracles.ilp_kmedoids(D_asym, k=3, metric="precomputed")
    assert 0.0 <= res_full_a3.dual_lower_bound <= ilp_a3.total_deviation + 1e-7


@pytest.mark.parametrize("d_bc", [2.0, 1.5])
def test_dual_bridge_escapes_arya_trap_with_dense_duplicates(d_bc: float):
    # Arya-style 1-swap local trap with dense duplicates in clusters B and C (each 19 > 3*k=9)
    pts = (
        [[-1.0, 0.0]] * 10
        + [[1.0, 0.0]] * 10
        + [[0.0, 0.0]]
        + [[100.0, 0.0]] * 19
        + [[100.0, d_bc]] * 19
        + [[100.0, 0.5 * d_bc]]
    )
    X = np.array(pts, dtype=np.float64)
    n = len(X)
    w = np.ones(n, dtype=np.float64)
    init = np.array([0, 10, n - 1], dtype=np.int64)
    W = np.arange(n, dtype=np.int64)

    ilp_res = oracles.ilp_kmedoids(X, k=3, metric="euclidean", weights=w)
    res = oracles.dual_bridge_escape_and_bound(
        X,
        coreset_indices=W,
        coreset_weights=w,
        full_weights=w,
        medoids_init=init,
        metric="euclidean",
        r_w=1.0,
        epsilon_eff=0.0,
        max_iter=80,
    )
    assert res.escaped is True
    assert res.total_deviation <= ilp_res.total_deviation + 1e-9
    assert 0.0 <= res.dual_lower_bound <= ilp_res.total_deviation + 1e-7

    # Also verify m < n when A_mid (index 20) is absent from W and full-X upgrade rescues
    W_sub = np.delete(np.arange(n, dtype=np.int64), 20)
    w_sub = np.full(len(W_sub), float(n) / len(W_sub), dtype=np.float64)
    res_sub = oracles.dual_bridge_escape_and_bound(
        X,
        coreset_indices=W_sub,
        coreset_weights=w_sub,
        full_weights=w,
        medoids_init=init,
        metric="euclidean",
        r_w=1.0,
        epsilon_eff=0.05,
        max_iter=80,
        upgrade_to_full_x=True,
    )
    assert res_sub.escaped is True
    assert res_sub.total_deviation < 25.0
    assert 0.0 <= res_sub.dual_lower_bound <= ilp_res.total_deviation + 1e-7
