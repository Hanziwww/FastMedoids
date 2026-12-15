# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit & invariant tests for Milestone M4: Theorems 13-15 (coreset, CV-Bandit++, trap escape)."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from fastmedoid._v2_legacy import bandit, coreset, exact, high_k
from fastmedoid._v2_legacy.backends import gemm_tiled, simd_kernels, tiled_pairwise_distances


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pairwise_matrix(X: np.ndarray, metric: str) -> np.ndarray:
    return np.asarray(
        tiled_pairwise_distances(X, X, metric=metric, device="cpu", center=True, dtype=np.float64),
        dtype=np.float64,
    )


def _eval_td(X_or_D: np.ndarray, meds: np.ndarray, metric: str, w: np.ndarray | None = None) -> float:
    if metric == "precomputed":
        D = X_or_D
        d1 = np.min(D[:, meds], axis=1)
    else:
        D_sub = tiled_pairwise_distances(X_or_D, X_or_D[meds], metric=metric, device="cpu", dtype=np.float64)
        d1 = np.min(D_sub, axis=1)
    if w is None:
        return float(np.sum(d1))
    return float(np.dot(w, d1))


def _make_arya_trap_dataset(n_blocks: int = 5, copies_per_block: int = 3, jitter: float = 1e-4, seed: int = 42):
    """Build Arya 2-swap gadget dataset and return `(X, gadget_block_indices)`."""
    gadget_pts = np.array(
        [
            [1.0, 0.0],
            [8.0, -2.0],
            [-1.0, 1.0],
            [-8.0, 5.0],
            [-5.0, 3.0],
            [-9.0, 8.0],
        ],
        dtype=np.float64,
    )
    gadget_counts = [3, 5, 7, 2, 5, 9]
    rng = np.random.default_rng(seed)

    rows = []
    block_mode_rep: list[dict[int, int]] = []
    offset_idx = 0
    for b in range(n_blocks):
        shift = np.array([1000.0 * b, 0.0], dtype=np.float64)
        rep_map: dict[int, int] = {}
        for mode_id, cnt in enumerate(gadget_counts):
            total_c = cnt * copies_per_block
            pts = np.repeat(gadget_pts[mode_id : mode_id + 1] + shift, total_c, axis=0)
            if jitter > 0.0:
                pts = pts + rng.normal(0.0, jitter, size=pts.shape)
            rep_map[mode_id] = offset_idx
            offset_idx += total_c
            rows.append(pts)
        block_mode_rep.append(rep_map)
    return np.vstack(rows), block_mode_rep


def _make_ring_torus(n: int = 4000, d: int = 2, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    if d == 2:
        X = np.column_stack([10.0 * np.cos(theta), 10.0 * np.sin(theta)])
    else:
        phi = np.linspace(0.0, 20.0 * np.pi, n, endpoint=False)
        X = np.column_stack(
            [
                (10.0 + 2.0 * np.cos(phi)) * np.cos(theta),
                (10.0 + 2.0 * np.cos(phi)) * np.sin(theta),
                2.0 * np.sin(phi),
            ]
        )
    return X + rng.normal(0.0, 1e-5, size=X.shape)


# ---------------------------------------------------------------------------
# Theorem 13: Elkan-Pruned & Sublinear D^p-Seeding (coreset.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev", "sqeuclidean", "cosine"])
@pytest.mark.parametrize("use_numba", [True, False])
def test_theorem13_elkan_seeding_exact_rng_and_voronoi_parity(
    metric: str, use_numba: bool, monkeypatch: pytest.MonkeyPatch
):
    if use_numba and not coreset._has_numba():
        pytest.skip("Numba unavailable")
    monkeypatch.setattr(simd_kernels, "_HAS_NUMBA", use_numba)

    rng = np.random.default_rng(1301)
    X_base = np.vstack([rng.normal(loc=14.0 * j, scale=0.45, size=(45, 8)) for j in range(5)])
    if metric == "cosine":
        dirs = np.eye(5, 8, dtype=np.float64)
        X_base = np.repeat(dirs, 45, axis=0) + rng.normal(0.0, 0.05, size=(225, 8))
        X_base[0] = 0.0  # zero-norm row
        X_base[30] = X_base[31]  # exact duplicate
    X = X_base.astype(np.float32)

    w = rng.uniform(0.3, 4.0, size=len(X))
    w[:12] = 0.0  # zero-weight outliers must not inflate R_ell or alter seeding

    c_elkan = coreset.d1_seeding(X, k=5, metric=metric, weights=w, delta=0.05, rng=12345, is_metric=None)
    c_unpruned = coreset.d1_seeding(X, k=5, metric=metric, weights=w, delta=0.05, rng=12345, is_metric=False)
    assert np.array_equal(c_elkan, c_unpruned)

    # Full Voronoi parity including return_zero_weight_labels=True
    rng_e = np.random.default_rng(777)
    rng_u = np.random.default_rng(777)
    ce, le, d1e = coreset._d1_seeding_with_voronoi(
        X, 5, metric, w, rng_e, device="cpu", is_metric=None, return_zero_weight_labels=True
    )
    cu, lu, d1u = coreset._d1_seeding_with_voronoi(
        X, 5, metric, w, rng_u, device="cpu", is_metric=False, return_zero_weight_labels=True
    )
    assert np.array_equal(ce, cu)
    assert np.array_equal(le[w > 0.0], lu[w > 0.0])
    assert np.array_equal(le, lu)
    assert np.allclose(d1e, d1u, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "cosine"])
def test_theorem13_high_d_float32_and_dense_gemm_parity(metric: str):
    # d = 256 >= 206 exercises float32 _cancellation_threshold clamp + float64 promotion
    rng = np.random.default_rng(1302)
    X = np.vstack([rng.normal(loc=10.0 * j, scale=0.6, size=(60, 256)) for j in range(4)])
    if metric == "cosine":
        X = np.vstack(
            [
                np.hstack([np.ones((60, 1)), rng.normal(0.0, 0.05, size=(60, 255))]),
                np.hstack([-np.ones((60, 1)), rng.normal(0.0, 0.05, size=(60, 255))]),
                np.hstack([np.zeros((60, 1)), np.ones((60, 1)), rng.normal(0.0, 0.05, size=(60, 254))]),
                np.hstack([np.zeros((60, 2)), np.ones((60, 1)), rng.normal(0.0, 0.05, size=(60, 253))]),
            ]
        )
        X[0] = 0.0
    X32 = X.astype(np.float32)
    w = rng.uniform(0.5, 2.5, size=len(X32))
    w[1] = 0.0

    c_elkan = coreset.d1_seeding(X32, k=4, metric=metric, weights=w, n_trials=2, rng=555, is_metric=None)
    c_unpruned = coreset.d1_seeding(X32, k=4, metric=metric, weights=w, n_trials=2, rng=555, is_metric=False)
    assert np.array_equal(c_elkan, c_unpruned)


@pytest.mark.parametrize("d", [8, 128])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_theorem13_collinear_cosine_opt0_clamp(d: int, dtype):
    rng = np.random.default_rng(1303)
    base = rng.normal(size=(3, d))
    scales = np.linspace(0.5, 10.0, 30)[:, None]
    X = np.vstack([base[j : j + 1] * scales for j in range(3)]).astype(dtype)
    res = coreset.build_boosted_sensitivity_coreset(X, k=3, metric="cosine", epsilon=0.1, delta=0.05, rng=42)
    assert res.seed_cost == 0.0
    assert res.is_exact is True
    assert res.n_trials == 1
    assert res.is_certified_coreset is True


def test_theorem13_a3_guards_and_bernstein_certificate():
    rng = np.random.default_rng(1304)
    X = np.vstack([rng.normal(loc=8.0 * i, scale=0.5, size=(200, 6)) for i in range(3)])

    # (A3) rejection on sensitivity coreset
    with pytest.raises(ValueError, match="is_metric=False"):
        coreset.build_boosted_sensitivity_coreset(X, k=3, metric="euclidean", is_metric=False)
    with pytest.raises(ValueError, match="is_metric=False"):
        coreset.build_sensitivity_coreset(X, k=3, metric="euclidean", is_metric=False)
    with pytest.raises(ValueError):
        coreset.build_boosted_sensitivity_coreset(X, k=3, metric="sqeuclidean", is_metric=True)
    with pytest.raises(ValueError):
        coreset.build_boosted_sensitivity_coreset(X, k=3, metric="cosine", is_metric=True)

    # d1_seeding accepts is_metric=False cleanly (runs unpruned)
    c_a3 = coreset.d1_seeding(X, k=3, metric="euclidean", is_metric=False, rng=1)
    assert c_a3.shape == (3,)

    # Capped coreset must NEVER claim is_certified_coreset=True from heuristic m_theo
    res_capped = coreset.build_boosted_sensitivity_coreset(
        X, k=3, metric="euclidean", epsilon=0.1, delta=0.05, coreset_cap=150, rng=10
    )
    assert res_capped.is_exact is False
    assert res_capped.m_bernstein is not None
    assert res_capped.m_bernstein > len(res_capped.indices)
    assert res_capped.is_certified_coreset is False

    # Small n // 2 < k -> exact -> is_certified_coreset=True
    res_small = coreset.build_boosted_sensitivity_coreset(X[:5], k=4, metric="euclidean", rng=10)
    assert res_small.is_exact is True
    assert res_small.is_certified_coreset is True

    # Heuristic m_theo still leaves m < m_bernstein -> is_certified_coreset MUST be False (never trust m_theo)
    X_large = np.vstack([rng.normal(loc=20.0 * i, scale=0.4, size=(5_000, 4)) for i in range(2)])
    res_uncert = coreset.build_boosted_sensitivity_coreset(
        X_large, k=2, metric="euclidean", epsilon=0.5, delta=0.1, coreset_cap=5_000, rng=10
    )
    assert res_uncert.m_bernstein is not None
    assert len(res_uncert.indices) < res_uncert.m_bernstein
    assert res_uncert.is_certified_coreset is False

    # Peak tracemalloc < 32 MB on (22_000, 8) float32
    X_big = rng.normal(size=(22_000, 8)).astype(np.float32)
    tracemalloc.start()
    try:
        W_big, w_big = coreset.build_sensitivity_coreset(X_big, k=10, metric="euclidean", epsilon=0.05, rng=202)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(W_big) <= 10_000
    assert np.isclose(np.sum(w_big), 22_000.0, rtol=1e-8)
    assert peak < 32 * 1024 * 1024


def test_theorem13_two_stage_importance_dp_seeding_outlier_and_pareto():
    rng = np.random.default_rng(1305)
    c1 = rng.normal(0.0, 0.3, size=(1998, 6))
    c2 = rng.normal(8.0, 0.3, size=(1998, 6))
    outliers = np.full((4, 6), 0.0)
    outliers[:, 0] = 1000.0
    X = np.vstack([c1, c2, outliers])
    w = np.ones(len(X), dtype=np.float64)
    ctx = gemm_tiled.GpuTileContext(X, metric="euclidean", device="cpu")

    with pytest.raises(ValueError, match="is_metric=False"):
        coreset._two_stage_importance_dp_seeding_ctx(ctx, 3, w, rng, is_metric=False)

    centers, labels, d1, cost = coreset._two_stage_importance_dp_seeding_ctx(
        ctx, 3, w, rng, delta_f=0.05, eps_0=0.25, n_sub=800
    )
    assert centers.shape == (3,)
    assert len(np.unique(centers)) == 3
    assert np.any(centers >= 3996), "Two-stage importance seeding must capture 0.1% outlier cluster"
    assert np.isclose(cost, float(np.dot(w, d1)), rtol=1e-12)

    # Pareto heavy weights
    w_pareto = rng.pareto(a=1.5, size=len(X)) + 0.05
    w_pareto[0] = 1e6
    c_p, _, _, _ = coreset._two_stage_importance_dp_seeding_ctx(
        ctx, 3, w_pareto, rng, delta_f=0.05, eps_0=0.25, n_sub=600
    )
    assert 0 in c_p


# ---------------------------------------------------------------------------
# Theorem 14: t=0 Metric Pre-Pruning, Budget, & d>64 Hoisted GEMM-CV (bandit.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "metric", ["euclidean", "manhattan", "chebyshev", "sqeuclidean", "cosine", "precomputed"]
)
@pytest.mark.parametrize("use_numba", [True, False])
def test_theorem14_t0_zero_false_elim_and_zero_pull_exits(
    metric: str, use_numba: bool, monkeypatch: pytest.MonkeyPatch
):
    if use_numba and not bandit._has_numba():
        pytest.skip("Numba unavailable")
    monkeypatch.setattr(simd_kernels, "_HAS_NUMBA", use_numba)

    rng = np.random.default_rng(1401)
    n, k = 120, 4
    X = np.vstack([rng.normal(loc=25.0 * j, scale=0.2, size=(30, 6)) for j in range(k)])
    if metric == "cosine":
        dirs = np.eye(k, 6, dtype=np.float64)
        X = np.repeat(dirs, 30, axis=0) + rng.normal(0.0, 0.02, size=(n, 6))
        X[0] = 0.0
    data = _pairwise_matrix(X, "euclidean") if metric == "precomputed" else X
    is_metric = True if metric == "precomputed" else None
    w = rng.uniform(0.5, 3.0, size=n)
    w[1] = 0.0

    # 1. Exact 1-swap optimum -> t=0 prunes all k-1 non-owner slots (n_arm_eff <= n - k) and zero false eliminations
    res_opt = exact.faster_pam(data, k=k, metric=metric, weights=w, is_metric=is_metric, random_state=1401)
    prov, _, _ = bandit._build_bandit_provider(data, metric=metric, device="cpu", is_metric=is_metric)
    n1_o, n2_o, d1_o, d2_o = prov.nearest_two(res_opt.medoid_indices)
    rem_o = exact._compute_removal_losses(n1_o, d1_o, d2_o, w, k)
    non_meds_o = np.setdiff1d(np.arange(n, dtype=np.int64), res_opt.medoid_indices)
    m_o = len(non_meds_o)
    act_v_o = np.ones((m_o, k), dtype=bool)
    keep_o = np.zeros(m_o, dtype=bool)
    p_exp = 2 if metric in ("sqeuclidean", "cosine") else 1
    bandit._run_t0_metric_preprune(
        prov, res_opt.medoid_indices, n1_o, n2_o, d1_o, d2_o, w, rem_o, non_meds_o, m_o, p_exp, 0.0, act_v_o, keep_o, use_nb=use_numba
    )
    if metric == "cosine":
        # Zero-norm row X[0]=0 gives R_0=1.0 (equal to orthogonal cluster distance), yet >50% of virtual arms still prune
        assert int(np.count_nonzero(act_v_o)) < m_o * k
    else:
        assert int(np.count_nonzero(act_v_o)) <= m_o  # all k-1 non-owner slots pruned!

    # When tol makes LB >= thresh for all arms -> n_arm_eff == 0 -> converged=True, 0 pulls (rng untouched!)
    rng_test = np.random.default_rng(999)
    state_before = rng_test.bit_generator.state
    res_b = bandit.cv_bandit_swap(
        data,
        res_opt.medoid_indices,
        metric=metric,
        weights=w,
        max_iters=3,
        tie_budget=100,
        top_q=16,
        tol=50.0 if metric == "cosine" else 0.9,
        rng=rng_test,
        is_metric=is_metric,
    )
    state_after = rng_test.bit_generator.state
    assert res_b.converged is True
    assert res_b.n_iter == 0
    assert state_after == state_before, "t=0 exact exit must consume 0 random pulls"
    assert np.isclose(res_b.total_deviation, res_opt.total_deviation, rtol=1e-12)

    # 2. Suboptimal init with m_act_0 <= top_q -> 0 pulls, exact batched_swap_deltas match
    bad_meds = res_opt.medoid_indices.copy()
    c0_pts = np.where((res_opt.labels == 0) & (np.arange(n) != res_opt.medoid_indices[0]))[0]
    bad_meds[0] = int(c0_pts[0])
    prov2, _, _ = bandit._build_bandit_provider(data, metric=metric, device="cpu", is_metric=is_metric)
    n1, n2, d1, d2 = prov2.nearest_two(bad_meds)
    rem = exact._compute_removal_losses(n1, d1, d2, w, k)
    non_meds = np.setdiff1d(np.arange(n, dtype=np.int64), bad_meds)
    ex_slot, ex_cand, ex_delta, _ = prov2.batched_swap_deltas(bad_meds, non_meds, n1, d1, d2, w, rem)

    rng_sub = np.random.default_rng(888)
    sb = rng_sub.bit_generator.state
    res_sub = bandit.cv_bandit_swap(
        data,
        bad_meds,
        metric=metric,
        weights=w,
        max_iters=1,
        tie_budget=100,
        top_q=n,
        rng=rng_sub,
        is_metric=is_metric,
    )
    sa = rng_sub.bit_generator.state
    if ex_slot >= 0 and ex_delta < -1e-9 * max(1.0, float(np.dot(w, d1))):
        assert res_sub.n_iter == 1
        assert ex_cand in res_sub.medoid_indices
        assert np.isclose(res_sub.total_deviation, float(np.dot(w, d1)) + ex_delta, rtol=1e-11)
    assert sa == sb, "m_act_0 <= top_q exact path must consume 0 random pulls"


def test_theorem14_a3_strict_non_pruning_and_mock_provider(monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(1402)
    n, k = 80, 4
    X = np.vstack([rng.normal(loc=10.0 * j, scale=0.4, size=(20, 4)) for j in range(k)])
    D_asym = rng.uniform(0.2, 5.0, size=(n, n))
    np.fill_diagonal(D_asym, 0.0)
    D_asym[0, 1] = 0.01
    D_asym[1, 0] = 20.0

    # Ensure _run_t0_metric_preprune is NEVER called under A3 / uncertified / _a3 / uncertified mock
    def _forbid_t0(*args, **kwargs):  # pragma: no cover
        raise AssertionError("t=0 metric pre-pruning is strictly forbidden under (A3)")

    monkeypatch.setattr(bandit, "_run_t0_metric_preprune", _forbid_t0)

    # 1. is_metric=False on feature metric
    res_feat_a3 = bandit.cv_bandit_swap(X, np.array([0, 1, 2, 3]), metric="euclidean", is_metric=False, rng=42)
    assert res_feat_a3.total_deviation <= _eval_td(X, np.array([0, 1, 2, 3]), "euclidean") + 1e-12

    # 2. Uncertified precomputed (is_metric=None) & explicit is_metric=False
    res_pre_none = bandit.cv_bandit_swap(D_asym, np.array([0, 1, 2, 3]), metric="precomputed", is_metric=None, rng=42)
    res_pre_a3 = bandit.cv_bandit_swap(D_asym, np.array([0, 1, 2, 3]), metric="precomputed", is_metric=False, rng=42)
    assert res_pre_none.total_deviation <= _eval_td(D_asym, np.array([0, 1, 2, 3]), "precomputed") + 1e-12
    assert res_pre_a3.total_deviation <= _eval_td(D_asym, np.array([0, 1, 2, 3]), "precomputed") + 1e-12

    # 3. _resolve_bandit_metric_prune checks
    prov_euc = exact._TiledFeatureProvider(X, metric="euclidean", device="cpu")
    assert bandit._resolve_bandit_metric_prune(prov_euc, None, "regime2_cv_bandit_a3") == (False, 1)
    assert bandit._resolve_bandit_metric_prune(prov_euc, False, "regime2_cv_bandit") == (False, 1)
    assert bandit._resolve_bandit_metric_prune(prov_euc, None, "regime2_cv_bandit") == (True, 1)

    prov_sq = exact._TiledFeatureProvider(X, metric="sqeuclidean", device="cpu")
    assert bandit._resolve_bandit_metric_prune(prov_sq, None, "regime2_cv_bandit") == (True, 2)

    class _UnknownMockProvider:
        n = 10
        is_precomputed = False

    assert bandit._resolve_bandit_metric_prune(_UnknownMockProvider(), None, "regime2_cv_bandit") == (False, 1)


@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "cosine"])
def test_theorem14_high_d_float32_t0_soundness(metric: str):
    # d = 256 >= 206 forces float64 d1/d2/r_j refresh on float32 inputs
    rng = np.random.default_rng(1403)
    n, k, d = 120, 4, 256
    X = np.vstack([rng.normal(loc=8.0 * j, scale=0.5, size=(30, d)) for j in range(k)]).astype(np.float32)
    if metric == "cosine":
        X[0] = 0.0
        X[31] = X[30] * np.float32(3.5)  # collinear positive-scaled float32 vector
    w = rng.uniform(0.5, 2.0, size=n)
    init_meds = np.array([0, 1, 30, 60], dtype=np.int64)

    prov, _, _ = bandit._build_bandit_provider(X, metric=metric, device="cpu", is_metric=None)
    n1, n2, d1, d2 = bandit._nearest_two_f64_row_blocked(prov, init_meds)
    rem = exact._compute_removal_losses(n1, d1, d2, w, k)
    non_meds = np.setdiff1d(np.arange(n, dtype=np.int64), init_meds)
    _, _, ex_delta, _ = prov.batched_swap_deltas(init_meds, non_meds, n1, d1, d2, w, rem)

    m_act = len(non_meds)
    act_virt = np.ones((m_act, k), dtype=bool)
    keep = np.zeros(m_act, dtype=bool)
    p_exp = 2 if metric in ("sqeuclidean", "cosine") else 1
    bandit._run_t0_metric_preprune(
        prov, init_meds, n1, n2, d1, d2, w, rem, non_meds, m_act, p_exp, 0.0, act_virt, keep, use_nb=bandit._has_numba()
    )
    if ex_delta < -1e-7:
        # Global best swap must survive t=0 pruning
        assert np.any(keep)


@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "cosine"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("use_numba", [True, False])
def test_theorem14_d_gt_64_hoisted_gemm_cv_parity(
    metric: str, dtype, use_numba: bool, monkeypatch: pytest.MonkeyPatch
):
    if use_numba and not bandit._has_numba():
        pytest.skip("Numba unavailable")
    monkeypatch.setattr(simd_kernels, "_HAS_NUMBA", use_numba)

    rng = np.random.default_rng(1404)
    n, k, d = 100, 4, 128
    X = rng.normal(0.0, 1.0, size=(n, d)) + 1e5  # 1e5 DC cancellation stress
    # Inject near-identical pairs to trigger Higham cancellation repair
    X[5] = X[4] + 1e-6
    X[15] = X[14] + 1e-6
    if metric == "cosine":
        X = rng.normal(0.0, 1.0, size=(n, d))
        X[0] = 0.0
        X[20] = 0.0

    X_in = X.astype(dtype)
    ctx = gemm_tiled.GpuTileContext(X_in, metric=metric, device="cpu")
    D_true = tiled_pairwise_distances(X_in, X_in, metric=metric, device="cpu", dtype=np.float64)

    meds = np.array([1, 25, 50, 75], dtype=np.int64)
    n1 = np.argmin(D_true[:, meds], axis=1).astype(np.int64)
    d1 = D_true[np.arange(n), meds[n1]]
    D_cp = D_true[:, meds].copy()
    D_cp[np.arange(n), n1] = np.inf
    n2 = np.argmin(D_cp, axis=1).astype(np.int64)
    d2 = D_cp[np.arange(n), n2]

    w = rng.uniform(0.5, 3.0, size=n)
    w[2] = 0.0
    _, alpha, _ = bandit._ht_d2_ref_probs(w, d1, d2, float(np.dot(w, d1)), float(np.dot(w, d2)))

    ref_all = rng.choice(n, size=300, replace=True)
    cands = np.setdiff1d(np.arange(n, dtype=np.int64), meds)
    m_c = len(cands)

    sn_h = np.zeros(m_c, dtype=np.float64)
    qn_h = np.zeros(m_c, dtype=np.float64)
    so_h = np.zeros((m_c, k), dtype=np.float64)
    qo_h = np.zeros((m_c, k), dtype=np.float64)
    bandit._accumulate_cv_epoch_gemm_hoisted(
        ctx, ref_all, cands, d1, d2, alpha, n1, sn_h, qn_h, so_h, qo_h, c_blk_tile=32
    )

    # Brute-force reference via exact D_true (or ctx.work_dtype equivalent)
    D_ctx = np.empty((n, n), dtype=np.float64)
    for r0 in range(0, n, 50):
        D_ctx[r0 : r0 + 50] = ctx.eval_tile(r0, min(n, r0 + 50), np.arange(n, dtype=np.int64))
    D_sub = D_ctx[np.ix_(ref_all, cands)]
    rtol = 1e-10 if ctx.work_dtype == np.dtype(np.float64) else 1e-5
    atol = 1e-10 if ctx.work_dtype == np.dtype(np.float64) else 1e-5
    for i in range(k):
        psi = np.where(
            n1[ref_all, None] == i,
            np.minimum(0.0, D_sub - d2[ref_all, None]),
            np.minimum(0.0, D_sub - d1[ref_all, None]),
        )
        z = alpha[ref_all, None] * psi
        assert np.allclose(sn_h + so_h[:, i], np.sum(z, axis=0), rtol=rtol, atol=atol)
        assert np.allclose(qn_h + qo_h[:, i], np.sum(z * z, axis=0), rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# Theorem 15: O(n) Trap Escape (high_k.py) & Adaptive Continuation (bandit.py)
# ---------------------------------------------------------------------------


def test_theorem15_escape_local_traps_zero_eval_fast_exit():
    rng = np.random.default_rng(1501)
    X = np.vstack([rng.normal(loc=25.0 * j, scale=0.2, size=(40, 3)) for j in range(4)])
    res_pam = exact.faster_pam(X, k=4, metric="euclidean", random_state=1501)
    prov = exact._TiledFeatureProvider(X, metric="euclidean", device="cpu")
    n1, n2, d1, d2 = prov.nearest_two(res_pam.medoid_indices)
    evals_before = prov.evals

    res_esc = high_k.escape_local_traps(
        X,
        res_pam.medoid_indices,
        metric="euclidean",
        n1=n1,
        n2=n2,
        d1=d1,
        d2=d2,
        provider=prov,
    )
    assert res_esc.n_iter == 0
    assert res_esc.diagnostics["trap_escapes"] == 0.0
    assert prov.evals == evals_before, "O(n) fast exit must perform 0 distance evals"


@pytest.mark.parametrize("copies_per_block", [1, 16])  # 1 -> u <= 64 exact; 16 -> u > 64 boosted/multi-start
@pytest.mark.parametrize("is_metric", [True, False])
def test_theorem15_arya_1swap_trap_escape_a1_and_a3(
    copies_per_block: int, is_metric: bool, monkeypatch: pytest.MonkeyPatch
):
    X, block_reps = _make_arya_trap_dataset(n_blocks=3, copies_per_block=copies_per_block, jitter=1e-4, seed=1502)
    # Plant optimal {2, 5} on blocks 0, 1 and strict 1-swap trap {4, 1} on block 2
    init_meds = np.array(
        [
            block_reps[0][2],
            block_reps[0][5],
            block_reps[1][2],
            block_reps[1][5],
            block_reps[2][4],
            block_reps[2][1],
        ],
        dtype=np.int64,
    )
    td_trapped = _eval_td(X, init_meds, "euclidean")
    opt_meds = np.array(
        [
            block_reps[0][2],
            block_reps[0][5],
            block_reps[1][2],
            block_reps[1][5],
            block_reps[2][2],
            block_reps[2][5],
        ],
        dtype=np.int64,
    )
    td_opt = _eval_td(X, opt_meds, "euclidean")
    assert td_trapped > td_opt + 20.0 * copies_per_block

    if is_metric is False:
        def _forbid(*args, **kwargs):  # pragma: no cover
            raise AssertionError("Triangle-inequality helper forbidden under is_metric=False")

        monkeypatch.setattr(high_k, "d1_seeding", _forbid)
        monkeypatch.setattr(high_k, "trimed_1medoid", _forbid)
        monkeypatch.setattr(high_k, "batched_1medoid_exact", _forbid)

    res_esc = high_k.escape_local_traps(
        X, init_meds, metric="euclidean", is_metric=is_metric, max_escapes=4, random_state=42
    )
    assert res_esc.n_iter >= 1
    assert res_esc.total_deviation <= td_opt + 0.5 * copies_per_block


def test_theorem15_high_k_core_trap_hook_and_precomputed_escape():
    X, block_reps = _make_arya_trap_dataset(n_blocks=2, copies_per_block=2, jitter=1e-4, seed=1503)
    D = _pairwise_matrix(X, "euclidean")
    init_meds = np.array(
        [block_reps[0][2], block_reps[0][5], block_reps[1][4], block_reps[1][1]], dtype=np.int64
    )
    res_esc = high_k.escape_local_traps(D, init_meds, metric="precomputed", is_metric=False, random_state=7)
    opt_meds = np.array(
        [block_reps[0][2], block_reps[0][5], block_reps[1][2], block_reps[1][5]], dtype=np.int64
    )
    assert res_esc.total_deviation <= _eval_td(D, opt_meds, "precomputed") + 0.5

    # Verify high_k_medoids & _high_k_core Theorem 15 hook
    X1, block_reps1 = _make_arya_trap_dataset(n_blocks=2, copies_per_block=1, jitter=1e-4, seed=1503)
    opt_meds1 = np.array(
        [block_reps1[0][2], block_reps1[0][5], block_reps1[1][2], block_reps1[1][5]], dtype=np.int64
    )
    res_hk = high_k.high_k_medoids(X1, k=4, metric="euclidean", knn_k=3, rng=1503)
    assert res_hk.total_deviation <= _eval_td(X1, opt_meds1, "euclidean") + 0.5


def test_theorem15_adaptive_continuation_ring_and_a3_and_balanced_exit():
    # 1. Imbalanced symmetric_ring_manifold (n=4000, k=20): adaptive_continuation closes near-tie gap
    X_ring = _make_ring_torus(n=4000, d=2, seed=1504)
    # Plant imbalanced medoids: 10 medoids bunched on one side, 10 spread out
    bad_ring = np.array(
        [0, 40, 80, 120, 160, 200, 240, 280, 320, 360, 600, 950, 1300, 1650, 2000, 2350, 2700, 3050, 3400, 3750],
        dtype=np.int64,
    )
    res_fixed = bandit.cv_bandit_swap(
        X_ring, bad_ring, metric="euclidean", max_iters=3, tie_budget=500, top_q=64, rng=1504, adaptive_continuation=False
    )
    res_cont = bandit.cv_bandit_swap(
        X_ring, bad_ring, metric="euclidean", max_iters=3, tie_budget=500, top_q=64, rng=1504, adaptive_continuation=True
    )
    assert res_cont.n_iter <= min(32, 3 + 2 * 20)
    assert res_cont.total_deviation < res_fixed.total_deviation

    # 2. Strict A3 safety on adaptive continuation
    res_cont_a3 = bandit.cv_bandit_swap(
        X_ring,
        bad_ring,
        metric="euclidean",
        max_iters=3,
        tie_budget=500,
        top_q=64,
        rng=1504,
        is_metric=False,
        adaptive_continuation=True,
    )
    assert res_cont_a3.total_deviation < _eval_td(X_ring, bad_ring, "euclidean")

    # 3. Balanced / converged data: adaptive_continuation exits with 0 extra overhead
    rng = np.random.default_rng(1505)
    X_bal = np.vstack([rng.normal(loc=25.0 * j, scale=0.2, size=(40, 4)) for j in range(4)])
    res_pam = exact.faster_pam(X_bal, k=4, metric="euclidean", random_state=1505)
    res_b_off = bandit.cv_bandit_swap(
        X_bal, res_pam.medoid_indices, metric="euclidean", max_iters=3, rng=10, adaptive_continuation=False
    )
    res_b_on = bandit.cv_bandit_swap(
        X_bal, res_pam.medoid_indices, metric="euclidean", max_iters=3, rng=10, adaptive_continuation=True
    )
    assert res_b_on.n_iter == 0 and res_b_on.converged is True
    assert res_b_on.n_distance_evals == res_b_off.n_distance_evals


# ---------------------------------------------------------------------------
# Iteration 2 Regressions: CUDA/Auto float32 Cosine Precision & Mock Provider
# ---------------------------------------------------------------------------


def test_regression_t0_auto_float32_cosine_zero_false_eliminations():
    n, k, d = 200, 4, 256
    X = np.zeros((n, d), dtype=np.float32)
    X[:, 0] = 1.0
    X[:50, 1] = np.linspace(0.0, 2e-4, 50, dtype=np.float32)
    X[50:100, 1] = np.linspace(2.01e-4, 4e-4, 50, dtype=np.float32)
    X[100:, 2] = 1.0
    w = np.ones(n, dtype=np.float64)
    meds = np.array([0, 50, 100, 150], dtype=np.int64)

    prov, _, _ = bandit._build_bandit_provider(X, "cosine", "auto", None)
    n1, n2, d1, d2 = prov.nearest_two(meds)
    rem = exact._compute_removal_losses(n1, d1, d2, w, k)
    cands = np.setdiff1d(np.arange(n, dtype=np.int64), meds)
    av = np.ones((len(cands), k), dtype=bool)
    kp = np.zeros(len(cands), dtype=bool)
    bandit._run_t0_metric_preprune(
        prov, meds, n1, n2, d1, d2, w, rem, cands, len(cands), 2, 0.0, av, kp, True
    )

    D64 = tiled_pairwise_distances(X, X, metric="cosine", device="cpu", dtype=np.float64)
    n1_64 = np.argmin(D64[:, meds], axis=1)
    d1_64 = D64[np.arange(n), meds[n1_64]]
    Dc = D64[:, meds].copy()
    Dc[np.arange(n), n1_64] = np.inf
    d2_64 = np.min(Dc, axis=1)
    rem64 = exact._compute_removal_losses(n1_64, d1_64, d2_64, w, k)
    false_elims = sum(
        1
        for j_i, c in enumerate(cands)
        for s in range(k)
        if not av[j_i, s]
        and rem64[s]
        + float(
            np.sum(
                np.where(
                    n1_64 == s,
                    w * (np.minimum(D64[:, c], d2_64) - d1_64),
                    w * np.minimum(0.0, D64[:, c] - d1_64),
                )
            )
        )
        < -1e-12
    )
    assert false_elims == 0

    # End-to-end cv_bandit_swap on device="auto" also remains sound
    res = bandit.cv_bandit_swap(X, meds, metric="cosine", device="auto", max_iters=3, rng=11)
    assert res.total_deviation <= _eval_td(X, meds, "cosine") + 1e-12


def test_regression_collinear_cosine_auto_float32_opt0_collapse():
    rng = np.random.default_rng(404)
    base = rng.normal(size=(4, 256))
    X = np.vstack(
        [base[j : j + 1] * rng.uniform(0.1, 10.0, size=(25, 1)) for j in range(4)]
    ).astype(np.float32)

    res = coreset.build_boosted_sensitivity_coreset(
        X, k=4, metric="cosine", epsilon=0.1, delta=0.05, rng=77, device="auto"
    )
    assert res.seed_cost == 0.0
    assert res.is_exact is True
    assert res.n_trials == 1
    assert res.is_certified_coreset is True

    # Direct pre-built float32 GpuTileContext into _d1_seeding_with_voronoi_ctx
    ctx32 = gemm_tiled.GpuTileContext(X, metric="cosine", device="auto", dtype=np.float32)
    w = np.ones(len(X), dtype=np.float64)
    _, _, d1, cost = coreset._d1_seeding_with_voronoi_ctx(
        ctx32, 4, w, np.random.default_rng(77), is_metric=None
    )
    assert cost == 0.0
    assert np.all(d1 == 0.0)


@pytest.mark.parametrize("n_mock", [40, 100])
def test_regression_mock_provider_without_ctx_in_bandit_swap(n_mock: int):
    X = np.random.default_rng(1).normal(size=(n_mock, 4))
    prov, _, _ = bandit._build_bandit_provider(X, "euclidean", "cpu", False)

    class _MockProvNoCtx:
        n = prov.n
        is_precomputed = False
        metric = "euclidean"
        certified = False
        is_metric = False
        evals = 0

        def nearest_two(self, m):
            return prov.nearest_two(m)

        def row_subset_cols(self, r, c):
            return prov.row_subset_cols(r, c)

        def batched_swap_deltas(self, *a, **kw):
            return prov.batched_swap_deltas(*a, **kw)

    mock = _MockProvNoCtx()
    init_meds = np.array([0, 1, 2], dtype=np.int64)
    w = np.ones(n_mock, dtype=np.float64)
    res = bandit._safe_bandit_swap_with_provider(
        mock, init_meds, w, max_iters=2, tie_budget=64, top_q=64, rng_gen=np.random.default_rng(1)
    )
    assert res.total_deviation <= _eval_td(X, init_meds, "euclidean") + 1e-12


def test_regression_high_k_escape_zero_weight_admissible_candidates():
    # Custom non-Voronoi n1 putting untouched positive-weight medoid in U_{a,b} while admissible candidates have zero weight
    rng = np.random.default_rng(1506)
    X = np.vstack(
        [
            rng.normal(loc=0.0, scale=0.1, size=(40, 3)),
            rng.normal(loc=10.0, scale=0.1, size=(40, 3)),
            rng.normal(loc=20.0, scale=0.1, size=(40, 3)),
        ]
    )
    meds = np.array([0, 40, 80], dtype=np.int64)
    n1 = np.zeros(120, dtype=np.int64)
    n1[40:80] = 1
    n1[81:] = 2
    n1[80] = 0  # non-Voronoi: untouched medoid 80 assigned to cluster 0
    n2 = np.ones(120, dtype=np.int64)
    n2[40:80] = 0
    d1 = np.zeros(120, dtype=np.float64)
    d1[80] = 5.0
    d2 = np.full(120, 10.0, dtype=np.float64)
    w = np.zeros(120, dtype=np.float64)
    w[80] = 10.0  # only untouched medoid 80 has positive weight; all admissible candidates in U_{0,1} have w=0
    res = high_k.escape_local_traps(
        X,
        meds,
        metric="euclidean",
        weights=w,
        n1=n1,
        n2=n2,
        d1=d1,
        d2=d2,
        allow_1swap_split=False,
        is_metric=True,
        random_state=1506,
    )
    assert len(res.medoid_indices) == 3
    assert len(np.unique(res.medoid_indices)) == 3


@pytest.mark.parametrize("is_metric", [True, False])
def test_regression_gap09_high_k_multiblock_arya_trap_escape(is_metric: bool):
    """GAP-09: Stage-4 1-swap certification must not suppress >4 Theorem 15.1 2-medoid escapes."""
    X, block_reps = _make_arya_trap_dataset(
        n_blocks=16, copies_per_block=2, jitter=1e-4, seed=2
    )
    opt_meds = np.array(
        [idx for b in range(16) for idx in (block_reps[b][2], block_reps[b][5])],
        dtype=np.int64,
    )
    td_opt = _eval_td(X, opt_meds, "euclidean")
    res = high_k.high_k_medoids(
        X, k=32, metric="euclidean", is_metric=is_metric, rng=2, device="cpu"
    )
    assert res.total_deviation <= td_opt * 1.06 + 1e-6
    assert res.diagnostics["split_merge_teleports"] >= 1.0
