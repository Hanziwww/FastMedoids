# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier-5 white-box adversarial E2E coverage tests for GeoBandit-Medoids v2 (GAP-01..GAP-10)."""

from __future__ import annotations

import importlib
import math

import numpy as np
import oracle_utils as ou
import pytest


def _make_arya_1swap_trap_blocks(
    *,
    n_copies: int,
    k_blocks: int,
    sep: float = 1000.0,
    jitter: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    pts = np.array(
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
    w_base = np.array([3, 5, 7, 2, 5, 9], dtype=np.int64)
    rows: list[np.ndarray] = []
    for b in range(k_blocks):
        off = np.array([b * sep, 0.0], dtype=np.float64)
        for _ in range(n_copies):
            for p_idx, cnt in enumerate(w_base):
                for _ in range(int(cnt)):
                    rows.append(pts[p_idx] + off)
    X = np.asarray(rows, dtype=np.float64)
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        X = X + rng.normal(0.0, jitter, size=X.shape)
    opt_per_copy = (
        3.0 * math.sqrt(5.0)
        + 5.0 * math.sqrt(90.0)
        + 5.0 * math.sqrt(20.0)
        + 2.0 * math.sqrt(10.0)
    )
    return X, float(k_blocks * n_copies * opt_per_copy)


@pytest.mark.tier4
@pytest.mark.oracle
def test_v2_t5_01_arya_trap_dedup_and_precomputed_escape(fk_env, verify_medoid_result):
    """GAP-01: Duplicate-mode feature Arya trap (u < 200) and Regime-1 precomputed Arya trap must escape."""
    # 1. Exact canonical duplicate-mode Arya gadget (n=4960, k=10, u=30)
    X_dup, opt_dup = _make_arya_1swap_trap_blocks(n_copies=32, k_blocks=5, jitter=0.0)
    res_dup = fk_env.GeoBanditMedoids(
        n_clusters=10, metric="euclidean", device="cpu", random_state=0
    ).fit(X_dup)
    c_dup = verify_medoid_result(res_dup.result_, X_dup, k=10, metric="euclidean")
    assert c_dup <= opt_dup * 1.01 + 1e-6, (
        f"Duplicate-mode Arya trap not escaped: TD={c_dup:.4f}, OPT={opt_dup:.4f}, "
        f"ratio={c_dup / opt_dup:.6f}, regime={res_dup.result_.regime_used}"
    )

    # 2. Precomputed Regime-1 Arya trap (n=1550, k=10) under both is_metric=True and is_metric=False
    X_small, opt_small = _make_arya_1swap_trap_blocks(n_copies=10, k_blocks=5, jitter=0.0)
    D_small = ou.oracle_pairwise_distances(X_small, metric="euclidean")
    for is_m in (True, False):
        res_p = fk_env.GeoBanditMedoids(
            n_clusters=10, metric="precomputed", is_metric=is_m, device="cpu", random_state=0
        ).fit(D_small)
        c_p = verify_medoid_result(res_p.result_, D_small, k=10, metric="precomputed")
        assert c_p <= opt_small * 1.01 + 1e-6, (
            f"Precomputed Arya trap (is_metric={is_m}) not escaped: TD={c_p:.4f}, OPT={opt_small:.4f}, "
            f"ratio={c_p / opt_small:.6f}, regime={res_p.result_.regime_used}"
        )


@pytest.mark.tier4
@pytest.mark.oracle
def test_v2_t5_02_precomputed_n_gt_40_a3_and_all_regime_triangle_traps(fk_env, verify_medoid_result):
    """GAP-02: Default is_metric=None on n > 40 precomputed and A3 safety across Regimes 0/1/2/3."""
    rng = np.random.default_rng(77)
    X60 = rng.normal(size=(60, 3))
    D_trap60 = ou.oracle_pairwise_distances(X60, metric="euclidean")
    D_trap60[31, :] = 0.0
    D_trap60[:, 31] = 0.0
    D_trap60[31, 0] = D_trap60[0, 31] = 1000.0
    D_trap60[31, 30] = D_trap60[30, 31] = 1000.0

    res_def = fk_env.GeoBanditMedoids(
        n_clusters=2, metric="precomputed", is_metric=None, device="cpu", random_state=0
    ).fit(D_trap60)
    c_def = verify_medoid_result(res_def.result_, D_trap60, k=2, metric="precomputed")
    assert "trishell" not in res_def.result_.regime_used
    assert c_def <= 59.0 + 1e-6

    cfg = fk_env.types.RegimeConfig(regime1_max_n=40, high_k_min_n=20)
    D_asym = ou.make_asymmetric_dissimilarity(n=35, seed=10)
    X_r23 = rng.normal(size=(60, 4))
    r0 = fk_env.GeoBanditMedoids(
        n_clusters=19, metric="precomputed", is_metric=False, config=cfg, random_state=0
    ).fit(D_asym[:20, :20])
    r1 = fk_env.GeoBanditMedoids(
        n_clusters=3, metric="precomputed", is_metric=None, config=cfg, random_state=0
    ).fit(D_asym)
    r2 = fk_env.GeoBanditMedoids(
        n_clusters=3, metric="euclidean", is_metric=False, config=cfg, random_state=0
    ).fit(X_r23)
    r3 = fk_env.GeoBanditMedoids(
        n_clusters=8, metric="euclidean", is_metric=False, config=cfg, random_state=0
    ).fit(X_r23)
    verify_medoid_result(r0.result_, D_asym[:20, :20], k=19, metric="precomputed")
    verify_medoid_result(r1.result_, D_asym, k=3, metric="precomputed")
    verify_medoid_result(r2.result_, X_r23, k=3, metric="euclidean")
    verify_medoid_result(r3.result_, X_r23, k=8, metric="euclidean")
    assert r0.result_.regime_used == "regime0_k_eq_n_minus_1"
    assert r1.result_.regime_used == "regime1_faster_pam_fast"
    assert r2.result_.regime_used == "regime2_cv_bandit_a3"
    assert r3.result_.regime_used == "regime3_high_k"


@pytest.mark.tier4
def test_v2_t5_03_trishell_anchor_dense_fallback_bipartite_and_empty_pos_cluster(fk_env, verify_medoid_result):
    """GAP-03: TriShell Mode A anchor-net (b_size=128), consec_dense_batches>=6 fallback, bipartite f32 d=256, empty C_j^+."""
    v2_exact = importlib.import_module("fastmedoid._v2_legacy.exact")
    rng = np.random.default_rng(2025)

    X_anc = rng.normal(size=(2200, 40))
    X_anc[:1200] += 5.0
    X_anc[1200:] -= 5.0
    init_a = np.array([0, 1200], dtype=np.int64)
    r_fp1 = fk_env.exact.fast_pam1(X_anc, k=2, metric="euclidean", init=init_a, max_iter=5, device="cpu")
    prov = v2_exact._TiledFeatureProvider(X_anc, metric="euclidean", device="cpu", is_metric=True)
    r_anc = v2_exact._trishell_pam_core(
        prov,
        init_a,
        np.ones(2200, dtype=np.float64),
        p=1,
        metric="euclidean",
        tol=1e-9,
        max_iter=5,
        X_cli=X_anc,
        X_cand=X_anc,
        same_space=True,
        eager_fallback=False,
        b_size=128,
    )
    assert np.array_equal(r_fp1.medoid_indices, r_anc.medoid_indices)
    assert np.isclose(r_fp1.total_deviation, r_anc.total_deviation, rtol=1e-10, atol=1e-10)

    # GAP-10: Mode A anchor-net (eager_fallback=True, b_size=128 > 64) exact 1-swap optimality & TD parity
    prov_mode_a = v2_exact._TiledFeatureProvider(X_anc, metric="euclidean", device="cpu", is_metric=True)
    r_anc_mode_a = v2_exact._trishell_pam_core(
        prov_mode_a,
        init_a,
        np.ones(2200, dtype=np.float64),
        p=1,
        metric="euclidean",
        tol=1e-9,
        max_iter=5,
        X_cli=X_anc,
        X_cand=X_anc,
        same_space=True,
        eager_fallback=True,
        rng=np.random.default_rng(0),
        b_size=128,
    )
    verify_medoid_result(r_anc_mode_a, X_anc, k=2, metric="euclidean")
    r_chk_mode_a = fk_env.exact.batched_faster_pam(
        X_anc,
        k=2,
        metric="euclidean",
        init=r_anc_mode_a.medoid_indices,
        max_iter=5,
        device="cpu",
    )
    assert r_chk_mode_a.total_deviation >= r_anc_mode_a.total_deviation - 1e-10
    assert np.isclose(r_anc_mode_a.total_deviation, r_fp1.total_deviation, rtol=1e-10, atol=1e-10)

    X_dense = rng.normal(scale=0.1, size=(1200, 20))
    init_d = np.array([0, 1, 2, 3], dtype=np.int64)
    r_fp1_d = fk_env.exact.fast_pam1(X_dense, k=4, metric="euclidean", init=init_d, max_iter=5, device="cpu")
    r_tri_d = fk_env.exact.trishell_fast_pam1(
        X_dense, k=4, metric="euclidean", init=init_d, max_iter=5, eager_fallback=False, device="cpu"
    )
    assert np.array_equal(r_fp1_d.medoid_indices, r_tri_d.medoid_indices)
    assert np.isclose(r_fp1_d.total_deviation, r_tri_d.total_deviation, rtol=1e-10, atol=1e-10)

    X_cli = rng.normal(size=(2300, 256)).astype(np.float32)
    X_cli[:1200] += 3.0
    X_cli[1200:] -= 3.0
    X_cand = X_cli[::2].copy()
    r_bip = fk_env.exact.bipartite_pam(
        X_cli, X_cand, k=2, metric="euclidean", init=[0, 600], max_iter=3, use_trishell=True, device="cpu"
    )
    D_cross = ou.oracle_pairwise_distances(X_cli.astype(np.float64), X_cand.astype(np.float64), metric="euclidean")
    c_bip = float(np.sum(np.min(D_cross[:, r_bip.medoid_indices], axis=1)))
    assert np.isclose(r_bip.total_deviation, c_bip, rtol=1e-4, atol=1e-2)

    X_ep = np.vstack(
        [
            rng.normal(loc=0.0, scale=0.5, size=(25, 4)),
            rng.normal(loc=10.0, scale=0.5, size=(25, 4)),
            np.tile([1000.0, 0.0, 0.0, 0.0], (10, 1)) + rng.normal(scale=0.1, size=(10, 4)),
        ]
    )
    w_ep = np.ones(60, dtype=np.float64)
    w_ep[50:] = 0.0
    init_ep = np.array([0, 25, 50], dtype=np.int64)
    for metric in ("euclidean", "cosine", "chebyshev"):
        for eager in (False, True):
            r_ep = fk_env.exact.trishell_fast_pam1(
                X_ep, k=3, metric=metric, init=init_ep, weights=w_ep, eager_fallback=eager, device="cpu"
            )
            verify_medoid_result(r_ep, X_ep, k=3, metric=metric, sample_weight=w_ep)


@pytest.mark.tier4
def test_v2_t5_04_batched_faster_pam_gemm_and_asymmetric_small_cpu(fk_env, verify_medoid_result):
    """GAP-04: Batched-FasterPAM d=48>32 GEMM vs (A3) unpruned parity & asymmetric faster_pam_small_cpu."""
    rng = np.random.default_rng(4321)
    X = rng.normal(size=(1200, 48))
    X[:400] += 4.0
    X[400:800] -= 4.0
    X[0] = 0.0
    X[1] = -0.0
    X[2] = 1e-16
    for metric in ("euclidean", "sqeuclidean", "cosine", "manhattan", "chebyshev"):
        r_m = fk_env.exact.batched_faster_pam(X, k=4, metric=metric, batch_size=64, random_state=0, device="cpu")
        r_a3 = fk_env.exact.batched_faster_pam(
            X, k=4, metric=metric, batch_size=64, is_metric=False, random_state=0, device="cpu"
        )
        cm = verify_medoid_result(r_m, X, k=4, metric=metric)
        ca3 = verify_medoid_result(r_a3, X, k=4, metric=metric)
        assert np.isclose(r_m.total_deviation, cm, rtol=1e-9, atol=1e-9)
        assert np.isclose(r_a3.total_deviation, ca3, rtol=1e-9, atol=1e-9)

    v2_exact = importlib.import_module("fastmedoid._v2_legacy.exact")
    D_asym = ou.make_asymmetric_dissimilarity(n=25, seed=99)
    r_small = v2_exact.faster_pam_small_cpu(
        D_asym,
        k=3,
        metric="precomputed",
        weights=np.ones(25),
        rng=np.random.default_rng(0),
        tol=1e-9,
        max_iter=100,
        explicit_a3=True,
    )
    c_small = verify_medoid_result(r_small, D_asym, k=3, metric="precomputed")
    for i in range(3):
        for c in range(25):
            if c not in r_small.medoid_indices:
                cand_m = r_small.medoid_indices.copy()
                cand_m[i] = c
                c_cand, _ = ou.oracle_total_deviation(D_asym, cand_m, metric="precomputed")
                assert c_cand >= c_small - 1e-8


@pytest.mark.tier4
@pytest.mark.oracle
def test_v2_t5_05_linf_bnb_dc_ties_f32_and_weiszfeld_singularities(fk_env):
    """GAP-05: L_inf B&B (m>512) DC offset, IEEE-754 ties, float32 Fortran d=256, 1e12 weights, and Weiszfeld singularities."""
    rng = np.random.default_rng(314)
    X_dc = 1e6 + rng.uniform(-1e-3, 1e-3, size=(600, 64))
    for idx in range(100, 105):
        X_dc[idx] = X_dc[5] + rng.uniform(-1e-12, 1e-12, size=64)
    w = np.ones(600, dtype=np.float64)
    w[0] = 1e6
    w[1] = 1e-6
    w[10:20] = 0.0
    D_cheb = ou.oracle_pairwise_distances(X_dc, metric="chebyshev")
    _, ref_cost = ou.oracle_exact_1medoid(D_cheb, sample_weight=w)
    got_idx, got_cost = fk_env.pruning.trimed_1medoid(
        X_dc, weights=w, metric="chebyshev", is_metric=True, device="cpu"
    )
    got_true, _ = ou.oracle_total_deviation(D_cheb, np.array([got_idx]), metric="precomputed", sample_weight=w)
    assert np.isclose(got_cost, ref_cost, rtol=1e-9, atol=1e-9)
    assert np.isclose(got_true, ref_cost, rtol=1e-9, atol=1e-9)

    X_f32 = np.asfortranarray(rng.normal(size=(550, 256)).astype(np.float32))
    _, cost_f32 = fk_env.pruning.trimed_1medoid(X_f32, metric="chebyshev", is_metric=True, device="cpu")
    D_f32 = ou.oracle_pairwise_distances(X_f32.astype(np.float64), metric="chebyshev")
    _, ref_f32_cost = ou.oracle_exact_1medoid(D_f32)
    assert np.isclose(cost_f32, ref_f32_cost, rtol=1e-5, atol=1e-5)

    X_snap = np.vstack([rng.normal(size=(550, 16)), rng.normal(loc=10.0, size=(550, 16))])
    labels = np.array([0] * 550 + [1] * 550, dtype=np.int64)
    snapped = fk_env.snapping.snap_clusters_to_medoids(
        X_snap, labels, np.array([0, 550], dtype=np.int64), metric="chebyshev", device="cpu"
    )
    for c_id, sl in enumerate([slice(0, 550), slice(550, 1100)]):
        D_c = ou.oracle_pairwise_distances(X_snap[sl], metric="chebyshev")
        _, opt_c = ou.oracle_exact_1medoid(D_c)
        got_c, _ = ou.oracle_total_deviation(D_c, np.array([snapped[c_id] - sl.start]), metric="precomputed")
        assert np.isclose(got_c, opt_c, rtol=1e-9, atol=1e-9)

    X_dom = np.vstack([np.zeros((1, 16)), rng.normal(size=(50, 16))]) + 1e6
    w_dom = np.ones(51, dtype=np.float64)
    w_dom[0] = 1e6
    w_dom[1] = 1e-6
    z_dom = fk_env.snapping.weiszfeld_geometric_median(X_dom, weights=w_dom)
    assert np.allclose(z_dom, X_dom[0], rtol=1e-7, atol=1e-7)
    z_col = fk_env.snapping.weiszfeld_geometric_median(np.array([[0.0, 0.0], [3.0, 0.0], [100.0, 0.0]]))
    assert np.allclose(z_col, [3.0, 0.0], atol=1e-6)
    z_zs = fk_env.snapping.weiszfeld_geometric_median(np.tile([42.0, -7.0], (20, 1)))
    assert np.allclose(z_zs, [42.0, -7.0], atol=1e-12)
    X_strided = np.asfortranarray(rng.normal(size=(100, 16)).astype(np.float32))[::2, ::2]
    assert np.all(np.isfinite(fk_env.snapping.weiszfeld_geometric_median(X_strided)))
    assert np.all(
        np.isfinite(fk_env.snapping.coordinate_median(X_strided, weights=np.linspace(0.1, 10.0, 50)))
    )


@pytest.mark.tier4
@pytest.mark.oracle
def test_v2_t5_06_coreset_elkan_twostage_and_dualbridge_contracts(fk_env):
    """GAP-06: Elkan & two-stage D^p seeding edge cases + DualBridge certification & Polyak bounds."""
    rng = np.random.default_rng(505)
    X_col = np.array(
        [
            [1.0, 2.0, 3.0],
            [2.0, 4.0, 6.0],
            [0.5, 1.0, 1.5],
            [0.0, 0.0, 0.0],
            [-0.0, -0.0, -0.0],
            [1e-16, 0.0, 0.0],
            [3.0, -1.0, 0.0],
            [6.0, -2.0, 0.0],
        ],
        dtype=np.float64,
    )
    res_cos = fk_env.coreset.build_boosted_sensitivity_coreset(X_col, k=3, metric="cosine", rng=0, device="cpu")
    assert res_cos.is_exact and res_cos.seed_cost <= 1e-14

    w_sp = np.zeros(50, dtype=np.float64)
    w_sp[[3, 17]] = [10.0, 1e12]
    X_sp = rng.normal(size=(50, 8))
    c_sp = fk_env.coreset.d1_seeding(X_sp, k=5, metric="euclidean", weights=w_sp, rng=0, n_trials=3, device="cpu")
    assert 3 in c_sp and 17 in c_sp and len(np.unique(c_sp)) == 5
    with pytest.raises(ValueError):
        fk_env.coreset.build_boosted_sensitivity_coreset(X_sp, k=3, metric="euclidean", is_metric=False, rng=0)

    v2_gemm_tiled = importlib.import_module("fastmedoid._v2_legacy.backends.gemm_tiled")
    v2_coreset = importlib.import_module("fastmedoid._v2_legacy.coreset")
    X_rare = np.vstack([rng.normal(scale=0.1, size=(1000, 6)), rng.normal(loc=500.0, scale=0.1, size=(5, 6))])
    w_rare = np.ones(1005, dtype=np.float64)
    w_rare[0] = 1e12
    ctx_r = v2_gemm_tiled.GpuTileContext(X_rare, metric="euclidean", device="cpu")
    c_rare, _, _, _ = v2_coreset._two_stage_importance_dp_seeding_ctx(
        ctx_r, k_int=3, w=w_rare, rng_gen=np.random.default_rng(0), delta_f=0.05
    )
    assert 0 in c_rare and np.any(c_rare >= 1000)

    X_cos32 = np.asfortranarray(rng.normal(size=(80, 12)).astype(np.float32))
    X_cos32[0] = 0.0
    X_cos32[1] = -0.0
    W_idx = np.arange(0, 80, 2, dtype=np.int64)
    init_m = np.array([0, 20, 40, 60], dtype=np.int64)
    D_cos = ou.oracle_pairwise_distances(X_cos32.astype(np.float64), metric="cosine")
    td_init, _ = ou.oracle_total_deviation(D_cos, init_m, metric="precomputed")
    db_unc = fk_env.oracles.dual_bridge_escape_and_bound(
        X_cos32,
        W_idx,
        np.full(40, 2.0),
        np.ones(80),
        init_m,
        metric="cosine",
        epsilon_eff=0.1,
        max_iter=80,
        is_certified_coreset=False,
        device="cpu",
    )
    assert db_unc.total_deviation <= td_init + 1e-6
    assert db_unc.dual_lower_bound <= db_unc.total_deviation + 1e-5

    D_asym = ou.make_asymmetric_dissimilarity(n=14, seed=12)
    w_a = np.ones(14, dtype=np.float64)
    w_a[0:3] = 0.0
    w_a[5] = 1e6
    r_ilp = fk_env.oracles.ilp_kmedoids(D_asym, k=3, weights=w_a, metric="precomputed")
    lb_lag = fk_env.oracles.lagrangian_dual_lower_bound(D_asym, k=3, weights=w_a, metric="precomputed", max_iter=50)
    assert lb_lag <= r_ilp.total_deviation + 1e-6


@pytest.mark.tier4
def test_v2_t5_07_cv_bandit_gemm_eb_tol_and_adaptive_continuation(fk_env, verify_medoid_result):
    """GAP-07: CV-Bandit++ d>64 GEMM-CV (f32/Fortran/strided/cosine-0), eb_tol early stop, and continuation."""
    rng = np.random.default_rng(123)
    for metric in ("euclidean", "sqeuclidean", "cosine"):
        X_base = rng.normal(size=(80, 96)).astype(np.float32)
        if metric == "cosine":
            X_base[0] = 0.0
            X_base[1] = -0.0
            X_base[2] = np.float32(1e-16)
        X_big = np.zeros((160, 192), dtype=np.float32)
        X_big[::2, ::2] = X_base
        for arr in (np.asfortranarray(X_base), X_big[::2, ::2]):
            r_cv = fk_env.bandit.cv_bandit_swap(
                arr,
                np.array([0, 3, 20, 50], dtype=np.int64),
                metric=metric,
                max_iters=3,
                tie_budget=128,
                top_q=8,
                rng=7,
                device="cpu",
            )
            verify_medoid_result(r_cv, arr, k=4, metric=metric)

    X_near = np.vstack(
        [
            np.array([[0.0, 0.0], [10.0, 0.0]]),
            np.tile([5.0, 0.0], (99, 1)),
            np.tile([5.001, 0.0], (99, 1)),
        ]
    )
    init_2 = np.array([0, 1], dtype=np.int64)
    r_no_eb = fk_env.bandit.cv_bandit_swap(
        X_near,
        init_2,
        metric="euclidean",
        is_metric=False,
        max_iters=1,
        tie_budget=2000,
        top_q=4,
        eb_tol=0.0,
        rng=0,
        device="cpu",
    )
    r_eb = fk_env.bandit.cv_bandit_swap(
        X_near,
        init_2,
        metric="euclidean",
        is_metric=False,
        max_iters=1,
        tie_budget=2000,
        top_q=4,
        eb_tol=1e6,
        rng=0,
        device="cpu",
    )
    assert r_eb.n_distance_evals < r_no_eb.n_distance_evals

    X_ring = ou.make_symmetric_ring(n=1200, radius=10.0, seed=42)
    init_ring = np.linspace(0, 1199, 8, dtype=np.int64)
    init_ring[2] += 15
    for is_m in (True, False):
        r_cont = fk_env.bandit.cv_bandit_swap(
            X_ring,
            init_ring,
            metric="euclidean",
            is_metric=is_m,
            max_iters=1,
            tie_budget=64,
            top_q=4,
            adaptive_continuation=True,
            rng=0,
            device="cpu",
        )
        verify_medoid_result(r_cont, X_ring, k=8, metric="euclidean")


@pytest.mark.tier4
def test_v2_t5_08_routing_boundaries_extreme_weights_and_zero_weight_duplicates(fk_env, verify_medoid_result):
    """GAP-08: Exact Regime 0/1/2/3 routing boundaries, extreme 10^12/sparse weights, and bad-weight rejection."""
    rng = np.random.default_rng(888)
    r500 = fk_env.GeoBanditMedoids(n_clusters=23, metric="euclidean", random_state=0, device="cpu").fit(
        rng.normal(size=(500, 4))
    )
    r501 = fk_env.GeoBanditMedoids(n_clusters=23, metric="euclidean", random_state=0, device="cpu").fit(
        rng.normal(size=(501, 4))
    )
    r501_22 = fk_env.GeoBanditMedoids(n_clusters=22, metric="euclidean", random_state=0, device="cpu").fit(
        rng.normal(size=(501, 4))
    )
    assert r500.result_.regime_used != "regime3_high_k"
    assert r501.result_.regime_used == "regime3_high_k"
    assert r501_22.result_.regime_used != "regime3_high_k"

    r_10k = fk_env.GeoBanditMedoids(n_clusters=4, metric="euclidean", random_state=0, device="cpu").fit(
        rng.normal(size=(10000, 33)).astype(np.float32)
    )
    r_10k1 = fk_env.GeoBanditMedoids(n_clusters=4, metric="euclidean", random_state=0, device="cpu").fit(
        rng.normal(size=(10001, 33)).astype(np.float32)
    )
    assert r_10k.result_.regime_used.startswith("regime1_")
    assert r_10k1.result_.regime_used == "regime2_dualbridge_cv_bandit"

    U4 = rng.normal(size=(4, 5))
    X_u4 = np.repeat(U4, 5, axis=0)
    w_u4 = np.ones(20, dtype=np.float64)
    w_u4[15:20] = 0.0
    est_u4 = fk_env.GeoBanditMedoids(n_clusters=4, metric="euclidean", random_state=0, device="cpu").fit(
        X_u4, sample_weight=w_u4
    )
    c_u4 = verify_medoid_result(est_u4.result_, X_u4, k=4, metric="euclidean", sample_weight=w_u4)
    assert c_u4 <= 1e-10

    X = rng.normal(size=(40, 6))
    w_dyn = np.full(40, 1e-6, dtype=np.float64)
    w_dyn[[0, 10, 20, 30]] = 1e6
    for metric in ("euclidean", "cosine", "chebyshev"):
        est_d = fk_env.GeoBanditMedoids(n_clusters=4, metric=metric, random_state=0, device="cpu").fit(
            X, sample_weight=w_dyn
        )
        verify_medoid_result(est_d.result_, X, k=4, metric=metric, sample_weight=w_dyn)

    for bw in (np.r_[-1.0, np.ones(39)], np.r_[np.nan, np.ones(39)], np.r_[np.inf, np.ones(39)], np.zeros(40)):
        for fn in (
            lambda bw=bw: fk_env.GeoBanditMedoids(n_clusters=3, device="cpu").fit(X, sample_weight=bw),
            lambda bw=bw: fk_env.coreset.d1_seeding(X, k=3, weights=bw),
            lambda bw=bw: fk_env.pruning.trimed_1medoid(X, weights=bw, metric="chebyshev"),
            lambda bw=bw: fk_env.bandit.cv_bandit_swap(X, np.array([0, 1, 2]), weights=bw),
            lambda bw=bw: fk_env.high_k.high_k_medoids(X, k=3, weights=bw),
            lambda bw=bw: fk_env.snapping.weiszfeld_geometric_median(X, weights=bw),
        ):
            with pytest.raises(ValueError):
                fn()


@pytest.mark.tier4
@pytest.mark.oracle
def test_v2_t5_09_regime3_highk_multiblock_arya_trap_escape(fk_env, verify_medoid_result):
    """GAP-09: Regime 3 (high_k_medoids / GeoBanditMedoids u>500, k>=26) must escape >4 Arya 2-swap traps."""
    # kb=20, nc=2, jitter=1e-4 -> n=u=1240 > 500, k=40 >= ceil(sqrt(1240))=36 -> Regime 3
    X_hk, opt_hk = _make_arya_1swap_trap_blocks(n_copies=2, k_blocks=20, jitter=1e-4, seed=0)
    for is_m in (None, False):
        est = fk_env.GeoBanditMedoids(
            n_clusters=40, metric="euclidean", is_metric=is_m, device="cpu", random_state=0
        ).fit(X_hk)
        assert est.result_.regime_used == "regime3_high_k"
        c_hk = verify_medoid_result(est.result_, X_hk, k=40, metric="euclidean")
        assert c_hk <= opt_hk * 1.05 + 1e-6, (
            f"Regime 3 multi-block Arya trap (is_metric={is_m}) not escaped: "
            f"TD={c_hk:.4f}, OPT={opt_hk:.4f}, ratio={c_hk / opt_hk:.6f}"
        )

    # Precomputed high_k_medoids (kb=16, nc=2 -> n=992, k=32) under is_metric=True and False
    X_p, opt_p = _make_arya_1swap_trap_blocks(n_copies=2, k_blocks=16, jitter=1e-4, seed=2)
    D_p = ou.oracle_pairwise_distances(X_p, metric="euclidean")
    for is_m in (True, False):
        res_p = fk_env.high_k.high_k_medoids(
            D_p, k=32, metric="precomputed", is_metric=is_m, rng=2, device="cpu"
        )
        c_p = verify_medoid_result(res_p, D_p, k=32, metric="precomputed")
        assert c_p <= opt_p * 1.06 + 1e-6, (
            f"Precomputed high_k_medoids Arya trap (is_metric={is_m}) not escaped: "
            f"TD={c_p:.4f}, OPT={opt_p:.4f}, ratio={c_p / opt_p:.6f}"
        )
