# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 3 E2E tests: Cross-feature pairwise matrix, 1-swap/ILP parity, and Theorems 1-8 invariants.

Opaque-box tests derived strictly from ORIGINAL_REQUEST.md, PROJECT.md,
TEST_INFRA.md, and docs/BREAKTHROUGH_THEORY.md. Preserves the lazy-import
invariant (never imports `fast_kmedoids` at module top level).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pytest

import oracle_utils as ou


ALL_6_METRICS = ("euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine", "precomputed")
FEATURE_5_METRICS = ("euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine")
A1_FEATURE_METRICS = ("euclidean", "manhattan", "chebyshev")
A2_FEATURE_METRICS = ("sqeuclidean", "cosine")


# ---------------------------------------------------------------------------
# Local Self-Contained Helpers (No Modification to conftest.py / oracle_utils)
# ---------------------------------------------------------------------------


def _make_pareto_with_zeros_weights(
    n: int, min_positive: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = (rng.pareto(1.8, size=n) + 0.5).astype(np.float64)
    n_zeros = max(1, min(n // 5, n - max(min_positive, 1)))
    zero_idx = rng.choice(n, size=n_zeros, replace=False)
    w[zero_idx] = 0.0
    return w


def _make_cosine_with_zeros(
    n: int, k: int, d: int, seed: int, n_zero: int = 4
) -> np.ndarray:
    X, _ = ou.make_gaussian_blobs(n=n, k=k, d=d, spread=0.6, separation=5.0, seed=seed)
    X = X.copy()
    if n_zero >= 1:
        X[0] = 0.0
    if n_zero >= 2:
        X[1] = -0.0
    if n_zero >= 3:
        X[n // 2] = 0.0
    if n_zero >= 4:
        X[-1] = 1e-16
    # Rescale a few rows across magnitudes to test scale invariance
    if n >= 10:
        X[2] *= 1e3
        X[3] *= 1e-3
    return X


def _make_separated_clusters(
    n_per: int = 18,
    k: int = 4,
    d: int = 4,
    center_step: float = 12.0,
    max_radius: float = 0.65,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    parts = []
    labels = []
    for c in range(k):
        center = np.zeros(d, dtype=np.float64)
        center[c % d] = center_step * (1.0 + float(c // d))
        if c % 2 == 1:
            center[c % d] *= -1.0
        pts = rng.normal(0.0, 0.25, size=(n_per, d))
        norms = np.linalg.norm(pts, axis=1, keepdims=True)
        scale = np.where(norms > max_radius, max_radius / np.maximum(norms, 1e-12), 1.0)
        pts = center + pts * scale
        parts.append(pts)
        labels.append(np.full(n_per, c, dtype=np.int64))
    return np.vstack(parts).astype(np.float64), np.concatenate(labels)


def _make_dataset_for_metric(
    metric: str,
    n: int,
    k: int,
    d: int,
    seed: int,
    is_metric: Optional[bool] = None,
) -> np.ndarray:
    if metric == "precomputed":
        if is_metric is False:
            return ou.make_asymmetric_dissimilarity(n=n, seed=seed)
        X, _ = ou.make_gaussian_blobs(n=n, k=k, d=d, spread=0.6, separation=6.0, seed=seed)
        return ou.oracle_pairwise_distances(X, metric="euclidean")
    if metric == "cosine":
        return _make_cosine_with_zeros(n=n, k=k, d=d, seed=seed, n_zero=min(4, max(2, n // 12)))
    X, _ = ou.make_gaussian_blobs(n=n, k=k, d=d, spread=0.6, separation=6.0, seed=seed)
    return X


def _check_1swap_local_optimum(
    D_or_X: np.ndarray,
    medoid_indices: np.ndarray,
    metric: str,
    sample_weight: Optional[np.ndarray] = None,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> float:
    """Verify no single (medoid_out, candidate_in) swap improves TD beyond tolerance."""
    if metric == "precomputed":
        D = ou._validate_dissimilarity_matrix(D_or_X)
    else:
        D = ou.oracle_pairwise_distances(D_or_X, metric=metric)
    n = D.shape[0]
    w = ou._validate_weights(sample_weight, n)
    meds = np.asarray(medoid_indices, dtype=np.int64)
    k = len(meds)
    cur_cost, _ = ou.oracle_total_deviation(D, meds, metric="precomputed", sample_weight=w)
    tol_slack = max(atol, rtol * max(1.0, cur_cost))

    is_med = np.zeros(n, dtype=bool)
    is_med[meds] = True
    non_meds = np.where(~is_med)[0]

    for slot in range(k):
        trial = meds.copy()
        for cand in non_meds:
            trial[slot] = cand
            trial_cost = float(np.sum(w * np.min(D[:, trial], axis=1)))
            assert trial_cost >= cur_cost - tol_slack, (
                f"1-swap improvement found: slot={slot} (out={meds[slot]} -> in={cand}), "
                f"trial_cost={trial_cost:.12g} < cur_cost={cur_cost:.12g} (metric={metric})"
            )
    return cur_cost


# ---------------------------------------------------------------------------
# Tier 3 Tests
# ---------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.parametrize("metric", ALL_6_METRICS)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("regime_tag", ["regime1", "regime2", "regime3"])
@pytest.mark.parametrize("is_metric", [None, False])
def test_v2_t3_01_pairwise_matrix_metrics_weights_regimes_determinism(
    fk_env,
    verify_medoid_result,
    metric: str,
    weighted: bool,
    regime_tag: str,
    is_metric: Optional[bool],
):
    n, k, d = 48, 8, 6
    seed = 3101
    data = _make_dataset_for_metric(
        metric=metric, n=n, k=k, d=d, seed=seed, is_metric=is_metric
    )
    w = _make_pareto_with_zeros_weights(n=n, min_positive=k + 4, seed=seed + 1) if weighted else None

    RegimeConfig = fk_env.types.RegimeConfig
    if regime_tag == "regime1":
        cfg = RegimeConfig()
        method = "auto"
    elif regime_tag == "regime2":
        cfg = RegimeConfig(regime1_max_n=40)
        method = "auto"
    else:
        cfg = RegimeConfig(high_k_min_n=40, high_k_threshold=8)
        method = "high_k" if metric == "precomputed" else "auto"

    est1 = fk_env.GeoBanditMedoids(
        n_clusters=k,
        metric=metric,
        method=method,
        epsilon=0.1,
        device="cpu",
        is_metric=is_metric,
        random_state=123,
        config=cfg,
    ).fit(data, sample_weight=w)

    est2 = fk_env.GeoBanditMedoids(
        n_clusters=k,
        metric=metric,
        method=method,
        epsilon=0.1,
        device="cpu",
        is_metric=is_metric,
        random_state=123,
        config=cfg,
    ).fit(data, sample_weight=w)

    verify_medoid_result(est1.result_, data, k=k, metric=metric, sample_weight=w)
    verify_medoid_result(est2.result_, data, k=k, metric=metric, sample_weight=w)

    assert np.array_equal(est1.medoid_indices_, est2.medoid_indices_)
    assert np.array_equal(est1.labels_, est2.labels_)
    assert np.isclose(est1.inertia_, est2.inertia_, rtol=1e-12, atol=1e-12)

    if metric != "precomputed":
        if regime_tag == "regime1":
            assert est1.result_.regime_used.startswith("regime1_")
            if is_metric is False:
                assert "trishell" not in est1.result_.regime_used.lower()
        elif regime_tag == "regime2":
            if is_metric is False:
                assert est1.result_.regime_used == "regime2_cv_bandit_a3"
            else:
                assert est1.result_.regime_used.startswith("regime2_")
        else:
            assert est1.result_.regime_used == "regime3_high_k"
    else:
        if regime_tag == "regime3":
            assert est1.result_.regime_used == "regime3_high_k"
        else:
            assert est1.result_.regime_used.startswith("regime1_")
            if is_metric is False:
                assert "trishell" not in est1.result_.regime_used.lower()


@pytest.mark.tier3
def test_v2_t3_02_exact_1swap_local_optimality_and_ilp_dual_lb(
    fk_env, verify_medoid_result
):
    n, k, d = 24, 4, 5
    cases = [(m, None) for m in FEATURE_5_METRICS] + [("precomputed", False)]

    for idx, (metric, is_metric_flag) in enumerate(cases):
        seed = 3200 + idx
        data = _make_dataset_for_metric(
            metric=metric, n=n, k=k, d=d, seed=seed, is_metric=is_metric_flag
        )
        w = _make_pareto_with_zeros_weights(n=n, min_positive=k + 4, seed=seed + 50)
        D_or = data if metric == "precomputed" else ou.oracle_pairwise_distances(data, metric=metric)
        _, oracle_ilp_opt = ou.oracle_exact_ilp(D_or, k=k, sample_weight=w)

        res_ilp = fk_env.oracles.ilp_kmedoids(
            data, k=k, metric=metric, weights=w, device="cpu"
        )
        ilp_opt = verify_medoid_result(res_ilp, data, k=k, metric=metric, sample_weight=w)
        assert np.isclose(ilp_opt, oracle_ilp_opt, rtol=1e-8, atol=1e-8)

        dual_lb = fk_env.oracles.lagrangian_dual_lower_bound(
            data, k=k, metric=metric, weights=w, device="cpu"
        )
        assert dual_lb <= ilp_opt + 1e-7

        solvers = [
            fk_env.exact.classic_pam(
                data, k=k, metric=metric, init="build", weights=w, is_metric=is_metric_flag, device="cpu"
            ),
            fk_env.exact.fast_pam1(
                data,
                k=k,
                metric=metric,
                init="build",
                weights=w,
                is_metric=is_metric_flag,
                use_trishell=False,
                device="cpu",
            ),
            fk_env.exact.trishell_fast_pam1(
                data,
                k=k,
                metric=metric,
                init="build",
                weights=w,
                is_metric=is_metric_flag,
                device="cpu",
            ),
            fk_env.exact.batched_faster_pam(
                data,
                k=k,
                metric=metric,
                init="lab",
                weights=w,
                is_metric=is_metric_flag,
                random_state=seed,
                device="cpu",
            ),
            fk_env.GeoBanditMedoids(
                n_clusters=k,
                metric=metric,
                method="exact",
                is_metric=is_metric_flag,
                random_state=seed,
                device="cpu",
            )
            .fit(data, sample_weight=w)
            .result_,
        ]

        for res in solvers:
            cost = verify_medoid_result(res, data, k=k, metric=metric, sample_weight=w)
            assert ilp_opt <= cost + 1e-8
            assert dual_lb <= cost + 1e-7
            _check_1swap_local_optimum(
                data, res.medoid_indices, metric=metric, sample_weight=w, rtol=1e-8, atol=1e-10
            )

        if metric == "precomputed":
            # Verify default is_metric=None on non-metric/asymmetric D falls back safely
            res_ts_default = fk_env.exact.trishell_fast_pam1(
                data,
                k=k,
                metric="precomputed",
                init="build",
                weights=w,
                device="cpu",
            )
            assert "trishell" not in res_ts_default.regime_used.lower()
            cost_def = verify_medoid_result(
                res_ts_default, data, k=k, metric="precomputed", sample_weight=w
            )
            assert ilp_opt <= cost_def + 1e-8
            assert dual_lb <= cost_def + 1e-7
            _check_1swap_local_optimum(
                data,
                res_ts_default.medoid_indices,
                metric="precomputed",
                sample_weight=w,
                rtol=1e-8,
                atol=1e-10,
            )


@pytest.mark.tier3
def test_v2_t3_03_theorem1_p2_lift_and_2relaxed_triangle(fk_env):
    rng = np.random.default_rng(3301)
    for metric in A2_FEATURE_METRICS:
        X_base = rng.normal(0.0, 1.5, size=(12, 5))
        X = np.vstack(
            [
                X_base,
                2.5 * X_base[0],
                1e-4 * X_base[1],
                -X_base[2],
                np.zeros(5, dtype=np.float64),
                np.array([-0.0, 0.0, -0.0, 0.0, 0.0]),
                np.full(5, 1e-16, dtype=np.float64),
            ]
        )
        D_or = ou.oracle_pairwise_distances(X, metric=metric)
        D_fk = fk_env.backends.tiled_pairwise_distances(X, X, metric=metric, device="cpu")
        assert np.allclose(D_or, D_fk, rtol=1e-12, atol=1e-12)

        rho = np.sqrt(np.maximum(0.0, D_fk))
        assert np.all(rho >= 0.0)
        assert np.allclose(np.diag(rho), 0.0, atol=1e-14)
        assert np.allclose(rho, rho.T, rtol=1e-12, atol=1e-14)

        # (M4) Triangle inequality on lifted rho = sqrt(d) across all triples (x, y, z)
        assert np.all(rho[:, None, :] <= rho[:, :, None] + rho[None, :, :] + 1e-12)

        # 2-relaxed triangle inequality on raw d across all triples (x, y, z)
        assert np.all(D_fk[:, None, :] <= 2.0 * D_fk[:, :, None] + 2.0 * D_fk[None, :, :] + 1e-12)

    # Explicit M4 counterexample for sqeuclidean: 0, 1, 2
    X_sq = np.array([[0.0], [1.0], [2.0]], dtype=np.float64)
    D_sq = fk_env.backends.tiled_pairwise_distances(X_sq, X_sq, metric="sqeuclidean", device="cpu")
    assert D_sq[0, 2] > D_sq[0, 1] + D_sq[1, 2] + 1.5
    rho_sq = np.sqrt(D_sq)
    assert rho_sq[0, 2] <= rho_sq[0, 1] + rho_sq[1, 2] + 1e-12
    assert D_sq[0, 2] <= 2.0 * D_sq[0, 1] + 2.0 * D_sq[1, 2] + 1e-12

    # Explicit M4 counterexample for cosine: 0 deg, 45 deg, 90 deg
    s = math.sqrt(2.0) / 2.0
    X_cos = np.array([[1.0, 0.0], [s, s], [0.0, 1.0]], dtype=np.float64)
    D_cos = fk_env.backends.tiled_pairwise_distances(X_cos, X_cos, metric="cosine", device="cpu")
    assert D_cos[0, 2] > D_cos[0, 1] + D_cos[1, 2] + 0.4
    rho_cos = np.sqrt(D_cos)
    assert rho_cos[0, 2] <= rho_cos[0, 1] + rho_cos[1, 2] + 1e-12
    assert D_cos[0, 2] <= 2.0 * D_cos[0, 1] + 2.0 * D_cos[1, 2] + 1e-12


@pytest.mark.tier3
def test_v2_t3_04_theorem2_3_trishell_fastpam1_parity_and_separation(
    fk_env, verify_medoid_result
):
    # 1. Exact FastPAM1 parity across A1 and A2 (including certified precomputed & zero weights)
    n, k, d = 60, 4, 6
    parity_cases = [(m, None) for m in FEATURE_5_METRICS] + [("precomputed", True)]
    for idx, (metric, is_metric_flag) in enumerate(parity_cases):
        seed = 3400 + idx
        data = _make_dataset_for_metric(
            metric=metric, n=n, k=k, d=d, seed=seed, is_metric=is_metric_flag
        )
        w = _make_pareto_with_zeros_weights(n=n, min_positive=k + 6, seed=seed + 30)

        res_ts = fk_env.exact.trishell_fast_pam1(
            data,
            k=k,
            metric=metric,
            init="build",
            weights=w,
            is_metric=is_metric_flag,
            eager_fallback=False,
            device="cpu",
        )
        res_fp = fk_env.exact.fast_pam1(
            data,
            k=k,
            metric=metric,
            init="build",
            weights=w,
            is_metric=is_metric_flag,
            use_trishell=False,
            device="cpu",
        )
        verify_medoid_result(res_ts, data, k=k, metric=metric, sample_weight=w)
        verify_medoid_result(res_fp, data, k=k, metric=metric, sample_weight=w)

        assert np.array_equal(res_ts.medoid_indices, res_fp.medoid_indices)
        assert np.isclose(res_ts.total_deviation, res_fp.total_deviation, rtol=1e-11, atol=1e-11)
        assert res_ts.n_iter == res_fp.n_iter

    # 2. eager_fallback=True exact 1-swap local optimality
    for idx, metric in enumerate(FEATURE_5_METRICS):
        seed = 3450 + idx
        data = _make_dataset_for_metric(metric=metric, n=48, k=4, d=5, seed=seed)
        w = _make_pareto_with_zeros_weights(n=48, min_positive=10, seed=seed + 11)
        res_eager = fk_env.exact.trishell_fast_pam1(
            data,
            k=4,
            metric=metric,
            init="lab",
            weights=w,
            random_state=seed,
            eager_fallback=True,
            device="cpu",
        )
        verify_medoid_result(res_eager, data, k=4, metric=metric, sample_weight=w)
        _check_1swap_local_optimum(
            data, res_eager.medoid_indices, metric=metric, sample_weight=w, rtol=1e-8, atol=1e-10
        )

    # 3. Theorem 3 (3 + gamma) R_max separation: exact per-cluster 1-medoid recovery
    X_sep, y_sep = _make_separated_clusters(
        n_per=18, k=4, d=4, center_step=12.0, max_radius=0.65, seed=3499
    )
    for metric in ("euclidean", "manhattan", "sqeuclidean"):
        exact_meds = []
        for c in range(4):
            members = np.where(y_sep == c)[0]
            D_c = ou.oracle_pairwise_distances(X_sep[members], metric=metric)
            loc_idx, _ = ou.oracle_exact_1medoid(D_c)
            exact_meds.append(int(members[loc_idx]))
        exact_meds_arr = np.sort(np.array(exact_meds, dtype=np.int64))
        exact_cost, _ = ou.oracle_total_deviation(X_sep, exact_meds_arr, metric=metric)

        res_ts_sep = fk_env.exact.trishell_fast_pam1(
            X_sep, k=4, metric=metric, init="build", device="cpu"
        )
        res_geo_sep = (
            fk_env.GeoBanditMedoids(
                n_clusters=4, metric=metric, method="auto", random_state=42, device="cpu"
            )
            .fit(X_sep)
            .result_
        )
        res_hk_sep = fk_env.high_k.high_k_medoids(
            X_sep, k=4, metric=metric, knn_k=12, rng=42, device="cpu"
        )

        for res in (res_ts_sep, res_geo_sep, res_hk_sep):
            cost = verify_medoid_result(res, X_sep, k=4, metric=metric)
            assert np.array_equal(np.sort(res.medoid_indices), exact_meds_arr)
            assert np.isclose(cost, exact_cost, rtol=1e-10, atol=1e-10)


@pytest.mark.tier3
def test_v2_t3_05_theorem4_5_bandit_swap_monotonicity_and_edge_guards(
    fk_env, verify_medoid_result
):
    n, k, d = 64, 4, 6
    cases = [(m, None) for m in FEATURE_5_METRICS] + [("precomputed", False)]

    for idx, (metric, is_metric_flag) in enumerate(cases):
        seed = 3500 + idx
        data = _make_dataset_for_metric(
            metric=metric, n=n, k=k, d=d, seed=seed, is_metric=is_metric_flag
        )
        w = _make_pareto_with_zeros_weights(n=n, min_positive=k + 8, seed=seed + 17)
        init_meds = np.array([0, 1, 2, 3], dtype=np.int64)
        init_td, _ = ou.oracle_total_deviation(data, init_meds, metric=metric, sample_weight=w)

        for fn in (fk_env.bandit.cv_bandit_swap, fk_env.bandit.safe_bandit_swap):
            res = fn(
                data,
                init_meds,
                metric=metric,
                delta=1e-3,
                max_iters=3,
                tie_budget=500,
                rng=seed,
                weights=w,
                device="cpu",
                is_metric=is_metric_flag,
            )
            final_td = verify_medoid_result(res, data, k=k, metric=metric, sample_weight=w)
            assert final_td <= init_td + 1e-9

            # max_iters=0 edge guard: leaves medoids & TD untouched
            res_zero = fn(
                data,
                init_meds,
                metric=metric,
                delta=1e-3,
                max_iters=0,
                tie_budget=500,
                rng=seed,
                weights=w,
                device="cpu",
                is_metric=is_metric_flag,
            )
            td_zero = verify_medoid_result(res_zero, data, k=k, metric=metric, sample_weight=w)
            assert np.array_equal(np.sort(res_zero.medoid_indices), np.sort(init_meds))
            assert np.isclose(td_zero, init_td, rtol=1e-12, atol=1e-12)
            assert res_zero.n_iter == 0

    # k=1 edge guard
    X_k1, _ = ou.make_gaussian_blobs(n=40, k=3, d=4, spread=0.7, separation=4.0, seed=3555)
    init_k1 = np.array([0], dtype=np.int64)
    init_k1_td, _ = ou.oracle_total_deviation(X_k1, init_k1, metric="euclidean")
    for fn in (fk_env.bandit.cv_bandit_swap, fk_env.bandit.safe_bandit_swap):
        res_k1 = fn(
            X_k1, init_k1, metric="euclidean", max_iters=2, tie_budget=100, rng=3555, device="cpu"
        )
        td_k1 = verify_medoid_result(res_k1, X_k1, k=1, metric="euclidean")
        assert td_k1 <= init_k1_td + 1e-9

    # TD=0 duplicate optimum edge guard
    X_dup = ou.make_duplicate_heavy_data(n=40, n_unique=4, d=5, seed=3566)
    _, unique_pos = np.unique(X_dup, axis=0, return_index=True)
    unique_pos = np.sort(unique_pos).astype(np.int64)
    for fn in (fk_env.bandit.cv_bandit_swap, fk_env.bandit.safe_bandit_swap):
        res_dup = fn(
            X_dup, unique_pos, metric="euclidean", max_iters=3, tie_budget=100, rng=3566, device="cpu"
        )
        td_dup = verify_medoid_result(res_dup, X_dup, k=4, metric="euclidean")
        assert td_dup <= 1e-12
        assert res_dup.converged is True


@pytest.mark.tier3
def test_v2_t3_06_theorem6_7_coreset_dualbridge_pipeline_monotonicity(
    fk_env, verify_medoid_result
):
    # 1. Full Regime 2 stage chain & monotonicity across A1 and A2 metrics
    n, k, d = 180, 5, 6
    for idx, metric in enumerate(("euclidean", "manhattan", "sqeuclidean", "cosine")):
        seed = 3600 + idx
        X = _make_dataset_for_metric(metric=metric, n=n, k=k, d=d, seed=seed)
        w = _make_pareto_with_zeros_weights(n=n, min_positive=k + 20, seed=seed + 25)
        w_tot = float(np.sum(w))

        # Stage A: Boosted Sensitivity Coreset
        c_res = fk_env.coreset.build_boosted_sensitivity_coreset(
            X, k=k, metric=metric, epsilon=0.1, delta=0.05, rng=seed, weights=w, device="cpu"
        )
        assert c_res.r_w > 0.0
        assert c_res.n_trials >= 1
        assert c_res.alpha > 0.0
        assert c_res.seed_cost >= 0.0
        assert np.isclose(float(np.sum(c_res.weights)), w_tot, rtol=1e-9, atol=1e-9)
        assert np.isclose(
            float(np.sum(c_res.raw_weights)) / c_res.r_w, w_tot, rtol=1e-9, atol=1e-9
        )

        # Stage B: Bipartite PAM
        res_bip = fk_env.coreset.bipartite_pam(
            X,
            clients=c_res.indices,
            client_weights=c_res.weights,
            k=k,
            metric=metric,
            init="pam_w",
            random_state=seed,
            device="cpu",
        )
        td_bip, _ = ou.oracle_total_deviation(X, res_bip.medoid_indices, metric=metric, sample_weight=w)

        # Stage B2: DualBridge (upgrade_to_full_x=True)
        db_res = fk_env.oracles.dual_bridge_escape_and_bound(
            X,
            coreset_indices=c_res.indices,
            coreset_weights=c_res.weights,
            full_weights=w,
            medoids_init=res_bip.medoid_indices,
            metric=metric,
            r_w=c_res.r_w,
            epsilon_eff=c_res.epsilon_eff,
            delta=c_res.delta,
            max_iter=30,
            upgrade_to_full_x=True,
            device="cpu",
        )
        assert 0.0 < db_res.dual_lower_bound <= db_res.total_deviation + 1e-7
        if db_res.total_deviation > 0.0:
            if c_res.is_certified_coreset:
                assert db_res.dual_lower_bound >= 0.4 * db_res.total_deviation
            elif db_res.L_X is not None and metric in ("euclidean", "manhattan", "sqeuclidean"):
                assert db_res.L_X >= 0.4 * db_res.total_deviation
                assert db_res.dual_lower_bound >= (
                    c_res.r_w * db_res.L_X / (1.0 + c_res.epsilon_eff)
                ) * (1.0 - 1e-4) - 1e-9
            # Also verify certified=True achieves tight lower bound >= 0.4 * TD on small n=180
            c_cert = fk_env.coreset.build_boosted_sensitivity_coreset(
                X,
                k=k,
                metric=metric,
                epsilon=0.1,
                delta=0.05,
                rng=seed,
                weights=w,
                device="cpu",
                certified=True,
            )
            db_cert = fk_env.oracles.dual_bridge_escape_and_bound(
                X,
                coreset_indices=c_cert.indices,
                coreset_weights=c_cert.weights,
                full_weights=w,
                medoids_init=res_bip.medoid_indices,
                metric=metric,
                r_w=c_cert.r_w,
                epsilon_eff=c_cert.epsilon_eff,
                delta=c_cert.delta,
                max_iter=30,
                upgrade_to_full_x=True,
                device="cpu",
            )
            assert db_cert.dual_lower_bound >= 0.4 * db_cert.total_deviation
        assert np.isclose(
            db_res.duality_gap,
            max(0.0, db_res.total_deviation - db_res.dual_lower_bound),
            rtol=1e-9,
            atol=1e-9,
        )
        assert db_res.certificate_pool in {"X", "W"}
        assert db_res.total_deviation <= td_bip + 1e-8
        if db_res.escaped:
            assert db_res.total_deviation < td_bip

        # Also check upgrade_to_full_x=False when m < n -> pool == "W"
        if len(c_res.indices) < n:
            db_w = fk_env.oracles.dual_bridge_escape_and_bound(
                X,
                coreset_indices=c_res.indices,
                coreset_weights=c_res.weights,
                full_weights=w,
                medoids_init=res_bip.medoid_indices,
                metric=metric,
                r_w=c_res.r_w,
                epsilon_eff=c_res.epsilon_eff,
                delta=c_res.delta,
                max_iter=20,
                upgrade_to_full_x=False,
                device="cpu",
            )
            assert db_w.certificate_pool == "W"
            assert 0.0 < db_w.dual_lower_bound <= db_w.total_deviation + 1e-7

        # Stage C: Cluster Snapping (with monotone guard as in router.py)
        _, labels_db = ou.oracle_total_deviation(
            X, db_res.medoid_indices, metric=metric, sample_weight=w
        )
        m_snap = fk_env.snapping.snap_clusters_to_medoids(
            X, labels_db, db_res.medoid_indices, metric=metric, top_r=8, weights=w, device="cpu"
        )
        td_snap, _ = ou.oracle_total_deviation(X, m_snap, metric=metric, sample_weight=w)
        m_stage_c = m_snap if td_snap <= db_res.total_deviation else db_res.medoid_indices
        td_stage_c = min(td_snap, db_res.total_deviation)

        # Stage D: CV-Bandit++ Swap
        res_bandit = fk_env.bandit.cv_bandit_swap(
            X,
            m_stage_c,
            metric=metric,
            delta=1e-3,
            max_iters=3,
            tie_budget=500,
            weights=w,
            rng=seed,
            device="cpu",
        )
        td_bandit = verify_medoid_result(res_bandit, X, k=k, metric=metric, sample_weight=w)
        assert td_bandit <= td_stage_c + 1e-8

    # 2. Small-n (n=32, k=4) HiGHS ILP bound check on DualBridgeResult & m == n pool == "X"
    for idx, metric in enumerate(("euclidean", "sqeuclidean")):
        X_sm, _ = ou.make_gaussian_blobs(n=32, k=4, d=4, spread=0.8, separation=5.0, seed=3650 + idx)
        D_sm = ou.oracle_pairwise_distances(X_sm, metric=metric)
        _, ilp_opt = ou.oracle_exact_ilp(D_sm, k=4)
        w_sm = np.ones(32, dtype=np.float64)

        c_sm = fk_env.coreset.build_boosted_sensitivity_coreset(
            X_sm, k=4, metric=metric, epsilon=0.5, delta=0.05, rng=3650 + idx, device="cpu"
        )
        init_sm = np.array([0, 8, 16, 24], dtype=np.int64)
        db_sm = fk_env.oracles.dual_bridge_escape_and_bound(
            X_sm,
            coreset_indices=c_sm.indices,
            coreset_weights=c_sm.weights,
            full_weights=w_sm,
            medoids_init=init_sm,
            metric=metric,
            r_w=c_sm.r_w,
            epsilon_eff=c_sm.epsilon_eff,
            delta=c_sm.delta,
            max_iter=30,
            upgrade_to_full_x=True,
            device="cpu",
        )
        assert 0.0 < db_sm.dual_lower_bound <= ilp_opt + 1e-6
        if ilp_opt > 0.0:
            min_ratio = 0.35 if metric == "euclidean" else 0.1
            if c_sm.is_certified_coreset:
                assert db_sm.dual_lower_bound >= min_ratio * ilp_opt
            elif db_sm.L_X is not None:
                p_exp = 2 if metric == "sqeuclidean" else 1
                expected_lb = max(
                    0.0,
                    c_sm.r_w * db_sm.L_W / ((1 << p_exp) * (1.0 + c_sm.epsilon_eff)),
                    c_sm.r_w * db_sm.L_X / (1.0 + c_sm.epsilon_eff),
                )
                assert db_sm.dual_lower_bound == pytest.approx(expected_lb, rel=1e-4, abs=1e-9)
            c_sm_cert = fk_env.coreset.build_boosted_sensitivity_coreset(
                X_sm,
                k=4,
                metric=metric,
                epsilon=0.5,
                delta=0.05,
                rng=3650 + idx,
                device="cpu",
                certified=True,
            )
            db_sm_cert = fk_env.oracles.dual_bridge_escape_and_bound(
                X_sm,
                coreset_indices=c_sm_cert.indices,
                coreset_weights=c_sm_cert.weights,
                full_weights=w_sm,
                medoids_init=init_sm,
                metric=metric,
                r_w=c_sm_cert.r_w,
                epsilon_eff=c_sm_cert.epsilon_eff,
                delta=c_sm_cert.delta,
                max_iter=30,
                upgrade_to_full_x=True,
                device="cpu",
            )
            assert 0.0 < db_sm_cert.dual_lower_bound <= ilp_opt + 1e-6
            assert db_sm_cert.dual_lower_bound >= min_ratio * ilp_opt

        # m == n case -> certificate_pool == "X"
        db_full = fk_env.oracles.dual_bridge_escape_and_bound(
            X_sm,
            coreset_indices=np.arange(32, dtype=np.int64),
            coreset_weights=w_sm,
            full_weights=w_sm,
            medoids_init=init_sm,
            metric=metric,
            r_w=1.0,
            epsilon_eff=0.05,
            delta=0.05,
            max_iter=30,
            upgrade_to_full_x=False,
            device="cpu",
        )
        assert db_full.certificate_pool == "X"
        assert 0.0 < db_full.dual_lower_bound <= ilp_opt + 1e-6
        if ilp_opt > 0.0:
            assert db_full.dual_lower_bound >= 0.8 * ilp_opt

    # 3. Forced Regime 2 via GeoBanditMedoids
    cfg_r2 = fk_env.types.RegimeConfig(regime1_max_n=40)
    for idx, metric in enumerate(("euclidean", "cosine")):
        X_r2 = _make_dataset_for_metric(metric=metric, n=120, k=5, d=6, seed=3680 + idx)
        est = fk_env.GeoBanditMedoids(
            n_clusters=5, metric=metric, epsilon=0.1, config=cfg_r2, random_state=42, device="cpu"
        ).fit(X_r2)
        verify_medoid_result(est.result_, X_r2, k=5, metric=metric)
        assert est.result_.regime_used.startswith("regime2_")
        diag = est.result_.diagnostics
        for key in (
            "dual_lower_bound",
            "duality_gap",
            "effective_epsilon",
            "rescaling_factor_rw",
            "certificate_delta",
            "certificate_pool",
            "escaped",
            "coreset_size",
        ):
            assert key in diag
        assert 0.0 < diag["dual_lower_bound"] <= est.inertia_ + 1e-7
        if est.inertia_ > 0.0:
            if diag.get("is_certified_coreset", False):
                assert diag["dual_lower_bound"] >= 0.35 * est.inertia_
            else:
                assert diag["effective_epsilon"] > 1.0
                est_cert = fk_env.GeoBanditMedoids(
                    n_clusters=5,
                    metric=metric,
                    epsilon=0.1,
                    config=cfg_r2,
                    certified=True,
                    random_state=42,
                    device="cpu",
                ).fit(X_r2)
                min_r = 0.35 if metric == "euclidean" else 0.15
                assert (
                    est_cert.result_.diagnostics["dual_lower_bound"]
                    >= min_r * est_cert.inertia_
                )
        assert diag["duality_gap"] >= 0.0
        assert diag["rescaling_factor_rw"] > 0.0


@pytest.mark.tier3
def test_v2_t3_07_theorem8_highk_monotone_and_r2_cosine_sqeuclidean_snap(
    fk_env, verify_medoid_result
):
    # 1. Mixed zero-norm + antipodal cosine cluster where W_{j,0} > <v_bar, x_hat_{c+}>
    # Cluster 0 (rows 0..9 in dims 0..1): 5 zero rows, 2*(+e0), 2*(-e0), 1*(0.1, 1.0)
    # W_{0,0} = 5.0 > ||v_bar|| = 1.0 => optimal 1-medoid is zero row (cost=5.0 vs nonzero cost=9.0)
    c0 = np.zeros((10, 6), dtype=np.float64)
    c0[5:7, 0] = 1.0
    c0[7:9, 0] = -1.0
    c0[9, 0] = 0.1
    c0[9, 1] = 1.0

    # Clusters 1..5 (15 points each in orthogonal dimensions 2..5) so merging any two costs ~15.0 >> 5.0
    rng = np.random.default_rng(3701)
    other_anchors = [
        np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, -1.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, -1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
    ]
    other_clusters = [a + rng.normal(0.0, 0.02, size=(15, 6)) for a in other_anchors]
    X_mix = np.vstack([c0] + other_clusters)

    # Verify snap_clusters_to_medoids starting from nonzero decoy index 9 in Cluster 0
    labels_true = np.concatenate(
        [np.zeros(10, dtype=np.int64)]
        + [np.full(15, c + 1, dtype=np.int64) for c in range(5)]
    )
    decoy_meds = np.array([9, 10, 25, 40, 55, 70], dtype=np.int64)
    snapped_cos = fk_env.snapping.snap_clusters_to_medoids(
        X_mix, labels_true, decoy_meds, metric="cosine", top_r=2, device="cpu"
    )
    assert snapped_cos[0] in {0, 1, 2, 3, 4}
    D_c0 = ou.oracle_pairwise_distances(c0, metric="cosine")
    _, opt_c0_cost = ou.oracle_exact_1medoid(D_c0)
    snapped_c0_cost = float(np.sum(D_c0[:, snapped_cos[0]]))
    assert np.isclose(snapped_c0_cost, opt_c0_cost, rtol=1e-12, atol=1e-12)
    assert np.isclose(opt_c0_cost, 5.0, rtol=1e-12, atol=1e-12)

    # Verify high_k_medoids also selects a zero-norm representative for Cluster 0
    res_hk_cos = fk_env.high_k.high_k_medoids(
        X_mix, k=6, metric="cosine", knn_k=10, rng=3701, device="cpu"
    )
    verify_medoid_result(res_hk_cos, X_mix, k=6, metric="cosine")
    assert any(m in {0, 1, 2, 3, 4} for m in res_hk_cos.medoid_indices.tolist())

    # 2. sqeuclidean exact r=1 cluster snap optimality
    X_sq, y_sq = _make_separated_clusters(
        n_per=16, k=4, d=4, center_step=10.0, max_radius=0.8, seed=3710
    )
    bad_meds = np.array([0, 16, 32, 48], dtype=np.int64)
    snapped_sq = fk_env.snapping.snap_clusters_to_medoids(
        X_sq, y_sq, bad_meds, metric="sqeuclidean", top_r=1, device="cpu"
    )
    for c in range(4):
        members = np.where(y_sq == c)[0]
        D_c = ou.oracle_pairwise_distances(X_sq[members], metric="sqeuclidean")
        _, opt_c = ou.oracle_exact_1medoid(D_c)
        got_c = float(
            np.sum(
                ou.oracle_pairwise_distances(
                    X_sq[members], X_sq[snapped_sq[c] : snapped_sq[c] + 1], metric="sqeuclidean"
                )
            )
        )
        assert np.isclose(got_c, opt_c, rtol=1e-10, atol=1e-10)

    # 3. high_k_medoids Split-Merge certificate diagnostics across all 5 feature metrics + A3 precomputed
    cases = [(m, None) for m in FEATURE_5_METRICS] + [("precomputed", False)]
    for idx, (metric, is_metric_flag) in enumerate(cases):
        seed = 3720 + idx
        data = _make_dataset_for_metric(
            metric=metric, n=96, k=16, d=5, seed=seed, is_metric=is_metric_flag
        )
        w = _make_pareto_with_zeros_weights(n=96, min_positive=24, seed=seed + 5)
        res_hk = fk_env.high_k.high_k_medoids(
            data,
            k=16,
            metric=metric,
            knn_k=16,
            weights=w,
            is_metric=is_metric_flag,
            rng=seed,
            device="cpu",
        )
        verify_medoid_result(res_hk, data, k=16, metric=metric, sample_weight=w)
        diag = res_hk.diagnostics
        for key in (
            "split_merge_min_removal_loss",
            "split_merge_max_gain_split",
            "split_merge_certificate_gap",
            "split_merge_teleports",
            "split_merge_certified",
        ):
            assert key in diag
        assert diag["split_merge_certified"] in (0.0, 1.0)
        if diag["split_merge_certified"] == 1.0:
            assert (
                diag["split_merge_max_gain_split"]
                <= diag["split_merge_min_removal_loss"] + 1e-7
            )
            assert diag["split_merge_certificate_gap"] <= 1e-7
