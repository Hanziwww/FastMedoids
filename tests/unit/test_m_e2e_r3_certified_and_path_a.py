# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit & property tests for R3 Regime 2 certified/auto contract, Bipartite TriShell, Theorem 13 Path A, and blocked sampling."""

from __future__ import annotations

import inspect
import math

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial.distance import cdist

import fastmedoid
from fast_kmedoids import GeoBanditMedoids
from fastmedoid import (
    FastMedoid,
    RegimeConfig,
    has_rust_extension,
    rust_solver_available,
)

pytestmark = pytest.mark.skipif(
    not (has_rust_extension() and rust_solver_available()),
    reason="Compiled _fastmedoid_rs extension required for R3 unit tests",
)


# ---------------------------------------------------------------------------
# Standalone NumPy / SciPy Reference Oracles & Generators
# ---------------------------------------------------------------------------


def _oracle_pairwise(X_a: np.ndarray, X_b: np.ndarray, metric: str) -> np.ndarray:
    A = np.asarray(X_a, dtype=np.float64)
    B = np.asarray(X_b, dtype=np.float64)
    if metric == "euclidean":
        return np.asarray(cdist(A, B, metric="euclidean"), dtype=np.float64)
    if metric == "sqeuclidean":
        return np.asarray(cdist(A, B, metric="sqeuclidean"), dtype=np.float64)
    if metric == "manhattan":
        return np.asarray(cdist(A, B, metric="cityblock"), dtype=np.float64)
    if metric == "chebyshev":
        return np.asarray(cdist(A, B, metric="chebyshev"), dtype=np.float64)
    if metric == "cosine":
        na = np.linalg.norm(A, axis=1)
        nb = np.linalg.norm(B, axis=1)
        za = na <= 1e-15
        zb = nb <= 1e-15
        ua = np.where(za[:, None], 0.0, A / np.where(za[:, None], 1.0, na[:, None]))
        ub = np.where(zb[:, None], 0.0, B / np.where(zb[:, None], 1.0, nb[:, None]))
        dist = np.clip(1.0 - np.clip(ua @ ub.T, -1.0, 1.0), 0.0, 2.0)
        any_z = za[:, None] | zb[None, :]
        both_z = za[:, None] & zb[None, :]
        return np.where(any_z, np.where(both_z, 0.0, 1.0), dist)
    raise ValueError(f"Unsupported metric {metric!r}")


def _oracle_td(
    X_or_D: np.ndarray,
    meds: np.ndarray,
    metric: str,
    w: np.ndarray | None = None,
    chunk_size: int = 2048,
) -> float:
    n = X_or_D.shape[0]
    w64 = np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    if metric == "precomputed":
        return float(np.sum(w64 * np.min(X_or_D[:, meds], axis=1)))
    M = X_or_D[meds]
    tot = 0.0
    for r0 in range(0, n, chunk_size):
        r1 = min(n, r0 + chunk_size)
        d_blk = _oracle_pairwise(X_or_D[r0:r1], M, metric)
        tot += float(np.sum(w64[r0:r1] * np.min(d_blk, axis=1)))
    return tot


def _oracle_bipartite_td(
    X_or_D: np.ndarray,
    clients: np.ndarray,
    client_weights: np.ndarray,
    meds: np.ndarray,
    metric: str,
) -> float:
    if metric == "precomputed":
        d_sub = X_or_D[np.ix_(clients, meds)]
    else:
        d_sub = _oracle_pairwise(X_or_D[clients], X_or_D[meds], metric)
    return float(np.dot(client_weights, np.min(d_sub, axis=1)))


def _oracle_milp_opt(D: np.ndarray, k: int, w: np.ndarray) -> float:
    n = D.shape[0]
    num_vars = n + n * n
    c = np.zeros(num_vars, dtype=np.float64)
    c[n:] = (w[:, None] * D).ravel()

    r_sum_y = np.zeros(n, dtype=np.int64)
    c_sum_y = np.arange(n, dtype=np.int64)
    v_sum_y = np.ones(n, dtype=np.float64)

    r_assign = 1 + np.repeat(np.arange(n, dtype=np.int64), n)
    c_assign = n + np.arange(n * n, dtype=np.int64)
    v_assign = np.ones(n * n, dtype=np.float64)

    link_rows = 1 + n + np.arange(n * n, dtype=np.int64)
    j_idx = np.tile(np.arange(n, dtype=np.int64), n)
    r_link = np.concatenate([link_rows, link_rows])
    c_link = np.concatenate([n + np.arange(n * n, dtype=np.int64), j_idx])
    v_link = np.concatenate([np.ones(n * n, dtype=np.float64), -np.ones(n * n, dtype=np.float64)])

    num_rows = 1 + n + n * n
    A = sparse.csc_matrix(
        (
            np.concatenate([v_sum_y, v_assign, v_link]),
            (
                np.concatenate([r_sum_y, r_assign, r_link]),
                np.concatenate([c_sum_y, c_assign, c_link]),
            ),
        ),
        shape=(num_rows, num_vars),
    )
    lb = np.empty(num_rows, dtype=np.float64)
    ub = np.empty(num_rows, dtype=np.float64)
    lb[0] = float(k)
    ub[0] = float(k)
    lb[1 : 1 + n] = 1.0
    ub[1 : 1 + n] = 1.0
    lb[1 + n :] = -np.inf
    ub[1 + n :] = 0.0
    integrality = np.zeros(num_vars, dtype=np.int64)
    integrality[:n] = 1
    res = milp(c=c, integrality=integrality, bounds=Bounds(lb=0.0, ub=1.0), constraints=LinearConstraint(A, lb, ub))
    assert res.success
    return float(res.fun)


def _make_blobs(n: int, k: int, d: int, sep: float = 8.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, sep, size=(k, d))
    assign = np.arange(n) % k
    rng.shuffle(assign)
    X = centers[assign] + rng.normal(0.0, 0.5, size=(n, d))
    return np.ascontiguousarray(X, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. R3 Two-Tier Regime 2 Contract (`BUG-S4-01`)
# ---------------------------------------------------------------------------


def test_r3_regime_config_certified_default_and_parameter_propagation() -> None:
    rs = fastmedoid._fastmedoid_rs
    cfg_default = RegimeConfig()
    assert cfg_default.certified is False
    assert isinstance(cfg_default.certified, bool)

    cfg_cert = RegimeConfig(certified=True)
    assert cfg_cert.certified is True

    X = _make_blobs(n=150, k=4, d=8, sep=6.0, seed=401)
    r2_cfg = RegimeConfig(
        regime1_max_n=50,
        high_k_min_n=1000,
        dual_bridge_max_m=256,
        bipartite_full_x_max_ops=100,
        dual_bridge_full_x_max_ops=100,
    )

    # certified=True accepted on FastMedoid, GeoBanditMedoids, solve, dual_bridge_regime2
    est_fm = FastMedoid(
        n_clusters=4, metric="euclidean", method="coreset", certified=True, config=r2_cfg, random_state=401
    ).fit(X)
    est_fk = GeoBanditMedoids(
        n_clusters=4, metric="euclidean", method="coreset", certified=True, config=r2_cfg, random_state=401
    ).fit(X)
    raw_solve = rs.solve(
        X, 4, metric="euclidean", method="coreset", certified=True, config=r2_cfg, seed=401
    )
    raw_db = rs.dual_bridge_regime2(
        X, 4, metric="euclidean", certified=True, config=r2_cfg, seed=401
    )

    D = _oracle_pairwise(X, X, "euclidean")
    opt_td = _oracle_milp_opt(D, 4, np.ones(len(X), dtype=np.float64))

    for res_meds, res_td, diag in (
        (est_fm.medoid_indices_, est_fm.inertia_, est_fm.result_.diagnostics),
        (est_fk.medoid_indices_, est_fk.inertia_, est_fk.result_.diagnostics),
        (raw_solve[0], raw_solve[2], raw_solve[7]),
        (raw_db[0], raw_db[2], raw_db[7]),
    ):
        assert len(np.unique(res_meds)) == 4
        assert res_td == pytest.approx(_oracle_td(X, res_meds, "euclidean"), rel=1e-9, abs=1e-9)
        assert diag["certified_requested"] is True
        assert diag["guarantee_tier"] == "certified"
        assert diag["budget_bounded"] is False
        assert diag["bipartite_full_x_executed"] is True
        assert diag["dual_full_x_executed"] is True
        assert diag["certificate_pool"] == "X"
        assert float(diag["dual_lower_bound"]) <= opt_td + 1e-8
        assert float(diag["dual_lower_bound"]) <= res_td + 1e-8
        assert float(diag["duality_gap"]) >= 0.0


def test_r3_bug_s4_01_auto_budget_bounded_vs_certified_override_on_n6000() -> None:
    rs = fastmedoid._fastmedoid_rs
    n, k, d = 6000, 8, 12
    X = _make_blobs(n=n, k=k, d=d, sep=9.0, seed=402)

    capped_cfg = RegimeConfig(
        regime1_max_n=1000,
        high_k_min_n=100_000,
        dual_bridge_max_m=256,
        bipartite_full_x_max_ops=1000,
        dual_bridge_full_x_max_ops=1000,
        coreset_cap=10_000,
    )

    # 1. Auto (certified=False): budget-bounded mode with honest 7 new diagnostic fields
    res_auto = rs.dual_bridge_regime2(
        X, k, metric="euclidean", epsilon=0.2, seed=402, config=capped_cfg, certified=False
    )
    meds_a, _, td_a, _, _, regime_a, _, diag_a = res_auto
    assert regime_a.startswith("regime2_")
    assert len(np.unique(meds_a)) == k
    assert td_a == pytest.approx(_oracle_td(X, meds_a, "euclidean"), rel=1e-9, abs=1e-9)

    assert diag_a["certified_requested"] is False
    assert diag_a["is_certified_coreset"] is False
    assert diag_a["guarantee_tier"] == "budget_bounded"
    assert diag_a["budget_bounded"] is True
    assert int(diag_a["coreset_sample_bound_m"]) > 0
    assert diag_a["bipartite_full_x_executed"] is False
    assert diag_a["dual_full_x_executed"] is False
    assert int(diag_a["coreset_size"]) <= 256
    assert float(diag_a["dual_lower_bound"]) <= td_a + 1e-9
    assert float(diag_a["duality_gap"]) >= 0.0

    # 2. certified=True under identical restrictive caps: overrides silent skipping
    res_cert = rs.dual_bridge_regime2(
        X, k, metric="euclidean", epsilon=0.2, seed=402, config=capped_cfg, certified=True
    )
    meds_c, _, td_c, _, _, regime_c, _, diag_c = res_cert
    assert regime_c.startswith("regime2_")
    assert len(np.unique(meds_c)) == k
    assert td_c == pytest.approx(_oracle_td(X, meds_c, "euclidean"), rel=1e-9, abs=1e-9)

    assert diag_c["certified_requested"] is True
    assert diag_c["bipartite_full_x_executed"] is True
    assert diag_c["dual_full_x_executed"] is True
    assert diag_c["certificate_pool"] == "X"
    assert diag_c["guarantee_tier"] == "certified"
    assert diag_c["budget_bounded"] is False
    assert (
        int(diag_c["coreset_size"]) >= int(diag_c["coreset_sample_bound_m"])
        or int(diag_c["coreset_size"]) == n
    )
    assert float(diag_c["dual_lower_bound"]) <= td_c + 1e-9
    assert float(diag_c["duality_gap"]) >= 0.0


# ---------------------------------------------------------------------------
# 2. Bipartite TriShell (`BUG-S3-03`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev", "sqeuclidean", "cosine"])
def test_r3_bug_s3_03_bipartite_trishell_parity_and_eval_reduction(metric: str) -> None:
    rs = fastmedoid._fastmedoid_rs
    n, k, d = 600, 8, 6
    X = _make_blobs(n=n, k=k, d=d, sep=12.0, seed=3030)
    if metric == "cosine":
        # Distinct angular clusters with one zero-norm row
        rng = np.random.default_rng(3030)
        dirs = np.eye(k, max(k, d + 2), dtype=np.float64)
        X = dirs[np.arange(n) % k] + rng.normal(0.0, 0.04, size=(n, max(k, d + 2)))
        X[0] = 0.0

    clients = np.arange(0, n, 3, dtype=np.int64)  # m = 200 clients
    w_core = np.linspace(0.5, 2.5, len(clients), dtype=np.float64)

    res_ts = rs.bipartite_pam(
        X,
        clients,
        w_core,
        k=k,
        metric=metric,
        init="pam_w",
        seed=3030,
        ablation={"use_trishell": True},
    )
    res_unp = rs.bipartite_pam(
        X,
        clients,
        w_core,
        k=k,
        metric=metric,
        init="pam_w",
        seed=3030,
        ablation={"use_trishell": False},
    )

    td_ts_oracle = _oracle_bipartite_td(X, clients, w_core, res_ts[0], metric)
    td_unp_oracle = _oracle_bipartite_td(X, clients, w_core, res_unp[0], metric)
    assert res_ts[2] == pytest.approx(td_ts_oracle, rel=1e-10, abs=1e-10)
    assert res_unp[2] == pytest.approx(td_unp_oracle, rel=1e-10, abs=1e-10)
    assert res_ts[2] == pytest.approx(res_unp[2], rel=1e-10, abs=1e-10)
    assert res_ts[4] < res_unp[4], (
        f"Expected TriShell bipartite_pam evals ({res_ts[4]}) < unpruned ({res_unp[4]}) for {metric}"
    )

    # Also verify Python wrapper if use_trishell kwarg is exposed
    sig = inspect.signature(fastmedoid.bipartite_pam)
    if "use_trishell" in sig.parameters:
        py_ts = fastmedoid.bipartite_pam(
            X, clients, w_core, k=k, metric=metric, init="pam_w", random_state=3030, use_trishell=True
        )
        assert py_ts.total_deviation == pytest.approx(res_ts[2], rel=1e-10, abs=1e-10)


def test_r3_bug_s3_03_bipartite_trishell_a3_safe_bypass() -> None:
    rs = fastmedoid._fastmedoid_rs
    X = _make_blobs(n=120, k=4, d=5, sep=6.0, seed=3031)
    clients = np.arange(0, 120, 2, dtype=np.int64)
    w_core = np.ones(len(clients), dtype=np.float64)

    # Feature metric with explicit is_metric=False (A3)
    res_a3 = rs.bipartite_pam(
        X,
        clients,
        w_core,
        k=4,
        metric="euclidean",
        init="pam_w",
        is_metric=False,
        seed=3031,
        ablation={"use_trishell": True},
    )
    assert len(np.unique(res_a3[0])) == 4
    assert res_a3[2] == pytest.approx(_oracle_bipartite_td(X, clients, w_core, res_a3[0], "euclidean"), rel=1e-10)

    # Non-metric precomputed matrix (violates triangle inequality)
    D_bad = _oracle_pairwise(X, X, "euclidean")
    D_bad[0, 2] = 200.0
    D_bad[2, 0] = 200.0
    res_pre_a3 = rs.bipartite_pam(
        D_bad,
        clients,
        w_core,
        k=4,
        metric="precomputed",
        init="lab",
        is_metric=False,
        seed=3031,
        ablation={"use_trishell": True},
    )
    assert len(np.unique(res_pre_a3[0])) == 4
    assert res_pre_a3[2] == pytest.approx(
        _oracle_bipartite_td(D_bad, clients, w_core, res_pre_a3[0], "precomputed"), rel=1e-10
    )


# ---------------------------------------------------------------------------
# 3. Theorem 13 Path A Sublinear Seeding (`BUG-S4-02`)
# ---------------------------------------------------------------------------


def test_r3_bug_s4_02_theorem13_path_a_sublinear_seeding_large_n() -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(4201)
    n, k, d = 12_000, 10, 8
    n_out = 12  # 0.1% planted distant cluster
    X_main = _make_blobs(n=n - n_out, k=k - 1, d=d, sep=10.0, seed=4201)
    out_center = np.zeros((1, d), dtype=np.float64)
    out_center[0, 0] = 500.0
    X_out = out_center + rng.normal(0.0, 0.2, size=(n_out, d))
    X = np.ascontiguousarray(np.vstack([X_main, X_out]), dtype=np.float64)

    w = (rng.pareto(a=1.8, size=n) + 0.1).astype(np.float64)
    w[:100] = 0.0
    w[-n_out:] = np.maximum(w[-n_out:], 5.0)

    delta = 0.05
    r_trials = max(1, int(math.ceil(math.log2(2.0 / delta))))  # 6 trials for full-X Path B

    co_res = rs.build_boosted_sensitivity_coreset(
        X, k=k, metric="euclidean", epsilon=0.1, delta=delta, sample_weight=w, seed=4201
    )
    seed_centers = np.asarray(co_res["seed_centers"], dtype=np.int64)
    assert seed_centers.shape == (k,)
    assert len(np.unique(seed_centers)) == k
    assert np.all((seed_centers >= 0) & (seed_centers < n))
    assert np.all(w[seed_centers] > 0.0)

    # Distant 0.1% cluster must be captured by Path A seeding
    assert np.any(seed_centers >= n - n_out), "Path A seeding failed to capture planted 0.1% distant cluster"
    assert float(co_res["seed_cost"]) == pytest.approx(_oracle_td(X, seed_centers, "euclidean", w=w), rel=1e-9)

    # Strictly sublinear distance evaluations relative to multi-trial full-X Path B (r_trials * n * k)
    path_a_evals = int(co_res["n_distance_evals"])
    full_path_b_ops = r_trials * n * k
    assert path_a_evals < full_path_b_ops, (
        f"Expected Path A evals ({path_a_evals}) < multi-trial full-X Path B ({full_path_b_ops})"
    )

    # Also verify full Regime 2 pipeline on this workload captures the distant cluster cleanly
    est = FastMedoid(
        n_clusters=k,
        metric="euclidean",
        method="coreset",
        epsilon=0.1,
        backend="rust",
        random_state=4201,
    ).fit(X, sample_weight=w)
    assert len(np.unique(est.medoid_indices_)) == k
    assert np.any(est.medoid_indices_ >= n - n_out)
    assert est.inertia_ == pytest.approx(_oracle_td(X, est.medoid_indices_, "euclidean", w=w), rel=1e-9)


# ---------------------------------------------------------------------------
# 4. Blocked Weighted Sampling (`BUG-S2-02`)
# ---------------------------------------------------------------------------


def test_r3_bug_s2_02_blocked_weighted_sampling_pareto_and_zero_blocks() -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(20202)
    n, k, d = 3500, 8, 6  # 3500 / 128 = 27.34 -> >24 blocks of 128
    X = _make_blobs(n=n, k=k, d=d, sep=8.0, seed=20202)

    w = (rng.pareto(a=1.15, size=n) + 1e-4).astype(np.float64)
    # Zero out every 3rd point AND entire blocks of 128 (blocks 2 and 19)
    w[::3] = 0.0
    w[2 * 128 : 3 * 128] = 0.0
    w[19 * 128 : 20 * 128] = 0.0
    # Plant a super-heavy point in block 25 (>24th block)
    heavy_idx = 25 * 128 + 17
    w[heavy_idx] = 1e6

    # 1. build_boosted_sensitivity_coreset determinism & valid non-zero weight selection
    co_a = rs.build_boosted_sensitivity_coreset(
        X, k=k, metric="euclidean", epsilon=0.1, sample_weight=w, coreset_cap=512, seed=99
    )
    co_b = rs.build_boosted_sensitivity_coreset(
        X, k=k, metric="euclidean", epsilon=0.1, sample_weight=w, coreset_cap=512, seed=99
    )
    idx_a = np.asarray(co_a["indices"], dtype=np.int64)
    idx_b = np.asarray(co_b["indices"], dtype=np.int64)
    w_a = np.asarray(co_a["weights"], dtype=np.float64)
    w_b = np.asarray(co_b["weights"], dtype=np.float64)

    assert np.array_equal(idx_a, idx_b)
    assert np.allclose(w_a, w_b, rtol=0.0, atol=0.0)
    assert np.all(w[idx_a] > 0.0)
    assert float(np.sum(w_a)) == pytest.approx(float(np.sum(w)), rel=1e-10, abs=1e-8)

    # Planted block-25 super-heavy point should consistently be selected across seeds
    for s in (99, 100, 101):
        co_s = rs.build_boosted_sensitivity_coreset(
            X, k=k, metric="euclidean", epsilon=0.1, sample_weight=w, coreset_cap=512, seed=s
        )
        assert heavy_idx in set(np.asarray(co_s["indices"], dtype=np.int64).tolist())

    # 2. cv_bandit_swap determinism & convergence across >24 blocks of 128
    pos_indices = np.where(w > 0.0)[0]
    poor_init = pos_indices[:k].astype(np.int64)
    init_td = _oracle_td(X, poor_init, "euclidean", w=w)

    cv_a = rs.cv_bandit_swap(
        X, poor_init, metric="euclidean", sample_weight=w, max_iters=3, tie_budget=300, seed=77
    )
    cv_b = rs.cv_bandit_swap(
        X, poor_init, metric="euclidean", sample_weight=w, max_iters=3, tie_budget=300, seed=77
    )
    assert np.array_equal(cv_a[0], cv_b[0])
    assert cv_a[2] == pytest.approx(cv_b[2], rel=1e-12, abs=1e-12)
    assert cv_a[2] == pytest.approx(_oracle_td(X, cv_a[0], "euclidean", w=w), rel=1e-9, abs=1e-9)
    assert cv_a[2] < init_td
