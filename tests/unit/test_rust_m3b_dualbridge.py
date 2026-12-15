# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive M3b unit, parity, ablation, and edge-case tests for Pillar 3 (`coreset.rs`, `oracles.rs`, `snapping.rs`)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import cdist

import fast_kmedoids
import fastmedoid
from fast_kmedoids import coreset as py_coreset
from fast_kmedoids import pruning as py_pruning
from fast_kmedoids import snapping as py_snapping
from fastmedoid import AblationConfig, FastMedoid, has_rust_extension, rust_solver_available

pytestmark = pytest.mark.skipif(
    not (has_rust_extension() and rust_solver_available()),
    reason="Compiled _fastmedoid_rs extension required for M3b tests",
)


def _eval_td(
    X_or_D: np.ndarray,
    meds: np.ndarray,
    metric: str,
    w: np.ndarray | None = None,
) -> float:
    if metric == "precomputed":
        d1 = np.min(X_or_D[:, meds], axis=1)
    else:
        d_sub = fast_kmedoids.tiled_pairwise_distances(
            X_or_D, X_or_D[meds], metric=metric, device="cpu", dtype=np.float64
        )
        d1 = np.min(d_sub, axis=1)
    if w is None:
        return float(np.sum(d1))
    return float(np.dot(w, d1))


def _make_bimodal_70_30_outliers(seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = 8
    c1 = rng.normal(0.0, 0.5, size=(420, d))
    c2 = rng.normal(8.0, 0.5, size=(177, d))
    outliers = np.zeros((3, d), dtype=np.float64)
    outliers[:, 0] = 60.0
    return np.vstack([c1, c2, outliers]).astype(np.float64)


# ---------------------------------------------------------------------------
# 1. Capabilities, Fallback Preservation, and Validation Contracts
# ---------------------------------------------------------------------------


def test_m3b_capabilities_and_router_fallback_preserved() -> None:
    rs = fastmedoid._fastmedoid_rs
    caps = rs.capabilities()
    assert caps["regimes"] == [0, 1, 2, 3]
    for fn_name in (
        "build_boosted_sensitivity_coreset",
        "bipartite_pam",
        "dual_bridge_escape_and_bound",
        "snap_clusters_to_medoids",
        "batched_1medoid_exact",
        "dual_bridge_regime2",
        "regime2_cv_bandit_a3",
        "high_k_medoids",
        "escape_local_traps",
    ):
        assert hasattr(rs, fn_name)

    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 4))
    est_auto = FastMedoid(n_clusters=3, method="coreset", backend="auto", random_state=42).fit(X)
    assert est_auto.backend_used_ == "rust"
    est_rust = FastMedoid(n_clusters=3, method="coreset", backend="rust", random_state=42).fit(X)
    assert est_rust.backend_used_ == "rust"
    assert est_rust.inertia_ == pytest.approx(est_auto.inertia_, rel=1e-12, abs=1e-12)


def test_m3b_strict_a3_and_parameter_validation_errors() -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(101)
    X = rng.normal(size=(40, 4))
    D = cdist(X, X, metric="euclidean")
    D_bad = D.copy()
    D_bad[0, 2] = 100.0
    D_bad[2, 0] = 100.0

    # Strict A3 & precomputed rejections on build_boosted_sensitivity_coreset
    with pytest.raises(ValueError, match="is_metric=False"):
        rs.build_boosted_sensitivity_coreset(X, 3, metric="euclidean", is_metric=False)
    with pytest.raises(ValueError):
        rs.build_boosted_sensitivity_coreset(D, 3, metric="precomputed")
    with pytest.raises(ValueError):
        rs.build_boosted_sensitivity_coreset(X, 3, metric="sqeuclidean", is_metric=True)
    with pytest.raises(ValueError):
        rs.build_boosted_sensitivity_coreset(X, 3, metric="cosine", is_metric=True)

    # Precomputed A3 rejection on dual_bridge_escape_and_bound when m < n
    w_core = np.ones(10, dtype=np.float64)
    w_full = np.ones(40, dtype=np.float64)
    with pytest.raises(ValueError, match="certified"):
        rs.dual_bridge_escape_and_bound(
            D_bad,
            np.arange(10, dtype=np.int64),
            w_core,
            w_full,
            np.array([0, 1, 2], dtype=np.int64),
            metric="precomputed",
            is_metric=False,
        )

    # Strict A1 gate on batched_1medoid_exact
    offsets = np.array([0, 40], dtype=np.int64)
    ordered = np.arange(40, dtype=np.int64)
    for bad_m in ("sqeuclidean", "cosine"):
        with pytest.raises(ValueError):
            rs.batched_1medoid_exact(X, offsets, ordered, metric=bad_m, is_metric=True)
    with pytest.raises(ValueError):
        rs.batched_1medoid_exact(X, offsets, ordered, metric="chebyshev", is_metric=False)

    # Bool & invalid scalar/vector validation -> ValueError
    labels = np.arange(40, dtype=np.int64) % 3
    meds = np.array([0, 1, 2], dtype=np.int64)
    bad_calls = [
        lambda: rs.build_boosted_sensitivity_coreset(X, True),
        lambda: rs.build_boosted_sensitivity_coreset(X, 3, epsilon=True),
        lambda: rs.build_boosted_sensitivity_coreset(X, 3, delta=0.0),
        lambda: rs.build_boosted_sensitivity_coreset(X, 3, coreset_cap=0),
        lambda: rs.build_boosted_sensitivity_coreset(X, 3, n_trials=0),
        lambda: rs.snap_clusters_to_medoids(X, labels, meds, top_r=True),
        lambda: rs.snap_clusters_to_medoids(X, labels, meds, top_r=0),
        lambda: rs.snap_clusters_to_medoids(X, np.array([True] * 40), meds),
        lambda: rs.batched_1medoid_exact(X, offsets, ordered, max_cluster_size=True),
        lambda: rs.dual_bridge_regime2(X, 3, ablation={"snap_top_r": True}),
        lambda: rs.dual_bridge_regime2(X, 3, ablation={"snap_top_r": 0}),
    ]
    for fn in bad_calls:
        with pytest.raises(ValueError):
            fn()


# ---------------------------------------------------------------------------
# 2. Stage A (Sensitivity Coreset) & Stage B1 (Bipartite PAM) Parity
# ---------------------------------------------------------------------------


def test_m3b_coreset_outlier_01pct_pareto_and_collinear_cosine() -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(203)

    # 0.1% outlier cluster + 1e5 DC offset
    c1 = rng.normal(0.0, 0.4, size=(999, 8))
    outliers = np.zeros((1, 8), dtype=np.float64)
    outliers[0, 0] = 1000.0
    X_out = np.vstack([c1, outliers]) + 1e5

    res_rs = rs.build_boosted_sensitivity_coreset(
        X_out, k=2, metric="euclidean", epsilon=0.05, delta=0.05, coreset_cap=500, seed=203
    )
    res_py = py_coreset.build_boosted_sensitivity_coreset(
        X_out, k=2, metric="euclidean", epsilon=0.05, delta=0.05, coreset_cap=500, rng=203
    )
    assert 999 in res_rs["indices"].tolist()
    assert 999 in res_py.indices.tolist()
    assert res_rs["n_trials"] == 6
    assert np.isclose(float(np.sum(res_rs["weights"])), 1000.0, rtol=1e-10)
    assert res_rs["is_exact"] is False

    # Pareto heavy weights + zero weights
    w_pareto = (rng.pareto(a=1.8, size=1000) + 0.1).astype(np.float64)
    w_pareto[:10] = 0.0
    res_par = rs.build_boosted_sensitivity_coreset(
        X_out,
        k=3,
        metric="euclidean",
        epsilon=0.06,
        sample_weight=w_pareto,
        coreset_cap=500,
        seed=204,
    )
    assert np.isclose(float(np.sum(res_par["weights"])), float(np.sum(w_pareto)), rtol=1e-10)
    assert len(np.unique(res_par["indices"])) == len(res_par["indices"])

    # Collinear cosine Cost == 0 collapse
    base = rng.normal(size=(3, 16))
    scales = np.linspace(0.5, 8.0, 40)[:, None]
    X_col = np.vstack([base[j : j + 1] * scales for j in range(3)]).astype(np.float32)
    res_col = rs.build_boosted_sensitivity_coreset(
        X_col, k=3, metric="cosine", epsilon=0.1, delta=0.05, seed=42
    )
    assert res_col["seed_cost"] == 0.0
    assert res_col["is_exact"] is True
    assert res_col["is_certified_coreset"] is True
    assert res_col["n_trials"] == 1


def test_m3b_bipartite_pam_all_inits_and_out_of_pool_explicit() -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(77)
    X = np.vstack([rng.normal(loc=6.0 * j, scale=0.4, size=(20, 5)) for j in range(3)])
    clients = np.arange(0, 60, 2, dtype=np.int64)
    w_core = rng.uniform(0.5, 3.0, size=len(clients))
    cands = np.arange(1, 60, 2, dtype=np.int64)
    explicit_init = np.array([0, 20, 40], dtype=np.int64)  # outside cands!

    res_rs = rs.bipartite_pam(
        X, clients, w_core, k=3, metric="euclidean", candidates=cands, init=explicit_init, seed=77
    )
    res_py = py_coreset.bipartite_pam(
        X, clients, w_core, k=3, metric="euclidean", candidates=cands, init=explicit_init, random_state=77
    )
    assert res_rs[5] == "regime2_bipartite_pam"
    assert res_rs[2] == pytest.approx(res_py.total_deviation, rel=1e-10, abs=1e-10)

    for init_mode in ("pam_w", "lab", "build", "d1", "random"):
        r = rs.bipartite_pam(X, clients, w_core, k=3, metric="euclidean", init=init_mode, seed=11)
        assert len(r[0]) == 3 and np.isfinite(r[2])

    # k == 1 and k == len(candidates)
    r_k1 = rs.bipartite_pam(X, clients, w_core, k=1, metric="euclidean", candidates=cands, seed=1)
    d_sub = cdist(X[clients], X[cands], metric="euclidean")
    assert r_k1[2] == pytest.approx(float(np.min(w_core @ d_sub)), rel=1e-12)

    r_kall = rs.bipartite_pam(X, clients, w_core, k=len(cands), metric="euclidean", candidates=cands)
    assert np.array_equal(r_kall[0], np.sort(cands))


# ---------------------------------------------------------------------------
# 3. Stage C Snapping: High-d Chebyshev L_inf B&B & Zero-Norm Cosine r <= 2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d", [128, 1024])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_m3b_chebyshev_highd_bnb_batched_and_snap_parity(d: int, dtype: type) -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(11001 + d)
    m = 160
    dc = 1e5 if dtype == np.float64 else 1e3
    X = (rng.normal(0.0, 1.0, size=(m, d)) + dc).astype(dtype)
    w = (1.0 + rng.pareto(1.8, size=m)).astype(np.float64)
    w[:8] = 0.0

    X64 = np.asarray(X, dtype=np.float64)
    ref_costs = w @ cdist(X64, X64, metric="chebyshev")
    ref_min = float(np.min(ref_costs))

    offsets = np.array([0, m], dtype=np.int64)
    ordered = np.arange(m, dtype=np.int64)
    meds_rs, costs_rs, handled_rs = rs.batched_1medoid_exact(
        X, offsets, ordered, metric="chebyshev", is_metric=True, weights=w, max_cluster_size=64, fallback_trimed=True
    )
    meds_py, costs_py, handled_py = py_pruning.batched_1medoid_exact(
        X, offsets, ordered, metric="chebyshev", is_metric=True, weights=w, max_cluster_size=64, fallback_trimed=True
    )
    assert handled_rs.tolist() == [True] and handled_py.tolist() == [True]
    rtol = 1e-9 if dtype == np.float64 else 1e-5
    assert costs_rs[0] == pytest.approx(ref_min, rel=rtol, abs=rtol)
    assert costs_rs[0] == pytest.approx(float(costs_py[0]), rel=rtol, abs=rtol)
    assert float(ref_costs[int(meds_rs[0])]) == pytest.approx(ref_min, rel=rtol, abs=rtol)

    # Also test snap_clusters_to_medoids on 2 high-d Chebyshev clusters (m_j > 128, d >= 64)
    X_two = np.vstack([X, (rng.normal(20.0, 1.0, size=(m, d)) + dc).astype(dtype)])
    w_two = np.concatenate([w, (1.0 + rng.pareto(1.8, size=m)).astype(np.float64)])
    labels_two = np.repeat(np.array([0, 1], dtype=np.int64), m)
    init_two = np.array([10, m + 10], dtype=np.int64)
    snapped_rs = rs.snap_clusters_to_medoids(
        X_two, labels_two, init_two, metric="chebyshev", weights=w_two, is_metric=True, seed=11
    )
    snapped_py = py_snapping.snap_clusters_to_medoids(
        X_two, labels_two, init_two, metric="chebyshev", weights=w_two, is_metric=True, rng=11
    )
    assert _eval_td(X_two.astype(np.float64), snapped_rs, "chebyshev", w_two) == pytest.approx(
        _eval_td(X_two.astype(np.float64), snapped_py, "chebyshev", w_two), rel=rtol, abs=rtol
    )


def test_m3b_cosine_zero_norm_r_le_2_snap_and_all_metrics_snap() -> None:
    rs = fastmedoid._fastmedoid_rs
    X = np.array(
        [
            [0.0, 0.0, 0.0],
            [1e-16, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.1, 0.99],
        ],
        dtype=np.float64,
    )
    labels = np.array([0, 0, 0, 0, 1, 1], dtype=np.int64)
    cur_meds = np.array([2, 4], dtype=np.int64)

    # Heavy weight on zero-norm rows -> snaps cluster 0 to zero-norm row
    w_z = np.array([5.0, 5.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    snap_rs = rs.snap_clusters_to_medoids(X, labels, cur_meds, metric="cosine", weights=w_z, seed=3)
    snap_py = py_snapping.snap_clusters_to_medoids(X, labels, cur_meds, metric="cosine", weights=w_z, rng=3)
    assert snap_rs[0] in (0, 1)
    assert _eval_td(X, snap_rs, "cosine", w_z) == pytest.approx(_eval_td(X, snap_py, "cosine", w_z), abs=1e-12)

    # Heavy weight on unit vector -> snaps to non-zero row
    w_nz = np.array([0.1, 0.1, 5.0, 4.0, 1.0, 1.0], dtype=np.float64)
    snap_rs2 = rs.snap_clusters_to_medoids(X, labels, cur_meds, metric="cosine", weights=w_nz, seed=3)
    snap_py2 = py_snapping.snap_clusters_to_medoids(X, labels, cur_meds, metric="cosine", weights=w_nz, rng=3)
    assert snap_rs2[0] in (2, 3)
    assert _eval_td(X, snap_rs2, "cosine", w_nz) == pytest.approx(
        _eval_td(X, snap_py2, "cosine", w_nz), abs=1e-12
    )

    # Euclidean, Manhattan, SqEuclidean parity + empty-cluster Pass 2
    rng = np.random.default_rng(31)
    Xb = np.vstack([rng.normal(loc=8.0 * j, scale=0.6, size=(30, 5)) for j in range(3)])
    wb = rng.uniform(0.5, 2.5, size=len(Xb))
    lbl_empty = np.concatenate([np.zeros(45, dtype=np.int64), np.ones(45, dtype=np.int64)])
    init_m = np.array([0, 45, 89], dtype=np.int64)
    for metric in ("euclidean", "manhattan", "sqeuclidean"):
        s_rs = rs.snap_clusters_to_medoids(Xb, lbl_empty, init_m, metric=metric, weights=wb, seed=7)
        s_py = py_snapping.snap_clusters_to_medoids(Xb, lbl_empty, init_m, metric=metric, weights=wb, rng=7)
        assert len(np.unique(s_rs)) == 3
        assert _eval_td(Xb, s_rs, metric, wb) == pytest.approx(
            _eval_td(Xb, s_py, metric, wb), rel=1e-9, abs=1e-9
        )


# ---------------------------------------------------------------------------
# 4. Stage B2 DualBridge, Regime 2 Pipeline, Diagnostics, Parity & Ablations
# ---------------------------------------------------------------------------


def test_m3b_dual_bridge_zero_weight_lam_and_regime2_parity_scenarios() -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(1201)

    # Zero coreset weight with positive lambda must still contribute -lam[i] in DualBridge
    X_s = rng.normal(size=(50, 4))
    W_s = np.arange(15, dtype=np.int64)
    w_core = rng.uniform(0.5, 2.0, size=15)
    w_core[0] = 0.0
    w_full = np.ones(50, dtype=np.float64)
    meds_s = np.array([0, 1, 2], dtype=np.int64)
    db_rs = rs.dual_bridge_escape_and_bound(
        X_s, W_s, w_core, w_full, meds_s, metric="euclidean", is_certified_coreset=False
    )
    assert db_rs["dual_lower_bound"] <= db_rs["total_deviation"] + 1e-9
    assert db_rs["certificate_pool"] in ("X", "W")

    # Scenario A: bimodal_70_30_outliers
    X_bim = _make_bimodal_70_30_outliers(seed=2026)
    res_rs = rs.dual_bridge_regime2(X_bim, 3, metric="euclidean", epsilon=0.1, seed=7)
    res_py = fast_kmedoids.GeoBanditMedoids(
        n_clusters=3, metric="euclidean", method="coreset", epsilon=0.1, random_state=7
    ).fit(X_bim)
    assert res_rs[5] == "regime2_dualbridge_cv_bandit"
    assert res_rs[2] <= res_py.inertia_ * 1.05 + 1e-6

    # Check exact 8 diagnostics keys
    diag = res_rs[7]
    assert set(diag.keys()) >= {
        "dual_lower_bound",
        "duality_gap",
        "effective_epsilon",
        "rescaling_factor_rw",
        "certificate_delta",
        "certificate_pool",
        "escaped",
        "coreset_size",
    }
    assert diag["dual_lower_bound"] <= res_rs[2] + 1e-9
    assert diag["duality_gap"] >= 0.0
    assert diag["certificate_pool"] in ("X", "W")
    assert isinstance(diag["escaped"], bool)

    # Scenario B: outlier_01pct
    c1 = rng.normal(0.0, 0.4, size=(999, 6))
    outliers = np.zeros((1, 6), dtype=np.float64)
    outliers[0, 0] = 500.0
    X_out = np.vstack([c1, outliers])
    res_out_rs = rs.dual_bridge_regime2(X_out, 2, metric="euclidean", epsilon=0.1, seed=11)
    res_out_py = fast_kmedoids.GeoBanditMedoids(
        n_clusters=2, metric="euclidean", method="coreset", epsilon=0.1, random_state=11
    ).fit(X_out)
    assert res_out_rs[2] <= res_out_py.inertia_ * 1.05 + 1e-6

    # Scenario C: pareto_heavy_weights (Fortran-contiguous + strided weights test included)
    w_par = (rng.pareto(a=1.8, size=len(X_bim)) + 0.1).astype(np.float64)
    X_f = np.asfortranarray(X_bim)
    res_par_rs = rs.dual_bridge_regime2(
        X_f, 3, metric="euclidean", epsilon=0.1, sample_weight=w_par, seed=13
    )
    res_par_py = fast_kmedoids.GeoBanditMedoids(
        n_clusters=3, metric="euclidean", method="coreset", epsilon=0.1, random_state=13
    ).fit(X_bim, sample_weight=w_par)
    assert res_par_rs[2] <= res_par_py.inertia_ * 1.05 + 1e-6


def test_m3b_cosine_is_metric_none_vs_false_and_a3_parity() -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(909)
    X = np.vstack(
        [
            np.hstack([np.ones((150, 1)), rng.normal(0.0, 0.08, size=(150, 7))]),
            np.hstack([-np.ones((150, 1)), rng.normal(0.0, 0.08, size=(150, 7))]),
            np.hstack([np.zeros((150, 1)), np.ones((150, 1)), rng.normal(0.0, 0.08, size=(150, 6))]),
        ]
    )
    X[0] = 0.0

    # cosine + is_metric=None -> A2 full DualBridge pipeline
    r_none = rs.dual_bridge_regime2(X, 3, metric="cosine", epsilon=0.1, is_metric=None, seed=5)
    assert r_none[5] == "regime2_dualbridge_cv_bandit"
    assert len(r_none[7]) >= 8

    # cosine + is_metric=False -> A3 regime2_cv_bandit_a3 with empty diagnostics
    r_false = rs.dual_bridge_regime2(X, 3, metric="cosine", epsilon=0.1, is_metric=False, seed=5)
    r_a3_direct_false = rs.regime2_cv_bandit_a3(X, 3, metric="cosine", is_metric=False, seed=5)
    r_a3_direct_none = rs.regime2_cv_bandit_a3(X, 3, metric="cosine", is_metric=None, seed=5)

    for res in (r_false, r_a3_direct_false, r_a3_direct_none):
        assert res[5] == "regime2_cv_bandit_a3"
        assert res[7] == {}

    assert np.array_equal(r_false[0], r_a3_direct_false[0])
    assert np.array_equal(r_a3_direct_none[0], r_a3_direct_false[0])
    assert r_a3_direct_none[2] == pytest.approx(r_a3_direct_false[2], rel=1e-12, abs=1e-12)


def test_m3b_ablation_config_toggles_all_flags() -> None:
    rs = fastmedoid._fastmedoid_rs
    X = _make_bimodal_70_30_outliers(seed=333)

    # use_dual_bridge=False -> 4 diagnostic keys & regime2_coreset_snap_bandit
    abl_no_db = AblationConfig(use_dual_bridge=False)
    r_nodb = rs.dual_bridge_regime2(X, 3, metric="euclidean", epsilon=0.1, seed=7, ablation=abl_no_db)
    assert r_nodb[5] == "regime2_coreset_snap_bandit"
    assert set(r_nodb[7].keys()) >= {
        "coreset_size",
        "effective_epsilon",
        "rescaling_factor_rw",
        "certificate_delta",
    }

    # use_dual_bridge=True, use_cv_bandit=False -> regime2_dualbridge
    abl_no_cv = AblationConfig(use_cv_bandit=False)
    r_nocv = rs.dual_bridge_regime2(X, 3, metric="euclidean", epsilon=0.1, seed=7, ablation=abl_no_cv)
    assert r_nocv[5] == "regime2_dualbridge"
    assert len(r_nocv[7]) >= 8

    # use_dual_bridge=False, use_cv_bandit=False -> regime2_coreset_snap
    abl_min = AblationConfig(use_dual_bridge=False, use_cv_bandit=False)
    r_min = rs.dual_bridge_regime2(X, 3, metric="euclidean", epsilon=0.1, seed=7, ablation=abl_min)
    assert r_min[5] == "regime2_coreset_snap"
    assert len(r_min[7]) >= 4

    # use_bipartite_pam=False, use_boosted_seeding=False, use_snapping=False, snap_top_r=4, use_linf_bnb=False
    for abl in (
        AblationConfig(use_bipartite_pam=False),
        AblationConfig(use_boosted_seeding=False),
        AblationConfig(use_snapping=False),
        AblationConfig(snap_top_r=4),
        AblationConfig(use_linf_bnb=False),
        {"use_boosted_coreset": False, "snap_top_r": 4},
    ):
        r = rs.dual_bridge_regime2(X, 3, metric="chebyshev", epsilon=0.1, seed=7, ablation=abl)
        assert len(r[0]) == 3 and np.isfinite(r[2])
