# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive M3c tests for Pillar 4 (SplitMerge-HighK & 2-Swap Trap Escape),
unified Regimes 0-3 Rust routing, AblationConfig toggles, M2 PyO3 bool validation,
and f32_centered max_iters=0 TD parity.
"""

from __future__ import annotations

import numpy as np
import pytest

import fast_kmedoids
import fastmedoid
from fastmedoid import AblationConfig, FastMedoid, GeoBanditMedoids, RegimeConfig


def _make_blobs(n: int, k: int, d: int, sep: float = 6.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, sep, size=(k, d))
    labels = np.arange(n) % k
    X = centers[labels] + rng.normal(0.0, 0.5, size=(n, d))
    return np.ascontiguousarray(X, dtype=np.float64)


def _make_arya_1swap_trap(n: int = 310, k: int = 10, d: int = 2, seed: int = 805) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts: list[np.ndarray] = []
    # Well-separated clusters with one split-merge trap (one heavy distant cluster + two close subclusters)
    per_c = max(2, (n - 40) // max(1, k - 1))
    for i in range(k - 2):
        center = np.zeros(d, dtype=np.float64)
        center[0] = i * 25.0
        parts.append(center + rng.normal(0.0, 0.35, size=(per_c, d)))
    # Two close subclusters near x = 300
    c_a = np.zeros(d, dtype=np.float64)
    c_a[0] = 300.0
    c_b = np.zeros(d, dtype=np.float64)
    c_b[0] = 306.0
    parts.append(c_a + rng.normal(0.0, 0.25, size=(20, d)))
    parts.append(c_b + rng.normal(0.0, 0.25, size=(20, d)))
    # One wide twin-lobe cluster near x = 600
    rem = n - sum(len(p) for p in parts)
    half = rem // 2
    l1 = np.zeros(d, dtype=np.float64)
    l1[0] = 600.0
    l2 = np.zeros(d, dtype=np.float64)
    l2[0] = 630.0
    parts.append(l1 + rng.normal(0.0, 0.25, size=(half, d)))
    parts.append(l2 + rng.normal(0.0, 0.25, size=(rem - half, d)))
    return np.ascontiguousarray(np.vstack(parts), dtype=np.float64)


def _make_symmetric_ring_manifold(n: int = 360, d: int = 6, seed: int = 77) -> np.ndarray:
    rng = np.random.default_rng(seed)
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    X = np.zeros((n, d), dtype=np.float64)
    X[:, 0] = 10.0 * np.cos(theta)
    X[:, 1] = 10.0 * np.sin(theta)
    X[:, 2:] = rng.normal(0.0, 0.05, size=(n, d - 2))
    return np.ascontiguousarray(X, dtype=np.float64)


def _make_outlier_01pct(n: int = 1000, d: int = 8, seed: int = 88) -> np.ndarray:
    X = _make_blobs(n - 1, k=5, d=d, sep=5.0, seed=seed)
    outlier = np.zeros((1, d), dtype=np.float64)
    outlier[0, 0] = 500.0
    return np.ascontiguousarray(np.vstack([X, outlier]), dtype=np.float64)


def _make_bimodal_70_30_outliers(seed: int = 99) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = 8
    c1 = rng.normal(0.0, 0.5, size=(420, d))
    c2 = rng.normal(12.0, 0.5, size=(177, d))
    outliers = np.zeros((3, d), dtype=np.float64)
    outliers[:, 0] = 80.0
    return np.ascontiguousarray(np.vstack([c1, c2, outliers]), dtype=np.float64)


def _exact_td(X: np.ndarray, meds: np.ndarray, metric: str, w: np.ndarray | None = None) -> float:
    D = fast_kmedoids.tiled_pairwise_distances(X, X, metric=metric, device="cpu", dtype=np.float64)
    d1 = np.min(D[:, meds], axis=1)
    return float(np.sum(d1)) if w is None else float(np.dot(w, d1))


# ---------------------------------------------------------------------------
# 1. Pillar 4 Rust vs Python Parity & Regimes 0-3 Unified Routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "manhattan", "cosine", "chebyshev"])
def test_m3c_high_k_medoids_rust_vs_python_all_metrics(metric: str) -> None:
    rs = fastmedoid._fastmedoid_rs
    X = _make_blobs(n=600, k=25, d=8, sep=8.0, seed=801)
    if metric == "cosine":
        X[0] = 0.0

    res_rs = rs.high_k_medoids(X, 25, metric=metric, random_state=801)
    res_py = fast_kmedoids.high_k_medoids(X, 25, metric=metric, random_state=801)

    meds_rs, labels_rs, td_rs, _, _, regime_rs, conv_rs, diag_rs = res_rs
    assert regime_rs == "regime3_high_k"
    assert conv_rs is True
    assert meds_rs.shape == (25,) and len(np.unique(meds_rs)) == 25
    assert labels_rs.shape == (600,)
    assert td_rs == pytest.approx(_exact_td(X, meds_rs, metric), rel=1e-9, abs=1e-9)
    assert td_rs <= 1.03 * float(res_py.total_deviation) + 1e-6

    for key in (
        "split_merge_min_removal_loss",
        "split_merge_max_gain_split",
        "split_merge_certificate_gap",
        "split_merge_teleports",
        "split_merge_certified",
    ):
        assert key in diag_rs


def test_m3c_fastmedoid_unified_regimes_0_to_3_rust_and_auto() -> None:
    # Regime 0 (k=1, k=n-1, k=n, duplicates)
    X0 = _make_blobs(n=50, k=4, d=5, seed=10)
    for k_edge in (1, 49, 50):
        est = FastMedoid(n_clusters=k_edge, backend="auto", random_state=10).fit(X0)
        assert est.backend_used_ == "rust"
        assert est.result_.regime_used.startswith("regime0_")

    X_dup = np.repeat(X0[:3], 10, axis=0)
    est_dup = FastMedoid(n_clusters=5, backend="rust", random_state=10).fit(X_dup)
    assert est_dup.result_.regime_used == "regime0_duplicates"
    assert est_dup.inertia_ == pytest.approx(0.0, abs=1e-12)

    # Regime 1
    X1 = _make_blobs(n=180, k=5, d=6, seed=20)
    est_r1 = FastMedoid(n_clusters=5, backend="auto", random_state=20).fit(X1)
    assert est_r1.backend_used_ == "rust"
    assert "regime1_" in est_r1.result_.regime_used

    # Regime 2 (high-d trigger)
    X2 = _make_blobs(n=400, k=5, d=40, seed=30)
    cfg2 = RegimeConfig(regime1_high_d_threshold=32, regime1_high_d_max_n=300)
    est_r2 = FastMedoid(n_clusters=5, backend="rust", config=cfg2, random_state=30).fit(X2)
    ref_r2 = GeoBanditMedoids(n_clusters=5, config=cfg2, random_state=30).fit(X2)
    assert est_r2.backend_used_ == "rust"
    assert est_r2.result_.regime_used == "regime2_dualbridge_cv_bandit"
    assert est_r2.inertia_ <= 1.03 * ref_r2.inertia_ + 1e-6

    # Regime 3 (sqrt(n) trigger)
    X3 = _make_blobs(n=600, k=25, d=8, seed=40)
    est_r3 = FastMedoid(n_clusters=25, backend="auto", random_state=40).fit(X3)
    ref_r3 = GeoBanditMedoids(n_clusters=25, random_state=40).fit(X3)
    assert est_r3.backend_used_ == "rust"
    assert est_r3.result_.regime_used == "regime3_high_k"
    assert est_r3.inertia_ <= 1.03 * ref_r3.inertia_ + 1e-6


# ---------------------------------------------------------------------------
# 2. Stress Scenarios & A2/A3/Precomputed Contracts
# ---------------------------------------------------------------------------


def test_m3c_stress_arya_trap_ring_outliers_highd_chebyshev() -> None:
    rs = fastmedoid._fastmedoid_rs

    # (a) Arya 1-swap trap: Regime 1 hook & standalone escape_local_traps
    X_trap = _make_arya_1swap_trap(n=310, k=10, d=2, seed=805)
    est_trap = FastMedoid(n_clusters=10, metric="euclidean", backend="rust", random_state=805).fit(
        X_trap
    )
    D_trap = fast_kmedoids.tiled_pairwise_distances(X_trap, X_trap, metric="euclidean", device="cpu")
    ref_pam = fast_kmedoids.classic_pam(D_trap, k=10, metric="precomputed")
    assert est_trap.inertia_ <= float(ref_pam.total_deviation) + 1e-6

    # Standalone escape_local_traps rescues 2 medoids placed in the same cluster
    bad_meds = np.array([0, 1, 35, 70, 105, 140, 175, 210, 270, 290], dtype=np.int64)
    td_before = _exact_td(X_trap, bad_meds, "euclidean")
    esc = rs.escape_local_traps(X_trap, bad_meds, metric="euclidean", random_state=805)
    assert esc[5] == "regime3_trap_escape"
    assert esc[2] < td_before - 1.0

    # (b) Symmetric ring manifold (Regime 1 & Regime 3)
    X_ring = _make_symmetric_ring_manifold(n=550, d=6, seed=77)
    est_ring = FastMedoid(n_clusters=24, metric="euclidean", backend="rust", random_state=77).fit(
        X_ring
    )
    assert est_ring.result_.regime_used == "regime3_high_k"
    assert est_ring.inertia_ == pytest.approx(
        _exact_td(X_ring, est_ring.medoid_indices_, "euclidean"), rel=1e-9, abs=1e-9
    )

    # (c) 0.1% outlier & bimodal 70/30 outlier stress tests
    X_out = _make_outlier_01pct(n=700, d=8, seed=88)
    est_out = FastMedoid(n_clusters=27, metric="euclidean", backend="rust", random_state=88).fit(
        X_out
    )
    assert est_out.result_.regime_used == "regime3_high_k"
    assert est_out.inertia_ == pytest.approx(
        _exact_td(X_out, est_out.medoid_indices_, "euclidean"), rel=1e-9, abs=1e-9
    )

    X_bi = _make_bimodal_70_30_outliers(seed=99)
    est_bi = FastMedoid(
        n_clusters=25, metric="euclidean", backend="rust", random_state=99
    ).fit(X_bi)
    assert est_bi.result_.regime_used == "regime3_high_k"
    assert est_bi.inertia_ == pytest.approx(
        _exact_td(X_bi, est_bi.medoid_indices_, "euclidean"), rel=1e-9, abs=1e-9
    )

    # (d) High-d Chebyshev (d >= 128) in Regime 2 & Regime 3
    X_cheb = _make_blobs(n=600, k=10, d=128, sep=3.0, seed=128)
    cfg_cheb = RegimeConfig(regime1_high_d_threshold=32, regime1_high_d_max_n=300)
    est_cheb2 = FastMedoid(
        n_clusters=10, metric="chebyshev", backend="rust", config=cfg_cheb, random_state=128
    ).fit(X_cheb)
    assert est_cheb2.result_.regime_used == "regime2_dualbridge_cv_bandit"
    assert est_cheb2.inertia_ == pytest.approx(
        _exact_td(X_cheb, est_cheb2.medoid_indices_, "chebyshev"), rel=1e-9, abs=1e-9
    )

    est_cheb3 = FastMedoid(
        n_clusters=25, metric="chebyshev", backend="rust", random_state=128
    ).fit(X_cheb)
    assert est_cheb3.result_.regime_used == "regime3_high_k"
    assert est_cheb3.inertia_ == pytest.approx(
        _exact_td(X_cheb, est_cheb3.medoid_indices_, "chebyshev"), rel=1e-9, abs=1e-9
    )


def test_m3c_cosine_zero_norm_and_coreset_precomputed_vs_a3_routing() -> None:
    X = _make_blobs(n=140, k=4, d=6, seed=55)
    X[0] = 0.0
    X[1] = 1e-16

    # cosine is_metric=None -> A2 DualBridge; is_metric=False -> A3 CV-Bandit
    est_cos_a2 = FastMedoid(
        n_clusters=4, metric="cosine", method="coreset", is_metric=None, backend="rust", random_state=55
    ).fit(X)
    assert est_cos_a2.result_.regime_used == "regime2_dualbridge_cv_bandit"
    assert "dual_lower_bound" in est_cos_a2.result_.diagnostics

    est_cos_a3 = FastMedoid(
        n_clusters=4, metric="cosine", method="coreset", is_metric=False, backend="rust", random_state=55
    ).fit(X)
    assert est_cos_a3.result_.regime_used == "regime2_cv_bandit_a3"
    assert est_cos_a3.result_.diagnostics == {}

    # Euclidean method="coreset", is_metric=False MUST NOT raise ValueError; routes to regime2_cv_bandit_a3
    est_euc_a3 = FastMedoid(
        n_clusters=4, metric="euclidean", method="coreset", is_metric=False, backend="rust", random_state=55
    ).fit(X)
    assert est_euc_a3.result_.regime_used == "regime2_cv_bandit_a3"
    assert est_euc_a3.result_.diagnostics == {}

    # metric="precomputed", method="coreset" MUST raise ValueError
    D = fast_kmedoids.tiled_pairwise_distances(X[:40], X[:40], metric="euclidean", device="cpu")
    with pytest.raises(ValueError, match="precomputed"):
        FastMedoid(n_clusters=3, metric="precomputed", method="coreset", backend="rust").fit(D)


# ---------------------------------------------------------------------------
# 3. AblationConfig Toggles (A1-A6) & Carry-Forward Regressions
# ---------------------------------------------------------------------------


def test_m3c_ablation_config_toggles_a1_through_a6() -> None:
    X_r3 = _make_blobs(n=550, k=25, d=12, seed=401)
    X_r2 = _make_blobs(n=350, k=5, d=40, seed=402)
    cfg_r2 = RegimeConfig(regime1_high_d_threshold=32, regime1_high_d_max_n=200)

    # A5: use_high_k_regime=False bypasses Regime 3 -> Regime 1/2
    est_no_hk = FastMedoid(
        n_clusters=25,
        backend="rust",
        ablation=AblationConfig(use_high_k_regime=False),
        random_state=401,
    ).fit(X_r3)
    assert est_no_hk.result_.regime_used != "regime3_high_k"

    # A5: use_high_k_knn_swap / use_high_k_teleport / use_trap_escape toggles
    for abl in (
        AblationConfig(use_high_k_knn_swap=False),
        AblationConfig(use_high_k_teleport=False),
        AblationConfig(use_trap_escape=False),
        AblationConfig(use_snapping=False, snap_top_r=4),
    ):
        est = FastMedoid(n_clusters=25, backend="rust", ablation=abl, random_state=401).fit(X_r3)
        assert est.result_.regime_used == "regime3_high_k"
        assert est.inertia_ == pytest.approx(
            _exact_td(X_r3, est.medoid_indices_, "euclidean"), rel=1e-9, abs=1e-9
        )

    # A1/A2/A3/A4/A6 toggles on Regime 2 + k=1 large-n snap + use_linf_bnb + precision_mode
    for abl in (
        AblationConfig(use_trishell=False, use_p2_cosine_lift=False),
        AblationConfig(use_cv_t0_prune=False, use_cv_control_variate=False, use_d2_ht_sampling=False),
        AblationConfig(use_dual_bridge=False, use_bipartite_pam=False, use_boosted_seeding=False),
        AblationConfig(use_snapping=False, snap_top_r=3, use_linf_bnb=False),
        AblationConfig(precision_mode="f32_centered"),
        AblationConfig(precision_mode="f64"),
    ):
        est = FastMedoid(
            n_clusters=5,
            metric="cosine" if not abl.use_p2_cosine_lift else "euclidean",
            backend="rust",
            config=cfg_r2,
            ablation=abl,
            random_state=402,
        ).fit(X_r2)
        assert est.medoid_indices_.shape == (5,)
        assert np.isfinite(est.inertia_)

    # k == 1 large-n snap path (n > regime1_max_n)
    cfg_k1 = RegimeConfig(regime1_max_n=100)
    X_k1 = _make_blobs(n=150, k=3, d=6, seed=403)
    est_k1 = FastMedoid(
        n_clusters=1,
        metric="sqeuclidean",
        backend="rust",
        config=cfg_k1,
        ablation=AblationConfig(precision_mode="f32_centered"),
        random_state=403,
    ).fit(X_k1)
    assert est_k1.result_.regime_used == "regime0_k_eq_1"
    assert est_k1.inertia_ == pytest.approx(
        _exact_td(X_k1, est_k1.medoid_indices_, "sqeuclidean"), rel=1e-9, abs=1e-9
    )


def test_m3c_carry_forward_bandit_max_iters_0_f32_centered_td_parity() -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(707)
    X = rng.normal(0.0, 1.0, size=(1200, 16)) + 1e5  # large DC offset triggers f32_centered differences
    init = np.array([0, 200, 400, 800], dtype=np.int64)

    r_f64 = rs.safe_bandit_swap(
        X,
        init,
        metric="euclidean",
        max_iters=0,
        seed=707,
        ablation={"precision_mode": "f64"},
    )
    r_f32c = rs.safe_bandit_swap(
        X,
        init,
        metric="euclidean",
        max_iters=0,
        seed=707,
        ablation={"precision_mode": "f32_centered"},
    )
    td_exact = _exact_td(X, init, "euclidean")
    assert r_f64[2] == pytest.approx(td_exact, rel=1e-12, abs=1e-12)
    assert r_f32c[2] == pytest.approx(td_exact, rel=1e-12, abs=1e-12)


def test_m3c_m2_and_m3_pyo3_strict_bool_rejection() -> None:
    rs = fastmedoid._fastmedoid_rs
    X = _make_blobs(n=30, k=3, d=4, seed=11)
    w_bool_list = [True] * 30
    w_bool_arr = np.ones(30, dtype=bool)

    bad_calls = [
        # solve
        lambda: rs.solve(X, True),
        lambda: rs.solve(X, 3, epsilon=True),
        lambda: rs.solve(X, 3, seed=False),
        lambda: rs.solve(X, 3, is_metric=1),
        lambda: rs.solve(X, 3, sample_weight=w_bool_list),
        lambda: rs.solve(X, 3, sample_weight=w_bool_arr),
        # trishell_fast_pam1
        lambda: rs.trishell_fast_pam1(X, True),
        lambda: rs.trishell_fast_pam1(X, 3, tol=True),
        lambda: rs.trishell_fast_pam1(X, 3, max_iter=True),
        lambda: rs.trishell_fast_pam1(X, 3, seed=True),
        lambda: rs.trishell_fast_pam1(X, 3, is_metric=1),
        lambda: rs.trishell_fast_pam1(X, 3, eager_fallback=1),
        lambda: rs.trishell_fast_pam1(X, 3, use_anchor_net=0),
        lambda: rs.trishell_fast_pam1(X, 3, init=[True, False, True]),
        lambda: rs.trishell_fast_pam1(X, 3, sample_weight=w_bool_arr),
        # park_jun
        lambda: rs.park_jun(X, True),
        lambda: rs.park_jun(X, 3, max_iter=False),
        lambda: rs.park_jun(X, 3, is_metric=1),
        lambda: rs.park_jun(X, 3, sample_weight=w_bool_list),
        # d1_seeding
        lambda: rs.d1_seeding(X, True),
        lambda: rs.d1_seeding(X, 3, seed=True),
        lambda: rs.d1_seeding(X, 3, delta=True),
        lambda: rs.d1_seeding(X, 3, n_trials=True),
        lambda: rs.d1_seeding(X, 3, is_metric=0),
        lambda: rs.d1_seeding(X, 3, sample_weight=w_bool_arr),
        # trimed_1medoid
        lambda: rs.trimed_1medoid(X, is_metric=1),
        lambda: rs.trimed_1medoid(X, sample_weight=w_bool_list),
        # high_k_medoids & escape_local_traps
        lambda: rs.high_k_medoids(X, True),
        lambda: rs.high_k_medoids(X, 3, knn_k=True),
        lambda: rs.high_k_medoids(X, 3, tol=False),
        lambda: rs.high_k_medoids(X, 3, top_r=True),
        lambda: rs.high_k_medoids(X, 3, max_iter=True),
        lambda: rs.high_k_medoids(X, 3, random_state=True),
        lambda: rs.high_k_medoids(X, 3, is_metric=1),
        lambda: rs.escape_local_traps(X, [True, False, True]),
        lambda: rs.escape_local_traps(X, [0, 1, 2], allow_1swap_split=1),
        lambda: rs.escape_local_traps(X, [0, 1, 2], max_escapes=True),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


def test_m3c_precomputed_arya_1swap_trap_multiseed_escape() -> None:
    pts = np.array([[1.0, 0.0], [8.0, -2.0], [-1.0, 1.0], [-8.0, 5.0], [-5.0, 3.0], [-9.0, 8.0]])
    w = [3, 5, 7, 2, 5, 9]
    X = np.ascontiguousarray(
        [
            pts[i] + [b * 1000.0, 0.0]
            for b in range(5)
            for _ in range(10)
            for i, c in enumerate(w)
            for _ in range(c)
        ],
        dtype=np.float64,
    )
    D_pre = fast_kmedoids.tiled_pairwise_distances(X, X, metric="euclidean", device="cpu")

    for is_m in (True, False):
        py_td = float(
            GeoBanditMedoids(
                10, metric="precomputed", is_metric=is_m, random_state=0
            )
            .fit(D_pre)
            .inertia_
        )
        for seed in range(10):
            est = FastMedoid(
                10, metric="precomputed", is_metric=is_m, backend="rust", random_state=seed
            ).fit(D_pre)
            assert est.inertia_ <= 1.01 * py_td + 1e-6


def test_m3c_materialized_f32_centered_r1_r2_exact_f64_td_parity() -> None:
    rng = np.random.default_rng(9001)
    # Regime 1 materialized (n=400 <= 2048, d=32)
    X_r1 = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(400, 32)) + 1e5, dtype=np.float64)
    est_r1 = FastMedoid(
        5,
        metric="euclidean",
        backend="rust",
        ablation=AblationConfig(precision_mode="f32_centered"),
        random_state=7,
    ).fit(X_r1)
    assert est_r1.result_.regime_used == "regime1_faster_pam_fast"
    oracle_r1 = _exact_td(X_r1, est_r1.medoid_indices_, "euclidean")
    assert abs(est_r1.inertia_ - oracle_r1) / max(oracle_r1, 1.0) < 1e-12

    # Regime 2 materialized (n=400 <= 2048, d=40 > high_d_threshold=32)
    X_r2 = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(400, 40)) + 1e5, dtype=np.float64)
    cfg_r2 = RegimeConfig(regime1_high_d_threshold=32, regime1_high_d_max_n=300)
    est_r2 = FastMedoid(
        5,
        metric="euclidean",
        backend="rust",
        config=cfg_r2,
        ablation=AblationConfig(precision_mode="f32_centered"),
        random_state=7,
    ).fit(X_r2)
    assert est_r2.result_.regime_used == "regime2_dualbridge_cv_bandit"
    oracle_r2 = _exact_td(X_r2, est_r2.medoid_indices_, "euclidean")
    assert abs(est_r2.inertia_ - oracle_r2) / max(oracle_r2, 1.0) < 1e-12

    # f32_uncentered remains unguarded ablation baseline (A6)
    est_u = FastMedoid(
        5,
        metric="euclidean",
        backend="rust",
        ablation=AblationConfig(precision_mode="f32_uncentered"),
        random_state=7,
    ).fit(X_r1)
    assert est_u.inertia_ == 0.0


def test_m3c_m3a_m3b_pyo3_strict_bool_raises_value_error() -> None:
    rs = fastmedoid._fastmedoid_rs
    X = _make_blobs(n=20, k=2, d=4, seed=17)
    w = np.ones(20, dtype=np.float64)
    w_c = np.ones(4, dtype=np.float64)
    bad_calls = [
        lambda: rs.safe_bandit_swap(X, [0, 1], is_metric=1),
        lambda: rs.safe_bandit_swap(X, [0, 1], adaptive_continuation=1),
        lambda: rs.cv_bandit_swap(X, [0, 1], is_metric=0),
        lambda: rs.cv_bandit_swap(X, [0, 1], adaptive_continuation=0),
        lambda: rs.bandit_pam(X, 2, is_metric=1),
        lambda: rs.clara(X, 2, is_metric=1),
        lambda: rs.clarans(X, 2, is_metric=0),
        lambda: rs.build_boosted_sensitivity_coreset(X, 2, is_metric=1),
        lambda: rs.bipartite_pam(X, [0, 1, 2, 3], w_c, 2, is_metric=1),
        lambda: rs.dual_bridge_escape_and_bound(X, [0, 1, 2, 3], w_c, w, [0, 1], upgrade_to_full_x=1),
        lambda: rs.dual_bridge_escape_and_bound(X, [0, 1, 2, 3], w_c, w, [0, 1], is_metric=1),
        lambda: rs.dual_bridge_escape_and_bound(X, [0, 1, 2, 3], w_c, w, [0, 1], is_certified_coreset=1),
        lambda: rs.snap_clusters_to_medoids(X, [0] * 10 + [1] * 10, [0, 10], is_metric=1),
        lambda: rs.snap_clusters_to_medoids(X, [0] * 10 + [1] * 10, [0, 10], use_linf_bnb=1),
        lambda: rs.batched_1medoid_exact(X, [0, 10, 20], np.arange(20), is_metric=1),
        lambda: rs.batched_1medoid_exact(X, [0, 10, 20], np.arange(20), fallback_trimed=1),
        lambda: rs.batched_1medoid_exact(X, [0, 10, 20], np.arange(20), use_linf_bnb=0),
        lambda: rs.dual_bridge_regime2(X, 2, is_metric=1),
        lambda: rs.regime2_cv_bandit_a3(X, 2, is_metric=0),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()

