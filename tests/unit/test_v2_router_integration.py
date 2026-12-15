# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit & integration tests for Milestone M5: router.py integration & API/A3 contracts."""

from __future__ import annotations

import numpy as np
import pytest

import fast_kmedoids
from fastmedoid._v2_legacy import (
    GeoBanditMedoids,
    MedoidResult,
    RegimeConfig,
    bandit,
    coreset,
    exact,
    oracles,
    pruning,
    router as router_mod,
)
from fastmedoid._v2_legacy.backends import gemm_tiled, simd_kernels, tiled_pairwise_distances
from fastmedoid._v2_legacy.metrics import FEATURE_METRICS


def _eval_td(X_or_D: np.ndarray, meds: np.ndarray, metric: str, w: np.ndarray | None = None) -> float:
    if metric == "precomputed":
        d1 = np.min(X_or_D[:, meds], axis=1)
    else:
        D_sub = tiled_pairwise_distances(
            X_or_D, X_or_D[meds], metric=metric, device="cpu", dtype=np.float64
        )
        d1 = np.min(D_sub, axis=1)
    if w is None:
        return float(np.sum(d1))
    return float(np.dot(w, d1))


def _assert_valid_result(
    res: MedoidResult,
    X_or_D: np.ndarray,
    k: int,
    metric: str,
    w: np.ndarray | None = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> None:
    n = X_or_D.shape[0]
    assert isinstance(res, MedoidResult)
    assert res.medoid_indices.shape == (k,)
    assert res.medoid_indices.dtype == np.int64
    assert np.all((res.medoid_indices >= 0) & (res.medoid_indices < n))
    assert len(np.unique(res.medoid_indices)) == k
    assert np.all(res.medoid_indices[:-1] < res.medoid_indices[1:])
    assert res.labels.shape == (n,)
    assert np.all((res.labels >= 0) & (res.labels < k))
    td_ref = _eval_td(X_or_D, res.medoid_indices, metric, w=w)
    assert np.isclose(res.total_deviation, td_ref, rtol=rtol, atol=atol)


def _make_blobs(n: int, k: int, d: int, sep: float = 8.0, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, sep, size=(k, d))
    assign = np.arange(n) % k
    X = centers[assign] + rng.normal(0.0, 0.5, size=(n, d))
    return X[rng.permutation(n)].astype(np.float64)


def _make_arya_trap(n: int, k: int = 10, seed: int = 42) -> tuple[np.ndarray, float]:
    """Build replicated Arya et al. (2004) 2-swap gadget and approximate global optimum TD."""
    rng = np.random.default_rng(seed)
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
    gadget_ratios = np.array([3.0, 5.0, 7.0, 2.0, 5.0, 9.0], dtype=np.float64)
    gadget_probs = gadget_ratios / np.sum(gadget_ratios)
    n_blocks = max(1, k // 2)
    block_sizes = [n // n_blocks + (1 if i < (n % n_blocks) else 0) for i in range(n_blocks)]
    blocks = []
    opt_meds = []
    offset = 0
    for g, b_n in enumerate(block_sizes):
        counts = np.floor(gadget_probs * b_n).astype(np.int64)
        rem = b_n - int(np.sum(counts))
        if rem > 0:
            order = np.argsort(-(gadget_probs * b_n - counts))
            for idx_r in order[:rem]:
                counts[idx_r] += 1
        shift = np.array([g * 1000.0, 0.0], dtype=np.float64)
        mode_rep = []
        for pt, cnt in zip(gadget_pts, counts):
            if cnt <= 0:
                continue
            mode_rep.append(offset)
            blocks.append(pt + shift + rng.normal(0.0, 1e-4, size=(int(cnt), 2)))
            offset += int(cnt)
        # Global optimum pair in each block is modes (2, 5): [-1, 1] and [-9, 8]
        opt_meds.extend([mode_rep[2], mode_rep[5]])
    X = np.vstack(blocks).astype(np.float64)
    opt_td = _eval_td(X, np.array(opt_meds, dtype=np.int64), "euclidean")
    perm = rng.permutation(X.shape[0])
    return X[perm], opt_td


def _make_ring(n: int = 1200, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    X = np.column_stack([10.0 * np.cos(angles), 10.0 * np.sin(angles)])
    X += rng.normal(0.0, 1e-5, size=X.shape)
    return X.astype(np.float64)


# ---------------------------------------------------------------------------
# 1. Public API & RegimeConfig defaults preserved
# ---------------------------------------------------------------------------


def test_m5_regime_config_defaults_and_public_api_preserved():
    cfg = fast_kmedoids.RegimeConfig()
    expected = {
        "regime1_max_n": 25_000,
        "ram_fraction": 0.4,
        "high_k_threshold": 250,
        "coreset_cap": 10_000,
        "batch_size": 64,
        "tol": 1e-9,
        "max_iter": 100,
        "top_r": 8,
        "knn_k": 32,
        "tie_budget": 500,
        "cuda_crossover_ops": 4_000_000,
        "cuda_resident_ops": 2_000_000,
        "cpu_tile_rows": 2048,
        "cpu_tile_cols": 256,
        "cuda_tile_rows": 4096,
        "cuda_tile_cols": 512,
        "high_k_min_n": 500,
        "use_trishell": True,
        "trishell_min_n": 10_000,
        "use_dual_bridge": True,
        "use_cv_bandit": True,
        "coreset_delta": 0.05,
        "dual_bridge_max_m": 1024,
        "dual_bridge_max_iter": 40,
        "dual_bridge_full_x_max_ops": 40_000_000,
        "bipartite_full_x_max_ops": 10_000_000,
        "small_cluster_batch_threshold": 512,
        "eb_tol": 0.0,
        "bandit_delta": 1e-3,
        "bandit_max_iters": 3,
        "bandit_top_q": 64,
        "regime1_high_d_threshold": 32,
        "regime1_high_d_max_n": 10_000,
    }
    for name, val in expected.items():
        assert getattr(cfg, name) == val

    expected_all = {
        "__version__",
        "types",
        "metrics",
        "backends",
        "exact",
        "oracles",
        "MetricName",
        "MetricSpec",
        "MedoidResult",
        "RegimeConfig",
        "is_metric_dissimilarity",
        "get_metric_spec",
        "tiled_pairwise_distances",
        "build_init",
        "lab_init",
        "classic_pam",
        "fast_pam1",
        "trishell_fast_pam1",
        "batched_faster_pam",
        "faster_pam",
        "park_jun",
        "ilp_kmedoids",
        "solve_kmedoids_ilp",
        "lagrangian_dual_lower_bound",
        "lagrangian_dual_bound",
        "DualBridgeResult",
        "dual_bridge_escape_and_bound",
        "GeoBanditMedoids",
        "trimed_1medoid",
        "batched_1medoid_exact",
        "CoresetResult",
        "d1_seeding",
        "build_sensitivity_coreset",
        "build_boosted_sensitivity_coreset",
        "bipartite_pam",
        "snap_clusters_to_medoids",
        "coordinate_median",
        "weiszfeld_geometric_median",
        "safe_bandit_swap",
        "cv_bandit_swap",
        "bandit_pam",
        "clara",
        "clarans",
        "high_k_medoids",
    }
    assert set(fast_kmedoids.__all__) == expected_all
    for sym in expected_all:
        assert hasattr(fast_kmedoids, sym)


# ---------------------------------------------------------------------------
# 2. Regime 1 wants_trishell across all 5 feature metrics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", FEATURE_METRICS)
def test_m5_regime1_wants_trishell_all_5_feature_metrics(metric: str, monkeypatch: pytest.MonkeyPatch):
    X = _make_blobs(n=160, k=4, d=6, seed=101)
    if metric == "cosine":
        X[0] = 0.0  # exercise zero-norm cosine contract

    calls: list[dict[str, object]] = []
    orig_ts = router_mod.trishell_fast_pam1

    def _spy_ts(*args, **kwargs):
        calls.append(dict(kwargs))
        return orig_ts(*args, **kwargs)

    monkeypatch.setattr(router_mod, "trishell_fast_pam1", _spy_ts)

    cfg_ts = RegimeConfig(trishell_min_n=100, regime1_max_n=500, high_k_min_n=1000, use_trishell=True)
    est = GeoBanditMedoids(n_clusters=4, metric=metric, random_state=101, config=cfg_ts).fit(X)
    assert len(calls) == 1
    assert calls[0]["eager_fallback"] is True
    assert calls[0]["is_metric"] is None
    assert est.result_.regime_used in ("regime1_trishell_fast_pam1", "regime1_trishell_eager_fallback")
    _assert_valid_result(est.result_, X, k=4, metric=metric)

    # Confirm 1-swap local optimality
    D_full = tiled_pairwise_distances(X, X, metric=metric, device="cpu", dtype=np.float64)
    ref_fp1 = exact.fast_pam1(D_full, k=4, metric="precomputed", init=est.medoid_indices_, use_trishell=False)
    assert ref_fp1.n_iter == 0
    assert est.inertia_ <= ref_fp1.total_deviation + 1e-10 * max(1.0, est.inertia_)

    monkeypatch.undo()
    cfg_no_ts = RegimeConfig(
        trishell_min_n=100, regime1_max_n=500, high_k_min_n=1000, use_trishell=False
    )
    est_no_ts = GeoBanditMedoids(n_clusters=4, metric=metric, random_state=101, config=cfg_no_ts).fit(X)
    assert est_no_ts.result_.regime_used == "regime1_faster_pam_fast"
    _assert_valid_result(est_no_ts.result_, X, k=4, metric=metric)


# ---------------------------------------------------------------------------
# 3. Regime 1 d1_seeding(delta=0.05) + post-PAM Arya 1-swap trap escape
# ---------------------------------------------------------------------------


def test_m5_regime1_d1_seeding_delta005_and_arya_trap_escape(monkeypatch: pytest.MonkeyPatch):
    X_b = _make_blobs(n=220, k=4, d=4, seed=202)
    d1_calls: list[dict[str, object]] = []
    orig_d1 = router_mod.d1_seeding

    def _spy_d1(*args, **kwargs):
        d1_calls.append(dict(kwargs))
        return orig_d1(*args, **kwargs)

    monkeypatch.setattr(router_mod, "d1_seeding", _spy_d1)
    cfg = RegimeConfig(high_k_min_n=1000)
    cfg_d1 = RegimeConfig(trishell_min_n=100, high_k_min_n=1000)
    GeoBanditMedoids(n_clusters=4, metric="euclidean", random_state=202, config=cfg_d1).fit(X_b)
    assert len(d1_calls) == 1
    assert d1_calls[0]["delta"] == pytest.approx(0.05)
    assert d1_calls[0]["is_metric"] is None
    monkeypatch.undo()

    # Arya 1-swap trap at both n=310 (<=1024) and n=1100 (1024 < n <= 10_000)
    for n_arya, expected_regime in ((310, "regime1_faster_pam_fast"), (1100, "regime1_batched_faster_pam")):
        X_trap, opt_td = _make_arya_trap(n=n_arya, k=10, seed=42)
        est = GeoBanditMedoids(
            n_clusters=10, metric="euclidean", random_state=42, config=cfg
        ).fit(X_trap)
        _assert_valid_result(est.result_, X_trap, k=10, metric="euclidean")
        assert est.result_.regime_used == expected_regime
        assert est.inertia_ <= opt_td * 1.005

        trapped = exact.classic_pam(
            X_trap, k=10, metric="euclidean", init="build", random_state=42
        )
        assert est.inertia_ < 0.90 * trapped.total_deviation


# ---------------------------------------------------------------------------
# 4. Regime 1 (A3) safety, n=199 gate, & precomputed rtol=1e-12 parity
# ---------------------------------------------------------------------------


def test_m5_regime1_trap_escape_a3_safety_and_precomputed_parity(monkeypatch: pytest.MonkeyPatch):
    X_trap, opt_td = _make_arya_trap(n=310, k=10, seed=77)

    def _boom(*args, **kwargs):
        raise AssertionError("Metric-pruned kernel must not be called under is_metric=False (A3)")

    monkeypatch.setattr(simd_kernels, "trishell_pack_shells_16k", _boom)
    monkeypatch.setattr(simd_kernels, "trishell_pack_shells", _boom)
    monkeypatch.setattr(simd_kernels, "d1_seeding_precomputed_numba", _boom)
    monkeypatch.setattr(pruning, "trimed_1medoid", _boom)
    monkeypatch.setattr(pruning, "batched_1medoid_exact", _boom)
    monkeypatch.setattr(coreset, "d1_seeding", _boom)
    monkeypatch.setattr(router_mod, "d1_seeding", _boom)

    est_a3 = GeoBanditMedoids(
        n_clusters=10,
        metric="euclidean",
        is_metric=False,
        random_state=77,
        config=RegimeConfig(high_k_min_n=1000),
    ).fit(X_trap)
    _assert_valid_result(est_a3.result_, X_trap, k=10, metric="euclidean")
    assert est_a3.result_.regime_used == "regime1_faster_pam_fast"
    assert est_a3.inertia_ <= opt_td * 1.005
    monkeypatch.undo()

    # n=199 (< 200) must NOT invoke escape_local_traps
    monkeypatch.setattr(router_mod, "escape_local_traps", _boom)
    X_199 = _make_blobs(n=199, k=4, d=4, seed=199)
    est_199 = GeoBanditMedoids(n_clusters=4, metric="euclidean", random_state=199).fit(X_199)
    _assert_valid_result(est_199.result_, X_199, k=4, metric="euclidean")
    monkeypatch.undo()

    # precomputed is_metric=False parity at n=1100 (must not run escape_local_traps)
    rng = np.random.default_rng(777)
    n_pre = 1100
    D_asym = rng.uniform(1.0, 10.0, size=(n_pre, n_pre))
    D_asym[np.triu(np.ones((n_pre, n_pre), dtype=bool), k=1)] *= 3.5
    np.fill_diagonal(D_asym, 0.0)
    est_asym = GeoBanditMedoids(
        n_clusters=6, metric="precomputed", is_metric=False, random_state=777
    ).fit(D_asym)
    ref_build = exact.batched_faster_pam(
        D_asym,
        k=6,
        metric="precomputed",
        init="build",
        batch_size=64,
        is_metric=False,
        random_state=777,
    )
    assert np.isclose(est_asym.inertia_, ref_build.total_deviation, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Regime 2 provider propagation, _ctx_full, is_certified_coreset & A2 hook
# ---------------------------------------------------------------------------


def test_m5_regime2_provider_propagation_dualbridge_ctx_and_cert_flag(
    monkeypatch: pytest.MonkeyPatch,
):
    # (a) Heuristic / capped coreset -> _ctx_full is GpuTileContext, is_certified_coreset=False
    X_cap = _make_blobs(n=300, k=4, d=6, seed=303)
    db_calls: list[dict[str, object]] = []
    sb_calls: list[dict[str, object]] = []
    orig_db = router_mod.dual_bridge_escape_and_bound
    orig_sb = router_mod._safe_bandit_swap_with_provider

    def _spy_db(*args, **kwargs):
        db_calls.append(dict(kwargs))
        return orig_db(*args, **kwargs)

    def _spy_sb(*args, **kwargs):
        sb_calls.append(dict(kwargs))
        return orig_sb(*args, **kwargs)

    monkeypatch.setattr(router_mod, "dual_bridge_escape_and_bound", _spy_db)
    monkeypatch.setattr(router_mod, "_safe_bandit_swap_with_provider", _spy_sb)

    cfg_cap = RegimeConfig(regime1_max_n=100, dual_bridge_max_m=100, high_k_min_n=1000)
    est_cap = GeoBanditMedoids(
        n_clusters=4, metric="euclidean", epsilon=0.05, random_state=303, config=cfg_cap
    ).fit(X_cap)
    _assert_valid_result(est_cap.result_, X_cap, k=4, metric="euclidean")
    assert len(db_calls) == 1
    assert isinstance(db_calls[0]["_ctx_full"], gemm_tiled.GpuTileContext)
    assert db_calls[0]["is_certified_coreset"] is False
    assert len(sb_calls) == 1
    prov = sb_calls[0]["provider"]
    assert prov.is_metric is None
    assert prov.certified is True
    assert sb_calls[0]["is_metric"] is None
    assert sb_calls[0]["adaptive_continuation"] is True

    # (b) Exact cost_a == 0 (collinear scaled cosine vectors with u=180 > k=4) -> is_certified_coreset=True
    db_calls.clear()
    sb_calls.clear()
    rng = np.random.default_rng(404)
    base_dirs = np.eye(6, dtype=np.float64)[:4]
    scales = np.linspace(1.0, 10.0, 180)[:, None]
    X_collinear = base_dirs[np.arange(180) % 4] * scales
    X_collinear = X_collinear[rng.permutation(180)]
    cfg_exact = RegimeConfig(regime1_max_n=100, dual_bridge_max_m=100, high_k_min_n=1000)
    est_ex = GeoBanditMedoids(
        n_clusters=4, metric="cosine", epsilon=0.1, random_state=404, config=cfg_exact
    ).fit(X_collinear)
    _assert_valid_result(est_ex.result_, X_collinear, k=4, metric="cosine")
    assert len(db_calls) == 1
    assert isinstance(db_calls[0]["_ctx_full"], gemm_tiled.GpuTileContext)
    assert db_calls[0]["is_certified_coreset"] is True
    assert sb_calls[0]["provider"].is_metric is None
    assert sb_calls[0]["provider"].certified is False

    # (c) Stage B bipartite hook on A2 (cosine, is_metric=None) preserves is_metric=None (not False)
    hook_is_metric: list[object] = []
    orig_hook = router_mod._bipartite_trishell_hook

    def _spy_hook(**kwargs):
        hook_is_metric.append(kwargs.get("is_metric"))
        return orig_hook(**kwargs)

    monkeypatch.setattr(router_mod, "_bipartite_trishell_hook", _spy_hook)
    X_a2 = _make_blobs(n=220, k=4, d=6, seed=505)
    est_a2 = GeoBanditMedoids(
        n_clusters=4, metric="cosine", epsilon=0.2, random_state=505, config=cfg_exact
    ).fit(X_a2)
    _assert_valid_result(est_a2.result_, X_a2, k=4, metric="cosine")
    assert len(hook_is_metric) == 1
    assert hook_is_metric[0] is None


# ---------------------------------------------------------------------------
# 6. Regime 2 adaptive continuation (ring manifold) + A3 branch
# ---------------------------------------------------------------------------


def test_m5_regime2_adaptive_continuation_ring_and_a3_branch(monkeypatch: pytest.MonkeyPatch):
    X_ring = _make_ring(n=1200, seed=42)
    cfg_ring = RegimeConfig(regime1_max_n=500, high_k_min_n=2000)
    est_ring = GeoBanditMedoids(
        n_clusters=20, metric="euclidean", epsilon=0.05, random_state=42, config=cfg_ring
    ).fit(X_ring)
    _assert_valid_result(est_ring.result_, X_ring, k=20, metric="euclidean")
    assert est_ring.result_.regime_used == "regime2_dualbridge_cv_bandit"
    ref_ring = exact.batched_faster_pam(X_ring, k=20, metric="euclidean", init="lab", random_state=42)
    assert est_ring.inertia_ <= 1.015 * ref_ring.total_deviation

    # A3 branch in Regime 2
    def _boom(*args, **kwargs):
        raise AssertionError("Coreset / DualBridge / t=0 metric preprune forbidden in A3 Regime 2")

    monkeypatch.setattr(coreset, "build_boosted_sensitivity_coreset", _boom)
    monkeypatch.setattr(router_mod, "build_boosted_sensitivity_coreset", _boom)
    monkeypatch.setattr(oracles, "dual_bridge_escape_and_bound", _boom)
    monkeypatch.setattr(router_mod, "dual_bridge_escape_and_bound", _boom)
    monkeypatch.setattr(bandit, "_run_t0_metric_preprune", _boom)

    sb_calls: list[dict[str, object]] = []
    orig_sb = router_mod._safe_bandit_swap_with_provider

    def _spy_sb(*args, **kwargs):
        sb_calls.append(dict(kwargs))
        return orig_sb(*args, **kwargs)

    monkeypatch.setattr(router_mod, "_safe_bandit_swap_with_provider", _spy_sb)
    X_a3 = _make_blobs(n=220, k=4, d=6, seed=7)
    cfg_a3 = RegimeConfig(regime1_max_n=100, high_k_min_n=1000)
    est_a3 = GeoBanditMedoids(
        n_clusters=4, metric="euclidean", is_metric=False, random_state=7, config=cfg_a3
    ).fit(X_a3)
    _assert_valid_result(est_a3.result_, X_a3, k=4, metric="euclidean")
    assert est_a3.result_.regime_used == "regime2_cv_bandit_a3"
    assert len(sb_calls) == 1
    assert sb_calls[0]["provider"].is_metric is False
    assert sb_calls[0]["provider"].certified is False
    assert sb_calls[0]["is_metric"] is False
    assert sb_calls[0]["adaptive_continuation"] is True


# ---------------------------------------------------------------------------
# 7. (A2) preservation in high_k/bandit + strict (A3) safety across all regimes
# ---------------------------------------------------------------------------


def test_m5_a2_preservation_in_high_k_bandit_and_strict_a3_safety(monkeypatch: pytest.MonkeyPatch):
    X_a2 = _make_blobs(n=140, k=6, d=5, seed=606)
    hk_is_metric: list[object] = []
    bp_is_metric: list[object] = []
    orig_hk = router_mod.high_k_medoids
    orig_bp = router_mod.bandit_pam

    def _spy_hk(*args, **kwargs):
        hk_is_metric.append(kwargs.get("is_metric"))
        return orig_hk(*args, **kwargs)

    def _spy_bp(*args, **kwargs):
        bp_is_metric.append(kwargs.get("is_metric"))
        return orig_bp(*args, **kwargs)

    monkeypatch.setattr(router_mod, "high_k_medoids", _spy_hk)
    monkeypatch.setattr(router_mod, "bandit_pam", _spy_bp)

    for metric in ("sqeuclidean", "cosine"):
        GeoBanditMedoids(n_clusters=6, metric=metric, method="high_k", random_state=606).fit(X_a2)
        GeoBanditMedoids(n_clusters=6, metric=metric, method="bandit", random_state=606).fit(X_a2)
        GeoBanditMedoids(
            n_clusters=14,
            metric=metric,
            random_state=606,
            config=RegimeConfig(high_k_min_n=50, high_k_threshold=10),
        ).fit(X_a2)

    assert hk_is_metric == [None, None, None, None]
    assert bp_is_metric == [None, None]
    monkeypatch.undo()

    # Strict A3 safety across all 3 regimes + uncertified precomputed
    def _boom(*args, **kwargs):
        raise AssertionError("Triangle-inequality / metric-pruned routine called under (A3)")

    monkeypatch.setattr(router_mod, "trishell_fast_pam1", _boom)
    monkeypatch.setattr(simd_kernels, "trishell_pack_shells_16k", _boom)
    monkeypatch.setattr(simd_kernels, "trishell_pack_shells", _boom)
    monkeypatch.setattr(pruning, "trimed_1medoid", _boom)
    monkeypatch.setattr(pruning, "batched_1medoid_exact", _boom)
    monkeypatch.setattr(coreset, "build_boosted_sensitivity_coreset", _boom)
    monkeypatch.setattr(oracles, "dual_bridge_escape_and_bound", _boom)
    monkeypatch.setattr(bandit, "_run_t0_metric_preprune", _boom)

    for metric in ("euclidean", "sqeuclidean", "cosine"):
        X_s = _make_blobs(n=180, k=4, d=5, seed=707)
        # Regime 1 (with trishell_min_n=50)
        est1 = GeoBanditMedoids(
            n_clusters=4,
            metric=metric,
            is_metric=False,
            random_state=707,
            config=RegimeConfig(trishell_min_n=50, high_k_min_n=1000),
        ).fit(X_s)
        _assert_valid_result(est1.result_, X_s, k=4, metric=metric)
        assert "trishell" not in est1.result_.regime_used

        # Regime 2
        est2 = GeoBanditMedoids(
            n_clusters=4,
            metric=metric,
            is_metric=False,
            random_state=707,
            config=RegimeConfig(regime1_max_n=50, high_k_min_n=1000),
        ).fit(X_s)
        _assert_valid_result(est2.result_, X_s, k=4, metric=metric)
        assert est2.result_.regime_used == "regime2_cv_bandit_a3"

        # Regime 3
        est3 = GeoBanditMedoids(
            n_clusters=14,
            metric=metric,
            is_metric=False,
            random_state=707,
            config=RegimeConfig(high_k_min_n=50, high_k_threshold=8),
        ).fit(X_s)
        _assert_valid_result(est3.result_, X_s, k=14, metric=metric)
        assert est3.result_.regime_used == "regime3_high_k"

    # Triangle-violating precomputed with is_metric=None and is_metric=False
    D_tri = np.array(
        [
            [0.0, 1.0, 10.0, 2.0, 2.0, 2.0],
            [1.0, 0.0, 1.0, 2.0, 2.0, 2.0],
            [10.0, 1.0, 0.0, 2.0, 2.0, 2.0],
            [2.0, 2.0, 2.0, 0.0, 1.0, 2.0],
            [2.0, 2.0, 2.0, 1.0, 0.0, 1.0],
            [2.0, 2.0, 2.0, 2.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    for flag in (None, False):
        est_p = GeoBanditMedoids(
            n_clusters=2,
            metric="precomputed",
            is_metric=flag,
            random_state=707,
            config=RegimeConfig(trishell_min_n=2),
        ).fit(D_tri)
        _assert_valid_result(est_p.result_, D_tri, k=2, metric="precomputed")
        assert "trishell" not in est_p.result_.regime_used


# ---------------------------------------------------------------------------
# 8. Edge cases: k in {1, n-1, n}, u <= k, duplicates + zero weights, float32
# ---------------------------------------------------------------------------


def test_m5_router_edge_cases_k_boundaries_duplicates_zero_weights_float32():
    X = _make_blobs(n=120, k=4, d=5, seed=808)

    # k in {1, n-1, n}
    for is_m in (None, False):
        for k_edge in (1, 119, 120):
            est = GeoBanditMedoids(n_clusters=k_edge, metric="euclidean", is_metric=is_m, random_state=808).fit(X)
            _assert_valid_result(est.result_, X, k=k_edge, metric="euclidean")
            assert est.result_.regime_used.startswith("regime0_")

    # Large-n k=1 fallback (n > regime1_max_n, non-certified)
    est_k1_lg = GeoBanditMedoids(
        n_clusters=1,
        metric="euclidean",
        is_metric=False,
        random_state=808,
        config=RegimeConfig(regime1_max_n=50),
    ).fit(X)
    _assert_valid_result(est_k1_lg.result_, X, k=1, metric="euclidean")
    assert est_k1_lg.result_.regime_used == "regime0_k_eq_1"

    # u <= k duplicates -> regime0_duplicates
    X_u4 = np.repeat(X[:4], 10, axis=0)
    est_u4 = GeoBanditMedoids(n_clusters=6, metric="euclidean", random_state=808).fit(X_u4)
    _assert_valid_result(est_u4.result_, X_u4, k=6, metric="euclidean")
    assert est_u4.result_.regime_used == "regime0_duplicates"
    assert est_u4.inertia_ == pytest.approx(0.0, abs=1e-12)

    # u < n duplicates + zero weights across Regime 1 & Regime 2
    X_dup = np.vstack([X, X[:40]])
    w_dup = np.linspace(0.5, 2.0, len(X_dup))
    w_dup[::5] = 0.0
    est_r1_dup = GeoBanditMedoids(
        n_clusters=4,
        metric="manhattan",
        random_state=808,
        config=RegimeConfig(trishell_min_n=50, high_k_min_n=1000),
    ).fit(X_dup, sample_weight=w_dup)
    _assert_valid_result(est_r1_dup.result_, X_dup, k=4, metric="manhattan", w=w_dup)

    est_r2_dup = GeoBanditMedoids(
        n_clusters=4,
        metric="cosine",
        random_state=808,
        config=RegimeConfig(regime1_max_n=50, high_k_min_n=1000),
    ).fit(X_dup, sample_weight=w_dup)
    _assert_valid_result(est_r2_dup.result_, X_dup, k=4, metric="cosine", w=w_dup)

    # float32 determinism across all 5 feature metrics
    X32 = _make_blobs(n=140, k=4, d=8, seed=909).astype(np.float32)
    X32[0] = 0.0
    for metric in FEATURE_METRICS:
        cfg_det = RegimeConfig(trishell_min_n=80, high_k_min_n=1000)
        e1 = GeoBanditMedoids(n_clusters=4, metric=metric, random_state=909, config=cfg_det).fit(X32)
        e2 = GeoBanditMedoids(n_clusters=4, metric=metric, random_state=909, config=cfg_det).fit(X32)
        assert np.array_equal(e1.medoid_indices_, e2.medoid_indices_)
        _assert_valid_result(e1.result_, X32.astype(np.float64), k=4, metric=metric, rtol=1e-5, atol=1e-5)


def test_m6_gap01_deduplicated_and_precomputed_arya_trap_escape():
    """GAP-01 regression: deduplicated feature Arya traps (u < 200, multi-block k=26) and precomputed Regime-1."""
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
    opt_unit = (
        3.0 * np.sqrt(5.0) + 5.0 * np.sqrt(90.0) + 5.0 * np.sqrt(20.0) + 2.0 * np.sqrt(10.0)
    )

    def _exact_dup_arya(n_copies: int, k_blocks: int) -> tuple[np.ndarray, float]:
        rows = []
        for b in range(k_blocks):
            off = np.array([b * 1000.0, 0.0], dtype=np.float64)
            for _ in range(n_copies):
                for p_idx, cnt in enumerate(w_base):
                    for _ in range(int(cnt)):
                        rows.append(pts[p_idx] + off)
        return np.asarray(rows, dtype=np.float64), float(k_blocks * n_copies * opt_unit)

    # 1. Duplicate-mode u=30 < 200 (n=4960, k=10) under both default and is_metric=False
    X_dup, opt_dup = _exact_dup_arya(n_copies=32, k_blocks=5)
    for is_m in (None, False):
        est = GeoBanditMedoids(
            n_clusters=10, metric="euclidean", is_metric=is_m, random_state=0
        ).fit(X_dup)
        _assert_valid_result(est.result_, X_dup, k=10, metric="euclidean")
        assert est.inertia_ <= opt_dup * 1.005 + 1e-6

    # 2. Multi-block duplicate-mode u=78 < 200 (n=806, k=26 -> 13 blocks, >4 trapped blocks)
    X_hk, opt_hk = _exact_dup_arya(n_copies=2, k_blocks=13)
    est_hk = GeoBanditMedoids(n_clusters=26, metric="euclidean", random_state=0).fit(X_hk)
    _assert_valid_result(est_hk.result_, X_hk, k=26, metric="euclidean")
    assert est_hk.inertia_ <= opt_hk * 1.005 + 1e-6

    # 3. Precomputed Regime-1 Arya trap (n=1550, k=10) under is_metric=True and is_metric=False
    X_small, opt_small = _exact_dup_arya(n_copies=10, k_blocks=5)
    D_small = tiled_pairwise_distances(X_small, X_small, metric="euclidean", device="cpu", dtype=np.float64)
    for is_m in (True, False):
        est_p = GeoBanditMedoids(
            n_clusters=10, metric="precomputed", is_metric=is_m, random_state=0
        ).fit(D_small)
        _assert_valid_result(est_p.result_, D_small, k=10, metric="precomputed")
        assert est_p.inertia_ <= opt_small * 1.005 + 1e-6
