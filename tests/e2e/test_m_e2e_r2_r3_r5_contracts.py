# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 1-3 opaque-box E2E tests for R2 (canonical engine), R3 (two-tier Regime 2), and R5 (precision & CUDA).

Invariant: NEVER import `fast_kmedoids`, `fastmedoid`, or `torch` at module
top-level; all runtime access goes through `fk_env`, lazy imports,
`verify_medoid_result`, and `oracle_utils`.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any

import numpy as np
import pytest

import oracle_utils as ou


ALL_6_METRICS = ("euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine", "precomputed")
R3_NEW_DIAG_KEYS = (
    "certified_requested",
    "is_certified_coreset",
    "guarantee_tier",
    "budget_bounded",
    "coreset_sample_bound_m",
    "bipartite_full_x_executed",
    "dual_full_x_executed",
)
R3_PRESERVED_DIAG_KEYS = (
    "dual_lower_bound",
    "duality_gap",
    "effective_epsilon",
    "rescaling_factor_rw",
    "certificate_delta",
    "certificate_pool",
    "escaped",
    "coreset_size",
)


def _fm() -> Any:
    return importlib.import_module("fastmedoid")


def _fit_with_certified(
    cls: Any,
    data: np.ndarray,
    *,
    n_clusters: int,
    metric: str,
    epsilon: float,
    certified: bool,
    cfg: Any,
    random_state: int,
    is_metric: Any = None,
    device: str = "cpu",
    extra_kwargs: dict[str, Any] | None = None,
) -> Any:
    kwargs: dict[str, Any] = {
        "n_clusters": n_clusters,
        "metric": metric,
        "method": "auto",
        "epsilon": epsilon,
        "device": device,
        "is_metric": is_metric,
        "random_state": random_state,
        "config": cfg,
    }
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    sig = inspect.signature(cls.__init__)
    if "certified" in sig.parameters:
        kwargs["certified"] = certified
    return cls(**kwargs).fit(data)


# ---------------------------------------------------------------------------
# R2: Opaque-Box Canonical Rust-First Equivalence (FastMedoid vs GeoBanditMedoids)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ALL_6_METRICS)
def test_r2_canonical_equivalence_all_6_metrics(fk_env, verify_medoid_result, metric: str):
    fm = _fm()
    X, _ = ou.make_gaussian_blobs(n=80, k=4, d=8, spread=0.6, separation=6.0, seed=301)
    if metric == "precomputed":
        data = ou.oracle_pairwise_distances(X, metric="euclidean")
        is_metric = True
    else:
        data = X
        is_metric = None

    est_fm = fm.FastMedoid(
        n_clusters=4,
        metric=metric,
        method="auto",
        device="cpu",
        backend="auto",
        is_metric=is_metric,
        random_state=301,
    ).fit(data)
    est_fk = fk_env.GeoBanditMedoids(
        n_clusters=4,
        metric=metric,
        method="auto",
        device="cpu",
        is_metric=is_metric,
        random_state=301,
    ).fit(data)

    td_fm = verify_medoid_result(est_fm.result_, data, k=4, metric=metric)
    td_fk = verify_medoid_result(est_fk.result_, data, k=4, metric=metric)

    assert np.array_equal(est_fm.medoid_indices_, est_fk.medoid_indices_)
    assert np.array_equal(est_fm.labels_, est_fk.labels_)
    assert np.isclose(td_fm, td_fk, rtol=1e-12, atol=1e-12)
    assert est_fm.result_.regime_used == est_fk.result_.regime_used

    D_oracle = data if metric == "precomputed" else ou.oracle_pairwise_distances(X, metric=metric)
    _, pam_td, _ = ou.oracle_classic_pam(D_oracle, k=4)
    assert td_fm <= 1.02 * pam_td + 1e-7


@pytest.mark.tier2
def test_r2_canonical_equivalence_weights_a1_a2_a3_and_duplicates(fk_env, verify_medoid_result):
    fm = _fm()

    # 1. Weighted Pareto + zeros
    X_w, _ = ou.make_gaussian_blobs(n=100, k=4, d=6, seed=302)
    rng = np.random.default_rng(302)
    w = (rng.pareto(1.7, size=100) + 0.5).astype(np.float64)
    w[::10] = 0.0
    for metric in ("euclidean", "sqeuclidean", "cosine"):
        e_fm = fm.FastMedoid(n_clusters=4, metric=metric, device="cpu", random_state=302).fit(
            X_w, sample_weight=w
        )
        e_fk = fk_env.GeoBanditMedoids(
            n_clusters=4, metric=metric, device="cpu", random_state=302
        ).fit(X_w, sample_weight=w)
        td_fm = verify_medoid_result(e_fm.result_, X_w, k=4, metric=metric, sample_weight=w)
        td_fk = verify_medoid_result(e_fk.result_, X_w, k=4, metric=metric, sample_weight=w)
        assert np.array_equal(e_fm.medoid_indices_, e_fk.medoid_indices_)
        assert np.isclose(td_fm, td_fk, rtol=1e-12, atol=1e-12)

    # 2. A3 asymmetric & triangle-trap precomputed
    D_asym = ou.make_asymmetric_dissimilarity(n=24, seed=303)
    e_fm_a3 = fm.FastMedoid(
        n_clusters=4, metric="precomputed", is_metric=False, device="cpu", random_state=303
    ).fit(D_asym)
    e_fk_a3 = fk_env.GeoBanditMedoids(
        n_clusters=4, metric="precomputed", is_metric=False, device="cpu", random_state=303
    ).fit(D_asym)
    td_a3 = verify_medoid_result(e_fm_a3.result_, D_asym, k=4, metric="precomputed")
    verify_medoid_result(e_fk_a3.result_, D_asym, k=4, metric="precomputed")
    assert np.array_equal(e_fm_a3.medoid_indices_, e_fk_a3.medoid_indices_)
    _, ilp_td = ou.oracle_exact_ilp(D_asym, k=4)
    assert td_a3 <= 1.05 * ilp_td + 1e-7

    # 3. Duplicate-heavy dataset
    X_dup = ou.make_duplicate_heavy_data(n=120, n_unique=8, d=6, seed=304)
    e_fm_dup = fm.FastMedoid(n_clusters=5, metric="euclidean", device="cpu", random_state=304).fit(X_dup)
    e_fk_dup = fk_env.GeoBanditMedoids(
        n_clusters=5, metric="euclidean", device="cpu", random_state=304
    ).fit(X_dup)
    td_dup = verify_medoid_result(e_fm_dup.result_, X_dup, k=5, metric="euclidean")
    verify_medoid_result(e_fk_dup.result_, X_dup, k=5, metric="euclidean")
    assert np.array_equal(e_fm_dup.medoid_indices_, e_fk_dup.medoid_indices_)
    assert td_dup >= 0.0


@pytest.mark.tier2
@pytest.mark.parametrize("k_mode", ["1", "n_minus_1", "n"])
def test_r2_canonical_equivalence_k_boundaries(fk_env, verify_medoid_result, k_mode: str):
    fm = _fm()
    X, _ = ou.make_gaussian_blobs(n=24, k=4, d=5, seed=305)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    # Non-zero diagonal on precomputed for k=n-1 and k=n boundary
    D_nz = D.copy()
    np.fill_diagonal(D_nz, np.linspace(0.05, 0.25, 24))

    if k_mode == "1":
        k = 1
        data, metric, is_metric = X, "cosine", None
        _, exact_td = ou.oracle_exact_1medoid(ou.oracle_pairwise_distances(X, metric="cosine"))
    elif k_mode == "n_minus_1":
        k = 23
        data, metric, is_metric = D_nz, "precomputed", False
        _, exact_td = ou.oracle_exact_bruteforce(D_nz, k=23, max_combinations=100)
    else:
        k = 24
        data, metric, is_metric = D_nz, "precomputed", False
        _, exact_td = ou.oracle_exact_bruteforce(D_nz, k=24, max_combinations=100)

    e_fm = fm.FastMedoid(
        n_clusters=k, metric=metric, is_metric=is_metric, device="cpu", random_state=305
    ).fit(data)
    e_fk = fk_env.GeoBanditMedoids(
        n_clusters=k, metric=metric, is_metric=is_metric, device="cpu", random_state=305
    ).fit(data)
    td_fm = verify_medoid_result(e_fm.result_, data, k=k, metric=metric)
    td_fk = verify_medoid_result(e_fk.result_, data, k=k, metric=metric)
    assert np.array_equal(e_fm.medoid_indices_, e_fk.medoid_indices_)
    assert np.isclose(td_fm, exact_td, rtol=1e-9, atol=1e-9)
    assert np.isclose(td_fk, exact_td, rtol=1e-9, atol=1e-9)


@pytest.mark.tier3
def test_r2_canonical_regime1_and_regime3_parity_and_compat_exports(fk_env, verify_medoid_result):
    fm = _fm()
    assert len(fk_env.root_pkg.__all__) == 44
    assert "FastMedoid" not in fk_env.root_pkg.__all__

    # BUG-S3-04a: 1024 < n <= 10_000 Regime 1 parity
    X_r1, _ = ou.make_gaussian_blobs(n=1500, k=6, d=8, seed=306)
    e_fm_r1 = fm.FastMedoid(n_clusters=6, metric="euclidean", device="cpu", random_state=306).fit(X_r1)
    e_fk_r1 = fk_env.GeoBanditMedoids(
        n_clusters=6, metric="euclidean", device="cpu", random_state=306
    ).fit(X_r1)
    td_fm_r1 = verify_medoid_result(e_fm_r1.result_, X_r1, k=6, metric="euclidean")
    verify_medoid_result(e_fk_r1.result_, X_r1, k=6, metric="euclidean")
    assert np.array_equal(e_fm_r1.medoid_indices_, e_fk_r1.medoid_indices_)
    assert np.isclose(td_fm_r1, e_fk_r1.inertia_, rtol=1e-12, atol=1e-12)
    assert e_fm_r1.result_.regime_used == e_fk_r1.result_.regime_used

    # BUG-S3-04b/c: Regime 3 parity
    X_r3, _ = ou.make_high_k_blobs(n=600, k=25, d=8, seed=307)
    e_fm_r3 = fm.FastMedoid(n_clusters=25, metric="euclidean", device="cpu", random_state=307).fit(X_r3)
    e_fk_r3 = fk_env.GeoBanditMedoids(
        n_clusters=25, metric="euclidean", device="cpu", random_state=307
    ).fit(X_r3)
    td_fm_r3 = verify_medoid_result(e_fm_r3.result_, X_r3, k=25, metric="euclidean")
    verify_medoid_result(e_fk_r3.result_, X_r3, k=25, metric="euclidean")
    assert np.array_equal(e_fm_r3.medoid_indices_, e_fk_r3.medoid_indices_)
    assert np.isclose(td_fm_r3, e_fk_r3.inertia_, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# R3: Two-Tier Regime 2 E2E Contract (certified=True vs auto)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_r3_regime2_certified_vs_auto_diagnostics_and_dual_bounds(fk_env, verify_medoid_result):
    fm = _fm()
    X, _ = ou.make_gaussian_blobs(n=12_000, k=6, d=8, spread=0.5, separation=8.0, seed=401)

    # Budget-bounded auto mode (intentional caps trigger budget_bounded=True)
    cfg_auto = fm.RegimeConfig(
        regime1_max_n=2000,
        regime1_high_d_max_n=2000,
        dual_bridge_max_m=256,
        bipartite_full_x_max_ops=50_000,
        dual_bridge_full_x_max_ops=50_000,
        certified=False,
    )
    est_auto = _fit_with_certified(
        fm.FastMedoid,
        X,
        n_clusters=6,
        metric="euclidean",
        epsilon=0.2,
        certified=False,
        cfg=cfg_auto,
        random_state=401,
        extra_kwargs={"backend": "rust"},
    )
    td_auto = verify_medoid_result(est_auto.result_, X, k=6, metric="euclidean")
    diag_auto = est_auto.result_.diagnostics
    for key in R3_NEW_DIAG_KEYS + R3_PRESERVED_DIAG_KEYS:
        assert key in diag_auto, f"Missing Regime 2 diagnostic key {key!r} in auto mode"
    assert diag_auto["certified_requested"] is False
    assert diag_auto["budget_bounded"] is True
    assert diag_auto["guarantee_tier"] == "budget_bounded"
    assert np.isfinite(td_auto)

    # Certified mode enforces full (1+eps) coreset, Bipartite (W, X) PAM & full-X dual upgrade
    cfg_cert = fm.RegimeConfig(
        regime1_max_n=2000,
        regime1_high_d_max_n=2000,
        dual_bridge_max_m=256,
        bipartite_full_x_max_ops=50_000,
        dual_bridge_full_x_max_ops=50_000,
        certified=True,
    )
    est_cert_fm = _fit_with_certified(
        fm.FastMedoid,
        X,
        n_clusters=6,
        metric="euclidean",
        epsilon=0.25,
        certified=True,
        cfg=cfg_cert,
        random_state=401,
        extra_kwargs={"backend": "rust"},
    )
    est_cert_fk = _fit_with_certified(
        fk_env.GeoBanditMedoids,
        X,
        n_clusters=6,
        metric="euclidean",
        epsilon=0.25,
        certified=True,
        cfg=cfg_cert,
        random_state=401,
    )

    td_cert = verify_medoid_result(est_cert_fm.result_, X, k=6, metric="euclidean")
    verify_medoid_result(est_cert_fk.result_, X, k=6, metric="euclidean")
    assert np.array_equal(est_cert_fm.medoid_indices_, est_cert_fk.medoid_indices_)

    diag_cert = est_cert_fm.result_.diagnostics
    for key in R3_NEW_DIAG_KEYS + R3_PRESERVED_DIAG_KEYS:
        assert key in diag_cert, f"Missing Regime 2 diagnostic key {key!r} in certified mode"
    assert diag_cert["certified_requested"] is True
    assert diag_cert["bipartite_full_x_executed"] is True
    assert diag_cert["dual_full_x_executed"] is True
    assert diag_cert["certificate_pool"] == "X"

    dual_lb = float(diag_cert["dual_lower_bound"])
    assert np.isfinite(dual_lb)
    assert dual_lb <= td_cert + 1e-6

    assert diag_cert["is_certified_coreset"] is True
    assert diag_cert["guarantee_tier"] == "certified"
    assert diag_cert["budget_bounded"] is False
    assert (
        int(diag_cert["coreset_size"]) >= int(diag_cert["coreset_sample_bound_m"])
        or int(diag_cert["coreset_size"]) == len(X)
    )
    eff_eps = float(diag_cert["effective_epsilon"])
    assert td_cert <= (1.0 + max(0.25, eff_eps)) * dual_lb + 1e-5


@pytest.mark.tier3
def test_r3_regime2_certified_dual_bound_vs_oracle_lp_and_ilp(fk_env, verify_medoid_result):
    fm = _fm()
    X, _ = ou.make_gaussian_blobs(n=120, k=4, d=6, spread=0.5, separation=7.0, seed=402)
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    lp_lb = ou.oracle_lp_lower_bound(D, k=4)
    _, ilp_opt = ou.oracle_exact_ilp(D, k=4)

    cfg = fm.RegimeConfig(
        regime1_max_n=50,
        regime1_high_d_max_n=50,
        certified=True,
    )
    est = _fit_with_certified(
        fm.FastMedoid,
        X,
        n_clusters=4,
        metric="euclidean",
        epsilon=0.2,
        certified=True,
        cfg=cfg,
        random_state=402,
        extra_kwargs={"backend": "rust"},
    )
    td = verify_medoid_result(est.result_, X, k=4, metric="euclidean")
    diag = est.result_.diagnostics
    assert diag["certified_requested"] is True
    assert diag["bipartite_full_x_executed"] is True
    assert diag["dual_full_x_executed"] is True
    dual_lb = float(diag["dual_lower_bound"])
    # Any valid dual feasible solution of facility-location LP satisfies dual_lb <= LP_opt <= ILP_opt <= TD
    assert dual_lb <= lp_lb + 1e-6
    assert lp_lb <= ilp_opt + 1e-6
    assert ilp_opt <= td + 1e-6


@pytest.mark.tier2
def test_r3_regime2_a3_non_metric_honest_diagnostics(fk_env, verify_medoid_result):
    fm = _fm()
    D_asym = ou.make_asymmetric_dissimilarity(n=60, seed=403)
    cfg = fm.RegimeConfig(regime1_max_n=40, regime1_high_d_max_n=40)
    est = fm.FastMedoid(
        n_clusters=4,
        metric="precomputed",
        is_metric=False,
        method="auto",
        device="cpu",
        backend="rust",
        config=cfg,
        random_state=403,
    ).fit(D_asym)
    td = verify_medoid_result(est.result_, D_asym, k=4, metric="precomputed")
    _, ilp_opt = ou.oracle_exact_ilp(D_asym, k=4, time_limit=120.0)
    assert td <= 1.05 * ilp_opt + 1e-6
    diag = est.result_.diagnostics
    if "is_certified_coreset" in diag:
        assert diag["is_certified_coreset"] is False
    if "guarantee_tier" in diag:
        assert diag["guarantee_tier"] == "budget_bounded"


# ---------------------------------------------------------------------------
# R5: Precision Tiers (auto Higham vs f64) & Config-Driven CUDA Dispatch
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_r5_precision_auto_vs_f64_dc_offset_1e5_and_small_angle_cosine_cpu(verify_medoid_result):
    fm = _fm()

    # 1. 1e5 DC-offset Euclidean at d=128 in forced Regime 2 & Regime 1
    X_off, _ = ou.make_offset_data(
        n=2500, k=8, d=128, offset=1e5, spread=0.5, separation=6.0, seed=501
    )
    X_unshifted = X_off - X_off.mean(axis=0)

    for r1_cap in (1000, 10_000):
        cfg = fm.RegimeConfig(regime1_max_n=r1_cap, regime1_high_d_max_n=r1_cap)
        e_auto = fm.FastMedoid(
            n_clusters=8,
            metric="euclidean",
            device="cpu",
            backend="rust",
            config=cfg,
            ablation=fm.AblationConfig(precision_mode="auto"),
            random_state=501,
        ).fit(X_off)
        e_f64 = fm.FastMedoid(
            n_clusters=8,
            metric="euclidean",
            device="cpu",
            backend="rust",
            config=cfg,
            ablation=fm.AblationConfig(precision_mode="f64"),
            random_state=501,
        ).fit(X_off)
        e_ref = fm.FastMedoid(
            n_clusters=8,
            metric="euclidean",
            device="cpu",
            backend="rust",
            config=cfg,
            ablation=fm.AblationConfig(precision_mode="f64"),
            random_state=501,
        ).fit(X_unshifted)

        td_auto = verify_medoid_result(e_auto.result_, X_off, k=8, metric="euclidean", rtol=1e-3, atol=1e-2)
        td_f64 = verify_medoid_result(e_f64.result_, X_off, k=8, metric="euclidean", rtol=1e-4, atol=1e-3)
        td_ref = verify_medoid_result(e_ref.result_, X_unshifted, k=8, metric="euclidean", rtol=1e-4, atol=1e-3)

        assert abs(td_auto - td_f64) / max(1.0, td_f64) <= 1e-2
        assert abs(td_auto - td_ref) / max(1.0, td_ref) <= 1e-2

    # 2. Small-angle cosine at d=128
    rng = np.random.default_rng(502)
    base = np.zeros((1, 128), dtype=np.float64)
    base[0, 0] = 1.0
    centers = base + rng.normal(0.0, 5e-4, size=(6, 128))
    lbl = np.arange(1500) % 6
    X_cos = centers[lbl] + rng.normal(0.0, 5e-5, size=(1500, 128))

    cfg_cos = fm.RegimeConfig(regime1_max_n=500, regime1_high_d_max_n=500)
    ec_auto = fm.FastMedoid(
        n_clusters=6,
        metric="cosine",
        device="cpu",
        backend="rust",
        config=cfg_cos,
        ablation=fm.AblationConfig(precision_mode="auto"),
        random_state=502,
    ).fit(X_cos)
    ec_f64 = fm.FastMedoid(
        n_clusters=6,
        metric="cosine",
        device="cpu",
        backend="rust",
        config=cfg_cos,
        ablation=fm.AblationConfig(precision_mode="f64"),
        random_state=502,
    ).fit(X_cos)
    td_c_auto = verify_medoid_result(ec_auto.result_, X_cos, k=6, metric="cosine", rtol=1e-4, atol=1e-8)
    td_c_f64 = verify_medoid_result(ec_f64.result_, X_cos, k=6, metric="cosine", rtol=1e-5, atol=1e-9)
    assert abs(td_c_auto - td_c_f64) / max(1e-6, td_c_f64) <= 2e-2

    # 3. Direct pairwise_distances Higham error bound on 1e5 offset & small-angle cosine
    pw_fn = getattr(fm, "_fastmedoid_rs").pairwise_distances
    D_off_auto = pw_fn(X_off[:128], metric="euclidean", precision_mode="auto")
    D_off_exact = ou.oracle_pairwise_distances(X_off[:128], metric="euclidean")
    assert np.allclose(D_off_auto, D_off_exact, rtol=1e-4, atol=1e-4)

    D_cos_auto = pw_fn(X_cos[:128], metric="cosine", precision_mode="auto")
    D_cos_exact = ou.oracle_pairwise_distances(X_cos[:128], metric="cosine")
    assert np.allclose(D_cos_auto, D_cos_exact, rtol=1e-4, atol=1e-7)


@pytest.mark.tier3
@pytest.mark.cuda
def test_r5_precision_auto_vs_f64_dc_offset_and_cosine_cuda(
    verify_medoid_result, cuda_available: bool
):
    if not cuda_available:
        pytest.skip("CUDA device not available")
    fm = _fm()

    X_off, _ = ou.make_offset_data(
        n=5000, k=8, d=128, offset=1e5, spread=0.5, separation=6.0, seed=503
    )
    cfg = fm.RegimeConfig(regime1_max_n=2000, regime1_high_d_max_n=2000)

    e_cuda_auto = fm.FastMedoid(
        n_clusters=8,
        metric="euclidean",
        device="cuda",
        backend="cuda",
        config=cfg,
        ablation=fm.AblationConfig(precision_mode="auto"),
        random_state=503,
    ).fit(X_off)
    e_cuda_f64 = fm.FastMedoid(
        n_clusters=8,
        metric="euclidean",
        device="cuda",
        backend="cuda",
        config=cfg,
        ablation=fm.AblationConfig(precision_mode="f64"),
        random_state=503,
    ).fit(X_off)
    e_cpu_f64 = fm.FastMedoid(
        n_clusters=8,
        metric="euclidean",
        device="cpu",
        backend="rust",
        config=cfg,
        ablation=fm.AblationConfig(precision_mode="f64"),
        random_state=503,
    ).fit(X_off)

    td_ca = verify_medoid_result(e_cuda_auto.result_, X_off, k=8, metric="euclidean", rtol=1e-3, atol=1e-2)
    td_cf = verify_medoid_result(e_cuda_f64.result_, X_off, k=8, metric="euclidean", rtol=1e-4, atol=1e-2)
    td_cpu = verify_medoid_result(e_cpu_f64.result_, X_off, k=8, metric="euclidean", rtol=1e-4, atol=1e-2)
    assert abs(td_ca - td_cpu) / max(1.0, td_cpu) <= 1e-2
    assert abs(td_cf - td_cpu) / max(1.0, td_cpu) <= 1e-2

    # Small-angle cosine on CUDA
    rng = np.random.default_rng(504)
    base = np.zeros((1, 128), dtype=np.float64)
    base[0, 0] = 1.0
    centers = base + rng.normal(0.0, 5e-4, size=(8, 128))
    X_cos = centers[np.arange(4000) % 8] + rng.normal(0.0, 5e-5, size=(4000, 128))

    ec_cuda = fm.FastMedoid(
        n_clusters=8,
        metric="cosine",
        device="cuda",
        backend="cuda",
        config=cfg,
        ablation=fm.AblationConfig(precision_mode="auto"),
        random_state=504,
    ).fit(X_cos)
    ec_cpu = fm.FastMedoid(
        n_clusters=8,
        metric="cosine",
        device="cpu",
        backend="rust",
        config=cfg,
        ablation=fm.AblationConfig(precision_mode="f64"),
        random_state=504,
    ).fit(X_cos)
    td_ccu = verify_medoid_result(ec_cuda.result_, X_cos, k=8, metric="cosine", rtol=1e-3, atol=1e-7)
    td_ccp = verify_medoid_result(ec_cpu.result_, X_cos, k=8, metric="cosine", rtol=1e-5, atol=1e-9)
    assert abs(td_ccu - td_ccp) / max(1e-6, td_ccp) <= 2e-2


@pytest.mark.tier2
@pytest.mark.cuda
def test_r5_config_cuda_crossover_ops_and_regime3_cuda_routing(
    verify_medoid_result, cuda_available: bool
):
    if not cuda_available:
        pytest.skip("CUDA device not available")
    fm = _fm()

    # 1. RegimeConfig(cuda_crossover_ops=...) routing check under device="auto"
    X, _ = ou.make_gaussian_blobs(n=2000, k=8, d=128, seed=505)
    cfg_cpu_forced = fm.RegimeConfig(
        cuda_crossover_ops=10**15,
        cuda_resident_ops=10**15,
    )
    cfg_gpu_forced = fm.RegimeConfig(
        cuda_crossover_ops=10_000,
        cuda_resident_ops=10_000,
    )
    e_hi = fm.FastMedoid(
        n_clusters=8,
        metric="euclidean",
        device="auto",
        backend="auto",
        config=cfg_cpu_forced,
        random_state=505,
    ).fit(X)
    e_lo = fm.FastMedoid(
        n_clusters=8,
        metric="euclidean",
        device="auto",
        backend="auto",
        config=cfg_gpu_forced,
        random_state=505,
    ).fit(X)
    td_hi = verify_medoid_result(e_hi.result_, X, k=8, metric="euclidean", rtol=1e-3, atol=1e-2)
    td_lo = verify_medoid_result(e_lo.result_, X, k=8, metric="euclidean", rtol=1e-3, atol=1e-2)
    assert abs(td_hi - td_lo) / max(1.0, td_hi) <= 2e-2
    assert "cuda" not in e_hi.result_.regime_used.lower()

    # 2. High-d Regime 3 CUDA (BUG-S3-01a) matches CPU TD
    X_r3, _ = ou.make_high_k_blobs(n=1000, k=35, d=128, seed=506)
    e_r3_cuda = fm.FastMedoid(
        n_clusters=35,
        metric="euclidean",
        method="high_k",
        device="cuda",
        backend="cuda",
        random_state=506,
    ).fit(X_r3)
    e_r3_cpu = fm.FastMedoid(
        n_clusters=35,
        metric="euclidean",
        method="high_k",
        device="cpu",
        backend="rust",
        random_state=506,
    ).fit(X_r3)
    td_r3_cuda = verify_medoid_result(e_r3_cuda.result_, X_r3, k=35, metric="euclidean", rtol=1e-3, atol=1e-2)
    td_r3_cpu = verify_medoid_result(e_r3_cpu.result_, X_r3, k=35, metric="euclidean", rtol=1e-4, atol=1e-3)
    assert abs(td_r3_cuda - td_r3_cpu) / max(1.0, td_r3_cpu) <= 5e-2
