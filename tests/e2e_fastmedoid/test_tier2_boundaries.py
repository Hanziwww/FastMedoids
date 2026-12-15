# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 2 E2E tests: Boundaries, ValueError/RuntimeError contracts, A3 safety, DC-offset Higham repair, and edge guards."""

from __future__ import annotations

import builtins
import dataclasses
import importlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import oracle_helpers as oh


def _load_script_module(script_path: Path, mod_name: str) -> Any:
    assert script_path.is_file(), f"Required script missing: {script_path}"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Feature #1: FastMedoid vs GeoBanditMedoids Hyperparameter Validation Parity
# ---------------------------------------------------------------------------


@pytest.mark.tier2
@pytest.mark.parametrize(
    "kwargs",
    [
        {"metric": "minkowski"},
        {"metric": 123},
        {"method": "unknown_solver"},
        {"device": "tpu"},
        {"epsilon": 0.0},
        {"epsilon": -0.05},
        {"epsilon": float("nan")},
        {"epsilon": float("inf")},
        {"epsilon": True},
        {"config": "invalid_config"},
    ],
)
def test_t2_f01_01_hyperparam_validation_parity_with_geobandit(fm_env, fk_env, kwargs: dict[str, Any]):
    X, _ = oh.make_gaussian_blobs(n=20, k=3, d=4, seed=2101)
    with pytest.raises(ValueError):
        fm_env.FastMedoid(n_clusters=3, **kwargs).fit(X)
    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3, **kwargs).fit(X)


@pytest.mark.tier2
@pytest.mark.parametrize(
    "kwargs",
    [
        {"backend": "gpu_magic"},
        {"ablation": "invalid_ablation"},
    ],
)
def test_t2_f01_02_fastmedoid_backend_and_ablation_type_validation(fm_env, kwargs: dict[str, Any]):
    X, _ = oh.make_gaussian_blobs(n=20, k=3, d=4, seed=2102)
    with pytest.raises(ValueError):
        fm_env.FastMedoid(n_clusters=3, **kwargs).fit(X)


# ---------------------------------------------------------------------------
# Feature #2: Baseline Edge Contracts (OneBatchPAM & Missing Optional Deps)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f02_01_onebatch_pam_small_n_clamps_batch_size():
    onebatch_mod = importlib.import_module("onebatch")
    OneBatchPAM = getattr(onebatch_mod, "OneBatchPAM")
    X, _ = oh.make_gaussian_blobs(n=60, k=4, d=6, seed=2101)
    ob = OneBatchPAM(n_medoids=4, distance="euclidean", random_state=2101)
    ob.fit(X)
    meds = np.asarray(ob.medoid_indices_, dtype=np.int64)
    assert meds.shape == (4,) and len(np.unique(meds)) == 4


@pytest.mark.tier2
def test_t2_f02_02_onebatch_pam_large_coordinate_scale_safety():
    onebatch_mod = importlib.import_module("onebatch")
    OneBatchPAM = getattr(onebatch_mod, "OneBatchPAM")
    X, _ = oh.make_offset_data(n=80, k=4, d=6, offset=1e5, seed=2102)
    ob = OneBatchPAM(n_medoids=4, distance="euclidean", random_state=2102)
    ob.fit(X)
    meds = np.asarray(ob.medoid_indices_, dtype=np.int64)
    assert meds.shape == (4,) and len(np.unique(meds)) == 4
    td, _ = oh.oracle_total_deviation(X, meds, metric="euclidean")
    assert np.isfinite(td) and td > 0.0


@pytest.mark.tier2
def test_t2_f02_03_onebatch_wrapper_uses_medoid_indices_and_cosine_zero_norm(fm_repo_root: Path):
    onebatch_mod = importlib.import_module("onebatch")
    OneBatchPAM = getattr(onebatch_mod, "OneBatchPAM")
    X_zero = oh.make_zero_norm_cosine_data(n=80, d=12, seed=2103)
    ob = OneBatchPAM(n_medoids=4, distance="cosine", random_state=2103)
    ob.fit(X_zero)
    ob_meds = np.asarray(ob.medoid_indices_, dtype=np.int64)
    assert ob_meds.shape == (4,) and len(np.unique(ob_meds)) == 4
    td_zero, _ = oh.oracle_total_deviation(X_zero, ob_meds, metric="cosine")
    assert np.isfinite(td_zero) and td_zero >= 0.0

    mod = _load_script_module(fm_repo_root / "benchmarks" / "run_benchmarks.py", "fm_run_benchmarks")
    ob_methods = [m for m in mod.AVAILABLE_METHODS if "onebatch" in m]
    assert len(ob_methods) >= 1, "AVAILABLE_METHODS must include onebatch_pam per R5"
    ob_method = ob_methods[0]
    payload = mod.run_benchmark_suite(
        suite="standard",
        regimes="small",
        n_list=[80],
        k_list=[4],
        d_list=[12],
        metrics=["cosine"],
        methods=[ob_method],
        repeats=1,
        seed=2103,
        max_dense_n=500,
        quick=False,
    )
    assert len(payload["records"]) == 1
    rec = payload["records"][0]
    assert rec["status"] == "ok"
    assert rec["valid_medoids"] is True
    assert np.isfinite(rec["oracle_total_deviation"])


@pytest.mark.tier2
def test_t2_f02_04_missing_optional_dependency_emits_skipped_not_installed(
    fm_repo_root: Path, monkeypatch
):
    mod = _load_script_module(fm_repo_root / "benchmarks" / "run_benchmarks.py", "fm_run_benchmarks")
    blocked_pkgs = {"kmedoids", "pyclustering", "onebatch", "banditpam", "highspy"}
    for mod_name in list(sys.modules):
        if mod_name.split(".")[0] in blocked_pkgs:
            monkeypatch.setitem(sys.modules, mod_name, None)

    real_import = builtins.__import__

    def _blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".")[0] in blocked_pkgs:
            raise ImportError(f"Simulated missing optional package: {name}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    opt_methods = [
        m
        for m in mod.AVAILABLE_METHODS
        if m in ("kmedoids_fasterpam", "kmedoids_fastpam1", "kmedoids_pam", "pyclustering_pam")
        or "onebatch" in m
        or m.startswith("banditpam")
    ]
    assert len(opt_methods) >= 2
    payload = mod.run_benchmark_suite(
        suite="standard",
        regimes="small",
        n_list=[30],
        k_list=[3],
        d_list=[4],
        metrics=["euclidean"],
        methods=opt_methods,
        repeats=1,
        seed=42,
        max_dense_n=500,
        quick=False,
    )
    assert len(payload["records"]) == len(opt_methods)
    assert all(r["status"] == "skipped_not_installed" for r in payload["records"])


# ---------------------------------------------------------------------------
# Feature #3: X, D, k, Weights, RandomState, Certification & Cosine Rules
# ---------------------------------------------------------------------------


@pytest.mark.tier2
@pytest.mark.parametrize(
    "bad_x_factory",
    [
        lambda: np.ones(10, dtype=np.float64),
        lambda: np.ones((2, 3, 4), dtype=np.float64),
        lambda: np.empty((0, 4), dtype=np.float64),
        lambda: np.empty((4, 0), dtype=np.float64),
        lambda: np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]]),
        lambda: np.array([[1.0, np.inf], [2.0, 3.0], [4.0, 5.0]]),
        lambda: np.array([[True, False], [False, True], [True, True]]),
        lambda: np.array([["a", "b"], ["c", "d"], ["e", "f"]], dtype=object),
    ],
)
def test_t2_f03_01_invalid_X_raises_value_error(fm_env, bad_x_factory):
    est = fm_env.FastMedoid(n_clusters=2, metric="euclidean", backend="rust")
    with pytest.raises(ValueError):
        est.fit(bad_x_factory())


@pytest.mark.tier2
@pytest.mark.parametrize(
    "bad_d_factory",
    [
        lambda: np.zeros((4, 5), dtype=np.float64),
        lambda: np.empty((0, 0), dtype=np.float64),
        lambda: np.array([[0.0, np.nan, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]),
        lambda: np.array([[0.0, np.inf, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]),
        lambda: np.array([[0.0, -1e-6, 1.0], [-1e-6, 0.0, 1.0], [1.0, 1.0, 0.0]]),
    ],
)
def test_t2_f03_02_invalid_D_raises_value_error(fm_env, bad_d_factory):
    est = fm_env.FastMedoid(n_clusters=2, metric="precomputed", backend="rust")
    with pytest.raises(ValueError):
        est.fit(bad_d_factory())


@pytest.mark.tier2
def test_t2_f03_03_precomputed_tiny_negative_noise_clamped(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=20, k=3, d=4, seed=2303)
    D = oh.oracle_pairwise_distances(X, metric="euclidean")
    D[0, 1] = -1e-15
    D[1, 0] = -1e-15
    est = fm_env.FastMedoid(n_clusters=3, metric="precomputed", is_metric=False, backend="rust")
    est.fit(D)
    fm_verify_estimator_fit(est, np.maximum(D, 0.0), k=3, metric="precomputed")


@pytest.mark.tier2
@pytest.mark.parametrize("bad_k", [0, -1, 100, True, 2.5])
def test_t2_f03_04_invalid_k_raises_value_error(fm_env, bad_k):
    X, _ = oh.make_gaussian_blobs(n=20, k=3, d=4, seed=2304)
    with pytest.raises(ValueError):
        fm_env.FastMedoid(n_clusters=bad_k, metric="euclidean", backend="rust").fit(X)


@pytest.mark.tier2
@pytest.mark.parametrize(
    "bad_w_factory",
    [
        lambda n: np.ones((n, 1), dtype=np.float64),
        lambda n: np.ones(n - 1, dtype=np.float64),
        lambda n: np.array([-1.0] + [1.0] * (n - 1)),
        lambda n: np.array([np.nan] + [1.0] * (n - 1)),
        lambda n: np.array([np.inf] + [1.0] * (n - 1)),
        lambda n: np.zeros(n, dtype=np.float64),
    ],
)
def test_t2_f03_05_invalid_sample_weight_raises_value_error(fm_env, bad_w_factory):
    X, _ = oh.make_gaussian_blobs(n=20, k=3, d=4, seed=2305)
    est = fm_env.FastMedoid(n_clusters=3, metric="euclidean", backend="rust")
    with pytest.raises(ValueError):
        est.fit(X, sample_weight=bad_w_factory(20))


@pytest.mark.tier2
def test_t2_f03_06_partial_zero_weights_and_heavy_pareto_skew(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=24, k=3, d=4, seed=2306)
    D = oh.oracle_pairwise_distances(X, metric="euclidean")
    w = np.ones(24, dtype=np.float64)
    w[:12] = 0.0
    w[12:16] = 1e4
    est = fm_env.FastMedoid(n_clusters=3, metric="euclidean", backend="rust", random_state=2306)
    est.fit(X, sample_weight=w)
    td = fm_verify_estimator_fit(est, X, k=3, metric="euclidean", sample_weight=w)
    _, ilp_td = oh.oracle_exact_ilp(D, k=3, sample_weight=w)
    assert td <= 1.05 * ilp_td + 1e-6


@pytest.mark.tier2
@pytest.mark.parametrize("bad_rng", [True, "seed_str"])
def test_t2_f03_07_invalid_random_state_raises_value_error(fm_env, bad_rng):
    X, _ = oh.make_gaussian_blobs(n=20, k=3, d=4, seed=2307)
    with pytest.raises(ValueError):
        fm_env.FastMedoid(n_clusters=3, metric="euclidean", random_state=bad_rng).fit(X)


@pytest.mark.tier2
@pytest.mark.parametrize(
    ("metric", "is_metric"),
    [
        ("sqeuclidean", True),
        ("cosine", True),
        ("euclidean", "yes"),
        ("euclidean", 1),
    ],
)
def test_t2_f03_08_invalid_is_metric_certification_raises_value_error(fm_env, metric: str, is_metric: Any):
    X, _ = oh.make_gaussian_blobs(n=20, k=3, d=4, seed=2308)
    with pytest.raises(ValueError):
        fm_env.FastMedoid(n_clusters=3, metric=metric, is_metric=is_metric).fit(X)


@pytest.mark.tier2
def test_t2_f03_09_precomputed_metric_certification_rejects_asymmetric_nonzero_diag_triangle(fm_env):
    # Asymmetric D with is_metric=True
    D_asym = oh.make_asymmetric_dissimilarity(n=16, seed=2309)
    with pytest.raises(ValueError):
        fm_env.FastMedoid(n_clusters=3, metric="precomputed", is_metric=True).fit(D_asym)

    # Non-zero diagonal with is_metric=True
    X, _ = oh.make_gaussian_blobs(n=16, k=3, d=4, seed=2309)
    D_diag = oh.oracle_pairwise_distances(X, metric="euclidean")
    D_diag[0, 0] = 0.5
    with pytest.raises(ValueError):
        fm_env.FastMedoid(n_clusters=3, metric="precomputed", is_metric=True).fit(D_diag)

    # Triangle violation with is_metric=True
    D_tri = oh.make_triangle_violation_matrix(n=16, seed=2309)
    with pytest.raises(ValueError):
        fm_env.FastMedoid(n_clusters=3, metric="precomputed", is_metric=True).fit(D_tri)


@pytest.mark.tier2
def test_t2_f03_10_precomputed_with_coreset_method_raises_value_error(fm_env):
    X, _ = oh.make_gaussian_blobs(n=24, k=3, d=4, seed=2310)
    D = oh.oracle_pairwise_distances(X, metric="euclidean")
    with pytest.raises(ValueError):
        fm_env.FastMedoid(n_clusters=3, metric="precomputed", method="coreset").fit(D)


@pytest.mark.tier2
@pytest.mark.parametrize("backend", ["rust", "python"])
def test_t2_f03_11_cosine_zero_norm_and_subnormal_rows(fm_env, fm_verify_estimator_fit, backend: str):
    X = oh.make_zero_norm_cosine_data(n=100, d=16, seed=2311)
    for k in (1, 5, 12):
        est = fm_env.FastMedoid(n_clusters=k, metric="cosine", backend=backend, random_state=2311)
        est.fit(X)
        fm_verify_estimator_fit(est, X, k=k, metric="cosine")


@pytest.mark.tier2
@pytest.mark.parametrize("n_unique,k", [(3, 5), (5, 5), (12, 4)])
def test_t2_f03_12_duplicate_deduplication_and_negative_zero(
    fm_env, fm_verify_estimator_fit, n_unique: int, k: int
):
    X = oh.make_duplicate_heavy_data(n=100, n_unique=n_unique, d=6, seed=2312)
    X[0] = np.where(X[0] == 0.0, -0.0, X[0])
    est = fm_env.FastMedoid(n_clusters=k, metric="euclidean", backend="rust", random_state=2312)
    est.fit(X)
    td = fm_verify_estimator_fit(est, X, k=k, metric="euclidean")
    if n_unique <= k:
        assert np.isclose(td, 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Features #4-#9: Regime Boundaries, Strict A3, DC Offset & Adversarial Traps
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f04_01_minimal_n1_k1_exact(fm_env, fm_verify_estimator_fit):
    X = np.array([[3.14, -2.71, 0.5]], dtype=np.float64)
    est = fm_env.FastMedoid(n_clusters=1, metric="euclidean", backend="rust", random_state=2401)
    est.fit(X)
    td = fm_verify_estimator_fit(est, X, k=1, metric="euclidean")
    assert np.isclose(td, 0.0, atol=1e-12)


@pytest.mark.tier2
@pytest.mark.parametrize(
    ("n", "k", "d"),
    [
        (500, 23, 8),   # Just below high_k_min_n=500
        (501, 23, 8),   # Just above high_k_min_n=500 with k >= ceil(sqrt(501))
        (200, 5, 32),   # At regime1_high_d_threshold=32
        (200, 5, 33),   # Just above threshold=32
    ],
)
def test_t2_f08_01_regime_crossover_boundaries(fm_env, fm_verify_estimator_fit, n: int, k: int, d: int):
    X, _ = oh.make_gaussian_blobs(n=n, k=k, d=d, seed=2801)
    est = fm_env.FastMedoid(n_clusters=k, metric="euclidean", backend="rust", random_state=2801)
    est.fit(X)
    fm_verify_estimator_fit(est, X, k=k, metric="euclidean")


@pytest.mark.tier2
@pytest.mark.parametrize(
    ("scenario", "n", "k", "d"),
    [
        ("regime1_euclidean_a3", 180, 4, 6),
        ("regime2_coreset_a3_fallback", 260, 4, 8),
        ("regime3_highk_a3", 550, 25, 8),
    ],
)
def test_t2_f06_01_strict_a3_is_metric_false_safety(
    fm_env, fm_verify_estimator_fit, scenario: str, n: int, k: int, d: int
):
    X, _ = oh.make_gaussian_blobs(n=n, k=k, d=d, seed=2601)
    method = "coreset" if scenario == "regime2_coreset_a3_fallback" else "auto"
    est = fm_env.FastMedoid(
        n_clusters=k, metric="euclidean", method=method, is_metric=False, backend="rust", random_state=2601
    )
    est.fit(X)
    fm_verify_estimator_fit(est, X, k=k, metric="euclidean")


@pytest.mark.tier2
def test_t2_f06_02_strict_a3_planted_triangle_trap_precomputed(fm_env, fm_verify_estimator_fit):
    D = oh.make_triangle_violation_matrix(n=32, seed=2602)
    _, ilp_td = oh.oracle_exact_ilp(D, k=3)
    est = fm_env.FastMedoid(
        n_clusters=3, metric="precomputed", is_metric=False, backend="rust", random_state=2602
    )
    est.fit(D)
    td = fm_verify_estimator_fit(est, D, k=3, metric="precomputed")
    assert td <= 1.05 * ilp_td + 1e-6


@pytest.mark.tier2
@pytest.mark.parametrize(
    ("offset", "dtype", "metric"),
    [
        (1e5, np.float64, "euclidean"),
        (1e6, np.float64, "sqeuclidean"),
        (1e5, np.float32, "euclidean"),
        (1e6, np.float64, "chebyshev"),
    ],
)
def test_t2_f09_01_extreme_dc_offset_no_cancellation(
    fm_env, fm_verify_estimator_fit, offset: float, dtype: Any, metric: str
):
    X_base, _ = oh.make_gaussian_blobs(n=120, k=4, d=8, seed=2901)
    X_shift = (X_base + offset).astype(dtype)
    est_base = fm_env.FastMedoid(n_clusters=4, metric=metric, backend="rust", random_state=2901).fit(
        X_base
    )
    est_shift = fm_env.FastMedoid(n_clusters=4, metric=metric, backend="rust", random_state=2901).fit(
        X_shift
    )
    rtol = 1e-3 if dtype == np.float32 else 1e-5
    atol = 1e-2 if dtype == np.float32 else 1e-5
    td_shift = fm_verify_estimator_fit(
        est_shift, X_shift.astype(np.float64), k=4, metric=metric, rtol=rtol, atol=atol
    )
    assert td_shift <= 1.05 * est_base.inertia_ + 1e-2


@pytest.mark.tier2
def test_t2_f08_02_outlier_01pct_and_arya_trap(fm_env, fm_verify_estimator_fit):
    X_out, _ = oh.make_outlier_cluster_data(n_main=998, n_outlier=2, d=8, outlier_dist=1000.0, seed=2802)
    est_out = fm_env.FastMedoid(n_clusters=3, metric="euclidean", backend="rust", random_state=2802).fit(
        X_out
    )
    fm_verify_estimator_fit(est_out, X_out, k=3, metric="euclidean")

    X_arya = oh.make_arya_1swap_trap(n=310, k=10, d=2, seed=2802)
    est_arya = fm_env.FastMedoid(
        n_clusters=10, metric="euclidean", backend="rust", random_state=2802
    ).fit(X_arya)
    td_arya = fm_verify_estimator_fit(est_arya, X_arya, k=10, metric="euclidean")
    D_arya = oh.oracle_pairwise_distances(X_arya, metric="euclidean")
    _, td_pam, _ = oh.oracle_classic_pam(D_arya, k=10)
    assert td_arya <= td_pam + 1e-6


# ---------------------------------------------------------------------------
# Feature #10: CUDA Higham Cancellation, Zero-Norm Cosine & Fallback Contracts
# ---------------------------------------------------------------------------


@pytest.mark.tier2
@pytest.mark.cuda
@pytest.mark.parametrize(("offset", "metric"), [(1e5, "euclidean"), (1e6, "sqeuclidean")])
def test_t2_f10_01_cuda_dc_offset_higham_cancellation_repair(
    fm_env, fm_cuda_available: bool, fm_verify_estimator_fit, offset: float, metric: str
):
    assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    X_base, _ = oh.make_gaussian_blobs(n=256, k=4, d=64, seed=3001)
    X_shift = X_base + offset

    # Confirm naive float32 ||x||^2 + ||y||^2 - 2 x.y suffers catastrophic cancellation
    X32 = X_shift.astype(np.float32)
    n32 = np.sum(X32 * X32, axis=1)
    naive_d2 = n32[:, None] + n32[None, :] - 2.0 * (X32 @ X32.T)
    D_true_sq = oh.oracle_pairwise_distances(X_shift, metric="sqeuclidean")
    assert np.max(np.abs(naive_d2.astype(np.float64) - D_true_sq)) > 0.1

    est = fm_env.FastMedoid(
        n_clusters=4, metric=metric, device="cuda", backend="cuda", random_state=3001
    )
    est.fit(X_shift)
    td_cuda = fm_verify_estimator_fit(est, X_shift, k=4, metric=metric, rtol=1e-4, atol=1e-2)
    est_base = fm_env.FastMedoid(
        n_clusters=4, metric=metric, device="cpu", backend="rust", random_state=3001
    ).fit(X_base)
    assert td_cuda <= 1.02 * est_base.inertia_ + 1e-2


@pytest.mark.tier2
@pytest.mark.cuda
def test_t2_f10_02_cuda_cosine_zero_norm_and_near_collinear(
    fm_env, fm_cuda_available: bool, fm_verify_estimator_fit
):
    assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    X = oh.make_zero_norm_cosine_data(n=256, d=64, seed=3002)
    est = fm_env.FastMedoid(
        n_clusters=6, metric="cosine", device="cuda", backend="cuda", random_state=3002
    )
    est.fit(X)
    fm_verify_estimator_fit(est, X, k=6, metric="cosine", rtol=1e-4, atol=1e-4)


@pytest.mark.tier2
@pytest.mark.parametrize("metric", ["manhattan", "chebyshev", "precomputed"])
def test_t2_f10_03_cuda_graceful_cpu_fallback_for_non_gemm_metrics(
    fm_env, fm_verify_estimator_fit, metric: str
):
    X, _ = oh.make_gaussian_blobs(n=64, k=4, d=8, seed=3003)
    D_or_X = oh.oracle_pairwise_distances(X, metric="euclidean") if metric == "precomputed" else X
    est = fm_env.FastMedoid(
        n_clusters=4,
        metric=metric,
        device="cuda",
        backend="auto",
        is_metric=True if metric == "precomputed" else None,
        random_state=3003,
    )
    est.fit(D_or_X)
    fm_verify_estimator_fit(est, D_or_X, k=4, metric=metric)


@pytest.mark.tier2
def test_t2_f10_04_cuda_auto_below_crossover_and_cpu_forced(fm_env, fm_verify_estimator_fit):
    X_small, _ = oh.make_gaussian_blobs(n=64, k=4, d=8, seed=3004)
    est_small = fm_env.FastMedoid(
        n_clusters=4, metric="euclidean", device="auto", backend="auto", random_state=3004
    ).fit(X_small)
    fm_verify_estimator_fit(est_small, X_small, k=4, metric="euclidean")

    X_hd, _ = oh.make_gaussian_blobs(n=400, k=4, d=128, seed=3004)
    est_cpu = fm_env.FastMedoid(
        n_clusters=4, metric="euclidean", device="cpu", backend="rust", random_state=3004
    ).fit(X_hd)
    fm_verify_estimator_fit(est_cpu, X_hd, k=4, metric="euclidean")


@pytest.mark.tier2
def test_t2_f10_05_device_cuda_unavailable_raises_runtime_error(
    fm_env, fm_repo_root: Path, monkeypatch
):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    py_code = (
        "import numpy as np; "
        "from fastmedoid import FastMedoid; "
        "X = np.random.default_rng(3005).normal(size=(64, 16)); "
        "FastMedoid(n_clusters=3, metric='euclidean', device='cuda', backend='auto').fit(X)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", py_code],
        cwd=str(fm_repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, f"Expected CUDA-unavailable subprocess failure, got rc=0: {proc.stdout}"
    assert "RuntimeError" in proc.stderr or "ValueError" in proc.stderr, proc.stderr

    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    X, _ = oh.make_gaussian_blobs(n=64, k=4, d=16, seed=3005)
    est = fm_env.FastMedoid(n_clusters=4, metric="euclidean", device="cuda", backend="python")
    with pytest.raises(RuntimeError):
        est.fit(X)


# ---------------------------------------------------------------------------
# Feature #11: Ablation Edge Cases & A3 Safety
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f11_01_ablation_all_optional_pillars_disabled_still_valid(fm_env, fm_verify_estimator_fit):
    ab_cls = fm_env.AblationConfig
    ab = ab_cls()
    field_names = (
        [f.name for f in dataclasses.fields(ab)]
        if dataclasses.is_dataclass(ab)
        else list(vars(ab).keys())
    )
    updates: dict[str, Any] = {}
    for name in field_names:
        val = getattr(ab, name)
        if isinstance(val, bool) and (name.startswith("use_") or name.startswith("enable_") or "escape" in name):
            updates[name] = False
    assert len(updates) >= 1
    if dataclasses.is_dataclass(ab):
        ab = dataclasses.replace(ab, **updates)
    else:
        for k_u, v_u in updates.items():
            setattr(ab, k_u, v_u)
    X, _ = oh.make_gaussian_blobs(n=180, k=5, d=8, seed=3101)
    est = fm_env.FastMedoid(
        n_clusters=5, metric="euclidean", backend="rust", ablation=ab, random_state=3101
    )
    est.fit(X)
    fm_verify_estimator_fit(est, X, k=5, metric="euclidean")


@pytest.mark.tier2
def test_t2_f11_02_ablation_a3_disables_metric_pruning_on_triangle_trap(fm_env, fm_verify_estimator_fit):
    D = oh.make_triangle_violation_matrix(n=32, seed=3102)
    ab = fm_env.AblationConfig()
    est = fm_env.FastMedoid(
        n_clusters=3,
        metric="precomputed",
        is_metric=False,
        backend="rust",
        ablation=ab,
        random_state=3102,
    )
    est.fit(D)
    td = fm_verify_estimator_fit(est, D, k=3, metric="precomputed")
    _, ilp_td = oh.oracle_exact_ilp(D, k=3)
    assert td <= 1.05 * ilp_td + 1e-6


# ---------------------------------------------------------------------------
# Feature #12: Benchmark Suite OOM, ILP Cap, Weights, Timeout & Dataset Guards
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f12_01_benchmark_o_n2_memory_cap_skip(fm_repo_root: Path):
    mod = _load_script_module(fm_repo_root / "benchmarks" / "run_benchmarks.py", "fm_run_benchmarks")
    payload = mod.run_benchmark_suite(
        suite="standard",
        regimes="small",
        n_list=[120],
        k_list=[4],
        d_list=[4],
        metrics=["precomputed"],
        methods=["fast_pam1"],
        repeats=1,
        seed=42,
        max_dense_n=50,
        quick=False,
    )
    assert payload["records"][0]["status"] == "skipped_o_n2_memory_cap"


@pytest.mark.tier2
def test_t2_f12_02_benchmark_ilp_n_cap_and_k_ge_n_skip(fm_repo_root: Path):
    mod = _load_script_module(fm_repo_root / "benchmarks" / "run_benchmarks.py", "fm_run_benchmarks")
    if "highs_ilp" in mod.AVAILABLE_METHODS:
        payload_ilp = mod.run_benchmark_suite(
            suite="standard",
            regimes="small",
            n_list=[80],
            k_list=[4],
            d_list=[4],
            metrics=["euclidean"],
            methods=["highs_ilp"],
            repeats=1,
            seed=42,
            max_dense_n=500,
            quick=False,
        )
        assert len(payload_ilp["records"]) == 1
        assert payload_ilp["records"][0]["status"] in ("skipped_ilp_n_cap", "skipped_not_installed")

    payload_k = mod.run_benchmark_suite(
        suite="standard",
        regimes="small",
        n_list=[10],
        k_list=[11],
        d_list=[4],
        metrics=["euclidean"],
        methods=["fast_pam1"],
        repeats=1,
        seed=42,
        max_dense_n=500,
        quick=False,
    )
    assert payload_k["records"] == [] or all(
        r["status"] == "skipped_k_ge_n" for r in payload_k["records"]
    )


@pytest.mark.tier2
def test_t2_f12_03_benchmark_weighted_skip_for_external_methods(fm_repo_root: Path):
    mod = _load_script_module(fm_repo_root / "benchmarks" / "run_benchmarks.py", "fm_run_benchmarks")
    payload = mod.run_benchmark_suite(
        suite="hard",
        n_list=[60],
        metrics=["euclidean"],
        methods=["kmedoids_fasterpam"],
        repeats=1,
        seed=42,
        max_dense_n=500,
        quick=True,
    )
    pareto_recs = [r for r in payload["records"] if r["dataset_tag"] == "pareto_heavy_weights"]
    assert len(pareto_recs) == 1
    assert pareto_recs[0]["status"] == "skipped_weights_unsupported"


@pytest.mark.tier2
def test_t2_f12_04_benchmark_unknown_method_raises_value_error(fm_repo_root: Path):
    mod = _load_script_module(fm_repo_root / "benchmarks" / "run_benchmarks.py", "fm_run_benchmarks")
    with pytest.raises(ValueError):
        mod.run_benchmark_suite(methods=["not_a_real_method"], quick=True)


@pytest.mark.tier2
def test_t2_f12_05_realworld_datasets_unknown_name_raises_value_error(fm_repo_root: Path):
    rw_mod = _load_script_module(
        fm_repo_root / "benchmarks" / "realworld_datasets.py", "fm_realworld_datasets"
    )
    loader = (
        getattr(rw_mod, "load_realworld_dataset", None)
        or getattr(rw_mod, "load_dataset", None)
        or getattr(rw_mod, "get_dataset", None)
    )
    assert callable(loader)
    with pytest.raises(ValueError):
        loader("nonexistent_dataset_xyz_999")
