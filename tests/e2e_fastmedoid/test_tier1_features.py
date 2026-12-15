# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 E2E tests: Standalone oracle checks + Features #1-#12 happy-path verification.

Progressive readiness:
- Zero top-level imports of `fastmedoid`, `fast_kmedoids`, or `torch`.
- `-m oracle` runs completely standalone using only `oracle_helpers.py`.
- `-m tier1` fails loudly if any contracted FastMedoid module, export, Rust extension,
  CUDA capability, ablation runner, or benchmark wrapper is missing.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import importlib.util
import inspect
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import oracle_helpers as oh


# ---------------------------------------------------------------------------
# Helper utilities (lazy loaders, zero top-level fastmedoid/torch imports)
# ---------------------------------------------------------------------------


def _load_script_module(script_path: Path, mod_name: str) -> Any:
    assert script_path.is_file(), f"Required script missing: {script_path}"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _find_ablation_fields(ab_cls: Any, keywords: tuple[str, ...]) -> list[str]:
    if dataclasses.is_dataclass(ab_cls):
        names = [f.name for f in dataclasses.fields(ab_cls)]
    else:
        inst = ab_cls()
        names = [k for k in vars(inst).keys() if not k.startswith("_")]
    return [n for n in names if any(kw in n.lower() for kw in keywords)]


# ---------------------------------------------------------------------------
# Standalone Oracle Self-Checks (@pytest.mark.oracle)
# ---------------------------------------------------------------------------


@pytest.mark.oracle
def test_oracle_pairwise_distances_exact_and_zero_norm_cosine():
    X = oh.make_zero_norm_cosine_data(n=24, d=12, seed=11)
    D_cos = oh.oracle_pairwise_distances(X, metric="cosine")
    assert D_cos.shape == (24, 24)
    assert D_cos.dtype == np.float64
    assert np.all(np.isfinite(D_cos))
    # Zero rows at 12..19 (exact zeros, -0.0, 1e-16)
    assert np.allclose(D_cos[12:20, 12:20], 0.0, atol=1e-15)
    assert np.allclose(D_cos[12:20, 0:12], 1.0, atol=1e-15)
    assert np.allclose(D_cos[0:12, 12:20], 1.0, atol=1e-15)


@pytest.mark.oracle
def test_oracle_bruteforce_vs_ilp_and_lp_bound():
    X, _ = oh.make_gaussian_blobs(n=14, k=3, d=4, spread=0.6, separation=6.0, seed=5)
    D = oh.oracle_pairwise_distances(X, metric="euclidean")
    m_bf, cost_bf = oh.oracle_exact_bruteforce(D, k=3)
    m_ilp, cost_ilp = oh.oracle_exact_ilp(D, k=3)
    lp_lb = oh.oracle_lp_lower_bound(D, k=3)
    assert len(m_bf) == 3 and len(m_ilp) == 3
    assert np.isclose(cost_bf, cost_ilp, rtol=1e-9, atol=1e-9)
    assert lp_lb <= cost_bf + 1e-9


@pytest.mark.oracle
def test_oracle_classic_pam_monotone_and_exact_1medoid():
    X, _ = oh.make_gaussian_blobs(n=40, k=4, d=6, seed=13)
    D = oh.oracle_pairwise_distances(X, metric="manhattan")
    idx1, cost1 = oh.oracle_exact_1medoid(D)
    m_pam, cost_pam, trace = oh.oracle_classic_pam(D, k=4)
    assert 0 <= idx1 < 40 and cost1 > 0.0
    assert len(m_pam) == 4
    deltas = [step[2] for step in trace]
    assert all(d < 0.0 for d in deltas)
    costs = [step[3] for step in trace]
    assert costs == sorted(costs, reverse=True)
    recomputed, _ = oh.oracle_total_deviation(D, m_pam, metric="precomputed")
    assert np.isclose(cost_pam, recomputed, rtol=1e-12, atol=1e-12)


@pytest.mark.oracle
def test_oracle_chunked_total_deviation_matches_dense():
    X, _ = oh.make_gaussian_blobs(n=120, k=5, d=8, seed=17)
    D = oh.oracle_pairwise_distances(X, metric="euclidean")
    meds = np.array([0, 15, 33, 72, 111], dtype=np.int64)
    w = oh.make_pareto_weights(120, seed=17)
    td_dense, lbl_dense = oh.oracle_total_deviation(D, meds, metric="precomputed", sample_weight=w)
    td_chunk, lbl_chunk = oh.oracle_total_deviation(
        X, meds, metric="euclidean", sample_weight=w, chunk_size=17
    )
    assert np.isclose(td_dense, td_chunk, rtol=1e-12, atol=1e-12)
    assert np.array_equal(lbl_dense, lbl_chunk)


@pytest.mark.oracle
def test_oracle_offset_1e6_no_cancellation():
    X_base, _ = oh.make_gaussian_blobs(n=60, k=3, d=6, seed=21)
    X_shift = X_base + 1e6
    D_base = oh.oracle_pairwise_distances(X_base, metric="euclidean")
    D_shift = oh.oracle_pairwise_distances(X_shift, metric="euclidean")
    assert np.allclose(D_base, D_shift, rtol=1e-9, atol=1e-9)


@pytest.mark.oracle
def test_oracle_asymmetric_and_weighted_invariants():
    D = oh.make_asymmetric_dissimilarity(n=16, seed=9)
    w = oh.make_pareto_weights(16, seed=9)
    m_bf, cost_bf = oh.oracle_exact_bruteforce(D, k=3, sample_weight=w)
    m_ilp, cost_ilp = oh.oracle_exact_ilp(D, k=3, sample_weight=w)
    assert np.isclose(cost_bf, cost_ilp, rtol=1e-9, atol=1e-9)
    assert len(np.unique(m_bf)) == 3


# ---------------------------------------------------------------------------
# Feature #1: Unified FastMedoid Naming & fast_kmedoids Compatibility
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_f01_01_fastmedoid_public_exports_and_signature(fm_env):
    for sym in (
        "FastMedoid",
        "RegimeConfig",
        "MedoidResult",
        "CoresetResult",
        "DualBridgeResult",
        "AblationConfig",
    ):
        assert hasattr(fm_env.root_pkg, sym), f"fastmedoid missing export {sym!r}"

    sig = inspect.signature(fm_env.FastMedoid.__init__)
    params = list(sig.parameters.keys())
    for expected in (
        "n_clusters",
        "metric",
        "method",
        "epsilon",
        "device",
        "backend",
        "is_metric",
        "random_state",
        "config",
        "ablation",
    ):
        assert expected in params, f"FastMedoid.__init__ missing parameter {expected!r}"


@pytest.mark.tier1
def test_t1_f01_02_fastmedoid_fit_and_fit_predict_contract(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=90, k=3, d=6, seed=101)
    est = fm_env.FastMedoid(n_clusters=3, metric="euclidean", random_state=101)
    fitted = est.fit(X)
    assert fitted is est
    fm_verify_estimator_fit(est, X, k=3, metric="euclidean")

    est2 = fm_env.FastMedoid(n_clusters=3, metric="euclidean", random_state=101)
    labels = est2.fit_predict(X)
    assert isinstance(labels, np.ndarray)
    assert np.issubdtype(labels.dtype, np.integer)
    assert labels.shape == (90,)
    assert np.array_equal(labels, est2.labels_)


@pytest.mark.tier1
def test_t1_f01_03_fast_kmedoids_44_exports_and_12_submodules(fk_env):
    expected_44 = [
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
    ]
    all_exports = list(fk_env.root_pkg.__all__)
    assert len(all_exports) == 44, f"Expected 44 exports in fast_kmedoids.__all__, got {len(all_exports)}"
    assert set(all_exports) == set(expected_44)
    for sym in expected_44:
        assert hasattr(fk_env.root_pkg, sym), f"fast_kmedoids missing {sym!r}"

    for sub in (
        "types",
        "metrics",
        "backends",
        "backends.gemm_tiled",
        "backends.simd_kernels",
        "exact",
        "oracles",
        "pruning",
        "coreset",
        "snapping",
        "bandit",
        "high_k",
        "router",
    ):
        mod = fk_env.module(sub)
        assert mod is not None


@pytest.mark.tier1
def test_t1_f01_04_regime_config_34_fields_and_defaults(fk_env, fm_env):
    fk_cfg_cls = fk_env.module("types").RegimeConfig
    fm_cfg_cls = fm_env.RegimeConfig
    fk_fields = {f.name: f.default for f in dataclasses.fields(fk_cfg_cls)}
    assert len(fk_fields) == 34, f"Expected 34 RegimeConfig fields, got {len(fk_fields)}"
    assert fk_fields["certified"] is False
    assert fk_fields["regime1_max_n"] == 25_000
    assert fk_fields["high_k_threshold"] == 250
    assert fk_fields["trishell_min_n"] == 10_000
    assert fk_fields["tie_budget"] == 500
    assert fk_fields["bandit_top_q"] == 64

    fm_cfg = fm_cfg_cls()
    assert fm_cfg.certified is False
    for name, val in fk_fields.items():
        if val is not dataclasses.MISSING:
            assert hasattr(fm_cfg, name), f"fastmedoid.RegimeConfig missing {name!r}"


@pytest.mark.tier1
def test_t1_f01_05_fast_kmedoids_geobandit_compat_and_stack_hygiene(
    fk_env, fm_repo_root: Path, fm_verify_estimator_fit
):
    X, _ = oh.make_gaussian_blobs(n=80, k=4, d=6, seed=105)
    est = fk_env.GeoBanditMedoids(n_clusters=4, metric="euclidean", random_state=105)
    est.fit(X)
    fm_verify_estimator_fit(est, X, k=4, metric="euclidean")

    allowed_roots = {"fast_kmedoids", "fastmedoid", "numpy", "scipy", "numba", "torch", "psutil"}
    stdlib_names = set(getattr(importlib.import_module("sys"), "stdlib_module_names", ()))
    fk_dir = fm_repo_root / "fast_kmedoids"
    for py_file in fk_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in allowed_roots or top in stdlib_names, (
                        f"Forbidden import {top!r} in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                assert top in allowed_roots or top in stdlib_names, (
                    f"Forbidden import {top!r} in {py_file}"
                )


@pytest.mark.tier1
def test_t1_f01_06_fastmedoid_naming_in_readme_toml_and_preserved_docs(fm_repo_root: Path):
    readme = (fm_repo_root / "README.md").read_text(encoding="utf-8")
    pyproject = (fm_repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert "fastmedoid" in readme.lower()
    assert "fastmedoid" in pyproject.lower()
    for preserved in ("BREAKTHROUGH_THEORY.md", "DESIGN_PLAN.md", "MATHEMATICAL_STRATEGIES.md"):
        doc_path = fm_repo_root / "docs" / preserved
        assert doc_path.is_file() and len(doc_path.read_text(encoding="utf-8").strip()) > 100


# ---------------------------------------------------------------------------
# Feature #2: Rust/Maturin Workspace & Baseline Environment Setup
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_f02_01_rust_cargo_workspace_and_pyo3_extension_loaded(fm_env, fm_repo_root: Path):
    cargo_toml = fm_repo_root / "rust" / "Cargo.toml"
    assert cargo_toml.is_file(), f"Missing Rust workspace Cargo.toml at {cargo_toml}"
    cargo_text = cargo_toml.read_text(encoding="utf-8")
    for crate_name in ("fastmedoid-core", "fastmedoid-py"):
        assert crate_name in cargo_text

    rs = fm_env.rust_ext
    assert rs is not None


@pytest.mark.tier1
def test_t1_f02_02_rust_extension_solves_directly(fm_env, fm_verify_estimator_fit):
    assert fm_env.rust_ext is not None
    X, _ = oh.make_gaussian_blobs(n=100, k=4, d=8, seed=202)
    est = fm_env.FastMedoid(n_clusters=4, metric="euclidean", backend="rust", random_state=202)
    est.fit(X)
    fm_verify_estimator_fit(est, X, k=4, metric="euclidean")


@pytest.mark.tier1
def test_t1_f02_03_onebatch_package_installed_and_callable():
    onebatch_mod = importlib.import_module("onebatch")
    OneBatchPAM = getattr(onebatch_mod, "OneBatchPAM")
    X, _ = oh.make_gaussian_blobs(n=90, k=4, d=6, seed=203)
    ob = OneBatchPAM(n_medoids=4, distance="euclidean", random_state=203)
    ob.fit(X)
    meds = np.asarray(ob.medoid_indices_, dtype=np.int64)
    assert meds.shape == (4,)
    assert len(np.unique(meds)) == 4
    assert np.all((meds >= 0) & (meds < 90))


@pytest.mark.tier1
def test_t1_f02_04_kmedoids_sklearn_pyclustering_baselines_available():
    kmedoids = importlib.import_module("kmedoids")
    sklearn = importlib.import_module("sklearn")
    pyclustering = importlib.import_module("pyclustering")
    assert hasattr(kmedoids, "fasterpam")
    assert hasattr(sklearn, "__version__")
    assert pyclustering is not None


@pytest.mark.tier1
def test_t1_f02_05_baselines_extra_module_exposes_wrappers(fm_repo_root: Path):
    mod = _load_script_module(fm_repo_root / "benchmarks" / "baselines_extra.py", "fm_baselines_extra")
    # Expect callable baseline runners/wrappers to be exported cleanly
    callables = [name for name, obj in vars(mod).items() if not name.startswith("_") and callable(obj)]
    assert len(callables) >= 2, "baselines_extra.py must expose baseline wrapper callables"


# ---------------------------------------------------------------------------
# Feature #3: Assumption Classes (A1)/(A2)/(A3) & Distance Engine
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_f03_01_metric_spec_and_assumption_classes(fm_env, fk_env):
    # Contracted strict metric vs non-metric classifications
    is_metric_fn = (
        getattr(fm_env.root_pkg, "is_metric_dissimilarity", None)
        or fk_env.module("metrics").is_metric_dissimilarity
    )
    spec_fn = (
        getattr(fm_env.root_pkg, "get_metric_spec", None)
        or fk_env.module("metrics").get_metric_spec
    )
    for m in ("euclidean", "manhattan", "chebyshev"):
        assert is_metric_fn(m) is True
        assert spec_fn(m).is_metric is True
    for m in ("sqeuclidean", "cosine", "precomputed"):
        assert is_metric_fn(m) is False
        assert spec_fn(m).is_metric is False


@pytest.mark.tier1
@pytest.mark.parametrize(
    "metric",
    ["euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine", "precomputed"],
)
def test_t1_f03_02_all_six_metrics_rust_backend(fm_env, fm_verify_estimator_fit, metric: str):
    X, _ = oh.make_gaussian_blobs(n=120, k=4, d=8, seed=302)
    if metric == "precomputed":
        D_or_X = oh.oracle_pairwise_distances(X, metric="euclidean")
        is_metric = True
    else:
        D_or_X = X
        is_metric = None
    est = fm_env.FastMedoid(
        n_clusters=4,
        metric=metric,
        backend="rust",
        is_metric=is_metric,
        random_state=302,
    )
    est.fit(D_or_X)
    td = fm_verify_estimator_fit(est, D_or_X, k=4, metric=metric)

    D_oracle = D_or_X if metric == "precomputed" else oh.oracle_pairwise_distances(X, metric=metric)
    _, pam_td, _ = oh.oracle_classic_pam(D_oracle, k=4)
    rand_td, _ = oh.oracle_total_deviation(D_oracle, np.arange(4, dtype=np.int64), metric="precomputed")
    assert td <= 1.02 * pam_td + 1e-7
    assert td < 0.8 * rand_td


@pytest.mark.tier1
def test_t1_f03_03_sample_weight_and_contiguous_layouts(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=100, k=4, d=6, seed=303)
    w = oh.make_pareto_weights(100, seed=303)
    est = fm_env.FastMedoid(n_clusters=4, metric="euclidean", backend="rust", random_state=303)
    est.fit(X, sample_weight=w)
    fm_verify_estimator_fit(est, X, k=4, metric="euclidean", sample_weight=w)


# ---------------------------------------------------------------------------
# Feature #4: Regime 0, Exact/PAM & d1_seeding
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_f04_01_regime0_k_eq_1_matches_exact_oracle(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=60, k=3, d=6, seed=401)
    D = oh.oracle_pairwise_distances(X, metric="euclidean")
    _, exact_td = oh.oracle_exact_1medoid(D)
    est = fm_env.FastMedoid(n_clusters=1, metric="euclidean", backend="rust", random_state=401)
    est.fit(X)
    td = fm_verify_estimator_fit(est, X, k=1, metric="euclidean")
    assert np.isclose(td, exact_td, rtol=1e-9, atol=1e-9)


@pytest.mark.tier1
def test_t1_f04_02_regime0_k_eq_n_minus_1_matches_exact_oracle(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=25, k=4, d=5, seed=402)
    D = oh.oracle_pairwise_distances(X, metric="manhattan")
    _, exact_td = oh.oracle_exact_bruteforce(D, k=24, max_combinations=100)
    est = fm_env.FastMedoid(n_clusters=24, metric="manhattan", backend="rust", random_state=402)
    est.fit(X)
    td = fm_verify_estimator_fit(est, X, k=24, metric="manhattan")
    assert np.isclose(td, exact_td, rtol=1e-9, atol=1e-9)


@pytest.mark.tier1
def test_t1_f04_03_regime0_k_eq_n_returns_all_zero_td(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=20, k=4, d=4, seed=403)
    est = fm_env.FastMedoid(n_clusters=20, metric="euclidean", backend="rust", random_state=403)
    est.fit(X)
    td = fm_verify_estimator_fit(est, X, k=20, metric="euclidean")
    assert np.isclose(td, 0.0, atol=1e-12)
    assert np.array_equal(np.sort(est.medoid_indices_), np.arange(20, dtype=np.int64))


@pytest.mark.tier1
def test_t1_f04_04_d1_seeding_valid_and_beats_random(fm_env):
    d1_fn = getattr(fm_env.root_pkg, "d1_seeding")
    X, _ = oh.make_gaussian_blobs(n=250, k=5, d=8, seed=404)
    seeds = np.asarray(d1_fn(X, 5, metric="euclidean", rng=404), dtype=np.int64)
    assert seeds.shape == (5,)
    assert len(np.unique(seeds)) == 5
    assert np.all((seeds >= 0) & (seeds < 250))
    seed_td, _ = oh.oracle_total_deviation(X, seeds, metric="euclidean")
    rand_td, _ = oh.oracle_total_deviation(X, np.arange(5, dtype=np.int64), metric="euclidean")
    assert seed_td < rand_td


@pytest.mark.tier1
@pytest.mark.parametrize("method", ["classic_pam", "fast_pam1", "faster_pam", "batched_faster_pam"])
def test_t1_f04_05_exact_pam_methods(fm_env, fm_verify_estimator_fit, method: str):
    X, _ = oh.make_gaussian_blobs(n=120, k=5, d=6, seed=405)
    est = fm_env.FastMedoid(
        n_clusters=5, metric="euclidean", method=method, backend="rust", random_state=405
    )
    est.fit(X)
    td = fm_verify_estimator_fit(est, X, k=5, metric="euclidean")
    D = oh.oracle_pairwise_distances(X, metric="euclidean")
    _, pam_td, _ = oh.oracle_classic_pam(D, k=5)
    assert td <= 1.02 * pam_td + 1e-7


# ---------------------------------------------------------------------------
# Feature #5: Pillar 1 — TriShell-FastPAM / TriShell-FasterPAM
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_f05_01_trishell_regime1_small_and_medium_rust(fm_env, fm_verify_estimator_fit):
    X_small, _ = oh.make_gaussian_blobs(n=400, k=5, d=8, seed=501)
    est_s = fm_env.FastMedoid(n_clusters=5, metric="euclidean", backend="rust", random_state=501)
    est_s.fit(X_small)
    fm_verify_estimator_fit(est_s, X_small, k=5, metric="euclidean")

    X_med, _ = oh.make_gaussian_blobs(n=1600, k=6, d=8, seed=502)
    cfg = fm_env.RegimeConfig(use_trishell=True, trishell_min_n=1000)
    est_m = fm_env.FastMedoid(
        n_clusters=6, metric="euclidean", backend="rust", config=cfg, random_state=502
    )
    est_m.fit(X_med)
    fm_verify_estimator_fit(est_m, X_med, k=6, metric="euclidean")


@pytest.mark.tier1
def test_t1_f05_02_trishell_mode_b_matches_classic_pam_and_fast_pam1(fm_env, fm_verify_medoid_result):
    trishell_fn = getattr(fm_env.root_pkg, "trishell_fast_pam1")
    X, _ = oh.make_gaussian_blobs(n=180, k=5, d=6, seed=503)
    res_b = trishell_fn(X, k=5, metric="euclidean", eager_fallback=False, random_state=503)
    td_b = fm_verify_medoid_result(res_b, X, k=5, metric="euclidean")

    D = oh.oracle_pairwise_distances(X, metric="euclidean")
    _, pam_td, _ = oh.oracle_classic_pam(D, k=5)
    assert td_b <= 1.01 * pam_td + 1e-7


@pytest.mark.tier1
def test_t1_f05_03_trishell_mode_a_eager_faster_pam(fm_env, fm_verify_medoid_result):
    trishell_fn = getattr(fm_env.root_pkg, "trishell_fast_pam1")
    X, _ = oh.make_gaussian_blobs(n=300, k=6, d=8, seed=504)
    res_a = trishell_fn(X, k=6, metric="euclidean", eager_fallback=True, random_state=504)
    fm_verify_medoid_result(res_a, X, k=6, metric="euclidean")


@pytest.mark.tier1
def test_t1_f05_04_trishell_sqeuclidean_half_chord_cosine_lift(fm_env, fm_verify_medoid_result):
    trishell_fn = getattr(fm_env.root_pkg, "trishell_fast_pam1")
    for metric in ("sqeuclidean", "cosine"):
        X, _ = oh.make_gaussian_blobs(n=200, k=5, d=10, seed=505)
        res = trishell_fn(X, k=5, metric=metric, eager_fallback=True, random_state=505)
        fm_verify_medoid_result(res, X, k=5, metric=metric)


@pytest.mark.tier1
def test_t1_f05_05_trishell_precomputed_certified_metric(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=180, k=5, d=6, seed=506)
    D = oh.oracle_pairwise_distances(X, metric="euclidean")
    cfg = fm_env.RegimeConfig(use_trishell=True, trishell_min_n=100)
    est = fm_env.FastMedoid(
        n_clusters=5,
        metric="precomputed",
        is_metric=True,
        backend="rust",
        config=cfg,
        random_state=506,
    )
    est.fit(D)
    fm_verify_estimator_fit(est, D, k=5, metric="precomputed")


# ---------------------------------------------------------------------------
# Feature #6: Pillar 2 — CV-Bandit++
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_f06_01_cv_bandit_method_rust_and_python(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=300, k=5, d=8, seed=601)
    for backend in ("rust", "python"):
        est = fm_env.FastMedoid(
            n_clusters=5, metric="euclidean", method="bandit", backend=backend, random_state=601
        )
        est.fit(X)
        fm_verify_estimator_fit(est, X, k=5, metric="euclidean")


@pytest.mark.tier1
def test_t1_f06_02_cv_bandit_swap_functional_api(fm_env, fm_verify_medoid_result):
    d1_fn = getattr(fm_env.root_pkg, "d1_seeding")
    cv_fn = getattr(fm_env.root_pkg, "cv_bandit_swap")
    X, _ = oh.make_gaussian_blobs(n=250, k=5, d=6, seed=602)
    init_meds = np.asarray(d1_fn(X, 5, metric="euclidean", rng=602), dtype=np.int64)
    init_td, _ = oh.oracle_total_deviation(X, init_meds, metric="euclidean")
    res = cv_fn(X, init_meds, metric="euclidean", rng=602)
    td_after = fm_verify_medoid_result(res, X, k=5, metric="euclidean")
    assert td_after <= init_td + 1e-7


@pytest.mark.tier1
def test_t1_f06_03_cv_bandit_cosine_and_sqeuclidean_non_metric(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=240, k=5, d=12, seed=603)
    for metric in ("cosine", "sqeuclidean"):
        est = fm_env.FastMedoid(
            n_clusters=5, metric=metric, method="bandit", backend="rust", random_state=603
        )
        est.fit(X)
        fm_verify_estimator_fit(est, X, k=5, metric=metric)


@pytest.mark.tier1
def test_t1_f06_04_cv_bandit_weighted_samples(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=220, k=4, d=6, seed=604)
    w = oh.make_pareto_weights(220, seed=604)
    est = fm_env.FastMedoid(
        n_clusters=4, metric="euclidean", method="bandit", backend="rust", random_state=604
    )
    est.fit(X, sample_weight=w)
    fm_verify_estimator_fit(est, X, k=4, metric="euclidean", sample_weight=w)


@pytest.mark.tier1
def test_t1_f06_05_cv_bandit_a3_explicit_non_metric_precomputed(fm_env, fm_verify_estimator_fit):
    D = oh.make_asymmetric_dissimilarity(n=120, seed=605)
    est = fm_env.FastMedoid(
        n_clusters=4,
        metric="precomputed",
        method="safe_bandit",
        is_metric=False,
        backend="rust",
        random_state=605,
    )
    est.fit(D)
    fm_verify_estimator_fit(est, D, k=4, metric="precomputed")


# ---------------------------------------------------------------------------
# Feature #7: Pillar 3 — DualBridge-Medoids & Stage C Snapping
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_f07_01_boosted_coreset_and_bipartite_pam(fm_env):
    coreset_fn = getattr(fm_env.root_pkg, "build_boosted_sensitivity_coreset")
    bipartite_fn = getattr(fm_env.root_pkg, "bipartite_pam")
    X, _ = oh.make_gaussian_blobs(n=400, k=5, d=8, seed=701)
    cs = coreset_fn(X, k=5, metric="euclidean", coreset_cap=80, rng=701)
    assert 5 <= len(cs.indices) <= 80
    assert np.all(cs.weights >= 0) and float(np.sum(cs.weights)) > 0.0
    bp = bipartite_fn(X, cs.indices, cs.weights, k=5, metric="euclidean", random_state=701)
    meds = np.asarray(bp.medoid_indices, dtype=np.int64)
    assert meds.shape == (5,) and len(np.unique(meds)) == 5
    assert np.all((meds >= 0) & (meds < len(X)))


@pytest.mark.tier1
def test_t1_f07_02_dual_bridge_lower_bound_le_primal_td(fm_env):
    coreset_fn = getattr(fm_env.root_pkg, "build_boosted_sensitivity_coreset")
    db_fn = getattr(fm_env.root_pkg, "dual_bridge_escape_and_bound")
    X, _ = oh.make_gaussian_blobs(n=200, k=4, d=6, seed=702)
    cs = coreset_fn(X, k=4, metric="euclidean", coreset_cap=80, rng=702)
    init_meds = np.array([0, 50, 100, 150], dtype=np.int64)
    full_w = np.ones(len(X), dtype=np.float64)
    db_res = db_fn(
        X,
        cs.indices,
        cs.weights,
        full_w,
        init_meds,
        metric="euclidean",
        r_w=cs.r_w,
        epsilon_eff=cs.epsilon_eff,
        delta=cs.delta,
        is_certified_coreset=cs.is_certified_coreset,
    )
    td_after, _ = oh.oracle_total_deviation(X, db_res.medoid_indices, metric="euclidean")
    assert np.isfinite(db_res.dual_lower_bound)
    assert db_res.dual_lower_bound <= td_after + 1e-6


@pytest.mark.tier1
def test_t1_f07_03_stage_c_snapping_euclidean_weiszfeld_and_manhattan(fm_env):
    d1_fn = getattr(fm_env.root_pkg, "d1_seeding")
    snap_fn = getattr(fm_env.root_pkg, "snap_clusters_to_medoids")
    for metric in ("euclidean", "sqeuclidean", "manhattan"):
        X, _ = oh.make_gaussian_blobs(n=240, k=4, d=6, seed=703)
        init_meds = np.asarray(d1_fn(X, 4, metric=metric, rng=703), dtype=np.int64)
        init_td, labels = oh.oracle_total_deviation(X, init_meds, metric=metric)
        snapped = np.asarray(snap_fn(X, labels, init_meds, metric=metric), dtype=np.int64)
        assert snapped.shape == (4,)
        assert len(np.unique(snapped)) == 4
        assert np.all((snapped >= 0) & (snapped < len(X)))
        snapped_td, _ = oh.oracle_total_deviation(X, snapped, metric=metric)
        assert snapped_td <= init_td + 1e-9


@pytest.mark.tier1
def test_t1_f07_04_stage_c_snapping_chebyshev_and_cosine(fm_env):
    d1_fn = getattr(fm_env.root_pkg, "d1_seeding")
    snap_fn = getattr(fm_env.root_pkg, "snap_clusters_to_medoids")
    for metric in ("chebyshev", "cosine"):
        X, _ = oh.make_gaussian_blobs(n=240, k=4, d=6, seed=704)
        init_meds = np.asarray(d1_fn(X, 4, metric=metric, rng=704), dtype=np.int64)
        init_td, labels = oh.oracle_total_deviation(X, init_meds, metric=metric)
        snapped = np.asarray(snap_fn(X, labels, init_meds, metric=metric), dtype=np.int64)
        assert snapped.shape == (4,)
        assert len(np.unique(snapped)) == 4
        assert np.all((snapped >= 0) & (snapped < len(X)))
        snapped_td, _ = oh.oracle_total_deviation(X, snapped, metric=metric)
        assert snapped_td <= init_td + 1e-9


@pytest.mark.tier1
def test_t1_f07_05_regime2_high_d_pipeline_with_dual_diagnostics(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=1200, k=5, d=40, seed=705)
    cfg = fm_env.RegimeConfig(regime1_high_d_threshold=32, regime1_high_d_max_n=1000)
    est = fm_env.FastMedoid(
        n_clusters=5, metric="euclidean", backend="rust", config=cfg, random_state=705
    )
    est.fit(X)
    td = fm_verify_estimator_fit(est, X, k=5, metric="euclidean")
    diag = est.result_.diagnostics
    oh.assert_regime2_diagnostics(diag, certified_expected=False)
    assert float(diag["dual_lower_bound"]) <= td + 1e-6


# ---------------------------------------------------------------------------
# Feature #8: Pillar 4 — SplitMerge-HighK & 2-Swap Trap Escape
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_f08_01_regime3_high_k_sqrt_n_trigger(fm_env, fm_verify_estimator_fit):
    # n=600 > high_k_min_n(500), k=25 >= ceil(sqrt(600))==25
    X, _ = oh.make_high_k_blobs(n=600, k=25, d=8, seed=801)
    est = fm_env.FastMedoid(n_clusters=25, metric="euclidean", backend="rust", random_state=801)
    est.fit(X)
    fm_verify_estimator_fit(est, X, k=25, metric="euclidean")


@pytest.mark.tier1
def test_t1_f08_02_regime3_high_k_threshold_250(fm_env, fm_verify_estimator_fit):
    # n=1200, k=250 >= high_k_threshold(250)
    X, _ = oh.make_high_k_blobs(n=1200, k=250, d=8, seed=802)
    est = fm_env.FastMedoid(n_clusters=250, metric="euclidean", backend="rust", random_state=802)
    est.fit(X)
    fm_verify_estimator_fit(est, X, k=250, metric="euclidean")


@pytest.mark.tier1
def test_t1_f08_03_high_k_medoids_functional_api(fm_env, fm_verify_medoid_result):
    hk_fn = getattr(fm_env.root_pkg, "high_k_medoids")
    X, _ = oh.make_high_k_blobs(n=600, k=40, d=8, seed=803)
    res = hk_fn(X, k=40, metric="euclidean", random_state=803)
    fm_verify_medoid_result(res, X, k=40, metric="euclidean")


@pytest.mark.tier1
def test_t1_f08_04_high_k_beats_random_and_tracks_pam(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_high_k_blobs(n=600, k=40, d=8, seed=804)
    est = fm_env.FastMedoid(
        n_clusters=40, metric="euclidean", method="high_k", backend="rust", random_state=804
    )
    est.fit(X)
    td = fm_verify_estimator_fit(est, X, k=40, metric="euclidean")
    rand_td, _ = oh.oracle_total_deviation(X, np.arange(40, dtype=np.int64), metric="euclidean")
    assert td < 0.5 * rand_td


@pytest.mark.tier1
def test_t1_f08_05_two_swap_trap_escape_on_arya_gadget(fm_env, fm_verify_estimator_fit):
    X = oh.make_arya_1swap_trap(n=310, k=10, d=2, seed=805)
    est = fm_env.FastMedoid(n_clusters=10, metric="euclidean", backend="rust", random_state=805)
    est.fit(X)
    td_fm = fm_verify_estimator_fit(est, X, k=10, metric="euclidean")
    D = oh.oracle_pairwise_distances(X, metric="euclidean")
    _, td_pam, _ = oh.oracle_classic_pam(D, k=10)
    # Must match or improve over 1-swap classic PAM on Arya trap
    assert td_fm <= td_pam + 1e-6


# ---------------------------------------------------------------------------
# Feature #9: Unified Rust+Python Router (Regimes 0-3), Determinism & Layouts
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_f09_01_determinism_same_seed_rust_and_python(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=180, k=5, d=8, seed=901)
    for backend in ("rust", "python"):
        e1 = fm_env.FastMedoid(n_clusters=5, metric="euclidean", backend=backend, random_state=42)
        e2 = fm_env.FastMedoid(n_clusters=5, metric="euclidean", backend=backend, random_state=42)
        e1.fit(X)
        e2.fit(X)
        fm_verify_estimator_fit(e1, X, k=5, metric="euclidean")
        assert np.array_equal(e1.medoid_indices_, e2.medoid_indices_)
        assert np.isclose(e1.inertia_, e2.inertia_, rtol=1e-12, atol=1e-12)


@pytest.mark.tier1
def test_t1_f09_02_float32_and_fortran_noncontiguous_inputs(fm_env, fm_verify_estimator_fit):
    X64, _ = oh.make_gaussian_blobs(n=140, k=4, d=8, seed=902)
    X32_f = np.asfortranarray(X64.astype(np.float32))
    assert not X32_f.flags["C_CONTIGUOUS"]
    est = fm_env.FastMedoid(n_clusters=4, metric="euclidean", backend="rust", random_state=902)
    est.fit(X32_f)
    fm_verify_estimator_fit(est, X32_f.astype(np.float64), k=4, metric="euclidean", rtol=1e-4, atol=1e-4)


@pytest.mark.tier1
def test_t1_f09_03_backend_auto_prefers_rust_on_cpu(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=150, k=4, d=8, seed=903)
    est = fm_env.FastMedoid(
        n_clusters=4, metric="euclidean", device="cpu", backend="auto", random_state=903
    )
    est.fit(X)
    fm_verify_estimator_fit(est, X, k=4, metric="euclidean")


@pytest.mark.tier1
@pytest.mark.slow
def test_t1_f09_04_regime2_large_n_trigger_slow(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=26_000, k=5, d=8, seed=904)
    est = fm_env.FastMedoid(
        n_clusters=5, metric="euclidean", device="cpu", backend="rust", random_state=904
    )
    est.fit(X)
    fm_verify_estimator_fit(est, X, k=5, metric="euclidean")


@pytest.mark.tier1
def test_t1_f09_05_method_coreset_explicit_routing(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_gaussian_blobs(n=450, k=5, d=8, seed=905)
    est = fm_env.FastMedoid(
        n_clusters=5, metric="euclidean", method="coreset", backend="rust", random_state=905
    )
    est.fit(X)
    fm_verify_estimator_fit(est, X, k=5, metric="euclidean")


@pytest.mark.tier1
def test_t1_f09_06_result_diagnostics_and_eval_counts(fm_env):
    X, _ = oh.make_gaussian_blobs(n=120, k=4, d=8, seed=906)
    est = fm_env.FastMedoid(n_clusters=4, metric="euclidean", backend="rust", random_state=906)
    est.fit(X)
    res = est.result_
    assert res.n_distance_evals > 0
    assert isinstance(res.diagnostics, dict)
    assert isinstance(res.regime_used, str) and len(res.regime_used) > 0


# ---------------------------------------------------------------------------
# Feature #10: GPU Suitability Analysis & Conditional RTX 4090 CUDA Kernels
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.cuda
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "cosine"])
def test_t1_f10_01_cuda_high_d_dispatch_and_tf32_preserved(
    fm_env, fm_cuda_available: bool, fm_verify_estimator_fit, metric: str
):
    assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    import torch

    tf32_before = bool(torch.backends.cuda.matmul.allow_tf32)
    X, _ = oh.make_gaussian_blobs(n=1500, k=10, d=128, seed=1001)
    est = fm_env.FastMedoid(
        n_clusters=10, metric=metric, device="cuda", backend="cuda", random_state=1001
    )
    est.fit(X)
    fm_verify_estimator_fit(est, X, k=10, metric=metric, rtol=1e-4, atol=1e-3)
    assert bool(torch.backends.cuda.matmul.allow_tf32) == tf32_before


@pytest.mark.tier1
def test_t1_f10_02_gpu_suitability_analysis_doc_exists_and_covers_4_pillars(fm_repo_root: Path):
    doc_path = fm_repo_root / "docs" / "GPU_SUITABILITY_ANALYSIS.md"
    assert doc_path.is_file(), f"Missing GPU suitability doc: {doc_path}"
    text = doc_path.read_text(encoding="utf-8").lower()
    for pillar in ("trishell", "bandit", "dualbridge", "splitmerge"):
        assert pillar in text, f"GPU_SUITABILITY_ANALYSIS.md missing pillar {pillar!r}"
    assert re.search(r"\b(tbd|todo|fixme)\b", text) is None


@pytest.mark.tier1
@pytest.mark.cuda
def test_t1_f10_03_cuda_auto_device_high_d_triggers_gpu(
    fm_env, fm_cuda_available: bool, fm_verify_estimator_fit
):
    assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    X, _ = oh.make_gaussian_blobs(n=1500, k=8, d=128, seed=1003)
    est = fm_env.FastMedoid(
        n_clusters=8, metric="euclidean", device="auto", backend="auto", random_state=1003
    )
    est.fit(X)
    fm_verify_estimator_fit(est, X, k=8, metric="euclidean", rtol=1e-4, atol=1e-3)


@pytest.mark.tier1
@pytest.mark.cuda
def test_t1_f10_04_cuda_d1_seeding_and_medoid_validity(
    fm_env, fm_cuda_available: bool, fm_verify_estimator_fit
):
    assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    X, _ = oh.make_gaussian_blobs(n=1200, k=12, d=64, seed=1004)
    est = fm_env.FastMedoid(
        n_clusters=12, metric="sqeuclidean", device="cuda", backend="auto", random_state=1004
    )
    est.fit(X)
    fm_verify_estimator_fit(est, X, k=12, metric="sqeuclidean", rtol=1e-4, atol=1e-3)


# ---------------------------------------------------------------------------
# Feature #11: Streamlined Ablation Studies (A1-A6)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_f11_01_ablation_config_exists_and_defaults(fm_env):
    ab_cls = fm_env.AblationConfig
    ab = ab_cls()
    assert ab is not None
    if dataclasses.is_dataclass(ab_cls):
        assert len(dataclasses.fields(ab_cls)) >= 6


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("ablation_id", "keywords", "n", "k", "d"),
    [
        ("A1", ("trishell", "anchor", "eager"), 300, 5, 8),
        ("A2", ("cv_bandit", "bandit", "t0_prune", "d2_ht", "nonpos"), 300, 5, 8),
        ("A3", ("dual_bridge", "bridge", "bipartite"), 350, 5, 8),
        ("A4", ("snap", "snapping", "top_r"), 350, 5, 8),
        ("A5", ("high_k", "knn", "teleport", "escape", "trap"), 550, 26, 8),
        ("A6", ("precision", "f32", "centered", "simd", "gemm"), 300, 5, 16),
    ],
)
def test_t1_f11_02_ablation_pillar_toggles_on_fastmedoid(
    fm_env,
    fm_verify_estimator_fit,
    ablation_id: str,
    keywords: tuple[str, ...],
    n: int,
    k: int,
    d: int,
):
    ab_cls = fm_env.AblationConfig
    matched = _find_ablation_fields(ab_cls, keywords)
    assert len(matched) >= 1, (
        f"AblationConfig missing configurable toggle field for {ablation_id} (keywords={keywords})"
    )
    ab = ab_cls()
    updates: dict[str, Any] = {}
    for field_name in matched:
        cur = getattr(ab, field_name)
        if isinstance(cur, bool):
            updates[field_name] = not cur
        elif isinstance(cur, str) and "precision" in field_name.lower():
            updates[field_name] = "f64" if cur != "f64" else "f32_centered"
    assert len(updates) >= 1, f"No toggleable fields updated for {ablation_id} (matched={matched})"
    if dataclasses.is_dataclass(ab):
        ab = dataclasses.replace(ab, **updates)
    else:
        for k_u, v_u in updates.items():
            setattr(ab, k_u, v_u)

    X, _ = oh.make_gaussian_blobs(n=n, k=k, d=d, seed=1100)
    est = fm_env.FastMedoid(
        n_clusters=k, metric="euclidean", backend="rust", ablation=ab, random_state=1100
    )
    est.fit(X)
    fm_verify_estimator_fit(est, X, k=k, metric="euclidean")


@pytest.mark.tier1
def test_t1_f11_03_run_ablations_programmatic_quick_schema(fm_repo_root: Path, tmp_path: Path):
    mod = _load_script_module(fm_repo_root / "benchmarks" / "run_ablations.py", "fm_run_ablations")
    runner = getattr(mod, "run_ablations", None) or getattr(mod, "run_ablation_suite", None)
    assert callable(runner), "benchmarks/run_ablations.py must expose run_ablations/run_ablation_suite"
    out_json = tmp_path / "ablations_quick.json"
    sig = inspect.signature(runner)
    kwargs: dict[str, Any] = {}
    if "quick" in sig.parameters:
        kwargs["quick"] = True
    if "repeats" in sig.parameters:
        kwargs["repeats"] = 2
    if "seed" in sig.parameters:
        kwargs["seed"] = 42
    if "output_json" in sig.parameters:
        kwargs["output_json"] = str(out_json)

    payload = runner(**kwargs)
    if payload is None and out_json.is_file():
        payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    records = payload.get("records") or payload.get("results")
    assert isinstance(records, list) and len(records) >= 6
    ablation_ids = {str(r.get("ablation_id", r.get("ablation", ""))).upper() for r in records}
    for aid in ("A1", "A2", "A3", "A4", "A5", "A6"):
        assert any(aid in x for x in ablation_ids), f"Missing ablation {aid} in run_ablations output"


# ---------------------------------------------------------------------------
# Feature #12: Expanded Benchmark Suite, Real-World, OneBatchPAM & Final Report
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_f12_01_run_benchmarks_standard_9_23_schema_compat(fm_repo_root: Path):
    mod = _load_script_module(fm_repo_root / "benchmarks" / "run_benchmarks.py", "fm_run_benchmarks")
    payload = mod.run_benchmark_suite(
        suite="standard",
        regimes="small",
        n_list=[60],
        k_list=[3],
        d_list=[4],
        metrics=["euclidean"],
        methods=["fast_pam1"],
        repeats=1,
        seed=42,
        max_dense_n=500,
        quick=False,
    )
    assert len(payload["config"]) == 9
    assert len(payload["records"]) == 1
    assert len(payload["records"][0]) == 23
    ref_std = fm_repo_root / "benchmarks" / "results_standard.json"
    if ref_std.is_file():
        ref = json.loads(ref_std.read_text(encoding="utf-8"))
        assert set(payload["config"].keys()) == set(ref["config"].keys())
        assert set(payload["records"][0].keys()) == set(ref["records"][0].keys())


@pytest.mark.tier1
def test_t1_f12_02_run_benchmarks_fastmedoid_cpu_method(fm_repo_root: Path):
    mod = _load_script_module(fm_repo_root / "benchmarks" / "run_benchmarks.py", "fm_run_benchmarks")
    fm_methods = [m for m in mod.AVAILABLE_METHODS if "fastmedoid" in m]
    assert len(fm_methods) >= 1, "AVAILABLE_METHODS must include FastMedoid method(s)"
    cpu_method = next((m for m in fm_methods if "cpu" in m), fm_methods[0])
    payload = mod.run_benchmark_suite(
        suite="standard",
        regimes="small",
        n_list=[80],
        k_list=[4],
        d_list=[6],
        metrics=["euclidean"],
        methods=[cpu_method, "kmedoids_fasterpam"],
        repeats=1,
        seed=42,
        max_dense_n=500,
        quick=False,
    )
    ok_recs = [r for r in payload["records"] if r["status"] == "ok"]
    assert len(ok_recs) == 2
    assert all(r["valid_medoids"] is True for r in ok_recs)


@pytest.mark.tier1
def test_t1_f12_03_run_benchmarks_multiseed_repeats_and_summary(fm_repo_root: Path):
    mod = _load_script_module(fm_repo_root / "benchmarks" / "run_benchmarks.py", "fm_run_benchmarks")
    payload = mod.run_benchmark_suite(
        suite="standard",
        regimes="small",
        n_list=[80],
        k_list=[4],
        d_list=[6],
        metrics=["euclidean"],
        methods=["fast_pam1"],
        repeats=3,
        seed=42,
        max_dense_n=500,
        quick=False,
    )
    recs = payload["records"]
    assert len(recs) == 3
    assert [r["repeat"] for r in recs] == [0, 1, 2]
    times = np.array([r["wall_time_sec"] for r in recs], dtype=np.float64)
    costs = np.array([r["oracle_total_deviation"] for r in recs], dtype=np.float64)
    assert np.all(np.isfinite(times)) and np.all(times >= 0.0)
    assert np.all(np.isfinite(costs)) and np.all(costs > 0.0)


@pytest.mark.tier1
def test_t1_f12_04_onebatch_pam_and_baselines_oracle_rescoring(fm_repo_root: Path):
    mod = _load_script_module(fm_repo_root / "benchmarks" / "run_benchmarks.py", "fm_run_benchmarks")
    ob_methods = [m for m in mod.AVAILABLE_METHODS if "onebatch" in m]
    assert len(ob_methods) >= 1, "AVAILABLE_METHODS must include onebatch_pam per R5"
    ob_method = ob_methods[0]
    fm_cpu = next((m for m in mod.AVAILABLE_METHODS if "fastmedoid" in m and "cpu" in m), "geobandit_cpu")

    payload = mod.run_benchmark_suite(
        suite="standard",
        regimes="small",
        n_list=[120],
        k_list=[5],
        d_list=[8],
        metrics=["euclidean"],
        methods=[fm_cpu, ob_method, "kmedoids_fasterpam"],
        repeats=1,
        seed=42,
        max_dense_n=500,
        quick=False,
    )
    by_method = {r["method"]: r for r in payload["records"]}
    assert by_method[fm_cpu]["status"] == "ok" and by_method[fm_cpu]["valid_medoids"]
    assert by_method[ob_method]["status"] == "ok" and by_method[ob_method]["valid_medoids"]
    assert by_method["kmedoids_fasterpam"]["status"] == "ok"
    assert (
        by_method[fm_cpu]["oracle_total_deviation"]
        <= 1.02 * by_method["kmedoids_fasterpam"]["oracle_total_deviation"] + 1e-6
    )


@pytest.mark.tier1
def test_t1_f12_05_realworld_datasets_module_loads_offline_datasets(fm_repo_root: Path):
    rw_mod = _load_script_module(
        fm_repo_root / "benchmarks" / "realworld_datasets.py", "fm_realworld_datasets"
    )
    loader = (
        getattr(rw_mod, "load_realworld_dataset", None)
        or getattr(rw_mod, "load_dataset", None)
        or getattr(rw_mod, "get_dataset", None)
    )
    assert callable(loader), "benchmarks/realworld_datasets.py must expose a dataset loader function"
    out = loader("digits")
    X = out[0] if isinstance(out, tuple) else out
    assert isinstance(X, np.ndarray) and X.ndim == 2 and X.shape[0] == 1797 and X.shape[1] == 64


@pytest.mark.tier1
def test_t1_f12_06_benchmark_hard_suite_quick_all_tags(fm_repo_root: Path):
    mod = _load_script_module(fm_repo_root / "benchmarks" / "run_benchmarks.py", "fm_run_benchmarks")
    fm_cpu = next((m for m in mod.AVAILABLE_METHODS if "fastmedoid" in m and "cpu" in m), "geobandit_cpu")
    payload = mod.run_benchmark_suite(
        suite="hard",
        metrics=["euclidean", "precomputed"],
        methods=[fm_cpu],
        repeats=1,
        seed=42,
        max_dense_n=500,
        quick=True,
    )
    recs = payload["records"]
    assert len(recs) >= 4
    assert all(len(r) == 23 for r in recs)
    assert any(r["status"] == "ok" and r["valid_medoids"] for r in recs)
