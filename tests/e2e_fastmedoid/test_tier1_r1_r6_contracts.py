# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 E2E tests: R1-R7 contracts, F3/F10/F11/F12 gaps, and F13-F16 features."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import re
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
# Tier 1 Gap Fills for F3, F10, F11, F12
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine"])
def test_t1_f03_04_rust_pairwise_distances_functional_and_precision_modes(
    fm_env, metric: str
):
    rs = fm_env.rust_ext
    X_a, _ = oh.make_gaussian_blobs(n=48, k=4, d=64, seed=304)
    X_b, _ = oh.make_gaussian_blobs(n=32, k=4, d=64, seed=305)
    D_oracle = oh.oracle_pairwise_distances(X_a, X_b, metric=metric)

    D_f64 = np.asarray(
        rs.pairwise_distances(X_a, X_b, metric=metric, precision_mode="f64"),
        dtype=np.float64,
    )
    D_auto = np.asarray(
        rs.pairwise_distances(X_a, X_b, metric=metric, precision_mode="auto"),
        dtype=np.float64,
    )
    assert D_f64.shape == (48, 32)
    assert D_auto.shape == (48, 32)
    assert np.allclose(D_f64, D_oracle, rtol=1e-10, atol=1e-10)
    assert np.allclose(D_auto, D_oracle, rtol=1e-4, atol=1e-4)


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine"])
def test_t1_f03_05_tiled_pairwise_distances_all_metrics(fm_env, metric: str):
    tiled_fn = getattr(fm_env.root_pkg, "tiled_pairwise_distances")
    X_a, _ = oh.make_gaussian_blobs(n=40, k=3, d=12, seed=306)
    X_b, _ = oh.make_gaussian_blobs(n=25, k=3, d=12, seed=307)
    D_oracle = oh.oracle_pairwise_distances(X_a, X_b, metric=metric)
    D_tiled = np.asarray(tiled_fn(X_a, X_b, metric=metric), dtype=np.float64)
    assert D_tiled.shape == (40, 25)
    assert np.allclose(D_tiled, D_oracle, rtol=1e-6, atol=1e-6)


@pytest.mark.tier1
@pytest.mark.cuda
def test_t1_f10_05_cuda_capabilities_and_backend_info(fm_env, fm_cuda_available: bool):
    assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    assert fm_env.root_pkg.cuda_backend_available() is True
    info = fm_env.root_pkg.get_backend_info()
    assert info["rust_extension"] is True
    assert info["rust_solver"] is True
    assert info["cuda_available"] is True
    caps = fm_env.rust_ext.capabilities()
    assert bool(caps.get("cuda", False)) is True


@pytest.mark.tier1
def test_t1_f11_04_ablation_regime2_and_high_d_precision_toggles(
    fm_env, fm_verify_estimator_fit
):
    X, _ = oh.make_gaussian_blobs(n=450, k=5, d=64, seed=1104)
    cfg = fm_env.RegimeConfig(regime1_high_d_threshold=32, regime1_high_d_max_n=300)
    for abl in (
        fm_env.AblationConfig(use_cv_bandit=False),
        fm_env.AblationConfig(use_bipartite_pam=False),
        fm_env.AblationConfig(precision_mode="f64"),
    ):
        est = fm_env.FastMedoid(
            n_clusters=5,
            metric="euclidean",
            backend="rust",
            config=cfg,
            ablation=abl,
            random_state=1104,
        ).fit(X)
        fm_verify_estimator_fit(est, X, k=5, metric="euclidean")


@pytest.mark.tier1
def test_t1_f11_05_ablation_config_to_regime_config_and_dict(fm_env):
    ab_default = fm_env.AblationConfig()
    assert ab_default.is_default() is True
    d_default = ab_default.to_dict()
    assert isinstance(d_default, dict) and d_default["precision_mode"] == "auto"

    ab_mod = fm_env.AblationConfig(
        use_trishell=False,
        use_bipartite_pam=False,
        use_high_k_regime=False,
        snap_top_r=12,
        precision_mode="f64",
    )
    assert ab_mod.is_default() is False
    cfg_out = ab_mod.to_regime_config(fm_env.RegimeConfig())
    assert cfg_out.use_trishell is False
    assert cfg_out.bipartite_full_x_max_ops == 0
    assert cfg_out.top_r == 12
    assert cfg_out.high_k_min_n >= 10**12


@pytest.mark.tier1
def test_t1_f12_07_fair_kmedoids_random_and_kmeans_plus_snap_methods(fm_repo_root: Path):
    mod = _load_script_module(fm_repo_root / "benchmarks" / "run_benchmarks.py", "fm_run_benchmarks_r7")
    for required_method in ("kmedoids_fasterpam_random", "kmeans_plus_snap"):
        assert required_method in mod.AVAILABLE_METHODS, (
            f"Missing R7 fair baseline {required_method!r} in AVAILABLE_METHODS"
        )

    payload = mod.run_benchmark_suite(
        suite="standard",
        regimes="small",
        n_list=[80],
        k_list=[4],
        d_list=[6],
        metrics=["euclidean"],
        methods=["kmedoids_fasterpam_random", "kmeans_plus_snap"],
        repeats=1,
        seed=42,
        max_dense_n=500,
        quick=False,
    )
    recs = payload["records"]
    assert len(recs) == 2
    for r in recs:
        assert r["status"] in ("ok", "skipped_not_installed")
        if r["status"] == "ok":
            assert r["valid_medoids"] is True
            assert np.isfinite(r["oracle_total_deviation"])


# ---------------------------------------------------------------------------
# F13: Foundational Theory Monograph (Theorems 1-15), Higham Certs & Cleanup
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_f13_01_monograph_exists_no_placeholders_and_theorems_1_to_15(fm_repo_root: Path):
    mono_path = fm_repo_root / "docs" / "FOUNDATIONAL_THEORY_MONOGRAPH.md"
    assert mono_path.is_file(), f"Missing unified theory monograph: {mono_path}"
    text = mono_path.read_text(encoding="utf-8")
    assert len(text.strip()) > 2000
    assert re.search(r"\b(tbd|todo|fixme)\b", text.lower()) is None, (
        "Found placeholder TBD/TODO/FIXME in FOUNDATIONAL_THEORY_MONOGRAPH.md"
    )
    text_lower = text.lower()
    for thm_num in range(1, 16):
        assert re.search(rf"\btheorem\s+{thm_num}\b", text_lower) is not None, (
            f"FOUNDATIONAL_THEORY_MONOGRAPH.md missing Theorem {thm_num}"
        )


@pytest.mark.tier1
def test_t1_f13_02_monograph_thm6_chaining_vc_doubling_dim_bound(fm_repo_root: Path):
    mono_path = fm_repo_root / "docs" / "FOUNDATIONAL_THEORY_MONOGRAPH.md"
    assert mono_path.is_file(), f"Missing unified theory monograph: {mono_path}"
    text = mono_path.read_text(encoding="utf-8").lower()
    assert "theorem 6" in text
    assert any(
        term in text
        for term in ("chaining", "dudley", "doubling", "covering", "metric entropy", "net")
    )
    assert "doubling" in text
    assert any(term in text for term in ("net", "covering", "symmetrization"))
    assert "coreset" in text


@pytest.mark.tier1
def test_t1_f13_03_monograph_higham_certificate_and_pedantic_math(fm_repo_root: Path):
    mono_path = fm_repo_root / "docs" / "FOUNDATIONAL_THEORY_MONOGRAPH.md"
    assert mono_path.is_file(), f"Missing unified theory monograph: {mono_path}"
    text = mono_path.read_text(encoding="utf-8")
    text_lower = text.lower()
    assert "higham" in text_lower
    assert "0.25" in text or "theta_cancel" in text_lower or r"\theta_{\mathrm{cancel}}" in text
    assert "cublas_pedantic_math" in text_lower or "allow_tf32" in text_lower
    assert "f64" in text_lower and "trishell" in text_lower


@pytest.mark.tier1
def test_t1_f13_04_monograph_theory_to_code_traceability_table(fm_repo_root: Path):
    mono_path = fm_repo_root / "docs" / "FOUNDATIONAL_THEORY_MONOGRAPH.md"
    assert mono_path.is_file(), f"Missing unified theory monograph: {mono_path}"
    text = mono_path.read_text(encoding="utf-8").lower()
    for rust_mod in (
        "trishell.rs",
        "bandit.rs",
        "coreset.rs",
        "oracles.rs",
        "high_k.rs",
        "snapping.rs",
        "distance.rs",
        "init.rs",
        "router.rs",
    ):
        assert rust_mod in text, (
            f"FOUNDATIONAL_THEORY_MONOGRAPH.md missing theory-to-code mapping for {rust_mod}"
        )


@pytest.mark.tier1
def test_t1_f13_05_preserved_theory_and_gpu_docs_clean_of_placeholders(fm_repo_root: Path):
    for rel in (
        "docs/BREAKTHROUGH_THEORY.md",
        "docs/DESIGN_PLAN.md",
        "docs/MATHEMATICAL_STRATEGIES.md",
        "docs/GPU_SUITABILITY_ANALYSIS.md",
    ):
        p = fm_repo_root / rel
        assert p.is_file(), f"Missing doc {rel}"
        txt = p.read_text(encoding="utf-8").lower()
        assert re.search(r"\b(tbd|todo|fixme)\b", txt) is None, f"Placeholder found in {rel}"


@pytest.mark.tier1
def test_t1_f13_06_known_issues_and_bugs_deleted_final_gate(fm_repo_root: Path):
    bug_doc = fm_repo_root / "docs" / "KNOWN_ISSUES_AND_BUGS.md"
    if os.environ.get("FASTMEDOID_VERIFY_FINAL") == "1":
        assert not bug_doc.exists(), (
            "docs/KNOWN_ISSUES_AND_BUGS.md must be deleted before M_FINAL completion"
        )
    else:
        pytest.skip("FASTMEDOID_VERIFY_FINAL != '1' (pre-M_FINAL Phase 1 gate)")


# ---------------------------------------------------------------------------
# F14: R2 Canonical Single-Engine Parity (fastmedoid <-> fast_kmedoids <-> _fastmedoid_rs)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_f14_01_fastmedoid_functional_apis_route_via_rust(
    fm_env, fm_verify_medoid_result
):
    rs = fm_env.rust_ext
    X, _ = oh.make_gaussian_blobs(n=180, k=5, d=8, seed=1401)
    init_meds = np.asarray(fm_env.root_pkg.d1_seeding(X, 5, metric="euclidean", rng=1401), dtype=np.int64)

    # 1. trishell_fast_pam1
    res_fm = fm_env.root_pkg.trishell_fast_pam1(
        X, k=5, metric="euclidean", eager_fallback=False, random_state=1401
    )
    fm_verify_medoid_result(res_fm, X, k=5, metric="euclidean")
    raw_rs = rs.trishell_fast_pam1(X, 5, metric="euclidean", eager_fallback=False, seed=1401)
    assert np.array_equal(np.asarray(res_fm.medoid_indices), np.asarray(raw_rs[0]))
    assert res_fm.n_distance_evals == int(raw_rs[4])

    # 2. cv_bandit_swap
    res_cv = fm_env.root_pkg.cv_bandit_swap(X, init_meds, metric="euclidean", rng=1401)
    fm_verify_medoid_result(res_cv, X, k=5, metric="euclidean")
    raw_cv = rs.cv_bandit_swap(X, init_meds, metric="euclidean", seed=1401)
    assert np.array_equal(np.asarray(res_cv.medoid_indices), np.asarray(raw_cv[0]))
    assert res_cv.n_distance_evals == int(raw_cv[4])

    # 3. bipartite_pam
    cs = fm_env.root_pkg.build_boosted_sensitivity_coreset(
        X, k=5, metric="euclidean", coreset_cap=60, rng=1401
    )
    res_bp = fm_env.root_pkg.bipartite_pam(
        X, cs.indices, cs.weights, k=5, metric="euclidean", random_state=1401
    )
    raw_bp = rs.bipartite_pam(
        X, cs.indices, cs.weights, k=5, metric="euclidean", seed=1401
    )
    assert np.array_equal(np.asarray(res_bp.medoid_indices), np.asarray(raw_bp[0]))

    # 4. high_k_medoids
    X_hk, _ = oh.make_high_k_blobs(n=550, k=26, d=8, seed=1401)
    res_hk = fm_env.root_pkg.high_k_medoids(X_hk, k=26, metric="euclidean", random_state=1401)
    fm_verify_medoid_result(res_hk, X_hk, k=26, metric="euclidean")
    raw_hk = rs.high_k_medoids(X_hk, k=26, metric="euclidean", random_state=1401)
    assert np.array_equal(np.asarray(res_hk.medoid_indices), np.asarray(raw_hk[0]))
    assert res_hk.n_distance_evals == int(raw_hk[4])


@pytest.mark.tier1
def test_t1_f14_02_fast_kmedoids_geobandit_and_wrappers_route_via_rust(
    fm_env, fk_env, fm_verify_estimator_fit
):
    X, _ = oh.make_gaussian_blobs(n=220, k=5, d=8, seed=1402)
    est_fm = fm_env.FastMedoid(
        n_clusters=5, metric="euclidean", backend="rust", random_state=1402
    ).fit(X)
    est_fk = fk_env.GeoBanditMedoids(
        n_clusters=5, metric="euclidean", random_state=1402
    ).fit(X)
    fm_verify_estimator_fit(est_fm, X, k=5, metric="euclidean")
    fm_verify_estimator_fit(est_fk, X, k=5, metric="euclidean")
    assert np.array_equal(est_fm.medoid_indices_, est_fk.medoid_indices_)
    assert np.isclose(est_fm.inertia_, est_fk.inertia_, rtol=1e-12, atol=1e-12)
    assert est_fm.result_.n_distance_evals == est_fk.result_.n_distance_evals

    res_fk_tri = fk_env.root_pkg.trishell_fast_pam1(
        X, k=5, metric="euclidean", eager_fallback=True, random_state=1402
    )
    res_fm_tri = fm_env.root_pkg.trishell_fast_pam1(
        X, k=5, metric="euclidean", eager_fallback=True, random_state=1402
    )
    assert np.array_equal(res_fk_tri.medoid_indices, res_fm_tri.medoid_indices)
    assert res_fk_tri.n_distance_evals == res_fm_tri.n_distance_evals


@pytest.mark.tier1
def test_t1_f14_03_pyo3_standalone_entrypoints_accept_certified_and_device(fm_env):
    rs = fm_env.rust_ext
    solve_params = set(inspect.signature(rs.solve).parameters.keys())
    db_r2_params = set(inspect.signature(rs.dual_bridge_regime2).parameters.keys())
    assert "certified" in solve_params or "config" in solve_params
    assert "device" in solve_params

    X, _ = oh.make_gaussian_blobs(n=120, k=4, d=8, seed=1403)
    raw_solve = rs.solve(X, 4, metric="euclidean", seed=1403, device="cpu", certified=False)
    assert len(raw_solve) == 8
    assert np.asarray(raw_solve[0]).shape == (4,)

    X_r2, _ = oh.make_gaussian_blobs(n=1500, k=5, d=40, seed=1403)
    raw_db = rs.dual_bridge_regime2(X_r2, 5, metric="euclidean", seed=1403, certified=True)
    assert len(raw_db) == 8
    assert "certified" in db_r2_params or isinstance(raw_db[7], dict)
    oh.assert_regime2_diagnostics(raw_db[7], certified_expected=True)


@pytest.mark.tier1
def test_t1_f14_04_minimal_python_oracles_ilp_and_lagrangian_dual(fm_env, fk_env):
    X, _ = oh.make_gaussian_blobs(n=16, k=3, d=4, seed=1404)
    D = oh.oracle_pairwise_distances(X, metric="euclidean")
    _, cost_oracle_ilp = oh.oracle_exact_ilp(D, k=3)
    lp_lb_oracle = oh.oracle_lp_lower_bound(D, k=3)

    res_ilp = fk_env.root_pkg.ilp_kmedoids(D, k=3, metric="precomputed")
    res_ilp_alias = fm_env.root_pkg.solve_kmedoids_ilp(X, k=3, metric="euclidean")
    assert np.isclose(res_ilp.total_deviation, cost_oracle_ilp, rtol=1e-9, atol=1e-9)
    assert np.isclose(res_ilp_alias.total_deviation, cost_oracle_ilp, rtol=1e-9, atol=1e-9)

    lag_lb = float(fk_env.root_pkg.lagrangian_dual_lower_bound(D, k=3, metric="precomputed"))
    assert np.isfinite(lag_lb)
    assert lag_lb <= cost_oracle_ilp + 1e-6
    assert lp_lb_oracle <= cost_oracle_ilp + 1e-6


@pytest.mark.tier1
def test_t1_f14_05_fast_kmedoids_44_exports_and_fastmedoid_exports(fm_env, fk_env):
    assert len(fk_env.root_pkg.__all__) == 44
    assert "FastMedoid" not in fk_env.root_pkg.__all__
    for sym in ("FastMedoid", "AblationConfig", "RegimeConfig", "MedoidResult", "GeoBanditMedoids"):
        assert hasattr(fm_env.root_pkg, sym)
        assert sym in fm_env.root_pkg.__all__


# ---------------------------------------------------------------------------
# F15: R3 Regime 2 Contract (certified=True vs auto), Bipartite TriShell & Path A
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_f15_01_bipartite_pam_with_trishell_pruning_parity_and_evals(fm_env):
    X, _ = oh.make_gaussian_blobs(n=500, k=5, d=8, separation=12.0, spread=0.35, seed=1501)
    cs = fm_env.root_pkg.build_boosted_sensitivity_coreset(
        X, k=5, metric="euclidean", coreset_cap=120, rng=1501
    )
    bp_tri = fm_env.root_pkg.bipartite_pam(
        X, cs.indices, cs.weights, k=5, metric="euclidean", is_metric=True, random_state=1501
    )
    bp_unpruned = fm_env.root_pkg.bipartite_pam(
        X, cs.indices, cs.weights, k=5, metric="euclidean", is_metric=False, random_state=1501
    )
    meds_t = np.asarray(bp_tri.medoid_indices, dtype=np.int64)
    meds_u = np.asarray(bp_unpruned.medoid_indices, dtype=np.int64)
    assert meds_t.shape == (5,) and len(np.unique(meds_t)) == 5
    assert meds_u.shape == (5,) and len(np.unique(meds_u)) == 5
    assert np.isclose(bp_tri.total_deviation, bp_unpruned.total_deviation, rtol=1e-6, atol=1e-6)
    assert bp_tri.n_distance_evals <= bp_unpruned.n_distance_evals


@pytest.mark.tier1
def test_t1_f15_02_regime2_certified_true_enforces_full_x_and_coreset_bound(
    fm_env, fm_verify_estimator_fit
):
    X, _ = oh.make_gaussian_blobs(n=2500, k=5, d=40, seed=1502)
    cfg = fm_env.RegimeConfig(
        certified=True,
        regime1_high_d_threshold=32,
        regime1_high_d_max_n=1000,
        dual_bridge_max_m=256,
        dual_bridge_full_x_max_ops=1000,
        bipartite_full_x_max_ops=1000,
    )
    est = fm_env.FastMedoid(
        n_clusters=5,
        metric="euclidean",
        epsilon=0.2,
        backend="rust",
        certified=True,
        config=cfg,
        random_state=1502,
    ).fit(X)
    td = fm_verify_estimator_fit(est, X, k=5, metric="euclidean")
    diag = est.result_.diagnostics
    oh.assert_regime2_diagnostics(diag, certified_expected=True)
    assert diag["guarantee_tier"] == "certified"
    assert diag["is_certified_coreset"] is True
    assert diag["certificate_pool"] == "X"
    assert (
        int(diag["coreset_size"]) >= int(diag["coreset_sample_bound_m"])
        or int(diag["coreset_size"]) == len(X)
    )
    assert float(diag["dual_lower_bound"]) <= td + 1e-6


@pytest.mark.tier1
def test_t1_f15_03_regime2_auto_mode_honest_budget_bounded_diagnostics(
    fm_env, fm_verify_estimator_fit
):
    X, _ = oh.make_gaussian_blobs(n=2500, k=5, d=40, seed=1503)
    cfg = fm_env.RegimeConfig(
        certified=False,
        regime1_high_d_threshold=32,
        regime1_high_d_max_n=1000,
        dual_bridge_max_m=128,
        dual_bridge_full_x_max_ops=1000,
        bipartite_full_x_max_ops=1000,
    )
    est = fm_env.FastMedoid(
        n_clusters=5,
        metric="euclidean",
        epsilon=0.05,
        backend="rust",
        config=cfg,
        random_state=1503,
    ).fit(X)
    td = fm_verify_estimator_fit(est, X, k=5, metric="euclidean")
    diag = est.result_.diagnostics
    oh.assert_regime2_diagnostics(diag, certified_expected=False)
    assert diag["guarantee_tier"] == "budget_bounded"
    assert diag["budget_bounded"] is True
    assert diag["is_certified_coreset"] is False
    assert float(diag["dual_lower_bound"]) <= td + 1e-6


@pytest.mark.tier1
def test_t1_f15_04_theorem13_path_a_sublinear_seeding_large_n(fm_env):
    rs = fm_env.rust_ext
    X, _ = oh.make_gaussian_blobs(n=15_000, k=10, d=8, seed=1504)
    cs_dict = rs.build_boosted_sensitivity_coreset(
        X, k=10, metric="euclidean", epsilon=0.1, coreset_cap=512, seed=1504
    )
    seeds = np.asarray(cs_dict["seed_centers"], dtype=np.int64)
    assert seeds.shape == (10,)
    assert len(np.unique(seeds)) == 10
    assert np.all((seeds >= 0) & (seeds < 15_000))
    n_evals = int(cs_dict["n_distance_evals"])
    assert n_evals > 0
    # Path A sublinear seeding: total evals should avoid multi-trial O(n * k * n_trials) blowup
    assert n_evals < 5 * 15_000 * 10

    seed_td, _ = oh.oracle_total_deviation(X, seeds, metric="euclidean")
    rand_td, _ = oh.oracle_total_deviation(X, np.arange(10, dtype=np.int64), metric="euclidean")
    assert seed_td < 0.5 * rand_td


@pytest.mark.tier1
def test_t1_f15_05_regime0_k_eq_1_sqeuclidean_cosine_and_park_jun(
    fm_env, fm_verify_estimator_fit, fm_verify_medoid_result
):
    for metric in ("sqeuclidean", "cosine"):
        X, _ = oh.make_gaussian_blobs(n=800, k=4, d=8, seed=1505)
        D = oh.oracle_pairwise_distances(X, metric=metric)
        _, exact_td = oh.oracle_exact_1medoid(D)
        est = fm_env.FastMedoid(
            n_clusters=1, metric=metric, backend="rust", random_state=1505
        ).fit(X)
        td = fm_verify_estimator_fit(est, X, k=1, metric=metric)
        assert np.isclose(td, exact_td, rtol=1e-9, atol=1e-9)

    X_pj, _ = oh.make_gaussian_blobs(n=100, k=4, d=6, seed=1505)
    pj_fn = getattr(fm_env.root_pkg, "park_jun")
    res_feat = pj_fn(X_pj, k=4, metric="euclidean")
    fm_verify_medoid_result(res_feat, X_pj, k=4, metric="euclidean")
    D_pj = oh.oracle_pairwise_distances(X_pj, metric="euclidean")
    res_pre = pj_fn(D_pj, k=4, metric="precomputed")
    fm_verify_medoid_result(res_pre, D_pj, k=4, metric="precomputed")


@pytest.mark.tier1
def test_t1_f15_06_trishell_mode_b_anchor_net_large_clusters(
    fm_env, fm_verify_medoid_result
):
    rng = np.random.default_rng(1506)
    k = 4
    m_per = 1800
    d = 32
    parts = []
    init_meds = np.array([c * m_per for c in range(k)], dtype=np.int64)
    for c in range(k):
        center = np.zeros(d, dtype=np.float64)
        center[0] = 100.0 * c
        subopt = center.copy()
        subopt[0] += 4.0
        core = center + np.hstack(
            [rng.normal(0.0, 0.15, size=(30, 2)), rng.normal(0.0, 1e-3, size=(30, d - 2))]
        )
        angles = np.linspace(0.0, 2.0 * np.pi, m_per - 31, endpoint=False)
        shell = np.tile(center, (m_per - 31, 1))
        shell[:, 0] += 2.2 * np.cos(angles)
        shell[:, 1] += 2.2 * np.sin(angles)
        shell[:, 2:] += rng.normal(0.0, 1e-3, size=(m_per - 31, d - 2))
        parts.append(np.vstack([subopt[None, :], core, shell]))
    X = np.ascontiguousarray(np.vstack(parts), dtype=np.float64)

    rs = fm_env.rust_ext
    raw_on = rs.trishell_fast_pam1(
        X,
        k,
        metric="euclidean",
        init=init_meds,
        eager_fallback=False,
        use_anchor_net=True,
        seed=1506,
    )
    raw_off = rs.trishell_fast_pam1(
        X,
        k,
        metric="euclidean",
        init=init_meds,
        eager_fallback=False,
        use_anchor_net=False,
        seed=1506,
    )
    res_on = fm_env.MedoidResult(
        medoid_indices=np.asarray(raw_on[0], dtype=np.int64),
        labels=np.asarray(raw_on[1], dtype=np.int64),
        total_deviation=float(raw_on[2]),
        n_iter=int(raw_on[3]),
        n_distance_evals=int(raw_on[4]),
        regime_used=str(raw_on[5]),
        converged=bool(raw_on[6]),
        diagnostics=dict(raw_on[7] or {}),
    )
    res_off = fm_env.MedoidResult(
        medoid_indices=np.asarray(raw_off[0], dtype=np.int64),
        labels=np.asarray(raw_off[1], dtype=np.int64),
        total_deviation=float(raw_off[2]),
        n_iter=int(raw_off[3]),
        n_distance_evals=int(raw_off[4]),
        regime_used=str(raw_off[5]),
        converged=bool(raw_off[6]),
        diagnostics=dict(raw_off[7] or {}),
    )
    td_on = fm_verify_medoid_result(res_on, X, k=k, metric="euclidean")
    td_off = fm_verify_medoid_result(res_off, X, k=k, metric="euclidean")
    assert np.isclose(td_on, td_off, rtol=1e-9, atol=1e-9)
    assert res_on.n_distance_evals < res_off.n_distance_evals


# ---------------------------------------------------------------------------
# F16: R5 Precision Tiers (auto Higham vs f64) & Config-Driven CUDA Dispatch
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_t1_f16_01_high_d_128_regime2_cpu_precision_auto_vs_f64(
    fm_env, fm_verify_estimator_fit, metric: str
):
    X, _ = oh.make_gaussian_blobs(n=2500, k=8, d=128, seed=1601)
    cfg = fm_env.RegimeConfig(regime1_high_d_threshold=32, regime1_high_d_max_n=1000)
    est_auto = fm_env.FastMedoid(
        n_clusters=8,
        metric=metric,
        device="cpu",
        backend="rust",
        config=cfg,
        ablation=fm_env.AblationConfig(precision_mode="auto"),
        random_state=1601,
    ).fit(X)
    est_f64 = fm_env.FastMedoid(
        n_clusters=8,
        metric=metric,
        device="cpu",
        backend="rust",
        config=cfg,
        ablation=fm_env.AblationConfig(precision_mode="f64"),
        random_state=1601,
    ).fit(X)
    td_auto = fm_verify_estimator_fit(est_auto, X, k=8, metric=metric, rtol=1e-4, atol=1e-3)
    td_f64 = fm_verify_estimator_fit(est_f64, X, k=8, metric=metric)
    assert td_auto <= 1.01 * td_f64 + 1e-2


@pytest.mark.tier1
@pytest.mark.cuda
def test_t1_f16_02_cuda_regime3_high_d_voronoi_and_stage4(
    fm_env, fm_cuda_available: bool, fm_verify_estimator_fit
):
    assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    X, _ = oh.make_high_k_blobs(n=800, k=30, d=128, seed=1602)
    est_cuda = fm_env.FastMedoid(
        n_clusters=30, metric="euclidean", device="cuda", backend="cuda", random_state=1602
    ).fit(X)
    est_cpu = fm_env.FastMedoid(
        n_clusters=30, metric="euclidean", device="cpu", backend="rust", random_state=1602
    ).fit(X)
    assert est_cuda.backend_used_ == "cuda"
    td_cuda = fm_verify_estimator_fit(est_cuda, X, k=30, metric="euclidean", rtol=1e-4, atol=1e-2)
    td_cpu = fm_verify_estimator_fit(est_cpu, X, k=30, metric="euclidean")
    oh.assert_regime3_diagnostics(est_cuda.result_.diagnostics)
    assert td_cuda <= 1.02 * td_cpu + 1e-2


@pytest.mark.tier1
@pytest.mark.cuda
def test_t1_f16_03_cuda_regime1_hybrid_trishell_dispatch(
    fm_env, fm_cuda_available: bool, fm_verify_estimator_fit
):
    assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    X, _ = oh.make_gaussian_blobs(n=1500, k=10, d=128, seed=1603)
    est_cuda = fm_env.FastMedoid(
        n_clusters=10, metric="euclidean", device="cuda", backend="cuda", random_state=1603
    ).fit(X)
    est_cpu = fm_env.FastMedoid(
        n_clusters=10, metric="euclidean", device="cpu", backend="rust", random_state=1603
    ).fit(X)
    assert est_cuda.backend_used_ == "cuda"
    td_cuda = fm_verify_estimator_fit(est_cuda, X, k=10, metric="euclidean", rtol=1e-4, atol=1e-2)
    td_cpu = fm_verify_estimator_fit(est_cpu, X, k=10, metric="euclidean")
    assert td_cuda <= 1.02 * td_cpu + 1e-2


@pytest.mark.tier1
@pytest.mark.cuda
def test_t1_f16_04_cuda_d1_seeding_and_standalone_cuda_entrypoints(
    fm_env, fm_cuda_available: bool, fm_verify_medoid_result
):
    assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    rs = fm_env.rust_ext

    def _to_res(raw: tuple[Any, ...]) -> Any:
        return fm_env.MedoidResult(
            medoid_indices=np.asarray(raw[0], dtype=np.int64),
            labels=np.asarray(raw[1], dtype=np.int64),
            total_deviation=float(raw[2]),
            n_iter=int(raw[3]),
            n_distance_evals=int(raw[4]),
            regime_used=str(raw[5]),
            converged=bool(raw[6]),
            diagnostics=dict(raw[7] or {}),
        )

    X_r3, _ = oh.make_high_k_blobs(n=600, k=26, d=128, seed=1604)
    raw_hk = rs.high_k_medoids(X_r3, k=26, metric="euclidean", device="cuda", random_state=1604)
    fm_verify_medoid_result(_to_res(raw_hk), X_r3, k=26, metric="euclidean", rtol=1e-4, atol=1e-2)

    X_r2, _ = oh.make_gaussian_blobs(n=800, k=6, d=128, seed=1604)
    cfg_r2 = fm_env.RegimeConfig(regime1_max_n=100, regime1_high_d_max_n=100)
    raw_r2 = rs.solve(
        X_r2,
        6,
        metric="euclidean",
        method="coreset",
        device="cuda",
        seed=1604,
        config=cfg_r2,
    )
    fm_verify_medoid_result(_to_res(raw_r2), X_r2, k=6, metric="euclidean", rtol=1e-4, atol=1e-2)
    est_r2 = fm_env.FastMedoid(
        n_clusters=6,
        metric="euclidean",
        method="coreset",
        device="cuda",
        backend="cuda",
        config=cfg_r2,
        random_state=1604,
    ).fit(X_r2)
    assert est_r2.backend_used_ == "cuda"
    fm_verify_medoid_result(est_r2.result_, X_r2, k=6, metric="euclidean", rtol=1e-4, atol=1e-2)


@pytest.mark.tier1
def test_t1_f16_05_precision_mode_f64_exact_high_d_and_benchmark_baselines(
    fm_env, fm_repo_root: Path, fm_verify_estimator_fit
):
    X, _ = oh.make_offset_data(n=200, k=5, d=128, offset=1e5, seed=1605)
    est = fm_env.FastMedoid(
        n_clusters=5,
        metric="euclidean",
        device="cpu",
        backend="rust",
        ablation=fm_env.AblationConfig(precision_mode="f64"),
        random_state=1605,
    ).fit(X)
    fm_verify_estimator_fit(est, X, k=5, metric="euclidean", rtol=1e-10, atol=1e-10)

    mod = _load_script_module(fm_repo_root / "benchmarks" / "run_benchmarks.py", "fm_run_benchmarks_f16")
    assert "kmedoids_fasterpam_random" in mod.AVAILABLE_METHODS
    assert "kmeans_plus_snap" in mod.AVAILABLE_METHODS


# ---------------------------------------------------------------------------
# F8 Tier 1 Gap Fills (reach >= 7 Tier 1 tests for SplitMerge-HighK)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_f08_07_regime3_split_merge_diagnostic_contract(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_high_k_blobs(n=750, k=30, d=8, seed=807)
    est = fm_env.FastMedoid(
        n_clusters=30, metric="euclidean", method="high_k", backend="rust", random_state=807
    ).fit(X)
    fm_verify_estimator_fit(est, X, k=30, metric="euclidean")
    assert est.result_.regime_used == "regime3_high_k"
    diag = est.result_.diagnostics
    oh.assert_regime3_diagnostics(diag)
    assert float(diag["split_merge_max_gain_split"]) >= 0.0
    expected_gap = max(
        0.0,
        float(diag["split_merge_max_gain_split"]) - float(diag["split_merge_min_removal_loss"]),
    )
    assert float(diag["split_merge_certificate_gap"]) == pytest.approx(expected_gap, abs=1e-9)


@pytest.mark.tier1
def test_t1_f08_08_regime3_weighted_sqeuclidean_voronoi_contract(fm_env, fm_verify_estimator_fit):
    X, _ = oh.make_high_k_blobs(n=700, k=28, d=8, seed=808)
    w = oh.make_pareto_weights(700, alpha=1.5, seed=808)
    est = fm_env.FastMedoid(
        n_clusters=28, metric="sqeuclidean", method="high_k", backend="rust", random_state=808
    ).fit(X, sample_weight=w)
    fm_verify_estimator_fit(est, X, k=28, metric="sqeuclidean", sample_weight=w)
    assert est.result_.regime_used == "regime3_high_k"
    oh.assert_regime3_diagnostics(est.result_.diagnostics)
