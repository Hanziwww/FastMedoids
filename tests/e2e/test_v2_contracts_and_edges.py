# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 & Tier 2 opaque-box E2E tests for `fast_kmedoids` contracts and edge cases.

Invariant: NEVER import `fast_kmedoids` at module top-level; all runtime access goes
through `fk_env`, `verify_medoid_result`, `repo_root`, and `oracle_utils`.
"""

from __future__ import annotations

import ast
import dataclasses
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import oracle_utils as ou

ALL_METRICS = ("euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine", "precomputed")
STRICT_METRICS = ("euclidean", "manhattan", "chebyshev")


def _make_dataset(metric: str, n: int = 48, k: int = 3, d: int = 4, seed: int = 100) -> tuple[np.ndarray, np.ndarray]:
    X, y = ou.make_gaussian_blobs(n=n, k=k, d=d, spread=0.7, separation=6.0, seed=seed)
    if metric == "precomputed":
        return ou.oracle_pairwise_distances(X, metric="euclidean"), y
    return X, y


def _make_triangle_trap_matrix(n: int = 12, seed: int = 77) -> np.ndarray:
    """Symmetric zero-diag matrix with a planted metric triangle violation D[0,1] > D[0,2] + D[2,1]."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    # Force points 0, 1, 2 into a severe triangle trap: 10.0 > 0.01 + 0.01
    D[0, 1] = D[1, 0] = 10.0
    D[0, 2] = D[2, 0] = 0.01
    D[1, 2] = D[2, 1] = 0.01
    np.fill_diagonal(D, 0.0)
    return D


# ---------------------------------------------------------------------------
# Tier 1: Stack Hygiene, Public Exports, Happy Paths & API Surface
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_v2_t1_01_stack_hygiene_exports_and_metric_specs(fk_env, repo_root: Path):
    # 1. pyproject.toml dependency hygiene (only Python/NumPy/SciPy/Numba/Torch/psutil stack)
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    for req in ("numpy", "scipy", "numba", "torch", "psutil"):
        assert req in pyproject_text

    # 2. AST scan of fast_kmedoids/**/*.py: zero non-stack third-party imports
    allowed_roots = set(sys.stdlib_module_names) | {
        "fast_kmedoids",
        "fastmedoid",
        "numpy",
        "scipy",
        "numba",
        "torch",
        "psutil",
    }
    pkg_dir = repo_root / "fast_kmedoids"
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert len(py_files) >= 10
    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_name = alias.name.split(".")[0]
                    assert root_name in allowed_roots, f"Forbidden import {alias.name!r} in {py_path}"
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    root_name = node.module.split(".")[0]
                    assert root_name in allowed_roots, f"Forbidden import {node.module!r} in {py_path}"
            elif isinstance(node, ast.Call):
                func = node.func
                is_dyn_import = (
                    (isinstance(func, ast.Name) and func.id in {"__import__", "import_module"})
                    or (isinstance(func, ast.Attribute) and func.attr in {"__import__", "import_module"})
                )
                if not is_dyn_import:
                    continue
                target_arg = node.args[0] if node.args else next(
                    (kw.value for kw in node.keywords if kw.arg == "name"), None
                )
                assert target_arg is not None, f"Unrecognized dynamic import call in {py_path}"
                if isinstance(target_arg, ast.Constant) and isinstance(target_arg.value, str):
                    mod_str = target_arg.value
                    if mod_str.startswith("."):
                        pkg_arg = node.args[1] if len(node.args) > 1 else next(
                            (kw.value for kw in node.keywords if kw.arg == "package"), None
                        )
                        if isinstance(pkg_arg, ast.Constant) and isinstance(pkg_arg.value, str):
                            pkg_root = pkg_arg.value.split(".")[0]
                            assert pkg_root in allowed_roots, (
                                f"Forbidden dynamic relative import package {pkg_arg.value!r} in {py_path}"
                            )
                    else:
                        root_name = mod_str.split(".")[0]
                        assert root_name in allowed_roots, (
                            f"Forbidden dynamic import {mod_str!r} in {py_path}"
                        )
                elif isinstance(target_arg, ast.JoinedStr):
                    first_part = target_arg.values[0] if target_arg.values else None
                    assert isinstance(first_part, ast.Constant) and isinstance(first_part.value, str), (
                        f"Unconstrained dynamic f-string import in {py_path}"
                    )
                    prefix = first_part.value
                    if not prefix.startswith("."):
                        assert "." in prefix and prefix.split(".")[0] in allowed_roots, (
                            f"Forbidden dynamic f-string import prefix {prefix!r} in {py_path}"
                        )
                else:
                    raise AssertionError(f"Forbidden non-literal dynamic import in {py_path}")

    # 3. Clean subprocess import check
    probe_code = (
        "import sys, numpy as np\n"
        "import fast_kmedoids as fk\n"
        "X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [3.0, 4.0]])\n"
        "res = fk.GeoBanditMedoids(n_clusters=3, metric='euclidean', device='cpu', random_state=0).fit(X)\n"
        "assert res.medoid_indices_.shape == (3,)\n"
        "forbidden = {'sklearn', 'kmedoids', 'pyclustering', 'cython', 'Cython', 'pandas', 'polars', 'faiss', 'cupy'}\n"
        "loaded_roots = {m.split('.')[0] for m in sys.modules}\n"
        "assert not (loaded_roots & forbidden), f'Unexpected modules loaded: {loaded_roots & forbidden}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Subprocess import check failed:\n{proc.stderr}"

    # 4. __all__ backward compatibility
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
    pkg = fk_env.root_pkg
    assert expected_all.issubset(set(pkg.__all__))
    for name in expected_all:
        assert hasattr(pkg, name), f"Missing public symbol {name!r}"

    # 5. RegimeConfig defaults contract
    cfg = pkg.RegimeConfig()
    expected_defaults = {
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
    cfg_dict = dataclasses.asdict(cfg)
    for field_name, expected_val in expected_defaults.items():
        assert cfg_dict[field_name] == expected_val, (
            f"RegimeConfig.{field_name}={cfg_dict[field_name]!r} != {expected_val!r}"
        )

    # 6. get_metric_spec across all 6 metrics + overrides
    spec_expectations = {
        "euclidean": (True, True, True, True),
        "manhattan": (True, False, True, True),
        "chebyshev": (True, False, True, True),
        "sqeuclidean": (False, True, True, True),
        "cosine": (False, True, True, True),
        "precomputed": (False, False, False, False),
    }
    for m_name, (exp_metric, exp_gemm, exp_simd, exp_sym) in spec_expectations.items():
        spec = pkg.get_metric_spec(m_name)
        assert spec.name == m_name
        assert spec.is_metric is exp_metric
        assert spec.supports_gemm is exp_gemm
        assert spec.supports_simd is exp_simd
        assert spec.symmetric is exp_sym
        assert pkg.is_metric_dissimilarity(m_name) is exp_metric
        spec_false = pkg.get_metric_spec(m_name, is_metric=False)
        assert spec_false.is_metric is False

    spec_pre_true = pkg.get_metric_spec("precomputed", is_metric=True)
    assert spec_pre_true.is_metric is True
    assert spec_pre_true.symmetric is True

    for non_tri in ("sqeuclidean", "cosine"):
        with pytest.raises(ValueError):
            pkg.get_metric_spec(non_tri, is_metric=True)
    with pytest.raises(ValueError):
        pkg.get_metric_spec("unknown_metric")


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ALL_METRICS)
def test_v2_t1_02_geobandit_happy_path_all_metrics(fk_env, verify_medoid_result, metric: str):
    data, _ = _make_dataset(metric, n=72, k=3, d=5, seed=202)
    est1 = fk_env.GeoBanditMedoids(n_clusters=3, metric=metric, device="cpu", random_state=42)
    labels = est1.fit_predict(data)
    cost1 = verify_medoid_result(est1.result_, data, k=3, metric=metric)

    est2 = fk_env.GeoBanditMedoids(n_clusters=3, metric=metric, device="cpu", random_state=42).fit(data)
    assert est1.inertia_ == pytest.approx(est1.result_.total_deviation, rel=1e-12, abs=1e-12)
    assert np.array_equal(labels, est1.labels_)
    assert np.array_equal(est1.medoid_indices_, est2.medoid_indices_)
    assert est1.inertia_ == pytest.approx(est2.inertia_, rel=1e-12, abs=1e-12)

    D_full = data if metric == "precomputed" else ou.oracle_pairwise_distances(data, metric=metric)
    _, pam_cost, _ = ou.oracle_classic_pam(D_full, k=3)
    rng = np.random.default_rng(7)
    rand_cost, _ = ou.oracle_total_deviation(D_full, rng.choice(72, size=3, replace=False), metric="precomputed")
    assert cost1 <= 1.05 * pam_cost + 1e-7
    assert cost1 < 0.7 * rand_cost


@pytest.mark.tier1
@pytest.mark.parametrize("metric", ALL_METRICS)
def test_v2_t1_03_exact_apis_all_metrics_and_determinism(fk_env, verify_medoid_result, metric: str):
    data, _ = _make_dataset(metric, n=42, k=3, d=4, seed=303)
    ex = fk_env.exact

    b1 = ex.build_init(data, k=3, metric=metric, device="cpu")
    b2 = ex.build_init(data, k=3, metric=metric, device="cpu")
    assert b1.shape == (3,) and len(np.unique(b1)) == 3
    assert np.array_equal(b1, b2)

    l1 = ex.lab_init(data, k=3, metric=metric, random_state=11, device="cpu")
    l2 = ex.lab_init(data, k=3, metric=metric, random_state=11, device="cpu")
    assert l1.shape == (3,) and len(np.unique(l1)) == 3
    assert np.array_equal(l1, l2)

    r_classic = ex.classic_pam(data, k=3, metric=metric, init="build", device="cpu")
    r_fp1 = ex.fast_pam1(data, k=3, metric=metric, init="build", device="cpu")
    r_tri = ex.trishell_fast_pam1(data, k=3, metric=metric, init="build", device="cpu")
    r_bfp = ex.batched_faster_pam(data, k=3, metric=metric, init="lab", random_state=13, device="cpu")
    r_fp = ex.faster_pam(data, k=3, metric=metric, init="lab", random_state=13, device="cpu")
    r_pj = ex.park_jun(data, k=3, metric=metric, device="cpu")

    c_classic = verify_medoid_result(r_classic, data, k=3, metric=metric)
    c_fp1 = verify_medoid_result(r_fp1, data, k=3, metric=metric)
    c_tri = verify_medoid_result(r_tri, data, k=3, metric=metric)
    c_bfp = verify_medoid_result(r_bfp, data, k=3, metric=metric)
    c_fp = verify_medoid_result(r_fp, data, k=3, metric=metric)
    verify_medoid_result(r_pj, data, k=3, metric=metric)

    assert np.isclose(c_fp1, c_classic, rtol=1e-10, atol=1e-10)
    assert np.isclose(c_tri, c_fp1, rtol=1e-10, atol=1e-10)
    assert np.isclose(c_bfp, c_fp, rtol=1e-10, atol=1e-10)

    r_bfp_rep = ex.batched_faster_pam(data, k=3, metric=metric, init="lab", random_state=13, device="cpu")
    assert np.array_equal(r_bfp.medoid_indices, r_bfp_rep.medoid_indices)


@pytest.mark.tier1
def test_v2_t1_04_pruning_and_snapping_apis(fk_env):
    pkg = fk_env.root_pkg
    rng = np.random.default_rng(404)
    X, _ = ou.make_gaussian_blobs(n=45, k=3, d=5, spread=0.9, separation=4.0, seed=404)
    w = rng.uniform(0.5, 2.5, size=45)

    # 1. trimed_1medoid across certified metrics + precomputed
    for m in STRICT_METRICS:
        idx, cost = pkg.trimed_1medoid(X, metric=m, is_metric=True, weights=w, device="cpu")
        D_m = ou.oracle_pairwise_distances(X, metric=m)
        ref_idx, ref_cost = ou.oracle_exact_1medoid(D_m, sample_weight=w)
        assert np.isclose(cost, ref_cost, rtol=1e-10, atol=1e-10)
        assert 0 <= idx < 45
        if idx != ref_idx:
            c_idx, _ = ou.oracle_total_deviation(D_m, np.array([idx]), metric="precomputed", sample_weight=w)
            assert np.isclose(c_idx, ref_cost, rtol=1e-10, atol=1e-10)

    D_euc = ou.oracle_pairwise_distances(X, metric="euclidean")
    idx_p, cost_p = pkg.trimed_1medoid(D_euc, metric="precomputed", is_metric=True, weights=w)
    _, ref_euc = ou.oracle_exact_1medoid(D_euc, sample_weight=w)
    assert 0 <= idx_p < 45 and np.isclose(cost_p, ref_euc, rtol=1e-10, atol=1e-10)

    # 2. batched_1medoid_exact CSR contract: sizes [10, 14, 0, 22, 12] -> total 58
    X_csr = rng.normal(size=(58, 4))
    w_csr = np.ones(58, dtype=np.float64)
    # Last cluster (indices 46..58, size 12) has all-zero weights; cluster 3 (24..46) has size 22 > max_cluster_size=16
    w_csr[46:] = 0.0
    offsets = np.array([0, 10, 24, 24, 46, 58], dtype=np.int64)
    ordered_idx = np.arange(58, dtype=np.int64)

    meds_no_fb, costs_no_fb, handled_no_fb = pkg.batched_1medoid_exact(
        X_csr,
        offsets,
        ordered_idx,
        metric="euclidean",
        is_metric=True,
        weights=w_csr,
        max_cluster_size=16,
        fallback_trimed=False,
    )
    assert list(handled_no_fb) == [True, True, False, False, True]
    assert meds_no_fb[2] == -1 and meds_no_fb[3] == -1
    assert costs_no_fb[4] == pytest.approx(0.0, abs=1e-12) and meds_no_fb[4] == 46

    meds_fb, costs_fb, handled_fb = pkg.batched_1medoid_exact(
        X_csr,
        offsets,
        ordered_idx,
        metric="euclidean",
        is_metric=True,
        weights=w_csr,
        max_cluster_size=16,
        fallback_trimed=True,
    )
    assert list(handled_fb) == [True, True, False, True, True]
    for j, (s, e) in enumerate([(0, 10), (10, 24), (24, 46)]):
        c_idx = [0, 1, 3][j]
        D_sub = ou.oracle_pairwise_distances(X_csr[s:e], metric="euclidean")
        _, ref_c = ou.oracle_exact_1medoid(D_sub, sample_weight=w_csr[s:e])
        assert s <= meds_fb[c_idx] < e
        assert np.isclose(costs_fb[c_idx], ref_c, rtol=1e-10, atol=1e-10)

    # Zero-weight cluster exceeding max_cluster_size with fallback_trimed=True
    w_zero_big = np.ones(58, dtype=np.float64)
    w_zero_big[24:46] = 0.0
    meds_zb, costs_zb, handled_zb = pkg.batched_1medoid_exact(
        X_csr,
        offsets,
        ordered_idx,
        metric="manhattan",
        is_metric=True,
        weights=w_zero_big,
        max_cluster_size=16,
        fallback_trimed=True,
    )
    assert handled_zb[3] and 24 <= meds_zb[3] < 46 and costs_zb[3] == pytest.approx(0.0, abs=1e-12)

    for bad_m in ("sqeuclidean", "cosine"):
        with pytest.raises(ValueError):
            pkg.batched_1medoid_exact(X_csr, offsets, ordered_idx, metric=bad_m, is_metric=True)
    with pytest.raises(ValueError):
        pkg.batched_1medoid_exact(X_csr, offsets, ordered_idx, metric="euclidean", is_metric=False)

    # 3. coordinate_median & weiszfeld_geometric_median
    X_cross = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=np.float64)
    cm = pkg.coordinate_median(X_cross)
    gm = pkg.weiszfeld_geometric_median(X_cross, tol=1e-9, max_iter=200)
    assert np.allclose(cm, [0.0, 0.0], atol=1e-12)
    assert np.allclose(gm, [0.0, 0.0], atol=1e-7)

    w_heavy = np.array([1.0, 10.0, 1.0, 1.0, 1.0], dtype=np.float64)
    cm_w = pkg.coordinate_median(X_cross, weights=w_heavy)
    assert np.allclose(cm_w, [1.0, 0.0], atol=1e-12)
    gm_w = pkg.weiszfeld_geometric_median(X_cross, weights=w_heavy, tol=1e-9)
    l2_gm = float(np.sum(w_heavy * np.linalg.norm(X_cross - gm_w, axis=1)))
    l2_cm = float(np.sum(w_heavy * np.linalg.norm(X_cross - cm_w, axis=1)))
    assert l2_gm <= l2_cm + 1e-9

    # 4. snap_clusters_to_medoids monotonicity across all 6 metrics
    X_s, _ = ou.make_gaussian_blobs(n=60, k=3, d=4, spread=1.0, separation=5.0, seed=405)
    for m in ALL_METRICS:
        data_m = ou.oracle_pairwise_distances(X_s, metric="euclidean") if m == "precomputed" else X_s
        init_m = np.array([0, 20, 40], dtype=np.int64)
        init_cost, init_lbls = ou.oracle_total_deviation(data_m, init_m, metric=m)
        snapped = pkg.snap_clusters_to_medoids(
            data_m, init_lbls, init_m, metric=m, top_r=8, rng=0, device="cpu"
        )
        assert snapped.shape == (3,) and len(np.unique(snapped)) == 3
        snap_cost, _ = ou.oracle_total_deviation(data_m, snapped, metric=m)
        assert snap_cost <= init_cost + 1e-9


@pytest.mark.tier1
def test_v2_t1_05_coreset_oracles_bandit_highk_apis(fk_env, verify_medoid_result):
    pkg = fk_env.root_pkg
    rng = np.random.default_rng(505)
    X, _ = ou.make_gaussian_blobs(n=100, k=4, d=5, spread=0.8, separation=6.0, seed=505)
    w = rng.uniform(0.5, 3.0, size=100)

    # 1. d1_seeding + build_sensitivity_coreset + build_boosted_sensitivity_coreset
    s1 = pkg.d1_seeding(X, k=4, metric="euclidean", rng=42, weights=w, device="cpu")
    s2 = pkg.d1_seeding(X, k=4, metric="euclidean", rng=42, weights=w, device="cpu")
    assert s1.shape == (4,) and len(np.unique(s1)) == 4 and np.array_equal(s1, s2)

    W_idx, w_core = pkg.build_sensitivity_coreset(X, k=4, metric="euclidean", epsilon=0.1, rng=7, weights=w)
    assert W_idx.ndim == 1 and len(W_idx) >= 4
    assert np.isclose(np.sum(w_core), np.sum(w), rtol=1e-9, atol=1e-9)

    cr = pkg.build_boosted_sensitivity_coreset(
        X, k=4, metric="euclidean", epsilon=0.15, delta=0.05, rng=7, weights=w, device="cpu"
    )
    assert isinstance(cr, pkg.CoresetResult)
    assert cr.r_w > 0.0 and cr.epsilon == pytest.approx(0.15) and cr.epsilon_eff >= 0.15 - 1e-12
    assert cr.p_exponent == 1 and cr.n_trials >= 1 and cr.alpha > 0.0 and cr.total_sensitivity > 0.0
    assert cr.seed_centers.shape == (4,) and cr.seed_cost >= 0.0 and cr.is_exact is False
    assert np.isclose(np.sum(cr.weights), np.sum(w), rtol=1e-9, atol=1e-9)
    assert np.isclose(np.sum(cr.raw_weights) / cr.r_w, np.sum(w), rtol=1e-9, atol=1e-9)

    # is_exact=True when u <= k
    X_small_u = np.repeat(X[:3], 10, axis=0)
    cr_exact = pkg.build_boosted_sensitivity_coreset(X_small_u, k=4, metric="euclidean", rng=0, device="cpu")
    assert cr_exact.is_exact is True and cr_exact.seed_cost == pytest.approx(0.0, abs=1e-12)

    # 2. bipartite_pam (coreset client space -> full X facility pool)
    res_bip = pkg.bipartite_pam(
        X, clients=cr.indices, client_weights=cr.weights, k=4, metric="euclidean", random_state=5, device="cpu"
    )
    assert res_bip.medoid_indices.shape == (4,) and len(np.unique(res_bip.medoid_indices)) == 4
    assert res_bip.labels.shape == (len(cr.indices),)
    sub_D = ou.oracle_pairwise_distances(X[cr.indices], X[res_bip.medoid_indices], metric="euclidean")
    assert np.isclose(res_bip.total_deviation, float(np.sum(cr.weights * np.min(sub_D, axis=1))), rtol=1e-9)

    # 3. Oracles: ilp_kmedoids / solve_kmedoids_ilp / lagrangian_dual_lower_bound / lagrangian_dual_bound / DualBridge
    X_sm = X[:24]
    w_sm = w[:24]
    res_ilp1 = pkg.ilp_kmedoids(X_sm, k=3, metric="euclidean", weights=w_sm, device="cpu")
    res_ilp2 = pkg.solve_kmedoids_ilp(X_sm, k=3, metric="euclidean", weights=w_sm, device="cpu")
    c_ilp = verify_medoid_result(res_ilp1, X_sm, k=3, metric="euclidean", sample_weight=w_sm)
    assert np.isclose(res_ilp2.total_deviation, c_ilp, rtol=1e-12, atol=1e-12)
    _, oracle_ilp_c = ou.oracle_exact_ilp(ou.oracle_pairwise_distances(X_sm, metric="euclidean"), k=3, sample_weight=w_sm)
    assert np.isclose(c_ilp, oracle_ilp_c, rtol=1e-9, atol=1e-9)

    lb1 = pkg.lagrangian_dual_lower_bound(X_sm, k=3, metric="euclidean", weights=w_sm, max_iter=80, device="cpu")
    lb2 = pkg.lagrangian_dual_bound(X_sm, k=3, metric="euclidean", weights=w_sm, max_iter=80, device="cpu")
    assert 0.0 <= lb1 <= c_ilp + 1e-7
    assert lb1 == pytest.approx(lb2, rel=1e-12, abs=1e-12)

    db_res = pkg.dual_bridge_escape_and_bound(
        X,
        coreset_indices=cr.indices,
        coreset_weights=cr.weights,
        full_weights=w,
        medoids_init=res_bip.medoid_indices,
        metric="euclidean",
        r_w=cr.r_w,
        epsilon_eff=cr.epsilon_eff,
        delta=cr.delta,
        max_iter=30,
        is_certified_coreset=False,
        device="cpu",
    )
    assert isinstance(db_res, pkg.DualBridgeResult)
    assert db_res.total_deviation > 0.0
    assert 0.0 < db_res.dual_lower_bound <= db_res.total_deviation + 1e-7
    assert db_res.duality_gap == pytest.approx(max(0.0, db_res.total_deviation - db_res.dual_lower_bound), abs=1e-9)
    assert db_res.certificate_pool in {"W", "X"}
    assert db_res.rescaling_factor_rw == pytest.approx(cr.r_w)
    assert isinstance(db_res.escaped, bool)

    cr_cert = pkg.build_boosted_sensitivity_coreset(
        X,
        k=4,
        metric="euclidean",
        epsilon=0.15,
        delta=0.05,
        rng=7,
        weights=w,
        device="cpu",
        certified=True,
    )
    assert cr_cert.is_certified_coreset is True
    db_cert = pkg.dual_bridge_escape_and_bound(
        X,
        coreset_indices=cr_cert.indices,
        coreset_weights=cr_cert.weights,
        full_weights=w,
        medoids_init=res_bip.medoid_indices,
        metric="euclidean",
        r_w=cr_cert.r_w,
        epsilon_eff=cr_cert.epsilon_eff,
        delta=cr_cert.delta,
        max_iter=30,
        is_certified_coreset=True,
        device="cpu",
    )
    assert db_cert.total_deviation > 0.0
    assert 0.0 < db_cert.dual_lower_bound <= db_cert.total_deviation + 1e-7
    assert db_cert.dual_lower_bound >= 0.4 * db_cert.total_deviation

    # 4. Bandit & High-k APIs
    init_m = np.array([0, 25, 50, 75], dtype=np.int64)
    init_td, _ = ou.oracle_total_deviation(X, init_m, metric="euclidean", sample_weight=w)
    res_sb = pkg.safe_bandit_swap(X, init_m, metric="euclidean", weights=w, rng=1, device="cpu")
    res_cv = pkg.cv_bandit_swap(X, init_m, metric="euclidean", weights=w, rng=1, device="cpu")
    c_sb = verify_medoid_result(res_sb, X, k=4, metric="euclidean", sample_weight=w)
    c_cv = verify_medoid_result(res_cv, X, k=4, metric="euclidean", sample_weight=w)
    assert c_sb <= init_td + 1e-9 and c_cv <= init_td + 1e-9

    for res_b in (
        pkg.bandit_pam(X, k=4, metric="euclidean", weights=w, random_state=3, device="cpu"),
        pkg.clara(X, k=4, metric="euclidean", weights=w, random_state=3, device="cpu"),
        pkg.clarans(X, k=4, metric="euclidean", weights=w, random_state=3, device="cpu"),
    ):
        verify_medoid_result(res_b, X, k=4, metric="euclidean", sample_weight=w)

    res_hk = pkg.high_k_medoids(X, k=10, metric="euclidean", knn_k=12, weights=w, rng=3, device="cpu")
    verify_medoid_result(res_hk, X, k=10, metric="euclidean", sample_weight=w)
    for diag_k in (
        "split_merge_min_removal_loss",
        "split_merge_max_gain_split",
        "split_merge_certificate_gap",
        "split_merge_teleports",
        "split_merge_certified",
    ):
        assert diag_k in res_hk.diagnostics


# ---------------------------------------------------------------------------
# Tier 2: Boundaries, Edge Cases, Numerical Guardrails & A3 Safety
# ---------------------------------------------------------------------------


@pytest.mark.tier2
@pytest.mark.parametrize("metric", ALL_METRICS)
def test_v2_t2_01_k_boundaries_all_metrics(fk_env, verify_medoid_result, metric: str):
    n = 16
    data, _ = _make_dataset(metric, n=n, k=4, d=4, seed=601)
    D_full = data if metric == "precomputed" else ou.oracle_pairwise_distances(data, metric=metric)

    for k in (1, n - 1, n):
        res_gb = fk_env.GeoBanditMedoids(n_clusters=k, metric=metric, device="cpu", random_state=0).fit(data)
        c_gb = verify_medoid_result(res_gb.result_, data, k=k, metric=metric)

        res_ilp = fk_env.oracles.ilp_kmedoids(data, k=k, metric=metric, device="cpu")
        c_ilp = verify_medoid_result(res_ilp, data, k=k, metric=metric)
        lb = fk_env.oracles.lagrangian_dual_lower_bound(data, k=k, metric=metric, device="cpu")

        _, ref_cost = ou.oracle_exact_ilp(D_full, k=k)
        assert np.isclose(c_gb, ref_cost, rtol=1e-9, atol=1e-9)
        assert np.isclose(c_ilp, ref_cost, rtol=1e-9, atol=1e-9)
        assert np.isclose(lb, ref_cost, rtol=1e-9, atol=1e-9)


@pytest.mark.tier2
def test_v2_t2_01b_nonzero_diag_precomputed_k_eq_n_and_invalid_k(fk_env, verify_medoid_result):
    rng = np.random.default_rng(602)
    n = 8
    D = rng.uniform(2.0, 5.0, size=(n, n))
    # Force diagonal strictly larger than off-diagonal entries on some rows
    np.fill_diagonal(D, 10.0)
    D[0, 3] = 0.25
    D[4, 2] = 0.50

    res = fk_env.GeoBanditMedoids(
        n_clusters=n, metric="precomputed", is_metric=False, device="cpu", random_state=0
    ).fit(D)
    cost = verify_medoid_result(res.result_, D, k=n, metric="precomputed")
    expected_labels = np.argmin(D, axis=1)
    expected_td = float(np.sum(D[np.arange(n), expected_labels]))
    assert np.array_equal(res.labels_, expected_labels)
    assert np.isclose(cost, expected_td, rtol=1e-12, atol=1e-12)

    X = rng.normal(size=(n, 3))
    for bad_k in (0, -1, n + 1, True, False):
        with pytest.raises(ValueError):
            fk_env.GeoBanditMedoids(n_clusters=bad_k, metric="euclidean", device="cpu").fit(X)


@pytest.mark.tier2
def test_v2_t2_02_zero_and_sparse_weights(fk_env, verify_medoid_result):
    rng = np.random.default_rng(701)
    X, _ = ou.make_gaussian_blobs(n=30, k=4, d=4, spread=0.7, separation=5.0, seed=701)

    # nnz(w) == 1 < k -> optimal TD == 0.0
    w_one = np.zeros(30, dtype=np.float64)
    w_one[12] = 5.0
    res_one = fk_env.GeoBanditMedoids(n_clusters=4, metric="euclidean", device="cpu", random_state=0).fit(
        X, sample_weight=w_one
    )
    c_one = verify_medoid_result(res_one.result_, X, k=4, metric="euclidean", sample_weight=w_one)
    assert c_one == pytest.approx(0.0, abs=1e-12)
    assert 12 in set(res_one.medoid_indices_.tolist())

    # nnz(w) == k - 1 -> optimal TD == 0.0 across exact, coreset/DualBridge, high_k
    w_km1 = np.zeros(30, dtype=np.float64)
    pos_idx = [2, 11, 23]
    w_km1[pos_idx] = [1.5, 3.0, 0.5]
    for est in (
        fk_env.GeoBanditMedoids(n_clusters=4, metric="euclidean", method="exact", device="cpu", random_state=0),
        fk_env.GeoBanditMedoids(n_clusters=4, metric="euclidean", method="coreset", device="cpu", random_state=0),
        fk_env.GeoBanditMedoids(n_clusters=4, metric="euclidean", method="high_k", device="cpu", random_state=0),
    ):
        r = est.fit(X, sample_weight=w_km1)
        c = verify_medoid_result(r.result_, X, k=4, metric="euclidean", sample_weight=w_km1)
        assert c == pytest.approx(0.0, abs=1e-12)

    # Pareto heavy weights + zeros
    w_pareto = rng.pareto(1.5, size=30) + 1.0
    w_pareto[::3] = 0.0
    res_p = fk_env.GeoBanditMedoids(n_clusters=4, metric="manhattan", device="cpu", random_state=2).fit(
        X, sample_weight=w_pareto
    )
    c_p = verify_medoid_result(res_p.result_, X, k=4, metric="manhattan", sample_weight=w_pareto)
    D_man = ou.oracle_pairwise_distances(X, metric="manhattan")
    _, ref_p = ou.oracle_exact_ilp(D_man, k=4, sample_weight=w_pareto)
    assert c_p <= ref_p * 1.01 + 1e-8

    # Invalid weights -> ValueError
    bad_weights = [
        np.zeros(30, dtype=np.float64),
        np.r_[-1.0, np.ones(29)],
        np.r_[np.nan, np.ones(29)],
        np.r_[np.inf, np.ones(29)],
        np.ones(29, dtype=np.float64),
        np.ones((30, 1), dtype=np.float64),
    ]
    for w_bad in bad_weights:
        with pytest.raises(ValueError):
            fk_env.GeoBanditMedoids(n_clusters=4, metric="euclidean", device="cpu").fit(X, sample_weight=w_bad)


@pytest.mark.tier2
def test_v2_t2_03_cosine_zero_norm_collinear_and_mixed_clusters(fk_env, verify_medoid_result):
    pkg = fk_env.root_pkg
    # 1. Mixed +0.0, -0.0, sub-threshold 1e-16, 1e-10..1e8 rescaled collinear, antipodal
    X = np.array(
        [
            [0.0, 0.0, 0.0],
            [-0.0, -0.0, 0.0],
            [1e-16, -1e-16, 0.0],
            [1e-10, 0.0, 0.0],
            [1e8, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [-5e7, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1e6, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        res_gb = fk_env.GeoBanditMedoids(n_clusters=4, metric="cosine", device="cpu", random_state=0).fit(X)
        res_tri = pkg.trishell_fast_pam1(X, k=4, metric="cosine", init="build", device="cpu")
        cr = pkg.build_boosted_sensitivity_coreset(X, k=4, metric="cosine", rng=0, device="cpu")
        res_bip = pkg.bipartite_pam(X, cr.indices, cr.weights, k=4, metric="cosine", random_state=0, device="cpu")

    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(runtime_warns) == 0, f"Unexpected RuntimeWarnings: {[str(w.message) for w in runtime_warns]}"
    verify_medoid_result(res_gb.result_, X, k=4, metric="cosine")
    verify_medoid_result(res_tri, X, k=4, metric="cosine")
    assert res_bip.medoid_indices.shape == (4,) and len(np.unique(res_bip.medoid_indices)) == 4

    # 2. All-zero dataset -> TD == 0.0
    X_zeros = np.zeros((10, 4), dtype=np.float64)
    X_zeros[1::2] = -0.0
    res_z = fk_env.GeoBanditMedoids(n_clusters=3, metric="cosine", device="cpu", random_state=0).fit(X_zeros)
    c_z = verify_medoid_result(res_z.result_, X_zeros, k=3, metric="cosine")
    assert c_z == pytest.approx(0.0, abs=1e-12)

    # 3. Mixed zero/nonzero cluster where zero vector is strictly optimal:
    # Cluster 0: 5 zero vectors + [1,0] + [-1,0] (v_bar=0 => e_zero=2 < e_plus=7)
    # Cluster 1: 3 copies of [0, 1]
    X_mix = np.array(
        [
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    labels_mix = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int64)
    snapped = pkg.snap_clusters_to_medoids(
        X_mix, labels_mix, np.array([0, 7], dtype=np.int64), metric="cosine", device="cpu"
    )
    assert snapped[0] in {2, 3, 4, 5, 6}
    assert snapped[1] in {7, 8, 9}

    res_hk = pkg.high_k_medoids(X_mix, k=2, metric="cosine", knn_k=3, rng=0, device="cpu")
    c_hk = verify_medoid_result(res_hk, X_mix, k=2, metric="cosine")
    assert c_hk == pytest.approx(2.0, abs=1e-10)


@pytest.mark.tier2
def test_v2_t2_04_duplicates_signed_zero_and_u_le_k(fk_env, verify_medoid_result):
    # u < k and u == k with +0.0 and -0.0 duplicates
    base = np.array([[0.0, -0.0], [-0.0, 0.0], [3.0, 4.0], [3.0, 4.0], [-2.0, 1.0]], dtype=np.float64)
    X_dup = np.vstack([base, base, base])  # n=15, u=3 unique points

    for k in (3, 5):  # u == k and u < k
        for metric in ("euclidean", "manhattan", "chebyshev", "sqeuclidean", "cosine"):
            res = fk_env.GeoBanditMedoids(n_clusters=k, metric=metric, device="cpu", random_state=0).fit(X_dup)
            c = verify_medoid_result(res.result_, X_dup, k=k, metric=metric)
            assert c == pytest.approx(0.0, abs=1e-12)
            assert res.result_.regime_used == "regime0_duplicates"

    # u > k with weights: weighted deduplicated collapse must match uncollapsed ILP
    X_u4 = np.array(
        [
            [0.0, -0.0],
            [-0.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [10.0, 0.0],
            [10.0, 0.0],
            [10.0, 0.0],
            [12.0, 0.0],
        ],
        dtype=np.float64,
    )
    w_u4 = np.array([1.0, 2.0, 0.5, 1.5, 4.0, 1.0, 2.0, 0.25], dtype=np.float64)
    res_u4 = fk_env.GeoBanditMedoids(n_clusters=2, metric="euclidean", device="cpu", random_state=0).fit(
        X_u4, sample_weight=w_u4
    )
    c_u4 = verify_medoid_result(res_u4.result_, X_u4, k=2, metric="euclidean", sample_weight=w_u4)
    D_u4 = ou.oracle_pairwise_distances(X_u4, metric="euclidean")
    _, opt_u4 = ou.oracle_exact_ilp(D_u4, k=2, sample_weight=w_u4)
    assert np.isclose(c_u4, opt_u4, rtol=1e-10, atol=1e-10)


@pytest.mark.tier2
def test_v2_t2_05_extreme_scales_and_float32_parity(fk_env, verify_medoid_result):
    # 1. Tiny 1e-6 scale with tol=0.0 (positive homogeneity vs unscaled exact ILP)
    X_base, _ = ou.make_gaussian_blobs(n=36, k=3, d=4, spread=0.5, separation=6.0, seed=801)
    X_tiny = X_base * 1e-6
    cfg_zero_tol = fk_env.types.RegimeConfig(tol=0.0)
    res_tiny = fk_env.GeoBanditMedoids(
        n_clusters=3, metric="euclidean", device="cpu", random_state=0, config=cfg_zero_tol
    ).fit(X_tiny)
    c_tiny = verify_medoid_result(res_tiny.result_, X_tiny, k=3, metric="euclidean", rtol=1e-6, atol=1e-15)
    _, opt_base = ou.oracle_exact_ilp(ou.oracle_pairwise_distances(X_base, metric="euclidean"), k=3)
    assert np.isclose(c_tiny, opt_base * 1e-6, rtol=1e-6, atol=1e-15)

    # 2. 1e5 DC offset across euclidean / sqeuclidean / manhattan / chebyshev
    for metric in ("euclidean", "sqeuclidean", "manhattan", "chebyshev"):
        X_off, _ = ou.make_offset_data(n=45, k=3, d=5, offset=1e5, spread=0.6, separation=5.0, seed=802)
        res_off = fk_env.GeoBanditMedoids(n_clusters=3, metric=metric, device="cpu", random_state=0).fit(X_off)
        c_off = verify_medoid_result(res_off.result_, X_off, k=3, metric=metric, rtol=1e-4, atol=1e-5)
        D_off = ou.oracle_pairwise_distances(X_off, metric=metric)
        _, opt_off = ou.oracle_exact_ilp(D_off, k=3)
        assert c_off <= opt_off * 1.001 + 1e-6

    # 3. 1e6 outlier preservation
    X_out, lbl_out = ou.make_outlier_cluster_data(
        n_main=45, n_outlier=2, d=4, outlier_dist=1e6, seed=803
    )
    out_idx = np.where(lbl_out == 2)[0]
    res_out = fk_env.GeoBanditMedoids(n_clusters=3, metric="euclidean", device="cpu", random_state=0).fit(X_out)
    verify_medoid_result(res_out.result_, X_out, k=3, metric="euclidean")
    assert any(idx in set(out_idx.tolist()) for idx in res_out.medoid_indices_.tolist())

    # 4. float32 determinism & float64 oracle parity
    X_f64, _ = ou.make_gaussian_blobs(n=45, k=3, d=6, spread=0.8, separation=5.0, seed=804)
    X_f32 = X_f64.astype(np.float32)
    r1 = fk_env.GeoBanditMedoids(n_clusters=3, metric="euclidean", device="cpu", random_state=9).fit(X_f32)
    r2 = fk_env.GeoBanditMedoids(n_clusters=3, metric="euclidean", device="cpu", random_state=9).fit(X_f32)
    assert np.array_equal(r1.medoid_indices_, r2.medoid_indices_)
    c_f32 = verify_medoid_result(r1.result_, X_f32.astype(np.float64), k=3, metric="euclidean", rtol=1e-3, atol=1e-4)
    _, opt_f64 = ou.oracle_exact_ilp(ou.oracle_pairwise_distances(X_f64, metric="euclidean"), k=3)
    assert c_f32 <= opt_f64 * 1.01 + 1e-4


@pytest.mark.tier2
@pytest.mark.parametrize("d_dim", [128, 512])
def test_v2_t2_06_high_d_linf_chebyshev_exactness(fk_env, verify_medoid_result, d_dim: int):
    pkg = fk_env.root_pkg
    X, _ = ou.make_gaussian_blobs(n=120, k=4, d=d_dim, spread=0.7, separation=5.0, seed=900 + d_dim)
    D_cheb = ou.oracle_pairwise_distances(X, metric="chebyshev")

    # 1. Exact 1-medoid trimed vs oracle_exact_1medoid
    best_idx, best_cost = pkg.trimed_1medoid(X, metric="chebyshev", is_metric=True, device="cpu")
    ref_idx, ref_cost = ou.oracle_exact_1medoid(D_cheb)
    assert 0 <= best_idx < 120
    assert np.isclose(best_cost, ref_cost, rtol=1e-9, atol=1e-9)
    if best_idx != ref_idx:
        c_check, _ = ou.oracle_total_deviation(D_cheb, np.array([best_idx]), metric="precomputed")
        assert np.isclose(c_check, ref_cost, rtol=1e-9, atol=1e-9)

    # 2. snap_clusters_to_medoids on chebyshev
    init_m = np.array([0, 30, 60, 90], dtype=np.int64)
    init_cost, init_lbls = ou.oracle_total_deviation(D_cheb, init_m, metric="precomputed")
    snapped = pkg.snap_clusters_to_medoids(X, init_lbls, init_m, metric="chebyshev", device="cpu")
    snap_cost, _ = ou.oracle_total_deviation(D_cheb, snapped, metric="precomputed")
    assert snap_cost <= init_cost + 1e-9

    # 3. GeoBanditMedoids & faster_pam parity
    res_gb = fk_env.GeoBanditMedoids(n_clusters=4, metric="chebyshev", device="cpu", random_state=0).fit(X)
    c_gb = verify_medoid_result(res_gb.result_, X, k=4, metric="chebyshev")
    res_fp = pkg.faster_pam(X, k=4, metric="chebyshev", init="lab", random_state=0, device="cpu")
    c_fp = verify_medoid_result(res_fp, X, k=4, metric="chebyshev")
    assert c_gb <= c_fp * 1.02 + 1e-8


@pytest.mark.tier2
def test_v2_t2_07_triangle_trap_and_asymmetric_is_metric_false(fk_env, verify_medoid_result):
    pkg = fk_env.root_pkg
    D_trap = _make_triangle_trap_matrix(n=14, seed=1001)
    D_asym = ou.make_asymmetric_dissimilarity(n=14, seed=1002)

    # 1. is_metric=True MUST reject both triangle-trap and asymmetric matrices
    for D_bad in (D_trap, D_asym):
        with pytest.raises(ValueError):
            fk_env.GeoBanditMedoids(n_clusters=3, metric="precomputed", is_metric=True, device="cpu").fit(D_bad)
        with pytest.raises(ValueError):
            pkg.trimed_1medoid(D_bad, metric="precomputed", is_metric=True)
        with pytest.raises(ValueError):
            pkg.batched_1medoid_exact(
                D_bad, np.array([0, 7, 14], dtype=np.int64), np.arange(14, dtype=np.int64),
                metric="precomputed", is_metric=True,
            )
        with pytest.raises(ValueError):
            fk_env.metrics.validate_metric_certification("precomputed", True, D=D_bad, spot_check=True)

    # 2. is_metric=False MUST reject metric-only pruning / m < n precomputed DualBridge
    for D_bad in (D_trap, D_asym):
        with pytest.raises(ValueError):
            pkg.trimed_1medoid(D_bad, metric="precomputed", is_metric=False)
        with pytest.raises(ValueError):
            pkg.batched_1medoid_exact(
                D_bad, np.array([0, 7, 14], dtype=np.int64), np.arange(14, dtype=np.int64),
                metric="precomputed", is_metric=False,
            )
        with pytest.raises(ValueError):
            pkg.dual_bridge_escape_and_bound(
                D_bad,
                coreset_indices=np.arange(8, dtype=np.int64),
                coreset_weights=np.full(8, 14.0 / 8.0),
                full_weights=np.ones(14, dtype=np.float64),
                medoids_init=np.array([0, 4, 8], dtype=np.int64),
                metric="precomputed",
                is_metric=False,
            )

    # 3. is_metric=False MUST succeed cleanly on A3-safe solvers & match ILP / oracle_classic_pam
    for D_bad in (D_trap, D_asym):
        _, ilp_opt = ou.oracle_exact_ilp(D_bad, k=3)
        _, pam_opt, _ = ou.oracle_classic_pam(D_bad, k=3)

        r_gb = fk_env.GeoBanditMedoids(
            n_clusters=3, metric="precomputed", is_metric=False, device="cpu", random_state=0
        ).fit(D_bad)
        c_gb = verify_medoid_result(r_gb.result_, D_bad, k=3, metric="precomputed")

        r_fp = pkg.faster_pam(D_bad, k=3, metric="precomputed", is_metric=False, random_state=0)
        c_fp = verify_medoid_result(r_fp, D_bad, k=3, metric="precomputed")

        r_fp1 = pkg.fast_pam1(D_bad, k=3, metric="precomputed", init="build", is_metric=False)
        c_fp1 = verify_medoid_result(r_fp1, D_bad, k=3, metric="precomputed")

        r_tri = pkg.trishell_fast_pam1(D_bad, k=3, metric="precomputed", init="build", is_metric=False)
        c_tri = verify_medoid_result(r_tri, D_bad, k=3, metric="precomputed")
        assert r_tri.regime_used == "regime1_fast_pam1"  # Must fall back to unpruned FastPAM1

        init_m = np.array([0, 5, 10], dtype=np.int64)
        init_td, _ = ou.oracle_total_deviation(D_bad, init_m, metric="precomputed")
        r_sb = pkg.safe_bandit_swap(D_bad, init_m, metric="precomputed", is_metric=False, rng=0)
        r_cv = pkg.cv_bandit_swap(D_bad, init_m, metric="precomputed", is_metric=False, rng=0)
        c_sb = verify_medoid_result(r_sb, D_bad, k=3, metric="precomputed")
        c_cv = verify_medoid_result(r_cv, D_bad, k=3, metric="precomputed")
        assert c_sb <= init_td + 1e-9 and c_cv <= init_td + 1e-9

        r_hk = pkg.high_k_medoids(D_bad, k=3, metric="precomputed", knn_k=5, is_metric=False, rng=0)
        c_hk = verify_medoid_result(r_hk, D_bad, k=3, metric="precomputed")

        assert np.isclose(c_fp1, pam_opt, rtol=1e-9, atol=1e-9)
        assert np.isclose(c_tri, c_fp1, rtol=1e-9, atol=1e-9)
        assert c_gb >= ilp_opt - 1e-9 and c_fp >= ilp_opt - 1e-9 and c_hk >= ilp_opt - 1e-9

    # 4. Default is_metric=None on precomputed D_trap MUST default to A3 non-metric safe execution
    _, ilp_trap = ou.oracle_exact_ilp(D_trap, k=3)
    _, pam_trap, _ = ou.oracle_classic_pam(D_trap, k=3)

    r_tri_def = pkg.trishell_fast_pam1(D_trap, k=3, metric="precomputed", init="build")
    c_tri_def = verify_medoid_result(r_tri_def, D_trap, k=3, metric="precomputed")
    assert r_tri_def.regime_used == "regime1_fast_pam1"
    assert r_tri_def.regime_used != "regime1_trishell_fast_pam1"
    assert c_tri_def <= ilp_trap + 1e-7
    assert np.isclose(c_tri_def, pam_trap, rtol=1e-9, atol=1e-9)

    r_gb_def = fk_env.GeoBanditMedoids(
        n_clusters=3, metric="precomputed", device="cpu", random_state=0
    ).fit(D_trap)
    c_gb_def = verify_medoid_result(r_gb_def.result_, D_trap, k=3, metric="precomputed")
    assert r_gb_def.result_.regime_used != "regime1_trishell_fast_pam1"
    assert c_gb_def <= ilp_trap + 1e-7
    assert np.isclose(c_gb_def, pam_trap, rtol=1e-9, atol=1e-9)

    r_gb_fp1_def = fk_env.GeoBanditMedoids(
        n_clusters=3, metric="precomputed", method="fast_pam1", device="cpu", random_state=0
    ).fit(D_trap)
    c_gb_fp1_def = verify_medoid_result(r_gb_fp1_def.result_, D_trap, k=3, metric="precomputed")
    assert r_gb_fp1_def.result_.regime_used == "regime1_fast_pam1"
    assert r_gb_fp1_def.result_.regime_used != "regime1_trishell_fast_pam1"
    assert c_gb_fp1_def <= ilp_trap + 1e-7
    assert np.isclose(c_gb_fp1_def, pam_trap, rtol=1e-9, atol=1e-9)

    # 5. Feature-space GeoBanditMedoids(method="coreset", is_metric=False) routes to regime2_cv_bandit_a3
    X_feat, _ = ou.make_gaussian_blobs(n=60, k=4, d=4, spread=0.8, separation=5.0, seed=1003)
    r_a3 = fk_env.GeoBanditMedoids(
        n_clusters=4, metric="euclidean", method="coreset", is_metric=False, device="cpu", random_state=0
    ).fit(X_feat)
    verify_medoid_result(r_a3.result_, X_feat, k=4, metric="euclidean")
    assert r_a3.result_.regime_used == "regime2_cv_bandit_a3"


@pytest.mark.tier2
def test_v2_t2_08_geobandit_parameter_method_and_singleton_edges(fk_env, verify_medoid_result, cuda_available: bool):
    X, _ = ou.make_gaussian_blobs(n=40, k=4, d=4, spread=0.7, separation=5.0, seed=1101)

    # 1. Valid method aliases including "high-k" and "safe_bandit"
    for method in ("high-k", "high_k", "safe_bandit", "bandit", "faster_pam", "batched_faster_pam", "fast_pam1", "classic_pam", "exact", "coreset"):
        est = fk_env.GeoBanditMedoids(
            n_clusters=4, metric="euclidean", method=method, device="cpu", random_state=0
        ).fit(X)
        verify_medoid_result(est.result_, X, k=4, metric="euclidean")

    # 2. method="coreset" + metric="precomputed" -> ValueError
    D = ou.oracle_pairwise_distances(X, metric="euclidean")
    with pytest.raises(ValueError, match="precomputed"):
        fk_env.GeoBanditMedoids(
            n_clusters=4, metric="precomputed", method="coreset", device="cpu"
        ).fit(D)

    # 3. Invalid hyperparameter contracts -> ValueError
    bad_configs = [
        {"n_clusters": 4, "metric": "bogus"},
        {"n_clusters": 4, "method": "bogus"},
        {"n_clusters": 4, "epsilon": 0.0},
        {"n_clusters": 4, "epsilon": -0.1},
        {"n_clusters": 4, "epsilon": True},
        {"n_clusters": 4, "device": "tpu"},
        {"n_clusters": 4, "config": "not_a_config"},
        {"n_clusters": 4, "random_state": True},
    ]
    for kwargs in bad_configs:
        with pytest.raises(ValueError):
            fk_env.GeoBanditMedoids(**kwargs).fit(X)

    if not cuda_available:
        with pytest.raises(RuntimeError):
            fk_env.GeoBanditMedoids(n_clusters=4, metric="euclidean", device="cuda").fit(X)

    # 4. n=1, k=1 singleton edge case across all 6 metrics
    X_single = np.array([[2.5, -1.0, 0.5]], dtype=np.float64)
    D_single = np.array([[0.0]], dtype=np.float64)
    for metric in ALL_METRICS:
        data_s = D_single if metric == "precomputed" else X_single
        res_s = fk_env.GeoBanditMedoids(n_clusters=1, metric=metric, device="cpu", random_state=0).fit(data_s)
        c_s = verify_medoid_result(res_s.result_, data_s, k=1, metric=metric)
        assert c_s == pytest.approx(0.0, abs=1e-12)
        assert np.array_equal(res_s.medoid_indices_, np.array([0], dtype=np.int64))
        assert np.array_equal(res_s.labels_, np.array([0], dtype=np.int64))
