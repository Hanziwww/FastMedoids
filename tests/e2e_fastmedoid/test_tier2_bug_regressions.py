# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 2 E2E tests: Gap fills for F1/F2/F4-F9/F11 and explicit regressions for all 44 bug IDs."""

from __future__ import annotations

import importlib
import importlib.util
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
# Feature #1 Tier 2 Gaps (Backend/Device Conflicts, Certified Validation & Compat)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f01_03_fastmedoid_rust_cuda_and_cuda_cpu_conflicts(
    fm_env, fm_verify_estimator_fit
):
    X, _ = oh.make_gaussian_blobs(n=96, k=3, d=16, seed=2103)
    if fm_env.root_pkg.cuda_backend_available():
        est = fm_env.FastMedoid(
            n_clusters=3, backend="rust", device="cuda", random_state=2103
        ).fit(X)
        fm_verify_estimator_fit(est, X, k=3, metric="euclidean", rtol=1e-4, atol=1e-2)
        assert est.backend_used_ == "rust"
        assert est.result_.diagnostics.get("cuda_used") is True
    else:
        with pytest.raises(RuntimeError):
            fm_env.FastMedoid(
                n_clusters=3, backend="rust", device="cuda", random_state=2103
            ).fit(X)
    with pytest.raises(ValueError):
        fm_env.FastMedoid(n_clusters=3, backend="cuda", device="cpu").fit(X)


@pytest.mark.tier2
def test_t2_f01_04_fastmedoid_certified_non_bool_and_fit_predict_validation(fm_env):
    X, _ = oh.make_gaussian_blobs(n=24, k=3, d=4, seed=2104)
    for bad_cert in (1, "true"):
        with pytest.raises((ValueError, TypeError)):
            fm_env.FastMedoid(n_clusters=3, certified=bad_cert).fit(X)

    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        fm_env.FastMedoid(n_clusters=3, backend="rust").fit_predict(X_nan)


@pytest.mark.tier2
def test_t2_f01_05_geobandit_compat_validation_parity_precomputed_coreset(fm_env, fk_env):
    X, _ = oh.make_gaussian_blobs(n=24, k=3, d=4, seed=2105)
    D = oh.oracle_pairwise_distances(X, metric="euclidean")
    with pytest.raises(ValueError):
        fm_env.FastMedoid(n_clusters=3, metric="precomputed", method="coreset").fit(D)
    with pytest.raises(ValueError):
        fk_env.GeoBanditMedoids(n_clusters=3, metric="precomputed", method="coreset").fit(D)


# ---------------------------------------------------------------------------
# Feature #2 Tier 2 Gaps (PyO3 Standalone Validation & R7 Baseline Edge Cases)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f02_05_pyo3_standalone_invalid_inputs_raise_value_error(fm_env):
    rs = fm_env.rust_ext
    X, _ = oh.make_gaussian_blobs(n=24, k=3, d=4, seed=2205)
    with pytest.raises(ValueError):
        rs.solve(X, 0, metric="euclidean")
    with pytest.raises(ValueError):
        rs.solve(X, True, metric="euclidean")
    with pytest.raises(ValueError):
        rs.high_k_medoids(X, 3, metric="bad_metric")
    with pytest.raises(ValueError):
        rs.high_k_medoids(X, 3, metric="euclidean", device="tpu")
    X_inf = X.copy()
    X_inf[1, 1] = np.inf
    with pytest.raises(ValueError):
        rs.trishell_fast_pam1(X_inf, 3, metric="euclidean")


@pytest.mark.tier2
def test_t2_f02_06_baselines_random_and_kmeans_plus_snap_edge_cases(fm_repo_root: Path):
    mod = _load_script_module(fm_repo_root / "benchmarks" / "run_benchmarks.py", "fm_run_benchmarks_t2")
    payload = mod.run_benchmark_suite(
        suite="hard",
        n_list=[60],
        metrics=["cosine"],
        methods=["kmedoids_fasterpam_random", "kmeans_plus_snap"],
        repeats=1,
        seed=42,
        max_dense_n=500,
        quick=True,
    )
    assert len(payload["records"]) >= 2
    for rec in payload["records"]:
        assert rec["status"] in ("ok", "skipped_weights_unsupported", "skipped_not_installed")
        if rec["status"] == "ok":
            assert rec["valid_medoids"] is True
            assert np.isfinite(rec["oracle_total_deviation"])


# ---------------------------------------------------------------------------
# Feature #3 Bug Regressions (BUG-S1-04a, BUG-S1-04b, BUG-S2-09)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f03_13_feature_tiled_large_batch_swap_delta_parity(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S1-04a: FeatureTiled batched_swap_delta with large batch (>256) matches fast_pam1."""
    X, _ = oh.make_gaussian_blobs(n=600, k=10, d=16, seed=2313)
    cfg_tiled = fm_env.RegimeConfig(ram_fraction=1e-8, batch_size=300)
    est_tiled = fm_env.FastMedoid(
        n_clusters=10,
        metric="euclidean",
        method="batched_faster_pam",
        backend="rust",
        config=cfg_tiled,
        random_state=2313,
    ).fit(X)
    est_ref = fm_env.FastMedoid(
        n_clusters=10,
        metric="euclidean",
        method="fast_pam1",
        backend="rust",
        random_state=2313,
    ).fit(X)
    td_tiled = fm_verify_estimator_fit(est_tiled, X, k=10, metric="euclidean")
    td_ref = fm_verify_estimator_fit(est_ref, X, k=10, metric="euclidean")
    assert td_tiled <= 1.01 * td_ref + 1e-6


@pytest.mark.tier2
def test_t2_f03_14_feature_tiled_tol_zero_high_offset_parity(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S1-04b: FeatureTiled with tol=0.0 and 1e5 DC offset uses O(1) compensated accum."""
    X_base, _ = oh.make_gaussian_blobs(n=500, k=8, d=16, seed=2314)
    X_shift = X_base + 1e5
    cfg_tol0 = fm_env.RegimeConfig(ram_fraction=1e-8, tol=0.0)
    cfg_tol9 = fm_env.RegimeConfig(ram_fraction=1e-8, tol=1e-9)

    est_0 = fm_env.FastMedoid(
        n_clusters=8, metric="euclidean", method="batched_faster_pam", backend="rust",
        config=cfg_tol0, random_state=2314,
    ).fit(X_shift)
    est_9 = fm_env.FastMedoid(
        n_clusters=8, metric="euclidean", method="batched_faster_pam", backend="rust",
        config=cfg_tol9, random_state=2314,
    ).fit(X_shift)
    td_0 = fm_verify_estimator_fit(est_0, X_shift, k=8, metric="euclidean")
    td_9 = fm_verify_estimator_fit(est_9, X_shift, k=8, metric="euclidean")
    assert np.isclose(td_0, td_9, rtol=1e-4, atol=1e-4)


@pytest.mark.tier2
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean"])
def test_t2_f03_15_materialized_f32_gemm_higham_offset_parity(
    fm_env, fm_verify_estimator_fit, metric: str
):
    """BUG-S2-09: Materialized f32-centered GEMM preserves Higham accuracy at d=128, offset=1e5."""
    X_base, _ = oh.make_gaussian_blobs(n=900, k=6, d=128, seed=2315)
    X_shift = X_base + 1e5
    cfg = fm_env.RegimeConfig(ram_fraction=0.9)
    est_shift = fm_env.FastMedoid(
        n_clusters=6, metric=metric, backend="rust", config=cfg, random_state=2315
    ).fit(X_shift)
    est_base = fm_env.FastMedoid(
        n_clusters=6, metric=metric, backend="rust", config=cfg, random_state=2315
    ).fit(X_base)
    td_shift = fm_verify_estimator_fit(est_shift, X_shift, k=6, metric=metric, rtol=1e-4, atol=1e-2)
    td_base = fm_verify_estimator_fit(est_base, X_base, k=6, metric=metric)
    assert td_shift <= 1.02 * td_base + 1e-2


# ---------------------------------------------------------------------------
# Feature #4 Tier 2 Gaps & Regressions (BUG-S2-04, BUG-S2-05, BUG-S2-08a/b)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f04_02_regime0_k_eq_1_cosine_zero_norm_and_weighted(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S2-04: Regime 0 k=1 O(nd) shortcut matches exact 1-medoid with zero-norm & weights."""
    X_cos = oh.make_zero_norm_cosine_data(n=600, d=16, seed=2402)
    w = oh.make_pareto_weights(600, seed=2402)
    w[:30] = 0.0
    D_cos = oh.oracle_pairwise_distances(X_cos, metric="cosine")
    _, exact_cos = oh.oracle_exact_1medoid(D_cos, sample_weight=w)
    est_cos = fm_env.FastMedoid(
        n_clusters=1, metric="cosine", backend="rust", random_state=2402
    ).fit(X_cos, sample_weight=w)
    td_cos = fm_verify_estimator_fit(est_cos, X_cos, k=1, metric="cosine", sample_weight=w)
    assert np.isclose(td_cos, exact_cos, rtol=1e-10, atol=1e-10)

    X_sq, _ = oh.make_offset_data(n=600, k=4, d=12, offset=1e5, seed=2402)
    D_sq = oh.oracle_pairwise_distances(X_sq, metric="sqeuclidean")
    _, exact_sq = oh.oracle_exact_1medoid(D_sq, sample_weight=w)
    est_sq = fm_env.FastMedoid(
        n_clusters=1, metric="sqeuclidean", backend="rust", random_state=2402
    ).fit(X_sq, sample_weight=w)
    td_sq = fm_verify_estimator_fit(est_sq, X_sq, k=1, metric="sqeuclidean", sample_weight=w)
    assert np.isclose(td_sq, exact_sq, rtol=1e-9, atol=1e-6)


@pytest.mark.tier2
def test_t2_f04_03_regime0_k_eq_n_minus_1_nonzero_diag_precomputed(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S2-05: k=n-1 non-zero-diagonal precomputed O(n^2) matches brute-force oracle."""
    D = oh.make_nonzero_diag_precomputed(n=40, seed=2403)
    w = oh.make_pareto_weights(40, seed=2403)
    for sw in (None, w):
        _, exact_td = oh.oracle_exact_bruteforce(D, k=39, sample_weight=sw, max_combinations=100)
        est = fm_env.FastMedoid(
            n_clusters=39, metric="precomputed", is_metric=False, backend="rust", random_state=2403
        ).fit(D, sample_weight=sw)
        td = fm_verify_estimator_fit(est, D, k=39, metric="precomputed", sample_weight=sw)
        assert np.isclose(td, exact_td, rtol=1e-11, atol=1e-11)


@pytest.mark.tier2
def test_t2_f04_04_classic_pam_and_park_jun_feature_tiled_parity(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S2-08a/b: classic_pam and park_jun under forced FeatureTiled match materialized."""
    X, _ = oh.make_gaussian_blobs(n=250, k=6, d=16, seed=2404)
    D = oh.oracle_pairwise_distances(X, metric="euclidean")
    _, pam_td, _ = oh.oracle_classic_pam(D, k=6)

    cfg_tiled = fm_env.RegimeConfig(ram_fraction=1e-8)
    est_cp = fm_env.FastMedoid(
        n_clusters=6,
        metric="euclidean",
        method="classic_pam",
        backend="rust",
        config=cfg_tiled,
        random_state=2404,
    ).fit(X)
    td_cp = fm_verify_estimator_fit(est_cp, X, k=6, metric="euclidean")
    assert td_cp <= 1.01 * pam_td + 1e-6

    pj_fn = getattr(fm_env.root_pkg, "park_jun")
    res_pj_feat = pj_fn(X, k=6, metric="euclidean")
    res_pj_pre = pj_fn(D, k=6, metric="precomputed")
    assert np.isclose(res_pj_feat.total_deviation, res_pj_pre.total_deviation, rtol=1e-9, atol=1e-9)


@pytest.mark.tier2
def test_t2_f04_05_d1_seeding_boundary_k1_kn_and_zero_weights(fm_env):
    d1_fn = getattr(fm_env.root_pkg, "d1_seeding")
    X, _ = oh.make_gaussian_blobs(n=80, k=4, d=6, seed=2405)
    s1 = np.asarray(d1_fn(X, 1, metric="euclidean", rng=2405), dtype=np.int64)
    assert s1.shape == (1,) and 0 <= s1[0] < 80

    sn = np.asarray(d1_fn(X, 80, metric="euclidean", rng=2405), dtype=np.int64)
    assert sn.shape == (80,) and np.array_equal(np.sort(sn), np.arange(80, dtype=np.int64))

    w = np.ones(80, dtype=np.float64)
    w[:40] = 0.0
    sw = np.asarray(d1_fn(X, 4, metric="euclidean", sample_weight=w, rng=2405), dtype=np.int64)
    assert sw.shape == (4,) and len(np.unique(sw)) == 4
    assert np.all(w[sw] > 0.0)


# ---------------------------------------------------------------------------
# Feature #5 Tier 2 Regressions (TriShell: BUG-S1-01a/b, S1-02, S2-07b/c, S2-10a/b)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f05_01_trishell_mode_b_vs_mode_a_and_fast_pam1_parity(
    fm_env, fm_verify_medoid_result
):
    trishell_fn = getattr(fm_env.root_pkg, "trishell_fast_pam1")
    X, _ = oh.make_gaussian_blobs(n=600, k=10, d=8, seed=2501)
    res_b = trishell_fn(X, k=10, metric="euclidean", eager_fallback=False, random_state=2501)
    res_a = trishell_fn(X, k=10, metric="euclidean", eager_fallback=True, random_state=2501)
    td_b = fm_verify_medoid_result(res_b, X, k=10, metric="euclidean")
    td_a = fm_verify_medoid_result(res_a, X, k=10, metric="euclidean")
    assert np.isclose(td_b, td_a, rtol=1e-6, atol=1e-6)


@pytest.mark.tier2
@pytest.mark.slow
def test_t2_f05_02_trishell_mode_a_and_b_low_ram_gt_256mb_slow(
    fm_env, fm_verify_medoid_result
):
    """BUG-S1-01a/b: 33*k*n > 256 MiB forces !use_full_lb in Mode B and Mode A."""
    trishell_fn = getattr(fm_env.root_pkg, "trishell_fast_pam1")
    # 33 * 220 * 40000 = 290,400,000 bytes > 256 MiB (268,435,456 bytes)
    rng = np.random.default_rng(2502)
    n_total = 40_000
    k = 220
    d = 4
    base_sz = n_total // k
    rem = n_total % k
    parts = []
    init_meds = np.empty(k, dtype=np.int64)
    offset = 0
    for c in range(k):
        m_c = base_sz + (1 if c < rem else 0)
        init_meds[c] = offset
        center = np.zeros(d, dtype=np.float64)
        center[0] = 50.0 * c
        if c < 2:
            subopt = center.copy()
            subopt[0] += 2.0
            n_pairs = (m_c - 2) // 2
            half = rng.normal(0.0, 0.25, size=(n_pairs, d))
            rem_pt = (
                [center[None, :]]
                if (m_c - 2) % 2 == 1
                else []
            )
            cluster_pts = np.vstack([subopt[None, :], center[None, :], center + half, center - half, *rem_pt])
        else:
            n_pairs = (m_c - 1) // 2
            half = rng.normal(0.0, 0.25, size=(n_pairs, d))
            rem_pt = (
                [center[None, :]]
                if (m_c - 1) % 2 == 1
                else []
            )
            cluster_pts = np.vstack([center[None, :], center + half, center - half, *rem_pt])
        parts.append(cluster_pts)
        offset += m_c
    X = np.ascontiguousarray(np.vstack(parts), dtype=np.float64)
    assert X.shape == (n_total, d)

    res_b = trishell_fn(
        X, k=k, metric="euclidean", init=init_meds, eager_fallback=False, max_iter=10, random_state=2502
    )
    res_a = trishell_fn(
        X, k=k, metric="euclidean", init=init_meds, eager_fallback=True, max_iter=10, random_state=2502
    )
    td_b = fm_verify_medoid_result(res_b, X, k=k, metric="euclidean")
    td_a = fm_verify_medoid_result(res_a, X, k=k, metric="euclidean")
    assert np.isclose(td_b, td_a, rtol=1e-6, atol=1e-6)


@pytest.mark.tier2
def test_t2_f05_03_trishell_anchor_net_on_vs_off_exact_parity(
    fm_env, fm_verify_medoid_result
):
    """BUG-S1-02: Mode B anchor-net hoisted per slot gives identical TD with strictly fewer evals."""
    rng = np.random.default_rng(2503)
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
        seed=2503,
    )
    raw_off = rs.trishell_fast_pam1(
        X,
        k,
        metric="euclidean",
        init=init_meds,
        eager_fallback=False,
        use_anchor_net=False,
        seed=2503,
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
    assert np.isclose(td_on, td_off, rtol=1e-10, atol=1e-10)
    assert res_on.n_distance_evals < res_off.n_distance_evals


@pytest.mark.tier2
def test_t2_f05_04_trishell_p2_small_angle_cosine_and_sqeuclidean_parity(
    fm_env, fm_verify_medoid_result
):
    """BUG-S2-07b/c: Small-angle cosine & sqeuclidean p=2 TriShell matches fast_pam1 without cancellation."""
    trishell_fn = getattr(fm_env.root_pkg, "trishell_fast_pam1")
    fp1_fn = getattr(fm_env.root_pkg, "fast_pam1")

    X_cos = oh.make_small_angle_cosine_data(n=400, d=32, eps_angle=1e-6, seed=2504)
    res_tri_b = trishell_fn(X_cos, k=4, metric="cosine", eager_fallback=False, random_state=2504)
    res_fp1_b = fp1_fn(
        X_cos, k=4, metric="cosine", eager_fallback=False, use_trishell=False, random_state=2504
    )
    td_tri_b = fm_verify_medoid_result(res_tri_b, X_cos, k=4, metric="cosine", rtol=1e-7, atol=1e-12)
    td_fp1_b = fm_verify_medoid_result(res_fp1_b, X_cos, k=4, metric="cosine", rtol=1e-7, atol=1e-12)
    assert np.isclose(td_tri_b, td_fp1_b, rtol=1e-6, atol=1e-10)

    res_tri_a = trishell_fn(X_cos, k=4, metric="cosine", eager_fallback=True, random_state=2504)
    res_fp1_a = fp1_fn(X_cos, k=4, metric="cosine", eager_fallback=True, random_state=2504)
    td_tri_a = fm_verify_medoid_result(res_tri_a, X_cos, k=4, metric="cosine", rtol=1e-7, atol=1e-12)
    td_fp1_a = fm_verify_medoid_result(res_fp1_a, X_cos, k=4, metric="cosine", rtol=1e-7, atol=1e-12)
    assert np.isclose(td_tri_a, td_fp1_a, rtol=1e-6, atol=1e-10)

    X_sq, _ = oh.make_gaussian_blobs(n=300, k=5, d=12, seed=2504)
    res_tri_sq = trishell_fn(X_sq, k=5, metric="sqeuclidean", eager_fallback=False, random_state=2504)
    res_fp1_sq = fp1_fn(
        X_sq, k=5, metric="sqeuclidean", eager_fallback=False, use_trishell=False, random_state=2504
    )
    td_tri_sq = fm_verify_medoid_result(res_tri_sq, X_sq, k=5, metric="sqeuclidean")
    td_fp1_sq = fm_verify_medoid_result(res_fp1_sq, X_sq, k=5, metric="sqeuclidean")
    assert np.isclose(td_tri_sq, td_fp1_sq, rtol=1e-7, atol=1e-7)


@pytest.mark.tier2
def test_t2_f05_05_trishell_mode_a_anchor_net_batch64_and_precomputed(
    fm_env, fm_verify_estimator_fit, fm_verify_medoid_result
):
    """BUG-S2-10a/b: Mode A at n=4200 default batch_size=64 with anchor_net parity & precomputed."""
    rng = np.random.default_rng(2505)
    k = 8
    d = 40
    sizes = [3500] + [100] * (k - 1)
    assert sum(sizes) == 4200
    parts = []
    init_meds = np.empty(k, dtype=np.int64)
    offset = 0
    for c, m_c in enumerate(sizes):
        init_meds[c] = offset
        center = np.zeros(d, dtype=np.float64)
        center[0] = 100.0 * c
        subopt = center.copy()
        subopt[0] += 4.0
        core = center + rng.normal(0.0, 0.15, size=(30, d))
        shell = rng.normal(0.0, 1.0, size=(m_c - 31, d))
        shell /= np.linalg.norm(shell, axis=1, keepdims=True)
        shell = center + 2.2 * shell
        parts.append(np.vstack([subopt[None, :], core, shell]))
        offset += m_c
    X = np.ascontiguousarray(np.vstack(parts), dtype=np.float64)

    rs = fm_env.rust_ext
    raw_on = rs.trishell_fast_pam1(
        X,
        k,
        metric="euclidean",
        init=init_meds,
        eager_fallback=True,
        use_anchor_net=True,
        seed=2505,
    )
    raw_off = rs.trishell_fast_pam1(
        X,
        k,
        metric="euclidean",
        init=init_meds,
        eager_fallback=True,
        use_anchor_net=False,
        seed=2505,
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
    assert res_on.n_distance_evals <= res_off.n_distance_evals

    cfg_b64 = fm_env.RegimeConfig(batch_size=64, trishell_min_n=1000)
    est_on = fm_env.FastMedoid(
        n_clusters=k,
        metric="euclidean",
        backend="rust",
        config=cfg_b64,
        ablation=fm_env.AblationConfig(
            trishell_eager_fallback=True,
            use_trishell_anchor_net=True,
        ),
        random_state=2505,
    ).fit(X)
    est_off = fm_env.FastMedoid(
        n_clusters=k,
        metric="euclidean",
        backend="rust",
        config=cfg_b64,
        ablation=fm_env.AblationConfig(
            trishell_eager_fallback=True,
            use_trishell_anchor_net=False,
        ),
        random_state=2505,
    ).fit(X)
    td_est_on = fm_verify_estimator_fit(est_on, X, k=k, metric="euclidean")
    td_est_off = fm_verify_estimator_fit(est_off, X, k=k, metric="euclidean")
    assert np.isclose(td_est_on, td_est_off, rtol=1e-9, atol=1e-9)

    trishell_fn = getattr(fm_env.root_pkg, "trishell_fast_pam1")
    X_sm, _ = oh.make_gaussian_blobs(n=120, k=4, d=6, seed=2505)
    D_sm = oh.oracle_pairwise_distances(X_sm, metric="euclidean")
    res_pre = trishell_fn(D_sm, k=4, metric="precomputed", is_metric=True, random_state=2505)
    fm_verify_medoid_result(res_pre, D_sm, k=4, metric="precomputed")


@pytest.mark.tier2
def test_t2_f05_06_trishell_rejects_triangle_violation_and_a3_fallback(
    fm_env, fm_verify_medoid_result
):
    trishell_fn = getattr(fm_env.root_pkg, "trishell_fast_pam1")
    D_tri = oh.make_triangle_violation_matrix(n=32, seed=2506)
    with pytest.raises(ValueError):
        trishell_fn(D_tri, k=3, metric="precomputed", is_metric=True, random_state=2506)
    res = trishell_fn(D_tri, k=3, metric="precomputed", is_metric=False, random_state=2506)
    fm_verify_medoid_result(res, D_tri, k=3, metric="precomputed")


# ---------------------------------------------------------------------------
# Feature #6 Tier 2 Gaps & Regressions (BUG-S1-03, BUG-S2-02, BUG-S1-07)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f06_03_cv_bandit_t0_preprune_high_pruning_parity(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S1-03: CV-Bandit++ streaming t=0 pre-prune matches unpruned t=0 parity."""
    X, _ = oh.make_gaussian_blobs(n=2500, k=10, d=8, separation=25.0, spread=0.15, seed=2603)
    est_on = fm_env.FastMedoid(
        n_clusters=10,
        metric="euclidean",
        method="bandit",
        backend="rust",
        ablation=fm_env.AblationConfig(use_cv_t0_prune=True),
        random_state=2603,
    ).fit(X)
    est_off = fm_env.FastMedoid(
        n_clusters=10,
        metric="euclidean",
        method="bandit",
        backend="rust",
        ablation=fm_env.AblationConfig(use_cv_t0_prune=False),
        random_state=2603,
    ).fit(X)
    td_on = fm_verify_estimator_fit(est_on, X, k=10, metric="euclidean")
    td_off = fm_verify_estimator_fit(est_off, X, k=10, metric="euclidean")
    assert td_on <= 1.02 * td_off + 1e-6


@pytest.mark.tier2
def test_t2_f06_04_weighted_sampling_pareto_plus_zeros_gt24_blocks(
    fm_env, fm_verify_medoid_result
):
    """BUG-S2-02: Weighted sampling across >24 blocks of 128 handles Pareto + zero weights."""
    n = 3200
    X, _ = oh.make_gaussian_blobs(n=n, k=8, d=6, seed=2604)
    w = oh.make_pareto_weights(n, alpha=1.2, seed=2604)
    w[:400] = 0.0

    cs_fn = getattr(fm_env.root_pkg, "build_boosted_sensitivity_coreset")
    cs1 = cs_fn(X, k=8, metric="euclidean", sample_weight=w, coreset_cap=200, rng=2604)
    cs2 = cs_fn(X, k=8, metric="euclidean", sample_weight=w, coreset_cap=200, rng=2604)
    assert np.array_equal(cs1.indices, cs2.indices)
    assert np.all(w[cs1.indices] > 0.0)

    init_meds = np.asarray(
        fm_env.root_pkg.d1_seeding(X, 8, metric="euclidean", sample_weight=w, rng=2604),
        dtype=np.int64,
    )
    res_cv = fm_env.root_pkg.cv_bandit_swap(
        X, init_meds, metric="euclidean", sample_weight=w, rng=2604
    )
    fm_verify_medoid_result(res_cv, X, k=8, metric="euclidean", sample_weight=w)


@pytest.mark.tier2
def test_t2_f06_05_cv_bandit_high_d_128_precision_auto_vs_f64(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S1-07: CV-Bandit++ at d=128 under precision_mode='auto' vs 'f64'."""
    X, _ = oh.make_gaussian_blobs(n=800, k=8, d=128, seed=2605)
    est_auto = fm_env.FastMedoid(
        n_clusters=8,
        metric="euclidean",
        method="bandit",
        backend="rust",
        ablation=fm_env.AblationConfig(precision_mode="auto"),
        random_state=2605,
    ).fit(X)
    est_f64 = fm_env.FastMedoid(
        n_clusters=8,
        metric="euclidean",
        method="bandit",
        backend="rust",
        ablation=fm_env.AblationConfig(precision_mode="f64"),
        random_state=2605,
    ).fit(X)
    td_auto = fm_verify_estimator_fit(est_auto, X, k=8, metric="euclidean", rtol=1e-4, atol=1e-2)
    td_f64 = fm_verify_estimator_fit(est_f64, X, k=8, metric="euclidean")
    assert td_auto <= 1.02 * td_f64 + 1e-2


# ---------------------------------------------------------------------------
# Feature #7 Tier 2 Regressions (Stage C, BUG-S2-06a/b, BUG-S4-01, BUG-S4-02)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f07_01_coordinate_median_ties_and_zero_weights_parity(fm_env):
    """BUG-S2-06a: Weighted coordinate_median matches sorted oracle on ties & zero weights."""
    coord_fn = getattr(fm_env.root_pkg, "coordinate_median")
    X = np.array(
        [
            [5.0, -3.0, 1.0],
            [1.0, -3.0, 2.0],
            [1.0, 4.0, 2.0],
            [2.0, 4.0, 2.0],
            [100.0, 100.0, -50.0],
            [2.0, 0.0, 9.0],
        ],
        dtype=np.float64,
    )
    w = np.array([2.0, 1.5, 3.0, 1.0, 0.0, 2.5], dtype=np.float64)
    got = np.asarray(coord_fn(X, sample_weight=w), dtype=np.float64)
    assert got.shape == (3,)
    # Independent weighted median oracle: verify coordinate minimizes weighted L1 loss
    for j in range(3):
        col = X[:, j]
        l1_got = float(np.sum(w * np.abs(col - got[j])))
        l1_best = min(float(np.sum(w * np.abs(col - val))) for val in col)
        assert np.isclose(l1_got, l1_best, rtol=1e-12, atol=1e-12)


@pytest.mark.tier2
def test_t2_f07_02_weiszfeld_and_snap_monotone_convergence(fm_env):
    """BUG-S2-06b: Weiszfeld converges cleanly within T_W<=30 and snapping is monotone."""
    weisz_fn = getattr(fm_env.root_pkg, "weiszfeld_geometric_median")
    snap_fn = getattr(fm_env.root_pkg, "snap_clusters_to_medoids")

    rng = np.random.default_rng(2702)
    X_c = rng.normal(0.0, 2.0, size=(300, 16))
    w_c = oh.make_pareto_weights(300, seed=2702)
    z_30 = np.asarray(weisz_fn(X_c, sample_weight=w_c, max_iter=30), dtype=np.float64)
    z_100 = np.asarray(weisz_fn(X_c, sample_weight=w_c, max_iter=100), dtype=np.float64)
    obj_30 = float(np.sum(w_c * np.linalg.norm(X_c - z_30, axis=1)))
    obj_100 = float(np.sum(w_c * np.linalg.norm(X_c - z_100, axis=1)))
    assert obj_30 <= 1.001 * obj_100 + 1e-9

    X, _ = oh.make_gaussian_blobs(n=300, k=5, d=10, seed=2702)
    init_meds = np.arange(5, dtype=np.int64)
    td_before, labels = oh.oracle_total_deviation(X, init_meds, metric="euclidean")
    snapped = np.asarray(snap_fn(X, labels, init_meds, metric="euclidean"), dtype=np.int64)
    td_after, _ = oh.oracle_total_deviation(X, snapped, metric="euclidean")
    assert td_after <= td_before + 1e-9


@pytest.mark.tier2
def test_t2_f07_03_regime2_certified_true_never_skips_bipartite_or_dual(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S4-01: certified=True overrides tiny op/coreset budgets and never skips full-X stages."""
    X, _ = oh.make_gaussian_blobs(n=2000, k=5, d=40, seed=2703)
    cfg = fm_env.RegimeConfig(
        certified=True,
        regime1_high_d_threshold=32,
        regime1_high_d_max_n=1000,
        dual_bridge_max_m=64,
        dual_bridge_full_x_max_ops=10,
        bipartite_full_x_max_ops=10,
    )
    est = fm_env.FastMedoid(
        n_clusters=5,
        metric="euclidean",
        epsilon=0.25,
        backend="rust",
        certified=True,
        config=cfg,
        random_state=2703,
    ).fit(X)
    td = fm_verify_estimator_fit(est, X, k=5, metric="euclidean")
    diag = est.result_.diagnostics
    oh.assert_regime2_diagnostics(diag, certified_expected=True)
    assert diag["bipartite_full_x_executed"] is True
    assert diag["dual_full_x_executed"] is True
    assert diag["budget_bounded"] is False
    assert diag["is_certified_coreset"] is True
    assert float(diag["dual_lower_bound"]) <= td + 1e-6


@pytest.mark.tier2
def test_t2_f07_04_regime2_certified_non_bool_rejected(fm_env):
    """BUG-S4-01: Non-bool certified flag rejected cleanly across Python & PyO3."""
    X, _ = oh.make_gaussian_blobs(n=60, k=3, d=8, seed=2704)
    for bad_val in (1, 0, "true"):
        cfg_bad = fm_env.RegimeConfig(certified=bad_val)  # type: ignore[arg-type]
        with pytest.raises((ValueError, TypeError)):
            fm_env.FastMedoid(n_clusters=3, config=cfg_bad).fit(X)
        with pytest.raises((ValueError, TypeError)):
            fm_env.rust_ext.solve(X, 3, certified=bad_val)


@pytest.mark.tier2
def test_t2_f07_05_theorem13_path_a_weighted_and_cosine_zero_norm_safety(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S4-02: Path A seeding + coreset safely handle zero-norm cosine and Pareto + zero weights."""
    X = oh.make_zero_norm_cosine_data(n=1200, d=16, seed=2705)
    w = oh.make_pareto_weights(1200, alpha=1.3, seed=2705)
    w[:100] = 0.0
    cfg = fm_env.RegimeConfig(regime1_max_n=800)
    est = fm_env.FastMedoid(
        n_clusters=6, metric="cosine", backend="rust", config=cfg, random_state=2705
    ).fit(X, sample_weight=w)
    fm_verify_estimator_fit(est, X, k=6, metric="cosine", sample_weight=w)


# ---------------------------------------------------------------------------
# Feature #8 Tier 2 Regressions (Regime 3: BUG-S1-05b/c/d/e, BUG-S1-06, BUG-S2-03)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f08_03_regime3_adversarial_caterpillar_balance_guard(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S1-05b: Balance-guarded divisive splitting handles exponential caterpillar data."""
    X = oh.make_caterpillar_data(n=1200, k=60, d=8, seed=2803)
    est = fm_env.FastMedoid(
        n_clusters=60, metric="euclidean", method="high_k", backend="rust", random_state=2803
    ).fit(X)
    fm_verify_estimator_fit(est, X, k=60, metric="euclidean")
    oh.assert_regime3_diagnostics(est.result_.diagnostics)


@pytest.mark.tier2
@pytest.mark.slow
def test_t2_f08_04_regime3_k_gt_2048_lsh_or_tree_knn(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S1-05c: Regime 3 with k > 2048 avoids O(k^2) Gram blowup."""
    X, _ = oh.make_high_k_blobs(n=4500, k=2200, d=16, seed=2804)
    est = fm_env.FastMedoid(
        n_clusters=2200, metric="euclidean", method="high_k", backend="rust", random_state=2804
    ).fit(X)
    td = fm_verify_estimator_fit(est, X, k=2200, metric="euclidean")
    oh.assert_regime3_diagnostics(est.result_.diagnostics)
    assert 0.0 <= float(est.result_.diagnostics["split_merge_teleports"]) <= 24.0
    rand_td, _ = oh.oracle_total_deviation(X, np.arange(2200, dtype=np.int64), metric="euclidean")
    assert td < rand_td


@pytest.mark.tier2
def test_t2_f08_05_regime3_many_exceeded_clusters_stage4_cap_and_sampled_alloc(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S1-05d & BUG-S2-03: Many exceeded clusters with heavy weights stay bounded in Stage 4."""
    X, _ = oh.make_high_k_blobs(n=1200, k=120, d=8, seed=2805)
    w = oh.make_pareto_weights(1200, alpha=1.2, seed=2805)
    est = fm_env.FastMedoid(
        n_clusters=120, metric="euclidean", method="high_k", backend="rust", random_state=2805
    ).fit(X, sample_weight=w)
    td = fm_verify_estimator_fit(est, X, k=120, metric="euclidean", sample_weight=w)
    diag = est.result_.diagnostics
    oh.assert_regime3_diagnostics(diag)
    assert np.isfinite(float(diag["split_merge_max_gain_split"]))
    assert float(diag["split_merge_max_gain_split"]) >= 0.0
    assert est.result_.n_distance_evals < 2 * 1200 * 1200
    rand_td, _ = oh.oracle_total_deviation(
        X, np.arange(120, dtype=np.int64), metric="euclidean", sample_weight=w
    )
    assert td < 0.5 * rand_td


@pytest.mark.tier2
def test_t2_f08_06_regime3_phase5_max_esc_capped_at_8(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S1-05e: Stage 4 (<= 16) + Phase 5 trap-escape (<= 8) teleports capped at <= 24."""
    X = oh.make_arya_1swap_trap(n=1200, k=60, d=2, seed=2806)
    est = fm_env.FastMedoid(
        n_clusters=60, metric="euclidean", method="high_k", backend="rust", random_state=2806
    ).fit(X)
    td = fm_verify_estimator_fit(est, X, k=60, metric="euclidean")
    oh.assert_regime3_diagnostics(est.result_.diagnostics)
    assert 0.0 <= float(est.result_.diagnostics["split_merge_teleports"]) <= 24.0
    rand_td, _ = oh.oracle_total_deviation(X, np.arange(60, dtype=np.int64), metric="euclidean")
    assert td < 0.5 * rand_td


@pytest.mark.tier2
def test_t2_f08_07_regime3_selective_large_slots_snapping(
    fm_env, fm_verify_medoid_result
):
    """BUG-S1-06: Selective large_slots snapping when one cluster > 4096 and 39 small clusters."""
    rng = np.random.default_rng(2807)
    n_big = 4200
    n_small_each = 20
    k = 40
    parts = [rng.normal(0.0, 0.01, size=(n_big, 8))]
    for c in range(1, k):
        center = np.zeros(8, dtype=np.float64)
        center[0] = 50.0 * c
        parts.append(center + rng.normal(0.0, 0.1, size=(n_small_each, 8)))
    X = np.vstack(parts).astype(np.float64)
    res = fm_env.root_pkg.high_k_medoids(X, k=k, metric="euclidean", random_state=2807)
    fm_verify_medoid_result(res, X, k=k, metric="euclidean")
    oh.assert_regime3_diagnostics(res.diagnostics)
    assert float(res.diagnostics["split_merge_certified"]) == 1.0
    assert res.n_distance_evals < (len(X) * len(X)) // 2

    meds = np.asarray(res.medoid_indices, dtype=np.int64)
    for c in range(1, k):
        lo = n_big + (c - 1) * n_small_each
        hi = lo + n_small_each
        c_meds = meds[(meds >= lo) & (meds < hi)]
        assert len(c_meds) == 1, f"Expected 1 medoid in small cluster {c}, got {c_meds}"
        X_c = X[lo:hi]
        D_c = oh.oracle_pairwise_distances(X_c, metric="euclidean")
        _, exact_cost = oh.oracle_exact_1medoid(D_c)
        got_cost = float(np.sum(D_c[:, int(c_meds[0] - lo)]))
        assert np.isclose(got_cost, exact_cost, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# Feature #9 Tier 2 Gaps & Regressions (BUG-S3-02a/b, Config & Array Layouts)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f09_02_regime_config_cuda_crossover_ops_controls_auto_dispatch(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S3-02a: RegimeConfig cuda_crossover_ops / cuda_resident_ops control auto GPU dispatch."""
    X, _ = oh.make_gaussian_blobs(n=1500, k=8, d=128, seed=2902)
    cfg_cpu = fm_env.RegimeConfig(
        cuda_crossover_ops=10**12,
        cuda_resident_ops=10**12,
    )
    est_cpu = fm_env.FastMedoid(
        n_clusters=8,
        metric="euclidean",
        device="auto",
        backend="auto",
        config=cfg_cpu,
        random_state=2902,
    ).fit(X)
    fm_verify_estimator_fit(est_cpu, X, k=8, metric="euclidean")
    assert est_cpu.backend_used_ == "rust"
    assert not est_cpu.result_.diagnostics.get("cuda_used", False)
    assert "cuda" not in est_cpu.result_.regime_used.lower()

    if fm_env.root_pkg.cuda_backend_available():
        cfg_gpu = fm_env.RegimeConfig(cuda_crossover_ops=100, cuda_resident_ops=100)
        est_gpu = fm_env.FastMedoid(
            n_clusters=8,
            metric="euclidean",
            device="auto",
            backend="auto",
            config=cfg_gpu,
            random_state=2902,
        ).fit(X)
        fm_verify_estimator_fit(est_gpu, X, k=8, metric="euclidean", rtol=1e-4, atol=1e-2)
        dispatched_cuda = (
            est_gpu.backend_used_ == "cuda"
            or bool(est_gpu.result_.diagnostics.get("cuda_used", False))
            or ("cuda" in est_gpu.result_.regime_used.lower())
        )
        assert dispatched_cuda, (
            f"Expected CUDA dispatch for low cuda_crossover_ops; got backend={est_gpu.backend_used_}, "
            f"regime={est_gpu.result_.regime_used}, diag={est_gpu.result_.diagnostics}"
        )


@pytest.mark.tier2
def test_t2_f09_03_ram_fraction_controls_materialized_vs_feature_tiled(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S3-02b: ram_fraction switches materialized vs FeatureTiled cleanly with identical TD."""
    X, _ = oh.make_gaussian_blobs(n=1200, k=6, d=8, seed=2903)
    est_tiled = fm_env.FastMedoid(
        n_clusters=6,
        metric="euclidean",
        backend="rust",
        config=fm_env.RegimeConfig(ram_fraction=1e-8),
        random_state=2903,
    ).fit(X)
    est_mat = fm_env.FastMedoid(
        n_clusters=6,
        metric="euclidean",
        backend="rust",
        config=fm_env.RegimeConfig(ram_fraction=0.5),
        random_state=2903,
    ).fit(X)
    td_tiled = fm_verify_estimator_fit(est_tiled, X, k=6, metric="euclidean")
    td_mat = fm_verify_estimator_fit(est_mat, X, k=6, metric="euclidean")
    assert np.isclose(td_tiled, td_mat, rtol=1e-12, atol=1e-12)


@pytest.mark.tier2
@pytest.mark.parametrize(
    "bad_cfg_kwargs",
    [
        {"ram_fraction": 0.0},
        {"ram_fraction": 1.5},
        {"coreset_delta": 1.0},
        {"batch_size": 0},
    ],
)
def test_t2_f09_04_regime_config_invalid_thresholds_raise_value_error(
    fm_env, bad_cfg_kwargs: dict[str, Any]
):
    X, _ = oh.make_gaussian_blobs(n=40, k=3, d=4, seed=2904)
    cfg = fm_env.RegimeConfig(**bad_cfg_kwargs)
    with pytest.raises(ValueError):
        fm_env.FastMedoid(n_clusters=3, backend="rust", config=cfg).fit(X)


@pytest.mark.tier2
def test_t2_f09_05_readonly_and_strided_noncontiguous_inputs(
    fm_env, fm_verify_estimator_fit
):
    X_big, _ = oh.make_gaussian_blobs(n=240, k=4, d=12, seed=2905)
    X_strided = X_big[::2, ::2]
    assert not X_strided.flags["C_CONTIGUOUS"]
    est_s = fm_env.FastMedoid(n_clusters=4, metric="euclidean", backend="rust", random_state=2905).fit(
        X_strided
    )
    fm_verify_estimator_fit(est_s, np.ascontiguousarray(X_strided), k=4, metric="euclidean")

    X_ro = np.ascontiguousarray(X_strided).copy()
    X_ro.flags.writeable = False
    est_ro = fm_env.FastMedoid(n_clusters=4, metric="euclidean", backend="rust", random_state=2905).fit(
        X_ro
    )
    fm_verify_estimator_fit(est_ro, X_ro, k=4, metric="euclidean")


# ---------------------------------------------------------------------------
# Feature #10 Tier 2 Bug Regressions (BUG-S2-01, BUG-S3-01c)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f10_06_f64_precision_high_d_exact_no_f32_cancellation(
    fm_env, fm_verify_estimator_fit
):
    """BUG-S2-01: precision_mode='f64' at d=128 runs exact f64 with no double-alloc failure."""
    X_base, _ = oh.make_gaussian_blobs(n=500, k=6, d=128, seed=3006)
    X_shift = X_base + 1e5
    est_shift = fm_env.FastMedoid(
        n_clusters=6,
        metric="euclidean",
        device="cpu",
        backend="rust",
        ablation=fm_env.AblationConfig(precision_mode="f64"),
        random_state=3006,
    ).fit(X_shift)
    est_base = fm_env.FastMedoid(
        n_clusters=6,
        metric="euclidean",
        device="cpu",
        backend="rust",
        ablation=fm_env.AblationConfig(precision_mode="f64"),
        random_state=3006,
    ).fit(X_base)
    td_shift = fm_verify_estimator_fit(est_shift, X_shift, k=6, metric="euclidean", rtol=1e-10, atol=1e-10)
    td_base = fm_verify_estimator_fit(est_base, X_base, k=6, metric="euclidean", rtol=1e-10, atol=1e-10)
    assert np.isclose(td_shift, td_base, rtol=1e-9, atol=1e-9)


@pytest.mark.tier2
@pytest.mark.cuda
def test_t2_f10_07_cuda_d1_seeding_parity_with_cpu(
    fm_env, fm_cuda_available: bool, fm_verify_estimator_fit
):
    """BUG-S3-01c: GPU d1_seeding skips dead CPU Elkan bounds and matches CPU quality."""
    assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    X, _ = oh.make_gaussian_blobs(n=1000, k=10, d=64, seed=3007)
    est_cuda = fm_env.FastMedoid(
        n_clusters=10, metric="euclidean", device="cuda", backend="cuda", random_state=3007
    ).fit(X)
    est_cpu = fm_env.FastMedoid(
        n_clusters=10, metric="euclidean", device="cpu", backend="rust", random_state=3007
    ).fit(X)
    td_cuda = fm_verify_estimator_fit(est_cuda, X, k=10, metric="euclidean", rtol=1e-4, atol=1e-2)
    td_cpu = fm_verify_estimator_fit(est_cpu, X, k=10, metric="euclidean")
    assert td_cuda <= 1.03 * td_cpu + 1e-2


# ---------------------------------------------------------------------------
# Feature #11 Tier 2 Gaps (AblationConfig Validation, Precision & High-K Disable)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"use_trishell": "yes"},
        {"use_trishell": 1},
        {"snap_top_r": 0},
        {"snap_top_r": True},
        {"precision_mode": "fp16"},
    ],
)
def test_t2_f11_03_ablation_invalid_field_types_and_precision_mode_rejected(
    fm_env, bad_kwargs: dict[str, Any]
):
    with pytest.raises(ValueError):
        fm_env.AblationConfig(**bad_kwargs)


@pytest.mark.tier2
def test_t2_f11_04_ablation_precision_mode_f32_uncentered_vs_auto_offset(
    fm_env, fm_verify_estimator_fit
):
    X_base, _ = oh.make_gaussian_blobs(n=250, k=5, d=64, seed=3104)
    X_shift = X_base + 1e4
    est_base = fm_env.FastMedoid(
        n_clusters=5, metric="euclidean", backend="rust", random_state=3104
    ).fit(X_base)
    est_auto = fm_env.FastMedoid(
        n_clusters=5,
        metric="euclidean",
        backend="rust",
        ablation=fm_env.AblationConfig(precision_mode="auto"),
        random_state=3104,
    ).fit(X_shift)
    td_auto = fm_verify_estimator_fit(est_auto, X_shift, k=5, metric="euclidean", rtol=1e-4, atol=1e-2)
    assert td_auto <= 1.02 * est_base.inertia_ + 1e-2

    est_unc = fm_env.FastMedoid(
        n_clusters=5,
        metric="euclidean",
        backend="rust",
        ablation=fm_env.AblationConfig(precision_mode="f32_uncentered"),
        random_state=3104,
    ).fit(X_shift)
    assert est_unc.medoid_indices_.shape == (5,)
    assert len(np.unique(est_unc.medoid_indices_)) == 5


@pytest.mark.tier2
def test_t2_f11_05_ablation_disable_high_k_regime_forces_non_regime3(
    fm_env, fm_verify_estimator_fit
):
    X, _ = oh.make_high_k_blobs(n=600, k=26, d=8, seed=3105)
    est = fm_env.FastMedoid(
        n_clusters=26,
        metric="euclidean",
        backend="rust",
        ablation=fm_env.AblationConfig(use_high_k_regime=False),
        random_state=3105,
    ).fit(X)
    fm_verify_estimator_fit(est, X, k=26, metric="euclidean")
    assert est.result_.regime_used != "regime3_high_k"


# ---------------------------------------------------------------------------
# Feature #13 Tier 2 Edge Checks (R1 Monograph, Higham, Traceability & Gate)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f13_01_monograph_balanced_fences_and_nonempty_theorem_sections(
    fm_repo_root: Path,
):
    mono_path = fm_repo_root / "docs" / "FOUNDATIONAL_THEORY_MONOGRAPH.md"
    assert mono_path.is_file(), f"Missing monograph: {mono_path}"
    text = mono_path.read_text(encoding="utf-8")
    fence_count = len(re.findall(r"(?m)^```", text))
    assert fence_count % 2 == 0, f"Unclosed markdown code fence (count={fence_count})"
    assert re.search(r"\b(tbd|todo|fixme|xxx)\b", text.lower()) is None

    headings = list(re.finditer(r"(?m)^(#+)\s+(.+)$", text))
    thm_headings: list[tuple[int, int, int, set[int], str]] = []
    for idx, h in enumerate(headings):
        level = len(h.group(1))
        title = h.group(2)
        spec_match = re.search(
            r"\btheorems?\s+(\d+(?:\s*(?:[-–,&]|\band\b)\s*\d+)*)",
            title,
            flags=re.IGNORECASE,
        )
        if not spec_match:
            continue
        nums: set[int] = set()
        for part in re.split(r"\s*(?:,|&|\band\b)\s*", spec_match.group(1), flags=re.IGNORECASE):
            part = part.strip()
            if not part:
                continue
            range_m = re.match(r"^(\d+)\s*[-–]\s*(\d+)$", part)
            if range_m:
                lo, hi = int(range_m.group(1)), int(range_m.group(2))
                nums.update(range(lo, hi + 1))
            elif part.isdigit():
                nums.add(int(part))
        end = len(text)
        for next_h in headings[idx + 1 :]:
            if len(next_h.group(1)) <= level:
                end = next_h.start()
                break
        thm_headings.append((level, h.end(), end, nums, title))

    seen_nums: set[int] = set()
    nonempty_nums: set[int] = set()
    for _level, start, end, nums, title in thm_headings:
        seen_nums.update(nums)
        body = text[start:end].strip()
        assert len(body) >= 80, f"Theorem section {title!r} unexpectedly short"
        nonempty_nums.update(nums)
    for thm_num in range(1, 16):
        assert thm_num in seen_nums, f"Missing Theorem {thm_num} section heading"
        assert thm_num in nonempty_nums, f"Missing non-empty Theorem {thm_num} section"


@pytest.mark.tier2
def test_t2_f13_02_monograph_higham_error_constants_and_center_shift(
    fm_repo_root: Path,
):
    mono_path = fm_repo_root / "docs" / "FOUNDATIONAL_THEORY_MONOGRAPH.md"
    assert mono_path.is_file(), f"Missing monograph: {mono_path}"
    text_lower = mono_path.read_text(encoding="utf-8").lower()
    assert "higham" in text_lower
    assert any(tok in text_lower for tok in ("u_{32}", "u_32", "2^{-24}", "5.96", "1.19"))
    assert "theta_cancel" in text_lower or "0.25" in text_lower
    assert "f64" in text_lower and ("centered" in text_lower or "centering" in text_lower)


@pytest.mark.tier2
def test_t2_f13_03_docs_placeholder_word_boundary_and_gpu_ratio_check(
    fm_repo_root: Path,
):
    docs_dir = fm_repo_root / "docs"
    gpu_doc = docs_dir / "GPU_SUITABILITY_ANALYSIS.md"
    assert gpu_doc.is_file()
    gpu_text = gpu_doc.read_text(encoding="utf-8")
    gpu_lower = gpu_text.lower()
    assert "fp32:fp64" in gpu_lower and "64:1" in gpu_lower
    assert "todo" not in gpu_lower
    assert re.search(r"\b(tbd|todo|fixme)\b", gpu_lower) is None

    for md_path in docs_dir.glob("*.md"):
        if md_path.name == "KNOWN_ISSUES_AND_BUGS.md":
            continue
        content = md_path.read_text(encoding="utf-8").lower()
        assert re.search(r"\b(tbd|todo|fixme)\b", content) is None, (
            f"Placeholder token found in {md_path.name}"
        )


@pytest.mark.tier2
def test_t2_f13_04_monograph_traceability_covers_rust_python_and_cuda(
    fm_repo_root: Path,
):
    mono_path = fm_repo_root / "docs" / "FOUNDATIONAL_THEORY_MONOGRAPH.md"
    assert mono_path.is_file()
    text_lower = mono_path.read_text(encoding="utf-8").lower()
    for mod_name in (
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
        assert mod_name in text_lower
    assert "cuda" in text_lower
    assert "fastmedoid" in text_lower or "fast_kmedoids" in text_lower


@pytest.mark.tier2
def test_t2_f13_05_known_issues_deletion_gate_respects_env_var(fm_repo_root: Path):
    bug_doc = fm_repo_root / "docs" / "KNOWN_ISSUES_AND_BUGS.md"
    if os.environ.get("FASTMEDOID_VERIFY_FINAL") == "1":
        assert not bug_doc.exists(), (
            "docs/KNOWN_ISSUES_AND_BUGS.md must be deleted when FASTMEDOID_VERIFY_FINAL=1"
        )
    elif bug_doc.is_file():
        text = bug_doc.read_text(encoding="utf-8")
        assert len(text.strip()) > 100 and "##" in text


# ---------------------------------------------------------------------------
# Feature #14 Tier 2 Edge Cases (R2 Canonical Parity & Minimal Python Oracles)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f14_01_canonical_parity_duplicate_heavy_u_le_k_and_u_gt_k(
    fm_env, fk_env, fm_verify_estimator_fit
):
    rng = np.random.default_rng(3401)
    # u = 4 <= k = 6 -> exact zero TD
    anchors_small = rng.normal(0.0, 3.0, size=(4, 6))
    X_le = np.ascontiguousarray(anchors_small[np.arange(80) % 4], dtype=np.float64)
    est_fm_le = fm_env.FastMedoid(
        n_clusters=6, metric="euclidean", backend="rust", random_state=3401
    ).fit(X_le)
    est_fk_le = fk_env.GeoBanditMedoids(
        n_clusters=6, metric="euclidean", random_state=3401
    ).fit(X_le)
    td_fm_le = fm_verify_estimator_fit(est_fm_le, X_le, k=6, metric="euclidean")
    td_fk_le = fm_verify_estimator_fit(est_fk_le, X_le, k=6, metric="euclidean")
    assert td_fm_le <= 1e-12 and td_fk_le <= 1e-12
    assert np.array_equal(est_fm_le.medoid_indices_, est_fk_le.medoid_indices_)

    # u = 10 > k = 5 -> deduplicated canonical parity
    anchors_gt = rng.normal(0.0, 4.0, size=(10, 6))
    X_gt = np.ascontiguousarray(anchors_gt[np.arange(120) % 10], dtype=np.float64)
    est_fm_gt = fm_env.FastMedoid(
        n_clusters=5, metric="euclidean", backend="rust", random_state=3401
    ).fit(X_gt)
    est_fk_gt = fk_env.GeoBanditMedoids(
        n_clusters=5, metric="euclidean", random_state=3401
    ).fit(X_gt)
    td_fm_gt = fm_verify_estimator_fit(est_fm_gt, X_gt, k=5, metric="euclidean")
    td_fk_gt = fm_verify_estimator_fit(est_fk_gt, X_gt, k=5, metric="euclidean")
    assert np.array_equal(est_fm_gt.medoid_indices_, est_fk_gt.medoid_indices_)
    assert np.isclose(td_fm_gt, td_fk_gt, rtol=1e-12, atol=1e-12)


@pytest.mark.tier2
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "cosine"])
def test_t2_f14_02_canonical_parity_pareto_plus_zero_weights(
    fm_env, fk_env, fm_verify_estimator_fit, metric: str
):
    X, _ = oh.make_gaussian_blobs(n=120, k=5, d=6, seed=3402)
    w = oh.make_pareto_weights(120, alpha=1.4, seed=3402)
    w[::4] = 0.0
    est_fm = fm_env.FastMedoid(
        n_clusters=5, metric=metric, backend="rust", random_state=3402
    ).fit(X, sample_weight=w)
    est_fk = fk_env.GeoBanditMedoids(
        n_clusters=5, metric=metric, random_state=3402
    ).fit(X, sample_weight=w)
    td_fm = fm_verify_estimator_fit(est_fm, X, k=5, metric=metric, sample_weight=w)
    td_fk = fm_verify_estimator_fit(est_fk, X, k=5, metric=metric, sample_weight=w)
    assert np.array_equal(est_fm.medoid_indices_, est_fk.medoid_indices_)
    assert np.isclose(td_fm, td_fk, rtol=1e-12, atol=1e-12)


@pytest.mark.tier2
def test_t2_f14_03_canonical_parity_boundary_k_n_minus_1_and_k_n(
    fm_env, fk_env, fm_verify_estimator_fit
):
    D = oh.make_nonzero_diag_precomputed(n=24, seed=3403)
    for k in (23, 24):
        _, exact_td = oh.oracle_exact_bruteforce(D, k=k, max_combinations=100)
        est_fm = fm_env.FastMedoid(
            n_clusters=k, metric="precomputed", is_metric=False, backend="rust", random_state=3403
        ).fit(D)
        est_fk = fk_env.GeoBanditMedoids(
            n_clusters=k, metric="precomputed", is_metric=False, random_state=3403
        ).fit(D)
        td_fm = fm_verify_estimator_fit(est_fm, D, k=k, metric="precomputed")
        td_fk = fm_verify_estimator_fit(est_fk, D, k=k, metric="precomputed")
        assert np.array_equal(est_fm.medoid_indices_, est_fk.medoid_indices_)
        assert np.isclose(td_fm, exact_td, rtol=1e-11, atol=1e-11)
        assert np.isclose(td_fk, exact_td, rtol=1e-11, atol=1e-11)


@pytest.mark.tier2
def test_t2_f14_04_canonical_parity_a3_asymmetric_and_triangle_violation(
    fm_env, fk_env, fm_verify_estimator_fit
):
    for D, k, seed in (
        (oh.make_asymmetric_dissimilarity(n=24, seed=3404), 4, 3404),
        (oh.make_triangle_violation_matrix(n=28, seed=3405), 3, 3405),
    ):
        _, ilp_td = oh.oracle_exact_ilp(D, k=k)
        est_fm = fm_env.FastMedoid(
            n_clusters=k, metric="precomputed", is_metric=False, backend="rust", random_state=seed
        ).fit(D)
        est_fk = fk_env.GeoBanditMedoids(
            n_clusters=k, metric="precomputed", is_metric=False, random_state=seed
        ).fit(D)
        td_fm = fm_verify_estimator_fit(est_fm, D, k=k, metric="precomputed")
        td_fk = fm_verify_estimator_fit(est_fk, D, k=k, metric="precomputed")
        assert np.array_equal(est_fm.medoid_indices_, est_fk.medoid_indices_)
        assert np.isclose(td_fm, td_fk, rtol=1e-12, atol=1e-12)
        assert td_fm <= 1.05 * ilp_td + 1e-6


@pytest.mark.tier2
def test_t2_f14_05_minimal_python_oracles_ilp_and_lagrangian_edge_cases(
    fm_env, fk_env
):
    D_1 = np.array([[0.35]], dtype=np.float64)
    res_1 = fk_env.root_pkg.ilp_kmedoids(D_1, k=1, metric="precomputed")
    assert np.array_equal(res_1.medoid_indices, np.array([0], dtype=np.int64))
    assert np.isclose(res_1.total_deviation, 0.35, rtol=1e-12, atol=1e-12)

    D_nz = oh.make_nonzero_diag_precomputed(n=10, seed=3406)
    res_kn = fm_env.root_pkg.solve_kmedoids_ilp(D_nz, k=10, metric="precomputed")
    assert np.isclose(res_kn.total_deviation, float(np.sum(np.diag(D_nz))), rtol=1e-11, atol=1e-11)

    D_asym = oh.make_asymmetric_dissimilarity(n=14, seed=3407)
    w = oh.make_pareto_weights(14, seed=3407)
    _, oracle_ilp = oh.oracle_exact_ilp(D_asym, k=3, sample_weight=w)
    res_ilp = fk_env.root_pkg.ilp_kmedoids(D_asym, k=3, metric="precomputed", weights=w)
    assert np.isclose(res_ilp.total_deviation, oracle_ilp, rtol=1e-9, atol=1e-9)

    lag_lb = float(
        fk_env.root_pkg.lagrangian_dual_lower_bound(
            D_asym, k=3, metric="precomputed", weights=w
        )
    )
    assert np.isfinite(lag_lb)
    assert lag_lb <= oracle_ilp + 1e-6


# ---------------------------------------------------------------------------
# Feature #15 Tier 2 Edge Cases (R3 certified=True vs auto & Path A)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_t2_f15_01_certified_non_bool_rejected_everywhere(fm_env, fk_env):
    X, _ = oh.make_gaussian_blobs(n=60, k=3, d=8, seed=3501)
    for bad_val in (1, 0, "true", 1.5):
        with pytest.raises((ValueError, TypeError)):
            fm_env.FastMedoid(n_clusters=3, certified=bad_val).fit(X)
        with pytest.raises((ValueError, TypeError)):
            fk_env.GeoBanditMedoids(n_clusters=3, certified=bad_val).fit(X)
        cfg_bad = fm_env.RegimeConfig(certified=bad_val)  # type: ignore[arg-type]
        with pytest.raises((ValueError, TypeError)):
            fm_env.FastMedoid(n_clusters=3, config=cfg_bad).fit(X)
        with pytest.raises((ValueError, TypeError)):
            fm_env.rust_ext.solve(X, 3, certified=bad_val)


@pytest.mark.tier2
def test_t2_f15_02_certified_true_never_skips_under_tiny_dual_bridge_max_m_64(
    fm_env, fm_verify_estimator_fit
):
    X, _ = oh.make_gaussian_blobs(n=1800, k=5, d=40, seed=3502)
    cfg = fm_env.RegimeConfig(
        certified=True,
        regime1_high_d_threshold=32,
        regime1_high_d_max_n=500,
        dual_bridge_max_m=64,
        dual_bridge_full_x_max_ops=5,
        bipartite_full_x_max_ops=5,
    )
    est = fm_env.FastMedoid(
        n_clusters=5,
        metric="euclidean",
        epsilon=0.25,
        backend="rust",
        certified=True,
        config=cfg,
        random_state=3502,
    ).fit(X)
    td = fm_verify_estimator_fit(est, X, k=5, metric="euclidean")
    diag = est.result_.diagnostics
    oh.assert_regime2_diagnostics(diag, certified_expected=True)
    assert diag["is_certified_coreset"] is True
    assert diag["guarantee_tier"] == "certified"
    assert (
        int(diag["coreset_size"]) >= int(diag["coreset_sample_bound_m"])
        or int(diag["coreset_size"]) == len(X)
    )
    assert float(diag["dual_lower_bound"]) <= td + 1e-6


@pytest.mark.tier2
def test_t2_f15_03_auto_mode_honest_budget_bounded_under_tight_ops(
    fm_env, fm_verify_estimator_fit
):
    X, _ = oh.make_gaussian_blobs(n=2000, k=6, d=40, seed=3503)
    cfg = fm_env.RegimeConfig(
        certified=False,
        regime1_high_d_threshold=32,
        regime1_high_d_max_n=500,
        dual_bridge_max_m=64,
        dual_bridge_full_x_max_ops=100,
        bipartite_full_x_max_ops=100,
    )
    est = fm_env.FastMedoid(
        n_clusters=6,
        metric="euclidean",
        epsilon=0.05,
        backend="rust",
        certified=False,
        config=cfg,
        random_state=3503,
    ).fit(X)
    td = fm_verify_estimator_fit(est, X, k=6, metric="euclidean")
    diag = est.result_.diagnostics
    oh.assert_regime2_diagnostics(diag, certified_expected=False)
    assert diag["guarantee_tier"] == "budget_bounded"
    assert diag["budget_bounded"] is True
    assert diag["is_certified_coreset"] is False
    assert float(diag["dual_lower_bound"]) <= td + 1e-6


@pytest.mark.tier2
def test_t2_f15_04_path_a_sublinear_seeding_weighted_and_cosine_zero_norm(fm_env):
    rs = fm_env.rust_ext
    X = oh.make_zero_norm_cosine_data(n=6000, d=16, seed=3504)
    w = oh.make_pareto_weights(6000, alpha=1.3, seed=3504)
    w[:500] = 0.0
    cs_dict = rs.build_boosted_sensitivity_coreset(
        X,
        k=8,
        metric="cosine",
        sample_weight=w,
        epsilon=0.1,
        coreset_cap=256,
        seed=3504,
    )
    seeds = np.asarray(cs_dict["seed_centers"], dtype=np.int64)
    indices = np.asarray(cs_dict["indices"], dtype=np.int64)
    assert seeds.shape == (8,) and len(np.unique(seeds)) == 8
    assert np.all(w[seeds] > 0.0)
    assert np.all(w[indices] > 0.0)
    n_trials = int(cs_dict["n_trials"])
    assert n_trials >= 1
    assert 0 < int(cs_dict["n_distance_evals"]) <= (n_trials + 1) * len(X) * 8

    path_a_seeds = np.asarray(
        rs.two_stage_importance_dp_seeding(
            X, k=8, metric="cosine", sample_weight=w, seed=3504
        ),
        dtype=np.int64,
    )
    assert path_a_seeds.shape == (8,) and len(np.unique(path_a_seeds)) == 8
    assert np.all(w[path_a_seeds] > 0.0)


@pytest.mark.tier2
def test_t2_f15_05_regime2_a3_non_metric_certified_true_honest_diagnostics(
    fm_env, fm_verify_estimator_fit
):
    D_asym = oh.make_asymmetric_dissimilarity(n=60, seed=3505)
    _, ilp_opt = oh.oracle_exact_ilp(D_asym, k=4, time_limit=120.0)
    cfg = fm_env.RegimeConfig(
        regime1_max_n=20,
        regime1_high_d_max_n=20,
        certified=True,
    )
    est = fm_env.FastMedoid(
        n_clusters=4,
        metric="precomputed",
        is_metric=False,
        method="auto",
        backend="rust",
        certified=True,
        config=cfg,
        random_state=3505,
    ).fit(D_asym)
    td = fm_verify_estimator_fit(est, D_asym, k=4, metric="precomputed")
    assert td <= 1.05 * ilp_opt + 1e-6
    diag = est.result_.diagnostics
    if "is_certified_coreset" in diag:
        assert diag["is_certified_coreset"] is False
    if "guarantee_tier" in diag:
        assert diag["guarantee_tier"] == "budget_bounded"


# ---------------------------------------------------------------------------
# Feature #16 Tier 2 Edge Cases (R5 Precision Modes & CUDA Dispatch Edge Cases)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
@pytest.mark.parametrize("bad_mode", ["fp16", "bf16", "", 123])
def test_t2_f16_01_invalid_precision_mode_rejected(fm_env, bad_mode: Any):
    with pytest.raises((ValueError, TypeError)):
        fm_env.AblationConfig(precision_mode=bad_mode)
    X, _ = oh.make_gaussian_blobs(n=20, k=3, d=8, seed=3601)
    with pytest.raises((ValueError, TypeError)):
        fm_env.rust_ext.pairwise_distances(X, metric="euclidean", precision_mode=bad_mode)


@pytest.mark.tier2
def test_t2_f16_02_dc_offset_1e6_auto_higham_vs_f64_at_d128(
    fm_env, fm_verify_estimator_fit
):
    X_base, _ = oh.make_gaussian_blobs(n=600, k=6, d=128, seed=3602)
    X_shift = X_base + 1e6
    cfg = fm_env.RegimeConfig(regime1_high_d_threshold=32, regime1_high_d_max_n=300)
    est_auto = fm_env.FastMedoid(
        n_clusters=6,
        metric="euclidean",
        device="cpu",
        backend="rust",
        config=cfg,
        ablation=fm_env.AblationConfig(precision_mode="auto"),
        random_state=3602,
    ).fit(X_shift)
    est_f64 = fm_env.FastMedoid(
        n_clusters=6,
        metric="euclidean",
        device="cpu",
        backend="rust",
        config=cfg,
        ablation=fm_env.AblationConfig(precision_mode="f64"),
        random_state=3602,
    ).fit(X_shift)
    td_auto = fm_verify_estimator_fit(
        est_auto, X_shift, k=6, metric="euclidean", rtol=1e-3, atol=1e-2
    )
    td_f64 = fm_verify_estimator_fit(
        est_f64, X_shift, k=6, metric="euclidean", rtol=1e-4, atol=1e-3
    )
    assert abs(td_auto - td_f64) <= 0.02 * max(1.0, td_f64)


@pytest.mark.tier2
def test_t2_f16_03_precision_mode_f64_exactness_d128_pairwise_and_solver(
    fm_env, fm_verify_estimator_fit
):
    X_shift, _ = oh.make_offset_data(n=180, k=5, d=128, offset=1e6, seed=3603)
    X_base = X_shift - X_shift.mean(axis=0)

    D_rs = np.asarray(
        fm_env.rust_ext.pairwise_distances(X_shift[:64], metric="euclidean", precision_mode="f64"),
        dtype=np.float64,
    )
    D_or = oh.oracle_pairwise_distances(X_shift[:64], metric="euclidean")
    assert np.allclose(D_rs, D_or, rtol=1e-11, atol=1e-10)

    est_shift = fm_env.FastMedoid(
        n_clusters=5,
        metric="euclidean",
        device="cpu",
        backend="rust",
        ablation=fm_env.AblationConfig(precision_mode="f64"),
        random_state=3603,
    ).fit(X_shift)
    est_base = fm_env.FastMedoid(
        n_clusters=5,
        metric="euclidean",
        device="cpu",
        backend="rust",
        ablation=fm_env.AblationConfig(precision_mode="f64"),
        random_state=3603,
    ).fit(X_base)
    td_shift = fm_verify_estimator_fit(
        est_shift, X_shift, k=5, metric="euclidean", rtol=1e-10, atol=1e-10
    )
    td_base = fm_verify_estimator_fit(
        est_base, X_base, k=5, metric="euclidean", rtol=1e-10, atol=1e-10
    )
    assert np.isclose(td_shift, td_base, rtol=1e-9, atol=1e-9)


@pytest.mark.tier2
def test_t2_f16_04_cuda_crossover_ops_boundary_toggle(
    fm_env, fm_verify_estimator_fit
):
    X, _ = oh.make_gaussian_blobs(n=1500, k=8, d=128, seed=3604)
    cfg_cpu = fm_env.RegimeConfig(cuda_crossover_ops=10**12, cuda_resident_ops=10**12)
    est_cpu = fm_env.FastMedoid(
        n_clusters=8,
        metric="euclidean",
        device="auto",
        backend="auto",
        config=cfg_cpu,
        random_state=3604,
    ).fit(X)
    td_cpu = fm_verify_estimator_fit(est_cpu, X, k=8, metric="euclidean")
    assert est_cpu.backend_used_ == "rust"
    assert not est_cpu.result_.diagnostics.get("cuda_used", False)

    if fm_env.root_pkg.cuda_backend_available():
        cfg_gpu = fm_env.RegimeConfig(cuda_crossover_ops=100, cuda_resident_ops=100)
        est_gpu = fm_env.FastMedoid(
            n_clusters=8,
            metric="euclidean",
            device="auto",
            backend="auto",
            config=cfg_gpu,
            random_state=3604,
        ).fit(X)
        td_gpu = fm_verify_estimator_fit(
            est_gpu, X, k=8, metric="euclidean", rtol=1e-4, atol=1e-2
        )
        assert (
            est_gpu.backend_used_ == "cuda"
            or bool(est_gpu.result_.diagnostics.get("cuda_used", False))
            or ("cuda" in est_gpu.result_.regime_used.lower())
        )
        assert abs(td_gpu - td_cpu) <= 0.02 * max(1.0, td_cpu)


@pytest.mark.tier2
@pytest.mark.cuda
def test_t2_f16_05_cuda_regime3_cosine_zeros_and_precomputed_a3_fallback(
    fm_env, fm_cuda_available: bool, fm_verify_estimator_fit
):
    assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    X_cos = oh.make_tfidf_svd_with_zeros(n=800, d=128, n_topics=29, n_zero=16, seed=3605)
    est_cuda = fm_env.FastMedoid(
        n_clusters=29,
        metric="cosine",
        method="high_k",
        device="cuda",
        backend="cuda",
        random_state=3605,
    ).fit(X_cos)
    est_cpu = fm_env.FastMedoid(
        n_clusters=29,
        metric="cosine",
        method="high_k",
        device="cpu",
        backend="rust",
        random_state=3605,
    ).fit(X_cos)
    assert est_cuda.backend_used_ == "cuda"
    td_cuda = fm_verify_estimator_fit(
        est_cuda, X_cos, k=29, metric="cosine", rtol=1e-3, atol=1e-2
    )
    td_cpu = fm_verify_estimator_fit(est_cpu, X_cos, k=29, metric="cosine")
    oh.assert_regime3_diagnostics(est_cuda.result_.diagnostics)
    assert td_cuda <= 1.05 * td_cpu + 1e-2

    # Precomputed A3 under device="cuda" safely falls back to exact CPU path
    D_asym = oh.make_asymmetric_dissimilarity(n=24, seed=3605)
    est_pre = fm_env.FastMedoid(
        n_clusters=4,
        metric="precomputed",
        is_metric=False,
        device="cuda",
        backend="auto",
        random_state=3605,
    ).fit(D_asym)
    fm_verify_estimator_fit(est_pre, D_asym, k=4, metric="precomputed")
