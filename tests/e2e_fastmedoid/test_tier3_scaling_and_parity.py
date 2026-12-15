# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 3 E2E tests: Scaling regressions, memory RSS bounds, canonical parity, and precision/duality matrices."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import oracle_helpers as oh


def _run_rss_subprocess(repo_root: Path, script_body: str) -> dict[str, Any]:
    """Execute an isolated child Python process and parse its final JSON stdout line."""
    wrapper = (
        "import json, sys, threading, time\n"
        f"sys.path.insert(0, {str(repo_root)!r})\n"
        "import numpy as np\n"
        "import psutil\n\n"
        "def _measure_rss_peak(fn):\n"
        "    proc = psutil.Process()\n"
        "    mi_before = proc.memory_info()\n"
        "    rss_before = mi_before.rss\n"
        "    peak_wset_before = getattr(mi_before, 'peak_wset', None)\n"
        "    peak_rss = rss_before\n"
        "    stop = False\n\n"
        "    def _poll():\n"
        "        nonlocal peak_rss\n"
        "        while not stop:\n"
        "            mi = proc.memory_info()\n"
        "            r = mi.rss\n"
        "            pw = getattr(mi, 'peak_wset', None)\n"
        "            if r > peak_rss:\n"
        "                peak_rss = r\n"
        "            if (\n"
        "                pw is not None\n"
        "                and (peak_wset_before is None or pw > peak_wset_before)\n"
        "                and pw > peak_rss\n"
        "            ):\n"
        "                peak_rss = pw\n"
        "            time.sleep(0.002)\n\n"
        "    th = threading.Thread(target=_poll, daemon=True)\n"
        "    th.start()\n"
        "    try:\n"
        "        result = fn()\n"
        "    finally:\n"
        "        stop = True\n"
        "        th.join(timeout=1.0)\n"
        "        mi_after = proc.memory_info()\n"
        "        peak_rss = max(peak_rss, mi_after.rss)\n"
        "        peak_wset_after = getattr(mi_after, 'peak_wset', None)\n"
        "        if (\n"
        "            peak_wset_after is not None\n"
        "            and (peak_wset_before is None or peak_wset_after > peak_wset_before)\n"
        "            and peak_wset_after > peak_rss\n"
        "        ):\n"
        "            peak_rss = peak_wset_after\n"
        "    return result, int(max(0, peak_rss - rss_before))\n\n"
        + script_body
    )
    proc = subprocess.run(
        [sys.executable, "-c", wrapper],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Isolated RSS subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, f"Subprocess produced no JSON output:\nSTDERR:\n{proc.stderr}"
    return json.loads(lines[-1])


# ---------------------------------------------------------------------------
# 1. Canonical Engine Parity Across All Regimes (R2, BUG-S3-04a/b/c)
# ---------------------------------------------------------------------------


@pytest.mark.tier3
def test_t3_10_fastmedoid_vs_fast_kmedoids_canonical_parity_all_regimes(
    fm_env, fk_env, fm_session_warmup, fm_verify_estimator_fit, fm_verify_medoid_result
):
    assert fm_session_warmup

    # Regime 0 (k=1 and k=n-1)
    X0, _ = oh.make_gaussian_blobs(n=60, k=4, d=6, seed=4100)
    for k0, metric0 in ((1, "sqeuclidean"), (59, "euclidean")):
        est_fm0 = fm_env.FastMedoid(
            n_clusters=k0, metric=metric0, backend="rust", random_state=4100
        ).fit(X0)
        est_fk0 = fk_env.GeoBanditMedoids(
            n_clusters=k0, metric=metric0, random_state=4100
        ).fit(X0)
        td_fm0 = fm_verify_estimator_fit(est_fm0, X0, k=k0, metric=metric0)
        td_fk0 = fm_verify_estimator_fit(est_fk0, X0, k=k0, metric=metric0)
        assert np.array_equal(np.sort(est_fm0.medoid_indices_), np.sort(est_fk0.medoid_indices_))
        assert np.isclose(td_fm0, td_fk0, rtol=1e-10, atol=1e-10)

    # Regime 1 (1024 < n <= 10_000, BUG-S3-04a) + trishell_fast_pam1 functional parity
    X1, _ = oh.make_gaussian_blobs(n=1200, k=6, d=8, seed=4101)
    est_fm1 = fm_env.FastMedoid(
        n_clusters=6, metric="euclidean", backend="rust", random_state=4101
    ).fit(X1)
    est_fk1 = fk_env.GeoBanditMedoids(
        n_clusters=6, metric="euclidean", random_state=4101
    ).fit(X1)
    td_fm1 = fm_verify_estimator_fit(est_fm1, X1, k=6, metric="euclidean")
    td_fk1 = fm_verify_estimator_fit(est_fk1, X1, k=6, metric="euclidean")
    assert np.array_equal(np.sort(est_fm1.medoid_indices_), np.sort(est_fk1.medoid_indices_))
    assert np.isclose(td_fm1, td_fk1, rtol=1e-10, atol=1e-10)

    res_ts_fm = fm_env.root_pkg.trishell_fast_pam1(
        X1, k=6, metric="euclidean", random_state=4101
    )
    res_ts_fk = fk_env.root_pkg.trishell_fast_pam1(
        X1, k=6, metric="euclidean", random_state=4101
    )
    td_ts_fm = fm_verify_medoid_result(res_ts_fm, X1, k=6, metric="euclidean")
    td_ts_fk = fm_verify_medoid_result(res_ts_fk, X1, k=6, metric="euclidean")
    assert np.array_equal(np.sort(res_ts_fm.medoid_indices), np.sort(res_ts_fk.medoid_indices))
    assert np.isclose(td_ts_fm, td_ts_fk, rtol=1e-10, atol=1e-10)

    # Regime 2 (auto & certified=True) + bipartite_pam & cv_bandit_swap functional parity
    X2, _ = oh.make_gaussian_blobs(n=800, k=5, d=40, seed=4102)
    for cert_flag in (False, True):
        cfg_fm2 = fm_env.RegimeConfig(
            regime1_max_n=500,
            regime1_high_d_max_n=500,
            regime1_high_d_threshold=32,
            dual_bridge_max_m=256,
            certified=cert_flag,
        )
        cfg_fk2 = fk_env.root_pkg.RegimeConfig(
            regime1_max_n=500,
            regime1_high_d_max_n=500,
            regime1_high_d_threshold=32,
            dual_bridge_max_m=256,
            certified=cert_flag,
        )
        est_fm2 = fm_env.FastMedoid(
            n_clusters=5,
            metric="euclidean",
            backend="rust",
            config=cfg_fm2,
            certified=cert_flag,
            random_state=4102,
        ).fit(X2)
        est_fk2 = fk_env.GeoBanditMedoids(
            n_clusters=5,
            metric="euclidean",
            config=cfg_fk2,
            certified=cert_flag,
            random_state=4102,
        ).fit(X2)
        td_fm2 = fm_verify_estimator_fit(est_fm2, X2, k=5, metric="euclidean")
        td_fk2 = fm_verify_estimator_fit(est_fk2, X2, k=5, metric="euclidean")
        assert np.array_equal(np.sort(est_fm2.medoid_indices_), np.sort(est_fk2.medoid_indices_))
        assert np.isclose(td_fm2, td_fk2, rtol=1e-10, atol=1e-10)

    clients = np.arange(0, 400, 2, dtype=np.int64)
    c_weights = np.ones(len(clients), dtype=np.float64)
    res_bp_fm = fm_env.root_pkg.bipartite_pam(
        X2, clients=clients, client_weights=c_weights, k=5, metric="euclidean", random_state=4102
    )
    res_bp_fk = fk_env.root_pkg.bipartite_pam(
        X2, clients=clients, client_weights=c_weights, k=5, metric="euclidean", random_state=4102
    )
    assert np.array_equal(np.sort(res_bp_fm.medoid_indices), np.sort(res_bp_fk.medoid_indices))
    assert np.isclose(res_bp_fm.total_deviation, res_bp_fk.total_deviation, rtol=1e-10, atol=1e-10)

    init_meds = np.array([0, 150, 300, 450, 600], dtype=np.int64)
    res_cv_fm = fm_env.root_pkg.cv_bandit_swap(
        X2, init_meds, metric="euclidean", random_state=4102
    )
    res_cv_fk = fk_env.root_pkg.cv_bandit_swap(
        X2, init_meds, metric="euclidean", random_state=4102
    )
    td_cv_fm = fm_verify_medoid_result(res_cv_fm, X2, k=5, metric="euclidean")
    td_cv_fk = fm_verify_medoid_result(res_cv_fk, X2, k=5, metric="euclidean")
    assert np.array_equal(np.sort(res_cv_fm.medoid_indices), np.sort(res_cv_fk.medoid_indices))
    assert np.isclose(td_cv_fm, td_cv_fk, rtol=1e-10, atol=1e-10)

    # Regime 3 (BUG-S3-04b/c) + high_k_medoids functional parity
    X3, _ = oh.make_high_k_blobs(n=600, k=30, d=8, seed=4103)
    est_fm3 = fm_env.FastMedoid(
        n_clusters=30, metric="euclidean", backend="rust", random_state=4103
    ).fit(X3)
    est_fk3 = fk_env.GeoBanditMedoids(
        n_clusters=30, metric="euclidean", random_state=4103
    ).fit(X3)
    td_fm3 = fm_verify_estimator_fit(est_fm3, X3, k=30, metric="euclidean")
    td_fk3 = fm_verify_estimator_fit(est_fk3, X3, k=30, metric="euclidean")
    assert np.array_equal(np.sort(est_fm3.medoid_indices_), np.sort(est_fk3.medoid_indices_))
    assert np.isclose(td_fm3, td_fk3, rtol=1e-10, atol=1e-10)

    res_hk_fm = fm_env.root_pkg.high_k_medoids(X3, k=30, metric="euclidean", random_state=4103)
    res_hk_fk = fk_env.root_pkg.high_k_medoids(X3, k=30, metric="euclidean", random_state=4103)
    td_hk_fm = fm_verify_medoid_result(res_hk_fm, X3, k=30, metric="euclidean")
    td_hk_fk = fm_verify_medoid_result(res_hk_fk, X3, k=30, metric="euclidean")
    assert np.array_equal(np.sort(res_hk_fm.medoid_indices), np.sort(res_hk_fk.medoid_indices))
    assert np.isclose(td_hk_fm, td_hk_fk, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 2. Memory & Asymptotic Scaling Regressions (BUG-S1-01..07, BUG-S3-04)
# ---------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.slow
def test_t3_11_trishell_mode_b_low_ram_scaling_linear_in_k(
    fm_env, fm_session_warmup, fm_verify_medoid_result
):
    """BUG-S1-01a: Under !use_full_lb (33*k*n > 256 MiB), Mode B scales linearly in k and matches fast_pam1."""
    assert fm_session_warmup
    ts_fn = fm_env.root_pkg.trishell_fast_pam1
    fp1_fn = fm_env.root_pkg.fast_pam1

    n = 35_000
    d = 8
    k1 = 250  # 33 * 250 * 35_000 = 288.75 MB > 256 MiB
    k2 = 750  # 33 * 750 * 35_000 = 866.25 MB > 256 MiB (3x k => ~3x linear vs ~9x quadratic)

    X1, _ = oh.make_high_k_blobs(n=n, k=k1, d=d, spread=0.25, seed=4111)
    X2, _ = oh.make_high_k_blobs(n=n, k=k2, d=d, spread=0.25, seed=4112)

    t0 = time.perf_counter()
    res_b1 = ts_fn(
        X1, k=k1, metric="euclidean", init="lab", eager_fallback=False, max_iter=5, random_state=4111
    )
    t_b1 = time.perf_counter() - t0
    td_b1 = fm_verify_medoid_result(res_b1, X1, k=k1, metric="euclidean")

    # Mode B (TriShell-FastPAM1) must match unpruned FastPAM1 bit-exact at same max_iter=5 with far fewer evals
    res_fp1 = fp1_fn(
        X1, k=k1, metric="euclidean", init="lab", use_trishell=False, max_iter=5, random_state=4111
    )
    td_fp1 = fm_verify_medoid_result(res_fp1, X1, k=k1, metric="euclidean")
    assert np.array_equal(res_b1.medoid_indices, res_fp1.medoid_indices)
    assert np.isclose(td_b1, td_fp1, rtol=1e-10, atol=1e-10), (
        f"Mode B ({td_b1}) diverged from unpruned FastPAM1 ({td_fp1}) under !use_full_lb"
    )
    assert res_b1.n_distance_evals < res_fp1.n_distance_evals // 10

    t1 = time.perf_counter()
    res_b2 = ts_fn(
        X2, k=k2, metric="euclidean", init="lab", eager_fallback=False, max_iter=5, random_state=4112
    )
    t_b2 = time.perf_counter() - t1
    fm_verify_medoid_result(res_b2, X2, k=k2, metric="euclidean")

    ratio = t_b2 / max(t_b1, 0.05)
    assert ratio < 5.5, (
        f"Mode B !use_full_lb scaling for 3x k ({k1}->{k2}) appears super-linear: "
        f"t_k250={t_b1:.3f}s, t_k750={t_b2:.3f}s, ratio={ratio:.2f}x"
    )


@pytest.mark.tier3
@pytest.mark.slow
def test_t3_12_trishell_mode_a_low_ram_peak_rss_sub_9nk(fm_repo_root: Path):
    """BUG-S1-01b: Under !use_full_lb (33*k*n > 256 MiB), Mode A avoids 9nk per-batch alloc."""
    n = 50_000
    k = 200  # 33*k*n = 330 MB > 256 MiB; 9*n*k = 90 MB; 17*n*k = 170 MB
    d = 8
    script = f"""
from fastmedoid import trishell_fast_pam1
rng = np.random.default_rng(4120)
centers = rng.normal(0.0, 12.0, size=({k}, {d}))
labels = np.arange({n}) % {k}
rng.shuffle(labels)
X = (centers[labels] + rng.normal(0.0, 0.25, size=({n}, {d}))).astype(np.float64)

# Warm up thread pool / runtime pages before baseline RSS measurement
_ = trishell_fast_pam1(X[:300], k=5, metric="euclidean", eager_fallback=True, max_iter=2, random_state=4120)

res, peak_delta_bytes = _measure_rss_peak(
    lambda: trishell_fast_pam1(
        X, k={k}, metric="euclidean", init="lab", eager_fallback=True, max_iter=6, random_state=4120
    )
)

print(json.dumps({{
    "peak_delta_bytes": peak_delta_bytes,
    "td": float(res.total_deviation),
    "medoids": res.medoid_indices.tolist(),
}}))
"""
    out = _run_rss_subprocess(fm_repo_root, script)
    nine_nk = 9 * n * k
    # Fixed tile-sized buffers allocate ~8*n*k (d_cols) + O(B_tile*k) < 1.5 * 9*n*k,
    # whereas unfixed 17*n*k + 9*n*k exceeds 17*n*k (~170 MB) -> > 1.88 * 9*n*k.
    assert out["peak_delta_bytes"] < int(1.55 * nine_nk), (
        f"Mode A !use_full_lb peak RSS delta {out['peak_delta_bytes'] / 1e6:.2f} MB "
        f"exceeded sub-9nk budget ({1.55 * nine_nk / 1e6:.2f} MB)"
    )

    rng = np.random.default_rng(4120)
    centers = rng.normal(0.0, 12.0, size=(k, d))
    labels = np.arange(n) % k
    rng.shuffle(labels)
    X = (centers[labels] + rng.normal(0.0, 0.25, size=(n, d))).astype(np.float64)
    meds = np.asarray(out["medoids"], dtype=np.int64)
    assert meds.shape == (k,) and len(np.unique(meds)) == k
    oracle_td, _ = oh.oracle_total_deviation(X, meds, metric="euclidean")
    assert np.isclose(out["td"], oracle_td, rtol=1e-6, atol=1e-6)


@pytest.mark.tier3
@pytest.mark.slow
def test_t3_13_cv_bandit_large_nk_rss_avoids_33nk_wall(fm_repo_root: Path):
    """BUG-S1-03: Streaming t=0 pre-pruning in CV-Bandit++ stays well below 33*(n-k)*k bytes."""
    n = 40_000
    k = 200  # 33 * (n - k) * k = 262.68 MB eager virtual-arm wall
    d = 8
    script = f"""
from fastmedoid import cv_bandit_swap
rng = np.random.default_rng(4130)
centers = rng.normal(0.0, 25.0, size=({k}, {d}))
labels = np.arange({n}) % {k}
X = (centers[labels] + rng.normal(0.0, 0.08, size=({n}, {d}))).astype(np.float64)
init_meds = np.arange({k}, dtype=np.int64)

# Warm up before RSS measurement
_ = cv_bandit_swap(X[:400], np.arange(5, dtype=np.int64), metric="euclidean", max_iters=2, random_state=4130)

res, peak_delta_bytes = _measure_rss_peak(
    lambda: cv_bandit_swap(
        X, init_meds, metric="euclidean", delta=1e-3, max_iters=3, tie_budget=200, random_state=4130
    )
)

print(json.dumps({{
    "peak_delta_bytes": peak_delta_bytes,
    "td": float(res.total_deviation),
    "medoids": res.medoid_indices.tolist(),
}}))
"""
    out = _run_rss_subprocess(fm_repo_root, script)
    eager_wall = 33 * (n - k) * k
    assert out["peak_delta_bytes"] < int(0.30 * eager_wall), (
        f"CV-Bandit++ peak RSS delta {out['peak_delta_bytes'] / 1e6:.2f} MB "
        f"hit eager 33*(n-k)*k wall ({eager_wall / 1e6:.2f} MB)"
    )

    rng = np.random.default_rng(4130)
    centers = rng.normal(0.0, 25.0, size=(k, d))
    labels = np.arange(n) % k
    X = (centers[labels] + rng.normal(0.0, 0.08, size=(n, d))).astype(np.float64)
    meds = np.asarray(out["medoids"], dtype=np.int64)
    assert meds.shape == (k,) and len(np.unique(meds)) == k
    oracle_td, _ = oh.oracle_total_deviation(X, meds, metric="euclidean")
    assert np.isclose(out["td"], oracle_td, rtol=1e-6, atol=1e-6)


@pytest.mark.tier3
def test_t3_14_feature_tiled_tol_zero_runtime_independent_of_k(
    fm_env, fm_session_warmup, fm_verify_estimator_fit
):
    """BUG-S1-04b: FeatureTiled tol=0.0 at 1e5 DC offset scales O(nb) without Classic PAM O(k) fallback."""
    assert fm_session_warmup
    X, _ = oh.make_offset_data(n=3000, k=12, d=16, offset=1e5, seed=4140)
    cfg = fm_env.RegimeConfig(
        ram_fraction=1e-8,
        tol=0.0,
        max_iter=2,
        use_trishell=False,
        high_k_min_n=10**9,
    )

    # Warm up FeatureTiled path
    _ = fm_env.FastMedoid(
        n_clusters=5, metric="euclidean", method="batched_faster_pam", backend="rust", config=cfg, random_state=4140
    ).fit(X[:300])

    t0 = time.perf_counter()
    est_k5 = fm_env.FastMedoid(
        n_clusters=5, metric="euclidean", method="batched_faster_pam", backend="rust", config=cfg, random_state=4140
    ).fit(X)
    t_k5 = time.perf_counter() - t0

    t1 = time.perf_counter()
    est_k80 = fm_env.FastMedoid(
        n_clusters=80, metric="euclidean", method="batched_faster_pam", backend="rust", config=cfg, random_state=4140
    ).fit(X)
    t_k80 = time.perf_counter() - t1

    fm_verify_estimator_fit(est_k5, X, k=5, metric="euclidean", rtol=1e-4, atol=1e-3)
    fm_verify_estimator_fit(est_k80, X, k=80, metric="euclidean", rtol=1e-4, atol=1e-3)

    ratio = t_k80 / max(t_k5, 0.005)
    assert ratio < 4.0, (
        f"FeatureTiled tol=0.0 at offset=1e5 degraded with k (16x k): "
        f"t_k5={t_k5:.4f}s, t_k80={t_k80:.4f}s, ratio={ratio:.2f}x"
    )


@pytest.mark.tier3
def test_t3_15_regime3_near_linear_scaling_over_n_and_k(
    fm_env, fm_session_warmup, fm_verify_estimator_fit
):
    """BUG-S1-05a: Regime 3 n=2000->8000 (k=ceil(sqrt(n))) scales sub-quadratically and matches exact Voronoi."""
    assert fm_session_warmup

    n_small = 2000
    k_small = math.ceil(math.sqrt(n_small))
    n_large = 8000
    k_large = math.ceil(math.sqrt(n_large))

    for metric in ("euclidean", "sqeuclidean"):
        X_s, _ = oh.make_high_k_blobs(n=n_small, k=k_small, d=8, seed=4150)
        X_l, _ = oh.make_high_k_blobs(n=n_large, k=k_large, d=8, seed=4151)

        t0 = time.perf_counter()
        est_s = fm_env.FastMedoid(
            n_clusters=k_small, metric=metric, backend="rust", random_state=4150
        ).fit(X_s)
        t_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        est_l = fm_env.FastMedoid(
            n_clusters=k_large, metric=metric, backend="rust", random_state=4151
        ).fit(X_l)
        t_l = time.perf_counter() - t1

        fm_verify_estimator_fit(est_s, X_s, k=k_small, metric=metric)
        fm_verify_estimator_fit(est_l, X_l, k=k_large, metric=metric)
        assert "high_k" in est_l.result_.regime_used.lower() or "regime3" in est_l.result_.regime_used.lower()

        ratio = t_l / max(t_s, 0.01)
        assert ratio < 7.0, (
            f"Regime 3 {metric} scaling n={n_small}(k={k_small}) -> n={n_large}(k={k_large}) "
            f"was {ratio:.2f}x (t_s={t_s:.3f}s, t_l={t_l:.3f}s)"
        )


@pytest.mark.tier3
@pytest.mark.slow
@pytest.mark.parametrize("d", [128, 1024])
def test_t3_16_high_d_128_and_1024_regime2_cpu_speedup_auto_over_f64(
    fm_env, fm_session_warmup, fm_verify_estimator_fit, d: int
):
    """BUG-S1-07: precision_mode='auto' preserves Higham error bound and beats 'f64' on Regime 2 CPU."""
    assert fm_session_warmup
    X, _ = oh.make_gaussian_blobs(n=5000, k=10, d=d, seed=4160 + d)
    cfg = fm_env.RegimeConfig(
        regime1_max_n=2000,
        regime1_high_d_max_n=2000,
        regime1_high_d_threshold=32,
    )
    abl_auto = fm_env.AblationConfig(precision_mode="auto")
    abl_f64 = fm_env.AblationConfig(precision_mode="f64")

    # Warm up both precision modes at target dimension
    _ = fm_env.FastMedoid(
        n_clusters=10, metric="euclidean", device="cpu", backend="rust", config=cfg, ablation=abl_auto, random_state=4160
    ).fit(X[:600])
    _ = fm_env.FastMedoid(
        n_clusters=10, metric="euclidean", device="cpu", backend="rust", config=cfg, ablation=abl_f64, random_state=4160
    ).fit(X[:600])

    t0 = time.perf_counter()
    est_auto = fm_env.FastMedoid(
        n_clusters=10, metric="euclidean", device="cpu", backend="rust", config=cfg, ablation=abl_auto, random_state=4160
    ).fit(X)
    t_auto = time.perf_counter() - t0

    t1 = time.perf_counter()
    est_f64 = fm_env.FastMedoid(
        n_clusters=10, metric="euclidean", device="cpu", backend="rust", config=cfg, ablation=abl_f64, random_state=4160
    ).fit(X)
    t_f64 = time.perf_counter() - t1

    td_auto = fm_verify_estimator_fit(est_auto, X, k=10, metric="euclidean", rtol=1e-4, atol=1e-2)
    td_f64 = fm_verify_estimator_fit(est_f64, X, k=10, metric="euclidean")
    assert abs(td_auto - td_f64) <= 0.015 * td_f64 + 1e-2
    max_ratio = 1.05 if d <= 128 else 0.95
    assert t_auto <= max_ratio * t_f64, (
        f"Expected precision_mode='auto' ({t_auto:.3f}s) <= {max_ratio:.2f} * 'f64' ({t_f64:.3f}s) on CPU at d={d}"
    )


@pytest.mark.tier3
def test_t3_17_canonical_parity_regime1_medium_and_regime3_stages(
    fm_env, fk_env, fm_session_warmup, fm_verify_estimator_fit, fm_verify_medoid_result
):
    """BUG-S3-04a/b/c: Canonical parity on Regime 1 medium (n=1500, k=6) and Regime 3 Stage 3/5."""
    assert fm_session_warmup

    # BUG-S3-04a: Regime 1 medium (1024 < n <= 10_000)
    for metric in ("euclidean", "manhattan", "cosine"):
        X_r1, _ = oh.make_gaussian_blobs(n=1500, k=6, d=8, seed=4170)
        est_fm = fm_env.FastMedoid(
            n_clusters=6, metric=metric, backend="rust", random_state=4170
        ).fit(X_r1)
        est_fk = fk_env.GeoBanditMedoids(
            n_clusters=6, metric=metric, random_state=4170
        ).fit(X_r1)
        td_fm = fm_verify_estimator_fit(est_fm, X_r1, k=6, metric=metric)
        td_fk = fm_verify_estimator_fit(est_fk, X_r1, k=6, metric=metric)
        assert np.array_equal(np.sort(est_fm.medoid_indices_), np.sort(est_fk.medoid_indices_))
        assert np.isclose(td_fm, td_fk, rtol=1e-10, atol=1e-10)
        assert est_fm.result_.regime_used == est_fk.result_.regime_used
        assert est_fm.result_.n_distance_evals == est_fk.result_.n_distance_evals

    # BUG-S3-04b: Regime 3 Stage 3 (n=600, k=30)
    X_r3, _ = oh.make_high_k_blobs(n=600, k=30, d=8, seed=4171)
    est_fm_hk = fm_env.FastMedoid(
        n_clusters=30, metric="euclidean", backend="rust", random_state=4171
    ).fit(X_r3)
    est_fk_hk = fk_env.GeoBanditMedoids(
        n_clusters=30, metric="euclidean", random_state=4171
    ).fit(X_r3)
    td_fm_hk = fm_verify_estimator_fit(est_fm_hk, X_r3, k=30, metric="euclidean")
    td_fk_hk = fm_verify_estimator_fit(est_fk_hk, X_r3, k=30, metric="euclidean")
    assert np.array_equal(np.sort(est_fm_hk.medoid_indices_), np.sort(est_fk_hk.medoid_indices_))
    assert np.isclose(td_fm_hk, td_fk_hk, rtol=1e-10, atol=1e-10)
    assert est_fm_hk.result_.n_distance_evals == est_fk_hk.result_.n_distance_evals

    # BUG-S3-04c: Regime 3 Stage 5 (u > 64) on Arya 1-swap trap
    X_trap = oh.make_arya_1swap_trap(n=600, k=30, d=2, seed=4172)
    res_fm_trap = fm_env.root_pkg.high_k_medoids(
        X_trap, k=30, metric="euclidean", random_state=4172
    )
    res_fk_trap = fk_env.root_pkg.high_k_medoids(
        X_trap, k=30, metric="euclidean", random_state=4172
    )
    td_fm_trap = fm_verify_medoid_result(res_fm_trap, X_trap, k=30, metric="euclidean")
    td_fk_trap = fm_verify_medoid_result(res_fk_trap, X_trap, k=30, metric="euclidean")
    assert np.array_equal(np.sort(res_fm_trap.medoid_indices), np.sort(res_fk_trap.medoid_indices))
    assert np.isclose(td_fm_trap, td_fk_trap, rtol=1e-10, atol=1e-10)
    assert res_fm_trap.n_distance_evals == res_fk_trap.n_distance_evals


# ---------------------------------------------------------------------------
# 3. Pairwise Precision x Device x Metric & Certified Regime 2 Duality Matrices
# ---------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.cuda
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "cosine"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("precision_mode", ["auto", "f64"])
def test_t3_18_precision_auto_vs_f64_across_metrics_and_cuda(
    fm_env,
    fm_session_warmup,
    fm_cuda_available: bool,
    fm_verify_estimator_fit,
    metric: str,
    device: str,
    precision_mode: str,
):
    """Pairwise (metric x device x precision_mode) Higham error bounds and valid fits."""
    assert fm_session_warmup
    if device == "cuda":
        assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"

    if metric == "cosine":
        X = oh.make_tfidf_svd_with_zeros(n=1200, d=128, n_topics=8, n_zero=10, seed=4180)
    else:
        X, _ = oh.make_offset_data(n=1200, k=8, d=128, offset=1e4, seed=4180)

    cfg = fm_env.RegimeConfig(
        regime1_max_n=800,
        regime1_high_d_max_n=800,
        regime1_high_d_threshold=32,
    )
    backend = "cuda" if device == "cuda" else "rust"
    abl = fm_env.AblationConfig(precision_mode=precision_mode)
    est = fm_env.FastMedoid(
        n_clusters=8,
        metric=metric,
        device=device,
        backend=backend,
        config=cfg,
        ablation=abl,
        random_state=4180,
    ).fit(X)
    assert est.backend_used_ == backend

    tol_rtol = 1e-6 if precision_mode == "f64" and device == "cpu" else 1e-4
    tol_atol = 1e-5 if precision_mode == "f64" and device == "cpu" else 1e-2
    td = fm_verify_estimator_fit(est, X, k=8, metric=metric, rtol=tol_rtol, atol=tol_atol)

    est_ref = fm_env.FastMedoid(
        n_clusters=8,
        metric=metric,
        device="cpu",
        backend="rust",
        config=cfg,
        ablation=fm_env.AblationConfig(precision_mode="f64"),
        random_state=4180,
    ).fit(X)
    td_ref = fm_verify_estimator_fit(est_ref, X, k=8, metric=metric)
    assert abs(td - td_ref) <= 0.02 * td_ref + 1e-2


@pytest.mark.tier3
@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "sqeuclidean", "cosine"])
@pytest.mark.parametrize("certified", [False, True])
def test_t3_19_certified_regime2_vs_ilp_and_lp_oracle(
    fm_env, fm_session_warmup, fm_verify_estimator_fit, metric: str, certified: bool
):
    """Pairwise (metric x certified) checking Regime 2 diagnostics and HiGHS LP/ILP duality invariants."""
    assert fm_session_warmup
    X, _ = oh.make_gaussian_blobs(n=160, k=4, d=40, spread=0.5, separation=7.0, seed=4190)
    D = oh.oracle_pairwise_distances(X, metric=metric)
    lp_lb = oh.oracle_lp_lower_bound(D, k=4)
    _, ilp_td = oh.oracle_exact_ilp(D, k=4)

    cfg = fm_env.RegimeConfig(
        regime1_max_n=100,
        regime1_high_d_max_n=100,
        regime1_high_d_threshold=16,
        dual_bridge_max_m=64,
        dual_bridge_full_x_max_ops=500,
        bipartite_full_x_max_ops=500,
        certified=certified,
    )
    est = fm_env.FastMedoid(
        n_clusters=4,
        metric=metric,
        method="coreset",
        backend="rust",
        config=cfg,
        certified=certified,
        random_state=4190,
    ).fit(X)
    td = fm_verify_estimator_fit(est, X, k=4, metric=metric)
    diag = est.result_.diagnostics

    for req_key in (
        "certified_requested",
        "is_certified_coreset",
        "guarantee_tier",
        "budget_bounded",
        "coreset_sample_bound_m",
        "bipartite_full_x_executed",
        "dual_full_x_executed",
    ):
        assert req_key in diag, f"Missing Regime 2 R3 diagnostic field {req_key!r}: {diag}"

    assert lp_lb <= ilp_td + 1e-6 <= td + 1e-6

    if certified:
        assert diag["certified_requested"] is True
        assert diag["guarantee_tier"] == "certified"
        assert diag["budget_bounded"] is False
        assert diag["bipartite_full_x_executed"] is True
        assert diag["dual_full_x_executed"] is True
        assert diag["certificate_pool"] == "X"
        assert int(diag["coreset_size"]) >= int(diag["coreset_sample_bound_m"]) or int(diag["coreset_size"]) == len(X)
        dual_lb = float(diag["dual_lower_bound"])
        assert np.isfinite(dual_lb)
        assert dual_lb <= ilp_td + 1e-5
        assert dual_lb <= td + 1e-6
        assert np.isclose(float(diag["duality_gap"]), max(0.0, td - dual_lb), rtol=1e-6, atol=1e-6)
        assert td <= 1.05 * ilp_td + 1e-4
    else:
        assert diag["certified_requested"] is False
        assert diag["guarantee_tier"] == "budget_bounded"
        assert diag["budget_bounded"] is True
        if "dual_lower_bound" in diag and diag["dual_lower_bound"] is not None:
            assert float(diag["dual_lower_bound"]) <= td + 1e-6
