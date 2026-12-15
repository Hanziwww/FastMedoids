# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 4 E2E asymptotic scaling and isolated-subprocess RSS memory tests.

Covers Section 1 & Section 2 memory/complexity regressions via isolated child
Python subprocesses (`psutil.Process().memory_info().rss`) so Rust heap
allocations are measured directly without `tracemalloc` blind spots or
cross-test RSS contamination.

Invariant: NEVER import `fast_kmedoids`, `fastmedoid`, or `torch` at module
top-level; all solver execution occurs inside child processes or lazy helpers.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import oracle_utils as ou


_SENTINEL = "__PROBE_JSON__:"


def _run_probe(
    body: str,
    repo_root: Path,
    timeout: int = 180,
) -> dict[str, Any]:
    """Run an isolated Python subprocess that warms up Rust/Rayon, measures delta RSS & wall time."""
    wrapper = textwrap.dedent(
        f"""\
        import gc
        import json
        import os
        import sys
        import threading
        import time
        import numpy as np
        import psutil

        sys.path.insert(0, {str(repo_root)!r})
        import fastmedoid as fm
        import fast_kmedoids as fk

        # Warm up Rayon threadpool and Rust PyO3 extension before baseline RSS
        _warm_X = np.random.default_rng(0).normal(size=(64, 4)).astype(np.float64)
        _ = fm.FastMedoid(n_clusters=3, metric="euclidean", backend="rust", random_state=0).fit(_warm_X)
        del _warm_X
        gc.collect()

        _proc = psutil.Process(os.getpid())

        def _measure_solve(fn):
            gc.collect()
            rss_before = _proc.memory_info().rss
            peak_rss = [rss_before]
            stop_evt = threading.Event()

            def _poll():
                while not stop_evt.is_set():
                    cur = _proc.memory_info().rss
                    if cur > peak_rss[0]:
                        peak_rss[0] = cur
                    stop_evt.wait(0.002)

            t = threading.Thread(target=_poll, daemon=True)
            t.start()
            t0 = time.perf_counter()
            try:
                out = fn()
            finally:
                dt = time.perf_counter() - t0
                stop_evt.set()
                t.join(timeout=2.0)
            mi_after = _proc.memory_info()
            rss_after = mi_after.rss
            peak_wset = getattr(mi_after, "peak_wset", None)
            peak_val = max(peak_rss[0], rss_after, peak_wset or 0)
            peak_delta_mb = max(0.0, (peak_val - rss_before) / (1024.0 * 1024.0))
            return out, float(dt), float(peak_delta_mb)

{textwrap.indent(textwrap.dedent(body), "        ")}
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", wrapper],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess probe failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_SENTINEL):
            return json.loads(line[len(_SENTINEL) :])
    raise AssertionError(f"Missing {_SENTINEL} in stdout:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


# ---------------------------------------------------------------------------
# BUG-S1-01a/b: TriShell Mode B & Mode A !use_full_lb (33*k*n > 256 MiB)
# ---------------------------------------------------------------------------


@pytest.mark.tier4
@pytest.mark.slow
def test_s1_01_trishell_mode_a_and_b_low_ram_scaling_and_rss(repo_root: Path):
    def _run_ref(n: int, k: int, solve_expr: str) -> dict[str, Any]:
        return _run_probe(
            f"""
            rng = np.random.default_rng(101)
            d = 8
            centers = rng.normal(0.0, 25.0, size=({k}, d))
            lbl = np.arange({n}) % {k}
            rng.shuffle(lbl)
            X = centers[lbl] + rng.normal(0.0, 0.25, size=({n}, d))
            # Non-optimal random initial medoids so TriShell performs real swap sweeps
            init_meds = np.sort(rng.choice({n}, size={k}, replace=False)).astype(np.int64)

            def _solve():
                return {solve_expr}

            res, dt, peak_mb = _measure_solve(_solve)
            print({_SENTINEL!r} + json.dumps({{
                "elapsed_sec": dt,
                "peak_delta_mb": peak_mb,
                "td": float(res.total_deviation),
                "evals": int(res.n_distance_evals),
                "n_unique": int(len(np.unique(res.medoid_indices))),
                "medoids": res.medoid_indices.tolist(),
                "n_iter": int(res.n_iter),
                "converged": bool(res.converged),
            }}))
            """,
            repo_root,
        )

    def _run_mode(n: int, k: int, eager_fallback: bool) -> dict[str, Any]:
        return _run_ref(
            n,
            k,
            f"fm.trishell_fast_pam1("
            f"X, k={k}, metric='euclidean', init=init_meds, "
            f"max_iter=5, eager_fallback={eager_fallback}, random_state=101)",
        )

    # n=50_000, k=200 -> 33*k*n = 330 MB > 256 MiB (!use_full_lb); 8nk = 80 MB vs unfixed 170 MB
    # n=50_000, k=600 -> 33*k*n = 990 MB > 256 MiB (3x k => <5.5x linear vs ~9x quadratic)
    b_200 = _run_mode(50_000, 200, eager_fallback=False)
    b_600 = _run_mode(50_000, 600, eager_fallback=False)
    a_200 = _run_mode(50_000, 200, eager_fallback=True)
    fp1_200 = _run_ref(
        50_000,
        200,
        "fm.fast_pam1("
        "X, k=200, metric='euclidean', init=init_meds, "
        "use_trishell=False, max_iter=5, random_state=101)",
    )
    bfp_200 = _run_ref(
        50_000,
        200,
        "fm.batched_faster_pam("
        "X, k=200, metric='euclidean', init=init_meds, "
        "max_iter=5, random_state=101)",
    )

    assert b_200["n_unique"] == 200
    assert b_600["n_unique"] == 600
    assert a_200["n_unique"] == 200

    # Same-algorithm parity & convergence:
    # Mode B (TriShell-FastPAM1) matches unpruned FastPAM1 bit-exact at max_iter=5
    assert b_200["medoids"] == fp1_200["medoids"]
    assert math.isclose(b_200["td"], fp1_200["td"], rel_tol=1e-10, abs_tol=1e-10)
    # Mode A (TriShell-FasterPAM) converges, beats 5 single swaps, and matches Batched-FasterPAM
    assert a_200["converged"] is True
    assert a_200["td"] < b_200["td"]
    assert math.isclose(a_200["td"], bfp_200["td"], rel_tol=1e-10, abs_tol=1e-10)

    # Delta RSS strictly below unfixed 8nk + 9nk = 170 MB
    assert b_200["peak_delta_mb"] < 120.0, f"Mode B RSS blowup: {b_200['peak_delta_mb']:.1f} MB"
    assert a_200["peak_delta_mb"] < 120.0, f"Mode A RSS blowup: {a_200['peak_delta_mb']:.1f} MB"

    # Sub-quadratic wall-clock growth from k=200 to k=600 (3x k; O(k^2) bug grows ~9x)
    time_ratio = b_600["elapsed_sec"] / max(0.05, b_200["elapsed_sec"])
    assert time_ratio < 5.5, (
        f"Mode B time ratio k=200->600 too high: {time_ratio:.2f}x "
        f"(t_200={b_200['elapsed_sec']:.3f}s, t_600={b_600['elapsed_sec']:.3f}s)"
    )


# ---------------------------------------------------------------------------
# BUG-S1-03: CV-Bandit++ streaming t=0 pre-prune avoids 33*(n-k)*k (~264 MB)
# ---------------------------------------------------------------------------


@pytest.mark.tier4
@pytest.mark.slow
def test_s1_03_cv_bandit_streaming_t0_preprune_rss(repo_root: Path):
    res = _run_probe(
        f"""
        rng = np.random.default_rng(103)
        n, k, d = 40_000, 200, 8
        centers = rng.normal(0.0, 40.0, size=(k, d))
        lbl = np.arange(n) % k
        X = (centers[lbl] + rng.normal(0.0, 0.1, size=(n, d))).astype(np.float64)
        init_meds = np.arange(k, dtype=np.int64)
        # Compute initial TD via chunks
        init_td = 0.0
        for s in range(0, n, 4096):
            e = min(n, s + 4096)
            diff = X[s:e, None, :] - X[init_meds][None, :, :]
            init_td += float(np.sum(np.min(np.linalg.norm(diff, axis=2), axis=1)))

        def _solve():
            return fm.cv_bandit_swap(
                X,
                init_meds,
                metric="euclidean",
                delta=1e-3,
                max_iters=3,
                rng=103,
            )

        out, dt, peak_mb = _measure_solve(_solve)
        print({_SENTINEL!r} + json.dumps({{
            "elapsed_sec": dt,
            "peak_delta_mb": peak_mb,
            "init_td": init_td,
            "td": float(out.total_deviation),
            "n_unique": int(len(np.unique(out.medoid_indices))),
        }}))
        """,
        repo_root,
    )
    assert res["n_unique"] == 200
    assert res["td"] <= res["init_td"] + 1e-6
    # 33 * (40_000 - 200) * 200 ≈ 262.7 MB if eagerly allocated before t=0 pre-prune
    assert res["peak_delta_mb"] < 160.0, (
        f"CV-Bandit++ peak delta RSS {res['peak_delta_mb']:.1f} MB >= 160 MB (eager O(nk) alloc)"
    )


# ---------------------------------------------------------------------------
# BUG-S1-04a/b: FeatureTiled p_slots_all & direct_hi at tol=0.0
# ---------------------------------------------------------------------------


@pytest.mark.tier4
@pytest.mark.slow
def test_s1_04_feature_tiled_p_slots_and_direct_hi_tol_zero(repo_root: Path):
    # BUG-S1-04a: batched_faster_pam(batch_size=4000) on FeatureTiled (unfixed p_slots_all > 100 MB)
    res_a = _run_probe(
        f"""
        rng = np.random.default_rng(104)
        X = rng.normal(0.0, 2.0, size=(8_000, 16))
        cfg = fm.RegimeConfig(
            batch_size=4000,
            max_iter=2,
            ram_fraction=1e-9,
            use_trishell=False,
        )

        def _solve():
            return fm.FastMedoid(
                n_clusters=100,
                metric="euclidean",
                method="batched_faster_pam",
                backend="rust",
                config=cfg,
                random_state=104,
            ).fit(X)

        est, dt, peak_mb = _measure_solve(_solve)
        print({_SENTINEL!r} + json.dumps({{
            "elapsed_sec": dt,
            "peak_delta_mb": peak_mb,
            "td": float(est.inertia_),
            "n_unique": int(len(np.unique(est.medoid_indices_))),
        }}))
        """,
        repo_root,
    )
    assert res_a["n_unique"] == 100
    assert np.isfinite(res_a["td"]) and res_a["td"] > 0.0
    assert res_a["peak_delta_mb"] < 50.0, f"FeatureTiled p_slots_all RSS spike: {res_a['peak_delta_mb']:.1f} MB"

    # BUG-S1-04b: FeatureTiled tol=0.0 runtime ratio k=5 vs k=80 on n=2500, d=16
    def _run_tol0(k: int) -> dict[str, Any]:
        return _run_probe(
            f"""
            rng = np.random.default_rng(1040)
            X = (1e5 + rng.normal(0.0, 2.0, size=(2_500, 16))).astype(np.float64)
            cfg = fm.RegimeConfig(
                tol=0.0,
                max_iter=2,
                ram_fraction=1e-9,
                use_trishell=False,
            )

            def _solve():
                return fm.FastMedoid(
                    n_clusters={k},
                    metric="euclidean",
                    method="batched_faster_pam",
                    backend="rust",
                    config=cfg,
                    random_state=104,
                ).fit(X)

            est, dt, peak_mb = _measure_solve(_solve)
            print({_SENTINEL!r} + json.dumps({{
                "elapsed_sec": dt,
                "peak_delta_mb": peak_mb,
                "td": float(est.inertia_),
                "n_unique": int(len(np.unique(est.medoid_indices_))),
            }}))
            """,
            repo_root,
        )

    r_k5 = _run_tol0(5)
    r_k80 = _run_tol0(80)
    assert r_k5["n_unique"] == 5 and r_k80["n_unique"] == 80
    ratio = r_k80["elapsed_sec"] / max(0.005, r_k5["elapsed_sec"])
    assert ratio < 4.0, (
        f"FeatureTiled tol=0.0 k=5->80 ratio {ratio:.2f}x >= 4.0x (Classic PAM O(k) direct_hi fallback)"
    )


# ---------------------------------------------------------------------------
# BUG-S1-05a/b/c/d/e & BUG-S1-06: Regime 3 Near-Linear Scaling & Safeguards
# ---------------------------------------------------------------------------


@pytest.mark.tier4
@pytest.mark.slow
def test_s1_05_and_s1_06_regime3_near_linear_caterpillar_knn_and_selective_snap(repo_root: Path):
    # 1. Near-linear scaling n=2000 (k=45) -> n=8000 (k=90), d=8
    def _run_r3(n: int) -> dict[str, Any]:
        k = math.ceil(math.sqrt(n))
        return _run_probe(
            f"""
            rng = np.random.default_rng(105)
            centers = rng.normal(0.0, 15.0, size=({k}, 8))
            lbl = np.arange({n}) % {k}
            X = (centers[lbl] + rng.normal(0.0, 0.3, size=({n}, 8))).astype(np.float64)

            def _solve():
                return fm.FastMedoid(
                    n_clusters={k},
                    metric="euclidean",
                    method="high_k",
                    backend="rust",
                    random_state=105,
                ).fit(X)

            est, dt, peak_mb = _measure_solve(_solve)
            print({_SENTINEL!r} + json.dumps({{
                "elapsed_sec": dt,
                "peak_delta_mb": peak_mb,
                "td": float(est.inertia_),
                "n_unique": int(len(np.unique(est.medoid_indices_))),
                "regime_used": est.result_.regime_used,
            }}))
            """,
            repo_root,
        )

    r_2k = _run_r3(2000)
    r_8k = _run_r3(8000)
    assert r_2k["n_unique"] == math.ceil(math.sqrt(2000))
    assert r_8k["n_unique"] == math.ceil(math.sqrt(8000))
    r3_ratio = r_8k["elapsed_sec"] / max(0.01, r_2k["elapsed_sec"])
    assert r3_ratio < 7.0, f"Regime 3 n=2000->8000 ratio {r3_ratio:.2f}x >= 7.0x"

    # 2. Caterpillar skewed dataset (n=1500, k=60)
    res_cat = _run_probe(
        f"""
        rng = np.random.default_rng(1052)
        n, k, d = 1500, 60, 4
        # Exponentially stretched chain / caterpillar inducing unbalanced greedy splits
        t = np.zeros(n, dtype=np.float64)
        for i in range(n):
            t[i] = float(i) + (1000.0 * (1.03 ** min(i, 120)) if i % 25 == 0 else 0.0)
        X = np.zeros((n, d), dtype=np.float64)
        X[:, 0] = t
        X[:, 1:] = rng.normal(0.0, 0.1, size=(n, d - 1))

        def _solve():
            return fm.FastMedoid(
                n_clusters=k,
                metric="euclidean",
                method="high_k",
                backend="rust",
                random_state=1052,
            ).fit(X)

        est, dt, peak_mb = _measure_solve(_solve)
        print({_SENTINEL!r} + json.dumps({{
            "elapsed_sec": dt,
            "peak_delta_mb": peak_mb,
            "td": float(est.inertia_),
            "n_unique": int(len(np.unique(est.medoid_indices_))),
        }}))
        """,
        repo_root,
    )
    assert res_cat["n_unique"] == 60
    assert res_cat["elapsed_sec"] < 20.0, f"Caterpillar n=1500,k=60 too slow: {res_cat['elapsed_sec']:.2f}s"

    # 3. High k > 2048 (n=11_000, d=8): k=2500 -> k=10_000 (4x k; o(k^2) < 6.5x vs 16x for O(k^2))
    def _run_hk(k_val: int) -> dict[str, Any]:
        return _run_probe(
            f"""
            rng = np.random.default_rng(1053)
            X = rng.normal(0.0, 10.0, size=(11_000, 8))

            def _solve():
                return fm.high_k_medoids(X, k={k_val}, metric="euclidean", random_state=1053)

            out, dt, peak_mb = _measure_solve(_solve)
            print({_SENTINEL!r} + json.dumps({{
                "elapsed_sec": dt,
                "peak_delta_mb": peak_mb,
                "td": float(out.total_deviation),
                "n_unique": int(len(np.unique(out.medoid_indices))),
            }}))
            """,
            repo_root,
        )

    hk_2500 = _run_hk(2500)
    hk_10000 = _run_hk(10_000)
    assert hk_2500["n_unique"] == 2500
    assert hk_10000["n_unique"] == 10_000
    hk_ratio = hk_10000["elapsed_sec"] / max(0.05, hk_2500["elapsed_sec"])
    assert hk_ratio < 6.5, (
        f"k=2500->10_000 high_k_medoids scaling ratio {hk_ratio:.2f}x >= 6.5x "
        f"(t_2500={hk_2500['elapsed_sec']:.2f}s, t_10000={hk_10000['elapsed_sec']:.2f}s)"
    )

    # 4. max_esc <= 8 & selective large_slots snap (n=5000, k=30 with 1 cluster > 4096)
    res_snap = _run_probe(
        f"""
        rng = np.random.default_rng(1056)
        # 1 giant cluster of 4400 points + 29 small clusters of ~20 points each
        big = rng.normal(0.0, 0.3, size=(4400, 8))
        smalls = []
        for c in range(29):
            ctr = np.zeros(8, dtype=np.float64)
            ctr[0] = 50.0 + 10.0 * (c + 1)
            smalls.append(ctr + rng.normal(0.0, 0.1, size=(20, 8)))
        rem = rng.normal(0.0, 0.3, size=(20, 8))
        X = np.vstack([big] + smalls + [rem]).astype(np.float64)
        assert X.shape == (5000, 8)

        def _solve():
            return fm.FastMedoid(
                n_clusters=30,
                metric="euclidean",
                method="high_k",
                backend="rust",
                random_state=1056,
            ).fit(X)

        est, dt, peak_mb = _measure_solve(_solve)
        diag = est.result_.diagnostics or {{}}
        print({_SENTINEL!r} + json.dumps({{
            "elapsed_sec": dt,
            "peak_delta_mb": peak_mb,
            "td": float(est.inertia_),
            "n_unique": int(len(np.unique(est.medoid_indices_))),
            "split_merge_teleports": diag.get("split_merge_teleports"),
        }}))
        """,
        repo_root,
    )
    assert res_snap["n_unique"] == 30
    assert res_snap["elapsed_sec"] < 15.0
    teleports = res_snap["split_merge_teleports"]
    assert teleports is not None, f"Missing split_merge_teleports in Regime 3 diagnostics: {res_snap}"
    assert int(teleports) <= 8


# ---------------------------------------------------------------------------
# BUG-S1-07 / R5: High-d (d=128, 1024) Regime 2 CPU & CUDA
# ---------------------------------------------------------------------------


@pytest.mark.tier4
@pytest.mark.slow
def test_s1_07_high_d_regime2_cpu_auto_faster_than_f64(repo_root: Path):
    def _run_r2(n: int, k: int, d: int, pmode: str) -> dict[str, Any]:
        return _run_probe(
            f"""
            rng = np.random.default_rng(107)
            centers = rng.normal(0.0, 4.0, size=({k}, {d}))
            lbl = np.arange({n}) % {k}
            X = (centers[lbl] + rng.normal(0.0, 0.5, size=({n}, {d}))).astype(np.float64)
            cfg = fm.RegimeConfig(regime1_max_n=2000, regime1_high_d_max_n=2000)
            abl = fm.AblationConfig(precision_mode={pmode!r})

            def _solve():
                return fm.FastMedoid(
                    n_clusters={k},
                    metric="euclidean",
                    method="auto",
                    device="cpu",
                    backend="rust",
                    config=cfg,
                    ablation=abl,
                    random_state=107,
                ).fit(X)

            _ = _solve()
            dts = []
            est = None
            peak_mb = 0.0
            for _ in range(3):
                est, dt, p_mb = _measure_solve(_solve)
                dts.append(dt)
                peak_mb = max(peak_mb, p_mb)
            dts.sort()
            print({_SENTINEL!r} + json.dumps({{
                "elapsed_sec": dts[1],
                "elapsed_trials": dts,
                "peak_delta_mb": peak_mb,
                "td": float(est.inertia_),
                "n_unique": int(len(np.unique(est.medoid_indices_))),
                "regime_used": est.result_.regime_used,
            }}))
            """,
            repo_root,
        )

    r_auto_128 = _run_r2(25000, 10, 128, "auto")
    r_f64_128 = _run_r2(25000, 10, 128, "f64")
    assert r_auto_128["n_unique"] == 10 and r_f64_128["n_unique"] == 10
    assert r_auto_128["elapsed_sec"] < r_f64_128["elapsed_sec"] * 1.05
    rel_diff = abs(r_auto_128["td"] - r_f64_128["td"]) / max(1.0, r_f64_128["td"])
    assert rel_diff <= 1e-2

    r_auto_1024 = _run_r2(12000, 8, 1024, "auto")
    r_f64_1024 = _run_r2(12000, 8, 1024, "f64")
    assert r_auto_1024["n_unique"] == 8 and r_f64_1024["n_unique"] == 8
    assert r_auto_1024["elapsed_sec"] < r_f64_1024["elapsed_sec"] * 1.05
    rel_diff_1024 = abs(r_auto_1024["td"] - r_f64_1024["td"]) / max(1.0, r_f64_1024["td"])
    assert rel_diff_1024 <= 1e-2


@pytest.mark.tier4
@pytest.mark.slow
@pytest.mark.cuda
def test_s1_07_high_d_regime2_cuda_speedup_and_parity(repo_root: Path, cuda_available: bool):
    if not cuda_available:
        pytest.skip("CUDA device not available")

    def _run_dev(device: str, backend: str) -> dict[str, Any]:
        return _run_probe(
            f"""
            rng = np.random.default_rng(1079)
            n, k, d = 8000, 10, 256
            centers = rng.normal(0.0, 4.0, size=(k, d))
            lbl = np.arange(n) % k
            X = (centers[lbl] + rng.normal(0.0, 0.5, size=(n, d))).astype(np.float64)
            cfg = fm.RegimeConfig(regime1_max_n=2000, regime1_high_d_max_n=2000)
            if {device!r} == "cuda":
                _cu_warm = rng.normal(0.0, 1.0, size=(64, 64)).astype(np.float64)
                _ = fm.FastMedoid(n_clusters=3, metric="euclidean", device="cuda", backend="cuda", random_state=0).fit(_cu_warm)
                del _cu_warm
                gc.collect()

            def _solve():
                return fm.FastMedoid(
                    n_clusters=k,
                    metric="euclidean",
                    method="auto",
                    device={device!r},
                    backend={backend!r},
                    config=cfg,
                    random_state=1079,
                ).fit(X)

            est, dt, peak_mb = _measure_solve(_solve)
            print({_SENTINEL!r} + json.dumps({{
                "elapsed_sec": dt,
                "peak_delta_mb": peak_mb,
                "td": float(est.inertia_),
                "n_unique": int(len(np.unique(est.medoid_indices_))),
            }}))
            """,
            repo_root,
        )

    r_cpu = _run_dev("cpu", "rust")
    r_gpu = _run_dev("cuda", "cuda")
    assert r_cpu["n_unique"] == 10 and r_gpu["n_unique"] == 10
    rel_diff = abs(r_gpu["td"] - r_cpu["td"]) / max(1.0, r_cpu["td"])
    assert rel_diff <= 1e-2
    # No CUDA regression vs CPU on high-d Regime 2
    assert r_gpu["elapsed_sec"] <= r_cpu["elapsed_sec"] * 1.25


# ---------------------------------------------------------------------------
# Section 2 Memory & Asymptotic Fixes: BUG-S2-01, 02, 04, 05, 07a, 08a/b, 09
# ---------------------------------------------------------------------------


@pytest.mark.tier4
@pytest.mark.slow
def test_s2_01_f64_d128_rss_no_dead_l2_gemm_alloc(repo_root: Path):
    # n=24_000, d=128 -> 8nd = 24.58 MB (unfixed dead L2GemmContext = 49.15 MB+)
    res = _run_probe(
        f"""
        rng = np.random.default_rng(201)
        X = rng.normal(0.0, 1.0, size=(24_000, 128))
        cfg = fm.RegimeConfig(ram_fraction=1e-9, use_trishell=False, max_iter=2)
        abl = fm.AblationConfig(precision_mode="f64")

        def _solve():
            return fm.FastMedoid(
                n_clusters=5,
                metric="euclidean",
                method="batched_faster_pam",
                backend="rust",
                config=cfg,
                ablation=abl,
                random_state=201,
            ).fit(X)

        est, dt, peak_mb = _measure_solve(_solve)
        print({_SENTINEL!r} + json.dumps({{
            "elapsed_sec": dt,
            "peak_delta_mb": peak_mb,
            "n_unique": int(len(np.unique(est.medoid_indices_))),
        }}))
        """,
        repo_root,
    )
    assert res["n_unique"] == 5
    assert res["peak_delta_mb"] < 36.0, f"F64 d=128 RSS too high: {res['peak_delta_mb']:.1f} MB"


@pytest.mark.tier4
@pytest.mark.slow
def test_s2_02_weighted_choice_blocked_large_n_m(repo_root: Path):
    res = _run_probe(
        f"""
        rng = np.random.default_rng(202)
        X = rng.normal(0.0, 5.0, size=(100_000, 8)).astype(np.float64)
        w = (rng.pareto(1.8, size=100_000) + 0.5).astype(np.float64)

        def _solve():
            return fm.build_boosted_sensitivity_coreset(
                X,
                k=20,
                metric="euclidean",
                sample_weight=w,
                coreset_cap=10_000,
                rng=202,
            )

        cs, dt, peak_mb = _measure_solve(_solve)
        print({_SENTINEL!r} + json.dumps({{
            "elapsed_sec": dt,
            "peak_delta_mb": peak_mb,
            "m": int(len(cs.indices)),
            "total_sensitivity": float(cs.total_sensitivity),
        }}))
        """,
        repo_root,
    )
    assert 20 <= res["m"] <= 10_000
    assert np.isfinite(res["total_sensitivity"]) and res["total_sensitivity"] > 0.0
    assert res["elapsed_sec"] < 12.0, f"Coreset sampling n=100k, m=10k too slow: {res['elapsed_sec']:.2f}s"


@pytest.mark.tier4
@pytest.mark.slow
@pytest.mark.parametrize("metric", ["sqeuclidean", "cosine"])
def test_s2_04_k1_sqeuclidean_cosine_o_nd_scaling(repo_root: Path, metric: str):
    def _run_k1(n: int) -> dict[str, Any]:
        return _run_probe(
            f"""
            rng = np.random.default_rng(204)
            X = rng.normal(0.0, 2.0, size=({n}, 16)).astype(np.float64)
            if {metric!r} == "cosine":
                X[0] = 0.0

            def _solve():
                return fm.FastMedoid(
                    n_clusters=1,
                    metric={metric!r},
                    backend="rust",
                    random_state=204,
                ).fit(X)

            est, dt, peak_mb = _measure_solve(_solve)
            print({_SENTINEL!r} + json.dumps({{
                "elapsed_sec": dt,
                "peak_delta_mb": peak_mb,
                "medoid": int(est.medoid_indices_[0]),
                "td": float(est.inertia_),
            }}))
            """,
            repo_root,
        )

    r_5k = _run_k1(5_000)
    r_20k = _run_k1(20_000)
    assert r_20k["elapsed_sec"] < 2.0, f"k=1 {metric} n=20k too slow: {r_20k['elapsed_sec']:.2f}s"
    ratio = r_20k["elapsed_sec"] / max(0.002, r_5k["elapsed_sec"])
    assert ratio < 7.0, f"k=1 {metric} scaling n=5k->20k ratio {ratio:.2f}x >= 7.0x (O(n^2 d) bug)"

    # Exactness verification against oracle at n=400
    rng = np.random.default_rng(2040)
    X_small = rng.normal(0.0, 2.0, size=(400, 16)).astype(np.float64)
    if metric == "cosine":
        X_small[0] = 0.0
    D_small = ou.oracle_pairwise_distances(X_small, metric=metric)
    _, exact_td = ou.oracle_exact_1medoid(D_small)
    res_small = _run_probe(
        f"""
        rng = np.random.default_rng(2040)
        X = rng.normal(0.0, 2.0, size=(400, 16)).astype(np.float64)
        if {metric!r} == "cosine":
            X[0] = 0.0

        def _solve():
            return fm.FastMedoid(
                n_clusters=1,
                metric={metric!r},
                backend="rust",
                random_state=2040,
            ).fit(X)

        est, dt, peak_mb = _measure_solve(_solve)
        print({_SENTINEL!r} + json.dumps({{"td": float(est.inertia_)}}))
        """,
        repo_root,
    )
    assert np.isclose(res_small["td"], exact_td, rtol=1e-9, atol=1e-9)


@pytest.mark.tier4
@pytest.mark.slow
def test_s2_05_k_eq_n_minus_1_nonzero_diag_precomputed_o_n2(repo_root: Path):
    def _run_knm1(n: int) -> dict[str, Any]:
        return _run_probe(
            f"""
            rng = np.random.default_rng(205)
            D = rng.uniform(0.5, 10.0, size=({n}, {n})).astype(np.float64)
            np.fill_diagonal(D, rng.uniform(0.1, 1.0, size={n}))

            def _solve():
                return fm.FastMedoid(
                    n_clusters={n - 1},
                    metric="precomputed",
                    is_metric=False,
                    backend="rust",
                    random_state=205,
                ).fit(D)

            est, dt, peak_mb = _measure_solve(_solve)
            print({_SENTINEL!r} + json.dumps({{
                "elapsed_sec": dt,
                "td": float(est.inertia_),
                "n_unique": int(len(np.unique(est.medoid_indices_))),
            }}))
            """,
            repo_root,
        )

    r_200 = _run_knm1(200)
    r_400 = _run_knm1(400)
    assert r_200["n_unique"] == 199 and r_400["n_unique"] == 399
    assert r_400["elapsed_sec"] < 1.5, f"k=n-1 nonzero-diag n=400 too slow: {r_400['elapsed_sec']:.2f}s"
    ratio = r_400["elapsed_sec"] / max(0.002, r_200["elapsed_sec"])
    assert ratio < 6.5, f"k=n-1 nonzero-diag n=200->400 ratio {ratio:.2f}x >= 6.5x (O(n^3) bug)"


@pytest.mark.tier4
@pytest.mark.slow
def test_s2_07a_cosine_prep_8nd_rss(repo_root: Path):
    # n=30_000, d=128 -> 8*n*d = 30.72 MB (unfixed x_f64 + u64_data = 61.44 MB+)
    res = _run_probe(
        f"""
        rng = np.random.default_rng(207)
        X = rng.normal(0.0, 1.0, size=(30_000, 128))
        cfg = fm.RegimeConfig(ram_fraction=1e-9, use_trishell=False, max_iter=2)
        abl = fm.AblationConfig(precision_mode="f64")

        def _solve():
            return fm.FastMedoid(
                n_clusters=10,
                metric="cosine",
                method="batched_faster_pam",
                backend="rust",
                config=cfg,
                ablation=abl,
                random_state=207,
            ).fit(X)

        est, dt, peak_mb = _measure_solve(_solve)
        print({_SENTINEL!r} + json.dumps({{
            "elapsed_sec": dt,
            "peak_delta_mb": peak_mb,
            "n_unique": int(len(np.unique(est.medoid_indices_))),
        }}))
        """,
        repo_root,
    )
    assert res["n_unique"] == 10
    assert res["peak_delta_mb"] < 45.0, f"CosinePrep RSS spike: {res['peak_delta_mb']:.1f} MB"


@pytest.mark.tier4
@pytest.mark.slow
@pytest.mark.parametrize("method_name", ["classic_pam", "park_jun"])
def test_s2_08_classic_pam_and_park_jun_feature_tiled_bounded_rss(
    repo_root: Path, method_name: str
):
    # n=2500 -> full n x n matrix is 50 MB; FeatureTiled bounds RSS below O(n^2)
    res = _run_probe(
        f"""
        rng = np.random.default_rng(208)
        X = rng.normal(0.0, 2.0, size=(2500, 8))
        cfg = fm.RegimeConfig(ram_fraction=1e-9, max_iter=5)

        def _solve():
            if {method_name!r} == "park_jun":
                if "park_jun" in getattr(fm._compat, "VALID_METHODS", ()):
                    return fm.FastMedoid(
                        n_clusters=5,
                        metric="euclidean",
                        method="park_jun",
                        backend="rust",
                        config=cfg,
                        random_state=208,
                    ).fit(X).result_
                raw = fm._fastmedoid_rs.solve(
                    X,
                    5,
                    metric="euclidean",
                    method="park_jun",
                    config=cfg,
                    seed=208,
                )
                return fm._compat.rust_tuple_to_medoid_result(raw)
            return fm.FastMedoid(
                n_clusters=5,
                metric="euclidean",
                method="classic_pam",
                backend="rust",
                config=cfg,
                random_state=208,
            ).fit(X).result_

        out, dt, peak_mb = _measure_solve(_solve)
        print({_SENTINEL!r} + json.dumps({{
            "elapsed_sec": dt,
            "peak_delta_mb": peak_mb,
            "n_unique": int(len(np.unique(out.medoid_indices))),
            "td": float(out.total_deviation),
        }}))
        """,
        repo_root,
    )
    assert res["n_unique"] == 5
    assert np.isfinite(res["td"]) and res["td"] > 0.0
    assert res["peak_delta_mb"] < 25.0, f"{method_name} RSS spike: {res['peak_delta_mb']:.1f} MB"


@pytest.mark.tier4
@pytest.mark.slow
def test_s2_09_f32_gemm_materialization_bounded_rss(repo_root: Path):
    # n=3000, d=128 with +1e5 DC offset -> materialized d_t is 8*n^2 = 72 MB; 28*n^2 spike would be 252 MB
    res = _run_probe(
        f"""
        rng = np.random.default_rng(209)
        X = rng.normal(0.0, 2.0, size=(3000, 128))
        X += 1e5
        cfg = fm.RegimeConfig(ram_fraction=0.8, use_trishell=False, max_iter=3)
        abl = fm.AblationConfig(precision_mode="auto")

        def _solve():
            return fm.FastMedoid(
                n_clusters=8,
                metric="euclidean",
                method="faster_pam",
                device="cpu",
                backend="rust",
                config=cfg,
                ablation=abl,
                random_state=209,
            ).fit(X)

        est, dt, peak_mb = _measure_solve(_solve)
        print({_SENTINEL!r} + json.dumps({{
            "elapsed_sec": dt,
            "peak_delta_mb": peak_mb,
            "n_unique": int(len(np.unique(est.medoid_indices_))),
            "td": float(est.inertia_),
        }}))
        """,
        repo_root,
    )
    assert res["n_unique"] == 8
    assert np.isfinite(res["td"]) and res["td"] > 0.0
    assert res["peak_delta_mb"] < 115.0, (
        f"f32 GEMM materialization transient RSS spike: {res['peak_delta_mb']:.1f} MB (expected ~72 MB, not 252 MB)"
    )
