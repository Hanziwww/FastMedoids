# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive M2 parity, numerical safety, TriShell, and CPU speedup tests for `fastmedoid._fastmedoid_rs`."""

from __future__ import annotations

import time

import numpy as np
import pytest

import fast_kmedoids
import fastmedoid
from fast_kmedoids import GeoBanditMedoids
from fast_kmedoids.metrics import FEATURE_METRICS, VALID_METRICS
from fastmedoid import (
    AblationConfig,
    FastMedoid,
    RegimeConfig,
    _v2_legacy,
    has_rust_extension,
    rust_solver_available,
)

pytestmark = pytest.mark.skipif(
    not (has_rust_extension() and rust_solver_available()),
    reason="Compiled _fastmedoid_rs solver required for M2 tests",
)


def _make_blobs(n: int, k: int, d: int, sep: float = 6.0, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, sep, size=(k, d))
    assign = np.arange(n) % k
    X = centers[assign] + rng.normal(0.0, 0.5, size=(n, d))
    return X[rng.permutation(n)].astype(np.float64)


def _eval_td(X_or_D: np.ndarray, meds: np.ndarray, metric: str, w: np.ndarray | None = None) -> float:
    if metric == "precomputed":
        d1 = np.min(X_or_D[:, meds], axis=1)
    else:
        D_sub = fast_kmedoids.tiled_pairwise_distances(
            X_or_D, X_or_D[meds], metric=metric, device="cpu", dtype=np.float64
        )
        d1 = np.min(D_sub, axis=1)
    if w is None:
        return float(np.sum(d1))
    return float(np.dot(w, d1))


def _best_1swap_delta(
    X_or_D: np.ndarray,
    meds: np.ndarray,
    metric: str,
    w: np.ndarray | None = None,
) -> float:
    n = X_or_D.shape[0]
    if metric == "precomputed":
        D = X_or_D
    else:
        D = fast_kmedoids.tiled_pairwise_distances(
            X_or_D, X_or_D, metric=metric, device="cpu", dtype=np.float64
        )
    w64 = np.ones(n, dtype=np.float64) if w is None else w
    d_m = D[:, meds]
    cur_d1 = np.min(d_m, axis=1)
    cur_td = float(np.dot(w64, cur_d1))
    is_m = np.zeros(n, dtype=bool)
    is_m[meds] = True
    best_delta = 0.0
    for slot in range(len(meds)):
        for cand in np.where(~is_m)[0]:
            trial = meds.copy()
            trial[slot] = cand
            td_new = float(np.dot(w64, np.min(D[:, trial], axis=1)))
            delta = td_new - cur_td
            if delta < best_delta:
                best_delta = delta
    return best_delta


# ---------------------------------------------------------------------------
# 1. Regime 0, trimed_1medoid, and exact deduplication
# ---------------------------------------------------------------------------


def test_m2_regime0_boundaries_and_trimed_1medoid() -> None:
    rs = fastmedoid._fastmedoid_rs
    X = _make_blobs(n=75, k=4, d=5, seed=11)

    for is_m in (None, False):
        for k_edge in (1, 74, 75):
            est = FastMedoid(
                n_clusters=k_edge, metric="euclidean", is_metric=is_m, backend="rust", random_state=11
            ).fit(X)
            ref = GeoBanditMedoids(
                n_clusters=k_edge, metric="euclidean", is_metric=is_m, random_state=11
            ).fit(X)
            assert est.backend_used_ == "rust"
            assert est.result_.regime_used == ref.result_.regime_used
            assert np.array_equal(est.medoid_indices_, ref.medoid_indices_)
            assert est.inertia_ == pytest.approx(ref.inertia_, rel=1e-12, abs=1e-12)

    # trimed_1medoid across A1 metrics & Chebyshev B&B (n > 512)
    for metric in ("euclidean", "manhattan", "chebyshev"):
        idx_rs, cost_rs = rs.trimed_1medoid(X, metric=metric, is_metric=True)
        idx_py, cost_py = fast_kmedoids.trimed_1medoid(X, metric=metric, is_metric=True)
        assert idx_rs == idx_py
        assert cost_rs == pytest.approx(cost_py, rel=1e-12, abs=1e-12)

    X_cheb = _make_blobs(n=560, k=3, d=12, seed=29)
    idx_c_rs, cost_c_rs = rs.trimed_1medoid(X_cheb, metric="chebyshev", is_metric=True)
    idx_c_py, cost_c_py = fast_kmedoids.trimed_1medoid(X_cheb, metric="chebyshev", is_metric=True)
    assert idx_c_rs == idx_c_py
    assert cost_c_rs == pytest.approx(cost_c_py, rel=1e-12, abs=1e-12)

    # Reject non-metric / is_metric=False in trimed_1medoid
    for bad_m in ("sqeuclidean", "cosine"):
        with pytest.raises(ValueError):
            rs.trimed_1medoid(X, metric=bad_m, is_metric=True)
    with pytest.raises(ValueError):
        rs.trimed_1medoid(X, metric="euclidean", is_metric=False)


def test_m2_deduplication_and_negative_zero() -> None:
    X_base = _make_blobs(n=30, k=3, d=4, seed=31)
    # u <= k even with large n > regime1_max_n (test with custom config regime1_max_n=50)
    X_u3 = np.repeat(X_base[:3], 40, axis=0)
    X_u3[0, 0] = 0.0
    X_u3[1, 0] = -0.0
    X_u3[40] = X_u3[0].copy()
    X_u3[40, 0] = -0.0
    cfg_small_r1 = RegimeConfig(regime1_max_n=50)
    est_dup = FastMedoid(n_clusters=5, metric="euclidean", backend="rust", config=cfg_small_r1).fit(
        X_u3
    )
    assert est_dup.result_.regime_used == "regime0_duplicates"
    assert est_dup.inertia_ == pytest.approx(0.0, abs=1e-12)
    assert est_dup.result_.n_iter == 0
    assert est_dup.result_.n_distance_evals == 0
    assert len(np.unique(est_dup.medoid_indices_)) == 5

    # u < n but u > k
    X_sub = np.repeat(X_base, 4, axis=0)
    est_sub = FastMedoid(
        n_clusters=3, metric="euclidean", method="classic_pam", backend="rust", random_state=31
    ).fit(X_sub)
    ref_sub = GeoBanditMedoids(
        n_clusters=3, metric="euclidean", method="classic_pam", random_state=31
    ).fit(X_sub)
    assert np.array_equal(est_sub.medoid_indices_, ref_sub.medoid_indices_)
    assert est_sub.inertia_ == pytest.approx(ref_sub.inertia_, rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. All 6 metrics, weights, A3 safety, numerical edge cases, Regime 2/3 guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", VALID_METRICS)
def test_m2_all_metrics_weights_and_a3_safety(metric: str) -> None:
    X = _make_blobs(n=100, k=4, d=6, seed=71)
    if metric == "cosine":
        X[0] = 0.0
        X[1] = 1e-16
    if metric == "precomputed":
        data = fast_kmedoids.tiled_pairwise_distances(
            X, X, metric="euclidean", device="cpu", dtype=np.float64
        )
    else:
        data = X

    w = np.linspace(0.2, 3.0, len(X))
    w[::3] = 0.0  # >30% zero-weight rows

    est = FastMedoid(
        n_clusters=4, metric=metric, method="classic_pam", backend="rust", random_state=71
    ).fit(data, sample_weight=w)
    ref = GeoBanditMedoids(
        n_clusters=4, metric=metric, method="classic_pam", random_state=71
    ).fit(data, sample_weight=w)
    assert est.backend_used_ == "rust"
    assert est.inertia_ == pytest.approx(ref.inertia_, rel=1e-12, abs=1e-12)
    assert np.array_equal(est.medoid_indices_, ref.medoid_indices_)

    # A3 opt-out must forbid TriShell even when trishell_min_n=10
    cfg_ts = RegimeConfig(trishell_min_n=10)
    est_a3 = FastMedoid(
        n_clusters=4,
        metric=metric,
        method="fast_pam1",
        is_metric=False,
        backend="rust",
        config=cfg_ts,
        random_state=71,
    ).fit(data, sample_weight=w)
    assert "trishell" not in est_a3.result_.regime_used
    assert _best_1swap_delta(data, est_a3.medoid_indices_, metric, w=w) >= -1e-9


def test_m2_bad_triangle_precomputed_and_regime23_guards() -> None:
    D_bad = np.array(
        [
            [0.0, 1.0, 10.0, 10.0, 10.0],
            [1.0, 0.0, 1.0, 10.0, 10.0],
            [10.0, 1.0, 0.0, 1.0, 10.0],
            [10.0, 10.0, 1.0, 0.0, 1.0],
            [10.0, 10.0, 10.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    with pytest.raises(ValueError):
        FastMedoid(n_clusters=2, metric="precomputed", is_metric=True, backend="rust").fit(D_bad)

    est_a3 = FastMedoid(
        n_clusters=2,
        metric="precomputed",
        method="fast_pam1",
        backend="rust",
        config=RegimeConfig(trishell_min_n=1),
    ).fit(D_bad)
    assert "trishell" not in est_a3.result_.regime_used
    assert _best_1swap_delta(D_bad, est_a3.medoid_indices_, "precomputed") >= -1e-12

    # Regime 2/3 executes natively in Rust under both backend="rust" and backend="auto"
    X = _make_blobs(n=100, k=4, d=6, seed=19)
    for r23_method in ("coreset", "bandit", "safe_bandit", "high_k"):
        est_rust = FastMedoid(
            n_clusters=4, method=r23_method, backend="rust", random_state=19
        ).fit(X)
        assert est_rust.backend_used_ == "rust"
        assert est_rust.medoid_indices_.shape == (4,)
        est_auto = FastMedoid(
            n_clusters=4, method=r23_method, backend="auto", random_state=19
        ).fit(X)
        assert est_auto.backend_used_ == "rust"
        assert est_auto.inertia_ == pytest.approx(est_rust.inertia_, rel=1e-12, abs=1e-12)


def test_m2_cosine_zero_norm_and_dc_offset_precision_modes() -> None:
    rs = fastmedoid._fastmedoid_rs
    X_cos = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1e-16, -1e-16, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1e-5, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    D_rs = rs.pairwise_distances(X_cos, metric="cosine")
    D_py = fast_kmedoids.tiled_pairwise_distances(X_cos, X_cos, metric="cosine", dtype=np.float64)
    np.testing.assert_allclose(D_rs, D_py, rtol=1e-12, atol=1e-12)

    # 1e5 DC offset in float64 & float32 with precision_mode in {"auto", "f64", "f32_centered"}
    X_dc = _make_blobs(n=80, k=4, d=16, sep=1.0, seed=55) + 1e5
    for mode in ("auto", "f64", "f32_centered"):
        for metric in ("euclidean", "sqeuclidean", "chebyshev"):
            abl = AblationConfig(precision_mode=mode)
            est = FastMedoid(
                n_clusters=4,
                metric=metric,
                method="classic_pam",
                backend="rust",
                ablation=abl,
                random_state=55,
            ).fit(X_dc)
            td_exact = _eval_td(X_dc, est.medoid_indices_, metric)
            assert est.inertia_ == pytest.approx(td_exact, rel=1e-6, abs=1e-6)
            assert _best_1swap_delta(X_dc, est.medoid_indices_, metric) >= -1e-5

    # float32 input
    X32_dc = (_make_blobs(n=80, k=4, d=16, sep=1.0, seed=56) + 1e4).astype(np.float32)
    est32 = FastMedoid(
        n_clusters=4, metric="euclidean", method="classic_pam", backend="rust", random_state=56
    ).fit(X32_dc)
    td32_exact = _eval_td(X32_dc.astype(np.float64), est32.medoid_indices_, "euclidean")
    assert est32.inertia_ == pytest.approx(td32_exact, rel=1e-4, abs=1e-4)


# ---------------------------------------------------------------------------
# 3. TriShell Mode B bit-exact FastPAM1 parity, Mode A, Park & Jun, d1_seeding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", FEATURE_METRICS)
def test_m2_trishell_mode_b_bit_exact_fast_pam1_parity_and_mode_a(metric: str) -> None:
    rs = fastmedoid._fastmedoid_rs
    X = _make_blobs(n=180, k=5, d=8, sep=5.0, seed=2026)
    if metric == "cosine":
        X[0] = 0.0
    w = np.ones(len(X), dtype=np.float64)
    w[::5] = 0.0
    w[1] = 2.5
    init = np.array([0, 17, 43, 98, 141], dtype=np.int64)

    ref_fp1 = fast_kmedoids.fast_pam1(
        X, k=5, metric=metric, init=init, weights=w, use_trishell=False
    )
    ref_ts = fast_kmedoids.trishell_fast_pam1(
        X, k=5, metric=metric, init=init, weights=w, eager_fallback=False
    )
    meds_rs, labels_rs, td_rs, n_iter_rs, _, regime_rs, conv_rs, _ = rs.trishell_fast_pam1(
        X, k=5, metric=metric, init=init, sample_weight=w, eager_fallback=False
    )
    assert regime_rs == "regime1_trishell_fast_pam1"
    assert conv_rs is True
    assert np.array_equal(meds_rs, ref_fp1.medoid_indices)
    assert np.array_equal(labels_rs, ref_fp1.labels)
    assert n_iter_rs == ref_fp1.n_iter
    assert td_rs == pytest.approx(ref_fp1.total_deviation, rel=1e-12, abs=1e-12)
    assert np.array_equal(meds_rs, ref_ts.medoid_indices)

    # Mode A eager + anchor-net/p2 ablation toggles
    meds_a, _, td_a, _, _, regime_a, conv_a, _ = rs.trishell_fast_pam1(
        X, k=5, metric=metric, init=init, sample_weight=w, eager_fallback=True
    )
    assert "trishell" in regime_a
    assert conv_a is True
    assert td_a <= ref_fp1.total_deviation + 1e-6
    assert _best_1swap_delta(X, meds_a, metric, w=w) >= -1e-9

    # Ablation toggles via FastMedoid
    cfg_r1 = RegimeConfig(regime1_max_n=500, trishell_min_n=50, high_k_min_n=1000)
    for abl in (
        AblationConfig(use_trishell=False),
        AblationConfig(use_trishell_anchor_net=False),
        AblationConfig(use_p2_cosine_lift=False),
        AblationConfig(trishell_eager_fallback=False),
    ):
        est_abl = FastMedoid(
            n_clusters=5,
            metric=metric,
            backend="rust",
            config=cfg_r1,
            ablation=abl,
            random_state=2026,
        ).fit(X, sample_weight=w)
        assert est_abl.backend_used_ == "rust"
        assert _best_1swap_delta(X, est_abl.medoid_indices_, metric, w=w) >= -1e-8


def test_m2_park_jun_and_d1_seeding_parity() -> None:
    rs = fastmedoid._fastmedoid_rs
    X = _make_blobs(n=120, k=4, d=6, seed=88)

    # Park & Jun deterministic parity
    pj_rs = rs.park_jun(X, k=4, metric="euclidean")
    pj_py = fast_kmedoids.park_jun(X, k=4, metric="euclidean")
    assert pj_rs[5] == "baseline_park_jun"
    assert np.array_equal(pj_rs[0], pj_py.medoid_indices)
    assert pj_rs[2] == pytest.approx(pj_py.total_deviation, rel=1e-12, abs=1e-12)

    # d1_seeding deterministic & valid
    s1 = rs.d1_seeding(X, k=4, metric="euclidean", seed=77)
    s2 = rs.d1_seeding(X, k=4, metric="euclidean", seed=77)
    assert np.array_equal(s1, s2)
    assert len(np.unique(s1)) == 4
    s_a3 = rs.d1_seeding(X, k=4, metric="cosine", is_metric=False, seed=77)
    assert len(np.unique(s_a3)) == 4


# ---------------------------------------------------------------------------
# 4. Measured CPU Wall-Clock Speedup over Python/Numba v2 (`n = 2k..20k`)
# ---------------------------------------------------------------------------


_WARMED_UP = False


def _warmup_cpu_engines() -> None:
    global _WARMED_UP
    if _WARMED_UP:
        return
    LegacyGeoBandit = _v2_legacy.router.GeoBanditMedoids
    LegacyRegimeConfig = _v2_legacy.types.RegimeConfig
    X_w = _make_blobs(n=120, k=4, d=8, seed=1)
    X_wb = _make_blobs(n=1100, k=6, d=8, seed=3)
    for metric in ("euclidean", "manhattan", "cosine"):
        FastMedoid(n_clusters=4, metric=metric, backend="rust", random_state=1).fit(X_w)
        LegacyGeoBandit(n_clusters=4, metric=metric, device="cpu", random_state=1).fit(X_w)
        LegacyGeoBandit(n_clusters=6, metric=metric, device="cpu", random_state=3).fit(X_wb)
    # Warm up TriShell Numba path on n>trishell_min_n
    X_wt = _make_blobs(n=300, k=4, d=8, seed=2)
    cfg_w = RegimeConfig(trishell_min_n=100, high_k_min_n=1000)
    cfg_w_legacy = LegacyRegimeConfig(trishell_min_n=100, high_k_min_n=1000)
    for metric in ("euclidean", "cosine"):
        FastMedoid(
            n_clusters=4, metric=metric, backend="rust", config=cfg_w, random_state=2
        ).fit(X_wt)
        LegacyGeoBandit(
            n_clusters=4, metric=metric, device="cpu", config=cfg_w_legacy, random_state=2
        ).fit(X_wt)
    _WARMED_UP = True


@pytest.mark.parametrize(
    ("n", "k", "d", "metric", "min_speedup"),
    [
        (2000, 10, 16, "euclidean", 1.05),
        (2000, 10, 16, "manhattan", 1.02),
        (2000, 10, 16, "cosine", 1.05),
        (4000, 16, 32, "euclidean", 1.15),
        (10000, 20, 32, "euclidean", 1.40),
        (20000, 20, 16, "euclidean", 2.0),
    ],
)
def test_m2_rust_cpu_wall_clock_speedup_vs_python_v2(
    n: int,
    k: int,
    d: int,
    metric: str,
    min_speedup: float,
) -> None:
    _warmup_cpu_engines()
    LegacyGeoBandit = _v2_legacy.router.GeoBanditMedoids
    X = _make_blobs(n=n, k=k, d=d, sep=5.0, seed=404 + n)
    if metric == "cosine":
        X[0] = 0.0

    # Median of 3 seeds for n<=10k (single pass at 20k) to eliminate single-seed RNG noise
    repeats = 3 if n <= 10000 else 1
    t_rust_list: list[float] = []
    t_py_list: list[float] = []
    td_rust = 0.0
    td_py = 0.0

    for rep in range(repeats):
        t0 = time.perf_counter()
        est_rs = FastMedoid(
            n_clusters=k, metric=metric, device="cpu", backend="rust", random_state=10 + rep
        ).fit(X)
        t_rust_list.append(time.perf_counter() - t0)
        td_rust = est_rs.inertia_

        t1 = time.perf_counter()
        est_py = LegacyGeoBandit(
            n_clusters=k, metric=metric, device="cpu", random_state=10 + rep
        ).fit(X)
        t_py_list.append(time.perf_counter() - t1)
        td_py = est_py.inertia_

    t_rust = sorted(t_rust_list)[len(t_rust_list) // 2]
    t_py = sorted(t_py_list)[len(t_py_list) // 2]
    speedup = t_py / max(t_rust, 1e-9)
    assert td_rust <= 1.03 * td_py + 1e-6, (
        f"Quality mismatch on n={n}, metric={metric}: td_rust={td_rust:.4f} vs td_py={td_py:.4f}"
    )
    assert speedup >= min_speedup, (
        f"Expected speedup >= {min_speedup}x on n={n}, k={k}, d={d}, metric={metric}; "
        f"got {speedup:.2f}x (t_rust={t_rust:.4f}s, t_py={t_py:.4f}s)"
    )


@pytest.mark.parametrize(
    ("n", "k", "d", "metric", "min_speedup"),
    [
        (12000, 20, 16, "euclidean", 1.25),
        (20000, 20, 16, "cosine", 1.05),
    ],
)
def test_m2_rust_trishell_same_init_speedup_vs_python_v2(
    n: int,
    k: int,
    d: int,
    metric: str,
    min_speedup: float,
) -> None:
    _warmup_cpu_engines()
    X = _make_blobs(n=n, k=k, d=d, sep=5.0, seed=404 + n)
    if metric == "cosine":
        X[0] = 0.0

    rs_mod = fastmedoid._fastmedoid_rs
    py_tri = _v2_legacy.exact.trishell_fast_pam1
    init_meds = rs_mod.d1_seeding(X, k, metric, seed=10)

    t0 = time.perf_counter()
    res_rs = rs_mod.trishell_fast_pam1(X, k, metric, init=init_meds, seed=10, eager_fallback=True)
    t_rust = time.perf_counter() - t0

    t1 = time.perf_counter()
    res_py = py_tri(X, k, metric=metric, init=init_meds, eager_fallback=True, random_state=10)
    t_py = time.perf_counter() - t1

    speedup = t_py / max(t_rust, 1e-9)
    assert res_rs[2] <= 1.03 * res_py.total_deviation + 1e-6
    assert speedup >= min_speedup, (
        f"Expected same-init TriShell speedup >= {min_speedup}x on n={n}, k={k}, metric={metric}; "
        f"got {speedup:.2f}x (t_rust={t_rust:.4f}s, t_py={t_py:.4f}s)"
    )


# ---------------------------------------------------------------------------
# 5. M2 Iteration 2 Regression Tests (Fortran layout, f32 precomputed, NaN/Inf, k=1 routing)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_m2_regression_fortran_and_transposed_arrays_all_entrypoints(dtype: type) -> None:
    rs = fastmedoid._fastmedoid_rs
    X_raw = _make_blobs(n=24, k=3, d=5, sep=4.0, seed=707).astype(dtype)
    X_c = np.ascontiguousarray(X_raw)
    X_f = np.asfortranarray(X_c)
    X_t = np.ascontiguousarray(X_c.T).T  # F-contiguous view via transpose
    assert X_f.flags.f_contiguous and not X_f.flags.c_contiguous
    assert X_t.flags.f_contiguous and not X_t.flags.c_contiguous

    # Non-contiguous 1D sample_weight & init slices
    w_base = np.linspace(0.5, 2.5, 2 * len(X_c), dtype=np.float64)
    w_strided = w_base[::2]
    w_contig = np.ascontiguousarray(w_strided)
    init_contig = np.array([1, 8, 17], dtype=np.int64)
    init_rev = np.array([17, 8, 1], dtype=np.int64)[::-1]
    assert not w_strided.flags.c_contiguous
    assert not init_rev.flags.c_contiguous

    D_c = rs.pairwise_distances(X_c, None, metric="euclidean")
    for X_alt in (X_f, X_t):
        D_alt = rs.pairwise_distances(X_alt, None, metric="euclidean")
        assert float(np.max(np.abs(D_c - D_alt))) == 0.0
        D_cross_c = rs.pairwise_distances(X_c, X_c[:6], metric="manhattan")
        D_cross_alt = rs.pairwise_distances(X_alt, np.asfortranarray(X_c[:6]), metric="manhattan")
        assert float(np.max(np.abs(D_cross_c - D_cross_alt))) == 0.0

        res_c = rs.solve(X_c, 3, metric="euclidean", sample_weight=w_contig, seed=5)
        res_alt = rs.solve(X_alt, 3, metric="euclidean", sample_weight=w_strided, seed=5)
        assert np.array_equal(res_alt[0], res_c[0])
        assert np.array_equal(res_alt[1], res_c[1])
        assert res_alt[2] == res_c[2]

        ts_c = rs.trishell_fast_pam1(
            X_c, 3, metric="euclidean", init=init_contig, sample_weight=w_contig, seed=5
        )
        ts_alt = rs.trishell_fast_pam1(
            X_alt, 3, metric="euclidean", init=init_rev, sample_weight=w_strided, seed=5
        )
        assert np.array_equal(ts_alt[0], ts_c[0])
        assert np.array_equal(ts_alt[1], ts_c[1])
        assert ts_alt[2] == ts_c[2]

        pj_c = rs.park_jun(X_c, 3, metric="euclidean", sample_weight=w_contig)
        pj_alt = rs.park_jun(X_alt, 3, metric="euclidean", sample_weight=w_strided)
        assert np.array_equal(pj_alt[0], pj_c[0])
        assert np.array_equal(pj_alt[1], pj_c[1])
        assert pj_alt[2] == pj_c[2]

        d1_c = rs.d1_seeding(X_c, 3, metric="euclidean", sample_weight=w_contig, seed=5)
        d1_alt = rs.d1_seeding(X_alt, 3, metric="euclidean", sample_weight=w_strided, seed=5)
        assert np.array_equal(d1_alt, d1_c)

        tm_c = rs.trimed_1medoid(X_c, metric="euclidean", is_metric=True, sample_weight=w_contig)
        tm_alt = rs.trimed_1medoid(
            X_alt, metric="euclidean", is_metric=True, sample_weight=w_strided
        )
        assert tm_alt == tm_c


def test_m2_regression_float32_precomputed_raises_value_error_no_panic() -> None:
    rs = fastmedoid._fastmedoid_rs
    D32 = np.array(
        [
            [0.0, 1.0, 2.0, 2.5],
            [1.0, 0.0, 1.5, 2.0],
            [2.0, 1.5, 0.0, 1.2],
            [2.5, 2.0, 1.2, 0.0],
        ],
        dtype=np.float32,
    )

    calls = [
        lambda: rs.solve(D32, 2, metric="precomputed"),
        lambda: rs.trishell_fast_pam1(D32, 2, metric="precomputed"),
        lambda: rs.park_jun(D32, 2, metric="precomputed"),
        lambda: rs.d1_seeding(D32, 2, metric="precomputed"),
        lambda: rs.trimed_1medoid(D32, metric="precomputed"),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="float64"):
            call()


def test_m2_regression_pairwise_distances_rejects_nan_and_inf() -> None:
    rs = fastmedoid._fastmedoid_rs
    X_ok = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], dtype=np.float64)
    for bad_val in (np.nan, np.inf, -np.inf):
        for dtype in (np.float64, np.float32):
            X_bad = X_ok.astype(dtype).copy()
            X_bad[1, 0] = dtype(bad_val)
            with pytest.raises(ValueError, match="NaN or Inf"):
                rs.pairwise_distances(X_bad, None, metric="euclidean")
            with pytest.raises(ValueError, match="NaN or Inf"):
                rs.pairwise_distances(X_ok.astype(dtype), X_bad, metric="euclidean")


def test_m2_regression_k_eq_1_large_n_auto_routes_to_python() -> None:
    X_large = _make_blobs(n=100, k=3, d=4, seed=919)
    X_small = X_large[:50]
    cfg = RegimeConfig(regime1_max_n=50)

    est_auto_large = FastMedoid(
        n_clusters=1, metric="euclidean", backend="auto", config=cfg, random_state=919
    ).fit(X_large)
    assert est_auto_large.backend_used_ == "rust"
    assert est_auto_large.result_.regime_used == "regime0_k_eq_1"

    est_auto_small = FastMedoid(
        n_clusters=1, metric="euclidean", backend="auto", config=cfg, random_state=919
    ).fit(X_small)
    assert est_auto_small.backend_used_ == "rust"
    assert est_auto_small.result_.regime_used == "regime0_k_eq_1"

    D_large = fast_kmedoids.tiled_pairwise_distances(
        X_large, X_large, metric="euclidean", device="cpu", dtype=np.float64
    )
    est_pre = FastMedoid(
        n_clusters=1, metric="precomputed", backend="auto", config=cfg, random_state=919
    ).fit(D_large)
    assert est_pre.backend_used_ == "rust"

    est_force_rust = FastMedoid(
        n_clusters=1, metric="euclidean", backend="rust", config=cfg, random_state=919
    ).fit(X_large)
    assert est_force_rust.backend_used_ == "rust"
