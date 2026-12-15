# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit and property tests for TriShell, DistanceProvider, Regime 0, and PAM bug fixes.

Covers atomic bug IDs:
- BUG-S1-01a, BUG-S1-01b: TriShell Mode B & Mode A (!use_full_lb / low-RAM) parity vs fast_pam1
- BUG-S1-02: TriShell Mode B anchor-net hoisting & cache forwarding (identical TD, fewer evals)
- BUG-S2-10a, BUG-S2-10b: Precomputed is_metric=True (f32-rounded cosine) & Mode A anchor-net at batch_size=64
- BUG-S2-07a, BUG-S2-07b, BUG-S2-07c: Cosine p=2 small-angle & sqeuclidean TriShell / pairwise_distances parity
- BUG-S1-04a: FeatureTiled batched_faster_pam with large batch_size=300 parity vs materialized
- BUG-S1-04b: FeatureTiled tol=0.0 vs tol=1e-9 with 1e5 DC offset (compensated O(1) accum)
- BUG-S2-04: Regime 0 k == 1 exact O(nd) shortcut for sqeuclidean & cosine (with zero-norm & weights)
- BUG-S2-05: Regime 0 k == n - 1 asymmetric non-zero diagonal precomputed exact oracle parity
- BUG-S2-08a, BUG-S2-08b: classic_pam and park_jun on forced FeatureTiled vs materialized parity
- BUG-S2-09: Materialized f32-centered GEMM (n=1000, d=128, offset=1e5) within Higham error bound
"""

from __future__ import annotations

import numpy as np
import pytest

import fast_kmedoids
import fastmedoid
from fast_kmedoids.metrics import FEATURE_METRICS
from fastmedoid import (
    AblationConfig,
    FastMedoid,
    RegimeConfig,
    has_rust_extension,
    rust_solver_available,
)

pytestmark = pytest.mark.skipif(
    not (has_rust_extension() and rust_solver_available()),
    reason="Compiled _fastmedoid_rs solver required for M_E2E unit tests",
)


def _make_blobs(n: int, k: int, d: int, sep: float = 6.0, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, sep, size=(k, d))
    assign = np.arange(n) % k
    X = centers[assign] + rng.normal(0.0, 0.45, size=(n, d))
    return np.ascontiguousarray(X[rng.permutation(n)], dtype=np.float64)


def _make_ordered_blobs(n: int, k: int, d: int, sep: float = 10.0, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = np.zeros((k, d), dtype=np.float64)
    for j in range(k):
        centers[j, j % d] = (j + 1) * sep
    per = n // k
    parts = []
    for j in range(k):
        cnt = per if j < k - 1 else (n - per * (k - 1))
        parts.append(centers[j] + rng.normal(0.0, 0.35, size=(cnt, d)))
    return np.ascontiguousarray(np.vstack(parts), dtype=np.float64)


def _oracle_pairwise(X: np.ndarray, Y: np.ndarray, metric: str) -> np.ndarray:
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    if metric == "euclidean":
        diff = X64[:, None, :] - Y64[None, :, :]
        return np.sqrt(np.sum(diff * diff, axis=2))
    if metric == "sqeuclidean":
        diff = X64[:, None, :] - Y64[None, :, :]
        return np.sum(diff * diff, axis=2)
    if metric == "manhattan":
        diff = np.abs(X64[:, None, :] - Y64[None, :, :])
        return np.sum(diff, axis=2)
    if metric == "chebyshev":
        diff = np.abs(X64[:, None, :] - Y64[None, :, :])
        return np.max(diff, axis=2)
    if metric == "cosine":
        nx = np.linalg.norm(X64, axis=1)
        ny = np.linalg.norm(Y64, axis=1)
        zx = nx <= 1e-15
        zy = ny <= 1e-15
        ux = np.where(zx[:, None], 0.0, X64 / np.where(zx[:, None], 1.0, nx[:, None]))
        uy = np.where(zy[:, None], 0.0, Y64 / np.where(zy[:, None], 1.0, ny[:, None]))
        sim = np.clip(ux @ uy.T, -1.0, 1.0)
        dist = np.clip(1.0 - sim, 0.0, 2.0)
        any_z = zx[:, None] | zy[None, :]
        both_z = zx[:, None] & zy[None, :]
        return np.where(any_z, np.where(both_z, 0.0, 1.0), dist)
    raise ValueError(f"Unsupported metric {metric!r}")


def _oracle_td(
    X_or_D: np.ndarray,
    meds: np.ndarray,
    metric: str,
    w: np.ndarray | None = None,
    chunk_size: int = 1024,
) -> tuple[float, np.ndarray]:
    n = X_or_D.shape[0]
    w64 = np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    if metric == "precomputed":
        sub = X_or_D[:, meds]
        labels = np.argmin(sub, axis=1).astype(np.int64)
        d1 = sub[np.arange(n), labels]
        return float(np.dot(w64, d1)), labels
    M = X_or_D[meds]
    labels = np.empty(n, dtype=np.int64)
    total = 0.0
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        d_blk = _oracle_pairwise(X_or_D[s:e], M, metric)
        lbl = np.argmin(d_blk, axis=1)
        labels[s:e] = lbl
        total += float(np.dot(w64[s:e], d_blk[np.arange(e - s), lbl]))
    return total, labels


def _best_1swap_delta(
    X_or_D: np.ndarray,
    meds: np.ndarray,
    metric: str,
    w: np.ndarray | None = None,
) -> float:
    n = X_or_D.shape[0]
    D = X_or_D if metric == "precomputed" else _oracle_pairwise(X_or_D, X_or_D, metric)
    w64 = np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    cur_td = float(np.dot(w64, np.min(D[:, meds], axis=1)))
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
# BUG-S1-01a & BUG-S1-01b: TriShell Mode B & Mode A parity + low-RAM k sweep
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", FEATURE_METRICS)
def test_s1_01_trishell_mode_a_and_b_parity_vs_unpruned_fast_pam1(metric: str) -> None:
    rs = fastmedoid._fastmedoid_rs
    X = _make_blobs(n=220, k=6, d=8, sep=6.0, seed=101)
    if metric == "cosine":
        X[0] = 0.0
        X[1] = 1e-16
    w = np.linspace(0.5, 2.5, len(X), dtype=np.float64)
    w[::7] = 0.0
    init = np.array([2, 31, 77, 119, 163, 205], dtype=np.int64)

    ref = fast_kmedoids.fast_pam1(
        X, k=6, metric=metric, init=init, weights=w, use_trishell=False
    )

    # Mode B (eager_fallback=False): bit-exact FastPAM1 parity
    meds_b, labels_b, td_b, n_iter_b, _, reg_b, conv_b, _ = rs.trishell_fast_pam1(
        X, k=6, metric=metric, init=init, sample_weight=w, eager_fallback=False
    )
    assert reg_b == "regime1_trishell_fast_pam1"
    assert conv_b is True
    assert np.array_equal(meds_b, ref.medoid_indices)
    assert np.array_equal(labels_b, ref.labels)
    assert n_iter_b == ref.n_iter
    assert td_b == pytest.approx(ref.total_deviation, rel=1e-12, abs=1e-12)

    # Mode A (eager_fallback=True): valid 1-swap optimum matching fast_pam1
    meds_a, labels_a, td_a, _, _, reg_a, conv_a, _ = rs.trishell_fast_pam1(
        X, k=6, metric=metric, init=init, sample_weight=w, eager_fallback=True
    )
    assert "trishell" in reg_a
    assert conv_a is True
    oracle_a, _ = _oracle_td(X, meds_a, metric, w=w)
    assert td_a == pytest.approx(oracle_a, rel=1e-12, abs=1e-12)
    assert td_a <= ref.total_deviation + 1e-6
    assert len(np.unique(meds_a)) == 6
    assert labels_a.shape == (len(X),)
    assert _best_1swap_delta(X, meds_a, metric, w=w) >= -1e-9


@pytest.mark.parametrize("k", [4, 16, 36])
@pytest.mark.parametrize("eager_fallback", [False, True])
def test_s1_01_trishell_small_ram_fraction_k_sweep(k: int, eager_fallback: bool) -> None:
    X = _make_blobs(n=600, k=k, d=6, sep=7.0, seed=1010 + k)
    cfg_low_ram = RegimeConfig(
        ram_fraction=1e-7,
        trishell_min_n=10,
        regime1_max_n=5000,
        regime1_high_d_max_n=5000,
        high_k_min_n=5000,
        high_k_threshold=500,
    )
    est_ts = FastMedoid(
        n_clusters=k,
        metric="euclidean",
        backend="rust",
        config=cfg_low_ram,
        ablation=AblationConfig(use_trishell=True, trishell_eager_fallback=eager_fallback),
        random_state=42,
    ).fit(X)
    est_ref = FastMedoid(
        n_clusters=k,
        metric="euclidean",
        backend="rust",
        config=cfg_low_ram,
        ablation=AblationConfig(use_trishell=False),
        random_state=42,
    ).fit(X)

    assert len(np.unique(est_ts.medoid_indices_)) == k
    assert est_ts.result_.converged is True
    oracle_ts, _ = _oracle_td(X, est_ts.medoid_indices_, "euclidean")
    assert est_ts.inertia_ == pytest.approx(oracle_ts, rel=1e-11, abs=1e-11)
    assert est_ts.inertia_ <= est_ref.inertia_ * (1.0 + 1e-6) + 1e-6
    assert _best_1swap_delta(X, est_ts.medoid_indices_, "euclidean") >= -1e-9


def test_s1_01_trishell_moderate_nk_low_ram_parity() -> None:
    n, k, d = 2200, 40, 4
    X = _make_blobs(n=n, k=k, d=d, sep=9.0, seed=1101)
    cfg_low = RegimeConfig(
        ram_fraction=1e-7,
        trishell_min_n=100,
        regime1_max_n=5000,
        regime1_high_d_max_n=5000,
        high_k_min_n=5000,
        high_k_threshold=500,
    )
    est_ref = FastMedoid(
        n_clusters=k,
        metric="euclidean",
        backend="rust",
        config=cfg_low,
        ablation=AblationConfig(use_trishell=False),
        random_state=7,
    ).fit(X)
    for eager in (False, True):
        est_ts = FastMedoid(
            n_clusters=k,
            metric="euclidean",
            backend="rust",
            config=cfg_low,
            ablation=AblationConfig(use_trishell=True, trishell_eager_fallback=eager),
            random_state=7,
        ).fit(X)
        oracle_val, _ = _oracle_td(X, est_ts.medoid_indices_, "euclidean")
        assert len(np.unique(est_ts.medoid_indices_)) == k
        assert est_ts.inertia_ == pytest.approx(oracle_val, rel=1e-11, abs=1e-11)
        assert est_ts.inertia_ <= est_ref.inertia_ + 1e-6


# ---------------------------------------------------------------------------
# BUG-S1-02: TriShell Mode B anchor-net hoisting & cache forwarding
# ---------------------------------------------------------------------------


def test_s1_02_trishell_mode_b_anchor_net_parity_and_eval_reduction() -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(202)
    k, m_per, d = 4, 600, 12
    parts = []
    bad_init = np.array([c * m_per for c in range(k)], dtype=np.int64)
    for c in range(k):
        center = np.zeros(d, dtype=np.float64)
        center[0] = 100.0 * c
        subopt = center.copy()
        subopt[0] += 4.0
        core = center + np.hstack(
            [rng.normal(0.0, 0.15, size=(20, 2)), rng.normal(0.0, 1e-3, size=(20, d - 2))]
        )
        angles = np.linspace(0.0, 2.0 * np.pi, m_per - 21, endpoint=False)
        sh = np.tile(center, (m_per - 21, 1))
        sh[:, 0] += 2.2 * np.cos(angles)
        sh[:, 1] += 2.2 * np.sin(angles)
        sh[:, 2:] += rng.normal(0.0, 1e-3, size=(m_per - 21, d - 2))
        parts.append(np.vstack([subopt[None, :], core, sh]))
    X = np.ascontiguousarray(np.vstack(parts), dtype=np.float64)

    res_on = rs.trishell_fast_pam1(
        X, k=k, metric="euclidean", init=bad_init, eager_fallback=False, use_anchor_net=True
    )
    res_off = rs.trishell_fast_pam1(
        X, k=k, metric="euclidean", init=bad_init, eager_fallback=False, use_anchor_net=False
    )

    meds_on, _, td_on, n_iter_on, evals_on, reg_on, conv_on, _ = res_on
    meds_off, _, td_off, n_iter_off, evals_off, reg_off, conv_off, _ = res_off
    assert reg_on == "regime1_trishell_fast_pam1"
    assert reg_off == "regime1_trishell_fast_pam1"
    assert conv_on is True and conv_off is True
    assert np.array_equal(meds_on, meds_off)
    assert n_iter_on == n_iter_off
    assert td_on == pytest.approx(td_off, rel=1e-12, abs=1e-12)
    assert evals_on < evals_off, (
        f"Expected anchor-net to reduce evals (on={evals_on}, off={evals_off})"
    )

    # Also verify via FastMedoid AblationConfig toggle
    cfg = RegimeConfig(
        trishell_min_n=100, regime1_max_n=5000, regime1_high_d_max_n=5000, high_k_min_n=5000
    )
    est_on = FastMedoid(
        n_clusters=k,
        metric="euclidean",
        backend="rust",
        config=cfg,
        ablation=AblationConfig(trishell_eager_fallback=False, use_trishell_anchor_net=True),
        random_state=202,
    ).fit(X)
    est_off = FastMedoid(
        n_clusters=k,
        metric="euclidean",
        backend="rust",
        config=cfg,
        ablation=AblationConfig(trishell_eager_fallback=False, use_trishell_anchor_net=False),
        random_state=202,
    ).fit(X)
    assert est_on.inertia_ == pytest.approx(est_off.inertia_, rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------
# BUG-S2-10a & BUG-S2-10b: Precomputed f32-rounded cosine metric & Mode A batch_size=64
# ---------------------------------------------------------------------------


def test_s2_10a_precomputed_f32_rounded_cosine_metric_trishell() -> None:
    rs = fastmedoid._fastmedoid_rs
    X = _make_blobs(n=120, k=5, d=10, sep=4.0, seed=2101)
    # Cosine half-chord distance sqrt(0.5 * (1 - cos)) is a valid metric; simulate f32 rounding
    D_cos = _oracle_pairwise(X, X, "cosine")
    D_half = np.sqrt(0.5 * np.maximum(D_cos, 0.0)).astype(np.float32).astype(np.float64)
    D_half = 0.5 * (D_half + D_half.T)
    np.fill_diagonal(D_half, 0.0)

    init = np.array([0, 20, 45, 70, 95], dtype=np.int64)
    est = FastMedoid(
        n_clusters=5,
        metric="precomputed",
        is_metric=True,
        method="fast_pam1",
        backend="rust",
        config=RegimeConfig(trishell_min_n=10),
        random_state=2101,
    ).fit(D_half)
    oracle_val, _ = _oracle_td(D_half, est.medoid_indices_, "precomputed")
    assert est.inertia_ == pytest.approx(oracle_val, rel=1e-12, abs=1e-12)
    assert _best_1swap_delta(D_half, est.medoid_indices_, "precomputed") >= -1e-9

    meds_ts, _, td_ts, _, _, reg_ts, conv_ts, _ = rs.trishell_fast_pam1(
        D_half, k=5, metric="precomputed", init=init, is_metric=True, eager_fallback=False
    )
    ref_fp1 = fast_kmedoids.fast_pam1(
        D_half, k=5, metric="precomputed", init=init, is_metric=True, use_trishell=False
    )
    assert reg_ts == "regime1_trishell_fast_pam1"
    assert conv_ts is True
    assert np.array_equal(meds_ts, ref_fp1.medoid_indices)
    assert td_ts == pytest.approx(ref_fp1.total_deviation, rel=1e-12, abs=1e-12)


def test_s2_10b_mode_a_default_batch_size_64_at_n4200_k8() -> None:
    rs = fastmedoid._fastmedoid_rs
    n, k, d = 4200, 8, 40  # d > 32 required for Mode A anchor-net gating at n >= 4000
    X = _make_ordered_blobs(n=n, k=k, d=d, sep=10.0, seed=2102)
    cfg = RegimeConfig(
        batch_size=64,
        trishell_min_n=100,
        regime1_max_n=10_000,
        regime1_high_d_max_n=10_000,
        high_k_min_n=10_000,
    )
    assert cfg.batch_size == 64

    est_on = FastMedoid(
        n_clusters=k,
        metric="euclidean",
        backend="rust",
        config=cfg,
        ablation=AblationConfig(trishell_eager_fallback=True, use_trishell_anchor_net=True),
        random_state=77,
    ).fit(X)
    est_off = FastMedoid(
        n_clusters=k,
        metric="euclidean",
        backend="rust",
        config=cfg,
        ablation=AblationConfig(trishell_eager_fallback=True, use_trishell_anchor_net=False),
        random_state=77,
    ).fit(X)

    assert "trishell" in est_on.result_.regime_used
    assert est_on.result_.converged is True
    oracle_on, _ = _oracle_td(X, est_on.medoid_indices_, "euclidean")
    assert est_on.inertia_ == pytest.approx(oracle_on, rel=1e-11, abs=1e-11)
    assert est_on.inertia_ == pytest.approx(est_off.inertia_, rel=1e-10, abs=1e-10)
    assert len(np.unique(est_on.medoid_indices_)) == k
    assert est_on.result_.n_distance_evals > 0
    assert est_on.result_.n_distance_evals <= est_off.result_.n_distance_evals

    # Explicit suboptimal-init Mode A anchor-net check at default batch_size=64 (n=4200 >= 4000, m_slot >= 1024, d > 32)
    rng_anc = np.random.default_rng(21020)
    c0 = np.zeros(d, dtype=np.float64)
    sub0 = c0.copy()
    sub0[0] += 4.0
    core0 = c0 + rng_anc.normal(0.0, 0.15, size=(30, d))
    sh0 = rng_anc.normal(0.0, 1.0, size=(349, 2))
    sh0 /= np.linalg.norm(sh0, axis=1, keepdims=True)
    sh0_full = np.hstack([2.2 * sh0, rng_anc.normal(0.0, 1e-3, size=(349, d - 2))])

    c1 = np.zeros(d, dtype=np.float64)
    c1[0] = 100.0
    sub1 = c1.copy()
    sub1[0] += 1.0
    core1 = c1 + rng_anc.normal(0.0, 0.1, size=(16, d))
    angles = np.linspace(0.0, 2.0 * np.pi, 1583, endpoint=False)
    sh1_full = np.tile(c1, (1583, 1))
    sh1_full[:, 0] += 2.2 * np.cos(angles)
    sh1_full[:, 1] += 2.2 * np.sin(angles)
    sh1_full[:, 2:] += rng_anc.normal(0.0, 1e-3, size=(1583, d - 2))

    # Place 10 core0 + 86 sh1_full rows in non_medoids[0..96] so batch 0 hits anchor_prune_slot on cluster 1
    rows_anc = [
        sub0[None, :],
        core0[:10],
        sh1_full[:86],
        core0[10:],
        sh0_full,
        sub1[None, :],
        core1,
        sh1_full[86:],
    ]
    idx_sub1 = 1 + 10 + 86 + 20 + 349
    offset = idx_sub1 + 1 + 16 + (1583 - 86)
    other_inits = []
    for j in range(2, k):
        cj = np.zeros(d, dtype=np.float64)
        cj[j % d] = (j + 1) * 100.0
        other_inits.append(offset)
        rows_anc.append(cj + rng_anc.normal(0.0, 0.25, size=(370, d)))
        offset += 370
    X_anc = np.ascontiguousarray(np.vstack(rows_anc), dtype=np.float64)
    assert X_anc.shape == (n, d)
    bad_init = np.array([0, idx_sub1, *other_inits], dtype=np.int64)

    res_anc_on = rs.trishell_fast_pam1(
        X_anc,
        k=k,
        metric="euclidean",
        init=bad_init,
        eager_fallback=True,
        use_anchor_net=True,
        seed=77,
    )
    res_anc_off = rs.trishell_fast_pam1(
        X_anc,
        k=k,
        metric="euclidean",
        init=bad_init,
        eager_fallback=True,
        use_anchor_net=False,
        seed=77,
    )
    meds_on, _, td_on, _, evals_on, reg_on, conv_on, _ = res_anc_on
    meds_off, _, td_off, _, evals_off, reg_off, conv_off, _ = res_anc_off
    assert "trishell" in reg_on and "trishell" in reg_off
    assert conv_on is True and conv_off is True
    assert len(np.unique(meds_on)) == k
    assert len(np.unique(meds_off)) == k
    oracle_anc, _ = _oracle_td(X_anc, meds_on, "euclidean")
    assert td_on == pytest.approx(oracle_anc, rel=1e-11, abs=1e-11)
    assert td_on == pytest.approx(td_off, rel=1e-10, abs=1e-10)
    assert 0 < int(evals_on) <= int(evals_off)


# ---------------------------------------------------------------------------
# BUG-S2-07a, BUG-S2-07b, BUG-S2-07c: Cosine p=2 small-angle & sqeuclidean parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("eps_angle", [1e-6, 1e-7])
def test_s2_07_cosine_small_angle_pairwise_and_trishell_parity(eps_angle: float) -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(207)
    n, k, d = 140, 5, 8
    base = rng.normal(0.0, 1.0, size=(k, d))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    rows = []
    for i in range(n):
        c = base[i % k].copy()
        pert = rng.normal(0.0, eps_angle, size=d)
        rows.append(c + pert)
    X = np.ascontiguousarray(np.vstack(rows), dtype=np.float64)
    # Include exact small-angle pair along canonical axis
    X[0] = np.array([1.0] + [0.0] * (d - 1))
    X[1] = np.array([np.cos(eps_angle), np.sin(eps_angle)] + [0.0] * (d - 2))

    # Pairwise small-angle accuracy against exact trig 2*sin^2(theta/2)
    D_rs = rs.pairwise_distances(X[:8], None, metric="cosine")
    exact_01 = 2.0 * (np.sin(0.5 * eps_angle) ** 2)
    assert D_rs[0, 1] == pytest.approx(exact_01, rel=1e-3, abs=1e-16)
    D_oracle = _oracle_pairwise(X[:8], X[:8], "cosine")
    np.testing.assert_allclose(D_rs, D_oracle, rtol=1e-10, atol=1e-15)

    # TriShell p=2 cosine parity vs fast_pam1 (use_trishell=False)
    init = np.array([0, 11, 37, 73, 113], dtype=np.int64)
    ref = fast_kmedoids.fast_pam1(X, k=k, metric="cosine", init=init, use_trishell=False)
    meds_ts, labels_ts, td_ts, _, _, reg_ts, conv_ts, _ = rs.trishell_fast_pam1(
        X, k=k, metric="cosine", init=init, eager_fallback=False
    )
    assert reg_ts == "regime1_trishell_fast_pam1"
    assert conv_ts is True
    assert td_ts == pytest.approx(ref.total_deviation, rel=1e-10, abs=1e-14)
    oracle_ts, _ = _oracle_td(X, meds_ts, "cosine")
    assert td_ts == pytest.approx(oracle_ts, rel=1e-10, abs=1e-14)
    assert labels_ts.shape == (n,)


def test_s2_07_sqeuclidean_p2_trishell_parity_and_swap_reuse() -> None:
    rs = fastmedoid._fastmedoid_rs
    X = _make_blobs(n=200, k=5, d=8, sep=5.0, seed=2071)
    init = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    ref = fast_kmedoids.fast_pam1(X, k=5, metric="sqeuclidean", init=init, use_trishell=False)
    meds_ts, labels_ts, td_ts, _, _, reg_ts, conv_ts, _ = rs.trishell_fast_pam1(
        X, k=5, metric="sqeuclidean", init=init, eager_fallback=False
    )
    assert reg_ts == "regime1_trishell_fast_pam1"
    assert conv_ts is True
    assert np.array_equal(meds_ts, ref.medoid_indices)
    assert np.array_equal(labels_ts, ref.labels)
    assert td_ts == pytest.approx(ref.total_deviation, rel=1e-10, abs=1e-10)


# ---------------------------------------------------------------------------
# BUG-S1-04a & BUG-S1-04b: FeatureTiled large-b & tol=0.0 DC-offset Kahan accum
# ---------------------------------------------------------------------------


def test_s1_04a_feature_tiled_batched_faster_pam_large_batch_parity() -> None:
    n, k, d = 1200, 16, 12
    X = _make_blobs(n=n, k=k, d=d, sep=7.0, seed=1041)

    cfg_mat = RegimeConfig(
        ram_fraction=0.4,
        batch_size=300,
        trishell_min_n=10_000,
        regime1_max_n=5000,
        regime1_high_d_max_n=5000,
        high_k_min_n=5000,
    )
    cfg_tiled = RegimeConfig(
        ram_fraction=1e-7,
        batch_size=300,
        trishell_min_n=10_000,
        regime1_max_n=5000,
        regime1_high_d_max_n=5000,
        high_k_min_n=5000,
    )

    est_mat = FastMedoid(
        n_clusters=k,
        metric="euclidean",
        method="batched_faster_pam",
        backend="rust",
        config=cfg_mat,
        ablation=AblationConfig(use_trishell=False),
        random_state=42,
    ).fit(X)
    est_tiled = FastMedoid(
        n_clusters=k,
        metric="euclidean",
        method="batched_faster_pam",
        backend="rust",
        config=cfg_tiled,
        ablation=AblationConfig(use_trishell=False),
        random_state=42,
    ).fit(X)

    assert est_tiled.inertia_ == pytest.approx(est_mat.inertia_, rel=1e-11, abs=1e-11)
    assert np.array_equal(est_tiled.medoid_indices_, est_mat.medoid_indices_)
    assert _best_1swap_delta(X, est_tiled.medoid_indices_, "euclidean") >= -1e-9


@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "manhattan"])
def test_s1_04b_feature_tiled_tol_zero_dc_offset_accuracy(metric: str) -> None:
    n, k, d = 1200, 10, 16
    X = _make_blobs(n=n, k=k, d=d, sep=2.0, seed=1042) + 1e5

    cfg_tol0 = RegimeConfig(
        ram_fraction=1e-7,
        tol=0.0,
        trishell_min_n=10_000,
        regime1_max_n=5000,
        regime1_high_d_max_n=5000,
        high_k_min_n=5000,
    )
    cfg_tol9 = RegimeConfig(
        ram_fraction=1e-7,
        tol=1e-9,
        trishell_min_n=10_000,
        regime1_max_n=5000,
        regime1_high_d_max_n=5000,
        high_k_min_n=5000,
    )

    est_0 = FastMedoid(
        n_clusters=k,
        metric=metric,
        method="fast_pam1",
        backend="rust",
        config=cfg_tol0,
        ablation=AblationConfig(use_trishell=False),
        random_state=17,
    ).fit(X)
    est_9 = FastMedoid(
        n_clusters=k,
        metric=metric,
        method="fast_pam1",
        backend="rust",
        config=cfg_tol9,
        ablation=AblationConfig(use_trishell=False),
        random_state=17,
    ).fit(X)

    oracle_0, _ = _oracle_td(X, est_0.medoid_indices_, metric)
    assert est_0.inertia_ == pytest.approx(oracle_0, rel=1e-10, abs=1e-10)
    assert est_0.inertia_ == pytest.approx(est_9.inertia_, rel=1e-10, abs=1e-10)
    assert _best_1swap_delta(X, est_0.medoid_indices_, metric) >= -1e-8


# ---------------------------------------------------------------------------
# BUG-S2-04 & BUG-S2-05: Regime 0 k == 1 (O(nd)) & k == n - 1 (O(n^2))
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["sqeuclidean", "cosine"])
def test_s2_04_regime0_k_eq_1_sqeuclidean_and_cosine_oracle_parity(metric: str) -> None:
    n, d = 800, 12
    X = _make_blobs(n=n, k=4, d=d, sep=3.0, seed=204)
    if metric == "cosine":
        X[0] = 0.0
        X[7] = 1e-17
    w = np.linspace(0.2, 3.0, n, dtype=np.float64)
    w[::11] = 0.0

    # Independent O(n^2) exact 1-medoid brute-force oracle
    D_exact = _oracle_pairwise(X, X, metric)
    costs = w @ D_exact
    best_oracle_idx = int(np.argmin(costs))
    best_oracle_td = float(costs[best_oracle_idx])

    est = FastMedoid(
        n_clusters=1, metric=metric, backend="rust", random_state=204
    ).fit(X, sample_weight=w)
    assert est.result_.regime_used == "regime0_k_eq_1"
    assert est.medoid_indices_.shape == (1,)
    assert est.inertia_ == pytest.approx(best_oracle_td, rel=1e-12, abs=1e-12)
    chosen = int(est.medoid_indices_[0])
    assert float(costs[chosen]) == pytest.approx(best_oracle_td, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("n", [12, 23, 35])
def test_s2_05_regime0_k_eq_n_minus_1_asymmetric_nonzero_diag_precomputed(n: int) -> None:
    rng = np.random.default_rng(205 + n)
    D = rng.uniform(0.5, 10.0, size=(n, n))
    # Deliberately asymmetric and non-zero diagonal
    np.fill_diagonal(D, rng.uniform(0.1, 4.0, size=n))
    w = rng.uniform(0.1, 3.0, size=n)
    w[0] = 0.0

    # Independent brute-force oracle over all n choices of removed point r
    best_td = np.inf
    all_idx = np.arange(n, dtype=np.int64)
    for r in range(n):
        keep = np.delete(all_idx, r)
        td_r = float(np.dot(w, np.min(D[:, keep], axis=1)))
        if td_r < best_td:
            best_td = td_r

    est = FastMedoid(
        n_clusters=n - 1,
        metric="precomputed",
        is_metric=False,
        backend="rust",
        random_state=205,
    ).fit(D, sample_weight=w)

    assert est.result_.regime_used == "regime0_k_eq_n_minus_1"
    assert est.medoid_indices_.shape == (n - 1,)
    assert len(np.unique(est.medoid_indices_)) == n - 1
    assert est.inertia_ == pytest.approx(best_td, rel=1e-12, abs=1e-12)
    oracle_val, _ = _oracle_td(D, est.medoid_indices_, "precomputed", w=w)
    assert oracle_val == pytest.approx(best_td, rel=1e-12, abs=1e-12)


# ---------------------------------------------------------------------------
# BUG-S2-08a & BUG-S2-08b: classic_pam & park_jun on forced FeatureTiled
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine"])
def test_s2_08_classic_pam_and_park_jun_feature_tiled_parity(metric: str) -> None:
    rs = fastmedoid._fastmedoid_rs
    n, k, d = 300, 8, 8
    X = _make_blobs(n=n, k=k, d=d, sep=5.0, seed=208)
    w = np.linspace(0.5, 2.5, n, dtype=np.float64)

    cfg_mat = RegimeConfig(ram_fraction=0.4)
    cfg_tiled = RegimeConfig(ram_fraction=1e-8)

    for method in ("classic_pam", "park_jun"):
        res_mat = rs.solve(
            X, k, metric=metric, method=method, sample_weight=w, seed=208, config=cfg_mat
        )
        res_tiled = rs.solve(
            X, k, metric=metric, method=method, sample_weight=w, seed=208, config=cfg_tiled
        )
        assert np.array_equal(res_tiled[0], res_mat[0])
        assert res_tiled[2] == pytest.approx(res_mat[2], rel=1e-10, abs=1e-10)
        oracle_val, _ = _oracle_td(X, np.asarray(res_tiled[0]), metric, w=w)
        assert res_tiled[2] == pytest.approx(oracle_val, rel=1e-10, abs=1e-10)


def test_s2_08_classic_pam_and_park_jun_asymmetric_precomputed() -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(2088)
    n, k = 80, 6
    D = rng.uniform(0.2, 8.0, size=(n, n))
    np.fill_diagonal(D, 0.0)
    w = rng.uniform(0.5, 2.0, size=n)

    for method in ("classic_pam", "park_jun"):
        res_rs = rs.solve(
            D, k, metric="precomputed", method=method, is_metric=False, sample_weight=w, seed=11
        )
        if method == "classic_pam":
            ref = fast_kmedoids.classic_pam(D, k=k, metric="precomputed", weights=w, is_metric=False)
        else:
            ref = fast_kmedoids.park_jun(D, k=k, metric="precomputed", weights=w, is_metric=False)
        assert res_rs[2] == pytest.approx(ref.total_deviation, rel=1e-10, abs=1e-10)
        assert np.array_equal(res_rs[0], ref.medoid_indices)


# ---------------------------------------------------------------------------
# BUG-S2-09: Materialized f32-centered GEMM (n=1000, d=128, offset=1e5) Higham bound
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean"])
def test_s2_09_materialized_f32_centered_gemm_higham_bound(metric: str) -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(209)
    n, d = 1000, 128
    X = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(n, d)) + 1e5, dtype=np.float64)

    D_auto = rs.pairwise_distances(X, None, metric=metric, precision_mode="auto")
    D_f64 = rs.pairwise_distances(X, None, metric=metric, precision_mode="f64")

    # Independent centered float64 Higham bound check
    mu = np.mean(X, axis=0)
    Xc = X - mu
    max_row_sq = float(np.max(np.sum(Xc * Xc, axis=1)))
    u32 = float(2.0**-24)
    if metric == "sqeuclidean":
        higham_bound = 32.0 * d * u32 * max_row_sq + 1e-8
    else:
        min_pos = float(np.min(D_f64[D_f64 > 0.0]))
        higham_bound = (32.0 * d * u32 * max_row_sq) / max(min_pos, 1.0) + 1e-8

    max_err = float(np.max(np.abs(D_auto - D_f64)))
    assert max_err <= higham_bound, f"Higham error {max_err:.3e} exceeded bound {higham_bound:.3e}"
    assert np.max(np.abs(D_auto - D_f64) / np.maximum(D_f64, 1.0)) <= 1e-4

    # End-to-end FastMedoid(precision_mode="auto") on same offset data
    est_auto = FastMedoid(
        n_clusters=8,
        metric=metric,
        backend="rust",
        ablation=AblationConfig(precision_mode="auto"),
        random_state=209,
    ).fit(X)
    oracle_val, _ = _oracle_td(X, est_auto.medoid_indices_, metric)
    assert est_auto.inertia_ == pytest.approx(oracle_val, rel=1e-5, abs=1e-5)
