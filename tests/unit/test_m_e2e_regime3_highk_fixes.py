# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit and property tests for Regime 3 (SplitMerge-HighK), Snapping, and High-d CUDA fixes.

Covers atomic bug IDs:
- BUG-S1-05a: Regime 3 A1/A2 exact Voronoi label assignment & TD parity vs oracle, plus A3 correctness
- BUG-S1-05b: Adversarial caterpillar / exponentially spaced dataset completes with k unique non-empty medoids
- BUG-S1-05c: Large-k (n=3000, k=2200 > 2048) high_k_medoids returns 2200 unique valid medoids beating random
- BUG-S1-05d & BUG-S2-03: Regime 3 >64 exceeded clusters + sampled branch (total_exact_ops > 1_000_000) diagnostics & Theorem 8 certificate
- BUG-S1-05e: High-k (n=1200, k=60) on replicated Arya 1-swap trap blocks: split_merge_teleports <= 8 and TD <= classic_pam_td
- BUG-S1-06: Certified A1 Regime 3 (n=4800, k=30) with 1 large cluster (>4096 pts) + 29 small clusters
- BUG-S2-06a & BUG-S2-06b: coordinate_median weighted quickselect parity on ties/zeros + weiszfeld & snap_clusters_to_medoids monotone convergence <= 30 iters
- BUG-S3-01a (@pytest.mark.cuda): Regime 3 high-d (n=800, k=30, d=128) on CUDA matches CPU TD <= 1.02x
"""

from __future__ import annotations

import numpy as np
import pytest

import fastmedoid
from fastmedoid import (
    FastMedoid,
    coordinate_median,
    cuda_backend_available,
    has_rust_extension,
    rust_solver_available,
    snap_clusters_to_medoids,
    weiszfeld_geometric_median,
)

pytestmark = pytest.mark.skipif(
    not (has_rust_extension() and rust_solver_available()),
    reason="Compiled _fastmedoid_rs solver required for M_E2E Regime 3 unit tests",
)


def _make_blobs(n: int, k: int, d: int, sep: float = 8.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, sep, size=(k, d))
    assign = np.arange(n) % k
    X = centers[assign] + rng.normal(0.0, 0.45, size=(n, d))
    return np.ascontiguousarray(X[rng.permutation(n)], dtype=np.float64)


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


def _oracle_voronoi_td(
    X_or_D: np.ndarray,
    meds: np.ndarray,
    metric: str,
    w: np.ndarray | None = None,
    chunk_size: int = 512,
) -> tuple[float, np.ndarray, np.ndarray]:
    n = X_or_D.shape[0]
    w64 = np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    if metric == "precomputed":
        sub = X_or_D[:, meds]
        labels = np.argmin(sub, axis=1).astype(np.int64)
        d1 = sub[np.arange(n), labels]
        return float(np.dot(w64, d1)), labels, d1
    M = X_or_D[meds]
    labels = np.empty(n, dtype=np.int64)
    d1 = np.empty(n, dtype=np.float64)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        d_blk = _oracle_pairwise(X_or_D[s:e], M, metric)
        lbl = np.argmin(d_blk, axis=1)
        labels[s:e] = lbl
        d1[s:e] = d_blk[np.arange(e - s), lbl]
    return float(np.dot(w64, d1)), labels, d1


def _assert_exact_voronoi_and_td(
    X_or_D: np.ndarray,
    meds: np.ndarray,
    labels: np.ndarray,
    td: float,
    metric: str,
    w: np.ndarray | None = None,
) -> None:
    n = X_or_D.shape[0]
    k = len(meds)
    assert len(np.unique(meds)) == k
    assert np.all((meds >= 0) & (meds < n))
    assert labels.shape == (n,)
    assert np.all((labels >= 0) & (labels < k))

    oracle_td, _, oracle_d1 = _oracle_voronoi_td(X_or_D, meds, metric, w=w)
    assert td == pytest.approx(oracle_td, rel=1e-10, abs=1e-10)

    # Verify 100% of points are assigned to a true nearest medoid (tie-safe)
    for s in range(0, n, 512):
        e = min(n, s + 512)
        if metric == "precomputed":
            d_blk = X_or_D[s:e][:, meds]
        else:
            d_blk = _oracle_pairwise(X_or_D[s:e], X_or_D[meds], metric)
        assigned_d = d_blk[np.arange(e - s), labels[s:e]]
        np.testing.assert_allclose(assigned_d, oracle_d1[s:e], rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# BUG-S1-05a: Regime 3 Voronoi label assignment & TD parity across A1, A2, A3
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("metric", "is_metric"),
    [
        ("euclidean", None),
        ("manhattan", None),
        ("chebyshev", None),
        ("sqeuclidean", None),
        ("cosine", None),
        ("euclidean", False),
        ("chebyshev", False),
        ("cosine", False),
    ],
)
def test_s1_05a_regime3_voronoi_labels_and_td_a1_a2_a3(
    metric: str, is_metric: bool | None
) -> None:
    rs = fastmedoid._fastmedoid_rs
    n, k, d = 700, 28, 8
    X = _make_blobs(n=n, k=k, d=d, sep=6.0, seed=1051)
    if metric == "cosine":
        X[0] = 0.0
        X[1] = 1e-16
    w = np.linspace(0.3, 2.5, n, dtype=np.float64)
    w[::13] = 0.0

    est = FastMedoid(
        n_clusters=k,
        metric=metric,
        method="high_k",
        is_metric=is_metric,
        backend="rust",
        random_state=1051,
    ).fit(X, sample_weight=w)
    assert est.result_.regime_used == "regime3_high_k"
    _assert_exact_voronoi_and_td(X, est.medoid_indices_, est.labels_, est.inertia_, metric, w=w)

    # Also test direct _fastmedoid_rs.high_k_medoids parity
    res_rs = rs.high_k_medoids(
        X, k, metric=metric, sample_weight=w, is_metric=is_metric, random_state=1051
    )
    assert res_rs[5] == "regime3_high_k"
    assert res_rs[6] is True
    _assert_exact_voronoi_and_td(X, res_rs[0], res_rs[1], res_rs[2], metric, w=w)


def test_s1_05a_regime3_precomputed_a3_non_metric() -> None:
    rng = np.random.default_rng(10519)
    n, k = 520, 24
    X = _make_blobs(n=n, k=k, d=6, sep=6.0, seed=10519)
    D = _oracle_pairwise(X, X, "sqeuclidean")  # violates triangle inequality (A3)
    # Add mild asymmetry to verify A3 blocked scan handles arbitrary non-negative D
    D = D + rng.uniform(0.0, 0.05, size=(n, n))
    np.fill_diagonal(D, 0.0)

    est = FastMedoid(
        n_clusters=k,
        metric="precomputed",
        is_metric=False,
        method="high_k",
        backend="rust",
        random_state=19,
    ).fit(D)
    assert est.result_.regime_used == "regime3_high_k"
    _assert_exact_voronoi_and_td(D, est.medoid_indices_, est.labels_, est.inertia_, "precomputed")


# ---------------------------------------------------------------------------
# BUG-S1-05b: Adversarial caterpillar / exponentially spaced dataset
# ---------------------------------------------------------------------------


def test_s1_05b_regime3_adversarial_caterpillar_exponential_spacing() -> None:
    rng = np.random.default_rng(1052)
    n, k, d = 1200, 60, 8
    # Heavy dense core + exponentially spaced chain clusters along axis 0
    rows: list[np.ndarray] = []
    # Dense core of 600 points
    rows.append(rng.normal(0.0, 0.05, size=(600, d)))
    # 59 exponentially spaced tail groups (size ~10 each, spacing 2^0 .. 2^25 scaled)
    remaining = n - 600
    n_tail = k - 1
    per = remaining // n_tail
    for j in range(n_tail):
        cnt = per if j < n_tail - 1 else (remaining - per * (n_tail - 1))
        center = np.zeros(d, dtype=np.float64)
        center[0] = 1.5 ** (j + 1)
        rows.append(center + rng.normal(0.0, 0.02, size=(cnt, d)))
    X = np.ascontiguousarray(np.vstack(rows), dtype=np.float64)

    est = FastMedoid(
        n_clusters=k,
        metric="euclidean",
        method="high_k",
        backend="rust",
        random_state=42,
    ).fit(X)
    assert est.result_.regime_used == "regime3_high_k"
    assert est.medoid_indices_.shape == (k,)
    assert len(np.unique(est.medoid_indices_)) == k
    assert len(np.unique(est.labels_)) == k
    _assert_exact_voronoi_and_td(X, est.medoid_indices_, est.labels_, est.inertia_, "euclidean")


# ---------------------------------------------------------------------------
# BUG-S1-05c: Large-k (n=3000, k=2200 > 2048) high_k_medoids beats random
# ---------------------------------------------------------------------------


def test_s1_05c_regime3_large_k_over_2048_unique_medoids_beats_random() -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(1053)
    n, k, d = 3000, 2200, 6
    X = np.ascontiguousarray(rng.normal(0.0, 2.0, size=(n, d)), dtype=np.float64)

    meds, labels, td, _, _, regime_used, conv, _ = rs.high_k_medoids(
        X, k, metric="euclidean", random_state=42
    )
    assert regime_used == "regime3_high_k"
    assert conv is True
    assert meds.shape == (k,)
    assert len(np.unique(meds)) == k
    assert np.all((meds >= 0) & (meds < n))
    _assert_exact_voronoi_and_td(X, meds, labels, td, "euclidean")

    # Compare against random k-medoid selection
    rand_meds = rng.choice(n, size=k, replace=False)
    rand_td, _, _ = _oracle_voronoi_td(X, rand_meds, "euclidean")
    assert td < rand_td, f"Expected high_k TD ({td:.4f}) < random TD ({rand_td:.4f})"


# ---------------------------------------------------------------------------
# BUG-S1-05d & BUG-S2-03: >64 exceeded clusters & sampled Stage 4 branch
# ---------------------------------------------------------------------------


def test_s1_05d_and_s2_03_stage4_exceeded_clusters_and_sampled_branch() -> None:
    rs = fastmedoid._fastmedoid_rs

    # Case 1 (BUG-S1-05d): >64 exceeded clusters with total_exact_ops <= 1_000_000
    # Unshuffled 12-pt blobs: cluster 0 has tiny weight so 99 > 64 clusters exceed min_rem
    n1, k1, d1 = 1200, 100, 6
    rng1 = np.random.default_rng(1054)
    centers1 = rng1.normal(0.0, 8.0, size=(k1, d1))
    assign1 = np.repeat(np.arange(k1), n1 // k1)
    X1 = np.ascontiguousarray(
        centers1[assign1] + rng1.normal(0.0, 0.45, size=(n1, d1)), dtype=np.float64
    )
    w1 = np.full(n1, 10.0, dtype=np.float64)
    w1[: n1 // k1] = 1e-4
    res1 = rs.high_k_medoids(X1, k1, metric="euclidean", sample_weight=w1, random_state=42)
    meds1, labels1, td1, _, evals1, reg1, conv1, diag1 = res1
    assert reg1 == "regime3_high_k"
    assert conv1 is True
    _assert_exact_voronoi_and_td(X1, meds1, labels1, td1, "euclidean", w=w1)

    for key in (
        "split_merge_min_removal_loss",
        "split_merge_max_gain_split",
        "split_merge_certificate_gap",
        "split_merge_teleports",
        "split_merge_certified",
    ):
        assert key in diag1
    assert np.isfinite(float(diag1["split_merge_min_removal_loss"]))
    assert np.isfinite(float(diag1["split_merge_max_gain_split"]))
    assert float(diag1["split_merge_min_removal_loss"]) >= -1e-12
    assert float(diag1["split_merge_max_gain_split"]) >= 0.0
    assert float(diag1["split_merge_certificate_gap"]) >= 0.0
    assert 0.0 <= float(diag1["split_merge_teleports"]) <= 8.0
    assert 0 < int(evals1) < 2 * n1 * n1
    if diag1["split_merge_certified"]:
        assert float(diag1["split_merge_max_gain_split"]) <= (
            float(diag1["split_merge_min_removal_loss"]) + 1e-6 * max(1.0, td1)
        )

    # Case 2 (BUG-S2-03): Force Stage 4 sampled branch (total_exact_ops > 1_000_000)
    # Two large dispersed clusters (~1050 pts each -> >2M pair ops) + 58 small tight clusters
    rng = np.random.default_rng(203)
    d2 = 6
    parts = [
        rng.normal(0.0, 2.0, size=(1050, d2)),
        np.array([100.0, 0.0, 0.0, 0.0, 0.0, 0.0]) + rng.normal(0.0, 2.0, size=(1050, d2)),
    ]
    for j in range(58):
        c = np.zeros(d2, dtype=np.float64)
        c[0] = 200.0 + 30.0 * j
        parts.append(c + rng.normal(0.0, 0.01, size=(10, d2)))
    X2 = np.ascontiguousarray(np.vstack(parts), dtype=np.float64)
    n2 = len(X2)
    w2 = np.ones(n2, dtype=np.float64)
    w2[2100:] = 1e-4  # tiny removal loss on small clusters so large clusters exceed

    res2 = rs.high_k_medoids(X2, 60, metric="euclidean", sample_weight=w2, random_state=203)
    meds2, labels2, td2, _, evals2, reg2, conv2, diag2 = res2
    assert reg2 == "regime3_high_k"
    assert conv2 is True
    _assert_exact_voronoi_and_td(X2, meds2, labels2, td2, "euclidean", w=w2)
    for key in (
        "split_merge_min_removal_loss",
        "split_merge_max_gain_split",
        "split_merge_certificate_gap",
        "split_merge_teleports",
        "split_merge_certified",
    ):
        assert key in diag2
    assert float(diag2["split_merge_min_removal_loss"]) >= -1e-12
    assert float(diag2["split_merge_max_gain_split"]) >= 0.0
    assert np.isfinite(float(diag2["split_merge_certificate_gap"]))
    assert float(diag2["split_merge_certificate_gap"]) >= 0.0
    assert 0.0 <= float(diag2["split_merge_teleports"]) <= 8.0
    assert 0 < int(evals2) < 2 * n2 * n2


# ---------------------------------------------------------------------------
# BUG-S1-05e: High-k (n=1200, k=60) replicated Arya 1-swap trap escape <= 8
# ---------------------------------------------------------------------------


def _make_arya_trap_plus_blobs(n: int = 1200, k: int = 60, seed: int = 1055) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = np.array(
        [
            [1.0, 0.0],
            [8.0, -2.0],
            [-1.0, 1.0],
            [-8.0, 5.0],
            [-5.0, 3.0],
            [-9.0, 8.0],
        ],
        dtype=np.float64,
    )
    w_base = [3, 5, 7, 2, 5, 9]
    rows: list[np.ndarray] = []
    # 14 replicated Arya 1-swap trap blocks (> 8 cap: 28 medoids, 14*31 = 434 points)
    n_arya_blocks = 14
    for b in range(n_arya_blocks):
        off = np.array([b * 1000.0, 0.0], dtype=np.float64)
        for p_idx, cnt in enumerate(w_base):
            for _ in range(cnt):
                rows.append(pts[p_idx] + off + rng.normal(0.0, 1e-4, size=2))

    # Remaining 32 well-separated Gaussian blobs filling up to n=1200
    n_blobs = k - 2 * n_arya_blocks
    rem = n - len(rows)
    per = rem // n_blobs
    for j in range(n_blobs):
        cnt = per if j < n_blobs - 1 else (rem - per * (n_blobs - 1))
        center = np.array([10_000.0 + j * 100.0, 0.0], dtype=np.float64)
        rows.append(center + rng.normal(0.0, 0.25, size=(cnt, 2)))
    return np.ascontiguousarray(np.vstack(rows), dtype=np.float64)


def test_s1_05e_regime3_arya_1swap_trap_teleports_le_8_and_beats_classic_pam() -> None:
    X = _make_arya_trap_plus_blobs(n=1200, k=60, seed=1055)

    est_hk = FastMedoid(
        n_clusters=60,
        metric="euclidean",
        method="high_k",
        backend="rust",
        random_state=1055,
    ).fit(X)
    est_pam = FastMedoid(
        n_clusters=60,
        metric="euclidean",
        method="classic_pam",
        backend="rust",
        random_state=1055,
    ).fit(X)

    assert est_hk.result_.regime_used == "regime3_high_k"
    assert int(est_hk.result_.diagnostics["split_merge_teleports"]) <= 8
    _assert_exact_voronoi_and_td(
        X, est_hk.medoid_indices_, est_hk.labels_, est_hk.inertia_, "euclidean"
    )
    assert est_hk.inertia_ <= est_pam.inertia_ + 1e-6


# ---------------------------------------------------------------------------
# BUG-S1-06: Certified A1 Regime 3 with 1 large cluster (>4096) + 29 small
# ---------------------------------------------------------------------------


def test_s1_06_regime3_one_large_cluster_and_29_small_clusters_quality() -> None:
    rng = np.random.default_rng(106)
    k, d = 30, 8
    large_n = 4220
    small_n = 20  # 29 * 20 = 580; 4220 + 580 = 4800

    parts = [rng.normal(0.0, 0.6, size=(large_n, d))]
    for j in range(1, k):
        c = np.zeros(d, dtype=np.float64)
        c[0] = j * 40.0
        parts.append(c + rng.normal(0.0, 0.3, size=(small_n, d)))
    X = np.ascontiguousarray(np.vstack(parts), dtype=np.float64)

    est = FastMedoid(
        n_clusters=k,
        metric="euclidean",
        method="high_k",
        backend="rust",
        random_state=106,
    ).fit(X)
    est_nosnap = FastMedoid(
        n_clusters=k,
        metric="euclidean",
        method="high_k",
        backend="rust",
        ablation=fastmedoid.AblationConfig(use_snapping=False),
        random_state=106,
    ).fit(X)
    est_small_only = FastMedoid(
        n_clusters=k - 1,
        metric="euclidean",
        method="high_k",
        backend="rust",
        random_state=106,
    ).fit(X[large_n:])

    assert est.result_.regime_used == "regime3_high_k"
    assert est.medoid_indices_.shape == (k,)
    assert len(np.unique(est.medoid_indices_)) == k
    _assert_exact_voronoi_and_td(X, est.medoid_indices_, est.labels_, est.inertia_, "euclidean")

    # Selective large_slots snapping saves work vs un-snapped 4220^2 trimed and full n^2
    assert 0 < est.result_.n_distance_evals < (len(X) * len(X)) // 8
    assert est.result_.n_distance_evals < est_nosnap.result_.n_distance_evals

    # Verify per-cluster 1-medoid quality: large cluster >4096 & small clusters exact vs small-only baseline
    large_med_slot = int(est.labels_[0])
    large_members = np.where(est.labels_ == large_med_slot)[0]
    assert len(large_members) > 4096
    small_cost_sum = 0.0
    for j in range(1, k):
        row_start = large_n + (j - 1) * small_n
        row_end = row_start + small_n
        block = X[row_start:row_end]
        D_blk = _oracle_pairwise(block, block, "euclidean")
        exact_1m = float(np.min(np.sum(D_blk, axis=1)))
        small_cost_sum += exact_1m
        slot = int(est.labels_[row_start])
        med_pt = X[est.medoid_indices_[slot] : est.medoid_indices_[slot] + 1]
        assigned_cost = float(np.sum(_oracle_pairwise(block, med_pt, "euclidean")))
        assert assigned_cost == pytest.approx(exact_1m, rel=1e-9, abs=1e-9)
    assert est_small_only.inertia_ == pytest.approx(small_cost_sum, rel=1e-9, abs=1e-9)


# ---------------------------------------------------------------------------
# BUG-S2-06a & BUG-S2-06b: Weighted quickselect median & Weiszfeld/Snap <= 30
# ---------------------------------------------------------------------------


def test_s2_06a_coordinate_median_ties_and_zero_weights_parity() -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(2061)
    m, d = 400, 12
    # Heavy ties + continuous features
    X = rng.integers(-5, 6, size=(m, d)).astype(np.float64)
    X[:, -2:] = rng.normal(0.0, 2.0, size=(m, 2))
    w = rng.uniform(0.1, 5.0, size=m)
    w[::4] = 0.0  # 25% zero weights
    w[1] = 50.0  # heavy weight creating exact half_w tie potential

    # Exact sorted weighted median oracle
    half_w = 0.5 * float(np.sum(w))
    oracle = np.empty(d, dtype=np.float64)
    for u in range(d):
        col = X[:, u]
        order = np.argsort(col, kind="mergesort")
        cw = np.cumsum(w[order])
        idx = int(np.searchsorted(cw, half_w, side="left"))
        idx = min(idx, m - 1)
        oracle[u] = col[order[idx]]

    got = coordinate_median(X, weights=w)
    np.testing.assert_allclose(got, oracle, rtol=1e-12, atol=1e-12)

    # Also verify Rust snap_clusters_to_medoids(metric="manhattan") on heavy ties + zero weights
    labels = np.repeat(np.arange(4, dtype=np.int64), m // 4)
    bad_init = np.array([0, 100, 200, 300], dtype=np.int64)
    td_before, _, _ = _oracle_voronoi_td(X, bad_init, "manhattan", w=w)
    snapped_rs = rs.snap_clusters_to_medoids(
        X, labels, bad_init, metric="manhattan", sample_weight=w, seed=2061
    )
    assert len(np.unique(snapped_rs)) == 4
    td_after, _, _ = _oracle_voronoi_td(X, snapped_rs, "manhattan", w=w)
    assert td_after <= td_before + 1e-12


def test_s2_06b_weiszfeld_and_snap_monotone_convergence_within_tw_30() -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(2062)
    m, d = 300, 10
    X = rng.normal(0.0, 3.0, size=(m, d))
    X[0] = np.array([50.0] + [0.0] * (d - 1))  # outlier
    w = rng.uniform(0.5, 3.0, size=m)
    w[::10] = 0.0

    objs = []
    for iters in (1, 5, 10, 20, 30):
        z = weiszfeld_geometric_median(X, weights=w, tol=1e-12, max_iter=iters)
        obj = float(np.sum(w * np.linalg.norm(X - z[None, :], axis=1)))
        objs.append(obj)

    for prev, nxt in zip(objs, objs[1:]):
        assert nxt <= prev + 1e-10

    z_100 = weiszfeld_geometric_median(X, weights=w, tol=1e-12, max_iter=100)
    obj_100 = float(np.sum(w * np.linalg.norm(X - z_100[None, :], axis=1)))
    assert objs[-1] <= obj_100 + 1e-6

    # snap_clusters_to_medoids monotone improvement across euclidean & manhattan
    X_cl = _make_blobs(n=400, k=5, d=8, sep=7.0, seed=2062)
    # Construct deliberately non-central current medoids with Voronoi-consistent labels
    bad_meds = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    for metric in ("euclidean", "manhattan", "sqeuclidean", "cosine", "chebyshev"):
        td_init, labels, _ = _oracle_voronoi_td(X_cl, bad_meds, metric)
        snapped_py = snap_clusters_to_medoids(
            X_cl, labels, bad_meds, metric=metric, rng=2062
        )
        snapped_rs = rs.snap_clusters_to_medoids(
            X_cl, labels, bad_meds, metric=metric, seed=2062
        )
        assert len(np.unique(snapped_py)) == 5
        assert len(np.unique(snapped_rs)) == 5
        td_py, _, _ = _oracle_voronoi_td(X_cl, snapped_py, metric)
        td_rs, _, _ = _oracle_voronoi_td(X_cl, snapped_rs, metric)
        assert td_py <= td_init + 1e-10
        assert td_rs <= td_init + 1e-10


# ---------------------------------------------------------------------------
# BUG-S3-01a: Regime 3 high-d (n=800, k=30, d=128) CUDA vs CPU parity
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "cosine"])
def test_s3_01a_regime3_high_d_cuda_runs_on_cuda_and_matches_cpu_td(metric: str) -> None:
    if not cuda_backend_available():
        pytest.skip("CUDA device required")

    n, k, d = 800, 30, 128
    X = _make_blobs(n=n, k=k, d=d, sep=5.0, seed=301)

    est_cu = FastMedoid(
        n_clusters=k,
        metric=metric,
        method="high_k",
        device="cuda",
        backend="auto",
        random_state=301,
    ).fit(X)
    est_cpu = FastMedoid(
        n_clusters=k,
        metric=metric,
        method="high_k",
        device="cpu",
        backend="rust",
        random_state=301,
    ).fit(X)

    assert est_cu.backend_used_ == "cuda"
    assert est_cu.result_.regime_used == "regime3_high_k"
    _assert_exact_voronoi_and_td(X, est_cu.medoid_indices_, est_cu.labels_, est_cu.inertia_, metric)
    assert est_cu.inertia_ <= 1.02 * est_cpu.inertia_ + 1e-2
