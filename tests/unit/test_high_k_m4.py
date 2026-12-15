# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for M4 SplitMerge-HighK (Theorem 8) and GeoBanditMedoids Regime 3 integration."""

from __future__ import annotations

import numpy as np

from fastmedoid._v2_legacy import exact, high_k, pruning
from fastmedoid._v2_legacy.backends import tiled_pairwise_distances
from fastmedoid._v2_legacy.router import GeoBanditMedoids
from fastmedoid._v2_legacy.types import RegimeConfig


def _eval_td(
    X_or_D: np.ndarray,
    meds: np.ndarray,
    metric: str = "euclidean",
    w: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    n = X_or_D.shape[0]
    wt = np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    if metric == "precomputed":
        D_sub = np.asarray(X_or_D[:, meds], dtype=np.float64)
    else:
        D_sub = np.asarray(
            tiled_pairwise_distances(X_or_D, X_or_D[meds], metric=metric, device="cpu"),
            dtype=np.float64,
        )
    labels = np.argmin(D_sub, axis=1).astype(np.int64)
    d1 = D_sub[np.arange(n), labels]
    return float(np.dot(wt, d1)), labels


def test_split_merge_theorem8_teleport_and_fixed_point_certificate():
    # Construct k=20 clusters where 2 clusters are split across 2 distant sub-modes (160 pts each)
    # and 2 clusters are nearly redundant pairs -> SplitMerge Teleport must relocate medoids
    # and satisfy Theorem 8's fixed-point bound max Gain_split <= min DeltaTD^{-m_i} + tau.
    rng = np.random.default_rng(701)
    parts = []
    # 16 normal clusters
    for c in range(16):
        center = np.zeros(8, dtype=np.float64)
        center[0] = c * 30.0
        parts.append(center + rng.normal(0.0, 0.25, size=(30, 8)))
    # 2 split double-mode clusters at large separation
    for c in range(2):
        base = 600.0 + c * 100.0
        parts.append(np.array([base, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) + rng.normal(0.0, 0.2, size=(40, 8)))
        parts.append(np.array([base + 25.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) + rng.normal(0.0, 0.2, size=(40, 8)))
    X = np.vstack(parts)

    for metric in ("euclidean", "manhattan", "sqeuclidean", "cosine"):
        X_in = X.copy()
        if metric == "cosine":
            # Distinct directional clusters + split double-mode clusters for cosine
            cos_parts = []
            for c in range(16):
                dir_c = np.zeros(8, dtype=np.float64)
                dir_c[c % 8] = 1.0 if c < 8 else -1.0
                cos_parts.append(dir_c + rng.normal(0.0, 0.03, size=(30, 8)))
            for c in range(2):
                d1_v = np.zeros(8, dtype=np.float64)
                d1_v[c] = 1.0
                d1_v[c + 2] = 0.5
                d2_v = np.zeros(8, dtype=np.float64)
                d2_v[c] = 1.0
                d2_v[c + 4] = 0.8
                cos_parts.append(d1_v + rng.normal(0.0, 0.02, size=(40, 8)))
                cos_parts.append(d2_v + rng.normal(0.0, 0.02, size=(40, 8)))
            X_in = np.vstack(cos_parts)
            X_in /= np.linalg.norm(X_in, axis=1, keepdims=True)
        res = high_k.high_k_medoids(X_in, k=20, metric=metric, knn_k=8, rng=701)
        ref_td, _ = _eval_td(X_in, res.medoid_indices, metric=metric)
        assert np.isclose(res.total_deviation, ref_td, rtol=1e-4, atol=1e-5)
        diag = res.diagnostics
        assert "split_merge_min_removal_loss" in diag
        assert "split_merge_max_gain_split" in diag
        assert "split_merge_certificate_gap" in diag
        assert "split_merge_teleports" in diag
        assert "split_merge_certified" in diag
        if diag["split_merge_certified"] == 1.0:
            assert diag["split_merge_certificate_gap"] <= 1e-9 * max(1.0, res.total_deviation) + 1e-12


def test_split_merge_intracluster_relocation_case():
    # Direct test of Theorem 8's i == n1(c) intra-cluster relocation branch:
    # A dense secondary sub-mode inside cluster 0 has Gain_split > DeltaTD^{-m_0},
    # while cluster 0's old sub-mode is near medoid 2 (so DeltaTD^{-m_0} is small)
    # and clusters 1 & 2 have larger removal losses -> best swap replaces slot 0 (i == n1(c)).
    rng = np.random.default_rng(702)
    X_c0_old = np.array([0.0, 0.0]) + rng.normal(0.0, 0.05, size=(5, 2))
    X_c0_dense = np.array([20.0, 0.0]) + rng.normal(0.0, 0.05, size=(40, 2))
    X_c1 = np.array([0.0, 100.0]) + rng.normal(0.0, 0.05, size=(30, 2))
    X_c2 = np.array([0.0, -8.0]) + rng.normal(0.0, 0.05, size=(30, 2))
    X = np.vstack([X_c0_old, X_c0_dense, X_c1, X_c2])
    n = len(X)
    w = np.ones(n, dtype=np.float64)

    provider = exact._TiledFeatureProvider(X, metric="euclidean", device="cpu")
    medoids = np.array([0, 45, 75], dtype=np.int64)  # slot 0 at [0,0], slot 1 at [0,100], slot 2 at [0,-8]
    n1, n2, d1, d2 = high_k._nearest_two_direct(provider, X, "euclidean", medoids)
    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[medoids] = True

    min_rem, max_gain, c_split, rem_losses, cert_fp = high_k._evaluate_split_candidates(
        provider=provider,
        X_arr=X,
        metric="euclidean",
        n1=n1,
        d1=d1,
        d2=d2,
        w=w,
        is_medoid=is_medoid,
        k_int=3,
        tau=1e-9 * max(1.0, float(np.dot(w, d1))),
        rng_gen=rng,
    )
    assert cert_fp is False
    assert max_gain > min_rem
    assert np.any((c_split >= 5) & (c_split < 45))
    best_slot, best_cand, best_delta, _ = provider.batched_swap_deltas(
        medoids, c_split, n1, d1, d2, w, rem_losses
    )
    assert best_slot == 0  # intra-cluster relocation i == n1(c)
    assert 5 <= best_cand < 45
    assert best_delta <= rem_losses[best_slot] - max_gain + 1e-7


def test_high_k_exact_r1_sqeuclidean_and_r2_zero_norm_cosine_snapping():
    rng = np.random.default_rng(703)
    # Cosine with mixed zero-norm cluster where zero vector strictly wins (W_{j,0} > <v_bar, x_hat_{c+}>)
    # and another cluster where non-zero vector wins.
    X_zero_cluster = np.vstack(
        [
            np.zeros((15, 6), dtype=np.float64),
            np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 3),
            np.array([[-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 3),
        ]
    )
    X_pos = np.vstack(
        [
            np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]) + rng.normal(0.0, 0.02, size=(20, 6)),
            np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]) + rng.normal(0.0, 0.02, size=(20, 6)),
            np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]) + rng.normal(0.0, 0.02, size=(20, 6)),
        ]
    )
    X_cos = np.vstack([X_zero_cluster, X_pos])
    res_cos = high_k.high_k_medoids(X_cos, k=4, metric="cosine", knn_k=3, rng=703)
    td_cos, _ = _eval_td(X_cos, res_cos.medoid_indices, metric="cosine")
    assert np.isclose(res_cos.total_deviation, td_cos, rtol=1e-6, atol=1e-8)
    # Zero vector (indices 0..14) must be selected as medoid of the zero-dominated cluster
    assert np.any(res_cos.medoid_indices < 15)

    # Exact r=1 sqeuclidean per-cluster optimality
    X_sq = np.vstack([rng.normal(loc=15.0 * j, scale=0.4, size=(30, 5)) for j in range(12)])
    res_sq = high_k.high_k_medoids(X_sq, k=12, metric="sqeuclidean", knn_k=6, rng=703)
    for c in range(12):
        members = np.where(res_sq.labels == c)[0]
        if len(members) <= 1:
            continue
        D_m = tiled_pairwise_distances(X_sq[members], X_sq[members], metric="sqeuclidean", device="cpu")
        best_c_cost = float(np.min(np.sum(D_m, axis=0)))
        assigned = int(res_sq.medoid_indices[c])
        assigned_cost = float(
            np.sum(tiled_pairwise_distances(X_sq[members], X_sq[assigned : assigned + 1], metric="sqeuclidean", device="cpu"))
        )
        assert assigned_cost <= best_c_cost + 1e-8


def test_high_k_csr_batch_threshold_precomputed_and_a3_unpruned(monkeypatch):
    rng = np.random.default_rng(704)
    X = np.vstack([rng.normal(loc=12.0 * j, scale=0.35, size=(25, 5)) for j in range(16)])

    # (1) small_cluster_batch_threshold=10 triggers both batched_1medoid_exact (<=10) & trimed (>10)
    res_thr = high_k.high_k_medoids(
        X, k=16, metric="euclidean", knn_k=6, rng=704, small_cluster_batch_threshold=10
    )
    td_thr, _ = _eval_td(X, res_thr.medoid_indices, metric="euclidean")
    assert np.isclose(res_thr.total_deviation, td_thr, rtol=1e-6, atol=1e-7)
    for c in range(16):
        members = np.where(res_thr.labels == c)[0]
        if len(members) <= 1:
            continue
        _, best_local = pruning.trimed_1medoid(X[members], metric="euclidean", is_metric=True)
        assigned = int(res_thr.medoid_indices[c])
        d_col = tiled_pairwise_distances(X[members], X[assigned : assigned + 1], metric="euclidean", device="cpu")[:, 0]
        assert float(np.sum(d_col)) <= best_local + 1e-6

    # (2) Certified precomputed matrix exercises simd_kernels.batched_1medoid_small precomputed path
    D_cert = tiled_pairwise_distances(X, X, metric="euclidean", device="cpu")
    res_pre_cert = high_k.high_k_medoids(
        D_cert, k=16, metric="precomputed", knn_k=6, is_metric=True, rng=704
    )
    td_pre, _ = _eval_td(D_cert, res_pre_cert.medoid_indices, metric="precomputed")
    assert np.isclose(res_pre_cert.total_deviation, td_pre, rtol=1e-8, atol=1e-9)

    # (3) A3 gate: is_metric=False MUST NOT invoke trimed_1medoid or batched_1medoid_exact
    def _forbid(*args, **kwargs):  # pragma: no cover
        raise AssertionError("Triangle-inequality 1-medoid pruning forbidden under is_metric=False")

    monkeypatch.setattr(high_k, "trimed_1medoid", _forbid)
    monkeypatch.setattr(high_k, "batched_1medoid_exact", _forbid)

    D_asym = rng.uniform(0.5, 5.0, size=(120, 120))
    np.fill_diagonal(D_asym, 0.0)
    res_a3_pre = high_k.high_k_medoids(
        D_asym, k=15, metric="precomputed", knn_k=5, is_metric=False, rng=704
    )
    td_a3_pre, _ = _eval_td(D_asym, res_a3_pre.medoid_indices, metric="precomputed")
    assert np.isclose(res_a3_pre.total_deviation, td_a3_pre, atol=1e-9)

    res_a3_feat = high_k.high_k_medoids(
        X, k=16, metric="euclidean", knn_k=6, is_metric=False, rng=704
    )
    td_a3_feat, _ = _eval_td(X, res_a3_feat.medoid_indices, metric="euclidean")
    assert np.isclose(res_a3_feat.total_deviation, td_a3_feat, atol=1e-7)


def test_high_k_duplicates_diagnostics_weights_float32_and_router_regime3():
    rng = np.random.default_rng(705)
    X_base = np.vstack([rng.normal(loc=10.0 * j, scale=0.3, size=(8, 4)) for j in range(25)])
    X_dup = np.vstack([X_base, X_base[:50]])  # u = 200 < n = 250
    w_dup = rng.uniform(0.2, 3.0, size=len(X_dup))
    w_dup[:10] = 0.0

    res_dup = high_k.high_k_medoids(X_dup, k=25, metric="euclidean", weights=w_dup, rng=705)
    td_dup, _ = _eval_td(X_dup, res_dup.medoid_indices, metric="euclidean", w=w_dup)
    assert np.isclose(res_dup.total_deviation, td_dup, rtol=1e-6, atol=1e-7)
    assert "split_merge_certified" in res_dup.diagnostics

    # u <= k duplicate short-circuit diagnostics
    X_small_u = np.repeat(X_base[:6], 5, axis=0)
    res_uk = high_k.high_k_medoids(X_small_u, k=10, metric="euclidean", rng=705)
    assert res_uk.total_deviation == 0.0
    assert res_uk.diagnostics["split_merge_certified"] == 1.0

    # GeoBanditMedoids Regime 3 routing thresholds: high_k_min_n & ceil(sqrt(n))
    X_r3 = np.vstack([rng.normal(loc=10.0 * j, scale=0.3, size=(20, 4)) for j in range(30)])  # n=600, k=25 >= ceil(sqrt(600))=25
    est_r3 = GeoBanditMedoids(
        n_clusters=25,
        metric="euclidean",
        random_state=705,
        config=RegimeConfig(high_k_min_n=500, small_cluster_batch_threshold=16),
    ).fit(X_r3.astype(np.float32))
    assert est_r3.result_.regime_used == "regime3_high_k"
    assert "split_merge_certified" in est_r3.result_.diagnostics

    # Raising high_k_min_n above n keeps k=25 in Regime 1
    est_r1 = GeoBanditMedoids(
        n_clusters=25,
        metric="euclidean",
        random_state=705,
        config=RegimeConfig(high_k_min_n=1000),
    ).fit(X_r3)
    assert "regime1" in est_r1.result_.regime_used


def _exhaustive_theorem8_check(
    X: np.ndarray,
    meds: np.ndarray,
    metric: str = "euclidean",
    tol: float = 1e-9,
) -> tuple[bool, float, float]:
    n = X.shape[0]
    w = np.ones(n, dtype=np.float64)
    prov = exact._TiledFeatureProvider(X, metric=metric, device="cpu")
    n1, _, d1, d2 = prov.nearest_two(meds)
    td = float(np.sum(d1))
    tau = tol * max(1.0, td)
    rem = exact._compute_removal_losses(n1, d1, d2, w, len(meds))
    min_rem = float(np.min(rem))
    is_m = np.zeros(n, dtype=bool)
    is_m[meds] = True
    max_gain = 0.0
    for c in np.where(~is_m)[0]:
        j = int(n1[c])
        members = np.where(n1 == j)[0]
        d_c = prov.row_subset_cols(members, np.array([int(c)], dtype=np.int64))[:, 0]
        g = float(np.sum(np.maximum(0.0, d1[members] - d_c)))
        if g > max_gain:
            max_gain = g
    return max_gain <= min_rem + tau, max_gain, min_rem


def test_split_merge_certificate_soundness_many_exceeded_and_large_submode():
    # (1) Probe 1E-1: > 12 exceeded clusters (13 orthogonal stars + 1 cluster with submode)
    rng1 = np.random.default_rng(123)
    parts = []
    for j in range(13):
        center = np.zeros(60, dtype=np.float64)
        center[j] = 100.0
        pts = [center]
        for s in range(50):
            v = center.copy()
            v[14 + (s % 45)] += 1.0 if s < 45 else -1.0
            pts.append(v)
        parts.append(np.array(pts) + rng1.normal(0.0, 1e-4, size=(51, 60)))
    c14 = np.zeros(60, dtype=np.float64)
    c14[13] = 100.0
    pts14 = [c14.copy() for _ in range(25)]
    sub14 = c14.copy()
    sub14[59] += 0.9
    for _ in range(20):
        pts14.append(sub14.copy())
    parts.append(np.array(pts14) + rng1.normal(0.0, 1e-4, size=(45, 60)))
    X_14 = np.vstack(parts)

    for seed in range(5):
        res = high_k.high_k_medoids(X_14, k=15, metric="euclidean", knn_k=3, rng=seed)
        true_cert, true_mg, true_mr = _exhaustive_theorem8_check(X_14, res.medoid_indices)
        assert res.total_deviation < 652.0
        if res.diagnostics["split_merge_certified"] == 1.0:
            assert true_cert, (
                f"X_14 seed={seed}: false certified=1.0 (true_mg={true_mg}, true_mr={true_mr})"
            )

    # (2) Probe 1E-2: large cluster (> 64 members) with hidden submode
    rng2 = np.random.default_rng(456)
    c0 = np.zeros(620, dtype=np.float64)
    c0[0] = 100.0
    pts0 = [c0.copy()]
    for s in range(600):
        v = c0.copy()
        v[1 + s] += 1.0
        pts0.append(v)
    X0 = np.array(pts0) + rng2.normal(0.0, 1e-4, size=(601, 620))

    c1 = np.zeros(620, dtype=np.float64)
    c1[0] = -100.0
    pts1 = [c1.copy() for _ in range(25)]
    for s in range(500):
        v = c1.copy()
        v[1 + s] += 1.0
        pts1.append(v)
    sub2 = c1.copy()
    sub2[619] += 0.8
    for _ in range(20):
        pts1.append(sub2.copy())
    X1 = np.array(pts1) + rng2.normal(0.0, 1e-4, size=(545, 620))
    X_sub2 = np.vstack([X0, X1])

    for seed in (2, 3):
        res2 = high_k.high_k_medoids(X_sub2, k=3, metric="euclidean", knn_k=1, rng=seed)
        true_cert2, true_mg2, true_mr2 = _exhaustive_theorem8_check(X_sub2, res2.medoid_indices)
        assert res2.total_deviation < 1102.0
        if res2.diagnostics["split_merge_certified"] == 1.0:
            assert true_cert2, (
                f"X_sub2 seed={seed}: false certified=1.0 (true_mg={true_mg2}, true_mr={true_mr2})"
            )

    # (3) Exceeding the exhaustive pair budget (> 1_000_000) must NEVER claim certified_fp=True
    rng3 = np.random.default_rng(789)
    X_big = np.vstack(
        [
            rng3.normal(0.0, 1.0, size=(800, 4)),
            np.array([50.0, 0.0, 0.0, 0.0]) + rng3.normal(0.0, 1.0, size=(800, 4)),
            np.array([[100.0, 0.0, 0.0, 0.0], [100.1, 0.0, 0.0, 0.0]]),
        ]
    )
    prov_big = exact._TiledFeatureProvider(X_big, metric="euclidean", device="cpu")
    meds_big = np.array([0, 800, 1600, 1601], dtype=np.int64)
    n1_b, _, d1_b, d2_b = prov_big.nearest_two(meds_big)
    is_m_b = np.zeros(len(X_big), dtype=bool)
    is_m_b[meds_big] = True
    _, _, _, _, cert_big = high_k._evaluate_split_candidates(
        provider=prov_big,
        X_arr=X_big,
        metric="euclidean",
        n1=n1_b,
        d1=d1_b,
        d2=d2_b,
        w=np.ones(len(X_big), dtype=np.float64),
        is_medoid=is_m_b,
        k_int=4,
        tau=1e9,
        rng_gen=rng3,
    )
    # Normal tau=1e-9: clusters 0 & 1 both exceed min_rem=0.1 (2 * 800 * 799 > 1_000_000)
    _, _, _, _, cert_big_real = high_k._evaluate_split_candidates(
        provider=prov_big,
        X_arr=X_big,
        metric="euclidean",
        n1=n1_b,
        d1=d1_b,
        d2=d2_b,
        w=np.ones(len(X_big), dtype=np.float64),
        is_medoid=is_m_b,
        k_int=4,
        tau=1e-9 * max(1.0, float(np.sum(d1_b))),
        rng_gen=rng3,
    )
    assert cert_big is True  # max_cluster_td <= min_rem + 1e9 holds globally
    assert cert_big_real is False  # over-budget cannot claim Theorem 8 certification


def test_split_merge_post_snap_certificate_consistency(monkeypatch):
    # Force Stage 2 to keep suboptimal leaf_reps so Stage 4's final snap polish changes medoids
    # after the teleport loop, verifying that Theorem 8 diagnostics are refreshed on final medoids.
    rng = np.random.default_rng(808)
    parts = [np.array([20.0 * j, 0.0]) + rng.normal(0.0, 0.2, size=(20, 2)) for j in range(6)]
    X = np.vstack(parts)

    orig_1med = high_k._solve_per_cluster_1medoid
    calls = {"n": 0}

    def _skip_stage2_only(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return kwargs["cur_medoids"].copy()
        return orig_1med(*args, **kwargs)

    monkeypatch.setattr(high_k, "_solve_per_cluster_1medoid", _skip_stage2_only)
    res = high_k.high_k_medoids(X, k=6, metric="euclidean", knn_k=2, rng=808)
    assert calls["n"] >= 2

    true_cert, true_mg, true_mr = _exhaustive_theorem8_check(X, res.medoid_indices)
    diag = res.diagnostics
    assert np.isclose(diag["split_merge_min_removal_loss"], true_mr, rtol=1e-7, atol=1e-9)
    if diag["split_merge_certified"] == 1.0:
        assert true_cert, f"Post-snap false certified=1.0 (mg={true_mg}, mr={true_mr})"
        assert diag["split_merge_certificate_gap"] <= 1e-9 * max(1.0, res.total_deviation) + 1e-12
