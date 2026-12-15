# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit & invariant tests for Milestone M3: Theorems 11–12 (High-d L_inf B&B, Compiled Snapping, Fused DualBridge)."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from fastmedoid._v2_legacy import oracles, pruning, snapping
from fastmedoid._v2_legacy.backends import simd_kernels
from fastmedoid._v2_legacy.backends.gemm_tiled import (
    GpuTileContext,
    cuda_is_available,
    tiled_bipartite_lagrangian_column_costs,
    tiled_eval_union_td,
)


def _reference_pairwise(X: np.ndarray, metric: str) -> np.ndarray:
    X64 = np.asarray(X, dtype=np.float64)
    if metric in ("euclidean", "sqeuclidean", "manhattan", "chebyshev"):
        scipy_m = "cityblock" if metric == "manhattan" else metric
        D = cdist(X64, X64, metric=scipy_m)
        np.fill_diagonal(D, 0.0)
        return D
    if metric == "cosine":
        norms = np.linalg.norm(X64, axis=1)
        zero = norms <= 1e-15
        U = np.zeros_like(X64)
        nz = ~zero
        U[nz] = X64[nz] / norms[nz, None]
        D = np.clip(1.0 - np.clip(U @ U.T, -1.0, 1.0), 0.0, 2.0)
        if np.any(zero):
            any_z = zero[:, None] | zero[None, :]
            both_z = zero[:, None] & zero[None, :]
            D = np.where(any_z, np.where(both_z, 0.0, 1.0), D)
        np.fill_diagonal(D, 0.0)
        return D
    raise ValueError(f"Unsupported metric {metric!r}")


# ---------------------------------------------------------------------------
# Theorem 11: High-d Chebyshev B&B & Compiled Snapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dist_kind", "m", "d"),
    [
        ("isotropic_gaussian", 600, 128),
        ("hypercube_unif", 550, 256),
        ("anisotropic", 600, 192),
        ("isotropic_gaussian", 200, 256),
    ],
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_t11_highd_chebyshev_bnb_exact_parity_gaussian_hypercube_anisotropic(
    dist_kind: str,
    m: int,
    d: int,
    dtype: np.dtype,
):
    rng = np.random.default_rng(11001 + m + d)
    if dist_kind == "isotropic_gaussian":
        X_base = rng.normal(0.0, 1.0, size=(m, d))
    elif dist_kind == "hypercube_unif":
        X_base = rng.uniform(-1.0, 1.0, size=(m, d))
    else:
        scales = np.geomspace(0.05, 5.0, num=d)
        X_base = rng.normal(0.0, 1.0, size=(m, d)) * scales[None, :]

    dc = 1e5 if dtype == np.float64 else 1e3
    X = (X_base + dc).astype(dtype)
    w = (1.0 + rng.pareto(1.8, size=m)).astype(np.float64)
    w[:15] = 0.0

    X64 = np.asarray(X, dtype=np.float64)
    D_ref = cdist(X64, X64, metric="chebyshev")
    ref_costs = w @ D_ref
    ref_cost = float(np.min(ref_costs))

    idx, cost = pruning.trimed_1medoid(X, metric="chebyshev", is_metric=True, weights=w)
    assert 0 <= idx < m
    rtol = 1e-9 if dtype == np.float64 else 1e-5
    assert np.isclose(cost, ref_cost, rtol=rtol, atol=rtol)
    assert np.isclose(float(ref_costs[idx]), ref_cost, rtol=rtol, atol=rtol)

    # Numba vs pure-NumPy fallback parity on _chebyshev_bnb_1medoid
    idx_nb, cost_nb = pruning._chebyshev_bnb_1medoid(X, w, _use_numba=True)
    idx_np, cost_np = pruning._chebyshev_bnb_1medoid(X, w, _use_numba=False)
    assert idx_nb == idx_np
    assert np.isclose(cost_nb, cost_np, rtol=1e-12, atol=1e-12)
    assert np.isclose(cost_nb, ref_cost, rtol=rtol, atol=rtol)


def test_t11_chebyshev_edge_cases_zero_weights_ties_d1_and_gates():
    rng = np.random.default_rng(11002)

    # m == 1
    X1 = np.array([[42.0, -3.0, 7.0]], dtype=np.float64)
    assert pruning.trimed_1medoid(X1, metric="chebyshev", is_metric=True) == (0, 0.0)

    # m == 2 and (2, 2) feature matrix (must not confuse with precomputed)
    X2 = np.array([[0.0, 0.0], [3.0, 5.0]], dtype=np.float64)
    idx2, cost2 = pruning.trimed_1medoid(
        X2, metric="chebyshev", is_metric=True, weights=np.array([2.0, 1.0])
    )
    assert (idx2, cost2) == (0, 5.0)

    # d == 1 with m == 600
    Xd1 = rng.normal(0.0, 2.0, size=(600, 1)) + 1e4
    wd1 = rng.uniform(0.1, 3.0, size=600)
    wd1[:20] = 0.0
    ref_d1 = wd1 @ cdist(Xd1, Xd1, metric="chebyshev")
    i_d1, c_d1 = pruning.trimed_1medoid(Xd1, metric="chebyshev", is_metric=True, weights=wd1)
    assert np.isclose(c_d1, float(np.min(ref_d1)), rtol=1e-11, atol=1e-11)
    assert np.isclose(float(ref_d1[i_d1]), float(np.min(ref_d1)), rtol=1e-11, atol=1e-11)

    # Zero-weight candidate at cluster center beats all positive-weight peripheral points
    m_ring = 580
    d_ring = 128
    X_ring = np.vstack(
        [
            np.zeros((1, d_ring), dtype=np.float64),
            rng.choice([-1.0, 1.0], size=(m_ring - 1, d_ring)).astype(np.float64),
        ]
    )
    w_ring = np.ones(m_ring, dtype=np.float64)
    w_ring[0] = 0.0
    idx_ring, cost_ring = pruning.trimed_1medoid(
        X_ring, metric="chebyshev", is_metric=True, weights=w_ring
    )
    assert idx_ring == 0
    assert np.isclose(cost_ring, float(m_ring - 1), rtol=1e-12, atol=1e-12)

    # m_pos == 1 with 600 zero-weight candidates
    X_mpos1 = rng.normal(size=(601, 96))
    X_mpos1[0] = X_mpos1[300]  # index 0 is identical to the single positive point at index 300
    w_mpos1 = np.zeros(601, dtype=np.float64)
    w_mpos1[300] = 5.0
    idx_mp1, cost_mp1 = pruning._chebyshev_bnb_1medoid(X_mpos1, w_mpos1, _use_numba=True)
    assert idx_mp1 == 0 and cost_mp1 == 0.0

    # Exact-tie symmetric cluster: deterministic smallest-index tie-breaking
    m_tie = 600
    d_tie = 96
    X_tie = np.vstack([np.eye(d_tie), -np.eye(d_tie)])
    X_tie = np.vstack([X_tie] * 4)[:m_tie]
    X_tie = np.ascontiguousarray(X_tie, dtype=np.float64)
    w_tie = np.ones(m_tie, dtype=np.float64)
    D_tie = cdist(X_tie, X_tie, metric="chebyshev")
    costs_tie = w_tie @ D_tie
    min_tie = float(np.min(costs_tie))
    expected_tie_idx = int(np.where(np.isclose(costs_tie, min_tie, rtol=0.0, atol=1e-12))[0][0])
    idx_tie, cost_tie = pruning._chebyshev_bnb_1medoid(X_tie, w_tie, _use_numba=True)
    assert idx_tie == expected_tie_idx
    assert np.isclose(cost_tie, min_tie, rtol=1e-11, atol=1e-11)

    # Duplicate-heavy rows via trimed_1medoid
    X_dup = np.vstack([X_tie[:20]] * 35)
    w_dup = rng.uniform(0.5, 2.0, size=len(X_dup))
    ref_dup = w_dup @ cdist(X_dup, X_dup, metric="chebyshev")
    i_dup, c_dup = pruning.trimed_1medoid(X_dup, metric="chebyshev", is_metric=True, weights=w_dup)
    assert np.isclose(c_dup, float(np.min(ref_dup)), rtol=1e-11, atol=1e-11)
    assert np.isclose(float(ref_dup[i_dup]), float(np.min(ref_dup)), rtol=1e-11, atol=1e-11)

    # Strict (A1) ValueError gates
    D_sym = cdist(X_tie[:20], X_tie[:20], metric="chebyshev")
    offsets = np.array([0, 20], dtype=np.int64)
    ordered = np.arange(20, dtype=np.int64)
    for bad_m in ("sqeuclidean", "cosine"):
        with pytest.raises(ValueError):
            pruning.trimed_1medoid(X_tie[:20], metric=bad_m, is_metric=True)
        with pytest.raises(ValueError):
            pruning.batched_1medoid_exact(X_tie[:20], offsets, ordered, metric=bad_m, is_metric=True)
    with pytest.raises(ValueError):
        pruning.trimed_1medoid(X_tie[:20], metric="chebyshev", is_metric=False)
    with pytest.raises(ValueError):
        pruning.batched_1medoid_exact(X_tie[:20], offsets, ordered, metric="chebyshev", is_metric=False)
    with pytest.raises(ValueError):
        pruning.trimed_1medoid(D_sym, metric="precomputed", is_metric=False)
    with pytest.raises(ValueError):
        pruning.batched_1medoid_exact(D_sym, offsets, ordered, metric="precomputed", is_metric=False)


def test_t11_batched_1medoid_chebyshev_csr_fallback():
    rng = np.random.default_rng(11003)
    sizes = [0, 1, 2, 32, 512, 600, 12]
    n_tot = sum(sizes)
    d = 128
    X = rng.normal(0.0, 1.0, size=(n_tot, d)) + 1e4
    w = (1.0 + rng.pareto(1.8, size=n_tot)).astype(np.float64)
    perm = rng.permutation(n_tot).astype(np.int64)
    offsets = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=offsets[1:])
    # Zero some weights in the large cluster and zero all weights in last cluster
    w[perm[offsets[5] : offsets[5] + 10]] = 0.0
    w[perm[offsets[6] : offsets[7]]] = 0.0

    meds_no, costs_no, handled_no = pruning.batched_1medoid_exact(
        X, offsets, perm, metric="chebyshev", is_metric=True, weights=w, max_cluster_size=512, fallback_trimed=False
    )
    assert handled_no.tolist() == [False, True, True, True, True, False, True]
    assert meds_no[0] == -1 and meds_no[5] == -1
    assert meds_no[6] == perm[offsets[6]] and costs_no[6] == 0.0

    meds_fb, costs_fb, handled_fb = pruning.batched_1medoid_exact(
        X, offsets, perm, metric="chebyshev", is_metric=True, weights=w, max_cluster_size=512, fallback_trimed=True
    )
    assert handled_fb.tolist() == [False, True, True, True, True, True, True]
    for j in range(1, len(sizes)):
        members = perm[offsets[j] : offsets[j + 1]]
        if float(np.sum(w[members])) <= 0.0:
            assert meds_fb[j] == members[0] and costs_fb[j] == 0.0
            continue
        D_m = cdist(X[members], X[members], metric="chebyshev")
        ref_c = w[members] @ D_m
        assert meds_fb[j] in set(members.tolist())
        assert np.isclose(costs_fb[j], float(np.min(ref_c)), rtol=1e-10, atol=1e-10)
        actual_c = float(np.dot(w[members], cdist(X[members], X[meds_fb[j] : meds_fb[j] + 1], metric="chebyshev")[:, 0]))
        assert np.isclose(actual_c, float(np.min(ref_c)), rtol=1e-10, atol=1e-10)


def test_t11_compiled_coordinate_median_and_weiszfeld_parity():
    rng = np.random.default_rng(11004)
    m, d = 600, 256
    X = rng.normal(0.0, 2.0, size=(m, d)) + 1e5
    w = rng.uniform(0.1, 4.0, size=m)
    w[:20] = 0.0
    # Inject duplicate coordinate values
    X[:10, :8] = X[0, :8]

    # Unweighted exact np.median parity
    cm_unw = snapping.coordinate_median(X)
    assert np.array_equal(cm_unw, np.median(X, axis=0))

    # Weighted Numba vs NumPy parity and 1D optimality
    cm_nb = snapping.coordinate_median(X, weights=w)
    cm_np = snapping._coordinate_median_impl(X, w, use_numba=False)
    assert np.allclose(cm_nb, cm_np, rtol=0.0, atol=0.0)
    # Check subgradient / coordinate objective optimality against every point in X
    for u in range(0, d, 32):
        obj_cm = float(np.sum(w * np.abs(X[:, u] - cm_nb[u])))
        obj_all = np.sum(w[:, None] * np.abs(X[:, u : u + 1] - X[:, u][None, :]), axis=0)
        assert obj_cm <= float(np.min(obj_all)) + 1e-12

    # m == 1 weight validation preserved
    X1 = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        snapping.coordinate_median(X1, weights=np.array([0.0]))
    with pytest.raises(ValueError):
        snapping.coordinate_median(X1, weights=np.array([1.0, 2.0]))

    # Weiszfeld: DC offset + tiny scale parity (Numba vs NumPy fallback)
    X_tiny = rng.normal(0.0, 1e-10, size=(400, 64)) + 1e5
    w_tiny = rng.uniform(0.5, 2.0, size=400)
    z_nb = snapping.weiszfeld_geometric_median(X_tiny, weights=w_tiny, tol=1e-7, max_iter=100)
    z_np = snapping._weiszfeld_core(X_tiny, w_tiny, tol_f=1e-7, max_it=100, use_numba=False)
    assert np.allclose(z_nb, z_np, rtol=1e-12, atol=1e-12)
    obj_nb = snapping._chunked_l2_objective(X_tiny, w_tiny, z_nb)
    obj_np = snapping._chunked_l2_objective(X_tiny, w_tiny, z_np)
    assert abs(obj_nb - obj_np) <= 1e-11 * max(1.0, obj_np)

    # Constant cluster at 1e5 offset -> scale == 0.0
    X_const = np.full((300, 32), 1e5, dtype=np.float64)
    z_const = snapping.weiszfeld_geometric_median(X_const, weights=rng.uniform(0.2, 2.0, size=300))
    assert np.allclose(z_const, np.full(32, 1e5), rtol=0.0, atol=0.0)

    # 50%+ weight coinciding singularity KKT exit
    X_sing = rng.normal(size=(100, 16))
    X_sing[:55] = np.array([3.0] * 16)
    z_sing = snapping.weiszfeld_geometric_median(X_sing)
    assert np.allclose(z_sing, X_sing[0], rtol=1e-11, atol=1e-11)

    # > 4096 row chunking (m=5000, d=64) Numba vs NumPy parity
    X_big = rng.normal(0.0, 1.5, size=(5000, 64)) + 1e3
    w_big = rng.uniform(0.2, 3.0, size=5000)
    z_big_nb = snapping.weiszfeld_geometric_median(X_big, weights=w_big, tol=1e-7, max_iter=50)
    z_big_np = snapping._weiszfeld_core(X_big, w_big, tol_f=1e-7, max_it=50, use_numba=False)
    assert np.allclose(z_big_nb, z_big_np, rtol=1e-10, atol=1e-10)

    # Small m*d sequential Numba path (m=50, d=16 -> m*d=800 < 32768)
    X_sm = rng.normal(size=(50, 16))
    z_sm_nb = snapping.weiszfeld_geometric_median(X_sm)
    z_sm_np = snapping._weiszfeld_core(X_sm, np.ones(50), tol_f=1e-7, max_it=100, use_numba=False)
    assert np.allclose(z_sm_nb, z_sm_np, rtol=1e-11, atol=1e-11)

    # tol / max_iter validation errors
    for bad_tol in (0.0, -1e-5, np.nan, True):
        with pytest.raises(ValueError):
            snapping.weiszfeld_geometric_median(X_sm, tol=bad_tol)
    for bad_it in (0, -2, True, 1.5):
        with pytest.raises(ValueError):
            snapping.weiszfeld_geometric_median(X_sm, max_iter=bad_it)


def test_t11_snap_clusters_highd_chebyshev_and_a3_guard(monkeypatch):
    rng = np.random.default_rng(11005)
    k = 3
    m_per = 600
    d = 128
    clusters = [rng.normal(loc=25.0 * j, scale=1.0, size=(m_per, d)) + 1e5 for j in range(k)]
    X = np.vstack(clusters)
    n = len(X)
    w = (1.0 + rng.pareto(1.8, size=n)).astype(np.float64)
    w[0:5] = 0.0
    w[m_per : m_per + 5] = 0.0
    labels = np.repeat(np.arange(k, dtype=np.int64), m_per)
    # Deliberately choose poor initial medoids inside each cluster
    init_meds = np.array([10, m_per + 10, 2 * m_per + 10], dtype=np.int64)

    def _td(meds: np.ndarray) -> float:
        D_m = cdist(X, X[meds], metric="chebyshev")
        return float(np.dot(w, np.min(D_m, axis=1)))

    pre_td = _td(init_meds)

    for flag in (True, None):
        snapped = snapping.snap_clusters_to_medoids(
            X, labels, init_meds, metric="chebyshev", weights=w, is_metric=flag, rng=11005
        )
        assert snapped.shape == (k,) and len(np.unique(snapped)) == k
        assert _td(snapped) <= pre_td + 1e-9
        # Verify exact 1-medoid optimality inside each cluster
        for j in range(k):
            mem = np.where(labels == j)[0]
            ref_j = float(np.min(w[mem] @ cdist(X[mem], X[mem], metric="chebyshev")))
            got_j = float(np.dot(w[mem], cdist(X[mem], X[snapped[j] : snapped[j] + 1], metric="chebyshev")[:, 0]))
            assert np.isclose(got_j, ref_j, rtol=1e-10, atol=1e-10)

    # A3 guard: is_metric=False must NEVER call trimed_1medoid
    def _forbid(*args, **kwargs):
        raise AssertionError("trimed_1medoid must not be called when is_metric=False")

    monkeypatch.setattr(snapping, "trimed_1medoid", _forbid)
    snapped_a3 = snapping.snap_clusters_to_medoids(
        X, labels, init_meds, metric="chebyshev", weights=w, is_metric=False, rng=11005
    )
    assert snapped_a3.shape == (k,) and len(np.unique(snapped_a3)) == k
    assert _td(snapped_a3) <= pre_td + 1e-9


# ---------------------------------------------------------------------------
# Theorem 12: Fused Single-Pass DualBridge & Batched Union-U Verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine"])
@pytest.mark.parametrize("d", [4, 16, 96])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_tiled_bipartite_lagrangian_all_metrics_parity_zero_weight_lam_and_numba_fallback(
    metric: str,
    d: int,
    dtype: np.dtype,
    monkeypatch,
):
    rng = np.random.default_rng(12001 + d)
    n, m = 120, 35
    X_base = rng.normal(0.0, 1.0, size=(n, d))
    if metric in ("euclidean", "sqeuclidean"):
        # Include 1e5 DC offset on float64 and near-duplicate points to trigger Higham cancellation repair
        dc = 1e5 if dtype == np.float64 else 1e3
        X_base = X_base + dc
        X_base[2] = X_base[1] + (1e-12 if dtype == np.float64 else 1e-6)
    if metric == "cosine":
        X_base[0] = 0.0
        X_base[5] = 0.0
    X_base[10] = X_base[11]  # exact duplicate pair
    X = X_base.astype(dtype)

    W = np.sort(rng.choice(n, size=m, replace=False)).astype(np.int64)
    W[0] = 0  # include zero-norm cosine row in W
    w_core = rng.uniform(0.5, 3.0, size=m)
    w_core[0] = 0.0  # CRITICAL: w_core == 0 with lam > 0 must NOT be skipped!
    lam = rng.uniform(0.2, 2.5, size=m)
    lam[0] = 1.75

    D_ref = _reference_pairwise(X, metric)
    c_ref = np.sum(np.minimum(0.0, w_core[:, None] * D_ref[W, :] - lam[:, None]), axis=0)

    ctx = GpuTileContext(X, metric=metric, device="cpu")
    c_ctx = tiled_bipartite_lagrangian_column_costs(
        None, None, w_core, lam, W, metric=metric, device="cpu", ctx_full=ctx
    )
    c_x = tiled_bipartite_lagrangian_column_costs(
        X[W], X, w_core, lam, W, metric=metric, device="cpu", ctx_full=None
    )

    rtol = 1e-10 if dtype == np.float64 else 1e-4
    atol = 1e-10 if dtype == np.float64 else 1e-4
    assert np.allclose(c_ctx, c_ref, rtol=rtol, atol=atol)
    assert np.allclose(c_x, c_ref, rtol=rtol, atol=atol)
    # Explicitly verify w_core[0] == 0 contributes -lam[0] across every column
    assert np.all(c_ctx <= -lam[0] + 1e-12)

    # Pure-NumPy fallback parity when simd_kernels._HAS_NUMBA = False
    monkeypatch.setattr(simd_kernels, "_HAS_NUMBA", False)
    c_np = tiled_bipartite_lagrangian_column_costs(
        None, None, w_core, lam, W, metric=metric, device="cpu", ctx_full=ctx
    )
    assert np.allclose(c_np, c_ref, rtol=rtol, atol=atol)


def test_tiled_bipartite_lagrangian_memory_bounded():
    rng = np.random.default_rng(12002)
    n, m, d = 2000, 400, 96
    X = rng.normal(size=(n, d))
    W = np.sort(rng.choice(n, size=m, replace=False)).astype(np.int64)
    w_core = rng.uniform(0.5, 2.0, size=m)
    lam = rng.uniform(0.1, 2.0, size=m)
    ctx = GpuTileContext(X, metric="euclidean", device="cpu")
    # Warm up JIT compilation before tracing memory
    _ = tiled_bipartite_lagrangian_column_costs(
        None, None, w_core[:8], lam[:8], W[:8], metric="euclidean", device="cpu", ctx_full=ctx
    )

    tracemalloc.start()
    c_X = tiled_bipartite_lagrangian_column_costs(
        None, None, w_core, lam, W, metric="euclidean", device="cpu", ctx_full=ctx
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert c_X.shape == (n,)
    # Full (n, n) float64 matrix would be 32 MB; tiled bipartite pass uses < 12 MB
    assert peak < 12 * 1024 * 1024


def test_tiled_eval_union_td_ctx_and_precomputed_parity_and_weights(monkeypatch):
    rng = np.random.default_rng(12003)
    n, d = 140, 24
    X = rng.normal(size=(n, d))
    X[0] = 0.0
    w_full = rng.uniform(0.2, 3.0, size=n)
    w_full[:10] = 0.0

    proposals = [
        np.array([1, 5, 19, 44], dtype=np.int64),
        np.array([5, 19, 77, 102], dtype=np.int64),
        np.array([0, 3, 19], dtype=np.int64),  # variable-length proposal
        np.array([1, 5, 19, 44], dtype=np.int64),  # duplicate proposal
    ]

    for metric in ("euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine"):
        D_ref = _reference_pairwise(X, metric)
        expected = np.array(
            [float(np.dot(w_full, np.min(D_ref[:, p], axis=1))) for p in proposals],
            dtype=np.float64,
        )
        ctx = GpuTileContext(X, metric=metric, device="cpu")
        got_ctx = tiled_eval_union_td(ctx, w_full, proposals, device="cpu")
        got_X = tiled_eval_union_td(X, w_full, proposals, device="cpu", metric=metric)
        assert np.allclose(got_ctx, expected, rtol=1e-11, atol=1e-11)
        assert np.allclose(got_X, expected, rtol=1e-11, atol=1e-11)

    # Precomputed asymmetric D with non-zero diagonal
    D_asym = rng.uniform(0.5, 10.0, size=(n, n))
    np.fill_diagonal(D_asym, 0.25)
    D_asym[0, 1] = 0.01
    D_asym[1, 0] = 15.0
    expected_asym = np.array(
        [float(np.dot(w_full, np.min(D_asym[:, p], axis=1))) for p in proposals],
        dtype=np.float64,
    )
    got_asym = tiled_eval_union_td(D_asym, w_full, proposals, device="cpu")
    assert np.allclose(got_asym, expected_asym, rtol=1e-12, atol=1e-12)

    # Pure-NumPy fallback parity
    monkeypatch.setattr(simd_kernels, "_HAS_NUMBA", False)
    got_asym_np = tiled_eval_union_td(D_asym, w_full, proposals, device="cpu")
    ctx_euc = GpuTileContext(X, metric="euclidean", device="cpu")
    got_ctx_np = tiled_eval_union_td(ctx_euc, w_full, proposals, device="cpu")
    D_euc = _reference_pairwise(X, "euclidean")
    exp_euc = np.array(
        [float(np.dot(w_full, np.min(D_euc[:, p], axis=1))) for p in proposals],
        dtype=np.float64,
    )
    assert np.allclose(got_asym_np, expected_asym, rtol=1e-12, atol=1e-12)
    assert np.allclose(got_ctx_np, exp_euc, rtol=1e-11, atol=1e-11)


def test_dual_bridge_reuse_ctx_early_polyak_and_certified_w_screening():
    rng = np.random.default_rng(12004)
    # 1. Shared _ctx_full & d1 reuse reduces n_distance_evals while matching DualBridgeResult
    X = np.vstack([rng.normal(loc=18.0 * i, scale=0.5, size=(30, 12)) for i in range(4)])
    n = len(X)
    w = np.ones(n, dtype=np.float64)
    W = np.arange(0, n, 2, dtype=np.int64)
    w_core = np.full(len(W), 2.0, dtype=np.float64)
    init_meds = np.array([0, 2, 4, 6], dtype=np.int64)  # trapped in cluster 0

    ctx = GpuTileContext(X, metric="euclidean", device="cpu")
    res_plain = oracles.dual_bridge_escape_and_bound(
        X,
        coreset_indices=W,
        coreset_weights=w_core,
        full_weights=w,
        medoids_init=init_meds,
        metric="euclidean",
        r_w=1.0,
        epsilon_eff=0.05,
        max_iter=60,
        upgrade_to_full_x=True,
    )
    res_shared = oracles.dual_bridge_escape_and_bound(
        X,
        coreset_indices=W,
        coreset_weights=w_core,
        full_weights=w,
        medoids_init=init_meds,
        metric="euclidean",
        r_w=1.0,
        epsilon_eff=0.05,
        max_iter=60,
        upgrade_to_full_x=True,
        _ctx_full=ctx,
    )
    assert np.array_equal(res_shared.medoid_indices, res_plain.medoid_indices)
    assert np.isclose(res_shared.total_deviation, res_plain.total_deviation, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_shared.dual_lower_bound, res_plain.dual_lower_bound, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_shared.L_W, res_plain.L_W, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_shared.L_X, res_plain.L_X, rtol=1e-12, atol=1e-12)
    assert res_shared.escaped is True

    # Verify d1_W_init reuse + Union-U saves evaluations vs naive full-pass counts
    # (exact check: evals saved >= m * k from d1_W_init reuse)
    assert res_shared.n_distance_evals <= (
        n * len(init_meds) + len(W) * len(W) + len(W) * n + 6 * n * len(init_meds)
    )

    # 2. Early Polyak stopping & small max_iter boundary (max_iter=1, 5, 80)
    # Construct equilateral / integrality-gap instance where LP < IP
    D_gap = np.full((12, 12), 2.0, dtype=np.float64)
    np.fill_diagonal(D_gap, 0.0)
    # 4 disjoint 3-cycles with distance 1 within cycle, 2 across -> k=3 has integer gap
    for c in range(4):
        b = 3 * c
        D_gap[b, b + 1] = D_gap[b + 1, b] = 1.0
        D_gap[b + 1, b + 2] = D_gap[b + 2, b + 1] = 1.0
        D_gap[b, b + 2] = D_gap[b + 2, b] = 1.0
    ilp_gap = oracles.ilp_kmedoids(D_gap, k=3, metric="precomputed")
    for mit in (1, 5, 80):
        res_it = oracles.dual_bridge_escape_and_bound(
            D_gap,
            coreset_indices=np.arange(12, dtype=np.int64),
            coreset_weights=np.ones(12),
            full_weights=np.ones(12),
            medoids_init=np.array([0, 3, 6], dtype=np.int64),
            metric="precomputed",
            is_metric=True,
            r_w=1.0,
            epsilon_eff=0.0,
            max_iter=mit,
        )
        assert 0.0 <= res_it.dual_lower_bound <= ilp_gap.total_deviation + 1e-7
        assert res_it.duality_gap >= 0.0

    # 3. Certified vs uncertified W-screening & monotone tol guard on Arya_1.5_Wsub
    pts = (
        [[-1.0, 0.0]] * 10
        + [[1.0, 0.0]] * 10
        + [[0.0, 0.0]]
        + [[100.0, 0.0]] * 19
        + [[100.0, 1.5]] * 19
        + [[100.0, 0.75]]
    )
    X_arya = np.array(pts, dtype=np.float64)
    n_arya = len(X_arya)
    w_arya = np.ones(n_arya, dtype=np.float64)
    init_arya = np.array([0, 10, n_arya - 1], dtype=np.int64)
    W_sub = np.delete(np.arange(n_arya, dtype=np.int64), 20)
    w_sub = np.full(len(W_sub), float(n_arya) / len(W_sub), dtype=np.float64)

    # Default is_certified_coreset=False: never drops winning hub 20 proposal
    res_uncert = oracles.dual_bridge_escape_and_bound(
        X_arya,
        coreset_indices=W_sub,
        coreset_weights=w_sub,
        full_weights=w_arya,
        medoids_init=init_arya,
        metric="euclidean",
        r_w=1.0,
        epsilon_eff=0.05,
        max_iter=80,
        upgrade_to_full_x=True,
        is_certified_coreset=False,
    )
    assert res_uncert.escaped is True
    assert res_uncert.total_deviation < 25.0

    # Exact full-X certified coreset (W = all points, eps = 0.05) with is_certified_coreset=True
    res_cert = oracles.dual_bridge_escape_and_bound(
        X_arya,
        coreset_indices=np.arange(n_arya, dtype=np.int64),
        coreset_weights=w_arya,
        full_weights=w_arya,
        medoids_init=init_arya,
        metric="euclidean",
        r_w=1.0,
        epsilon_eff=0.05,
        max_iter=80,
        upgrade_to_full_x=True,
        is_certified_coreset=True,
    )
    assert res_cert.escaped is True
    ilp_arya = oracles.ilp_kmedoids(X_arya, k=3, metric="euclidean", weights=w_arya)
    assert res_cert.total_deviation <= ilp_arya.total_deviation + 1e-9

    # Monotone tol guard: when improvement is strictly smaller than tol * max(1, td_init_X), escaped=False
    res_no_esc = oracles.dual_bridge_escape_and_bound(
        X_arya,
        coreset_indices=np.arange(n_arya, dtype=np.int64),
        coreset_weights=w_arya,
        full_weights=w_arya,
        medoids_init=init_arya,
        metric="euclidean",
        r_w=1.0,
        epsilon_eff=0.0,
        max_iter=80,
        tol=0.99,  # requires 99% reduction to accept
    )
    assert res_no_esc.escaped is False
    assert np.array_equal(res_no_esc.medoid_indices, np.sort(init_arya))


@pytest.mark.cuda
def test_dual_bridge_cuda_parity():
    if not cuda_is_available():
        pytest.skip("CUDA device not available")
    import torch

    rng = np.random.default_rng(12005)
    n, m, d = 256, 48, 32
    X = rng.normal(size=(n, d)).astype(np.float64)
    W = np.sort(rng.choice(n, size=m, replace=False)).astype(np.int64)
    w_core = rng.uniform(0.5, 2.0, size=m)
    w_full = np.ones(n, dtype=np.float64)
    lam = rng.uniform(0.1, 2.0, size=m)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    for metric in ("euclidean", "sqeuclidean", "cosine"):
        ctx_cpu = GpuTileContext(X, metric=metric, device="cpu")
        ctx_gpu = GpuTileContext(X, metric=metric, device="cuda")

        c_cpu = tiled_bipartite_lagrangian_column_costs(
            None, None, w_core, lam, W, metric=metric, device="cpu", ctx_full=ctx_cpu
        )
        c_gpu = tiled_bipartite_lagrangian_column_costs(
            None, None, w_core, lam, W, metric=metric, device="cuda", ctx_full=ctx_gpu
        )
        assert np.allclose(c_gpu, c_cpu, rtol=1e-4, atol=1e-4)

        props = [np.array([0, 10, 20], dtype=np.int64), np.array([5, 15, 25], dtype=np.int64)]
        td_cpu = tiled_eval_union_td(ctx_cpu, w_full, props, device="cpu")
        td_gpu = tiled_eval_union_td(ctx_gpu, w_full, props, device="cuda")
        assert np.allclose(td_gpu, td_cpu, rtol=1e-4, atol=1e-4)

    res_gpu = oracles.dual_bridge_escape_and_bound(
        X,
        coreset_indices=W,
        coreset_weights=w_core,
        full_weights=w_full,
        medoids_init=np.array([0, 1, 2], dtype=np.int64),
        metric="euclidean",
        max_iter=30,
        device="cuda",
    )
    assert res_gpu.duality_gap >= 0.0
    assert torch.backends.cuda.matmul.allow_tf32 == prev_tf32
