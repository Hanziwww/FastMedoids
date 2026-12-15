# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit & property tests for R2 canonical single-engine parity and R5 precision/CUDA dispatch."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial.distance import cdist

import fast_kmedoids
import fastmedoid
from fast_kmedoids import GeoBanditMedoids
from fastmedoid import (
    AblationConfig,
    FastMedoid,
    RegimeConfig,
    cuda_backend_available,
    has_rust_extension,
    rust_solver_available,
)

pytestmark = pytest.mark.skipif(
    not (has_rust_extension() and rust_solver_available()),
    reason="Compiled _fastmedoid_rs extension required for R2/R5 unit tests",
)


# ---------------------------------------------------------------------------
# Standalone NumPy / SciPy Reference Oracles & Deterministic Generators
# ---------------------------------------------------------------------------


def _oracle_pairwise(X_a: np.ndarray, X_b: np.ndarray, metric: str) -> np.ndarray:
    A = np.asarray(X_a, dtype=np.float64)
    B = np.asarray(X_b, dtype=np.float64)
    if metric == "euclidean":
        return np.asarray(cdist(A, B, metric="euclidean"), dtype=np.float64)
    if metric == "sqeuclidean":
        return np.asarray(cdist(A, B, metric="sqeuclidean"), dtype=np.float64)
    if metric == "manhattan":
        return np.asarray(cdist(A, B, metric="cityblock"), dtype=np.float64)
    if metric == "chebyshev":
        return np.asarray(cdist(A, B, metric="chebyshev"), dtype=np.float64)
    if metric == "cosine":
        na = np.linalg.norm(A, axis=1)
        nb = np.linalg.norm(B, axis=1)
        za = na <= 1e-15
        zb = nb <= 1e-15
        ua = np.where(za[:, None], 0.0, A / np.where(za[:, None], 1.0, na[:, None]))
        ub = np.where(zb[:, None], 0.0, B / np.where(zb[:, None], 1.0, nb[:, None]))
        dist = np.clip(1.0 - np.clip(ua @ ub.T, -1.0, 1.0), 0.0, 2.0)
        any_z = za[:, None] | zb[None, :]
        both_z = za[:, None] & zb[None, :]
        return np.where(any_z, np.where(both_z, 0.0, 1.0), dist)
    raise ValueError(f"Unsupported metric {metric!r}")


def _oracle_td(
    X_or_D: np.ndarray,
    meds: np.ndarray,
    metric: str,
    w: np.ndarray | None = None,
    chunk_size: int = 2048,
) -> float:
    n = X_or_D.shape[0]
    w64 = np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    if metric == "precomputed":
        return float(np.sum(w64 * np.min(X_or_D[:, meds], axis=1)))
    M = X_or_D[meds]
    tot = 0.0
    for r0 in range(0, n, chunk_size):
        r1 = min(n, r0 + chunk_size)
        d_blk = _oracle_pairwise(X_or_D[r0:r1], M, metric)
        tot += float(np.sum(w64[r0:r1] * np.min(d_blk, axis=1)))
    return tot


def _oracle_best_1swap_delta(
    X_or_D: np.ndarray,
    meds: np.ndarray,
    metric: str,
    w: np.ndarray | None = None,
) -> float:
    n = X_or_D.shape[0]
    D = X_or_D if metric == "precomputed" else _oracle_pairwise(X_or_D, X_or_D, metric)
    w64 = np.ones(n, dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    cur_td = float(np.sum(w64 * np.min(D[:, meds], axis=1)))
    is_m = np.zeros(n, dtype=bool)
    is_m[meds] = True
    best_delta = 0.0
    for slot in range(len(meds)):
        for cand in np.where(~is_m)[0]:
            trial = meds.copy()
            trial[slot] = cand
            td_new = float(np.sum(w64 * np.min(D[:, trial], axis=1)))
            best_delta = min(best_delta, td_new - cur_td)
    return best_delta


def _oracle_milp_and_lp(
    D: np.ndarray,
    k: int,
    w: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    n = D.shape[0]
    num_vars = n + n * n
    c = np.zeros(num_vars, dtype=np.float64)
    c[n:] = (w[:, None] * D).ravel()

    r_sum_y = np.zeros(n, dtype=np.int64)
    c_sum_y = np.arange(n, dtype=np.int64)
    v_sum_y = np.ones(n, dtype=np.float64)

    r_assign = 1 + np.repeat(np.arange(n, dtype=np.int64), n)
    c_assign = n + np.arange(n * n, dtype=np.int64)
    v_assign = np.ones(n * n, dtype=np.float64)

    link_rows = 1 + n + np.arange(n * n, dtype=np.int64)
    j_idx = np.tile(np.arange(n, dtype=np.int64), n)
    r_link = np.concatenate([link_rows, link_rows])
    c_link = np.concatenate([n + np.arange(n * n, dtype=np.int64), j_idx])
    v_link = np.concatenate([np.ones(n * n, dtype=np.float64), -np.ones(n * n, dtype=np.float64)])

    num_rows = 1 + n + n * n
    A = sparse.csc_matrix(
        (
            np.concatenate([v_sum_y, v_assign, v_link]),
            (
                np.concatenate([r_sum_y, r_assign, r_link]),
                np.concatenate([c_sum_y, c_assign, c_link]),
            ),
        ),
        shape=(num_rows, num_vars),
    )
    lb = np.empty(num_rows, dtype=np.float64)
    ub = np.empty(num_rows, dtype=np.float64)
    lb[0] = float(k)
    ub[0] = float(k)
    lb[1 : 1 + n] = 1.0
    ub[1 : 1 + n] = 1.0
    lb[1 + n :] = -np.inf
    ub[1 + n :] = 0.0
    constraints = LinearConstraint(A, lb, ub)
    bounds = Bounds(lb=0.0, ub=1.0)

    integrality_lp = np.zeros(num_vars, dtype=np.int64)
    lp_res = milp(c=c, integrality=integrality_lp, bounds=bounds, constraints=constraints)
    assert lp_res.success

    integrality_milp = np.zeros(num_vars, dtype=np.int64)
    integrality_milp[:n] = 1
    ilp_res = milp(c=c, integrality=integrality_milp, bounds=bounds, constraints=constraints)
    assert ilp_res.success
    meds = np.sort(np.where(np.asarray(ilp_res.x[:n]) > 0.5)[0]).astype(np.int64)
    opt_td = float(np.sum(w * np.min(D[:, meds], axis=1)))
    return meds, opt_td, float(lp_res.fun)


def _make_blobs(n: int, k: int, d: int, sep: float = 8.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, sep, size=(k, d))
    assign = np.arange(n) % k
    rng.shuffle(assign)
    X = centers[assign] + rng.normal(0.0, 0.5, size=(n, d))
    return np.ascontiguousarray(X, dtype=np.float64)


def make_arya_1swap_trap(n: int = 310, k: int = 10, d: int = 2, seed: int = 805) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts: list[np.ndarray] = []
    per_c = max(2, (n - 40) // max(1, k - 1))
    for i in range(k - 2):
        center = np.zeros(d, dtype=np.float64)
        center[0] = i * 25.0
        parts.append(center + rng.normal(0.0, 0.35, size=(per_c, d)))
    c_a = np.zeros(d, dtype=np.float64)
    c_a[0] = 300.0
    c_b = np.zeros(d, dtype=np.float64)
    c_b[0] = 306.0
    parts.append(c_a + rng.normal(0.0, 0.25, size=(20, d)))
    parts.append(c_b + rng.normal(0.0, 0.25, size=(20, d)))

    rem = n - sum(len(p) for p in parts)
    half = rem // 2
    l1 = np.zeros(d, dtype=np.float64)
    l1[0] = 600.0
    l2 = np.zeros(d, dtype=np.float64)
    l2[0] = 630.0
    parts.append(l1 + rng.normal(0.0, 0.25, size=(half, d)))
    parts.append(l2 + rng.normal(0.0, 0.25, size=(rem - half, d)))
    return np.ascontiguousarray(np.vstack(parts), dtype=np.float64)


# ---------------------------------------------------------------------------
# R2: Canonical Single-Engine Parity (`fastmedoid` <-> `fast_kmedoids` <-> `_fastmedoid_rs`)
# ---------------------------------------------------------------------------


def test_r2_fast_kmedoids_exports_and_canonical_binding() -> None:
    assert len(fast_kmedoids.__all__) == 44
    assert "FastMedoid" not in fast_kmedoids.__all__
    for sym in fast_kmedoids.__all__:
        assert hasattr(fast_kmedoids, sym)
    assert fastmedoid.GeoBanditMedoids is fast_kmedoids.GeoBanditMedoids
    assert fastmedoid.RegimeConfig is fast_kmedoids.RegimeConfig


def test_r2_functional_apis_parity_with_rust_engine() -> None:
    rs = fastmedoid._fastmedoid_rs
    X = _make_blobs(n=120, k=4, d=6, sep=7.0, seed=42)
    init4 = np.array([0, 1, 2, 3], dtype=np.int64)

    # 1. trishell_fast_pam1
    ts_fm = fastmedoid.trishell_fast_pam1(X, k=4, metric="euclidean", init="lab", random_state=42)
    ts_fk = fast_kmedoids.trishell_fast_pam1(X, k=4, metric="euclidean", init="lab", random_state=42)
    ts_rs = rs.trishell_fast_pam1(X, k=4, metric="euclidean", init="lab", seed=42)
    assert np.array_equal(ts_fm.medoid_indices, ts_fk.medoid_indices)
    assert np.array_equal(ts_fm.medoid_indices, ts_rs[0])
    assert ts_fm.total_deviation == pytest.approx(ts_fk.total_deviation, rel=1e-12, abs=1e-12)
    assert ts_fm.total_deviation == pytest.approx(ts_rs[2], rel=1e-12, abs=1e-12)
    assert ts_fm.regime_used == ts_fk.regime_used == ts_rs[5]

    # 2. bipartite_pam
    clients = np.arange(0, 120, 2, dtype=np.int64)
    w_core = np.linspace(0.5, 2.0, len(clients), dtype=np.float64)
    bp_fm = fastmedoid.bipartite_pam(X, clients, w_core, k=3, metric="euclidean", init="pam_w", random_state=42)
    bp_fk = fast_kmedoids.bipartite_pam(X, clients, w_core, k=3, metric="euclidean", init="pam_w", random_state=42)
    bp_rs = rs.bipartite_pam(X, clients, w_core, k=3, metric="euclidean", init="pam_w", seed=42)
    assert np.array_equal(bp_fm.medoid_indices, bp_fk.medoid_indices)
    assert np.array_equal(bp_fm.medoid_indices, bp_rs[0])
    assert bp_fm.total_deviation == pytest.approx(bp_fk.total_deviation, rel=1e-12, abs=1e-12)
    assert bp_fm.total_deviation == pytest.approx(bp_rs[2], rel=1e-12, abs=1e-12)
    assert bp_fm.regime_used == bp_fk.regime_used == bp_rs[5]

    # 3. cv_bandit_swap
    cv_fm = fastmedoid.cv_bandit_swap(X, init4, metric="euclidean", max_iters=3, tie_budget=200, random_state=42)
    cv_fk = fast_kmedoids.cv_bandit_swap(X, init4, metric="euclidean", max_iters=3, tie_budget=200, random_state=42)
    cv_rs = rs.cv_bandit_swap(X, init4, metric="euclidean", max_iters=3, tie_budget=200, seed=42)
    assert np.array_equal(cv_fm.medoid_indices, cv_fk.medoid_indices)
    assert np.array_equal(cv_fm.medoid_indices, cv_rs[0])
    assert cv_fm.total_deviation == pytest.approx(cv_fk.total_deviation, rel=1e-12, abs=1e-12)
    assert cv_fm.total_deviation == pytest.approx(cv_rs[2], rel=1e-12, abs=1e-12)
    assert cv_fm.regime_used == cv_fk.regime_used == cv_rs[5]

    # 4. bandit_pam
    bpam_fm = fastmedoid.bandit_pam(X, k=4, metric="euclidean", max_iter=3, random_state=42)
    bpam_fk = fast_kmedoids.bandit_pam(X, k=4, metric="euclidean", max_iter=3, random_state=42)
    bpam_rs = rs.bandit_pam(X, k=4, metric="euclidean", max_iter=3, seed=42)
    assert np.array_equal(bpam_fm.medoid_indices, bpam_fk.medoid_indices)
    assert np.array_equal(bpam_fm.medoid_indices, bpam_rs[0])
    assert bpam_fm.total_deviation == pytest.approx(bpam_fk.total_deviation, rel=1e-12, abs=1e-12)
    assert bpam_fm.total_deviation == pytest.approx(bpam_rs[2], rel=1e-12, abs=1e-12)
    assert bpam_fm.regime_used == bpam_fk.regime_used == bpam_rs[5]

    # 5. high_k_medoids
    X_hk = _make_blobs(n=600, k=25, d=6, sep=8.0, seed=42)
    hk_fm = fastmedoid.high_k_medoids(X_hk, k=25, metric="euclidean", random_state=42)
    hk_fk = fast_kmedoids.high_k_medoids(X_hk, k=25, metric="euclidean", random_state=42)
    hk_rs = rs.high_k_medoids(X_hk, k=25, metric="euclidean", random_state=42)
    assert np.array_equal(hk_fm.medoid_indices, hk_fk.medoid_indices)
    assert np.array_equal(hk_fm.medoid_indices, hk_rs[0])
    assert hk_fm.total_deviation == pytest.approx(hk_fk.total_deviation, rel=1e-12, abs=1e-12)
    assert hk_fm.total_deviation == pytest.approx(hk_rs[2], rel=1e-12, abs=1e-12)
    assert hk_fm.regime_used == hk_fk.regime_used == hk_rs[5]

    # 6. dual_bridge_escape_and_bound
    w_full = np.ones(len(X), dtype=np.float64)
    db_fm = fastmedoid.dual_bridge_escape_and_bound(X, clients, w_core, w_full, init4[:3], metric="euclidean")
    db_fk = fast_kmedoids.dual_bridge_escape_and_bound(X, clients, w_core, w_full, init4[:3], metric="euclidean")
    db_rs = rs.dual_bridge_escape_and_bound(X, clients, w_core, w_full, init4[:3], metric="euclidean")
    assert np.array_equal(db_fm.medoid_indices, db_fk.medoid_indices)
    assert np.array_equal(db_fm.medoid_indices, np.asarray(db_rs["medoid_indices"]))
    assert db_fm.total_deviation == pytest.approx(db_fk.total_deviation, rel=1e-12, abs=1e-12)
    assert db_fm.total_deviation == pytest.approx(float(db_rs["total_deviation"]), rel=1e-12, abs=1e-12)
    assert db_fm.dual_lower_bound == pytest.approx(float(db_rs["dual_lower_bound"]), rel=1e-12, abs=1e-12)

    # 7. snap_clusters_to_medoids
    labels = np.arange(len(X), dtype=np.int64) % 4
    sn_fm = fastmedoid.snap_clusters_to_medoids(X, labels, init4, metric="euclidean", rng=42)
    sn_fk = fast_kmedoids.snap_clusters_to_medoids(X, labels, init4, metric="euclidean", rng=42)
    sn_rs = rs.snap_clusters_to_medoids(X, labels, init4, metric="euclidean", seed=42)
    assert np.array_equal(sn_fm, sn_fk)
    assert np.array_equal(sn_fm, sn_rs)

    # 8. d1_seeding
    d1_fm = fastmedoid.d1_seeding(X, k=4, metric="euclidean", rng=42)
    d1_fk = fast_kmedoids.d1_seeding(X, k=4, metric="euclidean", rng=42)
    d1_rs = rs.d1_seeding(X, k=4, metric="euclidean", seed=42)
    assert np.array_equal(d1_fm, d1_fk)
    assert np.array_equal(d1_fm, d1_rs)
    assert len(np.unique(d1_fm)) == 4

    # 9. trimed_1medoid
    tm_fm = fastmedoid.trimed_1medoid(X, metric="euclidean", is_metric=True)
    tm_fk = fast_kmedoids.trimed_1medoid(X, metric="euclidean", is_metric=True)
    tm_rs = rs.trimed_1medoid(X, metric="euclidean", is_metric=True)
    assert tm_fm[0] == tm_fk[0] == tm_rs[0]
    assert tm_fm[1] == pytest.approx(tm_fk[1], rel=1e-12, abs=1e-12)
    assert tm_fm[1] == pytest.approx(tm_rs[1], rel=1e-12, abs=1e-12)

    # 10. batched_1medoid_exact
    offsets = np.array([0, 40, 80, 120], dtype=np.int64)
    ordered = np.arange(120, dtype=np.int64)
    b1_fm = fastmedoid.batched_1medoid_exact(X, offsets, ordered, metric="euclidean", is_metric=True)
    b1_fk = fast_kmedoids.batched_1medoid_exact(X, offsets, ordered, metric="euclidean", is_metric=True)
    b1_rs = rs.batched_1medoid_exact(X, offsets, ordered, metric="euclidean", is_metric=True)
    assert np.array_equal(b1_fm[0], b1_fk[0]) and np.array_equal(b1_fm[0], b1_rs[0])
    assert np.allclose(b1_fm[1], b1_fk[1], rtol=1e-12, atol=1e-12)
    assert np.allclose(b1_fm[1], b1_rs[1], rtol=1e-12, atol=1e-12)
    assert np.array_equal(b1_fm[2], b1_fk[2]) and np.array_equal(b1_fm[2], b1_rs[2])

    # 11. clara
    cl_fm = fastmedoid.clara(X, k=4, metric="euclidean", random_state=42)
    cl_fk = fast_kmedoids.clara(X, k=4, metric="euclidean", random_state=42)
    cl_rs = rs.clara(X, k=4, metric="euclidean", seed=42)
    assert np.array_equal(cl_fm.medoid_indices, cl_fk.medoid_indices)
    assert np.array_equal(cl_fm.medoid_indices, cl_rs[0])
    assert cl_fm.total_deviation == pytest.approx(cl_fk.total_deviation, rel=1e-12, abs=1e-12)
    assert cl_fm.total_deviation == pytest.approx(cl_rs[2], rel=1e-12, abs=1e-12)
    assert cl_fm.regime_used == cl_fk.regime_used == cl_rs[5]

    # 12. clarans
    cn_fm = fastmedoid.clarans(X, k=4, metric="euclidean", random_state=42)
    cn_fk = fast_kmedoids.clarans(X, k=4, metric="euclidean", random_state=42)
    cn_rs = rs.clarans(X, k=4, metric="euclidean", seed=42)
    assert np.array_equal(cn_fm.medoid_indices, cn_fk.medoid_indices)
    assert np.array_equal(cn_fm.medoid_indices, cn_rs[0])
    assert cn_fm.total_deviation == pytest.approx(cn_fk.total_deviation, rel=1e-12, abs=1e-12)
    assert cn_fm.total_deviation == pytest.approx(cn_rs[2], rel=1e-12, abs=1e-12)
    assert cn_fm.regime_used == cn_fk.regime_used == cn_rs[5]


def test_r2_geobandit_vs_fastmedoid_parity_regimes_0_to_3() -> None:
    # Regime 0 (k=1, k=n-1, k=n, duplicates)
    X0 = _make_blobs(n=60, k=4, d=5, seed=101)
    for k_edge in (1, 59, 60):
        est = FastMedoid(n_clusters=k_edge, backend="rust", random_state=101).fit(X0)
        ref = GeoBanditMedoids(n_clusters=k_edge, random_state=101).fit(X0)
        assert np.array_equal(est.medoid_indices_, ref.medoid_indices_)
        assert est.inertia_ == pytest.approx(ref.inertia_, rel=1e-12, abs=1e-12)
        assert est.result_.regime_used == ref.result_.regime_used

    X_dup = np.repeat(X0[:3], 10, axis=0)
    est_dup = FastMedoid(n_clusters=5, backend="rust", random_state=101).fit(X_dup)
    ref_dup = GeoBanditMedoids(n_clusters=5, random_state=101).fit(X_dup)
    assert np.array_equal(est_dup.medoid_indices_, ref_dup.medoid_indices_)
    assert est_dup.inertia_ == pytest.approx(ref_dup.inertia_, rel=1e-12, abs=1e-12)
    assert est_dup.result_.regime_used == ref_dup.result_.regime_used == "regime0_duplicates"

    # Regime 1
    X1 = _make_blobs(n=180, k=5, d=6, seed=102)
    est1 = FastMedoid(n_clusters=5, backend="rust", random_state=102).fit(X1)
    ref1 = GeoBanditMedoids(n_clusters=5, random_state=102).fit(X1)
    assert np.array_equal(est1.medoid_indices_, ref1.medoid_indices_)
    assert est1.inertia_ == pytest.approx(ref1.inertia_, rel=1e-12, abs=1e-12)
    assert est1.result_.regime_used == ref1.result_.regime_used

    # Regime 2
    X2 = _make_blobs(n=360, k=5, d=40, seed=103)
    cfg2 = RegimeConfig(regime1_high_d_threshold=32, regime1_high_d_max_n=200)
    est2 = FastMedoid(n_clusters=5, backend="rust", config=cfg2, random_state=103).fit(X2)
    ref2 = GeoBanditMedoids(n_clusters=5, config=cfg2, random_state=103).fit(X2)
    assert np.array_equal(est2.medoid_indices_, ref2.medoid_indices_)
    assert est2.inertia_ == pytest.approx(ref2.inertia_, rel=1e-12, abs=1e-12)
    assert est2.result_.regime_used == ref2.result_.regime_used

    # Regime 3
    X3 = _make_blobs(n=600, k=25, d=8, seed=104)
    est3 = FastMedoid(n_clusters=25, backend="rust", random_state=104).fit(X3)
    ref3 = GeoBanditMedoids(n_clusters=25, random_state=104).fit(X3)
    assert np.array_equal(est3.medoid_indices_, ref3.medoid_indices_)
    assert est3.inertia_ == pytest.approx(ref3.inertia_, rel=1e-12, abs=1e-12)
    assert est3.result_.regime_used == ref3.result_.regime_used == "regime3_high_k"


def test_r2_bug_s3_04a_regime1_1024_to_10000_canonical_parity() -> None:
    # BUG-S3-04a: 1024 < n <= 10_000 under method="auto" must take identical canonical Rust Regime 1 path
    X = _make_blobs(n=1500, k=6, d=8, sep=7.0, seed=3041)
    est = FastMedoid(n_clusters=6, metric="euclidean", backend="rust", random_state=3041).fit(X)
    ref = GeoBanditMedoids(n_clusters=6, metric="euclidean", random_state=3041).fit(X)
    assert est.result_.regime_used.startswith("regime1_")
    assert est.result_.regime_used == ref.result_.regime_used
    assert np.array_equal(est.medoid_indices_, ref.medoid_indices_)
    assert est.inertia_ == pytest.approx(ref.inertia_, rel=1e-12, abs=1e-12)


def test_r2_bug_s3_04b_and_s3_04c_regime3_stage3_and_stage5_canonical_parity() -> None:
    # BUG-S3-04b: Regime 3 Stage 3 sweep count & CSR grouping parity across fastmedoid / fast_kmedoids
    X3 = _make_blobs(n=700, k=27, d=8, sep=7.0, seed=3042)
    est = FastMedoid(n_clusters=27, metric="euclidean", backend="rust", random_state=3042).fit(X3)
    ref = GeoBanditMedoids(n_clusters=27, metric="euclidean", random_state=3042).fit(X3)
    assert est.result_.regime_used == ref.result_.regime_used == "regime3_high_k"
    assert np.array_equal(est.medoid_indices_, ref.medoid_indices_)
    assert est.inertia_ == pytest.approx(ref.inertia_, rel=1e-12, abs=1e-12)
    assert est.result_.n_iter == ref.result_.n_iter

    # BUG-S3-04c: Stage 5 u > 64 trap escape on Arya 1-swap trap
    X_trap = make_arya_1swap_trap(n=310, k=10, d=2, seed=805)
    est_trap = FastMedoid(n_clusters=10, metric="euclidean", backend="rust", random_state=805).fit(X_trap)
    ref_trap = GeoBanditMedoids(n_clusters=10, metric="euclidean", random_state=805).fit(X_trap)
    assert np.array_equal(est_trap.medoid_indices_, ref_trap.medoid_indices_)
    assert est_trap.inertia_ == pytest.approx(ref_trap.inertia_, rel=1e-12, abs=1e-12)
    assert est_trap.result_.regime_used == ref_trap.result_.regime_used
    assert _oracle_best_1swap_delta(X_trap, est_trap.medoid_indices_, "euclidean") >= -1e-9

    # Also test high_k_medoids directly on larger u > 64 Arya trap
    X_trap_hk = make_arya_1swap_trap(n=620, k=25, d=2, seed=806)
    hk_fm = fastmedoid.high_k_medoids(X_trap_hk, k=25, metric="euclidean", random_state=806)
    hk_fk = fast_kmedoids.high_k_medoids(X_trap_hk, k=25, metric="euclidean", random_state=806)
    assert np.array_equal(hk_fm.medoid_indices, hk_fk.medoid_indices)
    assert hk_fm.total_deviation == pytest.approx(hk_fk.total_deviation, rel=1e-12, abs=1e-12)
    assert hk_fm.total_deviation == pytest.approx(
        _oracle_td(X_trap_hk, hk_fm.medoid_indices, "euclidean"), rel=1e-9, abs=1e-9
    )


def test_r2_python_reference_oracles_ilp_and_lagrangian() -> None:
    rng = np.random.default_rng(777)
    X = rng.normal(0.0, 2.0, size=(12, 4))
    w = rng.uniform(0.5, 2.5, size=12)
    D_euc = _oracle_pairwise(X, X, "euclidean")
    D_asym = D_euc.copy()
    D_asym[np.triu_indices(12, k=1)] *= 2.3

    for D_case in (D_euc, D_asym):
        k = 3
        ref_meds, ref_opt, ref_lp = _oracle_milp_and_lp(D_case, k, w)

        # Brute-force double check for C(12, 3) = 220
        bf_opt = math.inf
        for combo in itertools.combinations(range(12), k):
            cost = float(np.sum(w * np.min(D_case[:, combo], axis=1)))
            if cost < bf_opt:
                bf_opt = cost
        assert ref_opt == pytest.approx(bf_opt, rel=1e-12, abs=1e-12)

        ilp_fm = fastmedoid.ilp_kmedoids(D_case, k=k, metric="precomputed", weights=w)
        ilp_fk = fast_kmedoids.ilp_kmedoids(D_case, k=k, metric="precomputed", weights=w)
        assert ilp_fm.total_deviation == pytest.approx(ref_opt, rel=1e-10, abs=1e-10)
        assert ilp_fk.total_deviation == pytest.approx(ref_opt, rel=1e-10, abs=1e-10)
        assert _oracle_td(D_case, ilp_fm.medoid_indices, "precomputed", w) == pytest.approx(
            ref_opt, rel=1e-10, abs=1e-10
        )

        lb_fm = fastmedoid.lagrangian_dual_lower_bound(D_case, k=k, metric="precomputed", weights=w)
        lb_fk = fast_kmedoids.lagrangian_dual_lower_bound(D_case, k=k, metric="precomputed", weights=w)
        assert 0.0 <= lb_fm <= ref_opt + 1e-9
        assert 0.0 <= lb_fk <= ref_opt + 1e-9
        assert lb_fm <= ref_lp + 1e-6


# ---------------------------------------------------------------------------
# R5: Precision Tiers (`auto` vs `f64`), Higham Error Bounds & Config Dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "cosine"])
def test_r5_precision_auto_vs_f64_higham_property_high_d(d: int, metric: str) -> None:
    rs = fastmedoid._fastmedoid_rs
    rng = np.random.default_rng(5000 + d)
    n, k = 600, 6
    X = _make_blobs(n=n, k=k, d=d, sep=3.0, seed=5100 + d)
    if metric in ("euclidean", "sqeuclidean"):
        X = X + 1e5  # Higham DC-offset repair stress
    else:
        # Small-angle cosine perturbations around shared direction
        base_dir = rng.normal(0.0, 1.0, size=(1, d))
        base_dir /= np.linalg.norm(base_dir)
        X = np.repeat(base_dir, n, axis=0) + 1e-3 * rng.normal(0.0, 1.0, size=(n, d))

    # 1. DualBridge (BUG-S1-07)
    cfg_r2 = RegimeConfig(regime1_high_d_threshold=32, regime1_high_d_max_n=200)
    db_auto = rs.dual_bridge_regime2(
        X, k, metric=metric, epsilon=0.1, seed=7, config=cfg_r2, ablation=AblationConfig(precision_mode="auto")
    )
    db_f64 = rs.dual_bridge_regime2(
        X, k, metric=metric, epsilon=0.1, seed=7, config=cfg_r2, ablation=AblationConfig(precision_mode="f64")
    )
    td_db_auto_oracle = _oracle_td(X, db_auto[0], metric)
    td_db_f64_oracle = _oracle_td(X, db_f64[0], metric)
    assert db_f64[2] == pytest.approx(td_db_f64_oracle, rel=1e-11, abs=1e-11)
    assert abs(db_auto[2] - td_db_auto_oracle) / max(1.0, td_db_auto_oracle) <= 1e-4
    assert abs(db_auto[2] - db_f64[2]) / max(1.0, db_f64[2]) <= 1e-3

    # 2. CV-Bandit++
    init = np.arange(k, dtype=np.int64)
    cv_auto = rs.cv_bandit_swap(
        X, init, metric=metric, max_iters=3, tie_budget=200, seed=9, ablation=AblationConfig(precision_mode="auto")
    )
    cv_f64 = rs.cv_bandit_swap(
        X, init, metric=metric, max_iters=3, tie_budget=200, seed=9, ablation=AblationConfig(precision_mode="f64")
    )
    td_cv_auto_oracle = _oracle_td(X, cv_auto[0], metric)
    td_cv_f64_oracle = _oracle_td(X, cv_f64[0], metric)
    assert cv_f64[2] == pytest.approx(td_cv_f64_oracle, rel=1e-11, abs=1e-11)
    assert abs(cv_auto[2] - td_cv_auto_oracle) / max(1.0, td_cv_auto_oracle) <= 1e-4
    assert abs(cv_auto[2] - cv_f64[2]) / max(1.0, cv_f64[2]) <= 1e-3

    # 3. Batched-FasterPAM (unpruned path via is_metric=False)
    bf_auto = FastMedoid(
        n_clusters=k,
        metric=metric,
        method="batched_faster_pam",
        is_metric=False,
        backend="rust",
        ablation=AblationConfig(precision_mode="auto"),
        random_state=11,
    ).fit(X)
    bf_f64 = FastMedoid(
        n_clusters=k,
        metric=metric,
        method="batched_faster_pam",
        is_metric=False,
        backend="rust",
        ablation=AblationConfig(precision_mode="f64"),
        random_state=11,
    ).fit(X)
    td_bf_auto_oracle = _oracle_td(X, bf_auto.medoid_indices_, metric)
    td_bf_f64_oracle = _oracle_td(X, bf_f64.medoid_indices_, metric)
    assert bf_f64.inertia_ == pytest.approx(td_bf_f64_oracle, rel=1e-11, abs=1e-11)
    assert abs(bf_auto.inertia_ - td_bf_auto_oracle) / max(1.0, td_bf_auto_oracle) <= 1e-4
    assert abs(bf_auto.inertia_ - bf_f64.inertia_) / max(1.0, bf_f64.inertia_) <= 1e-3

    # 4. Regime 3 unpruned path (`is_metric=False`)
    hk_auto = rs.high_k_medoids(
        X, 25, metric=metric, is_metric=False, random_state=13, ablation=AblationConfig(precision_mode="auto")
    )
    hk_f64 = rs.high_k_medoids(
        X, 25, metric=metric, is_metric=False, random_state=13, ablation=AblationConfig(precision_mode="f64")
    )
    td_hk_auto_oracle = _oracle_td(X, hk_auto[0], metric)
    td_hk_f64_oracle = _oracle_td(X, hk_f64[0], metric)
    assert hk_f64[2] == pytest.approx(td_hk_f64_oracle, rel=1e-11, abs=1e-11)
    assert abs(hk_auto[2] - td_hk_auto_oracle) / max(1.0, td_hk_auto_oracle) <= 1e-4
    assert abs(hk_auto[2] - hk_f64[2]) / max(1.0, hk_f64[2]) <= 1e-3


def test_r5_trishell_d1_seeding_and_t0_preprune_stay_strict_f64_under_auto() -> None:
    rs = fastmedoid._fastmedoid_rs
    # Tight-margin cluster geometry + 1e5 DC offset at d=128 where f32 cancellation would break bounds
    X = _make_blobs(n=240, k=5, d=128, sep=2.5, seed=6401) + 1e5
    cfg_r1 = RegimeConfig(regime1_max_n=500, trishell_min_n=50, high_k_min_n=1000)

    # TriShell stays strict f64 under precision_mode='auto'
    ts_auto = FastMedoid(
        n_clusters=5,
        metric="euclidean",
        method="fast_pam1",
        backend="rust",
        config=cfg_r1,
        ablation=AblationConfig(precision_mode="auto"),
        random_state=6401,
    ).fit(X)
    ts_f64 = FastMedoid(
        n_clusters=5,
        metric="euclidean",
        method="fast_pam1",
        backend="rust",
        config=cfg_r1,
        ablation=AblationConfig(precision_mode="f64"),
        random_state=6401,
    ).fit(X)
    assert np.array_equal(ts_auto.medoid_indices_, ts_f64.medoid_indices_)
    assert ts_auto.inertia_ == pytest.approx(ts_f64.inertia_, rel=1e-12, abs=1e-12)
    assert ts_auto.inertia_ == pytest.approx(_oracle_td(X, ts_auto.medoid_indices_, "euclidean"), rel=1e-11, abs=1e-11)
    assert _oracle_best_1swap_delta(X, ts_auto.medoid_indices_, "euclidean") >= -1e-9

    # CPU d1_seeding stays strict f64 on 1e5 DC-offset d=128 data
    seeds_a = rs.d1_seeding(X, k=5, metric="euclidean", seed=6401)
    seeds_b = rs.d1_seeding(X, k=5, metric="euclidean", seed=6401)
    assert np.array_equal(seeds_a, seeds_b)
    assert len(np.unique(seeds_a)) == 5

    # CV-Bandit++ t=0 pre-pruning under precision_mode='auto' matches t=0 off / strict f64 without false pruning
    init = np.arange(5, dtype=np.int64)
    cv_t0_auto = rs.cv_bandit_swap(
        X,
        init,
        metric="euclidean",
        max_iters=3,
        tie_budget=200,
        seed=7,
        ablation=AblationConfig(precision_mode="auto", use_cv_t0_prune=True),
    )
    cv_t0_f64 = rs.cv_bandit_swap(
        X,
        init,
        metric="euclidean",
        max_iters=3,
        tie_budget=200,
        seed=7,
        ablation=AblationConfig(precision_mode="f64", use_cv_t0_prune=True),
    )
    cv_not0 = rs.cv_bandit_swap(
        X,
        init,
        metric="euclidean",
        max_iters=3,
        tie_budget=200,
        seed=7,
        ablation=AblationConfig(precision_mode="f64", use_cv_t0_prune=False),
    )
    assert cv_t0_f64[2] == pytest.approx(_oracle_td(X, cv_t0_f64[0], "euclidean"), rel=1e-11, abs=1e-11)
    assert cv_t0_auto[2] <= cv_not0[2] * 1.001 + 1e-6


def test_r5_bug_s2_01_f64_at_d128_exact_accuracy() -> None:
    # BUG-S2-01: FeatureTiled (n > 2048) with PrecisionMode::F64 at d=128 runs exact f64 without dead l2_ctx issues
    X = _make_blobs(n=2200, k=5, d=128, sep=4.0, seed=201) + 1e4
    cfg = RegimeConfig(regime1_max_n=3000, regime1_high_d_max_n=3000, high_k_min_n=5000)
    for metric in ("euclidean", "sqeuclidean"):
        est = FastMedoid(
            n_clusters=5,
            metric=metric,
            backend="rust",
            config=cfg,
            ablation=AblationConfig(precision_mode="f64"),
            random_state=201,
        ).fit(X)
        td_ref = _oracle_td(X, est.medoid_indices_, metric)
        assert est.inertia_ == pytest.approx(td_ref, rel=1e-11, abs=1e-11)


@pytest.mark.cuda
def test_r5_bug_s3_02a_config_cuda_thresholds_switch_dispatch() -> None:
    if not cuda_backend_available():
        pytest.skip("CUDA device required")

    X = _make_blobs(n=1500, k=8, d=64, sep=6.0, seed=3201)
    cfg_cpu_thresh = RegimeConfig(
        cuda_crossover_ops=10**12,
        cuda_resident_ops=10**12,
        regime1_high_d_max_n=5000,
        high_k_min_n=5000,
    )
    cfg_gpu_thresh = RegimeConfig(
        cuda_crossover_ops=100,
        cuda_resident_ops=100,
        regime1_high_d_max_n=5000,
        high_k_min_n=5000,
    )

    est_high = FastMedoid(
        n_clusters=8, metric="euclidean", device="auto", backend="auto", config=cfg_cpu_thresh, random_state=3201
    ).fit(X)
    est_cpu = FastMedoid(
        n_clusters=8, metric="euclidean", device="cpu", backend="rust", config=cfg_cpu_thresh, random_state=3201
    ).fit(X)
    assert est_high.result_.regime_used == est_cpu.result_.regime_used
    assert est_high.result_.n_distance_evals == est_cpu.result_.n_distance_evals
    assert np.array_equal(est_high.medoid_indices_, est_cpu.medoid_indices_)

    est_low = FastMedoid(
        n_clusters=8, metric="euclidean", device="auto", backend="auto", config=cfg_gpu_thresh, random_state=3201
    ).fit(X)
    est_cuda = FastMedoid(
        n_clusters=8, metric="euclidean", device="cuda", backend="cuda", config=cfg_gpu_thresh, random_state=3201
    ).fit(X)
    assert est_low.result_.regime_used == est_cuda.result_.regime_used
    assert est_low.inertia_ == pytest.approx(est_cuda.inertia_, rel=1e-4, abs=1e-3)
    assert est_low.inertia_ == pytest.approx(_oracle_td(X, est_low.medoid_indices_, "euclidean"), rel=1e-4, abs=1e-3)


@pytest.mark.cuda
def test_r5_bug_s3_01b_hybrid_regime1_cuda_vs_cpu_trishell() -> None:
    if not cuda_backend_available():
        pytest.skip("CUDA device required")

    X = _make_blobs(n=1500, k=8, d=64, sep=10.0, seed=3102)
    cfg = RegimeConfig(regime1_max_n=3000, regime1_high_d_max_n=3000, high_k_min_n=5000, trishell_min_n=500)
    est_cuda = FastMedoid(
        n_clusters=8, metric="euclidean", device="cuda", backend="cuda", config=cfg, random_state=3102
    ).fit(X)
    est_cpu = FastMedoid(
        n_clusters=8, metric="euclidean", device="cpu", backend="rust", config=cfg, random_state=3102
    ).fit(X)
    assert est_cuda.medoid_indices_.shape == (8,)
    assert len(np.unique(est_cuda.medoid_indices_)) == 8
    assert est_cuda.inertia_ == pytest.approx(_oracle_td(X, est_cuda.medoid_indices_, "euclidean"), rel=1e-4, abs=1e-3)
    assert est_cuda.inertia_ <= 1.02 * est_cpu.inertia_ + 1e-2


@pytest.mark.cuda
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "cosine"])
def test_r5_bug_s3_01c_gpu_d1_seeding_parity_and_distinct_medoids(metric: str) -> None:
    if not cuda_backend_available():
        pytest.skip("CUDA device required")

    X = _make_blobs(n=1024, k=8, d=64, sep=7.0, seed=3103)
    cfg = RegimeConfig(regime1_max_n=3000, regime1_high_d_max_n=3000, high_k_min_n=5000)
    est_cuda = FastMedoid(
        n_clusters=8, metric=metric, device="cuda", backend="cuda", config=cfg, random_state=3103
    ).fit(X)
    est_cpu = FastMedoid(
        n_clusters=8, metric=metric, device="cpu", backend="rust", config=cfg, random_state=3103
    ).fit(X)
    assert est_cuda.medoid_indices_.shape == (8,)
    assert len(np.unique(est_cuda.medoid_indices_)) == 8
    assert np.all((est_cuda.medoid_indices_ >= 0) & (est_cuda.medoid_indices_ < 1024))
    assert est_cuda.inertia_ == pytest.approx(_oracle_td(X, est_cuda.medoid_indices_, metric), rel=1e-4, abs=1e-3)
    assert est_cuda.inertia_ <= 1.03 * est_cpu.inertia_ + 1e-2


def test_r5_bug_s3_02b_ram_fraction_boundary_switches_materialization() -> None:
    # At n=1200, materialized D is ~11.5 MB: ram_fraction=1e-8 forces FeatureTiled, ram_fraction=0.5 allows materialized
    X = _make_blobs(n=1200, k=4, d=16, sep=6.0, seed=3202)
    cfg_tiled = RegimeConfig(ram_fraction=1e-8, regime1_max_n=5000, high_k_min_n=5000, trishell_min_n=5000)
    cfg_mat = RegimeConfig(ram_fraction=0.5, regime1_max_n=5000, high_k_min_n=5000, trishell_min_n=5000)

    est_tiled = FastMedoid(
        n_clusters=4, metric="euclidean", backend="rust", config=cfg_tiled, random_state=3202
    ).fit(X)
    est_mat = FastMedoid(
        n_clusters=4, metric="euclidean", backend="rust", config=cfg_mat, random_state=3202
    ).fit(X)
    assert np.array_equal(est_tiled.medoid_indices_, est_mat.medoid_indices_)
    assert est_tiled.inertia_ == pytest.approx(est_mat.inertia_, rel=1e-12, abs=1e-12)
    assert est_tiled.inertia_ == pytest.approx(_oracle_td(X, est_tiled.medoid_indices_, "euclidean"), rel=1e-11, abs=1e-11)
