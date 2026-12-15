# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Pairwise distance and tiled matrix-free wrappers delegating to `_fastmedoid_rs`."""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np

from fast_kmedoids._rs_bridge import (
    get_rs,
    has_rs,
    prep_2d_array,
    validate_device_str,
    validate_precision_mode,
    validate_strict_bool,
)
from fast_kmedoids.metrics import FEATURE_METRICS, validate_features

_CUDA_CROSSOVER_OPS = 4_000_000
_CUDA_RESIDENT_OPS = 2_000_000


def cuda_is_available() -> bool:
    """Return True iff native Rust CUDA execution is available."""
    if not has_rs():
        return False
    try:
        return bool(get_rs().capabilities().get("cuda", False))
    except Exception:
        return False


def resolve_device(
    device: str,
    metric: str,
    n_a: int,
    n_b: int,
    d: int,
    resident: bool = False,
) -> str:
    """Resolve compute device (`'cpu'` or `'cuda'`) from user preference and workload size."""
    dev = validate_device_str(device)
    if metric not in FEATURE_METRICS:
        raise ValueError(
            f"Unsupported feature metric {metric!r}; expected one of {FEATURE_METRICS}"
        )
    if metric in ("manhattan", "chebyshev"):
        return "cpu"
    if dev == "cpu":
        return "cpu"
    if dev == "cuda":
        if not cuda_is_available():
            raise RuntimeError("CUDA device requested, but Rust CUDA backend is unavailable")
        return "cuda"
    if cuda_is_available():
        threshold = _CUDA_RESIDENT_OPS if resident else _CUDA_CROSSOVER_OPS
        if int(n_a) * int(n_b) * int(d) >= threshold:
            return "cuda"
    return "cpu"


def _resolve_precision_mode(
    center: bool,
    dtype: Optional[np.dtype],
    precision_mode: Optional[str],
) -> tuple[str, Optional[np.dtype]]:
    if precision_mode is not None:
        pm = validate_precision_mode(precision_mode) or "auto"
        out_dt = np.dtype(dtype) if dtype is not None else None
        return pm, out_dt
    if dtype is not None:
        dt = np.dtype(dtype)
        if dt == np.dtype(np.float64):
            return "f64", dt
        if dt == np.dtype(np.float32):
            return ("f32_centered" if center else "f32_uncentered"), dt
        raise ValueError(f"dtype must be float32 or float64, got {dt}")
    return ("auto" if center else "f32_uncentered"), None


def tiled_pairwise_distances(
    X_a: np.ndarray,
    X_b: Optional[np.ndarray] = None,
    metric: str = "euclidean",
    device: str = "auto",
    center: bool = True,
    dtype: Optional[np.dtype] = None,
    _ref_mean: Optional[np.ndarray] = None,
    precision_mode: Optional[str] = None,
) -> np.ndarray:
    """Compute pairwise distances via canonical `_fastmedoid_rs.pairwise_distances`."""
    if metric not in FEATURE_METRICS:
        raise ValueError(
            f"Unsupported metric {metric!r}; expected one of {FEATURE_METRICS}"
        )
    same_input = X_b is None or X_b is X_a
    A = prep_2d_array(X_a, name="X_a")
    B = A if same_input else prep_2d_array(X_b, name="X_b")
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {A.shape[1]} != {B.shape[1]}")

    dev = resolve_device(device, metric, A.shape[0], B.shape[0], A.shape[1], resident=False)
    pm, out_dt = _resolve_precision_mode(bool(center), dtype, precision_mode)

    xa_in = A
    xb_in = None if same_input else B
    if _ref_mean is not None and center and metric in ("euclidean", "sqeuclidean"):
        mu = np.asarray(_ref_mean, dtype=np.float64)
        xa_in = np.ascontiguousarray(np.asarray(A, dtype=np.float64) - mu, dtype=A.dtype)
        if xb_in is not None:
            xb_in = np.ascontiguousarray(np.asarray(B, dtype=np.float64) - mu, dtype=B.dtype)

    out = get_rs().pairwise_distances(
        xa_in,
        xb_in,
        metric=metric,
        precision_mode=pm,
        device=dev,
    )
    if out_dt is not None and out.dtype != out_dt:
        out = out.astype(out_dt, copy=False)
    return np.ascontiguousarray(out)


def compute_small_pairwise_f64(X: np.ndarray, metric: str) -> np.ndarray:
    """Compute float64 pairwise distance matrix on CPU."""
    return tiled_pairwise_distances(
        X, None, metric=metric, device="cpu", center=True, dtype=np.float64
    )


class GpuTileContext:
    """Matrix-free tiled feature context backed by `_fastmedoid_rs.pairwise_distances`."""

    def __init__(
        self,
        X: np.ndarray,
        metric: str = "euclidean",
        device: str = "auto",
        center: bool = True,
        dtype: Optional[np.dtype] = None,
    ) -> None:
        X_arr = validate_features(X, name="X", dtype=None)
        self.n, self.d = X_arr.shape
        self.metric = metric
        self.device = resolve_device(device, metric, self.n, self.n, self.d, resident=True)
        self.work_dtype = np.dtype(np.float64 if dtype is None else dtype)
        self.center = validate_strict_bool(center, "center")
        self.X_raw = np.ascontiguousarray(X_arr)
        self.precision_mode, _ = _resolve_precision_mode(self.center, dtype, None)

    def eval_tile(
        self,
        row_start: int,
        row_end: int,
        col_indices: np.ndarray,
        zero_self: bool = True,
    ) -> np.ndarray:
        """Evaluate `(row_end - row_start, len(col_indices))` tile in `float64`."""
        cols = np.asarray(col_indices, dtype=np.int64)
        m = row_end - row_start
        b = len(cols)
        if m == 0 or b == 0:
            return np.empty((m, b), dtype=np.float64)
        out = tiled_pairwise_distances(
            self.X_raw[row_start:row_end],
            self.X_raw[cols],
            metric=self.metric,
            device=self.device,
            center=self.center,
            dtype=np.float64,
        )
        if zero_self:
            rows = np.arange(row_start, row_end, dtype=np.int64)[:, None]
            out[rows == cols[None, :]] = 0.0
        return np.ascontiguousarray(out, dtype=np.float64)

    def eval_subset(
        self,
        row_indices: np.ndarray,
        col_indices: np.ndarray,
        zero_self: bool = True,
    ) -> np.ndarray:
        """Evaluate arbitrary `(len(row_indices), len(col_indices))` submatrix in `float64`."""
        rows = np.asarray(row_indices, dtype=np.int64)
        cols = np.asarray(col_indices, dtype=np.int64)
        m = len(rows)
        b = len(cols)
        if m == 0 or b == 0:
            return np.empty((m, b), dtype=np.float64)
        out = tiled_pairwise_distances(
            self.X_raw[rows],
            self.X_raw[cols],
            metric=self.metric,
            device=self.device,
            center=self.center,
            dtype=np.float64,
        )
        if zero_self:
            out[rows[:, None] == cols[None, :]] = 0.0
        return np.ascontiguousarray(out, dtype=np.float64)

    def eval_cols(self, col_indices: np.ndarray, m_blk: Optional[int] = None) -> np.ndarray:
        """Evaluate full `(n, len(col_indices))` columns in row tiles."""
        cols = np.asarray(col_indices, dtype=np.int64)
        blk = m_blk or (4096 if self.device == "cuda" else 2048)
        out = np.empty((self.n, len(cols)), dtype=np.float64)
        for r0 in range(0, self.n, blk):
            r1 = min(self.n, r0 + blk)
            out[r0:r1] = self.eval_tile(r0, r1, cols, zero_self=True)
        return out


TileContext = GpuTileContext


def tiled_nearest_two_medoids(
    X: np.ndarray,
    medoid_indices: np.ndarray,
    metric: str = "euclidean",
    device: str = "auto",
    ctx: Optional[GpuTileContext] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(n1, n2, d1, d2)` in row tiles without materializing `(n, n)`."""
    tile_ctx = ctx if ctx is not None else GpuTileContext(X, metric=metric, device=device)
    meds = np.asarray(medoid_indices, dtype=np.int64)
    n = tile_ctx.n
    k = len(meds)
    m_blk = 4096 if tile_ctx.device == "cuda" else 2048
    n1 = np.empty(n, dtype=np.int64)
    n2 = np.full(n, -1, dtype=np.int64)
    d1 = np.empty(n, dtype=np.float64)
    d2 = np.full(n, np.inf, dtype=np.float64)

    for r0 in range(0, n, m_blk):
        r1 = min(n, r0 + m_blk)
        d_tile = tile_ctx.eval_tile(r0, r1, meds, zero_self=True)
        s1 = np.argmin(d_tile, axis=1).astype(np.int64)
        n1[r0:r1] = s1
        d1[r0:r1] = d_tile[np.arange(r1 - r0), s1]
        if k > 1:
            d_tile[np.arange(r1 - r0), s1] = np.inf
            s2 = np.argmin(d_tile, axis=1).astype(np.int64)
            n2[r0:r1] = s2
            d2[r0:r1] = d_tile[np.arange(r1 - r0), s2]
    return n1, n2, d1, d2


def tiled_batched_swap_deltas(
    X: np.ndarray,
    medoid_indices: np.ndarray,
    batch_cands: np.ndarray,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    weights: np.ndarray,
    removal_losses: np.ndarray,
    metric: str = "euclidean",
    device: str = "auto",
    tie_tol: float = 0.0,
    ctx: Optional[GpuTileContext] = None,
) -> tuple[int, int, float, np.ndarray]:
    """Evaluate FastPAM1 swap deltas for `batch_cands` in `O(b * m_blk)` RAM."""
    tile_ctx = ctx if ctx is not None else GpuTileContext(X, metric=metric, device=device)
    meds = np.asarray(medoid_indices, dtype=np.int64)
    cands = np.ascontiguousarray(batch_cands, dtype=np.int64)
    w64 = np.ascontiguousarray(weights, dtype=np.float64)
    n1_64 = np.ascontiguousarray(n1, dtype=np.int64)
    d1_64 = np.ascontiguousarray(d1, dtype=np.float64)
    d2_64 = np.ascontiguousarray(d2, dtype=np.float64)
    rem_64 = np.ascontiguousarray(removal_losses, dtype=np.float64)

    b = len(cands)
    k = len(meds)
    if b == 0:
        return -1, -1, 0.0, np.empty(0, dtype=np.float64)

    d_xc = np.zeros(b, dtype=np.float64)
    delta_td_T = np.broadcast_to(rem_64[None, :], (b, k)).copy()
    m_blk = 2048

    for r0 in range(0, tile_ctx.n, m_blk):
        r1 = min(tile_ctx.n, r0 + m_blk)
        D_tile = tile_ctx.eval_tile(r0, r1, cands, zero_self=True)
        w_sub = w64[r0:r1, None]
        d1_sub = d1_64[r0:r1, None]
        d2_sub = d2_64[r0:r1, None]
        n1_sub = n1_64[r0:r1]

        lt1 = D_tile < d1_sub
        lt2 = (~lt1) & (D_tile < d2_sub)
        d_xc += np.sum(np.where(lt1, w_sub * (D_tile - d1_sub), 0.0), axis=0)
        contrib = np.where(
            lt1,
            w_sub * (d1_sub - d2_sub),
            np.where(lt2, w_sub * (D_tile - d2_sub), 0.0),
        )
        for s in range(k):
            mask = n1_sub == s
            if np.any(mask):
                delta_td_T[:, s] += np.sum(contrib[mask], axis=0)

    delta_td_T += d_xc[:, None]
    best_slot = -1
    best_cand = -1
    best_delta = float("inf")
    for j in range(b):
        for s in range(k):
            val = float(delta_td_T[j, s])
            if val < best_delta - tie_tol:
                best_delta = val
                best_slot = s
                best_cand = int(cands[j])
    if best_cand >= 0:
        d_winner = tile_ctx.eval_cols(np.array([best_cand], dtype=np.int64), m_blk=m_blk).ravel()
    else:
        d_winner = np.empty(0, dtype=np.float64)
    return best_slot, best_cand, best_delta, d_winner


def tiled_1medoid_costs(
    X: np.ndarray,
    weights: np.ndarray,
    metric: str = "euclidean",
    device: str = "auto",
    ctx: Optional[GpuTileContext] = None,
) -> np.ndarray:
    """Compute exact weighted 1-medoid objective `costs[c] = sum_o w_o d(x_o, x_c)`."""
    tile_ctx = ctx if ctx is not None else GpuTileContext(X, metric=metric, device=device)
    w64 = np.ascontiguousarray(weights, dtype=np.float64)
    n = tile_ctx.n
    m_blk = 4096 if tile_ctx.device == "cuda" else 2048
    b_blk = 512 if tile_ctx.device == "cuda" else 256
    costs = np.zeros(n, dtype=np.float64)
    for c0 in range(0, n, b_blk):
        c1 = min(n, c0 + b_blk)
        c_idx = np.arange(c0, c1, dtype=np.int64)
        acc = np.zeros(c1 - c0, dtype=np.float64)
        for r0 in range(0, n, m_blk):
            r1 = min(n, r0 + m_blk)
            D_tile = tile_ctx.eval_tile(r0, r1, c_idx, zero_self=True)
            acc += w64[r0:r1] @ D_tile
        costs[c0:c1] = acc
    return costs


def tiled_lagrangian_column_costs(
    X: np.ndarray,
    weights: np.ndarray,
    lam: np.ndarray,
    k: Optional[int] = None,
    metric: str = "euclidean",
    device: str = "auto",
    ctx: Optional[GpuTileContext] = None,
) -> tuple[np.ndarray, Optional[np.ndarray], float]:
    """Compute `c_j(lam) = sum_i min(0, w_i d(x_i, x_j) - lam_i)`."""
    tile_ctx = ctx if ctx is not None else GpuTileContext(X, metric=metric, device=device)
    w64 = np.ascontiguousarray(weights, dtype=np.float64)
    lam64 = np.ascontiguousarray(lam, dtype=np.float64)
    n = tile_ctx.n
    m_blk = 4096 if tile_ctx.device == "cuda" else 2048
    b_blk = 512 if tile_ctx.device == "cuda" else 256
    c_vec = np.zeros(n, dtype=np.float64)

    for c0 in range(0, n, b_blk):
        c1 = min(n, c0 + b_blk)
        c_idx = np.arange(c0, c1, dtype=np.int64)
        acc = np.zeros(c1 - c0, dtype=np.float64)
        for r0 in range(0, n, m_blk):
            r1 = min(n, r0 + m_blk)
            D_tile = tile_ctx.eval_tile(r0, r1, c_idx, zero_self=True)
            acc += np.sum(
                np.minimum(0.0, w64[r0:r1, None] * D_tile - lam64[r0:r1, None]),
                axis=0,
                dtype=np.float64,
            )
        c_vec[c0:c1] = acc

    if k is None:
        return c_vec, None, float("nan")

    S_k = np.argpartition(c_vec, k - 1)[:k].astype(np.int64, copy=False)
    subgrad = np.ones(n, dtype=np.float64)
    td_sk = 0.0
    for r0 in range(0, n, m_blk):
        r1 = min(n, r0 + m_blk)
        D_tile = tile_ctx.eval_tile(r0, r1, S_k, zero_self=True)
        wd = w64[r0:r1, None] * D_tile
        subgrad[r0:r1] -= np.sum(wd < lam64[r0:r1, None], axis=1)
        td_sk += float(np.sum(w64[r0:r1] * np.min(D_tile, axis=1)))
    return c_vec, subgrad, td_sk


def tiled_bipartite_lagrangian_column_costs(
    X_W: Optional[np.ndarray],
    X_all: Optional[np.ndarray],
    w_core: np.ndarray,
    lam: np.ndarray,
    W_idx: np.ndarray,
    metric: str = "euclidean",
    device: str = "auto",
    ctx_full: Optional[GpuTileContext] = None,
) -> np.ndarray:
    """Compute bipartite Lagrangian column costs `c_j(lam)` across `X`."""
    _ = X_W
    if ctx_full is not None:
        ctx = ctx_full
    else:
        if X_all is None:
            raise ValueError("Either X_all or ctx_full must be provided")
        ctx = GpuTileContext(X_all, metric=metric, device=device)

    w64 = np.ascontiguousarray(w_core, dtype=np.float64)
    lam64 = np.ascontiguousarray(lam, dtype=np.float64)
    W = np.ascontiguousarray(W_idx, dtype=np.int64)
    n = ctx.n
    m = len(W)
    c_X = np.zeros(n, dtype=np.float64)
    if m == 0:
        return c_X

    b_blk = 512
    m_blk = 2048
    for c0 in range(0, n, b_blk):
        c1 = min(n, c0 + b_blk)
        c_idx = np.arange(c0, c1, dtype=np.int64)
        acc = np.zeros(c1 - c0, dtype=np.float64)
        for r0 in range(0, m, m_blk):
            r1 = min(m, r0 + m_blk)
            D_tile = ctx.eval_subset(W[r0:r1], c_idx, zero_self=True)
            acc += np.sum(
                np.minimum(0.0, w64[r0:r1, None] * D_tile - lam64[r0:r1, None]),
                axis=0,
                dtype=np.float64,
            )
        c_X[c0:c1] = acc
    return c_X


def tiled_eval_union_td(
    ctx_or_D: Union[GpuTileContext, np.ndarray],
    w_full: np.ndarray,
    proposals: Sequence[np.ndarray],
    device: str = "auto",
    metric: Optional[str] = None,
) -> np.ndarray:
    """Evaluate exact float64 `TD_X` for multiple medoid proposals in one tiled pass."""
    P = len(proposals)
    if P == 0:
        return np.empty(0, dtype=np.float64)
    w64 = np.ascontiguousarray(w_full, dtype=np.float64)
    n = len(w64)

    ctx: Optional[GpuTileContext] = None
    D_mat: Optional[np.ndarray] = None
    if isinstance(ctx_or_D, GpuTileContext):
        ctx = ctx_or_D
    elif metric is not None and metric != "precomputed":
        ctx = GpuTileContext(ctx_or_D, metric=metric, device=device)
    else:
        D_mat = np.asarray(ctx_or_D, dtype=np.float64)

    prop_arrays = [np.ascontiguousarray(p, dtype=np.int64) for p in proposals]
    U = np.unique(np.concatenate(prop_arrays)).astype(np.int64, copy=False)
    local_list = [np.searchsorted(U, prop).astype(np.int64, copy=False) for prop in prop_arrays]
    td_out = np.zeros(P, dtype=np.float64)

    m_blk = 2048
    for r0 in range(0, n, m_blk):
        r1 = min(n, r0 + m_blk)
        if D_mat is not None:
            D_tile = np.ascontiguousarray(D_mat[r0:r1, U], dtype=np.float64)
        else:
            assert ctx is not None
            D_tile = ctx.eval_tile(r0, r1, U, zero_self=True)
        w_sub = w64[r0:r1]
        for p, local_idx in enumerate(local_list):
            td_out[p] += float(np.dot(w_sub, np.min(D_tile[:, local_idx], axis=1)))
    return td_out


__all__ = [
    "cuda_is_available",
    "resolve_device",
    "GpuTileContext",
    "TileContext",
    "compute_small_pairwise_f64",
    "tiled_pairwise_distances",
    "tiled_nearest_two_medoids",
    "tiled_batched_swap_deltas",
    "tiled_1medoid_costs",
    "tiled_lagrangian_column_costs",
    "tiled_bipartite_lagrangian_column_costs",
    "tiled_eval_union_td",
]
