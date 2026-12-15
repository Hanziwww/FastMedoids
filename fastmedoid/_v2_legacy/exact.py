# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Exact & deterministic PAM engines: Classic PAM, FastPAM1, FasterPAM, Batched-FasterPAM, LAB, and Park-Jun."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import psutil

from fastmedoid._v2_legacy.backends import (
    GpuTileContext,
    compute_small_pairwise_f64,
    gemm_tiled,
    resolve_device,
    simd_kernels,
    tiled_1medoid_costs,
    tiled_batched_swap_deltas,
    tiled_nearest_two_medoids,
    tiled_pairwise_distances,
)
from fastmedoid._v2_legacy.metrics import (
    FEATURE_METRICS,
    deduplicate_weighted_rows,
    validate_dissimilarity_matrix,
    validate_features,
    validate_k,
    validate_metric_certification,
    validate_rng,
    validate_weights,
)
from fastmedoid._v2_legacy.types import MedoidResult


def _get_avail_ram() -> int:
    try:
        return int(psutil.virtual_memory().available)
    except Exception:  # pragma: no cover
        return 1024 * 1024 * 1024


def _compute_removal_losses(
    n1: np.ndarray, d1: np.ndarray, d2: np.ndarray, weights: np.ndarray, k: int
) -> np.ndarray:
    """Compute DeltaTD^{-m_i} = sum_{n1(o)==i} w_o (d2(o) - d1(o)) in float64."""
    contrib = weights * (d2 - d1)
    return np.bincount(n1, weights=contrib, minlength=k).astype(np.float64, copy=False)


class _PrecomputedProvider:
    """Object-to-medoid distance provider backed by precomputed square matrix D."""

    def __init__(
        self,
        D: np.ndarray,
        symmetric: bool = False,
        is_metric: Optional[bool] = None,
        certified: Optional[bool] = None,
        metric: str = "precomputed",
    ) -> None:
        self.D = np.ascontiguousarray(D, dtype=np.float64)
        self.symmetric = bool(symmetric)
        self._D_T: Optional[np.ndarray] = self.D if self.symmetric else None
        self.n = self.D.shape[0]
        self.n_cand = self.n
        self.evals = 0
        self.is_precomputed = True
        self.is_bipartite = False
        self.metric = metric
        self.is_metric = is_metric
        self.certified = bool(is_metric is True) if certified is None else bool(certified)

    def get_D_T(self) -> np.ndarray:
        if self._D_T is None:
            self._D_T = self.D if self.symmetric else np.ascontiguousarray(self.D.T)
        return self._D_T

    def cols(self, col_indices: np.ndarray) -> np.ndarray:
        cols = np.asarray(col_indices, dtype=np.int64)
        self.evals += self.n * len(cols)
        return self.D[:, cols]

    def cols_T(self, col_indices: np.ndarray) -> np.ndarray:
        cols = np.asarray(col_indices, dtype=np.int64)
        self.evals += self.n * len(cols)
        return self.get_D_T()[cols]

    def row_subset_cols(self, row_indices: np.ndarray, col_indices: np.ndarray) -> np.ndarray:
        rows = np.asarray(row_indices, dtype=np.int64)
        cols = np.asarray(col_indices, dtype=np.int64)
        self.evals += len(rows) * len(cols)
        return self.D[np.ix_(rows, cols)]

    def submatrix(self, indices: np.ndarray) -> np.ndarray:
        idx = np.asarray(indices, dtype=np.int64)
        self.evals += len(idx) * len(idx)
        return self.D[np.ix_(idx, idx)]

    def one_medoid_costs(self, weights: np.ndarray) -> np.ndarray:
        self.evals += self.n * self.n
        return np.asarray(weights @ self.D, dtype=np.float64)

    def row_sums(self) -> np.ndarray:
        self.evals += self.n * self.n
        return np.sum(self.D, axis=1, dtype=np.float64)

    def nearest_two(
        self, medoids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        meds = np.asarray(medoids, dtype=np.int64)
        k = len(meds)
        if self._D_T is not None or self.symmetric:
            self.evals += self.n * k
            sub = np.ascontiguousarray(self.get_D_T()[meds].T, dtype=np.float64)
        else:
            sub = self.cols(meds)
        n1 = np.argmin(sub, axis=1).astype(np.int64)
        d1 = sub[np.arange(self.n), n1].astype(np.float64, copy=True)
        if k == 1:
            return (
                n1,
                np.full(self.n, -1, dtype=np.int64),
                d1,
                np.full(self.n, np.inf, dtype=np.float64),
            )
        sub_copy = sub.copy()
        sub_copy[np.arange(self.n), n1] = np.inf
        n2 = np.argmin(sub_copy, axis=1).astype(np.int64)
        d2 = sub_copy[np.arange(self.n), n2].astype(np.float64, copy=True)
        return n1, n2, d1, d2

    def batched_swap_deltas(
        self,
        medoids: np.ndarray,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        removal_losses: np.ndarray,
        tie_tol: float = 0.0,
    ) -> tuple[int, int, float, np.ndarray]:
        cands = np.ascontiguousarray(batch_cands, dtype=np.int64)
        b = len(cands)
        k = len(medoids)
        if b == 0:
            return -1, -1, 0.0, np.empty(0, dtype=np.float64)

        self.evals += self.n * b
        d_xc = np.zeros(b, dtype=np.float64)
        delta_td_T = np.broadcast_to(removal_losses[None, :], (b, k)).copy()
        can_use_dt = (
            (self._D_T is not None)
            or self.symmetric
            or (8 * self.n * self.n <= int(0.4 * _get_avail_ram()))
        )
        if can_use_dt:
            D_T = self.get_D_T()
            simd_kernels.accumulate_fastpam_precomputed(
                D_T, cands, n1, d1, d2, weights, d_xc, delta_td_T
            )
        else:
            simd_kernels.accumulate_fastpam_precomputed_direct(
                self.D, cands, n1, d1, d2, weights, d_xc, delta_td_T
            )

        delta_td_T += d_xc[:, None]
        best_slot, best_cand, best_delta, _ = simd_kernels.select_best_swap_sequential(
            delta_td_T, cands, tie_tol=tie_tol
        )

        if best_cand >= 0:
            if can_use_dt:
                d_winner = self.get_D_T()[best_cand].copy()
            else:
                d_winner = self.D[:, best_cand].copy()
        else:
            d_winner = np.empty(0, dtype=np.float64)
        return best_slot, best_cand, best_delta, d_winner

    def solve_k_eq_n_minus_1(self, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        n = self.n
        if np.all(np.diag(self.D) <= 1e-15):
            D_tmp = self.D.copy()
            np.fill_diagonal(D_tmp, np.inf)
            min_other = np.min(D_tmp, axis=1)
            self.evals += n * (n - 1)
            costs = weights * min_other
            best_r = int(np.argmin(costs))
        else:
            best_r = 0
            best_cost = np.inf
            all_idx = np.arange(n, dtype=np.int64)
            for r in range(n):
                M_r = np.delete(all_idx, r)
                td_r = float(np.sum(weights * np.min(self.D[:, M_r], axis=1)))
                self.evals += n * (n - 1)
                if td_r < best_cost:
                    best_cost = td_r
                    best_r = r
        medoids = np.delete(np.arange(n, dtype=np.int64), best_r)
        n1, _, d1, _ = self.nearest_two(medoids)
        td = float(np.sum(weights * d1))
        return medoids, n1, td


class _TiledFeatureProvider:
    """Matrix-free `O(nd + b * m_blk)` distance provider backed by CPU/CUDA GEMM & SIMD."""

    def __init__(
        self,
        X: np.ndarray,
        metric: str,
        device: str = "auto",
        dtype: Optional[np.dtype] = None,
        is_metric: Optional[bool] = None,
        certified: Optional[bool] = None,
    ) -> None:
        self.X = np.ascontiguousarray(X)
        self.metric = metric
        self.device = device
        self.ctx = GpuTileContext(self.X, metric=metric, device=device, dtype=dtype)
        self.n = self.ctx.n
        self.n_cand = self.n
        self.evals = 0
        self.is_precomputed = False
        self.is_bipartite = False
        self.is_metric = is_metric
        self.certified = (
            validate_metric_certification(metric, is_metric, D=None, spot_check=False)
            if certified is None
            else bool(certified)
        )

    def cols(self, col_indices: np.ndarray) -> np.ndarray:
        cols = np.asarray(col_indices, dtype=np.int64)
        self.evals += self.n * len(cols)
        return self.ctx.eval_cols(cols)

    def row_subset_cols(self, row_indices: np.ndarray, col_indices: np.ndarray) -> np.ndarray:
        rows = np.asarray(row_indices, dtype=np.int64)
        cols = np.asarray(col_indices, dtype=np.int64)
        self.evals += len(rows) * len(cols)
        return self.ctx.eval_subset(rows, cols, zero_self=True)

    def submatrix(self, indices: np.ndarray) -> np.ndarray:
        idx = np.asarray(indices, dtype=np.int64)
        self.evals += len(idx) * len(idx)
        return self.ctx.eval_subset(idx, idx, zero_self=True)

    def one_medoid_costs(self, weights: np.ndarray) -> np.ndarray:
        self.evals += self.n * self.n
        return tiled_1medoid_costs(
            self.X, weights, metric=self.metric, device=self.ctx.device, ctx=self.ctx
        )

    def row_sums(self) -> np.ndarray:
        return self.one_medoid_costs(np.ones(self.n, dtype=np.float64))

    def nearest_two(
        self, medoids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.evals += self.n * len(medoids)
        return tiled_nearest_two_medoids(
            self.X, medoids, metric=self.metric, device=self.ctx.device, ctx=self.ctx
        )

    def _batched_swap_deltas_direct_cpu(
        self,
        medoids: np.ndarray,
        cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        tie_tol: float = 0.0,
    ) -> tuple[int, int, float, np.ndarray]:
        meds = np.asarray(medoids, dtype=np.int64)
        b = len(cands)
        k = len(meds)
        n1_64 = np.ascontiguousarray(n1, dtype=np.int64)
        d1_64 = np.ascontiguousarray(d1, dtype=np.float64)
        d2_64 = np.ascontiguousarray(d2, dtype=np.float64)
        w64 = np.ascontiguousarray(weights, dtype=np.float64)

        if self.ctx._mode == "simd" or (
            self.ctx.device == "cpu"
            and (
                (
                    self.metric in ("euclidean", "sqeuclidean", "manhattan", "chebyshev")
                    and self.ctx.d <= 32
                    and self.n > 2048
                    and getattr(self.ctx, "_repair_enabled", True)
                )
                or (self.metric == "cosine" and self.ctx.d <= 64 and self.n > 2048)
            )
        ):
            return simd_kernels.fused_simd_swap_deltas(
                self.ctx.X_raw,
                meds,
                cands,
                n1_64,
                d1_64,
                d2_64,
                w64,
                np.zeros(k, dtype=np.float64),
                metric=self.metric,
                tie_tol=tie_tol,
                _cosine_unit=(self.ctx.U64, self.ctx.zero_mask) if self.metric == "cosine" else None,
                direct=True,
            )

        delta_td_T = np.zeros((b, k), dtype=np.float64)

        m_blk = 2048
        c_blk = 256
        need_f64_fallback = (
            self.ctx._mode in ("l2_gemm", "cosine")
            and self.ctx.work_dtype != np.dtype(np.float64)
        )

        for c0 in range(0, b, c_blk):
            c1 = min(b, c0 + c_blk)
            sub_cands = cands[c0:c1]
            sub_delta = delta_td_T[c0:c1]
            if need_f64_fallback and self.ctx._mode == "cosine":
                assert self.ctx.U64 is not None and self.ctx.zero_mask is not None
                U_c64 = np.ascontiguousarray(self.ctx.U64[sub_cands])
                z_c = np.ascontiguousarray(self.ctx.zero_mask[sub_cands])
                for r0 in range(0, self.n, m_blk):
                    r1 = min(self.n, r0 + m_blk)
                    G_dot = self.ctx.U64[r0:r1] @ U_c64.T
                    D_tile = np.empty((r1 - r0, c1 - c0), dtype=np.float64)
                    simd_kernels.cosine_gemm_epilogue_tile(
                        G_dot, self.ctx.zero_mask[r0:r1], z_c, D_tile
                    )
                    rows = np.arange(r0, r1, dtype=np.int64)[:, None]
                    D_tile[rows == sub_cands[None, :]] = 0.0
                    simd_kernels.accumulate_fastpam_tile_direct(
                        D_tile, r0, sub_cands, n1_64, d1_64, d2_64, w64, sub_delta, zero_self=True
                    )
            elif need_f64_fallback:
                X_sub = np.ascontiguousarray(self.X[sub_cands])
                for r0 in range(0, self.n, m_blk):
                    r1 = min(self.n, r0 + m_blk)
                    D_tile = simd_kernels.simd_pairwise_distances(
                        self.X[r0:r1], X_sub, metric=self.metric, dtype=np.float64
                    )
                    rows = np.arange(r0, r1, dtype=np.int64)[:, None]
                    D_tile[rows == sub_cands[None, :]] = 0.0
                    simd_kernels.accumulate_fastpam_tile_direct(
                        D_tile, r0, sub_cands, n1_64, d1_64, d2_64, w64, sub_delta, zero_self=True
                    )
            else:
                for r0 in range(0, self.n, m_blk):
                    r1 = min(self.n, r0 + m_blk)
                    D_tile = self.ctx.eval_tile(r0, r1, sub_cands, zero_self=True)
                    simd_kernels.accumulate_fastpam_tile_direct(
                        D_tile, r0, sub_cands, n1_64, d1_64, d2_64, w64, sub_delta, zero_self=True
                    )

        # Exact duplicate-medoid guard: swapping a medoid for an identical vector has delta == 0.0
        if self.metric == "cosine":
            assert self.ctx.U64 is not None and self.ctx.zero_mask is not None
            rho_cm = simd_kernels.cosine_half_chord_pairwise(
                self.X[cands],
                self.X[meds],
                _unit_a=(
                    np.ascontiguousarray(self.ctx.U64[cands]),
                    np.ascontiguousarray(self.ctx.zero_mask[cands]),
                ),
                _unit_b=(
                    np.ascontiguousarray(self.ctx.U64[meds]),
                    np.ascontiguousarray(self.ctx.zero_mask[meds]),
                ),
            )
            delta_td_T[rho_cm == 0.0] = 0.0
        else:
            d_cm = simd_kernels.simd_pairwise_distances(
                self.X[cands], self.X[meds], metric="chebyshev", dtype=np.float64
            )
            delta_td_T[d_cm == 0.0] = 0.0

        best_slot, best_cand, best_delta, _ = simd_kernels.select_best_swap_sequential(
            delta_td_T, cands, tie_tol=tie_tol
        )
        if best_cand >= 0:
            if need_f64_fallback and self.ctx._mode == "cosine":
                assert self.ctx.U64 is not None and self.ctx.zero_mask is not None
                d_w = np.empty(self.n, dtype=np.float64)
                U_c64 = np.ascontiguousarray(self.ctx.U64[best_cand : best_cand + 1])
                z_c = np.ascontiguousarray(self.ctx.zero_mask[best_cand : best_cand + 1])
                for r0 in range(0, self.n, m_blk):
                    r1 = min(self.n, r0 + m_blk)
                    G_dot = self.ctx.U64[r0:r1] @ U_c64.T
                    tile_w = np.empty((r1 - r0, 1), dtype=np.float64)
                    simd_kernels.cosine_gemm_epilogue_tile(
                        G_dot, self.ctx.zero_mask[r0:r1], z_c, tile_w
                    )
                    d_w[r0:r1] = tile_w.ravel()
                d_w[best_cand] = 0.0
                d_winner = d_w
            elif need_f64_fallback:
                d_winner = simd_kernels.simd_pairwise_distances(
                    self.X, self.X[best_cand : best_cand + 1], metric=self.metric, dtype=np.float64
                ).ravel()
                d_winner[best_cand] = 0.0
            else:
                d_winner = self.ctx.eval_cols(
                    np.array([best_cand], dtype=np.int64), m_blk=m_blk
                ).ravel()
        else:
            d_winner = np.empty(0, dtype=np.float64)
        return best_slot, best_cand, best_delta, d_winner

    def batched_swap_deltas(
        self,
        medoids: np.ndarray,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        removal_losses: np.ndarray,
        tie_tol: float = 0.0,
    ) -> tuple[int, int, float, np.ndarray]:
        cands = np.ascontiguousarray(batch_cands, dtype=np.int64)
        b = len(cands)
        if b == 0:
            return -1, -1, 0.0, np.empty(0, dtype=np.float64)
        self.evals += self.n * b
        n_tiles = max(1, (self.n + 2047) // 2048)
        max_rem = float(np.max(removal_losses)) if len(removal_losses) > 0 else 0.0
        if (
            self.ctx.device == "cpu"
            and len(removal_losses) > 0
            and max_rem * 1e-14 * n_tiles > max(float(tie_tol), 1e-15)
        ):
            return self._batched_swap_deltas_direct_cpu(
                medoids, cands, n1, d1, d2, weights, tie_tol=tie_tol
            )
        return tiled_batched_swap_deltas(
            self.X,
            medoids,
            cands,
            n1,
            d1,
            d2,
            weights,
            removal_losses,
            metric=self.metric,
            device=self.ctx.device,
            tie_tol=tie_tol,
            ctx=self.ctx,
        )

    def solve_k_eq_n_minus_1(self, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        n = self.n
        m_blk = 2048
        b_blk = 256
        min_other = np.full(n, np.inf, dtype=np.float64)
        for c0 in range(0, n, b_blk):
            c1 = min(n, c0 + b_blk)
            c_idx = np.arange(c0, c1, dtype=np.int64)
            for r0 in range(0, n, m_blk):
                r1 = min(n, r0 + m_blk)
                tile = self.ctx.eval_tile(r0, r1, c_idx, zero_self=True)
                rows = np.arange(r0, r1, dtype=np.int64)[:, None]
                tile[rows == c_idx[None, :]] = np.inf
                min_other[r0:r1] = np.minimum(min_other[r0:r1], np.min(tile, axis=1))
        self.evals += n * (n - 1)
        best_r = int(np.argmin(weights * min_other))
        medoids = np.delete(np.arange(n, dtype=np.int64), best_r)
        n1, _, d1, _ = self.nearest_two(medoids)
        td = float(np.sum(weights * d1))
        return medoids, n1, td


def _validate_bipartite_dissimilarity_matrix(D_wc: np.ndarray, name: str = "D_wc") -> np.ndarray:
    """Validate a rectangular finite non-negative `(m_clients, n_cand)` dissimilarity matrix."""
    try:
        arr = np.asarray(D_wc)
    except Exception as exc:
        raise ValueError(f"{name} could not be converted to an array: {exc}") from exc
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty 2D, got shape {arr.shape}")
    if not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        raise ValueError(f"{name} must have real numeric dtype, got {arr.dtype}")
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or Inf values")
    if np.any(out < -1e-12):
        raise ValueError(f"{name} contains negative entries")
    if np.any(out < 0.0):
        out = np.maximum(out, 0.0)
    return out


class _BipartitePrecomputedProvider:
    """Bipartite client-vs-candidate provider backed by rectangular `(m, n_cand)` matrix `D_wc`."""

    def __init__(
        self,
        D_wc: np.ndarray,
        is_metric: Optional[bool] = None,
        certified: Optional[bool] = None,
    ) -> None:
        self.D = np.ascontiguousarray(D_wc, dtype=np.float64)
        self._D_T: Optional[np.ndarray] = None
        self.n, self.n_cand = self.D.shape
        self.evals = 0
        self.is_precomputed = True
        self.is_bipartite = True
        self.metric = "precomputed"
        self.is_metric = is_metric
        self.certified = bool(is_metric is True) if certified is None else bool(certified)

    def get_D_T(self) -> np.ndarray:
        if self._D_T is None:
            self._D_T = np.ascontiguousarray(self.D.T)
        return self._D_T

    def cols(self, col_indices: np.ndarray) -> np.ndarray:
        cols = np.asarray(col_indices, dtype=np.int64)
        self.evals += self.n * len(cols)
        return self.D[:, cols]

    def cols_T(self, col_indices: np.ndarray) -> np.ndarray:
        cols = np.asarray(col_indices, dtype=np.int64)
        self.evals += self.n * len(cols)
        return self.get_D_T()[cols]

    def row_subset_cols(self, row_indices: np.ndarray, col_indices: np.ndarray) -> np.ndarray:
        rows = np.asarray(row_indices, dtype=np.int64)
        cols = np.asarray(col_indices, dtype=np.int64)
        self.evals += len(rows) * len(cols)
        return self.D[np.ix_(rows, cols)]

    def one_medoid_costs(self, weights: np.ndarray) -> np.ndarray:
        self.evals += self.n * self.n_cand
        return np.asarray(weights @ self.D, dtype=np.float64)

    def nearest_two(
        self, medoids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        meds = np.asarray(medoids, dtype=np.int64)
        k = len(meds)
        if self._D_T is not None:
            self.evals += self.n * k
            sub = np.ascontiguousarray(self._D_T[meds].T, dtype=np.float64)
        else:
            sub = self.cols(meds)
        n1 = np.argmin(sub, axis=1).astype(np.int64)
        d1 = sub[np.arange(self.n), n1].astype(np.float64, copy=True)
        if k == 1:
            return (
                n1,
                np.full(self.n, -1, dtype=np.int64),
                d1,
                np.full(self.n, np.inf, dtype=np.float64),
            )
        sub_copy = sub.copy()
        sub_copy[np.arange(self.n), n1] = np.inf
        n2 = np.argmin(sub_copy, axis=1).astype(np.int64)
        d2 = sub_copy[np.arange(self.n), n2].astype(np.float64, copy=True)
        return n1, n2, d1, d2

    def batched_swap_deltas(
        self,
        medoids: np.ndarray,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        removal_losses: np.ndarray,
        tie_tol: float = 0.0,
    ) -> tuple[int, int, float, np.ndarray]:
        cands = np.ascontiguousarray(batch_cands, dtype=np.int64)
        b = len(cands)
        k = len(medoids)
        if b == 0:
            return -1, -1, 0.0, np.empty(0, dtype=np.float64)
        self.evals += self.n * b
        d_xc = np.zeros(b, dtype=np.float64)
        delta_td_T = np.broadcast_to(removal_losses[None, :], (b, k)).copy()
        D_T = self.get_D_T()
        simd_kernels.accumulate_fastpam_precomputed(
            D_T, cands, n1, d1, d2, weights, d_xc, delta_td_T
        )
        delta_td_T += d_xc[:, None]
        best_slot, best_cand, best_delta, _ = simd_kernels.select_best_swap_sequential(
            delta_td_T, cands, tie_tol=tie_tol
        )
        d_winner = D_T[best_cand].copy() if best_cand >= 0 else np.empty(0, dtype=np.float64)
        return best_slot, best_cand, best_delta, d_winner

    def solve_k_eq_n_minus_1(self, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        all_c = np.arange(self.n_cand, dtype=np.int64)
        n1_all, _, d1_all, d2_all = self.nearest_two(all_c)
        losses = _compute_removal_losses(n1_all, d1_all, d2_all, weights, self.n_cand)
        best_r = int(np.argmin(losses))
        medoids = np.delete(all_c, best_r)
        n1, _, d1, _ = self.nearest_two(medoids)
        td = float(np.sum(weights * d1))
        return medoids, n1, td


class _BipartiteFeatureProvider:
    """Matrix-free bipartite provider evaluating `(m_clients, n_cand)` with `zero_self=False`."""

    def __init__(
        self,
        X_clients: np.ndarray,
        X_cands: np.ndarray,
        metric: str,
        device: str = "auto",
        dtype: Optional[np.dtype] = None,
        is_metric: Optional[bool] = None,
        certified: Optional[bool] = None,
    ) -> None:
        self.X_cli = np.ascontiguousarray(X_clients)
        self.X_cand = np.ascontiguousarray(X_cands)
        self.n, self.d = self.X_cli.shape
        self.n_cand = self.X_cand.shape[0]
        self.metric = metric
        self.device = resolve_device(device, metric, self.n, self.n_cand, self.d, resident=False)
        self.dtype = None if dtype is None else np.dtype(dtype)
        self.evals = 0
        self.is_precomputed = False
        self.is_bipartite = True
        self.is_metric = is_metric
        self.certified = (
            validate_metric_certification(metric, is_metric, D=None, spot_check=False)
            if certified is None
            else bool(certified)
        )

        self.U_cli64: Optional[np.ndarray] = None
        self.z_cli: Optional[np.ndarray] = None
        self.U_cand64: Optional[np.ndarray] = None
        self.z_cand: Optional[np.ndarray] = None
        self.ref_mean: Optional[np.ndarray] = None

        if metric == "cosine":
            self.U_cli64, self.z_cli = simd_kernels._prepare_cosine_unit(self.X_cli)
            self.U_cand64, self.z_cand = simd_kernels._prepare_cosine_unit(self.X_cand)
        elif metric in ("euclidean", "sqeuclidean"):
            self.ref_mean = np.mean(np.asarray(self.X_cand, dtype=np.float64), axis=0, dtype=np.float64)

    def eval_tile(self, row_start: int, row_end: int, cand_indices: np.ndarray) -> np.ndarray:
        cands = np.asarray(cand_indices, dtype=np.int64)
        m = row_end - row_start
        b = len(cands)
        if m == 0 or b == 0:
            return np.empty((m, b), dtype=np.float64)
        if self.metric == "cosine" and self.device == "cpu":
            assert self.U_cli64 is not None and self.z_cli is not None
            assert self.U_cand64 is not None and self.z_cand is not None
            out = np.empty((m, b), dtype=np.float64)
            U_r = self.U_cli64[row_start:row_end]
            z_r = self.z_cli[row_start:row_end]
            U_c = np.ascontiguousarray(self.U_cand64[cands])
            z_c = np.ascontiguousarray(self.z_cand[cands])
            if self.d <= 64 and simd_kernels._HAS_NUMBA:
                simd_kernels.cosine_pairwise_numba(U_r, z_r, U_c, z_c, out)
            else:
                G_dot = U_r @ U_c.T
                simd_kernels.cosine_gemm_epilogue_tile(G_dot, z_r, z_c, out)
            return out
        out_dt = np.dtype(np.float64) if (self.device == "cpu" or self.dtype == np.dtype(np.float64)) else None
        out = tiled_pairwise_distances(
            self.X_cli[row_start:row_end],
            np.ascontiguousarray(self.X_cand[cands]),
            metric=self.metric,
            device=self.device,
            center=True,
            dtype=out_dt,
            _ref_mean=self.ref_mean,
        )
        return np.ascontiguousarray(out, dtype=np.float64)

    def cols(self, cand_indices: np.ndarray) -> np.ndarray:
        cands = np.asarray(cand_indices, dtype=np.int64)
        self.evals += self.n * len(cands)
        m_blk = 4096 if self.device == "cuda" else 2048
        out = np.empty((self.n, len(cands)), dtype=np.float64)
        for r0 in range(0, self.n, m_blk):
            r1 = min(self.n, r0 + m_blk)
            out[r0:r1] = self.eval_tile(r0, r1, cands)
        return out

    def row_subset_cols(self, cli_indices: np.ndarray, cand_indices: np.ndarray) -> np.ndarray:
        rows = np.asarray(cli_indices, dtype=np.int64)
        cands = np.asarray(cand_indices, dtype=np.int64)
        self.evals += len(rows) * len(cands)
        if len(rows) == 0 or len(cands) == 0:
            return np.empty((len(rows), len(cands)), dtype=np.float64)
        if self.metric == "cosine" and self.device == "cpu":
            assert self.U_cli64 is not None and self.z_cli is not None
            assert self.U_cand64 is not None and self.z_cand is not None
            out = np.empty((len(rows), len(cands)), dtype=np.float64)
            U_r = np.ascontiguousarray(self.U_cli64[rows])
            z_r = np.ascontiguousarray(self.z_cli[rows])
            U_c = np.ascontiguousarray(self.U_cand64[cands])
            z_c = np.ascontiguousarray(self.z_cand[cands])
            if self.d <= 64 and simd_kernels._HAS_NUMBA:
                simd_kernels.cosine_pairwise_numba(U_r, z_r, U_c, z_c, out)
            else:
                simd_kernels.cosine_gemm_epilogue_tile(U_r @ U_c.T, z_r, z_c, out)
            return out
        out_dt = np.dtype(np.float64) if (self.device == "cpu" or self.dtype == np.dtype(np.float64)) else None
        out = tiled_pairwise_distances(
            np.ascontiguousarray(self.X_cli[rows]),
            np.ascontiguousarray(self.X_cand[cands]),
            metric=self.metric,
            device=self.device,
            center=True,
            dtype=out_dt,
            _ref_mean=self.ref_mean,
        )
        return np.ascontiguousarray(out, dtype=np.float64)

    def one_medoid_costs(self, weights: np.ndarray) -> np.ndarray:
        w64 = np.ascontiguousarray(weights, dtype=np.float64)
        self.evals += self.n * self.n_cand
        costs = np.zeros(self.n_cand, dtype=np.float64)
        m_blk = 4096 if self.device == "cuda" else 2048
        b_blk = 512 if self.device == "cuda" else 256
        for c0 in range(0, self.n_cand, b_blk):
            c1 = min(self.n_cand, c0 + b_blk)
            c_idx = np.arange(c0, c1, dtype=np.int64)
            acc = np.zeros(c1 - c0, dtype=np.float64)
            for r0 in range(0, self.n, m_blk):
                r1 = min(self.n, r0 + m_blk)
                D_tile = self.eval_tile(r0, r1, c_idx)
                acc += w64[r0:r1] @ D_tile
            costs[c0:c1] = acc
        return costs

    def nearest_two(
        self, medoids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        meds = np.asarray(medoids, dtype=np.int64)
        k = len(meds)
        self.evals += self.n * k
        m_blk = 4096 if self.device == "cuda" else 2048
        n1 = np.empty(self.n, dtype=np.int64)
        n2 = np.full(self.n, -1, dtype=np.int64)
        d1 = np.empty(self.n, dtype=np.float64)
        d2 = np.full(self.n, np.inf, dtype=np.float64)
        for r0 in range(0, self.n, m_blk):
            r1 = min(self.n, r0 + m_blk)
            d_tile = self.eval_tile(r0, r1, meds)
            s1 = np.argmin(d_tile, axis=1).astype(np.int64)
            v1 = d_tile[np.arange(r1 - r0), s1]
            n1[r0:r1] = s1
            d1[r0:r1] = v1
            if k > 1:
                d_tile[np.arange(r1 - r0), s1] = np.inf
                s2 = np.argmin(d_tile, axis=1).astype(np.int64)
                n2[r0:r1] = s2
                d2[r0:r1] = d_tile[np.arange(r1 - r0), s2]
        return n1, n2, d1, d2

    def batched_swap_deltas(
        self,
        medoids: np.ndarray,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        removal_losses: np.ndarray,
        tie_tol: float = 0.0,
    ) -> tuple[int, int, float, np.ndarray]:
        cands = np.ascontiguousarray(batch_cands, dtype=np.int64)
        b = len(cands)
        k = len(medoids)
        if b == 0:
            return -1, -1, 0.0, np.empty(0, dtype=np.float64)
        self.evals += self.n * b
        n1_64 = np.ascontiguousarray(n1, dtype=np.int64)
        d1_64 = np.ascontiguousarray(d1, dtype=np.float64)
        d2_64 = np.ascontiguousarray(d2, dtype=np.float64)
        w64 = np.ascontiguousarray(weights, dtype=np.float64)
        m_blk = 4096 if self.device == "cuda" else 2048
        n_tiles = max(1, (self.n + 2047) // 2048)
        max_rem = float(np.max(removal_losses)) if len(removal_losses) > 0 else 0.0
        use_direct = (
            self.device == "cpu"
            and len(removal_losses) > 0
            and max_rem * 1e-14 * n_tiles > max(float(tie_tol), 1e-15)
        )

        if use_direct:
            meds = np.asarray(medoids, dtype=np.int64)
            delta_td_T = np.zeros((b, k), dtype=np.float64)
            c_blk = 256
            for c0 in range(0, b, c_blk):
                c1 = min(b, c0 + c_blk)
                sub_cands = cands[c0:c1]
                sub_delta = delta_td_T[c0:c1]
                for r0 in range(0, self.n, m_blk):
                    r1 = min(self.n, r0 + m_blk)
                    D_tile = self.eval_tile(r0, r1, sub_cands)
                    simd_kernels.accumulate_fastpam_tile_direct(
                        D_tile, r0, sub_cands, n1_64, d1_64, d2_64, w64, sub_delta, zero_self=False
                    )
            if self.metric == "cosine":
                assert self.U_cand64 is not None and self.z_cand is not None
                rho_cm = simd_kernels.cosine_half_chord_pairwise(
                    self.X_cand[cands],
                    self.X_cand[meds],
                    _unit_a=(
                        np.ascontiguousarray(self.U_cand64[cands]),
                        np.ascontiguousarray(self.z_cand[cands]),
                    ),
                    _unit_b=(
                        np.ascontiguousarray(self.U_cand64[meds]),
                        np.ascontiguousarray(self.z_cand[meds]),
                    ),
                )
                delta_td_T[rho_cm == 0.0] = 0.0
            else:
                d_cm = simd_kernels.simd_pairwise_distances(
                    self.X_cand[cands], self.X_cand[meds], metric="chebyshev", dtype=np.float64
                )
                delta_td_T[d_cm == 0.0] = 0.0
        else:
            d_xc = np.zeros(b, dtype=np.float64)
            delta_td_T = np.broadcast_to(removal_losses[None, :], (b, k)).copy()
            if self.metric == "cosine" and self.device == "cpu" and self.d > 64:
                assert self.U_cli64 is not None and self.z_cli is not None
                assert self.U_cand64 is not None and self.z_cand is not None
                U_c = np.ascontiguousarray(self.U_cand64[cands])
                z_c = np.ascontiguousarray(self.z_cand[cands])
                for r0 in range(0, self.n, m_blk):
                    r1 = min(self.n, r0 + m_blk)
                    G_dot = self.U_cli64[r0:r1] @ U_c.T
                    simd_kernels.cosine_gemm_epilogue_swap(
                        G_dot, r0, cands, self.z_cli[r0:r1], z_c, n1_64, d1_64, d2_64, w64, d_xc, delta_td_T, zero_self=False
                    )
            else:
                for r0 in range(0, self.n, m_blk):
                    r1 = min(self.n, r0 + m_blk)
                    D_tile = self.eval_tile(r0, r1, cands)
                    simd_kernels.accumulate_fastpam_tile(
                        D_tile, r0, cands, n1_64, d1_64, d2_64, w64, d_xc, delta_td_T, zero_self=False
                    )

            delta_td_T += d_xc[:, None]
        best_slot, best_cand, best_delta, _ = simd_kernels.select_best_swap_sequential(
            delta_td_T, cands, tie_tol=tie_tol
        )
        if best_cand >= 0:
            d_winner = self.cols(np.array([best_cand], dtype=np.int64)).ravel()
        else:
            d_winner = np.empty(0, dtype=np.float64)
        return best_slot, best_cand, best_delta, d_winner

    def solve_k_eq_n_minus_1(self, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        all_c = np.arange(self.n_cand, dtype=np.int64)
        n1_all, _, d1_all, d2_all = self.nearest_two(all_c)
        losses = _compute_removal_losses(n1_all, d1_all, d2_all, weights, self.n_cand)
        best_r = int(np.argmin(losses))
        medoids = np.delete(all_c, best_r)
        n1, _, d1, _ = self.nearest_two(medoids)
        td = float(np.sum(weights * d1))
        return medoids, n1, td


def _build_provider(
    D_or_X: np.ndarray,
    metric: str,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    matrix_free: bool = False,
    allow_materialize: bool = True,
    dtype: Optional[np.dtype] = None,
) -> tuple[Union[_PrecomputedProvider, _TiledFeatureProvider], Optional[np.ndarray], int]:
    """Validate inputs and construct either a precomputed or matrix-free distance provider."""
    if metric == "precomputed":
        D = validate_dissimilarity_matrix(D_or_X, name="D")
        certified = validate_metric_certification("precomputed", is_metric, D=D, spot_check=True)
        return _PrecomputedProvider(D, is_metric=is_metric, certified=certified), None, D.shape[0]

    if metric not in FEATURE_METRICS:
        raise ValueError(f"Unknown metric {metric!r}; expected 'precomputed' or {FEATURE_METRICS}")
    certified = validate_metric_certification(metric, is_metric, D=None, spot_check=False)
    X = validate_features(D_or_X, name="X", dtype=None)
    n, d = X.shape

    if allow_materialize and not matrix_free and n <= 8192:
        resolved_dev = resolve_device(device, metric, n, n, d, resident=True)
        cpu_mat_ok = (resolved_dev != "cpu") or (n <= 2048) or (d > 32)
        if cpu_mat_ok and 8 * n * n <= int(0.4 * _get_avail_ram()):
            D = tiled_pairwise_distances(X, X, metric=metric, device=device, center=True, dtype=dtype)
            return (
                _PrecomputedProvider(
                    np.asarray(D, dtype=np.float64),
                    symmetric=True,
                    is_metric=is_metric,
                    certified=certified,
                    metric=metric,
                ),
                X,
                n,
            )

    return (
        _TiledFeatureProvider(
            X, metric=metric, device=device, dtype=dtype, is_metric=is_metric, certified=certified
        ),
        X,
        n,
    )


def _refresh_nearest_two_after_swap(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    medoids: np.ndarray,
    best_slot: int,
    d_winner: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
) -> None:
    """Incremental `(n1, n2, d1, d2)` update after replacing `medoids[best_slot]`."""
    affected = (n1 == best_slot) | (n2 == best_slot)
    unaffected = ~affected

    if np.any(unaffected):
        d_c = d_winner[unaffected]
        n1_u = n1[unaffected]
        n2_u = n2[unaffected]
        d1_u = d1[unaffected]
        d2_u = d2[unaffected]

        new_n1 = (d_c < d1_u) | ((d_c == d1_u) & (best_slot < n1_u))
        new_n2 = (~new_n1) & ((d_c < d2_u) | ((d_c == d2_u) & (best_slot < n2_u)))

        n2_out = np.where(new_n1, n1_u, np.where(new_n2, best_slot, n2_u))
        d2_out = np.where(new_n1, d1_u, np.where(new_n2, d_c, d2_u))
        n1_out = np.where(new_n1, best_slot, n1_u)
        d1_out = np.where(new_n1, d_c, d1_u)

        n1[unaffected] = n1_out
        n2[unaffected] = n2_out
        d1[unaffected] = d1_out
        d2[unaffected] = d2_out

    if np.any(affected):
        aff_idx = np.where(affected)[0].astype(np.int64, copy=False)
        sub = provider.row_subset_cols(aff_idx, medoids)
        s1 = np.argmin(sub, axis=1).astype(np.int64)
        v1 = sub[np.arange(len(aff_idx)), s1]
        sub_copy = sub.copy()
        sub_copy[np.arange(len(aff_idx)), s1] = np.inf
        s2 = np.argmin(sub_copy, axis=1).astype(np.int64)
        v2 = sub_copy[np.arange(len(aff_idx)), s2]

        n1[aff_idx] = s1
        d1[aff_idx] = v1
        n2[aff_idx] = s2
        d2[aff_idx] = v2


def _solve_regime0(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider, _BipartitePrecomputedProvider, _BipartiteFeatureProvider],
    k: int,
    weights: np.ndarray,
) -> Optional[MedoidResult]:
    """Handle exact Regime 0 boundaries: `k == n_cand`, `k == n_cand - 1`, and `k == 1`."""
    n = provider.n
    n_cand = getattr(provider, "n_cand", n)
    is_bip = getattr(provider, "is_bipartite", False)
    if k == n_cand:
        medoids = np.arange(n_cand, dtype=np.int64)
        if is_bip:
            labels, _, d1, _ = provider.nearest_two(medoids)
            td = float(np.sum(weights * d1))
        else:
            labels = np.arange(n, dtype=np.int64)
            if provider.is_precomputed:
                td = float(np.sum(weights * np.diag(provider.D)))
                provider.evals += n
            else:
                td = 0.0
        return MedoidResult(
            medoid_indices=medoids,
            labels=labels,
            total_deviation=td,
            n_iter=0,
            n_distance_evals=provider.evals,
            regime_used="regime0_k_eq_n",
            converged=True,
        )

    if k == 1:
        costs = provider.one_medoid_costs(weights)
        best_c = int(np.argmin(costs))
        medoids = np.array([best_c], dtype=np.int64)
        labels = np.zeros(n, dtype=np.int64)
        return MedoidResult(
            medoid_indices=medoids,
            labels=labels,
            total_deviation=float(costs[best_c]),
            n_iter=0,
            n_distance_evals=provider.evals,
            regime_used="regime0_k_eq_1",
            converged=True,
        )

    if k == n_cand - 1:
        medoids, labels, td = provider.solve_k_eq_n_minus_1(weights)
        return MedoidResult(
            medoid_indices=medoids,
            labels=labels,
            total_deviation=td,
            n_iter=0,
            n_distance_evals=provider.evals,
            regime_used="regime0_k_eq_n_minus_1",
            converged=True,
        )

    return None


def build_init(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    weights: Optional[np.ndarray] = None,
    device: str = "auto",
    _provider: Optional[Union[_PrecomputedProvider, _TiledFeatureProvider]] = None,
) -> np.ndarray:
    """Kaufman-Rousseeuw deterministic greedy BUILD initialization."""
    if _provider is None:
        provider, _, n = _build_provider(D_or_X, metric=metric, device=device)
    else:
        provider = _provider
        n = provider.n

    k_int = validate_k(k, n)
    w = validate_weights(weights, n)

    if k_int == n:
        return np.arange(n, dtype=np.int64)

    costs = provider.one_medoid_costs(w)
    first_idx = int(np.argmin(costs))
    medoids: list[int] = [first_idx]
    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[first_idx] = True

    if k_int == 1:
        return np.array(medoids, dtype=np.int64)

    cur_nearest = provider.cols(np.array([first_idx], dtype=np.int64)).ravel().copy()
    D_T = provider.get_D_T() if provider.is_precomputed else None
    for _ in range(1, k_int):
        cands = np.where(~is_medoid)[0].astype(np.int64, copy=False)
        if D_T is not None:
            provider.evals += n * len(cands)
            gains = simd_kernels.build_init_gains_precomputed(D_T, cands, cur_nearest, w)
            best_cand, _ = simd_kernels.select_max_gain_sequential(
                gains, cands, best_gain=-1.0, best_cand=-1, tie_tol=1e-14
            )
            if best_cand < 0:
                best_cand = int(cands[0])
            medoids.append(best_cand)
            is_medoid[best_cand] = True
            provider.evals += n
            np.minimum(cur_nearest, D_T[best_cand], out=cur_nearest)
        else:
            best_cand = -1
            best_gain = -1.0
            for b0 in range(0, len(cands), 256):
                b_cands = cands[b0 : b0 + 256]
                cols = provider.cols(b_cands)
                gains = simd_kernels.build_init_gains_block(cols, cur_nearest, w)
                best_cand, best_gain = simd_kernels.select_max_gain_sequential(
                    gains, b_cands, best_gain=best_gain, best_cand=best_cand, tie_tol=1e-14
                )
            if best_cand < 0:
                best_cand = int(cands[0])
            medoids.append(best_cand)
            is_medoid[best_cand] = True
            d_new = provider.cols(np.array([best_cand], dtype=np.int64)).ravel()
            np.minimum(cur_nearest, d_new, out=cur_nearest)

    return np.array(medoids, dtype=np.int64)


def lab_init(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    weights: Optional[np.ndarray] = None,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    _provider: Optional[Union[_PrecomputedProvider, _TiledFeatureProvider]] = None,
) -> np.ndarray:
    """Linear Approximative BUILD (LAB) initialization (Schubert & Rousseeuw 2021)."""
    if _provider is None:
        provider, _, n = _build_provider(D_or_X, metric=metric, device=device)
    else:
        provider = _provider
        n = provider.n

    k_int = validate_k(k, n)
    w = validate_weights(weights, n)
    rng = validate_rng(random_state)

    if k_int == n:
        return np.arange(n, dtype=np.int64)

    s_lab = min(n, max(k_int + 1, 10 + math.ceil(math.sqrt(n))))
    if s_lab >= n:
        return build_init(D_or_X, k_int, metric=metric, weights=w, device=device, _provider=provider)

    medoids: list[int] = []
    is_medoid = np.zeros(n, dtype=bool)
    pos_mask = w > 0.0
    n_pos = int(np.sum(pos_mask))

    def _draw_subsample(exclude_mask: np.ndarray, size: int) -> np.ndarray:
        avail = np.where(~exclude_mask)[0]
        if len(avail) <= size:
            return avail.astype(np.int64, copy=False)
        w_avail = w[avail]
        w_sum = float(np.sum(w_avail))
        if w_sum > 0.0 and int(np.sum(w_avail > 0.0)) >= size:
            probs = w_avail / w_sum
            chosen = rng.choice(avail, size=size, replace=False, p=probs)
        else:
            chosen = rng.choice(avail, size=size, replace=False)
        return np.sort(chosen.astype(np.int64, copy=False))

    # Step 1: 1-medoid on subsample S_0
    S0 = _draw_subsample(is_medoid, s_lab)
    D_S0 = provider.submatrix(S0)
    w_S0 = w[S0]
    costs0 = w_S0 @ D_S0
    first_local = int(np.argmin(costs0))
    first_idx = int(S0[first_local])
    medoids.append(first_idx)
    is_medoid[first_idx] = True

    if k_int == 1:
        return np.array(medoids, dtype=np.int64)

    # Subsequent steps: greedy BUILD gain on fresh subsample S_j against M_{j-1}
    for _ in range(1, k_int):
        Sj = _draw_subsample(is_medoid, min(s_lab, n - len(medoids)))
        if len(Sj) == 1:
            best_cand = int(Sj[0])
        else:
            med_arr = np.array(medoids, dtype=np.int64)
            d_to_m = provider.row_subset_cols(Sj, med_arr)
            cur_nearest = np.min(d_to_m, axis=1)
            D_Sj = provider.submatrix(Sj)
            w_Sj = w[Sj]
            gains = np.sum(
                w_Sj[:, None] * np.maximum(0.0, cur_nearest[:, None] - D_Sj),
                axis=0,
                dtype=np.float64,
            )
            best_local = int(np.argmax(gains))
            best_cand = int(Sj[best_local])
        medoids.append(best_cand)
        is_medoid[best_cand] = True

    # If weights had < k positive entries and somehow duplicates didn't arise (guaranteed by is_medoid)
    _ = n_pos
    return np.array(medoids, dtype=np.int64)


def _d1_init(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    k: int,
    weights: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Weighted D^1-seeding (k-median++) initialization."""
    n = provider.n
    w_sum = float(np.sum(weights))
    first = int(rng.choice(n, p=weights / w_sum))
    medoids = [first]
    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[first] = True
    if k == 1:
        return np.array(medoids, dtype=np.int64)

    d1 = provider.cols(np.array([first], dtype=np.int64)).ravel().copy()
    for _ in range(1, k):
        probs_raw = np.where(is_medoid, 0.0, weights * np.maximum(d1, 0.0))
        tot = float(np.sum(probs_raw))
        if tot > 0.0:
            nxt = int(rng.choice(n, p=probs_raw / tot))
        else:
            avail = np.where(~is_medoid)[0]
            nxt = int(rng.choice(avail))
        medoids.append(nxt)
        is_medoid[nxt] = True
        d_new = provider.cols(np.array([nxt], dtype=np.int64)).ravel()
        d1 = np.minimum(d1, d_new)
    return np.array(medoids, dtype=np.int64)


def _bipartite_build_init(
    provider: Union[_BipartitePrecomputedProvider, _BipartiteFeatureProvider],
    k: int,
    weights: np.ndarray,
) -> np.ndarray:
    n = provider.n
    n_cand = provider.n_cand
    if k == n_cand:
        return np.arange(n_cand, dtype=np.int64)
    costs = provider.one_medoid_costs(weights)
    first_idx = int(np.argmin(costs))
    medoids: list[int] = [first_idx]
    is_medoid = np.zeros(n_cand, dtype=bool)
    is_medoid[first_idx] = True
    if k == 1:
        return np.array(medoids, dtype=np.int64)
    cur_nearest = provider.cols(np.array([first_idx], dtype=np.int64)).ravel().copy()
    D_T = provider.get_D_T() if provider.is_precomputed else None
    for _ in range(1, k):
        cands = np.where(~is_medoid)[0].astype(np.int64, copy=False)
        if D_T is not None:
            provider.evals += n * len(cands)
            gains = simd_kernels.build_init_gains_precomputed(D_T, cands, cur_nearest, weights)
            best_cand, _ = simd_kernels.select_max_gain_sequential(
                gains, cands, best_gain=-1.0, best_cand=-1, tie_tol=1e-14
            )
            if best_cand < 0:
                best_cand = int(cands[0])
            medoids.append(best_cand)
            is_medoid[best_cand] = True
            provider.evals += n
            np.minimum(cur_nearest, D_T[best_cand], out=cur_nearest)
        else:
            best_cand = -1
            best_gain = -1.0
            for b0 in range(0, len(cands), 256):
                b_cands = cands[b0 : b0 + 256]
                cols = provider.cols(b_cands)
                gains = simd_kernels.build_init_gains_block(cols, cur_nearest, weights)
                best_cand, best_gain = simd_kernels.select_max_gain_sequential(
                    gains, b_cands, best_gain=best_gain, best_cand=best_cand, tie_tol=1e-14
                )
            if best_cand < 0:
                best_cand = int(cands[0])
            medoids.append(best_cand)
            is_medoid[best_cand] = True
            d_new = provider.cols(np.array([best_cand], dtype=np.int64)).ravel()
            np.minimum(cur_nearest, d_new, out=cur_nearest)
    return np.array(medoids, dtype=np.int64)


def _bipartite_init(
    init: Union[str, np.ndarray, list[int], tuple[int, ...]],
    provider: Union[_BipartitePrecomputedProvider, _BipartiteFeatureProvider],
    k: int,
    weights: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    n_cli = provider.n
    n_cand = provider.n_cand
    if isinstance(init, str):
        key = init.lower()
        if key == "build":
            return _bipartite_build_init(provider, k, weights)
        if key == "random":
            return rng.choice(n_cand, size=k, replace=False).astype(np.int64, copy=False)
        if key == "lab":
            s_cli = min(n_cli, max(k + 1, 10 + math.ceil(math.sqrt(n_cli))))
            s_cand = min(n_cand, max(k + 1, 10 + math.ceil(math.sqrt(n_cand))))
            if s_cand >= n_cand and s_cli >= n_cli:
                return _bipartite_build_init(provider, k, weights)

            def _draw_clients(size: int) -> np.ndarray:
                if n_cli <= size:
                    return np.arange(n_cli, dtype=np.int64)
                w_sum = float(np.sum(weights))
                if w_sum > 0.0 and int(np.sum(weights > 0.0)) >= size:
                    chosen = rng.choice(n_cli, size=size, replace=False, p=weights / w_sum)
                else:
                    chosen = rng.choice(n_cli, size=size, replace=False)
                return np.sort(chosen.astype(np.int64, copy=False))

            medoids: list[int] = []
            is_medoid = np.zeros(n_cand, dtype=bool)
            S_cli0 = _draw_clients(s_cli)
            avail0 = np.where(~is_medoid)[0]
            S_cand0 = (
                avail0
                if len(avail0) <= s_cand
                else np.sort(rng.choice(avail0, size=s_cand, replace=False).astype(np.int64, copy=False))
            )
            D_S0 = provider.row_subset_cols(S_cli0, S_cand0)
            first_idx = int(S_cand0[int(np.argmin(weights[S_cli0] @ D_S0))])
            medoids.append(first_idx)
            is_medoid[first_idx] = True
            for _ in range(1, k):
                Sj_cli = _draw_clients(s_cli)
                avail_c = np.where(~is_medoid)[0]
                Sj_cand = (
                    avail_c
                    if len(avail_c) <= s_cand
                    else np.sort(
                        rng.choice(avail_c, size=s_cand, replace=False).astype(np.int64, copy=False)
                    )
                )
                if len(Sj_cand) == 1:
                    best_cand = int(Sj_cand[0])
                else:
                    med_arr = np.array(medoids, dtype=np.int64)
                    cur_nearest = np.min(provider.row_subset_cols(Sj_cli, med_arr), axis=1)
                    D_Sj = provider.row_subset_cols(Sj_cli, Sj_cand)
                    gains = np.sum(
                        weights[Sj_cli, None] * np.maximum(0.0, cur_nearest[:, None] - D_Sj),
                        axis=0,
                        dtype=np.float64,
                    )
                    best_cand = int(Sj_cand[int(np.argmax(gains))])
                medoids.append(best_cand)
                is_medoid[best_cand] = True
            return np.array(medoids, dtype=np.int64)
        if key == "d1":
            # Bipartite D1-like greedy seeding: pick weighted client, snap to unused candidate
            costs = provider.one_medoid_costs(weights)
            first = int(np.argmin(costs))
            medoids = [first]
            is_medoid = np.zeros(n_cand, dtype=bool)
            is_medoid[first] = True
            if k == 1:
                return np.array(medoids, dtype=np.int64)
            d1 = provider.cols(np.array([first], dtype=np.int64)).ravel().copy()
            for _ in range(1, k):
                probs_raw = weights * np.maximum(d1, 0.0)
                tot = float(np.sum(probs_raw))
                avail_c = np.where(~is_medoid)[0]
                if tot > 0.0:
                    cli_o = int(rng.choice(n_cli, p=probs_raw / tot))
                    d_o = provider.row_subset_cols(np.array([cli_o], dtype=np.int64), avail_c)[0]
                    nxt = int(avail_c[int(np.argmin(d_o))])
                else:
                    nxt = int(rng.choice(avail_c))
                medoids.append(nxt)
                is_medoid[nxt] = True
                d_new = provider.cols(np.array([nxt], dtype=np.int64)).ravel()
                d1 = np.minimum(d1, d_new)
            return np.array(medoids, dtype=np.int64)
        raise ValueError(f"Unknown init strategy {init!r}; expected 'lab', 'build', 'random', 'd1', or array")

    arr = np.asarray(init)
    if arr.ndim != 1 or arr.shape[0] != k or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Explicit init must be 1D integer array of length {k}")
    medoids_arr = arr.astype(np.int64, copy=True)
    if np.any((medoids_arr < 0) | (medoids_arr >= n_cand)) or len(np.unique(medoids_arr)) != k:
        raise ValueError("Explicit init must contain unique indices in [0, n_cand)")
    return medoids_arr


def _resolve_init(
    init: Union[str, np.ndarray, list[int], tuple[int, ...]],
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider, _BipartitePrecomputedProvider, _BipartiteFeatureProvider],
    D_or_X: np.ndarray,
    k: int,
    metric: str,
    weights: np.ndarray,
    rng: np.random.Generator,
    device: str,
) -> np.ndarray:
    if getattr(provider, "is_bipartite", False):
        return _bipartite_init(init, provider, k, weights, rng)  # type: ignore[arg-type]
    n = provider.n
    if isinstance(init, str):
        key = init.lower()
        if key == "build":
            return build_init(D_or_X, k, metric=metric, weights=weights, device=device, _provider=provider)
        if key == "lab":
            return lab_init(
                D_or_X,
                k,
                metric=metric,
                weights=weights,
                random_state=rng,
                device=device,
                _provider=provider,
            )
        if key == "random":
            return rng.choice(n, size=k, replace=False).astype(np.int64, copy=False)
        if key == "d1":
            return _d1_init(provider, k, weights, rng)
        raise ValueError(f"Unknown init strategy {init!r}; expected 'lab', 'build', 'random', 'd1', or array")

    arr = np.asarray(init)
    if arr.ndim != 1 or arr.shape[0] != k or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Explicit init must be 1D integer array of length {k}")
    medoids = arr.astype(np.int64, copy=True)
    if np.any((medoids < 0) | (medoids >= n)) or len(np.unique(medoids)) != k:
        raise ValueError("Explicit init must contain unique indices in [0, n)")
    return medoids


def _finalize_result(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    medoids: np.ndarray,
    weights: np.ndarray,
    n_iter: int,
    regime_used: str,
    converged: bool,
) -> MedoidResult:
    """Sort medoid indices and recompute exact `labels` and `total_deviation`."""
    sorted_medoids = np.sort(np.asarray(medoids, dtype=np.int64))
    n1, _, d1, _ = provider.nearest_two(sorted_medoids)
    td = float(np.sum(weights * d1))
    return MedoidResult(
        medoid_indices=sorted_medoids,
        labels=n1.astype(np.int64, copy=False),
        total_deviation=td,
        n_iter=int(n_iter),
        n_distance_evals=int(provider.evals),
        regime_used=regime_used,
        converged=bool(converged),
    )


def classic_pam(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    init: Union[str, np.ndarray, list[int]] = "build",
    weights: Optional[np.ndarray] = None,
    tol: float = 1e-9,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    matrix_free: bool = False,
) -> MedoidResult:
    """Classic Kaufman-Rousseeuw (1990) BUILD + O(k(n-k)n) steepest-descent SWAP."""
    provider, _, n = _build_provider(
        D_or_X, metric=metric, device=device, is_metric=is_metric, matrix_free=matrix_free
    )
    k_int = validate_k(k, n)
    w = validate_weights(weights, n)
    rng = validate_rng(random_state)

    r0 = _solve_regime0(provider, k_int, w)
    if r0 is not None:
        return r0

    medoids = _resolve_init(init, provider, D_or_X, k_int, metric, w, rng, device)
    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[medoids] = True

    n1, n2, d1, d2 = provider.nearest_two(medoids)
    td = float(np.sum(w * d1))
    converged = False
    n_iter = 0

    for _ in range(max_iter):
        thresh = -float(tol) * max(1.0, td)
        tie_tol = (min(1e-12, 0.01 * float(tol)) if tol > 0 else 1e-14) * max(1.0, td)
        non_medoids = np.where(~is_medoid)[0].astype(np.int64, copy=False)
        if provider.is_precomputed:
            d_cands_T = provider.cols_T(non_medoids)
        else:
            d_cands_T = np.ascontiguousarray(provider.cols(non_medoids).T)

        delta_td_T = np.empty((len(non_medoids), k_int), dtype=np.float64)
        simd_kernels.classic_pam_swap_deltas(d_cands_T, n1, d1, d2, w, delta_td_T)
        best_slot, best_cand, best_delta, best_j = simd_kernels.select_best_swap_sequential(
            delta_td_T, non_medoids, tie_tol=tie_tol
        )

        if best_slot < 0 or not (best_delta < thresh):
            converged = True
            break

        m_out = int(medoids[best_slot])
        medoids[best_slot] = best_cand
        is_medoid[m_out] = False
        is_medoid[best_cand] = True
        _refresh_nearest_two_after_swap(
            provider, medoids, best_slot, d_cands_T[best_j].copy(), n1, n2, d1, d2
        )
        td = float(np.sum(w * d1))
        n_iter += 1

    return _finalize_result(provider, medoids, w, n_iter, "regime1_classic_pam", converged)


def _nearest_two_from_cols(
    sub: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n, k = sub.shape
    n1 = np.argmin(sub, axis=1).astype(np.int64)
    d1 = sub[np.arange(n), n1].astype(np.float64, copy=True)
    if k == 1:
        return (
            n1,
            np.full(n, -1, dtype=np.int64),
            d1,
            np.full(n, np.inf, dtype=np.float64),
        )
    sub_copy = sub.copy()
    sub_copy[np.arange(n), n1] = np.inf
    n2 = np.argmin(sub_copy, axis=1).astype(np.int64)
    d2 = sub_copy[np.arange(n), n2].astype(np.float64, copy=True)
    return n1, n2, d1, d2


def _eval_feature_cols_f64(
    X_a: np.ndarray,
    X_b: np.ndarray,
    metric: str,
    device: str = "cpu",
    u_a: Optional[tuple[np.ndarray, np.ndarray]] = None,
    u_b: Optional[tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    if metric == "cosine":
        if u_a is None:
            u_a = simd_kernels._prepare_cosine_unit(X_a)
        if u_b is None:
            u_b = simd_kernels._prepare_cosine_unit(X_b)
        U_a, z_a = u_a
        U_b, z_b = u_b
        if simd_kernels._HAS_NUMBA:
            out = np.empty((U_a.shape[0], U_b.shape[0]), dtype=np.float64)
            simd_kernels.cosine_pairwise_numba(U_a, z_a, U_b, z_b, out)
            return out
        return simd_kernels.cosine_pairwise_numpy(U_a, z_a, U_b, z_b)
    return tiled_pairwise_distances(X_a, X_b, metric=metric, device=device, center=True, dtype=np.float64)


def _batched_faster_pam_loop(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    medoids: np.ndarray,
    w: np.ndarray,
    b_size: int,
    tol: float,
    max_iter: int,
    rng: Optional[np.random.Generator],
    shuffle_non_medoids: bool,
    regime_name: str,
    n1: Optional[np.ndarray] = None,
    n2: Optional[np.ndarray] = None,
    d1: Optional[np.ndarray] = None,
    d2: Optional[np.ndarray] = None,
) -> MedoidResult:
    """Execute Batched-FasterPAM swap polish on an already-initialized provider and medoids."""
    n = provider.n
    k_int = len(medoids)
    meds = np.asarray(medoids, dtype=np.int64).copy()
    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[meds] = True

    if n1 is None or n2 is None or d1 is None or d2 is None:
        n1, n2, d1, d2 = provider.nearest_two(meds)
    td = float(np.sum(w * d1))
    removal_losses = _compute_removal_losses(n1, d1, d2, w, k_int)

    non_medoids = np.where(~is_medoid)[0].astype(np.int64, copy=False)
    num_non = len(non_medoids)
    if shuffle_non_medoids and rng is not None:
        rng.shuffle(non_medoids)

    pos = 0
    non_improving_examined = 0
    sweeps = 0
    converged = False
    max_batches = max(1, max_iter) * max(1, math.ceil(num_non / min(b_size, num_non)))

    for _ in range(max_batches):
        end = min(num_non, pos + b_size)
        batch = non_medoids[pos:end]
        thresh = -float(tol) * max(1.0, td)
        tie_tol = (min(1e-12, 0.01 * float(tol)) if tol > 0 else 1e-14) * max(1.0, td)

        best_slot, best_cand, best_delta, d_winner = provider.batched_swap_deltas(
            meds, batch, n1, d1, d2, w, removal_losses, tie_tol=tie_tol
        )

        if best_slot >= 0 and best_delta < thresh:
            m_out = int(meds[best_slot])
            idx_in_batch = int(np.where(batch == best_cand)[0][0])
            non_medoids[pos + idx_in_batch] = m_out
            meds[best_slot] = best_cand
            is_medoid[m_out] = False
            is_medoid[best_cand] = True

            _refresh_nearest_two_after_swap(provider, meds, best_slot, d_winner, n1, n2, d1, d2)
            td = float(np.sum(w * d1))
            removal_losses = _compute_removal_losses(n1, d1, d2, w, k_int)
            non_improving_examined = 0
        else:
            non_improving_examined += len(batch)

        if end == num_non:
            pos = 0
            sweeps += 1
        else:
            pos = end

        if non_improving_examined >= num_non:
            converged = True
            if sweeps == 0:
                sweeps = 1
            break

        if sweeps >= max_iter:
            break

    return _finalize_result(provider, meds, w, sweeps, regime_name, converged)


@dataclass
class _TriShellState:
    m_cli: int
    n_cand_total: int
    k: int
    p: int
    metric: str
    is_bip: bool
    same_space: bool
    eager_fallback: bool
    eps_scale: float
    medoids: np.ndarray
    is_medoid: np.ndarray
    n1: np.ndarray
    n2: np.ndarray
    d1: np.ndarray
    d2: np.ndarray
    td: float
    removal_losses: np.ndarray
    weights: np.ndarray
    pos_idx: np.ndarray
    pos_w: np.ndarray
    rho1_all: np.ndarray
    rho2_all: np.ndarray
    maintain_rho: bool
    rho_cli_med: Optional[np.ndarray]
    d_cli_med: Optional[np.ndarray]
    rho_cand_med: Optional[np.ndarray]
    shells: dict[str, np.ndarray]
    use_full_lb: bool
    g_lb_mat: Optional[np.ndarray]
    h_lb_mat: Optional[np.ndarray]
    g_cache: Optional[np.ndarray]
    g_state: Optional[np.ndarray]


def _init_trishell_state(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider, _BipartitePrecomputedProvider, _BipartiteFeatureProvider],
    medoids_init: np.ndarray,
    weights: np.ndarray,
    p: int,
    metric: str,
    eps_scale: float,
    X_cli: Optional[np.ndarray],
    X_cand: Optional[np.ndarray],
    U_cli64: Optional[np.ndarray],
    z_cli: Optional[np.ndarray],
    U_cand64: Optional[np.ndarray],
    z_cand: Optional[np.ndarray],
    same_space: bool,
    cand_to_global: Optional[np.ndarray],
    D_cc_precomputed: Optional[np.ndarray],
    eager_fallback: bool,
) -> _TriShellState:
    m_cli = provider.n
    n_cand_total = getattr(provider, "n_cand", m_cli)
    is_bip = getattr(provider, "is_bipartite", False)
    medoids = np.asarray(medoids_init, dtype=np.int64).copy()
    k_int = len(medoids)

    is_medoid = np.zeros(n_cand_total, dtype=bool)
    is_medoid[medoids] = True

    def _medoid_global_idx(slot_idx_arr: np.ndarray) -> np.ndarray:
        return slot_idx_arr if cand_to_global is None else cand_to_global[slot_idx_arr]

    avail_ram = _get_avail_ram()
    rho_bytes = 8 * (m_cli + (n_cand_total if (is_bip or cand_to_global is not None) else 0)) * k_int
    maintain_rho = rho_bytes <= int(0.1 * avail_ram)

    rho_cli_med: Optional[np.ndarray] = None
    d_cli_med: Optional[np.ndarray] = None
    rho_cand_med: Optional[np.ndarray] = None

    if maintain_rho:
        d_cols = np.ascontiguousarray(provider.cols(medoids), dtype=np.float64)
        n1, n2, d1, d2 = _nearest_two_from_cols(d_cols)
        if p == 1:
            rho_cli_med = d_cols
            d_cli_med = rho_cli_med
        else:
            if (16 * m_cli * k_int) <= int(0.1 * avail_ram):
                d_cli_med = d_cols
            if metric == "sqeuclidean" or (
                provider.is_precomputed and (metric != "cosine" or X_cli is None or X_cand is None)
            ):
                rho_cli_med = np.sqrt(np.maximum(0.0, d_cols))
            else:
                assert X_cli is not None and X_cand is not None
                assert U_cli64 is not None and z_cli is not None
                assert U_cand64 is not None and z_cand is not None
                mg = _medoid_global_idx(medoids)
                provider.evals += m_cli * k_int
                rho_cli_med = simd_kernels.cosine_half_chord_pairwise(
                    X_cli,
                    X_cand[mg],
                    _unit_a=(U_cli64, z_cli),
                    _unit_b=(np.ascontiguousarray(U_cand64[mg]), np.ascontiguousarray(z_cand[mg])),
                )
        if is_bip or cand_to_global is not None:
            if D_cc_precomputed is not None:
                c_cols = D_cc_precomputed[:, medoids]
                rho_cand_med = np.ascontiguousarray(
                    c_cols if p == 1 else np.sqrt(np.maximum(0.0, c_cols)), dtype=np.float64
                )
            elif not same_space:
                assert X_cand is not None
                mg = _medoid_global_idx(medoids)
                if p == 1:
                    rho_cand_med = _eval_feature_cols_f64(X_cand, X_cand[mg], metric=metric, device="cpu")
                elif metric == "sqeuclidean":
                    rho_cand_med = simd_kernels.simd_pairwise_distances(
                        X_cand, X_cand[mg], metric="euclidean", dtype=np.float64
                    )
                else:
                    assert U_cand64 is not None and z_cand is not None
                    rho_cand_med = simd_kernels.cosine_half_chord_pairwise(
                        X_cand,
                        X_cand[mg],
                        _unit_a=(U_cand64, z_cand),
                        _unit_b=(np.ascontiguousarray(U_cand64[mg]), np.ascontiguousarray(z_cand[mg])),
                    )
            else:
                assert cand_to_global is not None
                rho_cand_med = np.ascontiguousarray(rho_cli_med[cand_to_global])
        else:
            rho_cand_med = rho_cli_med
    else:
        n1, n2, d1, d2 = provider.nearest_two(medoids)

    td = float(np.sum(weights * d1))
    removal_losses = _compute_removal_losses(n1, d1, d2, weights, k_int)

    if p == 1:
        rho1_all = d1.copy()
        rho2_all = d2.copy()
    elif maintain_rho and rho_cli_med is not None:
        rows_all = np.arange(m_cli, dtype=np.int64)
        rho1_all = np.ascontiguousarray(rho_cli_med[rows_all, n1], dtype=np.float64)
        rho2_all = np.ascontiguousarray(rho_cli_med[rows_all, n2], dtype=np.float64)
    elif metric == "sqeuclidean" or (
        provider.is_precomputed and (metric != "cosine" or X_cli is None or X_cand is None)
    ):
        rho1_all = np.sqrt(np.maximum(0.0, d1))
        rho2_all = np.sqrt(np.maximum(0.0, d2))
    else:
        assert X_cli is not None and X_cand is not None
        assert U_cli64 is not None and z_cli is not None
        assert U_cand64 is not None and z_cand is not None
        m1g = _medoid_global_idx(medoids[n1])
        m2g = _medoid_global_idx(medoids[n2])
        rho1_all = np.empty(m_cli, dtype=np.float64)
        rho2_all = np.empty(m_cli, dtype=np.float64)
        for slot_j in range(k_int):
            mask1 = n1 == slot_j
            if np.any(mask1):
                idx1 = np.where(mask1)[0]
                mg1 = int(m1g[idx1[0]])
                rho1_all[idx1] = simd_kernels.cosine_half_chord_pairwise(
                    X_cli[idx1],
                    X_cand[mg1 : mg1 + 1],
                    _unit_a=(np.ascontiguousarray(U_cli64[idx1]), np.ascontiguousarray(z_cli[idx1])),
                    _unit_b=(np.ascontiguousarray(U_cand64[mg1 : mg1 + 1]), np.ascontiguousarray(z_cand[mg1 : mg1 + 1])),
                ).ravel()
            mask2 = n2 == slot_j
            if np.any(mask2):
                idx2 = np.where(mask2)[0]
                mg2 = int(m2g[idx2[0]])
                rho2_all[idx2] = simd_kernels.cosine_half_chord_pairwise(
                    X_cli[idx2],
                    X_cand[mg2 : mg2 + 1],
                    _unit_a=(np.ascontiguousarray(U_cli64[idx2]), np.ascontiguousarray(z_cli[idx2])),
                    _unit_b=(np.ascontiguousarray(U_cand64[mg2 : mg2 + 1]), np.ascontiguousarray(z_cand[mg2 : mg2 + 1])),
                ).ravel()

    pos_idx = np.where(weights > 0.0)[0].astype(np.int64, copy=False)
    pos_w = np.ascontiguousarray(weights[pos_idx], dtype=np.float64)
    shells = simd_kernels.trishell_pack_shells_16k(
        pos_idx, n1, d1, d2, rho1_all, rho2_all, weights, k_int
    )

    use_full_lb = (
        maintain_rho
        and (rho_cand_med is not None)
        and (33 * k_int * n_cand_total <= int(0.1 * avail_ram))
    )

    g_lb_mat: Optional[np.ndarray] = None
    h_lb_mat: Optional[np.ndarray] = None
    g_cache: Optional[np.ndarray] = None
    g_state: Optional[np.ndarray] = None

    if use_full_lb:
        assert rho_cand_med is not None
        g_lb_mat = np.zeros((k_int, n_cand_total), dtype=np.float64)
        h_lb_mat = np.zeros((k_int, n_cand_total), dtype=np.float64)
        g_cache = np.zeros((k_int, n_cand_total), dtype=np.float64)
        g_state = np.zeros((k_int, n_cand_total), dtype=np.uint8)
        init_non = np.where(~is_medoid)[0].astype(np.int64, copy=False)
        all_idx = np.arange(k_int, dtype=np.int64)
        all_mask = np.ones(k_int, dtype=np.uint8)
        simd_kernels.trishell_compute_lb_split(
            rho_cand_med,
            init_non,
            p,
            eps_scale,
            shells,
            g_lb_mat,
            h_lb_mat,
            g_cache,
            g_state,
            all_idx,
            all_idx,
            all_mask,
            m_out=-1,
            full_init=True,
        )

    return _TriShellState(
        m_cli=m_cli,
        n_cand_total=n_cand_total,
        k=k_int,
        p=p,
        metric=metric,
        is_bip=is_bip,
        same_space=same_space,
        eager_fallback=eager_fallback,
        eps_scale=eps_scale,
        medoids=medoids,
        is_medoid=is_medoid,
        n1=n1,
        n2=n2,
        d1=d1,
        d2=d2,
        td=td,
        removal_losses=removal_losses,
        weights=weights,
        pos_idx=pos_idx,
        pos_w=pos_w,
        rho1_all=rho1_all,
        rho2_all=rho2_all,
        maintain_rho=maintain_rho,
        rho_cli_med=rho_cli_med,
        d_cli_med=d_cli_med,
        rho_cand_med=rho_cand_med,
        shells=shells,
        use_full_lb=use_full_lb,
        g_lb_mat=g_lb_mat,
        h_lb_mat=h_lb_mat,
        g_cache=g_cache,
        g_state=g_state,
    )


def _incremental_swap_update(
    state: _TriShellState,
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider, _BipartitePrecomputedProvider, _BipartiteFeatureProvider],
    s: int,
    c_in: int,
    d_winner: np.ndarray,
    active_cands: np.ndarray,
    X_cli: Optional[np.ndarray],
    X_cand: Optional[np.ndarray],
    U_cli64: Optional[np.ndarray],
    z_cli: Optional[np.ndarray],
    U_cand64: Optional[np.ndarray],
    z_cand: Optional[np.ndarray],
    cand_to_global: Optional[np.ndarray],
    D_cc_precomputed: Optional[np.ndarray],
) -> None:
    """Incrementally update `TriShell` caches, `(n1,n2,d1,d2)`, shells, and LB matrices for 1 swap."""
    m_out = int(state.medoids[s])
    state.medoids[s] = c_in
    state.is_medoid[m_out] = False
    state.is_medoid[c_in] = True

    k_int = state.k
    p = state.p
    metric = state.metric

    sqrt_for_rho = (p != 1) and (
        metric == "sqeuclidean"
        or (provider.is_precomputed and (metric != "cosine" or X_cli is None or X_cand is None))
    )
    use_fused_inc = (
        state.eager_fallback
        and state.d_cli_med is not None
        and (p == 1 or (state.maintain_rho and state.rho_cli_med is not None) or sqrt_for_rho)
        and simd_kernels._HAS_NUMBA
    )

    # 1. Single-column refresh of rho_cli_med / d_cli_med / rho_cand_med
    if state.maintain_rho and state.rho_cli_med is not None:
        if use_fused_inc and (p == 1 or sqrt_for_rho):
            pass  # handled inside trishell_incremental_swap_arrays
        elif p == 1:
            state.rho_cli_med[:, s] = d_winner
        else:
            if state.d_cli_med is not None:
                state.d_cli_med[:, s] = d_winner
            if sqrt_for_rho:
                state.rho_cli_med[:, s] = np.sqrt(np.maximum(0.0, d_winner))
            else:
                assert X_cli is not None and X_cand is not None
                assert U_cli64 is not None and z_cli is not None
                assert U_cand64 is not None and z_cand is not None
                bg = int(c_in if cand_to_global is None else cand_to_global[c_in])
                state.rho_cli_med[:, s] = simd_kernels.cosine_half_chord_pairwise(
                    X_cli,
                    X_cand[bg : bg + 1],
                    _unit_a=(U_cli64, z_cli),
                    _unit_b=(np.ascontiguousarray(U_cand64[bg : bg + 1]), np.ascontiguousarray(z_cand[bg : bg + 1])),
                ).ravel()

        if (state.is_bip or cand_to_global is not None) and state.rho_cand_med is not None:
            if D_cc_precomputed is not None:
                c_col = D_cc_precomputed[:, c_in]
                state.rho_cand_med[:, s] = c_col if p == 1 else np.sqrt(np.maximum(0.0, c_col))
            elif not state.same_space:
                assert X_cand is not None
                bg = int(c_in)
                if p == 1:
                    state.rho_cand_med[:, s] = _eval_feature_cols_f64(
                        X_cand, X_cand[bg : bg + 1], metric=metric
                    ).ravel()
                elif metric == "sqeuclidean":
                    state.rho_cand_med[:, s] = simd_kernels.simd_pairwise_distances(
                        X_cand, X_cand[bg : bg + 1], metric="euclidean", dtype=np.float64
                    ).ravel()
                else:
                    assert U_cand64 is not None and z_cand is not None
                    state.rho_cand_med[:, s] = simd_kernels.cosine_half_chord_pairwise(
                        X_cand,
                        X_cand[bg : bg + 1],
                        _unit_a=(U_cand64, z_cand),
                        _unit_b=(np.ascontiguousarray(U_cand64[bg : bg + 1]), np.ascontiguousarray(z_cand[bg : bg + 1])),
                    ).ravel()
            else:
                assert cand_to_global is not None
                if use_fused_inc and (p == 1 or sqrt_for_rho):
                    state.rho_cli_med[:, s] = d_winner if p == 1 else np.sqrt(np.maximum(0.0, d_winner))
                state.rho_cand_med[:, s] = state.rho_cli_med[cand_to_global, s]

    # 2 & 3. Split refresh of (n1, n2, d1, d2), (rho1_all, rho2_all), and dirty masks
    n1 = state.n1
    n2 = state.n2
    d1 = state.d1
    d2 = state.d2
    w = state.weights

    if use_fused_inc:
        assert state.d_cli_med is not None
        dirty_g = np.zeros(k_int, dtype=bool)
        dirty_h = np.zeros(k_int, dtype=bool)
        state.td = simd_kernels.trishell_incremental_swap_arrays(
            s,
            k_int,
            p,
            sqrt_for_rho,
            d_winner,
            w,
            n1,
            n2,
            d1,
            d2,
            state.rho1_all,
            state.rho2_all,
            state.d_cli_med,
            state.rho_cli_med if state.maintain_rho else None,
            dirty_g,
            dirty_h,
        )
    else:
        aff1_mask = (n1 == s) | (n2 == s)
        u_idx = np.where(~aff1_mask)[0].astype(np.int64, copy=False)
        a_idx = np.where(aff1_mask)[0].astype(np.int64, copy=False)

        new_n1_u = np.empty(0, dtype=bool)
        new_n2_u = np.empty(0, dtype=bool)
        old_n1_u = np.empty(0, dtype=np.int64)
        if len(u_idx) > 0:
            old_n1_u = n1[u_idx].copy()
            n2_u = n2[u_idx]
            d1_u = d1[u_idx]
            d2_u = d2[u_idx]
            d_c = d_winner[u_idx]

            new_n1_u = (d_c < d1_u) | ((d_c == d1_u) & (s < old_n1_u))
            new_n2_u = (~new_n1_u) & ((d_c < d2_u) | ((d_c == d2_u) & (s < n2_u)))

            n2[u_idx] = np.where(new_n1_u, old_n1_u, np.where(new_n2_u, s, n2_u))
            d2[u_idx] = np.where(new_n1_u, d1_u, np.where(new_n2_u, d_c, d2_u))
            n1[u_idx] = np.where(new_n1_u, s, old_n1_u)
            d1[u_idx] = np.where(new_n1_u, d_c, d1_u)

            chg_u = new_n1_u | new_n2_u
            if np.any(chg_u):
                uc = u_idx[chg_u]
                if p == 1:
                    state.rho1_all[uc] = d1[uc]
                    state.rho2_all[uc] = d2[uc]
                elif state.maintain_rho and state.rho_cli_med is not None:
                    state.rho1_all[uc] = state.rho_cli_med[uc, n1[uc]]
                    state.rho2_all[uc] = state.rho_cli_med[uc, n2[uc]]
                elif metric == "sqeuclidean" or (
                    provider.is_precomputed and (metric != "cosine" or X_cli is None or X_cand is None)
                ):
                    state.rho1_all[uc] = np.sqrt(np.maximum(0.0, d1[uc]))
                    state.rho2_all[uc] = np.sqrt(np.maximum(0.0, d2[uc]))
                else:
                    assert X_cli is not None and X_cand is not None
                    assert U_cli64 is not None and z_cli is not None
                    assert U_cand64 is not None and z_cand is not None
                    bg = int(c_in if cand_to_global is None else cand_to_global[c_in])
                    r_uc = simd_kernels.cosine_half_chord_pairwise(
                        X_cli[uc],
                        X_cand[bg : bg + 1],
                        _unit_a=(np.ascontiguousarray(U_cli64[uc]), np.ascontiguousarray(z_cli[uc])),
                        _unit_b=(np.ascontiguousarray(U_cand64[bg : bg + 1]), np.ascontiguousarray(z_cand[bg : bg + 1])),
                    ).ravel()
                    uc_n1 = new_n1_u[chg_u]
                    state.rho2_all[uc] = np.where(uc_n1, state.rho1_all[uc], r_uc)
                    state.rho1_all[uc] = np.where(uc_n1, r_uc, state.rho1_all[uc])

        old_n1_a = np.empty(0, dtype=np.int64)
        if len(a_idx) > 0:
            old_n1_a = n1[a_idx].copy()
            if (not state.eager_fallback) or (state.d_cli_med is None):
                sub = provider.row_subset_cols(a_idx, state.medoids)
            else:
                sub = state.d_cli_med[a_idx, :]
            s1, s2, v1, v2 = _nearest_two_from_cols(sub)
            n1[a_idx] = s1
            d1[a_idx] = v1
            n2[a_idx] = s2
            d2[a_idx] = v2

            if p == 1:
                state.rho1_all[a_idx] = v1
                state.rho2_all[a_idx] = v2
            elif state.maintain_rho and state.rho_cli_med is not None:
                state.rho1_all[a_idx] = state.rho_cli_med[a_idx, s1]
                state.rho2_all[a_idx] = state.rho_cli_med[a_idx, s2]
            elif metric == "sqeuclidean" or (
                provider.is_precomputed and (metric != "cosine" or X_cli is None or X_cand is None)
            ):
                state.rho1_all[a_idx] = np.sqrt(np.maximum(0.0, v1))
                state.rho2_all[a_idx] = np.sqrt(np.maximum(0.0, v2))
            else:
                assert X_cli is not None and X_cand is not None
                assert U_cli64 is not None and z_cli is not None
                assert U_cand64 is not None and z_cand is not None
                for slot_j in range(k_int):
                    m1 = s1 == slot_j
                    if np.any(m1):
                        i1 = a_idx[m1]
                        mg1 = int(state.medoids[slot_j] if cand_to_global is None else cand_to_global[state.medoids[slot_j]])
                        state.rho1_all[i1] = simd_kernels.cosine_half_chord_pairwise(
                            X_cli[i1],
                            X_cand[mg1 : mg1 + 1],
                            _unit_a=(np.ascontiguousarray(U_cli64[i1]), np.ascontiguousarray(z_cli[i1])),
                            _unit_b=(np.ascontiguousarray(U_cand64[mg1 : mg1 + 1]), np.ascontiguousarray(z_cand[mg1 : mg1 + 1])),
                        ).ravel()
                    m2 = s2 == slot_j
                    if np.any(m2):
                        i2 = a_idx[m2]
                        mg2 = int(state.medoids[slot_j] if cand_to_global is None else cand_to_global[state.medoids[slot_j]])
                        state.rho2_all[i2] = simd_kernels.cosine_half_chord_pairwise(
                            X_cli[i2],
                            X_cand[mg2 : mg2 + 1],
                            _unit_a=(np.ascontiguousarray(U_cli64[i2]), np.ascontiguousarray(z_cli[i2])),
                            _unit_b=(np.ascontiguousarray(U_cand64[mg2 : mg2 + 1]), np.ascontiguousarray(z_cand[mg2 : mg2 + 1])),
                        ).ravel()

        dirty_g = np.zeros(k_int, dtype=bool)
        dirty_h = np.zeros(k_int, dtype=bool)
        dirty_g[s] = True
        dirty_h[s] = True

        if len(u_idx) > 0:
            w_u_pos = w[u_idx] > 0.0
            u_g = new_n1_u & w_u_pos
            if np.any(u_g):
                dirty_g[old_n1_u[u_g]] = True
            u_h = new_n2_u & w_u_pos
            if np.any(u_h):
                dirty_h[old_n1_u[u_h]] = True

        if len(a_idx) > 0:
            a_pos = w[a_idx] > 0.0
            if np.any(a_pos):
                ap = a_idx[a_pos]
                on1_a = old_n1_a[a_pos]
                nn1_a = n1[ap]
                a_g = (on1_a == s) | (nn1_a == s)
                if np.any(a_g):
                    dirty_g[on1_a[a_g]] = True
                    dirty_g[nn1_a[a_g]] = True
                dirty_h[nn1_a] = True
        dirty_h |= dirty_g
        state.td = float(np.sum(w * d1))

    # 4. Incremental shell repack on dirty_h / dirty_g
    simd_kernels.trishell_repack_dirty_shells(
        state.shells,
        state.pos_idx,
        w,
        n1,
        d1,
        d2,
        state.rho1_all,
        state.rho2_all,
        dirty_g,
        dirty_h,
        k_int,
    )
    state.removal_losses[dirty_h] = state.shells["cl_rem_loss"][dirty_h]

    # 5. Incremental g_state invalidation & dirty LB recomputation
    if state.use_full_lb:
        assert state.g_state is not None and state.g_lb_mat is not None
        assert state.h_lb_mat is not None and state.g_cache is not None
        assert state.rho_cand_med is not None
        state.g_state[dirty_g, :] = 0
        state.g_state[:, m_out] = 0
        dirty_g_idx = np.where(dirty_g)[0].astype(np.int64, copy=False)
        dirty_h_idx = np.where(dirty_h)[0].astype(np.int64, copy=False)
        dirty_g_u8 = dirty_g.astype(np.uint8, copy=False)
        simd_kernels.trishell_compute_lb_split(
            state.rho_cand_med,
            active_cands,
            p,
            state.eps_scale,
            state.shells,
            state.g_lb_mat,
            state.h_lb_mat,
            state.g_cache,
            state.g_state,
            dirty_g_idx,
            dirty_h_idx,
            dirty_g_u8,
            m_out=m_out,
            full_init=False,
        )


def _trishell_eval_slot_hybrid(
    slot: int,
    b_cands: np.ndarray,
    r_mat: np.ndarray,
    rem_slot: float,
    eps_scale: float,
    shells: dict[str, np.ndarray],
    g_cache: np.ndarray,
    g_state: np.ndarray,
    cand_orig_all: np.ndarray,
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider, _BipartitePrecomputedProvider, _BipartiteFeatureProvider],
    *,
    metric: str,
    same_space: bool,
    D_T: Optional[np.ndarray],
    X_cli_eval: Optional[np.ndarray],
    X_cand_eval: Optional[np.ndarray],
    z_cli: Optional[np.ndarray],
    z_cand: Optional[np.ndarray],
    U_cli64: Optional[np.ndarray],
    U_cand64: Optional[np.ndarray],
    anchor_h_cache: Optional[dict[int, float]] = None,
) -> tuple[np.ndarray, int]:
    """Evaluate exact swap deltas for `b_cands` in `slot` via float64 GEMM or SIMD fallback."""
    m_b = len(b_cands)
    if m_b == 0:
        return np.empty(0, dtype=np.float64), 0

    k_int = r_mat.shape[1]
    gemm_eligible = (
        (not provider.is_precomputed)
        and (metric in ("euclidean", "sqeuclidean", "cosine"))
        and (X_cli_eval is not None and X_cli_eval.shape[1] > 16)
        and hasattr(provider, "ctx")
        and (provider.ctx.device == "cpu")
        and (provider.ctx._mode in ("l2_gemm", "cosine"))
        and (metric == "cosine" or provider.ctx.work_dtype == np.dtype(np.float64))
    )

    # Check whether any cluster in this slot uses BLAS-3 GEMM (volume >= 8192)
    use_hybrid = False
    cl_start = shells["cl_start"]
    cl_end = shells["cl_end"]
    if gemm_eligible:
        m_slot = int(cl_end[slot] - cl_start[slot])
        if m_b * m_slot >= 8192:
            use_hybrid = True
        elif m_b * int(np.max(cl_end - cl_start)) >= 8192:
            for j in range(k_int):
                if j == slot:
                    continue
                m_j = int(cl_end[j] - cl_start[j])
                if m_j == 0 or m_b * m_j < 8192:
                    continue
                n_unc = int(np.sum(g_state[j, b_cands] == 0))
                if n_unc * m_j >= 8192:
                    use_hybrid = True
                    break

    if not use_hybrid:
        return simd_kernels.trishell_eval_slot_batch(
            slot,
            b_cands,
            r_mat,
            rem_slot,
            eps_scale,
            shells,
            g_cache,
            g_state,
            cand_orig_all,
            D_T=D_T,
            X_cli=X_cli_eval,
            X_cand=X_cand_eval,
            z_cli=z_cli,
            z_cand=z_cand,
            metric=metric,
            same_space=same_space,
        )

    tot_eval = 0
    cl_orig_idx = shells["cl_orig_idx"]
    cl_w = shells["cl_w"]
    cl_d1 = shells["cl_d1"]
    cl_d2 = shells["cl_d2"]
    cl_rho1 = shells["cl_rho1"]
    cl_rho_max = shells["cl_rho_max"]
    cl_rho2_max = shells["cl_rho2_max"]
    cl_rem_loss = shells["cl_rem_loss"]
    m_blk = 2048

    # 1. Owner slot h_slot(b_cands) with Owner-Slot Guard (NEVER apply lo_slot to owner!)
    h_vals = np.zeros(m_b, dtype=np.float64)
    s_slot, e_slot = int(cl_start[slot]), int(cl_end[slot])
    m_slot = e_slot - s_slot
    if m_slot > 0:
        need_own_eval = np.ones(m_b, dtype=bool)
        if anchor_h_cache:
            for idx in range(m_b):
                co = int(cand_orig_all[b_cands[idx]])
                if co in anchor_h_cache:
                    h_vals[idx] = float(anchor_h_cache[co])
                    need_own_eval[idx] = False
        r_slot_arr = r_mat[b_cands, slot]
        mx_own = np.maximum(
            1.0,
            np.maximum(r_slot_arr, max(float(cl_rho_max[slot]), float(cl_rho2_max[slot]))),
        )
        eps_own = eps_scale * mx_own
        rem_mask = need_own_eval & (
            r_slot_arr >= float(cl_rho_max[slot]) + float(cl_rho2_max[slot]) + eps_own
        )
        if np.any(rem_mask):
            h_vals[rem_mask] = float(cl_rem_loss[slot])
            need_own_eval[rem_mask] = False

        own_pos = np.where(need_own_eval)[0]
        if len(own_pos) > 0:
            own_cands = b_cands[own_pos]
            if gemm_eligible and len(own_pos) * m_slot >= 8192:
                c_global = np.ascontiguousarray(cand_orig_all[own_cands], dtype=np.int64)
                need_g_own = g_state[slot, own_cands] == 0
                is_own_arr = np.ones(len(own_cands), dtype=bool)
                g_out = np.zeros(len(own_cands), dtype=np.float64)
                h_out = np.zeros(len(own_cands), dtype=np.float64)
                for r0 in range(s_slot, e_slot, m_blk):
                    r1 = min(e_slot, r0 + m_blk)
                    pts_orig = cl_orig_idx[r0:r1]
                    tot_eval += len(pts_orig) * len(c_global)
                    if metric in ("euclidean", "sqeuclidean"):
                        ctx = provider.ctx  # type: ignore[union-attr]
                        self_m = (pts_orig[:, None] == c_global[None, :]) if same_space else None
                        D_tile = gemm_tiled._l2_gemm_tile_cpu(
                            ctx.Xc[pts_orig],
                            ctx.Xc[c_global],
                            ctx.s[pts_orig],
                            ctx.s[c_global],
                            ctx.X_raw[pts_orig],
                            ctx.X_raw[c_global],
                            metric,
                            ctx.d,
                            np.dtype(np.float64),
                            np.dtype(np.float64),
                            ctx._repair_enabled,
                            self_mask=self_m,
                        )
                        simd_kernels.trishell_l2_gemm_epilogue_accum(
                            D_tile,
                            cl_w[r0:r1],
                            cl_d1[r0:r1],
                            cl_d2[r0:r1],
                            is_own_arr,
                            need_g_own,
                            g_out,
                            h_out,
                        )
                    else:
                        assert U_cli64 is not None and U_cand64 is not None
                        assert z_cli is not None and z_cand is not None
                        G_dot = U_cli64[pts_orig] @ U_cand64[c_global].T
                        simd_kernels.trishell_cosine_gemm_epilogue_accum(
                            G_dot,
                            z_cli[pts_orig],
                            z_cand[c_global],
                            pts_orig,
                            c_global,
                            same_space,
                            cl_w[r0:r1],
                            cl_d1[r0:r1],
                            cl_d2[r0:r1],
                            is_own_arr,
                            need_g_own,
                            g_out,
                            h_out,
                        )
                h_vals[own_pos] = h_out
                if np.any(need_g_own):
                    ng_c = own_cands[need_g_own]
                    g_cache[slot, ng_c] = g_out[need_g_own]
                    g_state[slot, ng_c] = 1
            else:
                h_sub, ev_h = simd_kernels.trishell_eval_owner_batch(
                    slot,
                    own_cands,
                    r_mat,
                    rem_slot,
                    eps_scale,
                    shells,
                    cand_orig_all,
                    D_T=D_T,
                    X_cli=X_cli_eval,
                    X_cand=X_cand_eval,
                    z_cli=z_cli,
                    z_cand=z_cand,
                    metric=metric,
                    same_space=same_space,
                )
                h_vals[own_pos] = h_sub
                tot_eval += ev_h

    # 2. Non-owner clusters j != slot (non-owner prefix skip lo_j ONLY on non-owners)
    for j in range(k_int):
        if j == slot:
            continue
        s_j, e_j = int(cl_start[j]), int(cl_end[j])
        if s_j >= e_j:
            continue
        c_non = b_cands[g_state[j, b_cands] == 0]
        if len(c_non) == 0:
            continue
        r_non = r_mat[c_non, j]
        eps_non = eps_scale * np.maximum(1.0, np.maximum(r_non, float(cl_rho_max[j])))
        thr_min = float(np.min(0.5 * (r_non - eps_non)))
        lo_j = s_j + int(np.searchsorted(cl_rho1[s_j:e_j], thr_min, side="right"))
        if lo_j >= e_j:
            g_cache[j, c_non] = 0.0
            g_state[j, c_non] = 1
            continue
        if gemm_eligible and len(c_non) * (e_j - lo_j) >= 8192:
            c_global = np.ascontiguousarray(cand_orig_all[c_non], dtype=np.int64)
            is_own_f = np.zeros(len(c_non), dtype=bool)
            need_g_t = np.ones(len(c_non), dtype=bool)
            g_out = np.zeros(len(c_non), dtype=np.float64)
            h_dummy = np.empty(len(c_non), dtype=np.float64)
            for r0 in range(lo_j, e_j, m_blk):
                r1 = min(e_j, r0 + m_blk)
                pts_orig = cl_orig_idx[r0:r1]
                tot_eval += len(pts_orig) * len(c_global)
                if metric in ("euclidean", "sqeuclidean"):
                    ctx = provider.ctx  # type: ignore[union-attr]
                    self_m = (pts_orig[:, None] == c_global[None, :]) if same_space else None
                    D_tile = gemm_tiled._l2_gemm_tile_cpu(
                        ctx.Xc[pts_orig],
                        ctx.Xc[c_global],
                        ctx.s[pts_orig],
                        ctx.s[c_global],
                        ctx.X_raw[pts_orig],
                        ctx.X_raw[c_global],
                        metric,
                        ctx.d,
                        np.dtype(np.float64),
                        np.dtype(np.float64),
                        ctx._repair_enabled,
                        self_mask=self_m,
                    )
                    simd_kernels.trishell_l2_gemm_epilogue_accum(
                        D_tile,
                        cl_w[r0:r1],
                        cl_d1[r0:r1],
                        cl_d2[r0:r1],
                        is_own_f,
                        need_g_t,
                        g_out,
                        h_dummy,
                    )
                else:
                    assert U_cli64 is not None and U_cand64 is not None
                    assert z_cli is not None and z_cand is not None
                    G_dot = U_cli64[pts_orig] @ U_cand64[c_global].T
                    simd_kernels.trishell_cosine_gemm_epilogue_accum(
                        G_dot,
                        z_cli[pts_orig],
                        z_cand[c_global],
                        pts_orig,
                        c_global,
                        same_space,
                        cl_w[r0:r1],
                        cl_d1[r0:r1],
                        cl_d2[r0:r1],
                        is_own_f,
                        need_g_t,
                        g_out,
                        h_dummy,
                    )
            g_cache[j, c_non] = g_out
            g_state[j, c_non] = 1
        else:
            tot_eval += simd_kernels.trishell_eval_nonowner_cluster(
                j,
                c_non,
                r_mat,
                eps_scale,
                shells,
                g_cache,
                g_state,
                cand_orig_all,
                D_T=D_T,
                X_cli=X_cli_eval,
                X_cand=X_cand_eval,
                z_cli=z_cli,
                z_cand=z_cand,
                metric=metric,
                same_space=same_space,
            )

    g_b = g_cache[:, b_cands]
    delta_vals = h_vals + np.sum(g_b[:slot], axis=0) + np.sum(g_b[slot + 1 :], axis=0)
    if metric != "precomputed":
        zero_r = r_mat[b_cands, slot] == 0.0
        if np.any(zero_r):
            delta_vals[zero_r] = 0.0
    return delta_vals, tot_eval


def _trishell_eval_hybrid_batch(
    state: _TriShellState,
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider, _BipartitePrecomputedProvider, _BipartiteFeatureProvider],
    batch: np.ndarray,
    lb_batch: Optional[np.ndarray],
    thresh_eff: float,
    tie_tol: float,
    weights: np.ndarray,
    cand_orig_all: np.ndarray,
    D_T: Optional[np.ndarray],
    X_cli_eval: Optional[np.ndarray],
    X_cand_eval: Optional[np.ndarray],
    z_cli: Optional[np.ndarray],
    z_cand: Optional[np.ndarray],
    U_cli64: Optional[np.ndarray],
    U_cand64: Optional[np.ndarray],
    allow_anchor: bool,
    X_cli_anc: Optional[np.ndarray] = None,
    X_cand_anc: Optional[np.ndarray] = None,
    d_dim: Optional[int] = None,
    b_size: Optional[int] = None,
    dense_fallback_ratio: float = 0.50,
    out_dense_flag: Optional[list[bool]] = None,
) -> tuple[int, int, float, Optional[np.ndarray]]:
    """Evaluate an eager mini-batch `batch` with zero-eval skip, anchor-net, hybrid GEMM/SIMD, and piecewise `tau_eff`."""
    if len(batch) == 0:
        return -1, -1, 0.0, None

    assert state.g_cache is not None and state.g_state is not None
    assert state.g_lb_mat is not None and state.h_lb_mat is not None
    assert state.rho_cand_med is not None

    d_eval = int(X_cli_eval.shape[1]) if X_cli_eval is not None else 0
    gemm_d_thresh = 64 if state.metric == "cosine" else 32
    gemm_batch_eligible = (
        (not provider.is_precomputed)
        and (state.metric in ("euclidean", "sqeuclidean", "cosine"))
        and (X_cli_eval is not None and d_eval > gemm_d_thresh)
        and hasattr(provider, "ctx")
        and (provider.ctx.device == "cpu")
        and (provider.ctx._mode in ("l2_gemm", "cosine"))
        and (state.metric == "cosine" or provider.ctx.work_dtype == np.dtype(np.float64))
    )

    def _run_dense_fallback() -> tuple[int, int, float, Optional[np.ndarray]]:
        if out_dense_flag is not None:
            out_dense_flag[0] = True
        rem_exact = _compute_removal_losses(state.n1, state.d1, state.d2, weights, state.k)
        bs, bc, bd, dw = provider.batched_swap_deltas(
            state.medoids,
            batch,
            state.n1,
            state.d1,
            state.d2,
            weights,
            rem_exact,
            tie_tol=tie_tol,
        )
        if bs >= 0 and bd < thresh_eff:
            if state.metric != "precomputed" and state.rho_cand_med[bc, bs] == 0.0:  # type: ignore[index]
                return -1, -1, 0.0, None
            return bs, bc, bd, dw
        return -1, -1, 0.0, None

    if not gemm_batch_eligible:
        bs, bc, bd, ev = simd_kernels.trishell_eval_minibatch_fused(
            batch,
            state.rho_cand_med,
            thresh_eff,
            tie_tol,
            state.eps_scale,
            state.shells,
            state.g_cache,
            state.g_state,
            cand_orig_all,
            g_lb_mat=state.g_lb_mat if lb_batch is None else None,
            h_lb_mat=state.h_lb_mat if lb_batch is None else None,
            lb_batch=lb_batch,
            D_T=D_T,
            X_cli=X_cli_eval,
            X_cand=X_cand_eval,
            z_cli=z_cli,
            z_cand=z_cand,
            metric=state.metric,
            same_space=state.same_space,
            check_dense_fallback=True,
            dense_fallback_ratio=dense_fallback_ratio,
        )
        provider.evals += ev
        if bs == -2:
            return _run_dense_fallback()
        return bs, bc, bd, None

    lb_work = (
        simd_kernels.trishell_aggregate_lb_batch(state.g_lb_mat, state.h_lb_mat, batch)
        if lb_batch is None
        else lb_batch
    )
    if float(np.min(lb_work)) >= thresh_eff:
        return -1, -1, 0.0, None

    active_mask = lb_work < thresh_eff
    cl_sizes = (state.shells["cl_end"] - state.shells["cl_start"]).astype(np.float64)
    n_pos = int(len(state.shells["cl_orig_idx"]))
    if n_pos > 0:
        h_est = float(np.dot(cl_sizes, np.sum(active_mask, axis=1)))
        any_other = (np.sum(active_mask, axis=0, keepdims=True) - active_mask.astype(np.int64)) > 0
        need_g_mat = any_other & (state.g_state[:, batch] == 0)
        g_est = float(np.dot(cl_sizes, np.sum(need_g_mat, axis=1)))
        if (h_est + g_est) > float(dense_fallback_ratio) * float(n_pos * len(batch)):
            return _run_dense_fallback()

    max_cl_size = int(np.max(state.shells["cl_end"] - state.shells["cl_start"])) if state.k > 0 else 0
    max_slot_surv = int(np.max(np.sum(active_mask, axis=1))) if state.k > 0 else 0
    if max_slot_surv * max_cl_size < 8192:
        bs, bc, bd, ev = simd_kernels.trishell_eval_minibatch_fused(
            batch,
            state.rho_cand_med,
            thresh_eff,
            tie_tol,
            state.eps_scale,
            state.shells,
            state.g_cache,
            state.g_state,
            cand_orig_all,
            lb_batch=lb_work,
            D_T=D_T,
            X_cli=X_cli_eval,
            X_cand=X_cand_eval,
            z_cli=z_cli,
            z_cand=z_cand,
            metric=state.metric,
            same_space=state.same_space,
            check_dense_fallback=False,
        )
        provider.evals += ev
        return bs, bc, bd, None

    d_dim_eff = d_dim if d_dim is not None else d_eval
    b_sz_eff = b_size if b_size is not None else len(batch)
    best_slot = -1
    best_cand = -1
    best_delta = 0.0
    for slot in range(state.k):
        tau_eff = (best_delta - tie_tol) if (best_slot >= 0 and best_delta < thresh_eff) else thresh_eff
        surv_pos = np.where(lb_work[slot] < tau_eff)[0]
        if len(surv_pos) == 0:
            continue
        b_cands = batch[surv_pos]
        lb_slot_surv = lb_work[slot, surv_pos]
        rem_slot = float(state.removal_losses[slot])

        anchor_h_cache: Optional[dict[int, float]] = None
        m_slot = int(state.shells["cl_end"][slot] - state.shells["cl_start"][slot])
        if allow_anchor and d_dim_eff > 32 and b_sz_eff > 64 and len(b_cands) >= 64 and m_slot >= 1024:
            g_eff = np.where(
                state.g_state[:, b_cands] == 1,
                state.g_cache[:, b_cands],
                state.g_lb_mat[:, b_cands],
            )
            g_other_lb = np.sum(g_eff[:slot], axis=0) + np.sum(g_eff[slot + 1 :], axis=0)
            x_cli_anc = U_cli64 if (state.metric == "cosine" and U_cli64 is not None) else (
                X_cli_anc if X_cli_anc is not None else X_cli_eval
            )
            x_cand_anc = U_cand64 if (state.metric == "cosine" and U_cand64 is not None) else (
                X_cand_anc if X_cand_anc is not None else X_cand_eval
            )
            surv_mask, lb_tight, anc_cache, ev_anc = simd_kernels.trishell_anchor_prune_slot(
                slot,
                b_cands,
                cand_orig_all,
                lb_slot_surv,
                g_other_lb,
                state.h_lb_mat[slot, b_cands],
                tau_eff,
                state.p,
                state.eps_scale,
                rem_slot,
                state.shells,
                metric=state.metric,
                same_space=state.same_space,
                D_T=D_T,
                X_cli=x_cli_anc,
                X_cand=x_cand_anc,
                z_cli=z_cli,
                z_cand=z_cand,
                d_dim=d_dim,
            )
            provider.evals += ev_anc
            if state.same_space and anc_cache:
                anchor_h_cache = anc_cache
            b_cands = b_cands[surv_mask]
            lb_slot_surv = lb_tight[surv_mask]
            if len(b_cands) == 0:
                continue

        delta_vals, ev = _trishell_eval_slot_hybrid(
            slot,
            b_cands,
            state.rho_cand_med,
            rem_slot,
            state.eps_scale,
            state.shells,
            state.g_cache,
            state.g_state,
            cand_orig_all,
            provider,
            metric=state.metric,
            same_space=state.same_space,
            D_T=D_T,
            X_cli_eval=X_cli_eval,
            X_cand_eval=X_cand_eval,
            z_cli=z_cli,
            z_cand=z_cand,
            U_cli64=U_cli64,
            U_cand64=U_cand64,
            anchor_h_cache=anchor_h_cache,
        )
        provider.evals += ev

        for idx in range(len(b_cands)):
            tau_eff = (best_delta - tie_tol) if (best_slot >= 0 and best_delta < thresh_eff) else thresh_eff
            if lb_slot_surv[idx] >= tau_eff:
                continue
            val = float(delta_vals[idx])
            if val < tau_eff:
                best_delta = val
                best_slot = slot
                best_cand = int(b_cands[idx])

    return best_slot, best_cand, best_delta, None


def _trishell_pam_core(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider, _BipartitePrecomputedProvider, _BipartiteFeatureProvider],
    medoids: np.ndarray,
    weights: np.ndarray,
    p: int,
    metric: str,
    tol: float,
    max_iter: int,
    X_cli: Optional[np.ndarray] = None,
    X_cand: Optional[np.ndarray] = None,
    same_space: bool = True,
    cand_to_global: Optional[np.ndarray] = None,
    D_cc_precomputed: Optional[np.ndarray] = None,
    eager_fallback: bool = False,
    rng: Optional[np.random.Generator] = None,
    b_size: int = 64,
    shuffle_non_medoids: Optional[bool] = None,
    regime_name: Optional[str] = None,
    fallback_regime_name: Optional[str] = None,
) -> MedoidResult:
    """Execute exact `TriShell-FastPAM1` (`eager_fallback=False`) or `TriShell-FasterPAM` (`eager_fallback=True`)."""
    m_cli = provider.n
    n_cand_total = getattr(provider, "n_cand", m_cli)
    is_bip = getattr(provider, "is_bipartite", False)
    k_int = len(medoids)

    eps_scale = 1e-11
    if hasattr(provider, "ctx") and provider.ctx.work_dtype == np.dtype(np.float32):
        d_f = int(provider.ctx.d)
        u32 = float(np.finfo(np.float32).eps) * 0.5
        thr32 = gemm_tiled._cancellation_threshold(d_f, np.dtype(np.float32))
        eps_scale = max(1e-4, 2.0 * (2 * d_f + 8) * u32 / thr32)
    elif X_cli is not None and X_cli.dtype == np.dtype(np.float32):
        if X_cli.shape[1] > 8 and metric in ("euclidean", "sqeuclidean", "cosine"):
            d_f = int(X_cli.shape[1])
            u32 = float(np.finfo(np.float32).eps) * 0.5
            thr32 = gemm_tiled._cancellation_threshold(d_f, np.dtype(np.float32))
            eps_scale = max(1e-4, 2.0 * (2 * d_f + 8) * u32 / thr32)
    if provider.is_precomputed and metric == "cosine" and (X_cli is None or X_cand is None):
        eps_scale = max(eps_scale, 1e-6)

    U_cli64: Optional[np.ndarray] = None
    z_cli: Optional[np.ndarray] = None
    U_cand64: Optional[np.ndarray] = None
    z_cand: Optional[np.ndarray] = None
    X_cli_eval: Optional[np.ndarray] = X_cli
    X_cand_eval: Optional[np.ndarray] = X_cand
    D_T: Optional[np.ndarray] = None

    if metric == "cosine" and X_cli is not None and X_cand is not None:
        if hasattr(provider, "ctx") and not is_bip and provider.ctx.U64 is not None and provider.ctx.zero_mask is not None:
            U_cli64, z_cli = provider.ctx.U64, provider.ctx.zero_mask
            U_cand64, z_cand = U_cli64, z_cli
        elif isinstance(provider, _BipartiteFeatureProvider) and provider.U_cli64 is not None and (same_space or provider.U_cand64 is not None):
            U_cli64, z_cli = provider.U_cli64, provider.z_cli
            U_cand64, z_cand = (U_cli64, z_cli) if same_space else (provider.U_cand64, provider.z_cand)
        else:
            U_cli64, z_cli = simd_kernels._prepare_cosine_unit(X_cli)
            if X_cand is X_cli:
                U_cand64, z_cand = U_cli64, z_cli
            else:
                U_cand64, z_cand = simd_kernels._prepare_cosine_unit(X_cand)
        if not provider.is_precomputed:
            X_cli_eval = U_cli64
            X_cand_eval = U_cand64

    d_dim_feat = int(X_cli.shape[1]) if X_cli is not None else 1
    X_cli_anc = U_cli64 if (metric == "cosine" and U_cli64 is not None) else X_cli
    X_cand_anc = U_cand64 if (metric == "cosine" and U_cand64 is not None) else X_cand

    if provider.is_precomputed:
        D_T = provider.get_D_T()
        X_cli_eval = None
        X_cand_eval = None

    state = _init_trishell_state(
        provider,
        medoids,
        weights,
        p=p,
        metric=metric,
        eps_scale=eps_scale,
        X_cli=X_cli,
        X_cand=X_cand,
        U_cli64=U_cli64,
        z_cli=z_cli,
        U_cand64=U_cand64,
        z_cand=z_cand,
        same_space=same_space,
        cand_to_global=cand_to_global,
        D_cc_precomputed=D_cc_precomputed,
        eager_fallback=eager_fallback,
    )

    allow_anchor = not (provider.is_precomputed and is_bip)
    if metric == "cosine" and (U_cli64 is None or U_cand64 is None or z_cli is None or z_cand is None):
        allow_anchor = False
    cand_orig_all = (
        np.arange(n_cand_total, dtype=np.int64)
        if cand_to_global is None
        else np.ascontiguousarray(cand_to_global, dtype=np.int64)
    )
    out_regime = regime_name or "regime1_trishell_fast_pam1"

    def _fetch_d_winner(best_cand_id: int, d_winner_sp: Optional[np.ndarray]) -> np.ndarray:
        if d_winner_sp is not None and d_winner_sp.size == m_cli:
            return d_winner_sp
        if D_T is not None and cand_to_global is None:
            provider.evals += m_cli
            return D_T[best_cand_id].copy()
        if isinstance(provider, _TiledFeatureProvider) and provider.ctx.device == "cpu":
            if metric == "cosine" and provider.ctx.d <= 64 and U_cli64 is not None and z_cli is not None:
                provider.evals += m_cli
                U_w = np.ascontiguousarray(U_cli64[best_cand_id : best_cand_id + 1])
                z_w = np.ascontiguousarray(z_cli[best_cand_id : best_cand_id + 1])
                if simd_kernels._HAS_NUMBA:
                    d_w = np.empty((m_cli, 1), dtype=np.float64)
                    simd_kernels.cosine_pairwise_numba(U_cli64, z_cli, U_w, z_w, d_w)
                    out_w = d_w.ravel()
                else:
                    out_w = simd_kernels.cosine_pairwise_numpy(U_cli64, z_cli, U_w, z_w).ravel()
                out_w[best_cand_id] = 0.0
                return out_w
            if metric in ("euclidean", "sqeuclidean", "manhattan", "chebyshev") and provider.ctx.d <= 32:
                provider.evals += m_cli
                if simd_kernels._HAS_NUMBA:
                    out_2d = np.empty((m_cli, 1), dtype=np.float64)
                    x_cand_1 = np.ascontiguousarray(provider.X[best_cand_id : best_cand_id + 1])
                    if metric == "manhattan":
                        simd_kernels.l1_pairwise_numba(provider.X, x_cand_1, out_2d)
                    elif metric == "chebyshev":
                        simd_kernels.linf_pairwise_numba(provider.X, x_cand_1, out_2d)
                    else:
                        simd_kernels.l2_direct_pairwise_numba(
                            provider.X, x_cand_1, out_2d, metric == "sqeuclidean"
                        )
                    out_w = out_2d.ravel()
                else:
                    out_w = simd_kernels.simd_pairwise_distances(
                        provider.X,
                        provider.X[best_cand_id : best_cand_id + 1],
                        metric=metric,
                        dtype=np.float64,
                    ).ravel()
                out_w[best_cand_id] = 0.0
                return out_w
        return provider.cols(np.array([best_cand_id], dtype=np.int64)).ravel()

    # ------------------------------------------------------------------
    # Mode A: Eager TriShell-FasterPAM / Metric-Pruned Batched-FasterPAM
    # ------------------------------------------------------------------
    if eager_fallback:
        non_medoids = np.where(~state.is_medoid)[0].astype(np.int64, copy=False)
        num_non = len(non_medoids)
        shuffle_non = True if shuffle_non_medoids is None else bool(shuffle_non_medoids)

        if (
            state.use_full_lb
            and num_non >= 64
            and not is_bip
            and same_space
            and cand_to_global is None
        ):
            assert state.g_lb_mat is not None and state.h_lb_mat is not None
            assert state.g_state is not None
            cl_sizes = (state.shells["cl_end"] - state.shells["cl_start"]).astype(np.float64)
            n_pos = int(len(state.shells["cl_orig_idx"]))
            est_g_evals, est_h_evals = simd_kernels.trishell_est_init_evals(
                state.g_lb_mat, state.h_lb_mat, state.g_state, non_medoids, cl_sizes
            )
            if n_pos > 0 and (est_g_evals + est_h_evals) > 0.85 * float(n_pos * num_non):
                return _batched_faster_pam_loop(
                    provider,
                    state.medoids,
                    weights,
                    b_size=int(b_size),
                    tol=tol,
                    max_iter=max_iter,
                    rng=rng,
                    shuffle_non_medoids=shuffle_non,
                    regime_name=fallback_regime_name or "regime1_trishell_eager_fallback",
                    n1=state.n1,
                    n2=state.n2,
                    d1=state.d1,
                    d2=state.d2,
                )

        if shuffle_non and rng is not None:
            rng.shuffle(non_medoids)

        b_step = max(1, min(int(b_size), num_non))
        pos = 0
        non_improving_examined = 0
        sweeps = 0
        converged = False
        max_batches = max(1, max_iter) * max(1, math.ceil(num_non / b_step))
        avail_ram = _get_avail_ram()
        n_pos_mode_a = int(len(state.shells["cl_orig_idx"]))
        t_batch_thresh = 0.55 if (n_pos_mode_a <= 5000 and d_dim_feat <= 4) else 0.65
        consec_dense_batches = 0

        for _ in range(max_batches):
            end = min(num_non, pos + b_step)
            batch = non_medoids[pos:end]
            thresh = -float(tol) * max(1.0, state.td)
            tie_tol = (min(1e-12, 0.01 * float(tol)) if tol > 0 else 1e-14) * max(1.0, state.td)
            thresh_eff = min(thresh, -tie_tol)

            if state.use_full_lb:
                assert state.g_lb_mat is not None and state.h_lb_mat is not None
                dense_flag = [False]
                best_slot, best_cand, _, d_winner_sp = _trishell_eval_hybrid_batch(
                    state,
                    provider,
                    batch,
                    None,
                    thresh_eff,
                    tie_tol,
                    weights,
                    cand_orig_all,
                    D_T,
                    X_cli_eval,
                    X_cand_eval,
                    z_cli,
                    z_cand,
                    U_cli64,
                    U_cand64,
                    allow_anchor,
                    X_cli_anc=X_cli_anc,
                    X_cand_anc=X_cand_anc,
                    d_dim=d_dim_feat,
                    b_size=int(b_size),
                    dense_fallback_ratio=t_batch_thresh,
                    out_dense_flag=dense_flag,
                )
                if dense_flag[0]:
                    consec_dense_batches += 1
                else:
                    consec_dense_batches = 0
            else:
                # Low-RAM tiled eager batch
                if state.rho_cand_med is not None:
                    r_batch = np.ascontiguousarray(state.rho_cand_med[batch])
                else:
                    bcg = batch if cand_to_global is None else cand_to_global[batch]
                    mg_meds = state.medoids if cand_to_global is None else cand_to_global[state.medoids]
                    if D_cc_precomputed is not None:
                        r_raw = D_cc_precomputed[np.ix_(batch, state.medoids)]
                        r_batch = np.ascontiguousarray(r_raw if p == 1 else np.sqrt(np.maximum(0.0, r_raw)))
                    elif D_T is not None and not is_bip:
                        r_raw = D_T[bcg][:, mg_meds]
                        r_batch = np.ascontiguousarray(r_raw if p == 1 else np.sqrt(np.maximum(0.0, r_raw)))
                    elif provider.is_precomputed:
                        raise ValueError(
                            "Bipartite precomputed TriShell tiled fallback requires D_cc_precomputed"
                        )
                    else:
                        assert X_cand is not None
                        if p == 1:
                            r_batch = _eval_feature_cols_f64(X_cand[bcg], X_cand[mg_meds], metric=metric)
                        elif metric == "sqeuclidean":
                            r_batch = simd_kernels.simd_pairwise_distances(
                                X_cand[bcg], X_cand[mg_meds], metric="euclidean", dtype=np.float64
                            )
                        else:
                            assert U_cand64 is not None and z_cand is not None
                            r_batch = simd_kernels.cosine_half_chord_pairwise(
                                X_cand[bcg],
                                X_cand[mg_meds],
                                _unit_a=(np.ascontiguousarray(U_cand64[bcg]), np.ascontiguousarray(z_cand[bcg])),
                                _unit_b=(np.ascontiguousarray(U_cand64[mg_meds]), np.ascontiguousarray(z_cand[mg_meds])),
                            )
                lb_batch, g_cache_b, g_state_b = simd_kernels.trishell_compute_lb(
                    r_batch, p, eps_scale, state.shells
                )
                d_winner_sp = None
                best_slot = -1
                best_cand = -1
                best_delta = 0.0
                if float(np.min(lb_batch)) < thresh_eff:
                    batch_orig = batch if cand_to_global is None else cand_to_global[batch]
                    for slot in range(k_int):
                        tau_eff = (best_delta - tie_tol) if (best_slot >= 0 and best_delta < thresh_eff) else thresh_eff
                        surv = np.where(lb_batch[slot] < tau_eff)[0]
                        if len(surv) == 0:
                            continue
                        rem_slot = float(state.removal_losses[slot])
                        delta_vals, ev = simd_kernels.trishell_eval_slot_batch(
                            slot,
                            surv,
                            r_batch,
                            rem_slot,
                            eps_scale,
                            state.shells,
                            g_cache_b,
                            g_state_b,
                            batch_orig,
                            D_T=D_T,
                            X_cli=X_cli_eval,
                            X_cand=X_cand_eval,
                            z_cli=z_cli,
                            z_cand=z_cand,
                            metric=metric,
                            same_space=same_space,
                        )
                        provider.evals += ev
                        for idx in range(len(surv)):
                            tau_eff = (best_delta - tie_tol) if (best_slot >= 0 and best_delta < thresh_eff) else thresh_eff
                            c_loc = int(surv[idx])
                            if lb_batch[slot, c_loc] >= tau_eff:
                                continue
                            val = float(delta_vals[idx])
                            if val < tau_eff:
                                best_delta = val
                                best_slot = slot
                                best_cand = int(batch[c_loc])

            if best_slot >= 0:
                m_out = int(state.medoids[best_slot])
                idx_in_batch = int(np.where(batch == best_cand)[0][0])
                non_medoids[pos + idx_in_batch] = m_out
                d_winner = _fetch_d_winner(best_cand, d_winner_sp)
                _incremental_swap_update(
                    state,
                    provider,
                    best_slot,
                    best_cand,
                    d_winner,
                    non_medoids,
                    X_cli,
                    X_cand,
                    U_cli64,
                    z_cli,
                    U_cand64,
                    z_cand,
                    cand_to_global,
                    D_cc_precomputed,
                )
                non_improving_examined = 0
            else:
                non_improving_examined += len(batch)

            if end == num_non:
                pos = 0
                sweeps += 1
            else:
                pos = end

            if non_improving_examined >= num_non:
                converged = True
                if sweeps == 0:
                    sweeps = 1
                break
            if sweeps >= max_iter:
                break
            if (
                consec_dense_batches >= 6
                and state.use_full_lb
                and not is_bip
                and same_space
                and cand_to_global is None
            ):
                return _batched_faster_pam_loop(
                    provider,
                    state.medoids,
                    weights,
                    b_size=int(b_size),
                    tol=tol,
                    max_iter=max(1, max_iter - sweeps),
                    rng=rng,
                    shuffle_non_medoids=shuffle_non,
                    regime_name=fallback_regime_name or "regime1_trishell_eager_fallback",
                    n1=state.n1,
                    n2=state.n2,
                    d1=state.d1,
                    d2=state.d2,
                )

        _ = avail_ram
        return _finalize_result(provider, state.medoids, weights, sweeps, out_regime, converged)

    # ------------------------------------------------------------------
    # Mode B: Canonical TriShell-FastPAM1 (100% bit-exact FastPAM1 parity)
    # ------------------------------------------------------------------
    converged = False
    n_iter = 0
    b_eval = 64
    avail_ram = _get_avail_ram()

    for _ in range(max_iter):
        thresh = -float(tol) * max(1.0, state.td)
        tie_tol = (min(1e-12, 0.01 * float(tol)) if tol > 0 else 1e-14) * max(1.0, state.td)
        thresh_eff = min(thresh, -tie_tol)
        non_medoids = np.where(~state.is_medoid)[0].astype(np.int64, copy=False)
        n_cand = len(non_medoids)

        best_slot = -1
        best_cand = -1
        best_seq_delta = 0.0
        d_winner_sp = None

        if state.use_full_lb:
            assert state.g_lb_mat is not None and state.h_lb_mat is not None
            assert state.g_cache is not None and state.g_state is not None
            assert state.rho_cand_med is not None
            lb_mat_sweep = simd_kernels.trishell_aggregate_lb_batch(
                state.g_lb_mat, state.h_lb_mat, non_medoids
            )

            fallback_single_pass = False
            if n_cand >= 64:
                cl_sizes = (state.shells["cl_end"] - state.shells["cl_start"]).astype(np.float64)
                n_pos = int(len(state.shells["cl_orig_idx"]))
                est_g_evals = float(np.dot(cl_sizes, np.sum(state.g_state[:, non_medoids] == 0, axis=1)))
                est_h_evals = float(np.dot(cl_sizes, np.sum(lb_mat_sweep < 0.0, axis=1)))
                if n_pos > 0 and (est_g_evals + est_h_evals) > 0.50 * float(n_pos * n_cand):
                    fallback_single_pass = True

            if fallback_single_pass:
                rem_exact = _compute_removal_losses(state.n1, state.d1, state.d2, weights, k_int)
                best_slot, best_cand, best_seq_delta, d_winner_sp = provider.batched_swap_deltas(
                    state.medoids,
                    non_medoids,
                    state.n1,
                    state.d1,
                    state.d2,
                    weights,
                    rem_exact,
                    tie_tol=tie_tol,
                )
            else:
                for slot in range(k_int):
                    lb_slot = lb_mat_sweep[slot]
                    surv = np.where(lb_slot < best_seq_delta - tie_tol)[0]
                    if len(surv) == 0:
                        continue
                    rem_slot = float(state.removal_losses[slot])
                    m_slot = int(state.shells["cl_end"][slot] - state.shells["cl_start"][slot])
                    for s0 in range(0, len(surv), b_eval):
                        b_surv_pos = surv[s0 : s0 + b_eval]
                        b_surv_pos = b_surv_pos[lb_slot[b_surv_pos] < best_seq_delta - tie_tol]
                        if len(b_surv_pos) == 0:
                            continue
                        b_cands = non_medoids[b_surv_pos]
                        lb_chunk = lb_slot[b_surv_pos]

                        if allow_anchor and len(b_cands) >= 64 and m_slot >= 128:
                            g_eff = np.where(
                                state.g_state[:, b_cands] == 1,
                                state.g_cache[:, b_cands],
                                state.g_lb_mat[:, b_cands],
                            )
                            g_other_lb = np.sum(g_eff[:slot], axis=0) + np.sum(g_eff[slot + 1 :], axis=0)
                            surv_mask, lb_tight, _, ev_anc = simd_kernels.trishell_anchor_prune_slot(
                                slot,
                                b_cands,
                                cand_orig_all,
                                lb_chunk,
                                g_other_lb,
                                state.h_lb_mat[slot, b_cands],
                                best_seq_delta - tie_tol,
                                p,
                                eps_scale,
                                rem_slot,
                                state.shells,
                                metric=metric,
                                same_space=same_space,
                                D_T=D_T,
                                X_cli=X_cli_anc,
                                X_cand=X_cand_anc,
                                z_cli=z_cli,
                                z_cand=z_cand,
                                d_dim=d_dim_feat,
                            )
                            provider.evals += ev_anc
                            b_cands = b_cands[surv_mask]
                            lb_chunk = lb_tight[surv_mask]
                            if len(b_cands) == 0:
                                continue

                        # Mode B uses a single uniform deterministic reduction (never switching on anchor_h_cache / chunk size)
                        delta_vals, ev = simd_kernels.trishell_eval_slot_batch(
                            slot,
                            b_cands,
                            state.rho_cand_med,
                            rem_slot,
                            eps_scale,
                            state.shells,
                            state.g_cache,
                            state.g_state,
                            cand_orig_all,
                            D_T=D_T,
                            X_cli=X_cli_eval,
                            X_cand=X_cand_eval,
                            z_cli=z_cli,
                            z_cand=z_cand,
                            metric=metric,
                            same_space=same_space,
                            uniform_batch=True,
                        )
                        provider.evals += ev
                        for idx in range(len(b_cands)):
                            if lb_chunk[idx] >= best_seq_delta - tie_tol:
                                continue
                            val = float(delta_vals[idx])
                            if val < best_seq_delta - tie_tol:
                                best_seq_delta = val
                                best_slot = slot
                                best_cand = int(b_cands[idx])
        else:
            b_tile = min(512, max(64, int(0.05 * avail_ram) // max(1, 24 * k_int)))
            mg_meds = state.medoids if cand_to_global is None else cand_to_global[state.medoids]
            for slot in range(k_int):
                rem_slot = float(state.removal_losses[slot])
                for c0 in range(0, n_cand, b_tile):
                    c1 = min(n_cand, c0 + b_tile)
                    tile_cands = non_medoids[c0:c1]
                    if state.rho_cand_med is not None:
                        r_tile = np.ascontiguousarray(state.rho_cand_med[tile_cands])
                    else:
                        tcg = tile_cands if cand_to_global is None else cand_to_global[tile_cands]
                        if D_cc_precomputed is not None:
                            r_raw = D_cc_precomputed[np.ix_(tile_cands, state.medoids)]
                            r_tile = np.ascontiguousarray(r_raw if p == 1 else np.sqrt(np.maximum(0.0, r_raw)))
                        elif D_T is not None and not is_bip:
                            r_raw = D_T[tcg][:, mg_meds]
                            r_tile = np.ascontiguousarray(r_raw if p == 1 else np.sqrt(np.maximum(0.0, r_raw)))
                        elif provider.is_precomputed:
                            raise ValueError(
                                "Bipartite precomputed TriShell tiled fallback requires D_cc_precomputed"
                            )
                        else:
                            assert X_cand is not None
                            if p == 1:
                                r_tile = _eval_feature_cols_f64(X_cand[tcg], X_cand[mg_meds], metric=metric)
                            elif metric == "sqeuclidean":
                                r_tile = simd_kernels.simd_pairwise_distances(
                                    X_cand[tcg], X_cand[mg_meds], metric="euclidean", dtype=np.float64
                                )
                            else:
                                assert U_cand64 is not None and z_cand is not None
                                r_tile = simd_kernels.cosine_half_chord_pairwise(
                                    X_cand[tcg],
                                    X_cand[mg_meds],
                                    _unit_a=(np.ascontiguousarray(U_cand64[tcg]), np.ascontiguousarray(z_cand[tcg])),
                                    _unit_b=(np.ascontiguousarray(U_cand64[mg_meds]), np.ascontiguousarray(z_cand[mg_meds])),
                                )
                    lb_tile, g_cache_t, g_state_t = simd_kernels.trishell_compute_lb(
                        r_tile, p, eps_scale, state.shells
                    )
                    lb_slot = lb_tile[slot]
                    surv = np.where(lb_slot < best_seq_delta - tie_tol)[0]
                    if len(surv) == 0:
                        continue
                    cand_orig_idx = tile_cands if cand_to_global is None else cand_to_global[tile_cands]
                    for s0 in range(0, len(surv), b_eval):
                        b_surv = surv[s0 : s0 + b_eval]
                        b_surv = b_surv[lb_slot[b_surv] < best_seq_delta - tie_tol]
                        if len(b_surv) == 0:
                            continue
                        delta_vals, ev = simd_kernels.trishell_eval_slot_batch(
                            slot,
                            b_surv,
                            r_tile,
                            rem_slot,
                            eps_scale,
                            state.shells,
                            g_cache_t,
                            g_state_t,
                            cand_orig_idx,
                            D_T=D_T,
                            X_cli=X_cli_eval,
                            X_cand=X_cand_eval,
                            z_cli=z_cli,
                            z_cand=z_cand,
                            metric=metric,
                            same_space=same_space,
                            uniform_batch=True,
                        )
                        provider.evals += ev
                        for idx in range(len(b_surv)):
                            c_idx = int(b_surv[idx])
                            if lb_slot[c_idx] >= best_seq_delta - tie_tol:
                                continue
                            val = float(delta_vals[idx])
                            if val < best_seq_delta - tie_tol:
                                best_seq_delta = val
                                best_slot = slot
                                best_cand = int(tile_cands[c_idx])

        if best_slot < 0 or not (best_seq_delta < thresh_eff):
            converged = True
            break

        d_winner = _fetch_d_winner(best_cand, d_winner_sp)
        next_non = np.where((~state.is_medoid) & (np.arange(n_cand_total) != best_cand))[0].astype(np.int64, copy=False)
        # Include m_out in next_non after updating is_medoid inside _incremental_swap_update
        m_out = int(state.medoids[best_slot])
        if m_out != best_cand:
            next_non = np.append(next_non, np.int64(m_out))
        _incremental_swap_update(
            state,
            provider,
            best_slot,
            best_cand,
            d_winner,
            next_non,
            X_cli,
            X_cand,
            U_cli64,
            z_cli,
            U_cand64,
            z_cand,
            cand_to_global,
            D_cc_precomputed,
        )
        n_iter += 1

    return _finalize_result(provider, state.medoids, weights, n_iter, out_regime, converged)


def _resolve_trishell_routing(
    metric: str,
    certified: bool,
    is_metric: Optional[bool],
    use_trishell: bool,
) -> tuple[bool, int]:
    explicit_opt_out = (is_metric is not None) and (not bool(is_metric))
    if (not use_trishell) or explicit_opt_out:
        return False, 1
    if metric == "precomputed":
        return bool(certified), 1
    if metric in ("euclidean", "manhattan", "chebyshev"):
        return True, 1
    return True, 2


def bipartite_pam(
    X_clients: np.ndarray,
    X_candidates: Optional[np.ndarray],
    k: int,
    metric: str = "euclidean",
    weights: Optional[np.ndarray] = None,
    init: Union[str, np.ndarray, list[int]] = "lab",
    method: str = "fast_pam1",
    batch_size: int = 64,
    tol: float = 1e-9,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    use_trishell: bool = True,
    _same_space_cand_idx: Optional[np.ndarray] = None,
    _D_cc_precomputed: Optional[np.ndarray] = None,
) -> MedoidResult:
    """Solve Bipartite k-Medoids over weighted clients and a separate candidate pool."""
    if metric == "precomputed":
        D_wc = _validate_bipartite_dissimilarity_matrix(X_clients, name="D_wc")
        m_cli, n_cand = D_wc.shape
        D_cc = None
        if _D_cc_precomputed is not None:
            D_cc = validate_dissimilarity_matrix(_D_cc_precomputed, name="D_cc")
            certified = validate_metric_certification("precomputed", is_metric, D=D_cc, spot_check=True)
        else:
            certified = validate_metric_certification("precomputed", is_metric, D=None, spot_check=False)
        X_cli_raw = None
        X_cand_raw = None
    else:
        if metric not in FEATURE_METRICS:
            raise ValueError(f"Unknown metric {metric!r}; expected 'precomputed' or {FEATURE_METRICS}")
        if X_candidates is None:
            raise ValueError("X_candidates must be provided when metric != 'precomputed'")
        certified = validate_metric_certification(metric, is_metric, D=None, spot_check=False)
        X_cli_raw = validate_features(X_clients, name="X_clients", dtype=None)
        X_cand_raw = validate_features(X_candidates, name="X_candidates", dtype=None)
        if X_cli_raw.shape[1] != X_cand_raw.shape[1]:
            raise ValueError(
                f"Feature dimension mismatch: X_clients has {X_cli_raw.shape[1]}, X_candidates has {X_cand_raw.shape[1]}"
            )
        m_cli = X_cli_raw.shape[0]
        n_cand = X_cand_raw.shape[0]
        D_wc = None
        D_cc = None

    k_int = validate_k(k, n_cand)
    w = validate_weights(weights, m_cli)
    rng = validate_rng(random_state)
    meth = method.lower()

    # Deduplicate clients only (do NOT short-circuit u <= k to TD=0 because clients need not be in X_candidates)
    if X_cli_raw is not None and not isinstance(init, (np.ndarray, list, tuple)):
        X_u, w_u, _, inverse = deduplicate_weighted_rows(X_cli_raw, w)
        if X_u.shape[0] < m_cli:
            sub_res = bipartite_pam(
                X_u,
                X_cand_raw,
                k=k_int,
                metric=metric,
                weights=w_u,
                init=init,
                method=method,
                batch_size=batch_size,
                tol=tol,
                max_iter=max_iter,
                random_state=rng,
                device=device,
                is_metric=is_metric,
                use_trishell=use_trishell,
                _same_space_cand_idx=None,
                _D_cc_precomputed=D_cc,
            )
            return MedoidResult(
                medoid_indices=sub_res.medoid_indices,
                labels=sub_res.labels[inverse].astype(np.int64, copy=False),
                total_deviation=float(sub_res.total_deviation),
                n_iter=int(sub_res.n_iter),
                n_distance_evals=int(sub_res.n_distance_evals),
                regime_used=sub_res.regime_used,
                converged=bool(sub_res.converged),
            )

    allow_ts_bip, p_bip = _resolve_trishell_routing(metric, certified, is_metric, use_trishell)
    if metric == "precomputed" and D_cc is None:
        allow_ts_bip = False

    bip_dtype: Optional[np.dtype] = None
    if X_cli_raw is not None and X_cand_raw is not None:
        dev_bip = resolve_device(device, metric, m_cli, n_cand, X_cli_raw.shape[1], resident=False)
        if allow_ts_bip or (meth in ("fast_pam1", "trishell", "trishell_fast_pam1") and dev_bip == "cpu"):
            if X_cli_raw.dtype == np.dtype(np.float32):
                X_cli_raw = np.ascontiguousarray(X_cli_raw, dtype=np.float64)
            if X_cand_raw.dtype == np.dtype(np.float32):
                X_cand_raw = np.ascontiguousarray(X_cand_raw, dtype=np.float64)
            if allow_ts_bip and dev_bip == "cuda":
                bip_dtype = np.dtype(np.float64)

    if D_wc is not None:
        provider: Union[_BipartitePrecomputedProvider, _BipartiteFeatureProvider] = _BipartitePrecomputedProvider(
            D_wc, is_metric=is_metric, certified=certified
        )
    else:
        assert X_cli_raw is not None and X_cand_raw is not None
        provider = _BipartiteFeatureProvider(
            X_cli_raw,
            X_cand_raw,
            metric=metric,
            device=device,
            dtype=bip_dtype,
            is_metric=is_metric,
            certified=certified,
        )

    r0 = _solve_regime0(provider, k_int, w)
    if r0 is not None:
        return r0

    medoids = _bipartite_init(init, provider, k_int, w, rng)

    if meth in ("faster_pam", "batched_faster_pam"):
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)):
            raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
        b_size = int(batch_size)
        if b_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {b_size}")

        regime = "regime1_batched_faster_pam" if b_size > 1 else "regime1_faster_pam"
        shuffle_non = isinstance(init, str) and init.lower() != "build"
        if allow_ts_bip and 2 <= k_int <= n_cand - 2:
            same_sp = _same_space_cand_idx is not None
            x_cand_for_core = X_cli_raw if same_sp else X_cand_raw
            return _trishell_pam_core(
                provider,
                medoids,
                w,
                p=p_bip,
                metric=metric,
                tol=tol,
                max_iter=max_iter,
                X_cli=X_cli_raw,
                X_cand=x_cand_for_core,
                same_space=same_sp,
                cand_to_global=_same_space_cand_idx,
                D_cc_precomputed=D_cc,
                eager_fallback=True,
                rng=rng,
                b_size=b_size,
                shuffle_non_medoids=shuffle_non,
                regime_name=regime,
                fallback_regime_name=regime,
            )

        is_medoid = np.zeros(n_cand, dtype=bool)
        is_medoid[medoids] = True
        n1, n2, d1, d2 = provider.nearest_two(medoids)
        td = float(np.sum(w * d1))
        removal_losses = _compute_removal_losses(n1, d1, d2, w, k_int)

        non_medoids = np.where(~is_medoid)[0].astype(np.int64, copy=False)
        num_non = len(non_medoids)
        if shuffle_non:
            rng.shuffle(non_medoids)

        pos = 0
        non_improving_examined = 0
        sweeps = 0
        converged = False
        max_batches = max(1, max_iter) * max(1, math.ceil(num_non / min(b_size, num_non)))

        for _ in range(max_batches):
            end = min(num_non, pos + b_size)
            batch = non_medoids[pos:end]
            thresh = -float(tol) * max(1.0, td)
            tie_tol = (min(1e-12, 0.01 * float(tol)) if tol > 0 else 1e-14) * max(1.0, td)

            best_slot, best_cand, best_delta, d_winner = provider.batched_swap_deltas(
                medoids, batch, n1, d1, d2, w, removal_losses, tie_tol=tie_tol
            )
            if best_slot >= 0 and best_delta < thresh:
                m_out = int(medoids[best_slot])
                idx_in_batch = int(np.where(batch == best_cand)[0][0])
                non_medoids[pos + idx_in_batch] = m_out
                medoids[best_slot] = best_cand
                is_medoid[m_out] = False
                is_medoid[best_cand] = True
                _refresh_nearest_two_after_swap(provider, medoids, best_slot, d_winner, n1, n2, d1, d2)
                td = float(np.sum(w * d1))
                removal_losses = _compute_removal_losses(n1, d1, d2, w, k_int)
                non_improving_examined = 0
            else:
                non_improving_examined += len(batch)

            if end == num_non:
                pos = 0
                sweeps += 1
            else:
                pos = end

            if non_improving_examined >= num_non:
                converged = True
                if sweeps == 0:
                    sweeps = 1
                break
            if sweeps >= max_iter:
                break

        return _finalize_result(provider, medoids, w, sweeps, regime, converged)

    if meth == "classic_pam":
        is_medoid = np.zeros(n_cand, dtype=bool)
        is_medoid[medoids] = True
        n1, n2, d1, d2 = provider.nearest_two(medoids)
        td = float(np.sum(w * d1))
        converged = False
        n_iter = 0
        for _ in range(max_iter):
            thresh = -float(tol) * max(1.0, td)
            tie_tol = (min(1e-12, 0.01 * float(tol)) if tol > 0 else 1e-14) * max(1.0, td)
            non_medoids = np.where(~is_medoid)[0].astype(np.int64, copy=False)
            d_cands_T = (
                provider.cols_T(non_medoids)
                if provider.is_precomputed
                else np.ascontiguousarray(provider.cols(non_medoids).T)
            )
            delta_td_T = np.empty((len(non_medoids), k_int), dtype=np.float64)
            simd_kernels.classic_pam_swap_deltas(d_cands_T, n1, d1, d2, w, delta_td_T)
            best_slot, best_cand, best_delta, best_j = simd_kernels.select_best_swap_sequential(
                delta_td_T, non_medoids, tie_tol=tie_tol
            )
            if best_slot < 0 or not (best_delta < thresh):
                converged = True
                break
            m_out = int(medoids[best_slot])
            medoids[best_slot] = best_cand
            is_medoid[m_out] = False
            is_medoid[best_cand] = True
            _refresh_nearest_two_after_swap(
                provider, medoids, best_slot, d_cands_T[best_j].copy(), n1, n2, d1, d2
            )
            td = float(np.sum(w * d1))
            n_iter += 1
        return _finalize_result(provider, medoids, w, n_iter, "regime1_classic_pam", converged)

    if meth not in ("fast_pam1", "trishell", "trishell_fast_pam1"):
        raise ValueError(
            f"Unknown bipartite method {method!r}; expected 'fast_pam1', 'trishell_fast_pam1', 'faster_pam', or 'classic_pam'"
        )

    allow_trishell, p = _resolve_trishell_routing(metric, certified, is_metric, use_trishell)
    if metric == "precomputed" and D_cc is None:
        allow_trishell = False

    if allow_trishell:
        same_sp = _same_space_cand_idx is not None
        x_cand_for_core = X_cli_raw if same_sp else X_cand_raw
        return _trishell_pam_core(
            provider,
            medoids,
            w,
            p=p,
            metric=metric,
            tol=tol,
            max_iter=max_iter,
            X_cli=X_cli_raw,
            X_cand=x_cand_for_core,
            same_space=same_sp,
            cand_to_global=_same_space_cand_idx,
            D_cc_precomputed=D_cc,
        )

    is_medoid = np.zeros(n_cand, dtype=bool)
    is_medoid[medoids] = True
    n1, n2, d1, d2 = provider.nearest_two(medoids)
    td = float(np.sum(w * d1))
    converged = False
    n_iter = 0
    for _ in range(max_iter):
        thresh = -float(tol) * max(1.0, td)
        tie_tol = (min(1e-12, 0.01 * float(tol)) if tol > 0 else 1e-14) * max(1.0, td)
        non_medoids = np.where(~is_medoid)[0].astype(np.int64, copy=False)
        removal_losses = _compute_removal_losses(n1, d1, d2, w, k_int)
        best_slot, best_cand, best_delta, d_winner = provider.batched_swap_deltas(
            medoids, non_medoids, n1, d1, d2, w, removal_losses, tie_tol=tie_tol
        )
        if best_slot < 0 or not (best_delta < thresh):
            converged = True
            break
        m_out = int(medoids[best_slot])
        medoids[best_slot] = best_cand
        is_medoid[m_out] = False
        is_medoid[best_cand] = True
        _refresh_nearest_two_after_swap(provider, medoids, best_slot, d_winner, n1, n2, d1, d2)
        td = float(np.sum(w * d1))
        n_iter += 1
    return _finalize_result(provider, medoids, w, n_iter, "regime1_fast_pam1", converged)


def _handle_1d_candidates_subset(
    D_or_X: np.ndarray,
    cand_arr: np.ndarray,
    k: int,
    metric: str,
    weights: Optional[np.ndarray],
    init: Union[str, np.ndarray, list[int]],
    method: str,
    batch_size: int,
    tol: float,
    max_iter: int,
    random_state: Optional[Union[int, np.random.Generator]],
    device: str,
    is_metric: Optional[bool],
    use_trishell: bool,
) -> MedoidResult:
    if cand_arr.ndim != 1 or not np.issubdtype(cand_arr.dtype, np.integer):
        raise ValueError("1D candidates must be an integer index array")
    cand_idx = np.ascontiguousarray(cand_arr, dtype=np.int64)
    if metric == "precomputed":
        D = validate_dissimilarity_matrix(D_or_X, name="D")
        validate_metric_certification("precomputed", is_metric, D=D, spot_check=True)
        n = D.shape[0]
        if np.any((cand_idx < 0) | (cand_idx >= n)) or len(np.unique(cand_idx)) != len(cand_idx):
            raise ValueError("candidates must contain unique indices in [0, n)")
        D_wc = D[:, cand_idx]
        D_cc = D[np.ix_(cand_idx, cand_idx)]
        cli_in = D_wc
        cand_in = None
    else:
        X = validate_features(D_or_X, name="X", dtype=None)
        n = X.shape[0]
        if np.any((cand_idx < 0) | (cand_idx >= n)) or len(np.unique(cand_idx)) != len(cand_idx):
            raise ValueError("candidates must contain unique indices in [0, n)")
        cli_in = X
        cand_in = X[cand_idx]
        D_cc = None

    init_mapped = init
    if not isinstance(init, str):
        arr = np.asarray(init)
        if arr.ndim == 1 and len(arr) == k and np.issubdtype(arr.dtype, np.integer):
            # Map global indices in cand_idx to local [0, len(cand_idx))
            pos_map = {int(g): i for i, g in enumerate(cand_idx)}
            try:
                init_mapped = np.array([pos_map[int(v)] for v in arr], dtype=np.int64)
            except KeyError as exc:
                raise ValueError("Explicit init indices must be in candidates") from exc

    sub_res = bipartite_pam(
        cli_in,
        cand_in,
        k=k,
        metric=metric,
        weights=weights,
        init=init_mapped,
        method=method,
        batch_size=batch_size,
        tol=tol,
        max_iter=max_iter,
        random_state=random_state,
        device=device,
        is_metric=is_metric,
        use_trishell=use_trishell,
        _same_space_cand_idx=cand_idx if metric != "precomputed" else None,
        _D_cc_precomputed=D_cc,
    )
    orig_meds = cand_idx[sub_res.medoid_indices]
    order = np.argsort(orig_meds)
    meds_sorted = orig_meds[order].astype(np.int64, copy=False)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(meds_sorted), dtype=order.dtype)
    labels_mapped = inv_order[sub_res.labels].astype(np.int64, copy=False)
    return MedoidResult(
        medoid_indices=meds_sorted,
        labels=labels_mapped,
        total_deviation=float(sub_res.total_deviation),
        n_iter=int(sub_res.n_iter),
        n_distance_evals=int(sub_res.n_distance_evals),
        regime_used=sub_res.regime_used,
        converged=bool(sub_res.converged),
    )


def fast_pam1(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    init: Union[str, np.ndarray, list[int]] = "lab",
    weights: Optional[np.ndarray] = None,
    tol: float = 1e-9,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    matrix_free: bool = False,
    use_trishell: bool = True,
    candidates: Optional[np.ndarray] = None,
    eager_fallback: bool = False,
) -> MedoidResult:
    """FastPAM1 / TriShell-FastPAM: O(n^2) / sub-quadratic steepest-descent PAM with bit-exact parity."""
    if candidates is not None:
        cand_arr = np.asarray(candidates)
        if cand_arr.ndim == 2:
            return bipartite_pam(
                D_or_X,
                cand_arr,
                k=k,
                metric=metric,
                weights=weights,
                init=init,
                method="fast_pam1",
                tol=tol,
                max_iter=max_iter,
                random_state=random_state,
                device=device,
                is_metric=is_metric,
                use_trishell=use_trishell,
            )
        if cand_arr.ndim == 1:
            return _handle_1d_candidates_subset(
                D_or_X,
                cand_arr,
                k=k,
                metric=metric,
                weights=weights,
                init=init,
                method="fast_pam1",
                batch_size=64,
                tol=tol,
                max_iter=max_iter,
                random_state=random_state,
                device=device,
                is_metric=is_metric,
                use_trishell=use_trishell,
            )
        raise ValueError(f"candidates must be 1D or 2D array, got shape {cand_arr.shape}")

    if metric == "precomputed":
        D = validate_dissimilarity_matrix(D_or_X, name="D")
        certified = validate_metric_certification("precomputed", is_metric, D=D, spot_check=True)
        n = D.shape[0]
        X_raw = None
    else:
        if metric not in FEATURE_METRICS:
            raise ValueError(f"Unknown metric {metric!r}; expected 'precomputed' or {FEATURE_METRICS}")
        certified = validate_metric_certification(metric, is_metric, D=None, spot_check=False)
        X_raw = validate_features(D_or_X, name="X", dtype=None)
        n = X_raw.shape[0]

    k_int = validate_k(k, n)
    w = validate_weights(weights, n)
    rng = validate_rng(random_state)

    allow_trishell, p = _resolve_trishell_routing(metric, certified, is_metric, use_trishell)

    if X_raw is not None and not isinstance(init, (np.ndarray, list, tuple)):
        X_u, w_u, first_idx, inverse = deduplicate_weighted_rows(X_raw, w)
        u = X_u.shape[0]
        if u <= k_int:
            chosen = np.zeros(n, dtype=bool)
            chosen[first_idx] = True
            med_list = first_idx.tolist()
            if u < k_int:
                rem = np.where(~chosen)[0][: k_int - u].tolist()
                med_list.extend(rem)
            medoids = np.sort(np.array(med_list, dtype=np.int64))
            slot_of_unique = np.searchsorted(medoids, first_idx)
            labels = slot_of_unique[inverse].astype(np.int64, copy=False)
            return MedoidResult(
                medoid_indices=medoids,
                labels=labels,
                total_deviation=0.0,
                n_iter=0,
                n_distance_evals=0,
                regime_used="regime0_duplicates",
                converged=True,
            )
        if u < n:
            sub_res = fast_pam1(
                X_u,
                k=k_int,
                metric=metric,
                init=init,
                weights=w_u,
                tol=tol,
                max_iter=max_iter,
                random_state=rng,
                device=device,
                is_metric=is_metric,
                matrix_free=matrix_free,
                use_trishell=use_trishell,
                eager_fallback=eager_fallback,
            )
            medoids_orig = first_idx[sub_res.medoid_indices]
            order = np.argsort(medoids_orig)
            medoids_sorted = medoids_orig[order].astype(np.int64, copy=False)
            inv_order = np.empty_like(order)
            inv_order[order] = np.arange(k_int, dtype=order.dtype)
            labels_orig = inv_order[sub_res.labels[inverse]].astype(np.int64, copy=False)
            return MedoidResult(
                medoid_indices=medoids_sorted,
                labels=labels_orig,
                total_deviation=float(sub_res.total_deviation),
                n_iter=int(sub_res.n_iter),
                n_distance_evals=int(sub_res.n_distance_evals),
                regime_used=sub_res.regime_used,
                converged=bool(sub_res.converged),
            )

    use_mf = bool(matrix_free)
    fp_dtype: Optional[np.dtype] = None
    if X_raw is not None:
        dev_chk = resolve_device(device, metric, n, n, X_raw.shape[1], resident=True)
        if allow_trishell and not use_mf and dev_chk == "cpu" and n > 1024:
            use_mf = True
        if dev_chk == "cpu" or allow_trishell:
            if X_raw.dtype == np.dtype(np.float32):
                X_raw = np.ascontiguousarray(X_raw, dtype=np.float64)
            if allow_trishell and dev_chk == "cuda":
                fp_dtype = np.dtype(np.float64)

    provider, _, _ = _build_provider(
        D_or_X if X_raw is None else X_raw,
        metric=metric,
        device=device,
        is_metric=is_metric,
        matrix_free=use_mf,
        dtype=fp_dtype,
    )

    r0 = _solve_regime0(provider, k_int, w)
    if r0 is not None:
        return r0

    medoids = _resolve_init(init, provider, D_or_X if X_raw is None else X_raw, k_int, metric, w, rng, device)

    if allow_trishell:
        return _trishell_pam_core(
            provider,
            medoids,
            w,
            p=p,
            metric=metric,
            tol=tol,
            max_iter=max_iter,
            X_cli=X_raw,
            X_cand=X_raw,
            same_space=True,
            eager_fallback=eager_fallback,
            rng=rng,
            b_size=64,
            shuffle_non_medoids=(isinstance(init, str) and init.lower() != "build"),
            regime_name="regime1_trishell_fast_pam1",
            fallback_regime_name="regime1_trishell_eager_fallback",
        )

    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[medoids] = True

    n1, n2, d1, d2 = provider.nearest_two(medoids)
    td = float(np.sum(w * d1))
    converged = False
    n_iter = 0

    for _ in range(max_iter):
        thresh = -float(tol) * max(1.0, td)
        tie_tol = (min(1e-12, 0.01 * float(tol)) if tol > 0 else 1e-14) * max(1.0, td)
        non_medoids = np.where(~is_medoid)[0].astype(np.int64, copy=False)
        removal_losses = _compute_removal_losses(n1, d1, d2, w, k_int)

        best_slot, best_cand, best_delta, d_winner = provider.batched_swap_deltas(
            medoids, non_medoids, n1, d1, d2, w, removal_losses, tie_tol=tie_tol
        )

        if best_slot < 0 or not (best_delta < thresh):
            converged = True
            break

        m_out = int(medoids[best_slot])
        medoids[best_slot] = best_cand
        is_medoid[m_out] = False
        is_medoid[best_cand] = True
        _refresh_nearest_two_after_swap(provider, medoids, best_slot, d_winner, n1, n2, d1, d2)
        td = float(np.sum(w * d1))
        n_iter += 1

    return _finalize_result(provider, medoids, w, n_iter, "regime1_fast_pam1", converged)


def trishell_fast_pam1(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    init: Union[str, np.ndarray, list[int]] = "lab",
    weights: Optional[np.ndarray] = None,
    tol: float = 1e-9,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    matrix_free: bool = False,
    candidates: Optional[np.ndarray] = None,
    eager_fallback: bool = False,
) -> MedoidResult:
    """TriShell-FastPAM: exact metric-lifted shell-envelope PAM with bit-exact FastPAM1 parity."""
    return fast_pam1(
        D_or_X,
        k=k,
        metric=metric,
        init=init,
        weights=weights,
        tol=tol,
        max_iter=max_iter,
        random_state=random_state,
        device=device,
        is_metric=is_metric,
        matrix_free=matrix_free,
        use_trishell=True,
        candidates=candidates,
        eager_fallback=eager_fallback,
    )


def batched_faster_pam(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    init: Union[str, np.ndarray, list[int]] = "lab",
    weights: Optional[np.ndarray] = None,
    batch_size: int = 64,
    tol: float = 1e-9,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    matrix_free: bool = False,
    candidates: Optional[np.ndarray] = None,
) -> MedoidResult:
    """Batched-FasterPAM: conflict-free mini-batch eager PAM with full-sweep 1-swap certificate."""
    if candidates is not None:
        cand_arr = np.asarray(candidates)
        if cand_arr.ndim == 2:
            return bipartite_pam(
                D_or_X,
                cand_arr,
                k=k,
                metric=metric,
                weights=weights,
                init=init,
                method="batched_faster_pam",
                batch_size=batch_size,
                tol=tol,
                max_iter=max_iter,
                random_state=random_state,
                device=device,
                is_metric=is_metric,
            )
        if cand_arr.ndim == 1:
            return _handle_1d_candidates_subset(
                D_or_X,
                cand_arr,
                k=k,
                metric=metric,
                weights=weights,
                init=init,
                method="batched_faster_pam",
                batch_size=batch_size,
                tol=tol,
                max_iter=max_iter,
                random_state=random_state,
                device=device,
                is_metric=is_metric,
                use_trishell=True,
            )
        raise ValueError(f"candidates must be 1D or 2D array, got shape {cand_arr.shape}")

    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)):
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
    b_size = int(batch_size)
    if b_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {b_size}")

    # Validate inputs first
    if metric == "precomputed":
        D = validate_dissimilarity_matrix(D_or_X, name="D")
        certified = validate_metric_certification("precomputed", is_metric, D=D, spot_check=True)
        n = D.shape[0]
        X_raw = None
    else:
        if metric not in FEATURE_METRICS:
            raise ValueError(f"Unknown metric {metric!r}; expected 'precomputed' or {FEATURE_METRICS}")
        certified = validate_metric_certification(metric, is_metric, D=None, spot_check=False)
        X_raw = validate_features(D_or_X, name="X", dtype=None)
        n = X_raw.shape[0]

    k_int = validate_k(k, n)
    w = validate_weights(weights, n)
    rng = validate_rng(random_state)
    allow_trishell, p = _resolve_trishell_routing(metric, certified, is_metric, use_trishell=True)

    # Deduplicate identical feature rows if u < n
    if X_raw is not None and not isinstance(init, (np.ndarray, list, tuple)):
        X_u, w_u, first_idx, inverse = deduplicate_weighted_rows(X_raw, w)
        u = X_u.shape[0]
        if u <= k_int:
            chosen = np.zeros(n, dtype=bool)
            chosen[first_idx] = True
            med_list = first_idx.tolist()
            if u < k_int:
                rem = np.where(~chosen)[0][: k_int - u].tolist()
                med_list.extend(rem)
            medoids = np.sort(np.array(med_list, dtype=np.int64))
            # Map each point to its matching representative medoid slot
            slot_of_unique = np.searchsorted(medoids, first_idx)
            labels = slot_of_unique[inverse].astype(np.int64, copy=False)
            return MedoidResult(
                medoid_indices=medoids,
                labels=labels,
                total_deviation=0.0,
                n_iter=0,
                n_distance_evals=0,
                regime_used="regime0_duplicates",
                converged=True,
            )
        if u < n:
            sub_res = batched_faster_pam(
                X_u,
                k=k_int,
                metric=metric,
                init=init,
                weights=w_u,
                batch_size=b_size,
                tol=tol,
                max_iter=max_iter,
                random_state=rng,
                device=device,
                is_metric=is_metric,
                matrix_free=matrix_free,
            )
            medoids_orig = first_idx[sub_res.medoid_indices]
            order = np.argsort(medoids_orig)
            medoids_sorted = medoids_orig[order].astype(np.int64, copy=False)
            inv_order = np.empty_like(order)
            inv_order[order] = np.arange(k_int, dtype=order.dtype)
            labels_orig = inv_order[sub_res.labels[inverse]].astype(np.int64, copy=False)
            return MedoidResult(
                medoid_indices=medoids_sorted,
                labels=labels_orig,
                total_deviation=float(sub_res.total_deviation),
                n_iter=int(sub_res.n_iter),
                n_distance_evals=int(sub_res.n_distance_evals),
                regime_used=sub_res.regime_used,
                converged=bool(sub_res.converged),
            )

    use_mf = bool(matrix_free)
    fp_dtype: Optional[np.dtype] = None
    if X_raw is not None:
        dev_chk = resolve_device(device, metric, n, n, X_raw.shape[1], resident=True)
        if allow_trishell:
            if not use_mf and dev_chk == "cpu" and n > 1024:
                use_mf = True
            if X_raw.dtype == np.dtype(np.float32):
                X_raw = np.ascontiguousarray(X_raw, dtype=np.float64)
            if dev_chk == "cuda":
                fp_dtype = np.dtype(np.float64)

    provider, _, _ = _build_provider(
        D_or_X if X_raw is None else X_raw,
        metric=metric,
        device=device,
        is_metric=is_metric,
        matrix_free=use_mf,
        dtype=fp_dtype,
    )

    r0 = _solve_regime0(provider, k_int, w)
    if r0 is not None:
        return r0

    medoids = _resolve_init(init, provider, D_or_X if X_raw is None else X_raw, k_int, metric, w, rng, device)
    shuffle_non = isinstance(init, str) and init.lower() != "build"
    regime = "regime1_batched_faster_pam" if b_size > 1 else "regime1_faster_pam"
    if allow_trishell:
        return _trishell_pam_core(
            provider,
            medoids,
            w,
            p=p,
            metric=metric,
            tol=tol,
            max_iter=max_iter,
            X_cli=X_raw,
            X_cand=X_raw,
            same_space=True,
            eager_fallback=True,
            rng=rng,
            b_size=b_size,
            shuffle_non_medoids=shuffle_non,
            regime_name=regime,
            fallback_regime_name=regime,
        )
    return _batched_faster_pam_loop(
        provider,
        medoids,
        w,
        b_size=b_size,
        tol=tol,
        max_iter=max_iter,
        rng=rng,
        shuffle_non_medoids=shuffle_non,
        regime_name=regime,
    )


def faster_pam_small_cpu(
    D_or_X: np.ndarray,
    k: int,
    metric: str,
    weights: np.ndarray,
    rng: np.random.Generator,
    tol: float,
    max_iter: int,
    explicit_a3: bool,
) -> MedoidResult:
    """Compiled Numba FasterPAM fast-path on CPU for small n (n <= 1024)."""
    w64 = np.ascontiguousarray(weights, dtype=np.float64)
    if metric == "precomputed":
        D = np.ascontiguousarray(D_or_X, dtype=np.float64)
        n = D.shape[0]
        D_T = np.ascontiguousarray(D.T, dtype=np.float64)
        base_evals = 0
    else:
        D_T = compute_small_pairwise_f64(D_or_X, metric)
        n = D_T.shape[0]
        base_evals = n * n

    if explicit_a3:
        init_b = simd_kernels.build_init_precomputed_numba(D_T, w64, k)
        meds, labels, td, n_iter, ev, conv = simd_kernels.batched_faster_pam_precomputed_numba(
            D_T, init_b, w64, 64, max_iter, tol
        )
        total_evals = base_evals + k * n * n + int(ev)
    else:
        seed_u64 = int(rng.integers(1, (1 << 63) - 1))
        init_d1 = simd_kernels.d1_seeding_precomputed_numba(D_T, w64, k, seed_u64, 8)
        meds, labels, td, n_iter, ev, conv = simd_kernels.faster_pam_precomputed_numba(
            D_T, init_d1, w64, max_iter, tol
        )
        total_evals = base_evals + 8 * k * n + int(ev)

    return MedoidResult(
        medoid_indices=meds.astype(np.int64, copy=False),
        labels=labels.astype(np.int64, copy=False),
        total_deviation=float(td),
        n_iter=int(n_iter),
        n_distance_evals=int(total_evals),
        regime_used="regime1_faster_pam_fast",
        converged=bool(conv),
    )


def faster_pam(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    init: Union[str, np.ndarray, list[int]] = "lab",
    weights: Optional[np.ndarray] = None,
    batch_size: int = 64,
    tol: float = 1e-9,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    matrix_free: bool = False,
    candidates: Optional[np.ndarray] = None,
) -> MedoidResult:
    """FasterPAM entry point delegating to `batched_faster_pam` with `batch_size=64`."""
    return batched_faster_pam(
        D_or_X,
        k=k,
        metric=metric,
        init=init,
        weights=weights,
        batch_size=batch_size,
        tol=tol,
        max_iter=max_iter,
        random_state=random_state,
        device=device,
        is_metric=is_metric,
        matrix_free=matrix_free,
        candidates=candidates,
    )


def park_jun(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    weights: Optional[np.ndarray] = None,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    matrix_free: bool = False,
) -> MedoidResult:
    """Park & Jun (2009) weighted row-normalized initialization + alternating cluster 1-medoid updates."""
    _ = random_state  # Deterministic algorithm; kept for unified API signature
    provider, _, n = _build_provider(
        D_or_X, metric=metric, device=device, is_metric=is_metric, matrix_free=matrix_free
    )
    k_int = validate_k(k, n)
    w = validate_weights(weights, n)

    r0 = _solve_regime0(provider, k_int, w)
    if r0 is not None:
        return r0

    # Park & Jun v_i = sum_o (w_o * D[o, i]) / sum_l D[o, l]
    row_sums = provider.row_sums()
    w_eff = np.where(row_sums > 0.0, w / np.where(row_sums > 0.0, row_sums, 1.0), 0.0)
    v = provider.one_medoid_costs(w_eff)
    medoids = np.argsort(v, kind="mergesort")[:k_int].astype(np.int64, copy=False)

    converged = False
    n_iter = 0
    for _ in range(max_iter):
        labels, _, _, _ = provider.nearest_two(medoids)
        new_medoids = medoids.copy()
        for slot in range(k_int):
            members = np.where(labels == slot)[0].astype(np.int64, copy=False)
            if len(members) <= 1:
                continue
            sub_D = provider.submatrix(members)
            w_m = w[members]
            costs_m = w_m @ sub_D
            best_local = int(np.argmin(costs_m))
            new_medoids[slot] = int(members[best_local])

        n_iter += 1
        if np.array_equal(np.sort(new_medoids), np.sort(medoids)):
            medoids = new_medoids
            converged = True
            break
        medoids = new_medoids

    return _finalize_result(provider, medoids, w, n_iter, "baseline_park_jun", converged)


__all__ = [
    "build_init",
    "lab_init",
    "classic_pam",
    "fast_pam1",
    "trishell_fast_pam1",
    "bipartite_pam",
    "batched_faster_pam",
    "faster_pam",
    "faster_pam_small_cpu",
    "park_jun",
]
