# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Matrix-free mean-centered tiled GEMM backend (CPU BLAS & PyTorch CUDA) and fused tile epilogues."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Union

import numpy as np

from fastmedoid._v2_legacy.backends import simd_kernels
from fastmedoid._v2_legacy.backends.simd_kernels import _prepare_cosine_unit
from fastmedoid._v2_legacy.metrics import FEATURE_METRICS, validate_features

try:
    import numba as nb

    _HAS_NUMBA_LOCAL = True
except ImportError:  # pragma: no cover
    nb = None
    _HAS_NUMBA_LOCAL = False

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None
    _HAS_TORCH = False

_VALID_DEVICES = ("auto", "cpu", "cuda")
_CUDA_CROSSOVER_OPS = 4_000_000
_CUDA_RESIDENT_OPS = 2_000_000
_METRIC_CODES_LOCAL = {
    "manhattan": 0,
    "chebyshev": 1,
    "euclidean": 2,
    "sqeuclidean": 3,
    "cosine": 4,
}


def _use_numba() -> bool:
    return bool(_HAS_NUMBA_LOCAL and simd_kernels._HAS_NUMBA)


def cuda_is_available() -> bool:
    """Return True iff PyTorch with an active CUDA device is available."""
    return bool(_HAS_TORCH and torch.cuda.is_available())


def resolve_device(
    device: str,
    metric: str,
    n_a: int,
    n_b: int,
    d: int,
    resident: bool = False,
) -> str:
    """Resolve compute device (`'cpu'` or `'cuda'`) from user preference and workload size."""
    if not isinstance(device, str) or device not in _VALID_DEVICES:
        raise ValueError(f"Unsupported device {device!r}; expected one of {_VALID_DEVICES}")
    if metric not in FEATURE_METRICS:
        raise ValueError(f"Unsupported feature metric {metric!r}; expected one of {FEATURE_METRICS}")

    if metric in ("manhattan", "chebyshev"):
        return "cpu"

    if device == "cpu":
        return "cpu"
    if device == "cuda":
        if not cuda_is_available():
            raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False")
        return "cuda"

    # device == "auto"
    if cuda_is_available():
        threshold = _CUDA_RESIDENT_OPS if resident else _CUDA_CROSSOVER_OPS
        if int(n_a) * int(n_b) * int(d) >= threshold:
            return "cuda"
    return "cpu"


def _cancellation_threshold(d: int, work_dtype: np.dtype) -> float:
    """Return Higham pairwise cancellation-certification threshold K_w(d)."""
    dt = np.dtype(work_dtype)
    if dt == np.dtype(np.float32):
        u = float(np.finfo(np.float32).eps) * 0.5
        return min(0.25, max(0.05, (2 * d + 8) * u / 1e-4))
    u = float(np.finfo(np.float64).eps) * 0.5
    return min(0.25, max(1e-3, (2 * d + 8) * u / 1e-11))


def _cuda_cdist_chunked(
    Xraw_r_t: "torch.Tensor",
    Xraw_c_t: "torch.Tensor",
    is_euclid: bool,
) -> "torch.Tensor":
    """Row-chunked float64 `torch.cdist` avoiding mm-based Euclidean cancellation."""
    m = Xraw_r_t.shape[0]
    b = Xraw_c_t.shape[0]
    d = Xraw_r_t.shape[1]
    m_cd = max(1, min(m, (32 * 1024 * 1024) // (8 * max(1, max(b, d)))))
    if m_cd >= m:
        d_rep = torch.cdist(
            Xraw_r_t, Xraw_c_t, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
        )
        return d_rep if is_euclid else d_rep * d_rep
    out_t = torch.empty((m, b), dtype=torch.float64, device="cuda")
    for r0 in range(0, m, m_cd):
        r1 = min(m, r0 + m_cd)
        d_sub = torch.cdist(
            Xraw_r_t[r0:r1], Xraw_c_t, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
        )
        out_t[r0:r1] = d_sub if is_euclid else d_sub * d_sub
    return out_t


def _l2_gemm_tile_cuda(
    Xr_t: "torch.Tensor",
    Xc_t: "torch.Tensor",
    sr_t: "torch.Tensor",
    sc_t: "torch.Tensor",
    get_raw_rc,
    metric: str,
    d: int,
    work_dtype: np.dtype,
    out_dtype: np.dtype,
    repair_enabled: bool,
    self_mask_t: Optional["torch.Tensor"] = None,
) -> "torch.Tensor":
    """Evaluate an L2 GEMM tile on CUDA with runtime cancellation certification and float64 repair."""
    G_t = Xr_t @ Xc_t.T
    sum_s_t = sr_t[:, None] + sc_t[None, :]
    d2_t = torch.clamp(sum_s_t - 2.0 * G_t, min=0.0)
    is_euclid = metric == "euclidean"
    t_out = torch.float64 if np.dtype(out_dtype) == np.dtype(np.float64) else torch.float32

    if repair_enabled:
        thr = _cancellation_threshold(d, work_dtype)
        flag_t = (~torch.isfinite(d2_t)) | (~torch.isfinite(sum_s_t)) | (d2_t <= (thr * sum_s_t))
        if self_mask_t is not None:
            flag_t &= ~self_mask_t
        if bool(torch.any(flag_t).item()):
            Xraw_r_t, Xraw_c_t = get_raw_rc()
            n_flagged = int(torch.count_nonzero(flag_t).item())
            if n_flagged * d > 64 * flag_t.numel():
                d_rep = _cuda_cdist_chunked(Xraw_r_t, Xraw_c_t, is_euclid=is_euclid)
                if self_mask_t is not None:
                    d_rep = d_rep.masked_fill(self_mask_t, 0.0)
                return d_rep.to(t_out)

            d_t = (torch.sqrt(d2_t) if is_euclid else d2_t).to(torch.float64)
            ii, jj = torch.nonzero(flag_t, as_tuple=True)
            chunk = min(65536, max(1, (8 * 1024 * 1024) // (8 * max(1, d))))
            n_pairs = int(ii.numel())
            for p0 in range(0, n_pairs, chunk):
                p1 = min(n_pairs, p0 + chunk)
                ri = ii[p0:p1]
                cj = jj[p0:p1]
                diff = Xraw_r_t[ri] - Xraw_c_t[cj]
                sq = torch.sum(diff * diff, dim=1)
                d_t[ri, cj] = torch.sqrt(sq) if is_euclid else sq
            if self_mask_t is not None:
                d_t = d_t.masked_fill(self_mask_t, 0.0)
            return d_t.to(t_out)

    d_t = torch.sqrt(d2_t) if is_euclid else d2_t
    if self_mask_t is not None:
        d_t = d_t.masked_fill(self_mask_t, 0.0)
    return d_t.to(t_out)


def _l2_gemm_tile_cpu(
    Xr: np.ndarray,
    Xc: np.ndarray,
    sr: np.ndarray,
    sc: np.ndarray,
    Xraw_r: np.ndarray,
    Xraw_c: np.ndarray,
    metric: str,
    d: int,
    work_dtype: np.dtype,
    out_dtype: np.dtype,
    repair_enabled: bool,
    self_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Evaluate an L2 GEMM tile on CPU in-place with runtime cancellation certification and repair."""
    is_euclid = metric == "euclidean"
    G = np.array(Xr @ Xc.T, copy=True)
    G *= -2.0
    sum_s = sr[:, None] + sc[None, :]
    G += sum_s
    np.maximum(G, 0.0, out=G)

    n_flagged = 0
    flag = None
    if repair_enabled:
        thr = _cancellation_threshold(d, work_dtype)
        flag = np.isfinite(G)
        np.logical_not(flag, out=flag)
        tmp_b = np.isfinite(sum_s)
        np.logical_not(tmp_b, out=tmp_b)
        flag |= tmp_b
        sum_s *= thr
        np.less_equal(G, sum_s, out=tmp_b)
        flag |= tmp_b
        del tmp_b, sum_s
        if self_mask is not None:
            flag[self_mask] = False
        n_flagged = int(np.count_nonzero(flag))
    else:
        del sum_s

    if n_flagged > 0:
        assert flag is not None
        if n_flagged * d > 64 * flag.size or n_flagged * 4 >= flag.size:
            del G, flag
            out = simd_kernels.simd_pairwise_distances(
                Xraw_r, Xraw_c, metric=metric, dtype=out_dtype
            )
            if self_mask is not None:
                out[self_mask] = 0.0
            return out

        if is_euclid:
            np.sqrt(G, out=G)
        if G.dtype == np.dtype(np.float64):
            out_f64 = G
        else:
            out_f64 = G.astype(np.float64)
            del G
        ii, jj = np.nonzero(flag)
        del flag
        chunk = min(65536, max(1, (512 * 1024) // (8 * max(1, d))))
        n_pairs = len(ii)
        for p0 in range(0, n_pairs, chunk):
            p1 = min(n_pairs, p0 + chunk)
            ri = ii[p0:p1]
            cj = jj[p0:p1]
            diff = np.asarray(Xraw_r[ri], dtype=np.float64) - np.asarray(Xraw_c[cj], dtype=np.float64)
            sq = np.einsum("ij,ij->i", diff, diff)
            out_f64[ri, cj] = np.sqrt(sq) if is_euclid else sq
        if self_mask is not None:
            out_f64[self_mask] = 0.0
        if np.dtype(out_dtype) == np.dtype(np.float64):
            return out_f64
        return out_f64.astype(out_dtype, copy=False)

    if flag is not None:
        del flag
    if is_euclid:
        np.sqrt(G, out=G)
    if self_mask is not None:
        G[self_mask] = 0.0
    if G.dtype == np.dtype(out_dtype):
        return G
    return G.astype(out_dtype, copy=False)


def _select_work_dtype(
    X_a: np.ndarray,
    X_b: np.ndarray,
    resolved_device: str,
    explicit_dtype: Optional[np.dtype],
) -> np.dtype:
    if explicit_dtype is not None:
        dt = np.dtype(explicit_dtype)
        if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(f"dtype must be float32 or float64, got {dt}")
        return dt
    if resolved_device == "cuda":
        return np.dtype(np.float32)
    if X_a.dtype == np.dtype(np.float64) or X_b.dtype == np.dtype(np.float64):
        return np.dtype(np.float64)
    return np.dtype(np.float32)


class GpuTileContext:
    """Resident CPU/CUDA pre-centered or unit-normalized feature context for matrix-free solvers."""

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
        self.work_dtype = _select_work_dtype(X_arr, X_arr, self.device, dtype)
        self.X_raw = np.ascontiguousarray(X_arr)
        self.zero_mask: Optional[np.ndarray] = None
        self.mu: Optional[np.ndarray] = None

        if metric in ("manhattan", "chebyshev"):
            self._mode = "simd"
            return

        if metric in ("euclidean", "sqeuclidean") and self.device == "cpu" and self.d <= 8 and dtype is None:
            self._mode = "simd"
            return

        X64 = np.asarray(X_arr, dtype=np.float64)
        if metric == "cosine":
            self._mode = "cosine"
            U64, zero_mask = _prepare_cosine_unit(X64)
            self.zero_mask = zero_mask
            self.U64 = U64
            if self.device == "cuda":
                t_dtype = torch.float64 if self.work_dtype == np.float64 else torch.float32
                self.U_t = torch.as_tensor(U64, dtype=t_dtype, device="cuda")
                self.zero_t = torch.as_tensor(zero_mask, dtype=torch.bool, device="cuda")
            else:
                self.U = (
                    U64
                    if self.work_dtype == np.float64
                    else np.ascontiguousarray(U64, dtype=self.work_dtype)
                )
            return

        # euclidean / sqeuclidean
        self._mode = "l2_gemm"
        self._repair_enabled = bool(
            center or (dtype is None) or (np.dtype(dtype) == np.dtype(np.float64))
        )
        if center:
            mu = np.mean(X64, axis=0, dtype=np.float64)
            Xc64 = X64 - mu
        else:
            mu = None
            Xc64 = X64

        max_raw = float(np.max(np.abs(X64))) if X64.size else 0.0
        max_abs = float(np.max(np.abs(Xc64))) if Xc64.size else 0.0

        if self._repair_enabled and max_raw > 1e150:
            if self.device == "cpu":
                self._mode = "simd"
                self.mu = None
                return
            self._mode = "l2_cdist_cuda"
            self.work_dtype = np.dtype(np.float64)
            self.mu = None
            self.X_raw_t: Optional["torch.Tensor"] = torch.as_tensor(
                np.ascontiguousarray(X64), dtype=torch.float64, device="cuda"
            )
            return

        self.mu = mu
        if (
            self._repair_enabled
            and self.work_dtype == np.dtype(np.float32)
            and (max_abs > 1e15 or (0.0 < max_abs < 1e-15))
        ):
            self.work_dtype = np.dtype(np.float64)

        Xc = np.ascontiguousarray(Xc64, dtype=self.work_dtype)

        if self.device == "cuda":
            t_dtype = torch.float64 if self.work_dtype == np.float64 else torch.float32
            self.Xc_t = torch.as_tensor(Xc, dtype=t_dtype, device="cuda")
            self.s_t = torch.sum(self.Xc_t * self.Xc_t, dim=1)
            self.X_raw_t = (
                self.Xc_t
                if (not center and self.work_dtype == np.dtype(np.float64))
                else None
            )
        else:
            self.Xc = Xc
            self.s = np.einsum("ij,ij->i", self.Xc, self.Xc)

    def _get_cuda_raw_t(self) -> "torch.Tensor":
        if self.X_raw_t is None:
            self.X_raw_t = torch.as_tensor(
                np.ascontiguousarray(self.X_raw, dtype=np.float64),
                dtype=torch.float64,
                device="cuda",
            )
        return self.X_raw_t

    def _eval_tile_cuda_tensor(
        self,
        row_start: int,
        row_end: int,
        cols_t: "torch.Tensor",
        has_self: bool,
        self_mask_t: Optional["torch.Tensor"] = None,
    ) -> "torch.Tensor":
        if self._mode == "cosine":
            U_r = self.U_t[row_start:row_end]
            U_c = self.U_t[cols_t]
            sim = torch.clamp(U_r @ U_c.T, -1.0, 1.0)
            d_t = torch.clamp(1.0 - sim, 0.0, 2.0)
            z_r = self.zero_t[row_start:row_end, None]
            z_c = self.zero_t[None, cols_t]
            any_z = z_r | z_c
            both_z = z_r & z_c
            d_t = torch.where(any_z, torch.where(both_z, 0.0, 1.0), d_t)
            if has_self:
                assert self_mask_t is not None
                d_t = d_t.masked_fill(self_mask_t, 0.0)
            return d_t.to(torch.float64)
        if self._mode == "l2_cdist_cuda":
            raw_t = self._get_cuda_raw_t()
            d_t = _cuda_cdist_chunked(
                raw_t[row_start:row_end],
                raw_t[cols_t],
                is_euclid=(self.metric == "euclidean"),
            )
            if has_self:
                assert self_mask_t is not None
                d_t = d_t.masked_fill(self_mask_t, 0.0)
            return d_t.to(torch.float64)
        return _l2_gemm_tile_cuda(
            self.Xc_t[row_start:row_end],
            self.Xc_t[cols_t],
            self.s_t[row_start:row_end],
            self.s_t[cols_t],
            lambda: (
                self._get_cuda_raw_t()[row_start:row_end],
                self._get_cuda_raw_t()[cols_t],
            ),
            self.metric,
            self.d,
            self.work_dtype,
            np.dtype(np.float64),
            self._repair_enabled,
            self_mask_t=self_mask_t,
        )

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

        if self._mode == "simd":
            out = simd_kernels.simd_pairwise_distances(
                self.X_raw[row_start:row_end],
                self.X_raw[cols],
                metric=self.metric,
                dtype=np.float64,
            )
            if zero_self:
                rows = np.arange(row_start, row_end, dtype=np.int64)[:, None]
                out[rows == cols[None, :]] = 0.0
            return out

        has_self = zero_self and bool(np.any((cols >= row_start) & (cols < row_end)))

        if self.device == "cuda":
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                cols_t = torch.as_tensor(cols, dtype=torch.long, device="cuda")
                self_mask_t = None
                if has_self:
                    rows_t = torch.arange(row_start, row_end, dtype=torch.long, device="cuda")[:, None]
                    self_mask_t = rows_t == cols_t[None, :]
                d_t = self._eval_tile_cuda_tensor(
                    row_start,
                    row_end,
                    cols_t,
                    has_self=has_self,
                    self_mask_t=self_mask_t,
                )
                out = d_t.detach().cpu().numpy().astype(np.float64, copy=False)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        else:
            if self._mode == "cosine":
                U_r = self.U[row_start:row_end]
                U_c = np.ascontiguousarray(self.U[cols])
                G_dot = U_r @ U_c.T
                assert self.zero_mask is not None
                out = np.empty((m, b), dtype=np.float64)
                simd_kernels.cosine_gemm_epilogue_tile(
                    G_dot, self.zero_mask[row_start:row_end], self.zero_mask[cols], out
                )
            else:
                self_mask = None
                if has_self:
                    rows = np.arange(row_start, row_end, dtype=np.int64)[:, None]
                    self_mask = rows == cols[None, :]
                return np.ascontiguousarray(
                    _l2_gemm_tile_cpu(
                        self.Xc[row_start:row_end],
                        self.Xc[cols],
                        self.s[row_start:row_end],
                        self.s[cols],
                        self.X_raw[row_start:row_end],
                        self.X_raw[cols],
                        self.metric,
                        self.d,
                        self.work_dtype,
                        np.dtype(np.float64),
                        self._repair_enabled,
                        self_mask=self_mask,
                    ),
                    dtype=np.float64,
                )

        if has_self:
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

        if self._mode == "simd":
            out = simd_kernels.simd_pairwise_distances(
                self.X_raw[rows],
                self.X_raw[cols],
                metric=self.metric,
                dtype=np.float64,
            )
            if zero_self:
                out[rows[:, None] == cols[None, :]] = 0.0
            return out

        if self.device == "cuda":
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                rows_t = torch.as_tensor(rows, dtype=torch.long, device="cuda")
                cols_t = torch.as_tensor(cols, dtype=torch.long, device="cuda")
                if self._mode == "cosine":
                    U_r = self.U_t[rows_t]
                    U_c = self.U_t[cols_t]
                    sim = torch.clamp(U_r @ U_c.T, -1.0, 1.0)
                    d_t = torch.clamp(1.0 - sim, 0.0, 2.0)
                    z_r = self.zero_t[rows_t, None]
                    z_c = self.zero_t[None, cols_t]
                    any_z = z_r | z_c
                    both_z = z_r & z_c
                    d_t = torch.where(any_z, torch.where(both_z, 0.0, 1.0), d_t)
                elif self._mode == "l2_cdist_cuda":
                    raw_t = self._get_cuda_raw_t()
                    d_t = _cuda_cdist_chunked(
                        raw_t[rows_t],
                        raw_t[cols_t],
                        is_euclid=(self.metric == "euclidean"),
                    )
                else:
                    self_mask_t = (rows_t[:, None] == cols_t[None, :]) if zero_self else None
                    d_t = _l2_gemm_tile_cuda(
                        self.Xc_t[rows_t],
                        self.Xc_t[cols_t],
                        self.s_t[rows_t],
                        self.s_t[cols_t],
                        lambda: (
                            self._get_cuda_raw_t()[rows_t],
                            self._get_cuda_raw_t()[cols_t],
                        ),
                        self.metric,
                        self.d,
                        self.work_dtype,
                        np.dtype(np.float64),
                        self._repair_enabled,
                        self_mask_t=self_mask_t,
                    )
                out = d_t.detach().cpu().numpy().astype(np.float64, copy=False)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        else:
            if self._mode == "cosine":
                U_r = np.ascontiguousarray(self.U[rows])
                U_c = np.ascontiguousarray(self.U[cols])
                G_dot = U_r @ U_c.T
                assert self.zero_mask is not None
                out = np.empty((m, b), dtype=np.float64)
                simd_kernels.cosine_gemm_epilogue_tile(
                    G_dot, self.zero_mask[rows], self.zero_mask[cols], out
                )
            else:
                self_mask = (rows[:, None] == cols[None, :]) if zero_self else None
                return np.ascontiguousarray(
                    _l2_gemm_tile_cpu(
                        self.Xc[rows],
                        self.Xc[cols],
                        self.s[rows],
                        self.s[cols],
                        self.X_raw[rows],
                        self.X_raw[cols],
                        self.metric,
                        self.d,
                        self.work_dtype,
                        np.dtype(np.float64),
                        self._repair_enabled,
                        self_mask=self_mask,
                    ),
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


def tiled_pairwise_distances(
    X_a: np.ndarray,
    X_b: Optional[np.ndarray] = None,
    metric: str = "euclidean",
    device: str = "auto",
    center: bool = True,
    dtype: Optional[np.dtype] = None,
    _ref_mean: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute pairwise distances in `O(b * m_blk)` tile buffers with mean-centered GEMM or SIMD.

    - Mean-centers `X_a` and `X_b` by the SAME reference mean in `float64` for
      `"euclidean"` and `"sqeuclidean"` when `center=True`.
    - NEVER centers `"cosine"` (`center` is ignored) and handles zero-norm vectors
      deterministically: `(0, 0) -> 0.0`, `(0, nonzero) -> 1.0`.
    - Dispatches `"manhattan"` and `"chebyshev"` to parallel SIMD kernels.
    - Guards and restores PyTorch CUDA `allow_tf32=False` via `try/finally`.
    - Zeroes the diagonal when `X_b is None` or `X_b is X_a`.
    """
    if metric not in FEATURE_METRICS:
        raise ValueError(f"Unsupported metric {metric!r}; expected one of {FEATURE_METRICS}")

    same_input = X_b is None or X_b is X_a
    A = validate_features(X_a, name="X_a", dtype=None)
    B = A if same_input else validate_features(X_b, name="X_b", dtype=None)
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {A.shape[1]} != {B.shape[1]}")

    n_a, d = A.shape
    n_b = B.shape[0]
    resolved_dev = resolve_device(device, metric, n_a, n_b, d, resident=False)

    if metric in ("manhattan", "chebyshev"):
        out_dt = np.dtype(np.float64 if dtype is None else dtype)
        out = simd_kernels.simd_pairwise_distances(A, None if same_input else B, metric=metric, dtype=out_dt)
        if same_input:
            np.fill_diagonal(out, 0.0)
        return out

    # Direct SIMD L2 on CPU for low-d inputs when explicit f32 isn't requested
    if metric in ("euclidean", "sqeuclidean") and resolved_dev == "cpu" and d <= 8 and dtype is None:
        out = simd_kernels.simd_pairwise_distances(
            A, None if same_input else B, metric=metric, dtype=np.float64
        )
        if same_input:
            np.fill_diagonal(out, 0.0)
        return out

    work_dtype = _select_work_dtype(A, B, resolved_dev, dtype)

    if metric == "cosine":
        # Cosine MUST NEVER center
        A64 = np.asarray(A, dtype=np.float64)
        U_a64, zero_a = _prepare_cosine_unit(A64)
        if same_input:
            U_b64, zero_b = U_a64, zero_a
        else:
            B64 = np.asarray(B, dtype=np.float64)
            U_b64, zero_b = _prepare_cosine_unit(B64)

        out = np.empty((n_a, n_b), dtype=work_dtype)
        if resolved_dev == "cuda":
            m_blk, b_blk = 4096, 512
            t_dtype = torch.float64 if work_dtype == np.float64 else torch.float32
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                Ua_t = torch.as_tensor(U_a64, dtype=t_dtype, device="cuda")
                Ub_t = Ua_t if same_input else torch.as_tensor(U_b64, dtype=t_dtype, device="cuda")
                za_t = torch.as_tensor(zero_a, dtype=torch.bool, device="cuda")
                zb_t = za_t if same_input else torch.as_tensor(zero_b, dtype=torch.bool, device="cuda")
                for r0 in range(0, n_a, m_blk):
                    r1 = min(n_a, r0 + m_blk)
                    Ur_t = Ua_t[r0:r1]
                    zr_t = za_t[r0:r1, None]
                    for c0 in range(0, n_b, b_blk):
                        c1 = min(n_b, c0 + b_blk)
                        Uc_t = Ub_t[c0:c1]
                        sim = torch.clamp(Ur_t @ Uc_t.T, -1.0, 1.0)
                        d_tile = torch.clamp(1.0 - sim, 0.0, 2.0)
                        zc_t = zb_t[None, c0:c1]
                        any_z = zr_t | zc_t
                        both_z = zr_t & zc_t
                        d_tile = torch.where(any_z, torch.where(both_z, 0.0, 1.0), d_tile)
                        out[r0:r1, c0:c1] = d_tile.detach().cpu().numpy()
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        else:
            m_blk, b_blk = 2048, 256
            Ua = np.ascontiguousarray(U_a64, dtype=work_dtype)
            Ub = Ua if same_input else np.ascontiguousarray(U_b64, dtype=work_dtype)
            for r0 in range(0, n_a, m_blk):
                r1 = min(n_a, r0 + m_blk)
                Ur = Ua[r0:r1]
                zr = zero_a[r0:r1]
                for c0 in range(0, n_b, b_blk):
                    c1 = min(n_b, c0 + b_blk)
                    G_dot = Ur @ Ub[c0:c1].T
                    simd_kernels.cosine_gemm_epilogue_tile(
                        G_dot, zr, zero_b[c0:c1], out[r0:r1, c0:c1]
                    )

        if same_input:
            np.fill_diagonal(out, 0.0)
        return out

    # euclidean / sqeuclidean mean-centered GEMM with runtime cancellation certification
    A64 = np.asarray(A, dtype=np.float64)
    B64 = A64 if same_input else np.asarray(B, dtype=np.float64)
    is_euclid = metric == "euclidean"
    repair_enabled = bool(
        center or (dtype is None) or (np.dtype(dtype) == np.dtype(np.float64))
    )

    if center:
        mu = np.mean(A64, axis=0, dtype=np.float64) if _ref_mean is None else np.asarray(_ref_mean, dtype=np.float64)
        Xc_a64 = A64 - mu
        Xc_b64 = Xc_a64 if same_input else (B64 - mu)
    else:
        Xc_a64 = A64
        Xc_b64 = B64

    max_raw = float(max(np.max(np.abs(A64)), np.max(np.abs(B64))))
    max_abs = float(max(np.max(np.abs(Xc_a64)), np.max(np.abs(Xc_b64))))

    if repair_enabled and max_raw > 1e150:
        out_dtype_ov = (
            np.dtype(dtype)
            if dtype is not None
            else np.dtype(np.float64)
        )
        if resolved_dev == "cpu":
            out = simd_kernels.simd_pairwise_distances(
                A64, None if same_input else B64, metric=metric, dtype=out_dtype_ov
            )
            if same_input:
                np.fill_diagonal(out, 0.0)
            return out

        m_blk, b_blk = 4096, 512
        out = np.empty((n_a, n_b), dtype=out_dtype_ov)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            Xa_t = torch.as_tensor(np.ascontiguousarray(A64), dtype=torch.float64, device="cuda")
            Xb_t = (
                Xa_t
                if same_input
                else torch.as_tensor(np.ascontiguousarray(B64), dtype=torch.float64, device="cuda")
            )
            for r0 in range(0, n_a, m_blk):
                r1 = min(n_a, r0 + m_blk)
                Xr_t = Xa_t[r0:r1]
                for c0 in range(0, n_b, b_blk):
                    c1 = min(n_b, c0 + b_blk)
                    d_t = _cuda_cdist_chunked(Xr_t, Xb_t[c0:c1], is_euclid=is_euclid)
                    out[r0:r1, c0:c1] = d_t.detach().cpu().numpy().astype(out_dtype_ov, copy=False)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        if same_input:
            np.fill_diagonal(out, 0.0)
        return out

    if (
        repair_enabled
        and work_dtype == np.dtype(np.float32)
        and (max_abs > 1e15 or (0.0 < max_abs < 1e-15))
    ):
        work_dtype = np.dtype(np.float64)

    if dtype is not None:
        out_dtype = np.dtype(dtype)
    elif A.dtype == np.dtype(np.float64) or B.dtype == np.dtype(np.float64):
        out_dtype = np.dtype(np.float64)
    else:
        out_dtype = work_dtype

    Xc_a = np.ascontiguousarray(Xc_a64, dtype=work_dtype)
    Xc_b = Xc_a if same_input else np.ascontiguousarray(Xc_b64, dtype=work_dtype)

    out = np.empty((n_a, n_b), dtype=out_dtype)

    if resolved_dev == "cuda":
        m_blk, b_blk = 4096, 512
        t_dtype = torch.float64 if work_dtype == np.float64 else torch.float32
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            Xa_t = torch.as_tensor(Xc_a, dtype=t_dtype, device="cuda")
            Xb_t = Xa_t if same_input else torch.as_tensor(Xc_b, dtype=t_dtype, device="cuda")
            sa_t = torch.sum(Xa_t * Xa_t, dim=1)
            sb_t = sa_t if same_input else torch.sum(Xb_t * Xb_t, dim=1)
            Xa_raw_t: Optional["torch.Tensor"] = (
                Xa_t if (not center and work_dtype == np.dtype(np.float64)) else None
            )
            Xb_raw_t: Optional["torch.Tensor"] = (
                Xa_raw_t
                if same_input
                else (Xb_t if (not center and work_dtype == np.dtype(np.float64)) else None)
            )
            for r0 in range(0, n_a, m_blk):
                r1 = min(n_a, r0 + m_blk)
                Xr_t = Xa_t[r0:r1]
                sr_t = sa_t[r0:r1]
                for c0 in range(0, n_b, b_blk):
                    c1 = min(n_b, c0 + b_blk)
                    self_mask_t = None
                    if same_input and max(r0, c0) < min(r1, c1):
                        rows_t = torch.arange(r0, r1, dtype=torch.long, device="cuda")[:, None]
                        cols_t = torch.arange(c0, c1, dtype=torch.long, device="cuda")[None, :]
                        self_mask_t = rows_t == cols_t

                    def _get_raw_rc(
                        _r0: int = r0, _r1: int = r1, _c0: int = c0, _c1: int = c1
                    ) -> tuple["torch.Tensor", "torch.Tensor"]:
                        nonlocal Xa_raw_t, Xb_raw_t
                        if Xa_raw_t is None:
                            Xa_raw_t = torch.as_tensor(
                                np.ascontiguousarray(A64), dtype=torch.float64, device="cuda"
                            )
                        if Xb_raw_t is None:
                            Xb_raw_t = (
                                Xa_raw_t
                                if same_input
                                else torch.as_tensor(
                                    np.ascontiguousarray(B64), dtype=torch.float64, device="cuda"
                                )
                            )
                        return Xa_raw_t[_r0:_r1], Xb_raw_t[_c0:_c1]

                    d_t = _l2_gemm_tile_cuda(
                        Xr_t,
                        Xb_t[c0:c1],
                        sr_t,
                        sb_t[c0:c1],
                        _get_raw_rc,
                        metric,
                        d,
                        work_dtype,
                        out_dtype,
                        repair_enabled,
                        self_mask_t=self_mask_t,
                    )
                    out[r0:r1, c0:c1] = d_t.detach().cpu().numpy()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    else:
        m_blk, b_blk = 2048, 256
        sa = np.einsum("ij,ij->i", Xc_a, Xc_a)
        sb = sa if same_input else np.einsum("ij,ij->i", Xc_b, Xc_b)
        for r0 in range(0, n_a, m_blk):
            r1 = min(n_a, r0 + m_blk)
            Xr = Xc_a[r0:r1]
            sr = sa[r0:r1]
            for c0 in range(0, n_b, b_blk):
                c1 = min(n_b, c0 + b_blk)
                self_mask = None
                if same_input and max(r0, c0) < min(r1, c1):
                    rows_idx = np.arange(r0, r1, dtype=np.int64)[:, None]
                    cols_idx = np.arange(c0, c1, dtype=np.int64)[None, :]
                    self_mask = rows_idx == cols_idx
                out[r0:r1, c0:c1] = _l2_gemm_tile_cpu(
                    Xr,
                    Xc_b[c0:c1],
                    sr,
                    sb[c0:c1],
                    A64[r0:r1],
                    B64[c0:c1],
                    metric,
                    d,
                    work_dtype,
                    out_dtype,
                    repair_enabled,
                    self_mask=self_mask,
                )

    if same_input:
        np.fill_diagonal(out, 0.0)
    return out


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

    if tile_ctx._mode == "simd":
        return simd_kernels.fused_simd_nearest_two(tile_ctx.X_raw, meds, metric=tile_ctx.metric)

    m_blk = 4096 if tile_ctx.device == "cuda" else 2048
    n1 = np.empty(n, dtype=np.int64)
    n2 = np.full(n, -1, dtype=np.int64)
    d1 = np.empty(n, dtype=np.float64)
    d2 = np.full(n, np.inf, dtype=np.float64)

    for r0 in range(0, n, m_blk):
        r1 = min(n, r0 + m_blk)
        d_tile = tile_ctx.eval_tile(r0, r1, meds, zero_self=True)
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
    """Evaluate FastPAM1 swap deltas for `batch_cands` in `O(b * m_blk)` RAM and `float64` precision."""
    tile_ctx = ctx if ctx is not None else GpuTileContext(X, metric=metric, device=device)
    meds = np.asarray(medoid_indices, dtype=np.int64)
    cands = np.ascontiguousarray(batch_cands, dtype=np.int64)
    w64 = np.ascontiguousarray(weights, dtype=np.float64)
    n1_64 = np.ascontiguousarray(n1, dtype=np.int64)
    d1_64 = np.ascontiguousarray(d1, dtype=np.float64)
    d2_64 = np.ascontiguousarray(d2, dtype=np.float64)
    rem_64 = np.ascontiguousarray(removal_losses, dtype=np.float64)

    if tile_ctx._mode == "simd" or (
        tile_ctx.device == "cpu"
        and (
            (
                tile_ctx.metric in ("euclidean", "sqeuclidean", "manhattan", "chebyshev")
                and tile_ctx.d <= 32
                and tile_ctx.n > 2048
                and getattr(tile_ctx, "_repair_enabled", True)
            )
            or (
                tile_ctx.metric == "cosine"
                and tile_ctx.d <= 64
                and tile_ctx.n > 2048
            )
        )
    ):
        return simd_kernels.fused_simd_swap_deltas(
            tile_ctx.X_raw,
            meds,
            cands,
            n1_64,
            d1_64,
            d2_64,
            w64,
            rem_64,
            metric=tile_ctx.metric,
            tie_tol=tie_tol,
            _cosine_unit=(tile_ctx.U64, tile_ctx.zero_mask) if tile_ctx.metric == "cosine" else None,
        )

    b = len(cands)
    k = len(meds)
    if b == 0:
        return -1, -1, 0.0, np.empty(0, dtype=np.float64)

    if tile_ctx.device == "cuda":
        m_blk = 8192 if b <= 128 else 4096
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            cands_t = torch.as_tensor(cands, dtype=torch.long, device="cuda")
            n1_t = torch.as_tensor(n1_64, dtype=torch.long, device="cuda")
            d1_t = torch.as_tensor(d1_64, dtype=torch.float64, device="cuda")
            d2_t = torch.as_tensor(d2_64, dtype=torch.float64, device="cuda")
            w_t = torch.as_tensor(w64, dtype=torch.float64, device="cuda")
            d_xc_t = torch.zeros(b, dtype=torch.float64, device="cuda")
            delta_td_k_b = (
                torch.as_tensor(rem_64, dtype=torch.float64, device="cuda")[:, None]
                .expand(k, b)
                .clone()
            )

            for r0 in range(0, tile_ctx.n, m_blk):
                r1 = min(tile_ctx.n, r0 + m_blk)
                has_self = bool(np.any((cands >= r0) & (cands < r1)))
                self_mask_t = None
                if has_self:
                    rows_t = torch.arange(r0, r1, dtype=torch.long, device="cuda")[:, None]
                    self_mask_t = rows_t == cands_t[None, :]
                D_tile_t = tile_ctx._eval_tile_cuda_tensor(
                    r0,
                    r1,
                    cands_t,
                    has_self=has_self,
                    self_mask_t=self_mask_t,
                )

                w_sub = w_t[r0:r1, None]
                pos_w = w_sub > 0.0
                d1_sub = d1_t[r0:r1, None]
                d2_sub = d2_t[r0:r1, None]
                n1_sub = n1_t[r0:r1]

                lt_d1 = D_tile_t < d1_sub
                lt_d2 = (~lt_d1) & (D_tile_t < d2_sub)
                lt_d1_w = lt_d1 & pos_w
                lt_d2_w = lt_d2 & pos_w

                d_xc_t += torch.sum(
                    torch.where(lt_d1_w, w_sub * (D_tile_t - d1_sub), 0.0), dim=0
                )
                contrib = torch.where(
                    lt_d1_w,
                    w_sub * (d1_sub - d2_sub),
                    torch.where(lt_d2_w, w_sub * (D_tile_t - d2_sub), 0.0),
                )
                delta_td_k_b.index_add_(0, n1_sub, contrib)

            delta_td_k_b += d_xc_t[None, :]
            delta_td_T = delta_td_k_b.T.contiguous().detach().cpu().numpy()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        best_slot, best_cand, best_delta, _ = simd_kernels.select_best_swap_sequential(
            delta_td_T, cands, tie_tol=tie_tol
        )
        if best_cand >= 0:
            d_winner = tile_ctx.eval_cols(np.array([best_cand], dtype=np.int64), m_blk=m_blk).ravel()
        else:
            d_winner = np.empty(0, dtype=np.float64)
        return best_slot, best_cand, best_delta, d_winner

    d_xc = np.zeros(b, dtype=np.float64)
    delta_td_T = np.broadcast_to(rem_64[None, :], (b, k)).copy()
    m_blk = 2048

    if tile_ctx._mode == "cosine":
        assert tile_ctx.zero_mask is not None
        U_c = np.ascontiguousarray(tile_ctx.U[cands])
        z_c = np.ascontiguousarray(tile_ctx.zero_mask[cands])
        for r0 in range(0, tile_ctx.n, m_blk):
            r1 = min(tile_ctx.n, r0 + m_blk)
            G_dot = tile_ctx.U[r0:r1] @ U_c.T
            simd_kernels.cosine_gemm_epilogue_swap(
                G_dot,
                r0,
                cands,
                tile_ctx.zero_mask[r0:r1],
                z_c,
                n1_64,
                d1_64,
                d2_64,
                w64,
                d_xc,
                delta_td_T,
                zero_self=True,
            )
    else:
        for r0 in range(0, tile_ctx.n, m_blk):
            r1 = min(tile_ctx.n, r0 + m_blk)
            D_tile = tile_ctx.eval_tile(r0, r1, cands, zero_self=True)
            simd_kernels.accumulate_fastpam_tile(
                D_tile, r0, cands, n1_64, d1_64, d2_64, w64, d_xc, delta_td_T, zero_self=True
            )

    delta_td_T += d_xc[:, None]
    best_slot, best_cand, best_delta, _ = simd_kernels.select_best_swap_sequential(
        delta_td_T, cands, tie_tol=tie_tol
    )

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
    """Compute exact weighted 1-medoid objective `costs[c] = sum_o w_o d(x_o, x_c)` in `O(b m_blk)` RAM."""
    tile_ctx = ctx if ctx is not None else GpuTileContext(X, metric=metric, device=device)
    w64 = np.ascontiguousarray(weights, dtype=np.float64)
    if tile_ctx._mode == "simd":
        return simd_kernels.fused_simd_1medoid_costs(tile_ctx.X_raw, w64, metric=tile_ctx.metric)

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
    """Compute `c_j(lam) = sum_i min(0, w_i d(x_i, x_j) - lam_i)` (plus `subgrad`, `TD(S_k)` if `k` given)."""
    tile_ctx = ctx if ctx is not None else GpuTileContext(X, metric=metric, device=device)
    w64 = np.ascontiguousarray(weights, dtype=np.float64)
    lam64 = np.ascontiguousarray(lam, dtype=np.float64)

    if tile_ctx._mode == "simd":
        return simd_kernels.fused_simd_lagrangian_costs(
            tile_ctx.X_raw, w64, lam64, k=k, metric=tile_ctx.metric
        )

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


if _HAS_NUMBA_LOCAL:

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _l2_gemm_bipartite_lagrangian_epilogue_numba(
        G: np.ndarray,
        s_W: np.ndarray,
        s_c: np.ndarray,
        X_raw_W: np.ndarray,
        X_raw: np.ndarray,
        w_core: np.ndarray,
        lam: np.ndarray,
        W_idx: np.ndarray,
        c0: int,
        is_euclid: bool,
        repair_enabled: bool,
        thr: float,
        c_X: np.ndarray,
    ) -> None:
        m, b = G.shape
        d = X_raw.shape[1]
        for j in nb.prange(b):
            col_g = c0 + j
            s_col = float(s_c[j])
            acc_c = 0.0
            for i in range(m):
                if W_idx[i] == col_g:
                    d_ij = 0.0
                else:
                    s_row = float(s_W[i])
                    sum_s = s_row + s_col
                    d2 = sum_s - 2.0 * float(G[i, j])
                    if d2 < 0.0:
                        d2 = 0.0
                    if repair_enabled and (
                        (not math.isfinite(d2))
                        or (not math.isfinite(sum_s))
                        or (d2 <= thr * sum_s)
                    ):
                        sq = 0.0
                        for u in range(d):
                            diff = float(X_raw_W[i, u]) - float(X_raw[col_g, u])
                            sq += diff * diff
                        d_ij = math.sqrt(sq) if is_euclid else sq
                    else:
                        d_ij = math.sqrt(d2) if is_euclid else d2
                v = w_core[i] * d_ij - lam[i]
                if v < 0.0:
                    acc_c += v
            c_X[col_g] = acc_c

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _cosine_gemm_bipartite_lagrangian_epilogue_numba(
        G_dot: np.ndarray,
        z_W: np.ndarray,
        z_c: np.ndarray,
        w_core: np.ndarray,
        lam: np.ndarray,
        W_idx: np.ndarray,
        c0: int,
        c_X: np.ndarray,
    ) -> None:
        m, b = G_dot.shape
        for j in nb.prange(b):
            col_g = c0 + j
            zj = z_c[j]
            acc_c = 0.0
            for i in range(m):
                if W_idx[i] == col_g:
                    d_ij = 0.0
                elif z_W[i] or zj:
                    d_ij = 0.0 if (z_W[i] and zj) else 1.0
                else:
                    sim = float(G_dot[i, j])
                    if sim > 1.0:
                        sim = 1.0
                    elif sim < -1.0:
                        sim = -1.0
                    d_ij = 1.0 - sim
                    if d_ij < 0.0:
                        d_ij = 0.0
                    elif d_ij > 2.0:
                        d_ij = 2.0
                v = w_core[i] * d_ij - lam[i]
                if v < 0.0:
                    acc_c += v
            c_X[col_g] = acc_c

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _simd_bipartite_lagrangian_numba(
        X_W: np.ndarray,
        X_all: np.ndarray,
        w_core: np.ndarray,
        lam: np.ndarray,
        W_idx: np.ndarray,
        metric_code: int,
        c_X: np.ndarray,
    ) -> None:
        m = X_W.shape[0]
        n = X_all.shape[0]
        d = X_all.shape[1]
        for j in nb.prange(n):
            acc_c = 0.0
            for i in range(m):
                if W_idx[i] == j:
                    d_ij = 0.0
                elif metric_code == 0:
                    s = 0.0
                    for u in range(d):
                        s += abs(float(X_W[i, u]) - float(X_all[j, u]))
                    d_ij = s
                elif metric_code == 1:
                    mx = 0.0
                    for u in range(d):
                        diff = abs(float(X_W[i, u]) - float(X_all[j, u]))
                        if diff > mx:
                            mx = diff
                    d_ij = mx
                else:
                    sq = 0.0
                    for u in range(d):
                        diff = float(X_W[i, u]) - float(X_all[j, u])
                        sq += diff * diff
                    d_ij = sq if metric_code == 3 else math.sqrt(sq)
                v = w_core[i] * d_ij - lam[i]
                if v < 0.0:
                    acc_c += v
            c_X[j] = acc_c

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _simd_bipartite_cosine_lagrangian_numba(
        U_W: np.ndarray,
        U_all: np.ndarray,
        z_W: np.ndarray,
        z_all: np.ndarray,
        w_core: np.ndarray,
        lam: np.ndarray,
        W_idx: np.ndarray,
        c_X: np.ndarray,
    ) -> None:
        m = U_W.shape[0]
        n = U_all.shape[0]
        d = U_all.shape[1]
        for j in nb.prange(n):
            zj = z_all[j]
            acc_c = 0.0
            for i in range(m):
                if W_idx[i] == j:
                    d_ij = 0.0
                elif z_W[i] or zj:
                    d_ij = 0.0 if (z_W[i] and zj) else 1.0
                else:
                    dot = 0.0
                    for u in range(d):
                        dot += U_W[i, u] * U_all[j, u]
                    if dot > 1.0:
                        dot = 1.0
                    elif dot < -1.0:
                        dot = -1.0
                    d_ij = 1.0 - dot
                    if d_ij < 0.0:
                        d_ij = 0.0
                    elif d_ij > 2.0:
                        d_ij = 2.0
                v = w_core[i] * d_ij - lam[i]
                if v < 0.0:
                    acc_c += v
            c_X[j] = acc_c

    @nb.njit(fastmath=False, cache=True)
    def _union_td_tile_numba(
        D_tile: np.ndarray,
        w_sub: np.ndarray,
        prop_offsets: np.ndarray,
        prop_cols: np.ndarray,
        td_out: np.ndarray,
    ) -> None:
        m_tile = D_tile.shape[0]
        P = prop_offsets.shape[0] - 1
        for p in range(P):
            s = prop_offsets[p]
            e = prop_offsets[p + 1]
            acc = 0.0
            for r in range(m_tile):
                w_r = w_sub[r]
                if w_r == 0.0:
                    continue
                mn = np.inf
                for pos in range(s, e):
                    val = D_tile[r, prop_cols[pos]]
                    if val < mn:
                        mn = val
                acc += w_r * mn
            td_out[p] += acc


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
    """Compute full-X bipartite Lagrangian column costs `c_j(lam) = sum_i min(0, w_i d(x_{W_i}, x_j) - lam_i)` in one pass."""
    if metric not in FEATURE_METRICS:
        raise ValueError(f"Unsupported metric {metric!r}; expected one of {FEATURE_METRICS}")

    if ctx_full is not None:
        if not isinstance(ctx_full, GpuTileContext):
            raise ValueError("ctx_full must be a GpuTileContext instance")
        if ctx_full.metric != metric:
            raise ValueError(f"ctx_full metric mismatch: {ctx_full.metric!r} != {metric!r}")
        ctx = ctx_full
    else:
        if X_all is None:
            raise ValueError("Either X_all or ctx_full must be provided")
        ctx = GpuTileContext(X_all, metric=metric, device=device)

    w64 = np.ascontiguousarray(w_core, dtype=np.float64)
    lam64 = np.ascontiguousarray(lam, dtype=np.float64)
    W = np.ascontiguousarray(W_idx, dtype=np.int64)
    if w64.ndim != 1 or lam64.ndim != 1 or W.ndim != 1:
        raise ValueError("w_core, lam, and W_idx must be 1D arrays")
    m = len(W)
    if len(w64) != m or len(lam64) != m:
        raise ValueError("w_core, lam, and W_idx must have identical lengths")
    if m == 0:
        return np.zeros(ctx.n, dtype=np.float64)
    if np.any((W < 0) | (W >= ctx.n)):
        raise ValueError(f"W_idx entries must lie in [0, {ctx.n})")
    if X_W is not None:
        X_W_arr = validate_features(X_W, name="X_W", dtype=None)
        if X_W_arr.shape != (m, ctx.d):
            raise ValueError(f"X_W shape {X_W_arr.shape} != expected {(m, ctx.d)}")

    n = ctx.n
    c_X = np.zeros(n, dtype=np.float64)
    use_nb = _use_numba()

    if ctx.device == "cpu" and (
        ctx._mode == "simd" or (ctx._mode == "cosine" and ctx.d <= 64)
    ):
        if ctx._mode == "cosine":
            assert ctx.zero_mask is not None
            U_W = np.ascontiguousarray(ctx.U64[W])
            z_W = np.ascontiguousarray(ctx.zero_mask[W])
            if use_nb:
                _simd_bipartite_cosine_lagrangian_numba(
                    U_W, ctx.U64, z_W, ctx.zero_mask, w64, lam64, W, c_X
                )
            else:
                b_blk = 512
                m_blk = 2048
                for c0 in range(0, n, b_blk):
                    c1 = min(n, c0 + b_blk)
                    c_idx = np.arange(c0, c1, dtype=np.int64)
                    acc = np.zeros(c1 - c0, dtype=np.float64)
                    zc = ctx.zero_mask[c0:c1]
                    Uc = ctx.U64[c0:c1]
                    for r0 in range(0, m, m_blk):
                        r1 = min(m, r0 + m_blk)
                        sim = np.clip(U_W[r0:r1] @ Uc.T, -1.0, 1.0)
                        D_tile = np.clip(1.0 - sim, 0.0, 2.0)
                        zr = z_W[r0:r1, None]
                        any_z = zr | zc[None, :]
                        if np.any(any_z):
                            both_z = zr & zc[None, :]
                            D_tile = np.where(any_z, np.where(both_z, 0.0, 1.0), D_tile)
                        D_tile[W[r0:r1, None] == c_idx[None, :]] = 0.0
                        acc += np.sum(
                            np.minimum(0.0, w64[r0:r1, None] * D_tile - lam64[r0:r1, None]),
                            axis=0,
                            dtype=np.float64,
                        )
                    c_X[c0:c1] = acc
            return c_X

        X_raw_W = np.ascontiguousarray(ctx.X_raw[W])
        if use_nb:
            _simd_bipartite_lagrangian_numba(
                X_raw_W, ctx.X_raw, w64, lam64, W, _METRIC_CODES_LOCAL[ctx.metric], c_X
            )
        else:
            b_blk = 512
            m_blk = 2048
            for c0 in range(0, n, b_blk):
                c1 = min(n, c0 + b_blk)
                c_idx = np.arange(c0, c1, dtype=np.int64)
                acc = np.zeros(c1 - c0, dtype=np.float64)
                for r0 in range(0, m, m_blk):
                    r1 = min(m, r0 + m_blk)
                    D_tile = simd_kernels.simd_pairwise_distances(
                        X_raw_W[r0:r1],
                        ctx.X_raw[c0:c1],
                        metric=ctx.metric,
                        dtype=np.float64,
                        use_numba=False,
                    )
                    D_tile[W[r0:r1, None] == c_idx[None, :]] = 0.0
                    acc += np.sum(
                        np.minimum(0.0, w64[r0:r1, None] * D_tile - lam64[r0:r1, None]),
                        axis=0,
                        dtype=np.float64,
                    )
                c_X[c0:c1] = acc
        return c_X

    if ctx.device == "cuda":
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            W_t = torch.as_tensor(W, dtype=torch.long, device="cuda")
            w_t = torch.as_tensor(w64, dtype=torch.float64, device="cuda")[:, None]
            lam_t = torch.as_tensor(lam64, dtype=torch.float64, device="cuda")[:, None]
            b_blk = min(4096, max(512, (8 * 1024 * 1024) // max(1, m)))

            if ctx._mode == "cosine":
                U_W_t = ctx.U_t[W_t]
                z_W_t = ctx.zero_t[W_t, None]
                for c0 in range(0, n, b_blk):
                    c1 = min(n, c0 + b_blk)
                    cols_t = torch.arange(c0, c1, dtype=torch.long, device="cuda")
                    sim = torch.clamp(U_W_t @ ctx.U_t[c0:c1].T, -1.0, 1.0)
                    D_tile_t = torch.clamp(1.0 - sim, 0.0, 2.0)
                    z_c_t = ctx.zero_t[None, c0:c1]
                    any_z = z_W_t | z_c_t
                    D_tile_t = torch.where(
                        any_z, torch.where(z_W_t & z_c_t, 0.0, 1.0), D_tile_t
                    ).to(torch.float64)
                    if bool(np.any((W >= c0) & (W < c1))):
                        D_tile_t = D_tile_t.masked_fill(
                            W_t[:, None] == cols_t[None, :], 0.0
                        )
                    c_tile_t = torch.clamp(w_t * D_tile_t - lam_t, max=0.0).sum(dim=0)
                    c_X[c0:c1] = c_tile_t.detach().cpu().numpy()
            elif ctx._mode == "l2_cdist_cuda":
                raw_t = ctx._get_cuda_raw_t()
                Xraw_W_t = raw_t[W_t]
                is_euclid = ctx.metric == "euclidean"
                for c0 in range(0, n, b_blk):
                    c1 = min(n, c0 + b_blk)
                    D_tile_t = _cuda_cdist_chunked(
                        Xraw_W_t, raw_t[c0:c1], is_euclid=is_euclid
                    ).to(torch.float64)
                    if bool(np.any((W >= c0) & (W < c1))):
                        cols_t = torch.arange(c0, c1, dtype=torch.long, device="cuda")
                        D_tile_t = D_tile_t.masked_fill(
                            W_t[:, None] == cols_t[None, :], 0.0
                        )
                    c_tile_t = torch.clamp(w_t * D_tile_t - lam_t, max=0.0).sum(dim=0)
                    c_X[c0:c1] = c_tile_t.detach().cpu().numpy()
            else:
                Xc_W_t = ctx.Xc_t[W_t]
                s_W_t = ctx.s_t[W_t]
                Xraw_W_t_cache: Optional["torch.Tensor"] = None
                for c0 in range(0, n, b_blk):
                    c1 = min(n, c0 + b_blk)
                    self_mask_t = None
                    if bool(np.any((W >= c0) & (W < c1))):
                        cols_t = torch.arange(c0, c1, dtype=torch.long, device="cuda")
                        self_mask_t = W_t[:, None] == cols_t[None, :]

                    def _get_raw_wc(
                        _c0: int = c0, _c1: int = c1
                    ) -> tuple["torch.Tensor", "torch.Tensor"]:
                        nonlocal Xraw_W_t_cache
                        raw_all_t = ctx._get_cuda_raw_t()
                        if Xraw_W_t_cache is None:
                            Xraw_W_t_cache = raw_all_t[W_t]
                        return Xraw_W_t_cache, raw_all_t[_c0:_c1]

                    D_tile_t = _l2_gemm_tile_cuda(
                        Xc_W_t,
                        ctx.Xc_t[c0:c1],
                        s_W_t,
                        ctx.s_t[c0:c1],
                        _get_raw_wc,
                        ctx.metric,
                        ctx.d,
                        ctx.work_dtype,
                        np.dtype(np.float64),
                        ctx._repair_enabled,
                        self_mask_t=self_mask_t,
                    )
                    c_tile_t = torch.clamp(w_t * D_tile_t - lam_t, max=0.0).sum(dim=0)
                    c_X[c0:c1] = c_tile_t.detach().cpu().numpy()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        return c_X

    # CPU GEMM modes (`cosine` d > 64 and `l2_gemm`)
    b_blk = min(2048, max(256, (4 * 1024 * 1024) // max(1, m)))
    if ctx._mode == "cosine":
        assert ctx.zero_mask is not None
        U_W = np.ascontiguousarray(ctx.U[W])
        z_W = np.ascontiguousarray(ctx.zero_mask[W])
        for c0 in range(0, n, b_blk):
            c1 = min(n, c0 + b_blk)
            G_dot = U_W @ ctx.U[c0:c1].T
            if use_nb:
                _cosine_gemm_bipartite_lagrangian_epilogue_numba(
                    G_dot, z_W, ctx.zero_mask[c0:c1], w64, lam64, W, c0, c_X
                )
            else:
                sim = np.clip(G_dot, -1.0, 1.0)
                D_tile = np.clip(1.0 - sim, 0.0, 2.0).astype(np.float64, copy=False)
                zc = ctx.zero_mask[c0:c1]
                any_z = z_W[:, None] | zc[None, :]
                if np.any(any_z):
                    both_z = z_W[:, None] & zc[None, :]
                    D_tile = np.where(any_z, np.where(both_z, 0.0, 1.0), D_tile)
                if np.any((W >= c0) & (W < c1)):
                    c_idx = np.arange(c0, c1, dtype=np.int64)
                    D_tile[W[:, None] == c_idx[None, :]] = 0.0
                c_X[c0:c1] = np.sum(
                    np.minimum(0.0, w64[:, None] * D_tile - lam64[:, None]),
                    axis=0,
                    dtype=np.float64,
                )
        return c_X

    # CPU `l2_gemm`
    Xc_W = np.ascontiguousarray(ctx.Xc[W])
    s_W = np.ascontiguousarray(ctx.s[W])
    X_raw_W = np.ascontiguousarray(ctx.X_raw[W])
    thr = _cancellation_threshold(ctx.d, ctx.work_dtype) if ctx._repair_enabled else -1.0
    is_euclid = ctx.metric == "euclidean"

    for c0 in range(0, n, b_blk):
        c1 = min(n, c0 + b_blk)
        if use_nb:
            G = Xc_W @ ctx.Xc[c0:c1].T
            _l2_gemm_bipartite_lagrangian_epilogue_numba(
                G,
                s_W,
                ctx.s[c0:c1],
                X_raw_W,
                ctx.X_raw,
                w64,
                lam64,
                W,
                c0,
                is_euclid,
                ctx._repair_enabled,
                thr,
                c_X,
            )
        else:
            acc = np.zeros(c1 - c0, dtype=np.float64)
            c_idx = np.arange(c0, c1, dtype=np.int64)
            has_c = bool(np.any((W >= c0) & (W < c1)))
            for r0 in range(0, m, 2048):
                r1 = min(m, r0 + 2048)
                self_mask = (
                    (W[r0:r1, None] == c_idx[None, :]) if has_c else None
                )
                D_tile = _l2_gemm_tile_cpu(
                    Xc_W[r0:r1],
                    ctx.Xc[c0:c1],
                    s_W[r0:r1],
                    ctx.s[c0:c1],
                    X_raw_W[r0:r1],
                    ctx.X_raw[c0:c1],
                    ctx.metric,
                    ctx.d,
                    ctx.work_dtype,
                    np.dtype(np.float64),
                    ctx._repair_enabled,
                    self_mask=self_mask,
                )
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
    """Evaluate exact float64 `TD_X` for multiple medoid proposals in one tiled pass over X."""
    P = len(proposals)
    if P == 0:
        return np.empty(0, dtype=np.float64)

    w64 = np.ascontiguousarray(w_full, dtype=np.float64)
    if w64.ndim != 1 or len(w64) == 0:
        raise ValueError("w_full must be a non-empty 1D array")
    n = len(w64)

    ctx: Optional[GpuTileContext] = None
    D_mat: Optional[np.ndarray] = None
    if isinstance(ctx_or_D, GpuTileContext):
        ctx = ctx_or_D
        if ctx.n != n:
            raise ValueError(f"ctx.n={ctx.n} != len(w_full)={n}")
    else:
        if metric is not None and metric != "precomputed":
            ctx = GpuTileContext(ctx_or_D, metric=metric, device=device)
            if ctx.n != n:
                raise ValueError(f"X.shape[0]={ctx.n} != len(w_full)={n}")
        else:
            D_mat = np.asarray(ctx_or_D, dtype=np.float64)
            if D_mat.ndim != 2 or D_mat.shape != (n, n):
                raise ValueError(f"D_mat must have shape ({n}, {n}), got {D_mat.shape}")

    prop_arrays: list[np.ndarray] = []
    for prop in proposals:
        arr = np.asarray(prop)
        if (
            arr.ndim != 1
            or len(arr) == 0
            or np.issubdtype(arr.dtype, np.bool_)
            or not np.issubdtype(arr.dtype, np.integer)
        ):
            raise ValueError("Each proposal must be a non-empty 1D integer array")
        arr64 = np.ascontiguousarray(arr, dtype=np.int64)
        if np.any((arr64 < 0) | (arr64 >= n)):
            raise ValueError(f"Proposal indices must lie in [0, {n})")
        prop_arrays.append(arr64)

    U = np.unique(np.concatenate(prop_arrays)).astype(np.int64, copy=False)
    prop_offsets = np.zeros(P + 1, dtype=np.int64)
    local_list: list[np.ndarray] = []
    for p, prop in enumerate(prop_arrays):
        local_idx = np.searchsorted(U, prop).astype(np.int64, copy=False)
        local_list.append(local_idx)
        prop_offsets[p + 1] = prop_offsets[p] + len(local_idx)
    prop_cols = np.concatenate(local_list).astype(np.int64, copy=False)

    td_out = np.zeros(P, dtype=np.float64)
    use_nb = _use_numba()

    if D_mat is not None:
        m_blk = 2048
        for r0 in range(0, n, m_blk):
            r1 = min(n, r0 + m_blk)
            D_tile = np.ascontiguousarray(D_mat[r0:r1, U], dtype=np.float64)
            w_sub = w64[r0:r1]
            if use_nb:
                _union_td_tile_numba(D_tile, w_sub, prop_offsets, prop_cols, td_out)
            else:
                for p, local_idx in enumerate(local_list):
                    td_out[p] += float(np.dot(w_sub, np.min(D_tile[:, local_idx], axis=1)))
        return td_out

    assert ctx is not None
    if ctx.device == "cuda" and ctx._mode != "simd":
        m_blk = 4096
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            U_t = torch.as_tensor(U, dtype=torch.long, device="cuda")
            w_t = torch.as_tensor(w64, dtype=torch.float64, device="cuda")
            local_t = [torch.as_tensor(li, dtype=torch.long, device="cuda") for li in local_list]
            for r0 in range(0, n, m_blk):
                r1 = min(n, r0 + m_blk)
                has_self = bool(np.any((U >= r0) & (U < r1)))
                self_mask_t = None
                if has_self:
                    rows_t = torch.arange(r0, r1, dtype=torch.long, device="cuda")[:, None]
                    self_mask_t = rows_t == U_t[None, :]
                D_tile_t = ctx._eval_tile_cuda_tensor(
                    r0, r1, U_t, has_self=has_self, self_mask_t=self_mask_t
                )
                w_sub_t = w_t[r0:r1]
                for p, li_t in enumerate(local_t):
                    td_out[p] += float(
                        torch.sum(w_sub_t * torch.min(D_tile_t[:, li_t], dim=1).values).item()
                    )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        return td_out

    m_blk = 2048
    for r0 in range(0, n, m_blk):
        r1 = min(n, r0 + m_blk)
        D_tile = np.ascontiguousarray(ctx.eval_tile(r0, r1, U, zero_self=True), dtype=np.float64)
        w_sub = w64[r0:r1]
        if use_nb:
            _union_td_tile_numba(D_tile, w_sub, prop_offsets, prop_cols, td_out)
        else:
            for p, local_idx in enumerate(local_list):
                td_out[p] += float(np.dot(w_sub, np.min(D_tile[:, local_idx], axis=1)))
    return td_out


def compute_small_pairwise_f64(X: np.ndarray, metric: str) -> np.ndarray:
    """Fast single-pass float64 pairwise distance matrix on CPU for small n (n <= 1024)."""
    X_arr = np.ascontiguousarray(X)
    n, d = X_arr.shape
    if metric in ("manhattan", "chebyshev"):
        D = simd_kernels.simd_pairwise_distances(X_arr, X_arr, metric=metric, dtype=np.float64)
        np.fill_diagonal(D, 0.0)
        return D
    if metric == "cosine":
        X64 = X_arr if X_arr.dtype == np.dtype(np.float64) else np.asarray(X_arr, dtype=np.float64)
        U64, z = _prepare_cosine_unit(X64)
        if d <= 64 and simd_kernels._HAS_NUMBA:
            out = np.empty((n, n), dtype=np.float64)
            simd_kernels.cosine_pairwise_numba(U64, z, U64, z, out)
            np.fill_diagonal(out, 0.0)
            return out
        sim = np.clip(U64 @ U64.T, -1.0, 1.0)
        out = np.clip(1.0 - sim, 0.0, 2.0)
        if np.any(z):
            any_z = z[:, None] | z[None, :]
            both_z = z[:, None] & z[None, :]
            out = np.where(any_z, np.where(both_z, 0.0, 1.0), out)
        np.fill_diagonal(out, 0.0)
        return np.ascontiguousarray(out, dtype=np.float64)
    X64 = X_arr if X_arr.dtype == np.dtype(np.float64) else np.asarray(X_arr, dtype=np.float64)
    max_raw = float(np.max(np.abs(X64))) if X64.size else 0.0
    if d <= 16 or max_raw > 1e150:
        if simd_kernels._HAS_NUMBA and n * n * d <= 500_000:
            out = np.empty((n, n), dtype=np.float64)
            return simd_kernels.l2_direct_pairwise_seq_numba(X64, out, metric == "sqeuclidean")
        D = simd_kernels.simd_pairwise_distances(X64, X64, metric=metric, dtype=np.float64)
        np.fill_diagonal(D, 0.0)
        return D
    mu = np.mean(X64, axis=0, dtype=np.float64)
    Xc = X64 - mu
    s = np.einsum("ij,ij->i", Xc, Xc)
    self_mask = np.eye(n, dtype=bool)
    return _l2_gemm_tile_cpu(
        Xc,
        Xc,
        s,
        s,
        X64,
        X64,
        metric,
        d,
        np.dtype(np.float64),
        np.dtype(np.float64),
        True,
        self_mask=self_mask,
    )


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
