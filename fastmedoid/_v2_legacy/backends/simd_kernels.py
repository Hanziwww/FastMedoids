# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Parallel Numba SIMD kernels and pure-NumPy blocked fallbacks for non-GEMM & direct L2 metrics."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from fastmedoid._v2_legacy.metrics import validate_features

try:
    import numba as nb

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    nb = None
    _HAS_NUMBA = False

_METRIC_CODES: dict[str, int] = {
    "manhattan": 0,
    "chebyshev": 1,
    "euclidean": 2,
    "sqeuclidean": 3,
    "cosine": 4,
}


def _prepare_cosine_unit(X64: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale-safe row normalization in float64 with deterministic zero-norm mask."""
    X_arr = np.asarray(X64, dtype=np.float64)
    max_abs = np.max(np.abs(X_arr), axis=1)
    safe_max = np.where(max_abs == 0.0, 1.0, max_abs)
    scaled = X_arr / safe_max[:, None]
    norms_scaled = np.linalg.norm(scaled, axis=1)
    zero_mask = (max_abs == 0.0) | ((max_abs <= 1e-10) & (max_abs * norms_scaled <= 1e-15))
    safe_norm = np.where(
        zero_mask[:, None] | (norms_scaled[:, None] == 0.0), 1.0, norms_scaled[:, None]
    )
    U64 = np.where(zero_mask[:, None], 0.0, scaled / safe_norm)
    return np.ascontiguousarray(U64, dtype=np.float64), np.ascontiguousarray(zero_mask, dtype=bool)


if _HAS_NUMBA:

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def l1_pairwise_numba(A: np.ndarray, B: np.ndarray, out: np.ndarray) -> np.ndarray:
        m = A.shape[0]
        b = B.shape[0]
        d = A.shape[1]
        for i in nb.prange(m):
            for j in range(b):
                acc = 0.0
                for u in range(d):
                    acc += abs(np.float64(A[i, u]) - np.float64(B[j, u]))
                out[i, j] = acc
        return out

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def linf_pairwise_numba(A: np.ndarray, B: np.ndarray, out: np.ndarray) -> np.ndarray:
        m = A.shape[0]
        b = B.shape[0]
        d = A.shape[1]
        for i in nb.prange(m):
            for j in range(b):
                mx = 0.0
                for u in range(d):
                    diff = abs(np.float64(A[i, u]) - np.float64(B[j, u]))
                    if diff > mx:
                        mx = diff
                out[i, j] = mx
        return out

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def l2_direct_pairwise_numba(
        A: np.ndarray, B: np.ndarray, out: np.ndarray, squared: bool
    ) -> np.ndarray:
        m = A.shape[0]
        b = B.shape[0]
        d = A.shape[1]
        for i in nb.prange(m):
            for j in range(b):
                acc = 0.0
                for u in range(d):
                    diff = np.float64(A[i, u]) - np.float64(B[j, u])
                    acc += diff * diff
                out[i, j] = acc if squared else math.sqrt(acc)
        return out

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def cosine_pairwise_numba(
        U_a: np.ndarray,
        z_a: np.ndarray,
        U_b: np.ndarray,
        z_b: np.ndarray,
        out: np.ndarray,
    ) -> np.ndarray:
        m = U_a.shape[0]
        b = U_b.shape[0]
        d = U_a.shape[1]
        for i in nb.prange(m):
            za_i = z_a[i]
            for j in range(b):
                if za_i or z_b[j]:
                    out[i, j] = 0.0 if (za_i and z_b[j]) else 1.0
                else:
                    dot = 0.0
                    for u in range(d):
                        dot += np.float64(U_a[i, u]) * np.float64(U_b[j, u])
                    if dot > 1.0:
                        dot = 1.0
                    elif dot < -1.0:
                        dot = -1.0
                    val = 1.0 - dot
                    if val < 0.0:
                        val = 0.0
                    elif val > 2.0:
                        val = 2.0
                    out[i, j] = val
        return out

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def cosine_rho_pairwise_numba(
        U_a: np.ndarray,
        z_a: np.ndarray,
        U_b: np.ndarray,
        z_b: np.ndarray,
        out: np.ndarray,
    ) -> np.ndarray:
        m = U_a.shape[0]
        b = U_b.shape[0]
        d = U_a.shape[1]
        for i in nb.prange(m):
            za_i = z_a[i]
            for j in range(b):
                if za_i or z_b[j]:
                    out[i, j] = 0.0 if (za_i and z_b[j]) else 1.0
                else:
                    acc = 0.0
                    for u in range(d):
                        diff = np.float64(U_a[i, u]) - np.float64(U_b[j, u])
                        acc += diff * diff
                    out[i, j] = math.sqrt(0.5 * acc)
        return out

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _cosine_gemm_epilogue_tile_numba(
        G_dot: np.ndarray,
        z_r: np.ndarray,
        z_c: np.ndarray,
        out: np.ndarray,
    ) -> None:
        m = G_dot.shape[0]
        b = G_dot.shape[1]
        for r in nb.prange(m):
            zr_i = z_r[r]
            for j in range(b):
                if zr_i or z_c[j]:
                    out[r, j] = 0.0 if (zr_i and z_c[j]) else 1.0
                else:
                    sim = np.float64(G_dot[r, j])
                    if sim > 1.0:
                        sim = 1.0
                    elif sim < -1.0:
                        sim = -1.0
                    val = 1.0 - sim
                    if val < 0.0:
                        val = 0.0
                    elif val > 2.0:
                        val = 2.0
                    out[r, j] = val

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _cosine_gemm_epilogue_swap_numba(
        G_dot: np.ndarray,
        row_start: int,
        batch_cands: np.ndarray,
        z_r: np.ndarray,
        z_c: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        d_xc: np.ndarray,
        delta_td_T: np.ndarray,
        zero_self: bool,
    ) -> None:
        m_blk = G_dot.shape[0]
        b = G_dot.shape[1]
        k = delta_td_T.shape[1]
        for j in nb.prange(b):
            cand = batch_cands[j]
            zc_j = z_c[j]
            d_xc_local = 0.0
            local_delta = np.zeros(k, dtype=np.float64)
            for r in range(m_blk):
                o = row_start + r
                w_o = weights[o]
                if w_o == 0.0:
                    continue
                if zero_self and o == cand:
                    d_oc = 0.0
                elif z_r[r] or zc_j:
                    d_oc = 0.0 if (z_r[r] and zc_j) else 1.0
                else:
                    sim = np.float64(G_dot[r, j])
                    if sim > 1.0:
                        sim = 1.0
                    elif sim < -1.0:
                        sim = -1.0
                    d_oc = 1.0 - sim
                    if d_oc < 0.0:
                        d_oc = 0.0
                    elif d_oc > 2.0:
                        d_oc = 2.0
                d1_o = d1[o]
                d2_o = d2[o]
                if d_oc < d1_o:
                    d_xc_local += w_o * (d_oc - d1_o)
                    local_delta[n1[o]] += w_o * (d1_o - d2_o)
                elif d_oc < d2_o:
                    local_delta[n1[o]] += w_o * (d_oc - d2_o)
            d_xc[j] += d_xc_local
            for slot in range(k):
                delta_td_T[j, slot] += local_delta[slot]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def accumulate_fastpam_precomputed_numba(
        D_T: np.ndarray,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        d_xc: np.ndarray,
        delta_td_T: np.ndarray,
    ) -> None:
        b = batch_cands.shape[0]
        n = D_T.shape[1]
        k = delta_td_T.shape[1]
        for j in nb.prange(b):
            cand = batch_cands[j]
            d_xc_local = 0.0
            local_delta = np.zeros(k, dtype=np.float64)
            for o in range(n):
                w_o = weights[o]
                if w_o == 0.0:
                    continue
                d_oc = np.float64(D_T[cand, o])
                d1_o = d1[o]
                d2_o = d2[o]
                if d_oc < d1_o:
                    d_xc_local += w_o * (d_oc - d1_o)
                    local_delta[n1[o]] += w_o * (d1_o - d2_o)
                elif d_oc < d2_o:
                    local_delta[n1[o]] += w_o * (d_oc - d2_o)
            d_xc[j] += d_xc_local
            for slot in range(k):
                delta_td_T[j, slot] += local_delta[slot]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def accumulate_fastpam_precomputed_direct_numba(
        D: np.ndarray,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        d_xc: np.ndarray,
        delta_td_T: np.ndarray,
    ) -> None:
        b = batch_cands.shape[0]
        n = D.shape[0]
        k = delta_td_T.shape[1]
        for j in nb.prange(b):
            cand = batch_cands[j]
            d_xc_local = 0.0
            local_delta = np.zeros(k, dtype=np.float64)
            for o in range(n):
                w_o = weights[o]
                if w_o == 0.0:
                    continue
                d_oc = np.float64(D[o, cand])
                d1_o = d1[o]
                d2_o = d2[o]
                if d_oc < d1_o:
                    d_xc_local += w_o * (d_oc - d1_o)
                    local_delta[n1[o]] += w_o * (d1_o - d2_o)
                elif d_oc < d2_o:
                    local_delta[n1[o]] += w_o * (d_oc - d2_o)
            d_xc[j] += d_xc_local
            for slot in range(k):
                delta_td_T[j, slot] += local_delta[slot]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def accumulate_fastpam_tile_numba(
        D_tile: np.ndarray,
        row_start: int,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        d_xc: np.ndarray,
        delta_td_T: np.ndarray,
        zero_self: bool,
    ) -> None:
        m_blk = D_tile.shape[0]
        b = D_tile.shape[1]
        k = delta_td_T.shape[1]
        for j in nb.prange(b):
            cand = batch_cands[j]
            d_xc_local = 0.0
            local_delta = np.zeros(k, dtype=np.float64)
            for r in range(m_blk):
                o = row_start + r
                w_o = weights[o]
                if w_o == 0.0:
                    continue
                d_oc = 0.0 if (zero_self and o == cand) else np.float64(D_tile[r, j])
                d1_o = d1[o]
                d2_o = d2[o]
                if d_oc < d1_o:
                    d_xc_local += w_o * (d_oc - d1_o)
                    local_delta[n1[o]] += w_o * (d1_o - d2_o)
                elif d_oc < d2_o:
                    local_delta[n1[o]] += w_o * (d_oc - d2_o)
            d_xc[j] += d_xc_local
            for slot in range(k):
                delta_td_T[j, slot] += local_delta[slot]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def accumulate_fastpam_tile_direct_numba(
        D_tile: np.ndarray,
        row_start: int,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        delta_td_T: np.ndarray,
        zero_self: bool,
    ) -> None:
        m_blk = D_tile.shape[0]
        b = D_tile.shape[1]
        k = delta_td_T.shape[1]
        for j in nb.prange(b):
            cand = batch_cands[j]
            d_xc_local = 0.0
            local_h = np.zeros(k, dtype=np.float64)
            for r in range(m_blk):
                o = row_start + r
                w_o = weights[o]
                if w_o == 0.0:
                    continue
                d_oc = 0.0 if (zero_self and o == cand) else np.float64(D_tile[r, j])
                d1_o = d1[o]
                d2_o = d2[o]
                if d_oc < d1_o:
                    d_xc_local += w_o * (d_oc - d1_o)
                elif d_oc < d2_o:
                    local_h[n1[o]] += w_o * (d_oc - d1_o)
                else:
                    local_h[n1[o]] += w_o * (d2_o - d1_o)
            for slot in range(k):
                delta_td_T[j, slot] += d_xc_local + local_h[slot]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _fused_simd_swap_numba(
        X: np.ndarray,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        d_xc: np.ndarray,
        delta_td_T: np.ndarray,
        metric_code: int,
    ) -> None:
        n = X.shape[0]
        d = X.shape[1]
        b = batch_cands.shape[0]
        k = delta_td_T.shape[1]
        for j in nb.prange(b):
            cand = batch_cands[j]
            d_xc_local = 0.0
            local_delta = np.zeros(k, dtype=np.float64)
            for o in range(n):
                w_o = weights[o]
                if w_o == 0.0:
                    continue
                if o == cand:
                    d_oc = 0.0
                elif metric_code == 0:
                    acc = 0.0
                    for u in range(d):
                        acc += abs(np.float64(X[o, u]) - np.float64(X[cand, u]))
                    d_oc = acc
                elif metric_code == 1:
                    mx = 0.0
                    for u in range(d):
                        diff = abs(np.float64(X[o, u]) - np.float64(X[cand, u]))
                        if diff > mx:
                            mx = diff
                    d_oc = mx
                else:
                    acc = 0.0
                    for u in range(d):
                        diff = np.float64(X[o, u]) - np.float64(X[cand, u])
                        acc += diff * diff
                    d_oc = acc if metric_code == 3 else math.sqrt(acc)
                d1_o = d1[o]
                d2_o = d2[o]
                if d_oc < d1_o:
                    d_xc_local += w_o * (d_oc - d1_o)
                    local_delta[n1[o]] += w_o * (d1_o - d2_o)
                elif d_oc < d2_o:
                    local_delta[n1[o]] += w_o * (d_oc - d2_o)
            d_xc[j] += d_xc_local
            for slot in range(k):
                delta_td_T[j, slot] += local_delta[slot]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _fused_simd_1medoid_costs_numba(
        X: np.ndarray,
        weights: np.ndarray,
        costs: np.ndarray,
        metric_code: int,
    ) -> None:
        n = X.shape[0]
        d = X.shape[1]
        for c in nb.prange(n):
            total = 0.0
            for o in range(n):
                w_o = weights[o]
                if w_o == 0.0 or o == c:
                    continue
                if metric_code == 0:
                    acc = 0.0
                    for u in range(d):
                        acc += abs(np.float64(X[o, u]) - np.float64(X[c, u]))
                    d_oc = acc
                elif metric_code == 1:
                    mx = 0.0
                    for u in range(d):
                        diff = abs(np.float64(X[o, u]) - np.float64(X[c, u]))
                        if diff > mx:
                            mx = diff
                    d_oc = mx
                else:
                    acc = 0.0
                    for u in range(d):
                        diff = np.float64(X[o, u]) - np.float64(X[c, u])
                        acc += diff * diff
                    d_oc = acc if metric_code == 3 else math.sqrt(acc)
                total += w_o * d_oc
            costs[c] = total

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _fused_simd_lagrangian_numba(
        X: np.ndarray,
        weights: np.ndarray,
        lam: np.ndarray,
        c_vec: np.ndarray,
        metric_code: int,
    ) -> None:
        n = X.shape[0]
        d = X.shape[1]
        for j in nb.prange(n):
            acc_c = 0.0
            for i in range(n):
                if i == j:
                    d_ij = 0.0
                elif metric_code == 0:
                    acc = 0.0
                    for u in range(d):
                        acc += abs(np.float64(X[i, u]) - np.float64(X[j, u]))
                    d_ij = acc
                elif metric_code == 1:
                    mx = 0.0
                    for u in range(d):
                        diff = abs(np.float64(X[i, u]) - np.float64(X[j, u]))
                        if diff > mx:
                            mx = diff
                    d_ij = mx
                else:
                    acc = 0.0
                    for u in range(d):
                        diff = np.float64(X[i, u]) - np.float64(X[j, u])
                        acc += diff * diff
                    d_ij = acc if metric_code == 3 else math.sqrt(acc)
                v = weights[i] * d_ij - lam[i]
                if v < 0.0:
                    acc_c += v
            c_vec[j] = acc_c

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _fused_simd_swap_chunked_numba(
        X: np.ndarray,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        chunk_d_xc: np.ndarray,
        chunk_rem: np.ndarray,
        chunk_delta_T: np.ndarray,
        metric_code: int,
    ) -> None:
        n = X.shape[0]
        d = X.shape[1]
        b = batch_cands.shape[0]
        k = chunk_delta_T.shape[2]
        n_chunks = chunk_d_xc.shape[0]
        for ch in nb.prange(n_chunks):
            o_start = (ch * n) // n_chunks
            o_end = ((ch + 1) * n) // n_chunks
            local_rem = np.zeros(k, dtype=np.float64)
            for o in range(o_start, o_end):
                w_o = weights[o]
                if w_o != 0.0:
                    local_rem[n1[o]] += w_o * (d2[o] - d1[o])
            for slot in range(k):
                chunk_rem[ch, slot] = local_rem[slot]
            for j in range(b):
                cand = batch_cands[j]
                d_xc_local = 0.0
                local_delta = np.zeros(k, dtype=np.float64)
                for o in range(o_start, o_end):
                    w_o = weights[o]
                    if w_o == 0.0:
                        continue
                    if o == cand:
                        d_oc = 0.0
                    elif metric_code == 0:
                        acc = 0.0
                        for u in range(d):
                            acc += abs(np.float64(X[o, u]) - np.float64(X[cand, u]))
                        d_oc = acc
                    elif metric_code == 1:
                        mx = 0.0
                        for u in range(d):
                            diff = abs(np.float64(X[o, u]) - np.float64(X[cand, u]))
                            if diff > mx:
                                mx = diff
                        d_oc = mx
                    else:
                        acc = 0.0
                        for u in range(d):
                            diff = np.float64(X[o, u]) - np.float64(X[cand, u])
                            acc += diff * diff
                        d_oc = acc if metric_code == 3 else math.sqrt(acc)
                    d1_o = d1[o]
                    d2_o = d2[o]
                    if d_oc < d1_o:
                        d_xc_local += w_o * (d_oc - d1_o)
                        local_delta[n1[o]] += w_o * (d1_o - d2_o)
                    elif d_oc < d2_o:
                        local_delta[n1[o]] += w_o * (d_oc - d2_o)
                chunk_d_xc[ch, j] = d_xc_local
                for slot in range(k):
                    chunk_delta_T[ch, j, slot] = local_delta[slot]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _fused_simd_cosine_swap_numba(
        U64: np.ndarray,
        zero_mask: np.ndarray,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        d_xc: np.ndarray,
        delta_td_T: np.ndarray,
    ) -> None:
        n = U64.shape[0]
        d = U64.shape[1]
        b = batch_cands.shape[0]
        k = delta_td_T.shape[1]
        for j in nb.prange(b):
            cand = batch_cands[j]
            zc = zero_mask[cand]
            d_xc_local = 0.0
            local_delta = np.zeros(k, dtype=np.float64)
            for o in range(n):
                w_o = weights[o]
                if w_o == 0.0:
                    continue
                if o == cand:
                    d_oc = 0.0
                elif zc or zero_mask[o]:
                    d_oc = 0.0 if (zc and zero_mask[o]) else 1.0
                else:
                    dot = 0.0
                    for u in range(d):
                        dot += U64[o, u] * U64[cand, u]
                    if dot > 1.0:
                        dot = 1.0
                    elif dot < -1.0:
                        dot = -1.0
                    d_oc = 1.0 - dot
                    if d_oc < 0.0:
                        d_oc = 0.0
                    elif d_oc > 2.0:
                        d_oc = 2.0
                d1_o = d1[o]
                d2_o = d2[o]
                if d_oc < d1_o:
                    d_xc_local += w_o * (d_oc - d1_o)
                    local_delta[n1[o]] += w_o * (d1_o - d2_o)
                elif d_oc < d2_o:
                    local_delta[n1[o]] += w_o * (d_oc - d2_o)
            d_xc[j] += d_xc_local
            for slot in range(k):
                delta_td_T[j, slot] += local_delta[slot]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _fused_simd_cosine_swap_chunked_numba(
        U64: np.ndarray,
        zero_mask: np.ndarray,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        chunk_d_xc: np.ndarray,
        chunk_rem: np.ndarray,
        chunk_delta_T: np.ndarray,
    ) -> None:
        n = U64.shape[0]
        d = U64.shape[1]
        b = batch_cands.shape[0]
        k = chunk_delta_T.shape[2]
        n_chunks = chunk_d_xc.shape[0]
        for ch in nb.prange(n_chunks):
            o_start = (ch * n) // n_chunks
            o_end = ((ch + 1) * n) // n_chunks
            local_rem = np.zeros(k, dtype=np.float64)
            for o in range(o_start, o_end):
                w_o = weights[o]
                if w_o != 0.0:
                    local_rem[n1[o]] += w_o * (d2[o] - d1[o])
            for slot in range(k):
                chunk_rem[ch, slot] = local_rem[slot]
            for j in range(b):
                cand = batch_cands[j]
                zc = zero_mask[cand]
                d_xc_local = 0.0
                local_delta = np.zeros(k, dtype=np.float64)
                for o in range(o_start, o_end):
                    w_o = weights[o]
                    if w_o == 0.0:
                        continue
                    if o == cand:
                        d_oc = 0.0
                    elif zc or zero_mask[o]:
                        d_oc = 0.0 if (zc and zero_mask[o]) else 1.0
                    else:
                        dot = 0.0
                        for u in range(d):
                            dot += U64[o, u] * U64[cand, u]
                        if dot > 1.0:
                            dot = 1.0
                        elif dot < -1.0:
                            dot = -1.0
                        d_oc = 1.0 - dot
                        if d_oc < 0.0:
                            d_oc = 0.0
                        elif d_oc > 2.0:
                            d_oc = 2.0
                    d1_o = d1[o]
                    d2_o = d2[o]
                    if d_oc < d1_o:
                        d_xc_local += w_o * (d_oc - d1_o)
                        local_delta[n1[o]] += w_o * (d1_o - d2_o)
                    elif d_oc < d2_o:
                        local_delta[n1[o]] += w_o * (d_oc - d2_o)
                chunk_d_xc[ch, j] = d_xc_local
                for slot in range(k):
                    chunk_delta_T[ch, j, slot] = local_delta[slot]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _fused_simd_swap_direct_numba(
        X: np.ndarray,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        d_xc: np.ndarray,
        delta_td_T: np.ndarray,
        metric_code: int,
    ) -> None:
        n = X.shape[0]
        d = X.shape[1]
        b = batch_cands.shape[0]
        k = delta_td_T.shape[1]
        for j in nb.prange(b):
            cand = batch_cands[j]
            d_xc_local = 0.0
            local_h = np.zeros(k, dtype=np.float64)
            for o in range(n):
                w_o = weights[o]
                if w_o == 0.0:
                    continue
                if o == cand:
                    d_oc = 0.0
                elif metric_code == 0:
                    acc = 0.0
                    for u in range(d):
                        acc += abs(np.float64(X[o, u]) - np.float64(X[cand, u]))
                    d_oc = acc
                elif metric_code == 1:
                    mx = 0.0
                    for u in range(d):
                        diff = abs(np.float64(X[o, u]) - np.float64(X[cand, u]))
                        if diff > mx:
                            mx = diff
                    d_oc = mx
                else:
                    acc = 0.0
                    for u in range(d):
                        diff = np.float64(X[o, u]) - np.float64(X[cand, u])
                        acc += diff * diff
                    d_oc = acc if metric_code == 3 else math.sqrt(acc)
                d1_o = d1[o]
                d2_o = d2[o]
                if d_oc < d1_o:
                    d_xc_local += w_o * (d_oc - d1_o)
                elif d_oc < d2_o:
                    local_h[n1[o]] += w_o * (d_oc - d1_o)
                else:
                    local_h[n1[o]] += w_o * (d2_o - d1_o)
            d_xc[j] += d_xc_local
            for slot in range(k):
                delta_td_T[j, slot] += local_h[slot]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _fused_simd_swap_chunked_direct_numba(
        X: np.ndarray,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        chunk_d_xc: np.ndarray,
        chunk_delta_T: np.ndarray,
        metric_code: int,
    ) -> None:
        n = X.shape[0]
        d = X.shape[1]
        b = batch_cands.shape[0]
        k = chunk_delta_T.shape[2]
        n_chunks = chunk_d_xc.shape[0]
        for ch in nb.prange(n_chunks):
            o_start = (ch * n) // n_chunks
            o_end = ((ch + 1) * n) // n_chunks
            for j in range(b):
                cand = batch_cands[j]
                d_xc_local = 0.0
                local_h = np.zeros(k, dtype=np.float64)
                for o in range(o_start, o_end):
                    w_o = weights[o]
                    if w_o == 0.0:
                        continue
                    if o == cand:
                        d_oc = 0.0
                    elif metric_code == 0:
                        acc = 0.0
                        for u in range(d):
                            acc += abs(np.float64(X[o, u]) - np.float64(X[cand, u]))
                        d_oc = acc
                    elif metric_code == 1:
                        mx = 0.0
                        for u in range(d):
                            diff = abs(np.float64(X[o, u]) - np.float64(X[cand, u]))
                            if diff > mx:
                                mx = diff
                        d_oc = mx
                    else:
                        acc = 0.0
                        for u in range(d):
                            diff = np.float64(X[o, u]) - np.float64(X[cand, u])
                            acc += diff * diff
                        d_oc = acc if metric_code == 3 else math.sqrt(acc)
                    d1_o = d1[o]
                    d2_o = d2[o]
                    if d_oc < d1_o:
                        d_xc_local += w_o * (d_oc - d1_o)
                    elif d_oc < d2_o:
                        local_h[n1[o]] += w_o * (d_oc - d1_o)
                    else:
                        local_h[n1[o]] += w_o * (d2_o - d1_o)
                chunk_d_xc[ch, j] = d_xc_local
                for slot in range(k):
                    chunk_delta_T[ch, j, slot] = local_h[slot]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _fused_simd_cosine_swap_direct_numba(
        U64: np.ndarray,
        zero_mask: np.ndarray,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        d_xc: np.ndarray,
        delta_td_T: np.ndarray,
    ) -> None:
        n = U64.shape[0]
        d = U64.shape[1]
        b = batch_cands.shape[0]
        k = delta_td_T.shape[1]
        for j in nb.prange(b):
            cand = batch_cands[j]
            zc = zero_mask[cand]
            d_xc_local = 0.0
            local_h = np.zeros(k, dtype=np.float64)
            for o in range(n):
                w_o = weights[o]
                if w_o == 0.0:
                    continue
                if o == cand:
                    d_oc = 0.0
                elif zc or zero_mask[o]:
                    d_oc = 0.0 if (zc and zero_mask[o]) else 1.0
                else:
                    dot = 0.0
                    for u in range(d):
                        dot += U64[o, u] * U64[cand, u]
                    if dot > 1.0:
                        dot = 1.0
                    elif dot < -1.0:
                        dot = -1.0
                    d_oc = 1.0 - dot
                    if d_oc < 0.0:
                        d_oc = 0.0
                    elif d_oc > 2.0:
                        d_oc = 2.0
                d1_o = d1[o]
                d2_o = d2[o]
                if d_oc < d1_o:
                    d_xc_local += w_o * (d_oc - d1_o)
                elif d_oc < d2_o:
                    local_h[n1[o]] += w_o * (d_oc - d1_o)
                else:
                    local_h[n1[o]] += w_o * (d2_o - d1_o)
            d_xc[j] += d_xc_local
            for slot in range(k):
                delta_td_T[j, slot] += local_h[slot]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _fused_simd_cosine_swap_chunked_direct_numba(
        U64: np.ndarray,
        zero_mask: np.ndarray,
        batch_cands: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        chunk_d_xc: np.ndarray,
        chunk_delta_T: np.ndarray,
    ) -> None:
        n = U64.shape[0]
        d = U64.shape[1]
        b = batch_cands.shape[0]
        k = chunk_delta_T.shape[2]
        n_chunks = chunk_d_xc.shape[0]
        for ch in nb.prange(n_chunks):
            o_start = (ch * n) // n_chunks
            o_end = ((ch + 1) * n) // n_chunks
            for j in range(b):
                cand = batch_cands[j]
                zc = zero_mask[cand]
                d_xc_local = 0.0
                local_h = np.zeros(k, dtype=np.float64)
                for o in range(o_start, o_end):
                    w_o = weights[o]
                    if w_o == 0.0:
                        continue
                    if o == cand:
                        d_oc = 0.0
                    elif zc or zero_mask[o]:
                        d_oc = 0.0 if (zc and zero_mask[o]) else 1.0
                    else:
                        dot = 0.0
                        for u in range(d):
                            dot += U64[o, u] * U64[cand, u]
                        if dot > 1.0:
                            dot = 1.0
                        elif dot < -1.0:
                            dot = -1.0
                        d_oc = 1.0 - dot
                        if d_oc < 0.0:
                            d_oc = 0.0
                        elif d_oc > 2.0:
                            d_oc = 2.0
                    d1_o = d1[o]
                    d2_o = d2[o]
                    if d_oc < d1_o:
                        d_xc_local += w_o * (d_oc - d1_o)
                    elif d_oc < d2_o:
                        local_h[n1[o]] += w_o * (d_oc - d1_o)
                    else:
                        local_h[n1[o]] += w_o * (d2_o - d1_o)
                chunk_d_xc[ch, j] = d_xc_local
                for slot in range(k):
                    chunk_delta_T[ch, j, slot] = local_h[slot]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _fused_simd_cosine_1medoid_numba(
        U64: np.ndarray,
        zero_mask: np.ndarray,
        weights: np.ndarray,
        costs: np.ndarray,
    ) -> None:
        n = U64.shape[0]
        d = U64.shape[1]
        for c in nb.prange(n):
            zc = zero_mask[c]
            total = 0.0
            for o in range(n):
                w_o = weights[o]
                if w_o == 0.0 or o == c:
                    continue
                if zc or zero_mask[o]:
                    d_oc = 0.0 if (zc and zero_mask[o]) else 1.0
                else:
                    dot = 0.0
                    for u in range(d):
                        dot += U64[o, u] * U64[c, u]
                    if dot > 1.0:
                        dot = 1.0
                    elif dot < -1.0:
                        dot = -1.0
                    d_oc = 1.0 - dot
                    if d_oc < 0.0:
                        d_oc = 0.0
                    elif d_oc > 2.0:
                        d_oc = 2.0
                total += w_o * d_oc
            costs[c] = total

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _fused_simd_cosine_lagrangian_numba(
        U64: np.ndarray,
        zero_mask: np.ndarray,
        weights: np.ndarray,
        lam: np.ndarray,
        c_vec: np.ndarray,
    ) -> None:
        n = U64.shape[0]
        d = U64.shape[1]
        for j in nb.prange(n):
            zj = zero_mask[j]
            acc_c = 0.0
            for i in range(n):
                if i == j:
                    d_ij = 0.0
                elif zj or zero_mask[i]:
                    d_ij = 0.0 if (zj and zero_mask[i]) else 1.0
                else:
                    dot = 0.0
                    for u in range(d):
                        dot += U64[i, u] * U64[j, u]
                    if dot > 1.0:
                        dot = 1.0
                    elif dot < -1.0:
                        dot = -1.0
                    d_ij = 1.0 - dot
                    if d_ij < 0.0:
                        d_ij = 0.0
                    elif d_ij > 2.0:
                        d_ij = 2.0
                v = weights[i] * d_ij - lam[i]
                if v < 0.0:
                    acc_c += v
            c_vec[j] = acc_c

    @nb.njit(fastmath=False, cache=True)
    def exact_1medoid_small_numba(
        X: np.ndarray,
        weights: np.ndarray,
        metric_code: int,
    ) -> tuple[int, float]:
        m = X.shape[0]
        d = X.shape[1]
        costs = np.zeros(m, dtype=np.float64)
        for a in range(m):
            wa = weights[a]
            for b in range(a + 1, m):
                wb = weights[b]
                if wa == 0.0 and wb == 0.0:
                    continue
                if metric_code == 0:
                    acc = 0.0
                    for u in range(d):
                        acc += abs(np.float64(X[a, u]) - np.float64(X[b, u]))
                    d_ab = acc
                elif metric_code == 1:
                    mx = 0.0
                    for u in range(d):
                        diff = abs(np.float64(X[a, u]) - np.float64(X[b, u]))
                        if diff > mx:
                            mx = diff
                    d_ab = mx
                else:
                    acc = 0.0
                    for u in range(d):
                        diff = np.float64(X[a, u]) - np.float64(X[b, u])
                        acc += diff * diff
                    d_ab = acc if metric_code == 3 else math.sqrt(acc)
                costs[a] += wb * d_ab
                costs[b] += wa * d_ab
        best_idx = 0
        best_cost = costs[0]
        for i in range(1, m):
            if costs[i] < best_cost:
                best_cost = costs[i]
                best_idx = i
        return best_idx, best_cost

    @nb.njit(fastmath=False, cache=True)
    def _trimed_prune_step_numba(
        d_p: np.ndarray,
        w: np.ndarray,
        e_p: float,
        total_w: float,
        prune_thr: float,
        lb: np.ndarray,
        active: np.ndarray,
        pref_w: np.ndarray,
        pref_wd: np.ndarray,
    ) -> int:
        m = d_p.shape[0]
        any_act = False
        for i in range(m):
            if active[i]:
                val = abs(e_p - total_w * d_p[i])
                if val > lb[i]:
                    lb[i] = val
                if lb[i] >= prune_thr:
                    active[i] = False
                else:
                    any_act = True
        if not any_act:
            return -1

        order = np.argsort(d_p, kind="mergesort")
        pref_w[0] = 0.0
        pref_wd[0] = 0.0
        pw = 0.0
        pwd = 0.0
        for t in range(m):
            idx = order[t]
            wt = w[idx]
            dt = d_p[idx]
            pw += wt
            pwd += wt * dt
            pref_w[t + 1] = pw
            pref_wd[t + 1] = pwd

        best_next = -1
        best_next_lb = np.inf
        for i in range(m):
            if not active[i]:
                continue
            r = d_p[i]
            lo = 0
            hi = m
            while lo < hi:
                mid = (lo + hi) >> 1
                if d_p[order[mid]] <= r:
                    lo = mid + 1
                else:
                    hi = mid
            lb_tight = pwd - 2.0 * pref_wd[lo] + r * (2.0 * pref_w[lo] - total_w)
            if lb_tight > lb[i]:
                lb[i] = lb_tight
            if lb[i] >= prune_thr:
                active[i] = False
            else:
                if lb[i] < best_next_lb:
                    best_next_lb = lb[i]
                    best_next = i
        return best_next

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def batched_1medoid_small_features_numba(
        X: np.ndarray,
        offsets: np.ndarray,
        ordered_idx: np.ndarray,
        weights: np.ndarray,
        metric_code: int,
        max_cluster_size: int,
        best_medoids: np.ndarray,
        best_costs: np.ndarray,
        handled_mask: np.ndarray,
    ) -> None:
        k = offsets.shape[0] - 1
        d = X.shape[1]
        for j in nb.prange(k):
            s = offsets[j]
            e = offsets[j + 1]
            m_j = e - s
            if m_j <= 0 or m_j > max_cluster_size:
                best_medoids[j] = -1
                best_costs[j] = np.nan
                handled_mask[j] = False
                continue
            if m_j == 1:
                best_medoids[j] = ordered_idx[s]
                best_costs[j] = 0.0
                handled_mask[j] = True
                continue
            w_sum = 0.0
            for a in range(m_j):
                w_sum += weights[ordered_idx[s + a]]
            if w_sum <= 0.0:
                best_medoids[j] = ordered_idx[s]
                best_costs[j] = 0.0
                handled_mask[j] = True
                continue
            costs = np.zeros(m_j, dtype=np.float64)
            for a in range(m_j):
                ia = ordered_idx[s + a]
                wa = weights[ia]
                for b in range(a + 1, m_j):
                    ib = ordered_idx[s + b]
                    wb = weights[ib]
                    if wa == 0.0 and wb == 0.0:
                        continue
                    if metric_code == 0:
                        acc = 0.0
                        for u in range(d):
                            acc += abs(np.float64(X[ia, u]) - np.float64(X[ib, u]))
                        d_ab = acc
                    elif metric_code == 1:
                        mx = 0.0
                        for u in range(d):
                            diff = abs(np.float64(X[ia, u]) - np.float64(X[ib, u]))
                            if diff > mx:
                                mx = diff
                        d_ab = mx
                    else:
                        acc = 0.0
                        for u in range(d):
                            diff = np.float64(X[ia, u]) - np.float64(X[ib, u])
                            acc += diff * diff
                        d_ab = acc if metric_code == 3 else math.sqrt(acc)
                    costs[a] += wb * d_ab
                    costs[b] += wa * d_ab
            best_a = 0
            best_c = costs[0]
            for a in range(1, m_j):
                if costs[a] < best_c:
                    best_c = costs[a]
                    best_a = a
            best_medoids[j] = ordered_idx[s + best_a]
            best_costs[j] = best_c
            handled_mask[j] = True

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def batched_1medoid_small_precomputed_numba(
        D: np.ndarray,
        offsets: np.ndarray,
        ordered_idx: np.ndarray,
        weights: np.ndarray,
        max_cluster_size: int,
        best_medoids: np.ndarray,
        best_costs: np.ndarray,
        handled_mask: np.ndarray,
    ) -> None:
        k = offsets.shape[0] - 1
        for j in nb.prange(k):
            s = offsets[j]
            e = offsets[j + 1]
            m_j = e - s
            if m_j <= 0 or m_j > max_cluster_size:
                best_medoids[j] = -1
                best_costs[j] = np.nan
                handled_mask[j] = False
                continue
            if m_j == 1:
                idx0 = ordered_idx[s]
                best_medoids[j] = idx0
                best_costs[j] = weights[idx0] * np.float64(D[idx0, idx0])
                handled_mask[j] = True
                continue
            w_sum = 0.0
            for a in range(m_j):
                w_sum += weights[ordered_idx[s + a]]
            if w_sum <= 0.0:
                best_medoids[j] = ordered_idx[s]
                best_costs[j] = 0.0
                handled_mask[j] = True
                continue
            best_a = 0
            best_c = np.inf
            for a in range(m_j):
                ia = ordered_idx[s + a]
                c_a = 0.0
                for b in range(m_j):
                    ib = ordered_idx[s + b]
                    wb = weights[ib]
                    if wb != 0.0:
                        c_a += wb * np.float64(D[ib, ia])
                if c_a < best_c:
                    best_c = c_a
                    best_a = a
            best_medoids[j] = ordered_idx[s + best_a]
            best_costs[j] = best_c
            handled_mask[j] = True

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def classic_pam_swap_deltas_numba(
        d_cands_T: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        weights: np.ndarray,
        delta_td_T: np.ndarray,
    ) -> None:
        m = d_cands_T.shape[0]
        n = d_cands_T.shape[1]
        k = delta_td_T.shape[1]
        for j in nb.prange(m):
            local_delta = np.zeros(k, dtype=np.float64)
            for o in range(n):
                w_o = weights[o]
                if w_o == 0.0:
                    continue
                d_oc = np.float64(d_cands_T[j, o])
                d1_o = d1[o]
                d2_o = d2[o]
                own = n1[o]
                g = w_o * (d_oc - d1_o) if d_oc < d1_o else 0.0
                d_min = d_oc if d_oc < d2_o else d2_o
                l_o = w_o * (d_min - d1_o)
                for slot in range(k):
                    local_delta[slot] += l_o if slot == own else g
            for slot in range(k):
                delta_td_T[j, slot] = local_delta[slot]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def build_init_gains_precomputed_numba(
        D_T: np.ndarray,
        cands: np.ndarray,
        cur_nearest: np.ndarray,
        weights: np.ndarray,
        gains: np.ndarray,
    ) -> None:
        m = cands.shape[0]
        n = D_T.shape[1]
        for j in nb.prange(m):
            c = cands[j]
            acc = 0.0
            for o in range(n):
                w_o = weights[o]
                if w_o == 0.0:
                    continue
                diff = cur_nearest[o] - np.float64(D_T[c, o])
                if diff > 0.0:
                    acc += w_o * diff
            gains[j] = acc

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def build_init_gains_block_numba(
        cols: np.ndarray,
        cur_nearest: np.ndarray,
        weights: np.ndarray,
        gains: np.ndarray,
    ) -> None:
        n = cols.shape[0]
        b = cols.shape[1]
        for j in nb.prange(b):
            acc = 0.0
            for o in range(n):
                w_o = weights[o]
                if w_o == 0.0:
                    continue
                diff = cur_nearest[o] - np.float64(cols[o, j])
                if diff > 0.0:
                    acc += w_o * diff
            gains[j] = acc

    @nb.njit(fastmath=False, cache=True)
    def _select_max_gain_numba(
        gains: np.ndarray,
        cands: np.ndarray,
        best_gain: float,
        best_cand: int,
        tie_tol: float,
    ) -> tuple[int, float]:
        for j in range(gains.shape[0]):
            g = float(gains[j])
            if g > best_gain + tie_tol:
                best_gain = g
                best_cand = int(cands[j])
        return best_cand, best_gain

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def bandit_accumulate_tile_numba(
        D_sub: np.ndarray,
        c0: int,
        d1_ref: np.ndarray,
        d2_ref: np.ndarray,
        a_ref: np.ndarray,
        n1_ref: np.ndarray,
        sigma_non: np.ndarray,
        q_non: np.ndarray,
        sigma_own: np.ndarray,
        q_own: np.ndarray,
    ) -> None:
        m_ref = D_sub.shape[0]
        b = D_sub.shape[1]
        n_chunks = (b + 7) // 8
        for ch in nb.prange(n_chunks):
            j_start = ch * 8
            j_end = j_start + 8
            if j_end > b:
                j_end = b
            for j in range(j_start, j_end):
                col_idx = c0 + j
                acc_sn = 0.0
                acc_qn = 0.0
                for r in range(m_ref):
                    a_r = a_ref[r]
                    if a_r == 0.0:
                        continue
                    d_oc = np.float64(D_sub[r, j])
                    d1_r = d1_ref[r]
                    if d_oc < d1_r:
                        z = a_r * (d_oc - d1_r)
                        acc_sn += z
                        acc_qn += z * z
                    else:
                        d2_r = d2_ref[r]
                        d_m = d_oc if d_oc < d2_r else d2_r
                        if d_m > d1_r:
                            dc = a_r * (d_m - d1_r)
                            s = n1_ref[r]
                            sigma_own[s, col_idx] += dc
                            q_own[s, col_idx] += dc * dc
                sigma_non[col_idx] += acc_sn
                q_non[col_idx] += acc_qn

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def bandit_eb_prune_numba(
        sigma_non: np.ndarray,
        q_non: np.ndarray,
        sigma_own: np.ndarray,
        q_own: np.ndarray,
        act_virt: np.ndarray,
        R_vec: np.ndarray,
        t_pulls: int,
        log_term: float,
        mu_hat: np.ndarray,
        keep: np.ndarray,
    ) -> None:
        k = act_virt.shape[0]
        m_act = act_virt.shape[1]
        ft = float(t_pulls)
        ftm1 = float(t_pulls - 1)
        n_chunks = (m_act + 7) // 8
        col_min_ucb = np.full(m_act, np.inf, dtype=np.float64)

        for ch in nb.prange(n_chunks):
            j_start = ch * 8
            j_end = j_start + 8
            if j_end > m_act:
                j_end = m_act
            for j in range(j_start, j_end):
                sn = sigma_non[j]
                qn = q_non[j]
                mn = np.inf
                for s in range(k):
                    if not act_virt[s, j]:
                        continue
                    s_val = sn + sigma_own[s, j]
                    q_val = qn + q_own[s, j]
                    mu = s_val / ft
                    mu_hat[s, j] = mu
                    var = (q_val - (s_val * s_val) / ft) / ftm1
                    if var < 0.0:
                        var = 0.0
                    ci = math.sqrt(2.0 * var * log_term / ft) + (7.0 * R_vec[s] * log_term) / (
                        3.0 * ftm1
                    )
                    u = mu + ci
                    if u < mn:
                        mn = u
                col_min_ucb[j] = mn

        best_ucb = np.inf
        for j in range(m_act):
            if col_min_ucb[j] < best_ucb:
                best_ucb = col_min_ucb[j]
        thresh = best_ucb if best_ucb < 0.0 else 0.0

        for ch in nb.prange(n_chunks):
            j_start = ch * 8
            j_end = j_start + 8
            if j_end > m_act:
                j_end = m_act
            for j in range(j_start, j_end):
                sn = sigma_non[j]
                qn = q_non[j]
                any_keep = False
                for s in range(k):
                    if not act_virt[s, j]:
                        continue
                    s_val = sn + sigma_own[s, j]
                    q_val = qn + q_own[s, j]
                    mu = mu_hat[s, j]
                    var = (q_val - (s_val * s_val) / ft) / ftm1
                    if var < 0.0:
                        var = 0.0
                    ci = math.sqrt(2.0 * var * log_term / ft) + (7.0 * R_vec[s] * log_term) / (
                        3.0 * ftm1
                    )
                    if (mu - ci) <= thresh:
                        any_keep = True
                    else:
                        act_virt[s, j] = False
                keep[j] = any_keep

    @nb.njit(fastmath=False, cache=True)
    def _trishell_pack_shells_numba(
        cl_start: np.ndarray,
        cl_end: np.ndarray,
        cl_sh_start: np.ndarray,
        cl_sh_end: np.ndarray,
        cl_w: np.ndarray,
        cl_d1: np.ndarray,
        cl_d2: np.ndarray,
        cl_rho1: np.ndarray,
        cl_rho2: np.ndarray,
        cl_rho_max: np.ndarray,
        cl_rho2_max: np.ndarray,
        cl_rem_loss: np.ndarray,
        sh_pt_start: np.ndarray,
        sh_pt_end: np.ndarray,
        sh_rho_min: np.ndarray,
        sh_rho_max: np.ndarray,
        sh_rho2_min: np.ndarray,
        sh_rho2_max: np.ndarray,
        sh_W: np.ndarray,
        sh_tau1: np.ndarray,
        sh_taup: np.ndarray,
        sh_rem_loss: np.ndarray,
    ) -> None:
        k = cl_start.shape[0]
        for j in range(k):
            s_c = cl_start[j]
            e_c = cl_end[j]
            m_j = e_c - s_c
            if m_j <= 0:
                cl_rho_max[j] = 0.0
                cl_rho2_max[j] = 0.0
                cl_rem_loss[j] = 0.0
                continue
            sh_s = cl_sh_start[j]
            sh_e = cl_sh_end[j]
            B_j = sh_e - sh_s
            c_rho_max = 0.0
            c_rho2_max = 0.0
            c_rem = 0.0
            for b in range(B_j):
                sh = sh_s + b
                pt_s = s_c + (b * m_j) // B_j
                pt_e = s_c + ((b + 1) * m_j) // B_j
                sh_pt_start[sh] = pt_s
                sh_pt_end[sh] = pt_e
                sh_rho_min[sh] = cl_rho1[pt_s]
                sh_rho_max[sh] = cl_rho1[pt_e - 1]
                if sh_rho_max[sh] > c_rho_max:
                    c_rho_max = sh_rho_max[sh]
                r2_min = np.inf
                r2_max = 0.0
                w_sum = 0.0
                t1 = 0.0
                tp = 0.0
                rem = 0.0
                for pos in range(pt_s, pt_e):
                    w_o = cl_w[pos]
                    r1_o = cl_rho1[pos]
                    r2_o = cl_rho2[pos]
                    d1_o = cl_d1[pos]
                    d2_o = cl_d2[pos]
                    if r2_o < r2_min:
                        r2_min = r2_o
                    if r2_o > r2_max:
                        r2_max = r2_o
                    w_sum += w_o
                    t1 += w_o * r1_o
                    tp += w_o * d1_o
                    rem += w_o * (d2_o - d1_o)
                sh_rho2_min[sh] = r2_min
                sh_rho2_max[sh] = r2_max
                sh_W[sh] = w_sum
                sh_tau1[sh] = t1
                sh_taup[sh] = tp
                sh_rem_loss[sh] = rem
                if r2_max > c_rho2_max:
                    c_rho2_max = r2_max
                c_rem += rem
            cl_rho_max[j] = c_rho_max
            cl_rho2_max[j] = c_rho2_max
            cl_rem_loss[j] = c_rem

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _trishell_compute_lb_numba(
        r_mat: np.ndarray,
        p: int,
        eps_scale: float,
        cl_start: np.ndarray,
        cl_end: np.ndarray,
        cl_sh_start: np.ndarray,
        cl_sh_end: np.ndarray,
        cl_rho_max: np.ndarray,
        cl_rho2_max: np.ndarray,
        cl_rem_loss: np.ndarray,
        sh_rho_min: np.ndarray,
        sh_rho_max: np.ndarray,
        sh_rho2_min: np.ndarray,
        sh_rho2_max: np.ndarray,
        sh_W: np.ndarray,
        sh_tau1: np.ndarray,
        sh_taup: np.ndarray,
        sh_rem_loss: np.ndarray,
        lb_mat: np.ndarray,
        g_cache: np.ndarray,
        g_state: np.ndarray,
    ) -> None:
        n_cand = r_mat.shape[0]
        k = r_mat.shape[1]
        for c_idx in nb.prange(n_cand):
            g_lb = np.zeros(k, dtype=np.float64)
            h_lb = np.zeros(k, dtype=np.float64)
            prefix_g = np.zeros(k, dtype=np.float64)
            suffix_g = np.zeros(k, dtype=np.float64)
            for j in range(k):
                if cl_start[j] >= cl_end[j]:
                    g_lb[j] = 0.0
                    h_lb[j] = 0.0
                    g_cache[j, c_idx] = 0.0
                    g_state[j, c_idx] = 1
                    continue
                r_j = r_mat[c_idx, j]
                c_rmax = cl_rho_max[j]
                c_r2max = cl_rho2_max[j]
                mx_r_c = r_j if r_j > c_rmax else c_rmax
                if mx_r_c < 1.0:
                    mx_r_c = 1.0
                eps_c = eps_scale * mx_r_c
                mx_own_c = mx_r_c if mx_r_c > c_r2max else c_r2max
                eps_own_c = eps_scale * mx_own_c

                zero_steal = r_j >= 2.0 * c_rmax + eps_c
                if zero_steal:
                    g_lb[j] = 0.0
                    g_cache[j, c_idx] = 0.0
                    g_state[j, c_idx] = 1
                    if r_j >= c_rmax + c_r2max + eps_own_c:
                        h_lb[j] = cl_rem_loss[j]
                        continue
                else:
                    g_state[j, c_idx] = 0

                g_sum = 0.0
                h_sum = 0.0
                for s in range(cl_sh_start[j], cl_sh_end[j]):
                    s_rmin = sh_rho_min[s]
                    s_rmax = sh_rho_max[s]
                    s_r2min = sh_rho2_min[s]
                    s_r2max = sh_rho2_max[s]
                    s_W = sh_W[s]
                    mx_s = r_j if r_j > s_rmax else s_rmax
                    if mx_s < 1.0:
                        mx_s = 1.0
                    eps_s = eps_scale * mx_s
                    r_lo = r_j - eps_s if r_j > eps_s else 0.0
                    r_hi = r_j + eps_s

                    if zero_steal or r_j >= 2.0 * s_rmax + eps_s:
                        lb_s = 0.0
                    elif r_j <= 2.0 * s_rmin - eps_s:
                        if p == 1:
                            a1 = s_W * r_lo - 2.0 * sh_tau1[s]
                            a2 = -s_W * r_hi
                            lb_s = a1 if a1 > a2 else a2
                        else:
                            lb_s = (
                                s_W * r_j * r_j
                                - 2.0 * r_j * sh_tau1[s]
                                - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s) * s_W
                            )
                        if lb_s > 0.0:
                            lb_s = 0.0
                    else:
                        if p == 1:
                            p1 = r_lo - 2.0 * s_rmax
                            p2 = -r_hi
                            psi_max = p1 if p1 > p2 else p2
                        else:
                            psi_max = (
                                r_j * r_j
                                - 2.0 * r_j * s_rmax
                                - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s)
                            )
                            if psi_max > 0.0:
                                psi_max = 0.0
                        b1 = -sh_taup[s]
                        b2 = s_W * psi_max
                        lb_s = b1 if b1 > b2 else b2
                        if lb_s > 0.0:
                            lb_s = 0.0

                    mx_own = mx_s if mx_s > s_r2max else s_r2max
                    eps_own = eps_scale * mx_own
                    if r_j >= s_rmax + s_r2max + eps_own:
                        hlb_s = sh_rem_loss[s]
                    elif r_j >= s_rmax + eps_own:
                        d_under = r_j - s_rmax - eps_own
                        if d_under < 0.0:
                            d_under = 0.0
                        if p == 2:
                            d_under = d_under * d_under
                            d2_min = s_r2min * s_r2min
                            d2_max = s_r2max * s_r2max
                        else:
                            d2_min = s_r2min
                            d2_max = s_r2max
                        gap2 = d2_max - d_under
                        if gap2 < 0.0:
                            gap2 = 0.0
                        c1 = lb_s
                        c2 = sh_rem_loss[s] - s_W * gap2
                        c3 = s_W * (d_under if d_under < d2_min else d2_min) - sh_taup[s]
                        hlb_s = c1
                        if c2 > hlb_s:
                            hlb_s = c2
                        if c3 > hlb_s:
                            hlb_s = c3
                    else:
                        hlb_s = lb_s

                    g_sum += lb_s
                    h_sum += hlb_s

                g_lb[j] = g_sum
                h_lb[j] = h_sum

            prefix_g[0] = 0.0
            for j in range(1, k):
                prefix_g[j] = prefix_g[j - 1] + g_lb[j - 1]
            suffix_g[k - 1] = 0.0
            for j in range(k - 2, -1, -1):
                suffix_g[j] = suffix_g[j + 1] + g_lb[j + 1]
            for i in range(k):
                lb_mat[i, c_idx] = prefix_g[i] + suffix_g[i] + h_lb[i]

    @nb.njit(fastmath=False, cache=True)
    def _eval_pair_feature_f64(
        X_cli: np.ndarray,
        X_cand: np.ndarray,
        z_cli: np.ndarray,
        z_cand: np.ndarray,
        o: int,
        c: int,
        metric_code: int,
        d: int,
    ) -> float:
        if metric_code == 4:
            if z_cli[o] or z_cand[c]:
                return 0.0 if (z_cli[o] and z_cand[c]) else 1.0
            dot = 0.0
            for u in range(d):
                dot += np.float64(X_cli[o, u]) * np.float64(X_cand[c, u])
            if dot > 1.0:
                dot = 1.0
            elif dot < -1.0:
                dot = -1.0
            val = 1.0 - dot
            if val < 0.0:
                return 0.0
            if val > 2.0:
                return 2.0
            return val
        if metric_code == 0:
            acc = 0.0
            for u in range(d):
                acc += abs(np.float64(X_cli[o, u]) - np.float64(X_cand[c, u]))
            return acc
        if metric_code == 1:
            mx = 0.0
            for u in range(d):
                diff = abs(np.float64(X_cli[o, u]) - np.float64(X_cand[c, u]))
                if diff > mx:
                    mx = diff
            return mx
        acc = 0.0
        for u in range(d):
            diff = np.float64(X_cli[o, u]) - np.float64(X_cand[c, u])
            acc += diff * diff
        return acc if metric_code == 3 else math.sqrt(acc)

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _trishell_eval_batch_features_numba(
        X_cli: np.ndarray,
        X_cand: np.ndarray,
        z_cli: np.ndarray,
        z_cand: np.ndarray,
        metric_code: int,
        same_space: bool,
        cand_orig_idx: np.ndarray,
        slot: int,
        b_surv: np.ndarray,
        r_mat: np.ndarray,
        removal_loss_slot: float,
        eps_scale: float,
        cl_orig_idx: np.ndarray,
        cl_w: np.ndarray,
        cl_d1: np.ndarray,
        cl_d2: np.ndarray,
        cl_rho1: np.ndarray,
        cl_rho2: np.ndarray,
        cl_start: np.ndarray,
        cl_end: np.ndarray,
        cl_sh_start: np.ndarray,
        cl_sh_end: np.ndarray,
        cl_rho_max: np.ndarray,
        cl_rho2_max: np.ndarray,
        cl_rem_loss: np.ndarray,
        sh_pt_start: np.ndarray,
        sh_pt_end: np.ndarray,
        sh_rho_max: np.ndarray,
        sh_rho2_max: np.ndarray,
        sh_rem_loss: np.ndarray,
        g_cache: np.ndarray,
        g_state: np.ndarray,
        delta_vals: np.ndarray,
        eval_counts: np.ndarray,
    ) -> None:
        m_surv = b_surv.shape[0]
        k = r_mat.shape[1]
        d = X_cli.shape[1]
        _ = removal_loss_slot
        for idx in nb.prange(m_surv):
            c_idx = b_surv[idx]
            cand_orig = cand_orig_idx[c_idx]
            n_eval = 0

            # 1. Owner h_slot(cand) accumulated directly from 0.0 (zero rem_loss cancellation)
            h_val = 0.0
            if cl_start[slot] < cl_end[slot]:
                r_slot = r_mat[c_idx, slot]
                mx_own_c = r_slot if r_slot > cl_rho_max[slot] else cl_rho_max[slot]
                if cl_rho2_max[slot] > mx_own_c:
                    mx_own_c = cl_rho2_max[slot]
                if mx_own_c < 1.0:
                    mx_own_c = 1.0
                eps_own_c = eps_scale * mx_own_c
                if r_slot >= cl_rho_max[slot] + cl_rho2_max[slot] + eps_own_c:
                    h_val = cl_rem_loss[slot]
                else:
                    for sh in range(cl_sh_start[slot], cl_sh_end[slot]):
                        mx_sh = r_slot if r_slot > sh_rho_max[sh] else sh_rho_max[sh]
                        if sh_rho2_max[sh] > mx_sh:
                            mx_sh = sh_rho2_max[sh]
                        if mx_sh < 1.0:
                            mx_sh = 1.0
                        eps_sh = eps_scale * mx_sh
                        if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh:
                            h_val += sh_rem_loss[sh]
                            continue
                        for pos in range(sh_pt_start[sh], sh_pt_end[sh]):
                            d1_o = cl_d1[pos]
                            d2_o = cl_d2[pos]
                            if cl_rho1[pos] + cl_rho2[pos] <= r_slot - eps_sh:
                                h_val += cl_w[pos] * (d2_o - d1_o)
                                continue
                            o = cl_orig_idx[pos]
                            d_oc = (
                                0.0
                                if (same_space and o == cand_orig)
                                else _eval_pair_feature_f64(
                                    X_cli, X_cand, z_cli, z_cand, o, cand_orig, metric_code, d
                                )
                            )
                            n_eval += 1
                            d_use = d_oc if d_oc < d2_o else d2_o
                            h_val += cl_w[pos] * (d_use - d1_o)

            # 2. Non-owner g_j(cand) for j != slot
            g_total = 0.0
            for j in range(k):
                if j == slot:
                    continue
                if g_state[j, c_idx] == 1:
                    g_total += g_cache[j, c_idx]
                    continue
                s_j = cl_start[j]
                e_j = cl_end[j]
                r_j = r_mat[c_idx, j]
                mx_j = r_j if r_j > cl_rho_max[j] else cl_rho_max[j]
                if mx_j < 1.0:
                    mx_j = 1.0
                eps_j = eps_scale * mx_j
                thr_non = 0.5 * (r_j - eps_j)
                lo = s_j
                hi = e_j
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if cl_rho1[mid] <= thr_non:
                        lo = mid + 1
                    else:
                        hi = mid
                g_j = 0.0
                for pos in range(lo, e_j):
                    o = cl_orig_idx[pos]
                    d_oc = (
                        0.0
                        if (same_space and o == cand_orig)
                        else _eval_pair_feature_f64(
                            X_cli, X_cand, z_cli, z_cand, o, cand_orig, metric_code, d
                        )
                    )
                    n_eval += 1
                    d1_o = cl_d1[pos]
                    if d_oc < d1_o:
                        g_j += cl_w[pos] * (d_oc - d1_o)
                g_cache[j, c_idx] = g_j
                g_state[j, c_idx] = 1
                g_total += g_j

            delta_vals[idx] = h_val + g_total
            eval_counts[idx] = n_eval

    @nb.njit(fastmath=False, cache=True)
    def _trishell_eval_batch_features_seq_numba(
        X_cli: np.ndarray,
        X_cand: np.ndarray,
        z_cli: np.ndarray,
        z_cand: np.ndarray,
        metric_code: int,
        same_space: bool,
        cand_orig_idx: np.ndarray,
        slot: int,
        b_surv: np.ndarray,
        r_mat: np.ndarray,
        removal_loss_slot: float,
        eps_scale: float,
        cl_orig_idx: np.ndarray,
        cl_w: np.ndarray,
        cl_d1: np.ndarray,
        cl_d2: np.ndarray,
        cl_rho1: np.ndarray,
        cl_rho2: np.ndarray,
        cl_start: np.ndarray,
        cl_end: np.ndarray,
        cl_sh_start: np.ndarray,
        cl_sh_end: np.ndarray,
        cl_rho_max: np.ndarray,
        cl_rho2_max: np.ndarray,
        cl_rem_loss: np.ndarray,
        sh_pt_start: np.ndarray,
        sh_pt_end: np.ndarray,
        sh_rho_max: np.ndarray,
        sh_rho2_max: np.ndarray,
        sh_rem_loss: np.ndarray,
        g_cache: np.ndarray,
        g_state: np.ndarray,
        delta_vals: np.ndarray,
        eval_counts: np.ndarray,
    ) -> None:
        m_surv = b_surv.shape[0]
        k = r_mat.shape[1]
        d = X_cli.shape[1]
        _ = removal_loss_slot
        for idx in range(m_surv):
            c_idx = b_surv[idx]
            cand_orig = cand_orig_idx[c_idx]
            n_eval = 0

            h_val = 0.0
            if cl_start[slot] < cl_end[slot]:
                r_slot = r_mat[c_idx, slot]
                mx_own_c = r_slot if r_slot > cl_rho_max[slot] else cl_rho_max[slot]
                if cl_rho2_max[slot] > mx_own_c:
                    mx_own_c = cl_rho2_max[slot]
                if mx_own_c < 1.0:
                    mx_own_c = 1.0
                eps_own_c = eps_scale * mx_own_c
                if r_slot >= cl_rho_max[slot] + cl_rho2_max[slot] + eps_own_c:
                    h_val = cl_rem_loss[slot]
                else:
                    for sh in range(cl_sh_start[slot], cl_sh_end[slot]):
                        mx_sh = r_slot if r_slot > sh_rho_max[sh] else sh_rho_max[sh]
                        if sh_rho2_max[sh] > mx_sh:
                            mx_sh = sh_rho2_max[sh]
                        if mx_sh < 1.0:
                            mx_sh = 1.0
                        eps_sh = eps_scale * mx_sh
                        if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh:
                            h_val += sh_rem_loss[sh]
                            continue
                        for pos in range(sh_pt_start[sh], sh_pt_end[sh]):
                            d1_o = cl_d1[pos]
                            d2_o = cl_d2[pos]
                            if cl_rho1[pos] + cl_rho2[pos] <= r_slot - eps_sh:
                                h_val += cl_w[pos] * (d2_o - d1_o)
                                continue
                            o = cl_orig_idx[pos]
                            d_oc = (
                                0.0
                                if (same_space and o == cand_orig)
                                else _eval_pair_feature_f64(
                                    X_cli, X_cand, z_cli, z_cand, o, cand_orig, metric_code, d
                                )
                            )
                            n_eval += 1
                            d_use = d_oc if d_oc < d2_o else d2_o
                            h_val += cl_w[pos] * (d_use - d1_o)

            g_total = 0.0
            for j in range(k):
                if j == slot:
                    continue
                if g_state[j, c_idx] == 1:
                    g_total += g_cache[j, c_idx]
                    continue
                s_j = cl_start[j]
                e_j = cl_end[j]
                r_j = r_mat[c_idx, j]
                mx_j = r_j if r_j > cl_rho_max[j] else cl_rho_max[j]
                if mx_j < 1.0:
                    mx_j = 1.0
                eps_j = eps_scale * mx_j
                thr_non = 0.5 * (r_j - eps_j)
                lo = s_j
                hi = e_j
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if cl_rho1[mid] <= thr_non:
                        lo = mid + 1
                    else:
                        hi = mid
                g_j = 0.0
                for pos in range(lo, e_j):
                    o = cl_orig_idx[pos]
                    d_oc = (
                        0.0
                        if (same_space and o == cand_orig)
                        else _eval_pair_feature_f64(
                            X_cli, X_cand, z_cli, z_cand, o, cand_orig, metric_code, d
                        )
                    )
                    n_eval += 1
                    d1_o = cl_d1[pos]
                    if d_oc < d1_o:
                        g_j += cl_w[pos] * (d_oc - d1_o)
                g_cache[j, c_idx] = g_j
                g_state[j, c_idx] = 1
                g_total += g_j

            delta_vals[idx] = h_val + g_total
            eval_counts[idx] = n_eval

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _trishell_eval_range_par_features_numba(
        X_cli: np.ndarray,
        X_cand: np.ndarray,
        z_cli: np.ndarray,
        z_cand: np.ndarray,
        metric_code: int,
        same_space: bool,
        cand_orig: int,
        pt_start: int,
        pt_end: int,
        is_owner: bool,
        r_val: float,
        eps_val: float,
        cl_orig_idx: np.ndarray,
        cl_w: np.ndarray,
        cl_d_ref: np.ndarray,
        cl_d1: np.ndarray,
        cl_rho1: np.ndarray,
        cl_rho2: np.ndarray,
    ) -> tuple[float, int]:
        m_pts = pt_end - pt_start
        d = X_cli.shape[1]
        n_ch = 32 if m_pts >= 1024 else (m_pts + 31) // 32
        if n_ch < 1:
            n_ch = 1
        ch_sum = np.zeros(n_ch, dtype=np.float64)
        ch_eval = np.zeros(n_ch, dtype=np.int64)
        for ch in nb.prange(n_ch):
            p0 = pt_start + (ch * m_pts) // n_ch
            p1 = pt_start + ((ch + 1) * m_pts) // n_ch
            acc = 0.0
            ev = 0
            for pos in range(p0, p1):
                if is_owner:
                    d1_o = cl_d1[pos]
                    d2_o = cl_d_ref[pos]
                    if cl_rho1[pos] + cl_rho2[pos] <= r_val - eps_val:
                        acc += cl_w[pos] * (d2_o - d1_o)
                        continue
                    o = cl_orig_idx[pos]
                    d_oc = (
                        0.0
                        if (same_space and o == cand_orig)
                        else _eval_pair_feature_f64(
                            X_cli, X_cand, z_cli, z_cand, o, cand_orig, metric_code, d
                        )
                    )
                    ev += 1
                    d_use = d_oc if d_oc < d2_o else d2_o
                    acc += cl_w[pos] * (d_use - d1_o)
                else:
                    o = cl_orig_idx[pos]
                    d_oc = (
                        0.0
                        if (same_space and o == cand_orig)
                        else _eval_pair_feature_f64(
                            X_cli, X_cand, z_cli, z_cand, o, cand_orig, metric_code, d
                        )
                    )
                    ev += 1
                    d_ref = cl_d_ref[pos]
                    if d_oc < d_ref:
                        acc += cl_w[pos] * (d_oc - d_ref)
            ch_sum[ch] = acc
            ch_eval[ch] = ev
        tot = 0.0
        tot_ev = 0
        for ch in range(n_ch):
            tot += ch_sum[ch]
            tot_ev += ch_eval[ch]
        return tot, tot_ev

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _trishell_eval_nonowner_par_k_features_numba(
        X_cli: np.ndarray,
        X_cand: np.ndarray,
        z_cli: np.ndarray,
        z_cand: np.ndarray,
        metric_code: int,
        same_space: bool,
        cand_orig: int,
        slot: int,
        c_idx: int,
        r_mat: np.ndarray,
        eps_scale: float,
        cl_orig_idx: np.ndarray,
        cl_w: np.ndarray,
        cl_d1: np.ndarray,
        cl_rho1: np.ndarray,
        cl_start: np.ndarray,
        cl_end: np.ndarray,
        cl_rho_max: np.ndarray,
        g_cache: np.ndarray,
        g_state: np.ndarray,
    ) -> int:
        k = r_mat.shape[1]
        d = X_cli.shape[1]
        eval_per_k = np.zeros(k, dtype=np.int64)
        for j in nb.prange(k):
            if j == slot or g_state[j, c_idx] == 1:
                continue
            s_j = cl_start[j]
            e_j = cl_end[j]
            r_j = r_mat[c_idx, j]
            mx_j = r_j if r_j > cl_rho_max[j] else cl_rho_max[j]
            if mx_j < 1.0:
                mx_j = 1.0
            eps_j = eps_scale * mx_j
            thr_non = 0.5 * (r_j - eps_j)
            lo = s_j
            hi = e_j
            while lo < hi:
                mid = (lo + hi) >> 1
                if cl_rho1[mid] <= thr_non:
                    lo = mid + 1
                else:
                    hi = mid
            g_j = 0.0
            ev = 0
            for pos in range(lo, e_j):
                o = cl_orig_idx[pos]
                d_oc = (
                    0.0
                    if (same_space and o == cand_orig)
                    else _eval_pair_feature_f64(
                        X_cli, X_cand, z_cli, z_cand, o, cand_orig, metric_code, d
                    )
                )
                ev += 1
                d1_o = cl_d1[pos]
                if d_oc < d1_o:
                    g_j += cl_w[pos] * (d_oc - d1_o)
            g_cache[j, c_idx] = g_j
            g_state[j, c_idx] = 1
            eval_per_k[j] = ev
        tot_ev = 0
        for j in range(k):
            tot_ev += eval_per_k[j]
        return tot_ev

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _trishell_eval_batch_precomputed_numba(
        D_T: np.ndarray,
        cand_orig_idx: np.ndarray,
        slot: int,
        b_surv: np.ndarray,
        r_mat: np.ndarray,
        removal_loss_slot: float,
        eps_scale: float,
        cl_orig_idx: np.ndarray,
        cl_w: np.ndarray,
        cl_d1: np.ndarray,
        cl_d2: np.ndarray,
        cl_rho1: np.ndarray,
        cl_rho2: np.ndarray,
        cl_start: np.ndarray,
        cl_end: np.ndarray,
        cl_sh_start: np.ndarray,
        cl_sh_end: np.ndarray,
        cl_rho_max: np.ndarray,
        cl_rho2_max: np.ndarray,
        cl_rem_loss: np.ndarray,
        sh_pt_start: np.ndarray,
        sh_pt_end: np.ndarray,
        sh_rho_max: np.ndarray,
        sh_rho2_max: np.ndarray,
        sh_rem_loss: np.ndarray,
        g_cache: np.ndarray,
        g_state: np.ndarray,
        delta_vals: np.ndarray,
        eval_counts: np.ndarray,
    ) -> None:
        m_surv = b_surv.shape[0]
        k = r_mat.shape[1]
        _ = removal_loss_slot
        for idx in nb.prange(m_surv):
            c_idx = b_surv[idx]
            cand_orig = cand_orig_idx[c_idx]
            n_eval = 0

            h_val = 0.0
            if cl_start[slot] < cl_end[slot]:
                r_slot = r_mat[c_idx, slot]
                mx_own_c = r_slot if r_slot > cl_rho_max[slot] else cl_rho_max[slot]
                if cl_rho2_max[slot] > mx_own_c:
                    mx_own_c = cl_rho2_max[slot]
                if mx_own_c < 1.0:
                    mx_own_c = 1.0
                eps_own_c = eps_scale * mx_own_c
                if r_slot >= cl_rho_max[slot] + cl_rho2_max[slot] + eps_own_c:
                    h_val = cl_rem_loss[slot]
                else:
                    for sh in range(cl_sh_start[slot], cl_sh_end[slot]):
                        mx_sh = r_slot if r_slot > sh_rho_max[sh] else sh_rho_max[sh]
                        if sh_rho2_max[sh] > mx_sh:
                            mx_sh = sh_rho2_max[sh]
                        if mx_sh < 1.0:
                            mx_sh = 1.0
                        eps_sh = eps_scale * mx_sh
                        if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh:
                            h_val += sh_rem_loss[sh]
                            continue
                        for pos in range(sh_pt_start[sh], sh_pt_end[sh]):
                            d1_o = cl_d1[pos]
                            d2_o = cl_d2[pos]
                            if cl_rho1[pos] + cl_rho2[pos] <= r_slot - eps_sh:
                                h_val += cl_w[pos] * (d2_o - d1_o)
                                continue
                            d_oc = np.float64(D_T[cand_orig, cl_orig_idx[pos]])
                            n_eval += 1
                            d_use = d_oc if d_oc < d2_o else d2_o
                            h_val += cl_w[pos] * (d_use - d1_o)

            g_total = 0.0
            for j in range(k):
                if j == slot:
                    continue
                if g_state[j, c_idx] == 1:
                    g_total += g_cache[j, c_idx]
                    continue
                s_j = cl_start[j]
                e_j = cl_end[j]
                r_j = r_mat[c_idx, j]
                mx_j = r_j if r_j > cl_rho_max[j] else cl_rho_max[j]
                if mx_j < 1.0:
                    mx_j = 1.0
                eps_j = eps_scale * mx_j
                thr_non = 0.5 * (r_j - eps_j)
                lo = s_j
                hi = e_j
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if cl_rho1[mid] <= thr_non:
                        lo = mid + 1
                    else:
                        hi = mid
                g_j = 0.0
                for pos in range(lo, e_j):
                    d_oc = np.float64(D_T[cand_orig, cl_orig_idx[pos]])
                    n_eval += 1
                    d1_o = cl_d1[pos]
                    if d_oc < d1_o:
                        g_j += cl_w[pos] * (d_oc - d1_o)
                g_cache[j, c_idx] = g_j
                g_state[j, c_idx] = 1
                g_total += g_j

            delta_vals[idx] = h_val + g_total
            eval_counts[idx] = n_eval

    @nb.njit(fastmath=False, cache=True)
    def _trishell_eval_batch_precomputed_seq_numba(
        D_T: np.ndarray,
        cand_orig_idx: np.ndarray,
        slot: int,
        b_surv: np.ndarray,
        r_mat: np.ndarray,
        removal_loss_slot: float,
        eps_scale: float,
        cl_orig_idx: np.ndarray,
        cl_w: np.ndarray,
        cl_d1: np.ndarray,
        cl_d2: np.ndarray,
        cl_rho1: np.ndarray,
        cl_rho2: np.ndarray,
        cl_start: np.ndarray,
        cl_end: np.ndarray,
        cl_sh_start: np.ndarray,
        cl_sh_end: np.ndarray,
        cl_rho_max: np.ndarray,
        cl_rho2_max: np.ndarray,
        cl_rem_loss: np.ndarray,
        sh_pt_start: np.ndarray,
        sh_pt_end: np.ndarray,
        sh_rho_max: np.ndarray,
        sh_rho2_max: np.ndarray,
        sh_rem_loss: np.ndarray,
        g_cache: np.ndarray,
        g_state: np.ndarray,
        delta_vals: np.ndarray,
        eval_counts: np.ndarray,
    ) -> None:
        m_surv = b_surv.shape[0]
        k = r_mat.shape[1]
        _ = removal_loss_slot
        for idx in range(m_surv):
            c_idx = b_surv[idx]
            cand_orig = cand_orig_idx[c_idx]
            n_eval = 0

            h_val = 0.0
            if cl_start[slot] < cl_end[slot]:
                r_slot = r_mat[c_idx, slot]
                mx_own_c = r_slot if r_slot > cl_rho_max[slot] else cl_rho_max[slot]
                if cl_rho2_max[slot] > mx_own_c:
                    mx_own_c = cl_rho2_max[slot]
                if mx_own_c < 1.0:
                    mx_own_c = 1.0
                eps_own_c = eps_scale * mx_own_c
                if r_slot >= cl_rho_max[slot] + cl_rho2_max[slot] + eps_own_c:
                    h_val = cl_rem_loss[slot]
                else:
                    for sh in range(cl_sh_start[slot], cl_sh_end[slot]):
                        mx_sh = r_slot if r_slot > sh_rho_max[sh] else sh_rho_max[sh]
                        if sh_rho2_max[sh] > mx_sh:
                            mx_sh = sh_rho2_max[sh]
                        if mx_sh < 1.0:
                            mx_sh = 1.0
                        eps_sh = eps_scale * mx_sh
                        if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh:
                            h_val += sh_rem_loss[sh]
                            continue
                        for pos in range(sh_pt_start[sh], sh_pt_end[sh]):
                            d1_o = cl_d1[pos]
                            d2_o = cl_d2[pos]
                            if cl_rho1[pos] + cl_rho2[pos] <= r_slot - eps_sh:
                                h_val += cl_w[pos] * (d2_o - d1_o)
                                continue
                            d_oc = np.float64(D_T[cand_orig, cl_orig_idx[pos]])
                            n_eval += 1
                            d_use = d_oc if d_oc < d2_o else d2_o
                            h_val += cl_w[pos] * (d_use - d1_o)

            g_total = 0.0
            for j in range(k):
                if j == slot:
                    continue
                if g_state[j, c_idx] == 1:
                    g_total += g_cache[j, c_idx]
                    continue
                s_j = cl_start[j]
                e_j = cl_end[j]
                r_j = r_mat[c_idx, j]
                mx_j = r_j if r_j > cl_rho_max[j] else cl_rho_max[j]
                if mx_j < 1.0:
                    mx_j = 1.0
                eps_j = eps_scale * mx_j
                thr_non = 0.5 * (r_j - eps_j)
                lo = s_j
                hi = e_j
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if cl_rho1[mid] <= thr_non:
                        lo = mid + 1
                    else:
                        hi = mid
                g_j = 0.0
                for pos in range(lo, e_j):
                    d_oc = np.float64(D_T[cand_orig, cl_orig_idx[pos]])
                    n_eval += 1
                    d1_o = cl_d1[pos]
                    if d_oc < d1_o:
                        g_j += cl_w[pos] * (d_oc - d1_o)
                g_cache[j, c_idx] = g_j
                g_state[j, c_idx] = 1
                g_total += g_j

            delta_vals[idx] = h_val + g_total
            eval_counts[idx] = n_eval

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _trishell_eval_range_par_precomputed_numba(
        D_T: np.ndarray,
        cand_orig: int,
        pt_start: int,
        pt_end: int,
        is_owner: bool,
        r_val: float,
        eps_val: float,
        cl_orig_idx: np.ndarray,
        cl_w: np.ndarray,
        cl_d_ref: np.ndarray,
        cl_d1: np.ndarray,
        cl_rho1: np.ndarray,
        cl_rho2: np.ndarray,
    ) -> tuple[float, int]:
        m_pts = pt_end - pt_start
        n_ch = 32 if m_pts >= 1024 else (m_pts + 31) // 32
        if n_ch < 1:
            n_ch = 1
        ch_sum = np.zeros(n_ch, dtype=np.float64)
        ch_eval = np.zeros(n_ch, dtype=np.int64)
        for ch in nb.prange(n_ch):
            p0 = pt_start + (ch * m_pts) // n_ch
            p1 = pt_start + ((ch + 1) * m_pts) // n_ch
            acc = 0.0
            ev = 0
            for pos in range(p0, p1):
                if is_owner:
                    d1_o = cl_d1[pos]
                    d2_o = cl_d_ref[pos]
                    if cl_rho1[pos] + cl_rho2[pos] <= r_val - eps_val:
                        acc += cl_w[pos] * (d2_o - d1_o)
                        continue
                    d_oc = np.float64(D_T[cand_orig, cl_orig_idx[pos]])
                    ev += 1
                    d_use = d_oc if d_oc < d2_o else d2_o
                    acc += cl_w[pos] * (d_use - d1_o)
                else:
                    d_oc = np.float64(D_T[cand_orig, cl_orig_idx[pos]])
                    ev += 1
                    d_ref = cl_d_ref[pos]
                    if d_oc < d_ref:
                        acc += cl_w[pos] * (d_oc - d_ref)
            ch_sum[ch] = acc
            ch_eval[ch] = ev
        tot = 0.0
        tot_ev = 0
        for ch in range(n_ch):
            tot += ch_sum[ch]
            tot_ev += ch_eval[ch]
        return tot, tot_ev

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _trishell_eval_nonowner_par_k_precomputed_numba(
        D_T: np.ndarray,
        cand_orig: int,
        slot: int,
        c_idx: int,
        r_mat: np.ndarray,
        eps_scale: float,
        cl_orig_idx: np.ndarray,
        cl_w: np.ndarray,
        cl_d1: np.ndarray,
        cl_rho1: np.ndarray,
        cl_start: np.ndarray,
        cl_end: np.ndarray,
        cl_rho_max: np.ndarray,
        g_cache: np.ndarray,
        g_state: np.ndarray,
    ) -> int:
        k = r_mat.shape[1]
        eval_per_k = np.zeros(k, dtype=np.int64)
        for j in nb.prange(k):
            if j == slot or g_state[j, c_idx] == 1:
                continue
            s_j = cl_start[j]
            e_j = cl_end[j]
            r_j = r_mat[c_idx, j]
            mx_j = r_j if r_j > cl_rho_max[j] else cl_rho_max[j]
            if mx_j < 1.0:
                mx_j = 1.0
            eps_j = eps_scale * mx_j
            thr_non = 0.5 * (r_j - eps_j)
            lo = s_j
            hi = e_j
            while lo < hi:
                mid = (lo + hi) >> 1
                if cl_rho1[mid] <= thr_non:
                    lo = mid + 1
                else:
                    hi = mid
            g_j = 0.0
            ev = 0
            for pos in range(lo, e_j):
                d_oc = np.float64(D_T[cand_orig, cl_orig_idx[pos]])
                ev += 1
                d1_o = cl_d1[pos]
                if d_oc < d1_o:
                    g_j += cl_w[pos] * (d_oc - d1_o)
            g_cache[j, c_idx] = g_j
            g_state[j, c_idx] = 1
            eval_per_k[j] = ev
        tot_ev = 0
        for j in range(k):
            tot_ev += eval_per_k[j]
        return tot_ev

    @nb.njit(fastmath=False, cache=True)
    def _xorshift64_uniform(state: np.uint64) -> tuple[np.uint64, float]:
        x = state
        x ^= x << np.uint64(13)
        x ^= x >> np.uint64(7)
        x ^= x << np.uint64(17)
        if x == np.uint64(0):
            x = np.uint64(0x9E3779B97F4A7C15)
        u = float(x >> np.uint64(11)) * (1.0 / 9007199254740992.0)
        return x, u

    @nb.njit(fastmath=False, cache=True)
    def build_init_precomputed_numba(
        D_T: np.ndarray,
        weights: np.ndarray,
        k: int,
    ) -> np.ndarray:
        n = D_T.shape[0]
        medoids = np.empty(k, dtype=np.int64)
        is_medoid = np.zeros(n, dtype=np.bool_)
        best_first = 0
        best_cost = np.inf
        for c in range(n):
            acc = 0.0
            for o in range(n):
                acc += weights[o] * D_T[c, o]
            if acc < best_cost:
                best_cost = acc
                best_first = c
        medoids[0] = best_first
        is_medoid[best_first] = True
        if k == 1:
            return medoids
        cur_nearest = np.empty(n, dtype=np.float64)
        for o in range(n):
            cur_nearest[o] = D_T[best_first, o]
        for slot in range(1, k):
            best_cand = -1
            best_gain = -1.0
            for c in range(n):
                if is_medoid[c]:
                    continue
                gain = 0.0
                for o in range(n):
                    diff = cur_nearest[o] - D_T[c, o]
                    gain += weights[o] * (diff if diff > 0.0 else 0.0)
                if gain > best_gain + 1e-14:
                    best_gain = gain
                    best_cand = c
            if best_cand < 0:
                for c in range(n):
                    if not is_medoid[c]:
                        best_cand = c
                        break
            medoids[slot] = best_cand
            is_medoid[best_cand] = True
            for o in range(n):
                d_co = D_T[best_cand, o]
                if d_co < cur_nearest[o]:
                    cur_nearest[o] = d_co
        return medoids

    @nb.njit(fastmath=False, cache=True)
    def d1_seeding_precomputed_numba(
        D_T: np.ndarray,
        weights: np.ndarray,
        k: int,
        seed_u64: int,
        n_trials: int,
    ) -> np.ndarray:
        n = D_T.shape[0]
        state = np.uint64(seed_u64) ^ np.uint64(0x9E3779B97F4A7C15)
        if state == np.uint64(0):
            state = np.uint64(0xBF58476D1CE4E5B9)
        w_sum = 0.0
        for o in range(n):
            w_sum += weights[o]

        best_centers = np.empty(k, dtype=np.int64)
        best_cost = np.inf
        centers = np.empty(k, dtype=np.int64)
        chosen = np.zeros(n, dtype=np.bool_)
        d1 = np.empty(n, dtype=np.float64)

        for trial in range(n_trials):
            for o in range(n):
                chosen[o] = False
            state, u0 = _xorshift64_uniform(state)
            target0 = u0 * w_sum
            acc0 = 0.0
            first = n - 1
            for o in range(n):
                acc0 += weights[o]
                if acc0 > target0 and weights[o] > 0.0:
                    first = o
                    break
            if weights[first] <= 0.0:
                for o in range(n):
                    if weights[o] > 0.0:
                        first = o
                        break
            centers[0] = first
            chosen[first] = True
            for o in range(n):
                v = D_T[first, o]
                d1[o] = v if v > 0.0 else 0.0
            d1[first] = 0.0

            for j in range(1, k):
                tot = 0.0
                for o in range(n):
                    if not chosen[o]:
                        tot += weights[o] * d1[o]
                nxt = -1
                if tot > 0.0 and np.isfinite(tot):
                    state, u = _xorshift64_uniform(state)
                    target = u * tot
                    acc = 0.0
                    for o in range(n):
                        if chosen[o]:
                            continue
                        wd = weights[o] * d1[o]
                        if wd <= 0.0:
                            continue
                        acc += wd
                        nxt = o
                        if acc > target:
                            break
                if nxt < 0:
                    n_pos = 0
                    for o in range(n):
                        if not chosen[o] and weights[o] > 0.0:
                            n_pos += 1
                    if n_pos > 0:
                        state, u = _xorshift64_uniform(state)
                        pick = int(u * n_pos)
                        if pick >= n_pos:
                            pick = n_pos - 1
                        cnt = 0
                        for o in range(n):
                            if not chosen[o] and weights[o] > 0.0:
                                if cnt == pick:
                                    nxt = o
                                    break
                                cnt += 1
                    else:
                        n_rem = n - j
                        state, u = _xorshift64_uniform(state)
                        pick = int(u * n_rem)
                        if pick >= n_rem:
                            pick = n_rem - 1
                        cnt = 0
                        for o in range(n):
                            if not chosen[o]:
                                if cnt == pick:
                                    nxt = o
                                    break
                                cnt += 1
                centers[j] = nxt
                chosen[nxt] = True
                for o in range(n):
                    v = D_T[nxt, o]
                    if v < 0.0 or o == nxt:
                        v = 0.0
                    if v < d1[o]:
                        d1[o] = v

            cost = 0.0
            for o in range(n):
                cost += weights[o] * d1[o]
            if trial == 0 or cost < best_cost:
                best_cost = cost
                for j in range(k):
                    best_centers[j] = centers[j]
            if best_cost <= 0.0:
                break
        return best_centers

    @nb.njit(fastmath=False, cache=True)
    def faster_pam_precomputed_numba(
        D_T: np.ndarray,
        medoids_init: np.ndarray,
        weights: np.ndarray,
        max_iter: int,
        tol: float,
    ) -> tuple[np.ndarray, np.ndarray, float, int, int, bool]:
        n = D_T.shape[0]
        k = medoids_init.shape[0]
        medoids = medoids_init.copy()
        is_medoid = np.zeros(n, dtype=np.bool_)
        for i in range(k):
            is_medoid[medoids[i]] = True

        n1 = np.empty(n, dtype=np.int64)
        n2 = np.empty(n, dtype=np.int64)
        d1 = np.empty(n, dtype=np.float64)
        d2 = np.empty(n, dtype=np.float64)
        removal_loss = np.zeros(k, dtype=np.float64)
        td = 0.0

        for o in range(n):
            best_d = np.inf
            sec_d = np.inf
            bi = 0
            si = 0
            for i in range(k):
                d_val = D_T[medoids[i], o]
                if d_val < best_d:
                    sec_d = best_d
                    si = bi
                    best_d = d_val
                    bi = i
                elif d_val < sec_d:
                    sec_d = d_val
                    si = i
            n1[o] = bi
            n2[o] = si
            d1[o] = best_d
            d2[o] = sec_d
            w_o = weights[o]
            if w_o != 0.0:
                td += w_o * best_d
                removal_loss[bi] += w_o * (sec_d - best_d)

        n_non = n - k
        non_improving = 0
        sweeps = 0
        n_evals = n * k
        delta_slots = np.empty(k, dtype=np.float64)
        c = 0

        while sweeps < max_iter and non_improving < n_non:
            if not is_medoid[c]:
                for i in range(k):
                    delta_slots[i] = removal_loss[i]
                d_xc = 0.0
                for o in range(n):
                    w_o = weights[o]
                    d_oc = D_T[c, o]
                    d1_o = d1[o]
                    d2_o = d2[o]
                    if d_oc < d1_o:
                        d_xc += w_o * (d_oc - d1_o)
                        delta_slots[n1[o]] += w_o * (d1_o - d2_o)
                    elif d_oc < d2_o:
                        delta_slots[n1[o]] += w_o * (d_oc - d2_o)
                n_evals += n

                best_i = 0
                best_slot_val = delta_slots[0]
                for i in range(1, k):
                    if delta_slots[i] < best_slot_val:
                        best_slot_val = delta_slots[i]
                        best_i = i
                best_delta = d_xc + best_slot_val
                scale_ref = td if td > 1.0 else 1.0
                thresh = -tol * scale_ref if tol > 0.0 else (-1e-15 * td if td > 0.0 else 0.0)
                if best_delta < thresh:
                    m_out = medoids[best_i]
                    medoids[best_i] = c
                    is_medoid[m_out] = False
                    is_medoid[c] = True
                    non_improving = 0
                    for i in range(k):
                        removal_loss[i] = 0.0
                    td = 0.0
                    for o in range(n):
                        if n1[o] == best_i or n2[o] == best_i:
                            best_d = np.inf
                            sec_d = np.inf
                            bi = 0
                            si = 0
                            for i in range(k):
                                d_val = D_T[medoids[i], o]
                                if d_val < best_d:
                                    sec_d = best_d
                                    si = bi
                                    best_d = d_val
                                    bi = i
                                elif d_val < sec_d:
                                    sec_d = d_val
                                    si = i
                            n1[o] = bi
                            n2[o] = si
                            d1[o] = best_d
                            d2[o] = sec_d
                            n_evals += k
                        else:
                            d_c = D_T[c, o]
                            d1_o = d1[o]
                            d2_o = d2[o]
                            if d_c < d1_o or (d_c == d1_o and best_i < n1[o]):
                                n2[o] = n1[o]
                                d2[o] = d1_o
                                n1[o] = best_i
                                d1[o] = d_c
                            elif d_c < d2_o or (d_c == d2_o and best_i < n2[o]):
                                n2[o] = best_i
                                d2[o] = d_c
                        w_o = weights[o]
                        if w_o != 0.0:
                            td += w_o * d1[o]
                            removal_loss[n1[o]] += w_o * (d2[o] - d1[o])
                else:
                    non_improving += 1
            c += 1
            if c == n:
                c = 0
                sweeps += 1

        converged = non_improving >= n_non
        if converged and sweeps == 0:
            sweeps = 1

        sorted_medoids = np.sort(medoids)
        labels = np.empty(n, dtype=np.int64)
        final_td = 0.0
        for o in range(n):
            best_d = np.inf
            bi = 0
            for i in range(k):
                d_val = D_T[sorted_medoids[i], o]
                if d_val < best_d:
                    best_d = d_val
                    bi = i
            labels[o] = bi
            w_o = weights[o]
            if w_o != 0.0:
                final_td += w_o * best_d
        n_evals += n * k
        return sorted_medoids, labels, final_td, sweeps, n_evals, converged


    @nb.njit(fastmath=False, cache=True)
    def l2_direct_pairwise_seq_numba(
        X: np.ndarray, out: np.ndarray, squared: bool
    ) -> np.ndarray:
        n = X.shape[0]
        d = X.shape[1]
        for i in range(n):
            out[i, i] = 0.0
            for j in range(i + 1, n):
                acc = 0.0
                for u in range(d):
                    diff = np.float64(X[i, u]) - np.float64(X[j, u])
                    acc += diff * diff
                val = acc if squared else math.sqrt(acc)
                out[i, j] = val
                out[j, i] = val
        return out

    @nb.njit(fastmath=False, cache=True)
    def batched_faster_pam_precomputed_numba(
        D_T: np.ndarray,
        medoids_init: np.ndarray,
        weights: np.ndarray,
        batch_size: int,
        max_iter: int,
        tol: float,
    ) -> tuple[np.ndarray, np.ndarray, float, int, int, bool]:
        n = D_T.shape[0]
        k = medoids_init.shape[0]
        medoids = medoids_init.copy()
        is_medoid = np.zeros(n, dtype=np.bool_)
        for i in range(k):
            is_medoid[medoids[i]] = True

        n1 = np.empty(n, dtype=np.int64)
        n2 = np.empty(n, dtype=np.int64)
        d1 = np.empty(n, dtype=np.float64)
        d2 = np.empty(n, dtype=np.float64)
        removal_loss = np.zeros(k, dtype=np.float64)
        td = 0.0

        for o in range(n):
            best_d = np.inf
            sec_d = np.inf
            bi = 0
            si = 0
            for i in range(k):
                d_val = D_T[medoids[i], o]
                if d_val < best_d:
                    sec_d = best_d
                    si = bi
                    best_d = d_val
                    bi = i
                elif d_val < sec_d:
                    sec_d = d_val
                    si = i
            n1[o] = bi
            n2[o] = si
            d1[o] = best_d
            d2[o] = sec_d
            w_o = weights[o]
            if w_o != 0.0:
                td += w_o * best_d
                removal_loss[bi] += w_o * (sec_d - best_d)

        num_non = n - k
        non_medoids = np.empty(num_non, dtype=np.int64)
        idx_nm = 0
        for o in range(n):
            if not is_medoid[o]:
                non_medoids[idx_nm] = o
                idx_nm += 1

        b_size = batch_size if batch_size < num_non else num_non
        if b_size < 1:
            b_size = 1
        pos = 0
        non_improving_examined = 0
        sweeps = 0
        converged = False
        n_evals = n * k
        batches_per_sweep = (num_non + b_size - 1) // b_size
        max_batches = (max_iter if max_iter > 1 else 1) * batches_per_sweep
        delta_slots = np.empty(k, dtype=np.float64)

        for _ in range(max_batches):
            end = pos + b_size
            if end > num_non:
                end = num_non
            m_b = end - pos
            scale_ref = td if td > 1.0 else 1.0
            thresh = -tol * scale_ref
            tie_tol = (min(1e-12, 0.01 * tol) if tol > 0.0 else 1e-14) * scale_ref

            best_slot = -1
            best_cand = -1
            best_j = -1
            best_delta = 0.0
            for j in range(m_b):
                cand = non_medoids[pos + j]
                for i in range(k):
                    delta_slots[i] = removal_loss[i]
                d_xc = 0.0
                for o in range(n):
                    w_o = weights[o]
                    d_oc = D_T[cand, o]
                    d1_o = d1[o]
                    d2_o = d2[o]
                    if d_oc < d1_o:
                        d_xc += w_o * (d_oc - d1_o)
                        delta_slots[n1[o]] += w_o * (d1_o - d2_o)
                    elif d_oc < d2_o:
                        delta_slots[n1[o]] += w_o * (d_oc - d2_o)
                for i in range(k):
                    val = d_xc + delta_slots[i]
                    if val < best_delta - tie_tol:
                        best_delta = val
                        best_slot = i
                        best_cand = cand
                        best_j = j
            n_evals += m_b * n

            if best_slot >= 0 and best_delta < thresh:
                m_out = medoids[best_slot]
                non_medoids[pos + best_j] = m_out
                medoids[best_slot] = best_cand
                is_medoid[m_out] = False
                is_medoid[best_cand] = True
                non_improving_examined = 0
                for i in range(k):
                    removal_loss[i] = 0.0
                td = 0.0
                for o in range(n):
                    if n1[o] == best_slot or n2[o] == best_slot:
                        best_d = np.inf
                        sec_d = np.inf
                        bi = 0
                        si = 0
                        for i in range(k):
                            d_val = D_T[medoids[i], o]
                            if d_val < best_d:
                                sec_d = best_d
                                si = bi
                                best_d = d_val
                                bi = i
                            elif d_val < sec_d:
                                sec_d = d_val
                                si = i
                        n1[o] = bi
                        n2[o] = si
                        d1[o] = best_d
                        d2[o] = sec_d
                        n_evals += k
                    else:
                        d_c = D_T[best_cand, o]
                        d1_o = d1[o]
                        d2_o = d2[o]
                        if d_c < d1_o or (d_c == d1_o and best_slot < n1[o]):
                            n2[o] = n1[o]
                            d2[o] = d1_o
                            n1[o] = best_slot
                            d1[o] = d_c
                        elif d_c < d2_o or (d_c == d2_o and best_slot < n2[o]):
                            n2[o] = best_slot
                            d2[o] = d_c
                    w_o = weights[o]
                    if w_o != 0.0:
                        td += w_o * d1[o]
                        removal_loss[n1[o]] += w_o * (d2[o] - d1[o])
            else:
                non_improving_examined += m_b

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

        sorted_medoids = np.sort(medoids)
        labels = np.empty(n, dtype=np.int64)
        final_td = 0.0
        for o in range(n):
            best_d = np.inf
            bi = 0
            for i in range(k):
                d_val = D_T[sorted_medoids[i], o]
                if d_val < best_d:
                    best_d = d_val
                    bi = i
            labels[o] = bi
            w_o = weights[o]
            if w_o != 0.0:
                final_td += w_o * best_d
        n_evals += n * k
        return sorted_medoids, labels, final_td, sweeps, n_evals, converged

    @nb.njit(fastmath=False, cache=True)
    def _trishell_bucket_dirty_g_numba(
        pos_idx: np.ndarray,
        n1: np.ndarray,
        dirty_g: np.ndarray,
        write_pos: np.ndarray,
        tmp_orig_idx: np.ndarray,
    ) -> None:
        n_pos = pos_idx.shape[0]
        for t in range(n_pos):
            o = pos_idx[t]
            j = n1[o]
            if dirty_g[j]:
                p = write_pos[j]
                write_pos[j] = p + 1
                tmp_orig_idx[p] = o

    @nb.njit(fastmath=False, cache=True)
    def _trishell_repack_finish_numba(
        k: int,
        dirty_g: np.ndarray,
        dirty_h: np.ndarray,
        cl_start: np.ndarray,
        cl_end: np.ndarray,
        cl_start_new: np.ndarray,
        cl_end_new: np.ndarray,
        cl_sh_start: np.ndarray,
        cl_sh_end_new: np.ndarray,
        weights: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        rho1_all: np.ndarray,
        rho2_all: np.ndarray,
        cl_orig_idx: np.ndarray,
        cl_w: np.ndarray,
        cl_d1: np.ndarray,
        cl_d2: np.ndarray,
        cl_rho1: np.ndarray,
        cl_rho2: np.ndarray,
        tmp_orig_idx: np.ndarray,
        tmp_w: np.ndarray,
        tmp_d1: np.ndarray,
        tmp_d2: np.ndarray,
        tmp_rho1: np.ndarray,
        tmp_rho2: np.ndarray,
        cl_rho_max: np.ndarray,
        cl_rho2_max: np.ndarray,
        cl_rem_loss: np.ndarray,
        sh_pt_start: np.ndarray,
        sh_pt_end: np.ndarray,
        sh_rho_min: np.ndarray,
        sh_rho_max: np.ndarray,
        sh_rho2_min: np.ndarray,
        sh_rho2_max: np.ndarray,
        sh_W: np.ndarray,
        sh_tau1: np.ndarray,
        sh_taup: np.ndarray,
        sh_rem_loss: np.ndarray,
    ) -> None:
        for j in range(k):
            old_s = cl_start[j]
            new_s = cl_start_new[j]
            new_e = cl_end_new[j]
            m_j = new_e - new_s
            if m_j <= 0:
                cl_rho_max[j] = 0.0
                cl_rho2_max[j] = 0.0
                cl_rem_loss[j] = 0.0
                continue
            sh_s = cl_sh_start[j]
            sh_e = cl_sh_end_new[j]
            B_j = sh_e - sh_s
            if dirty_g[j]:
                for pos in range(new_s, new_e):
                    o = tmp_orig_idx[pos]
                    tmp_w[pos] = weights[o]
                    tmp_d1[pos] = d1[o]
                    tmp_d2[pos] = d2[o]
                    tmp_rho1[pos] = rho1_all[o]
                    tmp_rho2[pos] = rho2_all[o]
                c_rho_max = 0.0
                c_rho2_max = 0.0
                c_rem = 0.0
                for b in range(B_j):
                    sh = sh_s + b
                    pt_s = new_s + (b * m_j) // B_j
                    pt_e = new_s + ((b + 1) * m_j) // B_j
                    sh_pt_start[sh] = pt_s
                    sh_pt_end[sh] = pt_e
                    sh_rho_min[sh] = tmp_rho1[pt_s]
                    sh_rho_max[sh] = tmp_rho1[pt_e - 1]
                    if sh_rho_max[sh] > c_rho_max:
                        c_rho_max = sh_rho_max[sh]
                    r2_min = np.inf
                    r2_max = 0.0
                    w_sum = 0.0
                    t1 = 0.0
                    tp = 0.0
                    rem = 0.0
                    for pos in range(pt_s, pt_e):
                        w_o = tmp_w[pos]
                        r1_o = tmp_rho1[pos]
                        r2_o = tmp_rho2[pos]
                        d1_o = tmp_d1[pos]
                        d2_o = tmp_d2[pos]
                        if r2_o < r2_min:
                            r2_min = r2_o
                        if r2_o > r2_max:
                            r2_max = r2_o
                        w_sum += w_o
                        t1 += w_o * r1_o
                        tp += w_o * d1_o
                        rem += w_o * (d2_o - d1_o)
                    sh_rho2_min[sh] = r2_min
                    sh_rho2_max[sh] = r2_max
                    sh_W[sh] = w_sum
                    sh_tau1[sh] = t1
                    sh_taup[sh] = tp
                    sh_rem_loss[sh] = rem
                    if r2_max > c_rho2_max:
                        c_rho2_max = r2_max
                    c_rem += rem
                cl_rho_max[j] = c_rho_max
                cl_rho2_max[j] = c_rho2_max
                cl_rem_loss[j] = c_rem
            elif dirty_h[j]:
                for t in range(m_j):
                    o = cl_orig_idx[old_s + t]
                    np_pos = new_s + t
                    tmp_orig_idx[np_pos] = o
                    tmp_w[np_pos] = cl_w[old_s + t]
                    tmp_d1[np_pos] = cl_d1[old_s + t]
                    tmp_rho1[np_pos] = cl_rho1[old_s + t]
                    tmp_d2[np_pos] = d2[o]
                    tmp_rho2[np_pos] = rho2_all[o]
                c_rho2_max = 0.0
                c_rem = 0.0
                for b in range(B_j):
                    sh = sh_s + b
                    pt_s = new_s + (b * m_j) // B_j
                    pt_e = new_s + ((b + 1) * m_j) // B_j
                    sh_pt_start[sh] = pt_s
                    sh_pt_end[sh] = pt_e
                    r2_min = np.inf
                    r2_max = 0.0
                    rem = 0.0
                    for pos in range(pt_s, pt_e):
                        r2_o = tmp_rho2[pos]
                        if r2_o < r2_min:
                            r2_min = r2_o
                        if r2_o > r2_max:
                            r2_max = r2_o
                        rem += tmp_w[pos] * (tmp_d2[pos] - tmp_d1[pos])
                    sh_rho2_min[sh] = r2_min
                    sh_rho2_max[sh] = r2_max
                    sh_rem_loss[sh] = rem
                    if r2_max > c_rho2_max:
                        c_rho2_max = r2_max
                    c_rem += rem
                cl_rho2_max[j] = c_rho2_max
                cl_rem_loss[j] = c_rem
            else:
                for t in range(m_j):
                    np_pos = new_s + t
                    op_pos = old_s + t
                    tmp_orig_idx[np_pos] = cl_orig_idx[op_pos]
                    tmp_w[np_pos] = cl_w[op_pos]
                    tmp_d1[np_pos] = cl_d1[op_pos]
                    tmp_d2[np_pos] = cl_d2[op_pos]
                    tmp_rho1[np_pos] = cl_rho1[op_pos]
                    tmp_rho2[np_pos] = cl_rho2[op_pos]
                delta_off = new_s - old_s
                if delta_off != 0:
                    for sh in range(sh_s, sh_e):
                        sh_pt_start[sh] += delta_off
                        sh_pt_end[sh] += delta_off

    @nb.njit(fastmath=False, cache=True)
    def _trishell_repack_dirty_shells_numba(
        k: int,
        pos_idx: np.ndarray,
        n1: np.ndarray,
        dg: np.ndarray,
        dh: np.ndarray,
        cl_start: np.ndarray,
        cl_end: np.ndarray,
        cl_sh_start: np.ndarray,
        cl_sh_end: np.ndarray,
        weights: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        rho1_all: np.ndarray,
        rho2_all: np.ndarray,
        cl_orig_idx: np.ndarray,
        cl_w: np.ndarray,
        cl_d1: np.ndarray,
        cl_d2: np.ndarray,
        cl_rho1: np.ndarray,
        cl_rho2: np.ndarray,
        tmp_orig_idx: np.ndarray,
        tmp_w: np.ndarray,
        tmp_d1: np.ndarray,
        tmp_d2: np.ndarray,
        tmp_rho1: np.ndarray,
        tmp_rho2: np.ndarray,
        cl_rho_max: np.ndarray,
        cl_rho2_max: np.ndarray,
        cl_rem_loss: np.ndarray,
        sh_pt_start: np.ndarray,
        sh_pt_end: np.ndarray,
        sh_rho_min: np.ndarray,
        sh_rho_max: np.ndarray,
        sh_rho2_min: np.ndarray,
        sh_rho2_max: np.ndarray,
        sh_W: np.ndarray,
        sh_tau1: np.ndarray,
        sh_taup: np.ndarray,
        sh_rem_loss: np.ndarray,
    ) -> None:
        n_pos = pos_idx.shape[0]
        counts_new = np.zeros(k, dtype=np.int64)
        for t in range(n_pos):
            counts_new[n1[pos_idx[t]]] += 1
        cl_start_new = np.empty(k, dtype=np.int64)
        cl_end_new = np.empty(k, dtype=np.int64)
        cl_sh_end_new = np.empty(k, dtype=np.int64)
        write_pos = np.empty(k, dtype=np.int64)
        cur = 0
        for j in range(k):
            cnt = counts_new[j]
            cl_start_new[j] = cur
            write_pos[j] = cur
            cur += cnt
            cl_end_new[j] = cur
            if cnt > 0:
                b_j = (cnt + 31) // 32
                if b_j > 16:
                    b_j = 16
                cl_sh_end_new[j] = cl_sh_start[j] + b_j
            else:
                cl_sh_end_new[j] = cl_sh_start[j]

        for t in range(n_pos):
            o = pos_idx[t]
            j = n1[o]
            if dg[j]:
                p = write_pos[j]
                write_pos[j] = p + 1
                tmp_orig_idx[p] = o

        for j in range(k):
            if dg[j]:
                ns = cl_start_new[j]
                ne = cl_end_new[j]
                m_j = ne - ns
                if m_j > 1:
                    keys = np.empty(m_j, dtype=np.float64)
                    for idx in range(m_j):
                        keys[idx] = rho1_all[tmp_orig_idx[ns + idx]]
                    ord_sub = np.argsort(keys, kind="mergesort")
                    buf = np.empty(m_j, dtype=np.int64)
                    for idx in range(m_j):
                        buf[idx] = tmp_orig_idx[ns + ord_sub[idx]]
                    for idx in range(m_j):
                        tmp_orig_idx[ns + idx] = buf[idx]

        _trishell_repack_finish_numba(
            k,
            dg,
            dh,
            cl_start,
            cl_end,
            cl_start_new,
            cl_end_new,
            cl_sh_start,
            cl_sh_end_new,
            weights,
            d1,
            d2,
            rho1_all,
            rho2_all,
            cl_orig_idx,
            cl_w,
            cl_d1,
            cl_d2,
            cl_rho1,
            cl_rho2,
            tmp_orig_idx,
            tmp_w,
            tmp_d1,
            tmp_d2,
            tmp_rho1,
            tmp_rho2,
            cl_rho_max,
            cl_rho2_max,
            cl_rem_loss,
            sh_pt_start,
            sh_pt_end,
            sh_rho_min,
            sh_rho_max,
            sh_rho2_min,
            sh_rho2_max,
            sh_W,
            sh_tau1,
            sh_taup,
            sh_rem_loss,
        )
        for j in range(k):
            cl_start[j] = cl_start_new[j]
            cl_end[j] = cl_end_new[j]
            cl_sh_end[j] = cl_sh_end_new[j]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _trishell_compute_lb_dirty_numba(
        r_mat: np.ndarray,
        cands: np.ndarray,
        p: int,
        eps_scale: float,
        cl_start: np.ndarray,
        cl_end: np.ndarray,
        cl_sh_start: np.ndarray,
        cl_sh_end: np.ndarray,
        cl_rho_max: np.ndarray,
        cl_rho2_max: np.ndarray,
        cl_rem_loss: np.ndarray,
        sh_rho_min: np.ndarray,
        sh_rho_max: np.ndarray,
        sh_rho2_min: np.ndarray,
        sh_rho2_max: np.ndarray,
        sh_W: np.ndarray,
        sh_tau1: np.ndarray,
        sh_taup: np.ndarray,
        sh_rem_loss: np.ndarray,
        g_lb_mat: np.ndarray,
        h_lb_mat: np.ndarray,
        g_cache: np.ndarray,
        g_state: np.ndarray,
        dirty_h_idx: np.ndarray,
        dirty_g_mask: np.ndarray,
        m_out: int,
        full_init: bool,
    ) -> None:
        k = cl_start.shape[0]
        m_c = cands.shape[0]
        n_dh = dirty_h_idx.shape[0]
        for idx in nb.prange(m_c):
            c_idx = cands[idx]
            is_full = full_init or (c_idx == m_out)
            n_loops = k if is_full else n_dh
            for t in range(n_loops):
                j = t if is_full else dirty_h_idx[t]
                update_g = True if is_full else (dirty_g_mask[j] != 0)
                if cl_start[j] >= cl_end[j]:
                    h_lb_mat[j, c_idx] = 0.0
                    if update_g:
                        g_lb_mat[j, c_idx] = 0.0
                        g_cache[j, c_idx] = 0.0
                        g_state[j, c_idx] = 1
                    continue
                r_j = r_mat[c_idx, j]
                c_rmax = cl_rho_max[j]
                c_r2max = cl_rho2_max[j]
                mx_r_c = r_j if r_j > c_rmax else c_rmax
                if mx_r_c < 1.0:
                    mx_r_c = 1.0
                eps_c = eps_scale * mx_r_c
                mx_own_c = mx_r_c if mx_r_c > c_r2max else c_r2max
                eps_own_c = eps_scale * mx_own_c

                zero_steal = r_j >= 2.0 * c_rmax + eps_c
                if zero_steal:
                    if update_g:
                        g_lb_mat[j, c_idx] = 0.0
                        g_cache[j, c_idx] = 0.0
                        g_state[j, c_idx] = 1
                    if r_j >= c_rmax + c_r2max + eps_own_c:
                        h_lb_mat[j, c_idx] = cl_rem_loss[j]
                        continue
                elif update_g:
                    g_state[j, c_idx] = 0

                g_sum = 0.0
                h_sum = 0.0
                for s in range(cl_sh_start[j], cl_sh_end[j]):
                    s_rmin = sh_rho_min[s]
                    s_rmax = sh_rho_max[s]
                    s_r2min = sh_rho2_min[s]
                    s_r2max = sh_rho2_max[s]
                    s_W = sh_W[s]
                    mx_s = r_j if r_j > s_rmax else s_rmax
                    if mx_s < 1.0:
                        mx_s = 1.0
                    eps_s = eps_scale * mx_s
                    r_lo = r_j - eps_s if r_j > eps_s else 0.0
                    r_hi = r_j + eps_s

                    if zero_steal or r_j >= 2.0 * s_rmax + eps_s:
                        lb_s = 0.0
                    elif r_j <= 2.0 * s_rmin - eps_s:
                        if p == 1:
                            a1 = s_W * r_lo - 2.0 * sh_tau1[s]
                            a2 = -s_W * r_hi
                            lb_s = a1 if a1 > a2 else a2
                        else:
                            lb_s = (
                                s_W * r_j * r_j
                                - 2.0 * r_j * sh_tau1[s]
                                - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s) * s_W
                            )
                        if lb_s > 0.0:
                            lb_s = 0.0
                    else:
                        if p == 1:
                            p1 = r_lo - 2.0 * s_rmax
                            p2 = -r_hi
                            psi_max = p1 if p1 > p2 else p2
                        else:
                            psi_max = (
                                r_j * r_j
                                - 2.0 * r_j * s_rmax
                                - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s)
                            )
                            if psi_max > 0.0:
                                psi_max = 0.0
                        b1 = -sh_taup[s]
                        b2 = s_W * psi_max
                        lb_s = b1 if b1 > b2 else b2
                        if lb_s > 0.0:
                            lb_s = 0.0

                    mx_own = mx_s if mx_s > s_r2max else s_r2max
                    eps_own = eps_scale * mx_own
                    if r_j >= s_rmax + s_r2max + eps_own:
                        hlb_s = sh_rem_loss[s]
                    elif r_j >= s_rmax + eps_own:
                        d_under = r_j - s_rmax - eps_own
                        if d_under < 0.0:
                            d_under = 0.0
                        if p == 2:
                            d_under = d_under * d_under
                            d2_min = s_r2min * s_r2min
                            d2_max = s_r2max * s_r2max
                        else:
                            d2_min = s_r2min
                            d2_max = s_r2max
                        gap2 = d2_max - d_under
                        if gap2 < 0.0:
                            gap2 = 0.0
                        c1 = lb_s
                        c2 = sh_rem_loss[s] - s_W * gap2
                        c3 = s_W * (d_under if d_under < d2_min else d2_min) - sh_taup[s]
                        hlb_s = c1
                        if c2 > hlb_s:
                            hlb_s = c2
                        if c3 > hlb_s:
                            hlb_s = c3
                    else:
                        hlb_s = lb_s

                    g_sum += lb_s
                    h_sum += hlb_s

                h_lb_mat[j, c_idx] = h_sum
                if update_g:
                    g_lb_mat[j, c_idx] = g_sum

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _trishell_aggregate_lb_batch_numba(
        g_lb_mat: np.ndarray,
        h_lb_mat: np.ndarray,
        cands: np.ndarray,
        lb_out: np.ndarray,
    ) -> None:
        k = g_lb_mat.shape[0]
        m_c = cands.shape[0]
        for t in nb.prange(m_c):
            c = cands[t]
            pref = 0.0
            lb_out[0, t] = 0.0
            for j in range(1, k):
                pref = pref + g_lb_mat[j - 1, c]
                lb_out[j, t] = pref
            suff = 0.0
            lb_out[k - 1, t] = (lb_out[k - 1, t] + 0.0) + h_lb_mat[k - 1, c]
            for j in range(k - 2, -1, -1):
                suff = suff + g_lb_mat[j + 1, c]
                lb_out[j, t] = (lb_out[j, t] + suff) + h_lb_mat[j, c]

    @nb.njit(fastmath=False, cache=True)
    def _trishell_aggregate_lb_batch_seq_numba(
        g_lb_mat: np.ndarray,
        h_lb_mat: np.ndarray,
        cands: np.ndarray,
        lb_out: np.ndarray,
    ) -> None:
        k = g_lb_mat.shape[0]
        m_c = cands.shape[0]
        for t in range(m_c):
            c = cands[t]
            pref = 0.0
            lb_out[0, t] = 0.0
            for j in range(1, k):
                pref = pref + g_lb_mat[j - 1, c]
                lb_out[j, t] = pref
            suff = 0.0
            lb_out[k - 1, t] = (lb_out[k - 1, t] + 0.0) + h_lb_mat[k - 1, c]
            for j in range(k - 2, -1, -1):
                suff = suff + g_lb_mat[j + 1, c]
                lb_out[j, t] = (lb_out[j, t] + suff) + h_lb_mat[j, c]

    @nb.njit(fastmath=False, cache=True)
    def _trishell_est_init_evals_numba(
        g_lb_mat: np.ndarray,
        h_lb_mat: np.ndarray,
        g_state: np.ndarray,
        cands: np.ndarray,
        cl_sizes: np.ndarray,
    ) -> tuple[float, float]:
        k = g_lb_mat.shape[0]
        m_c = cands.shape[0]
        if k == 0 or m_c == 0:
            return 0.0, 0.0
        cnt_h = np.zeros(k, dtype=np.int64)
        cnt_g = np.zeros(k, dtype=np.int64)
        pref = np.zeros(k, dtype=np.float64)
        act_col = np.zeros(k, dtype=np.uint8)
        for t in range(m_c):
            c = cands[t]
            p_acc = 0.0
            pref[0] = 0.0
            for j in range(1, k):
                p_acc = p_acc + g_lb_mat[j - 1, c]
                pref[j] = p_acc
            s_acc = 0.0
            n_act = 0
            v_last = (pref[k - 1] + 0.0) + h_lb_mat[k - 1, c]
            if v_last < 0.0:
                act_col[k - 1] = 1
                n_act += 1
            else:
                act_col[k - 1] = 0
            for j in range(k - 2, -1, -1):
                s_acc = s_acc + g_lb_mat[j + 1, c]
                v_j = (pref[j] + s_acc) + h_lb_mat[j, c]
                if v_j < 0.0:
                    act_col[j] = 1
                    n_act += 1
                else:
                    act_col[j] = 0
            for j in range(k):
                is_act = act_col[j]
                if is_act != 0:
                    cnt_h[j] += 1
                if (n_act - int(is_act)) > 0 and g_state[j, c] == 0:
                    cnt_g[j] += 1
        est_g = 0.0
        est_h = 0.0
        for j in range(k):
            sz = cl_sizes[j]
            est_g += sz * float(cnt_g[j])
            est_h += sz * float(cnt_h[j])
        return est_g, est_h

    @nb.njit(fastmath=False, cache=True)
    def _trishell_incremental_swap_arrays_numba(
        s: int,
        k: int,
        p: int,
        sqrt_for_rho: bool,
        has_rho_cli_med: bool,
        d_winner: np.ndarray,
        w: np.ndarray,
        n1: np.ndarray,
        n2: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        rho1_all: np.ndarray,
        rho2_all: np.ndarray,
        d_cli_med: np.ndarray,
        rho_cli_med: np.ndarray,
        dirty_g: np.ndarray,
        dirty_h: np.ndarray,
    ) -> float:
        m_cli = n1.shape[0]
        for j in range(k):
            dirty_g[j] = False
            dirty_h[j] = False
        dirty_g[s] = True
        dirty_h[s] = True

        for o in range(m_cli):
            dw = d_winner[o]
            d_cli_med[o, s] = dw
            if p == 1 and has_rho_cli_med:
                rho_cli_med[o, s] = dw
            elif sqrt_for_rho and has_rho_cli_med:
                rho_cli_med[o, s] = math.sqrt(dw) if dw > 0.0 else 0.0

        td = 0.0
        for o in range(m_cli):
            old_n1 = n1[o]
            old_n2 = n2[o]
            w_o = w[o]
            if old_n1 != s and old_n2 != s:
                d_c = d_winner[o]
                d1_o = d1[o]
                d2_o = d2[o]
                if (d_c < d1_o) or (d_c == d1_o and s < old_n1):
                    n2[o] = old_n1
                    d2[o] = d1_o
                    n1[o] = s
                    d1[o] = d_c
                    if p == 1:
                        rho1_all[o] = d_c
                        rho2_all[o] = d1_o
                    elif has_rho_cli_med:
                        rho1_all[o] = rho_cli_med[o, s]
                        rho2_all[o] = rho_cli_med[o, old_n1]
                    elif sqrt_for_rho:
                        rho1_all[o] = math.sqrt(d_c) if d_c > 0.0 else 0.0
                        rho2_all[o] = math.sqrt(d1_o) if d1_o > 0.0 else 0.0
                    if w_o > 0.0:
                        dirty_g[old_n1] = True
                elif (d_c < d2_o) or (d_c == d2_o and s < old_n2):
                    n2[o] = s
                    d2[o] = d_c
                    if p == 1:
                        rho2_all[o] = d_c
                    elif has_rho_cli_med:
                        rho2_all[o] = rho_cli_med[o, s]
                    elif sqrt_for_rho:
                        rho2_all[o] = math.sqrt(d_c) if d_c > 0.0 else 0.0
                    if w_o > 0.0:
                        dirty_h[old_n1] = True
            else:
                s1 = 0
                v1 = np.inf
                for j in range(k):
                    dv = d_cli_med[o, j]
                    if dv < v1:
                        v1 = dv
                        s1 = j
                s2 = -1
                v2 = np.inf
                if k > 1:
                    for j in range(k):
                        if j == s1:
                            continue
                        dv = d_cli_med[o, j]
                        if dv < v2:
                            v2 = dv
                            s2 = j
                n1[o] = s1
                d1[o] = v1
                n2[o] = s2
                d2[o] = v2
                if p == 1:
                    rho1_all[o] = v1
                    rho2_all[o] = v2
                elif has_rho_cli_med:
                    rho1_all[o] = rho_cli_med[o, s1]
                    rho2_all[o] = rho_cli_med[o, s2] if s2 >= 0 else np.inf
                elif sqrt_for_rho:
                    rho1_all[o] = math.sqrt(v1) if v1 > 0.0 else 0.0
                    rho2_all[o] = math.sqrt(v2) if v2 > 0.0 else 0.0
                if w_o > 0.0:
                    if old_n1 == s or s1 == s:
                        dirty_g[old_n1] = True
                        dirty_g[s1] = True
                    dirty_h[s1] = True
            td += w_o * d1[o]

        for j in range(k):
            if dirty_g[j]:
                dirty_h[j] = True
        return td

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _trishell_eval_minibatch_fused_features_numba(
        X_cli: np.ndarray,
        X_cand: np.ndarray,
        z_cli: np.ndarray,
        z_cand: np.ndarray,
        metric_code: int,
        same_space: bool,
        apply_zero_r_guard: bool,
        batch: np.ndarray,
        r_mat: np.ndarray,
        thresh_eff: float,
        tie_tol: float,
        eps_scale: float,
        cand_orig_idx: np.ndarray,
        cl_orig_idx: np.ndarray,
        cl_w: np.ndarray,
        cl_d1: np.ndarray,
        cl_d2: np.ndarray,
        cl_rho1: np.ndarray,
        cl_rho2: np.ndarray,
        cl_start: np.ndarray,
        cl_end: np.ndarray,
        cl_sh_start: np.ndarray,
        cl_sh_end: np.ndarray,
        cl_rho_max: np.ndarray,
        cl_rho2_max: np.ndarray,
        cl_rem_loss: np.ndarray,
        sh_pt_start: np.ndarray,
        sh_pt_end: np.ndarray,
        sh_rho_max: np.ndarray,
        sh_rho2_max: np.ndarray,
        sh_rem_loss: np.ndarray,
        g_cache: np.ndarray,
        g_state: np.ndarray,
        g_lb_mat: np.ndarray,
        h_lb_mat: np.ndarray,
        lb_buf: np.ndarray,
        use_lb_mat: bool,
        check_dense_fallback: bool,
        dense_fallback_ratio: float,
    ) -> tuple[int, int, float, int]:
        m_b = batch.shape[0]
        k = r_mat.shape[1]
        n_pos = cl_orig_idx.shape[0]
        d = X_cli.shape[1]
        if m_b == 0 or k == 0:
            return -1, -1, 0.0, 0

        # 1. Optional LB aggregation (prefix + suffix + h_lb, bit-identical rounding)
        min_lb = np.inf
        if use_lb_mat:
            for t in range(m_b):
                c = batch[t]
                pref = 0.0
                lb_buf[0, t] = 0.0
                for j in range(1, k):
                    pref = pref + g_lb_mat[j - 1, c]
                    lb_buf[j, t] = pref
                suff = 0.0
                v_last = (lb_buf[k - 1, t] + 0.0) + h_lb_mat[k - 1, c]
                lb_buf[k - 1, t] = v_last
                if v_last < min_lb:
                    min_lb = v_last
                for j in range(k - 2, -1, -1):
                    suff = suff + g_lb_mat[j + 1, c]
                    v_j = (lb_buf[j, t] + suff) + h_lb_mat[j, c]
                    lb_buf[j, t] = v_j
                    if v_j < min_lb:
                        min_lb = v_j
        else:
            for j in range(k):
                for t in range(m_b):
                    v = lb_buf[j, t]
                    if v < min_lb:
                        min_lb = v

        if not (min_lb < thresh_eff):
            return -1, -1, 0.0, 0

        # 2. Optional dense-fallback sentinel
        if check_dense_fallback and n_pos > 0:
            act_cnt_all = np.zeros(m_b, dtype=np.int64)
            for j in range(k):
                for t in range(m_b):
                    if lb_buf[j, t] < thresh_eff:
                        act_cnt_all[t] += 1
            h_est = 0.0
            g_est = 0.0
            for j in range(k):
                cl_sz = float(cl_end[j] - cl_start[j])
                if cl_sz <= 0.0:
                    continue
                cnt_h = 0
                cnt_g = 0
                for t in range(m_b):
                    is_act = lb_buf[j, t] < thresh_eff
                    if is_act:
                        cnt_h += 1
                    if (act_cnt_all[t] - (1 if is_act else 0)) > 0 and g_state[j, batch[t]] == 0:
                        cnt_g += 1
                h_est += cl_sz * float(cnt_h)
                g_est += cl_sz * float(cnt_g)
            if (h_est + g_est) > dense_fallback_ratio * float(n_pos * m_b):
                return -2, -1, 0.0, 0

        # 3. Canonical task collection
        max_tasks = k * m_b
        own_slot = np.empty(max_tasks, dtype=np.int64)
        own_b = np.empty(max_tasks, dtype=np.int64)
        own_pos_mat = np.full((k, m_b), -1, dtype=np.int64)
        act_cnt_col = np.zeros(m_b, dtype=np.int64)
        n_own = 0
        for s in range(k):
            for b_idx in range(m_b):
                if lb_buf[s, b_idx] < thresh_eff:
                    c_idx = batch[b_idx]
                    if apply_zero_r_guard and r_mat[c_idx, s] == 0.0:
                        continue
                    own_slot[n_own] = s
                    own_b[n_own] = b_idx
                    own_pos_mat[s, b_idx] = n_own
                    n_own += 1
                    act_cnt_col[b_idx] += 1
        if n_own == 0:
            return -1, -1, 0.0, 0

        non_j = np.empty(max_tasks, dtype=np.int64)
        non_b = np.empty(max_tasks, dtype=np.int64)
        non_lo = np.empty(max_tasks, dtype=np.int64)
        n_non = 0
        for j in range(k):
            s_j = cl_start[j]
            e_j = cl_end[j]
            c_rmax = cl_rho_max[j]
            for b_idx in range(m_b):
                need_other = act_cnt_col[b_idx] - (1 if own_pos_mat[j, b_idx] >= 0 else 0)
                if need_other <= 0:
                    continue
                c_idx = batch[b_idx]
                if g_state[j, c_idx] != 0:
                    continue
                if s_j >= e_j:
                    g_cache[j, c_idx] = 0.0
                    g_state[j, c_idx] = 1
                    continue
                r_j = r_mat[c_idx, j]
                mx_j = r_j if r_j > c_rmax else c_rmax
                if mx_j < 1.0:
                    mx_j = 1.0
                eps_j = eps_scale * mx_j
                thr_non = 0.5 * (r_j - eps_j)
                lo = s_j
                hi = e_j
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if cl_rho1[mid] <= thr_non:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo >= e_j:
                    g_cache[j, c_idx] = 0.0
                    g_state[j, c_idx] = 1
                else:
                    g_state[j, c_idx] = 2
                    non_j[n_non] = j
                    non_b[n_non] = b_idx
                    non_lo[n_non] = lo
                    n_non += 1

        # 4. Single parallel evaluation pass (or zero-barrier sequential when tiny work)
        non_g_out = np.zeros(n_non, dtype=np.float64)
        non_ev_out = np.zeros(n_non, dtype=np.int64)
        own_h_out = np.zeros(n_own, dtype=np.float64)
        own_ev_out = np.zeros(n_own, dtype=np.int64)
        n_total = n_non + n_own

        est_work_pts = 0
        for t in range(n_non):
            est_work_pts += cl_end[non_j[t]] - non_lo[t]
        for oidx in range(n_own):
            slot = own_slot[oidx]
            est_work_pts += cl_end[slot] - cl_start[slot]

        if est_work_pts * d < 4096:
            for t in range(n_non):
                j = non_j[t]
                c_idx = batch[non_b[t]]
                cand_orig = cand_orig_idx[c_idx]
                lo = non_lo[t]
                e_j = cl_end[j]
                g_j = 0.0
                ev = e_j - lo
                for pos in range(lo, e_j):
                    o = cl_orig_idx[pos]
                    d_oc = (
                        0.0
                        if (same_space and o == cand_orig)
                        else _eval_pair_feature_f64(
                            X_cli, X_cand, z_cli, z_cand, o, cand_orig, metric_code, d
                        )
                    )
                    d1_o = cl_d1[pos]
                    if d_oc < d1_o:
                        g_j += cl_w[pos] * (d_oc - d1_o)
                non_g_out[t] = g_j
                non_ev_out[t] = ev
            for oidx in range(n_own):
                slot = own_slot[oidx]
                c_idx = batch[own_b[oidx]]
                cand_orig = cand_orig_idx[c_idx]
                h_val = 0.0
                ev = 0
                if cl_start[slot] < cl_end[slot]:
                    r_slot = r_mat[c_idx, slot]
                    mx_own_c = r_slot if r_slot > cl_rho_max[slot] else cl_rho_max[slot]
                    if cl_rho2_max[slot] > mx_own_c:
                        mx_own_c = cl_rho2_max[slot]
                    if mx_own_c < 1.0:
                        mx_own_c = 1.0
                    eps_own_c = eps_scale * mx_own_c
                    if r_slot >= cl_rho_max[slot] + cl_rho2_max[slot] + eps_own_c:
                        h_val = cl_rem_loss[slot]
                    else:
                        for sh in range(cl_sh_start[slot], cl_sh_end[slot]):
                            mx_sh = r_slot if r_slot > sh_rho_max[sh] else sh_rho_max[sh]
                            if sh_rho2_max[sh] > mx_sh:
                                mx_sh = sh_rho2_max[sh]
                            if mx_sh < 1.0:
                                mx_sh = 1.0
                            eps_sh = eps_scale * mx_sh
                            if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh:
                                h_val += sh_rem_loss[sh]
                                continue
                            for pos in range(sh_pt_start[sh], sh_pt_end[sh]):
                                d1_o = cl_d1[pos]
                                d2_o = cl_d2[pos]
                                if cl_rho1[pos] + cl_rho2[pos] <= r_slot - eps_sh:
                                    h_val += cl_w[pos] * (d2_o - d1_o)
                                    continue
                                o = cl_orig_idx[pos]
                                d_oc = (
                                    0.0
                                    if (same_space and o == cand_orig)
                                    else _eval_pair_feature_f64(
                                        X_cli,
                                        X_cand,
                                        z_cli,
                                        z_cand,
                                        o,
                                        cand_orig,
                                        metric_code,
                                        d,
                                    )
                                )
                                ev += 1
                                d_use = d_oc if d_oc < d2_o else d2_o
                                h_val += cl_w[pos] * (d_use - d1_o)
                own_h_out[oidx] = h_val
                own_ev_out[oidx] = ev
        elif n_total >= 16:
            for t in nb.prange(n_total):
                if t < n_non:
                    j = non_j[t]
                    c_idx = batch[non_b[t]]
                    cand_orig = cand_orig_idx[c_idx]
                    lo = non_lo[t]
                    e_j = cl_end[j]
                    g_j = 0.0
                    ev = e_j - lo
                    for pos in range(lo, e_j):
                        o = cl_orig_idx[pos]
                        d_oc = (
                            0.0
                            if (same_space and o == cand_orig)
                            else _eval_pair_feature_f64(
                                X_cli, X_cand, z_cli, z_cand, o, cand_orig, metric_code, d
                            )
                        )
                        d1_o = cl_d1[pos]
                        if d_oc < d1_o:
                            g_j += cl_w[pos] * (d_oc - d1_o)
                    non_g_out[t] = g_j
                    non_ev_out[t] = ev
                else:
                    oidx = t - n_non
                    slot = own_slot[oidx]
                    c_idx = batch[own_b[oidx]]
                    cand_orig = cand_orig_idx[c_idx]
                    h_val = 0.0
                    ev = 0
                    if cl_start[slot] < cl_end[slot]:
                        r_slot = r_mat[c_idx, slot]
                        mx_own_c = r_slot if r_slot > cl_rho_max[slot] else cl_rho_max[slot]
                        if cl_rho2_max[slot] > mx_own_c:
                            mx_own_c = cl_rho2_max[slot]
                        if mx_own_c < 1.0:
                            mx_own_c = 1.0
                        eps_own_c = eps_scale * mx_own_c
                        if r_slot >= cl_rho_max[slot] + cl_rho2_max[slot] + eps_own_c:
                            h_val = cl_rem_loss[slot]
                        else:
                            for sh in range(cl_sh_start[slot], cl_sh_end[slot]):
                                mx_sh = r_slot if r_slot > sh_rho_max[sh] else sh_rho_max[sh]
                                if sh_rho2_max[sh] > mx_sh:
                                    mx_sh = sh_rho2_max[sh]
                                if mx_sh < 1.0:
                                    mx_sh = 1.0
                                eps_sh = eps_scale * mx_sh
                                if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh:
                                    h_val += sh_rem_loss[sh]
                                    continue
                                for pos in range(sh_pt_start[sh], sh_pt_end[sh]):
                                    d1_o = cl_d1[pos]
                                    d2_o = cl_d2[pos]
                                    if cl_rho1[pos] + cl_rho2[pos] <= r_slot - eps_sh:
                                        h_val += cl_w[pos] * (d2_o - d1_o)
                                        continue
                                    o = cl_orig_idx[pos]
                                    d_oc = (
                                        0.0
                                        if (same_space and o == cand_orig)
                                        else _eval_pair_feature_f64(
                                            X_cli,
                                            X_cand,
                                            z_cli,
                                            z_cand,
                                            o,
                                            cand_orig,
                                            metric_code,
                                            d,
                                        )
                                    )
                                    ev += 1
                                    d_use = d_oc if d_oc < d2_o else d2_o
                                    h_val += cl_w[pos] * (d_use - d1_o)
                    own_h_out[oidx] = h_val
                    own_ev_out[oidx] = ev
        else:
            raw_ch = 0
            tot_pts = 0
            for t in range(n_non):
                m_pts = cl_end[non_j[t]] - non_lo[t]
                if m_pts > 0:
                    tot_pts += m_pts
                    raw_ch += (m_pts + 255) // 256
            for oidx in range(n_own):
                slot = own_slot[oidx]
                if cl_start[slot] >= cl_end[slot]:
                    continue
                c_idx = batch[own_b[oidx]]
                r_slot = r_mat[c_idx, slot]
                mx_own_c = r_slot if r_slot > cl_rho_max[slot] else cl_rho_max[slot]
                if cl_rho2_max[slot] > mx_own_c:
                    mx_own_c = cl_rho2_max[slot]
                if mx_own_c < 1.0:
                    mx_own_c = 1.0
                eps_own_c = eps_scale * mx_own_c
                if r_slot >= cl_rho_max[slot] + cl_rho2_max[slot] + eps_own_c:
                    own_h_out[oidx] = cl_rem_loss[slot]
                    continue
                for sh in range(cl_sh_start[slot], cl_sh_end[slot]):
                    mx_sh = r_slot if r_slot > sh_rho_max[sh] else sh_rho_max[sh]
                    if sh_rho2_max[sh] > mx_sh:
                        mx_sh = sh_rho2_max[sh]
                    if mx_sh < 1.0:
                        mx_sh = 1.0
                    eps_sh = eps_scale * mx_sh
                    if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh:
                        own_h_out[oidx] += sh_rem_loss[sh]
                        continue
                    m_pts = sh_pt_end[sh] - sh_pt_start[sh]
                    if m_pts > 0:
                        tot_pts += m_pts
                        raw_ch += (m_pts + 255) // 256

            if raw_ch > 0:
                ch_sz = 256 if raw_ch <= 512 else max(256, (tot_pts + 511) // 512)
                n_ch = 0
                for t in range(n_non):
                    m_pts = cl_end[non_j[t]] - non_lo[t]
                    if m_pts > 0:
                        n_ch += (m_pts + ch_sz - 1) // ch_sz
                for oidx in range(n_own):
                    slot = own_slot[oidx]
                    if cl_start[slot] >= cl_end[slot]:
                        continue
                    c_idx = batch[own_b[oidx]]
                    r_slot = r_mat[c_idx, slot]
                    mx_own_c = r_slot if r_slot > cl_rho_max[slot] else cl_rho_max[slot]
                    if cl_rho2_max[slot] > mx_own_c:
                        mx_own_c = cl_rho2_max[slot]
                    if mx_own_c < 1.0:
                        mx_own_c = 1.0
                    eps_own_c = eps_scale * mx_own_c
                    if r_slot >= cl_rho_max[slot] + cl_rho2_max[slot] + eps_own_c:
                        continue
                    for sh in range(cl_sh_start[slot], cl_sh_end[slot]):
                        mx_sh = r_slot if r_slot > sh_rho_max[sh] else sh_rho_max[sh]
                        if sh_rho2_max[sh] > mx_sh:
                            mx_sh = sh_rho2_max[sh]
                        if mx_sh < 1.0:
                            mx_sh = 1.0
                        eps_sh = eps_scale * mx_sh
                        if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh:
                            continue
                        m_pts = sh_pt_end[sh] - sh_pt_start[sh]
                        if m_pts > 0:
                            n_ch += (m_pts + ch_sz - 1) // ch_sz

                ch_is_own = np.empty(n_ch, dtype=np.uint8)
                ch_task = np.empty(n_ch, dtype=np.int64)
                ch_cand = np.empty(n_ch, dtype=np.int64)
                ch_p0 = np.empty(n_ch, dtype=np.int64)
                ch_p1 = np.empty(n_ch, dtype=np.int64)
                ch_r = np.empty(n_ch, dtype=np.float64)
                ch_eps = np.empty(n_ch, dtype=np.float64)
                ch_sum = np.zeros(n_ch, dtype=np.float64)
                ch_ev = np.zeros(n_ch, dtype=np.int64)

                ci = 0
                for t in range(n_non):
                    lo = non_lo[t]
                    e_j = cl_end[non_j[t]]
                    if e_j > lo:
                        cand_orig = cand_orig_idx[batch[non_b[t]]]
                        p0 = lo
                        while p0 < e_j:
                            p1 = p0 + ch_sz
                            if p1 > e_j:
                                p1 = e_j
                            ch_is_own[ci] = 0
                            ch_task[ci] = t
                            ch_cand[ci] = cand_orig
                            ch_p0[ci] = p0
                            ch_p1[ci] = p1
                            ch_r[ci] = 0.0
                            ch_eps[ci] = 0.0
                            ci += 1
                            p0 = p1
                for oidx in range(n_own):
                    slot = own_slot[oidx]
                    if cl_start[slot] >= cl_end[slot]:
                        continue
                    c_idx = batch[own_b[oidx]]
                    r_slot = r_mat[c_idx, slot]
                    mx_own_c = r_slot if r_slot > cl_rho_max[slot] else cl_rho_max[slot]
                    if cl_rho2_max[slot] > mx_own_c:
                        mx_own_c = cl_rho2_max[slot]
                    if mx_own_c < 1.0:
                        mx_own_c = 1.0
                    eps_own_c = eps_scale * mx_own_c
                    if r_slot >= cl_rho_max[slot] + cl_rho2_max[slot] + eps_own_c:
                        continue
                    cand_orig = cand_orig_idx[c_idx]
                    for sh in range(cl_sh_start[slot], cl_sh_end[slot]):
                        mx_sh = r_slot if r_slot > sh_rho_max[sh] else sh_rho_max[sh]
                        if sh_rho2_max[sh] > mx_sh:
                            mx_sh = sh_rho2_max[sh]
                        if mx_sh < 1.0:
                            mx_sh = 1.0
                        eps_sh = eps_scale * mx_sh
                        if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh:
                            continue
                        pt_s = sh_pt_start[sh]
                        pt_e = sh_pt_end[sh]
                        p0 = pt_s
                        while p0 < pt_e:
                            p1 = p0 + ch_sz
                            if p1 > pt_e:
                                p1 = pt_e
                            ch_is_own[ci] = 1
                            ch_task[ci] = oidx
                            ch_cand[ci] = cand_orig
                            ch_p0[ci] = p0
                            ch_p1[ci] = p1
                            ch_r[ci] = r_slot
                            ch_eps[ci] = eps_sh
                            ci += 1
                            p0 = p1

                for ch in nb.prange(n_ch):
                    is_own = ch_is_own[ch]
                    cand_orig = ch_cand[ch]
                    p0 = ch_p0[ch]
                    p1 = ch_p1[ch]
                    acc = 0.0
                    ev = 0
                    if is_own == 0:
                        for pos in range(p0, p1):
                            o = cl_orig_idx[pos]
                            d_oc = (
                                0.0
                                if (same_space and o == cand_orig)
                                else _eval_pair_feature_f64(
                                    X_cli, X_cand, z_cli, z_cand, o, cand_orig, metric_code, d
                                )
                            )
                            ev += 1
                            d1_o = cl_d1[pos]
                            if d_oc < d1_o:
                                acc += cl_w[pos] * (d_oc - d1_o)
                    else:
                        r_val = ch_r[ch]
                        eps_val = ch_eps[ch]
                        for pos in range(p0, p1):
                            d1_o = cl_d1[pos]
                            d2_o = cl_d2[pos]
                            if cl_rho1[pos] + cl_rho2[pos] <= r_val - eps_val:
                                acc += cl_w[pos] * (d2_o - d1_o)
                                continue
                            o = cl_orig_idx[pos]
                            d_oc = (
                                0.0
                                if (same_space and o == cand_orig)
                                else _eval_pair_feature_f64(
                                    X_cli, X_cand, z_cli, z_cand, o, cand_orig, metric_code, d
                                )
                            )
                            ev += 1
                            d_use = d_oc if d_oc < d2_o else d2_o
                            acc += cl_w[pos] * (d_use - d1_o)
                    ch_sum[ch] = acc
                    ch_ev[ch] = ev

                for ch in range(n_ch):
                    tk = ch_task[ch]
                    if ch_is_own[ch] == 0:
                        non_g_out[tk] += ch_sum[ch]
                        non_ev_out[tk] += ch_ev[ch]
                    else:
                        own_h_out[tk] += ch_sum[ch]
                        own_ev_out[tk] += ch_ev[ch]

        # 5. Race-free cache commit & canonical (slot, b_idx) piecewise tau_eff scan
        tot_eval = 0
        for t in range(n_non):
            j = non_j[t]
            c_idx = batch[non_b[t]]
            g_cache[j, c_idx] = non_g_out[t]
            g_state[j, c_idx] = 1
            tot_eval += non_ev_out[t]
        for oidx in range(n_own):
            tot_eval += own_ev_out[oidx]

        best_slot = -1
        best_cand = -1
        best_delta = 0.0
        for oidx in range(n_own):
            slot = own_slot[oidx]
            b_idx = own_b[oidx]
            tau_eff = (
                (best_delta - tie_tol)
                if (best_slot >= 0 and best_delta < thresh_eff)
                else thresh_eff
            )
            if lb_buf[slot, b_idx] >= tau_eff:
                continue
            c_idx = batch[b_idx]
            g_tot = 0.0
            for j in range(slot):
                g_tot += g_cache[j, c_idx]
            for j in range(slot + 1, k):
                g_tot += g_cache[j, c_idx]
            val = own_h_out[oidx] + g_tot
            if val < tau_eff:
                best_delta = val
                best_slot = slot
                best_cand = int(c_idx)

        return best_slot, best_cand, best_delta, tot_eval

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _trishell_eval_minibatch_fused_precomputed_numba(
        D_T: np.ndarray,
        apply_zero_r_guard: bool,
        batch: np.ndarray,
        r_mat: np.ndarray,
        thresh_eff: float,
        tie_tol: float,
        eps_scale: float,
        cand_orig_idx: np.ndarray,
        cl_orig_idx: np.ndarray,
        cl_w: np.ndarray,
        cl_d1: np.ndarray,
        cl_d2: np.ndarray,
        cl_rho1: np.ndarray,
        cl_rho2: np.ndarray,
        cl_start: np.ndarray,
        cl_end: np.ndarray,
        cl_sh_start: np.ndarray,
        cl_sh_end: np.ndarray,
        cl_rho_max: np.ndarray,
        cl_rho2_max: np.ndarray,
        cl_rem_loss: np.ndarray,
        sh_pt_start: np.ndarray,
        sh_pt_end: np.ndarray,
        sh_rho_max: np.ndarray,
        sh_rho2_max: np.ndarray,
        sh_rem_loss: np.ndarray,
        g_cache: np.ndarray,
        g_state: np.ndarray,
        g_lb_mat: np.ndarray,
        h_lb_mat: np.ndarray,
        lb_buf: np.ndarray,
        use_lb_mat: bool,
        check_dense_fallback: bool,
        dense_fallback_ratio: float,
    ) -> tuple[int, int, float, int]:
        m_b = batch.shape[0]
        k = r_mat.shape[1]
        n_pos = cl_orig_idx.shape[0]
        if m_b == 0 or k == 0:
            return -1, -1, 0.0, 0

        min_lb = np.inf
        if use_lb_mat:
            for t in range(m_b):
                c = batch[t]
                pref = 0.0
                lb_buf[0, t] = 0.0
                for j in range(1, k):
                    pref = pref + g_lb_mat[j - 1, c]
                    lb_buf[j, t] = pref
                suff = 0.0
                v_last = (lb_buf[k - 1, t] + 0.0) + h_lb_mat[k - 1, c]
                lb_buf[k - 1, t] = v_last
                if v_last < min_lb:
                    min_lb = v_last
                for j in range(k - 2, -1, -1):
                    suff = suff + g_lb_mat[j + 1, c]
                    v_j = (lb_buf[j, t] + suff) + h_lb_mat[j, c]
                    lb_buf[j, t] = v_j
                    if v_j < min_lb:
                        min_lb = v_j
        else:
            for j in range(k):
                for t in range(m_b):
                    v = lb_buf[j, t]
                    if v < min_lb:
                        min_lb = v

        if not (min_lb < thresh_eff):
            return -1, -1, 0.0, 0

        if check_dense_fallback and n_pos > 0:
            act_cnt_all = np.zeros(m_b, dtype=np.int64)
            for j in range(k):
                for t in range(m_b):
                    if lb_buf[j, t] < thresh_eff:
                        act_cnt_all[t] += 1
            h_est = 0.0
            g_est = 0.0
            for j in range(k):
                cl_sz = float(cl_end[j] - cl_start[j])
                if cl_sz <= 0.0:
                    continue
                cnt_h = 0
                cnt_g = 0
                for t in range(m_b):
                    is_act = lb_buf[j, t] < thresh_eff
                    if is_act:
                        cnt_h += 1
                    if (act_cnt_all[t] - (1 if is_act else 0)) > 0 and g_state[j, batch[t]] == 0:
                        cnt_g += 1
                h_est += cl_sz * float(cnt_h)
                g_est += cl_sz * float(cnt_g)
            if (h_est + g_est) > dense_fallback_ratio * float(n_pos * m_b):
                return -2, -1, 0.0, 0

        max_tasks = k * m_b
        own_slot = np.empty(max_tasks, dtype=np.int64)
        own_b = np.empty(max_tasks, dtype=np.int64)
        own_pos_mat = np.full((k, m_b), -1, dtype=np.int64)
        act_cnt_col = np.zeros(m_b, dtype=np.int64)
        n_own = 0
        for s in range(k):
            for b_idx in range(m_b):
                if lb_buf[s, b_idx] < thresh_eff:
                    c_idx = batch[b_idx]
                    if apply_zero_r_guard and r_mat[c_idx, s] == 0.0:
                        continue
                    own_slot[n_own] = s
                    own_b[n_own] = b_idx
                    own_pos_mat[s, b_idx] = n_own
                    n_own += 1
                    act_cnt_col[b_idx] += 1
        if n_own == 0:
            return -1, -1, 0.0, 0

        non_j = np.empty(max_tasks, dtype=np.int64)
        non_b = np.empty(max_tasks, dtype=np.int64)
        non_lo = np.empty(max_tasks, dtype=np.int64)
        n_non = 0
        for j in range(k):
            s_j = cl_start[j]
            e_j = cl_end[j]
            c_rmax = cl_rho_max[j]
            for b_idx in range(m_b):
                need_other = act_cnt_col[b_idx] - (1 if own_pos_mat[j, b_idx] >= 0 else 0)
                if need_other <= 0:
                    continue
                c_idx = batch[b_idx]
                if g_state[j, c_idx] != 0:
                    continue
                if s_j >= e_j:
                    g_cache[j, c_idx] = 0.0
                    g_state[j, c_idx] = 1
                    continue
                r_j = r_mat[c_idx, j]
                mx_j = r_j if r_j > c_rmax else c_rmax
                if mx_j < 1.0:
                    mx_j = 1.0
                eps_j = eps_scale * mx_j
                thr_non = 0.5 * (r_j - eps_j)
                lo = s_j
                hi = e_j
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if cl_rho1[mid] <= thr_non:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo >= e_j:
                    g_cache[j, c_idx] = 0.0
                    g_state[j, c_idx] = 1
                else:
                    g_state[j, c_idx] = 2
                    non_j[n_non] = j
                    non_b[n_non] = b_idx
                    non_lo[n_non] = lo
                    n_non += 1

        non_g_out = np.zeros(n_non, dtype=np.float64)
        non_ev_out = np.zeros(n_non, dtype=np.int64)
        own_h_out = np.zeros(n_own, dtype=np.float64)
        own_ev_out = np.zeros(n_own, dtype=np.int64)
        n_total = n_non + n_own

        if n_total >= 16:
            for t in nb.prange(n_total):
                if t < n_non:
                    j = non_j[t]
                    c_idx = batch[non_b[t]]
                    cand_orig = cand_orig_idx[c_idx]
                    lo = non_lo[t]
                    e_j = cl_end[j]
                    g_j = 0.0
                    ev = e_j - lo
                    for pos in range(lo, e_j):
                        d_oc = np.float64(D_T[cand_orig, cl_orig_idx[pos]])
                        d1_o = cl_d1[pos]
                        if d_oc < d1_o:
                            g_j += cl_w[pos] * (d_oc - d1_o)
                    non_g_out[t] = g_j
                    non_ev_out[t] = ev
                else:
                    oidx = t - n_non
                    slot = own_slot[oidx]
                    c_idx = batch[own_b[oidx]]
                    cand_orig = cand_orig_idx[c_idx]
                    h_val = 0.0
                    ev = 0
                    if cl_start[slot] < cl_end[slot]:
                        r_slot = r_mat[c_idx, slot]
                        mx_own_c = r_slot if r_slot > cl_rho_max[slot] else cl_rho_max[slot]
                        if cl_rho2_max[slot] > mx_own_c:
                            mx_own_c = cl_rho2_max[slot]
                        if mx_own_c < 1.0:
                            mx_own_c = 1.0
                        eps_own_c = eps_scale * mx_own_c
                        if r_slot >= cl_rho_max[slot] + cl_rho2_max[slot] + eps_own_c:
                            h_val = cl_rem_loss[slot]
                        else:
                            for sh in range(cl_sh_start[slot], cl_sh_end[slot]):
                                mx_sh = r_slot if r_slot > sh_rho_max[sh] else sh_rho_max[sh]
                                if sh_rho2_max[sh] > mx_sh:
                                    mx_sh = sh_rho2_max[sh]
                                if mx_sh < 1.0:
                                    mx_sh = 1.0
                                eps_sh = eps_scale * mx_sh
                                if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh:
                                    h_val += sh_rem_loss[sh]
                                    continue
                                for pos in range(sh_pt_start[sh], sh_pt_end[sh]):
                                    d1_o = cl_d1[pos]
                                    d2_o = cl_d2[pos]
                                    if cl_rho1[pos] + cl_rho2[pos] <= r_slot - eps_sh:
                                        h_val += cl_w[pos] * (d2_o - d1_o)
                                        continue
                                    d_oc = np.float64(D_T[cand_orig, cl_orig_idx[pos]])
                                    ev += 1
                                    d_use = d_oc if d_oc < d2_o else d2_o
                                    h_val += cl_w[pos] * (d_use - d1_o)
                    own_h_out[oidx] = h_val
                    own_ev_out[oidx] = ev
        else:
            raw_ch = 0
            tot_pts = 0
            for t in range(n_non):
                m_pts = cl_end[non_j[t]] - non_lo[t]
                if m_pts > 0:
                    tot_pts += m_pts
                    raw_ch += (m_pts + 255) // 256
            for oidx in range(n_own):
                slot = own_slot[oidx]
                if cl_start[slot] >= cl_end[slot]:
                    continue
                c_idx = batch[own_b[oidx]]
                r_slot = r_mat[c_idx, slot]
                mx_own_c = r_slot if r_slot > cl_rho_max[slot] else cl_rho_max[slot]
                if cl_rho2_max[slot] > mx_own_c:
                    mx_own_c = cl_rho2_max[slot]
                if mx_own_c < 1.0:
                    mx_own_c = 1.0
                eps_own_c = eps_scale * mx_own_c
                if r_slot >= cl_rho_max[slot] + cl_rho2_max[slot] + eps_own_c:
                    own_h_out[oidx] = cl_rem_loss[slot]
                    continue
                for sh in range(cl_sh_start[slot], cl_sh_end[slot]):
                    mx_sh = r_slot if r_slot > sh_rho_max[sh] else sh_rho_max[sh]
                    if sh_rho2_max[sh] > mx_sh:
                        mx_sh = sh_rho2_max[sh]
                    if mx_sh < 1.0:
                        mx_sh = 1.0
                    eps_sh = eps_scale * mx_sh
                    if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh:
                        own_h_out[oidx] += sh_rem_loss[sh]
                        continue
                    m_pts = sh_pt_end[sh] - sh_pt_start[sh]
                    if m_pts > 0:
                        tot_pts += m_pts
                        raw_ch += (m_pts + 255) // 256

            if raw_ch > 0:
                ch_sz = 256 if raw_ch <= 512 else max(256, (tot_pts + 511) // 512)
                n_ch = 0
                for t in range(n_non):
                    m_pts = cl_end[non_j[t]] - non_lo[t]
                    if m_pts > 0:
                        n_ch += (m_pts + ch_sz - 1) // ch_sz
                for oidx in range(n_own):
                    slot = own_slot[oidx]
                    if cl_start[slot] >= cl_end[slot]:
                        continue
                    c_idx = batch[own_b[oidx]]
                    r_slot = r_mat[c_idx, slot]
                    mx_own_c = r_slot if r_slot > cl_rho_max[slot] else cl_rho_max[slot]
                    if cl_rho2_max[slot] > mx_own_c:
                        mx_own_c = cl_rho2_max[slot]
                    if mx_own_c < 1.0:
                        mx_own_c = 1.0
                    eps_own_c = eps_scale * mx_own_c
                    if r_slot >= cl_rho_max[slot] + cl_rho2_max[slot] + eps_own_c:
                        continue
                    for sh in range(cl_sh_start[slot], cl_sh_end[slot]):
                        mx_sh = r_slot if r_slot > sh_rho_max[sh] else sh_rho_max[sh]
                        if sh_rho2_max[sh] > mx_sh:
                            mx_sh = sh_rho2_max[sh]
                        if mx_sh < 1.0:
                            mx_sh = 1.0
                        eps_sh = eps_scale * mx_sh
                        if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh:
                            continue
                        m_pts = sh_pt_end[sh] - sh_pt_start[sh]
                        if m_pts > 0:
                            n_ch += (m_pts + ch_sz - 1) // ch_sz

                ch_is_own = np.empty(n_ch, dtype=np.uint8)
                ch_task = np.empty(n_ch, dtype=np.int64)
                ch_cand = np.empty(n_ch, dtype=np.int64)
                ch_p0 = np.empty(n_ch, dtype=np.int64)
                ch_p1 = np.empty(n_ch, dtype=np.int64)
                ch_r = np.empty(n_ch, dtype=np.float64)
                ch_eps = np.empty(n_ch, dtype=np.float64)
                ch_sum = np.zeros(n_ch, dtype=np.float64)
                ch_ev = np.zeros(n_ch, dtype=np.int64)

                ci = 0
                for t in range(n_non):
                    lo = non_lo[t]
                    e_j = cl_end[non_j[t]]
                    if e_j > lo:
                        cand_orig = cand_orig_idx[batch[non_b[t]]]
                        p0 = lo
                        while p0 < e_j:
                            p1 = p0 + ch_sz
                            if p1 > e_j:
                                p1 = e_j
                            ch_is_own[ci] = 0
                            ch_task[ci] = t
                            ch_cand[ci] = cand_orig
                            ch_p0[ci] = p0
                            ch_p1[ci] = p1
                            ch_r[ci] = 0.0
                            ch_eps[ci] = 0.0
                            ci += 1
                            p0 = p1
                for oidx in range(n_own):
                    slot = own_slot[oidx]
                    if cl_start[slot] >= cl_end[slot]:
                        continue
                    c_idx = batch[own_b[oidx]]
                    r_slot = r_mat[c_idx, slot]
                    mx_own_c = r_slot if r_slot > cl_rho_max[slot] else cl_rho_max[slot]
                    if cl_rho2_max[slot] > mx_own_c:
                        mx_own_c = cl_rho2_max[slot]
                    if mx_own_c < 1.0:
                        mx_own_c = 1.0
                    eps_own_c = eps_scale * mx_own_c
                    if r_slot >= cl_rho_max[slot] + cl_rho2_max[slot] + eps_own_c:
                        continue
                    cand_orig = cand_orig_idx[c_idx]
                    for sh in range(cl_sh_start[slot], cl_sh_end[slot]):
                        mx_sh = r_slot if r_slot > sh_rho_max[sh] else sh_rho_max[sh]
                        if sh_rho2_max[sh] > mx_sh:
                            mx_sh = sh_rho2_max[sh]
                        if mx_sh < 1.0:
                            mx_sh = 1.0
                        eps_sh = eps_scale * mx_sh
                        if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh:
                            continue
                        pt_s = sh_pt_start[sh]
                        pt_e = sh_pt_end[sh]
                        p0 = pt_s
                        while p0 < pt_e:
                            p1 = p0 + ch_sz
                            if p1 > pt_e:
                                p1 = pt_e
                            ch_is_own[ci] = 1
                            ch_task[ci] = oidx
                            ch_cand[ci] = cand_orig
                            ch_p0[ci] = p0
                            ch_p1[ci] = p1
                            ch_r[ci] = r_slot
                            ch_eps[ci] = eps_sh
                            ci += 1
                            p0 = p1

                for ch in nb.prange(n_ch):
                    is_own = ch_is_own[ch]
                    cand_orig = ch_cand[ch]
                    p0 = ch_p0[ch]
                    p1 = ch_p1[ch]
                    acc = 0.0
                    ev = 0
                    if is_own == 0:
                        for pos in range(p0, p1):
                            d_oc = np.float64(D_T[cand_orig, cl_orig_idx[pos]])
                            ev += 1
                            d1_o = cl_d1[pos]
                            if d_oc < d1_o:
                                acc += cl_w[pos] * (d_oc - d1_o)
                    else:
                        r_val = ch_r[ch]
                        eps_val = ch_eps[ch]
                        for pos in range(p0, p1):
                            d1_o = cl_d1[pos]
                            d2_o = cl_d2[pos]
                            if cl_rho1[pos] + cl_rho2[pos] <= r_val - eps_val:
                                acc += cl_w[pos] * (d2_o - d1_o)
                                continue
                            d_oc = np.float64(D_T[cand_orig, cl_orig_idx[pos]])
                            ev += 1
                            d_use = d_oc if d_oc < d2_o else d2_o
                            acc += cl_w[pos] * (d_use - d1_o)
                    ch_sum[ch] = acc
                    ch_ev[ch] = ev

                for ch in range(n_ch):
                    tk = ch_task[ch]
                    if ch_is_own[ch] == 0:
                        non_g_out[tk] += ch_sum[ch]
                        non_ev_out[tk] += ch_ev[ch]
                    else:
                        own_h_out[tk] += ch_sum[ch]
                        own_ev_out[tk] += ch_ev[ch]

        tot_eval = 0
        for t in range(n_non):
            j = non_j[t]
            c_idx = batch[non_b[t]]
            g_cache[j, c_idx] = non_g_out[t]
            g_state[j, c_idx] = 1
            tot_eval += non_ev_out[t]
        for oidx in range(n_own):
            tot_eval += own_ev_out[oidx]

        best_slot = -1
        best_cand = -1
        best_delta = 0.0
        for oidx in range(n_own):
            slot = own_slot[oidx]
            b_idx = own_b[oidx]
            tau_eff = (
                (best_delta - tie_tol)
                if (best_slot >= 0 and best_delta < thresh_eff)
                else thresh_eff
            )
            if lb_buf[slot, b_idx] >= tau_eff:
                continue
            c_idx = batch[b_idx]
            g_tot = 0.0
            for j in range(slot):
                g_tot += g_cache[j, c_idx]
            for j in range(slot + 1, k):
                g_tot += g_cache[j, c_idx]
            val = own_h_out[oidx] + g_tot
            if val < tau_eff:
                best_delta = val
                best_slot = slot
                best_cand = int(c_idx)

        return best_slot, best_cand, best_delta, tot_eval

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _trishell_l2_gemm_epilogue_numba(
        D_tile: np.ndarray,
        cl_w: np.ndarray,
        cl_d1: np.ndarray,
        cl_d2: np.ndarray,
        is_own: np.ndarray,
        need_g: np.ndarray,
        g_out: np.ndarray,
        h_out: np.ndarray,
    ) -> None:
        m_slice = D_tile.shape[0]
        b_act = D_tile.shape[1]
        for col in nb.prange(b_act):
            do_g = need_g[col]
            do_h = is_own[col]
            g_acc = 0.0
            h_acc = 0.0
            if do_g and do_h:
                for r in range(m_slice):
                    d_oc = D_tile[r, col]
                    w_o = cl_w[r]
                    d1_o = cl_d1[r]
                    d2_o = cl_d2[r]
                    if d_oc < d1_o:
                        g_acc += w_o * (d_oc - d1_o)
                    d_use = d_oc if d_oc < d2_o else d2_o
                    h_acc += w_o * (d_use - d1_o)
            elif do_g:
                for r in range(m_slice):
                    d_oc = D_tile[r, col]
                    d1_o = cl_d1[r]
                    if d_oc < d1_o:
                        g_acc += cl_w[r] * (d_oc - d1_o)
            elif do_h:
                for r in range(m_slice):
                    d_oc = D_tile[r, col]
                    d1_o = cl_d1[r]
                    d2_o = cl_d2[r]
                    d_use = d_oc if d_oc < d2_o else d2_o
                    h_acc += cl_w[r] * (d_use - d1_o)
            if do_g:
                g_out[col] += g_acc
            if do_h:
                h_out[col] += h_acc

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _trishell_cosine_gemm_epilogue_numba(
        G_dot: np.ndarray,
        z_r: np.ndarray,
        z_c: np.ndarray,
        pts_orig: np.ndarray,
        cands_orig: np.ndarray,
        same_space: bool,
        cl_w: np.ndarray,
        cl_d1: np.ndarray,
        cl_d2: np.ndarray,
        is_own: np.ndarray,
        need_g: np.ndarray,
        g_out: np.ndarray,
        h_out: np.ndarray,
    ) -> None:
        m_slice = G_dot.shape[0]
        b_act = G_dot.shape[1]
        for col in nb.prange(b_act):
            c_orig = cands_orig[col]
            zc = z_c[col]
            do_g = need_g[col]
            do_h = is_own[col]
            g_acc = 0.0
            h_acc = 0.0
            for r in range(m_slice):
                if same_space and pts_orig[r] == c_orig:
                    d_oc = 0.0
                elif z_r[r] or zc:
                    d_oc = 0.0 if (z_r[r] and zc) else 1.0
                else:
                    dot = G_dot[r, col]
                    if dot > 1.0:
                        dot = 1.0
                    elif dot < -1.0:
                        dot = -1.0
                    d_oc = 1.0 - dot
                    if d_oc < 0.0:
                        d_oc = 0.0
                    elif d_oc > 2.0:
                        d_oc = 2.0
                w_o = cl_w[r]
                d1_o = cl_d1[r]
                d2_o = cl_d2[r]
                if do_g and d_oc < d1_o:
                    g_acc += w_o * (d_oc - d1_o)
                if do_h:
                    d_use = d_oc if d_oc < d2_o else d2_o
                    h_acc += w_o * (d_use - d1_o)
            if do_g:
                g_out[col] += g_acc
            if do_h:
                h_out[col] += h_acc



def _blocked_tile_sizes(m: int, b: int, d: int, target_bytes: int = 8 * 1024 * 1024) -> tuple[int, int]:
    """Choose row/col tile sizes so temporary `(tm, tb, d)` float64 diffs fit within `target_bytes`."""
    elems_per_pair = max(1, d) * 8
    max_pairs = max(1, target_bytes // elems_per_pair)
    tb = min(b, max(1, min(64, max_pairs)))
    tm = min(m, max(1, max_pairs // tb))
    return tm, tb


def l1_pairwise_numpy(
    A: np.ndarray, B: np.ndarray, dtype: np.dtype = np.dtype(np.float64)
) -> np.ndarray:
    """Pure-NumPy blocked Manhattan (L1) distance matrix."""
    A64 = np.ascontiguousarray(A, dtype=np.float64)
    B64 = np.ascontiguousarray(B, dtype=np.float64)
    m, d = A64.shape
    b = B64.shape[0]
    out = np.empty((m, b), dtype=dtype)
    tm, tb = _blocked_tile_sizes(m, b, d)
    for i0 in range(0, m, tm):
        i1 = min(m, i0 + tm)
        A_t = A64[i0:i1]
        for j0 in range(0, b, tb):
            j1 = min(b, j0 + tb)
            diff = np.abs(A_t[:, None, :] - B64[j0:j1][None, :, :])
            out[i0:i1, j0:j1] = np.sum(diff, axis=2, dtype=np.float64)
    return out


def linf_pairwise_numpy(
    A: np.ndarray, B: np.ndarray, dtype: np.dtype = np.dtype(np.float64)
) -> np.ndarray:
    """Pure-NumPy blocked Chebyshev (L_inf) distance matrix."""
    A64 = np.ascontiguousarray(A, dtype=np.float64)
    B64 = np.ascontiguousarray(B, dtype=np.float64)
    m, d = A64.shape
    b = B64.shape[0]
    out = np.empty((m, b), dtype=dtype)
    tm, tb = _blocked_tile_sizes(m, b, d)
    for i0 in range(0, m, tm):
        i1 = min(m, i0 + tm)
        A_t = A64[i0:i1]
        for j0 in range(0, b, tb):
            j1 = min(b, j0 + tb)
            diff = np.abs(A_t[:, None, :] - B64[j0:j1][None, :, :])
            out[i0:i1, j0:j1] = np.max(diff, axis=2)
    return out


def l2_direct_pairwise_numpy(
    A: np.ndarray,
    B: np.ndarray,
    squared: bool = False,
    dtype: np.dtype = np.dtype(np.float64),
) -> np.ndarray:
    """Pure-NumPy blocked direct difference-accumulate L2 / sqL2 distance matrix."""
    A64 = np.ascontiguousarray(A, dtype=np.float64)
    B64 = np.ascontiguousarray(B, dtype=np.float64)
    m, d = A64.shape
    b = B64.shape[0]
    out = np.empty((m, b), dtype=dtype)
    tm, tb = _blocked_tile_sizes(m, b, d)
    for i0 in range(0, m, tm):
        i1 = min(m, i0 + tm)
        A_t = A64[i0:i1]
        for j0 in range(0, b, tb):
            j1 = min(b, j0 + tb)
            diff = A_t[:, None, :] - B64[j0:j1][None, :, :]
            sq = np.einsum("ijd,ijd->ij", diff, diff)
            out[i0:i1, j0:j1] = sq if squared else np.sqrt(sq)
    return out


def cosine_pairwise_numpy(
    U_a: np.ndarray,
    z_a: np.ndarray,
    U_b: np.ndarray,
    z_b: np.ndarray,
    dtype: np.dtype = np.dtype(np.float64),
) -> np.ndarray:
    """Pure-NumPy blocked cosine dissimilarity from unit vectors and zero masks."""
    m, d = U_a.shape
    b = U_b.shape[0]
    out = np.empty((m, b), dtype=dtype)
    tm, tb = _blocked_tile_sizes(m, b, max(1, d))
    tm = max(tm, min(m, 512))
    tb = max(tb, min(b, 256))
    for i0 in range(0, m, tm):
        i1 = min(m, i0 + tm)
        Ua_t = U_a[i0:i1]
        zr = z_a[i0:i1, None]
        for j0 in range(0, b, tb):
            j1 = min(b, j0 + tb)
            sim = np.clip(Ua_t @ U_b[j0:j1].T, -1.0, 1.0)
            val = np.clip(1.0 - sim, 0.0, 2.0)
            zc = z_b[None, j0:j1]
            any_z = zr | zc
            if np.any(any_z):
                val = np.where(any_z, np.where(zr & zc, 0.0, 1.0), val)
            out[i0:i1, j0:j1] = val
    return out


def cosine_rho_pairwise_numpy(
    U_a: np.ndarray,
    z_a: np.ndarray,
    U_b: np.ndarray,
    z_b: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy blocked float64 half-chord cosine metric rho = sqrt(0.5)||u - v||_2."""
    m, d = U_a.shape
    b = U_b.shape[0]
    out = np.empty((m, b), dtype=np.float64)
    tm, tb = _blocked_tile_sizes(m, b, d)
    for i0 in range(0, m, tm):
        i1 = min(m, i0 + tm)
        Ua_t = U_a[i0:i1]
        zr = z_a[i0:i1, None]
        for j0 in range(0, b, tb):
            j1 = min(b, j0 + tb)
            diff = Ua_t[:, None, :] - U_b[j0:j1][None, :, :]
            sq = np.einsum("ijd,ijd->ij", diff, diff)
            rho = np.sqrt(0.5 * np.maximum(sq, 0.0))
            zc = z_b[None, j0:j1]
            any_z = zr | zc
            if np.any(any_z):
                rho = np.where(any_z, np.where(zr & zc, 0.0, 1.0), rho)
            out[i0:i1, j0:j1] = rho
    return out


def cosine_half_chord_pairwise(
    X_a: np.ndarray,
    X_b: Optional[np.ndarray] = None,
    _unit_a: Optional[tuple[np.ndarray, np.ndarray]] = None,
    _unit_b: Optional[tuple[np.ndarray, np.ndarray]] = None,
    use_numba: bool = True,
) -> np.ndarray:
    """Compute exact float64 half-chord cosine pseudometric rho(x, y) = d_cos(x, y)^(1/2)."""
    same_input = X_b is None or X_b is X_a
    if _unit_a is not None:
        U_a, z_a = _unit_a
    else:
        U_a, z_a = _prepare_cosine_unit(validate_features(X_a, name="X_a", dtype=None))
    if _unit_b is not None:
        U_b, z_b = _unit_b
    elif same_input:
        U_b, z_b = U_a, z_a
    else:
        U_b, z_b = _prepare_cosine_unit(validate_features(X_b, name="X_b", dtype=None))

    if use_numba and _HAS_NUMBA:
        out = np.empty((U_a.shape[0], U_b.shape[0]), dtype=np.float64)
        cosine_rho_pairwise_numba(U_a, z_a, U_b, z_b, out)
    else:
        out = cosine_rho_pairwise_numpy(U_a, z_a, U_b, z_b)
    if same_input and U_a is U_b:
        np.fill_diagonal(out, 0.0)
    return out


def cosine_gemm_epilogue_tile(
    G_dot: np.ndarray,
    z_r: np.ndarray,
    z_c: np.ndarray,
    out: np.ndarray,
    use_numba: bool = True,
) -> None:
    """Fused cosine epilogue over dot-product tile `G_dot = U_r @ U_c.T` into `out`."""
    if use_numba and _HAS_NUMBA:
        _cosine_gemm_epilogue_tile_numba(
            np.ascontiguousarray(G_dot),
            np.ascontiguousarray(z_r, dtype=bool),
            np.ascontiguousarray(z_c, dtype=bool),
            out,
        )
    else:
        sim = np.clip(G_dot, -1.0, 1.0)
        val = np.clip(1.0 - sim, 0.0, 2.0)
        any_z = z_r[:, None] | z_c[None, :]
        if np.any(any_z):
            val = np.where(any_z, np.where(z_r[:, None] & z_c[None, :], 0.0, 1.0), val)
        out[:] = val


def cosine_gemm_epilogue_swap(
    G_dot: np.ndarray,
    row_start: int,
    batch_cands: np.ndarray,
    z_r: np.ndarray,
    z_c: np.ndarray,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    weights: np.ndarray,
    d_xc: np.ndarray,
    delta_td_T: np.ndarray,
    zero_self: bool = True,
    use_numba: bool = True,
) -> None:
    """Fused cosine GEMM epilogue directly into FastPAM1 float64 swap accumulators."""
    if use_numba and _HAS_NUMBA:
        _cosine_gemm_epilogue_swap_numba(
            np.ascontiguousarray(G_dot),
            int(row_start),
            np.ascontiguousarray(batch_cands, dtype=np.int64),
            np.ascontiguousarray(z_r, dtype=bool),
            np.ascontiguousarray(z_c, dtype=bool),
            np.ascontiguousarray(n1, dtype=np.int64),
            np.ascontiguousarray(d1, dtype=np.float64),
            np.ascontiguousarray(d2, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            d_xc,
            delta_td_T,
            bool(zero_self),
        )
    else:
        D_tile = np.empty(G_dot.shape, dtype=np.float64)
        cosine_gemm_epilogue_tile(G_dot, z_r, z_c, D_tile, use_numba=False)
        accumulate_fastpam_tile_numpy(
            D_tile, row_start, batch_cands, n1, d1, d2, weights, d_xc, delta_td_T, zero_self=zero_self
        )


def accumulate_fastpam_precomputed(
    D_T: np.ndarray,
    batch_cands: np.ndarray,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    weights: np.ndarray,
    d_xc: np.ndarray,
    delta_td_T: np.ndarray,
    use_numba: bool = True,
) -> None:
    """Unit-stride FastPAM1 accumulation from pre-transposed `D_T[cand, o]` without copying `D[:, cands]`."""
    cands = np.ascontiguousarray(batch_cands, dtype=np.int64)
    if use_numba and _HAS_NUMBA:
        accumulate_fastpam_precomputed_numba(
            D_T,
            cands,
            np.ascontiguousarray(n1, dtype=np.int64),
            np.ascontiguousarray(d1, dtype=np.float64),
            np.ascontiguousarray(d2, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            d_xc,
            delta_td_T,
        )
    else:
        accumulate_fastpam_tile_numpy(
            D_T[cands].T, 0, cands, n1, d1, d2, weights, d_xc, delta_td_T, zero_self=False
        )


def accumulate_fastpam_precomputed_direct(
    D: np.ndarray,
    batch_cands: np.ndarray,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    weights: np.ndarray,
    d_xc: np.ndarray,
    delta_td_T: np.ndarray,
    use_numba: bool = True,
) -> None:
    """Direct-read FastPAM1 accumulation from `D[o, cand]` without allocating `D_T` or `D[:, cands]`."""
    cands = np.ascontiguousarray(batch_cands, dtype=np.int64)
    if use_numba and _HAS_NUMBA:
        accumulate_fastpam_precomputed_direct_numba(
            D,
            cands,
            np.ascontiguousarray(n1, dtype=np.int64),
            np.ascontiguousarray(d1, dtype=np.float64),
            np.ascontiguousarray(d2, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            d_xc,
            delta_td_T,
        )
    else:
        accumulate_fastpam_tile_numpy(
            D[:, cands], 0, cands, n1, d1, d2, weights, d_xc, delta_td_T, zero_self=False
        )


def accumulate_fastpam_tile_numpy(
    D_tile: np.ndarray,
    row_start: int,
    batch_cands: np.ndarray,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    weights: np.ndarray,
    d_xc: np.ndarray,
    delta_td_T: np.ndarray,
    zero_self: bool = True,
) -> None:
    """Vectorized float64 FastPAM1 tile accumulation in pure NumPy."""
    m_blk, b = D_tile.shape
    row_end = row_start + m_blk
    D64 = np.asarray(D_tile, dtype=np.float64)
    if zero_self:
        rows = np.arange(row_start, row_end, dtype=np.int64)[:, None]
        D64 = np.where(rows == batch_cands[None, :], 0.0, D64)

    w_sub = weights[row_start:row_end, None]
    d1_sub = d1[row_start:row_end, None]
    d2_sub = d2[row_start:row_end, None]
    n1_sub = n1[row_start:row_end]

    lt_d1 = D64 < d1_sub
    lt_d2 = (~lt_d1) & (D64 < d2_sub)

    d_xc += np.sum(np.where(lt_d1, w_sub * (D64 - d1_sub), 0.0), axis=0, dtype=np.float64)

    contrib = np.where(
        lt_d1,
        w_sub * (d1_sub - d2_sub),
        np.where(lt_d2, w_sub * (D64 - d2_sub), 0.0),
    )
    k = delta_td_T.shape[1]
    for slot in range(k):
        mask = n1_sub == slot
        if np.any(mask):
            delta_td_T[:, slot] += np.sum(contrib[mask], axis=0, dtype=np.float64)


def accumulate_fastpam_tile(
    D_tile: np.ndarray,
    row_start: int,
    batch_cands: np.ndarray,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    weights: np.ndarray,
    d_xc: np.ndarray,
    delta_td_T: np.ndarray,
    zero_self: bool = True,
    use_numba: bool = True,
) -> None:
    """Accumulate FastPAM1 shared gain & removal adjustments on a `(m_blk, b)` tile in float64."""
    if use_numba and _HAS_NUMBA:
        accumulate_fastpam_tile_numba(
            np.ascontiguousarray(D_tile),
            int(row_start),
            np.ascontiguousarray(batch_cands, dtype=np.int64),
            np.ascontiguousarray(n1, dtype=np.int64),
            np.ascontiguousarray(d1, dtype=np.float64),
            np.ascontiguousarray(d2, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            d_xc,
            delta_td_T,
            bool(zero_self),
        )
    else:
        accumulate_fastpam_tile_numpy(
            D_tile,
            int(row_start),
            batch_cands,
            n1,
            d1,
            d2,
            weights,
            d_xc,
            delta_td_T,
            zero_self=zero_self,
        )


def accumulate_fastpam_tile_direct_numpy(
    D_tile: np.ndarray,
    row_start: int,
    batch_cands: np.ndarray,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    weights: np.ndarray,
    delta_td_T: np.ndarray,
    zero_self: bool = True,
) -> None:
    """Direct 0.0-accumulated FastPAM1 tile accumulation in pure NumPy (no removal_losses cancellation)."""
    m_blk, _ = D_tile.shape
    row_end = row_start + m_blk
    D64 = np.asarray(D_tile, dtype=np.float64)
    if zero_self:
        rows = np.arange(row_start, row_end, dtype=np.int64)[:, None]
        D64 = np.where(rows == batch_cands[None, :], 0.0, D64)

    w_sub = weights[row_start:row_end, None]
    d1_sub = d1[row_start:row_end, None]
    d2_sub = d2[row_start:row_end, None]
    n1_sub = n1[row_start:row_end]

    lt_d1 = D64 < d1_sub
    d_xc_tile = np.sum(np.where(lt_d1, w_sub * (D64 - d1_sub), 0.0), axis=0, dtype=np.float64)
    delta_td_T += d_xc_tile[:, None]

    own_contrib = np.where(
        lt_d1,
        0.0,
        w_sub * (np.minimum(D64, d2_sub) - d1_sub),
    )
    k = delta_td_T.shape[1]
    for slot in range(k):
        mask = n1_sub == slot
        if np.any(mask):
            delta_td_T[:, slot] += np.sum(own_contrib[mask], axis=0, dtype=np.float64)


def accumulate_fastpam_tile_direct(
    D_tile: np.ndarray,
    row_start: int,
    batch_cands: np.ndarray,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    weights: np.ndarray,
    delta_td_T: np.ndarray,
    zero_self: bool = True,
    use_numba: bool = True,
) -> None:
    """Accumulate FastPAM1 swap deltas directly from 0.0 without `removal_losses`."""
    if use_numba and _HAS_NUMBA:
        accumulate_fastpam_tile_direct_numba(
            np.ascontiguousarray(D_tile),
            int(row_start),
            np.ascontiguousarray(batch_cands, dtype=np.int64),
            np.ascontiguousarray(n1, dtype=np.int64),
            np.ascontiguousarray(d1, dtype=np.float64),
            np.ascontiguousarray(d2, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            delta_td_T,
            bool(zero_self),
        )
    else:
        accumulate_fastpam_tile_direct_numpy(
            D_tile,
            int(row_start),
            batch_cands,
            n1,
            d1,
            d2,
            weights,
            delta_td_T,
            zero_self=zero_self,
        )


def simd_pairwise_distances(
    X_a: np.ndarray,
    X_b: Optional[np.ndarray] = None,
    metric: str = "manhattan",
    dtype: Optional[np.dtype] = None,
    use_numba: bool = True,
) -> np.ndarray:
    """Compute pairwise distances via Numba parallel SIMD kernels or blocked NumPy fallback."""
    if metric not in _METRIC_CODES:
        raise ValueError(f"Unsupported SIMD metric {metric!r}; expected one of {tuple(_METRIC_CODES)}")

    same_input = X_b is None or X_b is X_a
    A = validate_features(X_a, name="X_a", dtype=None)
    B = A if same_input else validate_features(X_b, name="X_b", dtype=None)
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {A.shape[1]} != {B.shape[1]}")

    out_dtype = np.dtype(np.float64 if dtype is None else dtype)
    if out_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(f"dtype must be float32 or float64, got {out_dtype}")

    A_c = np.ascontiguousarray(A)
    B_c = A_c if same_input else np.ascontiguousarray(B)
    m, b = A_c.shape[0], B_c.shape[0]

    if metric == "cosine":
        U_a, z_a = _prepare_cosine_unit(A_c)
        if same_input:
            U_b, z_b = U_a, z_a
        else:
            U_b, z_b = _prepare_cosine_unit(B_c)
        if use_numba and _HAS_NUMBA:
            out = np.empty((m, b), dtype=out_dtype)
            cosine_pairwise_numba(U_a, z_a, U_b, z_b, out)
        else:
            out = cosine_pairwise_numpy(U_a, z_a, U_b, z_b, dtype=out_dtype)
    elif use_numba and _HAS_NUMBA:
        out = np.empty((m, b), dtype=out_dtype)
        if metric == "manhattan":
            l1_pairwise_numba(A_c, B_c, out)
        elif metric == "chebyshev":
            linf_pairwise_numba(A_c, B_c, out)
        elif metric == "euclidean":
            l2_direct_pairwise_numba(A_c, B_c, out, False)
        else:
            l2_direct_pairwise_numba(A_c, B_c, out, True)
    else:
        if metric == "manhattan":
            out = l1_pairwise_numpy(A_c, B_c, dtype=out_dtype)
        elif metric == "chebyshev":
            out = linf_pairwise_numpy(A_c, B_c, dtype=out_dtype)
        elif metric == "euclidean":
            out = l2_direct_pairwise_numpy(A_c, B_c, squared=False, dtype=out_dtype)
        else:
            out = l2_direct_pairwise_numpy(A_c, B_c, squared=True, dtype=out_dtype)

    if same_input:
        np.fill_diagonal(out, 0.0)
    return out


def fused_simd_nearest_two(
    X: np.ndarray,
    medoid_indices: np.ndarray,
    metric: str = "manhattan",
    m_blk: int = 2048,
    use_numba: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(n1, n2, d1, d2)` in `O(k * m_blk)` memory using SIMD kernels."""
    n = X.shape[0]
    meds = np.asarray(medoid_indices, dtype=np.int64)
    k = len(meds)

    n1 = np.empty(n, dtype=np.int64)
    n2 = np.full(n, -1, dtype=np.int64)
    d1 = np.empty(n, dtype=np.float64)
    d2 = np.full(n, np.inf, dtype=np.float64)

    if metric == "cosine":
        U64, zero_mask = _prepare_cosine_unit(X)
        Um = np.ascontiguousarray(U64[meds])
        zm = np.ascontiguousarray(zero_mask[meds])
        for start in range(0, n, m_blk):
            end = min(n, start + m_blk)
            if use_numba and _HAS_NUMBA:
                d_tile = np.empty((end - start, k), dtype=np.float64)
                cosine_pairwise_numba(U64[start:end], zero_mask[start:end], Um, zm, d_tile)
            else:
                d_tile = cosine_pairwise_numpy(U64[start:end], zero_mask[start:end], Um, zm)
            rows = np.arange(start, end, dtype=np.int64)[:, None]
            d_tile[rows == meds[None, :]] = 0.0

            s1 = np.argmin(d_tile, axis=1).astype(np.int64)
            v1 = d_tile[np.arange(end - start), s1]
            n1[start:end] = s1
            d1[start:end] = v1
            if k > 1:
                d_tile[np.arange(end - start), s1] = np.inf
                s2 = np.argmin(d_tile, axis=1).astype(np.int64)
                n2[start:end] = s2
                d2[start:end] = d_tile[np.arange(end - start), s2]
        return n1, n2, d1, d2

    M_pts = np.ascontiguousarray(X[meds])
    for start in range(0, n, m_blk):
        end = min(n, start + m_blk)
        d_tile = simd_pairwise_distances(
            X[start:end], M_pts, metric=metric, dtype=np.float64, use_numba=use_numba
        )
        # Guarantee exact zero on self-medoids
        rows = np.arange(start, end, dtype=np.int64)[:, None]
        d_tile[rows == meds[None, :]] = 0.0

        s1 = np.argmin(d_tile, axis=1).astype(np.int64)
        v1 = d_tile[np.arange(end - start), s1]
        n1[start:end] = s1
        d1[start:end] = v1
        if k > 1:
            d_tile[np.arange(end - start), s1] = np.inf
            s2 = np.argmin(d_tile, axis=1).astype(np.int64)
            n2[start:end] = s2
            d2[start:end] = d_tile[np.arange(end - start), s2]

    return n1, n2, d1, d2


def select_best_swap_sequential(
    delta_td_T: np.ndarray,
    cands: np.ndarray,
    tie_tol: float = 0.0,
) -> tuple[int, int, float, int]:
    """Select best `(slot, cand, delta, j)` in canonical `(slot, cand)` order with `tie_tol`."""
    b, k = delta_td_T.shape
    best_slot = -1
    best_cand = -1
    best_delta = 0.0
    best_j = -1

    if b == 0 or k == 0:
        return best_slot, best_cand, best_delta, best_j

    if tie_tol <= 0.0:
        for slot in range(k):
            col = delta_td_T[:, slot]
            j = int(np.argmin(col))
            val = float(col[j])
            if val < best_delta:
                best_delta = val
                best_slot = slot
                best_cand = int(cands[j])
                best_j = j
        return best_slot, best_cand, best_delta, best_j

    for slot in range(k):
        col = delta_td_T[:, slot]
        mask = col < best_delta - tie_tol
        if not np.any(mask):
            continue
        j = int(np.argmax(mask))
        best_delta = float(col[j])
        best_slot = slot
        best_cand = int(cands[j])
        best_j = j
        while j + 1 < b:
            rem_mask = col[j + 1 :] < best_delta - tie_tol
            if not np.any(rem_mask):
                break
            j = j + 1 + int(np.argmax(rem_mask))
            best_delta = float(col[j])
            best_cand = int(cands[j])
            best_j = j

    return best_slot, best_cand, best_delta, best_j


def fused_simd_swap_deltas(
    X: np.ndarray,
    medoid_indices: np.ndarray,
    batch_cands: np.ndarray,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    weights: np.ndarray,
    removal_losses: np.ndarray,
    metric: str = "manhattan",
    m_blk: int = 2048,
    tie_tol: float = 0.0,
    use_numba: bool = True,
    _cosine_unit: Optional[tuple[np.ndarray, np.ndarray]] = None,
    direct: bool = False,
) -> tuple[int, int, float, np.ndarray]:
    """Evaluate FastPAM1 swap deltas for `batch_cands` in `float64` without `O(n^2)` RAM."""
    if metric not in _METRIC_CODES:
        raise ValueError(f"Unsupported SIMD metric {metric!r}")

    n = X.shape[0]
    cands = np.ascontiguousarray(batch_cands, dtype=np.int64)
    b = len(cands)
    k = len(medoid_indices)
    if b == 0:
        return -1, -1, 0.0, np.empty(0, dtype=np.float64)

    n1_64 = np.ascontiguousarray(n1, dtype=np.int64)
    d1_64 = np.ascontiguousarray(d1, dtype=np.float64)
    d2_64 = np.ascontiguousarray(d2, dtype=np.float64)
    w64 = np.ascontiguousarray(weights, dtype=np.float64)
    d_xc = np.zeros(b, dtype=np.float64)
    if direct:
        delta_td_T = np.zeros((b, k), dtype=np.float64)
    else:
        delta_td_T = np.broadcast_to(removal_losses[None, :], (b, k)).copy()

    U64: Optional[np.ndarray] = None
    zero_mask: Optional[np.ndarray] = None
    if metric == "cosine":
        if _cosine_unit is not None:
            U64, zero_mask = _cosine_unit
        else:
            U64, zero_mask = _prepare_cosine_unit(X)
        if use_numba and _HAS_NUMBA:
            if b < 16 and n > 4096:
                n_chunks = min(32, (n + 1023) // 1024)
                chunk_d_xc = np.zeros((n_chunks, b), dtype=np.float64)
                chunk_delta = np.zeros((n_chunks, b, k), dtype=np.float64)
                if direct:
                    _fused_simd_cosine_swap_chunked_direct_numba(
                        U64, zero_mask, cands, n1_64, d1_64, d2_64, w64, chunk_d_xc, chunk_delta
                    )
                    for ch in range(n_chunks):
                        d_xc += chunk_d_xc[ch]
                        delta_td_T += chunk_delta[ch]
                else:
                    chunk_rem = np.zeros((n_chunks, k), dtype=np.float64)
                    _fused_simd_cosine_swap_chunked_numba(
                        U64, zero_mask, cands, n1_64, d1_64, d2_64, w64, chunk_d_xc, chunk_rem, chunk_delta
                    )
                    delta_td_T.fill(0.0)
                    for ch in range(n_chunks):
                        d_xc += chunk_d_xc[ch]
                        delta_td_T += chunk_rem[ch][None, :] + chunk_delta[ch]
            else:
                if direct:
                    _fused_simd_cosine_swap_direct_numba(
                        U64, zero_mask, cands, n1_64, d1_64, d2_64, w64, d_xc, delta_td_T
                    )
                else:
                    _fused_simd_cosine_swap_numba(
                        U64, zero_mask, cands, n1_64, d1_64, d2_64, w64, d_xc, delta_td_T
                    )
        else:
            U_b = np.ascontiguousarray(U64[cands])
            z_b = np.ascontiguousarray(zero_mask[cands])
            delta_td_T.fill(0.0)
            for start in range(0, n, m_blk):
                end = min(n, start + m_blk)
                D_tile = cosine_pairwise_numpy(U64[start:end], zero_mask[start:end], U_b, z_b)
                accumulate_fastpam_tile_direct(
                    D_tile,
                    start,
                    cands,
                    n1_64,
                    d1_64,
                    d2_64,
                    w64,
                    delta_td_T,
                    zero_self=True,
                    use_numba=False,
                )
    elif use_numba and _HAS_NUMBA:
        X_c = np.ascontiguousarray(X)
        m_code = _METRIC_CODES[metric]
        if b < 16 and n > 4096:
            n_chunks = min(32, (n + 1023) // 1024)
            chunk_d_xc = np.zeros((n_chunks, b), dtype=np.float64)
            chunk_delta = np.zeros((n_chunks, b, k), dtype=np.float64)
            if direct:
                _fused_simd_swap_chunked_direct_numba(
                    X_c, cands, n1_64, d1_64, d2_64, w64, chunk_d_xc, chunk_delta, m_code
                )
                for ch in range(n_chunks):
                    d_xc += chunk_d_xc[ch]
                    delta_td_T += chunk_delta[ch]
            else:
                chunk_rem = np.zeros((n_chunks, k), dtype=np.float64)
                _fused_simd_swap_chunked_numba(
                    X_c, cands, n1_64, d1_64, d2_64, w64, chunk_d_xc, chunk_rem, chunk_delta, m_code
                )
                delta_td_T.fill(0.0)
                for ch in range(n_chunks):
                    d_xc += chunk_d_xc[ch]
                    delta_td_T += chunk_rem[ch][None, :] + chunk_delta[ch]
        else:
            if direct:
                _fused_simd_swap_direct_numba(
                    X_c, cands, n1_64, d1_64, d2_64, w64, d_xc, delta_td_T, m_code
                )
            else:
                _fused_simd_swap_numba(
                    X_c, cands, n1_64, d1_64, d2_64, w64, d_xc, delta_td_T, m_code
                )
    else:
        B_pts = np.ascontiguousarray(X[cands])
        delta_td_T.fill(0.0)
        for start in range(0, n, m_blk):
            end = min(n, start + m_blk)
            D_tile = simd_pairwise_distances(
                X[start:end], B_pts, metric=metric, dtype=np.float64, use_numba=False
            )
            accumulate_fastpam_tile_direct(
                D_tile,
                start,
                cands,
                n1_64,
                d1_64,
                d2_64,
                w64,
                delta_td_T,
                zero_self=True,
                use_numba=False,
            )

    delta_td_T += d_xc[:, None]
    meds_64 = np.ascontiguousarray(medoid_indices, dtype=np.int64)
    if metric == "cosine":
        assert U64 is not None and zero_mask is not None
        rho_cm = cosine_half_chord_pairwise(
            X[cands],
            X[meds_64],
            _unit_a=(np.ascontiguousarray(U64[cands]), np.ascontiguousarray(zero_mask[cands])),
            _unit_b=(np.ascontiguousarray(U64[meds_64]), np.ascontiguousarray(zero_mask[meds_64])),
            use_numba=(use_numba and _HAS_NUMBA),
        )
        delta_td_T[rho_cm == 0.0] = 0.0
    else:
        d_cm = simd_pairwise_distances(
            X[cands], X[meds_64], metric="chebyshev", dtype=np.float64, use_numba=(use_numba and _HAS_NUMBA)
        )
        delta_td_T[d_cm == 0.0] = 0.0
    best_slot, best_cand, best_delta, _ = select_best_swap_sequential(
        delta_td_T, cands, tie_tol=tie_tol
    )

    if best_cand >= 0:
        if metric == "cosine":
            assert U64 is not None and zero_mask is not None
            U_w = np.ascontiguousarray(U64[best_cand : best_cand + 1])
            z_w = np.ascontiguousarray(zero_mask[best_cand : best_cand + 1])
            if use_numba and _HAS_NUMBA:
                d_w = np.empty((n, 1), dtype=np.float64)
                cosine_pairwise_numba(U64, zero_mask, U_w, z_w, d_w)
                d_winner = d_w.ravel()
            else:
                d_winner = cosine_pairwise_numpy(U64, zero_mask, U_w, z_w).ravel()
        else:
            d_winner = simd_pairwise_distances(
                X, X[best_cand : best_cand + 1], metric=metric, dtype=np.float64, use_numba=use_numba
            ).ravel()
        d_winner[best_cand] = 0.0
    else:
        d_winner = np.empty(0, dtype=np.float64)

    return best_slot, best_cand, best_delta, d_winner


def fused_simd_1medoid_costs(
    X: np.ndarray,
    weights: np.ndarray,
    metric: str = "manhattan",
    m_blk: int = 2048,
    b_blk: int = 256,
    use_numba: bool = True,
) -> np.ndarray:
    """Compute exact weighted 1-medoid objective `costs[c] = sum_o w_o d(x_o, x_c)` in `O(b m_blk)` RAM."""
    if metric not in _METRIC_CODES:
        raise ValueError(f"Unsupported SIMD metric {metric!r}")
    n = X.shape[0]
    w64 = np.ascontiguousarray(weights, dtype=np.float64)
    costs = np.zeros(n, dtype=np.float64)
    if metric == "cosine":
        U64, zero_mask = _prepare_cosine_unit(X)
        if use_numba and _HAS_NUMBA:
            _fused_simd_cosine_1medoid_numba(U64, zero_mask, w64, costs)
        else:
            for c0 in range(0, n, b_blk):
                c1 = min(n, c0 + b_blk)
                Uc, zc = U64[c0:c1], zero_mask[c0:c1]
                acc = np.zeros(c1 - c0, dtype=np.float64)
                for r0 in range(0, n, m_blk):
                    r1 = min(n, r0 + m_blk)
                    tile = cosine_pairwise_numpy(U64[r0:r1], zero_mask[r0:r1], Uc, zc)
                    rows = np.arange(r0, r1, dtype=np.int64)[:, None]
                    cols = np.arange(c0, c1, dtype=np.int64)[None, :]
                    tile[rows == cols] = 0.0
                    acc += w64[r0:r1] @ tile
                costs[c0:c1] = acc
        return costs

    if use_numba and _HAS_NUMBA:
        _fused_simd_1medoid_costs_numba(np.ascontiguousarray(X), w64, costs, _METRIC_CODES[metric])
    else:
        for c0 in range(0, n, b_blk):
            c1 = min(n, c0 + b_blk)
            B = X[c0:c1]
            acc = np.zeros(c1 - c0, dtype=np.float64)
            for r0 in range(0, n, m_blk):
                r1 = min(n, r0 + m_blk)
                tile = simd_pairwise_distances(
                    X[r0:r1], B, metric=metric, dtype=np.float64, use_numba=False
                )
                rows = np.arange(r0, r1, dtype=np.int64)[:, None]
                cols = np.arange(c0, c1, dtype=np.int64)[None, :]
                tile[rows == cols] = 0.0
                acc += w64[r0:r1] @ tile
            costs[c0:c1] = acc
    return costs


def fused_simd_lagrangian_costs(
    X: np.ndarray,
    weights: np.ndarray,
    lam: np.ndarray,
    k: Optional[int] = None,
    metric: str = "manhattan",
    m_blk: int = 2048,
    b_blk: int = 256,
    use_numba: bool = True,
) -> tuple[np.ndarray, Optional[np.ndarray], float]:
    """Compute Lagrangian column costs `c_j(lam)` (and `subgrad`, `TD(S_k)` if `k` given)."""
    if metric not in _METRIC_CODES:
        raise ValueError(f"Unsupported SIMD metric {metric!r}")
    n = X.shape[0]
    w64 = np.ascontiguousarray(weights, dtype=np.float64)
    lam64 = np.ascontiguousarray(lam, dtype=np.float64)
    c_vec = np.zeros(n, dtype=np.float64)

    U64: Optional[np.ndarray] = None
    zero_mask: Optional[np.ndarray] = None
    if metric == "cosine":
        U64, zero_mask = _prepare_cosine_unit(X)
        if use_numba and _HAS_NUMBA:
            _fused_simd_cosine_lagrangian_numba(U64, zero_mask, w64, lam64, c_vec)
        else:
            for j0 in range(0, n, b_blk):
                j1 = min(n, j0 + b_blk)
                Uj, zj = U64[j0:j1], zero_mask[j0:j1]
                acc = np.zeros(j1 - j0, dtype=np.float64)
                for i0 in range(0, n, m_blk):
                    i1 = min(n, i0 + m_blk)
                    tile = cosine_pairwise_numpy(U64[i0:i1], zero_mask[i0:i1], Uj, zj)
                    rows = np.arange(i0, i1, dtype=np.int64)[:, None]
                    cols = np.arange(j0, j1, dtype=np.int64)[None, :]
                    tile[rows == cols] = 0.0
                    acc += np.sum(np.minimum(0.0, w64[i0:i1, None] * tile - lam64[i0:i1, None]), axis=0)
                c_vec[j0:j1] = acc
    elif use_numba and _HAS_NUMBA:
        _fused_simd_lagrangian_numba(np.ascontiguousarray(X), w64, lam64, c_vec, _METRIC_CODES[metric])
    else:
        for j0 in range(0, n, b_blk):
            j1 = min(n, j0 + b_blk)
            B = X[j0:j1]
            acc = np.zeros(j1 - j0, dtype=np.float64)
            for i0 in range(0, n, m_blk):
                i1 = min(n, i0 + m_blk)
                tile = simd_pairwise_distances(
                    X[i0:i1], B, metric=metric, dtype=np.float64, use_numba=False
                )
                rows = np.arange(i0, i1, dtype=np.int64)[:, None]
                cols = np.arange(j0, j1, dtype=np.int64)[None, :]
                tile[rows == cols] = 0.0
                acc += np.sum(np.minimum(0.0, w64[i0:i1, None] * tile - lam64[i0:i1, None]), axis=0)
            c_vec[j0:j1] = acc

    if k is None:
        return c_vec, None, float("nan")

    S_k = np.argpartition(c_vec, k - 1)[:k]
    subgrad = np.ones(n, dtype=np.float64)
    td_sk = 0.0
    if metric == "cosine":
        assert U64 is not None and zero_mask is not None
        Um = np.ascontiguousarray(U64[S_k])
        zm = np.ascontiguousarray(zero_mask[S_k])
        for i0 in range(0, n, m_blk):
            i1 = min(n, i0 + m_blk)
            if use_numba and _HAS_NUMBA:
                tile = np.empty((i1 - i0, len(S_k)), dtype=np.float64)
                cosine_pairwise_numba(U64[i0:i1], zero_mask[i0:i1], Um, zm, tile)
            else:
                tile = cosine_pairwise_numpy(U64[i0:i1], zero_mask[i0:i1], Um, zm)
            rows = np.arange(i0, i1, dtype=np.int64)[:, None]
            tile[rows == S_k[None, :]] = 0.0
            wd = w64[i0:i1, None] * tile
            subgrad[i0:i1] -= np.sum(wd < lam64[i0:i1, None], axis=1)
            td_sk += float(np.sum(w64[i0:i1] * np.min(tile, axis=1)))
        return c_vec, subgrad, td_sk

    M_pts = np.ascontiguousarray(X[S_k])
    for i0 in range(0, n, m_blk):
        i1 = min(n, i0 + m_blk)
        tile = simd_pairwise_distances(
            X[i0:i1], M_pts, metric=metric, dtype=np.float64, use_numba=use_numba
        )
        rows = np.arange(i0, i1, dtype=np.int64)[:, None]
        tile[rows == S_k[None, :]] = 0.0
        wd = w64[i0:i1, None] * tile
        subgrad[i0:i1] -= np.sum(wd < lam64[i0:i1, None], axis=1)
        td_sk += float(np.sum(w64[i0:i1] * np.min(tile, axis=1)))
    return c_vec, subgrad, td_sk


def classic_pam_swap_deltas_numpy(
    d_cands_T: np.ndarray,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    weights: np.ndarray,
    delta_td_T: np.ndarray,
) -> None:
    """Pure-NumPy fallback for exact O(k(n-k)n) Classic PAM swap delta matrix."""
    k = delta_td_T.shape[1]
    d_cands = d_cands_T.T
    for slot in range(k):
        mask_own = n1 == slot
        w_own = weights[mask_own, None]
        d1_own = d1[mask_own, None]
        d2_own = d2[mask_own, None]
        w_other = weights[~mask_own, None]
        d1_other = d1[~mask_own, None]
        gain_other = np.sum(
            w_other * np.minimum(0.0, d_cands[~mask_own] - d1_other), axis=0, dtype=np.float64
        )
        loss_own = np.sum(
            w_own * (np.minimum(d_cands[mask_own], d2_own) - d1_own), axis=0, dtype=np.float64
        )
        delta_td_T[:, slot] = gain_other + loss_own


def classic_pam_swap_deltas(
    d_cands_T: np.ndarray,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    weights: np.ndarray,
    delta_td_T: np.ndarray,
    use_numba: bool = True,
) -> None:
    """Compute exact O(k(n-k)n) Classic PAM swap delta matrix `(m, k)` in float64."""
    d_cands_T_c = np.ascontiguousarray(d_cands_T, dtype=np.float64)
    n1_c = np.ascontiguousarray(n1, dtype=np.int64)
    d1_c = np.ascontiguousarray(d1, dtype=np.float64)
    d2_c = np.ascontiguousarray(d2, dtype=np.float64)
    w_c = np.ascontiguousarray(weights, dtype=np.float64)
    if use_numba and _HAS_NUMBA:
        classic_pam_swap_deltas_numba(d_cands_T_c, n1_c, d1_c, d2_c, w_c, delta_td_T)
    else:
        classic_pam_swap_deltas_numpy(d_cands_T_c, n1_c, d1_c, d2_c, w_c, delta_td_T)


def build_init_gains_precomputed(
    D_T: np.ndarray,
    cands: np.ndarray,
    cur_nearest: np.ndarray,
    weights: np.ndarray,
    use_numba: bool = True,
) -> np.ndarray:
    """Compute exact BUILD gains for `cands` from pre-transposed `D_T` in float64."""
    cands_c = np.ascontiguousarray(cands, dtype=np.int64)
    cur_c = np.ascontiguousarray(cur_nearest, dtype=np.float64)
    w_c = np.ascontiguousarray(weights, dtype=np.float64)
    gains = np.empty(len(cands_c), dtype=np.float64)
    if use_numba and _HAS_NUMBA:
        build_init_gains_precomputed_numba(D_T, cands_c, cur_c, w_c, gains)
    else:
        for b0 in range(0, len(cands_c), 256):
            b_c = cands_c[b0 : b0 + 256]
            cols = D_T[b_c].T
            gains[b0 : b0 + 256] = np.sum(
                w_c[:, None] * np.maximum(0.0, cur_c[:, None] - cols),
                axis=0,
                dtype=np.float64,
            )
    return gains


def build_init_gains_block(
    cols: np.ndarray,
    cur_nearest: np.ndarray,
    weights: np.ndarray,
    use_numba: bool = True,
) -> np.ndarray:
    """Compute exact BUILD gains for an `(n, b)` column block in float64 without `(n, b)` temp allocs."""
    cols_c = np.ascontiguousarray(cols, dtype=np.float64)
    cur_c = np.ascontiguousarray(cur_nearest, dtype=np.float64)
    w_c = np.ascontiguousarray(weights, dtype=np.float64)
    gains = np.empty(cols_c.shape[1], dtype=np.float64)
    if use_numba and _HAS_NUMBA:
        build_init_gains_block_numba(cols_c, cur_c, w_c, gains)
    else:
        gains[:] = np.sum(
            w_c[:, None] * np.maximum(0.0, cur_c[:, None] - cols_c),
            axis=0,
            dtype=np.float64,
        )
    return gains


def select_max_gain_sequential(
    gains: np.ndarray,
    cands: np.ndarray,
    best_gain: float = -1.0,
    best_cand: int = -1,
    tie_tol: float = 1e-14,
    use_numba: bool = True,
) -> tuple[int, float]:
    """Select max gain candidate in canonical sequential order with `tie_tol`."""
    if use_numba and _HAS_NUMBA:
        return _select_max_gain_numba(
            np.ascontiguousarray(gains, dtype=np.float64),
            np.ascontiguousarray(cands, dtype=np.int64),
            float(best_gain),
            int(best_cand),
            float(tie_tol),
        )
    for j, g in enumerate(gains):
        fg = float(g)
        if fg > best_gain + tie_tol:
            best_gain = fg
            best_cand = int(cands[j])
    return best_cand, best_gain


def bandit_accumulate_tile(
    D_sub: np.ndarray,
    c0: int,
    d1_ref: np.ndarray,
    d2_ref: np.ndarray,
    a_ref: np.ndarray,
    n1_ref: np.ndarray,
    sigma_non: np.ndarray,
    q_non: np.ndarray,
    sigma_own: np.ndarray,
    q_own: np.ndarray,
) -> None:
    """Accumulate SafeBandit++ HT first & second moments for `(m_ref, b)` tile."""
    if _HAS_NUMBA:
        bandit_accumulate_tile_numba(
            np.ascontiguousarray(D_sub, dtype=np.float64),
            int(c0),
            np.ascontiguousarray(d1_ref, dtype=np.float64),
            np.ascontiguousarray(d2_ref, dtype=np.float64),
            np.ascontiguousarray(a_ref, dtype=np.float64),
            np.ascontiguousarray(n1_ref, dtype=np.int64),
            sigma_non,
            q_non,
            sigma_own,
            q_own,
        )
    else:
        b = D_sub.shape[1]
        c1 = c0 + b
        z_non = a_ref[:, None] * np.minimum(0.0, D_sub - d1_ref[:, None])
        sigma_non[c0:c1] += np.sum(z_non, axis=0, dtype=np.float64)
        q_non[c0:c1] += np.sum(z_non * z_non, axis=0, dtype=np.float64)
        d_corr = a_ref[:, None] * np.maximum(0.0, np.minimum(D_sub, d2_ref[:, None]) - d1_ref[:, None])
        d_corr_sq = d_corr * d_corr
        for s in np.unique(n1_ref):
            mask_s = n1_ref == s
            sigma_own[s, c0:c1] += np.sum(d_corr[mask_s], axis=0, dtype=np.float64)
            q_own[s, c0:c1] += np.sum(d_corr_sq[mask_s], axis=0, dtype=np.float64)


def bandit_eb_prune(
    sigma_non: np.ndarray,
    q_non: np.ndarray,
    sigma_own: np.ndarray,
    q_own: np.ndarray,
    act_virt: np.ndarray,
    R_vec: np.ndarray,
    t_pulls: int,
    log_term: float,
    mu_hat: np.ndarray,
) -> np.ndarray:
    """Compute Empirical-Bernstein CIs and prune virtual arms in-place, returning `keep` mask."""
    m_act = act_virt.shape[1]
    keep = np.empty(m_act, dtype=bool)
    if _HAS_NUMBA:
        bandit_eb_prune_numba(
            sigma_non,
            q_non,
            sigma_own,
            q_own,
            act_virt,
            np.ascontiguousarray(R_vec, dtype=np.float64),
            int(t_pulls),
            float(log_term),
            mu_hat,
            keep,
        )
        return keep

    sum_mat = sigma_non[None, :] + sigma_own
    sq_mat = q_non[None, :] + q_own
    mu_hat[:] = sum_mat / float(t_pulls)
    var_mat = np.maximum(
        0.0, (sq_mat - (sum_mat * sum_mat) / float(t_pulls)) / float(t_pulls - 1)
    )
    ci_mat = np.sqrt(2.0 * var_mat * log_term / float(t_pulls)) + (
        7.0 * R_vec[:, None] * log_term
    ) / (3.0 * float(t_pulls - 1))
    lcb = mu_hat - ci_mat
    ucb = mu_hat + ci_mat
    best_ucb = float(np.min(ucb[act_virt]))
    act_virt &= lcb <= min(best_ucb, 0.0)
    keep[:] = np.any(act_virt, axis=0)
    return keep


def exact_1medoid_small(
    X: np.ndarray,
    weights: np.ndarray,
    metric: str = "euclidean",
    use_numba: bool = True,
) -> tuple[int, float]:
    """Single-kernel symmetry-exploiting exact weighted 1-medoid for small clusters (`m <= 512`)."""
    if metric not in _METRIC_CODES or metric == "cosine":
        raise ValueError(f"exact_1medoid_small expects metric in ('euclidean','manhattan','chebyshev','sqeuclidean'), got {metric!r}")
    m, d = X.shape
    w64 = np.ascontiguousarray(weights, dtype=np.float64)
    if use_numba and _HAS_NUMBA:
        if m * m * d >= 200_000 and m > 256:
            costs = fused_simd_1medoid_costs(X, w64, metric=metric, use_numba=True)
            best = int(np.argmin(costs))
            return best, float(costs[best])
        return exact_1medoid_small_numba(np.ascontiguousarray(X), w64, _METRIC_CODES[metric])
    D_sub = simd_pairwise_distances(X, X, metric=metric, dtype=np.float64, use_numba=False)
    costs = w64 @ D_sub
    best = int(np.argmin(costs))
    return best, float(costs[best])


def trimed_prune_step(
    d_p: np.ndarray,
    w: np.ndarray,
    e_p: float,
    total_w: float,
    prune_thr: float,
    lb: np.ndarray,
    active: np.ndarray,
    pref_w: np.ndarray,
    pref_wd: np.ndarray,
    use_numba: bool = True,
) -> int:
    """Update trimed lower bounds & active mask, returning next pivot index or -1."""
    if use_numba and _HAS_NUMBA:
        return int(
            _trimed_prune_step_numba(
                np.ascontiguousarray(d_p, dtype=np.float64),
                np.ascontiguousarray(w, dtype=np.float64),
                float(e_p),
                float(total_w),
                float(prune_thr),
                lb,
                active,
                pref_w,
                pref_wd,
            )
        )
    cand = np.where(active)[0]
    if len(cand) == 0:
        return -1
    lb[cand] = np.maximum(lb[cand], np.abs(e_p - total_w * d_p[cand]))
    active[cand] &= lb[cand] < prune_thr
    cand = np.where(active)[0]
    if len(cand) > 0:
        order = np.argsort(d_p, kind="mergesort")
        d_s = d_p[order]
        w_s = w[order]
        np.cumsum(w_s, out=pref_w[1:])
        np.cumsum(w_s * d_s, out=pref_wd[1:])
        r = d_p[cand]
        pos = np.searchsorted(d_s, r, side="right")
        lb_tight = pref_wd[-1] - 2.0 * pref_wd[pos] + r * (2.0 * pref_w[pos] - total_w)
        lb[cand] = np.maximum(lb[cand], lb_tight)
        active[cand] &= lb[cand] < prune_thr
    rem = np.where(active)[0]
    if len(rem) == 0:
        return -1
    return int(rem[np.argmin(lb[rem])])


def batched_1medoid_small(
    X_or_D: np.ndarray,
    offsets: np.ndarray,
    ordered_idx: np.ndarray,
    weights: np.ndarray,
    metric: str,
    max_cluster_size: int = 512,
    use_numba: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve all CSR clusters with `1 <= m_j <= max_cluster_size` in a single parallel kernel."""
    k = offsets.shape[0] - 1
    best_medoids = np.full(k, -1, dtype=np.int64)
    best_costs = np.full(k, np.nan, dtype=np.float64)
    handled_mask = np.zeros(k, dtype=bool)
    if k == 0:
        return best_medoids, best_costs, handled_mask

    off64 = np.ascontiguousarray(offsets, dtype=np.int64)
    ord64 = np.ascontiguousarray(ordered_idx, dtype=np.int64)
    w64 = np.ascontiguousarray(weights, dtype=np.float64)
    arr = np.ascontiguousarray(X_or_D)

    if metric == "precomputed":
        if use_numba and _HAS_NUMBA:
            batched_1medoid_small_precomputed_numba(
                arr, off64, ord64, w64, int(max_cluster_size), best_medoids, best_costs, handled_mask
            )
        else:
            for j in range(k):
                s, e = int(off64[j]), int(off64[j + 1])
                m_j = e - s
                if m_j <= 0 or m_j > max_cluster_size:
                    continue
                members = ord64[s:e]
                w_m = w64[members]
                if float(np.sum(w_m)) <= 0.0:
                    best_medoids[j] = int(members[0])
                    best_costs[j] = 0.0
                    handled_mask[j] = True
                    continue
                sub_D = arr[np.ix_(members, members)]
                costs_j = w_m @ sub_D
                ba = int(np.argmin(costs_j))
                best_medoids[j] = int(members[ba])
                best_costs[j] = float(costs_j[ba])
                handled_mask[j] = True
        return best_medoids, best_costs, handled_mask

    if metric not in _METRIC_CODES or metric == "cosine":
        raise ValueError(f"batched_1medoid_small requires certified metric, got {metric!r}")

    if use_numba and _HAS_NUMBA:
        batched_1medoid_small_features_numba(
            arr, off64, ord64, w64, _METRIC_CODES[metric], int(max_cluster_size), best_medoids, best_costs, handled_mask
        )
    else:
        for j in range(k):
            s, e = int(off64[j]), int(off64[j + 1])
            m_j = e - s
            if m_j <= 0 or m_j > max_cluster_size:
                continue
            members = ord64[s:e]
            w_m = w64[members]
            if m_j == 1 or float(np.sum(w_m)) <= 0.0:
                best_medoids[j] = int(members[0])
                best_costs[j] = 0.0
                handled_mask[j] = True
                continue
            D_m = simd_pairwise_distances(arr[members], arr[members], metric=metric, dtype=np.float64, use_numba=False)
            costs_j = w_m @ D_m
            ba = int(np.argmin(costs_j))
            best_medoids[j] = int(members[ba])
            best_costs[j] = float(costs_j[ba])
            handled_mask[j] = True
    return best_medoids, best_costs, handled_mask


def trishell_pack_shells(
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    rho1_all: np.ndarray,
    rho2_all: np.ndarray,
    weights: np.ndarray,
    k: int,
    use_numba: bool = True,
) -> dict[str, np.ndarray]:
    """Pack positive-weight points `C_j^+` sorted by `rho1` into `B_j <= 16` contiguous shells."""
    pos_idx = np.where(weights > 0.0)[0].astype(np.int64, copy=False)
    n_pos = len(pos_idx)
    if n_pos == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return {
            "cl_orig_idx": empty_i,
            "cl_w": empty_f,
            "cl_d1": empty_f,
            "cl_d2": empty_f,
            "cl_rho1": empty_f,
            "cl_rho2": empty_f,
            "cl_start": np.zeros(k, dtype=np.int64),
            "cl_end": np.zeros(k, dtype=np.int64),
            "cl_sh_start": np.zeros(k, dtype=np.int64),
            "cl_sh_end": np.zeros(k, dtype=np.int64),
            "cl_rho_max": np.zeros(k, dtype=np.float64),
            "cl_rho2_max": np.zeros(k, dtype=np.float64),
            "cl_rem_loss": np.zeros(k, dtype=np.float64),
            "sh_pt_start": empty_i,
            "sh_pt_end": empty_i,
            "sh_rho_min": empty_f,
            "sh_rho_max": empty_f,
            "sh_rho2_min": empty_f,
            "sh_rho2_max": empty_f,
            "sh_W": empty_f,
            "sh_tau1": empty_f,
            "sh_taup": empty_f,
            "sh_rem_loss": empty_f,
        }

    n1_pos = n1[pos_idx]
    order_cl = np.argsort(n1_pos, kind="mergesort")
    grouped_idx = pos_idx[order_cl]
    counts = np.bincount(n1_pos[order_cl], minlength=k).astype(np.int64, copy=False)
    cl_end = np.cumsum(counts, dtype=np.int64)
    cl_start = cl_end - counts

    r1_g = rho1_all[grouped_idx]
    cl_orig_idx = np.empty(n_pos, dtype=np.int64)
    for j in range(k):
        s_j = int(cl_start[j])
        e_j = int(cl_end[j])
        if e_j - s_j <= 1:
            if e_j - s_j == 1:
                cl_orig_idx[s_j] = grouped_idx[s_j]
            continue
        sub_ord = np.argsort(r1_g[s_j:e_j], kind="mergesort")
        cl_orig_idx[s_j:e_j] = grouped_idx[s_j + sub_ord]

    cl_w = np.ascontiguousarray(weights[cl_orig_idx], dtype=np.float64)
    cl_d1 = np.ascontiguousarray(d1[cl_orig_idx], dtype=np.float64)
    cl_d2 = np.ascontiguousarray(d2[cl_orig_idx], dtype=np.float64)
    cl_rho1 = np.ascontiguousarray(rho1_all[cl_orig_idx], dtype=np.float64)
    cl_rho2 = np.ascontiguousarray(rho2_all[cl_orig_idx], dtype=np.float64)

    B_counts = np.where(counts > 0, np.minimum(16, np.maximum(1, (counts + 31) // 32)), 0).astype(
        np.int64, copy=False
    )
    cl_sh_end = np.cumsum(B_counts, dtype=np.int64)
    cl_sh_start = cl_sh_end - B_counts
    n_sh = int(cl_sh_end[-1]) if k > 0 else 0

    cl_rho_max = np.zeros(k, dtype=np.float64)
    cl_rho2_max = np.zeros(k, dtype=np.float64)
    cl_rem_loss = np.zeros(k, dtype=np.float64)
    sh_pt_start = np.empty(n_sh, dtype=np.int64)
    sh_pt_end = np.empty(n_sh, dtype=np.int64)
    sh_rho_min = np.empty(n_sh, dtype=np.float64)
    sh_rho_max = np.empty(n_sh, dtype=np.float64)
    sh_rho2_min = np.empty(n_sh, dtype=np.float64)
    sh_rho2_max = np.empty(n_sh, dtype=np.float64)
    sh_W = np.empty(n_sh, dtype=np.float64)
    sh_tau1 = np.empty(n_sh, dtype=np.float64)
    sh_taup = np.empty(n_sh, dtype=np.float64)
    sh_rem_loss = np.empty(n_sh, dtype=np.float64)

    if use_numba and _HAS_NUMBA:
        _trishell_pack_shells_numba(
            cl_start,
            cl_end,
            cl_sh_start,
            cl_sh_end,
            cl_w,
            cl_d1,
            cl_d2,
            cl_rho1,
            cl_rho2,
            cl_rho_max,
            cl_rho2_max,
            cl_rem_loss,
            sh_pt_start,
            sh_pt_end,
            sh_rho_min,
            sh_rho_max,
            sh_rho2_min,
            sh_rho2_max,
            sh_W,
            sh_tau1,
            sh_taup,
            sh_rem_loss,
        )
    else:
        for j in range(k):
            s_c, e_c = int(cl_start[j]), int(cl_end[j])
            m_j = e_c - s_c
            if m_j <= 0:
                continue
            sh_s, sh_e = int(cl_sh_start[j]), int(cl_sh_end[j])
            B_j = sh_e - sh_s
            for b in range(B_j):
                sh = sh_s + b
                pt_s = s_c + (b * m_j) // B_j
                pt_e = s_c + ((b + 1) * m_j) // B_j
                sh_pt_start[sh] = pt_s
                sh_pt_end[sh] = pt_e
                sh_rho_min[sh] = cl_rho1[pt_s]
                sh_rho_max[sh] = cl_rho1[pt_e - 1]
                r2_sl = cl_rho2[pt_s:pt_e]
                sh_rho2_min[sh] = float(np.min(r2_sl))
                sh_rho2_max[sh] = float(np.max(r2_sl))
                w_sl = cl_w[pt_s:pt_e]
                sh_W[sh] = float(np.sum(w_sl))
                sh_tau1[sh] = float(np.dot(w_sl, cl_rho1[pt_s:pt_e]))
                sh_taup[sh] = float(np.dot(w_sl, cl_d1[pt_s:pt_e]))
                sh_rem_loss[sh] = float(np.dot(w_sl, cl_d2[pt_s:pt_e] - cl_d1[pt_s:pt_e]))
            cl_rho_max[j] = float(np.max(sh_rho_max[sh_s:sh_e]))
            cl_rho2_max[j] = float(np.max(sh_rho2_max[sh_s:sh_e]))
            cl_rem_loss[j] = float(np.sum(sh_rem_loss[sh_s:sh_e]))

    return {
        "cl_orig_idx": cl_orig_idx,
        "cl_w": cl_w,
        "cl_d1": cl_d1,
        "cl_d2": cl_d2,
        "cl_rho1": cl_rho1,
        "cl_rho2": cl_rho2,
        "cl_start": cl_start,
        "cl_end": cl_end,
        "cl_sh_start": cl_sh_start,
        "cl_sh_end": cl_sh_end,
        "cl_rho_max": cl_rho_max,
        "cl_rho2_max": cl_rho2_max,
        "cl_rem_loss": cl_rem_loss,
        "sh_pt_start": sh_pt_start,
        "sh_pt_end": sh_pt_end,
        "sh_rho_min": sh_rho_min,
        "sh_rho_max": sh_rho_max,
        "sh_rho2_min": sh_rho2_min,
        "sh_rho2_max": sh_rho2_max,
        "sh_W": sh_W,
        "sh_tau1": sh_tau1,
        "sh_taup": sh_taup,
        "sh_rem_loss": sh_rem_loss,
    }


def trishell_compute_lb(
    r_mat: np.ndarray,
    p: int,
    eps_scale: float,
    shells: dict[str, np.ndarray],
    lb_mat: Optional[np.ndarray] = None,
    g_cache: Optional[np.ndarray] = None,
    g_state: Optional[np.ndarray] = None,
    use_numba: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(k, n_cand)` TriShell lower-bound matrix and initial zero-steal `g_state`."""
    r64 = np.ascontiguousarray(r_mat, dtype=np.float64)
    n_cand, k = r64.shape
    if lb_mat is None:
        lb_mat = np.empty((k, n_cand), dtype=np.float64)
    if g_cache is None:
        g_cache = np.zeros((k, n_cand), dtype=np.float64)
    if g_state is None:
        g_state = np.zeros((k, n_cand), dtype=np.uint8)

    if n_cand == 0 or k == 0:
        return lb_mat, g_cache, g_state

    if use_numba and _HAS_NUMBA:
        _trishell_compute_lb_numba(
            r64,
            int(p),
            float(eps_scale),
            shells["cl_start"],
            shells["cl_end"],
            shells["cl_sh_start"],
            shells["cl_sh_end"],
            shells["cl_rho_max"],
            shells["cl_rho2_max"],
            shells["cl_rem_loss"],
            shells["sh_rho_min"],
            shells["sh_rho_max"],
            shells["sh_rho2_min"],
            shells["sh_rho2_max"],
            shells["sh_W"],
            shells["sh_tau1"],
            shells["sh_taup"],
            shells["sh_rem_loss"],
            lb_mat,
            g_cache,
            g_state,
        )
        return lb_mat, g_cache, g_state

    # Pure-NumPy fallback
    cl_start = shells["cl_start"]
    cl_end = shells["cl_end"]
    cl_sh_start = shells["cl_sh_start"]
    cl_sh_end = shells["cl_sh_end"]
    cl_rho_max = shells["cl_rho_max"]
    cl_rho2_max = shells["cl_rho2_max"]
    cl_rem_loss = shells["cl_rem_loss"]
    sh_rho_min = shells["sh_rho_min"]
    sh_rho_max = shells["sh_rho_max"]
    sh_rho2_min = shells["sh_rho2_min"]
    sh_rho2_max = shells["sh_rho2_max"]
    sh_W = shells["sh_W"]
    sh_tau1 = shells["sh_tau1"]
    sh_taup = shells["sh_taup"]
    sh_rem_loss = shells["sh_rem_loss"]

    for c_idx in range(n_cand):
        g_lb = np.zeros(k, dtype=np.float64)
        h_lb = np.zeros(k, dtype=np.float64)
        for j in range(k):
            if cl_start[j] >= cl_end[j]:
                g_cache[j, c_idx] = 0.0
                g_state[j, c_idx] = 1
                continue
            r_j = float(r64[c_idx, j])
            eps_c = eps_scale * max(1.0, r_j, float(cl_rho_max[j]))
            eps_own_c = eps_scale * max(1.0, r_j, float(cl_rho_max[j]), float(cl_rho2_max[j]))
            zero_steal = r_j >= 2.0 * float(cl_rho_max[j]) + eps_c
            if zero_steal:
                g_cache[j, c_idx] = 0.0
                g_state[j, c_idx] = 1
                if r_j >= float(cl_rho_max[j]) + float(cl_rho2_max[j]) + eps_own_c:
                    h_lb[j] = float(cl_rem_loss[j])
                    continue
            else:
                g_state[j, c_idx] = 0

            g_sum = 0.0
            h_sum = 0.0
            for s in range(int(cl_sh_start[j]), int(cl_sh_end[j])):
                s_rmin = float(sh_rho_min[s])
                s_rmax = float(sh_rho_max[s])
                s_r2min = float(sh_rho2_min[s])
                s_r2max = float(sh_rho2_max[s])
                s_W = float(sh_W[s])
                eps_s = eps_scale * max(1.0, r_j, s_rmax)
                r_lo = max(0.0, r_j - eps_s)
                r_hi = r_j + eps_s
                if zero_steal or r_j >= 2.0 * s_rmax + eps_s:
                    lb_s = 0.0
                elif r_j <= 2.0 * s_rmin - eps_s:
                    if p == 1:
                        lb_s = max(s_W * r_lo - 2.0 * float(sh_tau1[s]), -s_W * r_hi)
                    else:
                        lb_s = (
                            s_W * r_j * r_j
                            - 2.0 * r_j * float(sh_tau1[s])
                            - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s) * s_W
                        )
                    lb_s = min(lb_s, 0.0)
                else:
                    if p == 1:
                        psi_max = max(r_lo - 2.0 * s_rmax, -r_hi)
                    else:
                        psi_max = min(
                            0.0,
                            r_j * r_j - 2.0 * r_j * s_rmax - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s),
                        )
                    lb_s = min(0.0, max(-float(sh_taup[s]), s_W * psi_max))

                eps_own = eps_scale * max(1.0, r_j, s_rmax, s_r2max)
                if r_j >= s_rmax + s_r2max + eps_own:
                    hlb_s = float(sh_rem_loss[s])
                elif r_j >= s_rmax + eps_own:
                    d_under = max(0.0, r_j - s_rmax - eps_own)
                    if p == 2:
                        d_under *= d_under
                        d2_min = s_r2min * s_r2min
                        d2_max = s_r2max * s_r2max
                    else:
                        d2_min = s_r2min
                        d2_max = s_r2max
                    hlb_s = max(
                        lb_s,
                        float(sh_rem_loss[s]) - s_W * max(0.0, d2_max - d_under),
                        s_W * min(d_under, d2_min) - float(sh_taup[s]),
                    )
                else:
                    hlb_s = lb_s
                g_sum += lb_s
                h_sum += hlb_s
            g_lb[j] = g_sum
            h_lb[j] = h_sum

        pref = np.zeros(k, dtype=np.float64)
        suff = np.zeros(k, dtype=np.float64)
        for j in range(1, k):
            pref[j] = pref[j - 1] + g_lb[j - 1]
        for j in range(k - 2, -1, -1):
            suff[j] = suff[j + 1] + g_lb[j + 1]
        lb_mat[:, c_idx] = pref + suff + h_lb

    return lb_mat, g_cache, g_state


def trishell_eval_slot_batch(
    slot: int,
    b_surv: np.ndarray,
    r_mat: np.ndarray,
    removal_loss_slot: float,
    eps_scale: float,
    shells: dict[str, np.ndarray],
    g_cache: np.ndarray,
    g_state: np.ndarray,
    cand_orig_idx: np.ndarray,
    *,
    D_T: Optional[np.ndarray] = None,
    X_cli: Optional[np.ndarray] = None,
    X_cand: Optional[np.ndarray] = None,
    z_cli: Optional[np.ndarray] = None,
    z_cand: Optional[np.ndarray] = None,
    metric: str = "euclidean",
    same_space: bool = True,
    use_numba: bool = True,
    uniform_batch: bool = False,
) -> tuple[np.ndarray, int]:
    """Evaluate exact swap deltas for surviving candidates `b_surv` in `slot`."""
    m_surv = len(b_surv)
    delta_vals = np.empty(m_surv, dtype=np.float64)
    if m_surv == 0:
        return delta_vals, 0

    _ = uniform_batch
    k = r_mat.shape[1]
    b_s64 = np.ascontiguousarray(b_surv, dtype=np.int64)
    cl_orig_idx = shells["cl_orig_idx"]
    cl_w = shells["cl_w"]
    cl_d1 = shells["cl_d1"]
    cl_d2 = shells["cl_d2"]
    cl_rho1 = shells["cl_rho1"]
    cl_rho2 = shells["cl_rho2"]
    cl_start = shells["cl_start"]
    cl_end = shells["cl_end"]
    cl_sh_start = shells["cl_sh_start"]
    cl_sh_end = shells["cl_sh_end"]
    cl_rho_max = shells["cl_rho_max"]
    cl_rho2_max = shells["cl_rho2_max"]
    cl_rem_loss = shells["cl_rem_loss"]
    sh_pt_start = shells["sh_pt_start"]
    sh_pt_end = shells["sh_pt_end"]
    sh_rho_max = shells["sh_rho_max"]
    sh_rho2_max = shells["sh_rho2_max"]
    sh_rem_loss = shells["sh_rem_loss"]

    if D_T is not None:
        if use_numba and _HAS_NUMBA:
            ev_arr = np.zeros(m_surv, dtype=np.int64)
            fn_pre = (
                _trishell_eval_batch_precomputed_numba
                if m_surv >= 4
                else _trishell_eval_batch_precomputed_seq_numba
            )
            fn_pre(
                D_T,
                cand_orig_idx,
                int(slot),
                b_s64,
                r_mat,
                float(removal_loss_slot),
                float(eps_scale),
                cl_orig_idx,
                cl_w,
                cl_d1,
                cl_d2,
                cl_rho1,
                cl_rho2,
                cl_start,
                cl_end,
                cl_sh_start,
                cl_sh_end,
                cl_rho_max,
                cl_rho2_max,
                cl_rem_loss,
                sh_pt_start,
                sh_pt_end,
                sh_rho_max,
                sh_rho2_max,
                sh_rem_loss,
                g_cache,
                g_state,
                delta_vals,
                ev_arr,
            )
            if metric != "precomputed":
                zero_r = r_mat[b_s64, slot] == 0.0
                if np.any(zero_r):
                    delta_vals[zero_r] = 0.0
            return delta_vals, int(np.sum(ev_arr))

        # Pure-NumPy fallback precomputed
        tot_eval = 0
        for idx in range(m_surv):
            c_idx = int(b_s64[idx])
            cand_orig = int(cand_orig_idx[c_idx])
            h_val = 0.0
            if cl_start[slot] < cl_end[slot]:
                r_slot = float(r_mat[c_idx, slot])
                eps_own_c = eps_scale * max(1.0, r_slot, float(cl_rho_max[slot]), float(cl_rho2_max[slot]))
                if r_slot >= float(cl_rho_max[slot]) + float(cl_rho2_max[slot]) + eps_own_c:
                    h_val = float(cl_rem_loss[slot])
                else:
                    for sh in range(int(cl_sh_start[slot]), int(cl_sh_end[slot])):
                        eps_sh = eps_scale * max(1.0, r_slot, float(sh_rho_max[sh]), float(sh_rho2_max[sh]))
                        if r_slot >= float(sh_rho_max[sh]) + float(sh_rho2_max[sh]) + eps_sh:
                            h_val += float(sh_rem_loss[sh])
                            continue
                        pt_s, pt_e = int(sh_pt_start[sh]), int(sh_pt_end[sh])
                        act = (cl_rho1[pt_s:pt_e] + cl_rho2[pt_s:pt_e]) > (r_slot - eps_sh)
                        if not np.all(act):
                            skip_arr = np.arange(pt_s, pt_e, dtype=np.int64)[~act]
                            h_val += float(
                                np.sum(cl_w[skip_arr] * (cl_d2[skip_arr] - cl_d1[skip_arr]), dtype=np.float64)
                            )
                        if np.any(act):
                            pos_arr = np.arange(pt_s, pt_e, dtype=np.int64)[act]
                            d_oc = D_T[cand_orig, cl_orig_idx[pos_arr]]
                            tot_eval += len(pos_arr)
                            h_val += float(
                                np.sum(
                                    cl_w[pos_arr] * (np.minimum(d_oc, cl_d2[pos_arr]) - cl_d1[pos_arr]),
                                    dtype=np.float64,
                                )
                            )
            g_tot = 0.0
            for j in range(k):
                if j == slot:
                    continue
                if g_state[j, c_idx] == 1:
                    g_tot += float(g_cache[j, c_idx])
                    continue
                s_j, e_j = int(cl_start[j]), int(cl_end[j])
                r_j = float(r_mat[c_idx, j])
                eps_j = eps_scale * max(1.0, r_j, float(cl_rho_max[j]))
                lo = s_j + int(np.searchsorted(cl_rho1[s_j:e_j], 0.5 * (r_j - eps_j), side="right"))
                if lo < e_j:
                    d_oc = D_T[cand_orig, cl_orig_idx[lo:e_j]]
                    tot_eval += e_j - lo
                    d1_s = cl_d1[lo:e_j]
                    lt = d_oc < d1_s
                    g_j = float(np.sum(cl_w[lo:e_j][lt] * (d_oc[lt] - d1_s[lt]), dtype=np.float64)) if np.any(lt) else 0.0
                else:
                    g_j = 0.0
                g_cache[j, c_idx] = g_j
                g_state[j, c_idx] = 1
                g_tot += g_j
            delta_vals[idx] = h_val + g_tot
        if metric != "precomputed":
            zero_r = r_mat[b_s64, slot] == 0.0
            if np.any(zero_r):
                delta_vals[zero_r] = 0.0
        return delta_vals, tot_eval

    # Feature-based TriShell evaluation
    assert X_cli is not None and X_cand is not None
    m_code = _METRIC_CODES[metric]
    z_cli_arr = np.empty(0, dtype=bool) if z_cli is None else z_cli
    z_cand_arr = np.empty(0, dtype=bool) if z_cand is None else z_cand

    if use_numba and _HAS_NUMBA:
        ev_arr = np.zeros(m_surv, dtype=np.int64)
        fn_feat = (
            _trishell_eval_batch_features_numba
            if m_surv >= 4
            else _trishell_eval_batch_features_seq_numba
        )
        fn_feat(
            X_cli,
            X_cand,
            z_cli_arr,
            z_cand_arr,
            m_code,
            bool(same_space),
            cand_orig_idx,
            int(slot),
            b_s64,
            r_mat,
            float(removal_loss_slot),
            float(eps_scale),
            cl_orig_idx,
            cl_w,
            cl_d1,
            cl_d2,
            cl_rho1,
            cl_rho2,
            cl_start,
            cl_end,
            cl_sh_start,
            cl_sh_end,
            cl_rho_max,
            cl_rho2_max,
            cl_rem_loss,
            sh_pt_start,
            sh_pt_end,
            sh_rho_max,
            sh_rho2_max,
            sh_rem_loss,
            g_cache,
            g_state,
            delta_vals,
            ev_arr,
        )
        if metric != "precomputed":
            zero_r = r_mat[b_s64, slot] == 0.0
            if np.any(zero_r):
                delta_vals[zero_r] = 0.0
        return delta_vals, int(np.sum(ev_arr))

    # Pure-NumPy fallback features
    def _eval_np(pts_idx: np.ndarray, cand_orig: int) -> np.ndarray:
        if metric == "cosine":
            assert z_cli is not None and z_cand is not None
            out_d = cosine_pairwise_numpy(
                X_cli[pts_idx],
                z_cli[pts_idx],
                X_cand[cand_orig : cand_orig + 1],
                z_cand[cand_orig : cand_orig + 1],
            ).ravel()
        else:
            out_d = simd_pairwise_distances(
                X_cli[pts_idx], X_cand[cand_orig : cand_orig + 1], metric=metric, dtype=np.float64, use_numba=False
            ).ravel()
        if same_space:
            out_d[pts_idx == cand_orig] = 0.0
        return out_d

    tot_eval = 0
    for idx in range(m_surv):
        c_idx = int(b_s64[idx])
        cand_orig = int(cand_orig_idx[c_idx])
        h_val = 0.0
        if cl_start[slot] < cl_end[slot]:
            r_slot = float(r_mat[c_idx, slot])
            eps_own_c = eps_scale * max(1.0, r_slot, float(cl_rho_max[slot]), float(cl_rho2_max[slot]))
            if r_slot >= float(cl_rho_max[slot]) + float(cl_rho2_max[slot]) + eps_own_c:
                h_val = float(cl_rem_loss[slot])
            else:
                for sh in range(int(cl_sh_start[slot]), int(cl_sh_end[slot])):
                    eps_sh = eps_scale * max(1.0, r_slot, float(sh_rho_max[sh]), float(sh_rho2_max[sh]))
                    if r_slot >= float(sh_rho_max[sh]) + float(sh_rho2_max[sh]) + eps_sh:
                        h_val += float(sh_rem_loss[sh])
                        continue
                    pt_s, pt_e = int(sh_pt_start[sh]), int(sh_pt_end[sh])
                    act = (cl_rho1[pt_s:pt_e] + cl_rho2[pt_s:pt_e]) > (r_slot - eps_sh)
                    if not np.all(act):
                        skip_arr = np.arange(pt_s, pt_e, dtype=np.int64)[~act]
                        h_val += float(
                            np.sum(cl_w[skip_arr] * (cl_d2[skip_arr] - cl_d1[skip_arr]), dtype=np.float64)
                        )
                    if np.any(act):
                        pos_arr = np.arange(pt_s, pt_e, dtype=np.int64)[act]
                        d_oc = _eval_np(cl_orig_idx[pos_arr], cand_orig)
                        tot_eval += len(pos_arr)
                        h_val += float(
                            np.sum(
                                cl_w[pos_arr] * (np.minimum(d_oc, cl_d2[pos_arr]) - cl_d1[pos_arr]),
                                dtype=np.float64,
                            )
                        )
        g_tot = 0.0
        for j in range(k):
            if j == slot:
                continue
            if g_state[j, c_idx] == 1:
                g_tot += float(g_cache[j, c_idx])
                continue
            s_j, e_j = int(cl_start[j]), int(cl_end[j])
            r_j = float(r_mat[c_idx, j])
            eps_j = eps_scale * max(1.0, r_j, float(cl_rho_max[j]))
            lo = s_j + int(np.searchsorted(cl_rho1[s_j:e_j], 0.5 * (r_j - eps_j), side="right"))
            if lo < e_j:
                d_oc = _eval_np(cl_orig_idx[lo:e_j], cand_orig)
                tot_eval += e_j - lo
                d1_s = cl_d1[lo:e_j]
                lt = d_oc < d1_s
                g_j = float(np.sum(cl_w[lo:e_j][lt] * (d_oc[lt] - d1_s[lt]), dtype=np.float64)) if np.any(lt) else 0.0
            else:
                g_j = 0.0
            g_cache[j, c_idx] = g_j
            g_state[j, c_idx] = 1
            g_tot += g_j
        delta_vals[idx] = h_val + g_tot
    if metric != "precomputed":
        zero_r = r_mat[b_s64, slot] == 0.0
        if np.any(zero_r):
            delta_vals[zero_r] = 0.0
    return delta_vals, tot_eval


def trishell_pack_shells_16k(
    pos_idx: np.ndarray,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    rho1_all: np.ndarray,
    rho2_all: np.ndarray,
    weights: np.ndarray,
    k: int,
    use_numba: bool = True,
) -> dict[str, np.ndarray]:
    """Pack positive-weight points `C_j^+` sorted by `rho1` into fixed `16 * k` shell buffers."""
    n_pos = len(pos_idx)
    cap_sh = 16 * k
    cl_sh_start = np.arange(k, dtype=np.int64) * 16
    if n_pos == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return {
            "cl_orig_idx": empty_i,
            "cl_w": empty_f,
            "cl_d1": empty_f,
            "cl_d2": empty_f,
            "cl_rho1": empty_f,
            "cl_rho2": empty_f,
            "tmp_orig_idx": np.empty(0, dtype=np.int64),
            "tmp_w": np.empty(0, dtype=np.float64),
            "tmp_d1": np.empty(0, dtype=np.float64),
            "tmp_d2": np.empty(0, dtype=np.float64),
            "tmp_rho1": np.empty(0, dtype=np.float64),
            "tmp_rho2": np.empty(0, dtype=np.float64),
            "cl_start": np.zeros(k, dtype=np.int64),
            "cl_end": np.zeros(k, dtype=np.int64),
            "cl_sh_start": cl_sh_start,
            "cl_sh_end": cl_sh_start.copy(),
            "cl_rho_max": np.zeros(k, dtype=np.float64),
            "cl_rho2_max": np.zeros(k, dtype=np.float64),
            "cl_rem_loss": np.zeros(k, dtype=np.float64),
            "sh_pt_start": np.zeros(cap_sh, dtype=np.int64),
            "sh_pt_end": np.zeros(cap_sh, dtype=np.int64),
            "sh_rho_min": np.zeros(cap_sh, dtype=np.float64),
            "sh_rho_max": np.zeros(cap_sh, dtype=np.float64),
            "sh_rho2_min": np.zeros(cap_sh, dtype=np.float64),
            "sh_rho2_max": np.zeros(cap_sh, dtype=np.float64),
            "sh_W": np.zeros(cap_sh, dtype=np.float64),
            "sh_tau1": np.zeros(cap_sh, dtype=np.float64),
            "sh_taup": np.zeros(cap_sh, dtype=np.float64),
            "sh_rem_loss": np.zeros(cap_sh, dtype=np.float64),
        }

    n1_pos = n1[pos_idx]
    order_cl = np.argsort(n1_pos, kind="mergesort")
    grouped_idx = pos_idx[order_cl]
    counts = np.bincount(n1_pos[order_cl], minlength=k).astype(np.int64, copy=False)
    cl_end = np.cumsum(counts, dtype=np.int64)
    cl_start = cl_end - counts

    r1_g = rho1_all[grouped_idx]
    cl_orig_idx = np.empty(n_pos, dtype=np.int64)
    for j in range(k):
        s_j = int(cl_start[j])
        e_j = int(cl_end[j])
        if e_j - s_j <= 1:
            if e_j - s_j == 1:
                cl_orig_idx[s_j] = grouped_idx[s_j]
            continue
        sub_ord = np.argsort(r1_g[s_j:e_j], kind="mergesort")
        cl_orig_idx[s_j:e_j] = grouped_idx[s_j + sub_ord]

    cl_w = np.ascontiguousarray(weights[cl_orig_idx], dtype=np.float64)
    cl_d1 = np.ascontiguousarray(d1[cl_orig_idx], dtype=np.float64)
    cl_d2 = np.ascontiguousarray(d2[cl_orig_idx], dtype=np.float64)
    cl_rho1 = np.ascontiguousarray(rho1_all[cl_orig_idx], dtype=np.float64)
    cl_rho2 = np.ascontiguousarray(rho2_all[cl_orig_idx], dtype=np.float64)

    B_counts = np.where(counts > 0, np.minimum(16, np.maximum(1, (counts + 31) // 32)), 0).astype(
        np.int64, copy=False
    )
    cl_sh_end = cl_sh_start + B_counts

    cl_rho_max = np.zeros(k, dtype=np.float64)
    cl_rho2_max = np.zeros(k, dtype=np.float64)
    cl_rem_loss = np.zeros(k, dtype=np.float64)
    sh_pt_start = np.zeros(cap_sh, dtype=np.int64)
    sh_pt_end = np.zeros(cap_sh, dtype=np.int64)
    sh_rho_min = np.zeros(cap_sh, dtype=np.float64)
    sh_rho_max = np.zeros(cap_sh, dtype=np.float64)
    sh_rho2_min = np.zeros(cap_sh, dtype=np.float64)
    sh_rho2_max = np.zeros(cap_sh, dtype=np.float64)
    sh_W = np.zeros(cap_sh, dtype=np.float64)
    sh_tau1 = np.zeros(cap_sh, dtype=np.float64)
    sh_taup = np.zeros(cap_sh, dtype=np.float64)
    sh_rem_loss = np.zeros(cap_sh, dtype=np.float64)

    if use_numba and _HAS_NUMBA:
        _trishell_pack_shells_numba(
            cl_start,
            cl_end,
            cl_sh_start,
            cl_sh_end,
            cl_w,
            cl_d1,
            cl_d2,
            cl_rho1,
            cl_rho2,
            cl_rho_max,
            cl_rho2_max,
            cl_rem_loss,
            sh_pt_start,
            sh_pt_end,
            sh_rho_min,
            sh_rho_max,
            sh_rho2_min,
            sh_rho2_max,
            sh_W,
            sh_tau1,
            sh_taup,
            sh_rem_loss,
        )
    else:
        for j in range(k):
            s_c, e_c = int(cl_start[j]), int(cl_end[j])
            m_j = e_c - s_c
            if m_j <= 0:
                continue
            sh_s, sh_e = int(cl_sh_start[j]), int(cl_sh_end[j])
            B_j = sh_e - sh_s
            for b in range(B_j):
                sh = sh_s + b
                pt_s = s_c + (b * m_j) // B_j
                pt_e = s_c + ((b + 1) * m_j) // B_j
                sh_pt_start[sh] = pt_s
                sh_pt_end[sh] = pt_e
                sh_rho_min[sh] = cl_rho1[pt_s]
                sh_rho_max[sh] = cl_rho1[pt_e - 1]
                r2_sl = cl_rho2[pt_s:pt_e]
                sh_rho2_min[sh] = float(np.min(r2_sl))
                sh_rho2_max[sh] = float(np.max(r2_sl))
                w_sl = cl_w[pt_s:pt_e]
                sh_W[sh] = float(np.sum(w_sl))
                sh_tau1[sh] = float(np.dot(w_sl, cl_rho1[pt_s:pt_e]))
                sh_taup[sh] = float(np.dot(w_sl, cl_d1[pt_s:pt_e]))
                sh_rem_loss[sh] = float(np.dot(w_sl, cl_d2[pt_s:pt_e] - cl_d1[pt_s:pt_e]))
            cl_rho_max[j] = float(np.max(sh_rho_max[sh_s:sh_e]))
            cl_rho2_max[j] = float(np.max(sh_rho2_max[sh_s:sh_e]))
            cl_rem_loss[j] = float(np.sum(sh_rem_loss[sh_s:sh_e]))

    return {
        "cl_orig_idx": cl_orig_idx,
        "cl_w": cl_w,
        "cl_d1": cl_d1,
        "cl_d2": cl_d2,
        "cl_rho1": cl_rho1,
        "cl_rho2": cl_rho2,
        "tmp_orig_idx": np.empty(n_pos, dtype=np.int64),
        "tmp_w": np.empty(n_pos, dtype=np.float64),
        "tmp_d1": np.empty(n_pos, dtype=np.float64),
        "tmp_d2": np.empty(n_pos, dtype=np.float64),
        "tmp_rho1": np.empty(n_pos, dtype=np.float64),
        "tmp_rho2": np.empty(n_pos, dtype=np.float64),
        "cl_start": cl_start,
        "cl_end": cl_end,
        "cl_sh_start": cl_sh_start,
        "cl_sh_end": cl_sh_end,
        "cl_rho_max": cl_rho_max,
        "cl_rho2_max": cl_rho2_max,
        "cl_rem_loss": cl_rem_loss,
        "sh_pt_start": sh_pt_start,
        "sh_pt_end": sh_pt_end,
        "sh_rho_min": sh_rho_min,
        "sh_rho_max": sh_rho_max,
        "sh_rho2_min": sh_rho2_min,
        "sh_rho2_max": sh_rho2_max,
        "sh_W": sh_W,
        "sh_tau1": sh_tau1,
        "sh_taup": sh_taup,
        "sh_rem_loss": sh_rem_loss,
    }


def trishell_repack_dirty_shells(
    shells: dict[str, np.ndarray],
    pos_idx: np.ndarray,
    weights: np.ndarray,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    rho1_all: np.ndarray,
    rho2_all: np.ndarray,
    dirty_g: np.ndarray,
    dirty_h: np.ndarray,
    k: int,
    use_numba: bool = True,
) -> None:
    """Incrementally repack `16 * k` shells for `dirty_h` clusters (`dirty_g` re-sorted)."""
    n_pos = len(pos_idx)
    if n_pos == 0 or (not np.any(dirty_h) and not np.any(dirty_g)):
        return

    dg = np.ascontiguousarray(dirty_g, dtype=bool)
    dh = np.ascontiguousarray(dirty_h | dg, dtype=bool)
    cl_orig_idx = shells["cl_orig_idx"]
    cl_w = shells["cl_w"]
    cl_d1 = shells["cl_d1"]
    cl_d2 = shells["cl_d2"]
    cl_rho1 = shells["cl_rho1"]
    cl_rho2 = shells["cl_rho2"]
    tmp_orig_idx = shells["tmp_orig_idx"]
    tmp_w = shells["tmp_w"]
    tmp_d1 = shells["tmp_d1"]
    tmp_d2 = shells["tmp_d2"]
    tmp_rho1 = shells["tmp_rho1"]
    tmp_rho2 = shells["tmp_rho2"]
    cl_start = shells["cl_start"]
    cl_end = shells["cl_end"]
    cl_sh_start = shells["cl_sh_start"]
    cl_sh_end = shells["cl_sh_end"]

    if use_numba and _HAS_NUMBA:
        _trishell_repack_dirty_shells_numba(
            k,
            pos_idx,
            n1,
            dg,
            dh,
            cl_start,
            cl_end,
            cl_sh_start,
            cl_sh_end,
            weights,
            d1,
            d2,
            rho1_all,
            rho2_all,
            cl_orig_idx,
            cl_w,
            cl_d1,
            cl_d2,
            cl_rho1,
            cl_rho2,
            tmp_orig_idx,
            tmp_w,
            tmp_d1,
            tmp_d2,
            tmp_rho1,
            tmp_rho2,
            shells["cl_rho_max"],
            shells["cl_rho2_max"],
            shells["cl_rem_loss"],
            shells["sh_pt_start"],
            shells["sh_pt_end"],
            shells["sh_rho_min"],
            shells["sh_rho_max"],
            shells["sh_rho2_min"],
            shells["sh_rho2_max"],
            shells["sh_W"],
            shells["sh_tau1"],
            shells["sh_taup"],
            shells["sh_rem_loss"],
        )
        shells["cl_orig_idx"], shells["tmp_orig_idx"] = tmp_orig_idx, cl_orig_idx
        shells["cl_w"], shells["tmp_w"] = tmp_w, cl_w
        shells["cl_d1"], shells["tmp_d1"] = tmp_d1, cl_d1
        shells["cl_d2"], shells["tmp_d2"] = tmp_d2, cl_d2
        shells["cl_rho1"], shells["tmp_rho1"] = tmp_rho1, cl_rho1
        shells["cl_rho2"], shells["tmp_rho2"] = tmp_rho2, cl_rho2
        return

    counts_new = np.bincount(n1[pos_idx], minlength=k).astype(np.int64, copy=False)
    cl_end_new = np.cumsum(counts_new, dtype=np.int64)
    cl_start_new = cl_end_new - counts_new
    B_new = np.where(counts_new > 0, np.minimum(16, np.maximum(1, (counts_new + 31) // 32)), 0).astype(
        np.int64, copy=False
    )
    cl_sh_end_new = cl_sh_start + B_new

    n1_pos = n1[pos_idx]
    for j in range(k):
        old_s, old_e = int(cl_start[j]), int(cl_end[j])
        new_s, new_e = int(cl_start_new[j]), int(cl_end_new[j])
        m_j = new_e - new_s
        if m_j <= 0:
            shells["cl_rho_max"][j] = 0.0
            shells["cl_rho2_max"][j] = 0.0
            shells["cl_rem_loss"][j] = 0.0
            continue
        sh_s, sh_e = int(cl_sh_start[j]), int(cl_sh_end_new[j])
        B_j = sh_e - sh_s
        if dg[j]:
            g_pts = pos_idx[n1_pos == j]
            if m_j > 1:
                g_pts = g_pts[np.argsort(rho1_all[g_pts], kind="mergesort")]
            tmp_orig_idx[new_s:new_e] = g_pts
            tmp_w[new_s:new_e] = weights[g_pts]
            tmp_d1[new_s:new_e] = d1[g_pts]
            tmp_d2[new_s:new_e] = d2[g_pts]
            tmp_rho1[new_s:new_e] = rho1_all[g_pts]
            tmp_rho2[new_s:new_e] = rho2_all[g_pts]
            for b in range(B_j):
                sh = sh_s + b
                pt_s = new_s + (b * m_j) // B_j
                pt_e = new_s + ((b + 1) * m_j) // B_j
                shells["sh_pt_start"][sh] = pt_s
                shells["sh_pt_end"][sh] = pt_e
                shells["sh_rho_min"][sh] = tmp_rho1[pt_s]
                shells["sh_rho_max"][sh] = tmp_rho1[pt_e - 1]
                r2_sl = tmp_rho2[pt_s:pt_e]
                shells["sh_rho2_min"][sh] = float(np.min(r2_sl))
                shells["sh_rho2_max"][sh] = float(np.max(r2_sl))
                w_sl = tmp_w[pt_s:pt_e]
                shells["sh_W"][sh] = float(np.sum(w_sl))
                shells["sh_tau1"][sh] = float(np.dot(w_sl, tmp_rho1[pt_s:pt_e]))
                shells["sh_taup"][sh] = float(np.dot(w_sl, tmp_d1[pt_s:pt_e]))
                shells["sh_rem_loss"][sh] = float(np.dot(w_sl, tmp_d2[pt_s:pt_e] - tmp_d1[pt_s:pt_e]))
            shells["cl_rho_max"][j] = float(np.max(shells["sh_rho_max"][sh_s:sh_e]))
            shells["cl_rho2_max"][j] = float(np.max(shells["sh_rho2_max"][sh_s:sh_e]))
            shells["cl_rem_loss"][j] = float(np.sum(shells["sh_rem_loss"][sh_s:sh_e]))
        elif dh[j]:
            g_pts = cl_orig_idx[old_s:old_e]
            tmp_orig_idx[new_s:new_e] = g_pts
            tmp_w[new_s:new_e] = cl_w[old_s:old_e]
            tmp_d1[new_s:new_e] = cl_d1[old_s:old_e]
            tmp_rho1[new_s:new_e] = cl_rho1[old_s:old_e]
            tmp_d2[new_s:new_e] = d2[g_pts]
            tmp_rho2[new_s:new_e] = rho2_all[g_pts]
            for b in range(B_j):
                sh = sh_s + b
                pt_s = new_s + (b * m_j) // B_j
                pt_e = new_s + ((b + 1) * m_j) // B_j
                shells["sh_pt_start"][sh] = pt_s
                shells["sh_pt_end"][sh] = pt_e
                r2_sl = tmp_rho2[pt_s:pt_e]
                shells["sh_rho2_min"][sh] = float(np.min(r2_sl))
                shells["sh_rho2_max"][sh] = float(np.max(r2_sl))
                shells["sh_rem_loss"][sh] = float(
                    np.dot(tmp_w[pt_s:pt_e], tmp_d2[pt_s:pt_e] - tmp_d1[pt_s:pt_e])
                )
            shells["cl_rho2_max"][j] = float(np.max(shells["sh_rho2_max"][sh_s:sh_e]))
            shells["cl_rem_loss"][j] = float(np.sum(shells["sh_rem_loss"][sh_s:sh_e]))
        else:
            tmp_orig_idx[new_s:new_e] = cl_orig_idx[old_s:old_e]
            tmp_w[new_s:new_e] = cl_w[old_s:old_e]
            tmp_d1[new_s:new_e] = cl_d1[old_s:old_e]
            tmp_d2[new_s:new_e] = cl_d2[old_s:old_e]
            tmp_rho1[new_s:new_e] = cl_rho1[old_s:old_e]
            tmp_rho2[new_s:new_e] = cl_rho2[old_s:old_e]
            delta_off = new_s - old_s
            if delta_off != 0:
                shells["sh_pt_start"][sh_s:sh_e] += delta_off
                shells["sh_pt_end"][sh_s:sh_e] += delta_off

    shells["cl_orig_idx"], shells["tmp_orig_idx"] = tmp_orig_idx, cl_orig_idx
    shells["cl_w"], shells["tmp_w"] = tmp_w, cl_w
    shells["cl_d1"], shells["tmp_d1"] = tmp_d1, cl_d1
    shells["cl_d2"], shells["tmp_d2"] = tmp_d2, cl_d2
    shells["cl_rho1"], shells["tmp_rho1"] = tmp_rho1, cl_rho1
    shells["cl_rho2"], shells["tmp_rho2"] = tmp_rho2, cl_rho2
    shells["cl_start"][:] = cl_start_new
    shells["cl_end"][:] = cl_end_new
    shells["cl_sh_end"][:] = cl_sh_end_new


def trishell_compute_lb_split(
    r_mat: np.ndarray,
    cands: np.ndarray,
    p: int,
    eps_scale: float,
    shells: dict[str, np.ndarray],
    g_lb_mat: np.ndarray,
    h_lb_mat: np.ndarray,
    g_cache: np.ndarray,
    g_state: np.ndarray,
    dirty_g_idx: np.ndarray,
    dirty_h_idx: np.ndarray,
    dirty_g_mask: np.ndarray,
    m_out: int = -1,
    full_init: bool = False,
    use_numba: bool = True,
) -> None:
    """Incrementally recompute `g_lb_mat` and `h_lb_mat` on dirty rows and column `m_out`."""
    _ = dirty_g_idx  # dirty_g_mask carries row membership for O(1) lookup
    cands_arr = np.ascontiguousarray(cands, dtype=np.int64)
    dh_arr = np.ascontiguousarray(dirty_h_idx, dtype=np.int64)
    dg_u8 = np.ascontiguousarray(dirty_g_mask, dtype=np.uint8)
    if len(cands_arr) == 0 or (not full_init and len(dh_arr) == 0 and m_out < 0):
        return

    if use_numba and _HAS_NUMBA:
        _trishell_compute_lb_dirty_numba(
            r_mat,
            cands_arr,
            int(p),
            float(eps_scale),
            shells["cl_start"],
            shells["cl_end"],
            shells["cl_sh_start"],
            shells["cl_sh_end"],
            shells["cl_rho_max"],
            shells["cl_rho2_max"],
            shells["cl_rem_loss"],
            shells["sh_rho_min"],
            shells["sh_rho_max"],
            shells["sh_rho2_min"],
            shells["sh_rho2_max"],
            shells["sh_W"],
            shells["sh_tau1"],
            shells["sh_taup"],
            shells["sh_rem_loss"],
            g_lb_mat,
            h_lb_mat,
            g_cache,
            g_state,
            dh_arr,
            dg_u8,
            int(m_out),
            bool(full_init),
        )
        return

    k = shells["cl_start"].shape[0]
    cl_start = shells["cl_start"]
    cl_end = shells["cl_end"]
    cl_sh_start = shells["cl_sh_start"]
    cl_sh_end = shells["cl_sh_end"]
    cl_rho_max = shells["cl_rho_max"]
    cl_rho2_max = shells["cl_rho2_max"]
    cl_rem_loss = shells["cl_rem_loss"]
    sh_rho_min = shells["sh_rho_min"]
    sh_rho_max = shells["sh_rho_max"]
    sh_rho2_min = shells["sh_rho2_min"]
    sh_rho2_max = shells["sh_rho2_max"]
    sh_W = shells["sh_W"]
    sh_tau1 = shells["sh_tau1"]
    sh_taup = shells["sh_taup"]
    sh_rem_loss = shells["sh_rem_loss"]
    all_rows = np.arange(k, dtype=np.int64)

    for c_idx_val in cands_arr:
        c_idx = int(c_idx_val)
        is_full = full_init or (c_idx == m_out)
        rows_loop = all_rows if is_full else dh_arr
        for j_val in rows_loop:
            j = int(j_val)
            update_g = True if is_full else (dg_u8[j] != 0)
            if cl_start[j] >= cl_end[j]:
                h_lb_mat[j, c_idx] = 0.0
                if update_g:
                    g_lb_mat[j, c_idx] = 0.0
                    g_cache[j, c_idx] = 0.0
                    g_state[j, c_idx] = 1
                continue
            r_j = float(r_mat[c_idx, j])
            eps_c = eps_scale * max(1.0, r_j, float(cl_rho_max[j]))
            eps_own_c = eps_scale * max(1.0, r_j, float(cl_rho_max[j]), float(cl_rho2_max[j]))
            zero_steal = r_j >= 2.0 * float(cl_rho_max[j]) + eps_c
            if zero_steal:
                if update_g:
                    g_lb_mat[j, c_idx] = 0.0
                    g_cache[j, c_idx] = 0.0
                    g_state[j, c_idx] = 1
                if r_j >= float(cl_rho_max[j]) + float(cl_rho2_max[j]) + eps_own_c:
                    h_lb_mat[j, c_idx] = float(cl_rem_loss[j])
                    continue
            elif update_g:
                g_state[j, c_idx] = 0

            g_sum = 0.0
            h_sum = 0.0
            for s in range(int(cl_sh_start[j]), int(cl_sh_end[j])):
                s_rmin = float(sh_rho_min[s])
                s_rmax = float(sh_rho_max[s])
                s_r2min = float(sh_rho2_min[s])
                s_r2max = float(sh_rho2_max[s])
                s_W = float(sh_W[s])
                eps_s = eps_scale * max(1.0, r_j, s_rmax)
                r_lo = max(0.0, r_j - eps_s)
                r_hi = r_j + eps_s
                if zero_steal or r_j >= 2.0 * s_rmax + eps_s:
                    lb_s = 0.0
                elif r_j <= 2.0 * s_rmin - eps_s:
                    if p == 1:
                        lb_s = max(s_W * r_lo - 2.0 * float(sh_tau1[s]), -s_W * r_hi)
                    else:
                        lb_s = (
                            s_W * r_j * r_j
                            - 2.0 * r_j * float(sh_tau1[s])
                            - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s) * s_W
                        )
                    lb_s = min(lb_s, 0.0)
                else:
                    if p == 1:
                        psi_max = max(r_lo - 2.0 * s_rmax, -r_hi)
                    else:
                        psi_max = min(
                            0.0,
                            r_j * r_j - 2.0 * r_j * s_rmax - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s),
                        )
                    lb_s = min(0.0, max(-float(sh_taup[s]), s_W * psi_max))
                eps_own = eps_scale * max(1.0, r_j, s_rmax, s_r2max)
                if r_j >= s_rmax + s_r2max + eps_own:
                    hlb_s = float(sh_rem_loss[s])
                elif r_j >= s_rmax + eps_own:
                    d_under = max(0.0, r_j - s_rmax - eps_own)
                    if p == 2:
                        d_under *= d_under
                        d2_min = s_r2min * s_r2min
                        d2_max = s_r2max * s_r2max
                    else:
                        d2_min = s_r2min
                        d2_max = s_r2max
                    hlb_s = max(
                        lb_s,
                        float(sh_rem_loss[s]) - s_W * max(0.0, d2_max - d_under),
                        s_W * min(d_under, d2_min) - float(sh_taup[s]),
                    )
                else:
                    hlb_s = lb_s
                g_sum += lb_s
                h_sum += hlb_s
            h_lb_mat[j, c_idx] = h_sum
            if update_g:
                g_lb_mat[j, c_idx] = g_sum


def trishell_aggregate_lb_batch(
    g_lb_mat: np.ndarray,
    h_lb_mat: np.ndarray,
    cands: np.ndarray,
    lb_out: Optional[np.ndarray] = None,
    use_numba: bool = True,
) -> np.ndarray:
    """Aggregate `(k, len(cands))` lower bounds via `prefix_g + suffix_g + h_lb` (no cancellation)."""
    cands_arr = np.ascontiguousarray(cands, dtype=np.int64)
    k = g_lb_mat.shape[0]
    m_c = len(cands_arr)
    if lb_out is None:
        lb_out = np.empty((k, m_c), dtype=np.float64)
    if k == 0 or m_c == 0:
        return lb_out

    if use_numba and _HAS_NUMBA:
        if m_c * k <= 8192:
            _trishell_aggregate_lb_batch_seq_numba(g_lb_mat, h_lb_mat, cands_arr, lb_out)
        else:
            _trishell_aggregate_lb_batch_numba(g_lb_mat, h_lb_mat, cands_arr, lb_out)
        return lb_out

    g_sub = g_lb_mat[:, cands_arr]
    h_sub = h_lb_mat[:, cands_arr]
    pref = np.zeros((k, m_c), dtype=np.float64)
    suff = np.zeros((k, m_c), dtype=np.float64)
    for j in range(1, k):
        pref[j] = pref[j - 1] + g_sub[j - 1]
    for j in range(k - 2, -1, -1):
        suff[j] = suff[j + 1] + g_sub[j + 1]
    lb_out[:] = pref + suff + h_sub
    return lb_out


def trishell_est_init_evals(
    g_lb_mat: np.ndarray,
    h_lb_mat: np.ndarray,
    g_state: np.ndarray,
    cands: np.ndarray,
    cl_sizes: np.ndarray,
    use_numba: bool = True,
) -> tuple[float, float]:
    """Estimate initial `(est_g_evals, est_h_evals)` with `any_other` logic without `(k, m_c)` allocs."""
    cands_arr = np.ascontiguousarray(cands, dtype=np.int64)
    cl_sz_arr = np.ascontiguousarray(cl_sizes, dtype=np.float64)
    if use_numba and _HAS_NUMBA:
        return _trishell_est_init_evals_numba(g_lb_mat, h_lb_mat, g_state, cands_arr, cl_sz_arr)
    lb_init = trishell_aggregate_lb_batch(g_lb_mat, h_lb_mat, cands_arr, use_numba=False)
    active_init = lb_init < 0.0
    any_other = (np.sum(active_init, axis=0, keepdims=True) - active_init.astype(np.int64)) > 0
    est_g = float(np.dot(cl_sz_arr, np.sum(any_other & (g_state[:, cands_arr] == 0), axis=1)))
    est_h = float(np.dot(cl_sz_arr, np.sum(active_init, axis=1)))
    return est_g, est_h


def trishell_incremental_swap_arrays(
    s: int,
    k: int,
    p: int,
    sqrt_for_rho: bool,
    d_winner: np.ndarray,
    w: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    rho1_all: np.ndarray,
    rho2_all: np.ndarray,
    d_cli_med: np.ndarray,
    rho_cli_med: Optional[np.ndarray],
    dirty_g: np.ndarray,
    dirty_h: np.ndarray,
) -> float:
    """Fused Numba swap update for `(n1, n2, d1, d2, rho1_all, rho2_all, dirty_g, dirty_h, td)`."""
    has_rho = rho_cli_med is not None
    rho_mat = rho_cli_med if rho_cli_med is not None else np.empty((0, 0), dtype=np.float64)
    return float(
        _trishell_incremental_swap_arrays_numba(
            int(s),
            int(k),
            int(p),
            bool(sqrt_for_rho),
            bool(has_rho),
            d_winner,
            w,
            n1,
            n2,
            d1,
            d2,
            rho1_all,
            rho2_all,
            d_cli_med,
            rho_mat,
            dirty_g,
            dirty_h,
        )
    )


def trishell_eval_minibatch_fused(
    batch: np.ndarray,
    r_mat: np.ndarray,
    thresh_eff: float,
    tie_tol: float,
    eps_scale: float,
    shells: dict[str, np.ndarray],
    g_cache: np.ndarray,
    g_state: np.ndarray,
    cand_orig_idx: np.ndarray,
    *,
    g_lb_mat: Optional[np.ndarray] = None,
    h_lb_mat: Optional[np.ndarray] = None,
    lb_batch: Optional[np.ndarray] = None,
    D_T: Optional[np.ndarray] = None,
    X_cli: Optional[np.ndarray] = None,
    X_cand: Optional[np.ndarray] = None,
    z_cli: Optional[np.ndarray] = None,
    z_cand: Optional[np.ndarray] = None,
    metric: str = "euclidean",
    same_space: bool = True,
    check_dense_fallback: bool = True,
    dense_fallback_ratio: float = 0.50,
    use_numba: bool = True,
) -> tuple[int, int, float, int]:
    """Evaluate a Mode A mini-batch in 1 compiled Numba call; returns `(-2, -1, 0.0, 0)` on dense fallback."""
    batch_arr = (
        batch
        if (batch.dtype == np.int64 and batch.flags.c_contiguous)
        else np.ascontiguousarray(batch, dtype=np.int64)
    )
    m_b = len(batch_arr)
    k = r_mat.shape[1]
    if m_b == 0 or k == 0:
        return -1, -1, 0.0, 0

    apply_zero_r_guard = metric != "precomputed"

    if use_numba and _HAS_NUMBA:
        if lb_batch is not None:
            use_lb_mat = False
            lb_buf = np.ascontiguousarray(lb_batch, dtype=np.float64)
            g_lb_in = np.empty((0, 0), dtype=np.float64) if g_lb_mat is None else g_lb_mat
            h_lb_in = np.empty((0, 0), dtype=np.float64) if h_lb_mat is None else h_lb_mat
        else:
            assert g_lb_mat is not None and h_lb_mat is not None
            use_lb_mat = True
            lb_buf = np.empty((k, m_b), dtype=np.float64)
            g_lb_in = g_lb_mat
            h_lb_in = h_lb_mat

        cl_orig_idx = shells["cl_orig_idx"]
        cl_w = shells["cl_w"]
        cl_d1 = shells["cl_d1"]
        cl_d2 = shells["cl_d2"]
        cl_rho1 = shells["cl_rho1"]
        cl_rho2 = shells["cl_rho2"]
        cl_start = shells["cl_start"]
        cl_end = shells["cl_end"]
        cl_sh_start = shells["cl_sh_start"]
        cl_sh_end = shells["cl_sh_end"]
        cl_rho_max = shells["cl_rho_max"]
        cl_rho2_max = shells["cl_rho2_max"]
        cl_rem_loss = shells["cl_rem_loss"]
        sh_pt_start = shells["sh_pt_start"]
        sh_pt_end = shells["sh_pt_end"]
        sh_rho_max = shells["sh_rho_max"]
        sh_rho2_max = shells["sh_rho2_max"]
        sh_rem_loss = shells["sh_rem_loss"]

        if D_T is not None:
            return _trishell_eval_minibatch_fused_precomputed_numba(
                D_T,
                bool(apply_zero_r_guard),
                batch_arr,
                r_mat,
                float(thresh_eff),
                float(tie_tol),
                float(eps_scale),
                cand_orig_idx,
                cl_orig_idx,
                cl_w,
                cl_d1,
                cl_d2,
                cl_rho1,
                cl_rho2,
                cl_start,
                cl_end,
                cl_sh_start,
                cl_sh_end,
                cl_rho_max,
                cl_rho2_max,
                cl_rem_loss,
                sh_pt_start,
                sh_pt_end,
                sh_rho_max,
                sh_rho2_max,
                sh_rem_loss,
                g_cache,
                g_state,
                g_lb_in,
                h_lb_in,
                lb_buf,
                bool(use_lb_mat),
                bool(check_dense_fallback),
                float(dense_fallback_ratio),
            )

        assert X_cli is not None and X_cand is not None
        m_code = _METRIC_CODES[metric]
        z_cli_arr = np.empty(0, dtype=bool) if z_cli is None else z_cli
        z_cand_arr = np.empty(0, dtype=bool) if z_cand is None else z_cand
        return _trishell_eval_minibatch_fused_features_numba(
            X_cli,
            X_cand,
            z_cli_arr,
            z_cand_arr,
            m_code,
            bool(same_space),
            bool(apply_zero_r_guard),
            batch_arr,
            r_mat,
            float(thresh_eff),
            float(tie_tol),
            float(eps_scale),
            cand_orig_idx,
            cl_orig_idx,
            cl_w,
            cl_d1,
            cl_d2,
            cl_rho1,
            cl_rho2,
            cl_start,
            cl_end,
            cl_sh_start,
            cl_sh_end,
            cl_rho_max,
            cl_rho2_max,
            cl_rem_loss,
            sh_pt_start,
            sh_pt_end,
            sh_rho_max,
            sh_rho2_max,
            sh_rem_loss,
            g_cache,
            g_state,
            g_lb_in,
            h_lb_in,
            lb_buf,
            bool(use_lb_mat),
            bool(check_dense_fallback),
            float(dense_fallback_ratio),
        )

    # Pure-NumPy fallback
    if lb_batch is None:
        assert g_lb_mat is not None and h_lb_mat is not None
        lb_work = trishell_aggregate_lb_batch(g_lb_mat, h_lb_mat, batch_arr, use_numba=False)
    else:
        lb_work = np.asarray(lb_batch, dtype=np.float64)

    if not (float(np.min(lb_work)) < thresh_eff):
        return -1, -1, 0.0, 0

    n_pos = int(len(shells["cl_orig_idx"]))
    if check_dense_fallback and n_pos > 0:
        active_mask = lb_work < thresh_eff
        cl_sizes = (shells["cl_end"] - shells["cl_start"]).astype(np.float64)
        h_est = float(np.dot(cl_sizes, np.sum(active_mask, axis=1)))
        any_other = (np.sum(active_mask, axis=0, keepdims=True) - active_mask.astype(np.int64)) > 0
        need_g_mat = any_other & (g_state[:, batch_arr] == 0)
        g_est = float(np.dot(cl_sizes, np.sum(need_g_mat, axis=1)))
        if (h_est + g_est) > float(dense_fallback_ratio) * float(n_pos * m_b):
            return -2, -1, 0.0, 0

    best_slot = -1
    best_cand = -1
    best_delta = 0.0
    tot_eval = 0
    for slot in range(k):
        tau_eff = (best_delta - tie_tol) if (best_slot >= 0 and best_delta < thresh_eff) else thresh_eff
        surv_pos = np.where(lb_work[slot] < tau_eff)[0]
        if len(surv_pos) == 0:
            continue
        b_cands = batch_arr[surv_pos]
        lb_slot_surv = lb_work[slot, surv_pos]
        if apply_zero_r_guard:
            nz = r_mat[b_cands, slot] != 0.0
            if not np.all(nz):
                b_cands = b_cands[nz]
                lb_slot_surv = lb_slot_surv[nz]
                if len(b_cands) == 0:
                    continue
        delta_vals, ev = trishell_eval_slot_batch(
            slot,
            b_cands,
            r_mat,
            float(shells["cl_rem_loss"][slot]),
            eps_scale,
            shells,
            g_cache,
            g_state,
            cand_orig_idx,
            D_T=D_T,
            X_cli=X_cli,
            X_cand=X_cand,
            z_cli=z_cli,
            z_cand=z_cand,
            metric=metric,
            same_space=same_space,
            use_numba=False,
        )
        tot_eval += ev
        for idx in range(len(b_cands)):
            tau_eff = (best_delta - tie_tol) if (best_slot >= 0 and best_delta < thresh_eff) else thresh_eff
            if lb_slot_surv[idx] >= tau_eff:
                continue
            val = float(delta_vals[idx])
            if val < tau_eff:
                best_delta = val
                best_slot = slot
                best_cand = int(b_cands[idx])

    return best_slot, best_cand, best_delta, tot_eval


def trishell_anchor_prune_slot(
    slot: int,
    surv_cands: np.ndarray,
    cand_orig_idx: np.ndarray,
    lb_slot: np.ndarray,
    g_other_lb: np.ndarray,
    h_lb_slot: np.ndarray,
    tau_eff: float,
    p: int,
    eps_scale: float,
    removal_loss_slot: float,
    shells: dict[str, np.ndarray],
    *,
    metric: str = "euclidean",
    same_space: bool = True,
    D_T: Optional[np.ndarray] = None,
    X_cli: Optional[np.ndarray] = None,
    X_cand: Optional[np.ndarray] = None,
    z_cli: Optional[np.ndarray] = None,
    z_cand: Optional[np.ndarray] = None,
    d_dim: Optional[int] = None,
    max_anchors: int = 16,
    use_numba: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[int, float], int]:
    """Theorem 3(2b) & 9(3) Lipschitz anchor-net slot pruning over `C_slot^+`."""
    m_surv = len(surv_cands)
    s_j = int(shells["cl_start"][slot])
    e_j = int(shells["cl_end"][slot])
    m_j = e_j - s_j
    if (
        m_surv < 4 * max_anchors
        or m_j < 128
        or (D_T is None and (X_cli is None or X_cand is None))
        or (metric == "cosine" and (X_cli is None or X_cand is None or z_cli is None or z_cand is None))
    ):
        return np.ones(m_surv, dtype=bool), lb_slot.copy(), {}, 0

    w_pts = shells["cl_w"][s_j:e_j]
    W_slot = float(np.sum(w_pts))
    if W_slot <= 0.0:
        return np.ones(m_surv, dtype=bool), lb_slot.copy(), {}, 0

    pts = shells["cl_orig_idx"][s_j:e_j]
    d1_pts = shells["cl_d1"][s_j:e_j]
    d2_pts = shells["cl_d2"][s_j:e_j]
    R_slot = float(shells["cl_rho_max"][slot])
    sum_w_d2 = float(np.dot(w_pts, d2_pts))
    d_dim_eff = int(d_dim) if d_dim is not None else (int(X_cli.shape[1]) if X_cli is not None else 1)
    eps_mach = float(np.finfo(np.float64).eps)

    r_max = min(int(max_anchors), m_j)
    min_rho_to_net = np.full(m_j, np.inf, dtype=np.float64)
    anc_orig_list: list[int] = []
    anc_h_list: list[float] = []
    anc_sigma_list: list[float] = []
    anchor_h_cache_by_orig: dict[int, float] = {}
    n_evals = 0

    if metric == "cosine":
        assert X_cli is not None and z_cli is not None and z_cand is not None
        U_pts = np.ascontiguousarray(X_cli[pts], dtype=np.float64)
        z_pts = np.ascontiguousarray(z_cli[pts], dtype=bool)
    elif D_T is None:
        assert X_cli is not None
        X_pts = np.ascontiguousarray(X_cli[pts], dtype=np.float64)

    a_pos = m_j - 1
    for _ in range(r_max):
        p_orig = int(pts[a_pos])
        if metric == "cosine":
            assert X_cli is not None and z_cli is not None
            U_p = np.ascontiguousarray(X_cli[p_orig : p_orig + 1], dtype=np.float64)
            z_p = np.ascontiguousarray(z_cli[p_orig : p_orig + 1], dtype=bool)
            rho_2d = np.empty((m_j, 1), dtype=np.float64)
            if use_numba and _HAS_NUMBA:
                cosine_rho_pairwise_numba(U_pts, z_pts, U_p, z_p, rho_2d)
            else:
                rho_2d[:] = cosine_rho_pairwise_numpy(U_pts, z_pts, U_p, z_p)
            rho_op = rho_2d.ravel()
            rho_op[a_pos] = 0.0
            if D_T is not None:
                d_op = np.ascontiguousarray(D_T[p_orig, pts], dtype=np.float64)
                d_op[a_pos] = 0.0
            else:
                d_2d = np.empty((m_j, 1), dtype=np.float64)
                if use_numba and _HAS_NUMBA:
                    cosine_pairwise_numba(U_pts, z_pts, U_p, z_p, d_2d)
                else:
                    d_2d[:] = cosine_pairwise_numpy(U_pts, z_pts, U_p, z_p)
                d_op = d_2d.ravel()
                d_op[a_pos] = 0.0
        elif D_T is not None:
            d_op = np.ascontiguousarray(D_T[p_orig, pts], dtype=np.float64)
            d_op[a_pos] = 0.0
            rho_op = d_op if p == 1 else np.sqrt(np.maximum(0.0, d_op))
        elif metric == "sqeuclidean":
            X_p = np.ascontiguousarray(X_cli[p_orig : p_orig + 1], dtype=np.float64)  # type: ignore[index]
            rho_2d = np.empty((m_j, 1), dtype=np.float64)
            if use_numba and _HAS_NUMBA:
                l2_direct_pairwise_numba(X_pts, X_p, rho_2d, False)
            else:
                rho_2d[:] = l2_direct_pairwise_numpy(X_pts, X_p, squared=False)
            rho_op = rho_2d.ravel()
            rho_op[a_pos] = 0.0
            d_op = rho_op * rho_op
        else:
            X_p = np.ascontiguousarray(X_cli[p_orig : p_orig + 1], dtype=np.float64)  # type: ignore[index]
            d_op = simd_pairwise_distances(
                X_pts, X_p, metric=metric, dtype=np.float64, use_numba=use_numba
            ).ravel()
            d_op[a_pos] = 0.0
            rho_op = d_op

        n_evals += m_j
        sigma_p = float(np.dot(w_pts, rho_op))
        h_p = float(np.sum(w_pts * (np.minimum(d_op, d2_pts) - d1_pts), dtype=np.float64))
        anc_orig_list.append(p_orig)
        anc_h_list.append(h_p)
        anc_sigma_list.append(sigma_p)
        anchor_h_cache_by_orig[p_orig] = h_p

        np.minimum(min_rho_to_net, rho_op, out=min_rho_to_net)
        nxt_pos = int(np.argmax(min_rho_to_net))
        if min_rho_to_net[nxt_pos] <= 0.0:
            break
        a_pos = nxt_pos

    anc_orig = np.array(anc_orig_list, dtype=np.int64)
    surv_orig = np.ascontiguousarray(cand_orig_idx[surv_cands], dtype=np.int64)
    n_anc = len(anc_orig)

    if metric == "cosine":
        assert X_cand is not None and X_cli is not None and z_cand is not None and z_cli is not None
        U_s = np.ascontiguousarray(X_cand[surv_orig], dtype=np.float64)
        z_s = np.ascontiguousarray(z_cand[surv_orig], dtype=bool)
        U_a = np.ascontiguousarray(X_cli[anc_orig], dtype=np.float64)
        z_a = np.ascontiguousarray(z_cli[anc_orig], dtype=bool)
        rho_pc = np.empty((m_surv, n_anc), dtype=np.float64)
        if use_numba and _HAS_NUMBA:
            cosine_rho_pairwise_numba(U_s, z_s, U_a, z_a, rho_pc)
        else:
            rho_pc[:] = cosine_rho_pairwise_numpy(U_s, z_s, U_a, z_a)
    elif D_T is not None:
        d_pc = np.ascontiguousarray(D_T[np.ix_(surv_orig, anc_orig)], dtype=np.float64)
        rho_pc = d_pc if p == 1 else np.sqrt(np.maximum(0.0, d_pc))
    elif metric == "sqeuclidean":
        assert X_cand is not None and X_cli is not None
        X_s = np.ascontiguousarray(X_cand[surv_orig], dtype=np.float64)
        X_a = np.ascontiguousarray(X_cli[anc_orig], dtype=np.float64)
        rho_pc = np.empty((m_surv, n_anc), dtype=np.float64)
        if use_numba and _HAS_NUMBA:
            l2_direct_pairwise_numba(X_s, X_a, rho_pc, False)
        else:
            rho_pc[:] = l2_direct_pairwise_numpy(X_s, X_a, squared=False)
    else:
        assert X_cand is not None and X_cli is not None
        X_s = np.ascontiguousarray(X_cand[surv_orig], dtype=np.float64)
        X_a = np.ascontiguousarray(X_cli[anc_orig], dtype=np.float64)
        rho_pc = simd_pairwise_distances(
            X_s, X_a, metric=metric, dtype=np.float64, use_numba=use_numba
        )

    if same_space:
        rho_pc[surv_orig[:, None] == anc_orig[None, :]] = 0.0
    n_evals += m_surv * n_anc

    h_arr = np.array(anc_h_list, dtype=np.float64)[None, :]
    sigma_arr = np.array(anc_sigma_list, dtype=np.float64)[None, :]
    eps_h = (m_j + max(8, d_dim_eff)) * eps_mach * (np.abs(h_arr) + removal_loss_slot + sum_w_d2)
    if metric == "cosine":
        eps_h = eps_h + (2 * d_dim_eff + 4) * W_slot * eps_mach

    eps_anc = eps_scale * np.maximum(1.0, np.maximum(rho_pc, 2.0 * R_slot))
    if p == 1:
        lb_anc = h_arr - W_slot * (rho_pc + eps_anc) - eps_h
    else:
        lb_anc = (
            h_arr
            - 2.0 * rho_pc * sigma_arr
            - 2.0 * (sigma_arr + W_slot * (rho_pc + eps_anc)) * eps_anc
            - W_slot * (eps_anc * eps_anc)
            - eps_h
        )

    h_best_lb = np.maximum(h_lb_slot, np.max(lb_anc, axis=1))
    lb_tight = np.maximum(lb_slot, g_other_lb + h_best_lb)
    surv_mask = lb_tight < tau_eff
    return surv_mask, lb_tight, anchor_h_cache_by_orig, n_evals


def trishell_l2_gemm_epilogue_accum(
    D_tile: np.ndarray,
    cl_w: np.ndarray,
    cl_d1: np.ndarray,
    cl_d2: np.ndarray,
    is_own: np.ndarray,
    need_g: np.ndarray,
    g_out: np.ndarray,
    h_out: np.ndarray,
    use_numba: bool = True,
) -> None:
    """Accumulate `g_j` and/or `h_j` deltas directly from a `float64` L2 GEMM tile."""
    if D_tile.shape[0] == 0 or D_tile.shape[1] == 0:
        return
    if use_numba and _HAS_NUMBA:
        _trishell_l2_gemm_epilogue_numba(
            D_tile, cl_w, cl_d1, cl_d2, is_own, need_g, g_out, h_out
        )
        return
    for col in range(D_tile.shape[1]):
        d_col = D_tile[:, col]
        if need_g[col]:
            lt1 = d_col < cl_d1
            if np.any(lt1):
                g_out[col] += float(np.dot(cl_w[lt1], d_col[lt1] - cl_d1[lt1]))
        if is_own[col]:
            h_out[col] += float(np.dot(cl_w, np.minimum(d_col, cl_d2) - cl_d1))


def trishell_cosine_gemm_epilogue_accum(
    G_dot: np.ndarray,
    z_r: np.ndarray,
    z_c: np.ndarray,
    pts_orig: np.ndarray,
    cands_orig: np.ndarray,
    same_space: bool,
    cl_w: np.ndarray,
    cl_d1: np.ndarray,
    cl_d2: np.ndarray,
    is_own: np.ndarray,
    need_g: np.ndarray,
    g_out: np.ndarray,
    h_out: np.ndarray,
    use_numba: bool = True,
) -> None:
    """Accumulate `g_j` and/or `h_j` deltas directly from `U64` cosine dot-product tile."""
    if G_dot.shape[0] == 0 or G_dot.shape[1] == 0:
        return
    if use_numba and _HAS_NUMBA:
        _trishell_cosine_gemm_epilogue_numba(
            G_dot,
            z_r,
            z_c,
            pts_orig,
            cands_orig,
            bool(same_space),
            cl_w,
            cl_d1,
            cl_d2,
            is_own,
            need_g,
            g_out,
            h_out,
        )
        return
    D_cos = np.clip(1.0 - np.clip(G_dot, -1.0, 1.0), 0.0, 2.0)
    any_z = z_r[:, None] | z_c[None, :]
    if np.any(any_z):
        D_cos = np.where(any_z, np.where(z_r[:, None] & z_c[None, :], 0.0, 1.0), D_cos)
    if same_space:
        D_cos[pts_orig[:, None] == cands_orig[None, :]] = 0.0
    for col in range(D_cos.shape[1]):
        d_col = D_cos[:, col]
        if need_g[col]:
            lt1 = d_col < cl_d1
            if np.any(lt1):
                g_out[col] += float(np.dot(cl_w[lt1], d_col[lt1] - cl_d1[lt1]))
        if is_own[col]:
            h_out[col] += float(np.dot(cl_w, np.minimum(d_col, cl_d2) - cl_d1))


def trishell_eval_owner_batch(
    slot: int,
    b_cands: np.ndarray,
    r_mat: np.ndarray,
    removal_loss_slot: float,
    eps_scale: float,
    shells: dict[str, np.ndarray],
    cand_orig_idx: np.ndarray,
    *,
    D_T: Optional[np.ndarray] = None,
    X_cli: Optional[np.ndarray] = None,
    X_cand: Optional[np.ndarray] = None,
    z_cli: Optional[np.ndarray] = None,
    z_cand: Optional[np.ndarray] = None,
    metric: str = "euclidean",
    same_space: bool = True,
    use_numba: bool = True,
) -> tuple[np.ndarray, int]:
    """Evaluate exact owner contribution `h_slot(c)` for candidate IDs `b_cands`."""
    _ = removal_loss_slot
    m_b = len(b_cands)
    h_vals = np.zeros(m_b, dtype=np.float64)
    if m_b == 0 or shells["cl_start"][slot] >= shells["cl_end"][slot]:
        return h_vals, 0

    cl_orig_idx = shells["cl_orig_idx"]
    cl_w = shells["cl_w"]
    cl_d1 = shells["cl_d1"]
    cl_d2 = shells["cl_d2"]
    cl_rho1 = shells["cl_rho1"]
    cl_rho2 = shells["cl_rho2"]
    cl_sh_start = shells["cl_sh_start"]
    cl_sh_end = shells["cl_sh_end"]
    cl_rho_max = shells["cl_rho_max"]
    cl_rho2_max = shells["cl_rho2_max"]
    cl_rem_loss = shells["cl_rem_loss"]
    sh_pt_start = shells["sh_pt_start"]
    sh_pt_end = shells["sh_pt_end"]
    sh_rho_max = shells["sh_rho_max"]
    sh_rho2_max = shells["sh_rho2_max"]
    sh_rem_loss = shells["sh_rem_loss"]

    tot_eval = 0
    z_cli_arr = np.empty(0, dtype=bool) if z_cli is None else z_cli
    z_cand_arr = np.empty(0, dtype=bool) if z_cand is None else z_cand
    m_code = _METRIC_CODES.get(metric, 2)

    for idx in range(m_b):
        c_idx = int(b_cands[idx])
        cand_orig = int(cand_orig_idx[c_idx])
        r_slot = float(r_mat[c_idx, slot])
        eps_own_c = eps_scale * max(1.0, r_slot, float(cl_rho_max[slot]), float(cl_rho2_max[slot]))
        if r_slot >= float(cl_rho_max[slot]) + float(cl_rho2_max[slot]) + eps_own_c:
            h_vals[idx] = float(cl_rem_loss[slot])
            continue
        h_val = 0.0
        for sh in range(int(cl_sh_start[slot]), int(cl_sh_end[slot])):
            eps_sh = eps_scale * max(1.0, r_slot, float(sh_rho_max[sh]), float(sh_rho2_max[sh]))
            if r_slot >= float(sh_rho_max[sh]) + float(sh_rho2_max[sh]) + eps_sh:
                h_val += float(sh_rem_loss[sh])
                continue
            pt_s, pt_e = int(sh_pt_start[sh]), int(sh_pt_end[sh])
            if pt_e <= pt_s:
                continue
            if use_numba and _HAS_NUMBA:
                if D_T is not None:
                    d_h, ev_h = _trishell_eval_range_par_precomputed_numba(
                        D_T,
                        cand_orig,
                        pt_s,
                        pt_e,
                        True,
                        r_slot,
                        eps_sh,
                        cl_orig_idx,
                        cl_w,
                        cl_d2,
                        cl_d1,
                        cl_rho1,
                        cl_rho2,
                    )
                else:
                    assert X_cli is not None and X_cand is not None
                    d_h, ev_h = _trishell_eval_range_par_features_numba(
                        X_cli,
                        X_cand,
                        z_cli_arr,
                        z_cand_arr,
                        m_code,
                        bool(same_space),
                        cand_orig,
                        pt_s,
                        pt_e,
                        True,
                        r_slot,
                        eps_sh,
                        cl_orig_idx,
                        cl_w,
                        cl_d2,
                        cl_d1,
                        cl_rho1,
                        cl_rho2,
                    )
                h_val += d_h
                tot_eval += ev_h
            else:
                act = (cl_rho1[pt_s:pt_e] + cl_rho2[pt_s:pt_e]) > (r_slot - eps_sh)
                if not np.all(act):
                    skip_arr = np.arange(pt_s, pt_e, dtype=np.int64)[~act]
                    h_val += float(
                        np.sum(cl_w[skip_arr] * (cl_d2[skip_arr] - cl_d1[skip_arr]), dtype=np.float64)
                    )
                if np.any(act):
                    pos_arr = np.arange(pt_s, pt_e, dtype=np.int64)[act]
                    pts_orig = cl_orig_idx[pos_arr]
                    if D_T is not None:
                        d_oc = D_T[cand_orig, pts_orig]
                    elif metric == "cosine":
                        assert X_cli is not None and X_cand is not None and z_cli is not None and z_cand is not None
                        d_oc = cosine_pairwise_numpy(
                            X_cli[pts_orig], z_cli[pts_orig], X_cand[cand_orig : cand_orig + 1], z_cand[cand_orig : cand_orig + 1]
                        ).ravel()
                        if same_space:
                            d_oc[pts_orig == cand_orig] = 0.0
                    else:
                        assert X_cli is not None and X_cand is not None
                        d_oc = simd_pairwise_distances(
                            X_cli[pts_orig], X_cand[cand_orig : cand_orig + 1], metric=metric, dtype=np.float64, use_numba=False
                        ).ravel()
                        if same_space:
                            d_oc[pts_orig == cand_orig] = 0.0
                    tot_eval += len(pos_arr)
                    h_val += float(
                        np.sum(
                            cl_w[pos_arr] * (np.minimum(d_oc, cl_d2[pos_arr]) - cl_d1[pos_arr]),
                            dtype=np.float64,
                        )
                    )
        h_vals[idx] = h_val
    return h_vals, tot_eval


def trishell_eval_nonowner_cluster(
    j: int,
    cands_j: np.ndarray,
    r_mat: np.ndarray,
    eps_scale: float,
    shells: dict[str, np.ndarray],
    g_cache: np.ndarray,
    g_state: np.ndarray,
    cand_orig_idx: np.ndarray,
    *,
    D_T: Optional[np.ndarray] = None,
    X_cli: Optional[np.ndarray] = None,
    X_cand: Optional[np.ndarray] = None,
    z_cli: Optional[np.ndarray] = None,
    z_cand: Optional[np.ndarray] = None,
    metric: str = "euclidean",
    same_space: bool = True,
    use_numba: bool = True,
) -> int:
    """Evaluate exact non-owner `g_j(c)` for uncached `c in cands_j` via SIMD/precomputed range."""
    if len(cands_j) == 0:
        return 0
    cl_orig_idx = shells["cl_orig_idx"]
    cl_w = shells["cl_w"]
    cl_d1 = shells["cl_d1"]
    cl_rho1 = shells["cl_rho1"]
    cl_rho2 = shells["cl_rho2"]
    s_j = int(shells["cl_start"][j])
    e_j = int(shells["cl_end"][j])
    r_max_j = float(shells["cl_rho_max"][j])
    tot_eval = 0
    z_cli_arr = np.empty(0, dtype=bool) if z_cli is None else z_cli
    z_cand_arr = np.empty(0, dtype=bool) if z_cand is None else z_cand
    m_code = _METRIC_CODES.get(metric, 2)

    for c_val in cands_j:
        c_idx = int(c_val)
        if g_state[j, c_idx] == 1:
            continue
        r_j = float(r_mat[c_idx, j])
        eps_j = eps_scale * max(1.0, r_j, r_max_j)
        lo = s_j + int(np.searchsorted(cl_rho1[s_j:e_j], 0.5 * (r_j - eps_j), side="right"))
        if lo < e_j:
            cand_orig = int(cand_orig_idx[c_idx])
            if use_numba and _HAS_NUMBA:
                if D_T is not None:
                    g_j, ev_j = _trishell_eval_range_par_precomputed_numba(
                        D_T,
                        cand_orig,
                        lo,
                        e_j,
                        False,
                        r_j,
                        eps_j,
                        cl_orig_idx,
                        cl_w,
                        cl_d1,
                        cl_d1,
                        cl_rho1,
                        cl_rho2,
                    )
                else:
                    assert X_cli is not None and X_cand is not None
                    g_j, ev_j = _trishell_eval_range_par_features_numba(
                        X_cli,
                        X_cand,
                        z_cli_arr,
                        z_cand_arr,
                        m_code,
                        bool(same_space),
                        cand_orig,
                        lo,
                        e_j,
                        False,
                        r_j,
                        eps_j,
                        cl_orig_idx,
                        cl_w,
                        cl_d1,
                        cl_d1,
                        cl_rho1,
                        cl_rho2,
                    )
                tot_eval += ev_j
            else:
                pts_orig = cl_orig_idx[lo:e_j]
                if D_T is not None:
                    d_oc = D_T[cand_orig, pts_orig]
                elif metric == "cosine":
                    assert X_cli is not None and X_cand is not None and z_cli is not None and z_cand is not None
                    d_oc = cosine_pairwise_numpy(
                        X_cli[pts_orig], z_cli[pts_orig], X_cand[cand_orig : cand_orig + 1], z_cand[cand_orig : cand_orig + 1]
                    ).ravel()
                    if same_space:
                        d_oc[pts_orig == cand_orig] = 0.0
                else:
                    assert X_cli is not None and X_cand is not None
                    d_oc = simd_pairwise_distances(
                        X_cli[pts_orig], X_cand[cand_orig : cand_orig + 1], metric=metric, dtype=np.float64, use_numba=False
                    ).ravel()
                    if same_space:
                        d_oc[pts_orig == cand_orig] = 0.0
                tot_eval += e_j - lo
                d1_s = cl_d1[lo:e_j]
                lt = d_oc < d1_s
                g_j = float(np.sum(cl_w[lo:e_j][lt] * (d_oc[lt] - d1_s[lt]), dtype=np.float64)) if np.any(lt) else 0.0
        else:
            g_j = 0.0
        g_cache[j, c_idx] = g_j
        g_state[j, c_idx] = 1
    return tot_eval


__all__ = [
    "_HAS_NUMBA",
    "_METRIC_CODES",
    "_prepare_cosine_unit",
    "l1_pairwise_numba",
    "linf_pairwise_numba",
    "l2_direct_pairwise_numba",
    "l1_pairwise_numpy",
    "linf_pairwise_numpy",
    "l2_direct_pairwise_numpy",
    "cosine_pairwise_numba",
    "cosine_pairwise_numpy",
    "cosine_rho_pairwise_numba",
    "cosine_rho_pairwise_numpy",
    "cosine_half_chord_pairwise",
    "cosine_gemm_epilogue_tile",
    "cosine_gemm_epilogue_swap",
    "accumulate_fastpam_tile_numba",
    "accumulate_fastpam_tile_numpy",
    "accumulate_fastpam_tile",
    "accumulate_fastpam_tile_direct_numba",
    "accumulate_fastpam_tile_direct_numpy",
    "accumulate_fastpam_tile_direct",
    "accumulate_fastpam_precomputed",
    "accumulate_fastpam_precomputed_direct",
    "classic_pam_swap_deltas",
    "build_init_gains_precomputed",
    "build_init_gains_block",
    "select_max_gain_sequential",
    "bandit_accumulate_tile",
    "bandit_eb_prune",
    "select_best_swap_sequential",
    "simd_pairwise_distances",
    "fused_simd_nearest_two",
    "fused_simd_swap_deltas",
    "fused_simd_1medoid_costs",
    "fused_simd_lagrangian_costs",
    "exact_1medoid_small",
    "trimed_prune_step",
    "batched_1medoid_small",
    "trishell_pack_shells",
    "trishell_compute_lb",
    "trishell_eval_slot_batch",
    "trishell_pack_shells_16k",
    "trishell_repack_dirty_shells",
    "trishell_compute_lb_split",
    "trishell_aggregate_lb_batch",
    "trishell_est_init_evals",
    "trishell_incremental_swap_arrays",
    "trishell_eval_minibatch_fused",
    "trishell_anchor_prune_slot",
    "trishell_l2_gemm_epilogue_accum",
    "trishell_cosine_gemm_epilogue_accum",
    "trishell_eval_owner_batch",
    "trishell_eval_nonowner_cluster",
    "build_init_precomputed_numba",
    "d1_seeding_precomputed_numba",
    "faster_pam_precomputed_numba",
    "batched_faster_pam_precomputed_numba",
    "l2_direct_pairwise_seq_numba",
]
