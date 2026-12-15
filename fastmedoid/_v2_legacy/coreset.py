# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Boosted D^p seeding, Theorem 6 sensitivity coreset, and Bipartite PAM (DualBridge-Medoids)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Union

import numpy as np
import psutil

try:
    import numba as nb
except ImportError:  # pragma: no cover
    nb = None

from fastmedoid._v2_legacy.backends import simd_kernels
from fastmedoid._v2_legacy.backends.gemm_tiled import GpuTileContext
from fastmedoid._v2_legacy.exact import _compute_removal_losses, batched_faster_pam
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


@dataclass
class CoresetResult:
    """Sensitivity coreset and Theorem 6 certificate metadata."""

    indices: np.ndarray
    weights: np.ndarray
    raw_weights: np.ndarray
    r_w: float
    epsilon: float
    epsilon_eff: float
    delta: float
    p_exponent: int
    n_trials: int
    alpha: float
    total_sensitivity: float
    seed_centers: np.ndarray
    seed_cost: float
    is_exact: bool
    is_certified_coreset: bool = False
    m_bernstein: Optional[int] = None


def _has_numba() -> bool:
    return bool(simd_kernels._HAS_NUMBA and nb is not None)


_METRIC_CODES = simd_kernels._METRIC_CODES


if nb is not None:

    @nb.njit(fastmath=False, cache=True)
    def _pair_dist_rho_f64(
        X: np.ndarray,
        U64: np.ndarray,
        z_mask: np.ndarray,
        o: int,
        c: int,
        metric_code: int,
    ) -> tuple[float, float]:
        if o == c:
            return 0.0, 0.0
        if metric_code == 4:
            if z_mask[o] or z_mask[c]:
                if z_mask[o] and z_mask[c]:
                    return 0.0, 0.0
                return 1.0, 1.0
            d = U64.shape[1]
            acc = 0.0
            for u in range(d):
                diff = U64[o, u] - U64[c, u]
                acc += diff * diff
            rho = math.sqrt(0.5 * acc)
            d_val = rho * rho
            if d_val <= 1e-14:
                return 0.0, 0.0
            return d_val, rho
        d = X.shape[1]
        if metric_code == 0:
            acc = 0.0
            for u in range(d):
                acc += abs(np.float64(X[o, u]) - np.float64(X[c, u]))
            return acc, acc
        if metric_code == 1:
            mx = 0.0
            for u in range(d):
                diff = abs(np.float64(X[o, u]) - np.float64(X[c, u]))
                if diff > mx:
                    mx = diff
            return mx, mx
        acc = 0.0
        for u in range(d):
            diff = np.float64(X[o, u]) - np.float64(X[c, u])
            acc += diff * diff
        if metric_code == 3:
            return acc, math.sqrt(acc)
        rho = math.sqrt(acc)
        return rho, rho

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _elkan_dp_init_numba(
        X: np.ndarray,
        U64: np.ndarray,
        z_mask: np.ndarray,
        w: np.ndarray,
        first_idx: int,
        metric_code: int,
        d1: np.ndarray,
        rho1: np.ndarray,
        labels: np.ndarray,
        skip_zero_w: bool,
    ) -> tuple[float, bool]:
        n = w.shape[0]
        n_chunks = min(64, max(1, (n + 4095) // 4096))
        chunk_sz = (n + n_chunks - 1) // n_chunks
        chunk_R = np.zeros(n_chunks, dtype=np.float64)
        chunk_has = np.zeros(n_chunks, dtype=np.bool_)

        for ch in nb.prange(n_chunks):
            o_start = ch * chunk_sz
            o_end = o_start + chunk_sz
            if o_end > n:
                o_end = n
            loc_R = 0.0
            loc_has = False
            for o in range(o_start, o_end):
                labels[o] = 0
                w_o = w[o]
                if skip_zero_w and w_o == 0.0:
                    d1[o] = 0.0
                    rho1[o] = 0.0
                    continue
                d_val, r_val = _pair_dist_rho_f64(X, U64, z_mask, o, first_idx, metric_code)
                d1[o] = d_val
                rho1[o] = r_val
                if w_o > 0.0:
                    loc_has = True
                    if r_val > loc_R:
                        loc_R = r_val
            chunk_R[ch] = loc_R
            chunk_has[ch] = loc_has

        r0 = 0.0
        has0 = False
        for ch in range(n_chunks):
            if chunk_has[ch]:
                has0 = True
                if chunk_R[ch] > r0:
                    r0 = chunk_R[ch]
        return r0, has0

    @nb.njit(fastmath=False, cache=True)
    def _compute_center_rhos_f64_numba(
        X: np.ndarray,
        U64: np.ndarray,
        z_mask: np.ndarray,
        centers: np.ndarray,
        j_step: int,
        metric_code: int,
        r_ell: np.ndarray,
    ) -> None:
        c_j = centers[j_step]
        for ell in range(j_step):
            _, r_val = _pair_dist_rho_f64(X, U64, z_mask, c_j, centers[ell], metric_code)
            r_ell[ell] = r_val

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _elkan_dp_seeding_trial_numba(
        X: np.ndarray,
        U64: np.ndarray,
        z_mask: np.ndarray,
        w: np.ndarray,
        c_j: int,
        j_step: int,
        metric_code: int,
        skip_cluster: np.ndarray,
        half_thr: np.ndarray,
        d1: np.ndarray,
        rho1: np.ndarray,
        labels: np.ndarray,
        chunk_R: np.ndarray,
        chunk_has_pos: np.ndarray,
        skip_zero_w: bool,
    ) -> None:
        n = w.shape[0]
        n_chunks = chunk_R.shape[0]
        chunk_sz = (n + n_chunks - 1) // n_chunks
        n_cl = j_step + 1

        for ch in nb.prange(n_chunks):
            o_start = ch * chunk_sz
            o_end = o_start + chunk_sz
            if o_end > n:
                o_end = n
            loc_R = np.zeros(n_cl, dtype=np.float64)
            loc_has = np.zeros(n_cl, dtype=np.bool_)
            for o in range(o_start, o_end):
                w_o = w[o]
                if skip_zero_w and w_o == 0.0:
                    continue
                w_pos = w_o > 0.0
                lbl = labels[o]
                if o == c_j:
                    d_oc = 0.0
                    rho_oc = 0.0
                elif skip_cluster[lbl] or rho1[o] <= half_thr[lbl]:
                    if w_pos:
                        loc_has[lbl] = True
                        r_cur = rho1[o]
                        if r_cur > loc_R[lbl]:
                            loc_R[lbl] = r_cur
                    continue
                else:
                    d_oc, rho_oc = _pair_dist_rho_f64(X, U64, z_mask, o, c_j, metric_code)
                if d_oc < d1[o]:
                    d1[o] = d_oc
                    rho1[o] = rho_oc
                    labels[o] = j_step
                    lbl = j_step
                if w_pos:
                    loc_has[lbl] = True
                    r_cur = rho1[o]
                    if r_cur > loc_R[lbl]:
                        loc_R[lbl] = r_cur
            for ell in range(n_cl):
                chunk_R[ch, ell] = loc_R[ell]
                chunk_has_pos[ch, ell] = loc_has[ell]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _filter_elkan_active_numba(
        w: np.ndarray,
        labels: np.ndarray,
        rho1: np.ndarray,
        skip_cluster: np.ndarray,
        half_thr: np.ndarray,
        c_j: int,
        skip_zero_w: bool,
        out_mask: np.ndarray,
    ) -> None:
        n = w.shape[0]
        for o in nb.prange(n):
            if skip_zero_w and w[o] == 0.0:
                out_mask[o] = False
            elif o == c_j:
                out_mask[o] = True
            else:
                lbl = labels[o]
                if skip_cluster[lbl] or rho1[o] <= half_thr[lbl]:
                    out_mask[o] = False
                else:
                    out_mask[o] = True

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _reduce_cluster_radii_numba(
        w: np.ndarray,
        labels: np.ndarray,
        rho1: np.ndarray,
        n_cl: int,
        chunk_R: np.ndarray,
        chunk_has_pos: np.ndarray,
    ) -> None:
        n = w.shape[0]
        n_chunks = chunk_R.shape[0]
        chunk_sz = (n + n_chunks - 1) // n_chunks
        for ch in nb.prange(n_chunks):
            o_start = ch * chunk_sz
            o_end = o_start + chunk_sz
            if o_end > n:
                o_end = n
            loc_R = np.zeros(n_cl, dtype=np.float64)
            loc_has = np.zeros(n_cl, dtype=np.bool_)
            for o in range(o_start, o_end):
                if w[o] > 0.0:
                    lbl = labels[o]
                    loc_has[lbl] = True
                    r_cur = rho1[o]
                    if r_cur > loc_R[lbl]:
                        loc_R[lbl] = r_cur
            for ell in range(n_cl):
                chunk_R[ch, ell] = loc_R[ell]
                chunk_has_pos[ch, ell] = loc_has[ell]


def _compute_center_rhos_f64_numpy(
    X: np.ndarray,
    U64: Optional[np.ndarray],
    z_mask: Optional[np.ndarray],
    centers: np.ndarray,
    j_step: int,
    metric: str,
    r_ell: np.ndarray,
) -> None:
    if j_step <= 0:
        return
    c_j = np.array([int(centers[j_step])], dtype=np.int64)
    prev = centers[:j_step]
    if metric == "cosine":
        assert U64 is not None and z_mask is not None
        rhos = simd_kernels.cosine_half_chord_pairwise(
            None,
            None,
            _unit_a=(U64[prev], z_mask[prev]),
            _unit_b=(U64[c_j], z_mask[c_j]),
            use_numba=False,
        )[:, 0]
        rhos[rhos * rhos <= 1e-14] = 0.0
    elif metric == "sqeuclidean":
        dists = simd_kernels.simd_pairwise_distances(
            X[prev], X[c_j], metric="euclidean", dtype=np.float64, use_numba=False
        )[:, 0]
        rhos = dists
    else:
        rhos = simd_kernels.simd_pairwise_distances(
            X[prev], X[c_j], metric=metric, dtype=np.float64, use_numba=False
        )[:, 0]
    rhos[prev == int(centers[j_step])] = 0.0
    r_ell[:j_step] = rhos


def _eval_cosine_f64_subset_to_col(
    U64: np.ndarray,
    z_mask: np.ndarray,
    rows: np.ndarray,
    c_j: int,
    use_nb: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact float64 (d_cos, rho_cos) on `rows` vs `c_j` with <= 1e-14 collinear clamp."""
    m = len(rows)
    if m == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    U_r = np.ascontiguousarray(U64[rows])
    U_c = np.ascontiguousarray(U64[c_j : c_j + 1])
    z_r = z_mask[rows]
    z_c = bool(z_mask[c_j])
    G_dot = (U_r @ U_c.T)[:, 0]
    d_oc = np.clip(1.0 - G_dot, 0.0, 2.0)
    if z_c:
        d_oc = np.where(z_r, 0.0, 1.0)
    elif np.any(z_r):
        d_oc = np.where(z_r, 1.0, d_oc)
    d_oc[rows == c_j] = 0.0

    rho_oc = np.sqrt(d_oc)
    # Recompute small-angle pairs via float64 half-chord to preserve full mantissa
    small_mask = (d_oc <= 1e-4) & (~z_r) & (not z_c) & (rows != c_j)
    if np.any(small_mask):
        s_rows = rows[small_mask]
        rho_small = simd_kernels.cosine_half_chord_pairwise(
            None,
            None,
            _unit_a=(U64[s_rows], z_mask[s_rows]),
            _unit_b=(U_c, z_mask[c_j : c_j + 1]),
            use_numba=use_nb,
        )[:, 0]
        rho_oc[small_mask] = rho_small
        d_oc[small_mask] = rho_small * rho_small

    zero_eq = d_oc <= 1e-14
    if np.any(zero_eq):
        d_oc[zero_eq] = 0.0
        rho_oc[zero_eq] = 0.0
    return d_oc, rho_oc


def _reduce_cluster_radii_numpy(
    w: np.ndarray,
    labels: np.ndarray,
    rho1: np.ndarray,
    n_cl: int,
    R_ell: np.ndarray,
    cl_has_pos: np.ndarray,
) -> None:
    R_ell[:n_cl] = 0.0
    cl_has_pos[:n_cl] = False
    pos = w > 0.0
    if np.any(pos):
        lbl_p = labels[pos]
        np.maximum.at(R_ell, lbl_p, rho1[pos])
        cl_has_pos[lbl_p] = True


def _populate_zero_weight_labels(
    ctx_eval: GpuTileContext,
    centers: np.ndarray,
    w: np.ndarray,
    d1: np.ndarray,
    labels: np.ndarray,
    use_nb: bool,
) -> None:
    zero_idx = np.where(w == 0.0)[0].astype(np.int64, copy=False)
    if len(zero_idx) == 0:
        return
    m_blk = 32768 if ctx_eval.device == "cuda" else 4096
    is_cos = ctx_eval.metric == "cosine"
    U64_eval = getattr(ctx_eval, "U64", None)
    use_f64_cos = is_cos and ctx_eval.device == "cpu" and U64_eval is not None and ctx_eval.zero_mask is not None
    for z0 in range(0, len(zero_idx), m_blk):
        rows = zero_idx[z0 : z0 + m_blk]
        if use_f64_cos:
            assert U64_eval is not None and ctx_eval.zero_mask is not None
            sub = np.empty((len(rows), len(centers)), dtype=np.float64)
            for j, c_id in enumerate(centers):
                d_col, _ = _eval_cosine_f64_subset_to_col(
                    U64_eval, ctx_eval.zero_mask, rows, int(c_id), use_nb
                )
                sub[:, j] = d_col
        else:
            sub = ctx_eval.eval_subset(rows, centers, zero_self=True)
            np.maximum(sub, 0.0, out=sub)
            if is_cos:
                sub[sub <= 1e-14] = 0.0
        best_j = np.argmin(sub, axis=1).astype(np.int64)
        labels[rows] = best_j
        d1[rows] = sub[np.arange(len(rows)), best_j]


def _validate_non_bool_int(val: int, name: str, min_val: int) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_val}, got {type(val).__name__}")
    out = int(val)
    if out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out}")
    return out


def _validate_non_bool_float(
    val: float,
    name: str,
    min_val: Optional[float] = None,
    strict_min: bool = False,
    max_val: Optional[float] = None,
    strict_max: bool = False,
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite float, got {type(val).__name__}")
    out = float(val)
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None:
        if (strict_min and out <= min_val) or (not strict_min and out < min_val):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must satisfy {name} {op} {min_val}, got {out}")
    if max_val is not None:
        if (strict_max and out >= max_val) or (not strict_max and out > max_val):
            op = "<" if strict_max else "<="
            raise ValueError(f"{name} must satisfy {name} {op} {max_val}, got {out}")
    return out


def _resolve_weights(
    weights: Optional[np.ndarray],
    sample_weight: Optional[np.ndarray],
    n: int,
) -> np.ndarray:
    if weights is not None and sample_weight is not None and weights is not sample_weight:
        raise ValueError("Pass only one of 'weights' or 'sample_weight'")
    raw = sample_weight if weights is None else weights
    return validate_weights(raw, n)


def _d1_seeding_with_voronoi_ctx(
    ctx: GpuTileContext,
    k_int: int,
    w: np.ndarray,
    rng_gen: np.random.Generator,
    is_metric: Optional[bool] = None,
    return_zero_weight_labels: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run one weighted D^1/D^2-seeding pass reusing `ctx`, returning `(centers, labels, d1, cost)`."""
    if is_metric is True:
        validate_metric_certification(ctx.metric, True, D=None, spot_check=False)
    allow_elkan = is_metric is not False
    n = ctx.n
    m_blk = 32768 if ctx.device == "cuda" else 4096

    w_sum = float(np.sum(w))
    p0 = w / w_sum
    p0_sum = float(np.sum(p0))
    if p0_sum > 0.0:
        p0 /= p0_sum
    first = int(rng_gen.choice(n, p=p0))

    centers = np.empty(k_int, dtype=np.int64)
    centers[0] = first
    chosen = np.zeros(n, dtype=bool)
    chosen[first] = True

    d1 = np.empty(n, dtype=np.float64)
    labels = np.zeros(n, dtype=np.int64)

    # Path B: CPU Elkan-pruned D^p-seeding in mandated float64 precision
    if allow_elkan and ctx.device == "cpu":
        metric = ctx.metric
        metric_code = _METRIC_CODES[metric]
        p_exp = 2 if metric in ("sqeuclidean", "cosine") else 1
        use_nb = _has_numba()
        use_dense_gemm = ctx.d > 64 and metric in ("euclidean", "sqeuclidean", "cosine")

        ctx_eval = ctx
        if (
            use_dense_gemm
            and metric in ("euclidean", "sqeuclidean")
            and ctx._mode == "l2_gemm"
            and ctx.work_dtype == np.dtype(np.float32)
        ):
            ctx_eval = GpuTileContext(ctx.X_raw, metric=metric, device="cpu", dtype=np.float64)

        U64_eval = getattr(ctx_eval, "U64", None)
        U64 = (
            U64_eval
            if U64_eval is not None
            else np.empty((0, 0), dtype=np.float64)
        )
        z_mask = (
            ctx_eval.zero_mask
            if ctx_eval.zero_mask is not None
            else np.empty(0, dtype=bool)
        )
        X_raw = ctx_eval.X_raw
        has_zero_w = bool(np.any(w == 0.0))
        skip_zero_w = True

        rho1 = np.empty(n, dtype=np.float64)
        R_ell = np.zeros(k_int, dtype=np.float64)
        cl_has_pos = np.zeros(k_int, dtype=bool)

        # Step j = 0
        if use_nb and not use_dense_gemm:
            r0_val, has0 = _elkan_dp_init_numba(
                X_raw, U64, z_mask, w, first, metric_code, d1, rho1, labels, skip_zero_w
            )
            R_ell[0] = r0_val
            cl_has_pos[0] = has0
        else:
            labels.fill(0)
            pos_rows = np.where(w > 0.0)[0].astype(np.int64, copy=False) if has_zero_w else None
            if has_zero_w:
                d1.fill(0.0)
                rho1.fill(0.0)
            if use_dense_gemm:
                if pos_rows is None:
                    col_idx = np.array([first], dtype=np.int64)
                    for r0 in range(0, n, m_blk):
                        r1 = min(n, r0 + m_blk)
                        if metric == "cosine":
                            rows_blk = np.arange(r0, r1, dtype=np.int64)
                            d_col, r_col = _eval_cosine_f64_subset_to_col(
                                U64, z_mask, rows_blk, first, use_nb
                            )
                            d1[r0:r1] = d_col
                            rho1[r0:r1] = r_col
                        else:
                            tile = ctx_eval.eval_tile(r0, r1, col_idx, zero_self=True)[:, 0]
                            np.maximum(tile, 0.0, out=tile)
                            d1[r0:r1] = tile
                            rho1[r0:r1] = np.sqrt(tile) if p_exp == 2 else tile
                else:
                    col_idx = np.array([first], dtype=np.int64)
                    for p0_i in range(0, len(pos_rows), m_blk):
                        rows_blk = pos_rows[p0_i : p0_i + m_blk]
                        if metric == "cosine":
                            d_col, r_col = _eval_cosine_f64_subset_to_col(
                                U64, z_mask, rows_blk, first, use_nb
                            )
                            d1[rows_blk] = d_col
                            rho1[rows_blk] = r_col
                        else:
                            tile = ctx_eval.eval_subset(rows_blk, col_idx, zero_self=True)[:, 0]
                            np.maximum(tile, 0.0, out=tile)
                            d1[rows_blk] = tile
                            rho1[rows_blk] = np.sqrt(tile) if p_exp == 2 else tile
            else:
                target_rows = pos_rows if pos_rows is not None else np.arange(n, dtype=np.int64)
                col_idx = np.array([first], dtype=np.int64)
                for p0_i in range(0, len(target_rows), m_blk):
                    rows_blk = target_rows[p0_i : p0_i + m_blk]
                    if metric == "cosine":
                        d_col, r_col = _eval_cosine_f64_subset_to_col(
                            U64, z_mask, rows_blk, first, False
                        )
                        d1[rows_blk] = d_col
                        rho1[rows_blk] = r_col
                    else:
                        tile = simd_kernels.simd_pairwise_distances(
                            X_raw[rows_blk], X_raw[col_idx], metric=metric, dtype=np.float64, use_numba=False
                        )[:, 0]
                        tile[rows_blk == first] = 0.0
                        np.maximum(tile, 0.0, out=tile)
                        d1[rows_blk] = tile
                        rho1[rows_blk] = np.sqrt(tile) if p_exp == 2 else tile
            _reduce_cluster_radii_numpy(w, labels, rho1, 1, R_ell, cl_has_pos)

        r_ell = np.empty(k_int, dtype=np.float64)
        skip_cluster = np.zeros(k_int, dtype=bool)
        half_thr = np.zeros(k_int, dtype=np.float64)
        n_chunks = min(64, max(1, (n + 4095) // 4096))
        chunk_R = np.empty((n_chunks, k_int), dtype=np.float64)
        chunk_has_pos = np.empty((n_chunks, k_int), dtype=bool)
        act_mask = np.empty(n, dtype=bool) if use_dense_gemm else None
        col_buf = np.empty(1, dtype=np.int64)
        all_zero_pos = False

        for j in range(1, k_int):
            probs_raw = np.where(chosen, 0.0, w * d1)
            tot = float(np.sum(probs_raw))
            if tot > 0.0 and np.isfinite(tot):
                probs = probs_raw / tot
                p_sum = float(np.sum(probs))
                if p_sum > 0.0:
                    probs /= p_sum
                nxt = int(rng_gen.choice(n, p=probs))
            else:
                avail_pos = np.where((~chosen) & (w > 0.0))[0]
                if len(avail_pos) > 0:
                    nxt = int(rng_gen.choice(avail_pos))
                else:
                    avail = np.where(~chosen)[0]
                    nxt = int(rng_gen.choice(avail))
                all_zero_pos = True

            centers[j] = nxt
            chosen[nxt] = True

            if all_zero_pos:
                continue

            if use_nb:
                _compute_center_rhos_f64_numba(X_raw, U64, z_mask, centers, j, metric_code, r_ell)
            else:
                _compute_center_rhos_f64_numpy(
                    X_raw,
                    U64_eval,
                    ctx_eval.zero_mask,
                    centers,
                    j,
                    metric,
                    r_ell,
                )

            r_prev = r_ell[:j]
            eps_vec = 1e-11 * np.maximum(1.0, r_prev)
            skip_cluster[:j] = (~cl_has_pos[:j]) | (r_prev >= 2.0 * R_ell[:j] + eps_vec)
            skip_cluster[j] = True
            half_thr[:j] = 0.5 * (r_prev - eps_vec)
            half_thr[j] = -1.0

            if use_nb and not use_dense_gemm:
                _elkan_dp_seeding_trial_numba(
                    X_raw,
                    U64,
                    z_mask,
                    w,
                    nxt,
                    j,
                    metric_code,
                    skip_cluster[: j + 1],
                    half_thr[: j + 1],
                    d1,
                    rho1,
                    labels,
                    chunk_R[:, : j + 1],
                    chunk_has_pos[:, : j + 1],
                    skip_zero_w,
                )
                for ell in range(j + 1):
                    has_e = bool(np.any(chunk_has_pos[:, ell]))
                    cl_has_pos[ell] = has_e
                    R_ell[ell] = float(np.max(chunk_R[:, ell])) if has_e else 0.0
            elif use_dense_gemm:
                assert act_mask is not None
                if use_nb:
                    _filter_elkan_active_numba(
                        w,
                        labels,
                        rho1,
                        skip_cluster[: j + 1],
                        half_thr[: j + 1],
                        nxt,
                        skip_zero_w,
                        act_mask,
                    )
                else:
                    lbl_view = labels
                    act_mask[:] = ~(skip_cluster[lbl_view] | (rho1 <= half_thr[lbl_view]))
                    if skip_zero_w and has_zero_w:
                        act_mask &= w > 0.0
                    if not (skip_zero_w and w[nxt] == 0.0):
                        act_mask[nxt] = True

                active_rows = np.where(act_mask)[0].astype(np.int64, copy=False)
                col_buf[0] = nxt
                for a0 in range(0, len(active_rows), m_blk):
                    act_blk = active_rows[a0 : a0 + m_blk]
                    if metric == "cosine":
                        d_oc, r_oc = _eval_cosine_f64_subset_to_col(
                            U64, z_mask, act_blk, nxt, use_nb
                        )
                    else:
                        d_oc = ctx_eval.eval_subset(act_blk, col_buf, zero_self=False)[:, 0]
                        np.maximum(d_oc, 0.0, out=d_oc)
                        if nxt >= act_blk[0] and nxt <= act_blk[-1]:
                            d_oc[act_blk == nxt] = 0.0
                        r_oc = np.sqrt(d_oc) if p_exp == 2 else d_oc
                    cur_blk = d1[act_blk]
                    imp = d_oc < cur_blk
                    if np.any(imp):
                        imp_rows = act_blk[imp]
                        d1[imp_rows] = d_oc[imp]
                        rho1[imp_rows] = r_oc[imp]
                        labels[imp_rows] = j

                if use_nb:
                    _reduce_cluster_radii_numba(
                        w,
                        labels,
                        rho1,
                        j + 1,
                        chunk_R[:, : j + 1],
                        chunk_has_pos[:, : j + 1],
                    )
                    for ell in range(j + 1):
                        has_e = bool(np.any(chunk_has_pos[:, ell]))
                        cl_has_pos[ell] = has_e
                        R_ell[ell] = float(np.max(chunk_R[:, ell])) if has_e else 0.0
                else:
                    _reduce_cluster_radii_numpy(w, labels, rho1, j + 1, R_ell, cl_has_pos)
            else:
                # Pure-NumPy Elkan fallback (d <= 64 or manhattan/chebyshev with numba disabled)
                lbl_view = labels
                act_mask_np = ~(skip_cluster[lbl_view] | (rho1 <= half_thr[lbl_view]))
                if skip_zero_w and has_zero_w:
                    act_mask_np &= w > 0.0
                if not (skip_zero_w and w[nxt] == 0.0):
                    act_mask_np[nxt] = True
                active_rows = np.where(act_mask_np)[0].astype(np.int64, copy=False)
                col_buf[0] = nxt
                for a0 in range(0, len(active_rows), m_blk):
                    act_blk = active_rows[a0 : a0 + m_blk]
                    if metric == "cosine":
                        d_oc, r_oc = _eval_cosine_f64_subset_to_col(
                            U64, z_mask, act_blk, nxt, False
                        )
                    else:
                        d_oc = simd_kernels.simd_pairwise_distances(
                            X_raw[act_blk],
                            X_raw[col_buf],
                            metric=metric,
                            dtype=np.float64,
                            use_numba=False,
                        )[:, 0]
                        d_oc[act_blk == nxt] = 0.0
                        np.maximum(d_oc, 0.0, out=d_oc)
                        r_oc = np.sqrt(d_oc) if p_exp == 2 else d_oc
                    cur_blk = d1[act_blk]
                    imp = d_oc < cur_blk
                    if np.any(imp):
                        imp_rows = act_blk[imp]
                        d1[imp_rows] = d_oc[imp]
                        rho1[imp_rows] = r_oc[imp]
                        labels[imp_rows] = j
                _reduce_cluster_radii_numpy(w, labels, rho1, j + 1, R_ell, cl_has_pos)

        if return_zero_weight_labels and has_zero_w:
            _populate_zero_weight_labels(ctx_eval, centers, w, d1, labels, use_nb)

        cost_a = float(np.dot(w, d1))
        return centers, labels, d1, cost_a

    # Unpruned fallback path (CUDA or is_metric=False / A3)
    is_cos = ctx.metric == "cosine"
    ctx_eval = ctx
    if (
        allow_elkan
        and ctx.device == "cuda"
        and ctx.work_dtype == np.dtype(np.float32)
        and (is_cos or (ctx.d > 64 and ctx.metric in ("euclidean", "sqeuclidean")))
    ):
        ctx_eval = GpuTileContext(ctx.X_raw, metric=ctx.metric, device="cuda", dtype=np.float64)
    col_idx = np.empty(1, dtype=np.int64)
    col_idx[0] = first
    for r0 in range(0, n, m_blk):
        r1 = min(n, r0 + m_blk)
        tile = ctx_eval.eval_tile(r0, r1, col_idx, zero_self=True)[:, 0]
        np.maximum(tile, 0.0, out=tile)
        if is_cos:
            tile[tile <= 1e-14] = 0.0
        d1[r0:r1] = tile

    all_zero_pos_unpruned = False
    for j in range(1, k_int):
        probs_raw = np.where(chosen, 0.0, w * d1)
        tot = float(np.sum(probs_raw))
        if tot > 0.0 and np.isfinite(tot):
            probs = probs_raw / tot
            p_sum = float(np.sum(probs))
            if p_sum > 0.0:
                probs /= p_sum
            nxt = int(rng_gen.choice(n, p=probs))
        else:
            avail_pos = np.where((~chosen) & (w > 0.0))[0]
            if len(avail_pos) > 0:
                nxt = int(rng_gen.choice(avail_pos))
            else:
                avail = np.where(~chosen)[0]
                nxt = int(rng_gen.choice(avail))
            all_zero_pos_unpruned = True

        centers[j] = nxt
        chosen[nxt] = True
        if all_zero_pos_unpruned and not return_zero_weight_labels:
            continue
        col_idx[0] = nxt
        for r0 in range(0, n, m_blk):
            r1 = min(n, r0 + m_blk)
            tile = ctx_eval.eval_tile(r0, r1, col_idx, zero_self=True)[:, 0]
            np.maximum(tile, 0.0, out=tile)
            if is_cos:
                tile[tile <= 1e-14] = 0.0
            cur = d1[r0:r1]
            improve = tile < cur
            if np.any(improve):
                cur[improve] = tile[improve]
                labels[r0:r1][improve] = j

    cost_a = float(np.dot(w, d1))
    return centers, labels, d1, cost_a


def _two_stage_importance_dp_seeding_ctx(
    ctx: GpuTileContext,
    k_int: int,
    w: np.ndarray,
    rng_gen: np.random.Generator,
    delta_f: float = 0.05,
    eps_0: float = 0.1,
    n_sub: Optional[int] = None,
    is_metric: Optional[bool] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Opt-in Path A (Theorem 13.2): 1-center residual importance subsampling + Elkan D^p + 1 exact pass."""
    if is_metric is False:
        raise ValueError(
            "Two-stage importance D^p seeding requires certified metric/pseudometric (A1/A2); is_metric=False is forbidden"
        )
    if is_metric is True:
        validate_metric_certification(ctx.metric, True, D=None, spot_check=False)

    n = ctx.n
    if k_int == n:
        centers = np.arange(n, dtype=np.int64)
        return centers, centers.copy(), np.zeros(n, dtype=np.float64), 0.0

    w_tot = float(np.sum(w))
    p0 = w / w_tot
    p0_sum = float(np.sum(p0))
    if p0_sum > 0.0:
        p0 /= p0_sum
    a_1 = int(rng_gen.choice(n, p=p0))

    # One O(n c_d) pass for C_1 = Cost(X, {a_1})
    m_blk = 32768 if ctx.device == "cuda" else 4096
    is_cos = ctx.metric == "cosine"
    use_nb = _has_numba()
    ctx_eval = ctx
    if (
        ctx.work_dtype == np.dtype(np.float32)
        and (
            (ctx.device == "cuda" and is_cos)
            or (ctx.d > 64 and ctx.metric in ("euclidean", "sqeuclidean"))
        )
    ):
        ctx_eval = GpuTileContext(ctx.X_raw, metric=ctx.metric, device=ctx.device, dtype=np.float64)

    d_a1 = np.empty(n, dtype=np.float64)
    col_a1 = np.array([a_1], dtype=np.int64)
    U64_eval = getattr(ctx_eval, "U64", None)
    use_f64_cos = is_cos and ctx_eval.device == "cpu" and U64_eval is not None and ctx_eval.zero_mask is not None
    for r0 in range(0, n, m_blk):
        r1 = min(n, r0 + m_blk)
        if use_f64_cos:
            assert U64_eval is not None and ctx_eval.zero_mask is not None
            d_col, _ = _eval_cosine_f64_subset_to_col(
                U64_eval, ctx_eval.zero_mask, np.arange(r0, r1, dtype=np.int64), a_1, use_nb
            )
            d_a1[r0:r1] = d_col
        else:
            tile = ctx_eval.eval_tile(r0, r1, col_a1, zero_self=True)[:, 0]
            np.maximum(tile, 0.0, out=tile)
            if is_cos:
                tile[tile <= 1e-14] = 0.0
            d_a1[r0:r1] = tile

    c1_cost = float(np.dot(w, d_a1))
    if c1_cost <= 0.0 or not np.isfinite(c1_cost):
        centers = np.empty(k_int, dtype=np.int64)
        centers[0] = a_1
        chosen = np.zeros(n, dtype=bool)
        chosen[a_1] = True
        for j in range(1, k_int):
            avail_pos = np.where((~chosen) & (w > 0.0))[0]
            nxt = int(avail_pos[0]) if len(avail_pos) > 0 else int(np.where(~chosen)[0][0])
            centers[j] = nxt
            chosen[nxt] = True
        return centers, np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.float64), 0.0

    # Mixture importance distribution q_x = 0.5 * w_x/W_tot + 0.5 * w_x d(x, a_1)/C_1
    q = 0.5 * p0 + 0.5 * (w * d_a1 / c1_cost)
    q_sum = float(np.sum(q))
    if q_sum > 0.0:
        q /= q_sum

    if n_sub is None:
        b_p = 12.0 if ctx.metric in ("sqeuclidean", "cosine") else 4.0
        n_sub_val = int(
            math.ceil(
                (2.0 * b_p * (1.0 + eps_0 / 3.0) / (eps_0 ** 2))
                * (k_int * math.log(max(n, 2)) + math.log(8.0 / delta_f))
            )
        )
        n_sub_val = min(n, max(k_int, n_sub_val))
    else:
        n_sub_val = min(n, max(k_int, int(n_sub)))

    draws = rng_gen.choice(n, size=n_sub_val, replace=True, p=q)
    w_draws = np.where(
        w[draws] > 0.0, w[draws] / (float(n_sub_val) * np.maximum(q[draws], 1e-300)), 0.0
    )
    S0_idx, inv = np.unique(draws, return_inverse=True)
    S0_idx = S0_idx.astype(np.int64, copy=False)
    w_S0 = np.bincount(inv, weights=w_draws, minlength=len(S0_idx)).astype(np.float64, copy=False)

    if len(S0_idx) < k_int:
        used = np.zeros(n, dtype=bool)
        used[S0_idx] = True
        need = k_int - len(S0_idx)
        pos_rem = np.where((~used) & (w > 0.0))[0]
        if len(pos_rem) >= need:
            pad = pos_rem[:need]
        else:
            rem = np.where(~used)[0][:need]
            pad = rem
        S0_idx = np.concatenate([S0_idx, pad.astype(np.int64, copy=False)])
        w_S0 = np.concatenate([w_S0, np.zeros(len(pad), dtype=np.float64)])
        ord_s = np.argsort(S0_idx, kind="mergesort")
        S0_idx = S0_idx[ord_s]
        w_S0 = w_S0[ord_s]

    sub_dtype = (
        np.dtype(np.float64)
        if (
            ctx.X_raw.dtype != np.dtype(np.float64)
            and (ctx.metric == "cosine" or (ctx.d > 64 and ctx.metric in ("euclidean", "sqeuclidean")))
        )
        else None
    )
    sub_ctx = GpuTileContext(ctx.X_raw[S0_idx], metric=ctx.metric, device=ctx.device, dtype=sub_dtype)
    r_trials = max(1, int(math.ceil(math.log2(4.0 / delta_f))))
    best_local: Optional[np.ndarray] = None
    best_sub_cost = np.inf
    for _ in range(r_trials):
        c_loc, _, _, cost_loc = _d1_seeding_with_voronoi_ctx(
            sub_ctx,
            k_int,
            w_S0,
            rng_gen,
            is_metric=is_metric,
            return_zero_weight_labels=False,
        )
        if best_local is None or cost_loc < best_sub_cost:
            best_sub_cost = cost_loc
            best_local = c_loc
        if best_sub_cost <= 0.0:
            break
    assert best_local is not None
    A_star = S0_idx[best_local].astype(np.int64, copy=False)

    # One exact O(n k c_d) assignment pass on (X, A_star)
    labels_out = np.empty(n, dtype=np.int64)
    d1_out = np.empty(n, dtype=np.float64)
    for r0 in range(0, n, m_blk):
        r1 = min(n, r0 + m_blk)
        rows = np.arange(r0, r1, dtype=np.int64)
        if use_f64_cos:
            assert U64_eval is not None and ctx_eval.zero_mask is not None
            sub = np.empty((r1 - r0, k_int), dtype=np.float64)
            for j, c_id in enumerate(A_star):
                d_col, _ = _eval_cosine_f64_subset_to_col(
                    U64_eval, ctx_eval.zero_mask, rows, int(c_id), use_nb
                )
                sub[:, j] = d_col
        else:
            sub = ctx_eval.eval_tile(r0, r1, A_star, zero_self=True)
            np.maximum(sub, 0.0, out=sub)
            if is_cos:
                sub[sub <= 1e-14] = 0.0
        best_j = np.argmin(sub, axis=1).astype(np.int64)
        labels_out[r0:r1] = best_j
        d1_out[r0:r1] = sub[np.arange(r1 - r0), best_j]

    return A_star, labels_out, d1_out, float(np.dot(w, d1_out))


def _d1_seeding_with_voronoi(
    X_arr: np.ndarray,
    k_int: int,
    metric: str,
    w: np.ndarray,
    rng_gen: np.random.Generator,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    return_zero_weight_labels: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run weighted D^1 (or D^2 for sqeuclidean/cosine) seeding and return `(centers, labels, d1)`."""
    if is_metric is True:
        validate_metric_certification(metric, True, D=None, spot_check=False)
    allow_elkan = is_metric is not False
    ctx_dtype = (
        np.dtype(np.float64)
        if (
            allow_elkan
            and X_arr.dtype != np.dtype(np.float64)
            and (metric == "cosine" or (X_arr.shape[1] > 64 and metric in ("euclidean", "sqeuclidean")))
        )
        else None
    )
    ctx = GpuTileContext(X_arr, metric=metric, device=device, dtype=ctx_dtype)
    centers, labels, d1, _ = _d1_seeding_with_voronoi_ctx(
        ctx,
        k_int,
        w,
        rng_gen,
        is_metric=is_metric,
        return_zero_weight_labels=return_zero_weight_labels,
    )
    return centers, labels, d1


def d1_seeding(
    X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    weights: Optional[np.ndarray] = None,
    rng: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
    delta: float = 0.05,
    n_trials: Optional[int] = None,
    is_metric: Optional[bool] = None,
) -> np.ndarray:
    """Boosted weighted D^1/D^2-seeding (Theorem 6.1) via tiled evaluations.

    Returns an `int64` array of `k` unique center indices in `[0, n)`.
    """
    if not isinstance(metric, str) or metric not in FEATURE_METRICS:
        raise ValueError(
            f"d1_seeding supports feature metrics {FEATURE_METRICS}, got {metric!r}"
        )
    if is_metric is True:
        validate_metric_certification(metric, True, D=None, spot_check=False)
    X_arr = validate_features(X, name="X", dtype=None)
    n = X_arr.shape[0]
    k_int = validate_k(k, n)
    w = _resolve_weights(weights, sample_weight, n)
    rng_gen = validate_rng(rng)
    delta_f = _validate_non_bool_float(
        delta, "delta", min_val=0.0, strict_min=True, max_val=1.0, strict_max=True
    )
    r_trials = (
        _validate_non_bool_int(n_trials, "n_trials", 1)
        if n_trials is not None
        else max(1, int(math.ceil(math.log2(2.0 / delta_f))))
    )

    if k_int == n:
        return np.arange(n, dtype=np.int64)

    allow_elkan = is_metric is not False
    ctx_dtype = (
        np.dtype(np.float64)
        if (
            allow_elkan
            and X_arr.dtype != np.dtype(np.float64)
            and (metric == "cosine" or (X_arr.shape[1] > 64 and metric in ("euclidean", "sqeuclidean")))
        )
        else None
    )
    ctx = GpuTileContext(X_arr, metric=metric, device=device, dtype=ctx_dtype)
    best_centers: Optional[np.ndarray] = None
    best_cost = np.inf
    for _ in range(r_trials):
        centers, _, _, cost_a = _d1_seeding_with_voronoi_ctx(
            ctx,
            k_int,
            w,
            rng_gen,
            is_metric=is_metric,
            return_zero_weight_labels=False,
        )
        if best_centers is None or cost_a < best_cost:
            best_cost = cost_a
            best_centers = centers
        if best_cost <= 0.0:
            break
    assert best_centers is not None
    return best_centers


def build_boosted_sensitivity_coreset(
    X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    epsilon: float = 0.05,
    rng: Optional[Union[int, np.random.Generator]] = None,
    weights: Optional[np.ndarray] = None,
    device: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
    delta: float = 0.05,
    n_trials: Optional[int] = None,
    coreset_cap: int = 10_000,
    is_metric: Optional[bool] = None,
) -> CoresetResult:
    """Construct a boosted high-probability (1+epsilon) sensitivity coreset (Theorem 6)."""
    if not isinstance(metric, str) or metric not in FEATURE_METRICS:
        raise ValueError(
            f"build_sensitivity_coreset supports feature metrics {FEATURE_METRICS}, got {metric!r}"
        )
    if is_metric is False:
        raise ValueError(
            "Sensitivity coreset requires certified metric/pseudometric (A1/A2); is_metric=False (A3) is forbidden"
        )
    if is_metric is True:
        validate_metric_certification(metric, True, D=None, spot_check=False)
    X_arr = validate_features(X, name="X", dtype=None)
    n = X_arr.shape[0]
    k_int = validate_k(k, n)
    w = _resolve_weights(weights, sample_weight, n)
    rng_gen = validate_rng(rng)

    eps = _validate_non_bool_float(epsilon, "epsilon", min_val=0.0, strict_min=True)
    delta_f = _validate_non_bool_float(
        delta, "delta", min_val=0.0, strict_min=True, max_val=1.0, strict_max=True
    )
    m_cap = _validate_non_bool_int(coreset_cap, "coreset_cap", 1)
    r_trials = (
        _validate_non_bool_int(n_trials, "n_trials", 1)
        if n_trials is not None
        else max(1, int(math.ceil(math.log2(2.0 / delta_f))))
    )

    p_exp = 2 if metric in ("sqeuclidean", "cosine") else 1
    w_tot = float(np.sum(w))

    # Small-n / k in {n-1, n} guard: if floor(0.5 * n) < k, return all n points with zero error
    if (n // 2) < k_int:
        return CoresetResult(
            indices=np.arange(n, dtype=np.int64),
            weights=w.copy(),
            raw_weights=w.copy(),
            r_w=1.0,
            epsilon=eps,
            epsilon_eff=0.0,
            delta=delta_f,
            p_exponent=p_exp,
            n_trials=0,
            alpha=1.0,
            total_sensitivity=float(k_int),
            seed_centers=np.arange(k_int, dtype=np.int64),
            seed_cost=0.0,
            is_exact=True,
            is_certified_coreset=True,
            m_bernstein=n,
        )

    max_allowed = min(n // 2, m_cap)
    m_theo = int(
        math.ceil(0.5 * (k_int * math.log(max(n, 2)) + math.log(4.0 / delta_f)) / (eps ** 2))
    )
    m = max(k_int, min(max_allowed, m_theo))

    ctx_dtype = (
        np.dtype(np.float64)
        if (
            X_arr.dtype != np.dtype(np.float64)
            and (metric == "cosine" or (X_arr.shape[1] > 64 and metric in ("euclidean", "sqeuclidean")))
        )
        else None
    )
    ctx = GpuTileContext(X_arr, metric=metric, device=device, dtype=ctx_dtype)

    if p_exp == 2:
        has_zero_cos = (
            metric == "cosine" and ctx.zero_mask is not None and bool(np.any(ctx.zero_mask))
        )
        alpha_e = (16.0 if has_zero_cos else 8.0) * (math.log(max(k_int, 1)) + 2.0)
        alpha = 2.0 * alpha_e
        c_d = 2.0 * alpha
        c_w = 4.0 * (alpha + 1.0)
    else:
        alpha_e = 4.0 * (math.log(max(k_int, 1)) + 2.0)
        alpha = 2.0 * alpha_e
        c_d = alpha
        c_w = alpha + 1.0

    best_centers: Optional[np.ndarray] = None
    best_labels: Optional[np.ndarray] = None
    best_d1: Optional[np.ndarray] = None
    cost_a = np.inf
    trials_run = 0
    for _ in range(r_trials):
        trials_run += 1
        c_t, l_t, d_t, cost_t = _d1_seeding_with_voronoi_ctx(
            ctx,
            k_int,
            w,
            rng_gen,
            is_metric=is_metric,
            return_zero_weight_labels=False,
        )
        if best_centers is None or cost_t < cost_a:
            best_centers = c_t
            best_labels = l_t
            best_d1 = d_t
            cost_a = cost_t
        if cost_a <= 0.0:
            break

    assert best_centers is not None and best_labels is not None and best_d1 is not None
    centers = best_centers
    labels = best_labels
    d1 = best_d1

    # Cost(X, A^*) == 0 guard: <= k zero-distance equivalence classes with w > 0
    if cost_a <= 0.0 or not np.isfinite(cost_a):
        _, w_u, first_idx, _ = deduplicate_weighted_rows(X_arr, w)
        pos_u = w_u > 0.0
        W_out = first_idx[pos_u].astype(np.int64, copy=False)
        w_out = w_u[pos_u].astype(np.float64, copy=False)
        if len(W_out) > max_allowed:
            cell_w = np.bincount(labels, weights=w, minlength=k_int).astype(
                np.float64, copy=False
            )
            W_out = centers.copy()
            w_out = cell_w
        if len(W_out) < k_int:
            used = np.zeros(n, dtype=bool)
            used[W_out] = True
            need = k_int - len(W_out)
            pad_list: list[int] = []
            for c in centers:
                c_int = int(c)
                if not used[c_int]:
                    pad_list.append(c_int)
                    used[c_int] = True
                    if len(pad_list) == need:
                        break
            if len(pad_list) < need:
                rem = np.where(~used)[0][: need - len(pad_list)]
                pad_list.extend(int(idx) for idx in rem)
            pad_arr = np.array(pad_list, dtype=np.int64)
            W_out = np.concatenate([W_out, pad_arr])
            w_out = np.concatenate([w_out, np.zeros(len(pad_arr), dtype=np.float64)])
        order = np.argsort(W_out, kind="mergesort")
        W_out = W_out[order]
        w_out = w_out[order]
        w_out *= w_tot / float(np.sum(w_out))
        return CoresetResult(
            indices=W_out,
            weights=w_out,
            raw_weights=w_out.copy(),
            r_w=1.0,
            epsilon=eps,
            epsilon_eff=0.0,
            delta=delta_f,
            p_exponent=p_exp,
            n_trials=trials_run,
            alpha=alpha,
            total_sensitivity=float(len(W_out)),
            seed_centers=centers,
            seed_cost=0.0,
            is_exact=True,
            is_certified_coreset=True,
            m_bernstein=len(W_out),
        )

    cell_w = np.bincount(labels, weights=w, minlength=k_int).astype(np.float64, copy=False)
    cell_w_safe = np.maximum(cell_w[labels], 1e-300)

    pos_w = w > 0.0
    s = np.zeros(n, dtype=np.float64)
    s[pos_w] = c_d * (d1[pos_w] / cost_a) + c_w / cell_w_safe[pos_w]

    ws = w * s
    total_s = float(np.sum(ws))
    p = ws / total_s
    p /= float(np.sum(p))

    sampled_idx = rng_gen.choice(n, size=m, replace=True, p=p)
    raw_draws = total_s / (float(m) * s[sampled_idx])

    uniq_W, inv = np.unique(sampled_idx, return_inverse=True)
    uniq_W = uniq_W.astype(np.int64, copy=False)
    w_merged = np.bincount(inv, weights=raw_draws, minlength=len(uniq_W)).astype(
        np.float64, copy=False
    )

    if len(uniq_W) < k_int:
        used = np.zeros(n, dtype=bool)
        used[uniq_W] = True
        need = k_int - len(uniq_W)
        pad_list = []
        for c in centers:
            c_int = int(c)
            if not used[c_int]:
                pad_list.append(c_int)
                used[c_int] = True
                if len(pad_list) == need:
                    break
        if len(pad_list) < need:
            rem = np.where(~used)[0][: need - len(pad_list)]
            pad_list.extend(int(idx) for idx in rem)
        pad_arr = np.array(pad_list, dtype=np.int64)
        uniq_W = np.concatenate([uniq_W, pad_arr])
        w_merged = np.concatenate([w_merged, np.zeros(len(pad_arr), dtype=np.float64)])
        order = np.argsort(uniq_W, kind="mergesort")
        uniq_W = uniq_W[order]
        w_merged = w_merged[order]

    raw_weights = w_merged.copy()
    raw_sum = float(np.sum(raw_weights))
    r_w = raw_sum / w_tot
    w_rescaled = raw_weights * (w_tot / raw_sum)
    eps_eff = eps * math.sqrt(float(m_theo) / float(m)) if m < m_theo else eps

    # Exact Theorem 6(2) Bernstein sample bound (including total_s = S)
    m_bern = int(
        math.ceil(
            (2.0 * total_s * (1.0 + eps / 3.0) / (eps ** 2))
            * (k_int * math.log(max(n, 2)) + math.log(4.0 / delta_f))
        )
    )
    is_cert = bool((eps < 1.0) and (m >= m_bern) and (m >= m_theo))

    return CoresetResult(
        indices=uniq_W,
        weights=w_rescaled,
        raw_weights=raw_weights,
        r_w=r_w,
        epsilon=eps,
        epsilon_eff=eps_eff,
        delta=delta_f,
        p_exponent=p_exp,
        n_trials=trials_run,
        alpha=alpha,
        total_sensitivity=total_s,
        seed_centers=centers,
        seed_cost=cost_a,
        is_exact=False,
        is_certified_coreset=is_cert,
        m_bernstein=m_bern,
    )


def build_sensitivity_coreset(
    X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    epsilon: float = 0.05,
    rng: Optional[Union[int, np.random.Generator]] = None,
    weights: Optional[np.ndarray] = None,
    device: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
    delta: float = 0.05,
    is_metric: Optional[bool] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a weighted sensitivity coreset `(W, w)` for k-medoids.

    Uses boosted weighted D^1/D^2-seeding to compute bicriteria Voronoi sensitivities,
    samples `m = max(k, min(floor(0.5 * n), 10_000, m_theo))` draws (returning
    full `X` when `n // 2 < k`), merges duplicates, and preserves total weight.
    """
    res = build_boosted_sensitivity_coreset(
        X=X,
        k=k,
        metric=metric,
        epsilon=epsilon,
        rng=rng,
        weights=weights,
        device=device,
        sample_weight=sample_weight,
        delta=delta,
        is_metric=is_metric,
    )
    return res.indices, res.weights


def bipartite_pam(
    D_or_X: np.ndarray,
    clients: np.ndarray,
    client_weights: np.ndarray,
    k: int,
    metric: str = "euclidean",
    candidates: Optional[np.ndarray] = None,
    init: Union[str, np.ndarray, list[int]] = "pam_w",
    batch_size: int = 64,
    tol: float = 1e-9,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    trishell_hook: Optional[Callable[..., MedoidResult]] = None,
) -> MedoidResult:
    """Bipartite Batched-FasterPAM over weighted coreset clients `(W, w_tilde)` and facility pool `C <= X`."""
    b_size = _validate_non_bool_int(batch_size, "batch_size", 1)
    tol_f = _validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    max_it = _validate_non_bool_int(max_iter, "max_iter", 1)
    rng_gen = validate_rng(random_state)

    if metric == "precomputed":
        D_mat = validate_dissimilarity_matrix(D_or_X, name="D")
        certified = validate_metric_certification("precomputed", is_metric, D=D_mat, spot_check=True)
        X_arr = None
        n = D_mat.shape[0]
        ctx: Optional[GpuTileContext] = None
    else:
        if metric not in FEATURE_METRICS:
            raise ValueError(f"Unknown metric {metric!r}; expected 'precomputed' or {FEATURE_METRICS}")
        certified = validate_metric_certification(metric, is_metric, D=None, spot_check=False)
        X_arr = validate_features(D_or_X, name="X", dtype=None)
        D_mat = None
        n = X_arr.shape[0]
        ctx = GpuTileContext(X_arr, metric=metric, device=device)

    k_int = validate_k(k, n)

    c_raw = np.asarray(clients)
    if (
        c_raw.ndim != 1
        or len(c_raw) == 0
        or np.issubdtype(c_raw.dtype, np.bool_)
        or not np.issubdtype(c_raw.dtype, np.integer)
    ):
        raise ValueError("clients must be a non-empty 1D integer array")
    clients_arr = np.ascontiguousarray(c_raw, dtype=np.int64)
    m = len(clients_arr)
    if np.any((clients_arr < 0) | (clients_arr >= n)) or len(np.unique(clients_arr)) != m:
        raise ValueError("clients must contain unique indices in [0, n)")
    w_core = validate_weights(client_weights, m)

    if candidates is None:
        cand_arr = np.arange(n, dtype=np.int64)
    else:
        cand_raw = np.asarray(candidates)
        if (
            cand_raw.ndim != 1
            or np.issubdtype(cand_raw.dtype, np.bool_)
            or not np.issubdtype(cand_raw.dtype, np.integer)
        ):
            raise ValueError("candidates must be a 1D integer array")
        cand_arr = np.ascontiguousarray(cand_raw, dtype=np.int64)
        if (
            len(cand_arr) < k_int
            or np.any((cand_arr < 0) | (cand_arr >= n))
            or len(np.unique(cand_arr)) != len(cand_arr)
        ):
            raise ValueError(f"candidates must contain >= {k_int} unique indices in [0, n)")

    evals = 0
    m_blk = 4096 if (ctx is not None and ctx.device == "cuda") else 2048

    def _eval_bipartite(row_idx: np.ndarray, col_idx: np.ndarray) -> np.ndarray:
        nonlocal evals
        evals += len(row_idx) * len(col_idx)
        if D_mat is not None:
            return np.ascontiguousarray(D_mat[np.ix_(row_idx, col_idx)], dtype=np.float64)
        assert ctx is not None
        return ctx.eval_subset(row_idx, col_idx, zero_self=True)

    def _nearest_two_clients(meds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n1_out = np.empty(m, dtype=np.int64)
        n2_out = np.full(m, -1, dtype=np.int64)
        d1_out = np.empty(m, dtype=np.float64)
        d2_out = np.full(m, np.inf, dtype=np.float64)
        k_m = len(meds)
        for r0 in range(0, m, m_blk):
            r1 = min(m, r0 + m_blk)
            sub = _eval_bipartite(clients_arr[r0:r1], meds)
            s1 = np.argmin(sub, axis=1).astype(np.int64)
            v1 = sub[np.arange(r1 - r0), s1]
            n1_out[r0:r1] = s1
            d1_out[r0:r1] = v1
            if k_m > 1:
                sub_cp = sub.copy()
                sub_cp[np.arange(r1 - r0), s1] = np.inf
                s2 = np.argmin(sub_cp, axis=1).astype(np.int64)
                n2_out[r0:r1] = s2
                d2_out[r0:r1] = sub_cp[np.arange(r1 - r0), s2]
        return n1_out, n2_out, d1_out, d2_out

    if k_int == len(cand_arr):
        sorted_meds = np.sort(cand_arr)
        n1, _, d1, _ = _nearest_two_clients(sorted_meds)
        td = float(np.dot(w_core, d1))
        return MedoidResult(
            medoid_indices=sorted_meds,
            labels=n1,
            total_deviation=td,
            n_iter=0,
            n_distance_evals=evals,
            regime_used="regime2_bipartite_pam",
            converged=True,
        )

    if k_int == 1:
        b_blk = 256
        n_cand = len(cand_arr)
        costs = np.zeros(n_cand, dtype=np.float64)
        for c0 in range(0, n_cand, b_blk):
            c1 = min(n_cand, c0 + b_blk)
            batch_c = cand_arr[c0:c1]
            acc = np.zeros(c1 - c0, dtype=np.float64)
            for r0 in range(0, m, m_blk):
                r1 = min(m, r0 + m_blk)
                D_tile = _eval_bipartite(clients_arr[r0:r1], batch_c)
                acc += w_core[r0:r1] @ D_tile
            costs[c0:c1] = acc
        best_j = int(np.argmin(costs))
        best_c = int(cand_arr[best_j])
        return MedoidResult(
            medoid_indices=np.array([best_c], dtype=np.int64),
            labels=np.zeros(m, dtype=np.int64),
            total_deviation=float(costs[best_j]),
            n_iter=1,
            n_distance_evals=evals,
            regime_used="regime2_bipartite_pam",
            converged=True,
        )

    allow_trishell = (is_metric is not False) if metric != "precomputed" else bool(certified)
    if trishell_hook is not None and allow_trishell and 2 <= k_int <= len(cand_arr) - 2:
        return trishell_hook(
            D_or_X=D_or_X,
            clients=clients_arr,
            client_weights=w_core,
            k=k_int,
            metric=metric,
            candidates=cand_arr,
            init=init,
            tol=tol_f,
            max_iter=max_it,
            random_state=rng_gen,
            device=device,
            is_metric=certified,
        )

    # Resolve warm-start medoids
    clients_in_cands = (candidates is None) or bool(np.all(np.isin(clients_arr, cand_arr)))

    def _bipartite_build_init(deterministic: bool) -> np.ndarray:
        n_cand = len(cand_arr)
        pool_cap = max(k_int, min(n_cand, 128))
        if n_cand <= pool_cap:
            pool = cand_arr
        elif deterministic:
            pool = cand_arr[np.linspace(0, n_cand - 1, num=pool_cap, dtype=np.int64)]
        else:
            sel_pos = np.sort(rng_gen.choice(n_cand, size=pool_cap, replace=False))
            pool = cand_arr[sel_pos]

        p_len = len(pool)
        if m * p_len <= 2_000_000:
            D_pool = np.empty((m, p_len), dtype=np.float64)
            for r0 in range(0, m, m_blk):
                r1 = min(m, r0 + m_blk)
                D_pool[r0:r1] = _eval_bipartite(clients_arr[r0:r1], pool)
            cur_d1 = np.full(m, np.inf, dtype=np.float64)
            chosen_p = np.zeros(p_len, dtype=bool)
            out_meds = np.empty(k_int, dtype=np.int64)
            for j in range(k_int):
                if j == 0:
                    costs = w_core @ D_pool
                else:
                    costs = w_core @ np.minimum(cur_d1[:, None], D_pool)
                costs[chosen_p] = np.inf
                best_p = int(np.argmin(costs))
                out_meds[j] = pool[best_p]
                chosen_p[best_p] = True
                if j + 1 < k_int:
                    cur_d1 = np.minimum(cur_d1, D_pool[:, best_p])
            return out_meds

        cur_d1 = np.full(m, np.inf, dtype=np.float64)
        chosen_p = np.zeros(p_len, dtype=bool)
        out_meds = np.empty(k_int, dtype=np.int64)
        col_buf = np.empty(1, dtype=np.int64)
        for j in range(k_int):
            costs = np.zeros(p_len, dtype=np.float64)
            for r0 in range(0, m, m_blk):
                r1 = min(m, r0 + m_blk)
                tile = _eval_bipartite(clients_arr[r0:r1], pool)
                if j > 0:
                    np.minimum(cur_d1[r0:r1, None], tile, out=tile)
                costs += w_core[r0:r1] @ tile
            costs[chosen_p] = np.inf
            best_p = int(np.argmin(costs))
            best_cand = int(pool[best_p])
            out_meds[j] = best_cand
            chosen_p[best_p] = True
            if j + 1 < k_int:
                col_buf[0] = best_cand
                for r0 in range(0, m, m_blk):
                    r1 = min(m, r0 + m_blk)
                    cur_d1[r0:r1] = np.minimum(
                        cur_d1[r0:r1],
                        _eval_bipartite(clients_arr[r0:r1], col_buf)[:, 0],
                    )
        return out_meds

    if isinstance(init, str):
        key = init.lower()
        if key == "pam_w":
            try:
                avail_ram = int(psutil.virtual_memory().available)
            except Exception:  # pragma: no cover
                avail_ram = 1024 * 1024 * 1024
            if 2 <= k_int < m and clients_in_cands:
                m_free = 8 * m * m > int(0.4 * avail_ram)
                sub_input = D_mat[np.ix_(clients_arr, clients_arr)] if D_mat is not None else X_arr[clients_arr]
                res_w = batched_faster_pam(
                    sub_input,
                    k=k_int,
                    metric="precomputed" if D_mat is not None else metric,
                    init="lab",
                    weights=w_core,
                    batch_size=b_size,
                    tol=tol_f,
                    max_iter=max_it,
                    random_state=rng_gen,
                    device=device,
                    is_metric=is_metric,
                    matrix_free=m_free,
                )
                medoids = clients_arr[res_w.medoid_indices].astype(np.int64, copy=True)
                evals += int(res_w.n_distance_evals)
            elif m == k_int and clients_in_cands:
                medoids = clients_arr.copy()
            else:
                medoids = _bipartite_build_init(deterministic=False)
        elif key in ("lab", "build"):
            medoids = _bipartite_build_init(deterministic=(key == "build"))
        elif key == "d1":
            if clients_in_cands and X_arr is not None and m >= k_int:
                sub_ctx = GpuTileContext(X_arr[clients_arr], metric=metric, device=device)
                sub_c, _, _, _ = _d1_seeding_with_voronoi_ctx(
                    sub_ctx,
                    k_int,
                    w_core,
                    rng_gen,
                    is_metric=is_metric,
                    return_zero_weight_labels=False,
                )
                medoids = clients_arr[sub_c].astype(np.int64, copy=True)
            elif X_arr is not None:
                sub_ctx = GpuTileContext(X_arr[cand_arr], metric=metric, device=device)
                sub_c, _, _, _ = _d1_seeding_with_voronoi_ctx(
                    sub_ctx,
                    k_int,
                    np.ones(len(cand_arr), dtype=np.float64),
                    rng_gen,
                    is_metric=is_metric,
                    return_zero_weight_labels=False,
                )
                medoids = cand_arr[sub_c].astype(np.int64, copy=True)
            else:
                medoids = _bipartite_build_init(deterministic=False)
        elif key == "random":
            medoids = rng_gen.choice(cand_arr, size=k_int, replace=False).astype(np.int64, copy=True)
        else:
            raise ValueError(
                f"Unknown init strategy {init!r}; expected 'pam_w', 'lab', 'd1', 'random', or array"
            )
    else:
        arr = np.asarray(init)
        if (
            arr.ndim != 1
            or arr.shape[0] != k_int
            or np.issubdtype(arr.dtype, np.bool_)
            or not np.issubdtype(arr.dtype, np.integer)
        ):
            raise ValueError(f"Explicit init must be 1D integer array of length {k_int}")
        medoids = arr.astype(np.int64, copy=True)
        if np.any((medoids < 0) | (medoids >= n)) or len(np.unique(medoids)) != k_int:
            raise ValueError("Explicit init must contain unique indices in [0, n)")

    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[medoids] = True
    in_pool = np.zeros(n, dtype=bool)
    in_pool[cand_arr] = True

    n1, n2, d1, d2 = _nearest_two_clients(medoids)
    td = float(np.dot(w_core, d1))
    removal_losses = _compute_removal_losses(n1, d1, d2, w_core, k_int)

    cand_pool = cand_arr[~is_medoid[cand_arr]].copy()
    if isinstance(init, str) and init.lower() != "build":
        rng_gen.shuffle(cand_pool)
    num_non = len(cand_pool)
    if num_non == 0:
        sorted_meds = np.sort(medoids)
        n1_f, _, d1_f, _ = _nearest_two_clients(sorted_meds)
        return MedoidResult(
            medoid_indices=sorted_meds,
            labels=n1_f,
            total_deviation=float(np.dot(w_core, d1_f)),
            n_iter=0,
            n_distance_evals=evals,
            regime_used="regime2_bipartite_pam",
            converged=True,
        )

    pos = 0
    non_improving_examined = 0
    sweeps = 0
    converged = False
    cand_col_buf = np.empty(1, dtype=np.int64)

    while sweeps < max_it and num_non > 0:
        end = min(num_non, pos + b_size)
        batch = cand_pool[pos:end]
        b = len(batch)
        thresh = -tol_f * max(1.0, td)
        tie_tol = (min(1e-12, 0.01 * tol_f) if tol_f > 0.0 else 1e-14) * max(1.0, td)

        d_xc = np.zeros(b, dtype=np.float64)
        delta_td_T = np.broadcast_to(removal_losses[None, :], (b, k_int)).copy()
        for r0 in range(0, m, m_blk):
            r1 = min(m, r0 + m_blk)
            D_tile = _eval_bipartite(clients_arr[r0:r1], batch)
            simd_kernels.accumulate_fastpam_tile(
                D_tile, r0, batch, n1, d1, d2, w_core, d_xc, delta_td_T, zero_self=False
            )
        delta_td_T += d_xc[:, None]
        best_slot, best_cand, best_delta, _ = simd_kernels.select_best_swap_sequential(
            delta_td_T, batch, tie_tol=tie_tol
        )

        if best_slot >= 0 and best_delta < thresh:
            m_out = int(medoids[best_slot])
            idx_in_batch = int(np.where(batch == best_cand)[0][0])
            pool_idx = pos + idx_in_batch

            medoids[best_slot] = best_cand
            is_medoid[m_out] = False
            is_medoid[best_cand] = True

            if in_pool[m_out]:
                cand_pool[pool_idx] = m_out
                next_pos = end
            else:
                cand_pool = np.delete(cand_pool, pool_idx)
                num_non = len(cand_pool)
                next_pos = end - 1

            # Refresh nearest_two on clients
            d_winner = np.empty(m, dtype=np.float64)
            cand_col_buf[0] = best_cand
            for r0 in range(0, m, m_blk):
                r1 = min(m, r0 + m_blk)
                d_winner[r0:r1] = _eval_bipartite(clients_arr[r0:r1], cand_col_buf)[:, 0]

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
                aff_local = np.where(affected)[0].astype(np.int64, copy=False)
                n_aff = len(aff_local)
                for a0 in range(0, n_aff, m_blk):
                    a1 = min(n_aff, a0 + m_blk)
                    sub_idx = aff_local[a0:a1]
                    sub = _eval_bipartite(clients_arr[sub_idx], medoids)
                    s1 = np.argmin(sub, axis=1).astype(np.int64)
                    v1 = sub[np.arange(a1 - a0), s1]
                    sub_cp = sub.copy()
                    sub_cp[np.arange(a1 - a0), s1] = np.inf
                    s2 = np.argmin(sub_cp, axis=1).astype(np.int64)
                    v2 = sub_cp[np.arange(a1 - a0), s2]
                    n1[sub_idx] = s1
                    d1[sub_idx] = v1
                    n2[sub_idx] = s2
                    d2[sub_idx] = v2

            td = float(np.dot(w_core, d1))
            removal_losses = _compute_removal_losses(n1, d1, d2, w_core, k_int)
            non_improving_examined = 0
        else:
            non_improving_examined += b
            next_pos = end

        if next_pos >= num_non:
            pos = 0
            sweeps += 1
        else:
            pos = next_pos

        if num_non == 0 or non_improving_examined >= num_non:
            converged = True
            if sweeps == 0:
                sweeps = 1
            break

    sorted_meds = np.sort(medoids)
    n1_f, _, d1_f, _ = _nearest_two_clients(sorted_meds)
    td_f = float(np.dot(w_core, d1_f))
    return MedoidResult(
        medoid_indices=sorted_meds,
        labels=n1_f,
        total_deviation=td_f,
        n_iter=int(sweeps),
        n_distance_evals=int(evals),
        regime_used="regime2_bipartite_pam",
        converged=bool(converged),
    )


__all__ = [
    "CoresetResult",
    "d1_seeding",
    "build_boosted_sensitivity_coreset",
    "build_sensitivity_coreset",
    "bipartite_pam",
]
