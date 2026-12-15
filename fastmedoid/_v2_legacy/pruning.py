# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Exact metric 1-medoid solver via `trimed` reverse-triangle-inequality pruning (FE-8)."""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import numba as nb

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    nb = None
    _HAS_NUMBA = False

from fastmedoid._v2_legacy.backends.gemm_tiled import GpuTileContext, resolve_device
from fastmedoid._v2_legacy.backends.simd_kernels import (
    batched_1medoid_small,
    exact_1medoid_small,
    simd_pairwise_distances,
    trimed_prune_step,
)
from fastmedoid._v2_legacy.metrics import (
    deduplicate_weighted_rows,
    is_metric_dissimilarity,
    validate_dissimilarity_matrix,
    validate_features,
    validate_metric_certification,
    validate_weights,
)


def _resolve_weights(
    weights: Optional[np.ndarray],
    sample_weight: Optional[np.ndarray],
    n: int,
) -> np.ndarray:
    if weights is not None and sample_weight is not None and weights is not sample_weight:
        raise ValueError("Pass only one of 'weights' or 'sample_weight'")
    raw = sample_weight if weights is None else weights
    return validate_weights(raw, n)


def _trimed_precomputed(D: np.ndarray, w: np.ndarray) -> tuple[int, float]:
    """Exact `trimed` 1-medoid on a certified symmetric metric matrix `D`."""
    m = D.shape[0]
    if m == 1:
        return 0, float(w[0] * D[0, 0])
    if m == 2:
        c0 = float(w[0] * D[0, 0] + w[1] * D[0, 1])
        c1 = float(w[0] * D[1, 0] + w[1] * D[1, 1])
        return (0, c0) if c0 <= c1 else (1, c1)
    if m <= 512:
        costs = np.asarray(w @ D, dtype=np.float64)
        best = int(np.argmin(costs))
        return best, float(costs[best])

    total_w = float(np.sum(w))
    lb = np.zeros(m, dtype=np.float64)
    active = np.ones(m, dtype=bool)
    best_idx = -1
    best_cost = np.inf
    p = int(np.argmax(w))

    pref_w = np.empty(m + 1, dtype=np.float64)
    pref_w[0] = 0.0
    pref_wd = np.empty(m + 1, dtype=np.float64)
    pref_wd[0] = 0.0

    while True:
        d_p = D[:, p]
        e_p = float(np.dot(w, d_p))
        active[p] = False
        if best_idx < 0 or e_p < best_cost:
            best_cost = e_p
            best_idx = p
        if best_cost <= 0.0:
            break

        # Certified precomputed D permits up to 1e-6 triangle/symmetry/diag tolerances
        prune_thr = best_cost + 1e-5 * max(total_w, best_cost, 1.0)
        p = trimed_prune_step(d_p, w, e_p, total_w, prune_thr, lb, active, pref_w, pref_wd)
        if p < 0:
            break

    return int(best_idx), float(best_cost)


if _HAS_NUMBA:

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _eval_linf_candidates_numba(
        X_pos: np.ndarray,
        w_pos: np.ndarray,
        X64: np.ndarray,
        cand_idx: np.ndarray,
        costs_out: np.ndarray,
    ) -> None:
        m_pos, d = X_pos.shape
        n_c = cand_idx.shape[0]
        if n_c >= 4:
            for idx in nb.prange(n_c):
                c = cand_idx[idx]
                total = 0.0
                for s in range(m_pos):
                    mx = 0.0
                    for u in range(d):
                        diff = abs(X_pos[s, u] - X64[c, u])
                        if diff > mx:
                            mx = diff
                    total += w_pos[s] * mx
                costs_out[idx] = total
        else:
            for idx in range(n_c):
                c = cand_idx[idx]
                total = 0.0
                for s in nb.prange(m_pos):
                    mx = 0.0
                    for u in range(d):
                        diff = abs(X_pos[s, u] - X64[c, u])
                        if diff > mx:
                            mx = diff
                    total += w_pos[s] * mx
                costs_out[idx] = total

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _weighted_coord_median_subset_numba(
        X_pos_rel: np.ndarray,
        w_pos: np.ndarray,
        half_w: float,
        coord_idx: np.ndarray,
        m_star_out: np.ndarray,
    ) -> None:
        m_pos = X_pos_rel.shape[0]
        k_len = coord_idx.shape[0]
        for k_i in nb.prange(k_len):
            u = coord_idx[k_i]
            col = np.empty(m_pos, dtype=np.float64)
            for s in range(m_pos):
                col[s] = X_pos_rel[s, u]
            order = np.argsort(col, kind="mergesort")
            cw = 0.0
            chosen = order[m_pos - 1]
            for r in range(m_pos):
                cw += w_pos[order[r]]
                if cw >= half_w:
                    chosen = order[r]
                    break
            m_star_out[k_i] = col[chosen]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _linf_1d_marginals_numba(
        X64: np.ndarray,
        w64: np.ndarray,
        coord_idx: np.ndarray,
        E_marg_out: np.ndarray,
    ) -> None:
        m = X64.shape[0]
        k_len = coord_idx.shape[0]
        for k_i in nb.prange(k_len):
            u = coord_idx[k_i]
            col = np.empty(m, dtype=np.float64)
            for r in range(m):
                col[r] = X64[r, u]
            order = np.argsort(col, kind="mergesort")
            tmp = np.empty(m, dtype=np.float64)
            tmp[0] = 0.0
            lc = 0.0
            pw = w64[order[0]]
            for r in range(1, m):
                dx = col[order[r]] - col[order[r - 1]]
                lc += pw * dx
                tmp[r] = lc
                pw += w64[order[r]]
            E_marg_out[k_i, order[m - 1]] = tmp[m - 1]
            rc = 0.0
            sw = w64[order[m - 1]]
            for r in range(m - 2, -1, -1):
                dx = col[order[r + 1]] - col[order[r]]
                rc += sw * dx
                E_marg_out[k_i, order[r]] = tmp[r] + rc
                sw += w64[order[r]]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _linf_bnb_1medoid_numba(
        X_pos_ord: np.ndarray,
        w_pos_ord: np.ndarray,
        X_cand_ord: np.ndarray,
        batch_cands: np.ndarray,
        block_size: int,
        batch_thr: float,
        batch_costs: np.ndarray,
        batch_pruned: np.ndarray,
    ) -> None:
        m_pos, d = X_pos_ord.shape
        b_len = batch_cands.shape[0]
        for idx in nb.prange(b_len):
            c = batch_cands[idx]
            d_run = np.zeros(m_pos, dtype=np.float64)
            L_prev = 0.0
            pruned = False
            for u0 in range(0, d, block_size):
                u1 = d if u0 + block_size > d else u0 + block_size
                phi = L_prev
                for s in range(m_pos):
                    d_old = d_run[s]
                    mx = d_old
                    for u in range(u0, u1):
                        diff = abs(X_pos_ord[s, u] - X_cand_ord[c, u])
                        if diff > mx:
                            mx = diff
                    if mx > d_old:
                        d_run[s] = mx
                        phi += w_pos_ord[s] * (mx - d_old)
                        if phi > batch_thr:
                            pruned = True
                            break
                if pruned:
                    break
                L_prev = phi
            if pruned:
                batch_pruned[idx] = 1
                batch_costs[idx] = np.inf
            else:
                exact = 0.0
                for s in range(m_pos):
                    exact += w_pos_ord[s] * d_run[s]
                batch_pruned[idx] = 0
                batch_costs[idx] = exact

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _linf_bnb_1medoid_single_numba(
        X_pos_ord: np.ndarray,
        w_pos_ord: np.ndarray,
        X_cand_ord: np.ndarray,
        c: int,
        block_size: int,
        batch_thr: float,
    ) -> tuple[bool, float]:
        m_pos, d = X_pos_ord.shape
        d_run = np.zeros(m_pos, dtype=np.float64)
        L_prev = 0.0
        for u0 in range(0, d, block_size):
            u1 = d if u0 + block_size > d else u0 + block_size
            phi_inc = 0.0
            for s in nb.prange(m_pos):
                d_old = d_run[s]
                mx = d_old
                for u in range(u0, u1):
                    diff = abs(X_pos_ord[s, u] - X_cand_ord[c, u])
                    if diff > mx:
                        mx = diff
                if mx > d_old:
                    d_run[s] = mx
                    phi_inc += w_pos_ord[s] * (mx - d_old)
            L_prev += phi_inc
            if L_prev > batch_thr:
                return True, np.inf
        exact = 0.0
        for s in nb.prange(m_pos):
            exact += w_pos_ord[s] * d_run[s]
        return False, exact


def _chebyshev_bnb_1medoid(
    X: np.ndarray,
    w: np.ndarray,
    _use_numba: bool = True,
) -> tuple[int, float]:
    """Exact high-d Chebyshev (L_inf) 1-medoid solver via coordinate-space B&B (Theorem 11)."""
    is_f32 = np.dtype(X.dtype) == np.dtype(np.float32)
    eps_scale = 1e-5 if is_f32 else 1e-11
    use_nb = bool(_use_numba and _HAS_NUMBA)

    X64 = np.ascontiguousarray(X, dtype=np.float64)
    w64 = np.ascontiguousarray(w, dtype=np.float64)
    m, d = X64.shape

    pos_idx = np.where(w64 > 0.0)[0].astype(np.int64, copy=False)
    m_pos = len(pos_idx)
    if m_pos == 0:
        return 0, 0.0

    X_pos = np.ascontiguousarray(X64[pos_idx], dtype=np.float64)
    w_pos = np.ascontiguousarray(w64[pos_idx], dtype=np.float64)
    W_j = float(np.sum(w_pos))

    if m_pos == 1:
        dists = np.max(np.abs(X64 - X_pos[0]), axis=1)
        best_c = int(np.argmin(dists))
        return best_c, float(w_pos[0] * dists[best_c])

    # DC-offset centering before envelope and centroid calculations
    x_ref = X_pos[0].copy()
    X_rel = X64 - x_ref
    X_pos_rel = X_pos - x_ref
    a_rel = np.min(X_pos_rel, axis=0)
    b_rel = np.max(X_pos_rel, axis=0)
    c_rel = 0.5 * (a_rel + b_rel)
    h_u = 0.5 * (b_rel - a_rel)
    mu_rel = (w_pos @ X_pos_rel) / W_j
    coord_order = np.argsort(-h_u, kind="mergesort").astype(np.int64, copy=False)

    # Warm-start candidate set W_0 (<= 4 points)
    idx_cstar = int(np.argmin(np.max(np.abs(X_rel - c_rel), axis=1)))
    idx_mu = int(np.argmin(np.max(np.abs(X_rel - mu_rel), axis=1)))
    idx_heavy = int(np.argmax(w64))

    m_star_rel = mu_rel.copy()
    k_med = d if (d <= 64 or m_pos * d <= 2_000_000) else 16
    med_coords = coord_order[:k_med]
    half_w = 0.5 * W_j
    if use_nb:
        m_star_sub = np.empty(k_med, dtype=np.float64)
        _weighted_coord_median_subset_numba(X_pos_rel, w_pos, half_w, med_coords, m_star_sub)
        m_star_rel[med_coords] = m_star_sub
    else:
        for u in med_coords:
            col = X_pos_rel[:, u]
            order = np.argsort(col, kind="mergesort")
            cw = np.cumsum(w_pos[order])
            pos = int(np.searchsorted(cw, half_w, side="left"))
            if pos >= m_pos:
                pos = m_pos - 1
            m_star_rel[u] = col[order[pos]]
    idx_mstar = int(np.argmin(np.max(np.abs(X_rel - m_star_rel), axis=1)))

    w0_cands = np.array(sorted({idx_cstar, idx_mu, idx_mstar, idx_heavy}), dtype=np.int64)
    w0_costs = np.empty(len(w0_cands), dtype=np.float64)
    if use_nb:
        _eval_linf_candidates_numba(X_pos, w_pos, X64, w0_cands, w0_costs)
    else:
        for idx_i, c in enumerate(w0_cands):
            total = 0.0
            for r0 in range(0, m_pos, 512):
                r1 = min(m_pos, r0 + 512)
                d_blk = np.max(np.abs(X_pos[r0:r1] - X64[c]), axis=1)
                total += float(np.dot(w_pos[r0:r1], d_blk))
            w0_costs[idx_i] = total

    best_idx = int(w0_cands[0])
    best_cost = float(w0_costs[0])
    for idx_i in range(1, len(w0_cands)):
        c = int(w0_cands[idx_i])
        cost = float(w0_costs[idx_i])
        if cost < best_cost or (cost == best_cost and c < best_idx):
            best_cost = cost
            best_idx = c

    if best_cost <= 0.0:
        dists = np.max(np.abs(X64 - X64[best_idx]), axis=1)
        return int(np.argmin(dists)), 0.0

    # Top-K 1D sorted marginal lower-bound filter (O(K m log m))
    K = min(d, 16)
    top_coords = coord_order[:K]
    E_marg = np.empty((K, m), dtype=np.float64)
    if use_nb:
        _linf_1d_marginals_numba(X64, w64, top_coords, E_marg)
    else:
        for k_i in range(K):
            u = int(top_coords[k_i])
            col = X64[:, u]
            order = np.argsort(col, kind="mergesort")
            sorted_x = col[order]
            sorted_w = w64[order]
            dx = np.diff(sorted_x)
            pw = np.cumsum(sorted_w[:-1])
            left = np.empty(m, dtype=np.float64)
            left[0] = 0.0
            np.cumsum(pw * dx, out=left[1:])
            sw = np.cumsum(sorted_w[:0:-1])[::-1]
            right = np.empty(m, dtype=np.float64)
            right[-1] = 0.0
            right[:-1] = np.cumsum((sw * dx)[::-1])[::-1]
            E_marg[k_i, order] = left + right

    if d == 1:
        best_c = int(np.argmin(E_marg[0]))
        return best_c, float(E_marg[0, best_c])

    # Order top-K coordinates descending by optimal 1D marginal cost E_u^*
    E_u_star = np.min(E_marg, axis=1)
    top_reorder = np.argsort(-E_u_star, kind="mergesort")
    coord_order[:K] = top_coords[top_reorder]

    lb_1d = np.max(E_marg, axis=0)
    eps_tri = eps_scale * max(1.0, best_cost)
    evaluated = np.zeros(m, dtype=bool)
    evaluated[w0_cands] = True
    surv_cands = np.where((~evaluated) & (lb_1d <= best_cost + eps_tri))[0].astype(
        np.int64, copy=False
    )
    if len(surv_cands) == 0:
        return int(best_idx), float(best_cost)

    # Order surviving candidates ascending by 1D marginal bound to tighten best_cost early
    surv_order = np.argsort(lb_1d[surv_cands], kind="mergesort")
    surv_cands = np.ascontiguousarray(surv_cands[surv_order], dtype=np.int64)

    # Order positive-weight rows descending by weight * radius-from-c_rel for early exit
    row_score = w_pos * (np.max(np.abs(X_pos_rel - c_rel), axis=1) + 1e-12)
    row_order = np.argsort(-row_score, kind="mergesort")
    X_pos_ord = np.ascontiguousarray(X_pos[row_order][:, coord_order], dtype=np.float64)
    w_pos_ord = np.ascontiguousarray(w_pos[row_order], dtype=np.float64)
    X_cand_ord = np.ascontiguousarray(X64[:, coord_order], dtype=np.float64)

    block_size = 16 if d <= 64 else 32
    batch_sz = 64
    batch_costs = np.empty(batch_sz, dtype=np.float64)
    batch_pruned = np.empty(batch_sz, dtype=np.uint8)

    for b0 in range(0, len(surv_cands), batch_sz):
        batch = surv_cands[b0 : b0 + batch_sz]
        b_len = len(batch)
        batch_thr = best_cost + eps_scale * max(1.0, best_cost)

        if use_nb:
            if b_len < 4 and m_pos >= 512:
                for idx_i in range(b_len):
                    c = int(batch[idx_i])
                    is_pruned, cost = _linf_bnb_1medoid_single_numba(
                        X_pos_ord, w_pos_ord, X_cand_ord, c, block_size, batch_thr
                    )
                    batch_pruned[idx_i] = 1 if is_pruned else 0
                    batch_costs[idx_i] = cost
            else:
                _linf_bnb_1medoid_numba(
                    X_pos_ord,
                    w_pos_ord,
                    X_cand_ord,
                    batch,
                    block_size,
                    batch_thr,
                    batch_costs[:b_len],
                    batch_pruned[:b_len],
                )
        else:
            for idx_i in range(b_len):
                c = int(batch[idx_i])
                cand_row = X_cand_ord[c]
                d_run = np.zeros(m_pos, dtype=np.float64)
                L_prev = 0.0
                pruned = False
                for u0 in range(0, d, block_size):
                    u1 = min(d, u0 + block_size)
                    phi = L_prev
                    for s0 in range(0, m_pos, 256):
                        s1 = min(m_pos, s0 + 256)
                        blk_max = np.max(
                            np.abs(X_pos_ord[s0:s1, u0:u1] - cand_row[u0:u1]), axis=1
                        )
                        d_old = d_run[s0:s1]
                        d_new = np.maximum(d_old, blk_max)
                        inc = float(np.dot(w_pos_ord[s0:s1], d_new - d_old))
                        d_run[s0:s1] = d_new
                        phi += inc
                        if phi > batch_thr:
                            pruned = True
                            break
                    if pruned:
                        break
                    L_prev = phi
                if pruned:
                    batch_pruned[idx_i] = 1
                    batch_costs[idx_i] = np.inf
                else:
                    batch_pruned[idx_i] = 0
                    batch_costs[idx_i] = float(np.dot(w_pos_ord, d_run))

        for idx_i in range(b_len):
            if batch_pruned[idx_i] == 0:
                c = int(batch[idx_i])
                cost = float(batch_costs[idx_i])
                if cost < best_cost or (cost == best_cost and c < best_idx):
                    best_cost = cost
                    best_idx = c

        if best_cost <= 0.0:
            break

    return int(best_idx), float(best_cost)


def _trimed_features(
    X: np.ndarray,
    w: np.ndarray,
    metric: str,
    device: str = "auto",
) -> tuple[int, float]:
    """Exact `trimed` 1-medoid on unique certified-metric feature rows `X`."""
    m, d = X.shape
    if m == 1:
        return 0, 0.0
    if m == 2:
        d01 = float(simd_pairwise_distances(X[0:1], X[1:2], metric=metric, dtype=np.float64)[0, 0])
        c0 = float(w[1] * d01)
        c1 = float(w[0] * d01)
        return (0, c0) if c0 <= c1 else (1, c1)

    if metric == "chebyshev" and (m > 512 or (m > 128 and d >= 64)):
        return _chebyshev_bnb_1medoid(X, w)

    resolved_dev = resolve_device(device, metric, m, m, d, resident=True)
    use_cuda = (
        (resolved_dev == "cuda")
        and (m >= 256)
        and (int(m) * int(m) * int(d) >= 2_000_000)
    )
    if m <= 512 and not use_cuda:
        return exact_1medoid_small(X, w, metric=metric)

    total_w = float(np.sum(w))
    use_ctx = (metric == "euclidean") and (use_cuda or (m > 4096 and d > 8))
    ctx = GpuTileContext(X, metric=metric, device=device, dtype=np.float64) if use_ctx else None

    # Pick initial pivot nearest to the weighted centroid
    X64 = np.asarray(X, dtype=np.float64)
    centroid = (w @ X64) / total_w
    if metric == "euclidean":
        diff = X64 - centroid
        p = int(np.argmin(np.einsum("ij,ij->i", diff, diff)))
    elif metric == "manhattan":
        p = int(np.argmin(np.sum(np.abs(X64 - centroid), axis=1)))
    else:
        p = int(np.argmin(np.max(np.abs(X64 - centroid), axis=1)))

    lb = np.zeros(m, dtype=np.float64)
    active = np.ones(m, dtype=bool)
    best_idx = -1
    best_cost = np.inf

    pref_w = np.empty(m + 1, dtype=np.float64)
    pref_w[0] = 0.0
    pref_wd = np.empty(m + 1, dtype=np.float64)
    pref_wd[0] = 0.0
    col_buf = np.empty(1, dtype=np.int64)

    while True:
        if ctx is not None:
            col_buf[0] = p
            d_p = ctx.eval_cols(col_buf, m_blk=32768)[:, 0]
        else:
            d_p = simd_pairwise_distances(X, X[p : p + 1], metric=metric, dtype=np.float64)[:, 0]
        d_p[p] = 0.0
        np.maximum(d_p, 0.0, out=d_p)

        e_p = float(np.dot(w, d_p))
        active[p] = False
        if best_idx < 0 or e_p < best_cost:
            best_cost = e_p
            best_idx = p
        if best_cost <= 0.0:
            break

        if ctx is not None and ctx.work_dtype == np.dtype(np.float32):
            prune_thr = best_cost * (1.0 + 1e-5) + 1e-12
        else:
            prune_thr = best_cost + 1e-12 * max(1.0, best_cost)

        p = trimed_prune_step(d_p, w, e_p, total_w, prune_thr, lb, active, pref_w, pref_wd)
        if p < 0:
            break

    return int(best_idx), float(best_cost)


def trimed_1medoid(
    X_cluster_or_D: np.ndarray,
    metric: str = "euclidean",
    is_metric: bool = True,
    weights: Optional[np.ndarray] = None,
    device: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
) -> tuple[int, float]:
    """Exact 1-medoid solver via reverse-triangle-inequality `trimed` pruning.

    Strictly gated on certified metrics (`euclidean`, `manhattan`, `chebyshev`, or
    symmetric zero-diagonal triangle-inequality-checked `precomputed` with `is_metric=True`).
    Raises `ValueError` for `sqeuclidean`, `cosine`, or `is_metric=False`.
    """
    is_metric_dissimilarity(metric)

    if metric == "precomputed":
        D = validate_dissimilarity_matrix(X_cluster_or_D, name="D")
        certified = validate_metric_certification("precomputed", is_metric, D=D, spot_check=True)
        if not certified:
            raise ValueError(
                "trimed_1medoid requires a certified metric (is_metric=True); "
                f"got metric={metric!r}, is_metric={is_metric!r}"
            )
        w = _resolve_weights(weights, sample_weight, D.shape[0])
        return _trimed_precomputed(D, w)

    certified = validate_metric_certification(metric, is_metric, D=None, spot_check=False)
    if not certified:
        raise ValueError(
            "trimed_1medoid requires a certified metric (is_metric=True); "
            f"got metric={metric!r}, is_metric={is_metric!r}"
        )

    X = validate_features(X_cluster_or_D, name="X_cluster", dtype=None)
    m = X.shape[0]
    w = _resolve_weights(weights, sample_weight, m)

    if m == 1:
        return 0, 0.0
    if m == 2:
        d01 = float(simd_pairwise_distances(X[0:1], X[1:2], metric=metric, dtype=np.float64)[0, 0])
        c0 = float(w[1] * d01)
        c1 = float(w[0] * d01)
        return (0, c0) if c0 <= c1 else (1, c1)

    X_u, w_u, first_idx, _ = deduplicate_weighted_rows(X, w)
    u = X_u.shape[0]
    if u == 1:
        return int(first_idx[0]), 0.0
    if u < m:
        best_u, best_cost = _trimed_features(X_u, w_u, metric=metric, device=device)
        return int(first_idx[best_u]), best_cost

    return _trimed_features(X, w, metric=metric, device=device)


def batched_1medoid_exact(
    X_or_D: np.ndarray,
    offsets: np.ndarray,
    ordered_idx: np.ndarray,
    metric: str = "euclidean",
    is_metric: bool = True,
    weights: Optional[np.ndarray] = None,
    max_cluster_size: int = 512,
    fallback_trimed: bool = False,
    device: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-kernel parallel exact 1-medoid over CSR-packed clusters `(offsets, ordered_idx)`.

    Returns `(best_medoids, best_costs, handled_mask)` where `best_medoids` holds global point
    indices in `[0, n)` (`-1` when `m_j == 0` or `not handled_mask[j]`).
    Strictly gated on `is_metric=True` certified metrics.
    """
    is_metric_dissimilarity(metric)
    if isinstance(max_cluster_size, (bool, np.bool_)) or not isinstance(
        max_cluster_size, (int, np.integer)
    ):
        raise ValueError(f"max_cluster_size must be an integer >= 1, got {max_cluster_size!r}")
    max_sz = int(max_cluster_size)
    if max_sz < 1:
        raise ValueError(f"max_cluster_size must be >= 1, got {max_sz}")

    if metric == "precomputed":
        D = validate_dissimilarity_matrix(X_or_D, name="D")
        certified = validate_metric_certification("precomputed", is_metric, D=D, spot_check=True)
        if not certified:
            raise ValueError(
                "batched_1medoid_exact requires a certified metric (is_metric=True); "
                f"got metric={metric!r}, is_metric={is_metric!r}"
            )
        arr = D
        n = D.shape[0]
    else:
        certified = validate_metric_certification(metric, is_metric, D=None, spot_check=False)
        if not certified:
            raise ValueError(
                "batched_1medoid_exact requires a certified metric (is_metric=True); "
                f"got metric={metric!r}, is_metric={is_metric!r}"
            )
        X = validate_features(X_or_D, name="X", dtype=None)
        arr = X
        n = X.shape[0]

    off_arr = np.asarray(offsets)
    ord_arr = np.asarray(ordered_idx)
    if off_arr.ndim != 1 or len(off_arr) < 1 or not np.issubdtype(off_arr.dtype, np.integer):
        raise ValueError("offsets must be a non-empty 1D integer array of length k + 1")
    if ord_arr.ndim != 1 or not np.issubdtype(ord_arr.dtype, np.integer):
        raise ValueError("ordered_idx must be a 1D integer array")
    off64 = np.ascontiguousarray(off_arr, dtype=np.int64)
    ord64 = np.ascontiguousarray(ord_arr, dtype=np.int64)
    if int(off64[0]) != 0 or np.any(off64[1:] < off64[:-1]):
        raise ValueError("offsets must start at 0 and be non-decreasing")
    if int(off64[-1]) > len(ord64):
        raise ValueError("offsets[-1] exceeds len(ordered_idx)")
    if int(off64[-1]) > 0:
        used = ord64[: int(off64[-1])]
        if np.any((used < 0) | (used >= n)):
            raise ValueError("ordered_idx contains out-of-range point indices")

    w = _resolve_weights(weights, sample_weight, n)
    best_medoids, best_costs, handled_mask = batched_1medoid_small(
        arr, off64, ord64, w, metric=metric, max_cluster_size=max_sz
    )

    if fallback_trimed:
        k = len(off64) - 1
        for j in range(k):
            if handled_mask[j]:
                continue
            s, e = int(off64[j]), int(off64[j + 1])
            if e - s <= max_sz:
                continue
            members = ord64[s:e]
            w_m = w[members]
            if float(np.sum(w_m)) <= 0.0:
                best_medoids[j] = int(members[0])
                best_costs[j] = 0.0
                handled_mask[j] = True
                continue
            if metric == "precomputed":
                local_idx, local_cost = _trimed_precomputed(arr[np.ix_(members, members)], w_m)
            else:
                X_m = arr[members]
                X_u, w_u, first_idx, _ = deduplicate_weighted_rows(X_m, w_m)
                u = X_u.shape[0]
                if u == 1:
                    local_idx, local_cost = int(first_idx[0]), 0.0
                elif u < len(members):
                    lu, local_cost = _trimed_features(X_u, w_u, metric=metric, device=device)
                    local_idx = int(first_idx[lu])
                else:
                    local_idx, local_cost = _trimed_features(X_m, w_m, metric=metric, device=device)
            best_medoids[j] = int(members[local_idx])
            best_costs[j] = float(local_cost)
            handled_mask[j] = True

    return best_medoids, best_costs, handled_mask


__all__ = [
    "trimed_1medoid",
    "batched_1medoid_exact",
]
