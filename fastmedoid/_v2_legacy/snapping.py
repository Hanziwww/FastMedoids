# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Full-X geometric, coordinate-median, and metric medoid snapping (FE-8)."""

from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np

try:
    import numba as nb

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    nb = None
    _HAS_NUMBA = False

from fastmedoid._v2_legacy.backends.gemm_tiled import (
    GpuTileContext,
    _prepare_cosine_unit,
    tiled_pairwise_distances,
)
from fastmedoid._v2_legacy.metrics import (
    is_metric_dissimilarity,
    validate_dissimilarity_matrix,
    validate_features,
    validate_k,
    validate_metric_certification,
    validate_rng,
    validate_weights,
)
from fastmedoid._v2_legacy.pruning import trimed_1medoid


def _resolve_weights(
    weights: Optional[np.ndarray],
    sample_weight: Optional[np.ndarray],
    n: int,
) -> np.ndarray:
    if weights is not None and sample_weight is not None and weights is not sample_weight:
        raise ValueError("Pass only one of 'weights' or 'sample_weight'")
    raw = sample_weight if weights is None else weights
    return validate_weights(raw, n)


if _HAS_NUMBA:

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _weighted_coordinate_median_numba(
        X_c: np.ndarray,
        w: np.ndarray,
        half_w: float,
        out: np.ndarray,
    ) -> None:
        m, d = X_c.shape
        for u in nb.prange(d):
            col = np.empty(m, dtype=np.float64)
            for r in range(m):
                col[r] = X_c[r, u]
            order = np.argsort(col, kind="mergesort")
            cw = 0.0
            chosen = order[m - 1]
            for r in range(m):
                cw += w[order[r]]
                if cw >= half_w:
                    chosen = order[r]
                    break
            out[u] = col[chosen]

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _chunked_max_dist_numba(X_c: np.ndarray, mu: np.ndarray) -> float:
        m, d = X_c.shape
        scale = 0.0
        for r0 in range(0, m, 4096):
            r1 = m if r0 + 4096 > m else r0 + 4096
            blk_n = r1 - r0
            blk_d = np.empty(blk_n, dtype=np.float64)
            for i in nb.prange(blk_n):
                row = r0 + i
                sq = 0.0
                for u in range(d):
                    diff = X_c[row, u] - mu[u]
                    sq += diff * diff
                blk_d[i] = math.sqrt(sq)
            for i in range(blk_n):
                if blk_d[i] > scale:
                    scale = blk_d[i]
        return scale

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _chunked_l2_objective_numba(
        X_c: np.ndarray,
        w: np.ndarray,
        z: np.ndarray,
    ) -> float:
        m, d = X_c.shape
        total = 0.0
        for r0 in range(0, m, 4096):
            r1 = m if r0 + 4096 > m else r0 + 4096
            blk_n = r1 - r0
            blk_w = np.empty(blk_n, dtype=np.float64)
            for i in nb.prange(blk_n):
                row = r0 + i
                wi = w[row]
                if wi == 0.0:
                    blk_w[i] = 0.0
                else:
                    sq = 0.0
                    for u in range(d):
                        diff = X_c[row, u] - z[u]
                        sq += diff * diff
                    blk_w[i] = wi * math.sqrt(sq)
            for i in range(blk_n):
                total += blk_w[i]
        return total

    @nb.njit(fastmath=False, cache=True)
    def _weiszfeld_irls_seq_numba(
        X_c: np.ndarray,
        w: np.ndarray,
        z_init: np.ndarray,
        tau0: float,
        tol_f: float,
        scale: float,
        max_it: int,
    ) -> np.ndarray:
        m, d = X_c.shape
        z = z_init.copy()
        grad_sum = np.empty(d, dtype=np.float64)
        for _ in range(max_it):
            eta = 0.0
            sum_inv = 0.0
            for u in range(d):
                grad_sum[u] = 0.0
            for r0 in range(0, m, 4096):
                r1 = m if r0 + 4096 > m else r0 + 4096
                for row in range(r0, r1):
                    sq = 0.0
                    for u in range(d):
                        diff = X_c[row, u] - z[u]
                        sq += diff * diff
                    dist = math.sqrt(sq)
                    wi = w[row]
                    if dist <= tau0:
                        eta += wi
                    elif wi != 0.0:
                        inv_d = wi / dist
                        sum_inv += inv_d
                        for u in range(d):
                            grad_sum[u] += inv_d * (X_c[row, u] - z[u])
            if sum_inv <= 0.0:
                return z
            r_sq = 0.0
            for u in range(d):
                r_sq += grad_sum[u] * grad_sum[u]
            r_z = math.sqrt(r_sq)
            if r_z <= eta:
                return z
            gamma = eta / r_z
            coeff = (1.0 - gamma) / sum_inv
            step_sq = 0.0
            for u in range(d):
                dz = coeff * grad_sum[u]
                z[u] += dz
                step_sq += dz * dz
            if math.sqrt(step_sq) <= tol_f * scale:
                break
        return z

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _weiszfeld_irls_par_numba(
        X_c: np.ndarray,
        w: np.ndarray,
        z_init: np.ndarray,
        tau0: float,
        tol_f: float,
        scale: float,
        max_it: int,
    ) -> np.ndarray:
        m, d = X_c.shape
        z = z_init.copy()
        n_tasks = 16
        sub_eta = np.empty(n_tasks, dtype=np.float64)
        sub_inv = np.empty(n_tasks, dtype=np.float64)
        sub_grad = np.empty((n_tasks, d), dtype=np.float64)
        grad_sum = np.empty(d, dtype=np.float64)

        for _ in range(max_it):
            eta = 0.0
            sum_inv = 0.0
            for u in range(d):
                grad_sum[u] = 0.0

            for r0 in range(0, m, 4096):
                r1 = m if r0 + 4096 > m else r0 + 4096
                blk_n = r1 - r0
                tasks = n_tasks if blk_n >= n_tasks else blk_n
                for tid in nb.prange(tasks):
                    s0 = r0 + (blk_n * tid) // tasks
                    s1 = r0 + (blk_n * (tid + 1)) // tasks
                    l_eta = 0.0
                    l_inv = 0.0
                    for u in range(d):
                        sub_grad[tid, u] = 0.0
                    for row in range(s0, s1):
                        sq = 0.0
                        for u in range(d):
                            diff = X_c[row, u] - z[u]
                            sq += diff * diff
                        dist = math.sqrt(sq)
                        wi = w[row]
                        if dist <= tau0:
                            l_eta += wi
                        elif wi != 0.0:
                            inv_d = wi / dist
                            l_inv += inv_d
                            for u in range(d):
                                sub_grad[tid, u] += inv_d * (X_c[row, u] - z[u])
                    sub_eta[tid] = l_eta
                    sub_inv[tid] = l_inv

                for tid in range(tasks):
                    eta += sub_eta[tid]
                    sum_inv += sub_inv[tid]
                    for u in range(d):
                        grad_sum[u] += sub_grad[tid, u]

            if sum_inv <= 0.0:
                return z
            r_sq = 0.0
            for u in range(d):
                r_sq += grad_sum[u] * grad_sum[u]
            r_z = math.sqrt(r_sq)
            if r_z <= eta:
                return z
            gamma = eta / r_z
            coeff = (1.0 - gamma) / sum_inv
            step_sq = 0.0
            for u in range(d):
                dz = coeff * grad_sum[u]
                z[u] += dz
                step_sq += dz * dz
            if math.sqrt(step_sq) <= tol_f * scale:
                break
        return z


def _coordinate_median_impl(
    X_c: np.ndarray,
    w: np.ndarray,
    use_numba: bool = True,
) -> np.ndarray:
    m, d = X_c.shape
    half_w = 0.5 * float(np.sum(w))
    out = np.empty(d, dtype=np.float64)
    if use_numba and _HAS_NUMBA:
        _weighted_coordinate_median_numba(
            np.ascontiguousarray(X_c, dtype=np.float64),
            np.ascontiguousarray(w, dtype=np.float64),
            half_w,
            out,
        )
        return out
    for u in range(d):
        col = X_c[:, u]
        order = np.argsort(col, kind="mergesort")
        cw = np.cumsum(w[order])
        idx = int(np.searchsorted(cw, half_w, side="left"))
        if idx >= m:
            idx = m - 1
        out[u] = col[order[idx]]
    return out


def coordinate_median(
    X_cluster: np.ndarray,
    weights: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact weighted or unweighted L1 coordinate-wise median of `X_cluster`."""
    X_c = validate_features(X_cluster, name="X_cluster", dtype=np.float64)
    m, _ = X_c.shape
    w = _resolve_weights(weights, sample_weight, m)

    if m == 1:
        return X_c[0].copy()

    if weights is None and sample_weight is None:
        return np.median(X_c, axis=0).astype(np.float64, copy=False)

    return _coordinate_median_impl(X_c, w, use_numba=True)


def _chunked_l2_objective(
    X_c: np.ndarray,
    w: np.ndarray,
    z: np.ndarray,
    chunk_size: int = 4096,
    use_numba: bool = True,
) -> float:
    if use_numba and _HAS_NUMBA and chunk_size == 4096:
        return float(
            _chunked_l2_objective_numba(
                np.ascontiguousarray(X_c, dtype=np.float64),
                np.ascontiguousarray(w, dtype=np.float64),
                np.ascontiguousarray(z, dtype=np.float64),
            )
        )
    m = X_c.shape[0]
    total = 0.0
    for r0 in range(0, m, chunk_size):
        r1 = min(m, r0 + chunk_size)
        dists = np.linalg.norm(X_c[r0:r1] - z, axis=1)
        total += float(np.dot(w[r0:r1], dists))
    return total


def _weiszfeld_core(
    X_c: np.ndarray,
    w: np.ndarray,
    tol_f: float,
    max_it: int,
    use_numba: bool = True,
) -> np.ndarray:
    m, d = X_c.shape
    if m == 1:
        return X_c[0].copy()

    X64 = np.ascontiguousarray(X_c, dtype=np.float64)
    w64 = np.ascontiguousarray(w, dtype=np.float64)
    w_tot = float(np.sum(w64))
    ref0 = X64[0]
    mu = ref0 + (w64 @ (X64 - ref0)) / w_tot

    use_nb = bool(use_numba and _HAS_NUMBA)
    chunk_size = 4096
    if use_nb:
        scale = float(_chunked_max_dist_numba(X64, mu))
    else:
        scale = 0.0
        for r0 in range(0, m, chunk_size):
            r1 = min(m, r0 + chunk_size)
            blk_max = float(np.max(np.linalg.norm(X64[r0:r1] - mu, axis=1)))
            if blk_max > scale:
                scale = blk_max

    if scale == 0.0:
        return mu.copy()

    tau0 = 1e-12 * scale
    coord_med = _coordinate_median_impl(X64, w64, use_numba=use_nb)
    f_mu = _chunked_l2_objective(X64, w64, mu, chunk_size=chunk_size, use_numba=use_nb)
    f_coord = _chunked_l2_objective(X64, w64, coord_med, chunk_size=chunk_size, use_numba=use_nb)
    z = coord_med.copy() if f_coord <= f_mu else mu.copy()

    if use_nb:
        if m * d < 32_768:
            return _weiszfeld_irls_seq_numba(X64, w64, z, tau0, tol_f, scale, max_it)
        return _weiszfeld_irls_par_numba(X64, w64, z, tau0, tol_f, scale, max_it)

    for _ in range(max_it):
        eta = 0.0
        sum_inv = 0.0
        grad_sum = np.zeros(d, dtype=np.float64)

        for r0 in range(0, m, chunk_size):
            r1 = min(m, r0 + chunk_size)
            X_blk = X64[r0:r1]
            w_blk = w64[r0:r1]
            diff = X_blk - z
            dist = np.linalg.norm(diff, axis=1)
            hit = dist <= tau0
            if np.any(hit):
                eta += float(np.sum(w_blk[hit]))
            nh = ~hit
            if np.any(nh):
                inv_d = w_blk[nh] / dist[nh]
                sum_inv += float(np.sum(inv_d))
                grad_sum += inv_d @ diff[nh]

        if sum_inv <= 0.0:
            return z

        r_z = float(np.linalg.norm(grad_sum))
        if r_z <= eta:
            return z

        gamma = eta / r_z
        delta_z = ((1.0 - gamma) / sum_inv) * grad_sum
        step = float(np.linalg.norm(delta_z))
        z = z + delta_z
        if step <= tol_f * scale:
            break

    return z


def weiszfeld_geometric_median(
    X_cluster: np.ndarray,
    weights: Optional[np.ndarray] = None,
    tol: float = 1e-7,
    max_iter: int = 100,
    sample_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Vardi-Zhang (2000) regularized Weiszfeld IRLS geometric median for L2."""
    X_c = validate_features(X_cluster, name="X_cluster", dtype=np.float64)
    m, _ = X_c.shape
    w = _resolve_weights(weights, sample_weight, m)

    if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, (int, float, np.number)):
        raise ValueError(f"tol must be a positive float, got {type(tol).__name__}")
    tol_f = float(tol)
    if not np.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tol must be positive and finite, got {tol!r}")

    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, (int, np.integer)):
        raise ValueError(f"max_iter must be a positive integer, got {type(max_iter).__name__}")
    max_it = int(max_iter)
    if max_it < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_it}")

    return _weiszfeld_core(X_c, w, tol_f, max_it, use_numba=True)


def _top_r_to_center(
    X_m: np.ndarray,
    center: np.ndarray,
    metric: str,
    r: int,
) -> np.ndarray:
    """Return up to `r` local indices in `X_m` closest to continuous `center`."""
    m = X_m.shape[0]
    r_eff = min(r, m)
    d_to_g = np.empty(m, dtype=np.float64)
    chunk_size = 4096

    if metric == "euclidean":
        for r0 in range(0, m, chunk_size):
            r1 = min(m, r0 + chunk_size)
            diff = np.asarray(X_m[r0:r1], dtype=np.float64) - center
            d_to_g[r0:r1] = np.einsum("ij,ij->i", diff, diff)
    elif metric == "sqeuclidean":
        for r0 in range(0, m, chunk_size):
            r1 = min(m, r0 + chunk_size)
            diff = np.asarray(X_m[r0:r1], dtype=np.float64) - center
            d_to_g[r0:r1] = np.einsum("ij,ij->i", diff, diff)
    elif metric == "manhattan":
        for r0 in range(0, m, chunk_size):
            r1 = min(m, r0 + chunk_size)
            diff = np.asarray(X_m[r0:r1], dtype=np.float64) - center
            d_to_g[r0:r1] = np.sum(np.abs(diff), axis=1)
    else:
        raise ValueError(f"Unsupported continuous center metric {metric!r}")

    if r_eff >= m:
        return np.arange(m, dtype=np.int64)
    return np.argpartition(d_to_g, r_eff - 1)[:r_eff].astype(np.int64, copy=False)


def _select_best_candidate(
    X_m: np.ndarray,
    w_m: np.ndarray,
    X_all: np.ndarray,
    cands: np.ndarray,
    metric: str,
    device: str,
) -> int:
    """Evaluate exact weighted cluster cost over `cands` and return best global index."""
    D_cand = tiled_pairwise_distances(
        X_m, X_all[cands], metric=metric, device=device, center=True
    )
    costs = w_m @ np.asarray(D_cand, dtype=np.float64)
    return int(cands[int(np.argmin(costs))])


def snap_clusters_to_medoids(
    X: np.ndarray,
    labels: np.ndarray,
    current_medoids: np.ndarray,
    metric: str = "euclidean",
    top_r: int = 8,
    weights: Optional[np.ndarray] = None,
    is_metric: Optional[bool] = None,
    rng: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Snap each cluster to an optimal or top-r discrete medoid in full `X`.

    Guarantees `k` unique indices in `[0, n)` and monotone non-increasing intra-cluster
    cost whenever `current_medoids[j]` belongs to cluster `j`.
    """
    is_metric_dissimilarity(metric)

    if metric == "precomputed":
        D_mat = validate_dissimilarity_matrix(X, name="D")
        n = D_mat.shape[0]
        X_arr = None
        certified = validate_metric_certification("precomputed", is_metric, D=D_mat, spot_check=True)
    else:
        X_arr = validate_features(X, name="X", dtype=None)
        n = X_arr.shape[0]
        D_mat = None
        certified = validate_metric_certification(metric, is_metric, D=None, spot_check=False)

    w = _resolve_weights(weights, sample_weight, n)
    rng_gen = validate_rng(rng)

    if isinstance(top_r, (bool, np.bool_)) or not isinstance(top_r, (int, np.integer)):
        raise ValueError(f"top_r must be an integer >= 1, got {type(top_r).__name__}")
    r_int = int(top_r)
    if r_int < 1:
        raise ValueError(f"top_r must be >= 1, got {r_int}")

    meds_raw = np.asarray(current_medoids)
    if meds_raw.ndim != 1 or np.issubdtype(meds_raw.dtype, np.bool_) or not np.issubdtype(
        meds_raw.dtype, np.integer
    ):
        raise ValueError("current_medoids must be a 1D integer array")
    k_int = validate_k(len(meds_raw), n)
    meds = meds_raw.astype(np.int64, copy=False)
    if np.any((meds < 0) | (meds >= n)) or len(np.unique(meds)) != k_int:
        raise ValueError("current_medoids must contain k unique indices in [0, n)")

    lbl_raw = np.asarray(labels)
    if (
        lbl_raw.ndim != 1
        or lbl_raw.shape[0] != n
        or np.issubdtype(lbl_raw.dtype, np.bool_)
        or not np.issubdtype(lbl_raw.dtype, np.integer)
    ):
        raise ValueError(f"labels must be a 1D integer array of shape ({n},)")
    lbls = lbl_raw.astype(np.int64, copy=False)
    if np.any((lbls < 0) | (lbls >= k_int)):
        raise ValueError(f"labels entries must lie in [0, {k_int})")

    # Group cluster members in one O(n) pass
    order = np.argsort(lbls, kind="mergesort")
    sorted_lbls = lbls[order]
    counts = np.bincount(sorted_lbls, minlength=k_int)
    starts = np.empty(k_int + 1, dtype=np.int64)
    starts[0] = 0
    np.cumsum(counts, out=starts[1:])

    out_medoids = np.full(k_int, -1, dtype=np.int64)
    chosen = np.zeros(n, dtype=bool)
    empty_slots: list[int] = []

    # Pass 1: snap non-empty clusters
    for j in range(k_int):
        members = order[starts[j] : starts[j + 1]]
        if len(members) == 0:
            empty_slots.append(j)
            continue

        avail_mask = ~chosen[members]
        if not np.any(avail_mask):
            empty_slots.append(j)
            continue
        members_avail = members[avail_mask]

        if len(members) == 1:
            m_idx = int(members_avail[0])
            out_medoids[j] = m_idx
            chosen[m_idx] = True
            continue

        cur_m = int(meds[j])
        cur_in_avail = bool(np.any(members_avail == cur_m))

        if float(np.sum(w[members])) <= 0.0:
            best_idx = cur_m if cur_in_avail else int(members_avail[0])
            out_medoids[j] = best_idx
            chosen[best_idx] = True
            continue

        if metric == "precomputed":
            assert D_mat is not None
            if certified and len(members_avail) == len(members):
                local_best, _ = trimed_1medoid(
                    D_mat[np.ix_(members, members)],
                    metric="precomputed",
                    is_metric=True,
                    weights=w[members],
                )
                best_idx = int(members[local_best])
            else:
                if len(members_avail) <= 512:
                    cands = members_avail
                else:
                    sample_n = min(64, len(members_avail))
                    cands = rng_gen.choice(members_avail, size=sample_n, replace=False).astype(
                        np.int64, copy=False
                    )
                    if cur_in_avail and not np.any(cands == cur_m):
                        cands = np.append(cands, cur_m)
                D_sub = D_mat[np.ix_(members, cands)]
                costs = w[members] @ D_sub
                best_idx = int(cands[int(np.argmin(costs))])

            out_medoids[j] = best_idx
            chosen[best_idx] = True
            continue

        assert X_arr is not None
        X_m = X_arr[members]
        w_m = w[members]

        if metric == "chebyshev":
            if certified and len(members_avail) == len(members):
                local_best, _ = trimed_1medoid(
                    X_m, metric="chebyshev", is_metric=True, weights=w_m, device=device
                )
                best_idx = int(members[local_best])
            else:
                if len(members_avail) <= 512:
                    cands = members_avail
                else:
                    sample_n = min(64, len(members_avail))
                    cands = rng_gen.choice(members_avail, size=sample_n, replace=False).astype(
                        np.int64, copy=False
                    )
                    if cur_in_avail and not np.any(cands == cur_m):
                        cands = np.append(cands, cur_m)
                best_idx = _select_best_candidate(
                    X_m, w_m, X_arr, cands, metric=metric, device=device
                )
        elif metric == "euclidean":
            g = weiszfeld_geometric_median(X_m, weights=w_m)
            local_r = _top_r_to_center(X_arr[members_avail], g, metric="euclidean", r=r_int)
            cands = members_avail[local_r]
            if cur_in_avail and not np.any(cands == cur_m):
                cands = np.append(cands, cur_m)
            best_idx = _select_best_candidate(
                X_m, w_m, X_arr, cands, metric="euclidean", device=device
            )
        elif metric == "manhattan":
            g = coordinate_median(X_m, weights=w_m)
            local_r = _top_r_to_center(X_arr[members_avail], g, metric="manhattan", r=r_int)
            cands = members_avail[local_r]
            if cur_in_avail and not np.any(cands == cur_m):
                cands = np.append(cands, cur_m)
            best_idx = _select_best_candidate(
                X_m, w_m, X_arr, cands, metric="manhattan", device=device
            )
        elif metric == "sqeuclidean":
            X_m64 = np.asarray(X_m, dtype=np.float64)
            ref0 = X_m64[0]
            w_m_sum = float(np.sum(w_m))
            mu_j = ref0 + (w_m @ (X_m64 - ref0)) / w_m_sum
            m_avail = len(members_avail)
            d_to_mu = np.empty(m_avail, dtype=np.float64)
            chunk_size = 4096
            for r0 in range(0, m_avail, chunk_size):
                r1 = min(m_avail, r0 + chunk_size)
                diff = np.asarray(X_arr[members_avail[r0:r1]], dtype=np.float64) - mu_j
                d_to_mu[r0:r1] = np.einsum("ij,ij->i", diff, diff)
            best_idx = int(members_avail[int(np.argmin(d_to_mu))])
        elif metric == "cosine":
            X_avail64 = np.asarray(X_arr[members_avail], dtype=np.float64)
            U_avail, zero_avail = _prepare_cosine_unit(X_avail64)
            if len(members_avail) == len(members):
                U_m, zero_m = U_avail, zero_avail
            else:
                U_m, zero_m = _prepare_cosine_unit(np.asarray(X_m, dtype=np.float64))

            w_j = float(np.sum(w_m))
            w_j_plus = float(np.sum(w_m[~zero_m])) if np.any(~zero_m) else 0.0
            v_bar = w_m @ U_m

            nz_local = np.where(~zero_avail)[0]
            z_local = np.where(zero_avail)[0]

            if len(nz_local) == 0:
                best_idx = cur_m if cur_in_avail else int(members_avail[0])
            elif len(z_local) == 0:
                dots = U_avail @ v_bar
                best_idx = int(members_avail[int(np.argmax(dots))])
            else:
                dots_nz = U_avail[nz_local] @ v_bar
                best_nz_pos = int(np.argmax(dots_nz))
                c_plus = int(members_avail[nz_local[best_nz_pos]])
                c_zero = (
                    cur_m
                    if (cur_in_avail and bool(zero_avail[int(np.where(members_avail == cur_m)[0][0])]))
                    else int(members_avail[z_local[0]])
                )
                e_plus = w_j - float(dots_nz[best_nz_pos])
                e_zero = w_j_plus
                if abs(e_zero - e_plus) <= 1e-12 * max(1.0, w_j):
                    best_idx = _select_best_candidate(
                        X_m,
                        w_m,
                        X_arr,
                        np.array([c_plus, c_zero], dtype=np.int64),
                        metric="cosine",
                        device=device,
                    )
                else:
                    best_idx = c_zero if e_zero < e_plus else c_plus
        else:
            raise ValueError(f"Unsupported metric {metric!r}")

        out_medoids[j] = best_idx
        chosen[best_idx] = True

    # Pass 2: re-seed empty/collapsed clusters to unchosen points maximizing w_o * d1(o)
    if empty_slots:
        valid_meds = out_medoids[out_medoids >= 0]
        if len(valid_meds) == 0:
            for slot_pos, j in enumerate(empty_slots):
                out_medoids[j] = slot_pos
            return out_medoids

        if metric == "precomputed":
            assert D_mat is not None
            d1 = np.min(D_mat[:, valid_meds], axis=1)
            for j in empty_slots:
                avail = np.where(~chosen)[0]
                scores = w[avail] * np.maximum(d1[avail], 0.0)
                if float(np.max(scores)) > 0.0:
                    best_o = int(avail[int(np.argmax(scores))])
                elif float(np.max(d1[avail])) > 0.0:
                    best_o = int(avail[int(np.argmax(d1[avail]))])
                else:
                    best_o = int(avail[0])
                out_medoids[j] = best_o
                chosen[best_o] = True
                d1 = np.minimum(d1, D_mat[:, best_o])
        else:
            assert X_arr is not None
            ctx = GpuTileContext(X_arr, metric=metric, device=device)
            m_blk = 32768 if ctx.device == "cuda" else 4096
            d1 = np.empty(n, dtype=np.float64)
            for r0 in range(0, n, m_blk):
                r1 = min(n, r0 + m_blk)
                tile = ctx.eval_tile(r0, r1, valid_meds, zero_self=True)
                d1[r0:r1] = np.maximum(np.min(tile, axis=1), 0.0)

            col_buf = np.empty(1, dtype=np.int64)
            for j in empty_slots:
                avail = np.where(~chosen)[0]
                scores = w[avail] * d1[avail]
                if float(np.max(scores)) > 0.0:
                    best_o = int(avail[int(np.argmax(scores))])
                elif float(np.max(d1[avail])) > 0.0:
                    best_o = int(avail[int(np.argmax(d1[avail]))])
                else:
                    best_o = int(avail[0])
                out_medoids[j] = best_o
                chosen[best_o] = True
                col_buf[0] = best_o
                for r0 in range(0, n, m_blk):
                    r1 = min(n, r0 + m_blk)
                    tile_new = np.maximum(ctx.eval_tile(r0, r1, col_buf, zero_self=True)[:, 0], 0.0)
                    d1[r0:r1] = np.minimum(d1[r0:r1], tile_new)

    return out_medoids


__all__ = [
    "coordinate_median",
    "weiszfeld_geometric_median",
    "snap_clusters_to_medoids",
]
