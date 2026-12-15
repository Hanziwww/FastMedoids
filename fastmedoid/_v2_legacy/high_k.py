# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""High-k medoids pipeline: SplitMerge-HighK (divisive D^p-tree, batched/exact r<=2 1-medoid, k-NN SWAP, Theorem 8 teleport)."""

from __future__ import annotations

import heapq
from typing import Optional, Union

import numpy as np

from fastmedoid._v2_legacy.backends import simd_kernels
from fastmedoid._v2_legacy.backends.gemm_tiled import _prepare_cosine_unit
from fastmedoid._v2_legacy.coreset import d1_seeding
from fastmedoid._v2_legacy.exact import (
    _PrecomputedProvider,
    _TiledFeatureProvider,
    _build_provider,
    _compute_removal_losses,
    _refresh_nearest_two_after_swap,
    _solve_regime0,
    batched_faster_pam,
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
from fastmedoid._v2_legacy.pruning import batched_1medoid_exact, trimed_1medoid
from fastmedoid._v2_legacy.snapping import snap_clusters_to_medoids
from fastmedoid._v2_legacy.types import MedoidResult

try:
    import numba as nb

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    nb = None
    _HAS_NUMBA = False


def _has_numba() -> bool:
    return bool(_HAS_NUMBA and simd_kernels._HAS_NUMBA and nb is not None)


if _HAS_NUMBA:

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _compute_true_swap_delta_numba(
        d_cand: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        w: np.ndarray,
        slot: int,
    ) -> float:
        total = 0.0
        n = d_cand.shape[0]
        for o in nb.prange(n):
            dc = d_cand[o]
            if n1[o] == slot:
                m_val = dc if dc < d2[o] else d2[o]
                total += w[o] * (m_val - d1[o])
            elif dc < d1[o]:
                total += w[o] * (dc - d1[o])
        return total

    @nb.njit(fastmath=False, cache=True)
    def _exact_2medoid_small_numba(D_u: np.ndarray, w_u: np.ndarray) -> tuple[int, int, float]:
        u = D_u.shape[0]
        m_c = D_u.shape[1]
        if m_c < 2:
            return -1, -1, np.inf
        best_p1 = 0
        best_p2 = 1
        best_cost = np.inf
        for p1 in range(m_c - 1):
            for p2 in range(p1 + 1, m_c):
                acc = 0.0
                for o in range(u):
                    wo = w_u[o]
                    if wo == 0.0:
                        continue
                    v1 = D_u[o, p1]
                    v2 = D_u[o, p2]
                    acc += wo * (v1 if v1 < v2 else v2)
                if acc < best_cost:
                    best_cost = acc
                    best_p1 = p1
                    best_p2 = p2
        return best_p1, best_p2, best_cost


def _exact_2medoid_small_numpy(D_u: np.ndarray, w_u: np.ndarray) -> tuple[int, int, float]:
    m_c = D_u.shape[1]
    if m_c < 2:
        return -1, -1, float(np.inf)
    best_p1 = 0
    best_p2 = 1
    best_cost = float(np.inf)
    for p1 in range(m_c - 1):
        col1 = D_u[:, p1 : p1 + 1]
        mins = np.minimum(col1, D_u[:, p1 + 1 :])
        costs = w_u @ mins
        loc_j = int(np.argmin(costs))
        c_val = float(costs[loc_j])
        if c_val < best_cost:
            best_cost = c_val
            best_p1 = p1
            best_p2 = p1 + 1 + loc_j
    return best_p1, best_p2, best_cost


def _exact_2medoid_small(D_u: np.ndarray, w_u: np.ndarray) -> tuple[int, int, float]:
    if _has_numba():
        return _exact_2medoid_small_numba(np.ascontiguousarray(D_u, dtype=np.float64), np.ascontiguousarray(w_u, dtype=np.float64))
    return _exact_2medoid_small_numpy(np.asarray(D_u, dtype=np.float64), np.asarray(w_u, dtype=np.float64))


def _compute_true_swap_delta(
    d_cand: np.ndarray,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    w: np.ndarray,
    slot: int,
) -> float:
    if _HAS_NUMBA and len(d_cand) >= 1024:
        return float(_compute_true_swap_delta_numba(d_cand, n1, d1, d2, w, int(slot)))
    return float(
        np.sum(
            np.where(
                n1 == slot,
                w * (np.minimum(d_cand, d2) - d1),
                w * np.minimum(0.0, d_cand - d1),
            ),
            dtype=np.float64,
        )
    )


def _can_use_cpu_direct(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    X_arr: Optional[np.ndarray],
    metric: str,
) -> bool:
    if provider.is_precomputed or X_arr is None:
        return False
    ctx = provider.ctx
    if ctx.device != "cpu":
        return False
    if metric in ("manhattan", "chebyshev"):
        return True
    return X_arr.shape[1] <= 64 and getattr(ctx, "_repair_enabled", True)


def _eval_subset_direct(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    X_arr: Optional[np.ndarray],
    metric: str,
    rows: np.ndarray,
    cols: np.ndarray,
) -> np.ndarray:
    rows_arr = np.asarray(rows, dtype=np.int64)
    cols_arr = np.asarray(cols, dtype=np.int64)
    if len(rows_arr) == 0 or len(cols_arr) == 0:
        return np.empty((len(rows_arr), len(cols_arr)), dtype=np.float64)
    if _can_use_cpu_direct(provider, X_arr, metric):
        assert X_arr is not None
        provider.evals += len(rows_arr) * len(cols_arr)
        if metric == "cosine":
            U64 = provider.ctx.U64
            z_mask = provider.ctx.zero_mask
            assert U64 is not None and z_mask is not None
            U_r = np.ascontiguousarray(U64[rows_arr])
            z_r = np.ascontiguousarray(z_mask[rows_arr])
            U_c = np.ascontiguousarray(U64[cols_arr])
            z_c = np.ascontiguousarray(z_mask[cols_arr])
            if simd_kernels._HAS_NUMBA:
                out = np.empty((len(rows_arr), len(cols_arr)), dtype=np.float64)
                simd_kernels.cosine_pairwise_numba(U_r, z_r, U_c, z_c, out)
            else:
                out = simd_kernels.cosine_pairwise_numpy(U_r, z_r, U_c, z_c)
        else:
            out = simd_kernels.simd_pairwise_distances(
                X_arr[rows_arr],
                X_arr[cols_arr],
                metric=metric,
                dtype=np.float64,
            )
        out[rows_arr[:, None] == cols_arr[None, :]] = 0.0
        return out
    return provider.row_subset_cols(rows_arr, cols_arr)


def _eval_col_direct(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    X_arr: Optional[np.ndarray],
    metric: str,
    col_idx: int,
) -> np.ndarray:
    if _can_use_cpu_direct(provider, X_arr, metric):
        assert X_arr is not None
        n = provider.n
        provider.evals += n
        if metric == "cosine":
            U64 = provider.ctx.U64
            z_mask = provider.ctx.zero_mask
            assert U64 is not None and z_mask is not None
            U_c = np.ascontiguousarray(U64[col_idx : col_idx + 1])
            z_c = np.ascontiguousarray(z_mask[col_idx : col_idx + 1])
            if simd_kernels._HAS_NUMBA:
                out = np.empty((n, 1), dtype=np.float64)
                simd_kernels.cosine_pairwise_numba(U64, z_mask, U_c, z_c, out)
            else:
                out = simd_kernels.cosine_pairwise_numpy(U64, z_mask, U_c, z_c)
            d_col = out[:, 0]
        else:
            d_col = simd_kernels.simd_pairwise_distances(
                X_arr,
                X_arr[col_idx : col_idx + 1],
                metric=metric,
                dtype=np.float64,
            )[:, 0]
        d_col[col_idx] = 0.0
        return d_col
    return provider.cols(np.array([col_idx], dtype=np.int64))[:, 0]


def _nearest_two_direct(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    X_arr: Optional[np.ndarray],
    metric: str,
    medoids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if _can_use_cpu_direct(provider, X_arr, metric):
        assert X_arr is not None
        n = provider.n
        k_m = len(medoids)
        if metric != "cosine":
            provider.evals += n * k_m
            return simd_kernels.fused_simd_nearest_two(X_arr, medoids, metric=metric)
        if simd_kernels._HAS_NUMBA:
            meds64 = np.ascontiguousarray(medoids, dtype=np.int64)
            U64 = provider.ctx.U64
            z_mask = provider.ctx.zero_mask
            assert U64 is not None and z_mask is not None
            U_m = np.ascontiguousarray(U64[meds64])
            z_m = np.ascontiguousarray(z_mask[meds64])
            n1_out = np.empty(n, dtype=np.int64)
            n2_out = np.full(n, -1, dtype=np.int64)
            d1_out = np.empty(n, dtype=np.float64)
            d2_out = np.full(n, np.inf, dtype=np.float64)
            m_blk = 2048
            for r0 in range(0, n, m_blk):
                r1 = min(n, r0 + m_blk)
                tile = np.empty((r1 - r0, k_m), dtype=np.float64)
                simd_kernels.cosine_pairwise_numba(
                    U64[r0:r1], z_mask[r0:r1], U_m, z_m, tile
                )
                rows_r = np.arange(r0, r1, dtype=np.int64)[:, None]
                tile[rows_r == meds64[None, :]] = 0.0
                s1 = np.argmin(tile, axis=1).astype(np.int64)
                v1 = tile[np.arange(r1 - r0), s1]
                n1_out[r0:r1] = s1
                d1_out[r0:r1] = v1
                if k_m > 1:
                    tile[np.arange(r1 - r0), s1] = np.inf
                    s2 = np.argmin(tile, axis=1).astype(np.int64)
                    n2_out[r0:r1] = s2
                    d2_out[r0:r1] = tile[np.arange(r1 - r0), s2]
            provider.evals += n * k_m
            return n1_out, n2_out, d1_out, d2_out
    return provider.nearest_two(medoids)


def _refresh_nearest_two_direct(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    X_arr: Optional[np.ndarray],
    metric: str,
    medoids: np.ndarray,
    best_slot: int,
    d_winner: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
) -> None:
    if not _can_use_cpu_direct(provider, X_arr, metric):
        _refresh_nearest_two_after_swap(provider, medoids, best_slot, d_winner, n1, n2, d1, d2)
        return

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
        sub = _eval_subset_direct(provider, X_arr, metric, aff_idx, medoids)
        s1 = np.argmin(sub, axis=1).astype(np.int64)
        v1 = sub[np.arange(len(aff_idx)), s1]
        n1[aff_idx] = s1
        d1[aff_idx] = v1
        if len(medoids) > 1:
            sub_copy = sub.copy()
            sub_copy[np.arange(len(aff_idx)), s1] = np.inf
            s2 = np.argmin(sub_copy, axis=1).astype(np.int64)
            v2 = sub_copy[np.arange(len(aff_idx)), s2]
            n2[aff_idx] = s2
            d2[aff_idx] = v2


def _resolve_weights(
    weights: Optional[np.ndarray],
    sample_weight: Optional[np.ndarray],
    n: int,
) -> np.ndarray:
    if weights is not None and sample_weight is not None and weights is not sample_weight:
        raise ValueError("Pass only one of 'weights' or 'sample_weight'")
    raw = sample_weight if weights is None else weights
    return validate_weights(raw, n)


def _resolve_rng(
    rng: Optional[Union[int, np.random.Generator]],
    random_state: Optional[Union[int, np.random.Generator]],
) -> np.random.Generator:
    if rng is not None and random_state is not None and rng is not random_state:
        raise ValueError("Pass only one of 'rng' or 'random_state'")
    raw = random_state if rng is None else rng
    return validate_rng(raw)


def _validate_non_bool_int(val: int, name: str, min_val: int) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_val}, got {type(val).__name__}")
    out = int(val)
    if out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out}")
    return out


def _validate_non_bool_float(val: float, name: str, min_val: float = 0.0) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite float, got {type(val).__name__}")
    out = float(val)
    if not np.isfinite(out) or out < min_val:
        raise ValueError(f"{name} must be finite and >= {min_val}, got {val!r}")
    return out


def _divisive_d1_tree(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    k: int,
    w: np.ndarray,
    rng_gen: np.random.Generator,
    X_arr: Optional[np.ndarray] = None,
    metric: str = "euclidean",
) -> tuple[np.ndarray, np.ndarray]:
    """Stage 1: O(n log k) divisive binary D^p-tree producing k non-empty leaves."""
    n = provider.n
    w_tot = float(np.sum(w))
    c_root = int(rng_gen.choice(n, p=w / w_tot))
    d_root = _eval_col_direct(provider, X_arr, metric, c_root).copy()
    cost_root = float(np.dot(w, d_root))

    heap: list[tuple[float, int, np.ndarray, int, np.ndarray]] = []
    final_leaves: list[tuple[np.ndarray, int]] = []
    tie_counter = 0

    all_idx = np.arange(n, dtype=np.int64)
    if n >= 2:
        heapq.heappush(heap, (-cost_root, tie_counter, all_idx, c_root, d_root))
        tie_counter += 1
    else:
        final_leaves.append((all_idx, c_root))

    c1_buf = np.empty(1, dtype=np.int64)
    while len(heap) + len(final_leaves) < k and heap:
        _, _, idx, c0, d0 = heapq.heappop(heap)
        m = len(idx)
        not_c0 = idx != c0
        w_leaf = w[idx]
        probs = np.where(not_c0, w_leaf * np.maximum(d0, 0.0), 0.0)
        p_sum = float(np.sum(probs))
        if p_sum > 0.0 and np.isfinite(p_sum):
            c1_local = int(rng_gen.choice(m, p=probs / p_sum))
        else:
            pos_avail = np.where(not_c0 & (w_leaf > 0.0))[0]
            if len(pos_avail) > 0:
                c1_local = int(rng_gen.choice(pos_avail))
            else:
                avail = np.where(not_c0)[0]
                c1_local = int(rng_gen.choice(avail))
        c1 = int(idx[c1_local])
        c1_buf[0] = c1
        d1_leaf = _eval_subset_direct(provider, X_arr, metric, idx, c1_buf)[:, 0]

        go_left = d0 <= d1_leaf
        go_left[idx == c0] = True
        go_left[idx == c1] = False

        left_idx = idx[go_left]
        left_d = d0[go_left]
        right_idx = idx[~go_left]
        right_d = d1_leaf[~go_left]

        for child_idx, child_c, child_d in ((left_idx, c0, left_d), (right_idx, c1, right_d)):
            if len(child_idx) >= 2:
                c_cost = float(np.dot(w[child_idx], child_d))
                heapq.heappush(heap, (-c_cost, tie_counter, child_idx, child_c, child_d))
                tie_counter += 1
            else:
                final_leaves.append((child_idx, child_c))

    all_leaves = final_leaves + [(item[2], item[3]) for item in heap]
    labels = np.empty(n, dtype=np.int64)
    leaf_reps = np.empty(k, dtype=np.int64)
    for j, (members, rep) in enumerate(all_leaves):
        labels[members] = j
        leaf_reps[j] = int(rep)
    return labels, leaf_reps


def _build_medoid_knn_graph(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    medoids: np.ndarray,
    X_arr: Optional[np.ndarray],
    metric: str,
    knn_eff: int,
    rng_gen: np.random.Generator,
) -> np.ndarray:
    """Build directed k_nn adjacency list of shape `(k, knn_eff)` among the k medoids."""
    k = len(medoids)
    if knn_eff >= k - 1:
        all_slots = np.arange(k, dtype=np.int64)
        neighbors = np.empty((k, k - 1), dtype=np.int64)
        for s in range(k):
            neighbors[s] = np.delete(all_slots, s)
        return neighbors

    neighbors = np.empty((k, knn_eff), dtype=np.int64)
    if k <= 10_000 or provider.is_precomputed or X_arr is None:
        r_blk = 1024
        for r0 in range(0, k, r_blk):
            r1 = min(k, r0 + r_blk)
            D_blk = _eval_subset_direct(provider, X_arr, metric, medoids[r0:r1], medoids).copy()
            rows_local = np.arange(r1 - r0, dtype=np.int64)
            cols_diag = np.arange(r0, r1, dtype=np.int64)
            D_blk[rows_local, cols_diag] = np.inf
            neighbors[r0:r1] = np.argpartition(D_blk, knn_eff - 1, axis=1)[:, :knn_eff]
        return neighbors

    # Large k > 10_000 on features: O(k * 32) random projection proxy
    X_m = np.asarray(X_arr[medoids], dtype=np.float64)
    if metric == "cosine":
        X_m, _ = _prepare_cosine_unit(X_m)
    else:
        X_m = X_m - np.mean(X_m, axis=0, dtype=np.float64)
    proj_d = 32
    P = rng_gen.normal(0.0, 1.0 / np.sqrt(proj_d), size=(X_m.shape[1], proj_d))
    Z = np.ascontiguousarray(X_m @ P, dtype=np.float64)
    z_sq = np.sum(Z * Z, axis=1)
    r_blk = 512
    for r0 in range(0, k, r_blk):
        r1 = min(k, r0 + r_blk)
        D_blk = z_sq[r0:r1, None] + z_sq[None, :] - 2.0 * (Z[r0:r1] @ Z.T)
        rows_local = np.arange(r1 - r0, dtype=np.int64)
        cols_diag = np.arange(r0, r1, dtype=np.int64)
        D_blk[rows_local, cols_diag] = np.inf
        neighbors[r0:r1] = np.argpartition(D_blk, knn_eff - 1, axis=1)[:, :knn_eff]
    return neighbors


def _group_by_labels(labels: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(labels, kind="mergesort")
    counts = np.bincount(labels[order], minlength=k)
    starts = np.empty(k + 1, dtype=np.int64)
    starts[0] = 0
    np.cumsum(counts, out=starts[1:])
    return order, starts


def _solve_per_cluster_1medoid(
    D_or_X: np.ndarray,
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    X_arr: Optional[np.ndarray],
    labels: np.ndarray,
    cur_medoids: np.ndarray,
    w: np.ndarray,
    certified: bool,
    metric: str,
    top_r_int: int,
    rng_gen: np.random.Generator,
    device: str,
    small_cluster_batch_threshold: int = 512,
) -> np.ndarray:
    """Solve per-cluster 1-medoid using CSR batched exact kernel, trimed, or r<=2 snapping."""
    k_int = len(cur_medoids)
    n = provider.n
    order, starts = _group_by_labels(labels, k_int)
    counts = np.diff(starts)

    if certified:
        if provider.is_precomputed:
            best_m, _, handled = simd_kernels.batched_1medoid_small(
                provider.D,
                starts,
                order,
                w,
                metric="precomputed",
                max_cluster_size=small_cluster_batch_threshold,
            )
            provider.evals += int(np.sum((counts * counts)[handled & (counts >= 2)]))
        else:
            assert X_arr is not None
            best_m, _, handled = batched_1medoid_exact(
                X_arr,
                starts,
                order,
                metric=metric,
                is_metric=True,
                weights=w,
                max_cluster_size=small_cluster_batch_threshold,
                fallback_trimed=False,
                device=device,
            )
            provider.evals += int(np.sum((counts * (counts - 1) // 2)[handled & (counts >= 2)]))

        new_medoids = cur_medoids.copy()
        large_slots: list[int] = []
        for j in range(k_int):
            if handled[j]:
                new_medoids[j] = int(best_m[j])
            elif counts[j] == 0:
                continue
            else:
                members = order[starts[j] : starts[j + 1]]
                if float(np.sum(w[members])) <= 0.0:
                    cur_m = int(cur_medoids[j])
                    new_medoids[j] = cur_m if int(labels[cur_m]) == j else int(members[0])
                elif counts[j] <= 4096:
                    if provider.is_precomputed:
                        local_best, _ = trimed_1medoid(
                            provider.submatrix(members),
                            metric="precomputed",
                            is_metric=True,
                            weights=w[members],
                        )
                    else:
                        assert X_arr is not None
                        local_best, _ = trimed_1medoid(
                            X_arr[members],
                            metric=metric,
                            is_metric=True,
                            weights=w[members],
                            device=device,
                        )
                        provider.evals += int(counts[j]) * int(counts[j])
                    new_medoids[j] = int(members[local_best])
                else:
                    large_slots.append(j)

        if large_slots:
            snapped = snap_clusters_to_medoids(
                D_or_X,
                labels,
                new_medoids,
                metric=metric,
                top_r=top_r_int,
                weights=w,
                is_metric=certified,
                rng=rng_gen,
                device=device,
            )
            for j in large_slots:
                new_medoids[j] = int(snapped[j])
            provider.evals += int(np.sum(counts[large_slots] * np.minimum(counts[large_slots], 64)))

        if len(np.unique(new_medoids)) < k_int:
            used = np.zeros(n, dtype=bool)
            for j in range(k_int):
                cand_j = int(new_medoids[j])
                if not used[cand_j]:
                    used[cand_j] = True
                else:
                    cur_j = int(cur_medoids[j])
                    if not used[cur_j]:
                        new_medoids[j] = cur_j
                        used[cur_j] = True
                    else:
                        avail = np.where(~used)[0]
                        if len(avail) > 0:
                            new_medoids[j] = int(avail[0])
                            used[int(avail[0])] = True
        return new_medoids

    snapped = snap_clusters_to_medoids(
        D_or_X,
        labels,
        cur_medoids,
        metric=metric,
        top_r=top_r_int,
        weights=w,
        is_metric=certified,
        rng=rng_gen,
        device=device,
    )
    if metric in ("sqeuclidean", "cosine"):
        provider.evals += int(n)
    else:
        provider.evals += int(np.sum(counts * np.minimum(counts, 64)))
    return snapped


def _stage3_knn_local_swap(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    medoids: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    w: np.ndarray,
    X_arr: Optional[np.ndarray],
    metric: str,
    knn_eff: int,
    tol_f: float,
    rng_gen: np.random.Generator,
    force_local_update: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]:
    """Stage 3: Medoid-k_nn graph local SWAP with exact n2 tracking & monotone guard."""
    n = provider.n
    k_int = len(medoids)
    td = float(np.dot(w, d1))
    if knn_eff < 1 or td <= 0.0:
        return medoids, n1, n2, d1, d2, td, 0

    medoids_before_s3 = medoids.copy()
    td_before_s3 = td
    n_iter = 0

    neighbors = _build_medoid_knn_graph(provider, medoids, X_arr, metric, knn_eff, rng_gen)
    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[medoids] = True

    order, starts = _group_by_labels(n1, k_int)
    clusters_list = [order[starts[s] : starts[s + 1]] for s in range(k_int)]
    in_local_buf = np.zeros(n, dtype=bool)
    removed_buf = np.zeros(n, dtype=bool)
    n1_prev = np.empty(n, dtype=np.int64)

    for slot in range(k_int):
        c_slot_pts = clusters_list[slot]
        if len(c_slot_pts) == 0:
            continue
        nb_slots = np.concatenate((np.array([slot], dtype=np.int64), neighbors[slot]))
        non_empty_parts = [clusters_list[int(r)] for r in nb_slots if len(clusters_list[int(r)]) > 0]
        if not non_empty_parts:
            continue
        local_pts = np.concatenate(non_empty_parts)

        cand_parts: list[np.ndarray] = []
        slot_non = c_slot_pts[~is_medoid[c_slot_pts]]
        if len(slot_non) > 0:
            q_c = min(4, len(slot_non))
            if len(slot_non) <= q_c:
                cand_parts.append(slot_non)
            else:
                idx_c = np.argpartition(d1[slot_non], q_c - 1)[:q_c]
                cand_parts.append(slot_non[idx_c])

        local_non = local_pts[~is_medoid[local_pts]]
        if len(local_non) > 0:
            q_b = min(4, len(local_non))
            if len(local_non) <= q_b:
                cand_parts.append(local_non)
            else:
                wd1_loc = w[local_non] * np.maximum(d1[local_non], 0.0)
                idx_b = np.argpartition(-wd1_loc, q_b - 1)[:q_b]
                cand_parts.append(local_non[idx_b])

        if not cand_parts:
            continue
        cands = np.unique(np.concatenate(cand_parts))
        if len(cands) == 0:
            continue

        D_local = _eval_subset_direct(provider, X_arr, metric, local_pts, cands)
        in_slot = n1[local_pts] == slot
        w_loc = w[local_pts, None]
        d1_loc = d1[local_pts, None]
        d2_loc = d2[local_pts, None]

        contrib = np.where(
            in_slot[:, None],
            w_loc * (np.minimum(D_local, d2_loc) - d1_loc),
            w_loc * np.minimum(0.0, D_local - d1_loc),
        )
        deltas = np.sum(contrib, axis=0, dtype=np.float64)
        best_j = int(np.argmin(deltas))
        best_delta = float(deltas[best_j])

        if best_delta < -tol_f * max(1.0, td):
            best_cand = int(cands[best_j])
            if not force_local_update:
                d_cand = _eval_col_direct(provider, X_arr, metric, best_cand)
                true_delta = _compute_true_swap_delta(d_cand, n1, d1, d2, w, slot)
                if not (true_delta < -tol_f * max(1.0, td)):
                    continue
                m_out = int(medoids[slot])
                medoids[slot] = best_cand
                is_medoid[m_out] = False
                is_medoid[best_cand] = True
                np.copyto(n1_prev, n1)
                _refresh_nearest_two_direct(
                    provider, X_arr, metric, medoids, slot, d_cand, n1, n2, d1, d2
                )
                changed_pts = np.where(n1 != n1_prev)[0]
                if len(changed_pts) > 0:
                    old_slots = n1_prev[changed_pts]
                    new_slots = n1[changed_pts]
                    removed_buf[changed_pts] = True
                    for r in np.unique(old_slots):
                        r_int = int(r)
                        arr_c = clusters_list[r_int]
                        clusters_list[r_int] = arr_c[~removed_buf[arr_c]]
                    removed_buf[changed_pts] = False
                    for r in np.unique(new_slots):
                        r_int = int(r)
                        add_pts = changed_pts[new_slots == r]
                        clusters_list[r_int] = np.concatenate((clusters_list[r_int], add_pts))
            else:
                m_out = int(medoids[slot])
                medoids[slot] = best_cand
                is_medoid[m_out] = False
                is_medoid[best_cand] = True

                d_cand_loc = D_local[:, best_j]
                n1_old_loc = n1[local_pts].copy()
                n2_old_loc = n2[local_pts].copy()
                d1_old_loc = d1[local_pts].copy()
                d2_old_loc = d2[local_pts].copy()

                in_local_buf[:] = False
                in_local_buf[local_pts] = True
                ext_n2_slot = np.where((~in_local_buf) & (n2 == slot))[0].astype(np.int64, copy=False)
                ext_n1_old = (
                    n1[ext_n2_slot].copy() if len(ext_n2_slot) > 0 else np.empty(0, dtype=np.int64)
                )

                n2_is_slot_loc = (~in_slot) & (n2_old_loc == slot)
                unaff_loc = (~in_slot) & (~n2_is_slot_loc)
                need_ref_parts: list[np.ndarray] = []

                if np.any(unaff_loc):
                    u_idx = local_pts[unaff_loc]
                    dc = d_cand_loc[unaff_loc]
                    n1_u = n1_old_loc[unaff_loc]
                    n2_u = n2_old_loc[unaff_loc]
                    d1_u = d1_old_loc[unaff_loc]
                    d2_u = d2_old_loc[unaff_loc]
                    b1 = (dc < d1_u) | ((dc == d1_u) & (slot < n1_u))
                    b2 = (~b1) & ((dc < d2_u) | ((dc == d2_u) & (slot < n2_u)))
                    n1[u_idx] = np.where(b1, slot, n1_u)
                    d1[u_idx] = np.where(b1, dc, d1_u)
                    n2[u_idx] = np.where(b1, n1_u, np.where(b2, slot, n2_u))
                    d2[u_idx] = np.where(b1, d1_u, np.where(b2, dc, d2_u))

                if np.any(in_slot):
                    s_idx = local_pts[in_slot]
                    dc_s = d_cand_loc[in_slot]
                    n2_s = n2_old_loc[in_slot]
                    d2_s = d2_old_loc[in_slot]
                    stay = (dc_s < d2_s) | ((dc_s == d2_s) & (slot < n2_s))
                    if np.any(stay):
                        st_idx = s_idx[stay]
                        n1[st_idx] = slot
                        d1[st_idx] = dc_s[stay]
                        n2[st_idx] = n2_s[stay]
                        d2[st_idx] = d2_s[stay]
                    if np.any(~stay):
                        lv_idx = s_idx[~stay]
                        n1[lv_idx] = n2_s[~stay]
                        d1[lv_idx] = d2_s[~stay]
                        need_ref_parts.append(lv_idx)

                if np.any(n2_is_slot_loc):
                    m_idx = local_pts[n2_is_slot_loc]
                    dc_m = d_cand_loc[n2_is_slot_loc]
                    n1_m = n1_old_loc[n2_is_slot_loc]
                    d1_m = d1_old_loc[n2_is_slot_loc]
                    d2_m = d2_old_loc[n2_is_slot_loc]
                    b1_m = (dc_m < d1_m) | ((dc_m == d1_m) & (slot < n1_m))
                    b2_m = (~b1_m) & (dc_m <= d2_m)
                    if np.any(b1_m):
                        idx1 = m_idx[b1_m]
                        n1[idx1] = slot
                        d1[idx1] = dc_m[b1_m]
                        n2[idx1] = n1_m[b1_m]
                        d2[idx1] = d1_m[b1_m]
                    if np.any(b2_m):
                        idx2 = m_idx[b2_m]
                        n2[idx2] = slot
                        d2[idx2] = dc_m[b2_m]
                    rem_m = (~b1_m) & (~b2_m)
                    if np.any(rem_m):
                        need_ref_parts.append(m_idx[rem_m])

                if len(ext_n2_slot) > 0:
                    need_ref_parts.append(ext_n2_slot)

                if need_ref_parts:
                    need_refresh = np.concatenate(need_ref_parts)
                    if len(need_refresh) * k_int <= 4_000_000:
                        r_blk = max(1, min(len(need_refresh), 4_000_000 // max(1, k_int)))
                        for r0 in range(0, len(need_refresh), r_blk):
                            r1 = min(len(need_refresh), r0 + r_blk)
                            rows_r = need_refresh[r0:r1]
                            D_ref = _eval_subset_direct(provider, X_arr, metric, rows_r, medoids)
                            s1 = np.argmin(D_ref, axis=1).astype(np.int64)
                            v1 = D_ref[np.arange(len(rows_r)), s1]
                            D_ref_copy = D_ref.copy()
                            D_ref_copy[np.arange(len(rows_r)), s1] = np.inf
                            s2 = np.argmin(D_ref_copy, axis=1).astype(np.int64)
                            v2 = D_ref_copy[np.arange(len(rows_r)), s2]
                            n1[rows_r] = s1
                            d1[rows_r] = v1
                            n2[rows_r] = s2
                            d2[rows_r] = v2
                    else:
                        for r0 in range(0, len(need_refresh), 4096):
                            r1 = min(len(need_refresh), r0 + 4096)
                            rows_r = need_refresh[r0:r1]
                            D_nb = _eval_subset_direct(
                                provider, X_arr, metric, rows_r, medoids[nb_slots]
                            )
                            best_pos = np.argmin(D_nb, axis=1)
                            nb_s1 = nb_slots[best_pos]
                            nb_v1 = D_nb[np.arange(len(rows_r)), best_pos]
                            cur_n1 = n1[rows_r]
                            cur_d1 = d1[rows_r]
                            beats = (nb_v1 < cur_d1) | ((nb_v1 == cur_d1) & (nb_s1 < cur_n1))
                            if np.any(beats):
                                b_idx = rows_r[beats]
                                n2[b_idx] = cur_n1[beats]
                                d2[b_idx] = cur_d1[beats]
                                n1[b_idx] = nb_s1[beats]
                                d1[b_idx] = nb_v1[beats]
                            if np.any(~beats):
                                nb_stay = rows_r[~beats]
                                D_stay = D_nb[~beats].copy()
                                cur_s = cur_n1[~beats]
                                D_stay[nb_slots[None, :] == cur_s[:, None]] = np.inf
                                pos2 = np.argmin(D_stay, axis=1)
                                n2[nb_stay] = nb_slots[pos2]
                                d2[nb_stay] = D_stay[np.arange(len(nb_stay)), pos2]

                if len(ext_n2_slot) > 0:
                    moved_ext_mask = n1[ext_n2_slot] != ext_n1_old
                    moved_ext = ext_n2_slot[moved_ext_mask]
                    moved_ext_old = ext_n1_old[moved_ext_mask]
                    if len(moved_ext) > 0:
                        removed_buf[moved_ext] = True
                        for r in np.unique(moved_ext_old):
                            r_int = int(r)
                            arr_c = clusters_list[r_int]
                            clusters_list[r_int] = arr_c[~removed_buf[arr_c]]
                        removed_buf[moved_ext] = False
                        pool = np.concatenate((local_pts, moved_ext))
                    else:
                        pool = local_pts
                else:
                    pool = local_pts

                pool_n1 = n1[pool]
                nb_set = set(nb_slots.tolist())
                for r_int in nb_set:
                    clusters_list[r_int] = pool[pool_n1 == r_int]
                for r in np.unique(pool_n1):
                    r_int = int(r)
                    if r_int not in nb_set:
                        clusters_list[r_int] = np.concatenate(
                            (clusters_list[r_int], pool[pool_n1 == r_int])
                        )

            td = float(np.dot(w, d1))
            n_iter += 1

    if force_local_update and n_iter > 0:
        n1, n2, d1, d2 = _nearest_two_direct(provider, X_arr, metric, medoids)
        td = float(np.dot(w, d1))
    if td > td_before_s3:
        medoids = medoids_before_s3
        n1, n2, d1, d2 = _nearest_two_direct(provider, X_arr, metric, medoids)
        td = float(np.dot(w, d1))
        n_iter = 0
    return medoids, n1, n2, d1, d2, td, n_iter


def _evaluate_split_candidates(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    X_arr: Optional[np.ndarray],
    metric: str,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    w: np.ndarray,
    is_medoid: np.ndarray,
    k_int: int,
    tau: float,
    rng_gen: np.random.Generator,
) -> tuple[float, float, np.ndarray, np.ndarray, bool]:
    """Assemble C_split and check Theorem 8 split-merge optimality condition."""
    removal_losses = _compute_removal_losses(n1, d1, d2, w, k_int)
    min_rem = float(np.min(removal_losses))
    cluster_tds = np.bincount(
        n1, weights=w * np.maximum(d1, 0.0), minlength=k_int
    ).astype(np.float64, copy=False)
    max_cluster_td = float(np.max(cluster_tds)) if len(cluster_tds) > 0 else 0.0

    # Global O(n) cluster bound: Gain_split(x_c) <= TD(C_{n1(c)}) for all x_c
    if max_cluster_td <= min_rem + tau:
        return (
            min_rem,
            max_cluster_td,
            np.empty(0, dtype=np.int64),
            removal_losses,
            True,
        )

    order, starts = _group_by_labels(n1, k_int)
    c_split_list: list[int] = []
    seen_cands: set[int] = set()
    gains_list: list[float] = []

    # (a) Clusters exceeding min_rem + tau: exhaustive when within fast pairwise budget,
    # otherwise bounded top-12 clusters + weighted probes (never claiming global certificate).
    exceed = np.where(cluster_tds > min_rem + tau)[0]
    exceed_sorted = exceed[np.argsort(-cluster_tds[exceed], kind="mergesort")]
    exceed_groups: list[tuple[np.ndarray, np.ndarray]] = []
    total_exact_ops = 0
    for j in exceed_sorted:
        j_int = int(j)
        members = order[starts[j_int] : starts[j_int + 1]]
        non_m = members[~is_medoid[members]]
        if len(non_m) == 0:
            continue
        exceed_groups.append((members, non_m))
        total_exact_ops += int(len(members)) * int(len(non_m))

    exhaustive_pair_budget = 1_000_000
    all_exceeded_exhaustive = total_exact_ops <= exhaustive_pair_budget
    if all_exceeded_exhaustive:
        for members, non_m in exceed_groups:
            probe_blk = max(1, 262_144 // max(1, len(members)))
            cand_j = int(non_m[0])
            gain_j = -np.inf
            for p0 in range(0, len(non_m), probe_blk):
                probes = non_m[p0 : p0 + probe_blk]
                D_m = _eval_subset_direct(provider, X_arr, metric, members, probes)
                gains = np.sum(
                    w[members, None] * np.maximum(0.0, d1[members, None] - D_m),
                    axis=0,
                    dtype=np.float64,
                )
                b_idx = int(np.argmax(gains))
                g_val = float(gains[b_idx])
                if g_val > gain_j:
                    gain_j = g_val
                    cand_j = int(probes[b_idx])
            if cand_j not in seen_cands:
                seen_cands.add(cand_j)
                c_split_list.append(cand_j)
                gains_list.append(gain_j)
    else:
        for members, non_m in exceed_groups[:12]:
            if len(non_m) <= 32 and len(members) <= 64:
                probes = non_m
            else:
                wd1_nm = w[non_m] * np.maximum(d1[non_m], 0.0)
                best_pos = int(np.argmax(wd1_nm))
                probe_list = [int(non_m[best_pos])]
                if len(non_m) > 1:
                    rem_mask = np.ones(len(non_m), dtype=bool)
                    rem_mask[best_pos] = False
                    rem_nm = non_m[rem_mask]
                    n_draw = min(7, len(rem_nm))
                    probs_nm = w[rem_nm] * np.maximum(d1[rem_nm], 0.0)
                    p_sum = float(np.sum(probs_nm))
                    if (
                        p_sum > 0.0
                        and np.isfinite(p_sum)
                        and np.count_nonzero(probs_nm > 0.0) >= n_draw
                    ):
                        drawn = rng_gen.choice(
                            rem_nm, size=n_draw, replace=False, p=probs_nm / p_sum
                        )
                    else:
                        pos_w = rem_nm[w[rem_nm] > 0.0]
                        pool_draw = pos_w if len(pos_w) >= n_draw else rem_nm
                        drawn = rng_gen.choice(pool_draw, size=n_draw, replace=False)
                    probe_list.extend(int(x) for x in drawn)
                probes = np.array(probe_list, dtype=np.int64)

            D_m = _eval_subset_direct(provider, X_arr, metric, members, probes)
            gains = np.sum(
                w[members, None] * np.maximum(0.0, d1[members, None] - D_m),
                axis=0,
                dtype=np.float64,
            )
            b_idx = int(np.argmax(gains))
            cand_j = int(probes[b_idx])
            gain_j = float(gains[b_idx])
            if cand_j not in seen_cands:
                seen_cands.add(cand_j)
                c_split_list.append(cand_j)
                gains_list.append(gain_j)

    # (b) Top global w_o * d1(o) outliers
    non_meds = np.where(~is_medoid)[0].astype(np.int64, copy=False)
    t_out = min(8, len(non_meds))
    if t_out >= 1:
        wd1_non = w[non_meds] * np.maximum(d1[non_meds], 0.0)
        if len(non_meds) <= t_out:
            outliers = non_meds
        else:
            outliers = non_meds[np.argpartition(-wd1_non, t_out - 1)[:t_out]]
        for o_idx in outliers:
            o_int = int(o_idx)
            if o_int in seen_cands:
                continue
            j_o = int(n1[o_int])
            members_o = order[starts[j_o] : starts[j_o + 1]]
            d_o = _eval_subset_direct(
                provider, X_arr, metric, members_o, np.array([o_int], dtype=np.int64)
            )[:, 0]
            gain_o = float(
                np.sum(w[members_o] * np.maximum(0.0, d1[members_o] - d_o), dtype=np.float64)
            )
            seen_cands.add(o_int)
            c_split_list.append(o_int)
            gains_list.append(gain_o)

    max_gain_split = max(gains_list) if gains_list else 0.0
    certified_fp = (exceed.size == 0) or (
        all_exceeded_exhaustive and (max_gain_split <= min_rem + tau)
    )
    return (
        min_rem,
        max_gain_split,
        np.array(c_split_list, dtype=np.int64),
        removal_losses,
        certified_fp,
    )


def _escape_local_traps_with_state(
    D_or_X: np.ndarray,
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    X_arr: Optional[np.ndarray],
    medoids: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    w: np.ndarray,
    metric: str,
    certified: bool,
    allow_metric_accel: bool,
    tol_f: float,
    max_escapes: int,
    rng_gen: np.random.Generator,
    device: str,
    allow_1swap_split: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]:
    """Theorem 15.1 (A3)-safe post-PAM O(n) trap check, 1-swap split, and localized U_{a,b} 2-medoid escape."""
    n = provider.n
    k_int = len(medoids)
    td = float(np.dot(w, d1))
    if k_int < 2 or k_int > n - 2 or max_escapes <= 0 or td <= 0.0:
        return medoids, n1, n2, d1, d2, td, 0

    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[medoids] = True
    n_escapes = 0
    all_rows = np.arange(n, dtype=np.int64)
    sub_is_metric: Optional[bool] = True if certified else (None if allow_metric_accel else False)

    for _ in range(max_escapes):
        td = float(np.dot(w, d1))
        if td <= 0.0:
            break
        tau = tol_f * max(1.0, td)
        tie_tol = (min(1e-12, 0.01 * tol_f) if tol_f > 0.0 else 1e-14) * max(1.0, td)
        removal_losses = _compute_removal_losses(n1, d1, d2, w, k_int)
        cluster_tds = np.bincount(
            n1, weights=w * np.maximum(d1, 0.0), minlength=k_int
        ).astype(np.float64, copy=False)
        min_rem = float(np.min(removal_losses))
        max_cluster_td = float(np.max(cluster_tds)) if k_int > 0 else 0.0

        # O(n) zero-eval fast exit
        if max_cluster_td <= min_rem + tau:
            break

        # (a) Theorem 8 1-swap split check
        if allow_1swap_split:
            _, _, c_split, _, _ = _evaluate_split_candidates(
                provider=provider,
                X_arr=X_arr,
                metric=metric,
                n1=n1,
                d1=d1,
                d2=d2,
                w=w,
                is_medoid=is_medoid,
                k_int=k_int,
                tau=tau,
                rng_gen=rng_gen,
            )
            if len(c_split) > 0:
                best_slot, best_cand, best_delta, d_winner = provider.batched_swap_deltas(
                    medoids, c_split, n1, d1, d2, w, removal_losses, tie_tol=tie_tol
                )
                if best_slot >= 0 and best_delta < -tau:
                    m_out = int(medoids[best_slot])
                    medoids[best_slot] = best_cand
                    is_medoid[m_out] = False
                    is_medoid[best_cand] = True
                    _refresh_nearest_two_direct(
                        provider, X_arr, metric, medoids, best_slot, d_winner, n1, n2, d1, d2
                    )
                    n_escapes += 1
                    continue

        # (b) Localized 2-medoid escape on U_{a,b} = C_a \cup C_b
        i_min = int(np.argmin(removal_losses))
        exceed = np.where(cluster_tds > min_rem + tau)[0]
        exceed_sorted = exceed[np.argsort(-cluster_tds[exceed], kind="mergesort")][:2]

        best_td_new = np.inf
        best_move: Optional[tuple[int, int, int, int]] = None
        seen_pairs: set[tuple[int, int]] = set()

        for a_raw in exceed_sorted:
            a = int(a_raw)
            d_med_a = _eval_subset_direct(
                provider, X_arr, metric, np.array([int(medoids[a])], dtype=np.int64), medoids
            )[0].copy()
            d_med_a[a] = np.inf
            n_near = min(2, k_int - 1)
            nearest_2 = np.argsort(d_med_a, kind="mergesort")[:n_near]
            partners: list[int] = []
            for b_cand in [i_min, *[int(x) for x in nearest_2]]:
                if b_cand != a and b_cand not in partners:
                    partners.append(b_cand)

            for b in partners:
                pair_key = (a, b) if a < b else (b, a)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                U_ab = np.where((n1 == a) | (n1 == b))[0].astype(np.int64, copy=False)
                if len(U_ab) < 2:
                    continue

                untouched_mask = is_medoid.copy()
                untouched_mask[int(medoids[a])] = False
                untouched_mask[int(medoids[b])] = False

                if not provider.is_precomputed and X_arr is not None:
                    X_u, w_u, _, inv_u = deduplicate_weighted_rows(X_arr[U_ab], w[U_ab])
                    u = int(X_u.shape[0])
                    rep_cand = np.full(u, -1, dtype=np.int64)
                    adm_pos = np.where(~untouched_mask[U_ab])[0]
                    for loc in adm_pos:
                        r = int(inv_u[loc])
                        if rep_cand[r] < 0:
                            rep_cand[r] = int(U_ab[loc])
                    cand_local_idx = np.where(rep_cand >= 0)[0].astype(np.int64, copy=False)
                else:
                    X_u = None
                    w_u = w[U_ab]
                    u = len(U_ab)
                    rep_cand = U_ab
                    cand_local_idx = np.where(~untouched_mask[U_ab])[0].astype(np.int64, copy=False)

                if len(cand_local_idx) < 2:
                    continue

                td_ab_cur = float(np.dot(w[U_ab], d1[U_ab]))

                if u <= 64:
                    if not provider.is_precomputed and X_arr is not None:
                        cand_orig = rep_cand[cand_local_idx]
                        u_first_orig = np.array(
                            [int(U_ab[np.where(inv_u == r)[0][0]]) for r in range(u)],
                            dtype=np.int64,
                        )
                        D_u = _eval_subset_direct(provider, X_arr, metric, u_first_orig, cand_orig)
                    else:
                        D_u = _eval_subset_direct(provider, X_arr, metric, U_ab, rep_cand[cand_local_idx])
                    p1, p2, td_ab_new = _exact_2medoid_small(D_u, w_u)
                    if p1 < 0:
                        continue
                    u_cand = int(rep_cand[cand_local_idx[p1]])
                    v_cand = int(rep_cand[cand_local_idx[p2]])
                else:
                    if len(cand_local_idx) == 2:
                        u_cand = int(rep_cand[cand_local_idx[0]])
                        v_cand = int(rep_cand[cand_local_idx[1]])
                        D_2 = _eval_subset_direct(
                            provider,
                            X_arr,
                            metric,
                            U_ab,
                            np.array([u_cand, v_cand], dtype=np.int64),
                        )
                        td_ab_new = float(np.dot(w[U_ab], np.minimum(D_2[:, 0], D_2[:, 1])))
                    elif allow_metric_accel and (not provider.is_precomputed) and (X_u is not None):
                        assert X_arr is not None
                        if len(cand_local_idx) == u:
                            init_2 = d1_seeding(
                                X_u,
                                k=2,
                                metric=metric,
                                weights=w_u,
                                delta=0.05,
                                rng=rng_gen,
                                device="cpu",
                                is_metric=sub_is_metric,
                            )
                            res2 = batched_faster_pam(
                                X_u,
                                k=2,
                                metric=metric,
                                weights=w_u,
                                init=init_2,
                                max_iter=20,
                                is_metric=sub_is_metric,
                                random_state=rng_gen,
                                device="cpu",
                            )
                        else:
                            if float(np.sum(w_u[cand_local_idx])) <= 0.0:
                                continue
                            init_sub = d1_seeding(
                                X_u[cand_local_idx],
                                k=2,
                                metric=metric,
                                weights=w_u[cand_local_idx],
                                delta=0.05,
                                rng=rng_gen,
                                device="cpu",
                                is_metric=sub_is_metric,
                            )
                            init_2 = cand_local_idx[init_sub]
                            res2 = batched_faster_pam(
                                X_u,
                                k=2,
                                metric=metric,
                                weights=w_u,
                                init=init_2,
                                candidates=cand_local_idx,
                                max_iter=20,
                                is_metric=sub_is_metric,
                                random_state=rng_gen,
                                device="cpu",
                            )
                        provider.evals += int(res2.n_distance_evals)
                        u_cand = int(rep_cand[res2.medoid_indices[0]])
                        v_cand = int(rep_cand[res2.medoid_indices[1]])
                        td_ab_new = float(res2.total_deviation)
                    else:
                        # Unpruned (A3) or certified precomputed u > 64: 6 random pairs + unpruned 2-PAM
                        n_starts = 6
                        pairs = np.empty((n_starts, 2), dtype=np.int64)
                        for s_i in range(n_starts):
                            pairs[s_i] = rng_gen.choice(cand_local_idx, size=2, replace=False)
                        uniq_p, inv_p = np.unique(pairs.ravel(), return_inverse=True)
                        if not provider.is_precomputed and X_u is not None:
                            u_first_orig = np.array(
                                [int(U_ab[np.where(inv_u == r)[0][0]]) for r in range(u)],
                                dtype=np.int64,
                            )
                            D_starts = _eval_subset_direct(
                                provider, X_arr, metric, u_first_orig, rep_cand[uniq_p]
                            )
                            sub_input: np.ndarray = X_u
                            sub_metric = metric
                        else:
                            D_starts = _eval_subset_direct(
                                provider, X_arr, metric, U_ab, rep_cand[uniq_p]
                            )
                            sub_input = _eval_subset_direct(provider, X_arr, metric, U_ab, U_ab)
                            sub_metric = "precomputed"
                        best_pair_idx = 0
                        best_pair_cost = np.inf
                        for s_i in range(n_starts):
                            i1 = int(inv_p[2 * s_i])
                            i2 = int(inv_p[2 * s_i + 1])
                            c_s = float(np.dot(w_u, np.minimum(D_starts[:, i1], D_starts[:, i2])))
                            if c_s < best_pair_cost:
                                best_pair_cost = c_s
                                best_pair_idx = s_i
                        init_2 = pairs[best_pair_idx]
                        pam_is_metric: Optional[bool] = (
                            True if (allow_metric_accel and certified) else False
                        )
                        res2 = batched_faster_pam(
                            sub_input,
                            k=2,
                            metric=sub_metric,
                            weights=w_u,
                            init=init_2,
                            candidates=cand_local_idx if len(cand_local_idx) < u else None,
                            max_iter=20,
                            is_metric=pam_is_metric,
                            random_state=rng_gen,
                            device="cpu",
                        )
                        provider.evals += int(res2.n_distance_evals)
                        u_cand = int(rep_cand[res2.medoid_indices[0]])
                        v_cand = int(rep_cand[res2.medoid_indices[1]])
                        td_ab_new = float(res2.total_deviation)

                if {u_cand, v_cand} == {int(medoids[a]), int(medoids[b])} or td_ab_new >= td_ab_cur:
                    continue

                # Exact global verification (O(n c_d) via 2 column evals)
                untouched_meds = np.array(
                    [int(medoids[s]) for s in range(k_int) if s != a and s != b],
                    dtype=np.int64,
                )
                d_untouched = np.where(
                    (n1 != a) & (n1 != b),
                    d1,
                    np.where((n2 >= 0) & (n2 != a) & (n2 != b), d2, np.inf),
                )
                both_ab = np.where(((n1 == a) | (n1 == b)) & ((n2 == a) | (n2 == b)))[0]
                if len(both_ab) > 0 and len(untouched_meds) > 0:
                    d_untouched[both_ab] = np.min(
                        _eval_subset_direct(provider, X_arr, metric, both_ab, untouched_meds),
                        axis=1,
                    )
                D_uv = _eval_subset_direct(
                    provider, X_arr, metric, all_rows, np.array([u_cand, v_cand], dtype=np.int64)
                )
                d1_new = np.minimum(d_untouched, np.minimum(D_uv[:, 0], D_uv[:, 1]))
                td_new = float(np.dot(w, d1_new))
                if td_new < best_td_new:
                    best_td_new = td_new
                    best_move = (a, b, u_cand, v_cand)

        if best_move is not None and best_td_new < td - tau:
            best_a, best_b, best_u, best_v = best_move
            old_a = int(medoids[best_a])
            old_b = int(medoids[best_b])
            medoids[best_a] = best_u
            medoids[best_b] = best_v
            is_medoid[old_a] = False
            is_medoid[old_b] = False
            is_medoid[best_u] = True
            is_medoid[best_v] = True
            n1_n, n2_n, d1_n, d2_n = _nearest_two_direct(provider, X_arr, metric, medoids)
            n1[:] = n1_n
            n2[:] = n2_n
            d1[:] = d1_n
            d2[:] = d2_n
            n_escapes += 1
        else:
            break

    td = float(np.dot(w, d1))
    return medoids, n1, n2, d1, d2, td, n_escapes


def escape_local_traps(
    D_or_X: np.ndarray,
    medoids: np.ndarray,
    metric: str = "euclidean",
    weights: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
    is_metric: Optional[bool] = None,
    tol: float = 1e-9,
    max_escapes: int = 4,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    *,
    n1: Optional[np.ndarray] = None,
    n2: Optional[np.ndarray] = None,
    d1: Optional[np.ndarray] = None,
    d2: Optional[np.ndarray] = None,
    provider: Optional[Union[_PrecomputedProvider, _TiledFeatureProvider]] = None,
    allow_1swap_split: bool = True,
) -> MedoidResult:
    """Certified (A3)-safe O(n) Theorem 8/15 post-PAM trap check and localized 2-medoid escape."""
    tol_f = _validate_non_bool_float(tol, "tol", 0.0)
    max_esc = _validate_non_bool_int(max_escapes, "max_escapes", 0)
    rng_gen = validate_rng(random_state)

    if provider is None:
        if metric == "precomputed":
            D_arr = validate_dissimilarity_matrix(D_or_X, name="D")
            certified = validate_metric_certification(
                "precomputed", is_metric, D=D_arr, spot_check=True
            )
            provider, X_arr, n = _build_provider(
                D_arr,
                metric="precomputed",
                device=device,
                is_metric=certified,
                matrix_free=True,
                allow_materialize=False,
            )
        else:
            if metric not in FEATURE_METRICS:
                raise ValueError(
                    f"Unknown metric {metric!r}; expected 'precomputed' or {FEATURE_METRICS}"
                )
            X_in = validate_features(D_or_X, name="X", dtype=None)
            certified = validate_metric_certification(metric, is_metric, D=None, spot_check=False)
            provider, X_arr, n = _build_provider(
                X_in,
                metric=metric,
                device=device,
                is_metric=certified,
                matrix_free=True,
                allow_materialize=False,
            )
    else:
        n = provider.n
        if provider.is_precomputed:
            X_arr = None
            certified = validate_metric_certification(
                "precomputed", is_metric, D=provider.D, spot_check=True
            )
        else:
            X_arr = provider.X
            certified = validate_metric_certification(metric, is_metric, D=None, spot_check=False)

    w = _resolve_weights(weights, sample_weight, n)
    med_raw = np.asarray(medoids)
    if (
        med_raw.ndim != 1
        or np.issubdtype(med_raw.dtype, np.bool_)
        or not np.issubdtype(med_raw.dtype, np.integer)
    ):
        raise ValueError("medoids must be a 1D integer array")
    k_int = len(med_raw)
    if k_int <= 0 or k_int > n:
        raise ValueError(f"medoids length k must satisfy 1 <= k <= n ({n}), got {k_int}")
    med_work = med_raw.astype(np.int64, copy=True)
    if np.any((med_work < 0) | (med_work >= n)) or len(np.unique(med_work)) != k_int:
        raise ValueError("medoids must contain unique indices in [0, n)")

    allow_metric_accel = bool(certified) if metric == "precomputed" else (is_metric is not False)

    if n1 is None or n2 is None or d1 is None or d2 is None:
        n1_w, n2_w, d1_w, d2_w = _nearest_two_direct(provider, X_arr, metric, med_work)
    else:
        n1_w = np.asarray(n1, dtype=np.int64).copy()
        n2_w = np.asarray(n2, dtype=np.int64).copy()
        d1_w = np.asarray(d1, dtype=np.float64).copy()
        d2_w = np.asarray(d2, dtype=np.float64).copy()

    n_escapes = 0
    if 2 <= k_int <= n - 2 and max_esc > 0:
        med_work, n1_w, n2_w, d1_w, d2_w, td, n_escapes = _escape_local_traps_with_state(
            D_or_X=D_or_X,
            provider=provider,
            X_arr=X_arr,
            medoids=med_work,
            n1=n1_w,
            n2=n2_w,
            d1=d1_w,
            d2=d2_w,
            w=w,
            metric=metric,
            certified=certified,
            allow_metric_accel=allow_metric_accel,
            tol_f=tol_f,
            max_escapes=max_esc,
            rng_gen=rng_gen,
            device=device,
            allow_1swap_split=allow_1swap_split,
        )
    else:
        td = float(np.dot(w, d1_w))

    order_sort = np.argsort(med_work)
    meds_sorted = med_work[order_sort].astype(np.int64, copy=False)
    inv_sort = np.empty_like(order_sort)
    inv_sort[order_sort] = np.arange(k_int, dtype=order_sort.dtype)
    labels_out = inv_sort[n1_w].astype(np.int64, copy=False)

    return MedoidResult(
        medoid_indices=meds_sorted,
        labels=labels_out,
        total_deviation=float(td),
        n_iter=int(n_escapes),
        n_distance_evals=int(provider.evals),
        regime_used="regime3_trap_escape",
        converged=True,
        diagnostics={"trap_escapes": float(n_escapes)},
    )


def _high_k_core(
    D_or_X: np.ndarray,
    k_int: int,
    metric: str,
    knn_int: int,
    rng_gen: np.random.Generator,
    w: np.ndarray,
    certified: bool,
    device: str,
    tol_f: float,
    top_r_int: int,
    max_it: int,
    small_cluster_batch_threshold: int = 512,
    allow_metric_accel: Optional[bool] = None,
) -> MedoidResult:
    provider, X_arr, n = _build_provider(
        D_or_X,
        metric=metric,
        device=device,
        is_metric=certified,
        matrix_free=True,
        allow_materialize=False,
    )

    if k_int == n or k_int == n - 1:
        r0 = _solve_regime0(provider, k_int, w)
        assert r0 is not None
        r0.regime_used = "regime3_high_k"
        return r0

    if k_int == 1:
        if n <= 4096:
            r0 = _solve_regime0(provider, 1, w)
            assert r0 is not None
            r0.regime_used = "regime3_high_k"
            return r0
        if certified:
            best_c, best_cost = trimed_1medoid(
                D_or_X, metric=metric, is_metric=True, weights=w, device=device
            )
            return MedoidResult(
                medoid_indices=np.array([best_c], dtype=np.int64),
                labels=np.zeros(n, dtype=np.int64),
                total_deviation=float(best_cost),
                n_iter=0,
                n_distance_evals=provider.evals + n * n,
                regime_used="regime3_high_k",
                converged=True,
            )
        snapped = snap_clusters_to_medoids(
            D_or_X,
            np.zeros(n, dtype=np.int64),
            np.array([0], dtype=np.int64),
            metric=metric,
            top_r=top_r_int,
            weights=w,
            is_metric=certified,
            rng=rng_gen,
            device=device,
        )
        n1_k1, _, d1_k1, _ = _nearest_two_direct(provider, X_arr, metric, snapped)
        return MedoidResult(
            medoid_indices=np.sort(snapped),
            labels=n1_k1.astype(np.int64, copy=False),
            total_deviation=float(np.dot(w, d1_k1)),
            n_iter=0,
            n_distance_evals=int(provider.evals),
            regime_used="regime3_high_k",
            converged=True,
        )

    # Stage 1: Vectorized Divisive D^p-tree to k non-empty leaves
    init_labels, leaf_reps = _divisive_d1_tree(
        provider, k_int, w, rng_gen, X_arr=X_arr, metric=metric
    )

    # Stage 2: Batched / Exact r<=2 Per-Cluster 1-Medoid
    medoids = _solve_per_cluster_1medoid(
        D_or_X=D_or_X,
        provider=provider,
        X_arr=X_arr,
        labels=init_labels,
        cur_medoids=leaf_reps,
        w=w,
        certified=certified,
        metric=metric,
        top_r_int=top_r_int,
        rng_gen=rng_gen,
        device=device,
        small_cluster_batch_threshold=small_cluster_batch_threshold,
    )

    # Stage 3: Monotone Medoid-k_nn Graph Local SWAP
    n1, n2, d1, d2 = _nearest_two_direct(provider, X_arr, metric, medoids)
    knn_eff = min(knn_int, k_int - 1)
    medoids, n1, n2, d1, d2, td, n_iter = _stage3_knn_local_swap(
        provider=provider,
        medoids=medoids,
        n1=n1,
        n2=n2,
        d1=d1,
        d2=d2,
        w=w,
        X_arr=X_arr,
        metric=metric,
        knn_eff=knn_eff,
        tol_f=tol_f,
        rng_gen=rng_gen,
    )

    # Stage 4: Theorem 8 Certified Split-Merge Teleport Loop
    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[medoids] = True
    max_teleports = min(32, max(4, k_int // 4))
    tp_swaps = 0
    cert_min_rem = 0.0
    cert_max_gain = 0.0
    split_merge_certified = False

    for _ in range(max_teleports):
        if td <= 0.0:
            cert_min_rem = 0.0
            cert_max_gain = 0.0
            split_merge_certified = True
            break

        tau = tol_f * max(1.0, td)
        min_rem, max_gain_split, c_split, removal_losses, certified_fp = _evaluate_split_candidates(
            provider=provider,
            X_arr=X_arr,
            metric=metric,
            n1=n1,
            d1=d1,
            d2=d2,
            w=w,
            is_medoid=is_medoid,
            k_int=k_int,
            tau=tau,
            rng_gen=rng_gen,
        )
        cert_min_rem = min_rem
        cert_max_gain = max_gain_split

        if certified_fp:
            split_merge_certified = True
            break

        tie_tol = (min(1e-12, 0.01 * tol_f) if tol_f > 0.0 else 1e-14) * max(1.0, td)
        best_slot, best_cand, best_delta, d_winner = provider.batched_swap_deltas(
            medoids, c_split, n1, d1, d2, w, removal_losses, tie_tol=tie_tol
        )
        if best_slot < 0 or not (best_delta < -tau):
            break

        m_out = int(medoids[best_slot])
        medoids[best_slot] = best_cand
        is_medoid[m_out] = False
        is_medoid[best_cand] = True
        _refresh_nearest_two_direct(
            provider, X_arr, metric, medoids, best_slot, d_winner, n1, n2, d1, d2
        )
        td = float(np.dot(w, d1))
        n_iter += 1
        tp_swaps += 1

    # Theorem 15.1 post-Stage-4 localized 2-medoid trap escape
    # (Stage 4 certification only guarantees 1-swap split optimality, not 2-swap blocks)
    if 2 <= k_int <= n - 2 and td > 0.0:
        accel_flag = certified if allow_metric_accel is None else bool(allow_metric_accel)
        medoids, n1, n2, d1, d2, td, n_esc = _escape_local_traps_with_state(
            D_or_X=D_or_X,
            provider=provider,
            X_arr=X_arr,
            medoids=medoids,
            n1=n1,
            n2=n2,
            d1=d1,
            d2=d2,
            w=w,
            metric=metric,
            certified=certified,
            allow_metric_accel=accel_flag,
            tol_f=tol_f,
            max_escapes=max(4, k_int // 2),
            rng_gen=rng_gen,
            device=device,
            allow_1swap_split=not split_merge_certified,
        )
        if n_esc > 0:
            n_iter += n_esc
            tp_swaps += n_esc
            split_merge_certified = False

    # Final bounded alternating per-cluster 1-medoid snap polish with monotone guard
    order_sort = np.argsort(medoids)
    medoids = medoids[order_sort].astype(np.int64, copy=False)
    inv_sort = np.empty_like(order_sort)
    inv_sort[order_sort] = np.arange(k_int, dtype=order_sort.dtype)
    n1 = inv_sort[n1]
    n2 = np.where(n2 >= 0, inv_sort[np.maximum(n2, 0)], -1)
    td = float(np.dot(w, d1))

    snap_changed = False
    for _ in range(max_it):
        cand_meds = _solve_per_cluster_1medoid(
            D_or_X=D_or_X,
            provider=provider,
            X_arr=X_arr,
            labels=n1,
            cur_medoids=medoids,
            w=w,
            certified=certified,
            metric=metric,
            top_r_int=top_r_int,
            rng_gen=rng_gen,
            device=device,
            small_cluster_batch_threshold=small_cluster_batch_threshold,
        )
        cand_sorted = np.sort(cand_meds)
        if np.array_equal(cand_sorted, medoids):
            break
        n1_cand, n2_cand, d1_cand, d2_cand = _nearest_two_direct(
            provider, X_arr, metric, cand_sorted
        )
        td_cand = float(np.dot(w, d1_cand))
        if td_cand < td - 1e-12 * max(1.0, td):
            medoids = cand_sorted
            n1, n2, d1, d2 = n1_cand, n2_cand, d1_cand, d2_cand
            td = td_cand
            n_iter += 1
            snap_changed = True
        else:
            break

    # Refresh Theorem 8 certificate diagnostics on the final medoid set if needed
    if td <= 0.0:
        cert_min_rem = 0.0
        cert_max_gain = 0.0
        split_merge_certified = True
    elif snap_changed or (not split_merge_certified and tp_swaps > 0):
        is_medoid[:] = False
        is_medoid[medoids] = True
        tau_final = tol_f * max(1.0, td)
        cert_min_rem, cert_max_gain, _, _, split_merge_certified = _evaluate_split_candidates(
            provider=provider,
            X_arr=X_arr,
            metric=metric,
            n1=n1,
            d1=d1,
            d2=d2,
            w=w,
            is_medoid=is_medoid,
            k_int=k_int,
            tau=tau_final,
            rng_gen=rng_gen,
        )

    diagnostics = {
        "split_merge_min_removal_loss": float(cert_min_rem),
        "split_merge_max_gain_split": float(cert_max_gain),
        "split_merge_certificate_gap": float(max(0.0, cert_max_gain - cert_min_rem)),
        "split_merge_teleports": float(tp_swaps),
        "split_merge_certified": 1.0 if split_merge_certified else 0.0,
    }
    return MedoidResult(
        medoid_indices=medoids,
        labels=n1.astype(np.int64, copy=False),
        total_deviation=td,
        n_iter=int(n_iter),
        n_distance_evals=int(provider.evals),
        regime_used="regime3_high_k",
        converged=True,
        diagnostics=diagnostics,
    )


def high_k_medoids(
    X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    knn_k: int = 32,
    rng: Optional[Union[int, np.random.Generator]] = None,
    weights: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
    is_metric: Optional[bool] = None,
    device: str = "auto",
    tol: float = 1e-9,
    top_r: int = 8,
    max_iter: int = 5,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    small_cluster_batch_threshold: int = 512,
) -> MedoidResult:
    """High-k medoids solver via SplitMerge-HighK (divisive D^p-tree, batched/exact r<=2 1-medoid, k_nn-graph SWAP, and Theorem 8 teleport)."""
    knn_int = _validate_non_bool_int(knn_k, "knn_k", 1)
    top_r_int = _validate_non_bool_int(top_r, "top_r", 1)
    max_it = _validate_non_bool_int(max_iter, "max_iter", 1)
    batch_thresh = _validate_non_bool_int(
        small_cluster_batch_threshold, "small_cluster_batch_threshold", 1
    )
    tol_f = _validate_non_bool_float(tol, "tol", 0.0)
    rng_gen = _resolve_rng(rng, random_state)

    if metric == "precomputed":
        D_arr = validate_dissimilarity_matrix(X, name="D")
        n = D_arr.shape[0]
        k_int = validate_k(k, n)
        w = _resolve_weights(weights, sample_weight, n)
        certified = validate_metric_certification("precomputed", is_metric, D=D_arr, spot_check=True)
        return _high_k_core(
            D_arr,
            k_int=k_int,
            metric="precomputed",
            knn_int=knn_int,
            rng_gen=rng_gen,
            w=w,
            certified=certified,
            device=device,
            tol_f=tol_f,
            top_r_int=top_r_int,
            max_it=max_it,
            small_cluster_batch_threshold=batch_thresh,
            allow_metric_accel=bool(certified),
        )

    if metric not in FEATURE_METRICS:
        raise ValueError(f"Unknown metric {metric!r}; expected 'precomputed' or {FEATURE_METRICS}")
    X_arr = validate_features(X, name="X", dtype=None)
    n = X_arr.shape[0]
    k_int = validate_k(k, n)
    w = _resolve_weights(weights, sample_weight, n)
    certified = validate_metric_certification(metric, is_metric, D=None, spot_check=False)
    allow_metric_accel = is_metric is not False

    X_u, w_u, first_idx, inverse = deduplicate_weighted_rows(X_arr, w)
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
            regime_used="regime3_high_k",
            converged=True,
            diagnostics={
                "split_merge_min_removal_loss": 0.0,
                "split_merge_max_gain_split": 0.0,
                "split_merge_certificate_gap": 0.0,
                "split_merge_teleports": 0.0,
                "split_merge_certified": 1.0,
            },
        )

    if u < n:
        sub_res = _high_k_core(
            X_u,
            k_int=k_int,
            metric=metric,
            knn_int=knn_int,
            rng_gen=rng_gen,
            w=w_u,
            certified=certified,
            device=device,
            tol_f=tol_f,
            top_r_int=top_r_int,
            max_it=max_it,
            small_cluster_batch_threshold=batch_thresh,
            allow_metric_accel=allow_metric_accel,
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
            regime_used="regime3_high_k",
            converged=bool(sub_res.converged),
            diagnostics=dict(sub_res.diagnostics),
        )

    return _high_k_core(
        X_arr,
        k_int=k_int,
        metric=metric,
        knn_int=knn_int,
        rng_gen=rng_gen,
        w=w,
        certified=certified,
        device=device,
        tol_f=tol_f,
        top_r_int=top_r_int,
        max_it=max_it,
        small_cluster_batch_threshold=batch_thresh,
        allow_metric_accel=allow_metric_accel,
    )


__all__ = ["high_k_medoids", "escape_local_traps"]
