# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Exact small-n global verifiers: HiGHS MILP k-median oracle & DualBridge Lagrangian certificates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from fastmedoid._v2_legacy.backends import simd_kernels
from fastmedoid._v2_legacy.backends.gemm_tiled import (
    GpuTileContext,
    _l2_gemm_tile_cpu,
    tiled_bipartite_lagrangian_column_costs,
    tiled_eval_union_td,
    tiled_lagrangian_column_costs,
    tiled_pairwise_distances,
)
from fastmedoid._v2_legacy.exact import faster_pam
from fastmedoid._v2_legacy.metrics import (
    FEATURE_METRICS,
    deduplicate_weighted_rows,
    validate_dissimilarity_matrix,
    validate_features,
    validate_k,
    validate_metric_certification,
    validate_weights,
)
from fastmedoid._v2_legacy.types import MedoidResult


@dataclass
class DualBridgeResult:
    """Certified Coreset-to-Full-Space Lagrangian bound and escape output (Theorem 7)."""

    medoid_indices: np.ndarray
    total_deviation: float
    dual_lower_bound: float
    duality_gap: float
    effective_epsilon: float
    rescaling_factor_rw: float
    certificate_delta: float
    certificate_pool: str
    escaped: bool
    L_W: float
    L_X: Optional[float]
    n_distance_evals: int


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


def _extract_sk_candidates(
    c_vec: np.ndarray,
    k_int: int,
    dist_fn: Callable[[np.ndarray, int], np.ndarray],
    *,
    pool_ctx: Optional[GpuTileContext] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `S_k(lam)`, distance-diversified `S_k^{div}(lam)`, and dual-weighted `S_k^{wdiv}(lam)`."""
    m = len(c_vec)
    neg_idx = np.where(c_vec < 0.0)[0].astype(np.int64, copy=False)

    def _make_pool_dist_fn(sub_pool: np.ndarray) -> Callable[[int], np.ndarray]:
        col_cache: dict[int, np.ndarray] = {}
        if pool_ctx is None or pool_ctx.device == "cuda":
            def _query_fallback(nxt: int) -> np.ndarray:
                cached = col_cache.get(nxt)
                if cached is None:
                    cached = np.maximum(
                        0.0, np.asarray(dist_fn(sub_pool, nxt), dtype=np.float64)
                    )
                    col_cache[nxt] = cached
                return cached

            return _query_fallback

        if pool_ctx._mode == "simd":
            X_p = np.ascontiguousarray(pool_ctx.X_raw[sub_pool])

            def _query_simd(nxt: int) -> np.ndarray:
                cached = col_cache.get(nxt)
                if cached is None:
                    out = simd_kernels.simd_pairwise_distances(
                        X_p,
                        pool_ctx.X_raw[nxt : nxt + 1],
                        metric=pool_ctx.metric,
                        dtype=np.float64,
                    )[:, 0]
                    out[sub_pool == nxt] = 0.0
                    np.maximum(out, 0.0, out=out)
                    col_cache[nxt] = out
                    cached = out
                return cached

            return _query_simd

        if pool_ctx._mode == "cosine":
            assert pool_ctx.zero_mask is not None
            U_p = np.ascontiguousarray(pool_ctx.U[sub_pool])
            z_p = np.ascontiguousarray(pool_ctx.zero_mask[sub_pool])

            def _query_cos(nxt: int) -> np.ndarray:
                cached = col_cache.get(nxt)
                if cached is None:
                    if pool_ctx.zero_mask[nxt]:
                        out = np.where(z_p, 0.0, 1.0).astype(np.float64, copy=False)
                    else:
                        sim = np.clip((U_p @ pool_ctx.U[nxt : nxt + 1].T)[:, 0], -1.0, 1.0)
                        out = np.clip(1.0 - sim, 0.0, 2.0).astype(np.float64, copy=False)
                        if np.any(z_p):
                            out[z_p] = 1.0
                    out[sub_pool == nxt] = 0.0
                    col_cache[nxt] = out
                    cached = out
                return cached

            return _query_cos

        Xc_p = np.ascontiguousarray(pool_ctx.Xc[sub_pool])
        s_p = np.ascontiguousarray(pool_ctx.s[sub_pool])
        X_raw_p = np.ascontiguousarray(pool_ctx.X_raw[sub_pool])

        def _query_l2(nxt: int) -> np.ndarray:
            cached = col_cache.get(nxt)
            if cached is None:
                out = _l2_gemm_tile_cpu(
                    Xc_p,
                    pool_ctx.Xc[nxt : nxt + 1],
                    s_p,
                    pool_ctx.s[nxt : nxt + 1],
                    X_raw_p,
                    pool_ctx.X_raw[nxt : nxt + 1],
                    pool_ctx.metric,
                    pool_ctx.d,
                    pool_ctx.work_dtype,
                    np.dtype(np.float64),
                    pool_ctx._repair_enabled,
                    self_mask=(sub_pool == nxt)[:, None],
                )[:, 0]
                np.maximum(out, 0.0, out=out)
                col_cache[nxt] = out
                cached = out
            return cached

        return _query_l2

    if len(neg_idx) >= k_int:
        thr = float(np.partition(c_vec, k_int - 1)[k_int - 1])
        strict = np.where(c_vec < thr)[0]
        need = k_int - len(strict)
        eq = np.where(c_vec == thr)[0][:need]
        S_k = np.concatenate((strict, eq)).astype(np.int64, copy=False)

        if k_int <= 1 or len(neg_idx) <= k_int:
            return S_k, S_k, S_k

        max_pool = max(512, 32 * k_int)
        if len(neg_idx) <= max_pool:
            order = np.lexsort((neg_idx, c_vec[neg_idx]))
            pool = neg_idx[order]
        else:
            neg_sorted = neg_idx[np.lexsort((neg_idx, c_vec[neg_idx]))]
            half = max_pool // 2
            top_part = neg_sorted[:half]
            rest = neg_sorted[half:]
            rem = max_pool - half
            rem_c = rem // 2
            rem_i = rem - rem_c
            c_strided = rest[np.linspace(0, len(rest) - 1, num=rem_c, dtype=np.int64)]
            rest_by_idx = np.sort(rest)
            i_strided = rest_by_idx[
                np.linspace(0, len(rest_by_idx) - 1, num=rem_i, dtype=np.int64)
            ]
            pool_raw = np.unique(np.concatenate((top_part, c_strided, i_strided)))
            pool = pool_raw[np.lexsort((pool_raw, c_vec[pool_raw]))]

        pool_n = len(pool)
        if pool_n <= k_int:
            return S_k, S_k, S_k

        pool_dist = _make_pool_dist_fn(pool)
        d0 = pool_dist(int(pool[0]))

        # 1) Distance farthest-first with near-tie breaking by smallest c_vec
        sel_div = [int(pool[0])]
        used_div = np.zeros(pool_n, dtype=bool)
        used_div[0] = True
        d_min_div = d0.copy()
        for _ in range(1, k_int):
            avail_d = np.where(used_div, -1.0, d_min_div)
            max_d = float(np.max(avail_d))
            if max_d <= 0.0:
                best_pos = int(np.argmin(used_div))
            else:
                tie_mask = (~used_div) & (d_min_div >= (1.0 - 1e-9) * max_d)
                best_pos = int(np.argmax(tie_mask))
            nxt = int(pool[best_pos])
            sel_div.append(nxt)
            used_div[best_pos] = True
            if len(sel_div) < k_int:
                d_min_div = np.minimum(d_min_div, pool_dist(nxt))
        S_k_div = np.array(sel_div, dtype=np.int64)

        # 2) Dual-weighted farthest-first: argmax (-c_vec[j]) * d_min[j]
        neg_c = -c_vec[pool]
        sel_wdiv = [int(pool[0])]
        used_wdiv = np.zeros(pool_n, dtype=bool)
        used_wdiv[0] = True
        d_min_w = d0
        for _ in range(1, k_int):
            score = np.where(used_wdiv, -1.0, neg_c * d_min_w)
            best_pos = int(np.argmax(score))
            nxt = int(pool[best_pos])
            sel_wdiv.append(nxt)
            used_wdiv[best_pos] = True
            if len(sel_wdiv) < k_int:
                d_min_w = np.minimum(d_min_w, pool_dist(nxt))
        S_k_wdiv = np.array(sel_wdiv, dtype=np.int64)
        return S_k, S_k_div, S_k_wdiv

    sel = [int(x) for x in neg_idx]
    if len(sel) == 0:
        sel = [int(np.argmin(c_vec))]

    if len(sel) >= k_int:
        arr = np.array(sel[:k_int], dtype=np.int64)
        return arr, arr, arr

    used_global = np.zeros(m, dtype=bool)
    used_global[sel] = True
    avail = np.where(~used_global)[0].astype(np.int64, copy=False)
    cap = max(512, 8 * k_int)
    if len(avail) > cap:
        step_idx = np.linspace(0, len(avail) - 1, num=cap, dtype=np.int64)
        fill_pool = avail[step_idx]
    else:
        fill_pool = avail

    fill_dist = _make_pool_dist_fn(fill_pool)
    d_min = np.full(len(fill_pool), np.inf, dtype=np.float64)
    for s in sel:
        d_min = np.minimum(d_min, fill_dist(s))

    used_fill = np.zeros(len(fill_pool), dtype=bool)
    while len(sel) < k_int:
        best_pos = int(np.argmax(np.where(used_fill, -1.0, d_min)))
        nxt = int(fill_pool[best_pos])
        sel.append(nxt)
        used_fill[best_pos] = True
        if len(sel) < k_int:
            d_min = np.minimum(d_min, fill_dist(nxt))

    S_k = np.array(sel, dtype=np.int64)
    return S_k, S_k, S_k


def _extract_sk_and_diversified(
    c_vec: np.ndarray,
    k_int: int,
    dist_fn: Callable[[np.ndarray, int], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract deterministic `S_k(lam)` and diversified `S_k^{div}(lam)` of exact size `k_int`."""
    S_k, S_k_div, _ = _extract_sk_candidates(c_vec, k_int, dist_fn)
    return S_k, S_k_div


def _build_milp_system(
    D: np.ndarray, k: int, w: np.ndarray
) -> tuple[np.ndarray, LinearConstraint, Bounds]:
    """Construct sparse CSC MILP system for the exact weighted k-median problem."""
    n = D.shape[0]
    num_vars = n + n * n

    c = np.zeros(num_vars, dtype=np.float64)
    c[n:] = (w[:, None] * D).ravel()

    # Row 0: sum_j y_j = k
    r_sum_y = np.zeros(n, dtype=np.int64)
    c_sum_y = np.arange(n, dtype=np.int64)
    v_sum_y = np.ones(n, dtype=np.float64)

    # Rows 1..n: sum_j x_{ij} = 1
    r_assign = 1 + np.repeat(np.arange(n, dtype=np.int64), n)
    c_assign = n + np.arange(n * n, dtype=np.int64)
    v_assign = np.ones(n * n, dtype=np.float64)

    # Rows 1+n..1+n+n^2-1: x_{ij} - y_j <= 0
    link_rows = 1 + n + np.arange(n * n, dtype=np.int64)
    j_idx = np.tile(np.arange(n, dtype=np.int64), n)
    r_link = np.concatenate([link_rows, link_rows])
    c_link = np.concatenate([n + np.arange(n * n, dtype=np.int64), j_idx])
    v_link = np.concatenate(
        [np.ones(n * n, dtype=np.float64), -np.ones(n * n, dtype=np.float64)]
    )

    rows = np.concatenate([r_sum_y, r_assign, r_link])
    cols = np.concatenate([c_sum_y, c_assign, c_link])
    vals = np.concatenate([v_sum_y, v_assign, v_link])

    num_rows = 1 + n + n * n
    A = sparse.csc_matrix((vals, (rows, cols)), shape=(num_rows, num_vars))

    lb = np.empty(num_rows, dtype=np.float64)
    ub = np.empty(num_rows, dtype=np.float64)
    lb[0] = float(k)
    ub[0] = float(k)
    lb[1 : 1 + n] = 1.0
    ub[1 : 1 + n] = 1.0
    lb[1 + n :] = -np.inf
    ub[1 + n :] = 0.0

    return c, LinearConstraint(A, lb, ub), Bounds(lb=0.0, ub=1.0)


def ilp_kmedoids(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    weights: Optional[np.ndarray] = None,
    time_limit: float = 60.0,
    max_n: int = 300,
    device: str = "auto",
) -> MedoidResult:
    """Solve exact global weighted k-medoids via HiGHS MILP (`scipy.optimize.milp`)."""
    if metric == "precomputed":
        D = validate_dissimilarity_matrix(D_or_X, name="D")
        n = D.shape[0]
        X_raw = None
    else:
        if metric not in FEATURE_METRICS:
            raise ValueError(f"Unknown metric {metric!r}; expected 'precomputed' or {FEATURE_METRICS}")
        X_raw = validate_features(D_or_X, name="X", dtype=np.float64)
        n = X_raw.shape[0]
        D = None

    k_int = validate_k(k, n)
    w = validate_weights(weights, n)

    # Collapse exact coordinate duplicates to eliminate symmetric B&B branches
    if X_raw is not None:
        X_u, w_u, first_idx, inverse = deduplicate_weighted_rows(X_raw, w)
        u = X_u.shape[0]
        if u <= k_int:
            chosen = np.zeros(n, dtype=bool)
            chosen[first_idx] = True
            med_list = first_idx.tolist()
            if u < k_int:
                med_list.extend(np.where(~chosen)[0][: k_int - u].tolist())
            medoids = np.sort(np.array(med_list, dtype=np.int64))
            slot_of_unique = np.searchsorted(medoids, first_idx)
            labels = slot_of_unique[inverse].astype(np.int64, copy=False)
            return MedoidResult(
                medoid_indices=medoids,
                labels=labels,
                total_deviation=0.0,
                n_iter=0,
                n_distance_evals=0,
                regime_used="oracle_ilp_duplicates",
                converged=True,
            )
        if u < n:
            sub_res = ilp_kmedoids(
                X_u,
                k=k_int,
                metric=metric,
                weights=w_u,
                time_limit=time_limit,
                max_n=max_n,
                device=device,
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

    if n > max_n:
        raise ValueError(f"n={n} exceeds ilp_kmedoids max_n={max_n}")

    if D is None:
        assert X_raw is not None
        D = np.asarray(
            tiled_pairwise_distances(X_raw, X_raw, metric=metric, device=device, center=True),
            dtype=np.float64,
        )

    # Regime 0 exact boundaries
    if k_int == 1:
        costs = w @ D
        best_c = int(np.argmin(costs))
        return MedoidResult(
            medoid_indices=np.array([best_c], dtype=np.int64),
            labels=np.zeros(n, dtype=np.int64),
            total_deviation=float(costs[best_c]),
            n_iter=0,
            n_distance_evals=n * n,
            regime_used="oracle_ilp_k_eq_1",
            converged=True,
        )

    if k_int == n:
        medoids = np.arange(n, dtype=np.int64)
        td = float(np.sum(w * np.diag(D)))
        return MedoidResult(
            medoid_indices=medoids,
            labels=np.arange(n, dtype=np.int64),
            total_deviation=td,
            n_iter=0,
            n_distance_evals=n,
            regime_used="oracle_ilp_k_eq_n",
            converged=True,
        )

    if k_int == n - 1:
        if np.all(np.diag(D) <= 1e-15):
            D_tmp = D.copy()
            np.fill_diagonal(D_tmp, np.inf)
            best_r = int(np.argmin(w * np.min(D_tmp, axis=1)))
        else:
            best_r = 0
            best_cost = np.inf
            all_idx = np.arange(n, dtype=np.int64)
            for r in range(n):
                M_r = np.delete(all_idx, r)
                c_r = float(np.sum(w * np.min(D[:, M_r], axis=1)))
                if c_r < best_cost:
                    best_cost = c_r
                    best_r = r
        medoids = np.delete(np.arange(n, dtype=np.int64), best_r)
        sub = D[:, medoids]
        labels = np.argmin(sub, axis=1).astype(np.int64)
        td = float(np.sum(w * sub[np.arange(n), labels]))
        return MedoidResult(
            medoid_indices=medoids,
            labels=labels,
            total_deviation=td,
            n_iter=0,
            n_distance_evals=n * n,
            regime_used="oracle_ilp_k_eq_n_minus_1",
            converged=True,
        )

    c, constraints, bounds = _build_milp_system(D, k_int, w)
    integrality = np.zeros(n + n * n, dtype=np.int64)
    integrality[:n] = 1  # y_j binary, x_{ij} continuous (vertex integrality)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": float(time_limit)},
    )
    if not res.success:
        raise RuntimeError(f"HiGHS MILP failed (status={res.status}): {res.message}")

    y_vals = np.asarray(res.x[:n], dtype=np.float64)
    medoids = np.where(np.round(y_vals) == 1)[0].astype(np.int64)
    if len(medoids) != k_int:
        medoids = np.sort(np.argsort(y_vals)[-k_int:]).astype(np.int64)

    # Always recompute labels from D[:, medoids] (guards w_i == 0 fractional x_{ij} ties)
    sub = D[:, medoids]
    labels = np.argmin(sub, axis=1).astype(np.int64)
    td = float(np.sum(w * sub[np.arange(n), labels]))

    return MedoidResult(
        medoid_indices=medoids,
        labels=labels,
        total_deviation=td,
        n_iter=1,
        n_distance_evals=n * n,
        regime_used="oracle_ilp",
        converged=True,
    )


solve_kmedoids_ilp = ilp_kmedoids


def lagrangian_dual_lower_bound(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    weights: Optional[np.ndarray] = None,
    max_iter: int = 500,
    ub: Optional[float] = None,
    device: str = "auto",
    matrix_free: bool = False,
) -> float:
    """Compute certified dual lower bound `<= OPT_k` via Cornuejols-Fisher-Nemhauser Polyak ascent."""
    if metric == "precomputed":
        D = validate_dissimilarity_matrix(D_or_X, name="D")
        n = D.shape[0]
        X_raw = None
    else:
        if metric not in FEATURE_METRICS:
            raise ValueError(f"Unknown metric {metric!r}; expected 'precomputed' or {FEATURE_METRICS}")
        X_raw = validate_features(D_or_X, name="X", dtype=np.float64)
        n = X_raw.shape[0]
        D = None

    k_int = validate_k(k, n)
    w = validate_weights(weights, n)

    if k_int == 1 or k_int == n or k_int == n - 1:
        res_exact = ilp_kmedoids(
            D_or_X, k=k_int, metric=metric, weights=w, max_n=max(n, 300), device=device
        )
        return float(res_exact.total_deviation)

    # Decide matrix vs matrix-free tiled evaluation
    use_tiled = D is None and (matrix_free or n > 2048)
    if D is None and not use_tiled:
        assert X_raw is not None
        D = np.asarray(
            tiled_pairwise_distances(X_raw, X_raw, metric=metric, device=device, center=True),
            dtype=np.float64,
        )

    primal_res = faster_pam(
        D if D is not None else X_raw,
        k=k_int,
        metric="precomputed" if D is not None else metric,
        init="lab",
        weights=w,
        random_state=0,
        device=device,
        matrix_free=use_tiled,
    )
    cur_ub = float(primal_res.total_deviation if ub is None else min(float(ub), primal_res.total_deviation))

    ctx = GpuTileContext(X_raw, metric=metric, device=device) if use_tiled and X_raw is not None else None

    # Initialize lambda from half of primal assignment costs (guarantees L(lam) >= 0 on reflexive D)
    if D is not None:
        sub_primal = D[:, primal_res.medoid_indices]
        d1_primal = np.min(sub_primal, axis=1)
        wD = w[:, None] * D
    else:
        assert ctx is not None
        sub_primal = ctx.eval_cols(primal_res.medoid_indices)
        d1_primal = np.min(sub_primal, axis=1)
        wD = None

    if D is not None:
        def _dist_full(rows: np.ndarray, col: int) -> np.ndarray:
            return D[rows, col]
    else:
        assert ctx is not None
        col_buf = np.empty(1, dtype=np.int64)

        def _dist_full(rows: np.ndarray, col: int) -> np.ndarray:
            col_buf[0] = col
            return ctx.eval_subset(rows, col_buf, zero_self=True)[:, 0]

    lam = 0.5 * w * d1_primal
    best_lb = -np.inf
    theta = 2.0
    no_improve = 0
    m_blk = 4096 if (ctx is not None and ctx.device == "cuda") else 2048

    for _ in range(max_iter):
        if wD is not None:
            diff = wD - lam[:, None]
            c_vec = np.sum(np.minimum(0.0, diff), axis=0, dtype=np.float64)
            S_k, S_k_div, S_k_wdiv = _extract_sk_candidates(c_vec, k_int, _dist_full)
            L_val = float(np.sum(lam) + np.sum(c_vec[S_k]))
            g = 1.0 - np.sum(diff[:, S_k] < 0.0, axis=1, dtype=np.float64)
            td_sk = float(np.sum(w * np.min(D[:, S_k], axis=1)))
            if not np.array_equal(S_k_div, S_k):
                td_sk_div = float(np.sum(w * np.min(D[:, S_k_div], axis=1)))
                if td_sk_div < td_sk:
                    td_sk = td_sk_div
            if not np.array_equal(S_k_wdiv, S_k) and not np.array_equal(S_k_wdiv, S_k_div):
                td_sk_wdiv = float(np.sum(w * np.min(D[:, S_k_wdiv], axis=1)))
                if td_sk_wdiv < td_sk:
                    td_sk = td_sk_wdiv
        else:
            assert X_raw is not None and ctx is not None
            c_vec, _, _ = tiled_lagrangian_column_costs(
                X_raw, w, lam, k=None, metric=metric, device=device, ctx=ctx
            )
            S_k, S_k_div, S_k_wdiv = _extract_sk_candidates(
                c_vec, k_int, _dist_full, pool_ctx=ctx
            )
            L_val = float(np.sum(lam) + np.sum(c_vec[S_k]))
            g = np.ones(n, dtype=np.float64)
            td_sk = 0.0
            for r0 in range(0, n, m_blk):
                r1 = min(n, r0 + m_blk)
                D_tile = ctx.eval_tile(r0, r1, S_k, zero_self=True)
                wd = w[r0:r1, None] * D_tile
                g[r0:r1] -= np.sum(wd < lam[r0:r1, None], axis=1)
                td_sk += float(np.sum(w[r0:r1] * np.min(D_tile, axis=1)))
            if not np.array_equal(S_k_div, S_k):
                td_sk_div = 0.0
                for r0 in range(0, n, m_blk):
                    r1 = min(n, r0 + m_blk)
                    D_tile_div = ctx.eval_tile(r0, r1, S_k_div, zero_self=True)
                    td_sk_div += float(np.sum(w[r0:r1] * np.min(D_tile_div, axis=1)))
                if td_sk_div < td_sk:
                    td_sk = td_sk_div
            if not np.array_equal(S_k_wdiv, S_k) and not np.array_equal(S_k_wdiv, S_k_div):
                td_sk_wdiv = 0.0
                for r0 in range(0, n, m_blk):
                    r1 = min(n, r0 + m_blk)
                    D_tile_wdiv = ctx.eval_tile(r0, r1, S_k_wdiv, zero_self=True)
                    td_sk_wdiv += float(np.sum(w[r0:r1] * np.min(D_tile_wdiv, axis=1)))
                if td_sk_wdiv < td_sk:
                    td_sk = td_sk_wdiv

        if td_sk < cur_ub:
            cur_ub = td_sk

        if L_val > best_lb + 1e-12 * max(1.0, abs(cur_ub)):
            best_lb = L_val
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 15:
                theta *= 0.5
                no_improve = 0

        if best_lb >= cur_ub - 1e-9 * max(1.0, cur_ub):
            break

        g_norm2 = float(np.dot(g, g))
        if g_norm2 <= 0.0 or theta < 1e-6:
            break

        gap = max(0.0, cur_ub - L_val)
        alpha = theta * gap / g_norm2
        lam = lam + alpha * g

    return float(best_lb)


lagrangian_dual_bound = lagrangian_dual_lower_bound


def dual_bridge_escape_and_bound(
    D_or_X: np.ndarray,
    coreset_indices: np.ndarray,
    coreset_weights: np.ndarray,
    full_weights: np.ndarray,
    medoids_init: np.ndarray,
    metric: str = "euclidean",
    r_w: float = 1.0,
    epsilon_eff: float = 0.05,
    delta: float = 0.05,
    max_iter: int = 60,
    upgrade_to_full_x: bool = True,
    is_metric: Optional[bool] = None,
    device: str = "auto",
    tol: float = 1e-9,
    *,
    _ctx_full: Optional[GpuTileContext] = None,
    is_certified_coreset: bool = False,
) -> DualBridgeResult:
    """Compute certified Theorem 7 Coreset-to-Full-Space Lagrangian bound and S_k(lam) escape."""
    max_it = _validate_non_bool_int(max_iter, "max_iter", 1)
    r_w_f = _validate_non_bool_float(r_w, "r_w", min_val=0.0, strict_min=True)
    eps_eff = _validate_non_bool_float(epsilon_eff, "epsilon_eff", min_val=0.0, strict_min=False)
    delta_f = _validate_non_bool_float(
        delta, "delta", min_val=0.0, strict_min=True, max_val=1.0, strict_max=True
    )
    tol_f = _validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)

    if metric == "precomputed":
        if _ctx_full is not None:
            raise ValueError("_ctx_full cannot be provided when metric='precomputed'")
        D_mat = validate_dissimilarity_matrix(D_or_X, name="D")
        certified = validate_metric_certification("precomputed", is_metric, D=D_mat, spot_check=True)
        X_arr = None
        n = D_mat.shape[0]
        ctx_full: Optional[GpuTileContext] = None
    else:
        if metric not in FEATURE_METRICS:
            raise ValueError(f"Unknown metric {metric!r}; expected 'precomputed' or {FEATURE_METRICS}")
        certified = validate_metric_certification(metric, is_metric, D=None, spot_check=False)
        D_mat = None
        if _ctx_full is not None:
            if not isinstance(_ctx_full, GpuTileContext):
                raise ValueError("_ctx_full must be a GpuTileContext instance")
            if _ctx_full.metric != metric:
                raise ValueError(
                    f"_ctx_full metric mismatch: {_ctx_full.metric!r} != {metric!r}"
                )
            d_shape = getattr(D_or_X, "shape", None)
            if d_shape is None or tuple(d_shape) != (_ctx_full.n, _ctx_full.d):
                raise ValueError(
                    f"D_or_X shape {d_shape} does not match _ctx_full shape {(_ctx_full.n, _ctx_full.d)}"
                )
            ctx_full = _ctx_full
            X_arr = ctx_full.X_raw
            n = ctx_full.n
        else:
            X_arr = validate_features(D_or_X, name="X", dtype=None)
            n = X_arr.shape[0]
            ctx_full = GpuTileContext(X_arr, metric=metric, device=device)

    W_raw = np.asarray(coreset_indices)
    if (
        W_raw.ndim != 1
        or len(W_raw) == 0
        or np.issubdtype(W_raw.dtype, np.bool_)
        or not np.issubdtype(W_raw.dtype, np.integer)
    ):
        raise ValueError("coreset_indices must be a non-empty 1D integer array")
    W = np.ascontiguousarray(W_raw, dtype=np.int64)
    m = len(W)
    if np.any((W < 0) | (W >= n)) or len(np.unique(W)) != m:
        raise ValueError("coreset_indices must contain unique indices in [0, n)")

    med_raw = np.asarray(medoids_init)
    if (
        med_raw.ndim != 1
        or np.issubdtype(med_raw.dtype, np.bool_)
        or not np.issubdtype(med_raw.dtype, np.integer)
    ):
        raise ValueError("medoids_init must be a 1D integer array")
    k_int = validate_k(len(med_raw), n)
    if m < k_int:
        raise ValueError(f"coreset size m={m} must be >= k={k_int}")
    meds_init = np.ascontiguousarray(med_raw, dtype=np.int64)
    if np.any((meds_init < 0) | (meds_init >= n)) or len(np.unique(meds_init)) != k_int:
        raise ValueError("medoids_init must contain k unique indices in [0, n)")

    w_core = validate_weights(coreset_weights, m)
    w_full = validate_weights(full_weights, n)

    if metric == "precomputed" and not certified and m < n:
        raise ValueError(
            "Coreset-based DualBridge bound requires certified A1/A2 space when m < n"
        )

    p_exp = 2 if metric in ("sqeuclidean", "cosine") else 1
    evals = 0
    m_blk_full = 4096 if (ctx_full is not None and ctx_full.device == "cuda") else 2048

    if D_mat is not None:
        d1_full_init = np.min(D_mat[:, meds_init], axis=1)
    else:
        assert ctx_full is not None
        d1_full_init = np.empty(n, dtype=np.float64)
        for r0 in range(0, n, m_blk_full):
            r1 = min(n, r0 + m_blk_full)
            tile = ctx_full.eval_tile(r0, r1, meds_init, zero_self=True)
            d1_full_init[r0:r1] = np.min(tile, axis=1)
    evals += n * k_int
    td_init_X = float(np.dot(w_full, d1_full_init))
    d1_W_init = d1_full_init[W]
    td_init_W = float(np.dot(w_core, d1_W_init))

    lam = 0.5 * w_core * d1_W_init
    init_in_W = bool(np.all(np.isin(meds_init, W)))
    cur_ub_W = td_init_W if init_in_W else np.inf

    use_mat_W = D_mat is not None or m <= 2048
    if D_mat is not None:
        D_W: Optional[np.ndarray] = np.ascontiguousarray(D_mat[np.ix_(W, W)], dtype=np.float64)
        wD_W: Optional[np.ndarray] = w_core[:, None] * D_W
        ctx_W: Optional[GpuTileContext] = None
        X_W: Optional[np.ndarray] = None
        evals += m * m
    elif use_mat_W:
        assert X_arr is not None
        X_W = np.ascontiguousarray(X_arr[W])
        D_W = np.asarray(
            tiled_pairwise_distances(X_W, X_W, metric=metric, device=device, center=True),
            dtype=np.float64,
        )
        wD_W = w_core[:, None] * D_W
        ctx_W = None
        evals += m * m
    else:
        assert X_arr is not None
        X_W = np.ascontiguousarray(X_arr[W])
        D_W = None
        wD_W = None
        ctx_W = GpuTileContext(X_W, metric=metric, device=device)

    if D_W is not None:
        def _dist_W(rows_loc: np.ndarray, col_loc: int) -> np.ndarray:
            return D_W[rows_loc, col_loc]
    else:
        assert ctx_W is not None
        col_buf_W = np.empty(1, dtype=np.int64)

        def _dist_W(rows_loc: np.ndarray, col_loc: int) -> np.ndarray:
            col_buf_W[0] = col_loc
            return ctx_W.eval_subset(rows_loc, col_buf_W, zero_self=True)[:, 0]

    best_lb_W = -np.inf
    best_lam = lam.copy()
    theta = 2.0
    no_improve = 0
    stall_steps = 0
    t_min = min(max_it, max(10, int(math.ceil(0.25 * max_it))))
    best_td_sk_W = np.inf
    best_td_div_W = np.inf
    best_td_wdiv_W = np.inf
    best_M_W: Optional[np.ndarray] = None
    best_M_div_W: Optional[np.ndarray] = None
    best_M_wdiv_W: Optional[np.ndarray] = None
    m_blk_W = 4096 if (ctx_W is not None and ctx_W.device == "cuda") else 2048

    for t_iter in range(max_it):
        if wD_W is not None and D_W is not None:
            diff = wD_W - lam[:, None]
            c_vec = np.sum(np.minimum(0.0, diff), axis=0, dtype=np.float64)
            S_k_loc, S_k_div_loc, S_k_wdiv_loc = _extract_sk_candidates(c_vec, k_int, _dist_W)
            L_val = float(np.sum(lam) + np.sum(c_vec[S_k_loc]))
            g = 1.0 - np.sum(diff[:, S_k_loc] < 0.0, axis=1, dtype=np.float64)
            td_sk_W = float(np.sum(w_core * np.min(D_W[:, S_k_loc], axis=1)))
            if np.array_equal(S_k_div_loc, S_k_loc):
                td_sk_div_W = td_sk_W
            else:
                td_sk_div_W = float(np.sum(w_core * np.min(D_W[:, S_k_div_loc], axis=1)))
            if np.array_equal(S_k_wdiv_loc, S_k_loc):
                td_sk_wdiv_W = td_sk_W
            elif np.array_equal(S_k_wdiv_loc, S_k_div_loc):
                td_sk_wdiv_W = td_sk_div_W
            else:
                td_sk_wdiv_W = float(np.sum(w_core * np.min(D_W[:, S_k_wdiv_loc], axis=1)))
        else:
            assert X_W is not None and ctx_W is not None
            c_vec, _, _ = tiled_lagrangian_column_costs(
                X_W, w_core, lam, k=None, metric=metric, device=device, ctx=ctx_W
            )
            evals += m * m
            S_k_loc, S_k_div_loc, S_k_wdiv_loc = _extract_sk_candidates(
                c_vec, k_int, _dist_W, pool_ctx=ctx_W
            )
            L_val = float(np.sum(lam) + np.sum(c_vec[S_k_loc]))
            g = np.ones(m, dtype=np.float64)
            td_sk_W = 0.0
            for r0 in range(0, m, m_blk_W):
                r1 = min(m, r0 + m_blk_W)
                D_tile = ctx_W.eval_tile(r0, r1, S_k_loc, zero_self=True)
                wd = w_core[r0:r1, None] * D_tile
                g[r0:r1] -= np.sum(wd < lam[r0:r1, None], axis=1)
                td_sk_W += float(np.sum(w_core[r0:r1] * np.min(D_tile, axis=1)))
            evals += m * k_int
            if np.array_equal(S_k_div_loc, S_k_loc):
                td_sk_div_W = td_sk_W
            else:
                td_sk_div_W = 0.0
                for r0 in range(0, m, m_blk_W):
                    r1 = min(m, r0 + m_blk_W)
                    D_tile_div = ctx_W.eval_tile(r0, r1, S_k_div_loc, zero_self=True)
                    td_sk_div_W += float(np.sum(w_core[r0:r1] * np.min(D_tile_div, axis=1)))
                evals += m * k_int
            if np.array_equal(S_k_wdiv_loc, S_k_loc):
                td_sk_wdiv_W = td_sk_W
            elif np.array_equal(S_k_wdiv_loc, S_k_div_loc):
                td_sk_wdiv_W = td_sk_div_W
            else:
                td_sk_wdiv_W = 0.0
                for r0 in range(0, m, m_blk_W):
                    r1 = min(m, r0 + m_blk_W)
                    D_tile_wdiv = ctx_W.eval_tile(r0, r1, S_k_wdiv_loc, zero_self=True)
                    td_sk_wdiv_W += float(np.sum(w_core[r0:r1] * np.min(D_tile_wdiv, axis=1)))
                evals += m * k_int

        if td_sk_W < best_td_sk_W:
            best_td_sk_W = td_sk_W
            best_M_W = W[S_k_loc].copy()
        if td_sk_div_W < best_td_div_W:
            best_td_div_W = td_sk_div_W
            best_M_div_W = W[S_k_div_loc].copy()
        if td_sk_wdiv_W < best_td_wdiv_W:
            best_td_wdiv_W = td_sk_wdiv_W
            best_M_wdiv_W = W[S_k_wdiv_loc].copy()

        step_ub = min(td_sk_W, td_sk_div_W, td_sk_wdiv_W)
        primal_improved = step_ub < cur_ub_W
        if primal_improved:
            cur_ub_W = step_ub

        ref_scale = abs(cur_ub_W) if np.isfinite(cur_ub_W) else 1.0
        dual_sig_improved = L_val > best_lb_W + 1e-4 * max(1.0, ref_scale)

        if L_val > best_lb_W + 1e-12 * max(1.0, ref_scale):
            best_lb_W = L_val
            best_lam = lam.copy()
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 8:
                theta *= 0.5
                no_improve = 0

        if dual_sig_improved or primal_improved:
            stall_steps = 0
        else:
            stall_steps += 1

        if np.isfinite(cur_ub_W) and best_lb_W >= cur_ub_W - 1e-9 * max(1.0, cur_ub_W):
            break
        if (t_iter + 1) >= t_min and stall_steps >= 12 and theta <= 1.0:
            break

        g_norm2 = float(np.dot(g, g))
        if g_norm2 <= 0.0 or theta < 1e-6:
            break

        gap = max(0.0, cur_ub_W - L_val)
        alpha = theta * gap / g_norm2
        lam = lam + alpha * g

    proposals: list[np.ndarray] = []
    if best_M_W is not None:
        proposals.append(best_M_W)
    if best_M_div_W is not None:
        proposals.append(best_M_div_W)
    if best_M_wdiv_W is not None:
        proposals.append(best_M_wdiv_W)

    lb_W = max(0.0, r_w_f * best_lb_W) / (float(2 ** p_exp) * (1.0 + eps_eff))

    if m == n:
        best_L_X: Optional[float] = float(best_lb_W)
        dual_lb = max(0.0, r_w_f * best_L_X) / (1.0 + eps_eff)
        cert_pool = "X"
    elif upgrade_to_full_x:
        if D_mat is not None:
            c_X = np.sum(
                np.minimum(0.0, w_core[:, None] * D_mat[W, :] - best_lam[:, None]),
                axis=0,
                dtype=np.float64,
            )
            evals += m * n

            def _dist_X(rows_g: np.ndarray, col_g: int) -> np.ndarray:
                return D_mat[rows_g, col_g]
        else:
            assert ctx_full is not None
            c_X = tiled_bipartite_lagrangian_column_costs(
                None,
                X_arr,
                w_core,
                best_lam,
                W,
                metric=metric,
                device=device,
                ctx_full=ctx_full,
            )
            evals += m * n
            col_buf_X = np.empty(1, dtype=np.int64)

            def _dist_X(rows_g: np.ndarray, col_g: int) -> np.ndarray:
                col_buf_X[0] = col_g
                return ctx_full.eval_subset(rows_g, col_buf_X, zero_self=True)[:, 0]

        S_k_X, S_k_X_div, S_k_X_wdiv = _extract_sk_candidates(
            c_X, k_int, _dist_X, pool_ctx=ctx_full
        )
        best_L_X = float(np.sum(best_lam) + np.sum(c_X[S_k_X]))
        lb_X = max(0.0, r_w_f * best_L_X) / (1.0 + eps_eff)
        if lb_X >= lb_W:
            dual_lb = lb_X
            cert_pool = "X"
        else:
            dual_lb = lb_W
            cert_pool = "W"
        proposals.append(S_k_X)
        proposals.append(S_k_X_div)
        proposals.append(S_k_X_wdiv)
    else:
        best_L_X = None
        dual_lb = lb_W
        cert_pool = "W"

    cur_meds = np.sort(meds_init)
    cur_td = td_init_X
    escaped = False
    accept_thresh = td_init_X - tol_f * max(1.0, td_init_X)
    seen: set[tuple[int, ...]] = {tuple(cur_meds.tolist())}
    uniq_props: list[np.ndarray] = []
    for prop in proposals:
        prop_sorted = np.sort(np.asarray(prop, dtype=np.int64))
        key = tuple(prop_sorted.tolist())
        if key in seen:
            continue
        seen.add(key)
        uniq_props.append(prop_sorted)

    if uniq_props and bool(is_certified_coreset) and 0.0 <= eps_eff < 1.0:
        U_w = np.unique(np.concatenate(uniq_props))
        if D_mat is not None:
            D_w_U = np.ascontiguousarray(D_mat[np.ix_(W, U_w)], dtype=np.float64)
        else:
            assert ctx_full is not None
            D_w_U = np.empty((m, len(U_w)), dtype=np.float64)
            for r0 in range(0, m, m_blk_full):
                r1 = min(m, r0 + m_blk_full)
                D_w_U[r0:r1] = ctx_full.eval_subset(W[r0:r1], U_w, zero_self=True)
        evals += m * len(U_w)
        w_screen_thr = ((1.0 + eps_eff) / (1.0 - eps_eff)) * td_init_W * (1.0 + 1e-12) + 1e-12
        surv_props: list[np.ndarray] = []
        for prop_sorted in uniq_props:
            local_cols = np.searchsorted(U_w, prop_sorted)
            td_w_prop = float(np.dot(w_core, np.min(D_w_U[:, local_cols], axis=1)))
            if td_w_prop <= w_screen_thr:
                surv_props.append(prop_sorted)
    else:
        surv_props = uniq_props

    if surv_props:
        U_len = int(len(np.unique(np.concatenate(surv_props))))
        td_props = tiled_eval_union_td(
            D_mat if D_mat is not None else ctx_full,
            w_full,
            surv_props,
            device=device,
        )
        evals += n * U_len
        best_p_idx = int(np.argmin(td_props))
        td_best = float(td_props[best_p_idx])
        if td_best < accept_thresh and td_best < cur_td:
            cur_td = td_best
            cur_meds = surv_props[best_p_idx]
            escaped = True

    duality_gap = max(0.0, cur_td - dual_lb)

    return DualBridgeResult(
        medoid_indices=cur_meds,
        total_deviation=float(cur_td),
        dual_lower_bound=float(dual_lb),
        duality_gap=float(duality_gap),
        effective_epsilon=float(eps_eff),
        rescaling_factor_rw=float(r_w_f),
        certificate_delta=float(delta_f),
        certificate_pool=cert_pool,
        escaped=bool(escaped),
        L_W=float(best_lb_W),
        L_X=best_L_X,
        n_distance_evals=int(evals),
    )


__all__ = [
    "DualBridgeResult",
    "ilp_kmedoids",
    "solve_kmedoids_ilp",
    "lagrangian_dual_lower_bound",
    "lagrangian_dual_bound",
    "dual_bridge_escape_and_bound",
]
