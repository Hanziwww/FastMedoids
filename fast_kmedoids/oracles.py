# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Exact small-n global verifiers (HiGHS MILP, Lagrangian dual) & Rust DualBridge wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from fast_kmedoids._rs_bridge import (
    get_rs,
    prep_2d_array,
    prep_int_1d_array,
    resolve_weights_pair,
    validate_device_str,
    validate_non_bool_float,
    validate_non_bool_int,
    validate_precision_mode,
    validate_strict_bool,
)
from fast_kmedoids.backends.gemm_tiled import (
    GpuTileContext,
    tiled_lagrangian_column_costs,
    tiled_pairwise_distances,
)
from fast_kmedoids.exact import faster_pam
from fast_kmedoids.metrics import (
    FEATURE_METRICS,
    deduplicate_weighted_rows,
    validate_dissimilarity_matrix,
    validate_features,
    validate_k,
    validate_weights,
)
from fast_kmedoids.types import MedoidResult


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


def _extract_sk_candidates(
    c_vec: np.ndarray,
    k_int: int,
    dist_fn: Callable[[np.ndarray, int], np.ndarray],
    *,
    pool_ctx: Optional[GpuTileContext] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `S_k(lam)`, distance-diversified `S_k^{div}(lam)`, and dual-weighted `S_k^{wdiv}(lam)`."""
    _ = pool_ctx
    m = len(c_vec)
    neg_idx = np.where(c_vec < 0.0)[0].astype(np.int64, copy=False)

    def _make_pool_dist_fn(sub_pool: np.ndarray) -> Callable[[int], np.ndarray]:
        col_cache: dict[int, np.ndarray] = {}

        def _query(nxt: int) -> np.ndarray:
            cached = col_cache.get(nxt)
            if cached is None:
                cached = np.maximum(
                    0.0, np.asarray(dist_fn(sub_pool, nxt), dtype=np.float64)
                )
                col_cache[nxt] = cached
            return cached

        return _query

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


def _build_milp_system(
    D: np.ndarray, k: int, w: np.ndarray
) -> tuple[np.ndarray, LinearConstraint, Bounds]:
    """Construct sparse CSC MILP system for the exact weighted k-median problem."""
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
            raise ValueError(
                f"Unknown metric {metric!r}; expected 'precomputed' or {FEATURE_METRICS}"
            )
        X_raw = validate_features(D_or_X, name="X", dtype=np.float64)
        n = X_raw.shape[0]
        D = None

    k_int = validate_k(k, n)
    w = validate_weights(weights, n)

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
    integrality[:n] = 1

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
            raise ValueError(
                f"Unknown metric {metric!r}; expected 'precomputed' or {FEATURE_METRICS}"
            )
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
    cur_ub = float(
        primal_res.total_deviation if ub is None else min(float(ub), primal_res.total_deviation)
    )

    ctx = (
        GpuTileContext(X_raw, metric=metric, device=device)
        if use_tiled and X_raw is not None
        else None
    )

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
    precision_mode: str = "auto",
) -> DualBridgeResult:
    """Compute certified Theorem 7 Coreset-to-Full-Space Lagrangian bound via Rust."""
    if _ctx_full is not None:
        if metric == "precomputed":
            raise ValueError("_ctx_full cannot be provided when metric='precomputed'")
        if not isinstance(_ctx_full, GpuTileContext):
            raise ValueError("_ctx_full must be a GpuTileContext instance")
        if _ctx_full.metric != metric:
            raise ValueError(
                f"_ctx_full metric mismatch: {_ctx_full.metric!r} != {metric!r}"
            )
        d_shape = getattr(D_or_X, "shape", None)
        if d_shape is None or tuple(d_shape) != (_ctx_full.n, _ctx_full.d):
            raise ValueError(
                f"D_or_X shape {d_shape} does not match _ctx_full shape "
                f"{(_ctx_full.n, _ctx_full.d)}"
            )

    arr = prep_2d_array(
        D_or_X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    w_idx = prep_int_1d_array(coreset_indices, "coreset_indices")
    w_core = resolve_weights_pair(coreset_weights, None)
    w_full = resolve_weights_pair(full_weights, None)
    assert w_core is not None and w_full is not None
    meds_in = prep_int_1d_array(medoids_init, "medoids_init")

    r_w_f = validate_non_bool_float(r_w, "r_w", min_val=0.0, strict_min=True)
    eps_eff = validate_non_bool_float(
        epsilon_eff, "epsilon_eff", min_val=0.0, strict_min=False
    )
    delta_f = validate_non_bool_float(
        delta, "delta", min_val=0.0, strict_min=True, max_val=1.0, strict_max=True
    )
    max_it = validate_non_bool_int(max_iter, "max_iter", 1)
    upg = validate_strict_bool(upgrade_to_full_x, "upgrade_to_full_x")
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    dev = validate_device_str(device)
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    cert_core = validate_strict_bool(is_certified_coreset, "is_certified_coreset")
    p_mode = validate_precision_mode(precision_mode) or "auto"

    d = get_rs().dual_bridge_escape_and_bound(
        arr,
        w_idx,
        w_core,
        w_full,
        meds_in,
        metric=metric,
        r_w=r_w_f,
        epsilon_eff=eps_eff,
        delta=delta_f,
        max_iter=max_it,
        upgrade_to_full_x=upg,
        is_metric=is_m,
        tol=tol_f,
        is_certified_coreset=cert_core,
        precision_mode=p_mode,
        device=dev,
    )
    return DualBridgeResult(
        medoid_indices=np.ascontiguousarray(d["medoid_indices"], dtype=np.int64),
        total_deviation=float(d["total_deviation"]),
        dual_lower_bound=float(d["dual_lower_bound"]),
        duality_gap=float(d["duality_gap"]),
        effective_epsilon=float(d["effective_epsilon"]),
        rescaling_factor_rw=float(d["rescaling_factor_rw"]),
        certificate_delta=float(d["certificate_delta"]),
        certificate_pool=str(d["certificate_pool"]),
        escaped=bool(d["escaped"]),
        L_W=float(d["L_W"]),
        L_X=(float(d["L_X"]) if d.get("L_X") is not None else None),
        n_distance_evals=int(d["n_distance_evals"]),
    )


__all__ = [
    "DualBridgeResult",
    "ilp_kmedoids",
    "solve_kmedoids_ilp",
    "lagrangian_dual_lower_bound",
    "lagrangian_dual_bound",
    "dual_bridge_escape_and_bound",
]
