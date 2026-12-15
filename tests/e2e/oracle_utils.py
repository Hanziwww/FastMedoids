# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Strictly isolated standalone reference oracle and synthetic generators.

ISOLATION INVARIANT:
This module MUST ONLY import Python stdlib, `numpy`, and `scipy`.
It MUST NEVER import `fast_kmedoids` or GPU/JIT libraries so it remains a
completely independent ground-truth verifier for E2E tests and benchmarks.
"""

from __future__ import annotations

import itertools
import math
from typing import Optional

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial.distance import cdist


SUPPORTED_METRICS = ("euclidean", "sqeuclidean", "manhattan", "chebyshev", "cosine")


def _validate_2d_features(X: np.ndarray, name: str = "X") -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return arr


def _validate_dissimilarity_matrix(D: np.ndarray) -> np.ndarray:
    arr = np.asarray(D, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Precomputed D must be square 2D, got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("Precomputed D must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Precomputed D contains NaN or Inf values")
    if np.any(arr < -1e-12):
        raise ValueError("Precomputed D contains negative entries")
    return np.maximum(arr, 0.0)


def _validate_weights(sample_weight: Optional[np.ndarray], n: int) -> np.ndarray:
    if sample_weight is None:
        return np.ones(n, dtype=np.float64)
    w = np.asarray(sample_weight, dtype=np.float64)
    if w.ndim != 1 or w.shape[0] != n:
        raise ValueError(f"sample_weight must have shape ({n},), got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("sample_weight contains NaN or Inf")
    if np.any(w < 0.0):
        raise ValueError("sample_weight must be non-negative")
    if float(np.sum(w)) <= 0.0:
        raise ValueError("sample_weight sum must be strictly positive")
    return w


def _validate_k(k: int, n: int) -> int:
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be an integer, got {type(k).__name__}")
    k_int = int(k)
    if k_int <= 0 or k_int > n:
        raise ValueError(f"k must satisfy 1 <= k <= n ({n}), got k={k_int}")
    return k_int


def oracle_pairwise_distances(
    X_a: np.ndarray,
    X_b: Optional[np.ndarray] = None,
    metric: str = "euclidean",
) -> np.ndarray:
    """Compute exact float64 pairwise distances via direct coordinate differences.

    Never uses norm-dot-product tricks (`||a||^2 + ||b||^2 - 2 a.b`) so it avoids
    catastrophic cancellation on large-offset inputs. Handles zero-norm vectors
    in `"cosine"` deterministically without NaNs: `0.0` if both zero, else `1.0`.
    """
    A = _validate_2d_features(X_a, "X_a")
    B = A if X_b is None else _validate_2d_features(X_b, "X_b")
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {A.shape[1]} != {B.shape[1]}")

    if metric == "euclidean":
        return np.asarray(cdist(A, B, metric="euclidean"), dtype=np.float64)
    if metric == "sqeuclidean":
        return np.asarray(cdist(A, B, metric="sqeuclidean"), dtype=np.float64)
    if metric == "manhattan":
        return np.asarray(cdist(A, B, metric="cityblock"), dtype=np.float64)
    if metric == "chebyshev":
        return np.asarray(cdist(A, B, metric="chebyshev"), dtype=np.float64)
    if metric == "cosine":
        max_a = np.max(np.abs(A), axis=1)
        max_b = np.max(np.abs(B), axis=1)
        safe_max_a = np.where(max_a == 0.0, 1.0, max_a)
        safe_max_b = np.where(max_b == 0.0, 1.0, max_b)

        scaled_a = A / safe_max_a[:, None]
        scaled_b = B / safe_max_b[:, None]
        norms_scaled_a = np.linalg.norm(scaled_a, axis=1)
        norms_scaled_b = np.linalg.norm(scaled_b, axis=1)

        # Check ||row||_2 <= 1e-15 without multiplying huge max_a * norm_scaled (prevents 1e160+ overflow)
        zero_a = (max_a == 0.0) | ((max_a <= 1e-10) & (max_a * norms_scaled_a <= 1e-15))
        zero_b = (max_b == 0.0) | ((max_b <= 1e-10) & (max_b * norms_scaled_b <= 1e-15))

        safe_norm_a = np.where(zero_a[:, None] | (norms_scaled_a[:, None] == 0.0), 1.0, norms_scaled_a[:, None])
        safe_norm_b = np.where(zero_b[:, None] | (norms_scaled_b[:, None] == 0.0), 1.0, norms_scaled_b[:, None])
        U_a = np.where(zero_a[:, None], 0.0, scaled_a / safe_norm_a)
        U_b = np.where(zero_b[:, None], 0.0, scaled_b / safe_norm_b)

        sim = np.clip(U_a @ U_b.T, -1.0, 1.0)
        dist = np.clip(1.0 - sim, 0.0, 2.0)

        # Avoid 1.0 - dot catastrophic cancellation for small angles (sim > 0.99)
        small_mask = (sim > 0.99) & (~zero_a[:, None]) & (~zero_b[None, :])
        if np.any(small_mask):
            ii, jj = np.where(small_mask)
            pair_chunk = 32768
            for s in range(0, len(ii), pair_chunk):
                e = min(len(ii), s + pair_chunk)
                diff = U_a[ii[s:e]] - U_b[jj[s:e]]
                hc = np.clip(0.5 * np.sum(diff * diff, axis=1), 0.0, 2.0)
                dist[ii[s:e], jj[s:e]] = hc

        # Deterministic zero-norm handling: (0,0)->0.0, (0,nonzero) or (nonzero,0)->1.0
        any_zero = zero_a[:, None] | zero_b[None, :]
        both_zero = zero_a[:, None] & zero_b[None, :]
        dist = np.where(any_zero, np.where(both_zero, 0.0, 1.0), dist)
        return np.asarray(dist, dtype=np.float64)

    raise ValueError(f"Unsupported metric {metric!r}; expected one of {SUPPORTED_METRICS}")


def oracle_total_deviation(
    D_or_X: np.ndarray,
    medoid_indices: np.ndarray,
    metric: str = "precomputed",
    sample_weight: Optional[np.ndarray] = None,
    chunk_size: int = 4096,
) -> tuple[float, np.ndarray]:
    """Compute exact float64 weighted k-medoids objective and cluster assignments.

    Uses chunked evaluation along `n` when `metric != "precomputed"` so large-n
    datasets (e.g. n=100,000) never trigger O(n*d) or O(n^2) memory spikes.
    """
    if metric == "precomputed":
        D = _validate_dissimilarity_matrix(D_or_X)
        n = D.shape[0]
        X = None
    else:
        X = _validate_2d_features(D_or_X, "X")
        n = X.shape[0]
        D = None

    medoids = np.asarray(medoid_indices)
    if medoids.ndim != 1 or medoids.shape[0] == 0:
        raise ValueError("medoid_indices must be a non-empty 1D integer array")
    if not np.issubdtype(medoids.dtype, np.integer):
        raise ValueError(f"medoid_indices must have integer dtype, got {medoids.dtype}")
    medoids = medoids.astype(np.int64, copy=False)
    if np.any((medoids < 0) | (medoids >= n)):
        raise ValueError(f"medoid_indices contains out-of-range indices for n={n}")
    if len(np.unique(medoids)) != len(medoids):
        raise ValueError("medoid_indices must contain unique indices")

    w = _validate_weights(sample_weight, n)

    if D is not None:
        sub = D[:, medoids]
        labels = np.argmin(sub, axis=1).astype(np.int64)
        min_d = sub[np.arange(n), labels]
        total = float(np.sum(w * min_d))
        return total, labels

    assert X is not None
    M_pts = X[medoids]
    labels = np.empty(n, dtype=np.int64)
    total = 0.0
    step = max(1, int(chunk_size))
    for start in range(0, n, step):
        end = min(n, start + step)
        d_chunk = oracle_pairwise_distances(X[start:end], M_pts, metric=metric)
        lbl_chunk = np.argmin(d_chunk, axis=1)
        labels[start:end] = lbl_chunk
        min_chunk = d_chunk[np.arange(end - start), lbl_chunk]
        total += float(np.sum(w[start:end] * min_chunk))

    return total, labels


def oracle_exact_1medoid(
    D: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> tuple[int, float]:
    """Exact O(n^2) 1-medoid solver for arbitrary non-negative square matrix D."""
    D_arr = _validate_dissimilarity_matrix(D)
    n = D_arr.shape[0]
    w = _validate_weights(sample_weight, n)
    costs = w @ D_arr
    best_idx = int(np.argmin(costs))
    return best_idx, float(costs[best_idx])


def oracle_exact_bruteforce(
    D: np.ndarray,
    k: int,
    sample_weight: Optional[np.ndarray] = None,
    max_combinations: int = 50_000,
) -> tuple[np.ndarray, float]:
    """Exact combinatorial brute-force k-medoids solver with C(n, k) guard."""
    D_arr = _validate_dissimilarity_matrix(D)
    n = D_arr.shape[0]
    k_int = _validate_k(k, n)
    w = _validate_weights(sample_weight, n)

    if k_int == 1:
        idx, cost = oracle_exact_1medoid(D_arr, w)
        return np.array([idx], dtype=np.int64), cost

    if k_int == n:
        medoids = np.arange(n, dtype=np.int64)
        cost, _ = oracle_total_deviation(D_arr, medoids, metric="precomputed", sample_weight=w)
        return medoids, cost

    total_combos = math.comb(n, k_int)
    if total_combos > max_combinations:
        raise ValueError(
            f"C({n}, {k_int}) = {total_combos} exceeds max_combinations={max_combinations}"
        )

    best_cost = math.inf
    best_combo: Optional[tuple[int, ...]] = None
    for combo in itertools.combinations(range(n), k_int):
        sub = D_arr[:, combo]
        cost = float(np.sum(w * np.min(sub, axis=1)))
        if cost < best_cost:
            best_cost = cost
            best_combo = combo

    assert best_combo is not None
    return np.array(best_combo, dtype=np.int64), float(best_cost)


def _build_kmedian_lp_matrices(D_arr: np.ndarray, k_int: int, w: np.ndarray):
    """Build sparse CSC constraint system for the k-median facility-location LP/MILP.

    Variables z = [y_0..y_{n-1}, x_{0,0}..x_{n-1,n-1}] (n + n^2 total).
    """
    n = D_arr.shape[0]
    num_vars = n + n * n

    c = np.zeros(num_vars, dtype=np.float64)
    c[n:] = (w[:, None] * D_arr).ravel()

    # Row block 1: sum_j y_j = k (1 row, n nnz)
    r_sum_y = np.zeros(n, dtype=np.int64)
    c_sum_y = np.arange(n, dtype=np.int64)
    v_sum_y = np.ones(n, dtype=np.float64)

    # Row block 2: sum_j x_{i,j} = 1 for all i (n rows, n^2 nnz)
    r_assign = 1 + np.repeat(np.arange(n, dtype=np.int64), n)
    c_assign = n + np.arange(n * n, dtype=np.int64)
    v_assign = np.ones(n * n, dtype=np.float64)

    # Row block 3: x_{i,j} - y_j <= 0 for all i, j (n^2 rows, 2*n^2 nnz)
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
    lb[0] = float(k_int)
    ub[0] = float(k_int)
    lb[1 : 1 + n] = 1.0
    ub[1 : 1 + n] = 1.0
    lb[1 + n :] = -np.inf
    ub[1 + n :] = 0.0

    constraints = LinearConstraint(A, lb, ub)
    bounds = Bounds(lb=0.0, ub=1.0)
    return c, constraints, bounds


def oracle_exact_ilp(
    D: np.ndarray,
    k: int,
    sample_weight: Optional[np.ndarray] = None,
    time_limit: float = 30.0,
    max_n: int = 200,
) -> tuple[np.ndarray, float]:
    """Exact global k-medoids oracle via HiGHS MILP (`scipy.optimize.milp`)."""
    D_arr = _validate_dissimilarity_matrix(D)
    n = D_arr.shape[0]
    k_int = _validate_k(k, n)
    w = _validate_weights(sample_weight, n)

    if k_int == 1:
        idx, cost = oracle_exact_1medoid(D_arr, w)
        return np.array([idx], dtype=np.int64), cost

    if k_int == n:
        medoids = np.arange(n, dtype=np.int64)
        cost, _ = oracle_total_deviation(D_arr, medoids, metric="precomputed", sample_weight=w)
        return medoids, cost

    if n > max_n:
        raise ValueError(f"n={n} exceeds oracle_exact_ilp max_n={max_n}")

    c, constraints, bounds = _build_kmedian_lp_matrices(D_arr, k_int, w)
    integrality = np.zeros(n + n * n, dtype=np.int64)
    integrality[:n] = 1  # y_j binary, x_{ij} continuous (exact vertex property)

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
    medoids = np.where(y_vals > 0.5)[0].astype(np.int64)
    if len(medoids) != k_int:
        medoids = np.sort(np.argsort(y_vals)[-k_int:]).astype(np.int64)

    exact_cost, _ = oracle_total_deviation(D_arr, medoids, metric="precomputed", sample_weight=w)
    return medoids, float(exact_cost)


def oracle_lp_lower_bound(
    D: np.ndarray,
    k: int,
    sample_weight: Optional[np.ndarray] = None,
    max_n: int = 200,
) -> float:
    """Continuous LP relaxation lower bound (valid <= OPT for any D, k, weights)."""
    D_arr = _validate_dissimilarity_matrix(D)
    n = D_arr.shape[0]
    k_int = _validate_k(k, n)
    w = _validate_weights(sample_weight, n)

    if k_int == 1:
        _, cost = oracle_exact_1medoid(D_arr, w)
        return float(cost)

    if k_int == n:
        medoids = np.arange(n, dtype=np.int64)
        cost, _ = oracle_total_deviation(D_arr, medoids, metric="precomputed", sample_weight=w)
        return float(cost)

    if n > max_n:
        raise ValueError(f"n={n} exceeds oracle_lp_lower_bound max_n={max_n}")

    c, constraints, bounds = _build_kmedian_lp_matrices(D_arr, k_int, w)
    integrality = np.zeros(n + n * n, dtype=np.int64)
    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)
    if not res.success:
        raise RuntimeError(f"HiGHS LP relaxation failed (status={res.status}): {res.message}")
    return float(res.fun)


def oracle_classic_pam(
    D: np.ndarray,
    k: int,
    sample_weight: Optional[np.ndarray] = None,
    max_iter: int = 100,
) -> tuple[np.ndarray, float, list[tuple[int, int, float, float]]]:
    """Independent Kaufman-Rousseeuw (1990) BUILD + SWAP in pure float64."""
    D_arr = _validate_dissimilarity_matrix(D)
    n = D_arr.shape[0]
    k_int = _validate_k(k, n)
    w = _validate_weights(sample_weight, n)

    if k_int == 1:
        idx, cost = oracle_exact_1medoid(D_arr, w)
        return np.array([idx], dtype=np.int64), cost, []

    if k_int == n:
        medoids = np.arange(n, dtype=np.int64)
        cost, _ = oracle_total_deviation(D_arr, medoids, metric="precomputed", sample_weight=w)
        return medoids, cost, []

    # BUILD phase
    first_idx, _ = oracle_exact_1medoid(D_arr, w)
    medoids: list[int] = [first_idx]
    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[first_idx] = True
    cur_nearest = D_arr[:, first_idx].copy()

    for _ in range(1, k_int):
        best_cand = -1
        best_gain = -1.0
        for cand in range(n):
            if is_medoid[cand]:
                continue
            gain = float(np.sum(w * np.maximum(0.0, cur_nearest - D_arr[:, cand])))
            if gain > best_gain + 1e-14:
                best_gain = gain
                best_cand = cand
        if best_cand < 0:
            # Deterministic fallback to lowest non-medoid index
            best_cand = int(np.where(~is_medoid)[0][0])
        medoids.append(best_cand)
        is_medoid[best_cand] = True
        cur_nearest = np.minimum(cur_nearest, D_arr[:, best_cand])

    med_arr = np.array(medoids, dtype=np.int64)
    cur_cost, _ = oracle_total_deviation(D_arr, med_arr, metric="precomputed", sample_weight=w)
    swap_trace: list[tuple[int, int, float, float]] = []

    # SWAP phase
    for _ in range(max_iter):
        best_delta = 0.0
        best_slot = -1
        best_out = -1
        best_in = -1

        non_medoids = np.where(~is_medoid)[0]
        for slot in range(k_int):
            m_out = int(med_arr[slot])
            other_meds = np.delete(med_arr, slot)
            d_other = np.min(D_arr[:, other_meds], axis=1)
            for o_in in non_medoids:
                new_d = np.minimum(d_other, D_arr[:, int(o_in)])
                new_cost = float(np.sum(w * new_d))
                delta = new_cost - cur_cost
                if delta < best_delta - 1e-12:
                    best_delta = delta
                    best_slot = slot
                    best_out = m_out
                    best_in = int(o_in)

        if best_slot < 0:
            break

        is_medoid[best_out] = False
        is_medoid[best_in] = True
        med_arr[best_slot] = best_in
        cur_cost += best_delta
        swap_trace.append((best_out, best_in, float(best_delta), float(cur_cost)))

    return np.sort(med_arr), float(cur_cost), swap_trace


# ---------------------------------------------------------------------------
# Deterministic Synthetic & Adversarial Dataset Generators
# ---------------------------------------------------------------------------


def make_gaussian_blobs(
    n: int = 300,
    k: int = 4,
    d: int = 8,
    spread: float = 0.5,
    separation: float = 8.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, separation, size=(k, d))
    labels = np.arange(n) % k
    rng.shuffle(labels)
    X = centers[labels] + rng.normal(0.0, spread, size=(n, d))
    return X.astype(np.float64), labels.astype(np.int64)


def make_offset_data(
    n: int = 300,
    k: int = 4,
    d: int = 8,
    offset: float = 1e5,
    spread: float = 0.5,
    separation: float = 6.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    X, labels = make_gaussian_blobs(
        n=n, k=k, d=d, spread=spread, separation=separation, seed=seed
    )
    return (X + float(offset)).astype(np.float64), labels


def make_outlier_cluster_data(
    n_main: int = 1998,
    n_outlier: int = 2,
    d: int = 8,
    outlier_dist: float = 1000.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n1 = n_main // 2
    n2 = n_main - n1
    c1 = np.zeros(d, dtype=np.float64)
    c2 = np.zeros(d, dtype=np.float64)
    c2[0] = 6.0
    c_out = np.zeros(d, dtype=np.float64)
    c_out[0] = float(outlier_dist)

    X1 = c1 + rng.normal(0.0, 0.5, size=(n1, d))
    X2 = c2 + rng.normal(0.0, 0.5, size=(n2, d))
    X_out = c_out + rng.normal(0.0, 0.1, size=(n_outlier, d))

    X = np.vstack([X1, X2, X_out])
    labels = np.concatenate(
        [
            np.zeros(n1, dtype=np.int64),
            np.ones(n2, dtype=np.int64),
            np.full(n_outlier, 2, dtype=np.int64),
        ]
    )
    return X, labels


def make_symmetric_ring(
    n: int = 400,
    radius: float = 10.0,
    noise: float = 1e-6,
    d: int = 2,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    X = np.zeros((n, max(2, d)), dtype=np.float64)
    X[:, 0] = radius * np.cos(angles)
    X[:, 1] = radius * np.sin(angles)
    if noise > 0.0:
        X += rng.normal(0.0, noise, size=X.shape)
    return X


def make_bimodal_70_30(
    n: int = 500,
    d: int = 4,
    gap: float = 10.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_major = int(round(0.7 * n))
    n_minor = n - n_major
    c_major = np.zeros(d, dtype=np.float64)
    c_minor = np.zeros(d, dtype=np.float64)
    c_minor[0] = float(gap)

    X_major = c_major + rng.normal(0.0, 0.4, size=(n_major, d))
    X_minor = c_minor + rng.normal(0.0, 0.4, size=(n_minor, d))
    X = np.vstack([X_major, X_minor])
    labels = np.concatenate(
        [np.zeros(n_major, dtype=np.int64), np.ones(n_minor, dtype=np.int64)]
    )
    return X, labels


def make_hollow_sphere(
    n: int = 500,
    d: int = 10,
    radius: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n, d))
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (radius * (X / norms)).astype(np.float64)


def make_asymmetric_dissimilarity(n: int = 25, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    D = rng.uniform(1.0, 10.0, size=(n, n))
    # Strongly asymmetric upper/lower traffic penalties
    upper_mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    D[upper_mask] *= 3.5
    np.fill_diagonal(D, 0.0)
    return D.astype(np.float64)


def make_high_k_blobs(
    n: int = 2000,
    k: int = 100,
    d: int = 12,
    spread: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    return make_gaussian_blobs(
        n=n, k=k, d=d, spread=spread, separation=12.0, seed=seed
    )


def make_duplicate_heavy_data(
    n: int = 300,
    n_unique: int = 10,
    d: int = 6,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    anchors = rng.normal(0.0, 5.0, size=(n_unique, d))
    idx = rng.integers(0, n_unique, size=n)
    return anchors[idx].astype(np.float64)
