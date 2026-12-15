# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Strictly isolated standalone float64 reference oracle and dataset generators.

ISOLATION INVARIANT:
This module MUST ONLY import Python stdlib, `numpy`, and `scipy`.
It MUST NEVER import `fastmedoid`, `fast_kmedoids`, `numba`, `torch`, or `tests.e2e`
so it remains a completely independent ground-truth oracle for E2E verification.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Optional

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

    Avoids `||a||^2 + ||b||^2 - 2 a.b` cancellation and applies deterministic
    cosine zero-norm semantics: `(0, 0) -> 0.0`, `(0, u) / (u, 0) -> 1.0`.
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

        zero_a = (max_a == 0.0) | ((max_a <= 1e-10) & (max_a * norms_scaled_a <= 1e-15))
        zero_b = (max_b == 0.0) | ((max_b <= 1e-10) & (max_b * norms_scaled_b <= 1e-15))

        safe_norm_a = np.where(
            zero_a[:, None] | (norms_scaled_a[:, None] == 0.0), 1.0, norms_scaled_a[:, None]
        )
        safe_norm_b = np.where(
            zero_b[:, None] | (norms_scaled_b[:, None] == 0.0), 1.0, norms_scaled_b[:, None]
        )
        U_a = np.where(zero_a[:, None], 0.0, scaled_a / safe_norm_a)
        U_b = np.where(zero_b[:, None], 0.0, scaled_b / safe_norm_b)

        sim = np.clip(U_a @ U_b.T, -1.0, 1.0)
        dist = np.clip(1.0 - sim, 0.0, 2.0)

        hi_mask = (sim > 0.99) & (~zero_a[:, None]) & (~zero_b[None, :])
        if np.any(hi_mask):
            ii, jj = np.nonzero(hi_mask)
            n_pairs = len(ii)
            chunk = 65536
            for start in range(0, n_pairs, chunk):
                end = min(n_pairs, start + chunk)
                diff = U_a[ii[start:end]] - U_b[jj[start:end]]
                hc = 0.5 * np.sum(diff * diff, axis=1)
                dist[ii[start:end], jj[start:end]] = np.clip(hc, 0.0, 2.0)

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
    """Compute exact chunked float64 weighted k-medoids objective and Voronoi labels."""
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
    """Build sparse CSC constraint system for the k-median facility-location LP/MILP."""
    n = D_arr.shape[0]
    num_vars = n + n * n

    c = np.zeros(num_vars, dtype=np.float64)
    c[n:] = (w[:, None] * D_arr).ravel()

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
            best_cand = int(np.where(~is_medoid)[0][0])
        medoids.append(best_cand)
        is_medoid[best_cand] = True
        cur_nearest = np.minimum(cur_nearest, D_arr[:, best_cand])

    med_arr = np.array(medoids, dtype=np.int64)
    cur_cost, _ = oracle_total_deviation(D_arr, med_arr, metric="precomputed", sample_weight=w)
    swap_trace: list[tuple[int, int, float, float]] = []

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
# Standalone Result & Estimator Verification Invariants
# ---------------------------------------------------------------------------


def assert_valid_medoid_result(
    result: Any,
    D_or_X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    sample_weight: Optional[np.ndarray] = None,
    rtol: float = 1e-5,
    atol: float = 1e-7,
) -> float:
    """Verify structural and mathematical invariants on a `MedoidResult`."""
    n = D_or_X.shape[0]
    medoids = np.asarray(result.medoid_indices)
    labels = np.asarray(result.labels)

    assert medoids.ndim == 1, f"Expected 1D medoid_indices, got shape {medoids.shape}"
    assert medoids.shape[0] == k, f"Expected {k} medoids, got {medoids.shape[0]}"
    assert np.issubdtype(medoids.dtype, np.integer), f"Expected integer dtype, got {medoids.dtype}"
    assert np.all((medoids >= 0) & (medoids < n)), "medoid_indices out of bounds [0, n)"
    assert len(np.unique(medoids)) == k, f"medoid_indices must be unique, got {medoids}"

    assert labels.shape == (n,), f"Expected labels shape ({n},), got {labels.shape}"
    assert np.issubdtype(labels.dtype, np.integer), f"Expected integer labels dtype, got {labels.dtype}"
    assert np.all((labels >= 0) & (labels < k)), "labels out of bounds [0, k)"

    assert np.isfinite(result.total_deviation), f"total_deviation not finite: {result.total_deviation}"
    assert result.total_deviation >= -1e-12, f"Negative total_deviation: {result.total_deviation}"
    assert isinstance(result.n_iter, (int, np.integer)) and result.n_iter >= 0
    assert isinstance(result.n_distance_evals, (int, np.integer)) and result.n_distance_evals >= 0
    assert isinstance(result.regime_used, str) and len(result.regime_used.strip()) > 0
    assert isinstance(result.converged, (bool, np.bool_))

    oracle_cost, oracle_labels = oracle_total_deviation(
        D_or_X, medoids, metric=metric, sample_weight=sample_weight
    )
    assert np.isclose(result.total_deviation, oracle_cost, rtol=rtol, atol=atol), (
        f"Reported total_deviation={result.total_deviation} disagrees with "
        f"oracle_total_deviation={oracle_cost} (metric={metric})"
    )

    w = _validate_weights(sample_weight, n)
    gap_tol = 1e-9 if rtol <= 1e-5 else max(1e-9, float(atol))
    if metric == "precomputed":
        D_arr = _validate_dissimilarity_matrix(D_or_X)
        sub = D_arr[:, medoids]
        assigned_d = sub[np.arange(n), labels]
        induced_cost = float(np.sum(w * assigned_d))
        if k > 1:
            part = np.partition(sub, 1, axis=1)
            unambiguous = (part[:, 1] - part[:, 0]) > gap_tol
        else:
            unambiguous = np.ones(n, dtype=bool)
    else:
        X_arr = _validate_2d_features(D_or_X, "X")
        M_pts = X_arr[medoids]
        induced_cost = 0.0
        unambiguous = np.ones(n, dtype=bool)
        step = 4096
        for start in range(0, n, step):
            end = min(n, start + step)
            d_chunk = oracle_pairwise_distances(X_arr[start:end], M_pts, metric=metric)
            lbl_chunk = labels[start:end]
            assigned_d = d_chunk[np.arange(end - start), lbl_chunk]
            induced_cost += float(np.sum(w[start:end] * assigned_d))
            if k > 1:
                part = np.partition(d_chunk, 1, axis=1)
                unambiguous[start:end] = (part[:, 1] - part[:, 0]) > gap_tol

    assert np.isclose(induced_cost, oracle_cost, rtol=rtol, atol=atol), (
        f"Induced label assignment cost={induced_cost} disagrees with "
        f"oracle_total_deviation={oracle_cost} (metric={metric})"
    )
    if k > 1 and np.any(unambiguous):
        mismatches = int(np.sum(labels[unambiguous] != oracle_labels[unambiguous]))
        assert np.array_equal(labels[unambiguous], oracle_labels[unambiguous]), (
            f"result.labels disagrees with oracle_labels on {mismatches}/{int(np.sum(unambiguous))} "
            f"unambiguous points (gap > {gap_tol}, metric={metric})"
        )
    return oracle_cost


def assert_valid_estimator_fit(
    est: Any,
    D_or_X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    sample_weight: Optional[np.ndarray] = None,
    rtol: float = 1e-5,
    atol: float = 1e-7,
) -> float:
    """Verify fitted sklearn-style attributes and delegate to `assert_valid_medoid_result`."""
    for attr in ("medoid_indices_", "labels_", "inertia_", "result_"):
        assert hasattr(est, attr), f"Fitted estimator missing required attribute {attr!r}"

    oracle_cost = assert_valid_medoid_result(
        est.result_,
        D_or_X,
        k,
        metric=metric,
        sample_weight=sample_weight,
        rtol=rtol,
        atol=atol,
    )
    assert np.array_equal(np.asarray(est.medoid_indices_), np.asarray(est.result_.medoid_indices))
    assert np.array_equal(np.asarray(est.labels_), np.asarray(est.result_.labels))
    assert np.isfinite(est.inertia_)
    assert np.isclose(float(est.inertia_), float(est.result_.total_deviation), rtol=1e-12, atol=1e-12)
    assert est.medoid_indices_.dtype == np.int64 or np.issubdtype(est.medoid_indices_.dtype, np.integer)
    assert est.labels_.dtype == np.int64 or np.issubdtype(est.labels_.dtype, np.integer)
    return oracle_cost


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


def make_zero_norm_cosine_data(
    n: int = 120,
    d: int = 16,
    seed: int = 42,
) -> np.ndarray:
    """Mix exact zero rows, -0.0 rows, subnormal rows, and near-collinear unit rows."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float64)
    # Near-collinear cluster
    base = np.zeros(d, dtype=np.float64)
    base[0] = 1.0
    for i in range(0, min(12, n)):
        v = base.copy()
        v[1] = 1e-4 * (i + 1)
        X[i] = v
    # Zero, -0.0, and subnormal rows
    if n >= 20:
        X[12:15] = 0.0
        X[15:17] = -0.0
        X[17:20] = 0.0
        X[17:20, 0] = 1e-16
    return X


def make_arya_1swap_trap(
    n: int = 310,
    k: int = 10,
    d: int = 2,
    seed: int = 42,
) -> np.ndarray:
    """Arya et al. (2004) 1-swap local-optimum trap gadget replicated across k // 2 blocks."""
    rng = np.random.default_rng(seed)
    gadget_pts = np.array(
        [
            [1.0, 0.0],
            [8.0, -2.0],
            [-1.0, 1.0],
            [-8.0, 5.0],
            [-5.0, 3.0],
            [-9.0, 8.0],
        ],
        dtype=np.float64,
    )
    gadget_ratios = np.array([3.0, 5.0, 7.0, 2.0, 5.0, 9.0], dtype=np.float64)
    gadget_probs = gadget_ratios / np.sum(gadget_ratios)
    n_blocks = max(1, k // 2)
    block_sizes = [n // n_blocks + (1 if i < (n % n_blocks) else 0) for i in range(n_blocks)]
    eff_d = max(2, d)
    blocks = []
    for g, b_n in enumerate(block_sizes):
        counts = np.floor(gadget_probs * b_n).astype(np.int64)
        rem = b_n - int(np.sum(counts))
        if rem > 0:
            order = np.argsort(-(gadget_probs * b_n - counts))
            for idx_r in order[:rem]:
                counts[idx_r] += 1
        parts = []
        shift = np.zeros(eff_d, dtype=np.float64)
        shift[0] = g * 1000.0
        for pt, cnt in zip(gadget_pts, counts):
            if cnt <= 0:
                continue
            row_base = np.zeros(eff_d, dtype=np.float64)
            row_base[:2] = pt
            row_base += shift
            parts.append(row_base + rng.normal(0.0, 1e-4, size=(int(cnt), eff_d)))
        blocks.append(np.vstack(parts))
    X = np.vstack(blocks)[:, :eff_d]
    perm = rng.permutation(X.shape[0])
    return X[perm].astype(np.float64)


def make_triangle_violation_matrix(n: int = 32, seed: int = 42) -> np.ndarray:
    """Symmetric zero-diagonal matrix with deliberate triangle-inequality violations."""
    rng = np.random.default_rng(seed)
    X, _ = make_gaussian_blobs(n=n, k=3, d=4, spread=0.4, separation=5.0, seed=seed)
    D = oracle_pairwise_distances(X, metric="euclidean")
    # Severe shortcut violation: D[0,1] = 25.0 while D[0,2] = D[2,1] = 0.01
    D[0, 1] = 25.0
    D[1, 0] = 25.0
    D[0, 2] = 0.01
    D[2, 0] = 0.01
    D[2, 1] = 0.01
    D[1, 2] = 0.01
    if n > 8:
        i_rand = int(rng.integers(3, n - 1))
        D[0, i_rand] = 0.05
        D[i_rand, 0] = 0.05
    np.fill_diagonal(D, 0.0)
    return D.astype(np.float64)


def make_pareto_weights(n: int, alpha: float = 1.8, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.pareto(alpha, size=n) + 1.0).astype(np.float64)


def make_tfidf_svd_with_zeros(
    n: int = 600,
    d: int = 64,
    n_topics: int = 8,
    n_zero: int = 12,
    seed: int = 42,
) -> np.ndarray:
    """Simulate L2-normalized sparse TF-IDF SVD document vectors plus zero-norm empty docs."""
    rng = np.random.default_rng(seed)
    topic_dirs = rng.normal(0.0, 1.0, size=(n_topics, d))
    topic_dirs /= np.linalg.norm(topic_dirs, axis=1, keepdims=True)
    labels = np.arange(n) % n_topics
    rng.shuffle(labels)
    X = topic_dirs[labels] + rng.normal(0.0, 0.15, size=(n, d))
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.where(norms == 0.0, 1.0, norms)
    if n_zero > 0:
        X[: min(n_zero, n)] = 0.0
    return X.astype(np.float64)


def make_dtw_like_precomputed(n: int = 200, k: int = 5, seed: int = 42) -> np.ndarray:
    """Symmetric non-metric DTW-style time-series dissimilarity matrix (A3)."""
    rng = np.random.default_rng(seed)
    t_grid = np.linspace(0.0, 2.0 * np.pi, 24)
    series = np.empty((n, 24), dtype=np.float64)
    for i in range(n):
        c = i % k
        phase = 0.4 * c + rng.normal(0.0, 0.05)
        freq = 1.0 + 0.35 * c
        series[i] = np.sin(freq * t_grid + phase) + rng.normal(0.0, 0.08, size=24)

    # Shift-invariant min-lag L1 distance (violates triangle inequality -> true A3)
    D = np.zeros((n, n), dtype=np.float64)
    shifts = (-2, -1, 0, 1, 2)
    for s in shifts:
        rolled = np.roll(series, s, axis=1)
        diff = cdist(series, rolled, metric="cityblock") / 24.0
        D = diff if s == shifts[0] else np.minimum(D, diff)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return D.astype(np.float64)


def make_caterpillar_data(
    n: int = 1200,
    k: int = 60,
    d: int = 8,
    seed: int = 42,
) -> np.ndarray:
    """Generate skewed dataset with exponentially growing cluster gaps (BUG-S1-05b)."""
    if k < 2 or n < k:
        raise ValueError(f"Expected 2 <= k <= n, got n={n}, k={k}")
    rng = np.random.default_rng(seed)
    n_main = max(1, n // 2 - (k - 1))
    rem = n - n_main
    counts = np.full(k, 1, dtype=np.int64)
    counts[0] = n_main
    extra = rem - (k - 1)
    if extra > 0:
        for i in range(extra):
            counts[1 + (i % (k - 1))] += 1

    parts = []
    pos = 0.0
    for c in range(k):
        gap = 1.35 ** min(c, 45)
        pos += gap
        center = np.zeros(d, dtype=np.float64)
        center[0] = pos
        pts = center + rng.normal(0.0, 0.05, size=(int(counts[c]), d))
        parts.append(pts)
    X = np.vstack(parts).astype(np.float64)
    perm = rng.permutation(X.shape[0])
    return np.ascontiguousarray(X[perm], dtype=np.float64)


def make_nonzero_diag_precomputed(n: int = 40, seed: int = 42) -> np.ndarray:
    """Generate valid non-negative dissimilarity matrix with positive diagonal (BUG-S2-05)."""
    rng = np.random.default_rng(seed)
    D = rng.uniform(1.0, 10.0, size=(n, n)).astype(np.float64)
    D = 0.5 * (D + D.T)
    diag_vals = rng.uniform(0.25, 2.5, size=n).astype(np.float64)
    np.fill_diagonal(D, diag_vals)
    return np.ascontiguousarray(D, dtype=np.float64)


def make_small_angle_cosine_data(
    n: int = 500,
    d: int = 32,
    eps_angle: float = 1e-6,
    seed: int = 42,
) -> np.ndarray:
    """Generate near-collinear unit vectors around a few directions (BUG-S2-07b/c)."""
    rng = np.random.default_rng(seed)
    n_dirs = min(4, max(1, n // 20))
    dirs = rng.normal(0.0, 1.0, size=(n_dirs, d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    labels = np.arange(n) % n_dirs
    rng.shuffle(labels)
    perturb = rng.normal(0.0, float(eps_angle), size=(n, d))
    X = dirs[labels] + perturb
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(X, dtype=np.float64)


def assert_regime2_diagnostics(
    diag: dict[str, Any],
    certified_expected: Optional[bool] = None,
) -> None:
    """Verify all 8 DualBridge Regime 2 keys + 7 R3 contract diagnostic keys."""
    assert isinstance(diag, dict), f"Expected dict diagnostics, got {type(diag).__name__}"
    required_existing = (
        "dual_lower_bound",
        "duality_gap",
        "effective_epsilon",
        "rescaling_factor_rw",
        "certificate_delta",
        "certificate_pool",
        "escaped",
        "coreset_size",
    )
    required_r3 = (
        "certified_requested",
        "is_certified_coreset",
        "guarantee_tier",
        "budget_bounded",
        "coreset_sample_bound_m",
        "bipartite_full_x_executed",
        "dual_full_x_executed",
    )
    for key in required_existing + required_r3:
        assert key in diag, f"Missing Regime 2 diagnostic key {key!r}; keys={sorted(diag.keys())}"

    assert np.isfinite(float(diag["dual_lower_bound"])) and float(diag["dual_lower_bound"]) >= 0.0
    assert np.isfinite(float(diag["duality_gap"])) and float(diag["duality_gap"]) >= 0.0
    assert np.isfinite(float(diag["effective_epsilon"])) and float(diag["effective_epsilon"]) >= 0.0
    assert np.isfinite(float(diag["rescaling_factor_rw"])) and float(diag["rescaling_factor_rw"]) > 0.0
    assert 0.0 < float(diag["certificate_delta"]) < 1.0
    assert diag["certificate_pool"] in ("W", "X")
    assert isinstance(diag["escaped"], (bool, np.bool_))
    assert int(diag["coreset_size"]) >= 1

    assert isinstance(diag["certified_requested"], (bool, np.bool_))
    assert isinstance(diag["is_certified_coreset"], (bool, np.bool_))
    assert diag["guarantee_tier"] in ("certified", "budget_bounded")
    assert isinstance(diag["budget_bounded"], (bool, np.bool_))
    assert int(diag["coreset_sample_bound_m"]) >= 1
    assert isinstance(diag["bipartite_full_x_executed"], (bool, np.bool_))
    assert isinstance(diag["dual_full_x_executed"], (bool, np.bool_))

    if diag["guarantee_tier"] == "certified":
        assert bool(diag["budget_bounded"]) is False
        assert bool(diag["is_certified_coreset"]) is True
    else:
        assert diag["guarantee_tier"] == "budget_bounded"

    if certified_expected is not None:
        assert bool(diag["certified_requested"]) is bool(certified_expected)
        if certified_expected:
            assert diag["guarantee_tier"] == "certified"
            assert bool(diag["is_certified_coreset"]) is True
            assert bool(diag["bipartite_full_x_executed"]) is True
            assert bool(diag["dual_full_x_executed"]) is True
            assert bool(diag["budget_bounded"]) is False


def assert_regime3_diagnostics(diag: dict[str, Any]) -> None:
    """Verify all 5 SplitMerge-HighK diagnostic keys and teleport cap (Stage 4 <= 16 + Stage 5 <= 8)."""
    assert isinstance(diag, dict), f"Expected dict diagnostics, got {type(diag).__name__}"
    required_keys = (
        "split_merge_min_removal_loss",
        "split_merge_max_gain_split",
        "split_merge_certificate_gap",
        "split_merge_teleports",
        "split_merge_certified",
    )
    for key in required_keys:
        assert key in diag, f"Missing Regime 3 diagnostic key {key!r}; keys={sorted(diag.keys())}"
        assert np.isfinite(float(diag[key])), f"Non-finite Regime 3 diagnostic {key!r}={diag[key]!r}"

    assert float(diag["split_merge_min_removal_loss"]) >= -1e-12
    assert float(diag["split_merge_certificate_gap"]) >= 0.0
    assert 0.0 <= float(diag["split_merge_teleports"]) <= 24.0, (
        "Expected split_merge_teleports <= 24.0 "
        f"(Stage 4 <= 16 + Stage 5 <= 8; BUG-S1-05e), got {diag['split_merge_teleports']}"
    )
    assert float(diag["split_merge_certified"]) in (0.0, 1.0)

