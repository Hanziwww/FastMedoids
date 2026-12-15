# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Metric registry, axiom certification, input validation, and deduplication."""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from fastmedoid._v2_legacy.types import MetricSpec

VALID_METRICS: tuple[str, ...] = (
    "euclidean",
    "sqeuclidean",
    "manhattan",
    "cosine",
    "chebyshev",
    "precomputed",
)

FEATURE_METRICS: tuple[str, ...] = (
    "euclidean",
    "sqeuclidean",
    "manhattan",
    "cosine",
    "chebyshev",
)

STRICT_METRIC_NAMES: frozenset[str] = frozenset({"euclidean", "manhattan", "chebyshev"})
NON_METRIC_NAMES: frozenset[str] = frozenset({"sqeuclidean", "cosine"})
GEMM_METRICS: frozenset[str] = frozenset({"euclidean", "sqeuclidean", "cosine"})
SIMD_METRICS: frozenset[str] = frozenset(
    {"manhattan", "chebyshev", "euclidean", "sqeuclidean", "cosine"}
)


def is_metric_dissimilarity(metric: str) -> bool:
    """Return True iff `metric` is a certified metric satisfying M1-M4."""
    if not isinstance(metric, str) or metric not in VALID_METRICS:
        raise ValueError(f"Unknown metric {metric!r}; expected one of {VALID_METRICS}")
    return metric in STRICT_METRIC_NAMES


def get_metric_spec(metric: str, is_metric: Optional[bool] = None) -> MetricSpec:
    """Build a validated `MetricSpec` for `metric` and optional `is_metric` override."""
    certified = validate_metric_certification(metric, is_metric, D=None, spot_check=False)
    return MetricSpec(
        name=metric,
        is_metric=certified,
        supports_gemm=metric in GEMM_METRICS,
        supports_simd=metric in SIMD_METRICS,
        symmetric=(metric != "precomputed") or certified,
    )


def validate_metric_certification(
    metric: str,
    is_metric: Optional[bool],
    D: Optional[np.ndarray] = None,
    spot_check: bool = True,
    max_spot_checks: int = 512,
    seed: int = 0,
) -> bool:
    """Validate and resolve `is_metric` certification for a metric or precomputed D."""
    base_is_metric = is_metric_dissimilarity(metric)

    if is_metric is None:
        return base_is_metric

    if isinstance(is_metric, (bool, np.bool_)):
        flag = bool(is_metric)
    else:
        raise ValueError(f"is_metric must be bool or None, got {type(is_metric).__name__}")

    if not flag:
        return False

    if metric in NON_METRIC_NAMES:
        raise ValueError(
            f"Metric {metric!r} violates the triangle inequality and cannot be certified with is_metric=True"
        )

    if metric == "precomputed" and D is not None and spot_check:
        D_arr = np.asarray(D, dtype=np.float64)
        n = D_arr.shape[0]
        if not np.allclose(D_arr, D_arr.T, rtol=1e-6, atol=1e-7):
            raise ValueError("Precomputed D with is_metric=True must be symmetric")
        if np.any(np.abs(np.diag(D_arr)) > 1e-7):
            raise ValueError("Precomputed D with is_metric=True must have zero diagonal")
        if n >= 3:
            if n <= 40:
                # Exact O(n^3) vectorized triangle check for small matrices
                tri_rhs = D_arr[:, :, None] + D_arr[None, :, :]
                tol_mat = 1e-6 * np.maximum(1.0, D_arr)[:, None, :]
                if np.any(D_arr[:, None, :] > tri_rhs + tol_mat):
                    raise ValueError("Precomputed D violates the triangle inequality")
            else:
                rng = np.random.default_rng(seed)
                x = rng.integers(0, n, size=max_spot_checks)
                y = rng.integers(0, n, size=max_spot_checks)
                z = rng.integers(0, n, size=max_spot_checks)
                d_xz = D_arr[x, z]
                d_xy = D_arr[x, y]
                d_yz = D_arr[y, z]
                tol_vec = 1e-6 * np.maximum(1.0, d_xz)
                if np.any(d_xz > d_xy + d_yz + tol_vec):
                    raise ValueError("Precomputed D violates the triangle inequality")

    return True


def validate_features(
    X: np.ndarray,
    name: str = "X",
    dtype: Optional[np.dtype] = np.float64,
) -> np.ndarray:
    """Validate a 2D non-empty finite feature matrix."""
    try:
        arr = np.asarray(X)
    except Exception as exc:
        raise ValueError(f"{name} could not be converted to an array: {exc}") from exc

    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")

    if dtype is None:
        if arr.dtype in (np.float32, np.float64):
            target_dtype = arr.dtype
        elif np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer):
            target_dtype = np.float64
        else:
            raise ValueError(f"{name} must have real numeric dtype, got {arr.dtype}")
    else:
        if not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
            raise ValueError(f"{name} must have real numeric dtype, got {arr.dtype}")
        target_dtype = np.dtype(dtype)

    out = np.asarray(arr, dtype=target_dtype)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return out


def validate_dissimilarity_matrix(D: np.ndarray, name: str = "D") -> np.ndarray:
    """Validate a square, non-empty, finite, non-negative precomputed matrix D."""
    try:
        arr = np.asarray(D)
    except Exception as exc:
        raise ValueError(f"{name} could not be converted to an array: {exc}") from exc

    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Precomputed {name} must be square 2D, got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"Precomputed {name} must be non-empty")
    if not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        raise ValueError(f"Precomputed {name} must have real numeric dtype, got {arr.dtype}")

    out = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"Precomputed {name} contains NaN or Inf values")
    if np.any(out < -1e-12):
        raise ValueError(f"Precomputed {name} contains negative entries")
    if np.any(out < 0.0):
        out = np.maximum(out, 0.0)
    return out


def validate_weights(sample_weight: Optional[np.ndarray], n: int) -> np.ndarray:
    """Validate optional sample weights of shape `(n,)`, returning contiguous float64."""
    if sample_weight is None:
        return np.ones(n, dtype=np.float64)
    try:
        arr = np.asarray(sample_weight)
    except Exception as exc:
        raise ValueError(f"sample_weight could not be converted to an array: {exc}") from exc

    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValueError(f"sample_weight must have shape ({n},), got {arr.shape}")
    if not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        raise ValueError(f"sample_weight must have real numeric dtype, got {arr.dtype}")

    w = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(w)):
        raise ValueError("sample_weight contains NaN or Inf values")
    if np.any(w < 0.0):
        raise ValueError("sample_weight must be non-negative")
    if float(np.sum(w)) <= 0.0:
        raise ValueError("sample_weight sum must be strictly positive")
    return w


def validate_k(k: int, n: int) -> int:
    """Validate cluster count `1 <= k <= n`."""
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be an integer, got {type(k).__name__}")
    k_int = int(k)
    if k_int <= 0 or k_int > n:
        raise ValueError(f"k must satisfy 1 <= k <= n ({n}), got k={k_int}")
    return k_int


def validate_rng(random_state: Optional[Union[int, np.random.Generator]]) -> np.random.Generator:
    """Resolve an integer seed, None, or Generator into a `np.random.Generator`."""
    if isinstance(random_state, np.random.Generator):
        return random_state
    if isinstance(random_state, (bool, np.bool_)):
        raise ValueError(f"random_state must be int, Generator, or None, got {type(random_state).__name__}")
    if random_state is None or isinstance(random_state, (int, np.integer)):
        return np.random.default_rng(None if random_state is None else int(random_state))
    raise ValueError(f"random_state must be int, Generator, or None, got {type(random_state).__name__}")


def deduplicate_weighted_rows(
    X: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collapse exact duplicate rows in `X` preserving first-appearance order.

    Returns `(X_unique, w_unique, first_idx, inverse)` where:
    - `X_unique = X[first_idx]` has shape `(u, d)`
    - `w_unique` has shape `(u,)` with `w_unique[r] = sum_{inverse[o] == r} weights[o]`
    - `first_idx` has shape `(u,)` (0-based original row index for each unique point)
    - `inverse` has shape `(n,)` mapping each original row to `0..u-1`
    """
    n, d = X.shape
    # Normalize -0.0 to +0.0 so bitwise row hashing treats signed zeros identically
    X_norm = np.ascontiguousarray(np.where(X == 0.0, 0.0, X))
    row_view = X_norm.view(np.dtype((np.void, X_norm.dtype.itemsize * d))).ravel()
    _, raw_first, raw_inv = np.unique(row_view, return_index=True, return_inverse=True)

    order = np.argsort(raw_first, kind="mergesort")
    first_idx = raw_first[order].astype(np.int64, copy=False)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order), dtype=order.dtype)
    inverse = remap[raw_inv].astype(np.int64, copy=False)

    X_unique = np.ascontiguousarray(X[first_idx])
    w_unique = np.bincount(inverse, weights=weights, minlength=len(first_idx)).astype(
        np.float64, copy=False
    )
    return X_unique, w_unique, first_idx, inverse


__all__ = [
    "VALID_METRICS",
    "FEATURE_METRICS",
    "STRICT_METRIC_NAMES",
    "NON_METRIC_NAMES",
    "GEMM_METRICS",
    "SIMD_METRICS",
    "is_metric_dissimilarity",
    "get_metric_spec",
    "validate_metric_certification",
    "validate_features",
    "validate_dissimilarity_matrix",
    "validate_weights",
    "validate_k",
    "validate_rng",
    "deduplicate_weighted_rows",
]
