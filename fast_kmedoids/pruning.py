# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Exact metric 1-medoid solver wrappers delegating to `_fastmedoid_rs`."""

from __future__ import annotations

from typing import Optional

import numpy as np

from fast_kmedoids._rs_bridge import (
    get_rs,
    prep_2d_array,
    prep_int_1d_array,
    resolve_weights_pair,
    validate_device_str,
    validate_non_bool_int,
    validate_strict_bool,
)


def trimed_1medoid(
    X_cluster_or_D: np.ndarray,
    metric: str = "euclidean",
    is_metric: bool = True,
    weights: Optional[np.ndarray] = None,
    device: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
) -> tuple[int, float]:
    """Exact 1-medoid solver via reverse-triangle-inequality `trimed` pruning."""
    cert = validate_strict_bool(is_metric, "is_metric")
    dev = validate_device_str(device)
    arr = prep_2d_array(
        X_cluster_or_D,
        name="D" if metric == "precomputed" else "X_cluster",
        force_f64=(metric == "precomputed"),
    )
    w = resolve_weights_pair(weights, sample_weight)
    best_idx, best_cost = get_rs().trimed_1medoid(
        arr,
        metric=metric,
        is_metric=cert,
        sample_weight=w,
        device=dev,
    )
    return int(best_idx), float(best_cost)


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
    """Parallel exact 1-medoid over CSR-packed clusters `(offsets, ordered_idx)`."""
    cert = validate_strict_bool(is_metric, "is_metric")
    fb = validate_strict_bool(fallback_trimed, "fallback_trimed")
    max_sz = validate_non_bool_int(max_cluster_size, "max_cluster_size", 1)
    dev = validate_device_str(device)
    arr = prep_2d_array(
        X_or_D,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    off = prep_int_1d_array(offsets, "offsets")
    ord_arr = prep_int_1d_array(ordered_idx, "ordered_idx")
    w = resolve_weights_pair(weights, sample_weight)
    meds, costs, handled = get_rs().batched_1medoid_exact(
        arr,
        off,
        ord_arr,
        metric=metric,
        is_metric=cert,
        sample_weight=w,
        max_cluster_size=max_sz,
        fallback_trimed=fb,
        device=dev,
    )
    return (
        np.ascontiguousarray(meds, dtype=np.int64),
        np.ascontiguousarray(costs, dtype=np.float64),
        np.ascontiguousarray(handled, dtype=bool),
    )


__all__ = [
    "trimed_1medoid",
    "batched_1medoid_exact",
]
