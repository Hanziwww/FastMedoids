# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Full-X geometric, coordinate-median, and metric medoid snapping wrappers."""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from fast_kmedoids._rs_bridge import (
    fold_rng_to_seed,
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


def coordinate_median(
    X_cluster: np.ndarray,
    weights: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact weighted or unweighted L1 coordinate-wise median of `X_cluster`."""
    arr = prep_2d_array(X_cluster, name="X_cluster", force_f64=True)
    w = resolve_weights_pair(weights, sample_weight)
    out = get_rs().coordinate_median(arr, sample_weight=w)
    return np.ascontiguousarray(out, dtype=np.float64)


def weiszfeld_geometric_median(
    X_cluster: np.ndarray,
    weights: Optional[np.ndarray] = None,
    tol: float = 1e-7,
    max_iter: int = 100,
    sample_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Vardi-Zhang (2000) regularized Weiszfeld IRLS geometric median for L2."""
    arr = prep_2d_array(X_cluster, name="X_cluster", force_f64=True)
    w = resolve_weights_pair(weights, sample_weight)
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=True)
    max_it = validate_non_bool_int(max_iter, "max_iter", 1)
    out = get_rs().weiszfeld_geometric_median(
        arr,
        tol=tol_f,
        max_iter=max_it,
        sample_weight=w,
    )
    return np.ascontiguousarray(out, dtype=np.float64)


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
    use_linf_bnb: bool = True,
    precision_mode: str = "auto",
) -> np.ndarray:
    """Snap each cluster to an optimal or top-r discrete medoid in full `X`."""
    arr = prep_2d_array(
        X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    lbls = prep_int_1d_array(labels, "labels")
    meds = prep_int_1d_array(current_medoids, "current_medoids")
    r_int = validate_non_bool_int(top_r, "top_r", 1)
    w = resolve_weights_pair(weights, sample_weight)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    seed = fold_rng_to_seed(rng=rng)
    dev = validate_device_str(device)
    bnb = validate_strict_bool(use_linf_bnb, "use_linf_bnb")
    p_mode = validate_precision_mode(precision_mode) or "auto"
    out = get_rs().snap_clusters_to_medoids(
        arr,
        lbls,
        meds,
        metric=metric,
        top_r=r_int,
        sample_weight=w,
        is_metric=is_m,
        seed=seed,
        use_linf_bnb=bnb,
        device=dev,
        precision_mode=p_mode,
    )
    return np.ascontiguousarray(out, dtype=np.int64)


__all__ = [
    "coordinate_median",
    "weiszfeld_geometric_median",
    "snap_clusters_to_medoids",
]
