# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""High-k medoids and localized trap-escape wrappers delegating to `_fastmedoid_rs`."""

from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np

from fast_kmedoids._rs_bridge import (
    build_ablation_dict,
    fold_rng_to_seed,
    get_rs,
    prep_2d_array,
    prep_int_1d_array,
    resolve_weights_pair,
    tuple_to_medoid_result,
    validate_device_str,
    validate_non_bool_float,
    validate_non_bool_int,
    validate_strict_bool,
)
from fast_kmedoids.types import MedoidResult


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
    precision_mode: str = "auto",
) -> MedoidResult:
    """High-k medoids solver via SplitMerge-HighK on canonical Rust+CUDA engine."""
    arr = prep_2d_array(
        X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    k_int = validate_non_bool_int(k, "k", 1)
    knn_int = validate_non_bool_int(knn_k, "knn_k", 1)
    top_r_int = validate_non_bool_int(top_r, "top_r", 1)
    max_it = validate_non_bool_int(max_iter, "max_iter", 1)
    batch_thresh = validate_non_bool_int(
        small_cluster_batch_threshold, "small_cluster_batch_threshold", 1
    )
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    seed = fold_rng_to_seed(rng=rng, random_state=random_state)
    w = resolve_weights_pair(weights, sample_weight)
    dev = validate_device_str(device)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    abl = build_ablation_dict(precision_mode)

    raw = get_rs().high_k_medoids(
        arr,
        k_int,
        metric=metric,
        knn_k=knn_int,
        sample_weight=w,
        is_metric=is_m,
        device=dev,
        tol=tol_f,
        top_r=top_r_int,
        max_iter=max_it,
        random_state=seed,
        small_cluster_batch_threshold=batch_thresh,
        ablation=abl,
    )
    return tuple_to_medoid_result(raw)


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
    provider: Optional[Any] = None,
    allow_1swap_split: bool = True,
    rng: Optional[Union[int, np.random.Generator]] = None,
    precision_mode: str = "auto",
) -> MedoidResult:
    """Certified (A3)-safe O(n) Theorem 8/15 post-PAM trap check and 2-medoid escape."""
    _ = (n1, n2, d1, d2, provider)
    arr = prep_2d_array(
        D_or_X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    meds = prep_int_1d_array(medoids, "medoids")
    w = resolve_weights_pair(weights, sample_weight)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    max_esc = validate_non_bool_int(max_escapes, "max_escapes", 0)
    seed = fold_rng_to_seed(rng=rng, random_state=random_state)
    dev = validate_device_str(device)
    allow_split = validate_strict_bool(allow_1swap_split, "allow_1swap_split")
    abl = build_ablation_dict(precision_mode)

    raw = get_rs().escape_local_traps(
        arr,
        meds,
        metric=metric,
        sample_weight=w,
        is_metric=is_m,
        tol=tol_f,
        max_escapes=max_esc,
        random_state=seed,
        device=dev,
        allow_1swap_split=allow_split,
        ablation=abl,
    )
    return tuple_to_medoid_result(raw)


__all__ = ["high_k_medoids", "escape_local_traps"]
