# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""CV-Bandit++, BanditPAM, CLARA, and CLARANS wrappers delegating to `_fastmedoid_rs`."""

from __future__ import annotations

from typing import Optional, Union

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


def safe_bandit_swap(
    X: np.ndarray,
    medoid_indices: np.ndarray,
    metric: str = "euclidean",
    delta: float = 1e-3,
    max_iters: int = 3,
    tie_budget: int = 500,
    rng: Optional[Union[int, np.random.Generator]] = None,
    weights: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    tol: float = 1e-9,
    top_q: int = 64,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    eb_tol: float = 0.0,
    adaptive_continuation: bool = False,
    precision_mode: str = "auto",
) -> MedoidResult:
    """CV-Bandit++ swap refiner with non-positive control variates and anytime EB CIs."""
    arr = prep_2d_array(
        X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    meds = prep_int_1d_array(medoid_indices, "medoid_indices")
    delta_f = validate_non_bool_float(
        delta, "delta", min_val=0.0, strict_min=True, max_val=1.0, strict_max=True
    )
    max_it = validate_non_bool_int(max_iters, "max_iters", 0)
    tb = validate_non_bool_int(tie_budget, "tie_budget", 0)
    seed = fold_rng_to_seed(rng=rng, random_state=random_state)
    w = resolve_weights_pair(weights, sample_weight)
    dev = validate_device_str(device)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    tq = validate_non_bool_int(top_q, "top_q", 1)
    eb_f = validate_non_bool_float(eb_tol, "eb_tol", min_val=0.0, strict_min=False)
    ac = validate_strict_bool(adaptive_continuation, "adaptive_continuation")
    abl = build_ablation_dict(precision_mode)

    raw = get_rs().safe_bandit_swap(
        arr,
        meds,
        metric=metric,
        delta=delta_f,
        max_iters=max_it,
        tie_budget=tb,
        seed=seed,
        sample_weight=w,
        is_metric=is_m,
        tol=tol_f,
        top_q=tq,
        eb_tol=eb_f,
        adaptive_continuation=ac,
        ablation=abl,
        device=dev,
    )
    return tuple_to_medoid_result(raw)


def cv_bandit_swap(
    X: np.ndarray,
    medoid_indices: np.ndarray,
    metric: str = "euclidean",
    delta: float = 1e-3,
    max_iters: int = 3,
    tie_budget: int = 500,
    rng: Optional[Union[int, np.random.Generator]] = None,
    weights: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    tol: float = 1e-9,
    top_q: int = 64,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    eb_tol: float = 0.0,
    adaptive_continuation: bool = False,
    precision_mode: str = "auto",
) -> MedoidResult:
    """CV-Bandit++ swap refiner (Theorems 4-5) with non-positive CV and d2-HT mixture."""
    arr = prep_2d_array(
        X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    meds = prep_int_1d_array(medoid_indices, "medoid_indices")
    delta_f = validate_non_bool_float(
        delta, "delta", min_val=0.0, strict_min=True, max_val=1.0, strict_max=True
    )
    max_it = validate_non_bool_int(max_iters, "max_iters", 0)
    tb = validate_non_bool_int(tie_budget, "tie_budget", 0)
    seed = fold_rng_to_seed(rng=rng, random_state=random_state)
    w = resolve_weights_pair(weights, sample_weight)
    dev = validate_device_str(device)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    tq = validate_non_bool_int(top_q, "top_q", 1)
    eb_f = validate_non_bool_float(eb_tol, "eb_tol", min_val=0.0, strict_min=False)
    ac = validate_strict_bool(adaptive_continuation, "adaptive_continuation")
    abl = build_ablation_dict(precision_mode)

    raw = get_rs().cv_bandit_swap(
        arr,
        meds,
        metric=metric,
        delta=delta_f,
        max_iters=max_it,
        tie_budget=tb,
        seed=seed,
        sample_weight=w,
        is_metric=is_m,
        tol=tol_f,
        top_q=tq,
        eb_tol=eb_f,
        adaptive_continuation=ac,
        ablation=abl,
        device=dev,
    )
    return tuple_to_medoid_result(raw)


def bandit_pam(
    X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    weights: Optional[np.ndarray] = None,
    max_iter: int = 5,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    sample_weight: Optional[np.ndarray] = None,
    rng: Optional[Union[int, np.random.Generator]] = None,
    delta: float = 1e-3,
    batch_size: int = 100,
    tie_budget: int = 500,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    tol: float = 1e-9,
    precision_mode: str = "auto",
) -> MedoidResult:
    """BanditPAM baseline: Empirical-Bernstein Bandit BUILD followed by SafeBandit++ SWAP."""
    arr = prep_2d_array(
        X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    k_int = validate_non_bool_int(k, "k", 1)
    w = resolve_weights_pair(weights, sample_weight)
    max_it = validate_non_bool_int(max_iter, "max_iter", 0)
    seed = fold_rng_to_seed(rng=rng, random_state=random_state)
    delta_f = validate_non_bool_float(
        delta, "delta", min_val=0.0, strict_min=True, max_val=1.0, strict_max=True
    )
    b_size = validate_non_bool_int(batch_size, "batch_size", 2)
    tb = validate_non_bool_int(tie_budget, "tie_budget", 0)
    dev = validate_device_str(device)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    abl = build_ablation_dict(precision_mode)

    raw = get_rs().bandit_pam(
        arr,
        k_int,
        metric=metric,
        sample_weight=w,
        max_iter=max_it,
        seed=seed,
        delta=delta_f,
        batch_size=b_size,
        tie_budget=tb,
        tol=tol_f,
        is_metric=is_m,
        ablation=abl,
        device=dev,
    )
    return tuple_to_medoid_result(raw)


def clara(
    X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    weights: Optional[np.ndarray] = None,
    n_samples: int = 5,
    sample_size: Optional[int] = None,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    sample_weight: Optional[np.ndarray] = None,
    rng: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    tol: float = 1e-9,
    precision_mode: str = "auto",
) -> MedoidResult:
    """CLARA baseline: solve FasterPAM on uniform subsamples and score on full X."""
    arr = prep_2d_array(
        X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    k_int = validate_non_bool_int(k, "k", 1)
    w = resolve_weights_pair(weights, sample_weight)
    n_samp = validate_non_bool_int(n_samples, "n_samples", 1)
    s_sz = (
        None
        if sample_size is None
        else validate_non_bool_int(sample_size, "sample_size", 1)
    )
    seed = fold_rng_to_seed(rng=rng, random_state=random_state)
    dev = validate_device_str(device)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    abl = build_ablation_dict(precision_mode)

    raw = get_rs().clara(
        arr,
        k_int,
        metric=metric,
        sample_weight=w,
        n_samples=n_samp,
        sample_size=s_sz,
        seed=seed,
        tol=tol_f,
        is_metric=is_m,
        ablation=abl,
        device=dev,
    )
    return tuple_to_medoid_result(raw)


def clarans(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    weights: Optional[np.ndarray] = None,
    num_local: int = 2,
    max_neighbor: Optional[int] = None,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    sample_weight: Optional[np.ndarray] = None,
    rng: Optional[Union[int, np.random.Generator]] = None,
    tol: float = 1e-9,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    precision_mode: str = "auto",
) -> MedoidResult:
    """CLARANS baseline: randomized k-medoids local search."""
    arr = prep_2d_array(
        D_or_X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    k_int = validate_non_bool_int(k, "k", 1)
    w = resolve_weights_pair(weights, sample_weight)
    n_loc = validate_non_bool_int(num_local, "num_local", 1)
    m_max = (
        None
        if max_neighbor is None
        else validate_non_bool_int(max_neighbor, "max_neighbor", 1)
    )
    seed = fold_rng_to_seed(rng=rng, random_state=random_state)
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    dev = validate_device_str(device)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    abl = build_ablation_dict(precision_mode)

    raw = get_rs().clarans(
        arr,
        k_int,
        metric=metric,
        sample_weight=w,
        num_local=n_loc,
        max_neighbor=m_max,
        seed=seed,
        tol=tol_f,
        is_metric=is_m,
        ablation=abl,
        device=dev,
    )
    return tuple_to_medoid_result(raw)


__all__ = [
    "safe_bandit_swap",
    "cv_bandit_swap",
    "bandit_pam",
    "clara",
    "clarans",
]
