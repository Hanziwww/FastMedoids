# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Shared validation helpers, result normalizers, and compatibility bindings."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from fast_kmedoids.backends import tiled_pairwise_distances
from fast_kmedoids.bandit import (
    bandit_pam,
    clara,
    clarans,
    cv_bandit_swap,
    safe_bandit_swap,
)
from fast_kmedoids.coreset import (
    CoresetResult,
    bipartite_pam,
    build_boosted_sensitivity_coreset,
    build_sensitivity_coreset,
    d1_seeding,
)
from fast_kmedoids.exact import (
    batched_faster_pam,
    build_init,
    classic_pam,
    fast_pam1,
    faster_pam,
    lab_init,
    park_jun,
    trishell_fast_pam1,
)
from fast_kmedoids.high_k import high_k_medoids
from fast_kmedoids.metrics import (
    FEATURE_METRICS,
    VALID_METRICS,
    get_metric_spec,
    is_metric_dissimilarity,
    validate_dissimilarity_matrix,
    validate_features,
    validate_k,
    validate_metric_certification,
    validate_rng,
    validate_weights,
)
from fast_kmedoids.oracles import (
    DualBridgeResult,
    dual_bridge_escape_and_bound,
    ilp_kmedoids,
    lagrangian_dual_bound,
    lagrangian_dual_lower_bound,
    solve_kmedoids_ilp,
)
from fast_kmedoids.pruning import batched_1medoid_exact, trimed_1medoid
from fast_kmedoids.router import GeoBanditMedoids
from fast_kmedoids.snapping import (
    coordinate_median,
    snap_clusters_to_medoids,
    weiszfeld_geometric_median,
)
from fast_kmedoids.types import MedoidResult, MetricName, MetricSpec, RegimeConfig

VALID_BACKENDS: tuple[str, ...] = ("auto", "rust", "cuda", "python")
VALID_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
VALID_METHODS: frozenset[str] = frozenset(
    {
        "auto",
        "exact",
        "faster_pam",
        "batched_faster_pam",
        "fast_pam1",
        "classic_pam",
        "coreset",
        "high_k",
        "high-k",
        "bandit",
        "safe_bandit",
    }
)


def validate_backend(backend: str) -> str:
    """Validate execution backend string."""
    if not isinstance(backend, str) or backend not in VALID_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}; expected one of {VALID_BACKENDS}"
        )
    return backend


def validate_device(device: str) -> str:
    """Validate compute device string."""
    if not isinstance(device, str) or device not in VALID_DEVICES:
        raise ValueError(
            f"Unknown device {device!r}; expected one of {VALID_DEVICES}"
        )
    return device


def validate_method(method: str) -> str:
    """Validate solver method string."""
    if not isinstance(method, str) or method not in VALID_METHODS:
        raise ValueError(
            f"Unknown method {method!r}; expected one of {sorted(VALID_METHODS)}"
        )
    return method


def validate_metric(metric: str) -> str:
    """Validate dissimilarity metric string."""
    if not isinstance(metric, str) or metric not in VALID_METRICS:
        raise ValueError(
            f"Unknown metric {metric!r}; expected one of {VALID_METRICS}"
        )
    return metric


def validate_epsilon(epsilon: float) -> float:
    """Validate strictly positive finite tolerance epsilon."""
    if isinstance(epsilon, (bool, np.bool_)) or not isinstance(
        epsilon, (int, float, np.number)
    ):
        raise ValueError(
            f"epsilon must be a positive finite float, got {type(epsilon).__name__}"
        )
    eps = float(epsilon)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(
            f"epsilon must be strictly positive and finite, got {epsilon!r}"
        )
    return eps


def validate_regime_config(config: Optional[RegimeConfig]) -> RegimeConfig:
    """Validate RegimeConfig or return default RegimeConfig()."""
    if config is None:
        return RegimeConfig()
    if isinstance(config, RegimeConfig):
        if not isinstance(config.certified, (bool, np.bool_)):
            raise ValueError(
                f"RegimeConfig.certified must be a bool, got {type(config.certified).__name__}"
            )
        if isinstance(config.batch_size, (bool, np.bool_)) or int(config.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {config.batch_size!r}")
        if isinstance(config.max_iter, (bool, np.bool_)) or int(config.max_iter) < 1:
            raise ValueError(f"max_iter must be >= 1, got {config.max_iter!r}")
        tol = float(config.tol)
        if not np.isfinite(tol) or tol < 0.0:
            raise ValueError(f"tol must be finite and >= 0, got {config.tol!r}")
        ram_fraction = float(config.ram_fraction)
        if not np.isfinite(ram_fraction) or ram_fraction <= 0.0 or ram_fraction > 1.0:
            raise ValueError(
                f"ram_fraction must be in (0, 1], got {config.ram_fraction!r}"
            )
        coreset_delta = float(config.coreset_delta)
        if not np.isfinite(coreset_delta) or coreset_delta <= 0.0 or coreset_delta >= 1.0:
            raise ValueError(
                f"coreset_delta must satisfy 0 < coreset_delta < 1, got {config.coreset_delta!r}"
            )
        bandit_delta = float(config.bandit_delta)
        if not np.isfinite(bandit_delta) or bandit_delta <= 0.0 or bandit_delta >= 1.0:
            raise ValueError(
                f"bandit_delta must satisfy 0 < bandit_delta < 1, got {config.bandit_delta!r}"
            )
        eb_tol = float(config.eb_tol)
        if not np.isfinite(eb_tol) or eb_tol < 0.0:
            raise ValueError(f"eb_tol must be finite and >= 0, got {config.eb_tol!r}")
        for name in ("coreset_cap", "bandit_top_q", "dual_bridge_max_m", "dual_bridge_max_iter"):
            val = getattr(config, name)
            if isinstance(val, (bool, np.bool_)) or int(val) < 1:
                raise ValueError(f"{name} must be >= 1, got {val!r}")
        return config
    raise ValueError(
        f"config must be RegimeConfig or None, got {type(config).__name__}"
    )


def normalize_medoid_result(res: MedoidResult) -> MedoidResult:
    """Normalize a MedoidResult container to canonical array dtypes and scalar types."""
    if not isinstance(res, MedoidResult):
        raise ValueError(
            f"Expected MedoidResult, got {type(res).__name__}"
        )
    meds = np.ascontiguousarray(res.medoid_indices, dtype=np.int64)
    labels = np.ascontiguousarray(res.labels, dtype=np.int64)
    if meds.ndim != 1:
        raise ValueError(
            f"medoid_indices must be 1D, got shape {meds.shape}"
        )
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape {labels.shape}")
    diag = dict(res.diagnostics) if res.diagnostics is not None else {}
    return MedoidResult(
        medoid_indices=meds,
        labels=labels,
        total_deviation=float(res.total_deviation),
        n_iter=int(res.n_iter),
        n_distance_evals=int(res.n_distance_evals),
        regime_used=str(res.regime_used),
        converged=bool(res.converged),
        diagnostics=diag,
    )


def rust_tuple_to_medoid_result(raw: tuple[Any, ...]) -> MedoidResult:
    """Convert an 8-element PyO3 solver tuple into a normalized MedoidResult."""
    if not isinstance(raw, tuple) or len(raw) != 8:
        got = len(raw) if isinstance(raw, tuple) else type(raw).__name__
        raise ValueError(
            f"Expected 8-element tuple from Rust solver, got {got!r}"
        )
    meds_raw, labels_raw, td_raw, n_iter_raw, n_evals_raw, regime_raw, conv_raw, diag_raw = raw
    try:
        meds_arr = np.asarray(meds_raw)
        labels_arr = np.asarray(labels_raw)
    except Exception as exc:
        raise ValueError(f"Invalid array data in Rust solver result: {exc}") from exc

    for name, arr in (("medoid_indices", meds_arr), ("labels", labels_arr)):
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(
                f"Rust solver {name} must have an integer dtype, got {arr.dtype}"
            )
        if arr.ndim != 1:
            raise ValueError(
                f"Rust solver arrays must be 1D, got {name}={arr.shape}"
            )
        if arr.size == 0:
            raise ValueError("Rust solver arrays must be non-empty")
        if np.issubdtype(arr.dtype, np.unsignedinteger):
            if bool((arr > np.iinfo(np.int64).max).any()):
                raise ValueError(
                    f"Rust solver {name} contains values exceeding int64 range"
                )
        elif bool((arr < 0).any()):
            raise ValueError(
                f"Rust solver {name} must contain only non-negative indices"
            )

    meds = np.ascontiguousarray(meds_arr, dtype=np.int64)
    labels = np.ascontiguousarray(labels_arr, dtype=np.int64)

    if isinstance(td_raw, (bool, np.bool_)) or not isinstance(
        td_raw, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"Rust solver total_deviation must be a finite non-negative float, got {type(td_raw).__name__}"
        )
    try:
        td = float(td_raw)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError(
            f"Rust solver total_deviation could not be converted to float: {exc}"
        ) from exc
    if not np.isfinite(td) or td < 0.0:
        raise ValueError(
            f"Rust solver total_deviation must be finite and non-negative, got {td_raw!r}"
        )

    for name, val_raw in (("n_iter", n_iter_raw), ("n_distance_evals", n_evals_raw)):
        if isinstance(val_raw, (bool, np.bool_)) or not isinstance(
            val_raw, (int, np.integer)
        ):
            raise ValueError(
                f"Rust solver {name} must be a non-negative integer, got {type(val_raw).__name__}"
            )
        if int(val_raw) < 0:
            raise ValueError(
                f"Rust solver {name} must be non-negative, got {val_raw!r}"
            )

    if not isinstance(regime_raw, str) or not regime_raw:
        raise ValueError(
            f"Rust solver regime_used must be a non-empty str, got {type(regime_raw).__name__}"
        )
    if not isinstance(conv_raw, (bool, np.bool_)):
        raise ValueError(
            f"Rust solver converged must be a bool, got {type(conv_raw).__name__}"
        )
    if diag_raw is not None and not isinstance(diag_raw, dict):
        raise ValueError(
            f"Rust solver diagnostics must be dict or None, got {type(diag_raw).__name__}"
        )
    return MedoidResult(
        medoid_indices=meds,
        labels=labels,
        total_deviation=td,
        n_iter=int(n_iter_raw),
        n_distance_evals=int(n_evals_raw),
        regime_used=regime_raw,
        converged=bool(conv_raw),
        diagnostics=dict(diag_raw or {}),
    )


__all__ = [
    "VALID_BACKENDS",
    "VALID_DEVICES",
    "VALID_METHODS",
    "VALID_METRICS",
    "FEATURE_METRICS",
    "MetricName",
    "MetricSpec",
    "MedoidResult",
    "RegimeConfig",
    "CoresetResult",
    "DualBridgeResult",
    "GeoBanditMedoids",
    "is_metric_dissimilarity",
    "get_metric_spec",
    "validate_metric_certification",
    "validate_features",
    "validate_dissimilarity_matrix",
    "validate_weights",
    "validate_k",
    "validate_rng",
    "validate_backend",
    "validate_device",
    "validate_method",
    "validate_metric",
    "validate_epsilon",
    "validate_regime_config",
    "normalize_medoid_result",
    "rust_tuple_to_medoid_result",
    "tiled_pairwise_distances",
    "build_init",
    "lab_init",
    "classic_pam",
    "fast_pam1",
    "trishell_fast_pam1",
    "batched_faster_pam",
    "faster_pam",
    "park_jun",
    "ilp_kmedoids",
    "solve_kmedoids_ilp",
    "lagrangian_dual_lower_bound",
    "lagrangian_dual_bound",
    "dual_bridge_escape_and_bound",
    "trimed_1medoid",
    "batched_1medoid_exact",
    "d1_seeding",
    "build_sensitivity_coreset",
    "build_boosted_sensitivity_coreset",
    "bipartite_pam",
    "snap_clusters_to_medoids",
    "coordinate_median",
    "weiszfeld_geometric_median",
    "safe_bandit_swap",
    "cv_bandit_swap",
    "bandit_pam",
    "clara",
    "clarans",
    "high_k_medoids",
]
