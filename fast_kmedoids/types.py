# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Core type definitions and configuration dataclasses for `fast_kmedoids`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

MetricName = Literal[
    "euclidean",
    "sqeuclidean",
    "manhattan",
    "cosine",
    "chebyshev",
    "precomputed",
]


@dataclass(frozen=True)
class MetricSpec:
    """Descriptor for a dissimilarity function and its algebraic properties."""

    name: MetricName | str
    is_metric: bool = False
    supports_gemm: bool = False
    supports_simd: bool = False
    symmetric: bool = True


@dataclass
class MedoidResult:
    """Standardized output container returned by all `fast_kmedoids` solvers."""

    medoid_indices: np.ndarray
    labels: np.ndarray
    total_deviation: float
    n_iter: int
    n_distance_evals: int
    regime_used: str
    converged: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class RegimeConfig:
    """Routing thresholds and solver hyperparameters for Regimes 0-3."""

    regime1_max_n: int = 25_000
    ram_fraction: float = 0.4
    high_k_threshold: int = 250
    coreset_cap: int = 10_000
    batch_size: int = 64
    tol: float = 1e-9
    max_iter: int = 100
    top_r: int = 8
    knn_k: int = 32
    tie_budget: int = 500
    cuda_crossover_ops: int = 4_000_000
    cuda_resident_ops: int = 2_000_000
    cpu_tile_rows: int = 2048
    cpu_tile_cols: int = 256
    cuda_tile_rows: int = 4096
    cuda_tile_cols: int = 512
    high_k_min_n: int = 500
    use_trishell: bool = True
    trishell_min_n: int = 10_000
    use_dual_bridge: bool = True
    use_cv_bandit: bool = True
    coreset_delta: float = 0.05
    dual_bridge_max_m: int = 1024
    dual_bridge_max_iter: int = 40
    dual_bridge_full_x_max_ops: int = 40_000_000
    bipartite_full_x_max_ops: int = 10_000_000
    small_cluster_batch_threshold: int = 512
    eb_tol: float = 0.0
    bandit_delta: float = 1e-3
    bandit_max_iters: int = 3
    bandit_top_q: int = 64
    regime1_high_d_threshold: int = 32
    regime1_high_d_max_n: int = 10_000
    certified: bool = False


__all__ = [
    "MetricName",
    "MetricSpec",
    "MedoidResult",
    "RegimeConfig",
]
