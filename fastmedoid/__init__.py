# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""FastMedoid (`fastmedoid`): Hardware-tiled, coreset-accelerated, bandit-refined k-medoids."""

from __future__ import annotations

from fastmedoid import _dll

try:
    from fastmedoid import _fastmedoid_rs
except ImportError:  # pragma: no cover
    _fastmedoid_rs = None  # type: ignore[assignment]

from fastmedoid._compat import (
    CoresetResult,
    DualBridgeResult,
    GeoBanditMedoids,
    MedoidResult,
    MetricName,
    MetricSpec,
    RegimeConfig,
    bandit_pam,
    batched_1medoid_exact,
    batched_faster_pam,
    bipartite_pam,
    build_boosted_sensitivity_coreset,
    build_init,
    build_sensitivity_coreset,
    clara,
    clarans,
    classic_pam,
    coordinate_median,
    cv_bandit_swap,
    d1_seeding,
    dual_bridge_escape_and_bound,
    fast_pam1,
    faster_pam,
    get_metric_spec,
    high_k_medoids,
    ilp_kmedoids,
    is_metric_dissimilarity,
    lab_init,
    lagrangian_dual_bound,
    lagrangian_dual_lower_bound,
    park_jun,
    safe_bandit_swap,
    snap_clusters_to_medoids,
    solve_kmedoids_ilp,
    tiled_pairwise_distances,
    trimed_1medoid,
    trishell_fast_pam1,
    weiszfeld_geometric_median,
)
from fastmedoid.ablations import AblationConfig
from fastmedoid.estimator import (
    FastMedoid,
    cuda_backend_available,
    get_backend_info,
    has_rust_extension,
    rust_solver_available,
)

__version__ = "0.1.0"
_CUDA_DLL_DIRS = _dll.CUDA_DLL_DIRS

__all__ = [
    "__version__",
    "FastMedoid",
    "AblationConfig",
    "GeoBanditMedoids",
    "has_rust_extension",
    "rust_solver_available",
    "cuda_backend_available",
    "get_backend_info",
    "MetricName",
    "MetricSpec",
    "MedoidResult",
    "RegimeConfig",
    "CoresetResult",
    "DualBridgeResult",
    "is_metric_dissimilarity",
    "get_metric_spec",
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
