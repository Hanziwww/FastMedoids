# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""GeoBandit-Medoids (`fast_kmedoids`): Hardware-tiled, coreset-accelerated, bandit-refined k-medoids."""

from __future__ import annotations

import importlib
from typing import Any

from fast_kmedoids import backends, exact, metrics, oracles, types
from fast_kmedoids.backends import tiled_pairwise_distances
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
from fast_kmedoids.metrics import get_metric_spec, is_metric_dissimilarity
from fast_kmedoids.oracles import (
    DualBridgeResult,
    dual_bridge_escape_and_bound,
    ilp_kmedoids,
    lagrangian_dual_bound,
    lagrangian_dual_lower_bound,
    solve_kmedoids_ilp,
)
from fast_kmedoids.types import MedoidResult, MetricName, MetricSpec, RegimeConfig

_LAZY_SUBMODULES = frozenset({"pruning", "coreset", "snapping", "bandit", "high_k", "router"})
_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "trimed_1medoid": ("pruning", "trimed_1medoid"),
    "batched_1medoid_exact": ("pruning", "batched_1medoid_exact"),
    "CoresetResult": ("coreset", "CoresetResult"),
    "d1_seeding": ("coreset", "d1_seeding"),
    "build_sensitivity_coreset": ("coreset", "build_sensitivity_coreset"),
    "build_boosted_sensitivity_coreset": ("coreset", "build_boosted_sensitivity_coreset"),
    "bipartite_pam": ("coreset", "bipartite_pam"),
    "snap_clusters_to_medoids": ("snapping", "snap_clusters_to_medoids"),
    "coordinate_median": ("snapping", "coordinate_median"),
    "weiszfeld_geometric_median": ("snapping", "weiszfeld_geometric_median"),
    "safe_bandit_swap": ("bandit", "safe_bandit_swap"),
    "cv_bandit_swap": ("bandit", "cv_bandit_swap"),
    "bandit_pam": ("bandit", "bandit_pam"),
    "clara": ("bandit", "clara"),
    "clarans": ("bandit", "clarans"),
    "high_k_medoids": ("high_k", "high_k_medoids"),
    "GeoBanditMedoids": ("router", "GeoBanditMedoids"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        try:
            return importlib.import_module(f"fast_kmedoids.{name}")
        except ImportError as exc:
            raise AttributeError(
                f"Submodule 'fast_kmedoids.{name}' is not available yet: {exc}"
            ) from exc
    if name in _LAZY_ATTRS:
        submod_name, attr_name = _LAZY_ATTRS[name]
        try:
            mod = importlib.import_module(f"fast_kmedoids.{submod_name}")
            return getattr(mod, attr_name)
        except (ImportError, AttributeError) as exc:
            raise AttributeError(
                f"Attribute '{name}' from 'fast_kmedoids.{submod_name}' is not available yet: {exc}"
            ) from exc
    raise AttributeError(f"module 'fast_kmedoids' has no attribute {name!r}")


__version__ = "0.1.0"

__all__ = [
    "__version__",
    "types",
    "metrics",
    "backends",
    "exact",
    "oracles",
    "MetricName",
    "MetricSpec",
    "MedoidResult",
    "RegimeConfig",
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
    "DualBridgeResult",
    "dual_bridge_escape_and_bound",
    "GeoBanditMedoids",
    "trimed_1medoid",
    "batched_1medoid_exact",
    "CoresetResult",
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
