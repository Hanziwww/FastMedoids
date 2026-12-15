# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unified compute backend dispatch for `fast_kmedoids` (Rust GEMM/SIMD + legacy shims)."""

from __future__ import annotations

from typing import Any

from fast_kmedoids.backends.gemm_tiled import (
    GpuTileContext,
    TileContext,
    compute_small_pairwise_f64,
    cuda_is_available,
    resolve_device,
    tiled_1medoid_costs,
    tiled_batched_swap_deltas,
    tiled_lagrangian_column_costs,
    tiled_nearest_two_medoids,
    tiled_pairwise_distances,
)

_SIMD_KERNEL_EXPORTS: frozenset[str] = frozenset(
    {
        "_HAS_NUMBA",
        "_prepare_cosine_unit",
        "accumulate_fastpam_precomputed",
        "accumulate_fastpam_precomputed_direct",
        "accumulate_fastpam_tile",
        "accumulate_fastpam_tile_numba",
        "accumulate_fastpam_tile_numpy",
        "batched_1medoid_small",
        "classic_pam_swap_deltas",
        "cosine_gemm_epilogue_swap",
        "cosine_gemm_epilogue_tile",
        "cosine_half_chord_pairwise",
        "cosine_pairwise_numpy",
        "cosine_rho_pairwise_numpy",
        "exact_1medoid_small",
        "fused_simd_1medoid_costs",
        "fused_simd_lagrangian_costs",
        "fused_simd_nearest_two",
        "fused_simd_swap_deltas",
        "l1_pairwise_numba",
        "l1_pairwise_numpy",
        "l2_direct_pairwise_numba",
        "l2_direct_pairwise_numpy",
        "linf_pairwise_numba",
        "linf_pairwise_numpy",
        "select_best_swap_sequential",
        "simd_pairwise_distances",
        "trimed_prune_step",
        "trishell_compute_lb",
        "trishell_eval_slot_batch",
        "trishell_pack_shells",
    }
)


def __getattr__(name: str) -> Any:
    if name in _SIMD_KERNEL_EXPORTS:
        from fast_kmedoids.backends import simd_kernels

        return getattr(simd_kernels, name)
    raise AttributeError(f"module 'fast_kmedoids.backends' has no attribute {name!r}")


__all__ = [
    "cuda_is_available",
    "resolve_device",
    "GpuTileContext",
    "TileContext",
    "compute_small_pairwise_f64",
    "tiled_pairwise_distances",
    "tiled_nearest_two_medoids",
    "tiled_batched_swap_deltas",
    "tiled_1medoid_costs",
    "tiled_lagrangian_column_costs",
    "_HAS_NUMBA",
    "_prepare_cosine_unit",
    "accumulate_fastpam_precomputed",
    "accumulate_fastpam_precomputed_direct",
    "accumulate_fastpam_tile",
    "accumulate_fastpam_tile_numba",
    "accumulate_fastpam_tile_numpy",
    "batched_1medoid_small",
    "classic_pam_swap_deltas",
    "cosine_gemm_epilogue_swap",
    "cosine_gemm_epilogue_tile",
    "cosine_half_chord_pairwise",
    "cosine_pairwise_numpy",
    "cosine_rho_pairwise_numpy",
    "exact_1medoid_small",
    "fused_simd_1medoid_costs",
    "fused_simd_lagrangian_costs",
    "fused_simd_nearest_two",
    "fused_simd_swap_deltas",
    "l1_pairwise_numba",
    "l1_pairwise_numpy",
    "l2_direct_pairwise_numba",
    "l2_direct_pairwise_numpy",
    "linf_pairwise_numba",
    "linf_pairwise_numpy",
    "select_best_swap_sequential",
    "simd_pairwise_distances",
    "trimed_prune_step",
    "trishell_compute_lb",
    "trishell_eval_slot_batch",
    "trishell_pack_shells",
]
