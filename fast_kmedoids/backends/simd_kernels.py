# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Backwards-compatible re-export shim for legacy Numba/SIMD kernel symbols."""

from __future__ import annotations

from typing import Any

_EXPORTED_TUPLE: tuple[str, ...] = (
    "_HAS_NUMBA",
    "_METRIC_CODES",
    "_prepare_cosine_unit",
    "l1_pairwise_numba",
    "linf_pairwise_numba",
    "l2_direct_pairwise_numba",
    "l1_pairwise_numpy",
    "linf_pairwise_numpy",
    "l2_direct_pairwise_numpy",
    "cosine_pairwise_numba",
    "cosine_pairwise_numpy",
    "cosine_rho_pairwise_numba",
    "cosine_rho_pairwise_numpy",
    "cosine_half_chord_pairwise",
    "cosine_gemm_epilogue_tile",
    "cosine_gemm_epilogue_swap",
    "accumulate_fastpam_tile_numba",
    "accumulate_fastpam_tile_numpy",
    "accumulate_fastpam_tile",
    "accumulate_fastpam_tile_direct_numba",
    "accumulate_fastpam_tile_direct_numpy",
    "accumulate_fastpam_tile_direct",
    "accumulate_fastpam_precomputed",
    "accumulate_fastpam_precomputed_direct",
    "classic_pam_swap_deltas",
    "build_init_gains_precomputed",
    "build_init_gains_block",
    "select_max_gain_sequential",
    "bandit_accumulate_tile",
    "bandit_eb_prune",
    "select_best_swap_sequential",
    "simd_pairwise_distances",
    "fused_simd_nearest_two",
    "fused_simd_swap_deltas",
    "fused_simd_1medoid_costs",
    "fused_simd_lagrangian_costs",
    "exact_1medoid_small",
    "trimed_prune_step",
    "batched_1medoid_small",
    "trishell_pack_shells",
    "trishell_compute_lb",
    "trishell_eval_slot_batch",
    "trishell_pack_shells_16k",
    "trishell_repack_dirty_shells",
    "trishell_compute_lb_split",
    "trishell_aggregate_lb_batch",
    "trishell_est_init_evals",
    "trishell_incremental_swap_arrays",
    "trishell_eval_minibatch_fused",
    "trishell_anchor_prune_slot",
    "trishell_l2_gemm_epilogue_accum",
    "trishell_cosine_gemm_epilogue_accum",
    "trishell_eval_owner_batch",
    "trishell_eval_nonowner_cluster",
    "build_init_precomputed_numba",
    "d1_seeding_precomputed_numba",
    "faster_pam_precomputed_numba",
    "batched_faster_pam_precomputed_numba",
    "l2_direct_pairwise_seq_numba",
)

__all__ = list(_EXPORTED_TUPLE)
_EXPORTED_SET = frozenset(_EXPORTED_TUPLE)


def __dir__() -> list[str]:
    return sorted(_EXPORTED_SET)


def __getattr__(name: str) -> Any:
    if name in _EXPORTED_SET:
        from fastmedoid._v2_legacy.backends import simd_kernels as _legacy_simd

        return getattr(_legacy_simd, name)
    raise AttributeError(f"module 'fast_kmedoids.backends.simd_kernels' has no attribute {name!r}")
