# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Streamlined 4-pillar + certified + Higham precision ablation runner for FastMedoid.

Evaluates ablation matrix A1-A6 plus optional empirical log-log scaling studies:
- A1 (Pillar 1): TriShell & p=2 cosine lift
- A2 (Pillar 2): CV-Bandit++ (t=0 pre-prune, control variate, D2/HT sampling, continuation)
- A3 (Pillar 3): DualBridge + auto vs certified=True two-tier contract
- A4 (Pillar 3b): Stage C snapping (top_r) & L_inf branch-and-bound
- A5 (Pillar 4): SplitMerge-HighK & 2-swap trap escape
- A6 (Cross-Cutting): Higham precision tiers (auto, f64, f32_centered, f32_uncentered) on CPU & CUDA

All returned medoid sets are validated and re-scored via the exact chunked float64
direct-difference oracle (`chunked_oracle_total_deviation`).
"""

import argparse
import csv
from dataclasses import dataclass, field, fields as dc_fields
from datetime import datetime, timezone
import inspect
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional

import numpy as np
import psutil

_BENCH_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BENCH_DIR.parent
for _p in (str(_BENCH_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_chunked_oracle():
    try:
        from baselines_extra import chunked_oracle_total_deviation as _oracle_fn

        return _oracle_fn
    except ImportError:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "_fm_baselines_extra", str(_BENCH_DIR / "baselines_extra.py")
        )
        if spec is None or spec.loader is None:
            raise ImportError("Could not load baselines_extra.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.chunked_oracle_total_deviation


chunked_oracle_total_deviation = _load_chunked_oracle()


@dataclass(frozen=True)
class AblationWorkloadSpec:
    """Workload specification for an ablation study group."""

    ablation_id: str
    pillar: str
    dataset_tag: str
    n: int
    k: int
    d: int
    metric: str
    regime_overrides: dict[str, Any] = field(default_factory=dict)
    dtype: str = "float64"


@dataclass(frozen=True)
class AblationVariantSpec:
    """Variant specification toggling AblationConfig / certified / device."""

    ablation_id: str
    variant: str
    description: str
    ablation_kwargs: dict[str, Any] = field(default_factory=dict)
    certified: bool = False
    device: str = "cpu"
    is_full_ref: bool = False


def _set_thread_env(threads: int) -> None:
    t_str = str(max(1, int(threads)))
    for var in (
        "RAYON_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        os.environ.setdefault(var, t_str)


def _json_safe(val: Any) -> Any:
    if val is None or isinstance(val, (str, bool)):
        return val
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_safe(v) for v in val]
    if isinstance(val, np.ndarray):
        return [_json_safe(v) for v in val.tolist()]
    return str(val)


def _validate_medoids(medoid_indices: Any, n: int, k: int) -> bool:
    try:
        arr = np.asarray(medoid_indices)
    except Exception:
        return False
    if arr.ndim != 1 or arr.shape[0] != k:
        return False
    if not np.issubdtype(arr.dtype, np.integer):
        return False
    if np.any((arr < 0) | (arr >= n)):
        return False
    return int(len(np.unique(arr))) == int(k)


def _generate_ablation_data(
    dataset_tag: str,
    n: int,
    k: int,
    d: int,
    metric: str,
    seed: int,
    dtype: str = "float64",
) -> np.ndarray:
    """Generate deterministic workload arrays for A1-A6 and scaling studies."""
    rng = np.random.default_rng(int(seed))
    np_dtype = np.float32 if dtype == "float32" else np.float64

    if dataset_tag in ("gaussian_blobs", "high_k_blobs", "shifted_1e5"):
        centers = rng.normal(0.0, 8.0, size=(k, d))
        labels = np.arange(n, dtype=np.int64) % k
        rng.shuffle(labels)
        X = centers[labels] + rng.normal(0.0, 0.6, size=(n, d))
        if dataset_tag == "shifted_1e5":
            X = X + 1e5
        elif metric == "cosine":
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            X = X / np.where(norms == 0.0, 1.0, norms)
        return np.ascontiguousarray(X, dtype=np_dtype)

    if dataset_tag == "bimodal_70_30_outliers":
        n_out = max(1, int(round(0.01 * n)))
        n_rem = n - n_out
        n_major = int(round(0.7 * n_rem))
        n_minor = n_rem - n_major
        c_major = np.zeros(d, dtype=np.float64)
        c_minor = np.zeros(d, dtype=np.float64)
        c_minor[0] = 10.0
        c_out = np.zeros(d, dtype=np.float64)
        c_out[0] = 1000.0
        X = np.vstack(
            [
                c_major + rng.normal(0.0, 0.4, size=(n_major, d)),
                c_minor + rng.normal(0.0, 0.4, size=(n_minor, d)),
                c_out + rng.normal(0.0, 0.2, size=(n_out, d)),
            ]
        )
        perm = rng.permutation(n)
        return np.ascontiguousarray(X[perm], dtype=np_dtype)

    if dataset_tag == "arya_1swap_trap":
        gadget_pts = np.array(
            [
                [1.0, 0.0],
                [8.0, -2.0],
                [-1.0, 1.0],
                [-8.0, 5.0],
                [-5.0, 3.0],
                [-9.0, 8.0],
            ],
            dtype=np.float64,
        )
        gadget_ratios = np.array([3.0, 5.0, 7.0, 2.0, 5.0, 9.0], dtype=np.float64)
        gadget_probs = gadget_ratios / np.sum(gadget_ratios)
        n_blocks = max(1, k // 2)
        block_sizes = [
            n // n_blocks + (1 if i < (n % n_blocks) else 0) for i in range(n_blocks)
        ]
        eff_d = max(2, d)
        blocks = []
        for g, b_n in enumerate(block_sizes):
            counts = np.floor(gadget_probs * b_n).astype(np.int64)
            rem = b_n - int(np.sum(counts))
            if rem > 0:
                order = np.argsort(-(gadget_probs * b_n - counts))
                for idx_r in order[:rem]:
                    counts[idx_r] += 1
            parts = []
            shift = np.zeros(eff_d, dtype=np.float64)
            shift[0] = g * 1000.0
            for pt, cnt in zip(gadget_pts, counts):
                if cnt <= 0:
                    continue
                row_base = np.zeros(eff_d, dtype=np.float64)
                row_base[:2] = pt
                row_base += shift
                parts.append(row_base + rng.normal(0.0, 1e-4, size=(int(cnt), eff_d)))
            blocks.append(np.vstack(parts))
        X = np.vstack(blocks)[:, :eff_d]
        perm = rng.permutation(X.shape[0])
        return np.ascontiguousarray(X[perm], dtype=np_dtype)

    if dataset_tag == "small_angle_cosine":
        axis = np.zeros(d, dtype=np.float64)
        axis[0] = 1.0
        centers = axis[None, :] + rng.normal(0.0, 0.012, size=(k, d))
        centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
        labels = np.arange(n, dtype=np.int64) % k
        rng.shuffle(labels)
        X = centers[labels] + rng.normal(0.0, 0.0025, size=(n, d))
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / np.where(norms == 0.0, 1.0, norms)
        return np.ascontiguousarray(X, dtype=np_dtype)

    raise ValueError(f"Unknown ablation dataset_tag: {dataset_tag!r}")


def _build_regime_config(
    overrides: dict[str, Any],
    certified: bool,
    precision_mode: str,
) -> tuple[Any, list[str]]:
    from fastmedoid import RegimeConfig

    notes: list[str] = []
    cfg_fields = {f.name for f in dc_fields(RegimeConfig)}
    kwargs: dict[str, Any] = {}
    for k_ov, v_ov in overrides.items():
        if k_ov in cfg_fields:
            kwargs[k_ov] = v_ov
    if "certified" in cfg_fields:
        kwargs["certified"] = bool(certified)
    elif certified:
        notes.append("pre_m6_regime_config_no_certified_field")
    if "precision_mode" in cfg_fields:
        kwargs["precision_mode"] = str(precision_mode)
    return RegimeConfig(**kwargs), notes


def _build_estimator(
    k: int,
    metric: str,
    device: str,
    seed: int,
    cfg: Any,
    abl: Any,
    certified: bool,
    precision_mode: str,
    notes: list[str],
) -> Any:
    from fastmedoid import FastMedoid

    init_params = inspect.signature(FastMedoid.__init__).parameters
    backend = "cuda" if device == "cuda" else "rust"
    fm_kwargs: dict[str, Any] = {
        "n_clusters": int(k),
        "metric": metric,
        "method": "auto",
        "epsilon": 0.05,
        "device": device,
        "backend": backend,
        "random_state": int(seed),
        "config": cfg,
        "ablation": abl,
    }
    if "certified" in init_params:
        fm_kwargs["certified"] = bool(certified)
    elif certified:
        notes.append("pre_m6_estimator_no_certified_arg")
    if "precision_mode" in init_params:
        fm_kwargs["precision_mode"] = str(precision_mode)
    return FastMedoid(**fm_kwargs)


def _warmup_fastmedoid(include_cuda: bool, seed: int) -> None:
    from fastmedoid import FastMedoid, cuda_backend_available

    X_w = _generate_ablation_data("gaussian_blobs", n=64, k=4, d=16, metric="euclidean", seed=seed)
    FastMedoid(
        n_clusters=4, metric="euclidean", device="cpu", backend="rust", random_state=seed
    ).fit(X_w)
    if include_cuda and cuda_backend_available():
        import torch

        X_g = _generate_ablation_data("gaussian_blobs", n=128, k=4, d=64, metric="euclidean", seed=seed)
        FastMedoid(
            n_clusters=4, metric="euclidean", device="cuda", backend="cuda", random_state=seed
        ).fit(X_g)
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def _extract_diagnostics(
    diag: dict[str, Any],
    oracle_td: float,
    certified_requested: bool,
    regime_used: str,
) -> dict[str, Any]:
    dlb_raw = diag.get("dual_lower_bound")
    dlb = float(dlb_raw) if isinstance(dlb_raw, (int, float, np.number)) and math.isfinite(float(dlb_raw)) else None
    gap_raw = diag.get("duality_gap")
    if isinstance(gap_raw, (int, float, np.number)) and math.isfinite(float(gap_raw)):
        dgap = float(gap_raw)
    elif dlb is not None:
        dgap = max(0.0, float(oracle_td) - dlb)
    else:
        dgap = None

    tier = diag.get("guarantee_tier")
    if tier is None:
        if "regime2" in regime_used:
            if certified_requested and not bool(diag.get("certified_requested", False)):
                tier = "certified_pending_m6"
            elif bool(diag.get("certified_requested", False)):
                tier = "certified"
            else:
                tier = "budget_bounded"
        elif "regime3" in regime_used or "high_k" in regime_used:
            tier = "heuristic_high_k"
        else:
            tier = "local_exact_pam"

    coreset_sz_raw = diag.get("coreset_size")
    coreset_sz = int(coreset_sz_raw) if isinstance(coreset_sz_raw, (int, np.integer)) else None
    coreset_bound_raw = diag.get("coreset_sample_bound_m")
    coreset_bound = int(coreset_bound_raw) if isinstance(coreset_bound_raw, (int, np.integer)) else None

    is_cert_cs = diag.get("is_certified_coreset")
    if is_cert_cs is not None:
        is_cert_cs = bool(is_cert_cs)
    elif coreset_sz is not None and coreset_bound is not None:
        is_cert_cs = bool(coreset_sz >= coreset_bound)

    bip_full_x = diag.get("bipartite_full_x_executed")
    dual_full_x = diag.get("dual_full_x_executed")
    if dual_full_x is None and "certificate_pool" in diag:
        dual_full_x = str(diag.get("certificate_pool")) == "X"

    return {
        "dual_lower_bound": dlb,
        "duality_gap": dgap,
        "guarantee_tier": str(tier),
        "is_certified_coreset": is_cert_cs,
        "coreset_size": coreset_sz,
        "coreset_sample_bound_m": coreset_bound,
        "bipartite_full_x_executed": bool(bip_full_x) if bip_full_x is not None else None,
        "dual_full_x_executed": bool(dual_full_x) if dual_full_x is not None else None,
        "certificate_pool": str(diag["certificate_pool"]) if diag.get("certificate_pool") is not None else None,
    }


def _build_ablation_matrix(
    quick: bool, include_cuda: bool
) -> tuple[list[AblationWorkloadSpec], dict[str, list[AblationVariantSpec]]]:
    """Construct streamlined 4-pillar + certified + Higham precision matrix (A1-A6)."""
    if quick:
        workloads = [
            # A1: TriShell & p=2 lift
            AblationWorkloadSpec("A1", "Pillar 1: TriShell & p=2 Lift", "gaussian_blobs", 1_500, 20, 16, "euclidean", {"trishell_min_n": 500}),
            AblationWorkloadSpec("A1", "Pillar 1: TriShell & p=2 Lift", "gaussian_blobs", 1_500, 20, 16, "cosine", {"trishell_min_n": 500}),
            AblationWorkloadSpec("A1", "Pillar 1: TriShell & p=2 Lift", "gaussian_blobs", 1_200, 20, 16, "manhattan", {"trishell_min_n": 500}),
            # A2: CV-Bandit++ (forced Regime 2)
            AblationWorkloadSpec("A2", "Pillar 2: CV-Bandit++", "gaussian_blobs", 3_000, 20, 32, "euclidean", {"regime1_max_n": 1000}),
            # A3: DualBridge + auto vs certified=True
            AblationWorkloadSpec("A3", "Pillar 3: DualBridge & Certified Contract", "gaussian_blobs", 3_000, 20, 64, "euclidean", {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000}),
            AblationWorkloadSpec("A3", "Pillar 3: DualBridge & Certified Contract", "bimodal_70_30_outliers", 3_000, 10, 32, "euclidean", {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000}),
            # A4: Stage C Snapping & L_inf B&B
            AblationWorkloadSpec("A4", "Pillar 3b: Stage C Snapping & L_inf B&B", "gaussian_blobs", 1_500, 20, 128, "chebyshev", {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000}),
            AblationWorkloadSpec("A4", "Pillar 3b: Stage C Snapping & L_inf B&B", "gaussian_blobs", 2_000, 20, 16, "euclidean", {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000}),
            # A5: SplitMerge-HighK & Trap Escape
            AblationWorkloadSpec("A5", "Pillar 4: SplitMerge-HighK & Trap Escape", "high_k_blobs", 1_000, 60, 16, "euclidean", {}),
            AblationWorkloadSpec("A5", "Pillar 4: SplitMerge-HighK & Trap Escape", "arya_1swap_trap", 256, 4, 2, "euclidean", {}),
            # A6: Higham Precision Tiers
            AblationWorkloadSpec("A6", "Cross-Cutting: Higham Precision Tiers", "shifted_1e5", 1_500, 20, 64, "euclidean", {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000}),
            AblationWorkloadSpec("A6", "Cross-Cutting: Higham Precision Tiers", "small_angle_cosine", 1_500, 10, 64, "cosine", {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000}),
        ]
    else:
        workloads = [
            # A1: TriShell & p=2 lift
            AblationWorkloadSpec("A1", "Pillar 1: TriShell & p=2 Lift", "gaussian_blobs", 10_000, 20, 16, "euclidean", {"trishell_min_n": 1000}),
            AblationWorkloadSpec("A1", "Pillar 1: TriShell & p=2 Lift", "gaussian_blobs", 10_000, 20, 16, "cosine", {"trishell_min_n": 1000}),
            AblationWorkloadSpec("A1", "Pillar 1: TriShell & p=2 Lift", "gaussian_blobs", 5_000, 20, 16, "manhattan", {"trishell_min_n": 1000}),
            # A2: CV-Bandit++ (forced Regime 2)
            AblationWorkloadSpec("A2", "Pillar 2: CV-Bandit++", "gaussian_blobs", 50_000, 20, 32, "euclidean", {"regime1_max_n": 1000}),
            # A3: DualBridge + auto vs certified=True
            AblationWorkloadSpec("A3", "Pillar 3: DualBridge & Certified Contract", "gaussian_blobs", 50_000, 20, 64, "euclidean", {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000}),
            AblationWorkloadSpec("A3", "Pillar 3: DualBridge & Certified Contract", "gaussian_blobs", 5_000, 10, 64, "euclidean", {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000}),
            AblationWorkloadSpec("A3", "Pillar 3: DualBridge & Certified Contract", "bimodal_70_30_outliers", 5_000, 10, 32, "euclidean", {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000}),
            # A4: Stage C Snapping & L_inf B&B
            AblationWorkloadSpec("A4", "Pillar 3b: Stage C Snapping & L_inf B&B", "gaussian_blobs", 25_000, 20, 128, "chebyshev", {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000}),
            AblationWorkloadSpec("A4", "Pillar 3b: Stage C Snapping & L_inf B&B", "gaussian_blobs", 50_000, 20, 16, "euclidean", {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000}),
            # A5: SplitMerge-HighK & Trap Escape
            AblationWorkloadSpec("A5", "Pillar 4: SplitMerge-HighK & Trap Escape", "high_k_blobs", 25_000, 250, 16, "euclidean", {}),
            AblationWorkloadSpec("A5", "Pillar 4: SplitMerge-HighK & Trap Escape", "arya_1swap_trap", 4_960, 10, 2, "euclidean", {}),
            # A6: Higham Precision Tiers
            AblationWorkloadSpec("A6", "Cross-Cutting: Higham Precision Tiers", "shifted_1e5", 25_000, 20, 128, "euclidean", {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000}),
            AblationWorkloadSpec("A6", "Cross-Cutting: Higham Precision Tiers", "small_angle_cosine", 10_000, 10, 128, "cosine", {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000}),
        ]

    variants: dict[str, list[AblationVariantSpec]] = {
        "A1": [
            AblationVariantSpec("A1", "A1_full", "Full TriShell + anchor net + eager fallback + p=2 cosine lift", {}, is_full_ref=True),
            AblationVariantSpec("A1", "A1_no_trishell", "Disable TriShell pruning", {"use_trishell": False}),
            AblationVariantSpec("A1", "A1_no_anchor_net", "Disable anchor-net pruning inside TriShell", {"use_trishell_anchor_net": False}),
            AblationVariantSpec("A1", "A1_no_eager", "Disable TriShell eager bailout fallback", {"trishell_eager_fallback": False}),
            AblationVariantSpec("A1", "A1_no_p2_lift", "Disable p=2 cosine half-chord lift", {"use_p2_cosine_lift": False}),
        ],
        "A2": [
            AblationVariantSpec("A2", "A2_full", "Full CV-Bandit++ (t=0 prune, CV, D2/HT, adaptive continuation)", {}, is_full_ref=True),
            AblationVariantSpec("A2", "A2_no_cv_bandit", "Disable Stage D CV-Bandit++ refinement", {"use_cv_bandit": False}),
            AblationVariantSpec("A2", "A2_no_t0_prune", "Disable t=0 triangle pre-pruning", {"use_cv_t0_prune": False}),
            AblationVariantSpec("A2", "A2_no_control_variate", "Disable control-variate centering", {"use_cv_control_variate": False}),
            AblationVariantSpec("A2", "A2_no_d2_ht", "Disable D2/HT sensitivity sampling", {"use_d2_ht_sampling": False}),
            AblationVariantSpec("A2", "A2_no_adaptive_cont", "Disable adaptive continuation", {"use_adaptive_continuation": False}),
        ],
        "A3": [
            AblationVariantSpec("A3", "A3_auto_full", "Full DualBridge under auto (budget-bounded) mode", {}, certified=False, is_full_ref=True),
            AblationVariantSpec("A3", "A3_certified_full", "Full DualBridge under certified=True guarantee tier", {}, certified=True),
            AblationVariantSpec("A3", "A3_no_dual_bridge", "Disable Stage B2 DualBridge escape & lower bound", {"use_dual_bridge": False}),
            AblationVariantSpec("A3", "A3_no_bipartite_pam", "Disable Bipartite (W, X) PAM", {"use_bipartite_pam": False}),
            AblationVariantSpec("A3", "A3_no_boosted_seeding", "Disable boosted multi-trial D1 seeding", {"use_boosted_seeding": False}),
        ],
        "A4": [
            AblationVariantSpec("A4", "A4_full", "Full Stage C snapping (default top_r) + L_inf B&B", {}, is_full_ref=True),
            AblationVariantSpec("A4", "A4_no_snapping", "Disable Stage C geometric snapping", {"use_snapping": False}),
            AblationVariantSpec("A4", "A4_snap_top_r_1", "Stage C snapping with top_r=1", {"snap_top_r": 1}),
            AblationVariantSpec("A4", "A4_snap_top_r_16", "Stage C snapping with top_r=16", {"snap_top_r": 16}),
            AblationVariantSpec("A4", "A4_no_linf_bnb", "Disable L_inf Chebyshev branch-and-bound in snapping", {"use_linf_bnb": False}),
        ],
        "A5": [
            AblationVariantSpec("A5", "A5_full", "Full SplitMerge-HighK + 2-swap trap escape", {}, is_full_ref=True),
            AblationVariantSpec("A5", "A5_no_high_k", "Disable Regime 3 SplitMerge-HighK dispatch", {"use_high_k_regime": False}),
            AblationVariantSpec("A5", "A5_no_knn_swap", "Disable k_nn local medoid swap", {"use_high_k_knn_swap": False}),
            AblationVariantSpec("A5", "A5_no_teleport", "Disable SplitMerge teleportation", {"use_high_k_teleport": False}),
            AblationVariantSpec("A5", "A5_no_trap_escape", "Disable 2-medoid trap escape", {"use_trap_escape": False}),
        ],
        "A6": [
            AblationVariantSpec("A6", "A6_auto", "CPU precision_mode='auto' (Higham centered + sparse f64 repair)", {"precision_mode": "auto"}, device="cpu", is_full_ref=True),
            AblationVariantSpec("A6", "A6_f64", "CPU precision_mode='f64' (pure double)", {"precision_mode": "f64"}, device="cpu"),
            AblationVariantSpec("A6", "A6_f32_centered", "CPU precision_mode='f32_centered'", {"precision_mode": "f32_centered"}, device="cpu"),
            AblationVariantSpec("A6", "A6_f32_uncentered", "CPU precision_mode='f32_uncentered' (no centering)", {"precision_mode": "f32_uncentered"}, device="cpu"),
        ],
    }

    if include_cuda:
        from fastmedoid import cuda_backend_available

        if cuda_backend_available():
            variants["A6"].extend(
                [
                    AblationVariantSpec("A6", "A6_cuda_auto", "CUDA precision_mode='auto'", {"precision_mode": "auto"}, device="cuda"),
                    AblationVariantSpec("A6", "A6_cuda_f64", "CUDA precision_mode='f64'", {"precision_mode": "f64"}, device="cuda"),
                    AblationVariantSpec("A6", "A6_cuda_f32_centered", "CUDA precision_mode='f32_centered'", {"precision_mode": "f32_centered"}, device="cuda"),
                    AblationVariantSpec("A6", "A6_cuda_f32_uncentered", "CUDA precision_mode='f32_uncentered'", {"precision_mode": "f32_uncentered"}, device="cuda"),
                ]
            )

    return workloads, variants


def _fit_loglog_ols(xs: list[float], ys: list[float]) -> tuple[Optional[float], Optional[float]]:
    """Compute OLS log-log slope alpha (y ~ x^alpha) and R^2."""
    pts = [(math.log(float(x)), math.log(float(y))) for x, y in zip(xs, ys) if x > 0.0 and y > 0.0]
    if len(pts) < 2:
        return None, None
    lx = [p[0] for p in pts]
    ly = [p[1] for p in pts]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    sxx = sum((xi - mx) ** 2 for xi in lx)
    if sxx <= 1e-18:
        return None, None
    sxy = sum((xi - mx) * (yi - my) for xi, yi in zip(lx, ly))
    slope = sxy / sxx
    syy = sum((yi - my) ** 2 for yi in ly)
    if syy <= 1e-18:
        r2 = 1.0
    else:
        ss_res = sum((yi - (my + slope * (xi - mx))) ** 2 for xi, yi in zip(lx, ly))
        r2 = max(0.0, 1.0 - ss_res / syy)
    return float(slope), float(r2)


def run_scaling_ablation_study(
    quick: bool = False,
    repeats: int = 1,
    seed: int = 42,
    include_cuda: bool = True,
) -> list[dict[str, Any]]:
    """Measure empirical log-log scaling exponents across n (up to 1M), k (up to 5000), and d (up to 1024)."""
    from fastmedoid import AblationConfig, FastMedoid, RegimeConfig, cuda_backend_available

    has_cuda = bool(include_cuda and cuda_backend_available())
    if has_cuda:
        import torch

    tracks: list[dict[str, Any]] = []
    if quick:
        tracks.append(
            {
                "track": "n_scaling_trishell",
                "theorem_ref": "Theorem 3 (TriShell)",
                "vary_axis": "n",
                "points": [(2_000, 20, 16), (4_000, 20, 16), (8_000, 20, 16)],
                "metric": "euclidean",
                "devices": ["cpu"],
                "regime_overrides": {"trishell_min_n": 500, "regime1_max_n": 30_000},
            }
        )
        tracks.append(
            {
                "track": "n_scaling_regime2",
                "theorem_ref": "Theorems 6 & H1-H4 (DualBridge + CV-Bandit++)",
                "vary_axis": "n",
                "points": [(2_000, 20, 64), (5_000, 20, 64), (10_000, 20, 64), (25_000, 20, 64)],
                "metric": "euclidean",
                "devices": ["cpu", "cuda"] if has_cuda else ["cpu"],
                "regime_overrides": {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000},
            }
        )
        tracks.append(
            {
                "track": "k_scaling_high_k",
                "theorem_ref": "Theorem 16 (SplitMerge-HighK)",
                "vary_axis": "k",
                "points": [(3_000, 60, 16), (3_000, 120, 16), (3_000, 250, 16), (3_000, 500, 16)],
                "metric": "euclidean",
                "devices": ["cpu"],
                "regime_overrides": {},
            }
        )
        tracks.append(
            {
                "track": "d_scaling_high_d",
                "theorem_ref": "Theorems 14 & H5 (Higham GEMM & GPU Crossover)",
                "vary_axis": "d",
                "points": [(2_000, 20, 16), (2_000, 20, 64), (2_000, 20, 128), (2_000, 20, 256)],
                "metric": "euclidean",
                "devices": ["cpu", "cuda"] if has_cuda else ["cpu"],
                "regime_overrides": {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000},
            }
        )
    else:
        tracks.append(
            {
                "track": "n_scaling_trishell",
                "theorem_ref": "Theorem 3 (TriShell)",
                "vary_axis": "n",
                "points": [(5_000, 20, 16), (10_000, 20, 16), (15_000, 20, 16), (25_000, 20, 16)],
                "metric": "euclidean",
                "devices": ["cpu"],
                "regime_overrides": {"trishell_min_n": 1000, "regime1_max_n": 30_000},
            }
        )
        tracks.append(
            {
                "track": "n_scaling_regime2",
                "theorem_ref": "Theorems 6 & H1-H4 (DualBridge + CV-Bandit++)",
                "vary_axis": "n",
                "points": [
                    (10_000, 20, 64),
                    (25_000, 20, 64),
                    (100_000, 20, 64),
                    (250_000, 20, 64),
                    (500_000, 20, 64),
                    (1_000_000, 20, 64),
                ],
                "metric": "euclidean",
                "devices": ["cpu", "cuda"] if has_cuda else ["cpu"],
                "regime_overrides": {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000},
            }
        )
        tracks.append(
            {
                "track": "k_scaling_high_k",
                "theorem_ref": "Theorem 16 (SplitMerge-HighK)",
                "vary_axis": "k",
                "points": [(25_000, 250, 16), (25_000, 500, 16), (25_000, 1_000, 16), (25_000, 2_000, 16), (25_000, 5_000, 16)],
                "metric": "euclidean",
                "devices": ["cpu"],
                "regime_overrides": {},
            }
        )
        tracks.append(
            {
                "track": "d_scaling_high_d",
                "theorem_ref": "Theorems 14 & H5 (Higham GEMM & GPU Crossover)",
                "vary_axis": "d",
                "points": [(25_000, 20, 16), (25_000, 20, 64), (25_000, 20, 128), (25_000, 20, 256), (25_000, 20, 512), (25_000, 20, 1024)],
                "metric": "euclidean",
                "devices": ["cpu", "cuda"] if has_cuda else ["cpu"],
                "regime_overrides": {"regime1_max_n": 1000, "regime1_high_d_max_n": 1000},
            }
        )

    scaling_records: list[dict[str, Any]] = []
    n_rep = max(1, int(repeats))

    for tr in tracks:
        track_name = tr["track"]
        theorem_ref = tr["theorem_ref"]
        vary_axis = tr["vary_axis"]
        metric = tr["metric"]
        cfg = RegimeConfig(**tr["regime_overrides"])
        abl = AblationConfig()

        for device in tr["devices"]:
            backend = "cuda" if device == "cuda" else "rust"
            series_rows: list[dict[str, Any]] = []
            xs_ok: list[float] = []
            ts_ok: list[float] = []
            es_ok: list[float] = []

            for n_pts, k_val, d_val in tr["points"]:
                x_val = n_pts if vary_axis == "n" else (k_val if vary_axis == "k" else d_val)
                arr_dtype = "float32" if n_pts >= 250_000 else "float64"
                avail_ram = psutil.virtual_memory().available
                est_bytes = int(n_pts) * int(d_val) * (4 if arr_dtype == "float32" else 8)
                if est_bytes * 4 > avail_ram:
                    series_rows.append(
                        {
                            "track": track_name,
                            "theorem_ref": theorem_ref,
                            "vary_axis": vary_axis,
                            "x_value": int(x_val),
                            "n": int(n_pts),
                            "k": int(k_val),
                            "d": int(d_val),
                            "metric": metric,
                            "device": device,
                            "dtype": arr_dtype,
                            "repeats": n_rep,
                            "mean_time_s": None,
                            "std_time_s": None,
                            "mean_evals": None,
                            "mean_td": None,
                            "regime_used": "",
                            "fitted_alpha_time": None,
                            "fitted_alpha_evals": None,
                            "r2_time": None,
                            "status": "skipped_oom_guard",
                        }
                    )
                    continue

                times: list[float] = []
                evals: list[int] = []
                tds: list[float] = []
                regime_used = ""
                status = "ok"

                for r_idx in range(n_rep):
                    run_seed = int(seed) + r_idx
                    X = _generate_ablation_data(
                        "gaussian_blobs", n_pts, k_val, d_val, metric, run_seed, dtype=arr_dtype
                    )
                    est = FastMedoid(
                        n_clusters=k_val,
                        metric=metric,
                        device=device,
                        backend=backend,
                        config=cfg,
                        ablation=abl,
                        random_state=run_seed,
                    )
                    if device == "cuda" and torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    est.fit(X)
                    if device == "cuda" and torch.cuda.is_available():
                        torch.cuda.synchronize()
                    dt = time.perf_counter() - t0

                    res = est.result_
                    meds = np.asarray(res.medoid_indices, dtype=np.int64)
                    if not _validate_medoids(meds, n_pts, k_val):
                        status = "invalid_medoids"
                        break
                    oracle_td = chunked_oracle_total_deviation(
                        X, meds, metric=metric, chunk_size=4096
                    )
                    times.append(float(dt))
                    evals.append(int(res.n_distance_evals))
                    tds.append(float(oracle_td))
                    regime_used = str(res.regime_used)

                if status == "ok" and times:
                    mean_t = float(np.mean(times))
                    std_t = float(np.std(times, ddof=0))
                    mean_e = float(np.mean(evals))
                    mean_td = float(np.mean(tds))
                    xs_ok.append(float(x_val))
                    ts_ok.append(mean_t)
                    es_ok.append(mean_e)
                else:
                    mean_t = std_t = mean_e = mean_td = None

                series_rows.append(
                    {
                        "track": track_name,
                        "theorem_ref": theorem_ref,
                        "vary_axis": vary_axis,
                        "x_value": int(x_val),
                        "n": int(n_pts),
                        "k": int(k_val),
                        "d": int(d_val),
                        "metric": metric,
                        "device": device,
                        "dtype": arr_dtype,
                        "repeats": n_rep,
                        "mean_time_s": mean_t,
                        "std_time_s": std_t,
                        "mean_evals": mean_e,
                        "mean_td": mean_td,
                        "regime_used": regime_used,
                        "fitted_alpha_time": None,
                        "fitted_alpha_evals": None,
                        "r2_time": None,
                        "status": status,
                    }
                )

            alpha_t, r2_t = _fit_loglog_ols(xs_ok, ts_ok)
            alpha_e, _ = _fit_loglog_ols(xs_ok, es_ok)
            for row in series_rows:
                row["fitted_alpha_time"] = alpha_t
                row["fitted_alpha_evals"] = alpha_e
                row["r2_time"] = r2_t
            scaling_records.extend(series_rows)

    return scaling_records


def _write_csv(path: Path, rows: list[dict[str, Any]], exclude_keys: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = [k for k in rows[0].keys() if k not in exclude_keys]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            flat = {k: r.get(k) for k in fieldnames}
            writer.writerow(flat)


def run_ablations(
    quick: bool = False,
    repeats: int = 3,
    seed: int = 42,
    threads: int = 8,
    include_cuda: bool = True,
    include_scaling: bool = False,
    output_json: Optional[str] = None,
    output_csv: Optional[str] = None,
) -> dict[str, Any]:
    """Run the 4-pillar + certified + Higham precision ablation suite (A1-A6)."""
    _set_thread_env(threads)

    from fastmedoid import AblationConfig, RegimeConfig, cuda_backend_available, get_backend_info
    from fastmedoid import FastMedoid

    n_rep = max(1, int(repeats))
    has_cuda = bool(include_cuda and cuda_backend_available())
    if has_cuda:
        import torch
    else:
        torch = None  # type: ignore[assignment]

    _warmup_fastmedoid(include_cuda=has_cuda, seed=seed)

    workloads, variant_map = _build_ablation_matrix(quick=bool(quick), include_cuda=has_cuda)
    records: list[dict[str, Any]] = []

    for wl in workloads:
        wl_variants = list(variant_map[wl.ablation_id])
        if wl.ablation_id == "A5" and wl.dataset_tag == "arya_1swap_trap":
            wl_variants = [
                v for v in wl_variants if v.variant in ("A5_full", "A5_no_trap_escape")
            ]
        elif wl.ablation_id == "A3" and wl.n >= 20_000:
            # At n >= 20k with eps=0.05, m_cert > n forces O(n^2) full-X DualBridge;
            # certified=True is evaluated on the 5k-scale gaussian_blobs and bimodal_70_30_outliers workloads.
            wl_variants = [
                v for v in wl_variants if v.variant != "A3_certified_full"
            ]

        # Pre-generate per-repeat datasets so every variant sees identical data for each repeat
        repeat_datasets = [
            _generate_ablation_data(
                wl.dataset_tag,
                wl.n,
                wl.k,
                wl.d,
                wl.metric,
                int(seed) + r_idx,
                dtype=wl.dtype,
            )
            for r_idx in range(n_rep)
        ]

        group_records: list[dict[str, Any]] = []
        ref_mean_td: Optional[float] = None
        ref_mean_time: Optional[float] = None

        for var in wl_variants:
            precision_mode = str(var.ablation_kwargs.get("precision_mode", "auto"))
            abl = AblationConfig(**var.ablation_kwargs)
            cfg, cfg_notes = _build_regime_config(
                wl.regime_overrides, certified=var.certified, precision_mode=precision_mode
            )

            tds: list[float] = []
            times_s: list[float] = []
            evals: list[int] = []
            oracle_diffs: list[float] = []
            seeds_used: list[int] = []
            regimes_seen: list[str] = []
            last_diag_info: dict[str, Any] = {}
            all_notes: list[str] = list(cfg_notes)
            status = "ok"

            for r_idx in range(n_rep):
                run_seed = int(seed) + r_idx
                X = repeat_datasets[r_idx]
                est_notes: list[str] = []
                est = _build_estimator(
                    k=wl.k,
                    metric=wl.metric,
                    device=var.device,
                    seed=run_seed,
                    cfg=cfg,
                    abl=abl,
                    certified=var.certified,
                    precision_mode=precision_mode,
                    notes=est_notes,
                )
                for n_str in est_notes:
                    if n_str not in all_notes:
                        all_notes.append(n_str)

                if var.device == "cuda" and torch is not None and torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                est.fit(X)
                if var.device == "cuda" and torch is not None and torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0

                res = est.result_
                meds = np.asarray(res.medoid_indices, dtype=np.int64)
                if not _validate_medoids(meds, X.shape[0], wl.k):
                    status = "invalid_medoids"
                    break

                oracle_td = chunked_oracle_total_deviation(
                    X, meds, metric=wl.metric, chunk_size=4096
                )
                reported_td = float(res.total_deviation)
                oracle_diff = abs(reported_td - oracle_td)

                tds.append(float(oracle_td))
                times_s.append(float(dt))
                evals.append(int(res.n_distance_evals))
                oracle_diffs.append(float(oracle_diff))
                seeds_used.append(run_seed)
                regimes_seen.append(str(res.regime_used))

                last_diag_info = _extract_diagnostics(
                    dict(res.diagnostics or {}),
                    oracle_td=oracle_td,
                    certified_requested=var.certified,
                    regime_used=str(res.regime_used),
                )

            if status == "ok" and tds:
                mean_td = float(np.mean(tds))
                std_td = float(np.std(tds, ddof=0))
                median_td = float(np.median(tds))
                mean_time = float(np.mean(times_s))
                std_time = float(np.std(times_s, ddof=0))
                median_time = float(np.median(times_s))
                mean_evals = float(np.mean(evals))
                max_oracle_diff = float(np.max(oracle_diffs))
            else:
                mean_td = std_td = median_td = None  # type: ignore[assignment]
                mean_time = std_time = median_time = None  # type: ignore[assignment]
                mean_evals = max_oracle_diff = None  # type: ignore[assignment]

            if var.is_full_ref and status == "ok":
                ref_mean_td = mean_td
                ref_mean_time = mean_time

            rec = {
                "ablation_id": wl.ablation_id,
                "variant": var.variant,
                "pillar": wl.pillar,
                "description": var.description,
                "dataset_tag": wl.dataset_tag,
                "n": int(wl.n),
                "k": int(wl.k),
                "d": int(wl.d),
                "metric": wl.metric,
                "device": var.device,
                "certified": bool(var.certified),
                "precision_mode": precision_mode,
                "repeats": n_rep,
                "mean_td": mean_td,
                "std_td": std_td,
                "median_td": median_td,
                "mean_time_s": mean_time,
                "std_time_s": std_time,
                "median_time_s": median_time,
                "mean_evals": mean_evals,
                "delta_td_pct_vs_full": 0.0 if var.is_full_ref else None,
                "speedup_vs_full": 1.0 if var.is_full_ref else None,
                "dual_lower_bound": last_diag_info.get("dual_lower_bound"),
                "duality_gap": last_diag_info.get("duality_gap"),
                "guarantee_tier": last_diag_info.get("guarantee_tier", ""),
                "is_certified_coreset": last_diag_info.get("is_certified_coreset"),
                "coreset_size": last_diag_info.get("coreset_size"),
                "coreset_sample_bound_m": last_diag_info.get("coreset_sample_bound_m"),
                "bipartite_full_x_executed": last_diag_info.get("bipartite_full_x_executed"),
                "dual_full_x_executed": last_diag_info.get("dual_full_x_executed"),
                "certificate_pool": last_diag_info.get("certificate_pool"),
                "regime_used": regimes_seen[-1] if regimes_seen else "",
                "reported_vs_oracle_diff": max_oracle_diff,
                "status": status,
                "note": "; ".join(all_notes),
                "seed_stats": {
                    "seeds": seeds_used,
                    "tds": tds,
                    "times_s": times_s,
                    "evals": evals,
                },
            }
            group_records.append(rec)

        for rec in group_records:
            if rec["status"] == "ok" and ref_mean_td is not None and ref_mean_time is not None:
                rec["delta_td_pct_vs_full"] = float(
                    100.0 * (rec["mean_td"] - ref_mean_td) / max(abs(ref_mean_td), 1e-12)
                )
                rec["speedup_vs_full"] = float(
                    ref_mean_time / max(float(rec["mean_time_s"]), 1e-12)
                )
        records.extend(group_records)

    scaling_records: list[dict[str, Any]] = []
    if include_scaling:
        scaling_records = run_scaling_ablation_study(
            quick=bool(quick),
            repeats=max(1, min(n_rep, 2) if quick else n_rep),
            seed=seed,
            include_cuda=has_cuda,
        )

    # Summarize per-ablation findings
    by_aid: dict[str, dict[str, Any]] = {}
    for aid in ("A1", "A2", "A3", "A4", "A5", "A6"):
        sub = [r for r in records if r["ablation_id"] == aid]
        ok_sub = [r for r in sub if r["status"] == "ok"]
        deltas = [r["delta_td_pct_vs_full"] for r in ok_sub if r["delta_td_pct_vs_full"] is not None]
        speedups = [r["speedup_vs_full"] for r in ok_sub if r["speedup_vs_full"] is not None]
        by_aid[aid] = {
            "total_runs": len(sub),
            "ok_runs": len(ok_sub),
            "variants": sorted({str(r["variant"]) for r in sub}),
            "max_delta_td_pct_vs_full": float(max(deltas)) if deltas else None,
            "min_delta_td_pct_vs_full": float(min(deltas)) if deltas else None,
            "max_speedup_vs_full": float(max(speedups)) if speedups else None,
            "min_speedup_vs_full": float(min(speedups)) if speedups else None,
        }

    scaling_slopes: list[dict[str, Any]] = []
    seen_slope_keys: set[tuple[str, str]] = set()
    for sr in scaling_records:
        key = (str(sr["track"]), str(sr["device"]))
        if key not in seen_slope_keys:
            seen_slope_keys.add(key)
            scaling_slopes.append(
                {
                    "track": sr["track"],
                    "theorem_ref": sr["theorem_ref"],
                    "vary_axis": sr["vary_axis"],
                    "device": sr["device"],
                    "fitted_alpha_time": sr["fitted_alpha_time"],
                    "fitted_alpha_evals": sr["fitted_alpha_evals"],
                    "r2_time": sr["r2_time"],
                }
            )

    init_params = inspect.signature(FastMedoid.__init__).parameters
    cfg_fields = {f.name for f in dc_fields(RegimeConfig)}
    payload: dict[str, Any] = {
        "config": {
            "engine": "fastmedoid",
            "quick": bool(quick),
            "repeats": n_rep,
            "seed": int(seed),
            "threads": int(threads),
            "include_cuda": bool(has_cuda),
            "include_scaling": bool(include_scaling),
            "certified_supported": bool("certified" in init_params and "certified" in cfg_fields),
            "backend_info": get_backend_info(),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "records": records,
        "summary": {
            "total_records": len(records),
            "ok_records": sum(1 for r in records if r["status"] == "ok"),
            "ablation_ids_covered": sorted({str(r["ablation_id"]) for r in records}),
            "by_ablation": by_aid,
            "scaling_slopes": scaling_slopes,
        },
    }
    if include_scaling:
        payload["scaling_records"] = scaling_records

    payload_clean = _json_safe(payload)

    if output_json is not None:
        out_j = Path(output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(
            _dumps_strict_json(payload_clean),
            encoding="utf-8",
        )
    if output_csv is not None:
        out_c = Path(output_csv)
        _write_csv(out_c, payload_clean["records"], exclude_keys={"seed_stats"})
        if include_scaling and scaling_records:
            scaling_csv = out_c.with_name(f"{out_c.stem}_scaling{out_c.suffix}")
            _write_csv(scaling_csv, payload_clean["scaling_records"], exclude_keys=set())

    return payload_clean


def _dumps_strict_json(obj: Any) -> str:
    import json

    return json.dumps(obj, indent=2, allow_nan=False)


run_ablation_suite = run_ablations


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FastMedoid 4-pillar + certified + Higham precision ablations (A1-A6)."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast smoke-scale workloads across all A1-A6 pillars.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of random seeds per ablation configuration (default: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed (default: 42).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="Rayon / OpenMP thread count (default: 8).",
    )
    parser.add_argument(
        "--no-cuda",
        action="store_true",
        help="Disable CUDA variants in A6 and scaling tracks.",
    )
    parser.add_argument(
        "--include-scaling",
        action="store_true",
        help="Include empirical log-log scaling study across n, k, and d.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Path to write JSON output.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Path to write CSV output.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write results_ablations.json and results_ablations.csv.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Alias for --output-json.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    _set_thread_env(args.threads)

    out_json = args.output_json or args.output
    out_csv = args.output_csv

    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
        if out_json is None:
            out_json = str(out_dir / "results_ablations.json")
        if out_csv is None:
            out_csv = str(out_dir / "results_ablations.csv")
    elif out_json is None and out_csv is None:
        default_dir = Path(__file__).resolve().parent
        out_json = str(default_dir / "results_ablations.json")
        out_csv = str(default_dir / "results_ablations.csv")

    payload = run_ablations(
        quick=bool(args.quick),
        repeats=int(args.repeats),
        seed=int(args.seed),
        threads=int(args.threads),
        include_cuda=not bool(args.no_cuda),
        include_scaling=bool(args.include_scaling),
        output_json=out_json,
        output_csv=out_csv,
    )
    summary = payload["summary"]
    print(
        f"FastMedoid ablations complete: {summary['ok_records']}/{summary['total_records']} OK "
        f"across {summary['ablation_ids_covered']} (json={out_json}, csv={out_csv})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
