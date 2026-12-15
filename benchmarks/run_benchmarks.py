# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Multi-regime CLI and programmatic benchmark runner for FastMedoid (`fastmedoid` / `fast_kmedoids`).

Measures ground-truth chunked float64 direct-difference `total_deviation`,
relative optimality gaps (including HiGHS ILP global OPT_k and dual bounds),
End-to-End (`D_build + solve`) and Solver-Only (`solve`) wall-clock runtime,
peak CPU RSS / GPU memory, and medoid validity across:
- 4-Tier Baseline Portfolio (`FastMedoid`, Academic SOTA, Industry/Production, Classical/Oracles)
- Preserved synthetic suites (`standard`, `hard`, `large`, `all`)
- 7-domain real-world datasets (`realworld`), empirical log-log scaling (`scaling`),
  1M-scale stress track (`1m`), and full publication suite (`publication`)
- Optional isolated subprocess execution (`--isolated`) with hard timeouts (`TIMEOUT`),
  pre-flight & live `psutil` RSS memory guards (`OOM_GUARD`), and `8T`/`1T` thread pinning.
"""

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Optional

import numpy as np
import psutil
from scipy.spatial.distance import cdist

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_sibling_module(mod_name: str, file_path: Path) -> Any:
    """Load sibling module by exact path (avoids site-packages `benchmarks` shadowing)."""
    existing = sys.modules.get(mod_name)
    if existing is not None and getattr(existing, "__file__", None) == str(file_path):
        return existing
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load sibling module {mod_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


baselines_extra = _load_sibling_module("baselines_extra", _THIS_DIR / "baselines_extra.py")
_REALWORLD_DATASETS_CACHE: Any = None


def _get_realworld_datasets() -> Any:
    global _REALWORLD_DATASETS_CACHE
    if _REALWORLD_DATASETS_CACHE is None:
        _REALWORLD_DATASETS_CACHE = _load_sibling_module(
            "realworld_datasets", _THIS_DIR / "realworld_datasets.py"
        )
    return _REALWORLD_DATASETS_CACHE


LEGACY_AVAILABLE_METHODS: tuple[str, ...] = (
    "geobandit_cpu",
    "geobandit_cuda",
    "classic_pam",
    "fast_pam1",
    "faster_pam",
    "park_jun",
    "clara",
    "clarans",
    "bandit_pam",
    "highs_ilp",
    "kmedoids_fasterpam",
    "kmedoids_fastpam1",
    "kmedoids_pam",
    "pyclustering_pam",
)

AVAILABLE_METHODS: tuple[str, ...] = (
    # Tier 1: FastMedoid Family
    "fastmedoid_cpu",
    "fastmedoid_cuda",
    "fastmedoid_certified",
    "fastmedoid_v2_python",
    "geobandit_cpu",
    "geobandit_cuda",
    # Tier 2: Recent Academic SOTA (2020-2025/2026)
    "kmedoids_fasterpam_random",
    "kmedoids_fasterpam_build",
    "kmedoids_fastpam1",
    "kmedoids_pam",
    "kmedoids_fasterclara",
    "onebatch",
    "bandit_pam_ref",
    "bandit_pam_pp_ref",
    "coreset_fasterpam",
    "banditpam",
    "banditpam_pp",
    # Tier 3: Industry & Production Workhorses
    "faiss_kmeans_snap",
    "sklearn_kmeans_snap",
    "sklearn_minibatch_kmeans_snap",
    "kmeans_plus_snap",
    "sklearn_extra_kmedoids_pam",
    "sklearn_extra_kmedoids_alternate",
    "kmedoids_alternating",
    "park_jun",
    "pyclustering_pam",
    "pamae_ref",
    # Tier 4: Classical & Exact Oracles + Legacy Aliases
    "classic_pam",
    "fast_pam1",
    "faster_pam",
    "clara",
    "clarans",
    "highs_ilp",
    "kmedoids_fasterpam",
    "bandit_pam",
)

DENSE_O_N2_METHODS: set[str] = {
    "classic_pam",
    "fast_pam1",
    "faster_pam",
    "park_jun",
}

EXTERNAL_O_N2_METHODS: set[str] = {
    "kmedoids_fasterpam",
    "kmedoids_fasterpam_random",
    "kmedoids_fasterpam_build",
    "kmedoids_fastpam1",
    "kmedoids_pam",
    "kmedoids_alternating",
    "sklearn_extra_kmedoids_pam",
    "sklearn_extra_kmedoids_alternate",
    "pyclustering_pam",
}

EXTERNAL_NO_WEIGHTS_METHODS: set[str] = {
    "kmedoids_fasterpam",
    "kmedoids_fasterpam_random",
    "kmedoids_fasterpam_build",
    "kmedoids_fastpam1",
    "kmedoids_pam",
    "kmedoids_fasterclara",
    "kmedoids_alternating",
    "sklearn_extra_kmedoids_pam",
    "sklearn_extra_kmedoids_alternate",
    "pyclustering_pam",
}

KMEANS_METRIC_RESTRICTED_METHODS: set[str] = {
    "faiss_kmeans_snap",
    "sklearn_kmeans_snap",
    "sklearn_minibatch_kmeans_snap",
    "kmeans_plus_snap",
}

SUPPORTED_METRICS: tuple[str, ...] = (
    "euclidean",
    "sqeuclidean",
    "manhattan",
    "chebyshev",
    "cosine",
    "precomputed",
)

SUITE_CHOICES: tuple[str, ...] = (
    "standard",
    "hard",
    "large",
    "all",
    "realworld",
    "scaling",
    "1m",
    "1t",
    "publication",
)

REGIME_PRESETS: dict[str, list[tuple[str, int, int, int]]] = {
    "small": [("small", 500, 5, 16), ("small", 500, 20, 16)],
    "medium": [("medium", 5000, 5, 16), ("medium", 5000, 20, 16)],
    "high_k": [("high_k", 5000, 250, 16), ("high_k", 25000, 250, 16)],
    "large": [("large", 25000, 20, 16), ("large", 100000, 20, 16)],
}

DEFAULT_QUICK_METHODS: tuple[str, ...] = (
    "fastmedoid_cpu",
    "geobandit_cpu",
    "kmedoids_fasterpam_random",
    "onebatch",
    "kmeans_plus_snap",
    "fast_pam1",
    "faster_pam",
    "clara",
)

DEFAULT_1T_METHODS: tuple[str, ...] = (
    "fastmedoid_cpu",
    "fastmedoid_v2_python",
    "kmedoids_fasterpam_random",
    "onebatch",
    "bandit_pam_pp_ref",
    "faiss_kmeans_snap",
    "sklearn_kmeans_snap",
    "clara",
    "clarans",
)

DEFAULT_PUBLICATION_METHODS: tuple[str, ...] = (
    "fastmedoid_cpu",
    "fastmedoid_cuda",
    "fastmedoid_certified",
    "fastmedoid_v2_python",
    "kmedoids_fasterpam_random",
    "kmedoids_fasterpam_build",
    "kmedoids_fastpam1",
    "kmedoids_fasterclara",
    "onebatch",
    "bandit_pam_ref",
    "bandit_pam_pp_ref",
    "coreset_fasterpam",
    "faiss_kmeans_snap",
    "sklearn_kmeans_snap",
    "sklearn_minibatch_kmeans_snap",
    "kmeans_plus_snap",
    "sklearn_extra_kmedoids_pam",
    "sklearn_extra_kmedoids_alternate",
    "kmedoids_alternating",
    "pyclustering_pam",
    "pamae_ref",
    "classic_pam",
    "fast_pam1",
    "faster_pam",
    "clara",
    "clarans",
    "highs_ilp",
)


def _cosine_distance_block(A: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Scale-safe float64 cosine distance with deterministic zero-norm handling."""
    max_a = np.max(np.abs(A), axis=1)
    max_m = np.max(np.abs(M), axis=1)
    sa = A / np.where(max_a == 0.0, 1.0, max_a)[:, None]
    sm = M / np.where(max_m == 0.0, 1.0, max_m)[:, None]
    na = np.linalg.norm(sa, axis=1)
    nm = np.linalg.norm(sm, axis=1)
    za = (max_a == 0.0) | ((max_a <= 1e-10) & (max_a * na <= 1e-15))
    zm = (max_m == 0.0) | ((max_m <= 1e-10) & (max_m * nm <= 1e-15))
    ua = np.where(
        za[:, None], 0.0, sa / np.where(za[:, None] | (na[:, None] == 0.0), 1.0, na[:, None])
    )
    um = np.where(
        zm[:, None], 0.0, sm / np.where(zm[:, None] | (nm[:, None] == 0.0), 1.0, nm[:, None])
    )
    sim = np.clip(ua @ um.T, -1.0, 1.0)
    d = np.clip(1.0 - sim, 0.0, 2.0)
    any_z = za[:, None] | zm[None, :]
    both_z = za[:, None] & zm[None, :]
    return np.where(any_z, np.where(both_z, 0.0, 1.0), d)


def _compute_exact_distance_matrix(X: np.ndarray, metric: str) -> np.ndarray:
    """Compute exact float64 (n, n) distance matrix matching oracle semantics."""
    if metric == "precomputed":
        D = np.ascontiguousarray(X, dtype=np.float64)
        if D.ndim != 2 or D.shape[0] != D.shape[1]:
            raise ValueError(
                f"Precomputed metric requires a square (n, n) matrix, got shape {D.shape}"
            )
        return D
    X64 = np.asarray(X, dtype=np.float64)
    if metric == "euclidean":
        return np.asarray(cdist(X64, X64, metric="euclidean"), dtype=np.float64)
    if metric == "sqeuclidean":
        return np.asarray(cdist(X64, X64, metric="sqeuclidean"), dtype=np.float64)
    if metric == "manhattan":
        return np.asarray(cdist(X64, X64, metric="cityblock"), dtype=np.float64)
    if metric == "chebyshev":
        return np.asarray(cdist(X64, X64, metric="chebyshev"), dtype=np.float64)
    if metric == "cosine":
        return _cosine_distance_block(X64, X64)
    raise ValueError(f"Unsupported metric: {metric!r}")


def chunked_oracle_total_deviation(
    D_or_X: np.ndarray,
    medoid_indices: np.ndarray,
    metric: str = "euclidean",
    sample_weight: Optional[np.ndarray] = None,
    chunk_size: int = 4096,
) -> float:
    """Compute exact float64 direct-difference weighted total deviation without O(n^2) allocation."""
    meds = np.asarray(medoid_indices, dtype=np.int64)
    arr64 = np.asarray(D_or_X, dtype=np.float64)
    n = arr64.shape[0]
    w = (
        np.ones(n, dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64)
    )

    if metric == "precomputed":
        sub = arr64[:, meds]
        min_d = np.min(sub, axis=1)
        return float(np.sum(w * min_d))

    M = arr64[meds]
    total = 0.0

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        A = arr64[start:end]
        if metric == "euclidean":
            d = cdist(A, M, metric="euclidean")
        elif metric == "sqeuclidean":
            d = cdist(A, M, metric="sqeuclidean")
        elif metric == "manhattan":
            d = cdist(A, M, metric="cityblock")
        elif metric == "chebyshev":
            d = cdist(A, M, metric="chebyshev")
        elif metric == "cosine":
            d = _cosine_distance_block(A, M)
        else:
            raise ValueError(f"Unsupported metric: {metric!r}")

        total += float(np.sum(w[start:end] * np.min(d, axis=1)))
    return total


def generate_benchmark_data(
    n: int, k: int, d: int, metric: str, seed: int
) -> np.ndarray:
    """Generate deterministic clustered Gaussian workload data."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 8.0, size=(k, d))
    labels = np.arange(n) % k
    rng.shuffle(labels)
    dtype = np.float32 if n > 100_000 else np.float64
    X = (centers[labels] + rng.normal(0.0, 0.6, size=(n, d))).astype(dtype)
    if metric == "cosine":
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X = (X / np.where(norms == 0.0, 1.0, norms)).astype(dtype)
    return np.ascontiguousarray(X, dtype=dtype)


def generate_hard_workload(
    dataset_tag: str,
    n: int,
    k: int,
    d: int,
    metric: str,
    seed: int,
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[bool]]:
    """Generate deterministic hard/non-Gaussian/weighted/asymmetric benchmark workloads."""
    rng = np.random.default_rng(seed)

    if dataset_tag == "gaussian_blobs":
        X = generate_benchmark_data(n=n, k=k, d=d, metric=metric, seed=seed)
        return X, None, None

    if dataset_tag == "outlier_01pct":
        n_out = max(1, int(round(0.001 * n)))
        n_main = n - n_out
        n_clusters = max(1, k - 1)
        centers = rng.normal(0.0, 8.0, size=(n_clusters, d))
        labels = np.arange(n_main) % n_clusters
        rng.shuffle(labels)
        X_main = centers[labels] + rng.normal(0.0, 0.5, size=(n_main, d))
        out_center = np.zeros(d, dtype=np.float64)
        out_center[0] = 1e4
        X_out = out_center + rng.normal(0.0, 0.1, size=(n_out, d))
        X = np.vstack([X_main, X_out])
        perm = rng.permutation(n)
        return X[perm].astype(np.float64), None, None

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
        return X[perm].astype(np.float64), None, None

    if dataset_tag == "symmetric_ring_manifold":
        if d == 2:
            angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
            X = np.empty((n, 2), dtype=np.float64)
            X[:, 0] = 10.0 * np.cos(angles)
            X[:, 1] = 10.0 * np.sin(angles)
            X += rng.normal(0.0, 1e-5, size=X.shape)
        else:
            u = rng.uniform(0.0, 2.0 * np.pi, size=n)
            v = rng.uniform(0.0, 2.0 * np.pi, size=n)
            R_maj, r_min = 10.0, 2.0
            X = np.zeros((n, d), dtype=np.float64)
            X[:, 0] = (R_maj + r_min * np.cos(v)) * np.cos(u)
            X[:, 1] = (R_maj + r_min * np.cos(v)) * np.sin(u)
            X[:, 2] = r_min * np.sin(v)
            X += rng.normal(0.0, 1e-5, size=X.shape)
        return X.astype(np.float64), None, None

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
        block_sizes = [n // n_blocks + (1 if i < (n % n_blocks) else 0) for i in range(n_blocks)]
        blocks = []
        for g, b_n in enumerate(block_sizes):
            counts = np.floor(gadget_probs * b_n).astype(np.int64)
            rem = b_n - int(np.sum(counts))
            if rem > 0:
                order = np.argsort(-(gadget_probs * b_n - counts))
                for idx_r in order[:rem]:
                    counts[idx_r] += 1
            parts = []
            shift = np.zeros(max(2, d), dtype=np.float64)
            shift[0] = g * 1000.0
            for pt, cnt in zip(gadget_pts, counts):
                if cnt <= 0:
                    continue
                row_base = np.zeros(max(2, d), dtype=np.float64)
                row_base[:2] = pt
                row_base += shift
                parts.append(row_base + rng.normal(0.0, 1e-4, size=(int(cnt), max(2, d))))
            blocks.append(np.vstack(parts))
        X = np.vstack(blocks)[:, : max(2, d)]
        perm = rng.permutation(X.shape[0])
        return X[perm].astype(np.float64), None, None

    if dataset_tag == "pareto_heavy_weights":
        X = generate_benchmark_data(n=n, k=k, d=d, metric=metric, seed=seed)
        w = (rng.pareto(1.8, size=n) + 1.0).astype(np.float64)
        return X, w, None

    if dataset_tag == "high_d_128_1024":
        X = generate_benchmark_data(n=n, k=k, d=d, metric=metric, seed=seed)
        return X, None, None

    if dataset_tag == "asymmetric_precomputed":
        D = rng.uniform(1.0, 10.0, size=(n, n))
        upper_mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        D[upper_mask] *= 3.5
        np.fill_diagonal(D, 0.0)
        return D.astype(np.float64), None, False

    raise ValueError(f"Unknown dataset_tag: {dataset_tag!r}")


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
    return len(np.unique(arr)) == k


def _oom_guard_cap_bytes(avail_ram: Optional[int] = None) -> int:
    avail = int(psutil.virtual_memory().available) if avail_ram is None else int(avail_ram)
    return min(8 * (1024**3), int(0.70 * avail))


def _live_rss_limit_bytes() -> int:
    total = int(psutil.virtual_memory().total)
    return min(16 * (1024**3), int(0.80 * total))


def _infer_guarantee_tier(
    method: str,
    regime_used: str,
    diagnostics: Optional[dict[str, Any]] = None,
) -> str:
    if diagnostics and diagnostics.get("guarantee_tier"):
        return str(diagnostics["guarantee_tier"])
    if method == "highs_ilp":
        return "global_ilp_exact"
    if method in (
        "classic_pam",
        "fast_pam1",
        "faster_pam",
        "kmedoids_pam",
        "kmedoids_fastpam1",
        "kmedoids_fasterpam",
        "kmedoids_fasterpam_random",
        "kmedoids_fasterpam_build",
        "sklearn_extra_kmedoids_pam",
        "pyclustering_pam",
    ):
        return "exact_local_pam"
    if method in (
        "fastmedoid_cpu",
        "fastmedoid_cuda",
        "fastmedoid_certified",
        "fastmedoid_v2_python",
        "geobandit_cpu",
        "geobandit_cuda",
    ):
        reg = regime_used.lower()
        if "regime0" in reg or "regime1" in reg:
            return "exact_pam"
        if "regime3" in reg or "high_k" in reg:
            return "high_k_split_merge"
        if method == "fastmedoid_certified":
            return "certified_coreset_dual"
        if "regime2" in reg or "dualbridge" in reg or "coreset" in reg:
            return "bounded_budget_auto"
        return "auto"
    if method == "coreset_fasterpam":
        return "coreset_pam"
    if method in (
        "onebatch",
        "bandit_pam",
        "bandit_pam_ref",
        "bandit_pam_pp_ref",
        "clara",
        "clarans",
        "kmedoids_fasterclara",
        "pamae_ref",
    ):
        return "sublinear_heuristic"
    return "heuristic_snap_or_alt"


def _is_reference_method(method: str) -> bool:
    if method in baselines_extra.BASELINE_REGISTRY:
        return bool(baselines_extra.BASELINE_REGISTRY[method].get("is_reference", False))
    return method.endswith("_ref")


def _check_preflight_status(
    method: str,
    n: int,
    k: int,
    metric: str,
    max_dense_n: int,
    max_ilp_n: int,
    is_weighted: bool,
) -> Optional[str]:
    """Return a skip/guard status string if pre-flight checks reject this run, else None."""
    if k <= 0 or k > n:
        return "skipped_k_ge_n"

    if is_weighted and method in EXTERNAL_NO_WEIGHTS_METHODS:
        return "skipped_weights_unsupported"

    if method in KMEANS_METRIC_RESTRICTED_METHODS and metric not in baselines_extra.KMEANS_SUPPORTED_METRICS:
        return "skipped_metric_unsupported"

    if method == "coreset_fasterpam" and metric == "precomputed":
        return "skipped_metric_unsupported"

    if method in DENSE_O_N2_METHODS or method in EXTERNAL_O_N2_METHODS:
        bytes_needed = 8 * n * n
        if n > max_dense_n or bytes_needed > _oom_guard_cap_bytes():
            return "skipped_o_n2_memory_cap"
        if method == "pyclustering_pam" and n > min(max_dense_n, 2000):
            return "skipped_o_n2_memory_cap"

    if method == "highs_ilp" and n > max_ilp_n:
        return "skipped_ilp_n_cap"

    if method in ("geobandit_cuda", "fastmedoid_cuda"):
        import torch

        has_cuda = bool(torch.cuda.is_available())
        if method == "fastmedoid_cuda":
            try:
                from fastmedoid import cuda_backend_available

                has_cuda = bool(cuda_backend_available())
            except ImportError:
                pass
        if not has_cuda:
            return "skipped_cuda_unavailable"

    # Explicit optional-dependency checks (must run in-process for monkeypatch tests)
    if method in (
        "kmedoids_fasterpam",
        "kmedoids_fasterpam_random",
        "kmedoids_fasterpam_build",
        "kmedoids_fastpam1",
        "kmedoids_pam",
        "kmedoids_fasterclara",
        "kmedoids_alternating",
        "coreset_fasterpam",
        "pamae_ref",
    ):
        try:
            import kmedoids  # type: ignore[import-not-found]

            _ = kmedoids
        except ImportError:
            return "skipped_not_installed"
    elif method == "pyclustering_pam":
        try:
            from pyclustering.cluster.kmedoids import kmedoids as pyc_kmedoids  # type: ignore[import-not-found]
            from pyclustering.core.wrapper import ccore_library  # type: ignore[import-not-found]

            _ = pyc_kmedoids
            if not ccore_library.workable():
                return "skipped_not_installed"
        except ImportError:
            return "skipped_not_installed"
    elif method == "onebatch":
        try:
            import onebatch  # type: ignore[import-not-found]

            _ = onebatch
        except ImportError:
            return "skipped_not_installed"
    elif method.startswith("banditpam"):
        ok, _, status = baselines_extra.try_import_banditpam()
        if not ok:
            return status
    elif method == "faiss_kmeans_snap":
        try:
            import faiss  # type: ignore[import-not-found]

            _ = faiss
        except ImportError:
            return "skipped_not_installed"
    elif method in ("sklearn_extra_kmedoids_pam", "sklearn_extra_kmedoids_alternate"):
        try:
            import sklearn_extra.cluster  # type: ignore[import-not-found]

            _ = sklearn_extra
        except ImportError:
            return "skipped_not_installed"

    return None


def _run_fastmedoid_with_diagnostics(
    X: np.ndarray,
    k: int,
    metric: str,
    seed: int,
    *,
    device: str,
    backend: str,
    certified: bool,
    precision_mode: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
    is_metric: Optional[bool] = None,
) -> tuple[np.ndarray, Optional[float], str, int, float, float, dict[str, Any]]:
    """Invoke `FastMedoid` via `baselines_extra` config builders while capturing `diagnostics`."""
    arr, k_int, w_out = baselines_extra._validate_inputs(X, k, metric, sample_weight)
    from fastmedoid import AblationConfig, FastMedoid

    note_parts: list[str] = []
    cfg = baselines_extra._build_regime_config(
        certified=certified,
        precision_mode=precision_mode,
        note_parts=note_parts,
    )
    abl = AblationConfig(precision_mode=precision_mode)  # type: ignore[arg-type]
    init_params = inspect.signature(FastMedoid.__init__).parameters
    fm_kwargs: dict[str, Any] = {
        "n_clusters": k_int,
        "metric": metric,
        "method": "auto",
        "epsilon": 0.05,
        "device": device,
        "backend": backend,
        "is_metric": is_metric,
        "random_state": seed,
        "config": cfg,
        "ablation": abl,
    }
    if "certified" in init_params:
        fm_kwargs["certified"] = bool(certified)
    elif certified:
        note_parts.append("pre_m6_estimator_no_certified_arg")
    if "precision_mode" in init_params:
        fm_kwargs["precision_mode"] = str(precision_mode)

    est = FastMedoid(**fm_kwargs)
    torch_mod = None
    if device == "cuda":
        import torch as torch_mod  # type: ignore[no-redef]

    t0 = time.perf_counter()
    est.fit(arr, sample_weight=w_out)
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()
    dt = float(time.perf_counter() - t0)

    res = est.result_
    diag = dict(getattr(res, "diagnostics", None) or {})
    meta = {
        "dual_lower_bound": diag.get("dual_lower_bound"),
        "duality_gap": diag.get("duality_gap"),
        "guarantee_tier": _infer_guarantee_tier(
            "fastmedoid_certified" if certified else f"fastmedoid_{device}",
            str(res.regime_used),
            diag,
        ),
        "note": "; ".join(note_parts),
        "is_reference": False,
    }
    return (
        np.asarray(res.medoid_indices, dtype=np.int64),
        float(res.total_deviation),
        str(res.regime_used),
        int(res.n_distance_evals),
        0.0,
        dt,
        meta,
    )


def _warmup_method_once(
    method: str,
    metric: str,
    seed: int,
    is_metric: Optional[bool],
    warmed_up: set[tuple[str, str]],
    threads: int = 8,
) -> None:
    """Run a tiny one-time warmup per (method, metric) so JIT/CUDA init never pollutes timings."""
    key = (method, metric)
    if key in warmed_up and method not in ("geobandit_cuda", "fastmedoid_cuda"):
        return

    n_w, k_w, d_w = 32, 3, 4
    rng_w = np.random.default_rng(seed + 9999)
    if metric == "precomputed":
        if is_metric is True:
            D_w = _compute_exact_distance_matrix(
                rng_w.normal(0.0, 2.0, size=(n_w, d_w)).astype(np.float64), "euclidean"
            )
        else:
            D_w = rng_w.uniform(1.0, 5.0, size=(n_w, n_w)).astype(np.float64)
            D_w[np.triu_indices(n_w, 1)] *= 2.0
            np.fill_diagonal(D_w, 0.0)
        X_w = D_w
    else:
        X_w = rng_w.normal(0.0, 2.0, size=(n_w, d_w)).astype(np.float64)

    if method == "geobandit_cpu":
        from fast_kmedoids import exact
        from fast_kmedoids.router import GeoBanditMedoids

        GeoBanditMedoids(
            n_clusters=k_w, metric=metric, method="auto", device="cpu", is_metric=is_metric, random_state=seed
        ).fit(X_w)
        exact.faster_pam(
            X_w, k=k_w, metric=metric, init="build", is_metric=is_metric, device="cpu", random_state=seed
        )
        if metric != "precomputed":
            from fast_kmedoids import coreset
            from fast_kmedoids.backends import simd_kernels

            coreset.d1_seeding(X_w, k=k_w, metric=metric, device="cpu", delta=0.5, rng=seed)
            simd_kernels.simd_pairwise_distances(X_w, X_w, metric=metric, dtype=np.float64)
    elif method == "geobandit_cuda":
        import torch
        from fast_kmedoids.router import GeoBanditMedoids

        GeoBanditMedoids(
            n_clusters=k_w, metric=metric, method="auto", device="cuda", is_metric=is_metric, random_state=seed
        ).fit(X_w)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    elif method in ("fastmedoid_cpu", "fastmedoid_certified"):
        baselines_extra.run_fastmedoid(
            X_w, k_w, metric=metric, seed=seed, device="cpu", backend="rust", is_metric=is_metric, threads=threads
        )
    elif method == "fastmedoid_cuda":
        import torch

        baselines_extra.run_fastmedoid_cuda(
            X_w, k_w, metric=metric, seed=seed, is_metric=is_metric, threads=threads
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
    elif method == "fastmedoid_v2_python":
        baselines_extra.run_fastmedoid_v2_python(
            X_w, k_w, metric=metric, seed=seed, is_metric=is_metric, threads=threads
        )
    elif method == "classic_pam":
        from fast_kmedoids import exact

        exact.classic_pam(X_w, k=k_w, metric=metric, init="build", is_metric=is_metric, random_state=seed)
    elif method == "fast_pam1":
        from fast_kmedoids import exact

        exact.fast_pam1(X_w, k=k_w, metric=metric, init="build", is_metric=is_metric, random_state=seed)
    elif method == "faster_pam":
        from fast_kmedoids import exact

        exact.faster_pam(X_w, k=k_w, metric=metric, init="lab", is_metric=is_metric, random_state=seed)
    elif method == "park_jun":
        from fast_kmedoids import exact

        exact.park_jun(X_w, k=k_w, metric=metric, is_metric=is_metric, random_state=seed)
    elif method == "clara":
        from fast_kmedoids import bandit

        bandit.clara(X_w, k=k_w, metric=metric, is_metric=is_metric, random_state=seed)
    elif method == "clarans":
        from fast_kmedoids import bandit

        bandit.clarans(X_w, k=k_w, metric=metric, is_metric=is_metric, random_state=seed)
    elif method == "bandit_pam":
        from fast_kmedoids import bandit

        bandit.bandit_pam(X_w, k=k_w, metric=metric, is_metric=is_metric, random_state=seed)
    elif method == "highs_ilp":
        from fast_kmedoids import oracles

        oracles.ilp_kmedoids(X_w, k=k_w, metric=metric)
    elif method in (
        "kmedoids_fasterpam",
        "kmedoids_fasterpam_random",
        "kmedoids_fasterpam_build",
        "kmedoids_fastpam1",
        "kmedoids_pam",
    ):
        import kmedoids

        D_w = _compute_exact_distance_matrix(X_w, metric)
        if method == "kmedoids_fasterpam_random":
            kmedoids.fasterpam(D_w, k_w, init="random", random_state=seed, n_cpu=max(1, int(threads)))
        elif method in ("kmedoids_fasterpam", "kmedoids_fasterpam_build"):
            kmedoids.fasterpam(D_w, k_w, init="build", random_state=seed, n_cpu=max(1, int(threads)))
        elif method == "kmedoids_fastpam1":
            kmedoids.fastpam1(D_w, k_w, init="build", random_state=seed)
        else:
            kmedoids.pam(D_w, k_w, init="build", random_state=seed)
    elif method in ("bandit_pam_ref", "bandit_pam_pp_ref"):
        fn = (
            baselines_extra.run_bandit_pam_ref
            if method == "bandit_pam_ref"
            else baselines_extra.run_bandit_pam_pp_ref
        )
        fn(X_w, k_w, metric=metric, seed=seed, threads=threads)
    elif method == "pyclustering_pam":
        from pyclustering.cluster.kmedoids import kmedoids as pyc_kmedoids
        from pyclustering.utils.metric import distance_metric, type_metric

        init_w = [0, 10, 20]
        if metric in ("cosine", "precomputed"):
            D_w = _compute_exact_distance_matrix(X_w, metric)
            pyc_kmedoids(D_w, init_w, ccore=True, data_type="distance_matrix").process()
        else:
            tm_map = {
                "euclidean": type_metric.EUCLIDEAN,
                "sqeuclidean": type_metric.EUCLIDEAN_SQUARE,
                "manhattan": type_metric.MANHATTAN,
                "chebyshev": type_metric.CHEBYSHEV,
            }
            pyc_kmedoids(
                X_w, init_w, ccore=True, metric=distance_metric(tm_map[metric]), data_type="points"
            ).process()

    warmed_up.add(key)


def _invoke_method_timed(
    method: str,
    X: np.ndarray,
    k: int,
    metric: str,
    seed: int,
    *,
    sample_weight: Optional[np.ndarray],
    is_metric: Optional[bool],
    threads: int,
) -> tuple[np.ndarray, Optional[float], str, int, float, float, dict[str, Any]]:
    """Run solver and return (medoids, reported_td_or_None, regime, evals, dist_t, solve_t, meta)."""
    n = int(X.shape[0])
    meta: dict[str, Any] = {
        "is_reference": _is_reference_method(method),
        "dual_lower_bound": None,
        "duality_gap": None,
        "guarantee_tier": _infer_guarantee_tier(method, "", None),
        "note": "",
    }

    # --- Tier 1: FastMedoid Family ---
    if method == "fastmedoid_cpu":
        return _run_fastmedoid_with_diagnostics(
            X, k, metric, seed,
            device="cpu", backend="rust", certified=False,
            sample_weight=sample_weight, is_metric=is_metric,
        )
    if method == "fastmedoid_cuda":
        return _run_fastmedoid_with_diagnostics(
            X, k, metric, seed,
            device="cuda", backend="cuda", certified=False,
            sample_weight=sample_weight, is_metric=is_metric,
        )
    if method == "fastmedoid_certified":
        return _run_fastmedoid_with_diagnostics(
            X, k, metric, seed,
            device="cpu", backend="rust", certified=True,
            sample_weight=sample_weight, is_metric=is_metric,
        )
    if method == "fastmedoid_v2_python":
        res = baselines_extra.run_baseline_by_name(
            "fastmedoid_v2_python", X, k, metric=metric, seed=seed,
            threads=threads, sample_weight=sample_weight, is_metric=is_metric,
        )
        meta["is_reference"] = bool(res.is_reference)
        meta["guarantee_tier"] = _infer_guarantee_tier(method, res.regime_used, None)
        meta["note"] = res.note
        return (
            res.medoid_indices, res.reported_td, res.regime_used,
            res.n_distance_evals, res.dist_matrix_time_sec, res.solver_only_time_sec, meta,
        )

    # --- Legacy GeoBandit ---
    if method == "geobandit_cpu":
        from fast_kmedoids.router import GeoBanditMedoids

        ts = time.perf_counter()
        est = GeoBanditMedoids(
            n_clusters=k, metric=metric, method="auto", device="cpu",
            is_metric=is_metric, random_state=seed,
        ).fit(X, sample_weight=sample_weight)
        dt = time.perf_counter() - ts
        r = est.result_
        meta["guarantee_tier"] = _infer_guarantee_tier(method, str(r.regime_used), r.diagnostics)
        return r.medoid_indices, float(r.total_deviation), str(r.regime_used), int(r.n_distance_evals), 0.0, dt, meta

    if method == "geobandit_cuda":
        import torch
        from fast_kmedoids.router import GeoBanditMedoids

        ts = time.perf_counter()
        est = GeoBanditMedoids(
            n_clusters=k, metric=metric, method="auto", device="cuda",
            is_metric=is_metric, random_state=seed,
        ).fit(X, sample_weight=sample_weight)
        torch.cuda.synchronize()
        dt = time.perf_counter() - ts
        r = est.result_
        meta["guarantee_tier"] = _infer_guarantee_tier(method, str(r.regime_used), r.diagnostics)
        return r.medoid_indices, float(r.total_deviation), str(r.regime_used), int(r.n_distance_evals), 0.0, dt, meta

    # --- Official banditpam optional check ---
    if method.startswith("banditpam"):
        ok, bp_mod, _ = baselines_extra.try_import_banditpam()
        if not ok or bp_mod is None:
            raise baselines_extra.OptionalDependencyMissingError(
                "Official banditpam package not installed"
            )
        ts = time.perf_counter()
        bp_cls = getattr(bp_mod, "KMedoids")
        bp = bp_cls(n_medoids=k, algorithm="BanditPAM++" if "pp" in method else "BanditPAM")
        bp.fit(np.asarray(X, dtype=np.float64), metric)
        dt = time.perf_counter() - ts
        meds = np.asarray(bp.medoids, dtype=np.int64)
        meta["guarantee_tier"] = "sublinear_heuristic"
        return meds, None, f"external_{method}", int(n * k), 0.0, dt, meta

    # --- Tier 2 & Tier 3 wired to baselines_extra ---
    if method in ("sklearn_extra_kmedoids_pam", "sklearn_extra_kmedoids_alternate"):
        se_method = "pam" if method.endswith("_pam") else "alternate"
        res = baselines_extra.run_sklearn_extra_kmedoids(
            X, k, metric=metric, seed=seed,
            threads=threads, method=se_method, sample_weight=sample_weight,
        )
        meta["is_reference"] = bool(res.is_reference)
        meta["guarantee_tier"] = _infer_guarantee_tier(method, res.regime_used, None)
        meta["note"] = res.note
        return (
            res.medoid_indices, res.reported_td, res.regime_used,
            res.n_distance_evals, res.dist_matrix_time_sec, res.solver_only_time_sec, meta,
        )

    if method == "kmedoids_fasterpam_random":
        # Explicitly delegates with init="random" and n_cpu=threads (never -1)
        res = baselines_extra.run_kmedoids_fasterpam_random(
            X, k, metric=metric, seed=seed, threads=threads, sample_weight=sample_weight
        )
        meta["is_reference"] = bool(res.is_reference)
        meta["guarantee_tier"] = _infer_guarantee_tier(method, res.regime_used, None)
        return (
            res.medoid_indices, res.reported_td, res.regime_used,
            res.n_distance_evals, res.dist_matrix_time_sec, res.solver_only_time_sec, meta,
        )

    if method == "onebatch":
        avail_ram = int(psutil.virtual_memory().available)
        max_batch_bytes = min(2 * (1024**3), int(0.35 * avail_ram))
        res = baselines_extra.run_baseline_by_name(
            "onebatch", X, k, metric=metric, seed=seed,
            threads=threads, sample_weight=sample_weight, is_metric=is_metric,
            max_batch_bytes=max_batch_bytes,
        )
        meta["is_reference"] = bool(res.is_reference)
        meta["guarantee_tier"] = _infer_guarantee_tier(method, res.regime_used, None)
        meta["note"] = res.note
        return (
            res.medoid_indices, res.reported_td, res.regime_used,
            res.n_distance_evals, res.dist_matrix_time_sec, res.solver_only_time_sec, meta,
        )

    if method in baselines_extra.BASELINE_REGISTRY and baselines_extra.BASELINE_REGISTRY[method]["runner"] is not None:
        res = baselines_extra.run_baseline_by_name(
            method, X, k, metric=metric, seed=seed,
            threads=threads, sample_weight=sample_weight, is_metric=is_metric,
        )
        meta["is_reference"] = bool(res.is_reference)
        meta["guarantee_tier"] = _infer_guarantee_tier(method, res.regime_used, None)
        meta["note"] = res.note
        return (
            res.medoid_indices, res.reported_td, res.regime_used,
            res.n_distance_evals, res.dist_matrix_time_sec, res.solver_only_time_sec, meta,
        )

    # --- Tier 4: Classical & Exact Oracles + Legacy ---
    if method == "classic_pam":
        from fast_kmedoids import exact

        ts = time.perf_counter()
        r = exact.classic_pam(
            X, k=k, metric=metric, init="build", weights=sample_weight,
            is_metric=is_metric, random_state=seed,
        )
        dt = time.perf_counter() - ts
        meta["guarantee_tier"] = "exact_local_pam"
        return r.medoid_indices, float(r.total_deviation), str(r.regime_used), int(r.n_distance_evals), 0.0, dt, meta

    if method == "fast_pam1":
        from fast_kmedoids import exact

        ts = time.perf_counter()
        r = exact.fast_pam1(
            X, k=k, metric=metric, init="build", weights=sample_weight,
            is_metric=is_metric, random_state=seed,
        )
        dt = time.perf_counter() - ts
        meta["guarantee_tier"] = "exact_local_pam"
        return r.medoid_indices, float(r.total_deviation), str(r.regime_used), int(r.n_distance_evals), 0.0, dt, meta

    if method == "faster_pam":
        from fast_kmedoids import exact

        ts = time.perf_counter()
        r = exact.faster_pam(
            X, k=k, metric=metric, init="lab", weights=sample_weight,
            is_metric=is_metric, random_state=seed,
        )
        dt = time.perf_counter() - ts
        meta["guarantee_tier"] = "exact_local_pam"
        return r.medoid_indices, float(r.total_deviation), str(r.regime_used), int(r.n_distance_evals), 0.0, dt, meta

    if method == "park_jun":
        from fast_kmedoids import exact

        ts = time.perf_counter()
        r = exact.park_jun(
            X, k=k, metric=metric, weights=sample_weight,
            is_metric=is_metric, random_state=seed,
        )
        dt = time.perf_counter() - ts
        meta["guarantee_tier"] = "heuristic_snap_or_alt"
        return r.medoid_indices, float(r.total_deviation), str(r.regime_used), int(r.n_distance_evals), 0.0, dt, meta

    if method == "clara":
        from fast_kmedoids import bandit

        ts = time.perf_counter()
        r = bandit.clara(
            X, k=k, metric=metric, weights=sample_weight,
            is_metric=is_metric, random_state=seed,
        )
        dt = time.perf_counter() - ts
        meta["guarantee_tier"] = "sublinear_heuristic"
        return r.medoid_indices, float(r.total_deviation), str(r.regime_used), int(r.n_distance_evals), 0.0, dt, meta

    if method == "clarans":
        from fast_kmedoids import bandit

        ts = time.perf_counter()
        r = bandit.clarans(
            X, k=k, metric=metric, weights=sample_weight,
            is_metric=is_metric, random_state=seed,
        )
        dt = time.perf_counter() - ts
        meta["guarantee_tier"] = "sublinear_heuristic"
        return r.medoid_indices, float(r.total_deviation), str(r.regime_used), int(r.n_distance_evals), 0.0, dt, meta

    if method == "bandit_pam":
        from fast_kmedoids import bandit

        ts = time.perf_counter()
        r = bandit.bandit_pam(
            X, k=k, metric=metric, weights=sample_weight,
            is_metric=is_metric, random_state=seed,
        )
        dt = time.perf_counter() - ts
        meta["guarantee_tier"] = "sublinear_heuristic"
        return r.medoid_indices, float(r.total_deviation), str(r.regime_used), int(r.n_distance_evals), 0.0, dt, meta

    if method == "highs_ilp":
        from fast_kmedoids import oracles

        ts = time.perf_counter()
        r = oracles.ilp_kmedoids(X, k=k, metric=metric, weights=sample_weight)
        dt = time.perf_counter() - ts
        meta["guarantee_tier"] = "global_ilp_exact"
        return r.medoid_indices, float(r.total_deviation), str(r.regime_used), int(r.n_distance_evals), 0.0, dt, meta

    if method in ("kmedoids_fasterpam", "kmedoids_fastpam1", "kmedoids_pam"):
        import kmedoids

        if metric == "precomputed":
            D = np.ascontiguousarray(X, dtype=np.float64)
            if D.ndim != 2 or D.shape[0] != D.shape[1]:
                raise ValueError(
                    f"Precomputed metric requires a square (n, n) matrix, got shape {D.shape}"
                )
            dist_t = 0.0
        else:
            td0 = time.perf_counter()
            D = _compute_exact_distance_matrix(X, metric)
            dist_t = time.perf_counter() - td0

        ts = time.perf_counter()
        if method == "kmedoids_fasterpam":
            km_res = kmedoids.fasterpam(D, k, init="build", random_state=seed, n_cpu=max(1, int(threads)))
            reg = "external_kmedoids_fasterpam"
        elif method == "kmedoids_fastpam1":
            km_res = kmedoids.fastpam1(D, k, init="build", random_state=seed)
            reg = "external_kmedoids_fastpam1"
        else:
            km_res = kmedoids.pam(D, k, init="build", random_state=seed)
            reg = "external_kmedoids_pam"
        solve_t = time.perf_counter() - ts
        meta["guarantee_tier"] = "exact_local_pam"
        return (
            np.asarray(km_res.medoids, dtype=np.int64),
            float(km_res.loss),
            reg,
            int(n * n),
            float(dist_t),
            float(solve_t),
            meta,
        )

    if method == "pyclustering_pam":
        res = baselines_extra.run_pyclustering_pam(
            X, k, metric=metric, seed=seed, threads=threads, sample_weight=sample_weight
        )
        meta["guarantee_tier"] = "exact_local_pam"
        return (
            res.medoid_indices, res.reported_td, res.regime_used,
            res.n_distance_evals, res.dist_matrix_time_sec, res.solver_only_time_sec, meta,
        )

    raise ValueError(f"Unknown method: {method!r}")


def _kill_process_tree(pid: int) -> None:
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        for ch in children:
            try:
                ch.kill()
            except Exception:
                pass
        parent.kill()
        psutil.wait_procs([parent] + children, timeout=3.0)
    except Exception:
        pass


def _measure_process_tree_rss(pid: int) -> tuple[int, int]:
    """Return (current_rss_bytes, peak_wset_bytes) across process and children."""
    try:
        proc = psutil.Process(pid)
        procs = [proc] + proc.children(recursive=True)
    except Exception:
        return 0, 0
    cur_rss = 0
    peak_wset = 0
    for p in procs:
        try:
            mi = p.memory_info()
            cur_rss += int(mi.rss)
            peak_wset += int(getattr(mi, "peak_wset", mi.rss))
        except Exception:
            pass
    return cur_rss, peak_wset


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _run_isolated_subprocess(
    method: str,
    X: np.ndarray,
    k: int,
    metric: str,
    seed: int,
    max_dense_n: int,
    max_ilp_n: int,
    sample_weight: Optional[np.ndarray],
    is_metric: Optional[bool],
    dataset_tag: str,
    measure_memory: bool,
    threads: int,
    timeout_sec: int,
    base_record: dict[str, Any],
    meta_out: dict[str, Any],
    pre_saved_npz: Optional[Path] = None,
) -> dict[str, Any]:
    """Execute one `(workload, method, seed)` run in a thread-pinned isolated subprocess."""
    n, _ = X.shape
    rss_limit_bytes = _live_rss_limit_bytes()
    eff_threads = max(1, int(threads))

    with tempfile.TemporaryDirectory(prefix="fastmedoid_iso_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        in_npz = pre_saved_npz if pre_saved_npz is not None else (tmp_path / "input.npz")
        meta_json = tmp_path / "meta.json"
        out_json = tmp_path / "output.json"

        if pre_saved_npz is None:
            save_dict: dict[str, Any] = {"X": X}
            if sample_weight is not None:
                save_dict["sample_weight"] = sample_weight
            np.savez(in_npz, **save_dict)

        meta_json.write_text(
            json.dumps(
                {
                    "method": method,
                    "k": int(k),
                    "metric": str(metric),
                    "seed": int(seed),
                    "max_dense_n": int(max_dense_n),
                    "max_ilp_n": int(max_ilp_n),
                    "is_metric": is_metric,
                    "dataset_tag": str(dataset_tag),
                    "measure_memory": bool(measure_memory),
                    "threads": eff_threads,
                }
            ),
            encoding="utf-8",
        )

        child_env = os.environ.copy()
        t_str = str(eff_threads)
        child_env["RAYON_NUM_THREADS"] = t_str
        child_env["OMP_NUM_THREADS"] = t_str
        child_env["OPENBLAS_NUM_THREADS"] = t_str
        child_env["MKL_NUM_THREADS"] = t_str
        child_env["NUMBA_NUM_THREADS"] = t_str
        child_env["VECLIB_MAXIMUM_THREADS"] = t_str
        child_env["NUMEXPR_NUM_THREADS"] = t_str

        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-mode",
            "--worker-in",
            str(in_npz),
            "--worker-meta",
            str(meta_json),
            "--worker-out",
            str(out_json),
        ]

        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        peak_rss_bytes = 0
        timed_out = False
        oom_killed = False

        while proc.poll() is None:
            cur_rss, cur_peak = _measure_process_tree_rss(proc.pid)
            peak_rss_bytes = max(peak_rss_bytes, cur_rss, cur_peak)
            if peak_rss_bytes > rss_limit_bytes:
                oom_killed = True
                _kill_process_tree(proc.pid)
                break
            if (time.perf_counter() - t0) > float(timeout_sec):
                timed_out = True
                _kill_process_tree(proc.pid)
                break
            time.sleep(0.05)

        try:
            _, stderr_text = proc.communicate(timeout=5.0)
        except Exception:
            stderr_text = ""

        if oom_killed:
            base_record["status"] = "OOM_GUARD"
            base_record["peak_cpu_mem_mb"] = float(peak_rss_bytes / (1024.0 * 1024.0))
            meta_out.update(
                {
                    "is_reference": _is_reference_method(method),
                    "peak_rss_mb": float(peak_rss_bytes / (1024.0 * 1024.0)),
                    "guarantee_tier": _infer_guarantee_tier(method, "", None),
                    "note": f"Killed by live RSS OOM_GUARD > {rss_limit_bytes / (1024**3):.2f} GiB",
                }
            )
            return base_record

        if timed_out:
            base_record["status"] = "TIMEOUT"
            base_record["wall_time_sec"] = float(timeout_sec)
            base_record["peak_cpu_mem_mb"] = float(peak_rss_bytes / (1024.0 * 1024.0))
            meta_out.update(
                {
                    "is_reference": _is_reference_method(method),
                    "peak_rss_mb": float(peak_rss_bytes / (1024.0 * 1024.0)),
                    "guarantee_tier": _infer_guarantee_tier(method, "", None),
                    "note": f"Killed by hard TIMEOUT > {timeout_sec}s",
                }
            )
            return base_record

        if proc.returncode != 0 or not out_json.is_file():
            err_msg = (stderr_text or "").strip().splitlines()[-1] if stderr_text else f"rc={proc.returncode}"
            base_record["status"] = f"error: SubprocessError: {err_msg[:200]}"
            meta_out.update(
                {
                    "is_reference": _is_reference_method(method),
                    "peak_rss_mb": float(peak_rss_bytes / (1024.0 * 1024.0)),
                    "guarantee_tier": _infer_guarantee_tier(method, "", None),
                    "note": err_msg[:300],
                }
            )
            return base_record

        worker_res = json.loads(out_json.read_text(encoding="utf-8"))
        status = str(worker_res.get("status", "ok"))
        if status != "ok":
            base_record["status"] = status
            meta_out.update(worker_res.get("meta", {}))
            meta_out["peak_rss_mb"] = float(
                max(peak_rss_bytes / (1024.0 * 1024.0), float(worker_res.get("peak_rss_mb", 0.0)))
            )
            return base_record

        meds = np.asarray(worker_res["medoid_indices"], dtype=np.int64)
        valid = _validate_medoids(meds, n, k)
        oracle_cost = (
            float(worker_res["oracle_total_deviation"])
            if valid and worker_res.get("oracle_total_deviation") is not None
            else (
                chunked_oracle_total_deviation(X, meds, metric=metric, sample_weight=sample_weight)
                if valid
                else float("nan")
            )
        )
        rep_opt = worker_res.get("reported_total_deviation")
        reported = float(oracle_cost) if (rep_opt is None and valid) else (float(rep_opt) if rep_opt is not None else float("nan"))
        diff = abs(reported - oracle_cost) if (valid and np.isfinite(reported)) else float("nan")
        child_peak_mb = float(
            max(peak_rss_bytes / (1024.0 * 1024.0), float(worker_res.get("peak_rss_mb", 0.0)))
        )
        peak_cpu_mb = float(worker_res.get("peak_cpu_mem_mb", child_peak_mb))

        base_record.update(
            {
                "status": "ok",
                "oracle_total_deviation": oracle_cost,
                "reported_total_deviation": reported,
                "reported_vs_oracle_diff": diff,
                "wall_time_sec": float(worker_res["wall_time_sec"]),
                "dist_matrix_time_sec": float(worker_res["dist_matrix_time_sec"]),
                "solver_only_time_sec": float(worker_res["solver_only_time_sec"]),
                "peak_cpu_mem_mb": peak_cpu_mb,
                "peak_gpu_mem_mb": float(worker_res.get("peak_gpu_mem_mb", 0.0)),
                "valid_medoids": bool(valid),
                "regime_used": str(worker_res.get("regime_used", "")),
                "n_distance_evals": int(worker_res.get("n_distance_evals", 0)),
            }
        )
        meta_out.update(worker_res.get("meta", {}))
        meta_out["peak_rss_mb"] = child_peak_mb
        return base_record


def _run_worker_entrypoint(in_npz: str, meta_json: str, out_json: str) -> int:
    """Internal isolated child worker executed via `--worker-mode`."""
    meta = json.loads(Path(meta_json).read_text(encoding="utf-8"))
    method = str(meta["method"])
    k = int(meta["k"])
    metric = str(meta["metric"])
    seed = int(meta["seed"])
    is_metric = meta.get("is_metric")
    measure_memory = bool(meta.get("measure_memory", False))
    threads = max(1, int(meta.get("threads", 8)))

    is_cuda = method in ("geobandit_cuda", "fastmedoid_cuda")
    torch = None
    if is_cuda:
        try:
            import torch

            torch.set_num_threads(threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        except ImportError:
            torch = None  # type: ignore[assignment]

    with np.load(in_npz, allow_pickle=False) as zf:
        X = np.ascontiguousarray(zf["X"])
        sample_weight = np.ascontiguousarray(zf["sample_weight"]) if "sample_weight" in zf else None

    n = int(X.shape[0])
    warmed: set[tuple[str, str]] = set()
    try:
        _warmup_method_once(method, metric, seed, is_metric, warmed, threads=threads)
    except baselines_extra.OptionalDependencyMissingError:
        Path(out_json).write_text(
            json.dumps({"status": "skipped_not_installed", "meta": {"is_reference": _is_reference_method(method)}}),
            encoding="utf-8",
        )
        return 0
    except Exception as exc:
        Path(out_json).write_text(
            json.dumps({"status": f"error: {type(exc).__name__}: {exc}", "meta": {}}),
            encoding="utf-8",
        )
        return 0

    proc = psutil.Process(os.getpid())
    mi_before = proc.memory_info()
    rss_before = int(mi_before.rss)
    if is_cuda and torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    try:
        meds, reported_opt, regime_used, n_evals, dist_t, solve_t, run_meta = _invoke_method_timed(
            method, X, k, metric, seed,
            sample_weight=sample_weight, is_metric=is_metric, threads=threads,
        )
    except baselines_extra.OptionalDependencyMissingError:
        Path(out_json).write_text(
            json.dumps({"status": "skipped_not_installed", "meta": {"is_reference": _is_reference_method(method)}}),
            encoding="utf-8",
        )
        return 0
    except baselines_extra.UnsupportedMetricError:
        Path(out_json).write_text(
            json.dumps({"status": "skipped_metric_unsupported", "meta": {"is_reference": _is_reference_method(method)}}),
            encoding="utf-8",
        )
        return 0
    except baselines_extra.UnsupportedWeightsError:
        Path(out_json).write_text(
            json.dumps({"status": "skipped_weights_unsupported", "meta": {"is_reference": _is_reference_method(method)}}),
            encoding="utf-8",
        )
        return 0
    except Exception as exc:
        Path(out_json).write_text(
            json.dumps({"status": f"error: {type(exc).__name__}: {exc}", "meta": {}}),
            encoding="utf-8",
        )
        return 0

    elapsed = float(time.perf_counter() - t0)
    mi_after = proc.memory_info()
    peak_wset_bytes = int(getattr(mi_after, "peak_wset", mi_after.rss))
    peak_rss_mb = float(max(mi_after.rss, peak_wset_bytes) / (1024.0 * 1024.0))
    peak_cpu_mb = float(max(0, max(mi_after.rss, peak_wset_bytes) - rss_before) / (1024.0 * 1024.0))
    peak_gpu_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if (is_cuda and torch is not None and torch.cuda.is_available())
        else 0.0
    )

    if measure_memory:
        try:
            tracemalloc.start()
            _ = _invoke_method_timed(
                method, X, k, metric, seed,
                sample_weight=sample_weight, is_metric=is_metric, threads=threads,
            )
            _, peak_traced_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_cpu_mb = max(peak_cpu_mb, float(peak_traced_bytes / (1024.0 * 1024.0)))
        except Exception:
            if tracemalloc.is_tracing():
                tracemalloc.stop()

    meds_arr = np.asarray(meds, dtype=np.int64)
    valid = _validate_medoids(meds_arr, n, k)
    oracle_cost = (
        chunked_oracle_total_deviation(X, meds_arr, metric=metric, sample_weight=sample_weight)
        if valid
        else None
    )

    payload = {
        "status": "ok",
        "medoid_indices": [int(x) for x in meds_arr.tolist()],
        "oracle_total_deviation": oracle_cost,
        "reported_total_deviation": None if reported_opt is None else float(reported_opt),
        "wall_time_sec": elapsed,
        "dist_matrix_time_sec": float(dist_t),
        "solver_only_time_sec": float(solve_t),
        "peak_cpu_mem_mb": peak_cpu_mb,
        "peak_rss_mb": peak_rss_mb,
        "peak_gpu_mem_mb": peak_gpu_mb,
        "regime_used": str(regime_used),
        "n_distance_evals": int(n_evals),
        "meta": run_meta,
    }
    Path(out_json).write_text(json.dumps(_sanitize_json_value(payload), allow_nan=False), encoding="utf-8")
    return 0


def _run_worker_batch_entrypoint(spec_json: str) -> int:
    """Internal isolated child worker executing all repeats for one `(cell, method)`."""
    spec = json.loads(Path(spec_json).read_text(encoding="utf-8"))
    method = str(spec["method"])
    k = int(spec["k"])
    metric = str(spec["metric"])
    is_metric = spec.get("is_metric")
    measure_memory = bool(spec.get("measure_memory", False))
    threads = max(1, int(spec.get("threads", 8)))
    runs: list[dict[str, Any]] = list(spec["runs"])

    is_cuda = method in ("geobandit_cuda", "fastmedoid_cuda")
    torch = None
    if is_cuda:
        try:
            import torch

            torch.set_num_threads(threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        except ImportError:
            torch = None  # type: ignore[assignment]

    def _write_atomic(out_path: Path, obj: dict[str, Any]) -> None:
        tmp_out = out_path.with_suffix(".tmp")
        tmp_out.write_text(json.dumps(_sanitize_json_value(obj), allow_nan=False), encoding="utf-8")
        os.replace(tmp_out, out_path)

    warmed: set[tuple[str, str]] = set()
    first_seed = int(runs[0]["seed"]) if runs else 42
    try:
        _warmup_method_once(method, metric, first_seed, is_metric, warmed, threads=threads)
    except baselines_extra.OptionalDependencyMissingError:
        for item in runs:
            _write_atomic(Path(item["out_json"]), {"status": "skipped_not_installed", "meta": {"is_reference": _is_reference_method(method)}})
        return 0
    except Exception as exc:
        for item in runs:
            _write_atomic(Path(item["out_json"]), {"status": f"error: {type(exc).__name__}: {exc}", "meta": {}})
        return 0

    proc = psutil.Process(os.getpid())
    cached_npz: Optional[str] = None
    X: Optional[np.ndarray] = None
    sample_weight: Optional[np.ndarray] = None

    for item in runs:
        in_npz = str(item["in_npz"])
        out_path = Path(item["out_json"])
        run_seed = int(item["seed"])

        if cached_npz != in_npz or X is None:
            with np.load(in_npz, allow_pickle=False) as zf:
                X = np.ascontiguousarray(zf["X"])
                sample_weight = np.ascontiguousarray(zf["sample_weight"]) if "sample_weight" in zf else None
            cached_npz = in_npz

        n = int(X.shape[0])
        mi_before = proc.memory_info()
        rss_before = int(mi_before.rss)
        if is_cuda and torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        try:
            meds, reported_opt, regime_used, n_evals, dist_t, solve_t, run_meta = _invoke_method_timed(
                method, X, k, metric, run_seed,
                sample_weight=sample_weight, is_metric=is_metric, threads=threads,
            )
        except baselines_extra.OptionalDependencyMissingError:
            _write_atomic(out_path, {"status": "skipped_not_installed", "meta": {"is_reference": _is_reference_method(method)}})
            continue
        except baselines_extra.UnsupportedMetricError:
            _write_atomic(out_path, {"status": "skipped_metric_unsupported", "meta": {"is_reference": _is_reference_method(method)}})
            continue
        except baselines_extra.UnsupportedWeightsError:
            _write_atomic(out_path, {"status": "skipped_weights_unsupported", "meta": {"is_reference": _is_reference_method(method)}})
            continue
        except Exception as exc:
            _write_atomic(out_path, {"status": f"error: {type(exc).__name__}: {exc}", "meta": {}})
            continue

        elapsed = float(time.perf_counter() - t0)
        mi_after = proc.memory_info()
        peak_wset_bytes = int(getattr(mi_after, "peak_wset", mi_after.rss))
        peak_rss_mb = float(max(mi_after.rss, peak_wset_bytes) / (1024.0 * 1024.0))
        peak_cpu_mb = float(max(0, max(mi_after.rss, peak_wset_bytes) - rss_before) / (1024.0 * 1024.0))
        peak_gpu_mb = (
            float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            if (is_cuda and torch is not None and torch.cuda.is_available())
            else 0.0
        )

        if measure_memory:
            try:
                tracemalloc.start()
                _ = _invoke_method_timed(
                    method, X, k, metric, run_seed,
                    sample_weight=sample_weight, is_metric=is_metric, threads=threads,
                )
                _, peak_traced_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peak_cpu_mb = max(peak_cpu_mb, float(peak_traced_bytes / (1024.0 * 1024.0)))
            except Exception:
                if tracemalloc.is_tracing():
                    tracemalloc.stop()

        meds_arr = np.asarray(meds, dtype=np.int64)
        valid = _validate_medoids(meds_arr, n, k)
        oracle_cost = (
            chunked_oracle_total_deviation(X, meds_arr, metric=metric, sample_weight=sample_weight)
            if valid
            else None
        )

        payload = {
            "status": "ok",
            "medoid_indices": [int(x) for x in meds_arr.tolist()],
            "oracle_total_deviation": oracle_cost,
            "reported_total_deviation": None if reported_opt is None else float(reported_opt),
            "wall_time_sec": elapsed,
            "dist_matrix_time_sec": float(dist_t),
            "solver_only_time_sec": float(solve_t),
            "peak_cpu_mem_mb": peak_cpu_mb,
            "peak_rss_mb": peak_rss_mb,
            "peak_gpu_mem_mb": peak_gpu_mb,
            "regime_used": str(regime_used),
            "n_distance_evals": int(n_evals),
            "meta": run_meta,
        }
        _write_atomic(out_path, payload)
    return 0


def _run_isolated_batch_repeats(
    *,
    method: str,
    n: int,
    k: int,
    d: int,
    metric: str,
    is_weighted: bool,
    is_metric: Optional[bool],
    dataset_tag: str,
    regime_tag: str,
    max_dense_n: int,
    max_ilp_n: int,
    measure_memory: bool,
    threads: int,
    timeout_sec: int,
    repeat_specs: list[tuple[int, int, Path]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Run all `repeats` for one `(cell, method)` in a thread-pinned isolated subprocess with per-repeat timeout & live RSS guard."""
    eff_threads = max(1, int(threads))

    def _make_base(rep: int) -> tuple[dict[str, Any], dict[str, Any]]:
        rec: dict[str, Any] = {
            "n": int(n),
            "k": int(k),
            "d": int(d),
            "metric": metric,
            "method": method,
            "dataset_tag": dataset_tag,
            "weighted": is_weighted,
            "status": "ok",
            "oracle_total_deviation": None,
            "reported_total_deviation": None,
            "reported_vs_oracle_diff": None,
            "rel_gap_pct": None,
            "rel_gap_vs_fast_pam1_pct": None,
            "wall_time_sec": None,
            "dist_matrix_time_sec": None,
            "solver_only_time_sec": None,
            "peak_cpu_mem_mb": None,
            "peak_gpu_mem_mb": 0.0,
            "valid_medoids": False,
            "regime_used": "",
            "n_distance_evals": 0,
            "regime_tag": regime_tag,
            "repeat": int(rep),
        }
        meta: dict[str, Any] = {}
        return rec, meta

    if method not in AVAILABLE_METHODS:
        raise ValueError(f"Unknown method: {method!r}")

    skip_status = _check_preflight_status(
        method=method,
        n=int(n),
        k=int(k),
        metric=metric,
        max_dense_n=int(max_dense_n),
        max_ilp_n=int(max_ilp_n),
        is_weighted=is_weighted,
    )
    if skip_status is not None:
        out_list: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for rep, _, _ in repeat_specs:
            rec, meta = _make_base(rep)
            rec["status"] = skip_status
            meta.update(
                {
                    "is_reference": _is_reference_method(method),
                    "guarantee_tier": _infer_guarantee_tier(method, "", None),
                    "peak_rss_mb": 0.0,
                }
            )
            out_list.append((rec, meta))
        return out_list

    rss_limit_bytes = _live_rss_limit_bytes()
    with tempfile.TemporaryDirectory(prefix="fastmedoid_batch_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        spec_json = tmp_path / "batch_spec.json"
        runs_payload = []
        out_files: list[Path] = []
        for idx, (rep, run_seed, in_npz) in enumerate(repeat_specs):
            out_f = tmp_path / f"rep_{idx}.json"
            out_files.append(out_f)
            runs_payload.append(
                {
                    "rep": int(rep),
                    "seed": int(run_seed),
                    "in_npz": str(in_npz),
                    "out_json": str(out_f),
                }
            )
        spec_json.write_text(
            json.dumps(
                {
                    "method": method,
                    "k": int(k),
                    "metric": str(metric),
                    "is_metric": is_metric,
                    "measure_memory": bool(measure_memory),
                    "threads": eff_threads,
                    "runs": runs_payload,
                }
            ),
            encoding="utf-8",
        )

        child_env = os.environ.copy()
        t_str = str(eff_threads)
        child_env["RAYON_NUM_THREADS"] = t_str
        child_env["OMP_NUM_THREADS"] = t_str
        child_env["OPENBLAS_NUM_THREADS"] = t_str
        child_env["MKL_NUM_THREADS"] = t_str
        child_env["NUMBA_NUM_THREADS"] = t_str
        child_env["VECLIB_MAXIMUM_THREADS"] = t_str
        child_env["NUMEXPR_NUM_THREADS"] = t_str

        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-batch",
            "--worker-spec",
            str(spec_json),
        ]

        proc = subprocess.Popen(
            cmd,
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        peak_rss_bytes = 0
        timed_out_idx: Optional[int] = None
        oom_killed_idx: Optional[int] = None
        cur_idx = 0
        cur_rep_start = time.perf_counter()

        while proc.poll() is None:
            while cur_idx < len(out_files) and out_files[cur_idx].is_file():
                cur_idx += 1
                cur_rep_start = time.perf_counter()
            cur_rss, cur_peak = _measure_process_tree_rss(proc.pid)
            peak_rss_bytes = max(peak_rss_bytes, cur_rss, cur_peak)
            if peak_rss_bytes > rss_limit_bytes:
                oom_killed_idx = min(cur_idx, len(out_files) - 1)
                _kill_process_tree(proc.pid)
                break
            if cur_idx < len(out_files) and (time.perf_counter() - cur_rep_start) > float(timeout_sec):
                timed_out_idx = cur_idx
                _kill_process_tree(proc.pid)
                break
            time.sleep(0.05)

        try:
            _, stderr_text = proc.communicate(timeout=5.0)
        except Exception:
            stderr_text = ""

        results: list[tuple[dict[str, Any], dict[str, Any]]] = []
        peak_mb_proc = float(peak_rss_bytes / (1024.0 * 1024.0))
        for idx, (rep, _, _) in enumerate(repeat_specs):
            rec, meta = _make_base(rep)
            out_f = out_files[idx]
            if out_f.is_file():
                worker_res = json.loads(out_f.read_text(encoding="utf-8"))
                status = str(worker_res.get("status", "ok"))
                if status != "ok":
                    rec["status"] = status
                    meta.update(worker_res.get("meta", {}))
                    meta["peak_rss_mb"] = float(
                        max(peak_mb_proc, float(worker_res.get("peak_rss_mb", 0.0)))
                    )
                    results.append((rec, meta))
                    continue
                meds = np.asarray(worker_res["medoid_indices"], dtype=np.int64)
                valid = _validate_medoids(meds, n, k)
                oracle_cost = (
                    float(worker_res["oracle_total_deviation"])
                    if valid and worker_res.get("oracle_total_deviation") is not None
                    else None
                )
                rep_opt = worker_res.get("reported_total_deviation")
                reported = (
                    float(oracle_cost)
                    if (rep_opt is None and valid and oracle_cost is not None)
                    else (float(rep_opt) if rep_opt is not None else None)
                )
                diff = (
                    abs(reported - oracle_cost)
                    if (valid and oracle_cost is not None and reported is not None and math.isfinite(reported))
                    else None
                )
                child_peak_mb = float(
                    max(peak_mb_proc, float(worker_res.get("peak_rss_mb", 0.0)))
                )
                peak_cpu_mb = float(worker_res.get("peak_cpu_mem_mb", child_peak_mb))
                rec.update(
                    {
                        "status": "ok",
                        "oracle_total_deviation": oracle_cost,
                        "reported_total_deviation": reported,
                        "reported_vs_oracle_diff": diff,
                        "wall_time_sec": float(worker_res["wall_time_sec"]),
                        "dist_matrix_time_sec": float(worker_res["dist_matrix_time_sec"]),
                        "solver_only_time_sec": float(worker_res["solver_only_time_sec"]),
                        "peak_cpu_mem_mb": peak_cpu_mb,
                        "peak_gpu_mem_mb": float(worker_res.get("peak_gpu_mem_mb", 0.0)),
                        "valid_medoids": bool(valid),
                        "regime_used": str(worker_res.get("regime_used", "")),
                        "n_distance_evals": int(worker_res.get("n_distance_evals", 0)),
                    }
                )
                meta.update(worker_res.get("meta", {}))
                meta["peak_rss_mb"] = child_peak_mb
                results.append((rec, meta))
            elif oom_killed_idx is not None and idx >= oom_killed_idx:
                rec["status"] = "OOM_GUARD"
                rec["peak_cpu_mem_mb"] = peak_mb_proc
                meta.update(
                    {
                        "is_reference": _is_reference_method(method),
                        "peak_rss_mb": peak_mb_proc,
                        "guarantee_tier": _infer_guarantee_tier(method, "", None),
                        "note": (
                            f"Killed by live RSS OOM_GUARD > {rss_limit_bytes / (1024**3):.2f} GiB"
                            if idx == oom_killed_idx
                            else f"Skipped remaining repeat after repeat {oom_killed_idx} OOM_GUARD"
                        ),
                    }
                )
                results.append((rec, meta))
            elif timed_out_idx is not None and idx >= timed_out_idx:
                rec["status"] = "TIMEOUT"
                rec["wall_time_sec"] = float(timeout_sec)
                rec["peak_cpu_mem_mb"] = peak_mb_proc
                meta.update(
                    {
                        "is_reference": _is_reference_method(method),
                        "peak_rss_mb": peak_mb_proc,
                        "guarantee_tier": _infer_guarantee_tier(method, "", None),
                        "note": (
                            f"Killed by hard TIMEOUT > {timeout_sec}s"
                            if idx == timed_out_idx
                            else f"Skipped remaining repeat after repeat {timed_out_idx} TIMEOUT"
                        ),
                    }
                )
                results.append((rec, meta))
            else:
                err_msg = (stderr_text or "").strip().splitlines()[-1] if stderr_text else f"rc={proc.returncode}"
                rec["status"] = f"error: SubprocessError: {err_msg[:200]}"
                meta.update(
                    {
                        "is_reference": _is_reference_method(method),
                        "peak_rss_mb": peak_mb_proc,
                        "guarantee_tier": _infer_guarantee_tier(method, "", None),
                        "note": err_msg[:300],
                    }
                )
                results.append((rec, meta))

        return results


def _run_single_method(
    method: str,
    X: np.ndarray,
    k: int,
    metric: str,
    seed: int,
    max_dense_n: int,
    max_ilp_n: int = 40,
    sample_weight: Optional[np.ndarray] = None,
    is_metric: Optional[bool] = None,
    dataset_tag: str = "gaussian_blobs",
    measure_memory: bool = False,
    warmed_up: Optional[set[tuple[str, str]]] = None,
    threads: int = 8,
    isolated: bool = False,
    timeout_sec: int = 120,
    extra_meta: Optional[dict[str, Any]] = None,
    pre_saved_npz: Optional[Path] = None,
) -> dict[str, Any]:
    if warmed_up is None:
        warmed_up = set()
    meta_out: dict[str, Any] = extra_meta if extra_meta is not None else {}

    n, d = X.shape
    is_weighted = sample_weight is not None
    base_record: dict[str, Any] = {
        "n": int(n),
        "k": int(k),
        "d": int(d),
        "metric": metric,
        "method": method,
        "dataset_tag": dataset_tag,
        "weighted": is_weighted,
        "status": "ok",
        "oracle_total_deviation": None,
        "reported_total_deviation": None,
        "reported_vs_oracle_diff": None,
        "rel_gap_pct": None,
        "rel_gap_vs_fast_pam1_pct": None,
        "wall_time_sec": None,
        "dist_matrix_time_sec": None,
        "solver_only_time_sec": None,
        "peak_cpu_mem_mb": None,
        "peak_gpu_mem_mb": 0.0,
        "valid_medoids": False,
        "regime_used": "",
        "n_distance_evals": 0,
    }

    if method not in AVAILABLE_METHODS:
        raise ValueError(f"Unknown method: {method!r}")

    skip_status = _check_preflight_status(
        method=method,
        n=int(n),
        k=int(k),
        metric=metric,
        max_dense_n=int(max_dense_n),
        max_ilp_n=int(max_ilp_n),
        is_weighted=is_weighted,
    )
    if skip_status is not None:
        base_record["status"] = skip_status
        meta_out.update(
            {
                "is_reference": _is_reference_method(method),
                "guarantee_tier": _infer_guarantee_tier(method, "", None),
                "peak_rss_mb": 0.0,
            }
        )
        return base_record

    if isolated:
        return _run_isolated_subprocess(
            method=method,
            X=X,
            k=k,
            metric=metric,
            seed=seed,
            max_dense_n=max_dense_n,
            max_ilp_n=max_ilp_n,
            sample_weight=sample_weight,
            is_metric=is_metric,
            dataset_tag=dataset_tag,
            measure_memory=measure_memory,
            threads=threads,
            timeout_sec=timeout_sec,
            base_record=base_record,
            meta_out=meta_out,
            pre_saved_npz=pre_saved_npz,
        )

    is_cuda = method in ("geobandit_cuda", "fastmedoid_cuda")
    torch = None
    if is_cuda:
        import torch

    try:
        _warmup_method_once(method, metric, seed, is_metric, warmed_up, threads=threads)
    except baselines_extra.OptionalDependencyMissingError:
        base_record["status"] = "skipped_not_installed"
        return base_record
    except Exception as exc:
        base_record["status"] = f"error: {type(exc).__name__}: {exc}"
        return base_record

    proc = psutil.Process(os.getpid())
    mi_before = proc.memory_info()
    rss_before = int(mi_before.rss)
    if is_cuda and torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    try:
        meds, reported_opt, regime_used, n_evals, dist_t, solve_t, run_meta = _invoke_method_timed(
            method,
            X,
            k,
            metric,
            seed,
            sample_weight=sample_weight,
            is_metric=is_metric,
            threads=threads,
        )
    except baselines_extra.OptionalDependencyMissingError:
        base_record["status"] = "skipped_not_installed"
        return base_record
    except baselines_extra.UnsupportedMetricError:
        base_record["status"] = "skipped_metric_unsupported"
        return base_record
    except baselines_extra.UnsupportedWeightsError:
        base_record["status"] = "skipped_weights_unsupported"
        return base_record
    except Exception as exc:
        base_record["status"] = f"error: {type(exc).__name__}: {exc}"
        return base_record

    elapsed = time.perf_counter() - t0
    mi_after = proc.memory_info()
    rss_after = int(mi_after.rss)
    peak_cpu_mb = max(0, rss_after - rss_before) / (1024.0 * 1024.0)
    peak_rss_mb = max(rss_after, int(getattr(mi_after, "peak_wset", rss_after))) / (1024.0 * 1024.0)
    peak_gpu_mb = (
        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        if (is_cuda and torch is not None and torch.cuda.is_available())
        else 0.0
    )

    if measure_memory:
        try:
            tracemalloc.start()
            _ = _invoke_method_timed(
                method,
                X,
                k,
                metric,
                seed,
                sample_weight=sample_weight,
                is_metric=is_metric,
                threads=threads,
            )
            _, peak_traced_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_cpu_mb = max(peak_cpu_mb, peak_traced_bytes / (1024.0 * 1024.0))
        except Exception:
            if tracemalloc.is_tracing():
                tracemalloc.stop()

    valid = _validate_medoids(meds, n, k)
    oracle_cost = (
        chunked_oracle_total_deviation(X, meds, metric=metric, sample_weight=sample_weight)
        if valid
        else float("nan")
    )
    if reported_opt is None:
        reported = float(oracle_cost) if valid else float("nan")
    else:
        reported = float(reported_opt)
    diff = abs(reported - oracle_cost) if (valid and np.isfinite(reported)) else float("nan")

    base_record.update(
        {
            "oracle_total_deviation": oracle_cost,
            "reported_total_deviation": reported,
            "reported_vs_oracle_diff": diff,
            "wall_time_sec": float(elapsed),
            "dist_matrix_time_sec": float(dist_t),
            "solver_only_time_sec": float(solve_t),
            "peak_cpu_mem_mb": float(peak_cpu_mb),
            "peak_gpu_mem_mb": float(peak_gpu_mb),
            "valid_medoids": bool(valid),
            "regime_used": regime_used,
            "n_distance_evals": int(n_evals),
        }
    )
    meta_out.update(run_meta)
    meta_out["peak_rss_mb"] = float(peak_rss_mb)
    return base_record


def _build_workloads_for_suite(
    suite: str,
    regimes: str,
    n_list: Optional[list[int]],
    k_list: Optional[list[int]],
    d_list: Optional[list[int]],
    metrics: Optional[list[str]],
    quick: bool,
) -> list[tuple[str, str, int, int, int, list[str]]]:
    """Return list of `(regime_tag, dataset_tag, n, k, d, metric_list)` synthetic/scaling workloads."""
    if suite not in SUITE_CHOICES:
        raise ValueError(f"Unknown suite {suite!r}; valid={SUITE_CHOICES}")

    workloads: list[tuple[str, str, int, int, int, list[str]]] = []

    if suite in ("standard", "all", "publication"):
        if quick and suite in ("standard", "publication"):
            m_std = metrics or ["euclidean"]
            for n in (200, 1000):
                for k in (5, 20):
                    workloads.append(("quick", "gaussian_blobs", n, k, 8, m_std))
        elif (n_list is not None or k_list is not None or d_list is not None) and suite == "standard":
            m_std = metrics or ["euclidean", "manhattan", "cosine"]
            ns = n_list or [500, 5000, 25000, 100000]
            ks = k_list or [5, 20, 100]
            ds = d_list or [16]
            for n in ns:
                for k in ks:
                    for d in ds:
                        rtag = (
                            "high_k"
                            if (k >= int(np.sqrt(n)) or k >= 250)
                            else ("small" if n <= 500 else "large")
                        )
                        workloads.append((rtag, "gaussian_blobs", n, k, d, m_std))
        else:
            m_std = metrics or ["euclidean", "manhattan", "cosine"]
            if suite == "publication":
                workloads.append(("exact_ilp", "gaussian_blobs", 240, 8, 8, ["euclidean"]))
            if regimes == "all":
                for rname in ("small", "medium", "high_k", "large"):
                    for rtag, n, k, d in REGIME_PRESETS[rname]:
                        workloads.append((rtag, "gaussian_blobs", n, k, d, m_std))
            else:
                for rname in regimes.split(","):
                    rname = rname.strip()
                    if rname not in REGIME_PRESETS:
                        raise ValueError(f"Unknown regime {rname!r}")
                    for rtag, n, k, d in REGIME_PRESETS[rname]:
                        workloads.append((rtag, "gaussian_blobs", n, k, d, m_std))

    if suite in ("hard", "all", "publication"):
        hard_catalog: list[tuple[str, str, int, int, int, list[str]]] = [
            ("hard", "outlier_01pct", 500 if quick else 50000, 10, 16, ["euclidean", "manhattan"]),
            (
                "hard",
                "bimodal_70_30_outliers",
                500 if quick else 50000,
                3,
                16,
                ["euclidean", "sqeuclidean"],
            ),
            ("hard", "symmetric_ring_manifold", 400 if quick else 50000, 20, 2, ["euclidean"]),
            ("hard", "symmetric_ring_manifold", 400 if quick else 50000, 20, 3, ["euclidean"]),
            ("hard", "arya_1swap_trap", 310 if quick else 465, 10, 2, ["euclidean"]),
        ]
        if not quick:
            hard_catalog.append(("hard", "arya_1swap_trap", 4960, 10, 2, ["euclidean"]))
            if n_list is None:
                hard_catalog.append(("exact_ilp", "arya_1swap_trap", 120, 10, 2, ["euclidean"]))
                hard_catalog.append(("exact_ilp", "asymmetric_precomputed", 100, 10, 100, ["precomputed"]))
        hard_catalog.extend(
            [
                ("hard", "pareto_heavy_weights", 400 if quick else 25000, 10, 16, ["euclidean", "manhattan"]),
                (
                    "hard",
                    "high_d_128_1024",
                    400 if quick else 25000,
                    20,
                    128,
                    ["euclidean", "cosine", "sqeuclidean", "chebyshev"],
                ),
                (
                    "hard",
                    "high_d_128_1024",
                    400 if quick else 25000,
                    20,
                    1024,
                    ["euclidean", "cosine", "sqeuclidean", "chebyshev"],
                ),
                (
                    "hard",
                    "asymmetric_precomputed",
                    200 if quick else 2000,
                    10,
                    200 if quick else 2000,
                    ["precomputed"],
                ),
            ]
        )
        for rtag, dtag, n_base, k_base, d_base, w_metrics in hard_catalog:
            eff_metrics = [m for m in w_metrics if m in metrics] if metrics else list(w_metrics)
            if not eff_metrics:
                continue
            if n_list is not None and suite == "hard":
                for n_ov in n_list:
                    d_ov = n_ov if dtag == "asymmetric_precomputed" else d_base
                    workloads.append((rtag, dtag, n_ov, k_base, d_ov, eff_metrics))
            else:
                workloads.append((rtag, dtag, n_base, k_base, d_base, eff_metrics))

    if suite in ("large", "all"):
        m_large = metrics or ["euclidean", "manhattan", "cosine"]
        if n_list is not None or k_list is not None or d_list is not None:
            ns = n_list or [250000, 500000, 1000000]
            ks = k_list or [20]
            ds = d_list or [16]
            for n in ns:
                for k in ks:
                    for d in ds:
                        workloads.append(("large", "gaussian_blobs", n, k, d, m_large))
        elif quick:
            workloads.append(("large", "gaussian_blobs", 2000, 20, 16, m_large))
        else:
            for n, k, d in (
                (250000, 20, 16),
                (500000, 20, 16),
                (1000000, 20, 16),
                (250000, 20, 128),
            ):
                workloads.append(("large", "gaussian_blobs", n, k, d, m_large))

    if suite in ("scaling", "publication"):
        m_scale = metrics or ["euclidean"]
        if quick:
            for n_s in (500, 2000):
                workloads.append(("scale_n", "gaussian_blobs", n_s, 10, 16, m_scale))
            for k_s in (10, 50):
                workloads.append(("scale_k", "gaussian_blobs", 1000, k_s, 16, m_scale))
            for d_s in (16, 64):
                workloads.append(("scale_d", "gaussian_blobs", 1000, 10, d_s, m_scale))
        else:
            ns = n_list or [10000, 25000, 100000, 250000, 500000, 1000000]
            ks = k_list or [20, 250, 1000, 2000, 5000]
            ds = d_list or [16, 64, 128, 512, 1024]
            for n_s in ns:
                workloads.append(("scale_n", "gaussian_blobs", n_s, 20, 16, m_scale))
            for k_s in ks:
                workloads.append(("scale_k", "gaussian_blobs", 25000, k_s, 16, m_scale))
            for d_s in ds:
                workloads.append(("scale_d", "gaussian_blobs", 25000, 20, d_s, m_scale))

    if suite in ("1m", "publication"):
        m_1m = metrics or ["euclidean", "cosine"]
        if quick:
            workloads.append(("scale_1m", "gaussian_blobs", 5000, 20, 16, m_1m))
        else:
            workloads.append(("scale_1m", "gaussian_blobs", 500000, 20, 16, ["euclidean"] if metrics is None else m_1m))
            workloads.append(("scale_1m", "gaussian_blobs", 1000000, 20, 16, m_1m))
            workloads.append(("scale_1m_highk", "gaussian_blobs", 1000000, 2000, 16, ["euclidean"] if metrics is None else m_1m))

    if suite == "1t":
        m_1t = metrics or ["euclidean"]
        if quick:
            workloads.append(("1t_regime1_trishell", "gaussian_blobs", 500, 10, 16, m_1t))
            workloads.append(("1t_regime2_dualbridge", "gaussian_blobs", 1200, 10, 16, m_1t))
        else:
            workloads.append(("1t_regime1_trishell", "gaussian_blobs", 5000, 20, 16, m_1t))
            workloads.append(("1t_regime2_dualbridge", "gaussian_blobs", 25000, 20, 32, m_1t))
            workloads.append(("1t_regime3_highk", "gaussian_blobs", 25000, 500, 16, m_1t))

    return workloads


def _build_realworld_workload_specs(
    suite: str,
    quick: bool,
    metrics: Optional[list[str]],
    datasets: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Build real-world dataset workload descriptors across all 7 domains + 1M track."""
    if suite not in ("realworld", "scaling", "1m", "1t", "publication"):
        return []

    specs: list[dict[str, Any]] = []
    if suite in ("realworld", "publication"):
        if datasets:
            rw_mod = _get_realworld_datasets()
            for ds_name in datasets:
                canon = rw_mod._resolve_canonical_name(ds_name)
                meta = rw_mod.AVAILABLE_DATASETS[canon]
                ds_metrics = (
                    [m for m in meta["supported_metrics"] if m in metrics]
                    if metrics is not None
                    else [meta["metric"]]
                )
                if not ds_metrics:
                    continue
                cap = (400 if meta["metric"] == "precomputed" else 1500) if quick else None
                specs.append(
                    {
                        "regime_tag": f"rw_{meta['domain']}",
                        "dataset_name": canon,
                        "dataset_tag": canon,
                        "k": min(50, meta["default_k"]) if (quick and canon == "geospatial_highk") else meta["default_k"],
                        "d_embed": meta.get("default_d"),
                        "max_n": cap,
                        "metrics": ds_metrics,
                    }
                )
        elif quick:
            quick_defs = [
                ("rw_vision", "digits", "digits", 10, None, None, ["euclidean"]),
                ("rw_vision", "mnist", "mnist", 10, None, 1000, ["euclidean"]),
                ("rw_vision", "fashion_mnist", "fashion_mnist", 10, None, 1000, ["euclidean"]),
                ("rw_embeddings", "text_embeddings", "text_embeddings", 20, 256, 1000, ["cosine"]),
                ("rw_tabular", "cal_housing", "cal_housing", 10, None, 1000, ["euclidean"]),
                ("rw_tabular", "covtype", "covtype", 7, None, 1000, ["euclidean"]),
                ("rw_scrna", "scrna_seq", "scrna_seq", 10, None, 1000, ["euclidean"]),
                ("rw_geospatial", "geospatial_highk", "geospatial_highk", 50, None, 1000, ["euclidean"]),
                ("rw_graph", "graph_shortest_path", "graph_shortest_path", 10, None, 300, ["precomputed"]),
                ("rw_asym", "asymmetric_kl_dtw", "asymmetric_kl_dtw", 10, None, 300, ["precomputed"]),
            ]
            for rtag, ds_name, dtag, k_val, d_emb, cap, m_list in quick_defs:
                eff_m = [m for m in m_list if m in metrics] if metrics is not None else list(m_list)
                if eff_m:
                    specs.append(
                        {
                            "regime_tag": rtag,
                            "dataset_name": ds_name,
                            "dataset_tag": dtag,
                            "k": k_val,
                            "d_embed": d_emb,
                            "max_n": cap,
                            "metrics": eff_m,
                        }
                    )
        else:
            full_defs = [
                ("rw_exact_ilp", "digits", "digits_200", 10, None, 200, ["euclidean"]),
                ("rw_vision", "digits", "digits", 10, None, None, ["euclidean"]),
                ("rw_vision", "mnist", "mnist", 10, None, None, ["euclidean", "manhattan"]),
                ("rw_vision", "fashion_mnist", "fashion_mnist", 10, None, None, ["euclidean", "sqeuclidean"]),
                ("rw_embeddings", "text_embeddings", "text_embeddings_d256", 20, 256, None, ["cosine", "sqeuclidean"]),
                ("rw_embeddings", "text_embeddings", "text_embeddings_d512", 20, 512, None, ["cosine"]),
                ("rw_tabular", "vehicle", "vehicle", 4, None, None, ["euclidean", "manhattan"]),
                ("rw_tabular", "abalone", "abalone", 4, None, None, ["euclidean", "manhattan"]),
                ("rw_tabular", "cal_housing", "cal_housing", 10, None, None, ["euclidean", "manhattan"]),
                ("rw_tabular", "covtype", "covtype", 7, None, None, ["euclidean", "manhattan"]),
                ("rw_scrna", "scrna_seq", "scrna_seq", 10, None, None, ["euclidean", "cosine"]),
                ("rw_geospatial", "geospatial_highk", "geospatial_highk_k200", 200, None, None, ["euclidean", "manhattan"]),
                ("rw_geospatial", "geospatial_highk", "geospatial_highk_k2000", 2000, None, None, ["euclidean"]),
                ("rw_graph", "graph_shortest_path", "graph_shortest_path", 10, None, None, ["precomputed"]),
                ("rw_asym", "asymmetric_kl_dtw", "asymmetric_kl_dtw", 10, None, None, ["precomputed"]),
                ("rw_asym", "dtw_trajectory", "dtw_trajectory", 8, None, None, ["precomputed"]),
            ]
            for rtag, ds_name, dtag, k_val, d_emb, cap, m_list in full_defs:
                eff_m = [m for m in m_list if m in metrics] if metrics is not None else list(m_list)
                if eff_m:
                    specs.append(
                        {
                            "regime_tag": rtag,
                            "dataset_name": ds_name,
                            "dataset_tag": dtag,
                            "k": k_val,
                            "d_embed": d_emb,
                            "max_n": cap,
                            "metrics": eff_m,
                        }
                    )

    if suite == "1t":
        cap_m = 1000 if quick else 10000
        cap_c = 1000 if quick else 25000
        t1_defs = [
            ("1t_rw_mnist", "mnist", "mnist_10k", 10, None, cap_m, ["euclidean"]),
            ("1t_rw_embeddings", "text_embeddings", "text_embeddings_10k_d256", 20, 256, cap_m, ["cosine"]),
            ("1t_rw_covtype", "covtype", "covtype_25k", 7, None, cap_c, ["euclidean"]),
        ]
        for rtag, ds_name, dtag, k_val, d_emb, cap, m_list in t1_defs:
            eff_m = [m for m in m_list if m in metrics] if metrics is not None else list(m_list)
            if eff_m:
                specs.append(
                    {
                        "regime_tag": rtag,
                        "dataset_name": ds_name,
                        "dataset_tag": dtag,
                        "k": k_val,
                        "d_embed": d_emb,
                        "max_n": cap,
                        "metrics": eff_m,
                    }
                )

    if suite in ("scaling", "publication") and not quick:
        eff_m = ["euclidean"] if metrics is None else [m for m in ["euclidean"] if m in metrics]
        if eff_m:
            for n_s in (10000, 25000, 100000, 250000, 500000, 1000000):
                specs.append(
                    {
                        "regime_tag": "scale_n_real",
                        "dataset_name": "covtype_1m",
                        "dataset_tag": "covtype_1m",
                        "k": 20,
                        "d_embed": None,
                        "max_n": n_s,
                        "metrics": eff_m,
                    }
                )

    if suite in ("1m", "publication"):
        m_1m = ["euclidean", "manhattan"] if metrics is None else [m for m in ("euclidean", "manhattan", "sqeuclidean") if m in metrics]
        if m_1m:
            specs.append(
                {
                    "regime_tag": "scale_1m_real",
                    "dataset_name": "covtype_1m",
                    "dataset_tag": "covtype_1m",
                    "k": 20,
                    "d_embed": None,
                    "max_n": 5000 if quick else None,
                    "metrics": m_1m,
                }
            )

    return specs


def _aggregate_summary(
    suite: str,
    records: list[dict[str, Any]],
    record_metas: list[dict[str, Any]],
    threads: int,
) -> list[dict[str, Any]]:
    """Aggregate per-repeat records into multi-seed mean ± std + median publication summary."""
    # Map (regime_tag, dataset_tag, n, k, d, metric, repeat) -> highs_ilp oracle TD
    ilp_by_cell_rep: dict[tuple[Any, ...], float] = {}
    for rec in records:
        if (
            rec["method"] == "highs_ilp"
            and rec["status"] == "ok"
            and rec["valid_medoids"]
            and rec["oracle_total_deviation"] is not None
        ):
            key = (
                rec["regime_tag"],
                rec["dataset_tag"],
                rec["n"],
                rec["k"],
                rec["d"],
                rec["metric"],
                rec["repeat"],
            )
            ilp_by_cell_rep[key] = float(rec["oracle_total_deviation"])

    groups: dict[tuple[Any, ...], list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    group_order: list[tuple[Any, ...]] = []
    for rec, meta in zip(records, record_metas):
        gkey = (
            rec["dataset_tag"],
            rec["regime_tag"],
            rec["n"],
            rec["k"],
            rec["d"],
            rec["metric"],
            rec["weighted"],
            rec["method"],
        )
        if gkey not in groups:
            groups[gkey] = []
            group_order.append(gkey)
        groups[gkey].append((rec, meta))

    summaries: list[dict[str, Any]] = []
    for gkey in group_order:
        items = groups[gkey]
        dtag, rtag, n, k, d, metric, weighted, method = gkey
        ok_items = [(r, m) for r, m in items if r["status"] == "ok" and r["valid_medoids"]]
        statuses = [r["status"] for r, _ in items]
        if len(ok_items) == len(items):
            agg_status = "ok"
        elif ok_items:
            agg_status = f"partial({len(ok_items)}/{len(items)})"
        else:
            agg_status = statuses[0]

        is_ref = any(bool(m.get("is_reference", False)) for _, m in items) or _is_reference_method(method)

        if ok_items:
            tds = [float(r["oracle_total_deviation"]) for r, _ in ok_items]
            e2e = [float(r["wall_time_sec"]) for r, _ in ok_items]
            sol = [
                float(r["solver_only_time_sec"]) if r["solver_only_time_sec"] is not None else float(r["wall_time_sec"])
                for r, _ in ok_items
            ]
            dst = [float(r["dist_matrix_time_sec"] or 0.0) for r, _ in ok_items]
            evals = [float(r["n_distance_evals"]) for r, _ in ok_items]
            gaps = [float(r["rel_gap_pct"]) for r, _ in ok_items if r["rel_gap_pct"] is not None]

            ilp_gaps: list[float] = []
            for r, _ in ok_items:
                ck = (r["regime_tag"], r["dataset_tag"], r["n"], r["k"], r["d"], r["metric"], r["repeat"])
                ilp_td = ilp_by_cell_rep.get(ck)
                if ilp_td is not None and ilp_td > 0:
                    ilp_gaps.append(100.0 * (float(r["oracle_total_deviation"]) - ilp_td) / ilp_td)

            dual_lbs = [
                float(m["dual_lower_bound"])
                for _, m in ok_items
                if m.get("dual_lower_bound") is not None and np.isfinite(m["dual_lower_bound"])
            ]
            dual_gaps = [
                float(m["duality_gap"])
                for _, m in ok_items
                if m.get("duality_gap") is not None and np.isfinite(m["duality_gap"])
            ]
            rss_vals = [
                float(m["peak_rss_mb"])
                for _, m in ok_items
                if m.get("peak_rss_mb") is not None
            ]
            gpu_vals = [float(r["peak_gpu_mem_mb"] or 0.0) for r, _ in ok_items]
            tiers = [str(m.get("guarantee_tier", "")) for _, m in ok_items if m.get("guarantee_tier")]

            mean_td = float(statistics.mean(tds))
            std_td = float(statistics.pstdev(tds)) if len(tds) > 1 else 0.0
            median_td = float(statistics.median(tds))
            min_td = float(min(tds))

            mean_e2e = float(statistics.mean(e2e))
            std_e2e = float(statistics.pstdev(e2e)) if len(e2e) > 1 else 0.0
            median_e2e = float(statistics.median(e2e))

            mean_sol = float(statistics.mean(sol))
            std_sol = float(statistics.pstdev(sol)) if len(sol) > 1 else 0.0
            mean_dst = float(statistics.mean(dst))
            mean_evals = float(statistics.mean(evals))
            rel_gap = float(statistics.mean(gaps)) if gaps else None
            rel_gap_ilp = float(statistics.mean(ilp_gaps)) if ilp_gaps else None
            dual_lb = float(statistics.mean(dual_lbs)) if dual_lbs else None
            dual_gap = float(statistics.mean(dual_gaps)) if dual_gaps else None
            peak_rss = float(max(rss_vals)) if rss_vals else None
            peak_gpu = float(max(gpu_vals)) if gpu_vals else 0.0
            guarantee_tier = tiers[0] if tiers else _infer_guarantee_tier(method, ok_items[0][0]["regime_used"], None)
            seed_stats = {
                "seeds": [int(r["repeat"]) for r, _ in items],
                "tds": [float(r["oracle_total_deviation"]) if r["oracle_total_deviation"] is not None else None for r, _ in items],
                "end_to_end_times_s": [float(r["wall_time_sec"]) if r["wall_time_sec"] is not None else None for r, _ in items],
                "solver_only_times_s": [float(r["solver_only_time_sec"]) if r["solver_only_time_sec"] is not None else None for r, _ in items],
                "peak_rss_mbs": [float(m["peak_rss_mb"]) if m.get("peak_rss_mb") is not None else None for _, m in items],
            }
        else:
            rss_vals = [float(m["peak_rss_mb"]) for _, m in items if m.get("peak_rss_mb") is not None]
            mean_td = std_td = median_td = min_td = None
            mean_e2e = std_e2e = median_e2e = mean_sol = std_sol = mean_dst = None
            mean_evals = rel_gap = rel_gap_ilp = dual_lb = dual_gap = None
            peak_rss = float(max(rss_vals)) if rss_vals else None
            peak_gpu = 0.0
            guarantee_tier = _infer_guarantee_tier(method, "", None)
            seed_stats = {
                "seeds": [int(r["repeat"]) for r, _ in items],
                "tds": [None for _ in items],
                "end_to_end_times_s": [None for _ in items],
                "solver_only_times_s": [None for _ in items],
                "peak_rss_mbs": [float(m["peak_rss_mb"]) if m.get("peak_rss_mb") is not None else None for _, m in items],
            }

        summaries.append(
            {
                "suite": suite,
                "dataset_tag": dtag,
                "regime_tag": rtag,
                "n": int(n),
                "k": int(k),
                "d": int(d),
                "metric": metric,
                "weighted": bool(weighted),
                "method": method,
                "is_reference": is_ref,
                "threads": int(threads),
                "repeats": len(items),
                "status": agg_status,
                "valid_rate": float(len(ok_items) / max(1, len(items))),
                "mean_td": mean_td,
                "std_td": std_td,
                "median_td": median_td,
                "min_td": min_td,
                "mean_end_to_end_time_s": mean_e2e,
                "std_end_to_end_time_s": std_e2e,
                "median_end_to_end_time_s": median_e2e,
                "mean_solver_only_time_s": mean_sol,
                "std_solver_only_time_s": std_sol,
                "mean_dist_matrix_time_s": mean_dst,
                "rel_gap_pct": rel_gap,
                "rel_gap_vs_ilp_pct": rel_gap_ilp,
                "dual_lower_bound": dual_lb,
                "duality_gap": dual_gap,
                "guarantee_tier": guarantee_tier,
                "peak_rss_mb": peak_rss,
                "peak_gpu_mem_mb": peak_gpu,
                "mean_n_evals": mean_evals,
                "seed_stats": seed_stats,
            }
        )

    return summaries


def _build_publication_meta(
    *,
    threads: int,
    timeout_sec: int,
    isolated: bool,
) -> dict[str, Any]:
    import torch

    cuda_avail = bool(torch.cuda.is_available())
    gpu_name = str(torch.cuda.get_device_name(0)) if cuda_avail else None
    try:
        from fastmedoid import get_backend_info

        backend_info = get_backend_info()
    except Exception:
        backend_info = {}

    vm = psutil.virtual_memory()
    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "threads": int(threads),
        "timeout_sec": int(timeout_sec),
        "isolated": bool(isolated),
        "cuda_available": cuda_avail,
        "gpu_name": gpu_name,
        "total_ram_gb": round(float(vm.total) / (1024.0**3), 2),
        "oom_guard_cap_gb": round(float(_oom_guard_cap_bytes(vm.available)) / (1024.0**3), 2),
        "live_rss_limit_gb": round(float(_live_rss_limit_bytes()) / (1024.0**3), 2),
        "fastmedoid_backend_info": backend_info,
    }


def write_csv_report(report: dict[str, Any], csv_path: Path) -> None:
    """Write machine-readable CSV summary (and per-record CSV sibling when summary exists)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_rows = report.get("summary")
    records = report.get("records", [])

    if isinstance(summary_rows, list) and summary_rows:
        fieldnames = [k for k in summary_rows[0].keys() if k != "seed_stats"]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in summary_rows:
                writer.writerow({k: row.get(k) for k in fieldnames})
        records_path = csv_path.with_name(f"{csv_path.stem}_records.csv")
        if records:
            r_fields = list(records[0].keys())
            with records_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=r_fields)
                writer.writeheader()
                for row in records:
                    writer.writerow(row)
    elif records:
        r_fields = list(records[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=r_fields)
            writer.writeheader()
            for row in records:
                writer.writerow(row)


def run_benchmark_suite(
    regimes: str = "all",
    n_list: Optional[list[int]] = None,
    k_list: Optional[list[int]] = None,
    d_list: Optional[list[int]] = None,
    metrics: Optional[list[str]] = None,
    methods: Optional[list[str]] = None,
    repeats: int = 1,
    seed: int = 42,
    max_dense_n: int = 5000,
    quick: bool = False,
    suite: str = "standard",
    measure_memory: bool = False,
    *,
    isolated: bool = False,
    threads: int = 8,
    timeout_sec: Optional[int] = None,
    max_ilp_n: Optional[int] = None,
    publication: bool = False,
    datasets: Optional[list[str]] = None,
    auto_large_repeats: Optional[int] = None,
) -> dict[str, Any]:
    """Programmatic entry point for running multi-regime k-medoids benchmarks."""
    if methods is not None:
        selected_methods = list(methods)
    elif suite == "1t":
        selected_methods = list(DEFAULT_1T_METHODS)
    elif suite in ("realworld", "scaling", "1m", "publication"):
        selected_methods = list(DEFAULT_PUBLICATION_METHODS)
    elif quick and suite == "standard":
        selected_methods = list(DEFAULT_QUICK_METHODS)
    else:
        selected_methods = [m for m in LEGACY_AVAILABLE_METHODS if m != "highs_ilp"]

    if metrics is not None:
        for m in metrics:
            if m not in SUPPORTED_METRICS:
                raise ValueError(f"Unsupported metric {m!r}; valid={SUPPORTED_METRICS}")
    for m in selected_methods:
        if m not in AVAILABLE_METHODS:
            raise ValueError(f"Unknown method {m!r}; valid={AVAILABLE_METHODS}")

    eff_threads = max(1, int(threads))
    eff_timeout = (
        int(timeout_sec)
        if timeout_sec is not None
        else (300 if suite == "1m" else 120)
    )
    eff_max_ilp_n = (
        int(max_ilp_n)
        if max_ilp_n is not None
        else (300 if suite == "publication" else 40)
    )

    workloads = _build_workloads_for_suite(
        suite=suite,
        regimes=regimes,
        n_list=n_list,
        k_list=k_list,
        d_list=d_list,
        metrics=metrics,
        quick=quick,
    )
    rw_specs = _build_realworld_workload_specs(
        suite=suite,
        quick=quick,
        metrics=metrics,
        datasets=datasets,
    )

    warmed_up: set[tuple[str, str]] = set()
    all_records: list[dict[str, Any]] = []
    all_record_metas: list[dict[str, Any]] = []
    seen_metrics: list[str] = []
    seen_cells: set[tuple[str, str, int, int, int, str]] = set()

    def _finalize_cell_repeat(
        cell_records: list[dict[str, Any]],
        cell_metas: list[dict[str, Any]],
    ) -> None:
        ok_costs = [
            r["oracle_total_deviation"]
            for r in cell_records
            if r["status"] == "ok" and r["valid_medoids"]
        ]
        best_cost = min(ok_costs) if ok_costs else None
        fp1_costs = [
            r["oracle_total_deviation"]
            for r in cell_records
            if r["method"] == "fast_pam1" and r["status"] == "ok" and r["valid_medoids"]
        ]
        fp1_cost = fp1_costs[0] if fp1_costs else None

        for r, m_meta in zip(cell_records, cell_metas):
            if r["status"] == "ok" and r["valid_medoids"] and best_cost is not None:
                if best_cost > 0:
                    r["rel_gap_pct"] = 100.0 * (r["oracle_total_deviation"] - best_cost) / best_cost
                elif r["oracle_total_deviation"] == 0.0:
                    r["rel_gap_pct"] = 0.0
            if r["status"] == "ok" and r["valid_medoids"] and fp1_cost and fp1_cost > 0:
                r["rel_gap_vs_fast_pam1_pct"] = (
                    100.0 * (r["oracle_total_deviation"] - fp1_cost) / fp1_cost
                )
            all_records.append(r)
            all_record_metas.append(m_meta)

    def _run_cell(
        regime_tag: str,
        dataset_tag: str,
        n: int,
        k: int,
        d: int,
        metric: str,
        X: np.ndarray,
        sample_weight: Optional[np.ndarray],
        is_metric: Optional[bool],
        rep: int,
        run_seed: int,
    ) -> None:
        cell_timeout = max(eff_timeout, 300) if n >= 250_000 and timeout_sec is None else eff_timeout
        cell_records: list[dict[str, Any]] = []
        cell_metas: list[dict[str, Any]] = []

        if isolated:
            with tempfile.TemporaryDirectory(prefix="fastmedoid_cell_") as cell_tmp:
                shared_npz = Path(cell_tmp) / "shared.npz"
                save_dict: dict[str, Any] = {"X": X}
                if sample_weight is not None:
                    save_dict["sample_weight"] = sample_weight
                np.savez(shared_npz, **save_dict)
                for method in selected_methods:
                    rec_meta: dict[str, Any] = {}
                    rec = _run_single_method(
                        method=method,
                        X=X,
                        k=k,
                        metric=metric,
                        seed=run_seed,
                        max_dense_n=max_dense_n,
                        max_ilp_n=eff_max_ilp_n,
                        sample_weight=sample_weight,
                        is_metric=is_metric,
                        dataset_tag=dataset_tag,
                        measure_memory=measure_memory,
                        warmed_up=warmed_up,
                        threads=eff_threads,
                        isolated=True,
                        timeout_sec=cell_timeout,
                        extra_meta=rec_meta,
                        pre_saved_npz=shared_npz,
                    )
                    rec["regime_tag"] = regime_tag
                    rec["repeat"] = rep
                    cell_records.append(rec)
                    cell_metas.append(rec_meta)
        else:
            for method in selected_methods:
                rec_meta = {}
                rec = _run_single_method(
                    method=method,
                    X=X,
                    k=k,
                    metric=metric,
                    seed=run_seed,
                    max_dense_n=max_dense_n,
                    max_ilp_n=eff_max_ilp_n,
                    sample_weight=sample_weight,
                    is_metric=is_metric,
                    dataset_tag=dataset_tag,
                    measure_memory=measure_memory,
                    warmed_up=warmed_up,
                    threads=eff_threads,
                    isolated=False,
                    timeout_sec=cell_timeout,
                    extra_meta=rec_meta,
                )
                rec["regime_tag"] = regime_tag
                rec["repeat"] = rep
                cell_records.append(rec)
                cell_metas.append(rec_meta)

        _finalize_cell_repeat(cell_records, cell_metas)

    def _emit_precomputed_oom_skip(
        regime_tag: str,
        dataset_tag: str,
        n: int,
        k: int,
        d: int,
        metric: str,
        rep: int,
    ) -> None:
        is_weighted = dataset_tag == "pareto_heavy_weights"
        eff_d = n if metric == "precomputed" else d
        for method in selected_methods:
            all_records.append(
                {
                    "n": n,
                    "k": k,
                    "d": eff_d,
                    "metric": metric,
                    "method": method,
                    "dataset_tag": dataset_tag,
                    "weighted": is_weighted,
                    "status": "skipped_o_n2_memory_cap",
                    "oracle_total_deviation": None,
                    "reported_total_deviation": None,
                    "reported_vs_oracle_diff": None,
                    "rel_gap_pct": None,
                    "rel_gap_vs_fast_pam1_pct": None,
                    "wall_time_sec": None,
                    "dist_matrix_time_sec": None,
                    "solver_only_time_sec": None,
                    "peak_cpu_mem_mb": None,
                    "peak_gpu_mem_mb": 0.0,
                    "valid_medoids": False,
                    "regime_used": "",
                    "n_distance_evals": 0,
                    "regime_tag": regime_tag,
                    "repeat": rep,
                }
            )
            all_record_metas.append(
                {
                    "is_reference": _is_reference_method(method),
                    "guarantee_tier": _infer_guarantee_tier(method, "", None),
                    "peak_rss_mb": 0.0,
                }
            )

    # 1. Synthetic & scaling workloads
    for regime_tag, dataset_tag, n, k, d, cell_metrics in workloads:
        if k >= n:
            continue
        cell_reps = (
            min(repeats, auto_large_repeats)
            if (auto_large_repeats is not None and n >= 50_000)
            else repeats
        )
        for metric in cell_metrics:
            cell_key = (regime_tag, dataset_tag, n, k, d, metric)
            if suite == "publication" and cell_key in seen_cells:
                continue
            seen_cells.add(cell_key)
            if metric not in seen_metrics:
                seen_metrics.append(metric)
            if metric == "precomputed" or dataset_tag == "asymmetric_precomputed":
                avail_ram = int(psutil.virtual_memory().available)
                if n > max_dense_n or (8 * n * n) > int(0.4 * avail_ram):
                    for rep in range(cell_reps):
                        _emit_precomputed_oom_skip(regime_tag, dataset_tag, n, k, d, metric, rep)
                    continue

            if isolated and cell_reps > 1:
                cell_timeout = max(eff_timeout, 300) if n >= 250_000 and timeout_sec is None else eff_timeout
                with tempfile.TemporaryDirectory(prefix="fastmedoid_cellbatch_") as cell_tmp:
                    tmp_path = Path(cell_tmp)
                    repeat_specs: list[tuple[int, int, Path]] = []
                    eff_d = d
                    eff_weighted = False
                    eff_is_metric: Optional[bool] = None
                    for rep in range(cell_reps):
                        run_seed = seed + rep
                        X_rep, sample_weight, is_metric = generate_hard_workload(
                            dataset_tag=dataset_tag,
                            n=n,
                            k=k,
                            d=d,
                            metric=metric,
                            seed=run_seed,
                        )
                        if metric == "precomputed" and dataset_tag != "asymmetric_precomputed":
                            X_rep = _compute_exact_distance_matrix(X_rep, "euclidean")
                            is_metric = True
                        eff_d = int(X_rep.shape[1])
                        eff_weighted = sample_weight is not None
                        eff_is_metric = is_metric
                        rep_npz = tmp_path / f"in_{rep}.npz"
                        save_dict: dict[str, Any] = {"X": X_rep}
                        if sample_weight is not None:
                            save_dict["sample_weight"] = sample_weight
                        np.savez(rep_npz, **save_dict)
                        repeat_specs.append((rep, run_seed, rep_npz))
                        del X_rep

                    by_rep_recs: dict[int, list[dict[str, Any]]] = {r: [] for r in range(cell_reps)}
                    by_rep_metas: dict[int, list[dict[str, Any]]] = {r: [] for r in range(cell_reps)}
                    for method in selected_methods:
                        batch_out = _run_isolated_batch_repeats(
                            method=method,
                            n=n,
                            k=k,
                            d=eff_d,
                            metric=metric,
                            is_weighted=eff_weighted,
                            is_metric=eff_is_metric,
                            dataset_tag=dataset_tag,
                            regime_tag=regime_tag,
                            max_dense_n=max_dense_n,
                            max_ilp_n=eff_max_ilp_n,
                            measure_memory=measure_memory,
                            threads=eff_threads,
                            timeout_sec=cell_timeout,
                            repeat_specs=repeat_specs,
                        )
                        for rec, meta in batch_out:
                            rep_i = int(rec["repeat"])
                            by_rep_recs[rep_i].append(rec)
                            by_rep_metas[rep_i].append(meta)
                    for rep in range(cell_reps):
                        _finalize_cell_repeat(by_rep_recs[rep], by_rep_metas[rep])
            else:
                for rep in range(cell_reps):
                    run_seed = seed + rep
                    X, sample_weight, is_metric = generate_hard_workload(
                        dataset_tag=dataset_tag,
                        n=n,
                        k=k,
                        d=d,
                        metric=metric,
                        seed=run_seed,
                    )
                    if metric == "precomputed" and dataset_tag != "asymmetric_precomputed":
                        X = _compute_exact_distance_matrix(X, "euclidean")
                        is_metric = True
                    _run_cell(
                        regime_tag=regime_tag,
                        dataset_tag=dataset_tag,
                        n=n,
                        k=k,
                        d=int(X.shape[1]),
                        metric=metric,
                        X=X,
                        sample_weight=sample_weight,
                        is_metric=is_metric,
                        rep=rep,
                        run_seed=run_seed,
                    )

    # 2. Real-world domain & 1M real-data workloads
    if rw_specs:
        rw_mod = _get_realworld_datasets()
    for spec in rw_specs:
        ds_name = str(spec["dataset_name"])
        dtag = str(spec["dataset_tag"])
        rtag = str(spec["regime_tag"])
        k_val = int(spec["k"])
        d_embed = spec.get("d_embed")
        max_n = spec.get("max_n")
        for metric in spec["metrics"]:
            if metric not in seen_metrics:
                seen_metrics.append(metric)
            ds_meta_spec = rw_mod.AVAILABLE_DATASETS[ds_name]
            is_metric = ds_meta_spec["is_metric"] if metric == ds_meta_spec["metric"] else (
                metric in ("euclidean", "manhattan", "chebyshev")
            )
            X_rw, ds_meta = rw_mod.load_realworld_dataset(
                ds_name,
                max_n=max_n,
                d_embed=d_embed,
                standardize=(metric not in ("precomputed", "cosine")),
                seed=seed,
                download=False,
            )
            n_rw, d_rw = X_rw.shape
            if k_val >= n_rw:
                continue
            cell_key = (rtag, dtag, int(n_rw), int(k_val), int(d_rw), metric)
            if suite == "publication" and cell_key in seen_cells:
                continue
            seen_cells.add(cell_key)
            cell_reps = (
                min(repeats, auto_large_repeats)
                if (auto_large_repeats is not None and n_rw >= 50_000)
                else repeats
            )
            if metric == "precomputed":
                avail_ram = int(psutil.virtual_memory().available)
                if n_rw > max_dense_n or (8 * n_rw * n_rw) > int(0.4 * avail_ram):
                    for rep in range(cell_reps):
                        _emit_precomputed_oom_skip(rtag, dtag, int(n_rw), k_val, int(d_rw), metric, rep)
                    continue

            eff_is_metric = ds_meta.get("is_metric", is_metric) if metric == ds_meta["metric"] else is_metric
            if isolated and cell_reps > 1:
                cell_timeout = max(eff_timeout, 300) if n_rw >= 250_000 and timeout_sec is None else eff_timeout
                with tempfile.TemporaryDirectory(prefix="fastmedoid_rwbatch_") as cell_tmp:
                    shared_rw_npz = Path(cell_tmp) / "shared_rw.npz"
                    np.savez(shared_rw_npz, X=X_rw)
                    repeat_specs = [(rep, seed + rep, shared_rw_npz) for rep in range(cell_reps)]
                    by_rep_recs = {r: [] for r in range(cell_reps)}
                    by_rep_metas = {r: [] for r in range(cell_reps)}
                    for method in selected_methods:
                        batch_out = _run_isolated_batch_repeats(
                            method=method,
                            n=int(n_rw),
                            k=k_val,
                            d=int(d_rw),
                            metric=metric,
                            is_weighted=False,
                            is_metric=eff_is_metric,
                            dataset_tag=dtag,
                            regime_tag=rtag,
                            max_dense_n=max_dense_n,
                            max_ilp_n=eff_max_ilp_n,
                            measure_memory=measure_memory,
                            threads=eff_threads,
                            timeout_sec=cell_timeout,
                            repeat_specs=repeat_specs,
                        )
                        for rec, meta in batch_out:
                            rep_i = int(rec["repeat"])
                            by_rep_recs[rep_i].append(rec)
                            by_rep_metas[rep_i].append(meta)
                    for rep in range(cell_reps):
                        _finalize_cell_repeat(by_rep_recs[rep], by_rep_metas[rep])
            else:
                for rep in range(cell_reps):
                    run_seed = seed + rep
                    _run_cell(
                        regime_tag=rtag,
                        dataset_tag=dtag,
                        n=int(n_rw),
                        k=k_val,
                        d=int(d_rw),
                        metric=metric,
                        X=X_rw,
                        sample_weight=None,
                        is_metric=eff_is_metric,
                        rep=rep,
                        run_seed=run_seed,
                    )

    result: dict[str, Any] = {
        "config": {
            "suite": suite,
            "regimes": regimes,
            "quick": quick,
            "metrics": metrics if metrics is not None else seen_metrics,
            "methods": selected_methods,
            "repeats": repeats,
            "seed": seed,
            "max_dense_n": max_dense_n,
            "measure_memory": measure_memory,
        },
        "records": all_records,
    }

    emit_extended = (
        repeats > 1
        or publication
        or suite in ("realworld", "scaling", "1m", "1t", "publication")
    )
    if emit_extended:
        result["summary"] = _aggregate_summary(
            suite=suite,
            records=all_records,
            record_metas=all_record_metas,
            threads=eff_threads,
        )
        result["publication_meta"] = _build_publication_meta(
            threads=eff_threads,
            timeout_sec=eff_timeout,
            isolated=isolated,
        )

    return result


def consolidate_publication_reports(
    bench_dir: Path = _THIS_DIR,
    suite_names: tuple[str, ...] = ("standard", "hard", "large", "realworld", "1m", "scaling", "1t"),
) -> dict[str, Any]:
    """Consolidate per-suite benchmark JSON reports into a publication archive."""
    all_records: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    seen_metrics: list[str] = []
    seen_methods: list[str] = []
    suite_record_counts: dict[str, int] = {}
    suite_summary_counts: dict[str, int] = {}
    included_suites: list[str] = []

    for sname in suite_names:
        fpath = bench_dir / f"results_{sname}.json"
        if not fpath.is_file():
            continue
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        recs = list(payload.get("records", []))
        sums = list(payload.get("summary", []))
        included_suites.append(sname)
        suite_record_counts[sname] = len(recs)
        suite_summary_counts[sname] = len(sums)
        all_records.extend(recs)
        all_summaries.extend(sums)
        for m in payload.get("config", {}).get("metrics", []):
            if m not in seen_metrics:
                seen_metrics.append(m)
        for meth in payload.get("config", {}).get("methods", []):
            if meth not in seen_methods:
                seen_methods.append(meth)

    pub_meta = _build_publication_meta(threads=8, timeout_sec=300, isolated=True)
    pub_meta["suites_included"] = included_suites
    pub_meta["suite_record_counts"] = suite_record_counts
    pub_meta["suite_summary_counts"] = suite_summary_counts
    pub_meta["threads_variants"] = [8, 1]

    return _sanitize_json_value(
        {
            "config": {
                "suite": "publication",
                "regimes": "all",
                "quick": False,
                "metrics": seen_metrics,
                "methods": seen_methods,
                "repeats": 5,
                "seed": 42,
                "max_dense_n": 5000,
                "measure_memory": False,
            },
            "records": all_records,
            "summary": all_summaries,
            "publication_meta": pub_meta,
        }
    )


def format_summary_table(records: list[dict[str, Any]]) -> str:
    header = (
        f"{'Regime':<14} {'Dataset':<22} {'n':>7} {'k':>4} {'d':>4} {'Metric':<11} {'W':<1} {'Method':<30} "
        f"{'Status':<26} {'OracleCost':>12} {'Gap%':>7} {'Time(s)':>9} {'Solve(s)':>9} {'Mem(MB)':>8}"
    )
    lines = [header, "-" * len(header)]
    for r in records:
        cost_s = f"{r['oracle_total_deviation']:.4f}" if r["oracle_total_deviation"] is not None else "-"
        gap_s = f"{r['rel_gap_pct']:.2f}" if r["rel_gap_pct"] is not None else "-"
        time_s = f"{r['wall_time_sec']:.4f}" if r["wall_time_sec"] is not None else "-"
        solve_s = (
            f"{r['solver_only_time_sec']:.4f}"
            if r.get("solver_only_time_sec") is not None
            else "-"
        )
        mem_val = (
            r["peak_gpu_mem_mb"]
            if r["method"] in ("geobandit_cuda", "fastmedoid_cuda")
            else r["peak_cpu_mem_mb"]
        )
        mem_s = f"{mem_val:.2f}" if mem_val is not None else "-"
        w_s = "Y" if r.get("weighted") else "N"
        raw_status = str(r["status"])
        disp_status = "N/A" if raw_status == "skipped_metric_unsupported" else raw_status
        lines.append(
            f"{str(r.get('regime_tag', ''))[:14]:<14} {str(r.get('dataset_tag', 'gaussian_blobs'))[:22]:<22} "
            f"{r['n']:>7} {r['k']:>4} {r['d']:>4} {r['metric']:<11} {w_s:<1} "
            f"{str(r['method'])[:30]:<30} {disp_status[:26]:<26} {cost_s:>12} {gap_s:>7} {time_s:>9} {solve_s:>9} {mem_s:>8}"
        )
    return "\n".join(lines)


def _parse_int_csv(raw: Optional[str]) -> Optional[list[int]]:
    if raw is None:
        return None
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_csv(raw: Optional[str]) -> Optional[list[str]]:
    if raw is None:
        return None
    return [x.strip() for x in raw.split(",") if x.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-regime k-medoids benchmark runner for FastMedoid."
    )
    parser.add_argument(
        "--suite",
        default="standard",
        choices=SUITE_CHOICES,
        help="Benchmark suite: standard, hard, large, all, realworld, scaling, 1m, or publication (default: standard)",
    )
    parser.add_argument(
        "--regimes",
        default="all",
        help="Comma-separated regimes for standard suite: all,small,medium,high_k,large (default: all)",
    )
    parser.add_argument("--n-list", default=None, help="Comma-separated n sizes (e.g. 500,5000,25000,100000)")
    parser.add_argument("--k-list", default=None, help="Comma-separated k values (e.g. 5,20,100)")
    parser.add_argument("--d-list", default=None, help="Comma-separated feature dimensions (e.g. 16,128)")
    parser.add_argument(
        "--metrics",
        default=None,
        help=f"Comma-separated metrics from {','.join(SUPPORTED_METRICS)}",
    )
    parser.add_argument(
        "--methods",
        default=None,
        help=f"Comma-separated methods from {','.join(AVAILABLE_METHODS)} (or 'all')",
    )
    parser.add_argument(
        "--datasets",
        default=None,
        help="Comma-separated real-world dataset names for --suite realworld",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Optional filter for FastMedoid/GeoBandit device runs",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Repeats per workload cell (defaults to 1 on synthetic, 5/3 on realworld/scaling/1m/publication)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed")
    parser.add_argument("--max-dense-n", type=int, default=5000, help="O(n^2) memory safety threshold")
    parser.add_argument("--max-ilp-n", type=int, default=None, help="HiGHS ILP n cap (default: 40, 300 on publication)")
    parser.add_argument("--threads", type=int, default=8, help="Pinned thread count for Rayon/OpenMP/BLAS/kmedoids (default: 8)")
    parser.add_argument("--timeout", type=int, default=None, help="Hard per-run subprocess timeout in seconds (default: 120, 300 on 1m)")
    parser.add_argument("--isolated", action="store_true", help="Run each solver in a thread-pinned isolated subprocess with RSS OOM_GUARD & TIMEOUT")
    parser.add_argument("--publication", action="store_true", help="Emit top-level publication summary & environment metadata")
    parser.add_argument(
        "--measure-memory",
        action="store_true",
        help="Run a separate untimed tracemalloc pass for peak Python allocation without contaminating wall_time_sec",
    )
    parser.add_argument("--output-json", default=None, help="Optional path to write JSON benchmark report")
    parser.add_argument("--output-csv", default=None, help="Optional path to write CSV benchmark summary")
    parser.add_argument("--quick", action="store_true", help="Fast smoke preset")
    parser.add_argument(
        "--consolidate",
        action="store_true",
        help="Consolidate saved results_{standard,hard,large,realworld,1m,scaling,1t}.json into publication JSON/CSV",
    )

    # Hidden internal flags for isolated subprocess worker execution
    parser.add_argument("--worker-mode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-in", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-meta", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-batch", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-spec", default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.worker_batch:
        if not args.worker_spec:
            parser.error("--worker-batch requires --worker-spec")
            return 2
        return _run_worker_batch_entrypoint(args.worker_spec)

    if args.worker_mode:
        if not (args.worker_in and args.worker_meta and args.worker_out):
            parser.error("--worker-mode requires --worker-in, --worker-meta, and --worker-out")
            return 2
        return _run_worker_entrypoint(args.worker_in, args.worker_meta, args.worker_out)

    if args.consolidate:
        report = consolidate_publication_reports(_THIS_DIR)
        out_json = Path(args.output_json or (_THIS_DIR / "results_publication.json"))
        out_csv = Path(args.output_csv or (_THIS_DIR / "results_publication.csv"))
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        write_csv_report(report, out_csv)
        print(
            f"Consolidated {len(report['records'])} records & {len(report['summary'])} summary rows "
            f"across {report['publication_meta']['suites_included']} -> {out_json} and {out_csv}"
        )
        return 0

    methods = _parse_str_csv(args.methods)
    if methods == ["all"]:
        methods = list(AVAILABLE_METHODS)
    elif methods is None and args.device == "cpu":
        methods = [
            m
            for m in (DEFAULT_PUBLICATION_METHODS if args.suite in ("realworld", "scaling", "1m", "publication") else LEGACY_AVAILABLE_METHODS)
            if m not in ("geobandit_cuda", "fastmedoid_cuda", "highs_ilp")
        ]
    elif methods is None and args.device == "cuda":
        methods = ["fastmedoid_cuda", "geobandit_cuda", "fast_pam1", "clara", "bandit_pam"]

    if args.repeats is None:
        if args.suite in ("realworld", "scaling", "1m", "1t", "publication") and not args.quick:
            eff_repeats = 5 if args.suite != "1t" else 3
            auto_large_repeats: Optional[int] = 3
        else:
            eff_repeats = 1
            auto_large_repeats = None
    else:
        eff_repeats = int(args.repeats)
        auto_large_repeats = None

    try:
        report = run_benchmark_suite(
            regimes=args.regimes,
            n_list=_parse_int_csv(args.n_list),
            k_list=_parse_int_csv(args.k_list),
            d_list=_parse_int_csv(args.d_list),
            metrics=_parse_str_csv(args.metrics),
            methods=methods,
            repeats=eff_repeats,
            seed=args.seed,
            max_dense_n=args.max_dense_n,
            quick=args.quick,
            suite=args.suite,
            measure_memory=args.measure_memory,
            isolated=args.isolated,
            threads=args.threads,
            timeout_sec=args.timeout,
            max_ilp_n=args.max_ilp_n,
            publication=args.publication,
            datasets=_parse_str_csv(args.datasets),
            auto_large_repeats=auto_large_repeats,
        )
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    print(format_summary_table(report["records"]))

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(_sanitize_json_value(report), indent=2, allow_nan=False),
            encoding="utf-8",
        )
        print(f"\nWrote JSON report to {out_path}")

    if args.output_csv:
        csv_path = Path(args.output_csv)
        write_csv_report(report, csv_path)
        print(f"Wrote CSV report to {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
