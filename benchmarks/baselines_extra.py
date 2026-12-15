# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Extended 4-tier k-medoids baseline wrappers, helpers, and registry for Milestone M7.

Provides unified, fairness-enforced wrappers across:
1. FastMedoid Family (`fastmedoid_cpu`, `fastmedoid_cuda`, `fastmedoid_certified`,
   `fastmedoid_v2_python`)
2. Recent Academic SOTA (`kmedoids_fasterpam_random`, `kmedoids_fasterpam_build`,
   `kmedoids_fastpam1`, `kmedoids_pam`, `kmedoids_fasterclara`, `onebatch`,
   `bandit_pam_ref`, `bandit_pam_pp_ref`, `coreset_fasterpam`)
3. Industry & Production Workhorses (`faiss_kmeans_snap`, `sklearn_kmeans_snap`,
   `sklearn_minibatch_kmeans_snap`, `kmeans_plus_snap`, `sklearn_extra_kmedoids`,
   `kmedoids_alternating`, `pyclustering_pam`, `pamae_ref`)
4. Classical & Exact Oracles metadata (`classic_pam`, `fast_pam1`, `faster_pam`,
   `park_jun`, `clara`, `clarans`, `highs_ilp`)

All wrappers strictly evaluate on Total Deviation (TD), enforce distinct medoid
indices in `[0, n)`, track `dist_matrix_time_sec`, `solver_only_time_sec`, and
`end_to_end_time_sec`, and cleanly tag `[Reference]` implementations with
`is_reference=True`.
"""

from dataclasses import dataclass, fields as dc_fields
import inspect
import math
import time
from typing import Any, Callable, Optional

import numpy as np
from scipy.spatial.distance import cdist

try:
    import numba as nb
except ImportError:  # pragma: no cover
    nb = None


ALL_METRICS: tuple[str, ...] = (
    "euclidean",
    "sqeuclidean",
    "manhattan",
    "chebyshev",
    "cosine",
    "precomputed",
)
FEATURE_METRICS: tuple[str, ...] = (
    "euclidean",
    "sqeuclidean",
    "manhattan",
    "chebyshev",
    "cosine",
)
KMEANS_SUPPORTED_METRICS: frozenset[str] = frozenset(
    {"euclidean", "sqeuclidean", "cosine"}
)

_METRIC_CODES: dict[str, int] = {
    "manhattan": 0,
    "chebyshev": 1,
    "euclidean": 2,
    "sqeuclidean": 3,
    "cosine": 4,
}


class UnsupportedMetricError(ValueError):
    """Raised when a baseline method does not support the requested dissimilarity metric."""


class UnsupportedWeightsError(ValueError):
    """Raised when a baseline method does not support non-uniform sample_weight."""


class OptionalDependencyMissingError(ImportError):
    """Raised when an optional external baseline package is not installed."""


@dataclass
class BaselineRunResult:
    """Unified return container for all M7 baseline runners."""

    medoid_indices: np.ndarray
    reported_td: Optional[float]
    regime_used: str
    n_distance_evals: int
    dist_matrix_time_sec: float
    solver_only_time_sec: float
    end_to_end_time_sec: float
    is_reference: bool = False
    status: str = "ok"
    note: str = ""

    def to_legacy_tuple(
        self,
    ) -> tuple[np.ndarray, Optional[float], str, int, float, float]:
        """Convert to `(medoids, reported_td, regime_used, n_evals, dist_t, solve_t)`."""
        return (
            self.medoid_indices,
            self.reported_td,
            self.regime_used,
            self.n_distance_evals,
            self.dist_matrix_time_sec,
            self.solver_only_time_sec,
        )


# ---------------------------------------------------------------------------
# Distance, Oracle, & Medoid Snapping Helpers
# ---------------------------------------------------------------------------


def _cosine_distance_block(A: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Scale-safe float64 cosine distance with deterministic zero-norm handling."""
    A64 = np.asarray(A, dtype=np.float64)
    M64 = np.asarray(M, dtype=np.float64)
    max_a = np.max(np.abs(A64), axis=1)
    max_m = np.max(np.abs(M64), axis=1)
    sa = A64 / np.where(max_a == 0.0, 1.0, max_a)[:, None]
    sm = M64 / np.where(max_m == 0.0, 1.0, max_m)[:, None]
    na = np.linalg.norm(sa, axis=1)
    nm = np.linalg.norm(sm, axis=1)
    za = (max_a == 0.0) | ((max_a <= 1e-10) & (max_a * na <= 1e-15))
    zm = (max_m == 0.0) | ((max_m <= 1e-10) & (max_m * nm <= 1e-15))
    ua = np.where(
        za[:, None],
        0.0,
        sa / np.where(za[:, None] | (na[:, None] == 0.0), 1.0, na[:, None]),
    )
    um = np.where(
        zm[:, None],
        0.0,
        sm / np.where(zm[:, None] | (nm[:, None] == 0.0), 1.0, nm[:, None]),
    )
    sim = np.clip(ua @ um.T, -1.0, 1.0)
    d = np.clip(1.0 - sim, 0.0, 2.0)
    any_z = za[:, None] | zm[None, :]
    both_z = za[:, None] & zm[None, :]
    return np.where(any_z, np.where(both_z, 0.0, 1.0), d)


def _compute_distance_block(A: np.ndarray, B: np.ndarray, metric: str) -> np.ndarray:
    """Compute exact float64 pairwise distances between rows of `A` and `B`."""
    A64 = np.asarray(A, dtype=np.float64)
    B64 = np.asarray(B, dtype=np.float64)
    if metric == "euclidean":
        return np.asarray(cdist(A64, B64, metric="euclidean"), dtype=np.float64)
    if metric == "sqeuclidean":
        return np.asarray(cdist(A64, B64, metric="sqeuclidean"), dtype=np.float64)
    if metric == "manhattan":
        return np.asarray(cdist(A64, B64, metric="cityblock"), dtype=np.float64)
    if metric == "chebyshev":
        return np.asarray(cdist(A64, B64, metric="chebyshev"), dtype=np.float64)
    if metric == "cosine":
        return _cosine_distance_block(A64, B64)
    raise ValueError(f"Unsupported feature metric: {metric!r}")


def _compute_exact_distance_matrix(X_or_D: np.ndarray, metric: str) -> np.ndarray:
    """Compute exact float64 (n, n) distance matrix matching oracle semantics."""
    if metric == "precomputed":
        D = np.ascontiguousarray(X_or_D, dtype=np.float64)
        if D.ndim != 2 or D.shape[0] != D.shape[1]:
            raise ValueError(
                f"Precomputed metric requires a square (n, n) matrix, got shape {D.shape}"
            )
        return D
    D = _compute_distance_block(X_or_D, X_or_D, metric)
    np.fill_diagonal(D, 0.0)
    return np.maximum(D, 0.0)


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
        if arr64.ndim != 2 or arr64.shape[0] != arr64.shape[1]:
            raise ValueError(
                f"Precomputed metric requires a square (n, n) matrix, got shape {arr64.shape}"
            )
        sub = arr64[:, meds]
        min_d = np.min(sub, axis=1)
        return float(np.sum(w * min_d))

    M = arr64[meds]
    total = 0.0
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        d = _compute_distance_block(arr64[start:end], M, metric)
        total += float(np.sum(w[start:end] * np.min(d, axis=1)))
    return total


def snap_centroids_to_distinct_medoids(
    X: np.ndarray,
    centroids: np.ndarray,
    metric: str = "euclidean",
    chunk_size: int = 4096,
) -> tuple[np.ndarray, int]:
    """Snap `(k, d)` continuous centroids to `k` distinct nearest points in `X` via chunked scan."""
    X_arr = np.asarray(X)
    C_arr = np.asarray(centroids)
    n = X_arr.shape[0]
    k = C_arr.shape[0]
    if k > n:
        raise ValueError(f"Cannot snap {k} centroids to {n} points (k > n)")

    top_m = min(n, max(k + 8, min(32, n)))
    best_dists = np.full((k, top_m), np.inf, dtype=np.float64)
    best_idx = np.full((k, top_m), -1, dtype=np.int64)
    n_evals = 0

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        d_blk = _compute_distance_block(X_arr[start:end], C_arr, metric)  # (blk, k)
        n_evals += (end - start) * k
        blk = end - start
        cand_idx_blk = np.arange(start, end, dtype=np.int64)

        for j in range(k):
            col = d_blk[:, j]
            if blk > top_m:
                local_sel = np.argpartition(col, top_m - 1)[:top_m]
            else:
                local_sel = np.arange(blk, dtype=np.int64)
            merged_d = np.concatenate([best_dists[j], col[local_sel]])
            merged_i = np.concatenate([best_idx[j], cand_idx_blk[local_sel]])
            if len(merged_d) > top_m:
                keep = np.argpartition(merged_d, top_m - 1)[:top_m]
                merged_d = merged_d[keep]
                merged_i = merged_i[keep]
            order = np.argsort(merged_d, kind="mergesort")
            best_dists[j] = merged_d[order]
            best_idx[j] = merged_i[order]

    # Greedy assignment ordered by tightest snap distance so distinctness is preserved
    medoids = np.full(k, -1, dtype=np.int64)
    used: set[int] = set()
    slot_order = np.argsort(best_dists[:, 0], kind="mergesort")
    unresolved: list[int] = []

    for slot in slot_order:
        slot_i = int(slot)
        picked = -1
        for cand in best_idx[slot_i]:
            ci = int(cand)
            if ci >= 0 and ci not in used:
                picked = ci
                break
        if picked >= 0:
            medoids[slot_i] = picked
            used.add(picked)
        else:
            unresolved.append(slot_i)

    # Exact fallback if > top_m centroids collided on identical points
    if unresolved:
        C_rem = C_arr[unresolved]
        rem_best_d = np.full(len(unresolved), np.inf, dtype=np.float64)
        rem_best_i = np.full(len(unresolved), -1, dtype=np.int64)
        used_mask = np.zeros(n, dtype=bool)
        for u in used:
            used_mask[u] = True
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            avail_local = np.where(~used_mask[start:end])[0]
            if len(avail_local) == 0:
                continue
            rows_abs = start + avail_local
            d_blk = _compute_distance_block(X_arr[rows_abs], C_rem, metric)
            n_evals += len(rows_abs) * len(unresolved)
            for pos in range(len(unresolved)):
                loc_min = int(np.argmin(d_blk[:, pos]))
                val = float(d_blk[loc_min, pos])
                if val < rem_best_d[pos]:
                    rem_best_d[pos] = val
                    rem_best_i[pos] = int(rows_abs[loc_min])
        for pos, slot_i in enumerate(unresolved):
            cand = int(rem_best_i[pos])
            if cand < 0 or cand in used:
                # Pick first unused index deterministically
                for fallback_i in range(n):
                    if fallback_i not in used:
                        cand = fallback_i
                        break
            medoids[slot_i] = cand
            used.add(cand)

    return medoids, int(n_evals)


def _validate_inputs(
    X_or_D: np.ndarray,
    k: int,
    metric: str,
    sample_weight: Optional[np.ndarray],
) -> tuple[np.ndarray, int, Optional[np.ndarray]]:
    arr = np.asarray(X_or_D)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D array, got shape {arr.shape}")
    if metric not in ALL_METRICS:
        raise UnsupportedMetricError(f"Unsupported metric {metric!r}; valid={ALL_METRICS}")
    n = int(arr.shape[0])
    if metric == "precomputed" and arr.shape[0] != arr.shape[1]:
        raise ValueError(
            f"Precomputed metric requires square (n, n) matrix, got shape {arr.shape}"
        )
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be a positive integer, got {type(k).__name__}")
    k_int = int(k)
    if k_int <= 0 or k_int > n:
        raise ValueError(f"k must satisfy 1 <= k <= n ({n}), got {k_int}")
    w_out: Optional[np.ndarray] = None
    if sample_weight is not None:
        w_out = np.asarray(sample_weight, dtype=np.float64)
        if w_out.shape != (n,):
            raise ValueError(f"sample_weight must have shape ({n},), got {w_out.shape}")
    return arr, k_int, w_out


def try_import_banditpam() -> tuple[bool, Optional[Any], str]:
    """Check whether official `banditpam` package is installed and usable."""
    try:
        import banditpam  # type: ignore[import-not-found]

        return True, banditpam, "ok"
    except ImportError:
        return False, None, "skipped_not_installed"


# ---------------------------------------------------------------------------
# Tier 1: FastMedoid Family
# ---------------------------------------------------------------------------


def _build_regime_config(
    certified: bool,
    precision_mode: str,
    note_parts: list[str],
) -> Any:
    from fastmedoid import RegimeConfig

    cfg_fields = {f.name for f in dc_fields(RegimeConfig)}
    kwargs: dict[str, Any] = {}
    if "certified" in cfg_fields:
        kwargs["certified"] = bool(certified)
    elif certified:
        note_parts.append("pre_m6_regime_config_no_certified_field")
    if "precision_mode" in cfg_fields:
        kwargs["precision_mode"] = str(precision_mode)
    return RegimeConfig(**kwargs)


def run_fastmedoid(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    device: str = "cpu",
    backend: str = "rust",
    certified: bool = False,
    precision_mode: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
    is_metric: Optional[bool] = None,
    method: str = "auto",
    epsilon: float = 0.05,
    threads: Optional[int] = None,
) -> BaselineRunResult:
    """Run unified `FastMedoid` estimator cleanly across pre-M6 and post-M6 signatures."""
    _ = threads  # Rayon pool size is controlled via RAYON_NUM_THREADS at process start
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    from fastmedoid import AblationConfig, FastMedoid, cuda_backend_available

    if device == "cuda" and not cuda_backend_available():
        return BaselineRunResult(
            medoid_indices=np.empty(0, dtype=np.int64),
            reported_td=None,
            regime_used="",
            n_distance_evals=0,
            dist_matrix_time_sec=0.0,
            solver_only_time_sec=0.0,
            end_to_end_time_sec=0.0,
            is_reference=False,
            status="skipped_cuda_unavailable",
            note="CUDA backend unavailable",
        )

    note_parts: list[str] = []
    cfg = _build_regime_config(certified=certified, precision_mode=precision_mode, note_parts=note_parts)
    abl = AblationConfig(precision_mode=precision_mode)  # type: ignore[arg-type]

    init_params = inspect.signature(FastMedoid.__init__).parameters
    fm_kwargs: dict[str, Any] = {
        "n_clusters": k_int,
        "metric": metric,
        "method": method,
        "epsilon": epsilon,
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
    dt = time.perf_counter() - t0

    res = est.result_
    return BaselineRunResult(
        medoid_indices=np.asarray(res.medoid_indices, dtype=np.int64),
        reported_td=float(res.total_deviation),
        regime_used=str(res.regime_used),
        n_distance_evals=int(res.n_distance_evals),
        dist_matrix_time_sec=0.0,
        solver_only_time_sec=float(dt),
        end_to_end_time_sec=float(dt),
        is_reference=False,
        status="ok",
        note="; ".join(note_parts),
    )


def run_fastmedoid_cpu(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    precision_mode: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
    is_metric: Optional[bool] = None,
    threads: Optional[int] = None,
) -> BaselineRunResult:
    """Run canonical Rust CPU `FastMedoid` (`certified=False`)."""
    return run_fastmedoid(
        X_or_D,
        k,
        metric=metric,
        seed=seed,
        device="cpu",
        backend="rust",
        certified=False,
        precision_mode=precision_mode,
        sample_weight=sample_weight,
        is_metric=is_metric,
        threads=threads,
    )


def run_fastmedoid_cuda(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    precision_mode: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
    is_metric: Optional[bool] = None,
    threads: Optional[int] = None,
) -> BaselineRunResult:
    """Run native CUDA `FastMedoid` (`device='cuda', backend='cuda'`)."""
    return run_fastmedoid(
        X_or_D,
        k,
        metric=metric,
        seed=seed,
        device="cuda",
        backend="cuda",
        certified=False,
        precision_mode=precision_mode,
        sample_weight=sample_weight,
        is_metric=is_metric,
        threads=threads,
    )


def run_fastmedoid_certified(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    device: str = "cpu",
    precision_mode: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
    is_metric: Optional[bool] = None,
    threads: Optional[int] = None,
) -> BaselineRunResult:
    """Run `FastMedoid` with `certified=True` (Regime 2 certified coreset + full-X DualBridge)."""
    backend = "cuda" if device == "cuda" else "rust"
    return run_fastmedoid(
        X_or_D,
        k,
        metric=metric,
        seed=seed,
        device=device,
        backend=backend,
        certified=True,
        precision_mode=precision_mode,
        sample_weight=sample_weight,
        is_metric=is_metric,
        threads=threads,
    )


def run_fastmedoid_v2_python(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    sample_weight: Optional[np.ndarray] = None,
    is_metric: Optional[bool] = None,
    threads: Optional[int] = None,
) -> BaselineRunResult:
    """Run archived v2 Numba/Python engine (`fastmedoid._v2_legacy` post-M6 or `backend='python'`)."""
    _ = threads
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    note = ""
    try:
        import fastmedoid._v2_legacy as v2_mod  # type: ignore[import-not-found]

        if hasattr(v2_mod, "GeoBanditMedoids"):
            t0 = time.perf_counter()
            est = v2_mod.GeoBanditMedoids(
                n_clusters=k_int,
                metric=metric,
                method="auto",
                device="cpu",
                is_metric=is_metric,
                random_state=seed,
            ).fit(arr, sample_weight=w_out)
            dt = time.perf_counter() - t0
            r = est.result_
            return BaselineRunResult(
                medoid_indices=np.asarray(r.medoid_indices, dtype=np.int64),
                reported_td=float(r.total_deviation),
                regime_used=f"v2_python_{r.regime_used}",
                n_distance_evals=int(r.n_distance_evals),
                dist_matrix_time_sec=0.0,
                solver_only_time_sec=float(dt),
                end_to_end_time_sec=float(dt),
                is_reference=False,
                status="ok",
                note="fastmedoid._v2_legacy",
            )
    except ImportError:
        note = "fallback_backend_python"

    res = run_fastmedoid(
        arr,
        k_int,
        metric=metric,
        seed=seed,
        device="cpu",
        backend="python",
        certified=False,
        sample_weight=w_out,
        is_metric=is_metric,
    )
    res.regime_used = f"v2_python_{res.regime_used}"
    if note:
        res.note = note if not res.note else f"{res.note}; {note}"
    return res


# ---------------------------------------------------------------------------
# Tier 2: Recent Academic SOTA (2020-2025/2026)
# ---------------------------------------------------------------------------


def _require_kmedoids() -> Any:
    try:
        import kmedoids  # type: ignore[import-not-found]

        return kmedoids
    except ImportError as exc:
        raise OptionalDependencyMissingError("Package `kmedoids` is not installed") from exc


def _prepare_distance_matrix(
    X_or_D: np.ndarray,
    metric: str,
    D_precomputed: Optional[np.ndarray],
) -> tuple[np.ndarray, float]:
    if D_precomputed is not None:
        return np.ascontiguousarray(D_precomputed, dtype=np.float64), 0.0
    if metric == "precomputed":
        return np.ascontiguousarray(X_or_D, dtype=np.float64), 0.0
    t0 = time.perf_counter()
    D = _compute_exact_distance_matrix(X_or_D, metric)
    return D, float(time.perf_counter() - t0)


def run_kmedoids_fasterpam_random(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: int = 8,
    sample_weight: Optional[np.ndarray] = None,
    D_precomputed: Optional[np.ndarray] = None,
) -> BaselineRunResult:
    """Run `kmedoids.fasterpam(..., init='random', n_cpu=threads)` (never `n_cpu=-1`)."""
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    if w_out is not None:
        raise UnsupportedWeightsError("kmedoids.fasterpam does not support sample_weight")
    km_mod = _require_kmedoids()
    n = int(arr.shape[0])
    D, dist_t = _prepare_distance_matrix(arr, metric, D_precomputed)

    t0 = time.perf_counter()
    res = km_mod.fasterpam(
        D, k_int, init="random", random_state=seed, n_cpu=max(1, int(threads))
    )
    solve_t = float(time.perf_counter() - t0)
    return BaselineRunResult(
        medoid_indices=np.asarray(res.medoids, dtype=np.int64),
        reported_td=float(res.loss),
        regime_used="external_kmedoids_fasterpam_random",
        n_distance_evals=n * n,
        dist_matrix_time_sec=dist_t,
        solver_only_time_sec=solve_t,
        end_to_end_time_sec=dist_t + solve_t,
        is_reference=False,
        status="ok",
    )


def run_kmedoids_fasterpam_build(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: int = 8,
    sample_weight: Optional[np.ndarray] = None,
    D_precomputed: Optional[np.ndarray] = None,
) -> BaselineRunResult:
    """Run `kmedoids.fasterpam(..., init='build', n_cpu=threads)`."""
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    if w_out is not None:
        raise UnsupportedWeightsError("kmedoids.fasterpam does not support sample_weight")
    km_mod = _require_kmedoids()
    n = int(arr.shape[0])
    D, dist_t = _prepare_distance_matrix(arr, metric, D_precomputed)

    t0 = time.perf_counter()
    res = km_mod.fasterpam(
        D, k_int, init="build", random_state=seed, n_cpu=max(1, int(threads))
    )
    solve_t = float(time.perf_counter() - t0)
    return BaselineRunResult(
        medoid_indices=np.asarray(res.medoids, dtype=np.int64),
        reported_td=float(res.loss),
        regime_used="external_kmedoids_fasterpam_build",
        n_distance_evals=n * n,
        dist_matrix_time_sec=dist_t,
        solver_only_time_sec=solve_t,
        end_to_end_time_sec=dist_t + solve_t,
        is_reference=False,
        status="ok",
    )


def run_kmedoids_fastpam1(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: Optional[int] = None,
    sample_weight: Optional[np.ndarray] = None,
    D_precomputed: Optional[np.ndarray] = None,
) -> BaselineRunResult:
    """Run `kmedoids.fastpam1(..., init='build')`."""
    _ = threads
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    if w_out is not None:
        raise UnsupportedWeightsError("kmedoids.fastpam1 does not support sample_weight")
    km_mod = _require_kmedoids()
    n = int(arr.shape[0])
    D, dist_t = _prepare_distance_matrix(arr, metric, D_precomputed)

    t0 = time.perf_counter()
    res = km_mod.fastpam1(D, k_int, init="build", random_state=seed)
    solve_t = float(time.perf_counter() - t0)
    return BaselineRunResult(
        medoid_indices=np.asarray(res.medoids, dtype=np.int64),
        reported_td=float(res.loss),
        regime_used="external_kmedoids_fastpam1",
        n_distance_evals=n * n,
        dist_matrix_time_sec=dist_t,
        solver_only_time_sec=solve_t,
        end_to_end_time_sec=dist_t + solve_t,
        is_reference=False,
        status="ok",
    )


def run_kmedoids_pam(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: Optional[int] = None,
    sample_weight: Optional[np.ndarray] = None,
    D_precomputed: Optional[np.ndarray] = None,
) -> BaselineRunResult:
    """Run `kmedoids.pam(..., init='build')`."""
    _ = threads
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    if w_out is not None:
        raise UnsupportedWeightsError("kmedoids.pam does not support sample_weight")
    km_mod = _require_kmedoids()
    n = int(arr.shape[0])
    D, dist_t = _prepare_distance_matrix(arr, metric, D_precomputed)

    t0 = time.perf_counter()
    res = km_mod.pam(D, k_int, init="build", random_state=seed)
    solve_t = float(time.perf_counter() - t0)
    return BaselineRunResult(
        medoid_indices=np.asarray(res.medoids, dtype=np.int64),
        reported_td=float(res.loss),
        regime_used="external_kmedoids_pam",
        n_distance_evals=n * n,
        dist_matrix_time_sec=dist_t,
        solver_only_time_sec=solve_t,
        end_to_end_time_sec=dist_t + solve_t,
        is_reference=False,
        status="ok",
    )


def run_kmedoids_fasterclara(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: int = 8,
    n_samples: int = 5,
    sample_size: Optional[int] = None,
    sample_weight: Optional[np.ndarray] = None,
) -> BaselineRunResult:
    """Run FasterCLARA: 5 subsamples of size `40 + 2k` solved with `kmedoids.fasterpam(..., init='random')`."""
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    if w_out is not None:
        raise UnsupportedWeightsError("kmedoids_fasterclara does not support sample_weight")
    km_mod = _require_kmedoids()
    n = int(arr.shape[0])
    n_cpu = max(1, int(threads))
    m = min(n, max(k_int + 1, 40 + 2 * k_int)) if sample_size is None else min(n, max(k_int, int(sample_size)))

    if m >= n:
        res = run_kmedoids_fasterpam_random(arr, k_int, metric=metric, seed=seed, threads=n_cpu)
        res.regime_used = "external_kmedoids_fasterclara_full"
        return res

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best_meds: Optional[np.ndarray] = None
    best_td = np.inf
    n_evals = 0

    for _ in range(n_samples):
        sub_idx = np.sort(rng.choice(n, size=m, replace=False)).astype(np.int64)
        if metric == "precomputed":
            D_sub = np.ascontiguousarray(arr[np.ix_(sub_idx, sub_idx)], dtype=np.float64)
        else:
            D_sub = _compute_exact_distance_matrix(arr[sub_idx], metric)
        sub_seed = int(rng.integers(0, 2**31 - 1))
        km_res = km_mod.fasterpam(D_sub, k_int, init="random", random_state=sub_seed, n_cpu=n_cpu)
        cand_meds = sub_idx[np.asarray(km_res.medoids, dtype=np.int64)]
        td = chunked_oracle_total_deviation(arr, cand_meds, metric=metric)
        n_evals += m * m + n * k_int
        if best_meds is None or td < best_td:
            best_td = td
            best_meds = cand_meds.copy()

    dt = float(time.perf_counter() - t0)
    assert best_meds is not None
    return BaselineRunResult(
        medoid_indices=best_meds,
        reported_td=float(best_td),
        regime_used="external_kmedoids_fasterclara",
        n_distance_evals=int(n_evals),
        dist_matrix_time_sec=0.0,
        solver_only_time_sec=dt,
        end_to_end_time_sec=dt,
        is_reference=False,
        status="ok",
    )


def run_onebatch_pam(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: Optional[int] = 8,
    sample_weight: Optional[np.ndarray] = None,
    batch_size: Any = "auto",
    max_batch_bytes: Optional[int] = None,
) -> BaselineRunResult:
    """Run official `onebatch.OneBatchPAM` (AAAI 2025).

    Always converts `ob.medoid_indices_` via `np.asarray(..., dtype=np.int64)`
    and sets `reported_td=None` because `ob.inertia_` is normalized/reweighted.
    """
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    try:
        from onebatch import OneBatchPAM  # type: ignore[import-not-found]
    except ImportError as exc:
        raise OptionalDependencyMissingError("Package `onebatch` is not installed") from exc

    n = int(arr.shape[0])
    note = ""
    eff_batch: Any = batch_size
    if metric == "precomputed":
        est_batch = n
    elif batch_size == "auto":
        est_batch = min(max(int(100.0 * math.log(max(2, n * max(1, k_int)))), k_int), n)
        if max_batch_bytes is not None and (4 * n * est_batch) > max_batch_bytes:
            capped = max(k_int, int(max_batch_bytes // max(1, 4 * n)))
            eff_batch = min(est_batch, capped)
            est_batch = int(eff_batch)
            note = f"batch_size_capped_to_{eff_batch}"
    else:
        est_batch = min(n, max(k_int, int(batch_size)))
        eff_batch = est_batch

    n_jobs = max(1, int(threads)) if threads is not None else None
    ob = OneBatchPAM(
        n_medoids=k_int,
        distance=metric,
        batch_size=eff_batch,
        n_jobs=n_jobs,
        random_state=seed,
    )
    t0 = time.perf_counter()
    ob.fit(arr, sample_weight=w_out)
    dt = float(time.perf_counter() - t0)

    meds = np.asarray(ob.medoid_indices_, dtype=np.int64)
    return BaselineRunResult(
        medoid_indices=meds,
        reported_td=None,  # ob.inertia_ is normalized & column-reweighted
        regime_used="external_onebatch_pam",
        n_distance_evals=int(n * est_batch),
        dist_matrix_time_sec=0.0,
        solver_only_time_sec=dt,
        end_to_end_time_sec=dt,
        is_reference=False,
        status="ok",
        note=note,
    )


# ---------------------------------------------------------------------------
# Compiled Numba/NumPy Reference BanditPAM (2020) & BanditPAM++ (2023)
# ---------------------------------------------------------------------------

if nb is not None:

    @nb.njit(fastmath=False, cache=True)
    def _nb_pair_dist(
        X: np.ndarray,
        U64: np.ndarray,
        z_mask: np.ndarray,
        i: int,
        j: int,
        metric_code: int,
    ) -> float:
        if i == j:
            return 0.0
        if metric_code == 4:
            if z_mask[i] or z_mask[j]:
                if z_mask[i] and z_mask[j]:
                    return 0.0
                return 1.0
            d = U64.shape[1]
            dot = 0.0
            for u in range(d):
                dot += U64[i, u] * U64[j, u]
            if dot > 1.0:
                dot = 1.0
            elif dot < -1.0:
                dot = -1.0
            val = 1.0 - dot
            return 0.0 if val < 0.0 else val
        d = X.shape[1]
        if metric_code == 0:
            acc = 0.0
            for u in range(d):
                acc += abs(float(X[i, u]) - float(X[j, u]))
            return acc
        if metric_code == 1:
            mx = 0.0
            for u in range(d):
                v = abs(float(X[i, u]) - float(X[j, u]))
                if v > mx:
                    mx = v
            return mx
        acc = 0.0
        for u in range(d):
            diff = float(X[i, u]) - float(X[j, u])
            acc += diff * diff
        if metric_code == 3:
            return acc
        return math.sqrt(acc)

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _nb_eval_batch_dists(
        X: np.ndarray,
        U64: np.ndarray,
        z_mask: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
        metric_code: int,
    ) -> np.ndarray:
        nr = rows.shape[0]
        nc = cols.shape[0]
        out = np.empty((nr, nc), dtype=np.float64)
        for c_pos in nb.prange(nc):
            cj = cols[c_pos]
            for r_pos in range(nr):
                ri = rows[r_pos]
                out[r_pos, c_pos] = _nb_pair_dist(X, U64, z_mask, ri, cj, metric_code)
        return out

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _nb_swap_stats_accumulate(
        D_sub: np.ndarray,
        ref_idx: np.ndarray,
        n1: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        w_ref: np.ndarray,
        cand_to_slot_mask: np.ndarray,
        sum_delta: np.ndarray,
        sq_delta: np.ndarray,
    ) -> None:
        """Accumulate `(slot, cand)` swap delta first & second moments over batch `D_sub`."""
        b = ref_idx.shape[0]
        nc = D_sub.shape[1]
        k = sum_delta.shape[0]
        for c_pos in nb.prange(nc):
            for s in range(k):
                if not cand_to_slot_mask[s, c_pos]:
                    continue
                s1 = 0.0
                s2 = 0.0
                for r_pos in range(b):
                    o = ref_idx[r_pos]
                    d_ox = D_sub[r_pos, c_pos]
                    if n1[o] == s:
                        val = (d2[o] if d2[o] < d_ox else d_ox) - d1[o]
                    else:
                        diff = d_ox - d1[o]
                        val = diff if diff < 0.0 else 0.0
                    z = w_ref[r_pos] * val
                    s1 += z
                    s2 += z * z
                sum_delta[s, c_pos] += s1
                sq_delta[s, c_pos] += s2


def _prep_cosine_unit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X64 = np.asarray(X, dtype=np.float64)
    max_abs = np.max(np.abs(X64), axis=1)
    scaled = X64 / np.where(max_abs == 0.0, 1.0, max_abs)[:, None]
    norms = np.linalg.norm(scaled, axis=1)
    z_mask = (max_abs == 0.0) | ((max_abs <= 1e-10) & (max_abs * norms <= 1e-15))
    U64 = np.where(
        z_mask[:, None],
        0.0,
        scaled / np.where(z_mask[:, None] | (norms[:, None] == 0.0), 1.0, norms[:, None]),
    )
    return np.ascontiguousarray(U64, dtype=np.float64), np.ascontiguousarray(z_mask, dtype=bool)


class _RefDistOracle:
    """Matrix-free / precomputed distance batch evaluator for reference BanditPAM/BanditPAM++."""

    def __init__(self, X_or_D: np.ndarray, metric: str) -> None:
        self.metric = metric
        self.n = int(X_or_D.shape[0])
        self.evals = 0
        if metric == "precomputed":
            self.D = np.ascontiguousarray(X_or_D, dtype=np.float64)
            self.X = np.empty((1, 1), dtype=np.float64)
            self.U64 = np.empty((1, 1), dtype=np.float64)
            self.z_mask = np.empty(1, dtype=bool)
            self.code = -1
        else:
            self.D = None
            self.X = np.ascontiguousarray(X_or_D, dtype=np.float64)
            self.code = _METRIC_CODES[metric]
            if metric == "cosine":
                self.U64, self.z_mask = _prep_cosine_unit(self.X)
            else:
                self.U64 = np.empty((1, 1), dtype=np.float64)
                self.z_mask = np.empty(1, dtype=bool)

    def eval_batch(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        r = np.asarray(rows, dtype=np.int64)
        c = np.asarray(cols, dtype=np.int64)
        self.evals += int(len(r) * len(c))
        if self.D is not None:
            return np.ascontiguousarray(self.D[np.ix_(r, c)], dtype=np.float64)
        if nb is not None:
            return _nb_eval_batch_dists(self.X, self.U64, self.z_mask, r, c, self.code)
        return _compute_distance_block(self.X[r], self.X[c], self.metric)

    def nearest_two(
        self, medoids: np.ndarray, chunk_size: int = 4096
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = self.n
        k = len(medoids)
        n1 = np.empty(n, dtype=np.int64)
        n2 = np.empty(n, dtype=np.int64)
        d1 = np.empty(n, dtype=np.float64)
        d2 = np.empty(n, dtype=np.float64)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            rows = np.arange(start, end, dtype=np.int64)
            sub = self.eval_batch(rows, medoids)
            if k == 1:
                n1[start:end] = 0
                n2[start:end] = 0
                d1[start:end] = sub[:, 0]
                d2[start:end] = np.inf
            else:
                part = np.argpartition(sub, 1, axis=1)[:, :2]
                row_ar = np.arange(end - start)
                v0 = sub[row_ar, part[:, 0]]
                v1 = sub[row_ar, part[:, 1]]
                swap_m = v1 < v0
                n1[start:end] = np.where(swap_m, part[:, 1], part[:, 0])
                n2[start:end] = np.where(swap_m, part[:, 0], part[:, 1])
                d1[start:end] = np.where(swap_m, v1, v0)
                d2[start:end] = np.where(swap_m, v0, v1)
        return n1, n2, d1, d2


def _set_numba_threads(threads: Optional[int]) -> None:
    if nb is not None and threads is not None:
        max_t = int(getattr(nb.config, "NUMBA_NUM_THREADS", threads))
        nb.set_num_threads(max(1, min(int(threads), max_t)))


def _exact_build_verify(
    oracle: _RefDistOracle,
    w: np.ndarray,
    d1: Optional[np.ndarray],
    cands: np.ndarray,
    chunk_size: int = 4096,
) -> tuple[int, np.ndarray]:
    n = oracle.n
    nc = len(cands)
    costs = np.zeros(nc, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        rows = np.arange(start, end, dtype=np.int64)
        sub = oracle.eval_batch(rows, cands)
        if d1 is not None:
            sub = np.minimum(0.0, sub - d1[start:end, None])
        costs += w[start:end] @ sub
    best_pos = int(np.argmin(costs))
    best_cand = int(cands[best_pos])
    col = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        rows = np.arange(start, end, dtype=np.int64)
        col[start:end] = oracle.eval_batch(rows, np.array([best_cand], dtype=np.int64))[:, 0]
    return best_cand, col


def run_bandit_pam_ref(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: Optional[int] = 8,
    sample_weight: Optional[np.ndarray] = None,
    batch_size: int = 100,
    delta: float = 1e-3,
    max_iter: int = 5,
    tol: float = 1e-9,
) -> BaselineRunResult:
    """Faithful compiled Numba/NumPy `[Reference]` BanditPAM (Tiwari et al., NeurIPS 2020).

    Uses per-step Empirical-Bernstein successive elimination in BUILD and full
    `(medoid_slot, candidate)` arm elimination in SWAP without control variates,
    t=0 metric pre-pruning, virtual arms, or DualBridge.
    """
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    _set_numba_threads(threads)
    n = int(arr.shape[0])
    w = np.ones(n, dtype=np.float64) if w_out is None else w_out
    w_tot = float(np.sum(w))
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    oracle = _RefDistOracle(arr, metric)

    if k_int == n:
        dt = float(time.perf_counter() - t0)
        return BaselineRunResult(
            medoid_indices=np.arange(n, dtype=np.int64),
            reported_td=0.0,
            regime_used="ref_bandit_pam_neurips2020",
            n_distance_evals=0,
            dist_matrix_time_sec=0.0,
            solver_only_time_sec=dt,
            end_to_end_time_sec=dt,
            is_reference=True,
            status="ok",
            note="[Reference] BanditPAM (NeurIPS 2020)",
        )

    # BUILD phase (independent batch draws per step)
    medoids: list[int] = []
    chosen = np.zeros(n, dtype=bool)
    d1: Optional[np.ndarray] = None
    b_step = min(n, max(16, int(batch_size)))

    for step in range(k_int):
        cands = np.where(~chosen)[0].astype(np.int64)
        if len(cands) == 1:
            best_c = int(cands[0])
            medoids.append(best_c)
            chosen[best_c] = True
            col = oracle.eval_batch(np.arange(n, dtype=np.int64), np.array([best_c], dtype=np.int64))[:, 0]
            d1 = col if d1 is None else np.minimum(d1, col)
            continue

        if n <= b_step:
            best_c, col = _exact_build_verify(oracle, w, d1, cands)
        else:
            sum_c = np.zeros(len(cands), dtype=np.float64)
            sq_c = np.zeros(len(cands), dtype=np.float64)
            surv_local = np.arange(len(cands), dtype=np.int64)
            t_pulls = 0
            log_term = math.log(2.0 / delta) + math.log(max(k_int, 1)) + 2.0 * math.log(max(n, 2))

            for rnd in range(3):
                b_cur = min(n - t_pulls, b_step * (2**rnd))
                if b_cur <= 0:
                    break
                ref_idx = rng.integers(0, n, size=b_cur, dtype=np.int64)
                w_ref = w[ref_idx, None] * (float(n) / max(w_tot, 1e-300))
                active_cands = cands[surv_local]
                D_sub = oracle.eval_batch(ref_idx, active_cands)
                if d1 is not None:
                    z = w_ref * np.minimum(0.0, D_sub - d1[ref_idx, None])
                else:
                    z = w_ref * D_sub
                sum_c[surv_local] += np.sum(z, axis=0)
                sq_c[surv_local] += np.sum(z * z, axis=0)
                t_pulls += b_cur

                mu_hat = sum_c[surv_local] / float(t_pulls)
                if t_pulls > 1:
                    var = np.maximum(
                        0.0,
                        (sq_c[surv_local] - (sum_c[surv_local] ** 2) / float(t_pulls))
                        / float(t_pulls - 1),
                    )
                    r_est = max(float(np.max(mu_hat) - np.min(mu_hat)), 1e-12)
                    ci = np.sqrt(2.0 * var * log_term / float(t_pulls)) + (
                        7.0 * r_est * log_term
                    ) / (3.0 * float(t_pulls - 1))
                    best_ucb = float(np.min(mu_hat + ci))
                    keep = (mu_hat - ci) <= best_ucb
                    if not np.any(keep):
                        keep[int(np.argmin(mu_hat - ci))] = True
                    surv_local = surv_local[keep]
                    if len(surv_local) <= 1:
                        break

            if len(surv_local) == 0:
                surv_local = np.array([int(np.argmin(sum_c))], dtype=np.int64)
            final_mu = sum_c[surv_local] / float(max(t_pulls, 1))
            q = min(16, len(surv_local))
            top = (
                np.argpartition(final_mu, q - 1)[:q]
                if q < len(surv_local)
                else np.arange(len(surv_local))
            )
            best_c, col = _exact_build_verify(oracle, w, d1, cands[surv_local[top]])

        medoids.append(best_c)
        chosen[best_c] = True
        d1 = col if d1 is None else np.minimum(d1, col)

    med_arr = np.asarray(medoids, dtype=np.int64)
    n1, n2, d1_cur, d2_cur = oracle.nearest_two(med_arr)
    td = float(np.dot(w, d1_cur))

    # SWAP phase: explicit (k, n-k) arm elimination per iteration
    for _ in range(max_iter):
        non_meds = np.where(~chosen)[0].astype(np.int64)
        m_non = len(non_meds)
        if m_non == 0:
            break

        active_mask = np.ones((k_int, m_non), dtype=bool)
        sum_delta = np.zeros((k_int, m_non), dtype=np.float64)
        sq_delta = np.zeros((k_int, m_non), dtype=np.float64)
        t_pulls = 0
        log_term = (
            math.log(2.0 / delta)
            + math.log(max(k_int * m_non, 2))
            + math.log(max(max_iter, 1))
        )

        for rnd in range(3):
            b_cur = min(n - t_pulls, b_step * (2**rnd))
            if b_cur <= 0:
                break
            cand_active = np.any(active_mask, axis=0)
            c_pos_active = np.where(cand_active)[0].astype(np.int64)
            if len(c_pos_active) == 0:
                break
            ref_idx = rng.integers(0, n, size=b_cur, dtype=np.int64)
            w_ref = w[ref_idx] * (float(n) / max(w_tot, 1e-300))
            D_sub = oracle.eval_batch(ref_idx, non_meds[c_pos_active])

            sub_sum = np.zeros((k_int, len(c_pos_active)), dtype=np.float64)
            sub_sq = np.zeros((k_int, len(c_pos_active)), dtype=np.float64)
            sub_mask = np.ascontiguousarray(active_mask[:, c_pos_active])

            if nb is not None:
                _nb_swap_stats_accumulate(
                    D_sub, ref_idx, n1, d1_cur, d2_cur, w_ref, sub_mask, sub_sum, sub_sq
                )
            else:
                for s in range(k_int):
                    is_s = n1[ref_idx] == s
                    for jj, active_flag in enumerate(sub_mask[s]):
                        if not active_flag:
                            continue
                        col_d = D_sub[:, jj]
                        val = np.where(
                            is_s,
                            np.minimum(d2_cur[ref_idx], col_d) - d1_cur[ref_idx],
                            np.minimum(0.0, col_d - d1_cur[ref_idx]),
                        )
                        z = w_ref * val
                        sub_sum[s, jj] = float(np.sum(z))
                        sub_sq[s, jj] = float(np.sum(z * z))

            sum_delta[:, c_pos_active] += sub_sum
            sq_delta[:, c_pos_active] += sub_sq
            t_pulls += b_cur

            if t_pulls > 1:
                act_s, act_c = np.where(active_mask)
                if len(act_s) <= 1:
                    break
                s_vals = sum_delta[act_s, act_c]
                q_vals = sq_delta[act_s, act_c]
                mu = s_vals / float(t_pulls)
                var = np.maximum(0.0, (q_vals - (s_vals * s_vals) / float(t_pulls)) / float(t_pulls - 1))
                r_est = max(float(np.max(mu) - np.min(mu)), 1e-12)
                ci = np.sqrt(2.0 * var * log_term / float(t_pulls)) + (
                    7.0 * r_est * log_term
                ) / (3.0 * float(t_pulls - 1))
                best_ucb = float(np.min(mu + ci))
                keep = (mu - ci) <= best_ucb
                if not np.any(keep):
                    keep[int(np.argmin(mu - ci))] = True
                active_mask[act_s[~keep], act_c[~keep]] = False
                if int(np.sum(keep)) <= 1:
                    break

        act_s, act_c = np.where(active_mask)
        if len(act_s) == 0:
            break
        mu_surv = sum_delta[act_s, act_c] / float(max(t_pulls, 1))
        q = min(16, len(act_s))
        top_pairs = (
            np.argpartition(mu_surv, q - 1)[:q]
            if q < len(act_s)
            else np.arange(len(act_s))
        )
        top_s = act_s[top_pairs]
        top_c = non_meds[act_c[top_pairs]]
        uniq_top_c, inv_c = np.unique(top_c, return_inverse=True)

        # Exact full-dataset verification of top surviving (slot, candidate) pairs
        exact_deltas = np.zeros(len(top_pairs), dtype=np.float64)
        for start in range(0, n, 4096):
            end = min(n, start + 4096)
            rows = np.arange(start, end, dtype=np.int64)
            D_blk = oracle.eval_batch(rows, uniq_top_c)
            for p_i in range(len(top_pairs)):
                s = int(top_s[p_i])
                col_d = D_blk[:, int(inv_c[p_i])]
                is_s = n1[start:end] == s
                val = np.where(
                    is_s,
                    np.minimum(d2_cur[start:end], col_d) - d1_cur[start:end],
                    np.minimum(0.0, col_d - d1_cur[start:end]),
                )
                exact_deltas[p_i] += float(np.dot(w[start:end], val))

        best_p = int(np.argmin(exact_deltas))
        best_delta = float(exact_deltas[best_p])
        if best_delta >= -tol * max(1.0, td):
            break

        win_s = int(top_s[best_p])
        win_c = int(top_c[best_p])
        chosen[med_arr[win_s]] = False
        chosen[win_c] = True
        med_arr[win_s] = win_c
        n1, n2, d1_cur, d2_cur = oracle.nearest_two(med_arr)
        td = float(np.dot(w, d1_cur))

    dt = float(time.perf_counter() - t0)
    return BaselineRunResult(
        medoid_indices=med_arr,
        reported_td=td,
        regime_used="ref_bandit_pam_neurips2020",
        n_distance_evals=int(oracle.evals),
        dist_matrix_time_sec=0.0,
        solver_only_time_sec=dt,
        end_to_end_time_sec=dt,
        is_reference=True,
        status="ok",
        note="[Reference] BanditPAM (NeurIPS 2020)",
    )


def run_bandit_pam_pp_ref(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: Optional[int] = 8,
    sample_weight: Optional[np.ndarray] = None,
    batch_size: int = 100,
    delta: float = 1e-3,
    max_iter: int = 5,
    tol: float = 1e-9,
) -> BaselineRunResult:
    """Faithful compiled Numba/NumPy `[Reference]` BanditPAM++ (Tiwari et al., NeurIPS 2023).

    Implements Virtual Arms (reducing SWAP from O(kn) to O(n) bandit arms via
    exact `Delta_remove(slot)` + virtual add-gain `G(x)`) and Cross-Iteration
    Caching (reusing reference-point distance evaluations across BUILD steps
    and SWAP iterations). Distinct from FastMedoid's CV-Bandit++ (no control
    variates, no t=0 metric pre-pruning, no DualBridge).
    """
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    _set_numba_threads(threads)
    n = int(arr.shape[0])
    w = np.ones(n, dtype=np.float64) if w_out is None else w_out
    w_tot = float(np.sum(w))
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    oracle = _RefDistOracle(arr, metric)

    if k_int == n:
        dt = float(time.perf_counter() - t0)
        return BaselineRunResult(
            medoid_indices=np.arange(n, dtype=np.int64),
            reported_td=0.0,
            regime_used="ref_bandit_pam_pp_neurips2023",
            n_distance_evals=0,
            dist_matrix_time_sec=0.0,
            solver_only_time_sec=dt,
            end_to_end_time_sec=dt,
            is_reference=True,
            status="ok",
            note="[Reference] BanditPAM++ (NeurIPS 2023 Virtual Arms + CIC)",
        )

    # Shared reference stream & Cross-Iteration Cache (bounded to max_ref_cache <= min(n, 4*batch_size))
    b_step = min(n, max(16, int(batch_size)))
    max_ref = min(n, max(b_step * 4, 256))
    ref_stream = rng.choice(n, size=max_ref, replace=(max_ref > n)).astype(np.int64)
    if n <= max_ref:
        ref_stream = np.arange(n, dtype=np.int64)
        max_ref = n

    # CIC store: row slice of reference distances `D_cache[ref_pos, cand]` allocated lazily up to cap
    cache_cols: dict[int, np.ndarray] = {}

    def _eval_cached_prefix(t_start: int, t_end: int, cands: np.ndarray) -> np.ndarray:
        """Fetch `D[ref_stream[t_start:t_end], cands]` using Cross-Iteration Cache."""
        out = np.empty((t_end - t_start, len(cands)), dtype=np.float64)
        uncached_pos: list[int] = []
        uncached_ids: list[int] = []
        for idx_p, cid in enumerate(cands):
            cid_i = int(cid)
            cached = cache_cols.get(cid_i)
            if cached is not None and len(cached) >= t_end:
                out[:, idx_p] = cached[t_start:t_end]
            else:
                uncached_pos.append(idx_p)
                uncached_ids.append(cid_i)
        if uncached_ids:
            u_arr = np.asarray(uncached_ids, dtype=np.int64)
            # Evaluate prefix [0:t_end] or missing suffix for uncached candidates
            D_new = oracle.eval_batch(ref_stream[t_start:t_end], u_arr)
            for loc_j, pos_j in enumerate(uncached_pos):
                cid_i = uncached_ids[loc_j]
                out[:, pos_j] = D_new[:, loc_j]
                prev = cache_cols.get(cid_i)
                if prev is None and t_start == 0:
                    cache_cols[cid_i] = D_new[:, loc_j].copy()
                elif prev is not None and len(prev) == t_start:
                    cache_cols[cid_i] = np.concatenate([prev, D_new[:, loc_j]])
        return out

    # BUILD phase with Cross-Iteration Caching
    medoids: list[int] = []
    chosen = np.zeros(n, dtype=bool)
    d1: Optional[np.ndarray] = None

    for _ in range(k_int):
        cands = np.where(~chosen)[0].astype(np.int64)
        if len(cands) == 1:
            best_c = int(cands[0])
            medoids.append(best_c)
            chosen[best_c] = True
            col = oracle.eval_batch(np.arange(n, dtype=np.int64), np.array([best_c], dtype=np.int64))[:, 0]
            d1 = col if d1 is None else np.minimum(d1, col)
            continue

        if n <= b_step:
            best_c, col = _exact_build_verify(oracle, w, d1, cands)
        else:
            sum_c = np.zeros(len(cands), dtype=np.float64)
            sq_c = np.zeros(len(cands), dtype=np.float64)
            surv_local = np.arange(len(cands), dtype=np.int64)
            t_pulls = 0
            log_term = math.log(2.0 / delta) + math.log(max(k_int, 1)) + 2.0 * math.log(max(n, 2))

            for rnd in range(3):
                b_cur = min(max_ref - t_pulls, b_step * (2**rnd))
                if b_cur <= 0:
                    break
                t_next = t_pulls + b_cur
                ref_idx = ref_stream[t_pulls:t_next]
                w_ref = w[ref_idx, None] * (float(n) / max(w_tot, 1e-300))
                D_sub = _eval_cached_prefix(t_pulls, t_next, cands[surv_local])
                if d1 is not None:
                    z = w_ref * np.minimum(0.0, D_sub - d1[ref_idx, None])
                else:
                    z = w_ref * D_sub
                sum_c[surv_local] += np.sum(z, axis=0)
                sq_c[surv_local] += np.sum(z * z, axis=0)
                t_pulls = t_next

                mu_hat = sum_c[surv_local] / float(t_pulls)
                if t_pulls > 1:
                    var = np.maximum(
                        0.0,
                        (sq_c[surv_local] - (sum_c[surv_local] ** 2) / float(t_pulls))
                        / float(t_pulls - 1),
                    )
                    r_est = max(float(np.max(mu_hat) - np.min(mu_hat)), 1e-12)
                    ci = np.sqrt(2.0 * var * log_term / float(t_pulls)) + (
                        7.0 * r_est * log_term
                    ) / (3.0 * float(t_pulls - 1))
                    best_ucb = float(np.min(mu_hat + ci))
                    keep = (mu_hat - ci) <= best_ucb
                    if not np.any(keep):
                        keep[int(np.argmin(mu_hat - ci))] = True
                    surv_local = surv_local[keep]
                    if len(surv_local) <= 1:
                        break

            if len(surv_local) == 0:
                surv_local = np.array([int(np.argmin(sum_c))], dtype=np.int64)
            final_mu = sum_c[surv_local] / float(max(t_pulls, 1))
            q = min(16, len(surv_local))
            top = (
                np.argpartition(final_mu, q - 1)[:q]
                if q < len(surv_local)
                else np.arange(len(surv_local))
            )
            best_c, col = _exact_build_verify(oracle, w, d1, cands[surv_local[top]])

        medoids.append(best_c)
        chosen[best_c] = True
        d1 = col if d1 is None else np.minimum(d1, col)

    med_arr = np.asarray(medoids, dtype=np.int64)
    n1, n2, d1_cur, d2_cur = oracle.nearest_two(med_arr)
    td = float(np.dot(w, d1_cur))

    # SWAP phase: Virtual Arms (n-k arms instead of k*(n-k)) + Cross-Iteration Caching
    for _ in range(max_iter):
        non_meds = np.where(~chosen)[0].astype(np.int64)
        m_non = len(non_meds)
        if m_non == 0:
            break

        # Exact O(n) removal losses across all k slots (not defined for k == 1)
        if k_int == 1:
            removal_losses = np.zeros(1, dtype=np.float64)
        else:
            removal_losses = np.bincount(
                n1, weights=w * (d2_cur - d1_cur), minlength=k_int
            ).astype(np.float64)

        # Virtual arm elimination over G(x) = E[w * min(0, d(o, x) - d1(o))] <= min_s Delta(s, x)
        sum_g = np.zeros(m_non, dtype=np.float64)
        sq_g = np.zeros(m_non, dtype=np.float64)
        surv_local = np.arange(m_non, dtype=np.int64)
        t_pulls = 0
        log_term = math.log(2.0 / delta) + math.log(max(m_non, 2)) + math.log(max(max_iter, 1))

        for rnd in range(3):
            b_cur = min(max_ref - t_pulls, b_step * (2**rnd))
            if b_cur <= 0:
                break
            t_next = t_pulls + b_cur
            ref_idx = ref_stream[t_pulls:t_next]
            w_ref = w[ref_idx, None] * (float(n) / max(w_tot, 1e-300))
            D_sub = _eval_cached_prefix(t_pulls, t_next, non_meds[surv_local])
            z = w_ref * np.minimum(0.0, D_sub - d1_cur[ref_idx, None])
            sum_g[surv_local] += np.sum(z, axis=0)
            sq_g[surv_local] += np.sum(z * z, axis=0)
            t_pulls = t_next

            if t_pulls > 1:
                mu_g = sum_g[surv_local] / float(t_pulls)
                var_g = np.maximum(
                    0.0,
                    (sq_g[surv_local] - (sum_g[surv_local] ** 2) / float(t_pulls))
                    / float(t_pulls - 1),
                )
                r_est = max(float(np.max(mu_g) - np.min(mu_g)), 1e-12)
                ci = np.sqrt(2.0 * var_g * log_term / float(t_pulls)) + (
                    7.0 * r_est * log_term
                ) / (3.0 * float(t_pulls - 1))
                # G(x) <= min_s Delta(s, x) unconditionally since d2 >= d1 >= 0 and w >= 0
                lcb_va = mu_g - ci
                # Tight exact-slot UCB on top-1 estimated virtual arm
                best_va_idx = int(np.argmin(mu_g))
                best_va_cand = non_meds[surv_local[best_va_idx]]
                D_best = _eval_cached_prefix(0, t_pulls, np.array([best_va_cand], dtype=np.int64))[:, 0]
                ref_all = ref_stream[:t_pulls]
                w_all = w[ref_all] * (float(n) / max(w_tot, 1e-300))
                slot_ucbs = np.empty(k_int, dtype=np.float64)
                for s in range(k_int):
                    is_s = n1[ref_all] == s
                    v = np.where(
                        is_s,
                        np.minimum(d2_cur[ref_all], D_best) - d1_cur[ref_all],
                        np.minimum(0.0, D_best - d1_cur[ref_all]),
                    )
                    zv = w_all * v
                    m_s = float(np.mean(zv))
                    sd_s = float(np.std(zv, ddof=1)) if t_pulls > 1 else 0.0
                    slot_ucbs[s] = m_s + math.sqrt(2.0 * max(sd_s * sd_s, 0.0) * log_term / float(t_pulls))
                ucb_va = float(np.min(slot_ucbs))
                keep = lcb_va <= ucb_va
                if not np.any(keep):
                    keep[int(np.argmin(lcb_va))] = True
                surv_local = surv_local[keep]
                if len(surv_local) <= 1:
                    break

        if len(surv_local) == 0:
            break
        mu_surv = sum_g[surv_local] / float(max(t_pulls, 1))
        q = min(16, len(surv_local))
        top_pos = (
            np.argpartition(mu_surv, q - 1)[:q]
            if q < len(surv_local)
            else np.arange(len(surv_local))
        )
        top_cands = non_meds[surv_local[top_pos]]
        if len(top_cands) == 0:
            break

        # Exact full-X FastPAM-style slot evaluation across top virtual-arm survivors
        cand_delta_t = np.broadcast_to(removal_losses[None, :], (len(top_cands), k_int)).copy()
        for start in range(0, n, 4096):
            end = min(n, start + 4096)
            rows = np.arange(start, end, dtype=np.int64)
            D_blk = oracle.eval_batch(rows, top_cands)
            d1_blk = d1_cur[start:end, None]
            d2_blk = d2_cur[start:end, None]
            n1_blk = n1[start:end]
            w_blk = w[start:end, None]
            if k_int == 1:
                cand_delta_t[:, 0] += np.sum(w_blk * (D_blk - d1_blk), axis=0)
            else:
                add_gains = np.sum(w_blk * np.minimum(0.0, D_blk - d1_blk), axis=0)
                cand_delta_t += add_gains[:, None]
                # Exact correction for points currently assigned to slot s
                corr = w_blk * (
                    np.minimum(d2_blk, D_blk) - d2_blk - np.minimum(0.0, D_blk - d1_blk)
                )
                for s in range(k_int):
                    mask_s = n1_blk == s
                    if np.any(mask_s):
                        cand_delta_t[:, s] += np.sum(corr[mask_s], axis=0)

        flat_best = int(np.argmin(cand_delta_t))
        best_c_pos, best_s = divmod(flat_best, k_int)
        best_delta = float(cand_delta_t[best_c_pos, best_s])
        if best_delta >= -tol * max(1.0, td):
            break

        win_c = int(top_cands[best_c_pos])
        chosen[med_arr[best_s]] = False
        chosen[win_c] = True
        med_arr[best_s] = win_c
        n1, n2, d1_cur, d2_cur = oracle.nearest_two(med_arr)
        td = float(np.dot(w, d1_cur))

    dt = float(time.perf_counter() - t0)
    return BaselineRunResult(
        medoid_indices=med_arr,
        reported_td=td,
        regime_used="ref_bandit_pam_pp_neurips2023",
        n_distance_evals=int(oracle.evals),
        dist_matrix_time_sec=0.0,
        solver_only_time_sec=dt,
        end_to_end_time_sec=dt,
        is_reference=True,
        status="ok",
        note="[Reference] BanditPAM++ (NeurIPS 2023 Virtual Arms + CIC)",
    )


def run_coreset_fasterpam(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: int = 8,
    coreset_cap: int = 1024,
    epsilon: float = 0.1,
    sample_weight: Optional[np.ndarray] = None,
    is_metric: Optional[bool] = None,
) -> BaselineRunResult:
    """Build sensitivity coreset + solve with `kmedoids.fasterpam(..., init='random')`."""
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    if metric == "precomputed" or is_metric is False:
        raise UnsupportedMetricError(
            "coreset_fasterpam requires feature matrix with metric/pseudometric structure"
        )
    km_mod = _require_kmedoids()
    from fastmedoid import build_boosted_sensitivity_coreset

    n = int(arr.shape[0])
    t0 = time.perf_counter()
    cs = build_boosted_sensitivity_coreset(
        arr,
        k=k_int,
        metric=metric,
        epsilon=epsilon,
        rng=seed,
        sample_weight=w_out,
        coreset_cap=coreset_cap,
        is_metric=is_metric,
    )
    W_idx = np.asarray(cs.indices, dtype=np.int64)
    w_cs = np.asarray(cs.weights, dtype=np.float64)
    D_W = _compute_exact_distance_matrix(arr[W_idx], metric)
    # Row-scale D_W so `sum_i min_m D_W[i, m]` equals weighted coreset TD
    D_W_weighted = np.ascontiguousarray(D_W * w_cs[:, None], dtype=np.float64)
    t_solve0 = time.perf_counter()
    km_res = km_mod.fasterpam(
        D_W_weighted,
        k_int,
        init="random",
        random_state=seed,
        n_cpu=max(1, int(threads)),
    )
    solve_t = float(time.perf_counter() - t_solve0)
    total_t = float(time.perf_counter() - t0)
    meds = W_idx[np.asarray(km_res.medoids, dtype=np.int64)]
    m = len(W_idx)
    return BaselineRunResult(
        medoid_indices=meds,
        reported_td=None,  # coreset objective != full-X TD
        regime_used="coreset_fasterpam",
        n_distance_evals=int(n * k_int + m * m),
        dist_matrix_time_sec=max(0.0, total_t - solve_t),
        solver_only_time_sec=solve_t,
        end_to_end_time_sec=total_t,
        is_reference=False,
        status="ok",
    )


# ---------------------------------------------------------------------------
# Tier 3: Industry & Production Workhorses
# ---------------------------------------------------------------------------


def _check_kmeans_metric(metric: str, method_name: str) -> None:
    if metric not in KMEANS_SUPPORTED_METRICS:
        raise UnsupportedMetricError(
            f"{method_name} only supports {sorted(KMEANS_SUPPORTED_METRICS)}, got {metric!r}"
        )


def _prepare_kmeans_features(X: np.ndarray, metric: str, dtype: Any) -> np.ndarray:
    arr = np.ascontiguousarray(X, dtype=dtype)
    if metric == "cosine":
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = np.where(norms == 0.0, 0.0, arr / np.where(norms == 0.0, 1.0, norms))
    return np.ascontiguousarray(arr, dtype=dtype)


def run_faiss_kmeans_snap(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: int = 8,
    niter: int = 25,
    sample_weight: Optional[np.ndarray] = None,
) -> BaselineRunResult:
    """Run `faiss.Kmeans` (CPU) + distinct chunked exact medoid snap.

    Restricted to `{'euclidean', 'sqeuclidean', 'cosine'}`; raises
    `UnsupportedMetricError` on `manhattan`, `chebyshev`, `precomputed`.
    """
    _check_kmeans_metric(metric, "faiss_kmeans_snap")
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    try:
        import faiss  # type: ignore[import-not-found]
    except ImportError as exc:
        raise OptionalDependencyMissingError("Package `faiss` is not installed") from exc
    from threadpoolctl import threadpool_limits

    n, d = arr.shape
    X32 = _prepare_kmeans_features(arr, metric, np.float32)
    w32 = np.ascontiguousarray(w_out, dtype=np.float32) if w_out is not None else None
    n_threads = max(1, int(threads))

    t0 = time.perf_counter()
    faiss.omp_set_num_threads(n_threads)
    with threadpool_limits(limits=n_threads):
        km = faiss.Kmeans(
            d,
            k_int,
            niter=niter,
            seed=int(seed),
            spherical=(metric == "cosine"),
            min_points_per_centroid=1,
            verbose=False,
        )
        km.train(X32, weights=w32)
    meds, snap_evals = snap_centroids_to_distinct_medoids(arr, km.centroids, metric=metric)
    dt = float(time.perf_counter() - t0)

    return BaselineRunResult(
        medoid_indices=meds,
        reported_td=None,
        regime_used="external_faiss_kmeans_snap",
        n_distance_evals=int(n * k_int * niter + snap_evals),
        dist_matrix_time_sec=0.0,
        solver_only_time_sec=dt,
        end_to_end_time_sec=dt,
        is_reference=False,
        status="ok",
    )


def run_sklearn_kmeans_snap(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: int = 8,
    sample_weight: Optional[np.ndarray] = None,
) -> BaselineRunResult:
    """Run `sklearn.cluster.KMeans` + distinct chunked exact medoid snap."""
    _check_kmeans_metric(metric, "sklearn_kmeans_snap")
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    try:
        from sklearn.cluster import KMeans
    except ImportError as exc:
        raise OptionalDependencyMissingError("Package `scikit-learn` is not installed") from exc
    from threadpoolctl import threadpool_limits

    n = int(arr.shape[0])
    X_fit = _prepare_kmeans_features(arr, metric, np.float64)
    n_threads = max(1, int(threads))

    t0 = time.perf_counter()
    with threadpool_limits(limits=n_threads):
        km = KMeans(
            n_clusters=k_int,
            init="k-means++",
            n_init=1,
            random_state=seed,
        )
        km.fit(X_fit, sample_weight=w_out)
    meds, snap_evals = snap_centroids_to_distinct_medoids(arr, km.cluster_centers_, metric=metric)
    dt = float(time.perf_counter() - t0)

    return BaselineRunResult(
        medoid_indices=meds,
        reported_td=None,
        regime_used="external_sklearn_kmeans_snap",
        n_distance_evals=int(n * k_int * max(1, int(km.n_iter_)) + snap_evals),
        dist_matrix_time_sec=0.0,
        solver_only_time_sec=dt,
        end_to_end_time_sec=dt,
        is_reference=False,
        status="ok",
    )


def run_sklearn_minibatch_kmeans_snap(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: int = 8,
    batch_size: int = 1024,
    sample_weight: Optional[np.ndarray] = None,
) -> BaselineRunResult:
    """Run `sklearn.cluster.MiniBatchKMeans` + distinct chunked exact medoid snap."""
    _check_kmeans_metric(metric, "sklearn_minibatch_kmeans_snap")
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    try:
        from sklearn.cluster import MiniBatchKMeans
    except ImportError as exc:
        raise OptionalDependencyMissingError("Package `scikit-learn` is not installed") from exc
    from threadpoolctl import threadpool_limits

    n = int(arr.shape[0])
    X_fit = _prepare_kmeans_features(arr, metric, np.float64)
    eff_bs = min(n, max(k_int, int(batch_size)))
    n_threads = max(1, int(threads))

    t0 = time.perf_counter()
    with threadpool_limits(limits=n_threads):
        km = MiniBatchKMeans(
            n_clusters=k_int,
            init="k-means++",
            batch_size=eff_bs,
            n_init=1,
            random_state=seed,
        )
        km.fit(X_fit, sample_weight=w_out)
    meds, snap_evals = snap_centroids_to_distinct_medoids(arr, km.cluster_centers_, metric=metric)
    dt = float(time.perf_counter() - t0)

    return BaselineRunResult(
        medoid_indices=meds,
        reported_td=None,
        regime_used="external_sklearn_minibatch_kmeans_snap",
        n_distance_evals=int(eff_bs * k_int * max(1, int(km.n_iter_)) + snap_evals),
        dist_matrix_time_sec=0.0,
        solver_only_time_sec=dt,
        end_to_end_time_sec=dt,
        is_reference=False,
        status="ok",
    )


def run_kmeans_plus_snap(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: int = 8,
    sample_weight: Optional[np.ndarray] = None,
) -> BaselineRunResult:
    """Run `sklearn.cluster.kmeans_plusplus` seeding + distinct medoid snap."""
    _check_kmeans_metric(metric, "kmeans_plus_snap")
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    try:
        from sklearn.cluster import kmeans_plusplus
    except ImportError as exc:
        raise OptionalDependencyMissingError("Package `scikit-learn` is not installed") from exc
    from threadpoolctl import threadpool_limits

    n = int(arr.shape[0])
    X_fit = _prepare_kmeans_features(arr, metric, np.float64)
    n_threads = max(1, int(threads))

    t0 = time.perf_counter()
    with threadpool_limits(limits=n_threads):
        centers, indices = kmeans_plusplus(
            X_fit,
            n_clusters=k_int,
            sample_weight=w_out,
            random_state=seed,
        )
    idx_arr = np.asarray(indices, dtype=np.int64)
    snap_evals = 0
    if len(np.unique(idx_arr)) == k_int and not np.any((idx_arr < 0) | (idx_arr >= n)):
        meds = idx_arr
    else:
        meds, snap_evals = snap_centroids_to_distinct_medoids(arr, centers, metric=metric)
    dt = float(time.perf_counter() - t0)

    return BaselineRunResult(
        medoid_indices=meds,
        reported_td=None,
        regime_used="external_kmeans_plus_snap",
        n_distance_evals=int(n * k_int + snap_evals),
        dist_matrix_time_sec=0.0,
        solver_only_time_sec=dt,
        end_to_end_time_sec=dt,
        is_reference=False,
        status="ok",
    )


def run_sklearn_extra_kmedoids(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: int = 8,
    method: str = "pam",
    init: str = "k-medoids++",
    sample_weight: Optional[np.ndarray] = None,
) -> BaselineRunResult:
    """Run `sklearn_extra.cluster.KMedoids` (`method='pam'|'alternate'`)."""
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    if w_out is not None:
        raise UnsupportedWeightsError("sklearn_extra.cluster.KMedoids does not support sample_weight")
    try:
        from sklearn_extra.cluster import KMedoids  # type: ignore[import-not-found]
    except ImportError as exc:
        raise OptionalDependencyMissingError(
            "Package `scikit-learn-extra` is not installed"
        ) from exc
    from threadpoolctl import threadpool_limits

    n = int(arr.shape[0])
    n_threads = max(1, int(threads))
    if metric == "precomputed":
        inp = np.ascontiguousarray(arr, dtype=np.float64)
        eff_metric = "precomputed"
    else:
        inp = np.ascontiguousarray(arr, dtype=np.float64)
        eff_metric = metric

    t0 = time.perf_counter()
    with threadpool_limits(limits=n_threads):
        est = KMedoids(
            n_clusters=k_int,
            metric=eff_metric,
            method=method,
            init=init,
            random_state=seed,
        )
        est.fit(inp)
    dt = float(time.perf_counter() - t0)

    meds = np.asarray(est.medoid_indices_, dtype=np.int64)
    # Note: sklearn_extra cosine with zero-norm rows uses sklearn pairwise_distances (1.0 on self),
    # so only trust inertia_ when metric != 'cosine' or return None on cosine for strict oracle match.
    rep_td = None if metric == "cosine" else float(est.inertia_)
    return BaselineRunResult(
        medoid_indices=meds,
        reported_td=rep_td,
        regime_used=f"external_sklearn_extra_{method}",
        n_distance_evals=n * n,
        dist_matrix_time_sec=0.0,
        solver_only_time_sec=dt,
        end_to_end_time_sec=dt,
        is_reference=False,
        status="ok",
    )


def run_kmedoids_alternating(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: Optional[int] = None,
    sample_weight: Optional[np.ndarray] = None,
    D_precomputed: Optional[np.ndarray] = None,
) -> BaselineRunResult:
    """Run `kmedoids.alternating(D, k, init='random')` (Park-Jun style)."""
    _ = threads
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    if w_out is not None:
        raise UnsupportedWeightsError("kmedoids.alternating does not support sample_weight")
    km_mod = _require_kmedoids()
    n = int(arr.shape[0])
    D, dist_t = _prepare_distance_matrix(arr, metric, D_precomputed)

    t0 = time.perf_counter()
    res = km_mod.alternating(D, k_int, init="random", random_state=seed)
    solve_t = float(time.perf_counter() - t0)
    return BaselineRunResult(
        medoid_indices=np.asarray(res.medoids, dtype=np.int64),
        reported_td=float(res.loss),
        regime_used="external_kmedoids_alternating",
        n_distance_evals=n * n,
        dist_matrix_time_sec=dist_t,
        solver_only_time_sec=solve_t,
        end_to_end_time_sec=dist_t + solve_t,
        is_reference=False,
        status="ok",
    )


def run_pyclustering_pam(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: Optional[int] = None,
    sample_weight: Optional[np.ndarray] = None,
    D_precomputed: Optional[np.ndarray] = None,
) -> BaselineRunResult:
    """Run `pyclustering.cluster.kmedoids.kmedoids` with C++ `ccore=True`."""
    _ = threads
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    if w_out is not None:
        raise UnsupportedWeightsError("pyclustering_pam does not support sample_weight")
    try:
        from pyclustering.cluster.kmedoids import kmedoids as pyc_kmedoids  # type: ignore[import-not-found]
        from pyclustering.core.wrapper import ccore_library  # type: ignore[import-not-found]
        from pyclustering.utils.metric import distance_metric, type_metric  # type: ignore[import-not-found]
    except ImportError as exc:
        raise OptionalDependencyMissingError("Package `pyclustering` is not installed") from exc

    if not ccore_library.workable():
        raise OptionalDependencyMissingError("pyclustering ccore library is not workable")

    n = int(arr.shape[0])
    rng = np.random.default_rng(seed)
    init_meds = rng.choice(n, size=k_int, replace=False).tolist()

    if metric in ("cosine", "precomputed"):
        D, dist_t = _prepare_distance_matrix(arr, metric, D_precomputed)
        t0 = time.perf_counter()
        pyc = pyc_kmedoids(D, init_meds, ccore=True, data_type="distance_matrix")
        pyc.process()
        solve_t = float(time.perf_counter() - t0)
    else:
        tm_map = {
            "euclidean": type_metric.EUCLIDEAN,
            "sqeuclidean": type_metric.EUCLIDEAN_SQUARE,
            "manhattan": type_metric.MANHATTAN,
            "chebyshev": type_metric.CHEBYSHEV,
        }
        dist_t = 0.0
        t0 = time.perf_counter()
        pyc = pyc_kmedoids(
            np.ascontiguousarray(arr, dtype=np.float64),
            init_meds,
            ccore=True,
            metric=distance_metric(tm_map[metric]),
            data_type="points",
        )
        pyc.process()
        solve_t = float(time.perf_counter() - t0)

    meds = np.asarray(pyc.get_medoids(), dtype=np.int64)
    return BaselineRunResult(
        medoid_indices=meds,
        reported_td=None,
        regime_used="external_pyclustering_pam",
        n_distance_evals=n * n,
        dist_matrix_time_sec=dist_t,
        solver_only_time_sec=solve_t,
        end_to_end_time_sec=dist_t + solve_t,
        is_reference=False,
        status="ok",
    )


def run_pamae_ref(
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: int = 8,
    n_samples: int = 5,
    sample_size: Optional[int] = None,
    sample_weight: Optional[np.ndarray] = None,
) -> BaselineRunResult:
    """Faithful `[Reference]` PAMAE (Phase I subsample PAM + Phase II assignment & cluster polish)."""
    arr, k_int, w_out = _validate_inputs(X_or_D, k, metric, sample_weight)
    km_mod = _require_kmedoids()
    n = int(arr.shape[0])
    w = np.ones(n, dtype=np.float64) if w_out is None else w_out
    n_cpu = max(1, int(threads))
    m = (
        min(n, max(40 + 2 * k_int, min(512, int(20 * math.sqrt(n)))))
        if sample_size is None
        else min(n, max(k_int, int(sample_size)))
    )

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    n_evals = 0

    # Phase I: solve r subsamples via FasterPAM, pick best seed medoids on full X
    best_meds: Optional[np.ndarray] = None
    best_td = np.inf
    for _ in range(n_samples):
        sub_idx = np.sort(rng.choice(n, size=m, replace=False)).astype(np.int64)
        if metric == "precomputed":
            D_sub = np.ascontiguousarray(arr[np.ix_(sub_idx, sub_idx)], dtype=np.float64)
        else:
            D_sub = _compute_exact_distance_matrix(arr[sub_idx], metric)
        if w_out is not None:
            D_sub = np.ascontiguousarray(D_sub * w[sub_idx, None], dtype=np.float64)
        km_res = km_mod.fasterpam(
            D_sub,
            k_int,
            init="random",
            random_state=int(rng.integers(0, 2**31 - 1)),
            n_cpu=n_cpu,
        )
        cand = sub_idx[np.asarray(km_res.medoids, dtype=np.int64)]
        td = chunked_oracle_total_deviation(arr, cand, metric=metric, sample_weight=w_out)
        n_evals += m * m + n * k_int
        if best_meds is None or td < best_td:
            best_td = td
            best_meds = cand.copy()

    assert best_meds is not None
    meds = best_meds.copy()

    # Phase II: full-dataset Voronoi assignment + per-cluster 1-medoid polish
    labels = np.empty(n, dtype=np.int64)
    if metric == "precomputed":
        sub = arr[:, meds]
        labels[:] = np.argmin(sub, axis=1)
        n_evals += n * k_int
    else:
        M = arr[meds]
        for start in range(0, n, 4096):
            end = min(n, start + 4096)
            d_blk = _compute_distance_block(arr[start:end], M, metric)
            labels[start:end] = np.argmin(d_blk, axis=1)
            n_evals += (end - start) * k_int

    for s in range(k_int):
        cl_idx = np.where(labels == s)[0].astype(np.int64)
        if len(cl_idx) <= 1:
            continue
        # Subsample large clusters to cap per-cluster polish at O(c_cap^2)
        if len(cl_idx) > 256:
            pool_idx = rng.choice(cl_idx, size=256, replace=False).astype(np.int64)
            if meds[s] not in pool_idx:
                pool_idx[0] = meds[s]
        else:
            pool_idx = cl_idx

        if metric == "precomputed":
            D_cl = arr[np.ix_(cl_idx, pool_idx)]
        else:
            D_cl = _compute_distance_block(arr[cl_idx], arr[pool_idx], metric)
        n_evals += len(cl_idx) * len(pool_idx)
        costs = w[cl_idx] @ D_cl
        best_local = int(np.argmin(costs))
        new_m = int(pool_idx[best_local])
        if new_m != meds[s] and new_m not in set(int(x) for x in meds):
            meds[s] = new_m

    final_td = chunked_oracle_total_deviation(arr, meds, metric=metric, sample_weight=w_out)
    if final_td > best_td:
        meds = best_meds
        final_td = best_td

    dt = float(time.perf_counter() - t0)
    return BaselineRunResult(
        medoid_indices=meds,
        reported_td=float(final_td),
        regime_used="ref_pamae",
        n_distance_evals=int(n_evals),
        dist_matrix_time_sec=0.0,
        solver_only_time_sec=dt,
        end_to_end_time_sec=dt,
        is_reference=True,
        status="ok",
        note="[Reference] PAMAE Phase I+II",
    )


# ---------------------------------------------------------------------------
# Baseline Registry (Complete 4-Tier Portfolio)
# ---------------------------------------------------------------------------


BASELINE_REGISTRY: dict[str, dict[str, Any]] = {
    # Tier 1: FastMedoid Family
    "fastmedoid_cpu": {
        "tier": "fastmedoid",
        "runner": run_fastmedoid_cpu,
        "is_reference": False,
        "is_o_n2": False,
        "supports_weights": True,
        "supported_metrics": ALL_METRICS,
        "requires_package": "fastmedoid",
    },
    "fastmedoid_cuda": {
        "tier": "fastmedoid",
        "runner": run_fastmedoid_cuda,
        "is_reference": False,
        "is_o_n2": False,
        "supports_weights": True,
        "supported_metrics": ALL_METRICS,
        "requires_package": "fastmedoid",
    },
    "fastmedoid_certified": {
        "tier": "fastmedoid",
        "runner": run_fastmedoid_certified,
        "is_reference": False,
        "is_o_n2": False,
        "supports_weights": True,
        "supported_metrics": ALL_METRICS,
        "requires_package": "fastmedoid",
    },
    "fastmedoid_v2_python": {
        "tier": "fastmedoid",
        "runner": run_fastmedoid_v2_python,
        "is_reference": False,
        "is_o_n2": False,
        "supports_weights": True,
        "supported_metrics": ALL_METRICS,
        "requires_package": "fastmedoid",
    },
    # Tier 2: Recent Academic SOTA
    "kmedoids_fasterpam_random": {
        "tier": "academic_sota",
        "runner": run_kmedoids_fasterpam_random,
        "is_reference": False,
        "is_o_n2": True,
        "supports_weights": False,
        "supported_metrics": ALL_METRICS,
        "requires_package": "kmedoids",
    },
    "kmedoids_fasterpam_build": {
        "tier": "academic_sota",
        "runner": run_kmedoids_fasterpam_build,
        "is_reference": False,
        "is_o_n2": True,
        "supports_weights": False,
        "supported_metrics": ALL_METRICS,
        "requires_package": "kmedoids",
    },
    "kmedoids_fastpam1": {
        "tier": "academic_sota",
        "runner": run_kmedoids_fastpam1,
        "is_reference": False,
        "is_o_n2": True,
        "supports_weights": False,
        "supported_metrics": ALL_METRICS,
        "requires_package": "kmedoids",
    },
    "kmedoids_pam": {
        "tier": "academic_sota",
        "runner": run_kmedoids_pam,
        "is_reference": False,
        "is_o_n2": True,
        "supports_weights": False,
        "supported_metrics": ALL_METRICS,
        "requires_package": "kmedoids",
    },
    "kmedoids_fasterclara": {
        "tier": "academic_sota",
        "runner": run_kmedoids_fasterclara,
        "is_reference": False,
        "is_o_n2": False,
        "supports_weights": False,
        "supported_metrics": ALL_METRICS,
        "requires_package": "kmedoids",
    },
    "onebatch": {
        "tier": "academic_sota",
        "runner": run_onebatch_pam,
        "is_reference": False,
        "is_o_n2": False,
        "supports_weights": True,
        "supported_metrics": ALL_METRICS,
        "requires_package": "onebatch",
    },
    "bandit_pam_ref": {
        "tier": "academic_sota",
        "runner": run_bandit_pam_ref,
        "is_reference": True,
        "is_o_n2": False,
        "supports_weights": True,
        "supported_metrics": ALL_METRICS,
        "requires_package": None,
    },
    "bandit_pam_pp_ref": {
        "tier": "academic_sota",
        "runner": run_bandit_pam_pp_ref,
        "is_reference": True,
        "is_o_n2": False,
        "supports_weights": True,
        "supported_metrics": ALL_METRICS,
        "requires_package": None,
    },
    "coreset_fasterpam": {
        "tier": "academic_sota",
        "runner": run_coreset_fasterpam,
        "is_reference": False,
        "is_o_n2": False,
        "supports_weights": True,
        "supported_metrics": FEATURE_METRICS,
        "requires_package": "kmedoids",
    },
    # Tier 3: Industry & Production Workhorses
    "faiss_kmeans_snap": {
        "tier": "industry",
        "runner": run_faiss_kmeans_snap,
        "is_reference": False,
        "is_o_n2": False,
        "supports_weights": True,
        "supported_metrics": tuple(sorted(KMEANS_SUPPORTED_METRICS)),
        "requires_package": "faiss",
    },
    "sklearn_kmeans_snap": {
        "tier": "industry",
        "runner": run_sklearn_kmeans_snap,
        "is_reference": False,
        "is_o_n2": False,
        "supports_weights": True,
        "supported_metrics": tuple(sorted(KMEANS_SUPPORTED_METRICS)),
        "requires_package": "sklearn",
    },
    "sklearn_minibatch_kmeans_snap": {
        "tier": "industry",
        "runner": run_sklearn_minibatch_kmeans_snap,
        "is_reference": False,
        "is_o_n2": False,
        "supports_weights": True,
        "supported_metrics": tuple(sorted(KMEANS_SUPPORTED_METRICS)),
        "requires_package": "sklearn",
    },
    "kmeans_plus_snap": {
        "tier": "industry",
        "runner": run_kmeans_plus_snap,
        "is_reference": False,
        "is_o_n2": False,
        "supports_weights": True,
        "supported_metrics": tuple(sorted(KMEANS_SUPPORTED_METRICS)),
        "requires_package": "sklearn",
    },
    "sklearn_extra_kmedoids": {
        "tier": "industry",
        "runner": run_sklearn_extra_kmedoids,
        "is_reference": False,
        "is_o_n2": True,
        "supports_weights": False,
        "supported_metrics": ALL_METRICS,
        "requires_package": "sklearn_extra",
    },
    "kmedoids_alternating": {
        "tier": "industry",
        "runner": run_kmedoids_alternating,
        "is_reference": False,
        "is_o_n2": True,
        "supports_weights": False,
        "supported_metrics": ALL_METRICS,
        "requires_package": "kmedoids",
    },
    "pyclustering_pam": {
        "tier": "industry",
        "runner": run_pyclustering_pam,
        "is_reference": False,
        "is_o_n2": True,
        "supports_weights": False,
        "supported_metrics": ALL_METRICS,
        "requires_package": "pyclustering",
    },
    "pamae_ref": {
        "tier": "industry",
        "runner": run_pamae_ref,
        "is_reference": True,
        "is_o_n2": False,
        "supports_weights": True,
        "supported_metrics": ALL_METRICS,
        "requires_package": "kmedoids",
    },
    # Tier 4: Classical & Exact Oracles (handled natively in run_benchmarks.py)
    "classic_pam": {
        "tier": "classical_oracle",
        "runner": None,
        "is_reference": False,
        "is_o_n2": True,
        "supports_weights": True,
        "supported_metrics": ALL_METRICS,
        "requires_package": "fastmedoid",
    },
    "fast_pam1": {
        "tier": "classical_oracle",
        "runner": None,
        "is_reference": False,
        "is_o_n2": True,
        "supports_weights": True,
        "supported_metrics": ALL_METRICS,
        "requires_package": "fastmedoid",
    },
    "faster_pam": {
        "tier": "classical_oracle",
        "runner": None,
        "is_reference": False,
        "is_o_n2": True,
        "supports_weights": True,
        "supported_metrics": ALL_METRICS,
        "requires_package": "fastmedoid",
    },
    "park_jun": {
        "tier": "classical_oracle",
        "runner": None,
        "is_reference": False,
        "is_o_n2": True,
        "supports_weights": True,
        "supported_metrics": ALL_METRICS,
        "requires_package": "fastmedoid",
    },
    "clara": {
        "tier": "classical_oracle",
        "runner": None,
        "is_reference": False,
        "is_o_n2": False,
        "supports_weights": True,
        "supported_metrics": ALL_METRICS,
        "requires_package": "fastmedoid",
    },
    "clarans": {
        "tier": "classical_oracle",
        "runner": None,
        "is_reference": False,
        "is_o_n2": False,
        "supports_weights": True,
        "supported_metrics": ALL_METRICS,
        "requires_package": "fastmedoid",
    },
    "highs_ilp": {
        "tier": "classical_oracle",
        "runner": None,
        "is_reference": False,
        "is_o_n2": True,
        "supports_weights": True,
        "supported_metrics": ALL_METRICS,
        "requires_package": "scipy",
    },
}


def run_baseline_by_name(
    method: str,
    X_or_D: np.ndarray,
    k: int,
    metric: str = "euclidean",
    seed: int = 42,
    *,
    threads: int = 8,
    sample_weight: Optional[np.ndarray] = None,
    is_metric: Optional[bool] = None,
    **kwargs: Any,
) -> BaselineRunResult:
    """Dispatch a registered baseline method by name."""
    if method.startswith("banditpam"):
        ok, _, status = try_import_banditpam()
        if not ok:
            return BaselineRunResult(
                medoid_indices=np.empty(0, dtype=np.int64),
                reported_td=None,
                regime_used="",
                n_distance_evals=0,
                dist_matrix_time_sec=0.0,
                solver_only_time_sec=0.0,
                end_to_end_time_sec=0.0,
                is_reference=False,
                status=status,
                note="Official banditpam package not installed",
            )
    if method not in BASELINE_REGISTRY:
        raise ValueError(f"Unknown baseline method {method!r}")
    spec = BASELINE_REGISTRY[method]
    runner: Optional[Callable[..., BaselineRunResult]] = spec.get("runner")
    if runner is None:
        raise ValueError(f"Method {method!r} is handled directly by run_benchmarks.py")

    sig_params = inspect.signature(runner).parameters
    call_kwargs: dict[str, Any] = dict(kwargs)
    if "threads" in sig_params:
        call_kwargs["threads"] = threads
    if "sample_weight" in sig_params:
        call_kwargs["sample_weight"] = sample_weight
    if "is_metric" in sig_params:
        call_kwargs["is_metric"] = is_metric
    return runner(X_or_D, k, metric=metric, seed=seed, **call_kwargs)


__all__ = [
    "ALL_METRICS",
    "FEATURE_METRICS",
    "KMEANS_SUPPORTED_METRICS",
    "BASELINE_REGISTRY",
    "BaselineRunResult",
    "UnsupportedMetricError",
    "UnsupportedWeightsError",
    "OptionalDependencyMissingError",
    "chunked_oracle_total_deviation",
    "snap_centroids_to_distinct_medoids",
    "try_import_banditpam",
    "run_fastmedoid",
    "run_fastmedoid_cpu",
    "run_fastmedoid_cuda",
    "run_fastmedoid_certified",
    "run_fastmedoid_v2_python",
    "run_kmedoids_fasterpam_random",
    "run_kmedoids_fasterpam_build",
    "run_kmedoids_fastpam1",
    "run_kmedoids_pam",
    "run_kmedoids_fasterclara",
    "run_onebatch_pam",
    "run_bandit_pam_ref",
    "run_bandit_pam_pp_ref",
    "run_coreset_fasterpam",
    "run_faiss_kmeans_snap",
    "run_sklearn_kmeans_snap",
    "run_sklearn_minibatch_kmeans_snap",
    "run_kmeans_plus_snap",
    "run_sklearn_extra_kmedoids",
    "run_kmedoids_alternating",
    "run_pyclustering_pam",
    "run_pamae_ref",
    "run_baseline_by_name",
]
