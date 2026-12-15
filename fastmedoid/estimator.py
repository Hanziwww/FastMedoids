# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unified FastMedoid estimator and backend dispatch (auto / rust / cuda / python)."""

from __future__ import annotations

import dataclasses
from typing import Any, Optional, Union

import numpy as np

from fastmedoid._compat import (
    MedoidResult,
    RegimeConfig,
    normalize_medoid_result,
    rust_tuple_to_medoid_result,
    validate_backend,
    validate_device,
    validate_dissimilarity_matrix,
    validate_epsilon,
    validate_features,
    validate_k,
    validate_method,
    validate_metric,
    validate_metric_certification,
    validate_regime_config,
    validate_rng,
    validate_weights,
)
from fastmedoid.ablations import VALID_PRECISION_MODES, AblationConfig

try:
    from fastmedoid import _fastmedoid_rs as _rs
except ImportError:  # pragma: no cover
    _rs = None


def has_rust_extension() -> bool:
    """Return True iff the compiled `_fastmedoid_rs` PyO3 extension is importable."""
    return _rs is not None


def rust_solver_available() -> bool:
    """Return True iff `_fastmedoid_rs` exposes functional k-medoids solver kernels."""
    if _rs is None:
        return False
    solve_fn = getattr(_rs, "solve", None)
    if not callable(solve_fn):
        return False
    caps_fn = getattr(_rs, "capabilities", None)
    if callable(caps_fn):
        try:
            return bool(caps_fn().get("solver", False))
        except Exception:
            return False
    return False


def cuda_backend_available() -> bool:
    """Return True iff native Rust CUDA execution is available."""
    if _rs is None:
        return False
    caps_fn = getattr(_rs, "capabilities", None)
    if callable(caps_fn):
        try:
            return bool(caps_fn().get("cuda", False))
        except Exception:
            return False
    return False


def get_backend_info() -> dict[str, Any]:
    """Return a diagnostic dictionary describing available execution backends."""
    rust_ext = has_rust_extension()
    rust_ver: Optional[str] = None
    if rust_ext:
        ver_fn = getattr(_rs, "version", None)
        if callable(ver_fn):
            try:
                rust_ver = str(ver_fn())
            except Exception:
                rust_ver = None
    return {
        "rust_extension": rust_ext,
        "rust_version": rust_ver,
        "rust_solver": rust_solver_available(),
        "cuda_available": cuda_backend_available(),
        "python_available": True,
    }


class FastMedoid:
    """Unified multi-regime k-medoids estimator across Rust, CUDA, and Python backends.

    Parameters match `fast_kmedoids.GeoBanditMedoids` with additive `backend`
    and `ablation` controls.
    """

    def __init__(
        self,
        n_clusters: int,
        metric: str = "euclidean",
        method: str = "auto",
        epsilon: float = 0.05,
        device: str = "auto",
        backend: str = "auto",
        is_metric: Optional[bool] = None,
        random_state: Optional[Union[int, np.random.Generator]] = None,
        config: Optional[RegimeConfig] = None,
        ablation: Optional[AblationConfig] = None,
        certified: bool = False,
        precision_mode: Optional[str] = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.metric = metric
        self.method = method
        self.epsilon = epsilon
        self.device = device
        self.backend = backend
        self.is_metric = is_metric
        self.random_state = random_state
        self.config = config
        self.ablation = ablation
        self.certified = certified
        self.precision_mode = precision_mode

    def _validate_all(
        self,
    ) -> tuple[str, str, float, str, str, RegimeConfig, AblationConfig]:
        metric = validate_metric(self.metric)
        method = validate_method(self.method)
        eps = validate_epsilon(self.epsilon)
        device = validate_device(self.device)
        backend = validate_backend(self.backend)
        cfg = validate_regime_config(self.config)

        if not isinstance(self.certified, (bool, np.bool_)):
            raise ValueError(
                f"certified must be a bool, got {type(self.certified).__name__}"
            )
        if self.precision_mode is not None:
            if (
                not isinstance(self.precision_mode, str)
                or self.precision_mode not in VALID_PRECISION_MODES
            ):
                raise ValueError(
                    f"precision_mode must be one of {VALID_PRECISION_MODES} or None, "
                    f"got {self.precision_mode!r}"
                )

        if self.ablation is None:
            abl = AblationConfig()
        elif isinstance(self.ablation, AblationConfig):
            abl = self.ablation
        else:
            raise ValueError(
                f"ablation must be AblationConfig or None, got {type(self.ablation).__name__}"
            )

        if backend == "cuda" and device == "cpu":
            raise ValueError("backend='cuda' conflicts with device='cpu'")

        return metric, method, eps, device, backend, cfg, abl

    def _resolve_backend(self, backend: str, device: str) -> str:
        if backend == "python":
            return "python"
        if backend == "rust":
            if not has_rust_extension():
                raise RuntimeError(
                    "fastmedoid._fastmedoid_rs extension is not built; "
                    "run scripts/build_rust.ps1 or use backend='python'"
                )
            if not rust_solver_available():
                raise NotImplementedError(
                    "Rust k-medoids solver kernels are not yet implemented "
                    "(planned for M2/M3); use backend='auto' or backend='python'"
                )
            if device == "cuda" and not cuda_backend_available():
                raise RuntimeError(
                    "CUDA backend requested, but no CUDA device is available"
                )
            return "rust"
        if backend == "cuda":
            if not cuda_backend_available():
                raise RuntimeError(
                    "CUDA backend requested, but no CUDA device is available"
                )
            return "cuda"

        # backend == "auto"
        if device == "cuda":
            if not cuda_backend_available():
                raise RuntimeError(
                    "CUDA device requested, but no CUDA device is available"
                )
            return "cuda" if rust_solver_available() else "python"
        if rust_solver_available():
            return "rust"
        return "python"

    def fit(
        self,
        X: np.ndarray,
        y: Optional[object] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> FastMedoid:
        """Fit FastMedoid on feature matrix `X` or precomputed dissimilarity matrix."""
        metric, method, eps, device, backend, cfg, abl = self._validate_all()

        is_precomputed = metric == "precomputed"
        if is_precomputed:
            D_arr = validate_dissimilarity_matrix(X, name="D")
            n = D_arr.shape[0]
            validate_metric_certification("precomputed", self.is_metric, D=D_arr, spot_check=True)
            data_arr = D_arr
        else:
            X_arr = validate_features(X, name="X", dtype=None)
            n = X_arr.shape[0]
            validate_metric_certification(metric, self.is_metric, D=None, spot_check=False)
            data_arr = X_arr

        k = validate_k(self.n_clusters, n)
        w = validate_weights(sample_weight, n)
        rng = validate_rng(self.random_state)

        if is_precomputed and method == "coreset":
            raise ValueError(
                "method='coreset' requires feature matrix X, not metric='precomputed'"
            )

        effective_cfg = abl.to_regime_config(cfg)
        if bool(self.certified):
            effective_cfg = dataclasses.replace(effective_cfg, certified=True)
        effective_abl = (
            dataclasses.replace(abl, precision_mode=self.precision_mode)
            if self.precision_mode is not None
            else abl
        )
        selected_backend = self._resolve_backend(backend, device)

        use_rs_solve = (
            selected_backend in ("rust", "cuda")
            and rust_solver_available()
            and _rs is not None
        )

        if use_rs_solve:
            seed_val: Optional[int]
            if isinstance(self.random_state, (int, np.integer)):
                raw_seed = int(self.random_state)
                if raw_seed < 2**64:
                    seed_val = raw_seed
                else:
                    seed_val = int(
                        np.random.default_rng(raw_seed).integers(
                            0, np.iinfo(np.uint64).max, dtype=np.uint64
                        )
                    )
            elif self.random_state is None:
                seed_val = None
            else:
                seed_val = int(rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
            eff_rs_device = "cuda" if selected_backend == "cuda" else device
            try:
                raw = _rs.solve(
                    np.ascontiguousarray(data_arr),
                    k=k,
                    metric=metric,
                    method=method,
                    epsilon=eps,
                    is_metric=self.is_metric,
                    sample_weight=w if sample_weight is not None else None,
                    seed=seed_val,
                    config=effective_cfg,
                    ablation=effective_abl.to_dict(),
                    device=eff_rs_device,
                    certified=bool(effective_cfg.certified),
                    precision_mode=effective_abl.precision_mode,
                )
                res = rust_tuple_to_medoid_result(raw)
            except NotImplementedError:
                if backend == "rust":
                    raise
                selected_backend = "python"
                res = None  # type: ignore[assignment]
        else:
            res = None  # type: ignore[assignment]

        if res is None:
            eff_device = "cuda" if selected_backend == "cuda" else device
            from fastmedoid._v2_legacy.router import (
                GeoBanditMedoids as _LegacyGeoBanditMedoids,
            )
            from fastmedoid._v2_legacy.types import (
                RegimeConfig as _LegacyRegimeConfig,
            )

            legacy_field_names = {
                f.name for f in dataclasses.fields(_LegacyRegimeConfig)
            }
            legacy_cfg = _LegacyRegimeConfig(
                **{
                    name: getattr(effective_cfg, name)
                    for name in legacy_field_names
                    if hasattr(effective_cfg, name)
                }
            )
            est = _LegacyGeoBanditMedoids(
                n_clusters=k,
                metric=metric,
                method=method,
                epsilon=eps,
                device=eff_device,
                is_metric=self.is_metric,
                random_state=self.random_state,
                config=legacy_cfg,
            ).fit(X, y=y, sample_weight=sample_weight)
            raw_r = est.result_
            res = normalize_medoid_result(
                MedoidResult(
                    medoid_indices=raw_r.medoid_indices,
                    labels=raw_r.labels,
                    total_deviation=raw_r.total_deviation,
                    n_iter=raw_r.n_iter,
                    n_distance_evals=raw_r.n_distance_evals,
                    regime_used=raw_r.regime_used,
                    converged=raw_r.converged,
                    diagnostics=raw_r.diagnostics,
                )
            )

        self.result_: MedoidResult = res
        self.medoid_indices_: np.ndarray = res.medoid_indices
        self.labels_: np.ndarray = res.labels
        self.inertia_: float = float(res.total_deviation)
        self.backend_used_: str = selected_backend
        return self

    def fit_predict(
        self,
        X: np.ndarray,
        y: Optional[object] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Fit FastMedoid and return cluster assignment labels."""
        return self.fit(X, y=y, sample_weight=sample_weight).labels_


__all__ = [
    "FastMedoid",
    "has_rust_extension",
    "rust_solver_available",
    "cuda_backend_available",
    "get_backend_info",
]
