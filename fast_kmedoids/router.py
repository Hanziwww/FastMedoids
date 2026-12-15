# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unified auto-router and scikit-learn-compatible GeoBanditMedoids estimator."""

from __future__ import annotations

import dataclasses
from typing import Optional, Union

import numpy as np

from fast_kmedoids._rs_bridge import (
    build_ablation_dict,
    fold_rng_to_seed,
    get_rs,
    prep_2d_array,
    resolve_weights_pair,
    tuple_to_medoid_result,
    validate_device_str,
    validate_non_bool_float,
    validate_precision_mode,
    validate_strict_bool,
)
from fast_kmedoids.metrics import (
    VALID_METRICS,
    validate_dissimilarity_matrix,
    validate_features,
    validate_k,
    validate_metric_certification,
    validate_rng,
    validate_weights,
)
from fast_kmedoids.types import MedoidResult, RegimeConfig

_VALID_METHODS = frozenset(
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


class GeoBanditMedoids:
    """Unified multi-regime k-medoids estimator routing to canonical `_fastmedoid_rs`.

    Attributes set after `.fit(X, y=None, sample_weight=None)`:
        medoid_indices_: `np.ndarray` of shape `(n_clusters,)` (`int64`).
        labels_: `np.ndarray` of shape `(n,)` (`int64`).
        inertia_: `float` weighted total deviation.
        result_: `MedoidResult` container with full execution diagnostics.
    """

    def __init__(
        self,
        n_clusters: int,
        metric: str = "euclidean",
        method: str = "auto",
        epsilon: float = 0.05,
        device: str = "auto",
        is_metric: Optional[bool] = None,
        random_state: Optional[Union[int, np.random.Generator]] = None,
        config: Optional[RegimeConfig] = None,
        certified: bool = False,
        precision_mode: Optional[str] = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.metric = metric
        self.method = method
        self.epsilon = epsilon
        self.device = device
        self.is_metric = is_metric
        self.random_state = random_state
        self.config = config
        self.certified = certified
        self.precision_mode = precision_mode

    def _validate_hyperparams(
        self,
    ) -> tuple[str, float, str, RegimeConfig, bool, Optional[str]]:
        if not isinstance(self.metric, str) or self.metric not in VALID_METRICS:
            raise ValueError(
                f"Unknown metric {self.metric!r}; expected one of {VALID_METRICS}"
            )
        if not isinstance(self.method, str) or self.method not in _VALID_METHODS:
            raise ValueError(
                f"Unknown method {self.method!r}; expected one of {sorted(_VALID_METHODS)}"
            )
        eps = validate_non_bool_float(
            self.epsilon, "epsilon", min_val=0.0, strict_min=True
        )
        dev = validate_device_str(self.device)
        if self.config is None:
            cfg = RegimeConfig()
        elif isinstance(self.config, RegimeConfig):
            validate_strict_bool(self.config.certified, "RegimeConfig.certified")
            cfg = self.config
        else:
            raise ValueError(
                f"config must be RegimeConfig or None, got {type(self.config).__name__}"
            )
        cert_flag = validate_strict_bool(self.certified, "certified")
        p_mode = validate_precision_mode(self.precision_mode)
        return self.method, eps, dev, cfg, cert_flag, p_mode

    def fit(
        self,
        X: np.ndarray,
        y: Optional[object] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> GeoBanditMedoids:
        """Fit k-medoids on feature matrix X or precomputed dissimilarity matrix."""
        _ = y
        method, eps, device, cfg, cert_flag, p_mode = self._validate_hyperparams()
        is_precomputed = self.metric == "precomputed"

        if is_precomputed:
            D_arr = validate_dissimilarity_matrix(X, name="D")
            n = D_arr.shape[0]
            validate_metric_certification(
                "precomputed", self.is_metric, D=D_arr, spot_check=True
            )
            arr = prep_2d_array(D_arr, name="D", force_f64=True)
        else:
            X_arr = validate_features(X, name="X", dtype=None)
            n = X_arr.shape[0]
            validate_metric_certification(
                self.metric, self.is_metric, D=None, spot_check=False
            )
            arr = prep_2d_array(X_arr, name="X")

        k = validate_k(self.n_clusters, n)
        validate_weights(sample_weight, n)
        validate_rng(self.random_state)
        w_arg = resolve_weights_pair(sample_weight=sample_weight)

        if is_precomputed and method == "coreset":
            raise ValueError(
                "method='coreset' requires feature matrix X, not metric='precomputed'"
            )

        effective_cfg = (
            dataclasses.replace(cfg, certified=True) if cert_flag else cfg
        )
        seed = fold_rng_to_seed(random_state=self.random_state)
        abl = build_ablation_dict(p_mode)

        raw = get_rs().solve(
            arr,
            k=k,
            metric=self.metric,
            method=method,
            epsilon=eps,
            is_metric=self.is_metric,
            sample_weight=w_arg,
            seed=seed,
            config=effective_cfg,
            ablation=abl,
            device=device,
            certified=bool(effective_cfg.certified),
            precision_mode=p_mode,
        )
        res = tuple_to_medoid_result(raw)
        self.result_: MedoidResult = res
        self.medoid_indices_: np.ndarray = res.medoid_indices
        self.labels_: np.ndarray = res.labels
        self.inertia_: float = float(res.total_deviation)
        return self

    def fit_predict(
        self,
        X: np.ndarray,
        y: Optional[object] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Fit k-medoids and return cluster assignment labels."""
        return self.fit(X, y=y, sample_weight=sample_weight).labels_


__all__ = ["GeoBanditMedoids"]
