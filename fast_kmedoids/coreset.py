# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Boosted D^p seeding, Theorem 6 sensitivity coreset, and Bipartite PAM wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Union

import numpy as np

from fast_kmedoids._rs_bridge import (
    build_ablation_dict,
    fold_rng_to_seed,
    get_rs,
    prep_2d_array,
    prep_int_1d_array,
    resolve_weights_pair,
    tuple_to_medoid_result,
    validate_device_str,
    validate_non_bool_float,
    validate_non_bool_int,
    validate_precision_mode,
    validate_strict_bool,
)
from fast_kmedoids.metrics import (
    validate_dissimilarity_matrix,
    validate_features,
    validate_k,
    validate_metric_certification,
    validate_rng,
    validate_weights,
)
from fast_kmedoids.types import MedoidResult


@dataclass
class CoresetResult:
    """Sensitivity coreset and Theorem 6 certificate metadata."""

    indices: np.ndarray
    weights: np.ndarray
    raw_weights: np.ndarray
    r_w: float
    epsilon: float
    epsilon_eff: float
    delta: float
    p_exponent: int
    n_trials: int
    alpha: float
    total_sensitivity: float
    seed_centers: np.ndarray
    seed_cost: float
    is_exact: bool
    is_certified_coreset: bool = False
    m_bernstein: Optional[int] = None


def d1_seeding(
    X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    weights: Optional[np.ndarray] = None,
    rng: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
    delta: float = 0.05,
    n_trials: Optional[int] = None,
    is_metric: Optional[bool] = None,
    precision_mode: str = "auto",
) -> np.ndarray:
    """Boosted weighted D^1/D^2-seeding (Theorem 6.1) via canonical Rust backend."""
    arr = prep_2d_array(X, name="X")
    k_int = validate_non_bool_int(k, "k", 1)
    w = resolve_weights_pair(weights, sample_weight)
    seed = fold_rng_to_seed(rng=rng)
    dev = validate_device_str(device)
    delta_f = validate_non_bool_float(
        delta, "delta", min_val=0.0, strict_min=True, max_val=1.0, strict_max=True
    )
    nt = None if n_trials is None else validate_non_bool_int(n_trials, "n_trials", 1)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    p_mode = validate_precision_mode(precision_mode) or "auto"
    out = get_rs().d1_seeding(
        arr,
        k_int,
        metric=metric,
        sample_weight=w,
        seed=seed,
        delta=delta_f,
        n_trials=nt,
        is_metric=is_m,
        device=dev,
        precision_mode=p_mode,
    )
    return np.ascontiguousarray(out, dtype=np.int64)


def build_boosted_sensitivity_coreset(
    X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    epsilon: float = 0.05,
    rng: Optional[Union[int, np.random.Generator]] = None,
    weights: Optional[np.ndarray] = None,
    device: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
    delta: float = 0.05,
    n_trials: Optional[int] = None,
    coreset_cap: int = 10_000,
    is_metric: Optional[bool] = None,
    precision_mode: str = "auto",
    certified: bool = False,
) -> CoresetResult:
    """Construct a boosted high-probability (1+epsilon) sensitivity coreset (Theorem 6)."""
    arr = prep_2d_array(X, name="X")
    k_int = validate_non_bool_int(k, "k", 1)
    eps = validate_non_bool_float(epsilon, "epsilon", min_val=0.0, strict_min=True)
    seed = fold_rng_to_seed(rng=rng)
    w = resolve_weights_pair(weights, sample_weight)
    dev = validate_device_str(device)
    delta_f = validate_non_bool_float(
        delta, "delta", min_val=0.0, strict_min=True, max_val=1.0, strict_max=True
    )
    nt = None if n_trials is None else validate_non_bool_int(n_trials, "n_trials", 1)
    cap = validate_non_bool_int(coreset_cap, "coreset_cap", 1)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    p_mode = validate_precision_mode(precision_mode) or "auto"
    cert = validate_strict_bool(certified, "certified")

    d = get_rs().build_boosted_sensitivity_coreset(
        arr,
        k_int,
        metric=metric,
        epsilon=eps,
        sample_weight=w,
        delta=delta_f,
        n_trials=nt,
        coreset_cap=cap,
        seed=seed,
        is_metric=is_m,
        precision_mode=p_mode,
        device=dev,
        certified=cert,
    )
    return CoresetResult(
        indices=np.ascontiguousarray(d["indices"], dtype=np.int64),
        weights=np.ascontiguousarray(d["weights"], dtype=np.float64),
        raw_weights=np.ascontiguousarray(d["raw_weights"], dtype=np.float64),
        r_w=float(d["r_w"]),
        epsilon=float(d["epsilon"]),
        epsilon_eff=float(d["epsilon_eff"]),
        delta=float(d["delta"]),
        p_exponent=int(d["p_exponent"]),
        n_trials=int(d["n_trials"]),
        alpha=float(d["alpha"]),
        total_sensitivity=float(d["total_sensitivity"]),
        seed_centers=np.ascontiguousarray(d["seed_centers"], dtype=np.int64),
        seed_cost=float(d["seed_cost"]),
        is_exact=bool(d["is_exact"]),
        is_certified_coreset=bool(d.get("is_certified_coreset", False)),
        m_bernstein=(
            int(d["m_bernstein"]) if d.get("m_bernstein") is not None else None
        ),
    )


def build_sensitivity_coreset(
    X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    epsilon: float = 0.05,
    rng: Optional[Union[int, np.random.Generator]] = None,
    weights: Optional[np.ndarray] = None,
    device: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
    delta: float = 0.05,
    is_metric: Optional[bool] = None,
    precision_mode: str = "auto",
    certified: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a weighted sensitivity coreset `(W, w)` for k-medoids."""
    arr = prep_2d_array(X, name="X")
    k_int = validate_non_bool_int(k, "k", 1)
    eps = validate_non_bool_float(epsilon, "epsilon", min_val=0.0, strict_min=True)
    seed = fold_rng_to_seed(rng=rng)
    w = resolve_weights_pair(weights, sample_weight)
    dev = validate_device_str(device)
    delta_f = validate_non_bool_float(
        delta, "delta", min_val=0.0, strict_min=True, max_val=1.0, strict_max=True
    )
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    p_mode = validate_precision_mode(precision_mode) or "auto"
    cert = validate_strict_bool(certified, "certified")

    idx, cw = get_rs().build_sensitivity_coreset(
        arr,
        k_int,
        metric=metric,
        epsilon=eps,
        seed=seed,
        sample_weight=w,
        device=dev,
        delta=delta_f,
        is_metric=is_m,
        precision_mode=p_mode,
        certified=cert,
    )
    return (
        np.ascontiguousarray(idx, dtype=np.int64),
        np.ascontiguousarray(cw, dtype=np.float64),
    )


def bipartite_pam(
    D_or_X: np.ndarray,
    clients: np.ndarray,
    client_weights: np.ndarray,
    k: int,
    metric: str = "euclidean",
    candidates: Optional[np.ndarray] = None,
    init: Union[str, np.ndarray, list[int]] = "pam_w",
    batch_size: int = 64,
    tol: float = 1e-9,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    trishell_hook: Optional[Callable[..., MedoidResult]] = None,
    use_trishell: bool = True,
    precision_mode: str = "auto",
) -> MedoidResult:
    """Bipartite Batched-FasterPAM over weighted coreset clients `(W, w_tilde)` and pool `C <= X`."""
    b_size = validate_non_bool_int(batch_size, "batch_size", 1)
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    max_it = validate_non_bool_int(max_iter, "max_iter", 1)
    dev = validate_device_str(device)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    use_ts = validate_strict_bool(use_trishell, "use_trishell")
    p_mode = validate_precision_mode(precision_mode) or "auto"

    if trishell_hook is not None:
        rng_gen = validate_rng(random_state)
        if metric == "precomputed":
            D_mat = validate_dissimilarity_matrix(D_or_X, name="D")
            certified = validate_metric_certification(
                "precomputed", is_m, D=D_mat, spot_check=True
            )
            n = D_mat.shape[0]
            arr_in = D_mat
        else:
            certified = validate_metric_certification(metric, is_m, D=None, spot_check=False)
            X_arr = validate_features(D_or_X, name="X", dtype=None)
            n = X_arr.shape[0]
            arr_in = X_arr
        k_int = validate_k(k, n)
        clients_arr = prep_int_1d_array(clients, "clients")
        if len(clients_arr) == 0 or np.any((clients_arr < 0) | (clients_arr >= n)) or len(np.unique(clients_arr)) != len(clients_arr):
            raise ValueError("clients must contain unique indices in [0, n)")
        w_core = validate_weights(client_weights, len(clients_arr))
        cand_arr = (
            np.arange(n, dtype=np.int64)
            if candidates is None
            else prep_int_1d_array(candidates, "candidates")
        )
        if len(cand_arr) < k_int or np.any((cand_arr < 0) | (cand_arr >= n)) or len(np.unique(cand_arr)) != len(cand_arr):
            raise ValueError(f"candidates must contain >= {k_int} unique indices in [0, n)")
        allow_trishell = (is_m is not False) if metric != "precomputed" else bool(certified)
        if allow_trishell and 2 <= k_int <= len(cand_arr) - 2:
            return trishell_hook(
                D_or_X=arr_in,
                clients=clients_arr,
                client_weights=w_core,
                k=k_int,
                metric=metric,
                candidates=cand_arr,
                init=init,
                tol=tol_f,
                max_iter=max_it,
                random_state=rng_gen,
                device=dev,
                is_metric=certified,
            )

    arr = prep_2d_array(
        D_or_X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    clients_arr = prep_int_1d_array(clients, "clients")
    w_core = resolve_weights_pair(client_weights, None)
    assert w_core is not None
    k_int = validate_non_bool_int(k, "k", 1)
    cand_arg = None if candidates is None else prep_int_1d_array(candidates, "candidates")
    init_arg: Union[str, np.ndarray] = (
        init if isinstance(init, str) else prep_int_1d_array(init, "init")
    )
    seed = fold_rng_to_seed(random_state=random_state)
    abl = build_ablation_dict(p_mode, use_trishell=use_ts)

    raw = get_rs().bipartite_pam(
        arr,
        clients_arr,
        w_core,
        k_int,
        metric=metric,
        candidates=cand_arg,
        init=init_arg,
        batch_size=b_size,
        tol=tol_f,
        max_iter=max_it,
        seed=seed,
        is_metric=is_m,
        ablation=abl,
        device=dev,
    )
    return tuple_to_medoid_result(raw)


__all__ = [
    "CoresetResult",
    "d1_seeding",
    "build_boosted_sensitivity_coreset",
    "build_sensitivity_coreset",
    "bipartite_pam",
]
