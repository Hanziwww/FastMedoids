# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Exact and semi-exact PAM solvers delegating to canonical `_fastmedoid_rs`."""

from __future__ import annotations

from typing import Any, Optional, Union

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
    FEATURE_METRICS,
    validate_dissimilarity_matrix,
    validate_k,
    validate_metric_certification,
    validate_weights,
)
from fast_kmedoids.types import MedoidResult


def build_init(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    weights: Optional[np.ndarray] = None,
    device: str = "auto",
    _provider: Optional[Any] = None,
    is_metric: Optional[bool] = None,
    precision_mode: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Kaufman-Rousseeuw deterministic greedy BUILD initialization."""
    _ = _provider
    arr = prep_2d_array(
        D_or_X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    k_int = validate_non_bool_int(k, "k", 1)
    w = resolve_weights_pair(weights, sample_weight)
    dev = validate_device_str(device)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    p_mode = validate_precision_mode(precision_mode) or "auto"
    out = get_rs().build_init(
        arr,
        k_int,
        metric=metric,
        sample_weight=w,
        device=dev,
        is_metric=is_m,
        precision_mode=p_mode,
    )
    return np.ascontiguousarray(out, dtype=np.int64)


def lab_init(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    weights: Optional[np.ndarray] = None,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    _provider: Optional[Any] = None,
    is_metric: Optional[bool] = None,
    precision_mode: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Linear Approximative BUILD (LAB) initialization (Schubert & Rousseeuw 2021)."""
    _ = _provider
    arr = prep_2d_array(
        D_or_X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    k_int = validate_non_bool_int(k, "k", 1)
    w = resolve_weights_pair(weights, sample_weight)
    seed = fold_rng_to_seed(random_state=random_state)
    dev = validate_device_str(device)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    p_mode = validate_precision_mode(precision_mode) or "auto"
    out = get_rs().lab_init(
        arr,
        k_int,
        metric=metric,
        sample_weight=w,
        seed=seed,
        device=dev,
        is_metric=is_m,
        precision_mode=p_mode,
    )
    return np.ascontiguousarray(out, dtype=np.int64)


def classic_pam(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    init: Union[str, np.ndarray, list[int]] = "build",
    weights: Optional[np.ndarray] = None,
    tol: float = 1e-9,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    matrix_free: bool = False,
    precision_mode: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
) -> MedoidResult:
    """Classic Kaufman-Rousseeuw (1990) BUILD + steepest-descent SWAP."""
    _ = matrix_free
    arr = prep_2d_array(
        D_or_X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    k_int = validate_non_bool_int(k, "k", 1)
    w = resolve_weights_pair(weights, sample_weight)
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    max_it = validate_non_bool_int(max_iter, "max_iter", 0)
    seed = fold_rng_to_seed(random_state=random_state)
    dev = validate_device_str(device)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    p_mode = validate_precision_mode(precision_mode) or "auto"
    init_arg: Optional[Union[str, np.ndarray]] = (
        None
        if init is None
        else (init if isinstance(init, str) else prep_int_1d_array(init, "init"))
    )
    raw = get_rs().classic_pam(
        arr,
        k_int,
        metric=metric,
        init=init_arg,
        sample_weight=w,
        tol=tol_f,
        max_iter=max_it,
        seed=seed,
        device=dev,
        is_metric=is_m,
        precision_mode=p_mode,
    )
    return tuple_to_medoid_result(raw)


def fast_pam1(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    init: Union[str, np.ndarray, list[int]] = "lab",
    weights: Optional[np.ndarray] = None,
    tol: float = 1e-9,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    matrix_free: bool = False,
    use_trishell: bool = True,
    candidates: Optional[np.ndarray] = None,
    eager_fallback: bool = False,
    precision_mode: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
) -> MedoidResult:
    """FastPAM1 / TriShell-FastPAM via canonical Rust backend."""
    _ = matrix_free
    w = resolve_weights_pair(weights, sample_weight)
    cand_1d: Optional[np.ndarray] = None
    if candidates is not None:
        cand_arr = np.asarray(candidates)
        if cand_arr.ndim == 2:
            return bipartite_pam(
                D_or_X,
                cand_arr,
                k=k,
                metric=metric,
                weights=w,
                init=init,
                method="fast_pam1",
                tol=tol,
                max_iter=max_iter,
                random_state=random_state,
                device=device,
                is_metric=is_metric,
                use_trishell=use_trishell,
                precision_mode=precision_mode,
            )
        if cand_arr.ndim == 1:
            cand_1d = prep_int_1d_array(cand_arr, "candidates")
        else:
            raise ValueError(f"candidates must be 1D or 2D array, got shape {cand_arr.shape}")

    arr = prep_2d_array(
        D_or_X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    k_int = validate_non_bool_int(k, "k", 1)
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    max_it = validate_non_bool_int(max_iter, "max_iter", 0)
    seed = fold_rng_to_seed(random_state=random_state)
    dev = validate_device_str(device)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    use_ts = validate_strict_bool(use_trishell, "use_trishell")
    eager_fb = validate_strict_bool(eager_fallback, "eager_fallback")
    p_mode = validate_precision_mode(precision_mode) or "auto"
    init_arg: Optional[Union[str, np.ndarray]] = (
        None
        if init is None
        else (init if isinstance(init, str) else prep_int_1d_array(init, "init"))
    )

    raw = get_rs().fast_pam1(
        arr,
        k_int,
        metric=metric,
        init=init_arg,
        sample_weight=w,
        tol=tol_f,
        max_iter=max_it,
        seed=seed,
        device=dev,
        is_metric=is_m,
        use_trishell=use_ts,
        eager_fallback=eager_fb,
        candidates=cand_1d,
        precision_mode=p_mode,
    )
    return tuple_to_medoid_result(raw)


def trishell_fast_pam1(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    init: Union[str, np.ndarray, list[int]] = "lab",
    weights: Optional[np.ndarray] = None,
    tol: float = 1e-9,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    matrix_free: bool = False,
    candidates: Optional[np.ndarray] = None,
    eager_fallback: bool = False,
    use_anchor_net: bool = True,
    precision_mode: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
) -> MedoidResult:
    """TriShell-FastPAM: exact metric-lifted shell-envelope PAM via canonical Rust backend."""
    _ = matrix_free
    w = resolve_weights_pair(weights, sample_weight)
    cand_1d: Optional[np.ndarray] = None
    if candidates is not None:
        cand_arr = np.asarray(candidates)
        if cand_arr.ndim == 2:
            return bipartite_pam(
                D_or_X,
                cand_arr,
                k=k,
                metric=metric,
                weights=w,
                init=init,
                method="fast_pam1",
                tol=tol,
                max_iter=max_iter,
                random_state=random_state,
                device=device,
                is_metric=is_metric,
                use_trishell=True,
                precision_mode=precision_mode,
            )
        if cand_arr.ndim == 1:
            cand_1d = prep_int_1d_array(cand_arr, "candidates")
        else:
            raise ValueError(f"candidates must be 1D or 2D array, got shape {cand_arr.shape}")

    arr = prep_2d_array(
        D_or_X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    k_int = validate_non_bool_int(k, "k", 1)
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    max_it = validate_non_bool_int(max_iter, "max_iter", 0)
    seed = fold_rng_to_seed(random_state=random_state)
    dev = validate_device_str(device)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    eager_fb = validate_strict_bool(eager_fallback, "eager_fallback")
    anc_net = validate_strict_bool(use_anchor_net, "use_anchor_net")
    p_mode = validate_precision_mode(precision_mode) or "auto"
    init_arg: Optional[Union[str, np.ndarray]] = (
        None
        if init is None
        else (init if isinstance(init, str) else prep_int_1d_array(init, "init"))
    )

    raw = get_rs().trishell_fast_pam1(
        arr,
        k_int,
        metric=metric,
        init=init_arg,
        sample_weight=w,
        tol=tol_f,
        max_iter=max_it,
        seed=seed,
        is_metric=is_m,
        eager_fallback=eager_fb,
        use_anchor_net=anc_net,
        device=dev,
        candidates=cand_1d,
        precision_mode=p_mode,
    )
    return tuple_to_medoid_result(raw)


def batched_faster_pam(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    init: Union[str, np.ndarray, list[int]] = "lab",
    weights: Optional[np.ndarray] = None,
    batch_size: int = 64,
    tol: float = 1e-9,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    matrix_free: bool = False,
    candidates: Optional[np.ndarray] = None,
    precision_mode: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
) -> MedoidResult:
    """Batched-FasterPAM via canonical Rust backend."""
    _ = matrix_free
    w = resolve_weights_pair(weights, sample_weight)
    cand_1d: Optional[np.ndarray] = None
    if candidates is not None:
        cand_arr = np.asarray(candidates)
        if cand_arr.ndim == 2:
            return bipartite_pam(
                D_or_X,
                cand_arr,
                k=k,
                metric=metric,
                weights=w,
                init=init,
                method="batched_faster_pam",
                batch_size=batch_size,
                tol=tol,
                max_iter=max_iter,
                random_state=random_state,
                device=device,
                is_metric=is_metric,
                precision_mode=precision_mode,
            )
        if cand_arr.ndim == 1:
            cand_1d = prep_int_1d_array(cand_arr, "candidates")
        else:
            raise ValueError(f"candidates must be 1D or 2D array, got shape {cand_arr.shape}")

    arr = prep_2d_array(
        D_or_X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    k_int = validate_non_bool_int(k, "k", 1)
    b_size = validate_non_bool_int(batch_size, "batch_size", 1)
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    max_it = validate_non_bool_int(max_iter, "max_iter", 0)
    seed = fold_rng_to_seed(random_state=random_state)
    dev = validate_device_str(device)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    p_mode = validate_precision_mode(precision_mode) or "auto"
    init_arg: Optional[Union[str, np.ndarray]] = (
        None
        if init is None
        else (init if isinstance(init, str) else prep_int_1d_array(init, "init"))
    )

    raw = get_rs().batched_faster_pam(
        arr,
        k_int,
        metric=metric,
        init=init_arg,
        sample_weight=w,
        batch_size=b_size,
        tol=tol_f,
        max_iter=max_it,
        seed=seed,
        device=dev,
        is_metric=is_m,
        candidates=cand_1d,
        precision_mode=p_mode,
    )
    return tuple_to_medoid_result(raw)


def faster_pam(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    init: Union[str, np.ndarray, list[int]] = "lab",
    weights: Optional[np.ndarray] = None,
    batch_size: int = 64,
    tol: float = 1e-9,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    matrix_free: bool = False,
    candidates: Optional[np.ndarray] = None,
    precision_mode: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
) -> MedoidResult:
    """FasterPAM entry point delegating to canonical Rust `batched_faster_pam`."""
    return batched_faster_pam(
        D_or_X,
        k=k,
        metric=metric,
        init=init,
        weights=weights,
        batch_size=batch_size,
        tol=tol,
        max_iter=max_iter,
        random_state=random_state,
        device=device,
        is_metric=is_metric,
        matrix_free=matrix_free,
        candidates=candidates,
        precision_mode=precision_mode,
        sample_weight=sample_weight,
    )


def faster_pam_small_cpu(
    D_or_X: np.ndarray,
    k: int,
    metric: str,
    weights: np.ndarray,
    rng: np.random.Generator,
    tol: float,
    max_iter: int,
    explicit_a3: bool,
) -> MedoidResult:
    """Compatibility wrapper forwarding small-n CPU calls to canonical Rust `faster_pam`."""
    arr = prep_2d_array(
        D_or_X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    k_int = validate_non_bool_int(k, "k", 1)
    w = resolve_weights_pair(weights, None)
    seed = fold_rng_to_seed(rng=rng)
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    max_it = validate_non_bool_int(max_iter, "max_iter", 0)
    raw = get_rs().faster_pam(
        arr,
        k_int,
        metric=metric,
        init="lab",
        sample_weight=w,
        batch_size=64,
        tol=tol_f,
        max_iter=max_it,
        seed=seed,
        device="cpu",
        is_metric=(False if explicit_a3 else None),
    )
    return tuple_to_medoid_result(raw)


def park_jun(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "precomputed",
    weights: Optional[np.ndarray] = None,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    matrix_free: bool = False,
    precision_mode: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
) -> MedoidResult:
    """Park & Jun (2009) k-medoids solver via canonical Rust backend."""
    _ = (random_state, matrix_free)
    arr = prep_2d_array(
        D_or_X,
        name="D" if metric == "precomputed" else "X",
        force_f64=(metric == "precomputed"),
    )
    k_int = validate_non_bool_int(k, "k", 1)
    w = resolve_weights_pair(weights, sample_weight)
    max_it = validate_non_bool_int(max_iter, "max_iter", 0)
    dev = validate_device_str(device)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    p_mode = validate_precision_mode(precision_mode) or "auto"
    raw = get_rs().park_jun(
        arr,
        k_int,
        metric=metric,
        sample_weight=w,
        max_iter=max_it,
        is_metric=is_m,
        device=dev,
        precision_mode=p_mode,
    )
    return tuple_to_medoid_result(raw)


def bipartite_pam(
    X_clients: np.ndarray,
    X_candidates: Optional[np.ndarray],
    k: int,
    metric: str = "euclidean",
    weights: Optional[np.ndarray] = None,
    init: Union[str, np.ndarray, list[int]] = "lab",
    method: str = "fast_pam1",
    batch_size: int = 64,
    tol: float = 1e-9,
    max_iter: int = 100,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    use_trishell: bool = True,
    _same_space_cand_idx: Optional[np.ndarray] = None,
    _D_cc_precomputed: Optional[np.ndarray] = None,
    precision_mode: str = "auto",
    sample_weight: Optional[np.ndarray] = None,
) -> MedoidResult:
    """Solve Bipartite k-Medoids over separate client and candidate pools via Rust."""
    _ = _same_space_cand_idx
    if not isinstance(method, str):
        raise ValueError(f"method must be a str, got {type(method).__name__}")
    meth = method.lower()
    if meth not in (
        "fast_pam1",
        "trishell",
        "trishell_fast_pam1",
        "faster_pam",
        "batched_faster_pam",
        "classic_pam",
    ):
        raise ValueError(
            f"Unknown bipartite method {method!r}; expected 'fast_pam1', "
            "'trishell_fast_pam1', 'faster_pam', or 'classic_pam'"
        )

    b_size = validate_non_bool_int(batch_size, "batch_size", 1)
    tol_f = validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    max_it = validate_non_bool_int(max_iter, "max_iter", 1)
    dev = validate_device_str(device)
    is_m = None if is_metric is None else validate_strict_bool(is_metric, "is_metric")
    use_ts = validate_strict_bool(use_trishell, "use_trishell")
    p_mode = validate_precision_mode(precision_mode) or "auto"
    seed = fold_rng_to_seed(random_state=random_state)
    w_raw = resolve_weights_pair(weights, sample_weight)

    if metric == "precomputed":
        D_wc = prep_2d_array(X_clients, name="D_wc", force_f64=True)
        if np.any(D_wc < -1e-12):
            raise ValueError("Precomputed D_wc contains negative entries")
        if np.any(D_wc < 0.0):
            D_wc = np.maximum(D_wc, 0.0)
        m_cli, n_cand = D_wc.shape
        k_int = validate_k(k, n_cand)
        w_arr = validate_weights(w_raw, m_cli)

        total = m_cli + n_cand
        D_all = np.zeros((total, total), dtype=np.float64)
        D_all[:m_cli, m_cli:] = D_wc
        D_all[m_cli:, :m_cli] = D_wc.T
        if _D_cc_precomputed is not None:
            D_cc = validate_dissimilarity_matrix(_D_cc_precomputed, name="D_cc")
            if D_cc.shape != (n_cand, n_cand):
                raise ValueError(
                    f"D_cc must have shape ({n_cand}, {n_cand}), got {D_cc.shape}"
                )
            certified_pre = validate_metric_certification(
                "precomputed", is_m, D=D_cc, spot_check=True
            )
            D_all[m_cli:, m_cli:] = D_cc
            if certified_pre and m_cli > 1:
                for r0 in range(0, m_cli, 256):
                    r1 = min(m_cli, r0 + 256)
                    D_all[r0:r1, :m_cli] = np.min(
                        D_wc[r0:r1, None, :] + D_wc[None, :, :], axis=2
                    )
                np.fill_diagonal(D_all[:m_cli, :m_cli], 0.0)
            is_m_rs: Optional[bool] = certified_pre
            use_ts_rs = use_ts and certified_pre
        else:
            validate_metric_certification("precomputed", is_m, D=None, spot_check=False)
            is_m_rs = False
            use_ts_rs = False
        X_all = D_all
    else:
        if metric not in FEATURE_METRICS:
            raise ValueError(
                f"Unknown metric {metric!r}; expected 'precomputed' or {FEATURE_METRICS}"
            )
        if X_candidates is None:
            raise ValueError("X_candidates must be provided when metric != 'precomputed'")
        validate_metric_certification(metric, is_m, D=None, spot_check=False)
        X_cli = prep_2d_array(X_clients, name="X_clients")
        X_cand = prep_2d_array(X_candidates, name="X_candidates")
        if X_cli.shape[1] != X_cand.shape[1]:
            raise ValueError(
                f"Feature dimension mismatch: X_clients has {X_cli.shape[1]}, "
                f"X_candidates has {X_cand.shape[1]}"
            )
        m_cli = X_cli.shape[0]
        n_cand = X_cand.shape[0]
        k_int = validate_k(k, n_cand)
        w_arr = validate_weights(w_raw, m_cli)
        X_all = np.ascontiguousarray(np.vstack([X_cli, X_cand]))
        is_m_rs = is_m
        use_ts_rs = use_ts

    clients_idx = np.arange(m_cli, dtype=np.int64)
    cands_idx = np.arange(m_cli, m_cli + n_cand, dtype=np.int64)

    if init is None:
        init_arg: Optional[Union[str, np.ndarray]] = None
    elif isinstance(init, str):
        init_arg = init
    else:
        init_loc = prep_int_1d_array(init, "init")
        if (
            len(init_loc) != k_int
            or np.any((init_loc < 0) | (init_loc >= n_cand))
            or len(np.unique(init_loc)) != k_int
        ):
            raise ValueError(
                f"Explicit init must contain {k_int} unique indices in [0, {n_cand})"
            )
        init_arg = init_loc + m_cli

    abl = build_ablation_dict(p_mode, use_trishell=use_ts_rs)
    raw = get_rs().bipartite_pam(
        X_all,
        clients_idx,
        w_arr,
        k_int,
        metric=metric,
        candidates=cands_idx,
        init=init_arg,
        batch_size=b_size,
        tol=tol_f,
        max_iter=max_it,
        seed=seed,
        is_metric=is_m_rs,
        ablation=abl,
        device=dev,
    )
    res = tuple_to_medoid_result(raw)
    meds_local = res.medoid_indices - m_cli
    order = np.argsort(meds_local)
    meds_sorted = np.ascontiguousarray(meds_local[order], dtype=np.int64)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order), dtype=order.dtype)
    labels_remapped = np.ascontiguousarray(inv_order[res.labels], dtype=np.int64)
    return MedoidResult(
        medoid_indices=meds_sorted,
        labels=labels_remapped,
        total_deviation=res.total_deviation,
        n_iter=res.n_iter,
        n_distance_evals=res.n_distance_evals,
        regime_used=res.regime_used,
        converged=res.converged,
        diagnostics=res.diagnostics,
    )


__all__ = [
    "build_init",
    "lab_init",
    "classic_pam",
    "fast_pam1",
    "trishell_fast_pam1",
    "bipartite_pam",
    "batched_faster_pam",
    "faster_pam",
    "faster_pam_small_cpu",
    "park_jun",
]
