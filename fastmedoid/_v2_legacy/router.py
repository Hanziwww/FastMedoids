# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unified 3-regime auto-router and scikit-learn-compatible GeoBanditMedoids estimator."""

from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np
import psutil

from fastmedoid._v2_legacy.backends import simd_kernels
from fastmedoid._v2_legacy.backends.gemm_tiled import cuda_is_available, resolve_device
from fastmedoid._v2_legacy.bandit import (
    _safe_bandit_swap_with_provider,
    bandit_pam,
)
from fastmedoid._v2_legacy.coreset import (
    bipartite_pam as coreset_bipartite_pam,
    build_boosted_sensitivity_coreset,
    d1_seeding,
)
from fastmedoid._v2_legacy.exact import (
    _TiledFeatureProvider,
    _build_provider,
    _finalize_result,
    _solve_regime0,
    batched_faster_pam,
    bipartite_pam as exact_bipartite_pam,
    classic_pam,
    fast_pam1,
    faster_pam_small_cpu,
    lab_init,
    trishell_fast_pam1,
)
from fastmedoid._v2_legacy.high_k import escape_local_traps, high_k_medoids
from fastmedoid._v2_legacy.metrics import (
    FEATURE_METRICS,
    VALID_METRICS,
    deduplicate_weighted_rows,
    validate_dissimilarity_matrix,
    validate_features,
    validate_k,
    validate_metric_certification,
    validate_rng,
    validate_weights,
)
from fastmedoid._v2_legacy.oracles import dual_bridge_escape_and_bound
from fastmedoid._v2_legacy.pruning import trimed_1medoid
from fastmedoid._v2_legacy.snapping import snap_clusters_to_medoids
from fastmedoid._v2_legacy.types import MedoidResult, RegimeConfig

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
_VALID_DEVICES = frozenset({"auto", "cpu", "cuda"})


def _map_global_to_local(global_idx: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Map global indices in `[0, n)` to their positions in `candidates`."""
    g_arr = np.asarray(global_idx, dtype=np.int64)
    if len(candidates) <= 1 or bool(np.all(candidates[:-1] <= candidates[1:])):
        loc = np.searchsorted(candidates, g_arr)
        if np.any(loc >= len(candidates)) or np.any(candidates[loc] != g_arr):
            raise ValueError("Init medoid indices must be a subset of candidates")
        return loc.astype(np.int64, copy=False)
    pos_map = {int(g): i for i, g in enumerate(candidates.tolist())}
    try:
        return np.array([pos_map[int(g)] for g in g_arr.tolist()], dtype=np.int64)
    except KeyError as exc:
        raise ValueError("Init medoid indices must be a subset of candidates") from exc


def _bipartite_trishell_hook(
    D_or_X: np.ndarray,
    clients: np.ndarray,
    client_weights: np.ndarray,
    k: int,
    metric: str,
    candidates: np.ndarray,
    init: Union[str, np.ndarray, list[int]],
    tol: float,
    max_iter: int,
    random_state: np.random.Generator,
    device: str,
    is_metric: Optional[bool],
) -> MedoidResult:
    """Adapter bridging `coreset.bipartite_pam`'s global hook protocol to `exact.bipartite_pam`."""
    is_pre = metric == "precomputed"
    is_metric_fwd = False if is_metric is False else (is_metric if is_pre else None)
    use_ts = is_metric is not False
    X_cli = D_or_X[np.ix_(clients, candidates)] if is_pre else D_or_X[clients]
    X_cand = None if is_pre else D_or_X[candidates]
    D_cc = D_or_X[np.ix_(candidates, candidates)] if is_pre else None

    extra_evals = 0
    if isinstance(init, str):
        key = init.lower()
        if key == "pam_w":
            m = len(clients)
            clients_in_cands = bool(np.all(np.isin(clients, candidates)))
            if 2 <= k < m and clients_in_cands:
                try:
                    avail_ram = int(psutil.virtual_memory().available)
                except Exception:  # pragma: no cover
                    avail_ram = 1024 * 1024 * 1024
                m_free = 8 * m * m > int(0.4 * avail_ram)
                sub_in = D_or_X[np.ix_(clients, clients)] if is_pre else D_or_X[clients]
                res_w = batched_faster_pam(
                    sub_in,
                    k=k,
                    metric="precomputed" if is_pre else metric,
                    init="lab",
                    weights=client_weights,
                    batch_size=64,
                    tol=tol,
                    max_iter=max_iter,
                    random_state=random_state,
                    device=device,
                    is_metric=is_metric_fwd,
                    matrix_free=m_free,
                )
                extra_evals = int(res_w.n_distance_evals)
                init_loc: Union[str, np.ndarray] = _map_global_to_local(
                    clients[res_w.medoid_indices], candidates
                )
            elif m == k and clients_in_cands:
                init_loc = _map_global_to_local(clients, candidates)
            else:
                init_loc = "lab"
        else:
            init_loc = init
    else:
        init_loc = _map_global_to_local(np.asarray(init, dtype=np.int64), candidates)

    res = exact_bipartite_pam(
        X_cli,
        X_cand,
        k=k,
        metric=metric,
        weights=client_weights,
        init=init_loc,
        method="fast_pam1",
        tol=tol,
        max_iter=max_iter,
        random_state=random_state,
        device=device,
        is_metric=is_metric_fwd,
        use_trishell=use_ts,
        _same_space_cand_idx=None,
        _D_cc_precomputed=D_cc,
    )
    meds_global = candidates[res.medoid_indices].astype(np.int64, copy=False)
    order = np.argsort(meds_global)
    meds_sorted = meds_global[order].astype(np.int64, copy=False)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order), dtype=order.dtype)
    labels_remapped = inv_order[res.labels].astype(np.int64, copy=False)
    return MedoidResult(
        medoid_indices=meds_sorted,
        labels=labels_remapped,
        total_deviation=float(res.total_deviation),
        n_iter=int(res.n_iter),
        n_distance_evals=int(res.n_distance_evals) + extra_evals,
        regime_used="regime2_bipartite_trishell",
        converged=bool(res.converged),
        diagnostics=dict(res.diagnostics),
    )


class GeoBanditMedoids:
    """Unified multi-regime k-medoids estimator routing across Regimes 0-3.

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
    ) -> None:
        self.n_clusters = n_clusters
        self.metric = metric
        self.method = method
        self.epsilon = epsilon
        self.device = device
        self.is_metric = is_metric
        self.random_state = random_state
        self.config = config

    def _validate_hyperparams(self) -> tuple[str, float, str, RegimeConfig]:
        if not isinstance(self.metric, str) or self.metric not in VALID_METRICS:
            raise ValueError(f"Unknown metric {self.metric!r}; expected one of {VALID_METRICS}")
        if not isinstance(self.method, str) or self.method not in _VALID_METHODS:
            raise ValueError(
                f"Unknown method {self.method!r}; expected one of {sorted(_VALID_METHODS)}"
            )
        if isinstance(self.epsilon, (bool, np.bool_)) or not isinstance(
            self.epsilon, (int, float, np.number)
        ):
            raise ValueError(
                f"epsilon must be a positive finite float, got {type(self.epsilon).__name__}"
            )
        eps = float(self.epsilon)
        if not np.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"epsilon must be strictly positive and finite, got {self.epsilon!r}")

        if not isinstance(self.device, str) or self.device not in _VALID_DEVICES:
            raise ValueError(
                f"Unknown device {self.device!r}; expected one of {sorted(_VALID_DEVICES)}"
            )
        if self.config is None:
            cfg = RegimeConfig()
        elif isinstance(self.config, RegimeConfig):
            cfg = self.config
        else:
            raise ValueError(f"config must be RegimeConfig or None, got {type(self.config).__name__}")

        return self.method, eps, self.device, cfg

    def _run_regime2_pipeline(
        self,
        X_arr: np.ndarray,
        k: int,
        eps: float,
        w: np.ndarray,
        rng: np.random.Generator,
        device: str,
        certified: bool,
        cfg: RegimeConfig,
        avail_ram: int,
    ) -> MedoidResult:
        # Strict A3 branch: bypass sensitivity coreset & DualBridge, run CV-Bandit++ directly
        if self.is_metric is False:
            provider = _TiledFeatureProvider(
                X_arr,
                metric=self.metric,
                device=device,
                is_metric=self.is_metric,
                certified=certified,
            )
            m_init = lab_init(
                X_arr,
                k=k,
                metric=self.metric,
                weights=w,
                random_state=rng,
                device=device,
                _provider=provider,
            )
            return _safe_bandit_swap_with_provider(
                provider=provider,
                medoid_indices=m_init,
                w=w,
                delta=cfg.bandit_delta,
                max_iters=(max(cfg.bandit_max_iters, 5) if cfg.use_cv_bandit else 0),
                tie_budget=cfg.tie_budget,
                rng_gen=rng,
                tol=cfg.tol,
                top_q=cfg.bandit_top_q,
                eb_tol=cfg.eb_tol,
                regime_used="regime2_cv_bandit_a3",
                is_metric=self.is_metric,
                adaptive_continuation=True,
            )

        # Stage A: Boosted D^1/D^2 sensitivity coreset compression
        coreset_cap = (
            min(cfg.coreset_cap, cfg.dual_bridge_max_m)
            if cfg.use_dual_bridge
            else cfg.coreset_cap
        )
        c_res = build_boosted_sensitivity_coreset(
            X_arr,
            k=k,
            metric=self.metric,
            epsilon=eps,
            delta=cfg.coreset_delta,
            rng=rng,
            weights=w,
            device=device,
            coreset_cap=coreset_cap,
            is_metric=self.is_metric,
        )
        W = c_res.indices
        w_core = c_res.weights
        m = len(W)
        n_total = X_arr.shape[0]

        # Stage B: Bipartite PAM over (W, X) when budgeted, else PAM on W
        if m * n_total <= cfg.bipartite_full_x_max_ops:
            if cfg.use_trishell and self.is_metric is not False:

                def _regime2_bipartite_hook(**kw):
                    kw["is_metric"] = self.is_metric
                    return _bipartite_trishell_hook(**kw)

                hook = _regime2_bipartite_hook
            else:
                hook = None
            res_core = coreset_bipartite_pam(
                X_arr,
                clients=W,
                client_weights=w_core,
                k=k,
                metric=self.metric,
                candidates=None,
                init="pam_w",
                batch_size=cfg.batch_size,
                tol=cfg.tol,
                max_iter=cfg.max_iter,
                random_state=rng,
                device=device,
                is_metric=self.is_metric,
                trishell_hook=hook,
            )
            m1 = res_core.medoid_indices
        else:
            m_free = 8 * m * m > int(cfg.ram_fraction * avail_ram)
            res_core = batched_faster_pam(
                X_arr[W],
                k=k,
                metric=self.metric,
                init="lab",
                weights=w_core,
                batch_size=cfg.batch_size,
                tol=cfg.tol,
                max_iter=cfg.max_iter,
                random_state=rng,
                device=device,
                is_metric=self.is_metric,
                matrix_free=m_free,
            )
            m1 = W[res_core.medoid_indices]

        # Construct Stage B2 / C / D provider once so DualBridge reuses provider.ctx
        provider = _TiledFeatureProvider(
            X_arr,
            metric=self.metric,
            device=device,
            is_metric=self.is_metric,
            certified=certified,
        )

        # Stage B2: DualBridge certified Lagrangian lower bound + S_k(lambda) escape
        db_res = None
        if cfg.use_dual_bridge:
            db_res = dual_bridge_escape_and_bound(
                X_arr,
                coreset_indices=W,
                coreset_weights=w_core,
                full_weights=w,
                medoids_init=m1,
                metric=self.metric,
                r_w=c_res.r_w,
                epsilon_eff=c_res.epsilon_eff,
                delta=c_res.delta,
                max_iter=cfg.dual_bridge_max_iter,
                upgrade_to_full_x=(m * n_total <= cfg.dual_bridge_full_x_max_ops),
                is_metric=self.is_metric,
                device=device,
                tol=cfg.tol,
                _ctx_full=provider.ctx,
                is_certified_coreset=bool(c_res.is_certified_coreset),
            )
            m1 = db_res.medoid_indices

        # Stage C: Full-X exact r<=2 / geometric snapping with monotone guard
        labels1, _, d1_1, _ = provider.nearest_two(m1)
        c1 = float(np.dot(w, d1_1))

        m2 = snap_clusters_to_medoids(
            X_arr,
            labels1,
            m1,
            metric=self.metric,
            top_r=cfg.top_r,
            weights=w,
            is_metric=certified,
            rng=rng,
            device=device,
        )
        _, _, d1_2, _ = provider.nearest_two(m2)
        c2 = float(np.dot(w, d1_2))
        m_best = m2 if c2 <= c1 else m1

        # Stage D: CV-Bandit++ SWAP refinement
        if cfg.use_cv_bandit:
            res_sb = _safe_bandit_swap_with_provider(
                provider=provider,
                medoid_indices=m_best,
                w=w,
                delta=cfg.bandit_delta,
                max_iters=cfg.bandit_max_iters,
                tie_budget=cfg.tie_budget,
                rng_gen=rng,
                tol=cfg.tol,
                top_q=cfg.bandit_top_q,
                eb_tol=cfg.eb_tol,
                regime_used=(
                    "regime2_dualbridge_cv_bandit"
                    if cfg.use_dual_bridge
                    else "regime2_coreset_snap_bandit"
                ),
                is_metric=self.is_metric,
                adaptive_continuation=True,
            )
        else:
            res_sb = _finalize_result(
                provider,
                m_best,
                w,
                int(res_core.n_iter),
                "regime2_dualbridge" if cfg.use_dual_bridge else "regime2_coreset_snap",
                True,
            )

        res_sb.n_distance_evals += int(res_core.n_distance_evals)
        if db_res is not None:
            res_sb.n_distance_evals += int(db_res.n_distance_evals)
            dual_lb = float(db_res.dual_lower_bound)
            res_sb.diagnostics = {
                "dual_lower_bound": dual_lb,
                "duality_gap": float(max(0.0, res_sb.total_deviation - dual_lb)),
                "effective_epsilon": float(db_res.effective_epsilon),
                "rescaling_factor_rw": float(db_res.rescaling_factor_rw),
                "certificate_delta": float(db_res.certificate_delta),
                "certificate_pool": db_res.certificate_pool,
                "escaped": bool(db_res.escaped),
                "coreset_size": int(m),
            }
        else:
            res_sb.diagnostics = {
                "coreset_size": int(m),
                "effective_epsilon": float(c_res.epsilon_eff),
                "rescaling_factor_rw": float(c_res.r_w),
                "certificate_delta": float(c_res.delta),
            }
        return res_sb

    def _apply_regime1_trap_escape(
        self,
        D_or_X: np.ndarray,
        res: MedoidResult,
        *,
        k: int,
        n_eff: int,
        w: np.ndarray,
        pam_is_metric: Optional[bool],
        cfg: RegimeConfig,
        rng: np.random.Generator,
        device: str,
    ) -> MedoidResult:
        if n_eff >= 200 and k >= 2 and res.total_deviation > 0.0:
            esc_res = escape_local_traps(
                D_or_X,
                res.medoid_indices,
                metric=self.metric,
                weights=w,
                is_metric=pam_is_metric,
                tol=cfg.tol,
                max_escapes=max(4, k // 2),
                random_state=rng,
                device=device,
                allow_1swap_split=not bool(getattr(res, "converged", False)),
            )
            res.n_distance_evals += int(esc_res.n_distance_evals)
            if esc_res.n_iter > 0 and esc_res.total_deviation < res.total_deviation:
                res.medoid_indices = esc_res.medoid_indices
                res.labels = esc_res.labels
                res.total_deviation = float(esc_res.total_deviation)
                res.n_iter += int(esc_res.n_iter)
                res.diagnostics["trap_escapes"] = float(esc_res.n_iter)
        return res

    def _solve_core(
        self,
        D_or_X: np.ndarray,
        is_precomputed: bool,
        k: int,
        w: np.ndarray,
        rng: np.random.Generator,
        method: str,
        eps: float,
        device: str,
        certified: bool,
        cfg: RegimeConfig,
        orig_n: Optional[int] = None,
    ) -> MedoidResult:
        n = D_or_X.shape[0]
        n_eff = n if orig_n is None else max(n, int(orig_n))
        if n <= 1024:
            avail_ram = 1024 * 1024 * 1024
            matrix_free = False
        else:
            try:
                avail_ram = int(psutil.virtual_memory().available)
            except Exception:  # pragma: no cover
                avail_ram = 1024 * 1024 * 1024
            matrix_free = 8 * n * n > int(cfg.ram_fraction * avail_ram)
        explicit_a3 = (self.is_metric is False) or (is_precomputed and not certified)
        pam_is_metric = certified if is_precomputed else self.is_metric

        # Regime 0: Trivial & exact boundaries k in {1, n - 1, n}
        if k == n:
            if is_precomputed:
                if np.all(np.diag(D_or_X) == 0.0):
                    labels = np.arange(n, dtype=np.int64)
                    td = 0.0
                    evals = n
                else:
                    labels = np.argmin(D_or_X, axis=1).astype(np.int64)
                    td = float(np.sum(w * D_or_X[np.arange(n), labels]))
                    evals = n * n
            else:
                labels = np.arange(n, dtype=np.int64)
                td = 0.0
                evals = 0
            return MedoidResult(
                medoid_indices=np.arange(n, dtype=np.int64),
                labels=labels,
                total_deviation=td,
                n_iter=0,
                n_distance_evals=evals,
                regime_used="regime0_k_eq_n",
                converged=True,
            )

        if k == n - 1:
            provider, _, _ = _build_provider(
                D_or_X,
                metric=self.metric,
                device=device,
                is_metric=pam_is_metric,
                matrix_free=matrix_free,
            )
            r0 = _solve_regime0(provider, k, w)
            assert r0 is not None
            return r0

        if k == 1:
            if certified and n <= 4096:
                best_c, best_cost = trimed_1medoid(
                    D_or_X,
                    metric=self.metric,
                    is_metric=True,
                    weights=w,
                    device=device,
                )
                return MedoidResult(
                    medoid_indices=np.array([best_c], dtype=np.int64),
                    labels=np.zeros(n, dtype=np.int64),
                    total_deviation=float(best_cost),
                    n_iter=0,
                    n_distance_evals=n * n,
                    regime_used="regime0_k_eq_1",
                    converged=True,
                )
            if is_precomputed or n <= cfg.regime1_max_n:
                provider, _, _ = _build_provider(
                    D_or_X,
                    metric=self.metric,
                    device=device,
                    is_metric=pam_is_metric,
                    matrix_free=matrix_free,
                )
                r0 = _solve_regime0(provider, 1, w)
                assert r0 is not None
                return r0
            # Large-n k=1 non-metric fallback
            provider = _TiledFeatureProvider(
                D_or_X,
                metric=self.metric,
                device=device,
                is_metric=self.is_metric,
                certified=certified,
            )
            snapped = snap_clusters_to_medoids(
                D_or_X,
                np.zeros(n, dtype=np.int64),
                np.array([0], dtype=np.int64),
                metric=self.metric,
                top_r=cfg.top_r,
                weights=w,
                is_metric=certified,
                rng=rng,
                device=device,
            )
            _, _, d1, _ = provider.nearest_two(snapped)
            return MedoidResult(
                medoid_indices=snapped,
                labels=np.zeros(n, dtype=np.int64),
                total_deviation=float(np.dot(w, d1)),
                n_iter=0,
                n_distance_evals=provider.evals,
                regime_used="regime0_k_eq_1",
                converged=True,
            )

        # Explicit method overrides
        if method in ("exact", "faster_pam", "batched_faster_pam"):
            return batched_faster_pam(
                D_or_X,
                k=k,
                metric=self.metric,
                init="lab",
                weights=w,
                batch_size=cfg.batch_size,
                tol=cfg.tol,
                max_iter=cfg.max_iter,
                random_state=rng,
                device=device,
                is_metric=pam_is_metric,
                matrix_free=matrix_free,
            )

        if method == "fast_pam1":
            return fast_pam1(
                D_or_X,
                k=k,
                metric=self.metric,
                init="lab",
                weights=w,
                tol=cfg.tol,
                max_iter=cfg.max_iter,
                random_state=rng,
                device=device,
                is_metric=pam_is_metric,
                matrix_free=matrix_free,
                use_trishell=(cfg.use_trishell and not explicit_a3),
            )

        if method == "classic_pam":
            return classic_pam(
                D_or_X,
                k=k,
                metric=self.metric,
                init="build",
                weights=w,
                tol=cfg.tol,
                max_iter=cfg.max_iter,
                random_state=rng,
                device=device,
                is_metric=pam_is_metric,
                matrix_free=matrix_free,
            )

        if method == "coreset":
            if is_precomputed:
                raise ValueError("method='coreset' requires feature matrix X, not metric='precomputed'")
            return self._run_regime2_pipeline(
                D_or_X,
                k=k,
                eps=eps,
                w=w,
                rng=rng,
                device=device,
                certified=certified,
                cfg=cfg,
                avail_ram=avail_ram,
            )

        if method in ("high_k", "high-k"):
            return high_k_medoids(
                D_or_X,
                k=k,
                metric=self.metric,
                knn_k=cfg.knn_k,
                rng=rng,
                weights=w,
                is_metric=pam_is_metric,
                device=device,
                tol=cfg.tol,
                top_r=cfg.top_r,
                small_cluster_batch_threshold=cfg.small_cluster_batch_threshold,
            )

        if method in ("bandit", "safe_bandit"):
            return bandit_pam(
                D_or_X,
                k=k,
                metric=self.metric,
                weights=w,
                max_iter=5,
                random_state=rng,
                tie_budget=cfg.tie_budget,
                device=device,
                is_metric=pam_is_metric,
            )

        # Auto-routing (method == "auto")
        if is_precomputed:
            if not explicit_a3 and cfg.use_trishell and n > cfg.trishell_min_n:
                res = trishell_fast_pam1(
                    D_or_X,
                    k=k,
                    metric="precomputed",
                    init="lab",
                    weights=w,
                    tol=cfg.tol,
                    max_iter=cfg.max_iter,
                    random_state=rng,
                    device=device,
                    is_metric=True,
                    matrix_free=matrix_free,
                    eager_fallback=True,
                )
            elif n <= 1024 and simd_kernels._HAS_NUMBA:
                res = faster_pam_small_cpu(
                    D_or_X,
                    k=k,
                    metric="precomputed",
                    weights=w,
                    rng=rng,
                    tol=cfg.tol,
                    max_iter=cfg.max_iter,
                    explicit_a3=explicit_a3,
                )
            else:
                init_pre = "build" if n <= 2500 else "lab"
                res = batched_faster_pam(
                    D_or_X,
                    k=k,
                    metric="precomputed",
                    init=init_pre,
                    weights=w,
                    batch_size=cfg.batch_size,
                    tol=cfg.tol,
                    max_iter=cfg.max_iter,
                    random_state=rng,
                    device=device,
                    is_metric=certified,
                    matrix_free=matrix_free,
                )
            return self._apply_regime1_trap_escape(
                D_or_X,
                res,
                k=k,
                n_eff=n_eff,
                w=w,
                pam_is_metric=pam_is_metric,
                cfg=cfg,
                rng=rng,
                device=device,
            )

        if n > cfg.high_k_min_n and (k >= math.ceil(math.sqrt(n)) or k >= cfg.high_k_threshold):
            return high_k_medoids(
                D_or_X,
                k=k,
                metric=self.metric,
                knn_k=cfg.knn_k,
                rng=rng,
                weights=w,
                is_metric=pam_is_metric,
                device=device,
                tol=cfg.tol,
                top_r=cfg.top_r,
                small_cluster_batch_threshold=cfg.small_cluster_batch_threshold,
            )

        if D_or_X.shape[1] > cfg.regime1_high_d_threshold and n > cfg.regime1_high_d_max_n:
            return self._run_regime2_pipeline(
                D_or_X,
                k=k,
                eps=eps,
                w=w,
                rng=rng,
                device=device,
                certified=certified,
                cfg=cfg,
                avail_ram=avail_ram,
            )

        if n <= cfg.regime1_max_n:
            wants_trishell = (
                not explicit_a3
                and cfg.use_trishell
                and n > cfg.trishell_min_n
                and self.metric in FEATURE_METRICS
            )
            resolved_dev = resolve_device(device, self.metric, n, n, D_or_X.shape[1], resident=True)
            if not wants_trishell and resolved_dev == "cpu" and n <= 1024 and simd_kernels._HAS_NUMBA:
                res = faster_pam_small_cpu(
                    D_or_X,
                    k=k,
                    metric=self.metric,
                    weights=w,
                    rng=rng,
                    tol=cfg.tol,
                    max_iter=cfg.max_iter,
                    explicit_a3=explicit_a3,
                )
            else:
                init_r1: Union[str, np.ndarray] = "lab"
                if not explicit_a3 and n_eff >= 200 and k >= 2:
                    init_r1 = d1_seeding(
                        D_or_X,
                        k=k,
                        metric=self.metric,
                        weights=w,
                        rng=rng,
                        device=device,
                        delta=0.05,
                        is_metric=pam_is_metric,
                    )
                if wants_trishell:
                    res = trishell_fast_pam1(
                        D_or_X,
                        k=k,
                        metric=self.metric,
                        init=init_r1,
                        weights=w,
                        tol=cfg.tol,
                        max_iter=cfg.max_iter,
                        random_state=rng,
                        device=device,
                        is_metric=pam_is_metric,
                        matrix_free=matrix_free,
                        eager_fallback=True,
                    )
                else:
                    res = batched_faster_pam(
                        D_or_X,
                        k=k,
                        metric=self.metric,
                        init=init_r1,
                        weights=w,
                        batch_size=cfg.batch_size,
                        tol=cfg.tol,
                        max_iter=cfg.max_iter,
                        random_state=rng,
                        device=device,
                        is_metric=pam_is_metric,
                        matrix_free=matrix_free,
                    )
            return self._apply_regime1_trap_escape(
                D_or_X,
                res,
                k=k,
                n_eff=n_eff,
                w=w,
                pam_is_metric=pam_is_metric,
                cfg=cfg,
                rng=rng,
                device=device,
            )

        return self._run_regime2_pipeline(
            D_or_X,
            k=k,
            eps=eps,
            w=w,
            rng=rng,
            device=device,
            certified=certified,
            cfg=cfg,
            avail_ram=avail_ram,
        )

    def fit(
        self,
        X: np.ndarray,
        y: Optional[object] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> GeoBanditMedoids:
        """Fit k-medoids on feature matrix X or precomputed dissimilarity matrix."""
        _ = y
        method, eps, device, cfg = self._validate_hyperparams()
        is_precomputed = self.metric == "precomputed"

        if is_precomputed:
            D_arr = validate_dissimilarity_matrix(X, name="D")
            n = D_arr.shape[0]
            certified = validate_metric_certification("precomputed", self.is_metric, D=D_arr, spot_check=True)
            if device == "cuda" and not cuda_is_available():
                raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False")
            D_or_X = D_arr
        else:
            X_arr = validate_features(X, name="X", dtype=None)
            n = X_arr.shape[0]
            certified = validate_metric_certification(self.metric, self.is_metric, D=None, spot_check=False)
            resolve_device(device, self.metric, n, n, X_arr.shape[1], resident=False)
            D_or_X = X_arr

        k = validate_k(self.n_clusters, n)
        w = validate_weights(sample_weight, n)
        rng = validate_rng(self.random_state)

        if is_precomputed and method == "coreset":
            raise ValueError("method='coreset' requires feature matrix X, not metric='precomputed'")

        if not is_precomputed:
            X_u, w_u, first_idx, inverse = deduplicate_weighted_rows(D_or_X, w)
            u = X_u.shape[0]
            if u <= k:
                chosen = np.zeros(n, dtype=bool)
                chosen[first_idx] = True
                med_list = first_idx.tolist()
                if u < k:
                    rem = np.where(~chosen)[0][: k - u].tolist()
                    med_list.extend(rem)
                medoids = np.sort(np.array(med_list, dtype=np.int64))
                slot_of_unique = np.searchsorted(medoids, first_idx)
                labels = slot_of_unique[inverse].astype(np.int64, copy=False)
                res = MedoidResult(
                    medoid_indices=medoids,
                    labels=labels,
                    total_deviation=0.0,
                    n_iter=0,
                    n_distance_evals=0,
                    regime_used="regime0_duplicates",
                    converged=True,
                )
            elif u < n:
                sub = self._solve_core(
                    X_u,
                    is_precomputed=False,
                    k=k,
                    w=w_u,
                    rng=rng,
                    method=method,
                    eps=eps,
                    device=device,
                    certified=certified,
                    cfg=cfg,
                    orig_n=n,
                )
                medoids_orig = first_idx[sub.medoid_indices]
                order = np.argsort(medoids_orig)
                medoids_sorted = medoids_orig[order].astype(np.int64, copy=False)
                inv_order = np.empty_like(order)
                inv_order[order] = np.arange(k, dtype=order.dtype)
                labels_orig = inv_order[sub.labels[inverse]].astype(np.int64, copy=False)
                res = MedoidResult(
                    medoid_indices=medoids_sorted,
                    labels=labels_orig,
                    total_deviation=float(sub.total_deviation),
                    n_iter=int(sub.n_iter),
                    n_distance_evals=int(sub.n_distance_evals),
                    regime_used=sub.regime_used,
                    converged=bool(sub.converged),
                    diagnostics=dict(sub.diagnostics),
                )
            else:
                res = self._solve_core(
                    D_or_X,
                    is_precomputed=False,
                    k=k,
                    w=w,
                    rng=rng,
                    method=method,
                    eps=eps,
                    device=device,
                    certified=certified,
                    cfg=cfg,
                )
        else:
            res = self._solve_core(
                D_or_X,
                is_precomputed=True,
                k=k,
                w=w,
                rng=rng,
                method=method,
                eps=eps,
                device=device,
                certified=certified,
                cfg=cfg,
            )

        self.result_ = res
        self.medoid_indices_ = res.medoid_indices
        self.labels_ = res.labels
        self.inertia_ = float(res.total_deviation)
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
