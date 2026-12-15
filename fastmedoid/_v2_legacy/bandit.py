# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""CV-Bandit++ refiner and randomized k-medoids baselines (BanditPAM, CLARA, CLARANS)."""

from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np

try:
    import numba as nb
except ImportError:  # pragma: no cover
    nb = None

from fastmedoid._v2_legacy.backends import simd_kernels
from fastmedoid._v2_legacy.backends.gemm_tiled import (
    _cancellation_threshold,
    _l2_gemm_tile_cpu,
    tiled_pairwise_distances,
)
from fastmedoid._v2_legacy.exact import (
    _PrecomputedProvider,
    _TiledFeatureProvider,
    _build_provider,
    _compute_removal_losses,
    _finalize_result,
    _refresh_nearest_two_after_swap,
    _solve_regime0,
    faster_pam,
)
from fastmedoid._v2_legacy.metrics import (
    FEATURE_METRICS,
    validate_dissimilarity_matrix,
    validate_features,
    validate_k,
    validate_metric_certification,
    validate_rng,
    validate_weights,
)
from fastmedoid._v2_legacy.types import MedoidResult


def _has_numba() -> bool:
    return bool(simd_kernels._HAS_NUMBA and nb is not None)


_CV_METRIC_CODES: dict[str, int] = {
    "manhattan": 0,
    "chebyshev": 1,
    "euclidean": 2,
    "sqeuclidean": 3,
    "cosine": 4,
}


def _resolve_weights(
    weights: Optional[np.ndarray],
    sample_weight: Optional[np.ndarray],
    n: int,
) -> np.ndarray:
    if weights is not None and sample_weight is not None and weights is not sample_weight:
        raise ValueError("Pass only one of 'weights' or 'sample_weight'")
    raw = sample_weight if weights is None else weights
    return validate_weights(raw, n)


def _resolve_rng(
    rng: Optional[Union[int, np.random.Generator]],
    random_state: Optional[Union[int, np.random.Generator]],
) -> np.random.Generator:
    if rng is not None and random_state is not None and rng is not random_state:
        raise ValueError("Pass only one of 'rng' or 'random_state'")
    raw = random_state if rng is None else rng
    return validate_rng(raw)


def _build_bandit_provider(
    D_or_X: np.ndarray,
    metric: str,
    device: str = "auto",
    is_metric: Optional[bool] = None,
) -> tuple[Union[_PrecomputedProvider, _TiledFeatureProvider], Optional[np.ndarray], int]:
    """Build a matrix-free feature provider or precomputed matrix provider."""
    if metric == "precomputed":
        D = validate_dissimilarity_matrix(D_or_X, name="D")
        certified = validate_metric_certification("precomputed", is_metric, D=D, spot_check=True)
        prov = _PrecomputedProvider(D)
        prov.is_metric = is_metric
        prov.certified = certified
        return prov, None, D.shape[0]
    if metric not in FEATURE_METRICS:
        raise ValueError(f"Unknown metric {metric!r}; expected 'precomputed' or {FEATURE_METRICS}")
    certified = validate_metric_certification(metric, is_metric, D=None, spot_check=False)
    X = validate_features(D_or_X, name="X", dtype=None)
    prov, X_out, n = _build_provider(
        X,
        metric=metric,
        device=device,
        is_metric=is_metric,
        matrix_free=True,
        allow_materialize=False,
    )
    prov.is_metric = is_metric
    prov.certified = certified
    return prov, X_out, n


def _resolve_bandit_metric_prune(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    is_metric: Optional[bool],
    regime_used: str,
) -> tuple[bool, int]:
    """Resolve `(allow_metric_prune, p_exponent)` under strict (A1)/(A2)/(A3) safety."""
    prov_is_metric = getattr(provider, "is_metric", None)
    prov_certified = getattr(provider, "certified", None)

    if (is_metric is False) or (prov_is_metric is False) or ("_a3" in regime_used.lower()):
        return False, 1

    if getattr(provider, "is_precomputed", False):
        if prov_certified is not None:
            allow = bool(prov_certified)
        elif is_metric is not None:
            if is_metric is True and hasattr(provider, "D"):
                allow = bool(
                    validate_metric_certification("precomputed", True, D=provider.D, spot_check=True)
                )
            else:
                allow = bool(is_metric)
        elif prov_is_metric is True:
            allow = True
        else:
            allow = False
        return allow, 1

    metric_name = getattr(provider, "metric", None)
    if metric_name is None and hasattr(provider, "ctx"):
        metric_name = getattr(provider.ctx, "metric", None)

    if metric_name in ("euclidean", "manhattan", "chebyshev"):
        if prov_certified is False:
            return False, 1
        return True, 1

    if metric_name in ("sqeuclidean", "cosine"):
        if is_metric is True:
            raise ValueError(
                f"{metric_name!r} is not a strict triangle-inequality metric; is_metric=True is invalid"
            )
        return True, 2

    if metric_name is None:
        if prov_certified is not None:
            return bool(prov_certified), 1
        if is_metric is not None:
            return bool(is_metric), 1
        if prov_is_metric is not None:
            return bool(prov_is_metric), 1
        return False, 1

    return False, 1


def _validate_non_bool_int(val: int, name: str, min_val: int) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_val}, got {type(val).__name__}")
    out = int(val)
    if out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out}")
    return out


def _validate_non_bool_float(
    val: float, name: str, min_val: Optional[float] = None, strict_min: bool = False, max_val: Optional[float] = None, strict_max: bool = False
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite float, got {type(val).__name__}")
    out = float(val)
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None:
        if (strict_min and out <= min_val) or (not strict_min and out < min_val):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must satisfy {name} {op} {min_val}, got {out}")
    if max_val is not None:
        if (strict_max and out >= max_val) or (not strict_max and out > max_val):
            op = "<" if strict_max else "<="
            raise ValueError(f"{name} must satisfy {name} {op} {max_val}, got {out}")
    return out


def _ht_ref_probs(w: np.ndarray, d1: np.ndarray, td: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute 50/50 uniform + D^1 HT sampling distribution and weights alpha_j <= 2."""
    w_tot = float(np.sum(w))
    p_unif = w / w_tot
    if td > 0.0 and np.isfinite(td):
        p = 0.5 * p_unif + 0.5 * (w * np.maximum(d1, 0.0) / td)
    else:
        p = p_unif
    p_sum = float(np.sum(p))
    if p_sum > 0.0:
        p = p / p_sum
    else:
        p = np.full_like(w, 1.0 / len(w))
    alpha = np.where(w > 0.0, w / np.maximum(w_tot * p, 1e-300), 0.0)
    return p, alpha, w_tot


def _ht_d2_ref_probs(
    w: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    td: float,
    s2: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute d_2-matched 1/3-mixture HT sampling distribution (Theorem 4.2, alpha_o <= 3)."""
    w_tot = float(np.sum(w))
    d1_pos = np.maximum(d1, 0.0)
    d2_pos = np.maximum(d2, 0.0)
    p_unif = w / w_tot
    d1_bar = td / w_tot
    d2_bar = s2 / w_tot

    if td > 0.0 and s2 > 0.0 and np.isfinite(td) and np.isfinite(s2):
        p_unnorm = (p_unif + w * d1_pos / td + w * d2_pos / s2) / 3.0
        denom = (1.0 + d1_pos / d1_bar + d2_pos / d2_bar) / 3.0
    elif s2 > 0.0 and np.isfinite(s2):
        p_unnorm = 0.5 * (p_unif + w * d2_pos / s2)
        denom = 0.5 * (1.0 + d2_pos / d2_bar)
    else:
        p_unnorm = p_unif
        denom = np.ones_like(w, dtype=np.float64)

    p_sum = float(np.sum(p_unnorm))
    if p_sum > 0.0 and np.isfinite(p_sum):
        p = p_unnorm / p_sum
        p_renorm = float(np.sum(p))
        if p_renorm != 1.0 and p_renorm > 0.0:
            p = p / p_renorm
            eff_scale = p_sum * p_renorm
        else:
            eff_scale = p_sum
        alpha = np.where(w > 0.0, eff_scale / np.maximum(denom, 1e-300), 0.0)
    else:
        p = np.full_like(w, 1.0 / len(w))
        alpha = np.where(w > 0.0, w / np.maximum(w_tot * p, 1e-300), 0.0)
    return p, alpha, w_tot


if nb is not None:

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _cv_bandit_accumulate_tile_numba(
        D_sub: np.ndarray,
        c0: int,
        d1_ref: np.ndarray,
        d2_ref: np.ndarray,
        a_ref: np.ndarray,
        n1_ref: np.ndarray,
        sigma_non: np.ndarray,
        q_non: np.ndarray,
        sigma_own: np.ndarray,
        q_own: np.ndarray,
    ) -> None:
        m_ref = D_sub.shape[0]
        b = D_sub.shape[1]
        n_chunks = (b + 7) // 8
        for ch in nb.prange(n_chunks):
            j_start = ch * 8
            j_end = j_start + 8
            if j_end > b:
                j_end = b
            for j in range(j_start, j_end):
                col_idx = c0 + j
                acc_sn = 0.0
                acc_qn = 0.0
                for r in range(m_ref):
                    a_r = a_ref[r]
                    if a_r == 0.0:
                        continue
                    d_oc = np.float64(D_sub[r, j])
                    d1_r = d1_ref[r]
                    d2_r = d2_ref[r]
                    if d_oc < d1_r:
                        z_non = a_r * (d_oc - d1_r)
                        d_own = a_r * (d1_r - d2_r)
                        acc_sn += z_non
                        acc_qn += z_non * z_non
                        s = n1_ref[r]
                        sigma_own[col_idx, s] += d_own
                        q_own[col_idx, s] += d_own * (2.0 * z_non + d_own)
                    elif d_oc < d2_r:
                        d_own = a_r * (d_oc - d2_r)
                        s = n1_ref[r]
                        sigma_own[col_idx, s] += d_own
                        q_own[col_idx, s] += d_own * d_own
                sigma_non[col_idx] += acc_sn
                q_non[col_idx] += acc_qn

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _cv_bandit_accumulate_precomputed_numba(
        D: np.ndarray,
        ref_idx: np.ndarray,
        act_cands: np.ndarray,
        d1_ref: np.ndarray,
        d2_ref: np.ndarray,
        a_ref: np.ndarray,
        n1_ref: np.ndarray,
        sigma_non: np.ndarray,
        q_non: np.ndarray,
        sigma_own: np.ndarray,
        q_own: np.ndarray,
    ) -> None:
        m_ref = ref_idx.shape[0]
        m_cur = act_cands.shape[0]
        n_chunks = (m_cur + 7) // 8
        for ch in nb.prange(n_chunks):
            j_start = ch * 8
            j_end = j_start + 8
            if j_end > m_cur:
                j_end = m_cur
            for j in range(j_start, j_end):
                c_g = act_cands[j]
                acc_sn = 0.0
                acc_qn = 0.0
                for r in range(m_ref):
                    a_r = a_ref[r]
                    if a_r == 0.0:
                        continue
                    d_oc = np.float64(D[ref_idx[r], c_g])
                    d1_r = d1_ref[r]
                    d2_r = d2_ref[r]
                    if d_oc < d1_r:
                        z_non = a_r * (d_oc - d1_r)
                        d_own = a_r * (d1_r - d2_r)
                        acc_sn += z_non
                        acc_qn += z_non * z_non
                        s = n1_ref[r]
                        sigma_own[j, s] += d_own
                        q_own[j, s] += d_own * (2.0 * z_non + d_own)
                    elif d_oc < d2_r:
                        d_own = a_r * (d_oc - d2_r)
                        s = n1_ref[r]
                        sigma_own[j, s] += d_own
                        q_own[j, s] += d_own * d_own
                sigma_non[j] += acc_sn
                q_non[j] += acc_qn

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _cv_bandit_accumulate_features_numba(
        X: np.ndarray,
        X_ref: np.ndarray,
        ref_idx: np.ndarray,
        act_cands: np.ndarray,
        d1_ref: np.ndarray,
        d2_ref: np.ndarray,
        a_ref: np.ndarray,
        n1_ref: np.ndarray,
        sigma_non: np.ndarray,
        q_non: np.ndarray,
        sigma_own: np.ndarray,
        q_own: np.ndarray,
        metric_code: int,
    ) -> None:
        m_ref = ref_idx.shape[0]
        m_cur = act_cands.shape[0]
        d = X.shape[1]
        d4 = d - (d & 3)
        n_chunks = (m_cur + 7) // 8
        for ch in nb.prange(n_chunks):
            j_start = ch * 8
            j_end = j_start + 8
            if j_end > m_cur:
                j_end = m_cur
            for j in range(j_start, j_end):
                c_g = act_cands[j]
                acc_sn = 0.0
                acc_qn = 0.0
                for r in range(m_ref):
                    a_r = a_ref[r]
                    if a_r == 0.0:
                        continue
                    r_g = ref_idx[r]
                    if r_g == c_g:
                        d_oc = 0.0
                    elif metric_code == 0:
                        a0 = 0.0
                        a1 = 0.0
                        a2 = 0.0
                        a3 = 0.0
                        for u in range(0, d4, 4):
                            a0 += abs(np.float64(X_ref[r, u]) - np.float64(X[c_g, u]))
                            a1 += abs(np.float64(X_ref[r, u + 1]) - np.float64(X[c_g, u + 1]))
                            a2 += abs(np.float64(X_ref[r, u + 2]) - np.float64(X[c_g, u + 2]))
                            a3 += abs(np.float64(X_ref[r, u + 3]) - np.float64(X[c_g, u + 3]))
                        acc = (a0 + a1) + (a2 + a3)
                        for u in range(d4, d):
                            acc += abs(np.float64(X_ref[r, u]) - np.float64(X[c_g, u]))
                        d_oc = acc
                    elif metric_code == 1:
                        mx = 0.0
                        for u in range(d):
                            diff = abs(np.float64(X_ref[r, u]) - np.float64(X[c_g, u]))
                            if diff > mx:
                                mx = diff
                        d_oc = mx
                    else:
                        a0 = 0.0
                        a1 = 0.0
                        a2 = 0.0
                        a3 = 0.0
                        for u in range(0, d4, 4):
                            t0 = np.float64(X_ref[r, u]) - np.float64(X[c_g, u])
                            t1 = np.float64(X_ref[r, u + 1]) - np.float64(X[c_g, u + 1])
                            t2 = np.float64(X_ref[r, u + 2]) - np.float64(X[c_g, u + 2])
                            t3 = np.float64(X_ref[r, u + 3]) - np.float64(X[c_g, u + 3])
                            a0 += t0 * t0
                            a1 += t1 * t1
                            a2 += t2 * t2
                            a3 += t3 * t3
                        acc = (a0 + a1) + (a2 + a3)
                        for u in range(d4, d):
                            diff = np.float64(X_ref[r, u]) - np.float64(X[c_g, u])
                            acc += diff * diff
                        d_oc = acc if metric_code == 3 else math.sqrt(acc)
                    d1_r = d1_ref[r]
                    d2_r = d2_ref[r]
                    if d_oc < d1_r:
                        z_non = a_r * (d_oc - d1_r)
                        d_own = a_r * (d1_r - d2_r)
                        acc_sn += z_non
                        acc_qn += z_non * z_non
                        s = n1_ref[r]
                        sigma_own[j, s] += d_own
                        q_own[j, s] += d_own * (2.0 * z_non + d_own)
                    elif d_oc < d2_r:
                        d_own = a_r * (d_oc - d2_r)
                        s = n1_ref[r]
                        sigma_own[j, s] += d_own
                        q_own[j, s] += d_own * d_own
                sigma_non[j] += acc_sn
                q_non[j] += acc_qn

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _cv_bandit_accumulate_cosine_numba(
        U: np.ndarray,
        U_ref: np.ndarray,
        zero_mask: np.ndarray,
        z_ref: np.ndarray,
        ref_idx: np.ndarray,
        act_cands: np.ndarray,
        d1_ref: np.ndarray,
        d2_ref: np.ndarray,
        a_ref: np.ndarray,
        n1_ref: np.ndarray,
        sigma_non: np.ndarray,
        q_non: np.ndarray,
        sigma_own: np.ndarray,
        q_own: np.ndarray,
    ) -> None:
        m_ref = ref_idx.shape[0]
        m_cur = act_cands.shape[0]
        d = U.shape[1]
        d4 = d - (d & 3)
        n_chunks = (m_cur + 7) // 8
        for ch in nb.prange(n_chunks):
            j_start = ch * 8
            j_end = j_start + 8
            if j_end > m_cur:
                j_end = m_cur
            for j in range(j_start, j_end):
                c_g = act_cands[j]
                z_c = zero_mask[c_g]
                acc_sn = 0.0
                acc_qn = 0.0
                for r in range(m_ref):
                    a_r = a_ref[r]
                    if a_r == 0.0:
                        continue
                    r_g = ref_idx[r]
                    if r_g == c_g:
                        d_oc = 0.0
                    elif z_ref[r] or z_c:
                        d_oc = 0.0 if (z_ref[r] and z_c) else 1.0
                    else:
                        a0 = 0.0
                        a1 = 0.0
                        a2 = 0.0
                        a3 = 0.0
                        for u in range(0, d4, 4):
                            a0 += np.float64(U_ref[r, u]) * np.float64(U[c_g, u])
                            a1 += np.float64(U_ref[r, u + 1]) * np.float64(U[c_g, u + 1])
                            a2 += np.float64(U_ref[r, u + 2]) * np.float64(U[c_g, u + 2])
                            a3 += np.float64(U_ref[r, u + 3]) * np.float64(U[c_g, u + 3])
                        dot = (a0 + a1) + (a2 + a3)
                        for u in range(d4, d):
                            dot += np.float64(U_ref[r, u]) * np.float64(U[c_g, u])
                        if dot > 1.0:
                            dot = 1.0
                        elif dot < -1.0:
                            dot = -1.0
                        d_oc = 1.0 - dot
                        if d_oc < 0.0:
                            d_oc = 0.0
                        elif d_oc > 2.0:
                            d_oc = 2.0
                    d1_r = d1_ref[r]
                    d2_r = d2_ref[r]
                    if d_oc < d1_r:
                        z_non = a_r * (d_oc - d1_r)
                        d_own = a_r * (d1_r - d2_r)
                        acc_sn += z_non
                        acc_qn += z_non * z_non
                        s = n1_ref[r]
                        sigma_own[j, s] += d_own
                        q_own[j, s] += d_own * (2.0 * z_non + d_own)
                    elif d_oc < d2_r:
                        d_own = a_r * (d_oc - d2_r)
                        s = n1_ref[r]
                        sigma_own[j, s] += d_own
                        q_own[j, s] += d_own * d_own
                sigma_non[j] += acc_sn
                q_non[j] += acc_qn

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _cv_bandit_eb_prune_numba(
        sigma_non: np.ndarray,
        q_non: np.ndarray,
        sigma_own: np.ndarray,
        q_own: np.ndarray,
        rem_mu: np.ndarray,
        act_virt: np.ndarray,
        R_vec: np.ndarray,
        t_pulls: int,
        log_term: float,
        mu_hat: np.ndarray,
        lcb_buf: np.ndarray,
        keep: np.ndarray,
    ) -> tuple[float, float, int]:
        m_act = act_virt.shape[0]
        k = act_virt.shape[1]
        ft = float(t_pulls)
        ftm1 = float(t_pulls - 1 if t_pulls > 1 else 1)
        n_chunks = (m_act + 7) // 8
        col_min_ucb = np.full(m_act, np.inf, dtype=np.float64)
        col_min_lcb = np.full(m_act, np.inf, dtype=np.float64)
        col_bstar_mu = np.full(m_act, np.inf, dtype=np.float64)
        col_bstar_ucb = np.full(m_act, np.inf, dtype=np.float64)
        col_surv_cnt = np.zeros(m_act, dtype=np.int64)

        for ch in nb.prange(n_chunks):
            j_start = ch * 8
            j_end = j_start + 8
            if j_end > m_act:
                j_end = m_act
            for j in range(j_start, j_end):
                sn = sigma_non[j]
                qn = q_non[j]
                mn_u = np.inf
                for s in range(k):
                    if not act_virt[j, s]:
                        continue
                    s_val = sn + sigma_own[j, s]
                    q_val = qn + q_own[j, s]
                    mu_psi = s_val / ft
                    mu = rem_mu[s] + mu_psi
                    mu_hat[j, s] = mu
                    r_s = R_vec[s]
                    if r_s <= 0.0:
                        ci = 0.0
                    else:
                        var = (q_val - s_val * mu_psi) / ftm1
                        if var < 0.0:
                            var = 0.0
                        ci = math.sqrt(2.0 * var * log_term / ft) + (
                            7.0 * r_s * log_term
                        ) / (3.0 * ftm1)
                    lcb_buf[j, s] = mu - ci
                    u = mu + ci
                    if u < mn_u:
                        mn_u = u
                col_min_ucb[j] = mn_u

        best_ucb = np.inf
        for j in range(m_act):
            if col_min_ucb[j] < best_ucb:
                best_ucb = col_min_ucb[j]
        thresh = best_ucb if best_ucb < 0.0 else 0.0

        for ch in nb.prange(n_chunks):
            j_start = ch * 8
            j_end = j_start + 8
            if j_end > m_act:
                j_end = m_act
            for j in range(j_start, j_end):
                any_keep = False
                mn_l = np.inf
                b_mu = np.inf
                b_u = np.inf
                cnt = 0
                for s in range(k):
                    if not act_virt[j, s]:
                        continue
                    lcb = lcb_buf[j, s]
                    if lcb <= thresh:
                        any_keep = True
                        cnt += 1
                        if lcb < mn_l:
                            mn_l = lcb
                        mu = mu_hat[j, s]
                        if mu < b_mu:
                            b_mu = mu
                            b_u = 2.0 * mu - lcb
                    else:
                        act_virt[j, s] = False
                keep[j] = any_keep
                col_min_lcb[j] = mn_l
                col_bstar_mu[j] = b_mu
                col_bstar_ucb[j] = b_u
                col_surv_cnt[j] = cnt

        min_lcb = np.inf
        global_bstar_mu = np.inf
        ucb_bstar = np.inf
        n_surv = 0
        for j in range(m_act):
            if keep[j]:
                n_surv += col_surv_cnt[j]
                if col_min_lcb[j] < min_lcb:
                    min_lcb = col_min_lcb[j]
                if col_bstar_mu[j] < global_bstar_mu:
                    global_bstar_mu = col_bstar_mu[j]
                    ucb_bstar = col_bstar_ucb[j]
        return ucb_bstar, min_lcb, n_surv

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _reset_cv_state_numba(
        m_act: int,
        act_virt: np.ndarray,
        sigma_non: np.ndarray,
        q_non: np.ndarray,
        sigma_own: np.ndarray,
        q_own: np.ndarray,
    ) -> None:
        k = act_virt.shape[1]
        for j in nb.prange(m_act):
            sigma_non[j] = 0.0
            q_non[j] = 0.0
            for s in range(k):
                act_virt[j, s] = True
                sigma_own[j, s] = 0.0
                q_own[j, s] = 0.0

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _cand_scores_numba(
        m_act: int,
        act_virt: np.ndarray,
        mu_hat: np.ndarray,
        out: np.ndarray,
    ) -> None:
        k = act_virt.shape[1]
        for j in nb.prange(m_act):
            mn = np.inf
            for s in range(k):
                if act_virt[j, s]:
                    v = mu_hat[j, s]
                    if v < mn:
                        mn = v
            out[j] = mn

    @nb.njit(fastmath=False, cache=True)
    def _compact_cv_state_numba(
        m_act: int,
        keep: np.ndarray,
        act_cands: np.ndarray,
        act_virt: np.ndarray,
        sigma_non: np.ndarray,
        q_non: np.ndarray,
        sigma_own: np.ndarray,
        q_own: np.ndarray,
        mu_hat: np.ndarray,
    ) -> int:
        k = act_virt.shape[1]
        write_pos = 0
        for j in range(m_act):
            if keep[j]:
                if write_pos != j:
                    act_cands[write_pos] = act_cands[j]
                    sigma_non[write_pos] = sigma_non[j]
                    q_non[write_pos] = q_non[j]
                    for s in range(k):
                        act_virt[write_pos, s] = act_virt[j, s]
                        sigma_own[write_pos, s] = sigma_own[j, s]
                        q_own[write_pos, s] = q_own[j, s]
                        mu_hat[write_pos, s] = mu_hat[j, s]
                write_pos += 1
        return write_pos

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _nearest_two_features_numba(
        X: np.ndarray,
        medoids: np.ndarray,
        metric_code: int,
        n1: np.ndarray,
        n2: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
    ) -> None:
        n = X.shape[0]
        d = X.shape[1]
        k = medoids.shape[0]
        M_pts = np.empty((k, d), dtype=np.float64)
        for s in range(k):
            ms = medoids[s]
            for u in range(d):
                M_pts[s, u] = np.float64(X[ms, u])

        for o in nb.prange(n):
            best1 = np.inf
            best2 = np.inf
            s1 = 0
            s2 = -1
            for s in range(k):
                if o == medoids[s]:
                    val = 0.0
                elif metric_code == 0:
                    acc = 0.0
                    for u in range(d):
                        acc += abs(np.float64(X[o, u]) - M_pts[s, u])
                    val = acc
                elif metric_code == 1:
                    mx = 0.0
                    for u in range(d):
                        diff = abs(np.float64(X[o, u]) - M_pts[s, u])
                        if diff > mx:
                            mx = diff
                    val = mx
                else:
                    acc = 0.0
                    for u in range(d):
                        diff = np.float64(X[o, u]) - M_pts[s, u]
                        acc += diff * diff
                    val = acc if metric_code == 3 else math.sqrt(acc)
                if val < best1:
                    best2 = best1
                    s2 = s1
                    best1 = val
                    s1 = s
                elif val < best2:
                    best2 = val
                    s2 = s
            n1[o] = s1
            d1[o] = best1
            n2[o] = s2
            d2[o] = best2

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _t0_metric_lb_numba(
        r_tile: np.ndarray,
        cl_has_pos: np.ndarray,
        cl_W: np.ndarray,
        cl_rho_min: np.ndarray,
        cl_rho_max: np.ndarray,
        cl_rho2_min: np.ndarray,
        cl_rho2_max: np.ndarray,
        cl_tau1: np.ndarray,
        cl_taup: np.ndarray,
        cl_rem_loss: np.ndarray,
        p: int,
        thresh: float,
        c0: int,
        act_virt: np.ndarray,
        keep: np.ndarray,
    ) -> None:
        m_blk = r_tile.shape[0]
        k = r_tile.shape[1]
        eps_scale = 1e-11
        n_chunks = (m_blk + 7) // 8
        for ch in nb.prange(n_chunks):
            c_start = ch * 8
            c_end = c_start + 8
            if c_end > m_blk:
                c_end = m_blk
            g_lb = np.zeros(k, dtype=np.float64)
            h_lb = np.zeros(k, dtype=np.float64)
            prefix_g = np.zeros(k, dtype=np.float64)
            suffix_g = np.zeros(k, dtype=np.float64)
            for c_idx in range(c_start, c_end):
                out_row = c0 + c_idx
                for j in range(k):
                    if not cl_has_pos[j]:
                        g_lb[j] = 0.0
                        h_lb[j] = 0.0
                        continue
                    r_j = r_tile[c_idx, j]
                    s_rmin = cl_rho_min[j]
                    s_rmax = cl_rho_max[j]
                    s_r2min = cl_rho2_min[j]
                    s_r2max = cl_rho2_max[j]
                    s_W = cl_W[j]

                    mx_s = r_j if r_j > s_rmax else s_rmax
                    if mx_s < 1.0:
                        mx_s = 1.0
                    eps_s = eps_scale * mx_s
                    r_lo = r_j - eps_s if r_j > eps_s else 0.0
                    r_hi = r_j + eps_s

                    if r_j >= 2.0 * s_rmax + eps_s:
                        lb_s = 0.0
                    elif r_j <= 2.0 * s_rmin - eps_s:
                        if p == 1:
                            a1 = s_W * r_lo - 2.0 * cl_tau1[j]
                            a2 = -s_W * r_hi
                            lb_s = a1 if a1 > a2 else a2
                        else:
                            lb_s = (
                                s_W * r_j * r_j
                                - 2.0 * r_j * cl_tau1[j]
                                - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s) * s_W
                            )
                        if lb_s > 0.0:
                            lb_s = 0.0
                    else:
                        if p == 1:
                            p1 = r_lo - 2.0 * s_rmax
                            p2 = -r_hi
                            psi_max = p1 if p1 > p2 else p2
                        else:
                            psi_max = (
                                r_j * r_j
                                - 2.0 * r_j * s_rmax
                                - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s)
                            )
                            if psi_max > 0.0:
                                psi_max = 0.0
                        b1 = -cl_taup[j]
                        b2 = s_W * psi_max
                        lb_s = b1 if b1 > b2 else b2
                        if lb_s > 0.0:
                            lb_s = 0.0

                    mx_own = mx_s if mx_s > s_r2max else s_r2max
                    eps_own = eps_scale * mx_own
                    if r_j >= s_rmax + s_r2max + eps_own:
                        hlb_s = cl_rem_loss[j]
                    elif r_j >= s_rmax + eps_own:
                        d_under = r_j - s_rmax - eps_own
                        if d_under < 0.0:
                            d_under = 0.0
                        if p == 2:
                            d_under = d_under * d_under
                            d2_min = s_r2min * s_r2min
                            d2_max = s_r2max * s_r2max
                        else:
                            d2_min = s_r2min
                            d2_max = s_r2max
                        gap2 = d2_max - d_under
                        if gap2 < 0.0:
                            gap2 = 0.0
                        c1_v = lb_s
                        c2_v = cl_rem_loss[j] - s_W * gap2
                        c3_v = s_W * (d_under if d_under < d2_min else d2_min) - cl_taup[j]
                        hlb_s = c1_v
                        if c2_v > hlb_s:
                            hlb_s = c2_v
                        if c3_v > hlb_s:
                            hlb_s = c3_v
                    else:
                        hlb_s = lb_s

                    g_lb[j] = lb_s
                    h_lb[j] = hlb_s

                prefix_g[0] = 0.0
                for j in range(1, k):
                    prefix_g[j] = prefix_g[j - 1] + g_lb[j - 1]
                suffix_g[k - 1] = 0.0
                for j in range(k - 2, -1, -1):
                    suffix_g[j] = suffix_g[j + 1] + g_lb[j + 1]
                any_act = False
                for i in range(k):
                    lb_i = prefix_g[i] + suffix_g[i] + h_lb[i]
                    is_act = lb_i < thresh
                    act_virt[out_row, i] = is_act
                    if is_act:
                        any_act = True
                keep[out_row] = any_act

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _cosine_gemm_epilogue_cv_numba(
        G_dot: np.ndarray,
        ref_sub: np.ndarray,
        cands_blk: np.ndarray,
        z_r: np.ndarray,
        z_c: np.ndarray,
        d1_ref: np.ndarray,
        d2_ref: np.ndarray,
        a_ref: np.ndarray,
        n1_ref: np.ndarray,
        c0: int,
        sigma_non: np.ndarray,
        q_non: np.ndarray,
        sigma_own: np.ndarray,
        q_own: np.ndarray,
    ) -> None:
        m_ref = G_dot.shape[0]
        b = G_dot.shape[1]
        n_chunks = (b + 7) // 8
        for ch in nb.prange(n_chunks):
            j_start = ch * 8
            j_end = j_start + 8
            if j_end > b:
                j_end = b
            for j in range(j_start, j_end):
                col_idx = c0 + j
                c_g = cands_blk[j]
                zc_j = z_c[j]
                acc_sn = 0.0
                acc_qn = 0.0
                for r in range(m_ref):
                    a_r = a_ref[r]
                    if a_r == 0.0:
                        continue
                    r_g = ref_sub[r]
                    if r_g == c_g:
                        d_oc = 0.0
                    elif z_r[r] or zc_j:
                        d_oc = 0.0 if (z_r[r] and zc_j) else 1.0
                    else:
                        dot = np.float64(G_dot[r, j])
                        if dot > 1.0:
                            dot = 1.0
                        elif dot < -1.0:
                            dot = -1.0
                        d_oc = 1.0 - dot
                        if d_oc < 0.0:
                            d_oc = 0.0
                        elif d_oc > 2.0:
                            d_oc = 2.0
                    d1_r = d1_ref[r]
                    d2_r = d2_ref[r]
                    if d_oc < d1_r:
                        z_non = a_r * (d_oc - d1_r)
                        d_own = a_r * (d1_r - d2_r)
                        acc_sn += z_non
                        acc_qn += z_non * z_non
                        s = n1_ref[r]
                        sigma_own[col_idx, s] += d_own
                        q_own[col_idx, s] += d_own * (2.0 * z_non + d_own)
                    elif d_oc < d2_r:
                        d_own = a_r * (d_oc - d2_r)
                        s = n1_ref[r]
                        sigma_own[col_idx, s] += d_own
                        q_own[col_idx, s] += d_own * d_own
                sigma_non[col_idx] += acc_sn
                q_non[col_idx] += acc_qn

    @nb.njit(parallel=True, fastmath=False, cache=True)
    def _l2_gemm_epilogue_cv_numba(
        G: np.ndarray,
        sr: np.ndarray,
        sc: np.ndarray,
        X_raw: np.ndarray,
        ref_sub: np.ndarray,
        cands_blk: np.ndarray,
        d1_ref: np.ndarray,
        d2_ref: np.ndarray,
        a_ref: np.ndarray,
        n1_ref: np.ndarray,
        c0: int,
        sigma_non: np.ndarray,
        q_non: np.ndarray,
        sigma_own: np.ndarray,
        q_own: np.ndarray,
        is_euclid: bool,
        repair_enabled: bool,
        thr: float,
    ) -> None:
        m_ref = G.shape[0]
        b = G.shape[1]
        d = X_raw.shape[1]
        n_chunks = (b + 7) // 8
        for ch in nb.prange(n_chunks):
            j_start = ch * 8
            j_end = j_start + 8
            if j_end > b:
                j_end = b
            for j in range(j_start, j_end):
                col_idx = c0 + j
                c_g = cands_blk[j]
                sc_j = np.float64(sc[j])
                acc_sn = 0.0
                acc_qn = 0.0
                for r in range(m_ref):
                    a_r = a_ref[r]
                    if a_r == 0.0:
                        continue
                    r_g = ref_sub[r]
                    if r_g == c_g:
                        d_oc = 0.0
                    else:
                        ss = np.float64(sr[r]) + sc_j
                        d2_val = ss - 2.0 * np.float64(G[r, j])
                        if d2_val < 0.0:
                            d2_val = 0.0
                        if repair_enabled and (
                            (not math.isfinite(d2_val))
                            or (not math.isfinite(ss))
                            or (d2_val <= thr * ss)
                        ):
                            sq = 0.0
                            for u in range(d):
                                diff = np.float64(X_raw[r_g, u]) - np.float64(X_raw[c_g, u])
                                sq += diff * diff
                            d_oc = math.sqrt(sq) if is_euclid else sq
                        else:
                            d_oc = math.sqrt(d2_val) if is_euclid else d2_val
                    d1_r = d1_ref[r]
                    d2_r = d2_ref[r]
                    if d_oc < d1_r:
                        z_non = a_r * (d_oc - d1_r)
                        d_own = a_r * (d1_r - d2_r)
                        acc_sn += z_non
                        acc_qn += z_non * z_non
                        s = n1_ref[r]
                        sigma_own[col_idx, s] += d_own
                        q_own[col_idx, s] += d_own * (2.0 * z_non + d_own)
                    elif d_oc < d2_r:
                        d_own = a_r * (d_oc - d2_r)
                        s = n1_ref[r]
                        sigma_own[col_idx, s] += d_own
                        q_own[col_idx, s] += d_own * d_own
                sigma_non[col_idx] += acc_sn
                q_non[col_idx] += acc_qn


def _cv_bandit_accumulate_tile_numpy(
    D_sub: np.ndarray,
    c0: int,
    d1_ref_1d: np.ndarray,
    d2_ref_1d: np.ndarray,
    a_ref_1d: np.ndarray,
    n1_ref: np.ndarray,
    sigma_non: np.ndarray,
    q_non: np.ndarray,
    sigma_own: np.ndarray,
    q_own: np.ndarray,
) -> None:
    c1 = c0 + D_sub.shape[1]
    D64 = np.asarray(D_sub, dtype=np.float64)
    d1_ref = d1_ref_1d[:, None]
    d2_ref = d2_ref_1d[:, None]
    a_ref = a_ref_1d[:, None]

    lt_d1 = D64 < d1_ref
    lt_d2 = (~lt_d1) & (D64 < d2_ref)

    z_non = np.where(lt_d1, a_ref * (D64 - d1_ref), 0.0)
    sigma_non[c0:c1] += np.sum(z_non, axis=0, dtype=np.float64)
    q_non[c0:c1] += np.sum(z_non * z_non, axis=0, dtype=np.float64)

    d_own = np.where(
        lt_d1,
        a_ref * (d1_ref - d2_ref),
        np.where(lt_d2, a_ref * (D64 - d2_ref), 0.0),
    )
    q_own_delta = np.where(
        lt_d1,
        d_own * (2.0 * z_non + d_own),
        np.where(lt_d2, d_own * d_own, 0.0),
    )

    for s in np.unique(n1_ref):
        mask_s = n1_ref == s
        sigma_own[c0:c1, s] += np.sum(d_own[mask_s], axis=0, dtype=np.float64)
        q_own[c0:c1, s] += np.sum(q_own_delta[mask_s], axis=0, dtype=np.float64)


def _t0_metric_lb_numpy(
    r_tile: np.ndarray,
    cl_has_pos: np.ndarray,
    cl_W: np.ndarray,
    cl_rho_min: np.ndarray,
    cl_rho_max: np.ndarray,
    cl_rho2_min: np.ndarray,
    cl_rho2_max: np.ndarray,
    cl_tau1: np.ndarray,
    cl_taup: np.ndarray,
    cl_rem_loss: np.ndarray,
    p: int,
    thresh: float,
    c0: int,
    act_virt: np.ndarray,
    keep: np.ndarray,
) -> None:
    m_blk, k = r_tile.shape
    c1 = c0 + m_blk
    eps_scale = 1e-11
    g_mat = np.zeros((m_blk, k), dtype=np.float64)
    h_mat = np.zeros((m_blk, k), dtype=np.float64)

    for j in range(k):
        if not cl_has_pos[j]:
            continue
        r_j = r_tile[:, j]
        s_rmin = float(cl_rho_min[j])
        s_rmax = float(cl_rho_max[j])
        s_r2min = float(cl_rho2_min[j])
        s_r2max = float(cl_rho2_max[j])
        s_W = float(cl_W[j])
        tau1 = float(cl_tau1[j])
        taup = float(cl_taup[j])
        rem_l = float(cl_rem_loss[j])

        mx_s = np.maximum(1.0, np.maximum(r_j, s_rmax))
        eps_s = eps_scale * mx_s
        r_lo = np.maximum(0.0, r_j - eps_s)
        r_hi = r_j + eps_s

        zero_steal = r_j >= 2.0 * s_rmax + eps_s
        lower = (~zero_steal) & (r_j <= 2.0 * s_rmin - eps_s)

        if p == 1:
            lb_lower = np.minimum(0.0, np.maximum(s_W * r_lo - 2.0 * tau1, -s_W * r_hi))
            psi_max = np.maximum(r_lo - 2.0 * s_rmax, -r_hi)
            lb_strad = np.minimum(0.0, np.maximum(-taup, s_W * psi_max))
        else:
            lb_lower = np.minimum(
                0.0,
                s_W * r_j * r_j - 2.0 * r_j * tau1 - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s) * s_W,
            )
            psi_max = np.minimum(
                0.0,
                r_j * r_j - 2.0 * r_j * s_rmax - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s),
            )
            lb_strad = np.minimum(0.0, np.maximum(-taup, s_W * psi_max))

        lb_s = np.where(zero_steal, 0.0, np.where(lower, lb_lower, lb_strad))

        mx_own = np.maximum(mx_s, s_r2max)
        eps_own = eps_scale * mx_own
        own_full = r_j >= s_rmax + s_r2max + eps_own
        own_mid = (~own_full) & (r_j >= s_rmax + eps_own)

        d_under = np.maximum(0.0, r_j - s_rmax - eps_own)
        if p == 2:
            d_under = d_under * d_under
            d2_min = s_r2min * s_r2min
            d2_max = s_r2max * s_r2max
        else:
            d2_min = s_r2min
            d2_max = s_r2max
        gap2 = np.maximum(0.0, d2_max - d_under)
        c2_v = rem_l - s_W * gap2
        c3_v = s_W * np.minimum(d_under, d2_min) - taup
        hlb_mid = np.maximum(lb_s, np.maximum(c2_v, c3_v))
        hlb_s = np.where(own_full, rem_l, np.where(own_mid, hlb_mid, lb_s))

        g_mat[:, j] = lb_s
        h_mat[:, j] = hlb_s

    prefix_g = np.zeros((m_blk, k), dtype=np.float64)
    suffix_g = np.zeros((m_blk, k), dtype=np.float64)
    if k > 1:
        np.cumsum(g_mat[:, :-1], axis=1, out=prefix_g[:, 1:])
        suffix_g[:, :-1] = np.cumsum(g_mat[:, :0:-1], axis=1)[:, ::-1]
    lb_mat = prefix_g + suffix_g + h_mat
    act_sub = lb_mat < thresh
    act_virt[c0:c1, :] = act_sub
    keep[c0:c1] = np.any(act_sub, axis=1)


def _pack_1shell_stats(
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    rho1_all: np.ndarray,
    rho2_all: np.ndarray,
    w: np.ndarray,
    k: int,
    removal_losses: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    cl_W = np.zeros(k, dtype=np.float64)
    cl_rho_min = np.full(k, np.inf, dtype=np.float64)
    cl_rho_max = np.zeros(k, dtype=np.float64)
    cl_rho2_min = np.full(k, np.inf, dtype=np.float64)
    cl_rho2_max = np.zeros(k, dtype=np.float64)
    cl_tau1 = np.zeros(k, dtype=np.float64)
    cl_taup = np.zeros(k, dtype=np.float64)
    cl_has_pos = np.zeros(k, dtype=bool)
    pos = w > 0.0
    if np.any(pos):
        n1_p = n1[pos]
        w_p = w[pos]
        r1_p = rho1_all[pos]
        r2_p = rho2_all[pos]
        d1_p = np.maximum(0.0, d1[pos])
        cl_W[:] = np.bincount(n1_p, weights=w_p, minlength=k)
        cl_tau1[:] = np.bincount(n1_p, weights=w_p * r1_p, minlength=k)
        cl_taup[:] = np.bincount(n1_p, weights=w_p * d1_p, minlength=k)
        np.minimum.at(cl_rho_min, n1_p, r1_p)
        np.maximum.at(cl_rho_max, n1_p, r1_p)
        np.minimum.at(cl_rho2_min, n1_p, r2_p)
        np.maximum.at(cl_rho2_max, n1_p, r2_p)
        cl_has_pos[:] = cl_W > 0.0
    cl_rho_min[~cl_has_pos] = 0.0
    cl_rho2_min[~cl_has_pos] = 0.0
    cl_rem_loss = np.where(cl_has_pos, removal_losses, 0.0).astype(np.float64, copy=False)
    return (
        cl_has_pos,
        cl_W,
        cl_rho_min,
        cl_rho_max,
        cl_rho2_min,
        cl_rho2_max,
        cl_tau1,
        cl_taup,
        cl_rem_loss,
    )


def _needs_f64_refresh(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    allow_metric_prune: bool,
) -> bool:
    if not allow_metric_prune or getattr(provider, "is_precomputed", False):
        return False
    ctx = getattr(provider, "ctx", None)
    if ctx is None:
        return False
    return ctx._mode in ("l2_gemm", "cosine") and ctx.work_dtype == np.dtype(np.float32)


def _get_cosine_u64(ctx) -> tuple[np.ndarray, np.ndarray]:
    U64 = getattr(ctx, "U64", None)
    z_mask = getattr(ctx, "zero_mask", None)
    if U64 is None or z_mask is None:
        U64, z_mask = simd_kernels._prepare_cosine_unit(np.asarray(ctx.X_raw, dtype=np.float64))
    return U64, z_mask


def _eval_rows_meds_f64_block(
    ctx,
    rows: np.ndarray,
    meds: np.ndarray,
    use_nb: bool,
) -> np.ndarray:
    if ctx._mode == "cosine" or getattr(ctx, "metric", None) == "cosine":
        U64, z_mask = _get_cosine_u64(ctx)
        G_dot = np.ascontiguousarray(U64[rows]) @ np.ascontiguousarray(U64[meds]).T
        tile = np.empty((len(rows), len(meds)), dtype=np.float64)
        simd_kernels.cosine_gemm_epilogue_tile(
            G_dot, z_mask[rows], z_mask[meds], tile, use_numba=use_nb
        )
    else:
        mu = getattr(ctx, "mu", None)
        tile = tiled_pairwise_distances(
            ctx.X_raw[rows],
            ctx.X_raw[meds],
            metric=ctx.metric,
            device="cpu",
            center=(mu is not None),
            dtype=np.float64,
            _ref_mean=mu,
        )
    tile[rows[:, None] == meds[None, :]] = 0.0
    return tile


def _nearest_two_f64_row_blocked(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    medoids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ctx = provider.ctx
    n = provider.n
    meds = np.ascontiguousarray(medoids, dtype=np.int64)
    k = len(meds)
    n1 = np.empty(n, dtype=np.int64)
    n2 = np.full(n, -1, dtype=np.int64)
    d1 = np.empty(n, dtype=np.float64)
    d2 = np.full(n, np.inf, dtype=np.float64)
    use_nb = _has_numba()
    m_blk = 2048
    for r0 in range(0, n, m_blk):
        r1 = min(n, r0 + m_blk)
        rows = np.arange(r0, r1, dtype=np.int64)
        tile = _eval_rows_meds_f64_block(ctx, rows, meds, use_nb)
        s1 = np.argmin(tile, axis=1).astype(np.int64)
        n1[r0:r1] = s1
        d1[r0:r1] = tile[np.arange(r1 - r0), s1]
        if k > 1:
            tile[np.arange(r1 - r0), s1] = np.inf
            s2 = np.argmin(tile, axis=1).astype(np.int64)
            n2[r0:r1] = s2
            d2[r0:r1] = tile[np.arange(r1 - r0), s2]
    provider.evals += n * k
    return n1, n2, d1, d2


def _refresh_nearest_two_f64(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    medoids: np.ndarray,
    best_slot: int,
    best_cand: int,
    n1: np.ndarray,
    n2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
) -> None:
    ctx = provider.ctx
    n = provider.n
    meds = np.ascontiguousarray(medoids, dtype=np.int64)
    cand_arr = np.array([int(best_cand)], dtype=np.int64)
    use_nb = _has_numba()
    m_blk = 2048
    d_winner = np.empty(n, dtype=np.float64)
    for r0 in range(0, n, m_blk):
        r1 = min(n, r0 + m_blk)
        rows = np.arange(r0, r1, dtype=np.int64)
        d_winner[r0:r1] = _eval_rows_meds_f64_block(ctx, rows, cand_arr, use_nb)[:, 0]
    provider.evals += n

    affected = (n1 == best_slot) | (n2 == best_slot)
    unaffected = ~affected
    if np.any(unaffected):
        d_c = d_winner[unaffected]
        n1_u = n1[unaffected]
        n2_u = n2[unaffected]
        d1_u = d1[unaffected]
        d2_u = d2[unaffected]
        new_n1 = (d_c < d1_u) | ((d_c == d1_u) & (best_slot < n1_u))
        new_n2 = (~new_n1) & ((d_c < d2_u) | ((d_c == d2_u) & (best_slot < n2_u)))
        n2[unaffected] = np.where(new_n1, n1_u, np.where(new_n2, best_slot, n2_u))
        d2[unaffected] = np.where(new_n1, d1_u, np.where(new_n2, d_c, d2_u))
        n1[unaffected] = np.where(new_n1, best_slot, n1_u)
        d1[unaffected] = np.where(new_n1, d_c, d1_u)

    if np.any(affected):
        aff_idx = np.where(affected)[0].astype(np.int64, copy=False)
        for a0 in range(0, len(aff_idx), m_blk):
            a1 = min(len(aff_idx), a0 + m_blk)
            rows = aff_idx[a0:a1]
            sub = _eval_rows_meds_f64_block(ctx, rows, meds, use_nb)
            s1 = np.argmin(sub, axis=1).astype(np.int64)
            v1 = sub[np.arange(len(rows)), s1]
            sub[np.arange(len(rows)), s1] = np.inf
            s2 = np.argmin(sub, axis=1).astype(np.int64)
            v2 = sub[np.arange(len(rows)), s2]
            n1[rows] = s1
            d1[rows] = v1
            n2[rows] = s2
            d2[rows] = v2
        provider.evals += len(aff_idx) * len(meds)


def _compute_rho12_f64(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    medoids: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    p_exp: int,
) -> tuple[np.ndarray, np.ndarray]:
    if p_exp == 1:
        return np.maximum(0.0, d1), np.where(n2 >= 0, np.maximum(0.0, d2), 0.0)
    if (
        not getattr(provider, "is_precomputed", False)
        and getattr(provider, "ctx", None) is not None
        and provider.ctx.metric == "cosine"
    ):
        ctx = provider.ctx
        U64, z_mask = _get_cosine_u64(ctx)
        n = provider.n
        rho1 = np.empty(n, dtype=np.float64)
        rho2 = np.zeros(n, dtype=np.float64)
        meds = np.ascontiguousarray(medoids, dtype=np.int64)
        m_blk = 4096
        for r0 in range(0, n, m_blk):
            r1 = min(n, r0 + m_blk)
            rows = np.arange(r0, r1, dtype=np.int64)
            m1 = meds[n1[r0:r1]]
            diff1 = U64[rows] - U64[m1]
            sq1 = np.einsum("ij,ij->i", diff1, diff1)
            r_v1 = np.sqrt(0.5 * np.maximum(sq1, 0.0))
            zr = z_mask[rows]
            zm1 = z_mask[m1]
            any_z1 = zr | zm1
            if np.any(any_z1):
                r_v1 = np.where(any_z1, np.where(zr & zm1, 0.0, 1.0), r_v1)
            r_v1[rows == m1] = 0.0
            rho1[r0:r1] = r_v1

            has2 = n2[r0:r1] >= 0
            if np.any(has2):
                rows2 = rows[has2]
                m2 = meds[n2[r0:r1][has2]]
                diff2 = U64[rows2] - U64[m2]
                sq2 = np.einsum("ij,ij->i", diff2, diff2)
                r_v2 = np.sqrt(0.5 * np.maximum(sq2, 0.0))
                zr2 = z_mask[rows2]
                zm2 = z_mask[m2]
                any_z2 = zr2 | zm2
                if np.any(any_z2):
                    r_v2 = np.where(any_z2, np.where(zr2 & zm2, 0.0, 1.0), r_v2)
                r_v2[rows2 == m2] = 0.0
                rho2[rows2] = r_v2
        return rho1, rho2

    rho1 = np.sqrt(np.maximum(0.0, d1))
    rho2 = np.where(n2 >= 0, np.sqrt(np.maximum(0.0, d2)), 0.0)
    return rho1, rho2


def _eval_rho_block_f64(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    cands_blk: np.ndarray,
    medoids: np.ndarray,
    rho1_all: np.ndarray,
    n1: np.ndarray,
    p_exp: int,
    use_nb: bool,
) -> np.ndarray:
    k = len(medoids)
    meds = np.ascontiguousarray(medoids, dtype=np.int64)
    if getattr(provider, "is_precomputed", False):
        D_blk = provider.D[cands_blk][:, meds]
        provider.evals += len(cands_blk) * k
        r_tile = np.array(D_blk, dtype=np.float64, copy=True) if p_exp == 1 else np.sqrt(np.maximum(0.0, D_blk))
    elif getattr(provider, "ctx", None) is not None:
        ctx = provider.ctx
        if ctx.metric == "cosine":
            U64, z_mask = _get_cosine_u64(ctx)
            r_tile = simd_kernels.cosine_half_chord_pairwise(
                None,
                None,
                _unit_a=(U64[cands_blk], z_mask[cands_blk]),
                _unit_b=(U64[meds], z_mask[meds]),
                use_numba=use_nb,
            )
            provider.evals += len(cands_blk) * k
        elif ctx.device == "cuda" and ctx.work_dtype == np.dtype(np.float64):
            D_blk = provider.row_subset_cols(cands_blk, meds)
            r_tile = D_blk if p_exp == 1 else np.sqrt(np.maximum(0.0, D_blk))
        elif ctx.metric in ("manhattan", "chebyshev") or ctx.d <= 64:
            eval_metric = "euclidean" if ctx.metric == "sqeuclidean" else ctx.metric
            r_tile = simd_kernels.simd_pairwise_distances(
                ctx.X_raw[cands_blk],
                ctx.X_raw[meds],
                metric=eval_metric,
                dtype=np.float64,
                use_numba=use_nb,
            )
            r_tile[cands_blk[:, None] == meds[None, :]] = 0.0
            provider.evals += len(cands_blk) * k
        else:
            eval_metric = "euclidean" if ctx.metric == "sqeuclidean" else ctx.metric
            r_tile = tiled_pairwise_distances(
                ctx.X_raw[cands_blk],
                ctx.X_raw[meds],
                metric=eval_metric,
                device="cpu",
                center=(ctx.mu is not None),
                dtype=np.float64,
                _ref_mean=ctx.mu,
            )
            r_tile[cands_blk[:, None] == meds[None, :]] = 0.0
            provider.evals += len(cands_blk) * k
    else:
        D_blk = provider.row_subset_cols(cands_blk, meds)
        r_tile = np.array(D_blk, dtype=np.float64, copy=True) if p_exp == 1 else np.sqrt(np.maximum(0.0, D_blk))

    r_tile[np.arange(len(cands_blk)), n1[cands_blk]] = rho1_all[cands_blk]
    return np.ascontiguousarray(r_tile, dtype=np.float64)


def _run_t0_metric_preprune(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    medoids: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    w: np.ndarray,
    removal_losses: np.ndarray,
    act_cands: np.ndarray,
    m_act: int,
    p_exp: int,
    thresh: float,
    act_virt: np.ndarray,
    keep: np.ndarray,
    use_nb: bool,
    _already_f64: bool = False,
) -> None:
    k = len(medoids)
    if (not _already_f64) and _needs_f64_refresh(provider, True):
        n1_eff, n2_eff, d1_eff, d2_eff = _nearest_two_f64_row_blocked(provider, medoids)
        rem_eff = _compute_removal_losses(n1_eff, d1_eff, d2_eff, w, k)
    else:
        n1_eff, n2_eff, d1_eff, d2_eff, rem_eff = n1, n2, d1, d2, removal_losses
    rho1_all, rho2_all = _compute_rho12_f64(provider, medoids, n1_eff, n2_eff, d1_eff, d2_eff, p_exp)
    (
        cl_has_pos,
        cl_W,
        cl_rho_min,
        cl_rho_max,
        cl_rho2_min,
        cl_rho2_max,
        cl_tau1,
        cl_taup,
        cl_rem_loss,
    ) = _pack_1shell_stats(n1_eff, d1_eff, d2_eff, rho1_all, rho2_all, w, k, rem_eff)

    b_tile = 4096
    for c0 in range(0, m_act, b_tile):
        c1 = min(m_act, c0 + b_tile)
        r_tile = _eval_rho_block_f64(
            provider, act_cands[c0:c1], medoids, rho1_all, n1_eff, p_exp, use_nb
        )
        if use_nb:
            _t0_metric_lb_numba(
                r_tile,
                cl_has_pos,
                cl_W,
                cl_rho_min,
                cl_rho_max,
                cl_rho2_min,
                cl_rho2_max,
                cl_tau1,
                cl_taup,
                cl_rem_loss,
                int(p_exp),
                float(thresh),
                int(c0),
                act_virt,
                keep,
            )
        else:
            _t0_metric_lb_numpy(
                r_tile,
                cl_has_pos,
                cl_W,
                cl_rho_min,
                cl_rho_max,
                cl_rho2_min,
                cl_rho2_max,
                cl_tau1,
                cl_taup,
                cl_rem_loss,
                int(p_exp),
                float(thresh),
                int(c0),
                act_virt,
                keep,
            )


def _cv_bandit_accumulate_tile(
    D_sub: np.ndarray,
    c0: int,
    d1_ref_1d: np.ndarray,
    d2_ref_1d: np.ndarray,
    a_ref_1d: np.ndarray,
    n1_ref: np.ndarray,
    sigma_non: np.ndarray,
    q_non: np.ndarray,
    sigma_own: np.ndarray,
    q_own: np.ndarray,
) -> None:
    if _has_numba():
        _cv_bandit_accumulate_tile_numba(
            np.ascontiguousarray(D_sub),
            int(c0),
            d1_ref_1d,
            d2_ref_1d,
            a_ref_1d,
            n1_ref,
            sigma_non,
            q_non,
            sigma_own,
            q_own,
        )
    else:
        _cv_bandit_accumulate_tile_numpy(
            D_sub,
            c0,
            d1_ref_1d,
            d2_ref_1d,
            a_ref_1d,
            n1_ref,
            sigma_non,
            q_non,
            sigma_own,
            q_own,
        )


def _cv_bandit_eb_prune(
    sigma_non: np.ndarray,
    q_non: np.ndarray,
    sigma_own: np.ndarray,
    q_own: np.ndarray,
    rem_mu: np.ndarray,
    act_virt: np.ndarray,
    R_vec: np.ndarray,
    t_pulls: int,
    log_term: float,
    mu_hat: np.ndarray,
    lcb_buf: Optional[np.ndarray] = None,
    return_surv_count: bool = False,
) -> Union[tuple[np.ndarray, float, float], tuple[np.ndarray, float, float, int]]:
    m_act = act_virt.shape[0]
    keep = np.empty(m_act, dtype=bool)
    if m_act == 0:
        return (keep, np.inf, np.inf, 0) if return_surv_count else (keep, np.inf, np.inf)

    if _has_numba():
        lcb_arr = (
            lcb_buf
            if lcb_buf is not None
            else np.empty_like(mu_hat, dtype=np.float64)
        )
        ucb_bstar, min_lcb, n_surv = _cv_bandit_eb_prune_numba(
            sigma_non,
            q_non,
            sigma_own,
            q_own,
            rem_mu,
            act_virt,
            R_vec,
            int(t_pulls),
            float(log_term),
            mu_hat,
            lcb_arr,
            keep,
        )
        if return_surv_count:
            return keep, float(ucb_bstar), float(min_lcb), int(n_surv)
        return keep, float(ucb_bstar), float(min_lcb)

    if not np.any(act_virt):
        keep[:] = False
        return (keep, np.inf, np.inf, 0) if return_surv_count else (keep, np.inf, np.inf)

    ft = float(t_pulls)
    ftm1 = float(max(1, t_pulls - 1))
    sum_mat = sigma_non[:, None] + sigma_own
    sq_mat = q_non[:, None] + q_own
    mu_psi = sum_mat / ft
    mu_hat[:] = rem_mu[None, :] + mu_psi
    var_mat = np.maximum(0.0, (sq_mat - sum_mat * mu_psi) / ftm1)
    ci_mat = np.sqrt(2.0 * var_mat * log_term / ft) + (
        7.0 * R_vec[None, :] * log_term
    ) / (3.0 * ftm1)
    zero_r = R_vec <= 0.0
    if np.any(zero_r):
        ci_mat[:, zero_r] = 0.0
    lcb = mu_hat - ci_mat
    ucb = mu_hat + ci_mat

    best_ucb = float(np.min(ucb[act_virt]))
    act_virt &= lcb <= min(best_ucb, 0.0)
    keep[:] = np.any(act_virt, axis=1)
    if not np.any(keep):
        return (keep, np.inf, np.inf, 0) if return_surv_count else (keep, np.inf, np.inf)

    min_lcb = float(np.min(lcb[act_virt]))
    masked_mu = np.where(act_virt, mu_hat, np.inf)
    flat_b = int(np.argmin(masked_mu))
    ucb_bstar = float(ucb.ravel()[flat_b])
    if return_surv_count:
        return keep, ucb_bstar, min_lcb, int(np.count_nonzero(act_virt))
    return keep, ucb_bstar, min_lcb


def _use_cpu_direct_subset(provider: Union[_PrecomputedProvider, _TiledFeatureProvider]) -> bool:
    if getattr(provider, "is_precomputed", False):
        return False
    ctx = getattr(provider, "ctx", None)
    if ctx is None or ctx.device != "cpu":
        return False
    return ctx.metric in ("manhattan", "chebyshev") or ctx.d <= 64


def _eval_subset_fast(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    row_indices: np.ndarray,
    col_indices: np.ndarray,
) -> np.ndarray:
    """Evaluate `(len(rows), len(cols))` submatrix bypassing CPU `_l2_gemm_tile_cpu` for low-d/SIMD."""
    rows = np.asarray(row_indices, dtype=np.int64)
    cols = np.asarray(col_indices, dtype=np.int64)
    ctx = getattr(provider, "ctx", None)
    if _use_cpu_direct_subset(provider) and ctx is not None and ctx.metric != "cosine":
        out = simd_kernels.simd_pairwise_distances(
            ctx.X_raw[rows],
            ctx.X_raw[cols],
            metric=ctx.metric,
            dtype=np.float64,
            use_numba=_has_numba(),
        )
        out[rows[:, None] == cols[None, :]] = 0.0
        provider.evals += len(rows) * len(cols)
        return out
    return provider.row_subset_cols(rows, cols)


def _nearest_two_fast(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    medoids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ctx = getattr(provider, "ctx", None)
    if (
        not getattr(provider, "is_precomputed", False)
        and ctx is not None
        and ctx.device == "cpu"
        and ctx.metric in ("manhattan", "chebyshev", "euclidean", "sqeuclidean")
        and (
            ctx.metric in ("manhattan", "chebyshev")
            or (ctx.d <= 64 and getattr(ctx, "_repair_enabled", True))
        )
    ):
        n = provider.n
        provider.evals += n * len(medoids)
        if _has_numba():
            n1 = np.empty(n, dtype=np.int64)
            n2 = np.full(n, -1, dtype=np.int64)
            d1 = np.empty(n, dtype=np.float64)
            d2 = np.full(n, np.inf, dtype=np.float64)
            _nearest_two_features_numba(
                ctx.X_raw,
                np.ascontiguousarray(medoids, dtype=np.int64),
                _CV_METRIC_CODES[ctx.metric],
                n1,
                n2,
                d1,
                d2,
            )
            return n1, n2, d1, d2
        return simd_kernels.fused_simd_nearest_two(
            ctx.X_raw,
            medoids,
            metric=ctx.metric,
            use_numba=False,
        )
    return provider.nearest_two(medoids)


def _refresh_nearest_two_fast(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    medoids: np.ndarray,
    best_slot: int,
    d_winner: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
) -> None:
    ctx = getattr(provider, "ctx", None)
    if (
        not getattr(provider, "is_precomputed", False)
        and ctx is not None
        and ctx.device == "cpu"
        and ctx.metric in ("manhattan", "chebyshev", "euclidean", "sqeuclidean")
        and (
            ctx.metric in ("manhattan", "chebyshev")
            or (ctx.d <= 64 and getattr(ctx, "_repair_enabled", True))
        )
    ):
        affected = (n1 == best_slot) | (n2 == best_slot)
        unaffected = ~affected
        if np.any(unaffected):
            d_c = d_winner[unaffected]
            n1_u = n1[unaffected]
            n2_u = n2[unaffected]
            d1_u = d1[unaffected]
            d2_u = d2[unaffected]

            new_n1 = (d_c < d1_u) | ((d_c == d1_u) & (best_slot < n1_u))
            new_n2 = (~new_n1) & ((d_c < d2_u) | ((d_c == d2_u) & (best_slot < n2_u)))

            n2_out = np.where(new_n1, n1_u, np.where(new_n2, best_slot, n2_u))
            d2_out = np.where(new_n1, d1_u, np.where(new_n2, d_c, d2_u))
            n1_out = np.where(new_n1, best_slot, n1_u)
            d1_out = np.where(new_n1, d_c, d1_u)

            n1[unaffected] = n1_out
            n2[unaffected] = n2_out
            d1[unaffected] = d1_out
            d2[unaffected] = d2_out

        if np.any(affected):
            aff_idx = np.where(affected)[0].astype(np.int64, copy=False)
            sub = _eval_subset_fast(provider, aff_idx, medoids)
            s1 = np.argmin(sub, axis=1).astype(np.int64)
            v1 = sub[np.arange(len(aff_idx)), s1]
            sub_copy = sub.copy()
            sub_copy[np.arange(len(aff_idx)), s1] = np.inf
            s2 = np.argmin(sub_copy, axis=1).astype(np.int64)
            v2 = sub_copy[np.arange(len(aff_idx)), s2]

            n1[aff_idx] = s1
            d1[aff_idx] = v1
            n2[aff_idx] = s2
            d2[aff_idx] = v2
        return
    _refresh_nearest_two_after_swap(provider, medoids, best_slot, d_winner, n1, n2, d1, d2)


def _batched_swap_deltas_f64(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    medoids: np.ndarray,
    batch_cands: np.ndarray,
    n1: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    weights: np.ndarray,
    removal_losses: np.ndarray,
    tie_tol: float = 0.0,
) -> tuple[int, int, float, np.ndarray]:
    """Evaluate exact float64 swap deltas for `batch_cands` when `provider.ctx` uses float32."""
    ctx = provider.ctx
    cands = np.ascontiguousarray(batch_cands, dtype=np.int64)
    b = len(cands)
    k = len(medoids)
    if b == 0:
        return -1, -1, 0.0, np.empty(0, dtype=np.float64)
    n = provider.n
    use_nb = _has_numba()
    d_xc = np.zeros(b, dtype=np.float64)
    delta_td_T = np.broadcast_to(removal_losses[None, :], (b, k)).copy()
    m_blk = 2048
    for r0 in range(0, n, m_blk):
        r1 = min(n, r0 + m_blk)
        rows = np.arange(r0, r1, dtype=np.int64)
        tile = _eval_rows_meds_f64_block(ctx, rows, cands, use_nb)
        simd_kernels.accumulate_fastpam_tile(
            tile, r0, cands, n1, d1, d2, weights, d_xc, delta_td_T, zero_self=True
        )
    provider.evals += n * b
    delta_td_T += d_xc[:, None]
    best_slot, best_cand, best_delta, _ = simd_kernels.select_best_swap_sequential(
        delta_td_T, cands, tie_tol=tie_tol
    )
    return best_slot, best_cand, best_delta, np.empty(0, dtype=np.float64)


def _finalize_bandit_result(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    medoids: np.ndarray,
    weights: np.ndarray,
    n_iter: int,
    regime_used: str,
    converged: bool,
    needs_f64_ref: bool = False,
) -> MedoidResult:
    sorted_medoids = np.sort(np.asarray(medoids, dtype=np.int64))
    if needs_f64_ref:
        n1, _, d1, _ = _nearest_two_f64_row_blocked(provider, sorted_medoids)
    else:
        n1, _, d1, _ = _nearest_two_fast(provider, sorted_medoids)
    td = float(np.sum(weights * d1))
    return MedoidResult(
        medoid_indices=sorted_medoids,
        labels=n1.astype(np.int64, copy=False),
        total_deviation=td,
        n_iter=int(n_iter),
        n_distance_evals=int(provider.evals),
        regime_used=regime_used,
        converged=bool(converged),
    )


def _accumulate_cv_subset(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    ref_idx: np.ndarray,
    act_cands: np.ndarray,
    d1_ref_1d: np.ndarray,
    d2_ref_1d: np.ndarray,
    a_ref_1d: np.ndarray,
    n1_ref: np.ndarray,
    sigma_non: np.ndarray,
    q_non: np.ndarray,
    sigma_own: np.ndarray,
    q_own: np.ndarray,
    c_blk_tile: int,
) -> None:
    m_sub = len(ref_idx)
    m_cur = len(act_cands)
    if m_sub == 0 or m_cur == 0:
        return

    use_nb = _has_numba()
    if provider.is_precomputed:
        if use_nb and m_sub * m_cur >= 2048:
            _cv_bandit_accumulate_precomputed_numba(
                provider.D,
                ref_idx,
                act_cands,
                d1_ref_1d,
                d2_ref_1d,
                a_ref_1d,
                n1_ref,
                sigma_non,
                q_non,
                sigma_own,
                q_own,
            )
            provider.evals += m_sub * m_cur
            return
        for c0 in range(0, m_cur, c_blk_tile):
            c1 = min(m_cur, c0 + c_blk_tile)
            D_sub = provider.row_subset_cols(ref_idx, act_cands[c0:c1])
            _cv_bandit_accumulate_tile(
                D_sub,
                c0,
                d1_ref_1d,
                d2_ref_1d,
                a_ref_1d,
                n1_ref,
                sigma_non,
                q_non,
                sigma_own,
                q_own,
            )
        return

    ctx = getattr(provider, "ctx", None)
    if ctx is not None and _use_cpu_direct_subset(provider):
        if use_nb:
            if ctx.metric == "cosine":
                assert ctx.zero_mask is not None
                U_ref = np.ascontiguousarray(ctx.U[ref_idx])
                z_ref = np.ascontiguousarray(ctx.zero_mask[ref_idx])
                _cv_bandit_accumulate_cosine_numba(
                    ctx.U,
                    U_ref,
                    ctx.zero_mask,
                    z_ref,
                    ref_idx,
                    act_cands,
                    d1_ref_1d,
                    d2_ref_1d,
                    a_ref_1d,
                    n1_ref,
                    sigma_non,
                    q_non,
                    sigma_own,
                    q_own,
                )
            else:
                X_ref = np.ascontiguousarray(ctx.X_raw[ref_idx])
                _cv_bandit_accumulate_features_numba(
                    ctx.X_raw,
                    X_ref,
                    ref_idx,
                    act_cands,
                    d1_ref_1d,
                    d2_ref_1d,
                    a_ref_1d,
                    n1_ref,
                    sigma_non,
                    q_non,
                    sigma_own,
                    q_own,
                    _CV_METRIC_CODES[ctx.metric],
                )
            provider.evals += m_sub * m_cur
            return
        if ctx.metric != "cosine":
            for c0 in range(0, m_cur, c_blk_tile):
                c1 = min(m_cur, c0 + c_blk_tile)
                cands_blk = act_cands[c0:c1]
                D_sub = simd_kernels.simd_pairwise_distances(
                    ctx.X_raw[ref_idx],
                    ctx.X_raw[cands_blk],
                    metric=ctx.metric,
                    dtype=np.float64,
                    use_numba=False,
                )
                D_sub[ref_idx[:, None] == cands_blk[None, :]] = 0.0
                provider.evals += m_sub * len(cands_blk)
                _cv_bandit_accumulate_tile_numpy(
                    D_sub,
                    c0,
                    d1_ref_1d,
                    d2_ref_1d,
                    a_ref_1d,
                    n1_ref,
                    sigma_non,
                    q_non,
                    sigma_own,
                    q_own,
                )
            return

    for c0 in range(0, m_cur, c_blk_tile):
        c1 = min(m_cur, c0 + c_blk_tile)
        D_sub = provider.row_subset_cols(ref_idx, act_cands[c0:c1])
        _cv_bandit_accumulate_tile(
            D_sub,
            c0,
            d1_ref_1d,
            d2_ref_1d,
            a_ref_1d,
            n1_ref,
            sigma_non,
            q_non,
            sigma_own,
            q_own,
        )


def _accumulate_cv_epoch_gemm_hoisted(
    ctx,
    ref_all: np.ndarray,
    act_cands: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    alpha: np.ndarray,
    n1: np.ndarray,
    sigma_non: np.ndarray,
    q_non: np.ndarray,
    sigma_own: np.ndarray,
    q_own: np.ndarray,
    c_blk_tile: int,
) -> None:
    """Zero-copy hoisted d>64 CPU GEMM-CV accumulation across all 256-row reference chunks."""
    cur_step = len(ref_all)
    m_cur = len(act_cands)
    if cur_step == 0 or m_cur == 0:
        return
    use_nb = _has_numba()
    c_blk = min(int(c_blk_tile), 2048)

    if ctx._mode == "cosine":
        assert ctx.zero_mask is not None
        for c0 in range(0, m_cur, c_blk):
            c1 = min(m_cur, c0 + c_blk)
            cands_blk = act_cands[c0:c1]
            U_c = np.ascontiguousarray(ctx.U[cands_blk])
            z_c = np.ascontiguousarray(ctx.zero_mask[cands_blk])
            for b0 in range(0, cur_step, 256):
                b1 = min(cur_step, b0 + 256)
                ref_sub = ref_all[b0:b1]
                U_r = np.ascontiguousarray(ctx.U[ref_sub])
                z_r = np.ascontiguousarray(ctx.zero_mask[ref_sub])
                G_dot = U_r @ U_c.T
                if use_nb:
                    _cosine_gemm_epilogue_cv_numba(
                        G_dot,
                        ref_sub,
                        cands_blk,
                        z_r,
                        z_c,
                        d1[ref_sub],
                        d2[ref_sub],
                        alpha[ref_sub],
                        n1[ref_sub],
                        c0,
                        sigma_non,
                        q_non,
                        sigma_own,
                        q_own,
                    )
                else:
                    D_sub = np.empty((b1 - b0, c1 - c0), dtype=np.float64)
                    simd_kernels.cosine_gemm_epilogue_tile(G_dot, z_r, z_c, D_sub, use_numba=False)
                    D_sub[ref_sub[:, None] == cands_blk[None, :]] = 0.0
                    _cv_bandit_accumulate_tile_numpy(
                        D_sub,
                        c0,
                        d1[ref_sub],
                        d2[ref_sub],
                        alpha[ref_sub],
                        n1[ref_sub],
                        sigma_non,
                        q_non,
                        sigma_own,
                        q_own,
                    )
        return

    # ctx._mode == "l2_gemm"
    thr = float(_cancellation_threshold(ctx.d, ctx.work_dtype))
    is_euclid = ctx.metric == "euclidean"
    repair_enabled = bool(ctx._repair_enabled)
    for c0 in range(0, m_cur, c_blk):
        c1 = min(m_cur, c0 + c_blk)
        cands_blk = act_cands[c0:c1]
        Xc_c = np.ascontiguousarray(ctx.Xc[cands_blk])
        sc_c = np.ascontiguousarray(ctx.s[cands_blk])
        for b0 in range(0, cur_step, 256):
            b1 = min(cur_step, b0 + 256)
            ref_sub = ref_all[b0:b1]
            Xr = np.ascontiguousarray(ctx.Xc[ref_sub])
            sr = np.ascontiguousarray(ctx.s[ref_sub])
            G = Xr @ Xc_c.T
            if use_nb:
                _l2_gemm_epilogue_cv_numba(
                    G,
                    sr,
                    sc_c,
                    ctx.X_raw,
                    ref_sub,
                    cands_blk,
                    d1[ref_sub],
                    d2[ref_sub],
                    alpha[ref_sub],
                    n1[ref_sub],
                    c0,
                    sigma_non,
                    q_non,
                    sigma_own,
                    q_own,
                    is_euclid,
                    repair_enabled,
                    thr,
                )
            else:
                self_mask = ref_sub[:, None] == cands_blk[None, :]
                D_sub = _l2_gemm_tile_cpu(
                    Xr,
                    Xc_c,
                    sr,
                    sc_c,
                    ctx.X_raw[ref_sub],
                    ctx.X_raw[cands_blk],
                    ctx.metric,
                    ctx.d,
                    ctx.work_dtype,
                    np.dtype(np.float64),
                    repair_enabled,
                    self_mask=self_mask,
                )
                _cv_bandit_accumulate_tile_numpy(
                    D_sub,
                    c0,
                    d1[ref_sub],
                    d2[ref_sub],
                    alpha[ref_sub],
                    n1[ref_sub],
                    sigma_non,
                    q_non,
                    sigma_own,
                    q_own,
                )


def _build_continuation_pool(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    medoids: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    d1: np.ndarray,
    w: np.ndarray,
    cluster_tds: np.ndarray,
    is_medoid: np.ndarray,
    non_medoids: np.ndarray,
    q_cap: int,
    k: int,
    cont_iter: int,
) -> tuple[np.ndarray, bool]:
    """Build (A3)-safe targeted imbalanced + Voronoi-adjacent + deterministic stride pool."""
    num_non = len(non_medoids)
    pool_cap = min(num_non, max(256, 4 * q_cap, 16 * k))
    if num_non <= pool_cap:
        return non_medoids, True

    hot_count = min(k, max(2, min(4, k // 4 + 1)))
    hot_clusters = [int(x) for x in np.argsort(-cluster_tds, kind="mergesort")[:hot_count]]
    hot_set = set(hot_clusters)

    adj_clusters: list[int] = []
    adj_set: set[int] = set()
    # Voronoi boundary co-occurrence from (n1, n2)
    for h in hot_clusters:
        scores_nb = np.zeros(k, dtype=np.float64)
        m1 = n1 == h
        if np.any(m1):
            n2_h = n2[m1]
            v2 = n2_h >= 0
            if np.any(v2):
                scores_nb += np.bincount(n2_h[v2], weights=w[m1][v2], minlength=k)
        m2 = n2 == h
        if np.any(m2):
            scores_nb += np.bincount(n1[m2], weights=w[m2], minlength=k)
        scores_nb[h] = -1.0
        for nb_c in np.argsort(-scores_nb, kind="mergesort")[:2]:
            nb_int = int(nb_c)
            if scores_nb[nb_int] > 0.0 and nb_int not in hot_set and nb_int not in adj_set:
                adj_clusters.append(nb_int)
                adj_set.add(nb_int)

    # Also include nearest medoid slots around hot clusters
    if len(hot_clusters) > 0 and k > 1:
        hot_meds = np.array([int(medoids[h]) for h in hot_clusters], dtype=np.int64)
        D_hm = provider.row_subset_cols(hot_meds, np.ascontiguousarray(medoids, dtype=np.int64))
        for idx_h, h in enumerate(hot_clusters):
            row_h = D_hm[idx_h].copy()
            row_h[h] = np.inf
            for nb_c in np.argsort(row_h, kind="mergesort")[:2]:
                nb_int = int(nb_c)
                if nb_int not in hot_set and nb_int not in adj_set and np.isfinite(row_h[nb_int]):
                    adj_clusters.append(nb_int)
                    adj_set.add(nb_int)

    target_clusters = hot_clusters + adj_clusters
    n_target = int(0.75 * pool_cap)
    selected_mask = np.zeros(provider.n, dtype=bool)
    selected_list: list[np.ndarray] = []

    if len(target_clusters) > 0:
        quota_each = max(1, n_target // len(target_clusters))
        for c_slot in target_clusters:
            c_pts = non_medoids[n1[non_medoids] == c_slot]
            if len(c_pts) == 0:
                continue
            if len(c_pts) <= quota_each:
                pick = c_pts
            else:
                n_bdy = max(1, quota_each // 3)
                n_str = quota_each - n_bdy
                wd1_c = w[c_pts] * np.maximum(d1[c_pts], 0.0)
                bdy_idx = np.argpartition(-wd1_c, n_bdy - 1)[:n_bdy]
                bdy_pts = c_pts[bdy_idx]
                rem_mask = np.ones(len(c_pts), dtype=bool)
                rem_mask[bdy_idx] = False
                rem_c = c_pts[rem_mask]
                if len(rem_c) <= n_str:
                    str_pts = rem_c
                else:
                    stride_pos = np.linspace(0, len(rem_c) - 1, num=n_str, dtype=np.int64)
                    shift = cont_iter % max(1, len(rem_c) // max(1, n_str))
                    stride_pos = (stride_pos + shift) % len(rem_c)
                    str_pts = rem_c[np.unique(stride_pos)]
                pick = np.concatenate((bdy_pts, str_pts))
            pick = pick[~selected_mask[pick]]
            if len(pick) > 0:
                selected_mask[pick] = True
                selected_list.append(pick)

    cur_selected = int(sum(len(p) for p in selected_list))
    rem_budget = pool_cap - cur_selected
    if rem_budget > 0:
        rem_non = non_medoids[~selected_mask[non_medoids]]
        if len(rem_non) <= rem_budget:
            if len(rem_non) > 0:
                selected_list.append(rem_non)
        else:
            stride_pos = np.linspace(0, len(rem_non) - 1, num=rem_budget, dtype=np.int64)
            shift = cont_iter % max(1, len(rem_non) // max(1, rem_budget))
            stride_pos = (stride_pos + shift) % len(rem_non)
            extra = rem_non[np.unique(stride_pos)]
            if len(extra) > 0:
                selected_list.append(extra)

    if not selected_list:
        return non_medoids[:pool_cap].copy(), False
    pool = np.unique(np.concatenate(selected_list)).astype(np.int64, copy=False)
    return pool, False


def _safe_bandit_swap_with_provider(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    medoid_indices: np.ndarray,
    w: np.ndarray,
    delta: float = 1e-3,
    max_iters: int = 3,
    tie_budget: int = 500,
    rng_gen: Optional[np.random.Generator] = None,
    tol: float = 1e-9,
    top_q: int = 64,
    regime_used: str = "regime2_safe_bandit",
    eb_tol: float = 0.0,
    is_metric: Optional[bool] = None,
    adaptive_continuation: bool = False,
) -> MedoidResult:
    """Core CV-Bandit++ SWAP refiner operating on an existing distance provider."""
    n = provider.n
    if rng_gen is None:
        rng_gen = np.random.default_rng()

    delta_f = _validate_non_bool_float(delta, "delta", min_val=0.0, strict_min=True, max_val=1.0, strict_max=True)
    max_it = _validate_non_bool_int(max_iters, "max_iters", 0)
    budget_int = _validate_non_bool_int(tie_budget, "tie_budget", 0)
    q_cap = _validate_non_bool_int(top_q, "top_q", 1)
    tol_f = _validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)
    eb_tol_f = _validate_non_bool_float(eb_tol, "eb_tol", min_val=0.0, strict_min=False)

    med_raw = np.asarray(medoid_indices)
    if (
        med_raw.ndim != 1
        or np.issubdtype(med_raw.dtype, np.bool_)
        or not np.issubdtype(med_raw.dtype, np.integer)
    ):
        raise ValueError("medoid_indices must be a 1D integer array")
    k = len(med_raw)
    if k <= 0 or k > n:
        raise ValueError(f"medoid_indices length k must satisfy 1 <= k <= n ({n}), got {k}")
    medoids = med_raw.astype(np.int64, copy=True)
    if np.any((medoids < 0) | (medoids >= n)) or len(np.unique(medoids)) != k:
        raise ValueError("medoid_indices must contain unique indices in [0, n)")

    allow_metric_prune, p_exp = _resolve_bandit_metric_prune(provider, is_metric, regime_used)

    if k == n:
        return _finalize_bandit_result(provider, medoids, w, 0, regime_used, True)
    if max_it == 0:
        return _finalize_bandit_result(provider, medoids, w, 0, regime_used, False)

    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[medoids] = True
    needs_f64_ref = _needs_f64_refresh(provider, allow_metric_prune)
    if needs_f64_ref:
        n1, n2, d1, d2 = _nearest_two_f64_row_blocked(provider, medoids)
    else:
        n1, n2, d1, d2 = _nearest_two_fast(provider, medoids)

    n_iter = 0
    converged = False

    if k == 1:
        td = float(np.dot(w, d1))
        if td <= 0.0:
            return _finalize_bandit_result(
                provider, medoids, w, 0, regime_used, True, needs_f64_ref=needs_f64_ref
            )
        thresh = -tol_f * max(1.0, td)
        if n <= 4096:
            costs = provider.one_medoid_costs(w)
            best_c = int(np.argmin(costs))
            best_cost = float(costs[best_c])
            if best_cost - td < thresh and best_c != int(medoids[0]):
                medoids[0] = best_c
                n_iter = 1
            converged = True
        else:
            non_medoids = np.where(~is_medoid)[0].astype(np.int64, copy=False)
            p, alpha, _ = _ht_ref_probs(w, d1, td)
            m_ref = min(n, max(q_cap, budget_int, 64))
            ref_idx = rng_gen.choice(n, size=m_ref, replace=True, p=p)
            scores = np.empty(len(non_medoids), dtype=np.float64)
            d1_ref = d1[ref_idx, None]
            a_ref = alpha[ref_idx, None]
            for c0 in range(0, len(non_medoids), 2048):
                c1 = min(len(non_medoids), c0 + 2048)
                D_sub = _eval_subset_fast(provider, ref_idx, non_medoids[c0:c1])
                scores[c0:c1] = np.mean(a_ref * (D_sub - d1_ref), axis=0, dtype=np.float64)
            q = min(q_cap, len(non_medoids))
            top_idx = np.argpartition(scores, q - 1)[:q] if q < len(non_medoids) else np.arange(len(non_medoids))
            verify_cands = non_medoids[top_idx]
            cols = provider.cols(verify_cands)
            exact_costs = w @ np.asarray(cols, dtype=np.float64)
            best_j = int(np.argmin(exact_costs))
            if float(exact_costs[best_j]) - td < thresh:
                medoids[0] = int(verify_cands[best_j])
                n_iter = 1
            if len(non_medoids) <= q_cap:
                converged = True
        return _finalize_bandit_result(
            provider, medoids, w, n_iter, regime_used, converged, needs_f64_ref=needs_f64_ref
        )

    eff_budget = min(budget_int, n)
    c_blk_small = 2048
    c_blk_fast = 4096 if n >= 8192 else 2048
    max_non = n - k
    buf_cands: Optional[np.ndarray] = None
    buf_virt: Optional[np.ndarray] = None
    buf_sn: Optional[np.ndarray] = None
    buf_qn: Optional[np.ndarray] = None
    buf_so: Optional[np.ndarray] = None
    buf_qo: Optional[np.ndarray] = None
    buf_mu: Optional[np.ndarray] = None
    buf_lcb: Optional[np.ndarray] = None
    buf_scores: Optional[np.ndarray] = None
    buf_keep: Optional[np.ndarray] = None
    if eff_budget >= 2 and max_non > 0:
        buf_cands = np.empty(max_non, dtype=np.int64)
        buf_virt = np.empty((max_non, k), dtype=bool)
        buf_sn = np.empty(max_non, dtype=np.float64)
        buf_qn = np.empty(max_non, dtype=np.float64)
        buf_so = np.empty((max_non, k), dtype=np.float64)
        buf_qo = np.empty((max_non, k), dtype=np.float64)
        buf_mu = np.empty((max_non, k), dtype=np.float64)
        buf_lcb = np.empty((max_non, k), dtype=np.float64)
        buf_scores = np.empty(max_non, dtype=np.float64)
        buf_keep = np.empty(max_non, dtype=bool)

    use_hoisted_gemm = (
        not getattr(provider, "is_precomputed", False)
        and hasattr(provider, "ctx")
        and provider.ctx.device == "cpu"
        and provider.ctx._mode in ("cosine", "l2_gemm")
        and provider.ctx.d > 64
    )

    basel_s = 1
    last_m_act = max_non
    last_all_exact_verified = False

    for _it_idx in range(max_it):
        td = float(np.dot(w, d1))
        if td <= 0.0:
            converged = True
            break

        s2 = float(np.dot(w, np.maximum(d2, 0.0)))
        p, alpha, w_tot = _ht_d2_ref_probs(w, d1, d2, td, s2)
        d1_bar = td / w_tot
        d2_bar = s2 / w_tot

        # Theorem 4(2b): unconditional range collapse R_i <= 3 * d2_bar
        pos_w = w > 0.0
        max_d2_cluster = np.zeros(k, dtype=np.float64)
        has_pos_cluster = np.zeros(k, dtype=bool)
        if np.any(pos_w):
            n1_pos = n1[pos_w]
            d2_pos = np.maximum(0.0, d2[pos_w])
            np.maximum.at(max_d2_cluster, n1_pos, d2_pos)
            has_pos_cluster[n1_pos] = True
        R_vec = np.where(
            has_pos_cluster,
            3.0 * np.maximum(d1_bar, np.minimum(d2_bar, max_d2_cluster)),
            3.0 * d1_bar,
        )

        removal_losses = _compute_removal_losses(n1, d1, d2, w, k)
        rem_mu = removal_losses / w_tot

        thresh = -tol_f * max(1.0, td)
        tie_tol = (min(1e-12, 0.01 * tol_f) if tol_f > 0.0 else 1e-14) * max(1.0, td)
        non_medoids = np.where(~is_medoid)[0].astype(np.int64, copy=False)
        num_non = len(non_medoids)
        if num_non == 0:
            converged = True
            break

        all_exact_verified = False
        m_act = num_non

        if eff_budget == 0:
            q = min(q_cap, num_non)
            if num_non <= q:
                verify_cands = non_medoids
                all_exact_verified = True
            else:
                w_d1 = w[non_medoids] * np.maximum(d1[non_medoids], 0.0)
                wd1_sum = float(np.sum(w_d1))
                if wd1_sum > 0.0:
                    p_cand = 0.5 / num_non + 0.5 * (w_d1 / wd1_sum)
                    p_cand /= float(np.sum(p_cand))
                    verify_cands = rng_gen.choice(non_medoids, size=q, replace=False, p=p_cand).astype(
                        np.int64, copy=False
                    )
                else:
                    verify_cands = rng_gen.choice(non_medoids, size=q, replace=False).astype(
                        np.int64, copy=False
                    )
        elif eff_budget == 1:
            ref_idx = rng_gen.choice(n, size=1, replace=True, p=p)
            d1_ref = d1[ref_idx, None]
            a_ref = alpha[ref_idx, None]
            best_scores = np.empty(num_non, dtype=np.float64)
            min_rem = float(np.min(rem_mu))
            for c0 in range(0, num_non, c_blk_small):
                c1 = min(num_non, c0 + c_blk_small)
                D_sub = _eval_subset_fast(provider, ref_idx, non_medoids[c0:c1])
                z_non = a_ref * np.minimum(0.0, D_sub - d1_ref)
                best_scores[c0:c1] = min_rem + z_non[0]
            q = min(q_cap, num_non)
            if num_non <= q:
                verify_cands = non_medoids
                all_exact_verified = True
            else:
                top_idx = np.argpartition(best_scores, q - 1)[:q]
                verify_cands = non_medoids[top_idx]
        else:
            assert (
                buf_cands is not None
                and buf_virt is not None
                and buf_sn is not None
                and buf_qn is not None
                and buf_so is not None
                and buf_qo is not None
                and buf_mu is not None
                and buf_lcb is not None
                and buf_scores is not None
                and buf_keep is not None
            )
            m_act = num_non
            act_cands = buf_cands
            act_cands[:m_act] = non_medoids
            act_virt = buf_virt
            sigma_non = buf_sn
            q_non = buf_qn
            sigma_own = buf_so
            q_own = buf_qo
            mu_hat = buf_mu
            lcb_buf = buf_lcb
            keep_buf = buf_keep

            use_nb_loop = _has_numba()
            if use_nb_loop:
                _reset_cv_state_numba(m_act, act_virt, sigma_non, q_non, sigma_own, q_own)
            else:
                act_virt[:m_act].fill(True)
                sigma_non[:m_act].fill(0.0)
                q_non[:m_act].fill(0.0)
                sigma_own[:m_act].fill(0.0)
                q_own[:m_act].fill(0.0)

            n_arm = k * num_non
            if adaptive_continuation:
                delta_iter = (6.0 * delta_f) / (math.pi * math.pi * float(basel_s * basel_s))
                basel_s += 1
            else:
                delta_iter = delta_f / float(max_it)

            # Theorem 14 Part 1: Deterministic t=0 metric pre-pruning under (A1)/(A2) only
            if allow_metric_prune:
                _run_t0_metric_preprune(
                    provider=provider,
                    medoids=medoids,
                    n1=n1,
                    n2=n2,
                    d1=d1,
                    d2=d2,
                    w=w,
                    removal_losses=removal_losses,
                    act_cands=act_cands,
                    m_act=m_act,
                    p_exp=p_exp,
                    thresh=thresh,
                    act_virt=act_virt,
                    keep=keep_buf,
                    use_nb=use_nb_loop,
                    _already_f64=needs_f64_ref,
                )
                keep0 = keep_buf[:m_act]
                if not np.all(keep0):
                    if use_nb_loop:
                        m_act = _compact_cv_state_numba(
                            m_act,
                            keep0,
                            act_cands,
                            act_virt,
                            sigma_non,
                            q_non,
                            sigma_own,
                            q_own,
                            mu_hat,
                        )
                    else:
                        act_cands = act_cands[:m_act][keep0].copy()
                        act_virt = act_virt[:m_act][keep0].copy()
                        sigma_non = sigma_non[:m_act][keep0].copy()
                        q_non = q_non[:m_act][keep0].copy()
                        sigma_own = sigma_own[:m_act][keep0].copy()
                        q_own = q_own[:m_act][keep0].copy()
                        mu_hat = mu_hat[:m_act][keep0].copy()
                        lcb_buf = lcb_buf[:m_act][keep0].copy()
                        m_act = len(act_cands)

                n_arm_eff = int(np.count_nonzero(act_virt[:m_act])) if m_act > 0 else 0
                if m_act == 0 or n_arm_eff == 0:
                    converged = True
                    last_m_act = 0
                    last_all_exact_verified = True
                    break
                n_arm = n_arm_eff

            t_pulls = 0
            epoch_r = 1
            c_blk_tile = c_blk_fast if use_nb_loop else c_blk_small

            if not (allow_metric_prune and m_act <= q_cap):
                while t_pulls < eff_budget and m_act > 0:
                    target_t = min(eff_budget, 32 * (1 << (epoch_r - 1)))
                    cur_step = target_t - t_pulls
                    if cur_step <= 0:
                        epoch_r += 1
                        continue

                    cur_cands = act_cands[:m_act]
                    cur_sn = sigma_non[:m_act]
                    cur_qn = q_non[:m_act]
                    cur_so = sigma_own[:m_act]
                    cur_qo = q_own[:m_act]
                    cur_virt = act_virt[:m_act]
                    cur_mu = mu_hat[:m_act]
                    cur_lcb = lcb_buf[:m_act]

                    ref_all = rng_gen.choice(n, size=cur_step, replace=True, p=p)
                    if use_hoisted_gemm:
                        _accumulate_cv_epoch_gemm_hoisted(
                            provider.ctx,
                            ref_all,
                            cur_cands,
                            d1,
                            d2,
                            alpha,
                            n1,
                            cur_sn,
                            cur_qn,
                            cur_so,
                            cur_qo,
                            c_blk_tile=c_blk_tile,
                        )
                        provider.evals += cur_step * m_act
                    else:
                        for b0 in range(0, cur_step, 256):
                            b1 = min(cur_step, b0 + 256)
                            ref_sub = ref_all[b0:b1]
                            _accumulate_cv_subset(
                                provider,
                                ref_sub,
                                cur_cands,
                                d1[ref_sub],
                                d2[ref_sub],
                                alpha[ref_sub],
                                n1[ref_sub],
                                cur_sn,
                                cur_qn,
                                cur_so,
                                cur_qo,
                                c_blk_tile=c_blk_tile,
                            )

                    t_pulls = target_t
                    if t_pulls >= 2:
                        delta_r = (6.0 * delta_iter) / (
                            math.pi * math.pi * float(n_arm) * float(epoch_r * epoch_r)
                        )
                        L_r = math.log(4.0 / max(delta_r, 1e-300))
                        keep, ucb_bstar, min_lcb, n_surv = _cv_bandit_eb_prune(
                            cur_sn,
                            cur_qn,
                            cur_so,
                            cur_qo,
                            rem_mu,
                            cur_virt,
                            R_vec,
                            t_pulls,
                            L_r,
                            cur_mu,
                            lcb_buf=cur_lcb,
                            return_surv_count=True,
                        )

                        if not np.all(keep):
                            if use_nb_loop:
                                m_act = _compact_cv_state_numba(
                                    m_act,
                                    keep,
                                    act_cands,
                                    act_virt,
                                    sigma_non,
                                    q_non,
                                    sigma_own,
                                    q_own,
                                    mu_hat,
                                )
                            else:
                                act_cands = cur_cands[keep].copy()
                                act_virt = cur_virt[keep].copy()
                                sigma_non = cur_sn[keep].copy()
                                q_non = cur_qn[keep].copy()
                                sigma_own = cur_so[keep].copy()
                                q_own = cur_qo[keep].copy()
                                mu_hat = cur_mu[keep].copy()
                                lcb_buf = cur_lcb[keep].copy()
                                m_act = len(act_cands)

                        if m_act == 0:
                            break
                        if (
                            m_act <= 1
                            or n_surv <= 1
                            or (eb_tol_f > 0.0 and ucb_bstar - min_lcb <= eb_tol_f / w_tot)
                            or t_pulls >= eff_budget
                        ):
                            break

                    epoch_r += 1

            if m_act == 0:
                converged = True
                last_m_act = 0
                last_all_exact_verified = True
                break

            act_cands_view = act_cands[:m_act]
            q = min(q_cap, m_act)
            if t_pulls >= n or m_act <= q:
                verify_cands = act_cands_view.copy()
                all_exact_verified = True
            else:
                if use_nb_loop:
                    cand_score = buf_scores[:m_act]
                    _cand_scores_numba(m_act, act_virt, mu_hat, cand_score)
                else:
                    masked_mu = np.where(act_virt[:m_act], mu_hat[:m_act], np.inf)
                    cand_score = np.min(masked_mu, axis=1)
                top_idx = np.argpartition(cand_score, q - 1)[:q]
                verify_cands = act_cands_view[top_idx].copy()

        last_m_act = m_act
        last_all_exact_verified = all_exact_verified

        if needs_f64_ref:
            best_slot, best_cand, best_delta, d_winner = _batched_swap_deltas_f64(
                provider, medoids, verify_cands, n1, d1, d2, w, removal_losses, tie_tol=tie_tol
            )
        else:
            best_slot, best_cand, best_delta, d_winner = provider.batched_swap_deltas(
                medoids, verify_cands, n1, d1, d2, w, removal_losses, tie_tol=tie_tol
            )

        if best_slot < 0 or not (best_delta < thresh):
            if all_exact_verified:
                converged = True
            break

        m_out = int(medoids[best_slot])
        medoids[best_slot] = best_cand
        is_medoid[m_out] = False
        is_medoid[best_cand] = True
        if needs_f64_ref:
            _refresh_nearest_two_f64(provider, medoids, best_slot, best_cand, n1, n2, d1, d2)
        else:
            _refresh_nearest_two_fast(provider, medoids, best_slot, d_winner, n1, n2, d1, d2)
        n_iter += 1

    # Theorem 15 Part 2: Bounded adaptive continuation for near-tie imbalanced manifolds
    i_max = min(32, max_it + 2 * k)
    if adaptive_continuation and (not converged) and k >= 2 and max_it >= 1 and n_iter < i_max:
        td = float(np.dot(w, d1))
        if td > 0.0:
            cluster_tds = np.bincount(
                n1, weights=w * np.maximum(d1, 0.0), minlength=k
            ).astype(np.float64, copy=False)
            cluster_w = np.bincount(n1, weights=w, minlength=k).astype(np.float64, copy=False)
            pos_cl = cluster_w > 0.0
            if np.count_nonzero(pos_cl) > 1:
                imbalance = float(
                    np.max(cluster_tds[pos_cl]) / max(float(np.min(cluster_tds[pos_cl])), 1e-12)
                )
            else:
                imbalance = 1.0
            should_continue = (n_iter == max_it) or (
                (not last_all_exact_verified) and (last_m_act > q_cap) and (imbalance > 1.5)
            )
            if should_continue:
                cont_iter = 0
                use_nb_cont = _has_numba()
                while n_iter < i_max:
                    td = float(np.dot(w, d1))
                    if td <= 0.0:
                        converged = True
                        break
                    non_medoids = np.where(~is_medoid)[0].astype(np.int64, copy=False)
                    num_non = len(non_medoids)
                    if num_non == 0:
                        converged = True
                        break

                    basel_s += 1
                    eps_cont = 1e-4
                    cont_thresh = -max(tol_f * max(1.0, td), eps_cont * td)
                    tie_tol = (min(1e-12, 0.01 * tol_f) if tol_f > 0.0 else 1e-14) * max(1.0, td)
                    removal_losses = _compute_removal_losses(n1, d1, d2, w, k)
                    cluster_tds = np.bincount(
                        n1, weights=w * np.maximum(d1, 0.0), minlength=k
                    ).astype(np.float64, copy=False)

                    pool, pool_is_full = _build_continuation_pool(
                        provider=provider,
                        medoids=medoids,
                        n1=n1,
                        n2=n2,
                        d1=d1,
                        w=w,
                        cluster_tds=cluster_tds,
                        is_medoid=is_medoid,
                        non_medoids=non_medoids,
                        q_cap=q_cap,
                        k=k,
                        cont_iter=cont_iter,
                    )

                    if allow_metric_prune and len(pool) > 0:
                        m_pool = len(pool)
                        pool_virt = np.empty((m_pool, k), dtype=bool)
                        pool_keep = np.empty(m_pool, dtype=bool)
                        _run_t0_metric_preprune(
                            provider=provider,
                            medoids=medoids,
                            n1=n1,
                            n2=n2,
                            d1=d1,
                            d2=d2,
                            w=w,
                            removal_losses=removal_losses,
                            act_cands=pool,
                            m_act=m_pool,
                            p_exp=p_exp,
                            thresh=cont_thresh,
                            act_virt=pool_virt,
                            keep=pool_keep,
                            use_nb=use_nb_cont,
                            _already_f64=needs_f64_ref,
                        )
                        pool_eval = pool[pool_keep]
                        if len(pool_eval) == 0:
                            if pool_is_full and cont_thresh >= -tol_f * max(1.0, td):
                                converged = True
                            break
                    else:
                        pool_eval = pool

                    if needs_f64_ref:
                        best_slot, best_cand, best_delta, d_winner = _batched_swap_deltas_f64(
                            provider,
                            medoids,
                            pool_eval,
                            n1,
                            d1,
                            d2,
                            w,
                            removal_losses,
                            tie_tol=tie_tol,
                        )
                    else:
                        best_slot, best_cand, best_delta, d_winner = provider.batched_swap_deltas(
                            medoids, pool_eval, n1, d1, d2, w, removal_losses, tie_tol=tie_tol
                        )
                    if best_slot < 0 or not (best_delta < cont_thresh):
                        if pool_is_full and (best_slot < 0 or best_delta >= -tol_f * max(1.0, td)):
                            converged = True
                        break

                    m_out = int(medoids[best_slot])
                    medoids[best_slot] = best_cand
                    is_medoid[m_out] = False
                    is_medoid[best_cand] = True
                    if needs_f64_ref:
                        _refresh_nearest_two_f64(
                            provider, medoids, best_slot, best_cand, n1, n2, d1, d2
                        )
                    else:
                        _refresh_nearest_two_fast(
                            provider, medoids, best_slot, d_winner, n1, n2, d1, d2
                        )
                    n_iter += 1
                    cont_iter += 1

    return _finalize_bandit_result(
        provider, medoids, w, n_iter, regime_used, converged, needs_f64_ref=needs_f64_ref
    )


def safe_bandit_swap(
    X: np.ndarray,
    medoid_indices: np.ndarray,
    metric: str = "euclidean",
    delta: float = 1e-3,
    max_iters: int = 3,
    tie_budget: int = 500,
    rng: Optional[Union[int, np.random.Generator]] = None,
    weights: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    tol: float = 1e-9,
    top_q: int = 64,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    eb_tol: float = 0.0,
    adaptive_continuation: bool = False,
) -> MedoidResult:
    """CV-Bandit++ swap refiner with non-positive control variates, d2-HT sampling, and anytime EB CIs."""
    provider, _, n = _build_bandit_provider(X, metric=metric, device=device, is_metric=is_metric)
    w = _resolve_weights(weights, sample_weight, n)
    rng_gen = _resolve_rng(rng, random_state)
    return _safe_bandit_swap_with_provider(
        provider=provider,
        medoid_indices=medoid_indices,
        w=w,
        delta=delta,
        max_iters=max_iters,
        tie_budget=tie_budget,
        rng_gen=rng_gen,
        tol=tol,
        top_q=top_q,
        regime_used="regime2_safe_bandit",
        eb_tol=eb_tol,
        is_metric=is_metric,
        adaptive_continuation=adaptive_continuation,
    )


def cv_bandit_swap(
    X: np.ndarray,
    medoid_indices: np.ndarray,
    metric: str = "euclidean",
    delta: float = 1e-3,
    max_iters: int = 3,
    tie_budget: int = 500,
    rng: Optional[Union[int, np.random.Generator]] = None,
    weights: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
    tol: float = 1e-9,
    top_q: int = 64,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    eb_tol: float = 0.0,
    adaptive_continuation: bool = False,
) -> MedoidResult:
    """CV-Bandit++ swap refiner (Theorems 4-5) with non-positive CV, d2-HT mixture, and anytime CS."""
    provider, _, n = _build_bandit_provider(X, metric=metric, device=device, is_metric=is_metric)
    w = _resolve_weights(weights, sample_weight, n)
    rng_gen = _resolve_rng(rng, random_state)
    return _safe_bandit_swap_with_provider(
        provider=provider,
        medoid_indices=medoid_indices,
        w=w,
        delta=delta,
        max_iters=max_iters,
        tie_budget=tie_budget,
        rng_gen=rng_gen,
        tol=tol,
        top_q=top_q,
        regime_used="regime2_cv_bandit",
        eb_tol=eb_tol,
        is_metric=is_metric,
        adaptive_continuation=adaptive_continuation,
    )


def _bandit_1medoid_with_provider(
    provider: Union[_PrecomputedProvider, _TiledFeatureProvider],
    w: np.ndarray,
    rng_gen: np.random.Generator,
    batch_size: int,
    delta: float,
    tie_budget: int,
) -> tuple[int, np.ndarray]:
    """Sublinear Bandit BUILD step 0 (1-medoid) returning `(m0, d_to_m0)`."""
    n = provider.n
    if n <= 4096:
        costs = provider.one_medoid_costs(w)
        m0 = int(np.argmin(costs))
        d0 = provider.cols(np.array([m0], dtype=np.int64))[:, 0].copy()
        return m0, d0

    w_tot = float(np.sum(w))
    p_w = w / w_tot
    b0 = min(n, max(32, batch_size))
    max_b = min(n, max(b0, tie_budget))
    ref_idx = rng_gen.choice(n, size=b0, replace=True, p=p_w)
    alpha = np.where(w > 0.0, w / np.maximum(w_tot * p_w, 1e-300), 0.0)
    a_ref = alpha[ref_idx, None]

    cands = np.arange(n, dtype=np.int64)
    sum_c = np.zeros(n, dtype=np.float64)
    sq_c = np.zeros(n, dtype=np.float64)
    c_blk = 2048
    for c0 in range(0, n, c_blk):
        c1 = min(n, c0 + c_blk)
        D_sub = _eval_subset_fast(provider, ref_idx, cands[c0:c1])
        z = a_ref * D_sub
        sum_c[c0:c1] = np.sum(z, axis=0, dtype=np.float64)
        sq_c[c0:c1] = np.sum(z * z, axis=0, dtype=np.float64)

    t_pulls = b0
    mu_hat = sum_c / float(t_pulls)
    if t_pulls < max_b and n > 32:
        log_term = math.log(2.0 / delta) + 2.0 * math.log(max(n, 2))
        var = np.maximum(0.0, (sq_c - (sum_c * sum_c) / float(t_pulls)) / float(t_pulls - 1))
        r_est = max(float(np.max(mu_hat) - np.min(mu_hat)), 1e-12)
        ci = np.sqrt(2.0 * var * log_term / float(t_pulls)) + (7.0 * r_est * log_term) / (
            3.0 * float(t_pulls - 1)
        )
        best_ucb = float(np.min(mu_hat + ci))
        keep = (mu_hat - ci) <= best_ucb
        cands = cands[keep]
        mu_hat = mu_hat[keep]

    q = min(32, len(cands))
    top_idx = np.argpartition(mu_hat, q - 1)[:q] if q < len(cands) else np.arange(len(cands))
    verify_cands = cands[top_idx]
    cols = provider.cols(verify_cands)
    costs = w @ np.asarray(cols, dtype=np.float64)
    best_j = int(np.argmin(costs))
    m0 = int(verify_cands[best_j])
    d0 = np.asarray(cols[:, best_j], dtype=np.float64).copy()
    return m0, d0


def bandit_pam(
    X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    weights: Optional[np.ndarray] = None,
    max_iter: int = 5,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    sample_weight: Optional[np.ndarray] = None,
    rng: Optional[Union[int, np.random.Generator]] = None,
    delta: float = 1e-3,
    batch_size: int = 100,
    tie_budget: int = 500,
    device: str = "auto",
    is_metric: Optional[bool] = None,
) -> MedoidResult:
    """BanditPAM baseline: Empirical-Bernstein Bandit BUILD followed by SafeBandit++ SWAP."""
    provider, _, n = _build_bandit_provider(X, metric=metric, device=device, is_metric=is_metric)
    k_int = validate_k(k, n)
    w = _resolve_weights(weights, sample_weight, n)
    rng_gen = _resolve_rng(rng, random_state)
    delta_f = _validate_non_bool_float(delta, "delta", min_val=0.0, strict_min=True, max_val=1.0, strict_max=True)
    b_size = _validate_non_bool_int(batch_size, "batch_size", 2)
    max_it = _validate_non_bool_int(max_iter, "max_iter", 0)
    budget_int = _validate_non_bool_int(tie_budget, "tie_budget", 0)

    if k_int == n or k_int == n - 1:
        r0 = _solve_regime0(provider, k_int, w)
        assert r0 is not None
        r0.regime_used = "baseline_bandit_pam"
        return r0

    m0, d1 = _bandit_1medoid_with_provider(provider, w, rng_gen, b_size, delta_f, budget_int)
    if k_int == 1:
        return _finalize_result(provider, np.array([m0], dtype=np.int64), w, 0, "baseline_bandit_pam", True)

    medoids = [m0]
    is_medoid = np.zeros(n, dtype=bool)
    is_medoid[m0] = True
    c_blk = 4096 if n >= 8192 else 2048
    step_b0 = min(n, b_size if k_int <= 50 else max(32, min(64, b_size)))
    top_verify = 32 if k_int <= 50 else 16

    for _ in range(1, k_int):
        non_meds = np.where(~is_medoid)[0].astype(np.int64, copy=False)
        if len(non_meds) == 1:
            nxt = int(non_meds[0])
            medoids.append(nxt)
            is_medoid[nxt] = True
            d_new = provider.cols(np.array([nxt], dtype=np.int64))[:, 0]
            d1 = np.minimum(d1, d_new)
            continue

        td = float(np.dot(w, d1))
        if td <= 0.0:
            avail_pos = non_meds[w[non_meds] > 0.0]
            nxt = int(avail_pos[0]) if len(avail_pos) > 0 else int(non_meds[0])
            medoids.append(nxt)
            is_medoid[nxt] = True
            continue

        p, alpha, w_tot = _ht_ref_probs(w, d1, td)
        r_bound = 2.0 * (td / w_tot)
        ref_idx = rng_gen.choice(n, size=step_b0, replace=True, p=p)
        d1_ref = d1[ref_idx, None]
        a_ref = alpha[ref_idx, None]

        sum_c = np.zeros(len(non_meds), dtype=np.float64)
        sq_c = np.zeros(len(non_meds), dtype=np.float64)
        for c0 in range(0, len(non_meds), c_blk):
            c1 = min(len(non_meds), c0 + c_blk)
            D_sub = _eval_subset_fast(provider, ref_idx, non_meds[c0:c1])
            z = a_ref * np.minimum(0.0, D_sub - d1_ref)
            sum_c[c0:c1] = np.sum(z, axis=0, dtype=np.float64)
            sq_c[c0:c1] = np.sum(z * z, axis=0, dtype=np.float64)

        mu_hat = sum_c / float(step_b0)
        log_term = math.log(2.0 / delta_f) + math.log(k_int) + 2.0 * math.log(max(n, 2))
        var = np.maximum(0.0, (sq_c - (sum_c * sum_c) / float(step_b0)) / float(step_b0 - 1))
        ci = np.sqrt(2.0 * var * log_term / float(step_b0)) + (7.0 * r_bound * log_term) / (
            3.0 * float(step_b0 - 1)
        )
        best_ucb = float(np.min(mu_hat + ci))
        keep = (mu_hat - ci) <= best_ucb
        surv_cands = non_meds[keep]
        surv_mu = mu_hat[keep]
        if len(surv_cands) == 0:
            surv_cands = non_meds
            surv_mu = mu_hat

        q = min(top_verify, len(surv_cands))
        top_idx = (
            np.argpartition(surv_mu, q - 1)[:q]
            if q < len(surv_cands)
            else np.arange(len(surv_cands))
        )
        verify_cands = surv_cands[top_idx]
        cols = provider.cols(verify_cands)
        gains = -simd_kernels.build_init_gains_block(cols, d1, w)
        best_j = int(np.argmin(gains))
        nxt = int(verify_cands[best_j])
        medoids.append(nxt)
        is_medoid[nxt] = True
        d1 = np.minimum(d1, np.asarray(cols[:, best_j], dtype=np.float64))

    return _safe_bandit_swap_with_provider(
        provider=provider,
        medoid_indices=np.array(medoids, dtype=np.int64),
        w=w,
        delta=delta_f,
        max_iters=max_it,
        tie_budget=budget_int,
        rng_gen=rng_gen,
        regime_used="baseline_bandit_pam",
        is_metric=is_metric,
    )


def clara(
    X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    weights: Optional[np.ndarray] = None,
    n_samples: int = 5,
    sample_size: Optional[int] = None,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    sample_weight: Optional[np.ndarray] = None,
    rng: Optional[Union[int, np.random.Generator]] = None,
    device: str = "auto",
    is_metric: Optional[bool] = None,
) -> MedoidResult:
    """CLARA baseline: solve FasterPAM on uniform subsamples and score on full X."""
    provider, X_arr, n = _build_bandit_provider(X, metric=metric, device=device, is_metric=is_metric)
    k_int = validate_k(k, n)
    w = _resolve_weights(weights, sample_weight, n)
    rng_gen = _resolve_rng(rng, random_state)
    n_samp = _validate_non_bool_int(n_samples, "n_samples", 1)

    if k_int == n or k_int == n - 1 or (k_int == 1 and n <= 4096):
        r0 = _solve_regime0(provider, k_int, w)
        assert r0 is not None
        r0.regime_used = "baseline_clara"
        return r0

    if sample_size is None:
        m_sub = min(n, max(k_int + 1, 40 + 2 * k_int))
    else:
        s_sz = _validate_non_bool_int(sample_size, "sample_size", 1)
        m_sub = min(n, max(k_int, s_sz))

    if m_sub >= n:
        res_full = faster_pam(
            X if X_arr is None else X_arr,
            k=k_int,
            metric=metric,
            init="lab",
            weights=w,
            random_state=rng_gen,
            device=device,
            is_metric=is_metric,
            matrix_free=True,
        )
        res_full.regime_used = "baseline_clara"
        return res_full

    pos_idx = np.where(w > 0.0)[0].astype(np.int64, copy=False)
    zero_idx = np.where(w <= 0.0)[0].astype(np.int64, copy=False)
    best_medoids: Optional[np.ndarray] = None
    best_td = np.inf

    for _ in range(n_samp):
        if len(pos_idx) >= m_sub:
            sub_idx = np.sort(rng_gen.choice(pos_idx, size=m_sub, replace=False).astype(np.int64, copy=False))
        else:
            fill_idx = rng_gen.choice(zero_idx, size=m_sub - len(pos_idx), replace=False).astype(
                np.int64, copy=False
            )
            sub_idx = np.sort(np.concatenate((pos_idx, fill_idx)))

        w_sub = w[sub_idx]
        if X_arr is None:
            D_sub = provider.submatrix(sub_idx)
            res_sub = faster_pam(
                D_sub,
                k=k_int,
                metric="precomputed",
                init="lab",
                weights=w_sub,
                random_state=rng_gen,
                is_metric=is_metric,
            )
        else:
            res_sub = faster_pam(
                X_arr[sub_idx],
                k=k_int,
                metric=metric,
                init="lab",
                weights=w_sub,
                random_state=rng_gen,
                device=device,
                is_metric=is_metric,
            )
        provider.evals += int(res_sub.n_distance_evals)
        cand_medoids = sub_idx[res_sub.medoid_indices]
        _, _, d1, _ = provider.nearest_two(cand_medoids)
        td_full = float(np.dot(w, d1))
        if best_medoids is None or td_full < best_td:
            best_td = td_full
            best_medoids = cand_medoids.copy()

    assert best_medoids is not None
    return _finalize_result(provider, best_medoids, w, n_samp, "baseline_clara", True)


def clarans(
    D_or_X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    weights: Optional[np.ndarray] = None,
    num_local: int = 2,
    max_neighbor: Optional[int] = None,
    random_state: Optional[Union[int, np.random.Generator]] = None,
    sample_weight: Optional[np.ndarray] = None,
    rng: Optional[Union[int, np.random.Generator]] = None,
    tol: float = 1e-9,
    device: str = "auto",
    is_metric: Optional[bool] = None,
) -> MedoidResult:
    """CLARANS baseline: randomized k-medoids local search with cached (n1, n2, d1, d2)."""
    provider, _, n = _build_bandit_provider(D_or_X, metric=metric, device=device, is_metric=is_metric)
    k_int = validate_k(k, n)
    w = _resolve_weights(weights, sample_weight, n)
    rng_gen = _resolve_rng(rng, random_state)
    n_loc = _validate_non_bool_int(num_local, "num_local", 1)
    tol_f = _validate_non_bool_float(tol, "tol", min_val=0.0, strict_min=False)

    if max_neighbor is None:
        m_max = max(250, min(500, math.ceil(0.0125 * k_int * (n - k_int))))
    else:
        m_max = _validate_non_bool_int(max_neighbor, "max_neighbor", 1)

    if k_int == n or k_int == n - 1 or (k_int == 1 and n <= 4096):
        r0 = _solve_regime0(provider, k_int, w)
        assert r0 is not None
        r0.regime_used = "baseline_clarans"
        return r0

    if k_int == 1:
        best_c = 0
        best_td = np.inf
        for _ in range(n_loc):
            cur = int(rng_gen.integers(0, n))
            cur_td = float(np.dot(w, provider.cols(np.array([cur], dtype=np.int64))[:, 0]))
            fail = 0
            swaps = 0
            while fail < m_max and swaps < 1000:
                b_p = min(64, m_max - fail, max(1, n - 1))
                cands = rng_gen.integers(0, n, size=b_p)
                cands = cands[cands != cur]
                if len(cands) == 0:
                    fail += b_p
                    continue
                cols = provider.cols(cands)
                costs = w @ np.asarray(cols, dtype=np.float64)
                thresh = -tol_f * max(1.0, cur_td)
                improved = False
                for j, c_cost in enumerate(costs):
                    if float(c_cost) - cur_td < thresh:
                        cur = int(cands[j])
                        cur_td = float(c_cost)
                        fail = 0
                        swaps += 1
                        improved = True
                        break
                    fail += 1
                if not improved and len(costs) < b_p:
                    fail += b_p - len(costs)
            if cur_td < best_td:
                best_td = cur_td
                best_c = cur
        return _finalize_result(provider, np.array([best_c], dtype=np.int64), w, n_loc, "baseline_clarans", True)

    best_medoids: Optional[np.ndarray] = None
    best_td = np.inf
    total_swaps = 0
    max_swaps = max(1000, 10 * k_int)

    for _ in range(n_loc):
        medoids = rng_gen.choice(n, size=k_int, replace=False).astype(np.int64, copy=False)
        is_medoid = np.zeros(n, dtype=bool)
        is_medoid[medoids] = True
        non_medoids = np.where(~is_medoid)[0].astype(np.int64, copy=True)
        num_non = len(non_medoids)

        n1, n2, d1, d2 = provider.nearest_two(medoids)
        td = float(np.dot(w, d1))
        removal_losses = _compute_removal_losses(n1, d1, d2, w, k_int)

        fail = 0
        swaps = 0
        while fail < m_max and swaps < max_swaps:
            b_p = min(64, m_max - fail)
            slots = rng_gen.integers(0, k_int, size=b_p)
            cand_pos = rng_gen.integers(0, num_non, size=b_p)
            cands = non_medoids[cand_pos]
            uniq_cands, inv = np.unique(cands, return_inverse=True)
            u_len = len(uniq_cands)

            d_xc = np.zeros(u_len, dtype=np.float64)
            delta_td_T = np.broadcast_to(removal_losses[None, :], (u_len, k_int)).copy()

            if isinstance(provider, _PrecomputedProvider):
                D_sub = provider.cols(uniq_cands)
                simd_kernels.accumulate_fastpam_tile(
                    D_sub, 0, uniq_cands, n1, d1, d2, w, d_xc, delta_td_T, zero_self=False
                )
            else:
                ctx = provider.ctx
                m_blk = 32768 if ctx.device == "cuda" else 4096
                for r0 in range(0, n, m_blk):
                    r1 = min(n, r0 + m_blk)
                    tile = ctx.eval_tile(r0, r1, uniq_cands, zero_self=True)
                    simd_kernels.accumulate_fastpam_tile(
                        tile, r0, uniq_cands, n1, d1, d2, w, d_xc, delta_td_T, zero_self=False
                    )
                provider.evals += n * u_len

            delta_td_T += d_xc[:, None]
            thresh = -tol_f * max(1.0, td)

            improved = False
            for p_idx in range(b_p):
                u_j = int(inv[p_idx])
                slot = int(slots[p_idx])
                delta_val = float(delta_td_T[u_j, slot])
                if delta_val < thresh:
                    m_out = int(medoids[slot])
                    best_cand = int(uniq_cands[u_j])
                    non_medoids[int(cand_pos[p_idx])] = m_out
                    medoids[slot] = best_cand
                    is_medoid[m_out] = False
                    is_medoid[best_cand] = True
                    d_winner = provider.cols(np.array([best_cand], dtype=np.int64))[:, 0]
                    _refresh_nearest_two_after_swap(provider, medoids, slot, d_winner, n1, n2, d1, d2)
                    td = float(np.dot(w, d1))
                    removal_losses = _compute_removal_losses(n1, d1, d2, w, k_int)
                    fail = 0
                    swaps += 1
                    total_swaps += 1
                    improved = True
                    break
                fail += 1
            _ = improved

        if best_medoids is None or td < best_td:
            best_td = td
            best_medoids = medoids.copy()

    assert best_medoids is not None
    return _finalize_result(provider, best_medoids, w, total_swaps, "baseline_clarans", True)


__all__ = [
    "safe_bandit_swap",
    "cv_bandit_swap",
    "bandit_pam",
    "clara",
    "clarans",
]
