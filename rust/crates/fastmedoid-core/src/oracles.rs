// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Stage B2: Certified Coreset-to-Full-Space DualBridge Lagrangian bound & S_k(lambda) escape
//! (Theorems 7 & 12), plus Regime 2 pipeline orchestration (`run_regime2_pipeline`, `regime2_cv_bandit_a3`).

use std::collections::HashSet;

use rayon::prelude::*;

use crate::bandit::{
    build_sub_provider, safe_bandit_swap_with_provider, safe_bandit_swap_with_state,
};
use crate::coreset::{
    bipartite_pam_with_provider, build_boosted_sensitivity_coreset_impl, BipartiteInit,
};
use crate::distance::DistanceProvider;
use crate::init::lab_init;
use crate::pam::{batched_faster_pam_loop, finalize_result};
use crate::rng::FastRng;
use crate::snapping::snap_clusters_to_medoids_with_provider;
use crate::trishell::trishell_pam_core;
use crate::types::{
    AblationConfig, AssumptionClass, CVBanditOptions, DualBridgeResult, FastMedoidError,
    MedoidDiagnostics, MetricKind, PrecisionMode, RegimeConfig, SolveInput, SolveResult,
};
use crate::validation::{
    validate_dissimilarity_matrix, validate_epsilon, validate_features_f32, validate_features_f64,
    validate_k, validate_metric_certification, validate_regime_config, validate_weights,
    ValidatedFeatures,
};

fn linspace_indices(len: usize, num: usize) -> Vec<usize> {
    if num == 0 || len == 0 {
        return Vec::new();
    }
    if num == 1 || len == 1 {
        return vec![0];
    }
    (0..num)
        .map(|i| (i * (len - 1)) / (num - 1))
        .collect()
}

/// Extract deterministic `(S_k, S_k_div, S_k_wdiv)` of exact size `k` from reduced costs `c_vec`.
fn extract_sk_candidates<F>(
    c_vec: &[f64],
    k: usize,
    mut dist_fn: F,
) -> (Vec<usize>, Vec<usize>, Vec<usize>)
where
    F: FnMut(&[usize], usize) -> Vec<f64>,
{
    let m = c_vec.len();
    let neg_idx: Vec<usize> = (0..m).filter(|&j| c_vec[j] < 0.0).collect();

    if neg_idx.len() >= k {
        let mut sorted_vals = c_vec.to_vec();
        sorted_vals.select_nth_unstable_by(k - 1, |a, b| a.total_cmp(b));
        let thr = sorted_vals[k - 1];

        let mut s_k: Vec<usize> = (0..m).filter(|&j| c_vec[j] < thr).collect();
        let need = k - s_k.len();
        if need > 0 {
            for j in 0..m {
                if c_vec[j] == thr {
                    s_k.push(j);
                    if s_k.len() == k {
                        break;
                    }
                }
            }
        }

        if k <= 1 || neg_idx.len() <= k {
            return (s_k.clone(), s_k.clone(), s_k);
        }

        let max_pool = (32 * k).max(512);
        let mut neg_sorted = neg_idx.clone();
        neg_sorted.sort_by(|&a, &b| c_vec[a].total_cmp(&c_vec[b]).then_with(|| a.cmp(&b)));

        let pool: Vec<usize> = if neg_sorted.len() <= max_pool {
            neg_sorted
        } else {
            let half = max_pool / 2;
            let top_part = &neg_sorted[..half];
            let rest = &neg_sorted[half..];
            let rem = max_pool - half;
            let rem_c = rem / 2;
            let rem_i = rem - rem_c;

            let mut combined = Vec::with_capacity(max_pool);
            combined.extend_from_slice(top_part);
            for pos in linspace_indices(rest.len(), rem_c) {
                combined.push(rest[pos]);
            }
            let mut rest_by_idx = rest.to_vec();
            rest_by_idx.sort_unstable();
            for pos in linspace_indices(rest_by_idx.len(), rem_i) {
                combined.push(rest_by_idx[pos]);
            }
            combined.sort_unstable();
            combined.dedup();
            combined.sort_by(|&a, &b| c_vec[a].total_cmp(&c_vec[b]).then_with(|| a.cmp(&b)));
            combined
        };

        let pool_n = pool.len();
        if pool_n <= k {
            return (s_k.clone(), s_k.clone(), s_k);
        }

        let d0 = dist_fn(&pool, pool[0]);

        // 1) Distance farthest-first with 1e-9 tie-break preferring smaller c_vec
        let mut sel_div = Vec::with_capacity(k);
        sel_div.push(pool[0]);
        let mut used_div = vec![false; pool_n];
        used_div[0] = true;
        let mut d_min_div = d0.clone();
        for _ in 1..k {
            let mut max_d = -1.0f64;
            for i in 0..pool_n {
                if !used_div[i] && d_min_div[i] > max_d {
                    max_d = d_min_div[i];
                }
            }
            let best_pos = if max_d <= 0.0 {
                used_div.iter().position(|&u| !u).unwrap_or(0)
            } else {
                let cutoff = (1.0 - 1e-9) * max_d;
                (0..pool_n)
                    .find(|&i| !used_div[i] && d_min_div[i] >= cutoff)
                    .unwrap_or(0)
            };
            let nxt = pool[best_pos];
            sel_div.push(nxt);
            used_div[best_pos] = true;
            if sel_div.len() < k {
                let dn = dist_fn(&pool, nxt);
                for i in 0..pool_n {
                    if dn[i] < d_min_div[i] {
                        d_min_div[i] = dn[i];
                    }
                }
            }
        }

        // 2) Dual-weighted farthest-first: argmax (-c_vec[j]) * d_min[j]
        let mut sel_wdiv = Vec::with_capacity(k);
        sel_wdiv.push(pool[0]);
        let mut used_wdiv = vec![false; pool_n];
        used_wdiv[0] = true;
        let mut d_min_w = d0;
        for _ in 1..k {
            let mut best_pos = 0usize;
            let mut best_score = -1.0f64;
            let mut first = true;
            for i in 0..pool_n {
                if used_wdiv[i] {
                    continue;
                }
                let sc = (-c_vec[pool[i]]) * d_min_w[i];
                if first || sc > best_score {
                    best_score = sc;
                    best_pos = i;
                    first = false;
                }
            }
            let nxt = pool[best_pos];
            sel_wdiv.push(nxt);
            used_wdiv[best_pos] = true;
            if sel_wdiv.len() < k {
                let dn = dist_fn(&pool, nxt);
                for i in 0..pool_n {
                    if dn[i] < d_min_w[i] {
                        d_min_w[i] = dn[i];
                    }
                }
            }
        }

        return (s_k, sel_div, sel_wdiv);
    }

    // Case |S^-| < k
    let mut sel = neg_idx;
    if sel.is_empty() {
        let mut argmin_c = 0usize;
        let mut min_c = c_vec[0];
        for (j, &cv) in c_vec.iter().enumerate().skip(1) {
            if cv < min_c {
                min_c = cv;
                argmin_c = j;
            }
        }
        sel.push(argmin_c);
    }
    if sel.len() >= k {
        sel.truncate(k);
        return (sel.clone(), sel.clone(), sel);
    }

    let mut used_global = vec![false; m];
    for &s in &sel {
        used_global[s] = true;
    }
    let avail: Vec<usize> = (0..m).filter(|&i| !used_global[i]).collect();
    let cap = (8 * k).max(512);
    let fill_pool: Vec<usize> = if avail.len() > cap {
        linspace_indices(avail.len(), cap)
            .into_iter()
            .map(|p| avail[p])
            .collect()
    } else {
        avail
    };

    let fp_len = fill_pool.len();
    let mut d_min = vec![f64::INFINITY; fp_len];
    for &s in &sel {
        let ds = dist_fn(&fill_pool, s);
        for i in 0..fp_len {
            if ds[i] < d_min[i] {
                d_min[i] = ds[i];
            }
        }
    }
    let mut used_fill = vec![false; fp_len];
    while sel.len() < k {
        let mut best_pos = 0usize;
        let mut best_d = -1.0f64;
        let mut first = true;
        for i in 0..fp_len {
            if used_fill[i] {
                continue;
            }
            if first || d_min[i] > best_d {
                best_d = d_min[i];
                best_pos = i;
                first = false;
            }
        }
        let nxt = fill_pool[best_pos];
        sel.push(nxt);
        used_fill[best_pos] = true;
        if sel.len() < k {
            let dn = dist_fn(&fill_pool, nxt);
            for i in 0..fp_len {
                if dn[i] < d_min[i] {
                    d_min[i] = dn[i];
                }
            }
        }
    }
    (sel.clone(), sel.clone(), sel)
}

fn validate_unique_idx(arr: &[usize], n: usize, name: &str, min_len: usize) -> Result<(), FastMedoidError> {
    if arr.len() < min_len {
        return Err(FastMedoidError::InvalidParameter(format!(
            "{name} must contain at least {min_len} unique indices in [0, {n})"
        )));
    }
    let mut seen = vec![false; n];
    for &idx in arr {
        if idx >= n || seen[idx] {
            return Err(FastMedoidError::InvalidParameter(format!(
                "{name} must contain unique indices in [0, {n})"
            )));
        }
        seen[idx] = true;
    }
    Ok(())
}

fn bipartite_lagrangian_column_costs_f64_fallback(
    provider: &DistanceProvider,
    w_idx: &[usize],
    w_core: &[f64],
    lam: &[f64],
) -> Vec<f64> {
    let n = provider.n;
    let m = w_idx.len();
    let mut c_vec = vec![0.0f64; n];
    if m == 0 || n == 0 {
        return c_vec;
    }
    let r_blk = 1024usize;
    let c_blk = 256usize;
    for r0 in (0..m).step_by(r_blk) {
        let r1 = (r0 + r_blk).min(m);
        let rows = &w_idx[r0..r1];
        let m_len = r1 - r0;
        for c0 in (0..n).step_by(c_blk) {
            let c1 = (c0 + c_blk).min(n);
            let cols: Vec<usize> = (c0..c1).collect();
            let b_len = cols.len();
            let tile = provider.row_subset_cols_f64(rows, &cols);
            c_vec[c0..c1]
                .par_iter_mut()
                .enumerate()
                .for_each(|(cj, dst)| {
                    let mut acc = 0.0f64;
                    for ri in 0..m_len {
                        let v = w_core[r0 + ri] * tile[ri * b_len + cj] - lam[r0 + ri];
                        if v < 0.0 {
                            acc += v;
                        }
                    }
                    *dst += acc;
                });
        }
    }
    c_vec
}

/// Provider-reusing Stage B2 `dual_bridge_escape_and_bound` (Theorems 7 & 12).
#[allow(clippy::too_many_arguments)]
pub fn dual_bridge_escape_and_bound_with_provider(
    provider: &DistanceProvider,
    coreset_indices: &[usize],
    coreset_weights: &[f64],
    full_weights: &[f64],
    medoids_init: &[usize],
    r_w: f64,
    epsilon_eff: f64,
    delta: f64,
    max_iter: usize,
    upgrade_to_full_x: bool,
    is_metric: Option<bool>,
    tol: f64,
    is_certified_coreset: bool,
) -> Result<DualBridgeResult, FastMedoidError> {
    if max_iter == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "max_iter must be >= 1".to_string(),
        ));
    }
    if !r_w.is_finite() || r_w <= 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "r_w must be positive and finite, got {r_w}"
        )));
    }
    if !epsilon_eff.is_finite() || epsilon_eff < 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "epsilon_eff must be finite and >= 0, got {epsilon_eff}"
        )));
    }
    if !delta.is_finite() || delta <= 0.0 || delta >= 1.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "delta must satisfy 0 < delta < 1, got {delta}"
        )));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "tol must be finite and >= 0, got {tol}"
        )));
    }

    let n = provider.n;
    validate_unique_idx(coreset_indices, n, "coreset_indices", 1)?;
    let m = coreset_indices.len();
    let k = medoids_init.len();
    validate_k(k, n)?;
    if m < k {
        return Err(FastMedoidError::InvalidParameter(format!(
            "coreset size m={m} must be >= k={k}"
        )));
    }
    validate_unique_idx(medoids_init, n, "medoids_init", k)?;
    let w_core = validate_weights(Some(coreset_weights), m)?;
    let w_full = validate_weights(Some(full_weights), n)?;

    let (certified, _) = if provider.is_precomputed {
        (provider.certified, provider.assumption_class)
    } else {
        validate_metric_certification(provider.metric, is_metric, None, n, false)?
    };
    if provider.is_precomputed && !certified && m < n {
        return Err(FastMedoidError::InvalidParameter(
            "Coreset-based DualBridge bound requires certified A1/A2 space when m < n".to_string(),
        ));
    }

    let p_exp: u8 = if matches!(provider.metric, MetricKind::SqEuclidean | MetricKind::Cosine) {
        2
    } else {
        1
    };
    let evals_before = provider.evals();

    let (_, _, d1_full_init, _) = provider.nearest_two_f64(medoids_init);
    let td_init_x: f64 = w_full
        .iter()
        .zip(d1_full_init.iter())
        .map(|(&wf, &df)| wf * df)
        .sum();
    let d1_w_init: Vec<f64> = coreset_indices.iter().map(|&idx| d1_full_init[idx]).collect();
    let td_init_w: f64 = w_core
        .iter()
        .zip(d1_w_init.iter())
        .map(|(&wc, &dw)| wc * dw)
        .sum();

    let mut lam: Vec<f64> = w_core
        .iter()
        .zip(d1_w_init.iter())
        .map(|(&wc, &dw)| 0.5 * wc * dw)
        .collect();

    let mut in_w = vec![false; n];
    for &idx in coreset_indices {
        in_w[idx] = true;
    }
    let init_in_w = medoids_init.iter().all(|&m_i| in_w[m_i]);
    let mut cur_ub_w = if init_in_w { td_init_w } else { f64::INFINITY };

    let cpu_l2_f32 = matches!(provider.metric, MetricKind::Euclidean | MetricKind::SqEuclidean)
        && ((provider.is_materialized() && provider.needs_f64_finalization)
            || provider
                .l2_gemm_ctx()
                .is_some_and(|c| c.use_f32 && !c.fallback_to_simd_f64));
    let cpu_cos_f32 = provider.metric == MetricKind::Cosine
        && !provider.is_materialized()
        && provider
            .cosine
            .as_ref()
            .is_some_and(|p| !p.u32_data.is_empty());
    let gpu_f32 = provider.gpu_accel().is_some_and(|g| g.uses_f32_gemm());
    let f32_gemm_active = m < n && (cpu_l2_f32 || cpu_cos_f32 || gpu_f32);

    let (repair_ok, eta_rel) = if f32_gemm_active {
        let d_feat = provider.d;
        let gpu_repair_ok = provider.gpu_accel().is_none_or(|g| {
            !g.uses_f32_gemm() || !matches!(g.precision_mode(), PrecisionMode::F32Uncentered)
        });
        let cpu_repair_ok = match provider.metric {
            MetricKind::Cosine => {
                !cpu_cos_f32 || provider.cosine.as_ref().is_some_and(|c| c.repair_enabled)
            }
            MetricKind::Euclidean | MetricKind::SqEuclidean => {
                if let Some(ctx) = provider.l2_gemm_ctx() {
                    ctx.repair_enabled && d_feat <= 5000
                } else {
                    // Materialized with needs_f64_finalization == true implies repair_enabled == true
                    d_feat <= 5000
                }
            }
            _ => true,
        };
        let u32_eps = 2.0f64.powi(-24);
        let eta = match provider.metric {
            MetricKind::Euclidean | MetricKind::SqEuclidean => {
                let theta_cancel = (0.25f64)
                    .min((0.05f64).max(((2 * d_feat + 8) as f64) * u32_eps / 1e-4));
                let eta_num = ((2 * d_feat + 8) as f64) * u32_eps
                    + if d_feat > 4000 {
                        2.0 * (d_feat as f64).powi(2) * 2.0f64.powi(-48)
                    } else {
                        0.0
                    };
                let e = eta_num / theta_cancel;
                let base = e / (1.0 - e).max(1e-12);
                if provider.metric == MetricKind::Euclidean {
                    base + 1e-7
                } else {
                    base
                }
            }
            MetricKind::Cosine => {
                let raw = 1e3 * ((d_feat + 3) as f64) * u32_eps;
                raw / (1.0 - raw).max(1e-12)
            }
            _ => 0.0,
        };
        let rep = gpu_repair_ok && cpu_repair_ok && eta.is_finite() && eta < 0.5;
        (rep, eta)
    } else {
        (true, 0.0)
    };
    let force_f64_dual = m == n || (f32_gemm_active && (!repair_ok || epsilon_eff <= eta_rel));

    let use_mat_w = provider.is_precomputed || m <= 2048;
    let d_w_opt: Option<Vec<f64>> = if use_mat_w {
        // Use row_subset_cols only when m < n, Higham repair is active, and epsilon_eff > eta_rel;
        // otherwise force strict f64 so Theorem 7 weak duality holds without f32 overshoot.
        Some(if force_f64_dual {
            provider.row_subset_cols_f64(coreset_indices, coreset_indices)
        } else {
            provider.row_subset_cols(coreset_indices, coreset_indices)
        })
    } else {
        None
    };

    let mut best_lb_w = f64::NEG_INFINITY;
    let mut best_lam = lam.clone();
    let mut theta = 2.0f64;
    let mut no_improve = 0usize;
    let mut stall_steps = 0usize;
    let t_min = max_iter.min((((0.25 * (max_iter as f64)).ceil()) as usize).max(10));
    let mut best_td_sk_w = f64::INFINITY;
    let mut best_td_div_w = f64::INFINITY;
    let mut best_td_wdiv_w = f64::INFINITY;
    let mut best_m_w: Option<Vec<usize>> = None;
    let mut best_m_div_w: Option<Vec<usize>> = None;
    let mut best_m_wdiv_w: Option<Vec<usize>> = None;

    let mut c_vec = vec![0.0f64; m];
    let mut g = vec![0.0f64; m];

    for t_iter in 0..max_iter {
        let (s_k_loc, s_k_div_loc, s_k_wdiv_loc, l_val, td_sk_w, td_sk_div_w, td_sk_wdiv_w) =
            if let Some(d_w) = d_w_opt.as_ref() {
                if m >= 256 {
                    c_vec.par_chunks_mut(64).enumerate().for_each(|(blk, c_chunk)| {
                        let j0 = blk * 64;
                        let b_len = c_chunk.len();
                        c_chunk.fill(0.0);
                        for i in 0..m {
                            let wi = w_core[i];
                            let li = lam[i];
                            let row_sl = &d_w[i * m + j0..i * m + j0 + b_len];
                            for cj in 0..b_len {
                                let v = wi * row_sl[cj] - li;
                                if v < 0.0 {
                                    c_chunk[cj] += v;
                                }
                            }
                        }
                    });
                } else {
                    c_vec.fill(0.0);
                    for i in 0..m {
                        let wi = w_core[i];
                        let li = lam[i];
                        let row = &d_w[i * m..(i + 1) * m];
                        for j in 0..m {
                            let v = wi * row[j] - li;
                            if v < 0.0 {
                                c_vec[j] += v;
                            }
                        }
                    }
                }
                let (sk, sk_div, sk_wdiv) = extract_sk_candidates(&c_vec, k, |rows_loc, col_loc| {
                    rows_loc
                        .iter()
                        .map(|&r| d_w[r * m + col_loc])
                        .collect()
                });
                let l_val: f64 = lam.iter().copied().sum::<f64>()
                    + sk.iter().map(|&j| c_vec[j]).sum::<f64>();
                if m >= 256 {
                    g.par_iter_mut().enumerate().for_each(|(i, gi)| {
                        let wi = w_core[i];
                        let li = lam[i];
                        let row = &d_w[i * m..(i + 1) * m];
                        let mut cnt = 0usize;
                        for &j in &sk {
                            if wi * row[j] - li < 0.0 {
                                cnt += 1;
                            }
                        }
                        *gi = 1.0 - (cnt as f64);
                    });
                } else {
                    for i in 0..m {
                        let wi = w_core[i];
                        let li = lam[i];
                        let row = &d_w[i * m..(i + 1) * m];
                        let mut cnt = 0usize;
                        for &j in &sk {
                            if wi * row[j] - li < 0.0 {
                                cnt += 1;
                            }
                        }
                        g[i] = 1.0 - (cnt as f64);
                    }
                }
                let eval_td_loc = |cols_loc: &[usize]| -> f64 {
                    let mut sum = 0.0f64;
                    for i in 0..m {
                        let wi = w_core[i];
                        if wi == 0.0 {
                            continue;
                        }
                        let row = &d_w[i * m..(i + 1) * m];
                        let mut mn = f64::INFINITY;
                        for &c in cols_loc {
                            let dv = row[c];
                            if dv < mn {
                                mn = dv;
                            }
                        }
                        sum += wi * mn;
                    }
                    sum
                };
                let td1 = eval_td_loc(&sk);
                let td2 = if sk_div == sk { td1 } else { eval_td_loc(&sk_div) };
                let td3 = if sk_wdiv == sk {
                    td1
                } else if sk_wdiv == sk_div {
                    td2
                } else {
                    eval_td_loc(&sk_wdiv)
                };
                (sk, sk_div, sk_wdiv, l_val, td1, td2, td3)
            } else {
                // Large m > 2048 tiled W x W evaluation
                let r_blk = 1024usize;
                let c_blk = 256usize;
                c_vec.fill(0.0);
                for r0 in (0..m).step_by(r_blk) {
                    let r1 = (r0 + r_blk).min(m);
                    let rows = &coreset_indices[r0..r1];
                    let r_len = r1 - r0;
                    for c0 in (0..m).step_by(c_blk) {
                        let c1 = (c0 + c_blk).min(m);
                        let cols = &coreset_indices[c0..c1];
                        let tile = if force_f64_dual {
                            provider.row_subset_cols_f64(rows, cols)
                        } else {
                            provider.row_subset_cols(rows, cols)
                        };
                        let b_len = cols.len();
                        if r_len >= 256 && b_len >= 64 {
                            c_vec[c0..c1]
                                .par_chunks_mut(64)
                                .enumerate()
                                .for_each(|(blk, c_chunk)| {
                                    let cj0 = blk * 64;
                                    let ch_len = c_chunk.len();
                                    for ri in 0..r_len {
                                        let wi = w_core[r0 + ri];
                                        let li = lam[r0 + ri];
                                        let row_t = &tile[ri * b_len + cj0..ri * b_len + cj0 + ch_len];
                                        for cj in 0..ch_len {
                                            let v = wi * row_t[cj] - li;
                                            if v < 0.0 {
                                                c_chunk[cj] += v;
                                            }
                                        }
                                    }
                                });
                        } else {
                            for ri in 0..r_len {
                                let wi = w_core[r0 + ri];
                                let li = lam[r0 + ri];
                                let row_t = &tile[ri * b_len..(ri + 1) * b_len];
                                for cj in 0..b_len {
                                    let v = wi * row_t[cj] - li;
                                    if v < 0.0 {
                                        c_vec[c0 + cj] += v;
                                    }
                                }
                            }
                        }
                    }
                }
                let (sk, sk_div, sk_wdiv) = extract_sk_candidates(&c_vec, k, |rows_loc, col_loc| {
                    let cg = coreset_indices[col_loc];
                    rows_loc
                        .iter()
                        .map(|&r| provider.pair_raw_f64(coreset_indices[r], cg))
                        .collect()
                });
                let l_val: f64 = lam.iter().copied().sum::<f64>()
                    + sk.iter().map(|&j| c_vec[j]).sum::<f64>();
                let sk_glob: Vec<usize> = sk.iter().map(|&j| coreset_indices[j]).collect();
                let sk_div_glob: Vec<usize> = sk_div.iter().map(|&j| coreset_indices[j]).collect();
                let sk_wdiv_glob: Vec<usize> = sk_wdiv.iter().map(|&j| coreset_indices[j]).collect();

                g.fill(1.0);
                let mut td1 = 0.0f64;
                for r0 in (0..m).step_by(2048) {
                    let r1 = (r0 + 2048).min(m);
                    let r_len = r1 - r0;
                    let tile = if force_f64_dual {
                        provider.row_subset_cols_f64(&coreset_indices[r0..r1], &sk_glob)
                    } else {
                        provider.row_subset_cols(&coreset_indices[r0..r1], &sk_glob)
                    };
                    if r_len >= 256 {
                        td1 += g[r0..r1]
                            .par_iter_mut()
                            .enumerate()
                            .map(|(ri, gi)| {
                                let wi = w_core[r0 + ri];
                                let li = lam[r0 + ri];
                                let row_t = &tile[ri * k..(ri + 1) * k];
                                let mut mn = f64::INFINITY;
                                let mut cnt = 0usize;
                                for &dv in row_t {
                                    if wi * dv < li {
                                        cnt += 1;
                                    }
                                    if dv < mn {
                                        mn = dv;
                                    }
                                }
                                *gi = 1.0 - (cnt as f64);
                                wi * mn
                            })
                            .sum::<f64>();
                    } else {
                        for ri in 0..r_len {
                            let wi = w_core[r0 + ri];
                            let li = lam[r0 + ri];
                            let row_t = &tile[ri * k..(ri + 1) * k];
                            let mut mn = f64::INFINITY;
                            let mut cnt = 0usize;
                            for &dv in row_t {
                                if wi * dv < li {
                                    cnt += 1;
                                }
                                if dv < mn {
                                    mn = dv;
                                }
                            }
                            g[r0 + ri] -= cnt as f64;
                            td1 += wi * mn;
                        }
                    }
                }
                let eval_tiled_w = |cols_glob: &[usize]| -> f64 {
                    let mut sum = 0.0f64;
                    for r0 in (0..m).step_by(2048) {
                        let r1 = (r0 + 2048).min(m);
                        let tile = if force_f64_dual {
                            provider.row_subset_cols_f64(&coreset_indices[r0..r1], cols_glob)
                        } else {
                            provider.row_subset_cols(&coreset_indices[r0..r1], cols_glob)
                        };
                        for ri in 0..(r1 - r0) {
                            let wi = w_core[r0 + ri];
                            if wi == 0.0 {
                                continue;
                            }
                            let row_t = &tile[ri * k..(ri + 1) * k];
                            let mut mn = f64::INFINITY;
                            for &dv in row_t {
                                if dv < mn {
                                    mn = dv;
                                }
                            }
                            sum += wi * mn;
                        }
                    }
                    sum
                };
                let td2 = if sk_div == sk { td1 } else { eval_tiled_w(&sk_div_glob) };
                let td3 = if sk_wdiv == sk {
                    td1
                } else if sk_wdiv == sk_div {
                    td2
                } else {
                    eval_tiled_w(&sk_wdiv_glob)
                };
                (sk, sk_div, sk_wdiv, l_val, td1, td2, td3)
            };

        if td_sk_w < best_td_sk_w {
            best_td_sk_w = td_sk_w;
            best_m_w = Some(s_k_loc.iter().map(|&j| coreset_indices[j]).collect());
        }
        if td_sk_div_w < best_td_div_w {
            best_td_div_w = td_sk_div_w;
            best_m_div_w = Some(s_k_div_loc.iter().map(|&j| coreset_indices[j]).collect());
        }
        if td_sk_wdiv_w < best_td_wdiv_w {
            best_td_wdiv_w = td_sk_wdiv_w;
            best_m_wdiv_w = Some(s_k_wdiv_loc.iter().map(|&j| coreset_indices[j]).collect());
        }

        let step_ub = td_sk_w.min(td_sk_div_w).min(td_sk_wdiv_w);
        let primal_improved = step_ub < cur_ub_w;
        if primal_improved {
            cur_ub_w = step_ub;
        }

        let ref_scale = if cur_ub_w.is_finite() { cur_ub_w.abs() } else { 1.0 };
        let dual_sig_improved = l_val > best_lb_w + 1e-4 * ref_scale.max(1.0);

        if l_val > best_lb_w + 1e-12 * ref_scale.max(1.0) {
            best_lb_w = l_val;
            best_lam.copy_from_slice(&lam);
            no_improve = 0;
        } else {
            no_improve += 1;
            if no_improve >= 8 {
                theta *= 0.5;
                no_improve = 0;
            }
        }

        if dual_sig_improved || primal_improved {
            stall_steps = 0;
        } else {
            stall_steps += 1;
        }

        if cur_ub_w.is_finite() && best_lb_w >= cur_ub_w - 1e-9 * cur_ub_w.max(1.0) {
            break;
        }
        if (t_iter + 1) >= t_min && stall_steps >= 12 && theta <= 1.0 {
            break;
        }

        let g_norm2: f64 = g.iter().map(|&v| v * v).sum();
        if g_norm2 <= 0.0 || theta < 1e-6 {
            break;
        }

        let gap = (cur_ub_w - l_val).max(0.0);
        let alpha = theta * gap / g_norm2;
        for i in 0..m {
            lam[i] += alpha * g[i];
        }
    }

    let mut proposals: Vec<Vec<usize>> = Vec::new();
    if let Some(mw) = best_m_w {
        proposals.push(mw);
    }
    if let Some(md) = best_m_div_w {
        proposals.push(md);
    }
    if let Some(mwd) = best_m_wdiv_w {
        proposals.push(mwd);
    }

    let best_lb_w_scaled = if f32_gemm_active && !force_f64_dual {
        best_lb_w / (1.0 + eta_rel)
    } else {
        best_lb_w
    };
    let pow2_p = (1u32 << p_exp) as f64;
    let lb_w = (r_w * best_lb_w_scaled).max(0.0) / (pow2_p * (1.0 + epsilon_eff));

    let (best_l_x, dual_lb, cert_pool) = if m == n {
        let l_x_val = best_lb_w_scaled;
        let is_exact_full_x = coreset_indices.iter().zip(w_core.iter()).all(|(&idx, &wc)| {
            (wc - w_full[idx]).abs() <= 1e-12 * w_full[idx].abs().max(1.0)
        });
        let lb = if is_exact_full_x {
            l_x_val.max(0.0)
        } else {
            (r_w * l_x_val).max(0.0) / (1.0 + epsilon_eff)
        };
        (Some(l_x_val), lb, "X".to_string())
    } else if upgrade_to_full_x {
        let c_x = if force_f64_dual {
            bipartite_lagrangian_column_costs_f64_fallback(
                provider,
                coreset_indices,
                &w_core,
                &best_lam,
            )
        } else {
            provider.bipartite_lagrangian_column_costs(coreset_indices, &w_core, &best_lam)
        };
        let (s_k_x, s_k_x_div, s_k_x_wdiv) = extract_sk_candidates(&c_x, k, |rows_g, col_g| {
            rows_g
                .iter()
                .map(|&r| provider.pair_raw_f64(r, col_g))
                .collect()
        });
        let raw_l_x: f64 = best_lam.iter().copied().sum::<f64>()
            + s_k_x.iter().map(|&j| c_x[j]).sum::<f64>();
        let l_x_val = if f32_gemm_active && !force_f64_dual {
            raw_l_x / (1.0 + eta_rel)
        } else {
            raw_l_x
        };
        let lb_x = (r_w * l_x_val).max(0.0) / (1.0 + epsilon_eff);
        let dlb = lb_x.max(lb_w);
        let cp = "X".to_string();
        proposals.push(s_k_x);
        proposals.push(s_k_x_div);
        proposals.push(s_k_x_wdiv);
        (Some(l_x_val), dlb, cp)
    } else {
        (None, lb_w, "W".to_string())
    };

    let mut cur_meds = medoids_init.to_vec();
    cur_meds.sort_unstable();
    let mut cur_td = td_init_x;
    let mut escaped = false;
    let accept_thresh = td_init_x - tol * td_init_x.max(1.0);

    let mut seen: HashSet<Vec<usize>> = HashSet::new();
    seen.insert(cur_meds.clone());
    let mut uniq_props: Vec<Vec<usize>> = Vec::new();
    for mut prop in proposals {
        prop.sort_unstable();
        if seen.insert(prop.clone()) {
            uniq_props.push(prop);
        }
    }

    let surv_props: Vec<Vec<usize>> =
        if !uniq_props.is_empty() && is_certified_coreset && (0.0..1.0).contains(&epsilon_eff) {
            let mut u_w: Vec<usize> = uniq_props.iter().flat_map(|p| p.iter().copied()).collect();
            u_w.sort_unstable();
            u_w.dedup();
            let u_len = u_w.len();
            let d_w_u = provider.row_subset_cols_f64(coreset_indices, &u_w);
            let w_screen_thr =
                ((1.0 + epsilon_eff) / (1.0 - epsilon_eff)) * td_init_w * (1.0 + 1e-12) + 1e-12;
            let mut kept = Vec::new();
            for prop_sorted in uniq_props {
                let local_cols: Vec<usize> = prop_sorted
                    .iter()
                    .map(|c| u_w.binary_search(c).unwrap())
                    .collect();
                let mut td_w_prop = 0.0f64;
                for i in 0..m {
                    let wi = w_core[i];
                    if wi == 0.0 {
                        continue;
                    }
                    let row = &d_w_u[i * u_len..(i + 1) * u_len];
                    let mut mn = f64::INFINITY;
                    for &lc in &local_cols {
                        if row[lc] < mn {
                            mn = row[lc];
                        }
                    }
                    td_w_prop += wi * mn;
                }
                if td_w_prop <= w_screen_thr {
                    kept.push(prop_sorted);
                }
            }
            kept
        } else {
            uniq_props
        };

    if !surv_props.is_empty() {
        let td_props = provider.eval_union_td(&w_full, &surv_props);
        let mut best_p_idx = 0usize;
        let mut td_best = td_props[0];
        for (pi, &val) in td_props.iter().enumerate().skip(1) {
            if val < td_best {
                td_best = val;
                best_p_idx = pi;
            }
        }
        if td_best < accept_thresh && td_best < cur_td {
            let win_meds = &surv_props[best_p_idx];
            let td_verified = if provider.needs_f64_finalization || provider.use_f32_gemm() {
                let (_, _, d1_v, _) = provider.nearest_two_f64(win_meds);
                w_full.iter().zip(d1_v.iter()).map(|(&wf, &df)| wf * df).sum()
            } else {
                td_best
            };
            if td_verified < accept_thresh && td_verified < cur_td {
                cur_td = td_verified;
                cur_meds = win_meds.clone();
                escaped = true;
            }
        }
    }

    let duality_gap = (cur_td - dual_lb).max(0.0);

    Ok(DualBridgeResult {
        medoid_indices: cur_meds,
        total_deviation: cur_td,
        dual_lower_bound: dual_lb,
        duality_gap,
        effective_epsilon: epsilon_eff,
        rescaling_factor_rw: r_w,
        certificate_delta: delta,
        certificate_pool: cert_pool,
        escaped,
        l_w: best_lb_w_scaled,
        l_x: best_l_x,
        n_distance_evals: provider.evals().saturating_sub(evals_before),
    })
}

/// Certified Coreset-to-Full-Space Lagrangian bound and `S_k(lambda)` escape (Theorem 7).
#[allow(clippy::too_many_arguments)]
pub fn dual_bridge_escape_and_bound(
    input: SolveInput<'_>,
    coreset_indices: &[usize],
    coreset_weights: &[f64],
    full_weights: &[f64],
    medoids_init: &[usize],
    metric: MetricKind,
    r_w: f64,
    epsilon_eff: f64,
    delta: f64,
    max_iter: usize,
    upgrade_to_full_x: bool,
    is_metric: Option<bool>,
    tol: f64,
    is_certified_coreset: bool,
    precision_mode: PrecisionMode,
) -> Result<DualBridgeResult, FastMedoidError> {
    let provider = match input {
        SolveInput::PrecomputedF64 { data, n } => {
            if metric != MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "PrecomputedF64 input requires metric='precomputed'".to_string(),
                ));
            }
            let d_mat = validate_dissimilarity_matrix(data, n)?;
            let (cert, ac) =
                validate_metric_certification(metric, is_metric, Some(&d_mat), n, true)?;
            DistanceProvider::from_precomputed(&d_mat, n, cert, ac)
        }
        SolveInput::FeaturesF64 { data, n, d } => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f64(data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            let feat = ValidatedFeatures::F64 {
                data: data.to_vec(),
                n,
                d,
            };
            DistanceProvider::from_features_owned(
                feat,
                metric,
                cert,
                ac,
                n > 1024 || matches!(precision_mode, PrecisionMode::F32Uncentered),
                precision_mode,
                false,
                0.4,
            )
        }
        SolveInput::FeaturesF32 { data, n, d } => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f32(data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            let feat = ValidatedFeatures::F32 {
                data: data.to_vec(),
                n,
                d,
            };
            DistanceProvider::from_features_owned(
                feat,
                metric,
                cert,
                ac,
                n > 1024 || matches!(precision_mode, PrecisionMode::F32Uncentered),
                precision_mode,
                false,
                0.4,
            )
        }
    };

    dual_bridge_escape_and_bound_with_provider(
        &provider,
        coreset_indices,
        coreset_weights,
        full_weights,
        medoids_init,
        r_w,
        epsilon_eff,
        delta,
        max_iter,
        upgrade_to_full_x,
        is_metric,
        tol,
        is_certified_coreset,
    )
}

fn build_feature_provider(
    input: SolveInput<'_>,
    metric: MetricKind,
    is_metric: Option<bool>,
    precision_mode: PrecisionMode,
    ram_fraction: f64,
) -> Result<(DistanceProvider, bool), FastMedoidError> {
    if !metric.is_feature_metric() {
        return Err(FastMedoidError::InvalidParameter(
            "Regime 2 pipeline supports feature metrics only, not 'precomputed'".to_string(),
        ));
    }
    let (features, n) = match input {
        SolveInput::PrecomputedF64 { .. } => {
            return Err(FastMedoidError::InvalidParameter(
                "Regime 2 pipeline requires feature matrix input, not PrecomputedF64".to_string(),
            ));
        }
        SolveInput::FeaturesF64 { data, n, d } => {
            validate_features_f64(data, n, d)?;
            (
                ValidatedFeatures::F64 {
                    data: data.to_vec(),
                    n,
                    d,
                },
                n,
            )
        }
        SolveInput::FeaturesF32 { data, n, d } => {
            validate_features_f32(data, n, d)?;
            (
                ValidatedFeatures::F32 {
                    data: data.to_vec(),
                    n,
                    d,
                },
                n,
            )
        }
    };
    let input_is_f32 = features.is_f32();
    let (certified, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
    let provider = DistanceProvider::from_features_owned(
        features,
        metric,
        certified,
        ac,
        n > 1024 || matches!(precision_mode, PrecisionMode::F32Uncentered),
        precision_mode,
        false,
        ram_fraction,
    );
    Ok((provider, input_is_f32))
}

/// Strict A3 Regime 2 path (`regime2_cv_bandit_a3`): bypasses sensitivity coreset & DualBridge,
/// runs `init::lab_init` + `bandit::safe_bandit_swap_with_provider` (`adaptive_continuation = true`).
/// Produces identical non-pruning behavior for `cosine` under `is_metric = None` vs `Some(false)`.
#[allow(clippy::too_many_arguments)]
pub fn regime2_cv_bandit_a3(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    config: &RegimeConfig,
    ablation: &AblationConfig,
) -> Result<SolveResult, FastMedoidError> {
    validate_regime_config(config)?;
    let eff_cfg = ablation.to_regime_config(config);
    let (provider, _) =
        build_feature_provider(input, metric, is_metric, ablation.precision_mode, eff_cfg.ram_fraction)?;
    let n = provider.n;
    validate_k(k, n)?;
    let w = validate_weights(sample_weight, n)?;
    let mut rng = FastRng::from_optional_seed(seed);

    let m_init = lab_init(&provider, k, &w, &mut rng);
    let mut opts =
        CVBanditOptions::from_regime_config(&eff_cfg, is_metric, true, "regime2_cv_bandit_a3");
    opts.max_iters = if eff_cfg.use_cv_bandit {
        eff_cfg.bandit_max_iters.max(5)
    } else {
        0
    };
    let mut res = safe_bandit_swap_with_provider(&provider, &m_init, &w, &opts, ablation, &mut rng)?;
    res.diagnostics.clear();
    Ok(res)
}

/// Full Regime 2 DualBridge pipeline (Stages A -> B1 -> B2 -> C -> D) reusing an existing
/// `DistanceProvider`, or `regime2_cv_bandit_a3` when `is_metric == Some(false)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_regime2_pipeline_with_provider(
    provider: &DistanceProvider,
    input_is_f32: bool,
    k: usize,
    epsilon: f64,
    is_metric: Option<bool>,
    weights: &[f64],
    rng: &mut FastRng,
    eff_cfg: &RegimeConfig,
    ablation: &AblationConfig,
) -> Result<SolveResult, FastMedoidError> {
    if !provider.metric.is_feature_metric() || provider.is_precomputed {
        return Err(FastMedoidError::InvalidParameter(
            "Regime 2 pipeline supports feature metrics only, not 'precomputed'".to_string(),
        ));
    }
    let eps = validate_epsilon(epsilon)?;
    let n = provider.n;
    validate_k(k, n)?;
    if weights.len() != n {
        return Err(FastMedoidError::InvalidParameter(format!(
            "weights length {} does not match n={n}",
            weights.len()
        )));
    }

    // Strict A3 branch: reject certified=True, otherwise bypass sensitivity coreset & DualBridge
    if is_metric == Some(false) || provider.assumption_class == AssumptionClass::A3 {
        if eff_cfg.certified {
            return Err(FastMedoidError::InvalidParameter(
                "certified=True in Regime 2 requires certified A1/A2 metric/pseudometric; is_metric=False (A3) is invalid"
                    .to_string(),
            ));
        }
        let m_init = lab_init(provider, k, weights, rng);
        let mut opts =
            CVBanditOptions::from_regime_config(eff_cfg, is_metric, true, "regime2_cv_bandit_a3");
        opts.max_iters = if eff_cfg.use_cv_bandit {
            eff_cfg.bandit_max_iters.max(5)
        } else {
            0
        };
        let mut res =
            safe_bandit_swap_with_provider(provider, &m_init, weights, &opts, ablation, rng)?;
        res.diagnostics.clear();
        return Ok(res);
    }

    // Stage A: Boosted D^1/D^2 sensitivity coreset compression
    let (coreset_cap, n_trials, allow_path_a) = if eff_cfg.certified {
        (n, None, false)
    } else {
        let cap = if eff_cfg.use_dual_bridge {
            eff_cfg.coreset_cap.min(eff_cfg.dual_bridge_max_m)
        } else {
            eff_cfg.coreset_cap
        };
        let nt = if ablation.use_boosted_seeding {
            None
        } else {
            Some(1)
        };
        (cap, nt, true)
    };
    let c_res = build_boosted_sensitivity_coreset_impl(
        provider,
        k,
        weights,
        eps,
        eff_cfg.coreset_delta,
        n_trials,
        coreset_cap,
        is_metric,
        eff_cfg.certified,
        allow_path_a,
        rng,
    )?;
    let m = c_res.indices.len();

    // Stage B1: Full-X exact PAM (if m == n), Bipartite PAM over (W, X), or TriShell/PAM on W
    let allow_trishell = ablation.use_trishell
        && is_metric != Some(false)
        && provider.assumption_class != AssumptionClass::A3
        && !(provider.metric == MetricKind::Cosine && !ablation.use_p2_cosine_lift);
    let p_exp: u8 = if matches!(provider.metric, MetricKind::SqEuclidean | MetricKind::Cosine) {
        2
    } else {
        1
    };

    let mut extra_evals = 0u64;
    let bipartite_full_x_executed: bool;
    let (mut m1, res_core_n_iter): (Vec<usize>, usize) = if m == n {
        bipartite_full_x_executed = true;
        let init_x = if c_res.seed_centers.len() == k {
            c_res.seed_centers.clone()
        } else {
            lab_init(provider, k, weights, rng)
        };
        let res_core = if allow_trishell
            && provider.gpu_accel().is_none()
            && (2..n.saturating_sub(1)).contains(&k)
        {
            trishell_pam_core(
                provider,
                &init_x,
                weights,
                p_exp,
                eff_cfg.tol,
                eff_cfg.max_iter,
                ablation.trishell_eager_fallback,
                Some(rng),
                eff_cfg.batch_size,
                true,
                ablation.use_trishell_anchor_net,
                "regime1_trishell_fast_pam1",
                "regime1_batched_faster_pam",
            )
        } else {
            batched_faster_pam_loop(
                provider,
                &init_x,
                weights,
                eff_cfg.batch_size,
                eff_cfg.tol,
                eff_cfg.max_iter,
                Some(rng),
                true,
                "regime1_batched_faster_pam",
                None,
            )
        };
        let meds = res_core
            .medoid_indices
            .into_iter()
            .map(|v| v as usize)
            .collect();
        (meds, res_core.n_iter)
    } else if ablation.use_bipartite_pam
        && (eff_cfg.certified || m.saturating_mul(n) <= eff_cfg.bipartite_full_x_max_ops)
    {
        bipartite_full_x_executed = true;
        let res_core = bipartite_pam_with_provider(
            provider,
            &c_res.indices,
            &c_res.weights,
            k,
            None,
            BipartiteInit::PamW,
            eff_cfg.batch_size,
            eff_cfg.tol,
            eff_cfg.max_iter,
            is_metric,
            ablation,
            rng,
        )?;
        let meds = res_core
            .medoid_indices
            .into_iter()
            .map(|v| v as usize)
            .collect();
        (meds, res_core.n_iter)
    } else {
        bipartite_full_x_executed = false;
        let res_core = if allow_trishell && (2..m.saturating_sub(1)).contains(&k) {
            let f64_abl = AblationConfig {
                precision_mode: PrecisionMode::F64,
                ..ablation.clone()
            };
            let sub_prov = build_sub_provider(provider, &c_res.indices, &f64_abl);
            let init_w = lab_init(&sub_prov, k, &c_res.weights, rng);
            trishell_pam_core(
                &sub_prov,
                &init_w,
                &c_res.weights,
                p_exp,
                eff_cfg.tol,
                eff_cfg.max_iter,
                ablation.trishell_eager_fallback,
                Some(rng),
                eff_cfg.batch_size,
                true,
                ablation.use_trishell_anchor_net,
                "regime1_trishell_fast_pam1",
                "regime1_batched_faster_pam",
            )
        } else {
            let sub_prov = build_sub_provider(provider, &c_res.indices, ablation);
            let init_w = lab_init(&sub_prov, k, &c_res.weights, rng);
            batched_faster_pam_loop(
                &sub_prov,
                &init_w,
                &c_res.weights,
                eff_cfg.batch_size,
                eff_cfg.tol,
                eff_cfg.max_iter,
                Some(rng),
                true,
                "regime1_batched_faster_pam",
                None,
            )
        };
        extra_evals += res_core.n_distance_evals;
        let meds = res_core
            .medoid_indices
            .into_iter()
            .map(|v| c_res.indices[v as usize])
            .collect();
        (meds, res_core.n_iter)
    };

    // Stage B2: DualBridge certified Lagrangian lower bound + S_k(lambda) escape
    let upgrade_full_x =
        eff_cfg.certified || (m.saturating_mul(n) <= eff_cfg.dual_bridge_full_x_max_ops);
    let db_res: Option<DualBridgeResult> = if eff_cfg.use_dual_bridge {
        let db = dual_bridge_escape_and_bound_with_provider(
            provider,
            &c_res.indices,
            &c_res.weights,
            weights,
            &m1,
            c_res.r_w,
            c_res.epsilon_eff,
            c_res.delta,
            eff_cfg.dual_bridge_max_iter,
            upgrade_full_x,
            is_metric,
            eff_cfg.tol,
            c_res.is_certified_coreset,
        )?;
        m1 = db.medoid_indices.clone();
        Some(db)
    } else {
        None
    };
    let dual_full_x_executed = db_res.as_ref().is_some_and(|_| upgrade_full_x || m == n);

    // Stage C: Full-X exact r<=2 / geometric snapping with monotone TD guard
    #[allow(clippy::type_complexity)]
    let (m_best, precomputed_n2): (
        Vec<usize>,
        Option<(Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>)>,
    ) = if ablation.use_snapping {
        let (labels1, n2_1, d1_1, d2_1) = provider.nearest_two_f64(&m1);
        let c1: f64 = weights.iter().zip(d1_1.iter()).map(|(&wi, &di)| wi * di).sum();
        let m2 = snap_clusters_to_medoids_with_provider(
            provider,
            &labels1,
            &m1,
            weights,
            eff_cfg.top_r.max(1),
            ablation.use_linf_bnb,
            input_is_f32,
            rng,
        )?;
        if m2 == m1 {
            (m1, Some((labels1, n2_1, d1_1, d2_1)))
        } else {
            let (labels2, n2_2, d1_2, d2_2) = provider.nearest_two_f64(&m2);
            let c2: f64 = weights.iter().zip(d1_2.iter()).map(|(&wi, &di)| wi * di).sum();
            if c2 <= c1 {
                (m2, Some((labels2, n2_2, d1_2, d2_2)))
            } else {
                (m1, Some((labels1, n2_1, d1_1, d2_1)))
            }
        }
    } else {
        (m1, None)
    };

    // Stage D: CV-Bandit++ SWAP refinement
    let mut res_sb = if eff_cfg.use_cv_bandit {
        let regime_name = if eff_cfg.use_dual_bridge {
            "regime2_dualbridge_cv_bandit"
        } else {
            "regime2_coreset_snap_bandit"
        };
        let opts = CVBanditOptions::from_regime_config(eff_cfg, is_metric, true, regime_name);
        let pre = precomputed_n2.map(|n2| (m_best.as_slice(), n2));
        safe_bandit_swap_with_state(provider, &m_best, weights, &opts, ablation, rng, pre)?
    } else {
        let regime_name = if eff_cfg.use_dual_bridge {
            "regime2_dualbridge"
        } else {
            "regime2_coreset_snap"
        };
        finalize_result(provider, &m_best, weights, res_core_n_iter, regime_name, true)
    };

    res_sb.n_distance_evals = provider.evals().saturating_add(extra_evals);
    let mut diag = MedoidDiagnostics::default();
    if let Some(ref db) = db_res {
        diag.dual_lower_bound = Some(db.dual_lower_bound);
        diag.duality_gap = Some((res_sb.total_deviation - db.dual_lower_bound).max(0.0));
        diag.effective_epsilon = Some(db.effective_epsilon);
        diag.rescaling_factor_rw = Some(db.rescaling_factor_rw);
        diag.certificate_delta = Some(db.certificate_delta);
        diag.certificate_pool = Some(db.certificate_pool.clone());
        diag.escaped = Some(db.escaped);
        diag.coreset_size = Some(m);
    } else {
        diag.coreset_size = Some(m);
        diag.effective_epsilon = Some(c_res.epsilon_eff);
        diag.rescaling_factor_rw = Some(c_res.r_w);
        diag.certificate_delta = Some(c_res.delta);
    }
    let is_certified_run = c_res.is_certified_coreset
        && bipartite_full_x_executed
        && db_res
            .as_ref()
            .is_some_and(|db| dual_full_x_executed && db.certificate_pool == "X");
    diag.certified_requested = Some(eff_cfg.certified);
    diag.is_certified_coreset = Some(c_res.is_certified_coreset);
    diag.guarantee_tier = Some(
        if is_certified_run {
            "certified"
        } else {
            "budget_bounded"
        }
        .to_string(),
    );
    diag.budget_bounded = Some(!is_certified_run);
    diag.coreset_sample_bound_m = c_res.m_bernstein;
    diag.bipartite_full_x_executed = Some(bipartite_full_x_executed);
    diag.dual_full_x_executed = Some(dual_full_x_executed);
    res_sb.diagnostics = diag.to_vec();

    Ok(res_sb)
}

/// Full Regime 2 DualBridge pipeline (Stages A -> B1 -> B2 -> C -> D),
/// or `regime2_cv_bandit_a3` when `is_metric == Some(false)`.
#[allow(clippy::too_many_arguments)]
pub fn run_regime2_pipeline(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    epsilon: f64,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    config: &RegimeConfig,
    ablation: &AblationConfig,
) -> Result<SolveResult, FastMedoidError> {
    validate_regime_config(config)?;
    let eps = validate_epsilon(epsilon)?;
    let eff_cfg = ablation.to_regime_config(config);
    let (provider, input_is_f32) =
        build_feature_provider(input, metric, is_metric, ablation.precision_mode, eff_cfg.ram_fraction)?;
    let n = provider.n;
    validate_k(k, n)?;
    let w = validate_weights(sample_weight, n)?;
    let mut rng = FastRng::from_optional_seed(seed);

    run_regime2_pipeline_with_provider(
        &provider,
        input_is_f32,
        k,
        eps,
        is_metric,
        &w,
        &mut rng,
        &eff_cfg,
        ablation,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::DiagnosticValue;

    fn make_bimodal_outliers(seed: u64) -> Vec<f64> {
        let mut rng = FastRng::from_seed(seed);
        let d = 6usize;
        let mut x = Vec::with_capacity(600 * d);
        for _ in 0..420 {
            for _u in 0..d {
                x.push((rng.next_f64() - 0.5) * 0.6);
            }
        }
        for _ in 0..176 {
            for u in 0..d {
                let shift = if u == 0 { 10.0 } else { 0.0 };
                x.push(shift + (rng.next_f64() - 0.5) * 0.6);
            }
        }
        for _ in 0..4 {
            x.push(100.0);
            for _ in 1..d {
                x.push(0.0);
            }
        }
        x
    }

    #[test]
    fn dual_bridge_precomputed_a3_rejection_and_zero_weight_lam() {
        let n = 12usize;
        let mut d_bad = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    d_bad[i * n + j] = 1.0;
                }
            }
        }
        d_bad[0 * n + 2] = 10.0;
        d_bad[2 * n + 0] = 10.0;
        let w_core = vec![1.0f64; 6];
        let w_full = vec![1.0f64; n];
        let coreset_idx = [0usize, 1, 2, 3, 4, 5];
        let meds_init = [0usize, 1];

        assert!(matches!(
            dual_bridge_escape_and_bound(
                SolveInput::PrecomputedF64 { data: &d_bad, n },
                &coreset_idx,
                &w_core,
                &w_full,
                &meds_init,
                MetricKind::Precomputed,
                1.0,
                0.1,
                0.05,
                20,
                true,
                Some(false),
                1e-9,
                false,
                PrecisionMode::Auto,
            ),
            Err(FastMedoidError::InvalidParameter(_))
        ));

        // m == n succeeds even with is_metric=Some(false)
        let full_idx: Vec<usize> = (0..n).collect();
        let db_full = dual_bridge_escape_and_bound(
            SolveInput::PrecomputedF64 { data: &d_bad, n },
            &full_idx,
            &w_full,
            &w_full,
            &meds_init,
            MetricKind::Precomputed,
            1.0,
            0.0,
            0.05,
            20,
            true,
            Some(false),
            1e-9,
            true,
            PrecisionMode::Auto,
        )
        .unwrap();
        assert_eq!(db_full.certificate_pool, "X");
        assert!(db_full.dual_lower_bound <= db_full.total_deviation + 1e-9);
    }

    #[test]
    fn regime2_pipeline_diagnostics_and_ablations_and_a3_cosine_parity() {
        let x = make_bimodal_outliers(2026);
        let n = 600usize;
        let d = 6usize;
        let cfg = RegimeConfig::default();

        // Full DualBridge + CV-Bandit++ -> 15 diagnostic keys (8 DualBridge + 7 R3)
        let abl_full = AblationConfig::default();
        let res_full = run_regime2_pipeline(
            SolveInput::FeaturesF64 { data: &x, n, d },
            3,
            MetricKind::Euclidean,
            0.1,
            None,
            None,
            Some(7),
            &cfg,
            &abl_full,
        )
        .unwrap();
        assert_eq!(res_full.regime_used, "regime2_dualbridge_cv_bandit");
        assert_eq!(res_full.diagnostics.len(), 15);
        assert_eq!(res_full.medoid_indices.len(), 3);
        let dlb = res_full
            .diagnostics
            .iter()
            .find(|(k, _)| k == "dual_lower_bound")
            .and_then(|(_, v)| match v {
                DiagnosticValue::Float(f) => Some(*f),
                _ => None,
            })
            .unwrap();
        assert!(dlb <= res_full.total_deviation + 1e-9);

        // DualBridge off -> 11 diagnostic keys (4 coreset + 7 R3)
        let mut abl_no_db = AblationConfig::default();
        abl_no_db.use_dual_bridge = false;
        let res_nodb = run_regime2_pipeline(
            SolveInput::FeaturesF64 { data: &x, n, d },
            3,
            MetricKind::Euclidean,
            0.1,
            None,
            None,
            Some(7),
            &cfg,
            &abl_no_db,
        )
        .unwrap();
        assert_eq!(res_nodb.regime_used, "regime2_coreset_snap_bandit");
        assert_eq!(res_nodb.diagnostics.len(), 11);

        // No CV bandit -> 15 diagnostic keys
        let mut abl_no_bandit = AblationConfig::default();
        abl_no_bandit.use_cv_bandit = false;
        let res_nobandit = run_regime2_pipeline(
            SolveInput::FeaturesF64 { data: &x, n, d },
            3,
            MetricKind::Euclidean,
            0.1,
            None,
            None,
            Some(7),
            &cfg,
            &abl_no_bandit,
        )
        .unwrap();
        assert_eq!(res_nobandit.regime_used, "regime2_dualbridge");
        assert_eq!(res_nobandit.diagnostics.len(), 15);

        // A3 cosine parity: regime2_cv_bandit_a3 with is_metric=None vs Some(false)
        let r_a3_none = regime2_cv_bandit_a3(
            SolveInput::FeaturesF64 { data: &x, n, d },
            3,
            MetricKind::Cosine,
            None,
            None,
            Some(19),
            &cfg,
            &abl_full,
        )
        .unwrap();
        let r_a3_false = run_regime2_pipeline(
            SolveInput::FeaturesF64 { data: &x, n, d },
            3,
            MetricKind::Cosine,
            0.1,
            Some(false),
            None,
            Some(19),
            &cfg,
            &abl_full,
        )
        .unwrap();
        assert_eq!(r_a3_none.regime_used, "regime2_cv_bandit_a3");
        assert_eq!(r_a3_false.regime_used, "regime2_cv_bandit_a3");
        assert!(r_a3_none.diagnostics.is_empty());
        assert!(r_a3_false.diagnostics.is_empty());
        assert_eq!(r_a3_none.medoid_indices, r_a3_false.medoid_indices);
        assert!((r_a3_none.total_deviation - r_a3_false.total_deviation).abs() <= 1e-12);
    }

    fn diag_bool(res: &SolveResult, key: &str) -> Option<bool> {
        res.diagnostics.iter().find(|(k, _)| k == key).and_then(|(_, v)| match v {
            DiagnosticValue::Bool(b) => Some(*b),
            _ => None,
        })
    }

    fn diag_str<'a>(res: &'a SolveResult, key: &str) -> Option<&'a str> {
        res.diagnostics.iter().find(|(k, _)| k == key).and_then(|(_, v)| match v {
            DiagnosticValue::Str(s) => Some(s.as_str()),
            _ => None,
        })
    }

    fn diag_float(res: &SolveResult, key: &str) -> Option<f64> {
        res.diagnostics.iter().find(|(k, _)| k == key).and_then(|(_, v)| match v {
            DiagnosticValue::Float(f) => Some(*f),
            _ => None,
        })
    }

    #[test]
    fn r3_two_tier_certified_vs_auto_and_a3_rejection_and_high_d_escape_f64_verify() {
        let x = make_bimodal_outliers(909);
        let n = 600usize;
        let d = 6usize;
        let abl = AblationConfig::default();

        // 1. certified=True: full guarantee tier, ignores tight caps, A3 rejected
        let mut cfg_cert = RegimeConfig::default();
        cfg_cert.certified = true;
        cfg_cert.dual_bridge_max_m = 64;
        cfg_cert.bipartite_full_x_max_ops = 10;
        cfg_cert.dual_bridge_full_x_max_ops = 10;

        let res_cert = run_regime2_pipeline(
            SolveInput::FeaturesF64 { data: &x, n, d },
            3,
            MetricKind::Euclidean,
            0.1,
            None,
            None,
            Some(7),
            &cfg_cert,
            &abl,
        )
        .unwrap();
        assert_eq!(diag_bool(&res_cert, "certified_requested"), Some(true));
        assert_eq!(diag_bool(&res_cert, "is_certified_coreset"), Some(true));
        assert_eq!(diag_str(&res_cert, "guarantee_tier"), Some("certified"));
        assert_eq!(diag_bool(&res_cert, "budget_bounded"), Some(false));
        assert_eq!(diag_bool(&res_cert, "bipartite_full_x_executed"), Some(true));
        assert_eq!(diag_bool(&res_cert, "dual_full_x_executed"), Some(true));
        assert_eq!(diag_str(&res_cert, "certificate_pool"), Some("X"));
        let dlb_cert = diag_float(&res_cert, "dual_lower_bound").unwrap();
        assert!(dlb_cert <= res_cert.total_deviation + 1e-12);

        // certified=True rejects A3 (is_metric=Some(false))
        assert!(matches!(
            run_regime2_pipeline(
                SolveInput::FeaturesF64 { data: &x, n, d },
                3,
                MetricKind::Euclidean,
                0.1,
                Some(false),
                None,
                Some(7),
                &cfg_cert,
                &abl,
            ),
            Err(FastMedoidError::InvalidParameter(_))
        ));

        // 2. auto (certified=False) capped run: honest budget_bounded diagnostics & eps_eff >= 1.0
        let mut cfg_auto = RegimeConfig::default();
        cfg_auto.certified = false;
        cfg_auto.dual_bridge_max_m = 64;
        cfg_auto.bipartite_full_x_max_ops = 10;
        cfg_auto.dual_bridge_full_x_max_ops = 10;
        let res_auto = run_regime2_pipeline(
            SolveInput::FeaturesF64 { data: &x, n, d },
            3,
            MetricKind::Euclidean,
            0.1,
            None,
            None,
            Some(7),
            &cfg_auto,
            &abl,
        )
        .unwrap();
        assert_eq!(diag_bool(&res_auto, "certified_requested"), Some(false));
        assert_eq!(diag_bool(&res_auto, "is_certified_coreset"), Some(false));
        assert_eq!(diag_str(&res_auto, "guarantee_tier"), Some("budget_bounded"));
        assert_eq!(diag_bool(&res_auto, "budget_bounded"), Some(true));
        assert_eq!(diag_bool(&res_auto, "bipartite_full_x_executed"), Some(false));
        assert_eq!(diag_bool(&res_auto, "dual_full_x_executed"), Some(false));
        assert!(diag_float(&res_auto, "effective_epsilon").unwrap() >= 1.0);

        // 3. DualBridge at d >= 64 under PrecisionMode::Auto: strict f64 escape verification
        let d_hi = 64usize;
        let n_hi = 150usize;
        let mut rng_hi = FastRng::from_seed(33);
        let mut x_hi = vec![0.0f64; n_hi * d_hi];
        for o in 0..n_hi {
            let c = o % 3;
            for u in 0..d_hi {
                let shift = if u == 0 { (c as f64) * 12.0 } else { 0.0 };
                x_hi[o * d_hi + u] = shift + (rng_hi.next_f64() - 0.5) * 0.5;
            }
        }
        let w_full = vec![1.0f64; n_hi];
        let coreset_idx: Vec<usize> = (0..n_hi).step_by(2).collect();
        let w_core = vec![2.0f64; coreset_idx.len()];
        // Deliberate bad init all in cluster 0 so DualBridge escapes in Auto d=64
        let bad_init = [0usize, 3, 6];
        let db_hi = dual_bridge_escape_and_bound(
            SolveInput::FeaturesF64 {
                data: &x_hi,
                n: n_hi,
                d: d_hi,
            },
            &coreset_idx,
            &w_core,
            &w_full,
            &bad_init,
            MetricKind::Euclidean,
            1.0,
            0.2,
            0.05,
            25,
            true,
            None,
            1e-9,
            false,
            PrecisionMode::Auto,
        )
        .unwrap();
        assert!(db_hi.escaped);
        assert_eq!(db_hi.certificate_pool, "X");

        let prov_f64 = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_hi,
                n: n_hi,
                d: d_hi,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let (_, _, d1_f64, _) = prov_f64.nearest_two_f64(&db_hi.medoid_indices);
        let td_f64: f64 = d1_f64.iter().sum();
        assert!(
            (db_hi.total_deviation - td_f64).abs() <= 1e-12,
            "DualBridge Auto d>=64 escape total_deviation must match exact f64: got={}, f64={}",
            db_hi.total_deviation,
            td_f64
        );
    }

    #[test]
    fn dual_bridge_m_lt_n_f32_gemm_weak_duality_cosine_and_l2() {
        let d = 128usize;
        let k = 4usize;

        // (a) Cosine (d=128) with d_cos ~ 0.0015 (just above 1e-3 repair threshold) and m < n
        // at epsilon_eff = 0.0 (and 0.05 > eta_rel) under PrecisionMode::Auto.
        let n_cos = 1200usize;
        let m_cos = 240usize;
        let mut rng_c = FastRng::from_seed(515);
        let mut x_cos = vec![0.0f64; n_cos * d];
        // Build vectors around e_0 with small orthogonal perturbations so pairwise d_cos ~ 0.0015
        for o in 0..n_cos {
            let cl = o % k;
            x_cos[o * d] = 1.0;
            for u in 1..d {
                let base = if u == (cl + 1) { 0.0548 } else { 0.0 };
                x_cos[o * d + u] = base + (rng_c.next_f64() - 0.5) * 0.004;
            }
        }
        let w_full_cos = vec![1.0f64; n_cos];
        let core_idx_cos: Vec<usize> = (0..m_cos).map(|i| i * (n_cos / m_cos)).collect();
        let w_core_cos = vec![(n_cos as f64) / (m_cos as f64); m_cos];
        let meds_init_cos = [0usize, 5, 10, 15];

        for &eps_eff in &[0.0f64, 0.05f64] {
            let db_cos = dual_bridge_escape_and_bound(
                SolveInput::FeaturesF64 {
                    data: &x_cos,
                    n: n_cos,
                    d,
                },
                &core_idx_cos,
                &w_core_cos,
                &w_full_cos,
                &meds_init_cos,
                MetricKind::Cosine,
                1.0,
                eps_eff,
                0.05,
                30,
                true,
                None,
                1e-9,
                false,
                PrecisionMode::Auto,
            )
            .unwrap();
            assert_eq!(db_cos.certificate_pool, "X");
            assert!(
                db_cos.dual_lower_bound <= db_cos.total_deviation,
                "Cosine m<n weak duality violated at eps={}: dlb={} > td={}",
                eps_eff,
                db_cos.dual_lower_bound,
                db_cos.total_deviation
            );
        }

        // (b) Euclidean & SqEuclidean (d=128) with 1e5 DC offset and m < n at epsilon_eff = 0.0
        // under PrecisionMode::Auto (both Materialized n=240 and FeatureTiled n=1200) & F32Uncentered.
        for &(n_l2, m_l2) in &[(240usize, 60usize), (1200usize, 240usize)] {
            let mut rng_l = FastRng::from_seed(808 + n_l2 as u64);
            let mut x_l2 = vec![0.0f64; n_l2 * d];
            for o in 0..n_l2 {
                let cl = o % k;
                for u in 0..d {
                    let shift = if u == 0 { (cl as f64) * 6.0 } else { 0.0 };
                    x_l2[o * d + u] = 1e5 + shift + (rng_l.next_f64() - 0.5) * 0.5;
                }
            }
            let w_full_l2 = vec![1.0f64; n_l2];
            let step = n_l2 / m_l2;
            let core_idx_l2: Vec<usize> = (0..m_l2).map(|i| i * step).collect();
            let w_core_l2 = vec![(n_l2 as f64) / (m_l2 as f64); m_l2];
            let meds_init_l2 = [0usize, 4, 8, 12];

            for &metric in &[MetricKind::Euclidean, MetricKind::SqEuclidean] {
                for &mode in &[PrecisionMode::Auto, PrecisionMode::F32Uncentered] {
                    let db_l2 = dual_bridge_escape_and_bound(
                        SolveInput::FeaturesF64 {
                            data: &x_l2,
                            n: n_l2,
                            d,
                        },
                        &core_idx_l2,
                        &w_core_l2,
                        &w_full_l2,
                        &meds_init_l2,
                        metric,
                        1.0,
                        0.0,
                        0.05,
                        30,
                        true,
                        None,
                        1e-9,
                        false,
                        mode,
                    )
                    .unwrap();
                    assert_eq!(db_l2.certificate_pool, "X");
                    assert!(
                        db_l2.dual_lower_bound <= db_l2.total_deviation,
                        "{:?} {:?} (n={}, m={}) weak duality violated: dlb={} > td={}",
                        metric,
                        mode,
                        n_l2,
                        m_l2,
                        db_l2.dual_lower_bound,
                        db_l2.total_deviation
                    );
                }
            }
        }
    }

    #[test]
    fn stage_c_to_d_nearest_two_reuse_matches_fresh_and_saves_evals() {
        let n = 400usize;
        let k = 6usize;
        let d = 64usize;
        let mut rng_data = FastRng::from_seed(303);
        let mut x = vec![0.0f64; n * d];
        for i in 0..n {
            let cl = i % k;
            for u in 0..d {
                x[i * d + u] = if u == 0 { (cl as f64) * 8.0 } else { 0.0 }
                    + (rng_data.next_f64() - 0.5) * 0.5;
            }
        }
        let w = vec![1.0f64; n];
        let prov_reuse = DistanceProvider::from_features(
            &ValidatedFeatures::F64 {
                data: x.clone(),
                n,
                d,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            true,
            PrecisionMode::Auto,
            false,
            0.4,
        );
        let prov_fresh = DistanceProvider::from_features(
            &ValidatedFeatures::F64 { data: x, n, d },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            true,
            PrecisionMode::Auto,
            false,
            0.4,
        );
        let m_best = vec![0usize, 1, 2, 3, 4, 5];
        let pre_n2 = prov_reuse.nearest_two_f64(&m_best);
        let evals_before = prov_reuse.evals();
        let cfg = RegimeConfig::default();
        let abl = AblationConfig::default();
        let opts = CVBanditOptions::from_regime_config(
            &cfg,
            Some(true),
            true,
            "regime2_dualbridge_cv_bandit",
        );
        let mut rng_a = FastRng::from_seed(99);
        let mut rng_b = FastRng::from_seed(99);
        let res_reuse = safe_bandit_swap_with_state(
            &prov_reuse,
            &m_best,
            &w,
            &opts,
            &abl,
            &mut rng_a,
            Some((&m_best, pre_n2)),
        )
        .unwrap();
        let res_fresh = safe_bandit_swap_with_provider(
            &prov_fresh,
            &m_best,
            &w,
            &opts,
            &abl,
            &mut rng_b,
        )
        .unwrap();
        assert_eq!(res_reuse.medoid_indices, res_fresh.medoid_indices);
        assert!((res_reuse.total_deviation - res_fresh.total_deviation).abs() <= 1e-12);
        assert_eq!(
            prov_reuse.evals() - evals_before + (n * k) as u64,
            prov_fresh.evals()
        );
    }

    #[test]
    fn dual_bridge_full_x_m_eq_n_avoids_epsilon_shrinkage_and_coreset_uses_thm7() {
        let n = 60usize;
        let d = 4usize;
        let mut rng_data = FastRng::from_seed(71);
        let x: Vec<f64> = (0..n * d).map(|_| rng_data.next_f64() * 4.0 - 2.0).collect();
        let w = vec![1.0f64; n];
        let prov = DistanceProvider::from_features(
            &ValidatedFeatures::F64 { data: x, n, d },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::Auto,
            false,
            0.4,
        );
        let all_idx: Vec<usize> = (0..n).collect();
        let init = [0usize, 1, 2];
        let db_full = dual_bridge_escape_and_bound_with_provider(
            &prov, &all_idx, &w, &w, &init, 1.0, 0.5, 0.05, 30, true, None, 1e-9, true,
        )
        .unwrap();
        assert_eq!(db_full.certificate_pool, "X");
        let l_x_full = db_full.l_x.unwrap();
        assert!(db_full.dual_lower_bound >= l_x_full - 1e-12);
        assert!(db_full.dual_lower_bound <= db_full.total_deviation + 1e-9);

        // When m < n, Theorem 7(1) r_w * L_X / (1 + eps_eff) applies
        let sub_idx: Vec<usize> = (0..n).step_by(3).collect();
        let sub_w = vec![3.0f64; sub_idx.len()];
        let db_sub = dual_bridge_escape_and_bound_with_provider(
            &prov, &sub_idx, &sub_w, &w, &init, 1.0, 0.5, 0.05, 30, true, None, 1e-9, false,
        )
        .unwrap();
        let l_x_sub = db_sub.l_x.unwrap();
        let expected_x = (1.0 * l_x_sub).max(0.0) / 1.5;
        let expected_w = (1.0 * db_sub.l_w).max(0.0) / (2.0 * 1.5);
        assert!((db_sub.dual_lower_bound - expected_x.max(expected_w)).abs() <= 1e-12);
    }
}
