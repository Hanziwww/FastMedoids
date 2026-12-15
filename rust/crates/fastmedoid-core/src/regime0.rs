// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Regime 0 exact solvers (`u <= k`, `k == n`, `k == n - 1`, `k == 1` incl. `trimed_1medoid` & Chebyshev B&B).

use rayon::prelude::*;

use crate::distance::DistanceProvider;
use crate::rng::FastRng;
use crate::simd::{dot_f64, l1_f64, l2_f64, l2_sq_f64, linf_f64};
use crate::snapping::snap_clusters_to_medoids_with_provider;
use crate::types::{
    AblationConfig, AssumptionClass, FastMedoidError, MetricKind, PrecisionMode, RegimeConfig,
    SolveResult,
};
use crate::validation::{
    deduplicate_weighted_rows_f32, deduplicate_weighted_rows_f64, validate_dissimilarity_matrix,
    validate_features_f32, validate_features_f64, validate_metric_certification, validate_weights,
    ValidatedFeatures,
};

/// Handle duplicate short-circuit when unique row count `u <= k`.
pub fn solve_regime0_duplicates(
    n: usize,
    k: usize,
    first_idx: &[usize],
    inverse: &[usize],
) -> SolveResult {
    let u = first_idx.len();
    debug_assert!(u <= k);
    let mut chosen = vec![false; n];
    for &idx in first_idx {
        chosen[idx] = true;
    }
    let mut medoids: Vec<usize> = first_idx.to_vec();
    if u < k {
        for i in 0..n {
            if !chosen[i] {
                medoids.push(i);
                if medoids.len() == k {
                    break;
                }
            }
        }
    }
    medoids.sort_unstable();

    let mut slot_of_unique = vec![0usize; u];
    for (u_id, &orig_idx) in first_idx.iter().enumerate() {
        slot_of_unique[u_id] = medoids.binary_search(&orig_idx).unwrap();
    }
    let labels: Vec<i64> = inverse.iter().map(|&u_id| slot_of_unique[u_id] as i64).collect();
    let medoid_indices: Vec<i64> = medoids.into_iter().map(|v| v as i64).collect();

    SolveResult {
        medoid_indices,
        labels,
        total_deviation: 0.0,
        n_iter: 0,
        n_distance_evals: 0,
        regime_used: "regime0_duplicates".to_string(),
        converged: true,
        diagnostics: Vec::new(),
    }
}

/// Handle Regime 0 exact boundary cases: `k == n`, `k == n - 1`, and `k == 1`.
pub fn solve_regime0(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    input_is_f32: bool,
) -> Option<SolveResult> {
    let cfg = RegimeConfig::default();
    let abl = AblationConfig::default();
    let mut rng = FastRng::from_seed(0);
    solve_regime0_with_options(provider, k, weights, input_is_f32, &cfg, &abl, &mut rng)
}

/// Handle Regime 0 exact boundary cases with `RegimeConfig` & `AblationConfig` controls
/// (including `k == 1` large-`n` geometric/exact `snap_clusters_to_medoids_with_provider`
/// and `ablation.use_linf_bnb`).
pub fn solve_regime0_with_options(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    input_is_f32: bool,
    eff_cfg: &RegimeConfig,
    ablation: &AblationConfig,
    rng: &mut FastRng,
) -> Option<SolveResult> {
    let n = provider.n;
    if k == n {
        let medoid_indices: Vec<i64> = (0..n as i64).collect();
        if provider.is_precomputed {
            let mut all_diag_zero = true;
            for i in 0..n {
                if provider.pair_raw(i, i) != 0.0 {
                    all_diag_zero = false;
                    break;
                }
            }
            if all_diag_zero {
                provider.add_evals(n as u64);
                return Some(SolveResult {
                    medoid_indices,
                    labels: (0..n as i64).collect(),
                    total_deviation: 0.0,
                    n_iter: 0,
                    n_distance_evals: provider.evals(),
                    regime_used: "regime0_k_eq_n".to_string(),
                    converged: true,
                    diagnostics: Vec::new(),
                });
            } else {
                provider.add_evals((n * n) as u64);
                let mut labels = vec![0i64; n];
                let mut td = 0.0;
                for i in 0..n {
                    let mut best_j = 0usize;
                    let mut best_d = provider.pair_raw(i, 0);
                    for j in 1..n {
                        let d_ij = provider.pair_raw(i, j);
                        if d_ij < best_d {
                            best_d = d_ij;
                            best_j = j;
                        }
                    }
                    labels[i] = best_j as i64;
                    td += weights[i] * best_d;
                }
                return Some(SolveResult {
                    medoid_indices,
                    labels,
                    total_deviation: td,
                    n_iter: 0,
                    n_distance_evals: provider.evals(),
                    regime_used: "regime0_k_eq_n".to_string(),
                    converged: true,
                    diagnostics: Vec::new(),
                });
            }
        } else {
            return Some(SolveResult {
                medoid_indices,
                labels: (0..n as i64).collect(),
                total_deviation: 0.0,
                n_iter: 0,
                n_distance_evals: provider.evals(),
                regime_used: "regime0_k_eq_n".to_string(),
                converged: true,
                diagnostics: Vec::new(),
            });
        }
    }

    if k == n - 1 {
        let diag_zero = if provider.is_precomputed {
            (0..n).all(|i| provider.pair_raw(i, i).abs() <= 1e-15)
        } else {
            true
        };

        let best_r = if diag_zero {
            provider.add_evals((n * (n - 1)) as u64);
            let min_other: Vec<f64> = (0..n)
                .into_par_iter()
                .map(|o| {
                    let mut best = f64::INFINITY;
                    for c in 0..n {
                        if c == o {
                            continue;
                        }
                        let v = provider.pair_raw(o, c);
                        if v < best {
                            best = v;
                        }
                    }
                    best
                })
                .collect();
            let mut best_r = 0usize;
            let mut best_cost = weights[0] * min_other[0];
            for o in 1..n {
                let c = weights[o] * min_other[o];
                if c < best_cost {
                    best_cost = c;
                    best_r = o;
                }
            }
            best_r
        } else {
            // General precomputed with non-zero diagonal: Theta(n^2) two-minimum scan (BUG-S2-05)
            provider.add_evals((n * n) as u64);
            let mut b1 = vec![f64::INFINITY; n];
            let mut b2 = vec![f64::INFINITY; n];
            let mut c1 = vec![0usize; n];
            if let Some(d_t) = provider.d_t_slice() {
                let r_blk = 256usize;
                b1.par_chunks_mut(r_blk)
                    .zip(b2.par_chunks_mut(r_blk))
                    .zip(c1.par_chunks_mut(r_blk))
                    .enumerate()
                    .for_each(|(bi, ((b1_blk, b2_blk), c1_blk))| {
                        let o0 = bi * r_blk;
                        let m_len = b1_blk.len();
                        for c in 0..n {
                            let col_sl = &d_t[c * n + o0..c * n + o0 + m_len];
                            for lo in 0..m_len {
                                let v = col_sl[lo];
                                if v < b1_blk[lo] {
                                    b2_blk[lo] = b1_blk[lo];
                                    b1_blk[lo] = v;
                                    c1_blk[lo] = c;
                                } else if v < b2_blk[lo] {
                                    b2_blk[lo] = v;
                                }
                            }
                        }
                    });
            } else {
                let rows_min: Vec<(usize, f64, f64)> = (0..n)
                    .into_par_iter()
                    .map(|o| {
                        let mut best1 = f64::INFINITY;
                        let mut best2 = f64::INFINITY;
                        let mut col1 = 0usize;
                        for c in 0..n {
                            let v = provider.pair_raw(o, c);
                            if v < best1 {
                                best2 = best1;
                                best1 = v;
                                col1 = c;
                            } else if v < best2 {
                                best2 = v;
                            }
                        }
                        (col1, best1, best2)
                    })
                    .collect();
                for (o, (col1, best1, best2)) in rows_min.into_iter().enumerate() {
                    c1[o] = col1;
                    b1[o] = best1;
                    b2[o] = best2;
                }
            }
            let mut delta = vec![0.0f64; n];
            for o in 0..n {
                let w = weights[o];
                if w != 0.0 {
                    delta[c1[o]] += w * (b2[o] - b1[o]);
                }
            }
            let mut best_r = 0usize;
            let mut best_delta = delta[0];
            for r in 1..n {
                if delta[r] < best_delta {
                    best_delta = delta[r];
                    best_r = r;
                }
            }
            best_r
        };

        let mut medoids = Vec::with_capacity(n - 1);
        for i in 0..n {
            if i != best_r {
                medoids.push(i);
            }
        }
        let (n1, _, d1, _) = provider.nearest_two_blocked(&medoids);
        let td: f64 = weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
        return Some(SolveResult {
            medoid_indices: medoids.into_iter().map(|v| v as i64).collect(),
            labels: n1.into_iter().map(|v| v as i64).collect(),
            total_deviation: td,
            n_iter: 0,
            n_distance_evals: provider.evals(),
            regime_used: "regime0_k_eq_n_minus_1".to_string(),
            converged: true,
            diagnostics: Vec::new(),
        });
    }

    if k == 1 {
        if !provider.is_precomputed
            && matches!(provider.metric, MetricKind::SqEuclidean | MetricKind::Cosine)
        {
            let (best_c, best_cost) = exact_1medoid_sqeuclidean_or_cosine(provider, weights);
            return Some(SolveResult {
                medoid_indices: vec![best_c as i64],
                labels: vec![0; n],
                total_deviation: best_cost,
                n_iter: 0,
                n_distance_evals: provider.evals(),
                regime_used: "regime0_k_eq_1".to_string(),
                converged: true,
                diagnostics: Vec::new(),
            });
        }
        if provider.certified && n <= 4096 {
            let (best_c, best_cost) =
                trimed_1medoid_provider(provider, weights, input_is_f32, ablation.use_linf_bnb);
            return Some(SolveResult {
                medoid_indices: vec![best_c as i64],
                labels: vec![0; n],
                total_deviation: best_cost,
                n_iter: 0,
                n_distance_evals: (n * n) as u64,
                regime_used: "regime0_k_eq_1".to_string(),
                converged: true,
                diagnostics: Vec::new(),
            });
        }
        if !provider.is_precomputed && n > eff_cfg.regime1_max_n && ablation.use_snapping {
            let labels0 = vec![0usize; n];
            if let Ok(snapped) = snap_clusters_to_medoids_with_provider(
                provider,
                &labels0,
                &[0usize],
                weights,
                eff_cfg.top_r.max(1),
                ablation.use_linf_bnb,
                input_is_f32,
                rng,
            ) {
                let (_, _, d1, _) = provider.nearest_two_f64(&snapped);
                let td: f64 = weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
                return Some(SolveResult {
                    medoid_indices: snapped.into_iter().map(|v| v as i64).collect(),
                    labels: vec![0; n],
                    total_deviation: td,
                    n_iter: 0,
                    n_distance_evals: provider.evals(),
                    regime_used: "regime0_k_eq_1".to_string(),
                    converged: true,
                    diagnostics: Vec::new(),
                });
            }
        }
        let costs = provider.one_medoid_costs(weights);
        let mut best_c = 0usize;
        let mut best_cost = costs[0];
        for (c, &val) in costs.iter().enumerate().skip(1) {
            if val < best_cost {
                best_cost = val;
                best_c = c;
            }
        }
        if provider.needs_f64_finalization {
            let (_, _, d1, _) = provider.nearest_two_f64(&[best_c]);
            best_cost = weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
        }
        return Some(SolveResult {
            medoid_indices: vec![best_c as i64],
            labels: vec![0; n],
            total_deviation: best_cost,
            n_iter: 0,
            n_distance_evals: provider.evals(),
            regime_used: "regime0_k_eq_1".to_string(),
            converged: true,
            diagnostics: Vec::new(),
        });
    }

    None
}

/// Core reverse-triangle-inequality `trimed` pruning step matching `simd_kernels._trimed_prune_step_numba`.
fn trimed_prune_step(
    d_p: &[f64],
    w: &[f64],
    e_p: f64,
    total_w: f64,
    prune_thr: f64,
    lb: &mut [f64],
    active: &mut [bool],
    pref_w: &mut [f64],
    pref_wd: &mut [f64],
) -> isize {
    let m = d_p.len();
    let mut any_act = false;
    for i in 0..m {
        if active[i] {
            let val = (e_p - total_w * d_p[i]).abs();
            if val > lb[i] {
                lb[i] = val;
            }
            if lb[i] >= prune_thr {
                active[i] = false;
            } else {
                any_act = true;
            }
        }
    }
    if !any_act {
        return -1;
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| d_p[a].total_cmp(&d_p[b]));

    pref_w[0] = 0.0;
    pref_wd[0] = 0.0;
    let mut pw = 0.0;
    let mut pwd = 0.0;
    for (t, &idx) in order.iter().enumerate() {
        let wt = w[idx];
        let dt = d_p[idx];
        pw += wt;
        pwd += wt * dt;
        pref_w[t + 1] = pw;
        pref_wd[t + 1] = pwd;
    }

    let mut best_next: isize = -1;
    let mut best_next_lb = f64::INFINITY;
    for i in 0..m {
        if !active[i] {
            continue;
        }
        let r = d_p[i];
        let mut lo = 0usize;
        let mut hi = m;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if d_p[order[mid]] <= r {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let lb_tight = pwd - 2.0 * pref_wd[lo] + r * (2.0 * pref_w[lo] - total_w);
        if lb_tight > lb[i] {
            lb[i] = lb_tight;
        }
        if lb[i] >= prune_thr {
            active[i] = false;
        } else if lb[i] < best_next_lb {
            best_next_lb = lb[i];
            best_next = i as isize;
        }
    }
    best_next
}

pub(crate) fn exact_1medoid_small_features(
    x: &[f64],
    n: usize,
    d: usize,
    w: &[f64],
    metric: MetricKind,
) -> (usize, f64) {
    // Symmetric upper-triangle evaluation in f64
    let mut costs = vec![0.0f64; n];
    for a in 0..n {
        let wa = w[a];
        let xa = &x[a * d..(a + 1) * d];
        for b in (a + 1)..n {
            let wb = w[b];
            if wa == 0.0 && wb == 0.0 {
                continue;
            }
            let xb = &x[b * d..(b + 1) * d];
            let d_ab = match metric {
                MetricKind::Manhattan => l1_f64(xa, xb),
                MetricKind::Chebyshev => linf_f64(xa, xb),
                MetricKind::Euclidean => l2_f64(xa, xb),
                _ => l2_sq_f64(xa, xb).max(0.0),
            };
            costs[a] += wb * d_ab;
            costs[b] += wa * d_ab;
        }
    }
    let mut best_idx = 0usize;
    let mut best_cost = costs[0];
    for (i, &c) in costs.iter().enumerate().skip(1) {
        if c < best_cost {
            best_cost = c;
            best_idx = i;
        }
    }
    (best_idx, best_cost)
}

/// Exact high-d Chebyshev (L_inf) 1-medoid solver via coordinate-space B&B (Theorem 11).
pub(crate) fn chebyshev_bnb_1medoid_core(
    x: &[f64],
    m: usize,
    d: usize,
    w: &[f64],
    is_f32: bool,
) -> (usize, f64) {
    let eps_scale = if is_f32 { 1e-5 } else { 1e-11 };
    let pos_idx: Vec<usize> = (0..m).filter(|&i| w[i] > 0.0).collect();
    let m_pos = pos_idx.len();
    if m_pos == 0 {
        return (0, 0.0);
    }
    if m_pos == 1 {
        let p0 = pos_idx[0];
        let xp0 = &x[p0 * d..(p0 + 1) * d];
        let mut best_c = 0usize;
        let mut best_d = f64::INFINITY;
        for c in 0..m {
            let dist = linf_f64(&x[c * d..(c + 1) * d], xp0);
            if dist < best_d {
                best_d = dist;
                best_c = c;
            }
        }
        return (best_c, w[p0] * best_d);
    }

    let mut x_pos = vec![0.0f64; m_pos * d];
    let mut w_pos = vec![0.0f64; m_pos];
    let mut total_w = 0.0f64;
    for (si, &orig) in pos_idx.iter().enumerate() {
        x_pos[si * d..(si + 1) * d].copy_from_slice(&x[orig * d..(orig + 1) * d]);
        w_pos[si] = w[orig];
        total_w += w[orig];
    }

    // DC-offset centering relative to x_pos[0]
    let x_ref = &x_pos[0..d];
    let mut x_rel = vec![0.0f64; m * d];
    for i in 0..m {
        for u in 0..d {
            x_rel[i * d + u] = x[i * d + u] - x_ref[u];
        }
    }
    let mut x_pos_rel = vec![0.0f64; m_pos * d];
    for si in 0..m_pos {
        for u in 0..d {
            x_pos_rel[si * d + u] = x_pos[si * d + u] - x_ref[u];
        }
    }

    let mut a_rel = vec![f64::INFINITY; d];
    let mut b_rel = vec![f64::NEG_INFINITY; d];
    let mut mu_rel = vec![0.0f64; d];
    for si in 0..m_pos {
        let ws = w_pos[si];
        let row = &x_pos_rel[si * d..(si + 1) * d];
        for u in 0..d {
            let v = row[u];
            if v < a_rel[u] {
                a_rel[u] = v;
            }
            if v > b_rel[u] {
                b_rel[u] = v;
            }
            mu_rel[u] += ws * v;
        }
    }
    let mut c_rel = vec![0.0f64; d];
    let mut h_u = vec![0.0f64; d];
    for u in 0..d {
        c_rel[u] = 0.5 * (a_rel[u] + b_rel[u]);
        h_u[u] = 0.5 * (b_rel[u] - a_rel[u]);
        mu_rel[u] /= total_w;
    }

    let mut coord_order: Vec<usize> = (0..d).collect();
    coord_order.sort_by(|&u1, &u2| h_u[u2].total_cmp(&h_u[u1]));

    let argmin_linf_to = |target: &[f64]| -> usize {
        let mut best_i = 0usize;
        let mut best_v = f64::INFINITY;
        for i in 0..m {
            let v = linf_f64(&x_rel[i * d..(i + 1) * d], target);
            if v < best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i
    };

    let idx_cstar = argmin_linf_to(&c_rel);
    let idx_mu = argmin_linf_to(&mu_rel);
    let mut idx_heavy = 0usize;
    for i in 1..m {
        if w[i] > w[idx_heavy] {
            idx_heavy = i;
        }
    }

    let mut m_star_rel = mu_rel.clone();
    let k_med = if d <= 64 || m_pos * d <= 2_000_000 {
        d
    } else {
        16.min(d)
    };
    let half_w = 0.5 * total_w;
    for &u in &coord_order[..k_med] {
        let mut col_idx: Vec<usize> = (0..m_pos).collect();
        col_idx.sort_by(|&a, &b| x_pos_rel[a * d + u].total_cmp(&x_pos_rel[b * d + u]));
        let mut cw = 0.0f64;
        let mut chosen = col_idx[m_pos - 1];
        for &si in &col_idx {
            cw += w_pos[si];
            if cw >= half_w {
                chosen = si;
                break;
            }
        }
        m_star_rel[u] = x_pos_rel[chosen * d + u];
    }
    let idx_mstar = argmin_linf_to(&m_star_rel);

    let mut w0_cands = vec![idx_cstar, idx_mu, idx_mstar, idx_heavy];
    w0_cands.sort_unstable();
    w0_cands.dedup();

    let mut best_idx = w0_cands[0];
    let mut best_cost = f64::INFINITY;
    for &c in &w0_cands {
        let xc = &x[c * d..(c + 1) * d];
        let mut total = 0.0f64;
        for si in 0..m_pos {
            total += w_pos[si] * linf_f64(&x_pos[si * d..(si + 1) * d], xc);
        }
        if total < best_cost || (total == best_cost && c < best_idx) {
            best_cost = total;
            best_idx = c;
        }
    }

    if best_cost <= 0.0 {
        let xbest = &x[best_idx * d..(best_idx + 1) * d];
        for c in 0..m {
            if linf_f64(&x[c * d..(c + 1) * d], xbest) == 0.0 {
                return (c, 0.0);
            }
        }
        return (best_idx, 0.0);
    }

    // Top-K 1D sorted marginal lower-bound filter
    let k_top = d.min(16);
    let mut e_marg = vec![0.0f64; k_top * m];
    let mut e_u_star = vec![f64::INFINITY; k_top];
    for (k_i, &u) in coord_order[..k_top].iter().enumerate() {
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| x[a * d + u].total_cmp(&x[b * d + u]));
        let mut tmp = vec![0.0f64; m];
        let mut lc = 0.0f64;
        let mut pw = w[order[0]];
        for r in 1..m {
            let dx = x[order[r] * d + u] - x[order[r - 1] * d + u];
            lc += pw * dx;
            tmp[r] = lc;
            pw += w[order[r]];
        }
        e_marg[k_i * m + order[m - 1]] = tmp[m - 1];
        let mut rc = 0.0f64;
        let mut sw = w[order[m - 1]];
        let mut min_col = tmp[m - 1];
        for r in (0..(m - 1)).rev() {
            let dx = x[order[r + 1] * d + u] - x[order[r] * d + u];
            rc += sw * dx;
            let val = tmp[r] + rc;
            e_marg[k_i * m + order[r]] = val;
            if val < min_col {
                min_col = val;
            }
            sw += w[order[r]];
        }
        e_u_star[k_i] = min_col;
    }

    if d == 1 {
        let mut bc = 0usize;
        for c in 1..m {
            if e_marg[c] < e_marg[bc] {
                bc = c;
            }
        }
        return (bc, e_marg[bc]);
    }

    let mut top_reorder: Vec<usize> = (0..k_top).collect();
    top_reorder.sort_by(|&a, &b| e_u_star[b].total_cmp(&e_u_star[a]));
    let old_top: Vec<usize> = coord_order[..k_top].to_vec();
    for (i, &ri) in top_reorder.iter().enumerate() {
        coord_order[i] = old_top[ri];
    }

    let mut lb_1d = vec![0.0f64; m];
    for c in 0..m {
        let mut mx = 0.0f64;
        for k_i in 0..k_top {
            let v = e_marg[k_i * m + c];
            if v > mx {
                mx = v;
            }
        }
        lb_1d[c] = mx;
    }

    let eps_tri = eps_scale * best_cost.max(1.0);
    let mut evaluated = vec![false; m];
    for &c in &w0_cands {
        evaluated[c] = true;
    }
    let mut surv_cands: Vec<usize> = (0..m)
        .filter(|&c| !evaluated[c] && lb_1d[c] <= best_cost + eps_tri)
        .collect();
    if surv_cands.is_empty() {
        return (best_idx, best_cost);
    }
    surv_cands.sort_by(|&a, &b| lb_1d[a].total_cmp(&lb_1d[b]));

    let mut row_score = vec![0.0f64; m_pos];
    for si in 0..m_pos {
        row_score[si] = w_pos[si] * (linf_f64(&x_pos_rel[si * d..(si + 1) * d], &c_rel) + 1e-12);
    }
    let mut row_order: Vec<usize> = (0..m_pos).collect();
    row_order.sort_by(|&a, &b| row_score[b].total_cmp(&row_score[a]));

    let mut x_pos_ord = vec![0.0f64; m_pos * d];
    let mut w_pos_ord = vec![0.0f64; m_pos];
    for (ri, &si) in row_order.iter().enumerate() {
        w_pos_ord[ri] = w_pos[si];
        for (ui, &u) in coord_order.iter().enumerate() {
            x_pos_ord[ri * d + ui] = x_pos[si * d + u];
        }
    }
    let mut x_cand_ord = vec![0.0f64; m * d];
    for c in 0..m {
        for (ui, &u) in coord_order.iter().enumerate() {
            x_cand_ord[c * d + ui] = x[c * d + u];
        }
    }

    let block_size = if d <= 64 { 16 } else { 32 };
    let batch_sz = 64usize;
    for chunk in surv_cands.chunks(batch_sz) {
        let batch_thr = best_cost + eps_scale * best_cost.max(1.0);
        let results: Vec<(bool, f64)> = chunk
            .par_iter()
            .map(|&c| {
                let cand_row = &x_cand_ord[c * d..(c + 1) * d];
                let mut d_run = vec![0.0f64; m_pos];
                let mut l_prev = 0.0f64;
                for u0 in (0..d).step_by(block_size) {
                    let u1 = (u0 + block_size).min(d);
                    let mut phi = l_prev;
                    for s in 0..m_pos {
                        let d_old = d_run[s];
                        let mut mx = d_old;
                        let s_row = &x_pos_ord[s * d..(s + 1) * d];
                        for u in u0..u1 {
                            let diff = (s_row[u] - cand_row[u]).abs();
                            if diff > mx {
                                mx = diff;
                            }
                        }
                        if mx > d_old {
                            d_run[s] = mx;
                            phi += w_pos_ord[s] * (mx - d_old);
                            if phi > batch_thr {
                                return (true, f64::INFINITY);
                            }
                        }
                    }
                    l_prev = phi;
                }
                let exact: f64 = w_pos_ord.iter().zip(d_run.iter()).map(|(&wi, &di)| wi * di).sum();
                (false, exact)
            })
            .collect();

        for (&c, &(pruned, cost)) in chunk.iter().zip(results.iter()) {
            if !pruned && (cost < best_cost || (cost == best_cost && c < best_idx)) {
                best_cost = cost;
                best_idx = c;
            }
        }
        if best_cost <= 0.0 {
            break;
        }
    }
    (best_idx, best_cost)
}

pub(crate) fn trimed_precomputed_raw(d_t: &[f64], m: usize, w: &[f64]) -> (usize, f64) {
    if m == 1 {
        return (0, w[0] * d_t[0]);
    }
    if m == 2 {
        let c0 = w[0] * d_t[0] + w[1] * d_t[1];
        let c1 = w[0] * d_t[2] + w[1] * d_t[3];
        return if c0 <= c1 { (0, c0) } else { (1, c1) };
    }
    if m <= 512 {
        let mut best = 0usize;
        let mut best_cost = f64::INFINITY;
        for c in 0..m {
            let col = &d_t[c * m..(c + 1) * m];
            let cost: f64 = w.iter().zip(col.iter()).map(|(&wi, &di)| wi * di).sum();
            if cost < best_cost {
                best_cost = cost;
                best = c;
            }
        }
        return (best, best_cost);
    }

    let total_w: f64 = w.iter().sum();
    let mut lb = vec![0.0f64; m];
    let mut active = vec![true; m];
    let mut best_idx: isize = -1;
    let mut best_cost = f64::INFINITY;
    let mut p = 0usize;
    for i in 1..m {
        if w[i] > w[p] {
            p = i;
        }
    }
    let mut pref_w = vec![0.0f64; m + 1];
    let mut pref_wd = vec![0.0f64; m + 1];

    loop {
        let d_p = &d_t[p * m..(p + 1) * m];
        let e_p: f64 = w.iter().zip(d_p.iter()).map(|(&wi, &di)| wi * di).sum();
        active[p] = false;
        if best_idx < 0 || e_p < best_cost {
            best_cost = e_p;
            best_idx = p as isize;
        }
        if best_cost <= 0.0 {
            break;
        }
        let prune_thr = best_cost + 1e-5 * total_w.max(best_cost).max(1.0);
        let nxt = trimed_prune_step(
            d_p,
            w,
            e_p,
            total_w,
            prune_thr,
            &mut lb,
            &mut active,
            &mut pref_w,
            &mut pref_wd,
        );
        if nxt < 0 {
            break;
        }
        p = nxt as usize;
    }

    (best_idx.max(0) as usize, best_cost)
}

pub(crate) fn trimed_features_internal_counted(
    x: &[f64],
    m: usize,
    d: usize,
    w: &[f64],
    metric: MetricKind,
    is_f32: bool,
    use_linf_bnb: bool,
) -> (usize, f64, u64) {
    if m == 1 {
        return (0, 0.0, 0);
    }
    if m == 2 {
        let x0 = &x[0..d];
        let x1 = &x[d..2 * d];
        let d01 = match metric {
            MetricKind::Manhattan => l1_f64(x0, x1),
            MetricKind::Chebyshev => linf_f64(x0, x1),
            _ => l2_f64(x0, x1),
        };
        let c0 = w[1] * d01;
        let c1 = w[0] * d01;
        return if c0 <= c1 { (0, c0, 1) } else { (1, c1, 1) };
    }

    if use_linf_bnb && metric == MetricKind::Chebyshev && (m > 512 || (m > 128 && d >= 64)) {
        let (idx, cost) = chebyshev_bnb_1medoid_core(x, m, d, w, is_f32);
        return (idx, cost, (m.saturating_mul(m)) as u64);
    }

    if m <= 512 {
        let (idx, cost) = exact_1medoid_small_features(x, m, d, w, metric);
        return (idx, cost, ((m * (m - 1)) / 2) as u64);
    }

    let total_w: f64 = w.iter().sum();
    let mut centroid = vec![0.0f64; d];
    for o in 0..m {
        let wo = w[o];
        let xo = &x[o * d..(o + 1) * d];
        for u in 0..d {
            centroid[u] += wo * xo[u];
        }
    }
    for u in 0..d {
        centroid[u] /= total_w;
    }

    let mut p = 0usize;
    let mut best_cent_d = f64::INFINITY;
    for o in 0..m {
        let xo = &x[o * d..(o + 1) * d];
        let val = match metric {
            MetricKind::Manhattan => l1_f64(xo, &centroid),
            MetricKind::Chebyshev => linf_f64(xo, &centroid),
            _ => l2_sq_f64(xo, &centroid),
        };
        if val < best_cent_d {
            best_cent_d = val;
            p = o;
        }
    }

    let mut lb = vec![0.0f64; m];
    let mut active = vec![true; m];
    let mut best_idx: isize = -1;
    let mut best_cost = f64::INFINITY;
    let mut pref_w = vec![0.0f64; m + 1];
    let mut pref_wd = vec![0.0f64; m + 1];
    let mut d_p = vec![0.0f64; m];
    let mut evals = m as u64;

    loop {
        let xp = &x[p * d..(p + 1) * d];
        d_p.par_iter_mut().enumerate().for_each(|(o, dst)| {
            if o == p {
                *dst = 0.0;
            } else {
                let xo = &x[o * d..(o + 1) * d];
                *dst = match metric {
                    MetricKind::Manhattan => l1_f64(xo, xp),
                    MetricKind::Chebyshev => linf_f64(xo, xp),
                    _ => l2_f64(xo, xp),
                }
                .max(0.0);
            }
        });
        evals += (m - 1) as u64;

        let e_p: f64 = w.iter().zip(d_p.iter()).map(|(&wi, &di)| wi * di).sum();
        active[p] = false;
        if best_idx < 0 || e_p < best_cost {
            best_cost = e_p;
            best_idx = p as isize;
        }
        if best_cost <= 0.0 {
            break;
        }
        let prune_thr = best_cost + 1e-12 * best_cost.max(1.0);
        let nxt = trimed_prune_step(
            &d_p,
            w,
            e_p,
            total_w,
            prune_thr,
            &mut lb,
            &mut active,
            &mut pref_w,
            &mut pref_wd,
        );
        if nxt < 0 {
            break;
        }
        p = nxt as usize;
    }

    (best_idx.max(0) as usize, best_cost, evals)
}

pub(crate) fn trimed_features_internal(
    x: &[f64],
    m: usize,
    d: usize,
    w: &[f64],
    metric: MetricKind,
    is_f32: bool,
    use_linf_bnb: bool,
) -> (usize, f64) {
    let (idx, cost, _) = trimed_features_internal_counted(x, m, d, w, metric, is_f32, use_linf_bnb);
    (idx, cost)
}

/// Internal `trimed_1medoid` helper operating on an already-validated certified `DistanceProvider`.
pub fn trimed_1medoid_provider(
    provider: &DistanceProvider,
    weights: &[f64],
    input_is_f32: bool,
    use_linf_bnb: bool,
) -> (usize, f64) {
    if provider.is_precomputed {
        if let Some(d_t) = provider.d_t_slice() {
            return trimed_precomputed_raw(d_t, provider.n, weights);
        }
    }
    trimed_features_internal(
        &provider.x_f64,
        provider.n,
        provider.d,
        weights,
        provider.metric,
        input_is_f32,
        use_linf_bnb,
    )
}

/// Standalone `trimed_1medoid` API matching `fast_kmedoids.pruning.trimed_1medoid`.
/// Strictly gated on certified AssumptionClass::A1 (`euclidean`, `manhattan`, `chebyshev`, or certified `precomputed`).
pub fn trimed_1medoid(
    data_f64: Option<&[f64]>,
    data_f32: Option<&[f32]>,
    n: usize,
    d: usize,
    metric: MetricKind,
    is_metric: bool,
    weights: Option<&[f64]>,
) -> Result<(usize, f64), FastMedoidError> {
    if !is_metric {
        return Err(FastMedoidError::InvalidParameter(format!(
            "trimed_1medoid requires a certified metric (is_metric=True); got metric='{}', is_metric=False",
            metric.as_str()
        )));
    }
    if metric == MetricKind::Precomputed {
        let raw = data_f64.ok_or_else(|| {
            FastMedoidError::InvalidParameter("Precomputed D must be float64".to_string())
        })?;
        let d_mat = validate_dissimilarity_matrix(raw, n)?;
        let (certified, ac) = validate_metric_certification(metric, Some(true), Some(&d_mat), n, true)?;
        if !certified || ac != AssumptionClass::A1 {
            return Err(FastMedoidError::InvalidParameter(
                "trimed_1medoid requires a certified metric".to_string(),
            ));
        }
        let w = validate_weights(weights, n)?;
        let provider = DistanceProvider::from_precomputed(&d_mat, n, certified, ac);
        return Ok(trimed_precomputed_raw(provider.d_t_slice().unwrap(), n, &w));
    }

    let (certified, ac) = validate_metric_certification(metric, Some(true), None, n, false)?;
    if !certified || ac != AssumptionClass::A1 {
        return Err(FastMedoidError::InvalidParameter(
            "trimed_1medoid requires a certified metric".to_string(),
        ));
    }
    let w = validate_weights(weights, n)?;

    let dedup = if let Some(raw64) = data_f64 {
        validate_features_f64(raw64, n, d)?;
        if n == 1 {
            return Ok((0, 0.0));
        }
        deduplicate_weighted_rows_f64(raw64, n, d, &w)
    } else if let Some(raw32) = data_f32 {
        validate_features_f32(raw32, n, d)?;
        if n == 1 {
            return Ok((0, 0.0));
        }
        deduplicate_weighted_rows_f32(raw32, n, d, &w)
    } else {
        return Err(FastMedoidError::InvalidParameter(
            "Missing feature matrix data".to_string(),
        ));
    };

    if dedup.u == 1 {
        return Ok((dedup.first_idx[0], 0.0));
    }

    let is_f32 = matches!(dedup.features, ValidatedFeatures::F32 { .. });
    let x_u = dedup.features.to_f64_vec();
    let (best_u, best_cost) = trimed_features_internal(&x_u, dedup.u, d, &dedup.w_unique, metric, is_f32, true);
    let _ = PrecisionMode::F64;
    Ok((dedup.first_idx[best_u], best_cost))
}

/// Exact $O(nd)$ 1-medoid solver for `SqEuclidean` (Theorem 8(2i)) and `Cosine` (Theorem 8(2ii)) (`BUG-S2-04`).
pub(crate) fn exact_1medoid_sqeuclidean_or_cosine(
    provider: &DistanceProvider,
    weights: &[f64],
) -> (usize, f64) {
    let n = provider.n;
    let d = provider.d;
    if n <= 1 {
        return (0, 0.0);
    }
    provider.add_evals((2 * n) as u64);
    let use_par = n.saturating_mul(d) >= 100_000;

    match provider.metric {
        MetricKind::SqEuclidean => {
            let w_sum: f64 = weights.iter().copied().sum();
            if w_sum <= 0.0 || !w_sum.is_finite() {
                return (0, 0.0);
            }
            let x = &provider.x_f64;
            let ref0 = &x[0..d];
            let mut mu = if use_par {
                (0..n)
                    .into_par_iter()
                    .fold(
                        || vec![0.0f64; d],
                        |mut acc, o| {
                            let wo = weights[o];
                            if wo != 0.0 {
                                let row = &x[o * d..(o + 1) * d];
                                for u in 0..d {
                                    acc[u] += wo * (row[u] - ref0[u]);
                                }
                            }
                            acc
                        },
                    )
                    .reduce(
                        || vec![0.0f64; d],
                        |mut a, b| {
                            for u in 0..d {
                                a[u] += b[u];
                            }
                            a
                        },
                    )
            } else {
                let mut acc = vec![0.0f64; d];
                for o in 0..n {
                    let wo = weights[o];
                    if wo != 0.0 {
                        let row = &x[o * d..(o + 1) * d];
                        for u in 0..d {
                            acc[u] += wo * (row[u] - ref0[u]);
                        }
                    }
                }
                acc
            };
            for u in 0..d {
                mu[u] = ref0[u] + mu[u] / w_sum;
            }

            let best_c = if use_par {
                let (idx, _) = (0..n)
                    .into_par_iter()
                    .map(|c| (c, l2_sq_f64(&x[c * d..(c + 1) * d], &mu)))
                    .reduce(
                        || (0usize, f64::INFINITY),
                        |a, b| {
                            if b.1 < a.1 || (b.1 == a.1 && b.0 < a.0) {
                                b
                            } else {
                                a
                            }
                        },
                    );
                idx
            } else {
                let mut best_c = 0usize;
                let mut best_d = f64::INFINITY;
                for c in 0..n {
                    let dist = l2_sq_f64(&x[c * d..(c + 1) * d], &mu);
                    if dist < best_d {
                        best_d = dist;
                        best_c = c;
                    }
                }
                best_c
            };

            let xc = &x[best_c * d..(best_c + 1) * d];
            let td: f64 = if use_par {
                (0..n)
                    .into_par_iter()
                    .map(|o| {
                        let wo = weights[o];
                        if wo == 0.0 || o == best_c {
                            0.0
                        } else {
                            wo * l2_sq_f64(&x[o * d..(o + 1) * d], xc).max(0.0)
                        }
                    })
                    .sum()
            } else {
                let mut sum = 0.0f64;
                for o in 0..n {
                    let wo = weights[o];
                    if wo != 0.0 && o != best_c {
                        sum += wo * l2_sq_f64(&x[o * d..(o + 1) * d], xc).max(0.0);
                    }
                }
                sum
            };
            (best_c, td)
        }
        MetricKind::Cosine => {
            let prep = provider.cosine.as_ref().unwrap();
            let mut w_tot = 0.0f64;
            let mut w_plus = 0.0f64;
            let mut first_zero: Option<usize> = None;
            let mut v_bar = vec![0.0f64; d];
            for o in 0..n {
                let wo = weights[o];
                w_tot += wo;
                if prep.zero_mask[o] {
                    if first_zero.is_none() {
                        first_zero = Some(o);
                    }
                } else {
                    w_plus += wo;
                    if wo != 0.0 {
                        let uo = prep.row(o);
                        for u in 0..d {
                            v_bar[u] += wo * uo[u];
                        }
                    }
                }
            }
            if w_tot <= 0.0 || !w_tot.is_finite() {
                return (0, 0.0);
            }

            let best_nz: Option<(usize, f64)> = if use_par {
                (0..n)
                    .into_par_iter()
                    .filter(|&g| !prep.zero_mask[g])
                    .map(|g| (g, dot_f64(prep.row(g), &v_bar)))
                    .reduce_with(|a, b| {
                        if b.1 > a.1 || (b.1 == a.1 && b.0 < a.0) {
                            b
                        } else {
                            a
                        }
                    })
            } else {
                let mut best: Option<(usize, f64)> = None;
                for g in 0..n {
                    if prep.zero_mask[g] {
                        continue;
                    }
                    let d_val = dot_f64(prep.row(g), &v_bar);
                    match best {
                        None => best = Some((g, d_val)),
                        Some((_, cur_d)) if d_val > cur_d => best = Some((g, d_val)),
                        _ => {}
                    }
                }
                best
            };

            let eval_cosine_td = |c: usize| -> f64 {
                if use_par {
                    (0..n)
                        .into_par_iter()
                        .map(|o| {
                            let wo = weights[o];
                            if wo == 0.0 {
                                0.0
                            } else {
                                wo * prep.cosine_pair(o, c)
                            }
                        })
                        .sum()
                } else {
                    let mut sum = 0.0f64;
                    for o in 0..n {
                        let wo = weights[o];
                        if wo != 0.0 {
                            sum += wo * prep.cosine_pair(o, c);
                        }
                    }
                    sum
                }
            };

            let Some((c_plus, max_dot)) = best_nz else {
                return (first_zero.unwrap_or(0), 0.0);
            };

            match first_zero {
                None => (c_plus, eval_cosine_td(c_plus)),
                Some(c_zero) => {
                    let e_plus = w_tot - max_dot;
                    let e_zero = w_plus;
                    if (e_zero - e_plus).abs() <= 1e-12 * w_tot.max(1.0) {
                        let td_plus = eval_cosine_td(c_plus);
                        let td_zero = eval_cosine_td(c_zero);
                        if td_zero < td_plus || (td_zero == td_plus && c_zero < c_plus) {
                            (c_zero, td_zero)
                        } else {
                            (c_plus, td_plus)
                        }
                    } else if e_zero < e_plus {
                        (c_zero, eval_cosine_td(c_zero))
                    } else {
                        (c_plus, eval_cosine_td(c_plus))
                    }
                }
            }
        }
        _ => unreachable!("exact_1medoid_sqeuclidean_or_cosine called for non-A2 metric"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bug_s2_04_exact_1medoid_sqeuclidean_and_cosine() {
        // 1. SqEuclidean across sizes (including 1e5 DC offset and zero-weight rows)
        for &n in &[1usize, 2, 17, 500] {
            let d = 12usize;
            let mut rng = FastRng::from_seed(101 + n as u64);
            let x: Vec<f64> = (0..n * d)
                .map(|_| 1e5 + rng.next_f64() * 4.0 - 2.0)
                .collect();
            let weights: Vec<f64> = (0..n)
                .map(|i| if i % 4 == 0 && n > 1 { 0.0 } else { 1.0 + (i % 3) as f64 })
                .collect();
            let prov = DistanceProvider::from_features(
                &ValidatedFeatures::F64 { data: x, n, d },
                MetricKind::SqEuclidean,
                false,
                AssumptionClass::A2,
                true,
                PrecisionMode::Auto,
                false,
                0.4,
            );
            let mut abl = AblationConfig::default();
            abl.use_snapping = false;
            let cfg = RegimeConfig::default();
            let mut rng_s = FastRng::from_seed(0);
            let res = solve_regime0_with_options(&prov, 1, &weights, false, &cfg, &abl, &mut rng_s)
                .unwrap();
            let expected_regime = if n == 1 {
                "regime0_k_eq_n"
            } else if n == 2 {
                "regime0_k_eq_n_minus_1"
            } else {
                "regime0_k_eq_1"
            };
            assert_eq!(res.regime_used, expected_regime);
            let (direct_c, direct_td) = exact_1medoid_sqeuclidean_or_cosine(&prov, &weights);
            if n > 2 {
                assert_eq!(res.medoid_indices, vec![direct_c as i64]);
            }
            assert!((direct_td - res.total_deviation).abs() <= 1e-8 * res.total_deviation.max(1.0));
            if n > 1 {
                assert!(res.n_distance_evals <= (2 * n) as u64);
            }
            let costs = prov.one_medoid_costs(&weights);
            let best_cost = costs.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(
                (res.total_deviation - best_cost).abs() <= 1e-8 * best_cost.max(1.0),
                "SqEuclidean n={n}: got={}, best={best_cost}",
                res.total_deviation
            );
        }

        // 2. Cosine: all zero-norm, mixed where zero-norm beats non-zero, and near-tie
        {
            let d = 4usize;
            // Opposite unit vectors with heavy zero-norm row (index 0)
            // E(zero) = w_1 + w_2 = 2.0; E(+x) = 1.0 + 0.0 + 2.0 = 3.0 -> zero-norm wins!
            let x = vec![
                0.0, 0.0, 0.0, 0.0,
                1.0, 0.0, 0.0, 0.0,
                -1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, -1.0, 0.0, 0.0,
            ];
            let weights = vec![5.0, 1.0, 1.0, 1.0, 1.0];
            let prov = DistanceProvider::from_features(
                &ValidatedFeatures::F64 { data: x, n: 5, d },
                MetricKind::Cosine,
                false,
                AssumptionClass::A2,
                true,
                PrecisionMode::F64,
                false,
                0.4,
            );
            let res = solve_regime0(&prov, 1, &weights, false).unwrap();
            assert_eq!(res.medoid_indices, vec![0]);
            assert!((res.total_deviation - 4.0).abs() <= 1e-12);
        }

        // All zero-norm rows
        {
            let x = vec![0.0; 6 * 8];
            let weights = vec![1.0; 6];
            let prov = DistanceProvider::from_features(
                &ValidatedFeatures::F64 { data: x, n: 6, d: 8 },
                MetricKind::Cosine,
                false,
                AssumptionClass::A2,
                true,
                PrecisionMode::F64,
                false,
                0.4,
            );
            let res = solve_regime0(&prov, 1, &weights, false).unwrap();
            assert_eq!(res.medoid_indices, vec![0]);
            assert_eq!(res.total_deviation, 0.0);
        }

        // Random Cosine parity vs brute-force one_medoid_costs
        {
            let n = 120usize;
            let d = 64usize;
            let mut rng = FastRng::from_seed(303);
            let mut x: Vec<f64> = (0..n * d).map(|_| rng.next_f64() * 2.0 - 1.0).collect();
            x[0..d].fill(0.0);
            let weights: Vec<f64> = (0..n).map(|i| 0.5 + (i % 7) as f64).collect();
            let prov = DistanceProvider::from_features(
                &ValidatedFeatures::F64 { data: x, n, d },
                MetricKind::Cosine,
                false,
                AssumptionClass::A2,
                true,
                PrecisionMode::Auto,
                false,
                0.4,
            );
            let res = solve_regime0(&prov, 1, &weights, false).unwrap();
            assert!(res.n_distance_evals <= (2 * n) as u64);
            let costs = prov.one_medoid_costs(&weights);
            let best_cost = costs.iter().copied().fold(f64::INFINITY, f64::min);
            assert!((res.total_deviation - best_cost).abs() <= 1e-10 * best_cost.max(1.0));
        }
    }

    #[test]
    fn bug_s2_05_k_eq_n_minus_1_nonzero_diag_exact_and_fast() {
        // Asymmetric, non-zero-diagonal precomputed matrices with D[o,o] < min_{c!=o} and D[o,o] > min_{c!=o}, plus ties
        for &n in &[4usize, 15, 37] {
            let mut rng = FastRng::from_seed(500 + n as u64);
            let mut d_mat = vec![0.0f64; n * n];
            for o in 0..n {
                for c in 0..n {
                    d_mat[o * n + c] = if o == c {
                        if o % 2 == 0 { 0.25 } else { 5.0 }
                    } else {
                        ((o * 11 + c * 17) % 13) as f64 * 0.3 + rng.next_f64() * 0.05 + 0.4
                    };
                }
            }
            let weights: Vec<f64> = (0..n)
                .map(|i| if i % 5 == 0 { 0.0 } else { 1.0 + (i % 4) as f64 })
                .collect();
            let prov = DistanceProvider::from_precomputed(&d_mat, n, false, AssumptionClass::A3);
            let res = solve_regime0(&prov, n - 1, &weights, false).unwrap();

            // Brute-force O(n^3) reference
            let mut best_r = 0usize;
            let mut best_td = f64::INFINITY;
            for r in 0..n {
                let mut td = 0.0f64;
                for o in 0..n {
                    let mut mn = f64::INFINITY;
                    for c in 0..n {
                        if c != r && d_mat[o * n + c] < mn {
                            mn = d_mat[o * n + c];
                        }
                    }
                    td += weights[o] * mn;
                }
                if td < best_td {
                    best_td = td;
                    best_r = r;
                }
            }
            let expected_meds: Vec<i64> = (0..n).filter(|&i| i != best_r).map(|i| i as i64).collect();
            assert_eq!(res.medoid_indices, expected_meds, "medoids mismatch for n={n}");
            assert!(
                (res.total_deviation - best_td).abs() <= 1e-12,
                "td mismatch for n={n}: got={}, ref={best_td}",
                res.total_deviation
            );
        }

        // Large n = 1500 scaling smoke test (must complete in milliseconds, not O(n^3))
        let n_big = 1500usize;
        let mut d_big = vec![2.0f64; n_big * n_big];
        for i in 0..n_big {
            d_big[i * n_big + i] = 0.5;
            d_big[i * n_big + ((i + 1) % n_big)] = 0.1;
        }
        let w_big = vec![1.0f64; n_big];
        let prov_big = DistanceProvider::from_precomputed(&d_big, n_big, false, AssumptionClass::A3);
        let res_big = solve_regime0(&prov_big, n_big - 1, &w_big, false).unwrap();
        assert_eq!(res_big.medoid_indices.len(), n_big - 1);
    }
}
