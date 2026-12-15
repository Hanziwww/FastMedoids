// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Stage C: Full-X geometric, coordinate-median, exact L_inf B&B, zero-norm-safe cosine r<=2
//! snapping (`snap_clusters_to_medoids`) and batched exact 1-medoid kernels (`batched_1medoid_exact`).

use rayon::prelude::*;

use crate::distance::DistanceProvider;
use crate::regime0::{
    chebyshev_bnb_1medoid_core, exact_1medoid_small_features, trimed_features_internal,
    trimed_precomputed_raw,
};
use crate::rng::FastRng;
use crate::simd::{dot_f64, l1_f64, l2_f64, l2_sq_f64};
use crate::types::{AssumptionClass, FastMedoidError, MetricKind, PrecisionMode, SolveInput};
use crate::validation::{
    deduplicate_weighted_rows_f64, validate_dissimilarity_matrix, validate_features_f32,
    validate_features_f64, validate_k, validate_metric_certification, validate_weights,
    ValidatedFeatures,
};

/// Exact high-d Chebyshev (L_inf) 1-medoid solver via coordinate-space B&B (Theorem 11).
pub fn chebyshev_bnb_1medoid(
    x: &[f64],
    m: usize,
    d: usize,
    w: &[f64],
    is_f32: bool,
) -> Result<(usize, f64), FastMedoidError> {
    validate_features_f64(x, m, d)?;
    let w_v = validate_weights(Some(w), m)?;
    Ok(chebyshev_bnb_1medoid_core(x, m, d, &w_v, is_f32))
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Iterative 3-way randomized quickselect for exact 1D weighted median (`O(m)` expected).
/// Requires `!buf.is_empty()`, all weights `> 0.0`, and `half_w > 0.0`.
fn select_weighted_median_1d(buf: &mut [(f64, f64)], half_w: f64, seed: u64) -> f64 {
    let mut rng_state = seed;
    let mut lo = 0usize;
    let mut hi = buf.len();
    let mut prefix_w = 0.0f64;

    loop {
        if lo + 1 >= hi {
            return buf[lo].0;
        }
        let span = hi - lo;
        let p_idx = lo + (splitmix64(&mut rng_state) as usize) % span;
        let pivot = buf[p_idx].0;

        let mut lt = lo;
        let mut i = lo;
        let mut gt = hi;
        while i < gt {
            match buf[i].0.total_cmp(&pivot) {
                std::cmp::Ordering::Less => {
                    buf.swap(i, lt);
                    lt += 1;
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    gt -= 1;
                    buf.swap(i, gt);
                }
                std::cmp::Ordering::Equal => {
                    i += 1;
                }
            }
        }

        let w_lt: f64 = buf[lo..lt].iter().map(|&(_, w)| w).sum();
        if prefix_w + w_lt >= half_w {
            if lt > lo {
                hi = lt;
                continue;
            }
            return pivot;
        }
        let w_eq: f64 = buf[lt..gt].iter().map(|&(_, w)| w).sum();
        if prefix_w + w_lt + w_eq >= half_w || gt >= hi {
            return pivot;
        }
        prefix_w += w_lt + w_eq;
        lo = gt;
    }
}

/// Exact weighted L1 coordinate-wise median (`x_cluster` is `m x d`, `weights` has length `m`).
pub fn coordinate_median(x_cluster: &[f64], m: usize, d: usize, weights: &[f64]) -> Vec<f64> {
    debug_assert_eq!(x_cluster.len(), m * d);
    debug_assert_eq!(weights.len(), m);
    if m == 0 || d == 0 {
        return vec![0.0; d];
    }
    if m == 1 {
        return x_cluster[..d].to_vec();
    }
    let total_w: f64 = weights.iter().copied().sum();
    let half_w = 0.5 * total_w;

    let min_dim_val = |u: usize| -> f64 {
        let mut best = x_cluster[u];
        for o in 1..m {
            let v = x_cluster[o * d + u];
            if v.total_cmp(&best) == std::cmp::Ordering::Less {
                best = v;
            }
        }
        best
    };

    let calc_dim = |u: usize, buf: &mut Vec<(f64, f64)>| -> f64 {
        if !(half_w > 0.0) {
            return min_dim_val(u);
        }
        buf.clear();
        for o in 0..m {
            let wo = weights[o];
            if wo > 0.0 {
                buf.push((x_cluster[o * d + u], wo));
            }
        }
        if buf.is_empty() {
            return min_dim_val(u);
        }
        if buf.len() == 1 {
            return buf[0].0;
        }
        let seed = 0x9E37_79B9_7F4A_7C15u64 ^ ((u as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        select_weighted_median_1d(buf, half_w, seed)
    };

    if m.saturating_mul(d) >= 16_384 {
        (0..d)
            .into_par_iter()
            .map_init(|| Vec::with_capacity(m), |buf, u| calc_dim(u, buf))
            .collect()
    } else {
        let mut buf = Vec::with_capacity(m);
        (0..d).map(|u| calc_dim(u, &mut buf)).collect()
    }
}

/// Vardi-Zhang (2000) regularized Weiszfeld IRLS geometric median for L2 (`x_cluster` is `m x d`).
pub fn weiszfeld_geometric_median(
    x_cluster: &[f64],
    m: usize,
    d: usize,
    weights: &[f64],
    tol: f64,
    max_iter: usize,
) -> Vec<f64> {
    debug_assert_eq!(x_cluster.len(), m * d);
    debug_assert_eq!(weights.len(), m);
    if m == 0 || d == 0 {
        return vec![0.0; d];
    }
    if m == 1 {
        return x_cluster[..d].to_vec();
    }

    let w_tot: f64 = weights.iter().copied().sum();
    if w_tot <= 0.0 || !w_tot.is_finite() {
        return x_cluster[..d].to_vec();
    }
    let ref0 = &x_cluster[..d];
    let mut mu = vec![0.0f64; d];
    for o in 0..m {
        let wo = weights[o];
        if wo == 0.0 {
            continue;
        }
        let row = &x_cluster[o * d..(o + 1) * d];
        for u in 0..d {
            mu[u] += wo * (row[u] - ref0[u]);
        }
    }
    for u in 0..d {
        mu[u] = ref0[u] + mu[u] / w_tot;
    }

    let scale: f64 = if m.saturating_mul(d) >= 16_384 {
        (0..m)
            .into_par_iter()
            .map(|o| l2_f64(&x_cluster[o * d..(o + 1) * d], &mu))
            .reduce(|| 0.0f64, f64::max)
    } else {
        let mut mx = 0.0f64;
        for o in 0..m {
            let v = l2_f64(&x_cluster[o * d..(o + 1) * d], &mu);
            if v > mx {
                mx = v;
            }
        }
        mx
    };

    if scale == 0.0 {
        return mu;
    }

    let tau0 = 1e-12 * scale;
    let coord_med = coordinate_median(x_cluster, m, d, weights);

    let eval_l2_obj = |z_vec: &[f64]| -> f64 {
        if m.saturating_mul(d) >= 16_384 {
            (0..m)
                .into_par_iter()
                .map(|o| {
                    let wo = weights[o];
                    if wo == 0.0 {
                        0.0
                    } else {
                        wo * l2_f64(&x_cluster[o * d..(o + 1) * d], z_vec)
                    }
                })
                .sum()
        } else {
            let mut tot = 0.0f64;
            for o in 0..m {
                let wo = weights[o];
                if wo != 0.0 {
                    tot += wo * l2_f64(&x_cluster[o * d..(o + 1) * d], z_vec);
                }
            }
            tot
        }
    };

    let f_mu = eval_l2_obj(&mu);
    let f_coord = eval_l2_obj(&coord_med);
    let mut z = if f_coord <= f_mu { coord_med } else { mu };
    let use_par = m.saturating_mul(d) >= 32_768;
    let mut grad_sum = vec![0.0f64; d];

    for _ in 0..max_iter.max(1) {
        let (eta, sum_inv) = if use_par {
            let chunk_sz = ((m + 15) / 16).max(256);
            let partials: Vec<(f64, f64, Vec<f64>)> = (0..m)
                .step_by(chunk_sz)
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|r0| {
                    let r1 = (r0 + chunk_sz).min(m);
                    let mut l_eta = 0.0f64;
                    let mut l_inv = 0.0f64;
                    let mut l_grad = vec![0.0f64; d];
                    for o in r0..r1 {
                        let row = &x_cluster[o * d..(o + 1) * d];
                        let dist = l2_f64(row, &z);
                        let wo = weights[o];
                        if dist <= tau0 {
                            l_eta += wo;
                        } else if wo != 0.0 {
                            let inv_d = wo / dist;
                            l_inv += inv_d;
                            for u in 0..d {
                                l_grad[u] += inv_d * (row[u] - z[u]);
                            }
                        }
                    }
                    (l_eta, l_inv, l_grad)
                })
                .collect();
            grad_sum.fill(0.0);
            let mut tot_eta = 0.0f64;
            let mut tot_inv = 0.0f64;
            for (le, li, lg) in partials {
                tot_eta += le;
                tot_inv += li;
                for u in 0..d {
                    grad_sum[u] += lg[u];
                }
            }
            (tot_eta, tot_inv)
        } else {
            grad_sum.fill(0.0);
            let mut eta = 0.0f64;
            let mut sum_inv = 0.0f64;
            for o in 0..m {
                let row = &x_cluster[o * d..(o + 1) * d];
                let dist = l2_f64(row, &z);
                let wo = weights[o];
                if dist <= tau0 {
                    eta += wo;
                } else if wo != 0.0 {
                    let inv_d = wo / dist;
                    sum_inv += inv_d;
                    for u in 0..d {
                        grad_sum[u] += inv_d * (row[u] - z[u]);
                    }
                }
            }
            (eta, sum_inv)
        };

        if sum_inv <= 0.0 {
            return z;
        }
        let r_z = dot_f64(&grad_sum, &grad_sum).sqrt();
        if r_z <= eta {
            return z;
        }
        let gamma = eta / r_z;
        let coeff = (1.0 - gamma) / sum_inv;
        let mut step_sq = 0.0f64;
        for u in 0..d {
            let dz = coeff * grad_sum[u];
            z[u] += dz;
            step_sq += dz * dz;
        }
        if step_sq.sqrt() <= tol * scale {
            break;
        }
    }
    z
}

/// Provider-reusing CSR-packed exact 1-medoid kernel (strict A1, zero copy of `x_f64`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn batched_1medoid_exact_with_provider(
    provider: &DistanceProvider,
    offsets: &[usize],
    ordered_idx: &[usize],
    weights: &[f64],
    max_cluster_size: usize,
    fallback_trimed: bool,
    use_linf_bnb: bool,
    input_is_f32: bool,
) -> Result<(Vec<i64>, Vec<f64>, Vec<bool>), FastMedoidError> {
    if max_cluster_size == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "max_cluster_size must be >= 1".to_string(),
        ));
    }
    if !provider.certified || provider.assumption_class != AssumptionClass::A1 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "batched_1medoid_exact requires a certified A1 metric; got metric='{}'",
            provider.metric.as_str()
        )));
    }
    if offsets.is_empty() || offsets[0] != 0 {
        return Err(FastMedoidError::InvalidParameter(
            "offsets must be non-empty and start at 0".to_string(),
        ));
    }
    for win in offsets.windows(2) {
        if win[1] < win[0] {
            return Err(FastMedoidError::InvalidParameter(
                "offsets must be non-decreasing".to_string(),
            ));
        }
    }
    let total_used = *offsets.last().unwrap();
    if total_used > ordered_idx.len() {
        return Err(FastMedoidError::InvalidParameter(
            "offsets[-1] exceeds ordered_idx length".to_string(),
        ));
    }
    let n = provider.n;
    if weights.len() != n {
        return Err(FastMedoidError::InvalidParameter(format!(
            "weights length {} does not match n={n}",
            weights.len()
        )));
    }
    if ordered_idx[..total_used].iter().any(|&idx| idx >= n) {
        return Err(FastMedoidError::InvalidParameter(
            "ordered_idx contains out-of-range point indices".to_string(),
        ));
    }
    let k = offsets.len() - 1;
    let d = provider.d;

    let results: Vec<(i64, f64, bool)> = (0..k)
        .into_par_iter()
        .map(|j| {
            let s = offsets[j];
            let e = offsets[j + 1];
            let m_j = e - s;
            if m_j == 0 {
                return (-1, f64::NAN, false);
            }
            let members = &ordered_idx[s..e];
            if m_j == 1 {
                let g = members[0];
                let cost = if provider.is_precomputed {
                    weights[g] * provider.pair_raw(g, g)
                } else {
                    0.0
                };
                return (g as i64, cost, true);
            }
            if m_j > max_cluster_size && !fallback_trimed {
                return (-1, f64::NAN, false);
            }

            let w_m: Vec<f64> = members.iter().map(|&idx| weights[idx]).collect();
            let w_m_sum: f64 = w_m.iter().copied().sum();
            if w_m_sum <= 0.0 {
                return (members[0] as i64, 0.0, true);
            }

            if provider.is_precomputed {
                let mut d_sub = vec![0.0f64; m_j * m_j];
                if let Some(d_t) = provider.d_t_slice() {
                    for (cj, &gc) in members.iter().enumerate() {
                        for (ri, &gr) in members.iter().enumerate() {
                            d_sub[cj * m_j + ri] = d_t[gc * n + gr];
                        }
                    }
                } else {
                    for (cj, &gc) in members.iter().enumerate() {
                        for (ri, &gr) in members.iter().enumerate() {
                            d_sub[cj * m_j + ri] = provider.pair_raw(gr, gc);
                        }
                    }
                }
                provider.add_evals((m_j * m_j) as u64);
                let (loc, cost) = trimed_precomputed_raw(&d_sub, m_j, &w_m);
                (members[loc] as i64, cost, true)
            } else {
                let mut x_m = vec![0.0f64; m_j * d];
                for (ri, &gr) in members.iter().enumerate() {
                    x_m[ri * d..(ri + 1) * d].copy_from_slice(&provider.x_f64[gr * d..(gr + 1) * d]);
                }
                if m_j <= max_cluster_size {
                    provider.add_evals(((m_j * (m_j - 1)) / 2) as u64);
                    let (loc, cost) = exact_1medoid_small_features(&x_m, m_j, d, &w_m, provider.metric);
                    (members[loc] as i64, cost, true)
                } else {
                    provider.add_evals((m_j * m_j) as u64);
                    let dedup = deduplicate_weighted_rows_f64(&x_m, m_j, d, &w_m);
                    if dedup.u == 1 {
                        (members[dedup.first_idx[0]] as i64, 0.0, true)
                    } else if dedup.u < m_j {
                        let x_u = dedup.features.into_f64_vec();
                        let (lu, cost) = trimed_features_internal(
                            &x_u,
                            dedup.u,
                            d,
                            &dedup.w_unique,
                            provider.metric,
                            input_is_f32,
                            use_linf_bnb,
                        );
                        (members[dedup.first_idx[lu]] as i64, cost, true)
                    } else {
                        let (loc, cost) = trimed_features_internal(
                            &x_m,
                            m_j,
                            d,
                            &w_m,
                            provider.metric,
                            input_is_f32,
                            use_linf_bnb,
                        );
                        (members[loc] as i64, cost, true)
                    }
                }
            }
        })
        .collect();

    let mut best_medoids = Vec::with_capacity(k);
    let mut best_costs = Vec::with_capacity(k);
    let mut handled_mask = Vec::with_capacity(k);
    for (m_id, cost, ok) in results {
        best_medoids.push(m_id);
        best_costs.push(cost);
        handled_mask.push(ok);
    }
    Ok((best_medoids, best_costs, handled_mask))
}

/// Single-kernel Rayon-parallel exact 1-medoid over CSR-packed clusters `(offsets, ordered_idx)`.
/// Strictly gated on certified A1 (`is_metric == true` and strict metric or certified `Precomputed`).
#[allow(clippy::too_many_arguments)]
pub fn batched_1medoid_exact(
    input: SolveInput<'_>,
    offsets: &[usize],
    ordered_idx: &[usize],
    metric: MetricKind,
    is_metric: bool,
    sample_weight: Option<&[f64]>,
    max_cluster_size: usize,
    fallback_trimed: bool,
    use_linf_bnb: bool,
) -> Result<(Vec<i64>, Vec<f64>, Vec<bool>), FastMedoidError> {
    if max_cluster_size == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "max_cluster_size must be >= 1".to_string(),
        ));
    }
    if !is_metric {
        return Err(FastMedoidError::InvalidParameter(format!(
            "batched_1medoid_exact requires a certified metric (is_metric=True); got metric='{}', is_metric=False",
            metric.as_str()
        )));
    }
    if offsets.is_empty() || offsets[0] != 0 {
        return Err(FastMedoidError::InvalidParameter(
            "offsets must be non-empty and start at 0".to_string(),
        ));
    }
    for win in offsets.windows(2) {
        if win[1] < win[0] {
            return Err(FastMedoidError::InvalidParameter(
                "offsets must be non-decreasing".to_string(),
            ));
        }
    }
    let total_used = *offsets.last().unwrap();
    if total_used > ordered_idx.len() {
        return Err(FastMedoidError::InvalidParameter(
            "offsets[-1] exceeds ordered_idx length".to_string(),
        ));
    }

    enum BatchedData<'a> {
        Precomputed { d_mat: Vec<f64>, n: usize },
        Features { x_f64: Vec<f64>, n: usize, d: usize, is_f32: bool },
        _Phantom(&'a ()),
    }

    let data_holder = match input {
        SolveInput::PrecomputedF64 { data, n } => {
            if metric != MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "PrecomputedF64 input requires metric='precomputed'".to_string(),
                ));
            }
            let d_mat = validate_dissimilarity_matrix(data, n)?;
            let (cert, ac) =
                validate_metric_certification(metric, Some(true), Some(&d_mat), n, true)?;
            if !cert || ac != AssumptionClass::A1 {
                return Err(FastMedoidError::InvalidParameter(
                    "batched_1medoid_exact requires a certified A1 metric".to_string(),
                ));
            }
            BatchedData::Precomputed { d_mat, n }
        }
        SolveInput::FeaturesF64 { data, n, d } => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f64(data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, Some(true), None, n, false)?;
            if !cert || ac != AssumptionClass::A1 {
                return Err(FastMedoidError::InvalidParameter(
                    "batched_1medoid_exact requires a certified A1 metric".to_string(),
                ));
            }
            BatchedData::Features {
                x_f64: data.to_vec(),
                n,
                d,
                is_f32: false,
            }
        }
        SolveInput::FeaturesF32 { data, n, d } => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f32(data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, Some(true), None, n, false)?;
            if !cert || ac != AssumptionClass::A1 {
                return Err(FastMedoidError::InvalidParameter(
                    "batched_1medoid_exact requires a certified A1 metric".to_string(),
                ));
            }
            BatchedData::Features {
                x_f64: data.iter().map(|&v| v as f64).collect(),
                n,
                d,
                is_f32: true,
            }
        }
    };

    let n = match &data_holder {
        BatchedData::Precomputed { n, .. } | BatchedData::Features { n, .. } => *n,
        BatchedData::_Phantom(_) => unreachable!(),
    };
    if ordered_idx[..total_used].iter().any(|&idx| idx >= n) {
        return Err(FastMedoidError::InvalidParameter(
            "ordered_idx contains out-of-range point indices".to_string(),
        ));
    }
    let w = validate_weights(sample_weight, n)?;
    let k = offsets.len() - 1;

    let results: Vec<(i64, f64, bool)> = (0..k)
        .into_par_iter()
        .map(|j| {
            let s = offsets[j];
            let e = offsets[j + 1];
            let m_j = e - s;
            if m_j == 0 {
                return (-1, f64::NAN, false);
            }
            let members = &ordered_idx[s..e];
            if m_j == 1 {
                let g = members[0];
                let cost = match &data_holder {
                    BatchedData::Precomputed { d_mat, n } => w[g] * d_mat[g * n + g],
                    BatchedData::Features { .. } => 0.0,
                    BatchedData::_Phantom(_) => unreachable!(),
                };
                return (g as i64, cost, true);
            }
            if m_j > max_cluster_size && !fallback_trimed {
                return (-1, f64::NAN, false);
            }

            let w_m: Vec<f64> = members.iter().map(|&idx| w[idx]).collect();
            let w_m_sum: f64 = w_m.iter().copied().sum();
            if w_m_sum <= 0.0 {
                return (members[0] as i64, 0.0, true);
            }

            match &data_holder {
                BatchedData::Precomputed { d_mat, n } => {
                    // d_sub column-major for trimed_precomputed_raw (symmetric A1)
                    let mut d_sub = vec![0.0f64; m_j * m_j];
                    for (cj, &gc) in members.iter().enumerate() {
                        for (ri, &gr) in members.iter().enumerate() {
                            d_sub[cj * m_j + ri] = d_mat[gr * n + gc];
                        }
                    }
                    let (loc, cost) = trimed_precomputed_raw(&d_sub, m_j, &w_m);
                    (members[loc] as i64, cost, true)
                }
                BatchedData::Features { x_f64, d, is_f32, .. } => {
                    let mut x_m = vec![0.0f64; m_j * d];
                    for (ri, &gr) in members.iter().enumerate() {
                        x_m[ri * d..(ri + 1) * d].copy_from_slice(&x_f64[gr * d..(gr + 1) * d]);
                    }
                    if m_j <= max_cluster_size {
                        let (loc, cost) = exact_1medoid_small_features(&x_m, m_j, *d, &w_m, metric);
                        (members[loc] as i64, cost, true)
                    } else {
                        let dedup = deduplicate_weighted_rows_f64(&x_m, m_j, *d, &w_m);
                        if dedup.u == 1 {
                            (members[dedup.first_idx[0]] as i64, 0.0, true)
                        } else if dedup.u < m_j {
                            let x_u = dedup.features.into_f64_vec();
                            let (lu, cost) = trimed_features_internal(
                                &x_u,
                                dedup.u,
                                *d,
                                &dedup.w_unique,
                                metric,
                                *is_f32,
                                use_linf_bnb,
                            );
                            (members[dedup.first_idx[lu]] as i64, cost, true)
                        } else {
                            let (loc, cost) = trimed_features_internal(
                                &x_m,
                                m_j,
                                *d,
                                &w_m,
                                metric,
                                *is_f32,
                                use_linf_bnb,
                            );
                            (members[loc] as i64, cost, true)
                        }
                    }
                }
                BatchedData::_Phantom(_) => unreachable!(),
            }
        })
        .collect();

    let mut best_medoids = Vec::with_capacity(k);
    let mut best_costs = Vec::with_capacity(k);
    let mut handled_mask = Vec::with_capacity(k);
    for (m_id, cost, ok) in results {
        best_medoids.push(m_id);
        best_costs.push(cost);
        handled_mask.push(ok);
    }
    Ok((best_medoids, best_costs, handled_mask))
}

fn select_best_candidate_from_provider(
    provider: &DistanceProvider,
    members: &[usize],
    w_m: &[f64],
    cands: &[usize],
) -> usize {
    let m = members.len();
    let nc = cands.len();
    let d_sub = provider.row_subset_cols_f64(members, cands);
    let mut costs = vec![0.0f64; nc];
    for ri in 0..m {
        let wr = w_m[ri];
        if wr == 0.0 {
            continue;
        }
        let row = &d_sub[ri * nc..(ri + 1) * nc];
        for cj in 0..nc {
            costs[cj] += wr * row[cj];
        }
    }
    let mut best_j = 0usize;
    let mut best_c = costs[0];
    for (cj, &val) in costs.iter().enumerate().skip(1) {
        if val < best_c {
            best_c = val;
            best_j = cj;
        }
    }
    cands[best_j]
}

fn top_r_to_center(
    x_all: &[f64],
    d: usize,
    members_avail: &[usize],
    center: &[f64],
    is_l1: bool,
    r: usize,
) -> Vec<usize> {
    let m = members_avail.len();
    let r_eff = r.min(m);
    if r_eff >= m {
        return members_avail.to_vec();
    }
    let mut dists: Vec<(f64, usize)> = members_avail
        .iter()
        .map(|&g| {
            let row = &x_all[g * d..(g + 1) * d];
            let dist = if is_l1 {
                l1_f64(row, center)
            } else {
                l2_sq_f64(row, center)
            };
            (dist, g)
        })
        .collect();
    dists.select_nth_unstable_by(r_eff - 1, |a, b| a.0.total_cmp(&b.0));
    dists[..r_eff].iter().map(|p| p.1).collect()
}

fn sample_up_to_64(members_avail: &[usize], cur_m: usize, cur_in_avail: bool, rng: &mut FastRng) -> Vec<usize> {
    if members_avail.len() <= 512 {
        return members_avail.to_vec();
    }
    let sample_n = 64.min(members_avail.len());
    let mut copy = members_avail.to_vec();
    for i in 0..sample_n {
        let j = i + rng.gen_range(copy.len() - i);
        copy.swap(i, j);
    }
    copy.truncate(sample_n);
    if cur_in_avail && !copy.contains(&cur_m) {
        copy.push(cur_m);
    }
    copy
}

/// Provider-reusing Stage C `snap_clusters_to_medoids` returning `k` unique indices in `[0, n)`.
#[allow(clippy::too_many_arguments)]
pub fn snap_clusters_to_medoids_with_provider(
    provider: &DistanceProvider,
    labels: &[usize],
    current_medoids: &[usize],
    weights: &[f64],
    top_r: usize,
    use_linf_bnb: bool,
    input_is_f32: bool,
    rng: &mut FastRng,
) -> Result<Vec<usize>, FastMedoidError> {
    snap_clusters_to_medoids_with_provider_targets(
        provider,
        labels,
        current_medoids,
        weights,
        top_r,
        use_linf_bnb,
        input_is_f32,
        rng,
        None,
    )
}

/// Selective Stage C `snap_clusters_to_medoids` snapping only `target_slots` (or all `0..k` if `None`),
/// preserving non-target `current_medoids` and guaranteeing `k` unique indices in `[0, n)`.
#[allow(clippy::too_many_arguments)]
pub fn snap_clusters_to_medoids_with_provider_targets(
    provider: &DistanceProvider,
    labels: &[usize],
    current_medoids: &[usize],
    weights: &[f64],
    top_r: usize,
    use_linf_bnb: bool,
    input_is_f32: bool,
    rng: &mut FastRng,
    target_slots: Option<&[usize]>,
) -> Result<Vec<usize>, FastMedoidError> {
    if top_r == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "top_r must be >= 1".to_string(),
        ));
    }
    let n = provider.n;
    let k = current_medoids.len();
    validate_k(k, n)?;
    if labels.len() != n {
        return Err(FastMedoidError::InvalidParameter(format!(
            "labels length {} does not match n={n}",
            labels.len()
        )));
    }
    if weights.len() != n {
        return Err(FastMedoidError::InvalidParameter(format!(
            "weights length {} does not match n={n}",
            weights.len()
        )));
    }
    let mut med_seen = vec![false; n];
    for &m in current_medoids {
        if m >= n || med_seen[m] {
            return Err(FastMedoidError::InvalidParameter(
                "current_medoids must contain k unique indices in [0, n)".to_string(),
            ));
        }
        med_seen[m] = true;
    }
    if labels.iter().any(|&lbl| lbl >= k) {
        return Err(FastMedoidError::InvalidParameter(format!(
            "labels entries must lie in [0, {k})"
        )));
    }

    let mut is_target = vec![false; k];
    let targets: Vec<usize> = if let Some(ts) = target_slots {
        let mut dedup = Vec::with_capacity(ts.len().min(k));
        for &slot in ts {
            if slot >= k {
                return Err(FastMedoidError::InvalidParameter(format!(
                    "target_slots entry {slot} out of bounds for k={k}"
                )));
            }
            if !is_target[slot] {
                is_target[slot] = true;
                dedup.push(slot);
            }
        }
        if dedup.is_empty() {
            return Ok(current_medoids.to_vec());
        }
        dedup
    } else {
        is_target.fill(true);
        (0..k).collect()
    };

    // Group only targeted cluster members in O(n)
    let t_len = targets.len();
    let mut slot_to_t = vec![usize::MAX; k];
    for (t_idx, &slot) in targets.iter().enumerate() {
        slot_to_t[slot] = t_idx;
    }
    let mut t_counts = vec![0usize; t_len];
    for &lbl in labels {
        let t = slot_to_t[lbl];
        if t != usize::MAX {
            t_counts[t] += 1;
        }
    }
    let mut t_starts = vec![0usize; t_len + 1];
    for t in 0..t_len {
        t_starts[t + 1] = t_starts[t] + t_counts[t];
    }
    let mut t_order = vec![0usize; t_starts[t_len]];
    let mut t_cursor = t_starts[..t_len].to_vec();
    for (o, &lbl) in labels.iter().enumerate() {
        let t = slot_to_t[lbl];
        if t != usize::MAX {
            t_order[t_cursor[t]] = o;
            t_cursor[t] += 1;
        }
    }

    let mut out_medoids = current_medoids.to_vec();
    let mut chosen = vec![false; n];
    for j in 0..k {
        if is_target[j] {
            out_medoids[j] = usize::MAX;
        } else {
            chosen[current_medoids[j]] = true;
        }
    }
    let mut empty_slots = Vec::new();
    let d = provider.d;

    // Pass 1: snap non-empty targeted clusters
    for (t, &j) in targets.iter().enumerate() {
        let members = &t_order[t_starts[t]..t_starts[t + 1]];
        if members.is_empty() {
            empty_slots.push(j);
            continue;
        }
        let members_avail: Vec<usize> = members.iter().copied().filter(|&o| !chosen[o]).collect();
        if members_avail.is_empty() {
            empty_slots.push(j);
            continue;
        }
        if members.len() == 1 {
            let m_idx = members_avail[0];
            out_medoids[j] = m_idx;
            chosen[m_idx] = true;
            continue;
        }

        let cur_m = current_medoids[j];
        let cur_in_avail = members_avail.contains(&cur_m);
        let w_m: Vec<f64> = members.iter().map(|&o| weights[o]).collect();
        let w_m_sum: f64 = w_m.iter().copied().sum();

        if w_m_sum <= 0.0 {
            let best_idx = if cur_in_avail { cur_m } else { members_avail[0] };
            out_medoids[j] = best_idx;
            chosen[best_idx] = true;
            continue;
        }

        let best_idx = match provider.metric {
            MetricKind::Precomputed => {
                if provider.certified && members_avail.len() == members.len() {
                    let m_j = members.len();
                    let d_sub = provider.row_subset_cols_f64(members, members);
                    // trimed_precomputed_raw expects column-major d_t[c * m_j + r]
                    let mut d_sub_cm = vec![0.0f64; m_j * m_j];
                    for r in 0..m_j {
                        for c in 0..m_j {
                            d_sub_cm[c * m_j + r] = d_sub[r * m_j + c];
                        }
                    }
                    let (local_best, _) = trimed_precomputed_raw(&d_sub_cm, m_j, &w_m);
                    members[local_best]
                } else {
                    let cands = sample_up_to_64(&members_avail, cur_m, cur_in_avail, rng);
                    select_best_candidate_from_provider(provider, members, &w_m, &cands)
                }
            }
            MetricKind::Chebyshev => {
                if provider.certified && members_avail.len() == members.len() {
                    let m_j = members.len();
                    let mut x_m = vec![0.0f64; m_j * d];
                    for (ri, &gr) in members.iter().enumerate() {
                        x_m[ri * d..(ri + 1) * d]
                            .copy_from_slice(&provider.x_f64[gr * d..(gr + 1) * d]);
                    }
                    let dedup = deduplicate_weighted_rows_f64(&x_m, m_j, d, &w_m);
                    if dedup.u == 1 {
                        members[dedup.first_idx[0]]
                    } else if dedup.u < m_j {
                        let x_u = dedup.features.into_f64_vec();
                        let (lu, _) = trimed_features_internal(
                            &x_u,
                            dedup.u,
                            d,
                            &dedup.w_unique,
                            MetricKind::Chebyshev,
                            input_is_f32,
                            use_linf_bnb,
                        );
                        members[dedup.first_idx[lu]]
                    } else {
                        let (loc, _) = trimed_features_internal(
                            &x_m,
                            m_j,
                            d,
                            &w_m,
                            MetricKind::Chebyshev,
                            input_is_f32,
                            use_linf_bnb,
                        );
                        members[loc]
                    }
                } else {
                    let cands = sample_up_to_64(&members_avail, cur_m, cur_in_avail, rng);
                    select_best_candidate_from_provider(provider, members, &w_m, &cands)
                }
            }
            MetricKind::Euclidean => {
                let m_j = members.len();
                let mut x_m = vec![0.0f64; m_j * d];
                for (ri, &gr) in members.iter().enumerate() {
                    x_m[ri * d..(ri + 1) * d]
                        .copy_from_slice(&provider.x_f64[gr * d..(gr + 1) * d]);
                }
                let g = weiszfeld_geometric_median(&x_m, m_j, d, &w_m, 1e-7, 30);
                let mut cands = top_r_to_center(&provider.x_f64, d, &members_avail, &g, false, top_r);
                if cur_in_avail && !cands.contains(&cur_m) {
                    cands.push(cur_m);
                }
                select_best_candidate_from_provider(provider, members, &w_m, &cands)
            }
            MetricKind::Manhattan => {
                let m_j = members.len();
                let mut x_m = vec![0.0f64; m_j * d];
                for (ri, &gr) in members.iter().enumerate() {
                    x_m[ri * d..(ri + 1) * d]
                        .copy_from_slice(&provider.x_f64[gr * d..(gr + 1) * d]);
                }
                let g = coordinate_median(&x_m, m_j, d, &w_m);
                let mut cands = top_r_to_center(&provider.x_f64, d, &members_avail, &g, true, top_r);
                if cur_in_avail && !cands.contains(&cur_m) {
                    cands.push(cur_m);
                }
                select_best_candidate_from_provider(provider, members, &w_m, &cands)
            }
            MetricKind::SqEuclidean => {
                let ref0 = &provider.x_f64[members[0] * d..(members[0] + 1) * d];
                let mut mu_j = vec![0.0f64; d];
                for (ri, &gr) in members.iter().enumerate() {
                    let wr = w_m[ri];
                    if wr == 0.0 {
                        continue;
                    }
                    let row = &provider.x_f64[gr * d..(gr + 1) * d];
                    for u in 0..d {
                        mu_j[u] += wr * (row[u] - ref0[u]);
                    }
                }
                for u in 0..d {
                    mu_j[u] = ref0[u] + mu_j[u] / w_m_sum;
                }
                let mut best_g = members_avail[0];
                let mut best_d = f64::INFINITY;
                for &g in &members_avail {
                    let dist = l2_sq_f64(&provider.x_f64[g * d..(g + 1) * d], &mu_j);
                    if dist < best_d {
                        best_d = dist;
                        best_g = g;
                    }
                }
                best_g
            }
            MetricKind::Cosine => {
                let prep = provider.cosine.as_ref().unwrap();
                let w_j = w_m_sum;
                let mut w_j_plus = 0.0f64;
                let mut v_bar = vec![0.0f64; d];
                for (ri, &gr) in members.iter().enumerate() {
                    let wr = w_m[ri];
                    if !prep.zero_mask[gr] {
                        w_j_plus += wr;
                        if wr != 0.0 {
                            let ur = prep.row(gr);
                            for u in 0..d {
                                v_bar[u] += wr * ur[u];
                            }
                        }
                    }
                }
                let nz_avail: Vec<usize> = members_avail
                    .iter()
                    .copied()
                    .filter(|&g| !prep.zero_mask[g])
                    .collect();
                let z_avail: Vec<usize> = members_avail
                    .iter()
                    .copied()
                    .filter(|&g| prep.zero_mask[g])
                    .collect();

                if nz_avail.is_empty() {
                    if cur_in_avail { cur_m } else { members_avail[0] }
                } else if z_avail.is_empty() {
                    let mut best_g = nz_avail[0];
                    let mut best_dot = f64::NEG_INFINITY;
                    for &g in &nz_avail {
                        let dt = dot_f64(prep.row(g), &v_bar);
                        if dt > best_dot {
                            best_dot = dt;
                            best_g = g;
                        }
                    }
                    best_g
                } else {
                    let mut c_plus = nz_avail[0];
                    let mut max_dot = f64::NEG_INFINITY;
                    for &g in &nz_avail {
                        let dt = dot_f64(prep.row(g), &v_bar);
                        if dt > max_dot {
                            max_dot = dt;
                            c_plus = g;
                        }
                    }
                    let c_zero = if cur_in_avail && prep.zero_mask[cur_m] {
                        cur_m
                    } else {
                        z_avail[0]
                    };
                    let e_plus = w_j - max_dot;
                    let e_zero = w_j_plus;
                    if (e_zero - e_plus).abs() <= 1e-12 * w_j.max(1.0) {
                        select_best_candidate_from_provider(
                            provider,
                            members,
                            &w_m,
                            &[c_plus, c_zero],
                        )
                    } else if e_zero < e_plus {
                        c_zero
                    } else {
                        c_plus
                    }
                }
            }
        };

        out_medoids[j] = best_idx;
        chosen[best_idx] = true;
    }

    // Pass 2: re-seed empty/collapsed clusters to unchosen points maximizing w_o * d1(o)
    if !empty_slots.is_empty() {
        let valid_meds: Vec<usize> = out_medoids
            .iter()
            .copied()
            .filter(|&m| m != usize::MAX)
            .collect();
        if valid_meds.is_empty() {
            for (slot_pos, j) in empty_slots.into_iter().enumerate() {
                out_medoids[j] = slot_pos;
            }
            return Ok(out_medoids);
        }

        let (_, _, mut d1, _) = provider.nearest_two_f64(&valid_meds);
        for v in &mut d1 {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        let mut col_buf = vec![0.0f64; n];
        for j in empty_slots {
            let mut best_score = 0.0f64;
            let mut best_o_score: Option<usize> = None;
            let mut best_d1 = 0.0f64;
            let mut best_o_d1: Option<usize> = None;
            let mut first_avail: Option<usize> = None;
            for o in 0..n {
                if chosen[o] {
                    continue;
                }
                if first_avail.is_none() {
                    first_avail = Some(o);
                }
                let d_o = d1[o];
                let sc = weights[o] * d_o;
                if sc > best_score {
                    best_score = sc;
                    best_o_score = Some(o);
                }
                if d_o > best_d1 {
                    best_d1 = d_o;
                    best_o_d1 = Some(o);
                }
            }
            let best_o = best_o_score
                .or(best_o_d1)
                .or(first_avail)
                .unwrap_or(0);
            out_medoids[j] = best_o;
            chosen[best_o] = true;
            provider.col_into(best_o, &mut col_buf);
            for o in 0..n {
                let v = col_buf[o].max(0.0);
                if v < d1[o] {
                    d1[o] = v;
                }
            }
        }
    }

    Ok(out_medoids)
}

/// Standalone Stage C `snap_clusters_to_medoids` matching `fast_kmedoids.snapping.snap_clusters_to_medoids`.
#[allow(clippy::too_many_arguments)]
pub fn snap_clusters_to_medoids(
    input: SolveInput<'_>,
    labels: &[usize],
    current_medoids: &[usize],
    metric: MetricKind,
    top_r: usize,
    sample_weight: Option<&[f64]>,
    is_metric: Option<bool>,
    use_linf_bnb: bool,
    rng: &mut FastRng,
) -> Result<Vec<i64>, FastMedoidError> {
    if top_r == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "top_r must be >= 1".to_string(),
        ));
    }

    let (provider, input_is_f32) = match input {
        SolveInput::PrecomputedF64 { data, n } => {
            if metric != MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "PrecomputedF64 input requires metric='precomputed'".to_string(),
                ));
            }
            let d_mat = validate_dissimilarity_matrix(data, n)?;
            let (cert, ac) =
                validate_metric_certification(metric, is_metric, Some(&d_mat), n, true)?;
            (DistanceProvider::from_precomputed(&d_mat, n, cert, ac), false)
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
            (
                DistanceProvider::from_features_owned(
                    feat,
                    metric,
                    cert,
                    ac,
                    n > 1024,
                    PrecisionMode::Auto,
                    false,
                    0.4,
                ),
                false,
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
            (
                DistanceProvider::from_features_owned(
                    feat,
                    metric,
                    cert,
                    ac,
                    n > 1024,
                    PrecisionMode::Auto,
                    false,
                    0.4,
                ),
                true,
            )
        }
    };

    let w = validate_weights(sample_weight, provider.n)?;
    let snapped = snap_clusters_to_medoids_with_provider(
        &provider,
        labels,
        current_medoids,
        &w,
        top_r,
        use_linf_bnb,
        input_is_f32,
        rng,
    )?;
    Ok(snapped.into_iter().map(|v| v as i64).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::pairwise_distances;

    #[test]
    fn cosine_zero_norm_r_le_2_snapping_and_tiebreak() {
        // Cluster 0 has mixed zero-norm + unit vectors; zero-norm dominates when w_zero > w_nz
        let x = vec![
            0.0, 0.0, 0.0, // 0: zero vector (weight 10)
            1.0, 0.0, 0.0, // 1: unit e0 (weight 1)
            0.0, 1.0, 0.0, // 2: unit e1 (weight 1)
            0.0, 0.0, 1.0, // 3: cluster 1
            0.0, 0.0, 2.0, // 4: cluster 1
        ];
        let w = vec![10.0, 1.0, 1.0, 1.0, 1.0];
        let labels = vec![0, 0, 0, 1, 1];
        let cur_meds = vec![1, 3];
        let mut rng = FastRng::from_seed(5);
        let snapped = snap_clusters_to_medoids(
            SolveInput::FeaturesF64 {
                data: &x,
                n: 5,
                d: 3,
            },
            &labels,
            &cur_meds,
            MetricKind::Cosine,
            8,
            Some(&w),
            None,
            true,
            &mut rng,
        )
        .unwrap();
        assert_eq!(snapped[0], 0);
        assert!(snapped[1] == 3 || snapped[1] == 4);

        // When non-zero weights dominate (>= 1), unit vector wins over zero-norm
        let w2 = vec![0.1, 5.0, 0.5, 1.0, 1.0];
        let snapped2 = snap_clusters_to_medoids(
            SolveInput::FeaturesF64 {
                data: &x,
                n: 5,
                d: 3,
            },
            &labels,
            &cur_meds,
            MetricKind::Cosine,
            8,
            Some(&w2),
            None,
            true,
            &mut rng,
        )
        .unwrap();
        assert_eq!(snapped2[0], 1);
    }

    #[test]
    fn chebyshev_bnb_highd_and_batched_1medoid_exact_gates() {
        let mut rng = FastRng::from_seed(11001);
        let m = 200usize;
        let d = 128usize;
        let mut x = vec![0.0f64; m * d];
        let mut w = vec![1.0f64; m];
        for i in 0..m {
            for u in 0..d {
                x[i * d + u] = 1e5 + (rng.next_f64() - 0.5) * 2.0;
            }
        }
        w[0] = 0.0;
        w[1] = 0.0;
        let (idx, cost) = chebyshev_bnb_1medoid(&x, m, d, &w, false).unwrap();

        let d_mat = pairwise_distances(&x, m, None, d, MetricKind::Chebyshev, PrecisionMode::F64, false)
            .unwrap();
        let mut ref_best = f64::INFINITY;
        for c in 0..m {
            let cs: f64 = (0..m).map(|o| w[o] * d_mat[o * m + c]).sum();
            if cs < ref_best {
                ref_best = cs;
            }
        }
        let got_cost: f64 = (0..m).map(|o| w[o] * d_mat[o * m + idx]).sum();
        assert!((cost - ref_best).abs() <= 1e-9);
        assert!((got_cost - ref_best).abs() <= 1e-9);

        // Strict A1 gate on batched_1medoid_exact
        let offsets = [0usize, 200];
        let ordered: Vec<usize> = (0..200).collect();
        assert!(matches!(
            batched_1medoid_exact(
                SolveInput::FeaturesF64 { data: &x, n: m, d },
                &offsets,
                &ordered,
                MetricKind::SqEuclidean,
                true,
                None,
                512,
                false,
                true,
            ),
            Err(FastMedoidError::InvalidParameter(_))
        ));
        assert!(matches!(
            batched_1medoid_exact(
                SolveInput::FeaturesF64 { data: &x, n: m, d },
                &offsets,
                &ordered,
                MetricKind::Chebyshev,
                false,
                None,
                512,
                false,
                true,
            ),
            Err(FastMedoidError::InvalidParameter(_))
        ));
    }

    #[test]
    fn snap_empty_cluster_and_all_metrics() {
        let mut rng = FastRng::from_seed(99);
        let n = 30usize;
        let d = 4usize;
        let mut x = vec![0.0f64; n * d];
        for i in 0..n {
            let cl = i / 10;
            for u in 0..d {
                x[i * d + u] = (cl as f64) * 10.0 + (rng.next_f64() - 0.5);
            }
        }
        // Empty cluster 2 -> Pass 2 re-seeds to distant cluster
        let mut labels = vec![0usize; n];
        for i in 10..n {
            labels[i] = 1;
        }
        let cur_meds = vec![0, 10, 20];
        for metric in [
            MetricKind::Euclidean,
            MetricKind::SqEuclidean,
            MetricKind::Manhattan,
            MetricKind::Chebyshev,
            MetricKind::Cosine,
        ] {
            let snapped = snap_clusters_to_medoids(
                SolveInput::FeaturesF64 { data: &x, n, d },
                &labels,
                &cur_meds,
                metric,
                8,
                None,
                None,
                true,
                &mut rng,
            )
            .unwrap();
            assert_eq!(snapped.len(), 3);
            let mut uniq = snapped.clone();
            uniq.sort_unstable();
            uniq.dedup();
            assert_eq!(uniq.len(), 3);
        }
    }

    #[test]
    fn bug_s1_06_selective_target_slots_and_eval_budget() {
        let mut rng = FastRng::from_seed(106);
        let k = 10usize;
        let m_per = 12usize;
        let n = k * m_per;
        let d = 3usize;
        let mut x = vec![0.0f64; n * d];
        let mut labels = vec![0usize; n];
        for j in 0..k {
            for r in 0..m_per {
                let o = j * m_per + r;
                labels[o] = j;
                for u in 0..d {
                    x[o * d + u] = (j as f64) * 50.0 + (r as f64) * 0.25 + (u as f64) * 0.1;
                }
            }
        }
        // Place cluster 0's current medoid at an edge and verify non-target medoid 1 placed in cluster 0
        // cannot be chosen by target slot 0.
        let mut cur_meds: Vec<usize> = (0..k).map(|j| j * m_per).collect();
        // Make point 5 (which is in cluster 0) be medoid of cluster 1, right at the geometric center of cluster 0!
        x[5 * d] = 1.375;
        cur_meds[1] = 5;

        let prov_sel = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x.clone(),
                n,
                d,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let w = vec![1.0f64; n];
        let out_sel = snap_clusters_to_medoids_with_provider_targets(
            &prov_sel,
            &labels,
            &cur_meds,
            &w,
            8,
            true,
            false,
            &mut rng,
            Some(&[0, 0]), // duplicate target slot should deduplicate cleanly
        )
        .unwrap();
        let evals_sel = prov_sel.evals();

        // Non-target slots must keep current_medoids verbatim
        for j in 1..k {
            assert_eq!(out_sel[j], cur_meds[j]);
        }
        // Targeted slot 0 cannot duplicate non-target medoid 5
        assert_ne!(out_sel[0], 5);
        assert_eq!(labels[out_sel[0]], 0);
        let mut uniq = out_sel.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), k);

        // Empty target_slots returns current_medoids with 0 evals
        let prov_empty = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x.clone(),
                n,
                d,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let out_empty = snap_clusters_to_medoids_with_provider_targets(
            &prov_empty,
            &labels,
            &cur_meds,
            &w,
            8,
            true,
            false,
            &mut rng,
            Some(&[]),
        )
        .unwrap();
        assert_eq!(out_empty, cur_meds);
        assert_eq!(prov_empty.evals(), 0);

        // Out-of-bounds target_slots returns InvalidParameter
        assert!(matches!(
            snap_clusters_to_medoids_with_provider_targets(
                &prov_empty,
                &labels,
                &cur_meds,
                &w,
                8,
                true,
                false,
                &mut rng,
                Some(&[k]),
            ),
            Err(FastMedoidError::InvalidParameter(_))
        ));

        // Full snapping pays significantly more evals than selective single-slot snapping
        let prov_all = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 { data: x, n, d },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let _ = snap_clusters_to_medoids_with_provider(
            &prov_all, &labels, &cur_meds, &w, 8, true, false, &mut rng,
        )
        .unwrap();
        assert!(evals_sel < prov_all.evals());
    }

    #[test]
    fn bug_s2_06a_coordinate_median_quickselect_parity() {
        fn ref_coord_median(x: &[f64], m: usize, d: usize, w: &[f64]) -> Vec<f64> {
            let half_w = 0.5 * w.iter().copied().sum::<f64>();
            (0..d)
                .map(|u| {
                    let mut order: Vec<usize> = (0..m).collect();
                    order.sort_by(|&a, &b| x[a * d + u].total_cmp(&x[b * d + u]));
                    let mut cw = 0.0f64;
                    let mut chosen = order[m - 1];
                    for &row in &order {
                        cw += w[row];
                        if cw >= half_w {
                            chosen = row;
                            break;
                        }
                    }
                    x[chosen * d + u]
                })
                .collect()
        }

        // Case 1: all zero weights
        let x1 = vec![3.0, -0.0, 1.0, 0.0, 2.0, -5.0];
        let w1 = vec![0.0, 0.0, 0.0];
        assert_eq!(
            coordinate_median(&x1, 3, 2, &w1),
            ref_coord_median(&x1, 3, 2, &w1)
        );

        // Case 2: single point
        assert_eq!(coordinate_median(&[4.0, 7.0], 1, 2, &[2.0]), vec![4.0, 7.0]);

        // Case 3: 50% zero weights, heavy ties, exact half_w boundary, even & odd m
        let x3 = vec![
            10.0, 5.0, // w=0
            2.0, 5.0,  // w=3
            2.0, 1.0,  // w=0
            8.0, 5.0,  // w=3 (exact half_w = 3.0)
            9.0, 9.0,  // w=0
            2.0, 5.0,  // w=0
        ];
        let w3 = vec![0.0, 3.0, 0.0, 3.0, 0.0, 0.0];
        assert_eq!(
            coordinate_median(&x3, 6, 2, &w3),
            ref_coord_median(&x3, 6, 2, &w3)
        );

        // Case 4: all identical coordinates
        let x4 = vec![1.25; 25 * 4];
        let w4: Vec<f64> = (0..25).map(|i| (i % 3) as f64).collect();
        assert_eq!(
            coordinate_median(&x4, 25, 4, &w4),
            ref_coord_median(&x4, 25, 4, &w4)
        );

        // Case 5: large parallel path (m=10_000, d=32) with mixed zero weights & ties
        let mut rng = FastRng::from_seed(206);
        let m = 10_000usize;
        let d = 32usize;
        let mut x_big = vec![0.0f64; m * d];
        let mut w_big = vec![0.0f64; m];
        for i in 0..m {
            w_big[i] = if i % 3 == 0 {
                0.0
            } else {
                ((i % 7) + 1) as f64
            };
            for u in 0..d {
                // Inject frequent ties alongside continuous values
                x_big[i * d + u] = if i % 5 == 0 {
                    ((i % 11) as f64) - 5.0
                } else {
                    (rng.next_f64() - 0.5) * 100.0
                };
            }
        }
        let got = coordinate_median(&x_big, m, d, &w_big);
        let expected = ref_coord_median(&x_big, m, d, &w_big);
        for u in 0..d {
            assert!(
                (got[u] - expected[u]).abs() <= 1e-12,
                "dim {u}: got {} vs expected {}",
                got[u],
                expected[u]
            );
        }
    }

    #[test]
    fn bug_s2_06b_weiszfeld_stage_c_cap_30_vs_standalone() {
        // Construct a 2D cluster where Weiszfeld converges slowly (tiny weight at origin +
        // heavily skewed cluster far away vs moderate points) so 30 vs 100 steps differ,
        // confirming standalone `max_iter` stays caller-controlled while Stage C uses 30.
        let m = 21usize;
        let d = 2usize;
        let mut x = vec![0.0f64; m * d];
        let mut w = vec![1.0f64; m];
        // Collinear/nearly-collinear configuration with one strong anchor at (0, 0) + long tail
        for i in 0..10 {
            x[i * d] = 100.0 + (i as f64) * 0.5;
            x[i * d + 1] = (i as f64) * 1e-4;
            w[i] = 1.0;
        }
        for i in 10..20 {
            x[i * d] = -100.0 - ((i - 10) as f64) * 0.5;
            x[i * d + 1] = -((i - 10) as f64) * 1e-4;
            w[i] = 1.0;
        }
        // Asymmetric tiny perturbation near (0, 10)
        x[20 * d] = 0.0;
        x[20 * d + 1] = 10.0;
        w[20] = 0.5;

        let g30 = weiszfeld_geometric_median(&x, m, d, &w, 1e-15, 30);
        let g100 = weiszfeld_geometric_median(&x, m, d, &w, 1e-15, 100);
        let diff = ((g30[0] - g100[0]).powi(2) + (g30[1] - g100[1]).powi(2)).sqrt();
        assert!(diff > 1e-9, "standalone max_iter=100 should advance beyond 30 (diff={diff})");

        // Stage C snap preserves monotone TD non-increase on Euclidean
        let prov = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x.clone(),
                n: m,
                d,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let labels = vec![0usize; m];
        let cur = vec![0usize];
        let mut rng = FastRng::from_seed(2062);
        let snapped = snap_clusters_to_medoids_with_provider(
            &prov, &labels, &cur, &w, 4, true, false, &mut rng,
        )
        .unwrap();
        let td_before: f64 = (0..m).map(|o| w[o] * prov.pair_raw_f64(o, cur[0])).sum();
        let td_after: f64 = (0..m).map(|o| w[o] * prov.pair_raw_f64(o, snapped[0])).sum();
        assert!(td_after <= td_before + 1e-12);
    }
}
