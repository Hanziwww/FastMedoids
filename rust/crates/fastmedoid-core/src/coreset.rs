// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Stage A: Boosted D^p seeding & sensitivity coreset compression (Theorems 6 & 13),
//! and Stage B1: Bipartite Batched-FasterPAM over `(W, X)` / `(W, C)`.

use rayon::prelude::*;

use crate::bandit::build_sub_provider;
use crate::distance::DistanceProvider;
use crate::init::{
    d1_seeding, d1_seeding_with_voronoi, lab_init, two_stage_importance_dp_seeding_with_voronoi,
};
use crate::pam::{batched_faster_pam_loop, compute_removal_losses, pam_tolerances};
use crate::rng::{FastRng, WeightedPrefixSampler};
use crate::trishell::{trishell_bipartite_pam, trishell_pam_core};
use crate::types::{
    AblationConfig, AssumptionClass, CoresetResult, FastMedoidError, MetricKind, PrecisionMode,
    SolveInput, SolveResult,
};
use crate::validation::{
    deduplicate_weighted_rows_f64, validate_dissimilarity_matrix, validate_epsilon,
    validate_features_f32, validate_features_f64, validate_k, validate_metric_certification,
    validate_weights, ValidatedFeatures,
};

/// Initialization options for Bipartite PAM (`pam_w`, `lab`, `build`, `d1`, `random`, or explicit global indices).
#[derive(Debug, Clone, Copy)]
pub enum BipartiteInit<'a> {
    PamW,
    Lab,
    Build,
    D1,
    Random,
    Explicit(&'a [usize]),
}

fn validate_coreset_scalars(
    epsilon: f64,
    delta: f64,
    coreset_cap: usize,
    n_trials: Option<usize>,
) -> Result<(f64, f64, usize, usize), FastMedoidError> {
    let eps = validate_epsilon(epsilon)?;
    if !delta.is_finite() || delta <= 0.0 || delta >= 1.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "delta must satisfy 0 < delta < 1, got {delta}"
        )));
    }
    if coreset_cap == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "coreset_cap must be >= 1".to_string(),
        ));
    }
    let r_trials = match n_trials {
        Some(0) => {
            return Err(FastMedoidError::InvalidParameter(
                "n_trials must be >= 1".to_string(),
            ));
        }
        Some(t) => t,
        None => ((2.0 / delta).log2().ceil() as usize).max(1),
    };
    Ok((eps, delta, coreset_cap, r_trials))
}

struct Thm6SampleBounds {
    s_eff: f64,
    m_cert: usize,
    m_direct: usize,
    c2_dir: f64,
    c1_dir: f64,
    c2_wt: f64,
    c1_wt: f64,
    c2_prof: f64,
    c1_prof: f64,
}

#[inline]
fn ceil_quad_m(c2: f64, c1: f64, eps: f64) -> usize {
    let val = (c2 / (eps * eps) + c1 / eps).ceil();
    if val.is_finite() && val <= (usize::MAX as f64) {
        (val as usize).max(1)
    } else {
        usize::MAX
    }
}

#[inline]
fn invert_quad_eps(c2: f64, c1: f64, m_f64: f64) -> f64 {
    let disc = (c1 * c1 + 4.0 * m_f64 * c2).max(0.0);
    (c1 + disc.sqrt()) / (2.0 * m_f64)
}

#[allow(clippy::too_many_arguments)]
fn compute_thm6_sample_bounds(
    n: usize,
    k: usize,
    k_prime: usize,
    p_exp: u8,
    alpha: f64,
    c_d: f64,
    c_w: f64,
    delta_f: f64,
    eps: f64,
) -> Thm6SampleBounds {
    let kp_f = k_prime.max(1) as f64;
    let s_eff = (2.0 * c_d).max(2.0 * c_w * kp_f);
    let ln_n = (n.max(2) as f64).ln();
    let l_n4 = (k as f64) * ln_n + (4.0 / delta_f).ln();
    let l_n8 = (k as f64) * ln_n + (8.0 / delta_f).ln();
    let l_k8 = (8.0 * kp_f / delta_f).ln().max(0.0);

    let c2_dir = 2.0 * s_eff * l_n4;
    let c1_dir = (2.0 / 3.0) * s_eff * l_n4;

    let (c2_wt, c1_wt, c2_prof, c1_prof) = if p_exp == 1 {
        (
            16.0 * kp_f * (alpha + 1.0).powi(2) * l_k8,
            (8.0 / 3.0) * kp_f * (alpha + 1.0) * l_k8,
            16.0 * alpha * alpha * l_n8,
            4.0 * alpha * l_n8,
        )
    } else {
        (
            256.0 * kp_f * (alpha + 1.0).powi(2) * l_k8,
            (32.0 / 3.0) * kp_f * (alpha + 1.0) * l_k8,
            608.0 * alpha * (alpha + 1.0) * l_n8,
            (8.0 * alpha + 16.0 / 3.0) * l_n8,
        )
    };

    let m_direct = ceil_quad_m(c2_dir, c1_dir, eps);
    let m_wt = ceil_quad_m(c2_wt, c1_wt, eps);
    let m_prof = ceil_quad_m(c2_prof, c1_prof, eps);
    let m_decomp = m_wt.max(m_prof);
    let m_cert = if eps < 1.0 {
        m_direct.min(m_decomp)
    } else {
        m_direct
    };

    Thm6SampleBounds {
        s_eff,
        m_cert,
        m_direct,
        c2_dir,
        c1_dir,
        c2_wt,
        c1_wt,
        c2_prof,
        c1_prof,
    }
}

fn invert_effective_epsilon(bounds: &Thm6SampleBounds, eps: f64, m: usize) -> f64 {
    if (eps < 1.0 && m >= bounds.m_cert) || (eps >= 1.0 && m >= bounds.m_direct) {
        return eps;
    }
    let m_f64 = m.max(1) as f64;
    let eps_dir = invert_quad_eps(bounds.c2_dir, bounds.c1_dir, m_f64);
    let eps_wt = invert_quad_eps(bounds.c2_wt, bounds.c1_wt, m_f64);
    let eps_prof = invert_quad_eps(bounds.c2_prof, bounds.c1_prof, m_f64);
    let eps_decomp = eps_wt.max(eps_prof);
    if eps_decomp < 1.0 {
        eps_dir.min(eps_decomp)
    } else {
        eps_dir
    }
}

fn pad_to_k_unique(
    indices: &mut Vec<usize>,
    weights: &mut Vec<f64>,
    centers: &[usize],
    n: usize,
    k: usize,
) {
    if indices.len() >= k {
        return;
    }
    let mut used = vec![false; n];
    for &idx in indices.iter() {
        used[idx] = true;
    }
    let mut need = k - indices.len();
    for &c in centers {
        if !used[c] {
            indices.push(c);
            weights.push(0.0);
            used[c] = true;
            need -= 1;
            if need == 0 {
                break;
            }
        }
    }
    if need > 0 {
        for o in 0..n {
            if !used[o] {
                indices.push(o);
                weights.push(0.0);
                used[o] = true;
                need -= 1;
                if need == 0 {
                    break;
                }
            }
        }
    }
}

fn sort_paired_by_index(indices: &mut Vec<usize>, weights: &mut Vec<f64>) {
    let mut pairs: Vec<(usize, f64)> = indices
        .iter()
        .copied()
        .zip(weights.iter().copied())
        .collect();
    pairs.sort_by_key(|&(idx, _)| idx);
    for (i, (idx, w)) in pairs.into_iter().enumerate() {
        indices[i] = idx;
        weights[i] = w;
    }
}

/// Construct a boosted high-probability `(1 + epsilon)` sensitivity coreset (Theorem 6)
/// reusing an existing feature `DistanceProvider`.
/// Rejects `Precomputed` and `is_metric == Some(false)` (strict A3 rejection) with `InvalidParameter`.
#[allow(clippy::too_many_arguments)]
pub fn build_boosted_sensitivity_coreset_with_provider(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    epsilon: f64,
    delta: f64,
    n_trials: Option<usize>,
    coreset_cap: usize,
    is_metric: Option<bool>,
    rng: &mut FastRng,
) -> Result<CoresetResult, FastMedoidError> {
    build_boosted_sensitivity_coreset_impl(
        provider,
        k,
        weights,
        epsilon,
        delta,
        n_trials,
        coreset_cap,
        is_metric,
        false,
        true,
        rng,
    )
}

/// Certified-aware variant of `build_boosted_sensitivity_coreset_with_provider`.
#[allow(clippy::too_many_arguments)]
pub fn build_boosted_sensitivity_coreset_with_provider_certified(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    epsilon: f64,
    delta: f64,
    n_trials: Option<usize>,
    coreset_cap: usize,
    is_metric: Option<bool>,
    certified: bool,
    rng: &mut FastRng,
) -> Result<CoresetResult, FastMedoidError> {
    build_boosted_sensitivity_coreset_impl(
        provider,
        k,
        weights,
        epsilon,
        delta,
        n_trials,
        coreset_cap,
        is_metric,
        certified,
        !certified,
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_boosted_sensitivity_coreset_impl(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    epsilon: f64,
    delta: f64,
    n_trials: Option<usize>,
    coreset_cap: usize,
    is_metric: Option<bool>,
    certified: bool,
    allow_path_a: bool,
    rng: &mut FastRng,
) -> Result<CoresetResult, FastMedoidError> {
    if provider.is_precomputed || !provider.metric.is_feature_metric() {
        return Err(FastMedoidError::InvalidParameter(format!(
            "build_sensitivity_coreset supports feature metrics only, got '{}'",
            provider.metric.as_str()
        )));
    }
    if is_metric == Some(false) {
        return Err(FastMedoidError::InvalidParameter(
            "Sensitivity coreset requires certified metric/pseudometric (A1/A2); is_metric=False (A3) is forbidden"
                .to_string(),
        ));
    }
    let (_, ac) = validate_metric_certification(provider.metric, is_metric, None, provider.n, false)?;
    if ac == AssumptionClass::A3 {
        return Err(FastMedoidError::InvalidParameter(
            "Sensitivity coreset requires certified metric/pseudometric (A1/A2); A3 is forbidden"
                .to_string(),
        ));
    }

    let n = provider.n;
    validate_k(k, n)?;
    if weights.len() != n {
        return Err(FastMedoidError::InvalidParameter(format!(
            "weights length {} does not match n={n}",
            weights.len()
        )));
    }
    let w_sum_chk: f64 = weights.iter().copied().sum();
    if !w_sum_chk.is_finite() || w_sum_chk <= 0.0 || weights.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(FastMedoidError::InvalidParameter(
            "sample_weight must be non-negative, finite, and have strictly positive sum".to_string(),
        ));
    }

    let eff_n_trials = if certified { None } else { n_trials };
    let (eps, delta_f, m_cap, r_trials) =
        validate_coreset_scalars(epsilon, delta, coreset_cap, eff_n_trials)?;
    let p_exp: u8 = if matches!(provider.metric, MetricKind::SqEuclidean | MetricKind::Cosine) {
        2
    } else {
        1
    };
    let w_tot = w_sum_chk;

    // Small-n / k in {n-1, n} exact short-circuit: floor(0.5 * n) < k
    if (n / 2) < k {
        return Ok(CoresetResult {
            indices: (0..n).collect(),
            weights: weights.to_vec(),
            raw_weights: weights.to_vec(),
            r_w: 1.0,
            epsilon: eps,
            epsilon_eff: 0.0,
            delta: delta_f,
            p_exponent: p_exp,
            n_trials: 0,
            alpha: 1.0,
            total_sensitivity: k as f64,
            seed_centers: (0..k).collect(),
            seed_cost: 0.0,
            is_exact: true,
            is_certified_coreset: true,
            m_bernstein: Some(n),
            n_distance_evals: 0,
        });
    }

    let max_allowed = if certified { n } else { (n / 2).min(m_cap) };

    let (alpha, c_d, c_w) = if p_exp == 2 {
        let has_zero_cos = provider.metric == MetricKind::Cosine
            && provider
                .cosine
                .as_ref()
                .is_some_and(|c| c.zero_mask.iter().any(|&z| z));
        let alpha_e = (if has_zero_cos { 16.0 } else { 8.0 }) * ((k.max(1) as f64).ln() + 2.0);
        let alpha = 2.0 * alpha_e;
        (alpha, 2.0 * alpha, 4.0 * (alpha + 1.0))
    } else {
        let alpha_e = 4.0 * ((k.max(1) as f64).ln() + 2.0);
        let alpha = 2.0 * alpha_e;
        (alpha, alpha, alpha + 1.0)
    };

    let evals_before = provider.evals();
    let seed_state = if !certified && allow_path_a && n >= 250_000 && k < 6 {
        two_stage_importance_dp_seeding_with_voronoi(
            provider,
            k,
            weights,
            rng,
            is_metric,
            delta_f,
            0.1,
            None,
        )?
    } else {
        d1_seeding_with_voronoi(
            provider,
            k,
            weights,
            rng,
            is_metric,
            delta_f,
            Some(r_trials),
        )
    };
    let centers = seed_state.centers;
    let labels = seed_state.labels;
    let d1 = seed_state.d1;
    let cost_a = seed_state.cost;
    let trials_run = seed_state.trials_run;

    // Cost(X, A^*) == 0 equivalence-class collapse
    if cost_a <= 0.0 || !cost_a.is_finite() {
        let dedup = deduplicate_weighted_rows_f64(provider.feature_data(), n, provider.d, weights);
        let mut w_out_idx = Vec::new();
        let mut w_out_val = Vec::new();
        for u_id in 0..dedup.u {
            let wu = dedup.w_unique[u_id];
            if wu > 0.0 {
                w_out_idx.push(dedup.first_idx[u_id]);
                w_out_val.push(wu);
            }
        }
        if w_out_idx.len() > max_allowed {
            let mut cell_w = vec![0.0f64; k];
            for o in 0..n {
                if weights[o] > 0.0 {
                    cell_w[labels[o]] += weights[o];
                }
            }
            w_out_idx = centers.clone();
            w_out_val = cell_w;
        }
        pad_to_k_unique(&mut w_out_idx, &mut w_out_val, &centers, n, k);
        sort_paired_by_index(&mut w_out_idx, &mut w_out_val);
        let sum_out: f64 = w_out_val.iter().copied().sum();
        if sum_out > 0.0 {
            let scale = w_tot / sum_out;
            for v in &mut w_out_val {
                *v *= scale;
            }
        }
        let len_out = w_out_idx.len();
        return Ok(CoresetResult {
            indices: w_out_idx,
            weights: w_out_val.clone(),
            raw_weights: w_out_val,
            r_w: 1.0,
            epsilon: eps,
            epsilon_eff: 0.0,
            delta: delta_f,
            p_exponent: p_exp,
            n_trials: trials_run,
            alpha,
            total_sensitivity: len_out as f64,
            seed_centers: centers,
            seed_cost: 0.0,
            is_exact: true,
            is_certified_coreset: true,
            m_bernstein: Some(len_out),
            n_distance_evals: provider.evals().saturating_sub(evals_before),
        });
    }

    let mut cell_w = vec![0.0f64; k];
    for o in 0..n {
        let wo = weights[o];
        if wo > 0.0 {
            cell_w[labels[o]] += wo;
        }
    }
    let k_prime = cell_w.iter().filter(|&&w| w > 0.0).count().max(1);
    let bounds = compute_thm6_sample_bounds(
        n,
        k,
        k_prime,
        p_exp,
        alpha,
        c_d,
        c_w,
        delta_f,
        eps,
    );

    // Certified full-X exact shortcut when eps >= 1.0 (Theorem 6(2) decomposition requires eps < 1)
    // or when the certified coreset bound reaches >= n / 2
    if certified && (eps >= 1.0 || bounds.m_cert >= n / 2) {
        return Ok(CoresetResult {
            indices: (0..n).collect(),
            weights: weights.to_vec(),
            raw_weights: weights.to_vec(),
            r_w: 1.0,
            epsilon: eps,
            epsilon_eff: 0.0,
            delta: delta_f,
            p_exponent: p_exp,
            n_trials: trials_run,
            alpha,
            total_sensitivity: bounds.s_eff,
            seed_centers: centers,
            seed_cost: cost_a,
            is_exact: true,
            is_certified_coreset: true,
            m_bernstein: Some(bounds.m_cert),
            n_distance_evals: provider.evals().saturating_sub(evals_before),
        });
    }

    let m = if certified {
        bounds.m_cert.max(k).min(n)
    } else {
        bounds.m_cert.min(max_allowed).max(k)
    };

    // Theorem 6(2) Balanced Sensitivity Mixture p_{mix, 1/2}
    let mut p = vec![0.0f64; n];
    let kp_f = k_prime as f64;
    let mut p_sum = 0.0f64;
    for o in 0..n {
        let wo = weights[o];
        if wo > 0.0 {
            let cw_safe = cell_w[labels[o]].max(1e-300);
            let po = 0.5 * (wo * d1[o] / cost_a) + 0.5 * (wo / (kp_f * cw_safe));
            p[o] = po;
            p_sum += po;
        }
    }
    if p_sum > 0.0 && p_sum.is_finite() {
        let inv_p = 1.0 / p_sum;
        for v in &mut p {
            *v *= inv_p;
        }
    }

    let sampler = WeightedPrefixSampler::new(&p);
    let m_f64 = m as f64;
    let mut draws: Vec<(usize, f64)> = Vec::with_capacity(m);
    for _ in 0..m {
        let idx = sampler.sample(&p, rng);
        let raw_w = weights[idx] / (m_f64 * p[idx].max(1e-300));
        draws.push((idx, raw_w));
    }
    draws.sort_by_key(|&(idx, _)| idx);

    let mut uniq_w = Vec::with_capacity(m);
    let mut w_merged = Vec::with_capacity(m);
    for (idx, rw) in draws {
        if uniq_w.last() == Some(&idx) {
            if let Some(last_w) = w_merged.last_mut() {
                *last_w += rw;
            }
        } else {
            uniq_w.push(idx);
            w_merged.push(rw);
        }
    }

    if uniq_w.len() < k {
        pad_to_k_unique(&mut uniq_w, &mut w_merged, &centers, n, k);
        sort_paired_by_index(&mut uniq_w, &mut w_merged);
    }

    let raw_weights = w_merged;
    let raw_sum: f64 = raw_weights.iter().copied().sum();
    let r_w = raw_sum / w_tot;
    let inv_raw = w_tot / raw_sum;
    let w_rescaled: Vec<f64> = raw_weights.iter().map(|&v| v * inv_raw).collect();

    let eps_eff = invert_effective_epsilon(&bounds, eps, m);
    let is_cert = (eps < 1.0) && (m >= bounds.m_cert);

    Ok(CoresetResult {
        indices: uniq_w,
        weights: w_rescaled,
        raw_weights,
        r_w,
        epsilon: eps,
        epsilon_eff: eps_eff,
        delta: delta_f,
        p_exponent: p_exp,
        n_trials: trials_run,
        alpha,
        total_sensitivity: bounds.s_eff,
        seed_centers: centers,
        seed_cost: cost_a,
        is_exact: false,
        is_certified_coreset: is_cert,
        m_bernstein: Some(bounds.m_cert),
        n_distance_evals: provider.evals().saturating_sub(evals_before),
    })
}

/// Construct a boosted high-probability `(1 + epsilon)` sensitivity coreset (Theorem 6).
#[allow(clippy::too_many_arguments)]
pub fn build_boosted_sensitivity_coreset(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    epsilon: f64,
    delta: f64,
    n_trials: Option<usize>,
    coreset_cap: usize,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    precision_mode: PrecisionMode,
    rng: &mut FastRng,
) -> Result<CoresetResult, FastMedoidError> {
    if !metric.is_feature_metric() {
        return Err(FastMedoidError::InvalidParameter(format!(
            "build_sensitivity_coreset supports feature metrics only, got '{}'",
            metric.as_str()
        )));
    }
    if is_metric == Some(false) {
        return Err(FastMedoidError::InvalidParameter(
            "Sensitivity coreset requires certified metric/pseudometric (A1/A2); is_metric=False (A3) is forbidden"
                .to_string(),
        ));
    }
    let (features, n) = match input {
        SolveInput::PrecomputedF64 { .. } => {
            return Err(FastMedoidError::InvalidParameter(
                "build_sensitivity_coreset does not support precomputed matrices".to_string(),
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
    let (certified, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
    validate_k(k, n)?;
    let w = validate_weights(sample_weight, n)?;
    let _ = validate_coreset_scalars(epsilon, delta, coreset_cap, n_trials)?;

    let provider = DistanceProvider::from_features_owned(
        features,
        metric,
        certified,
        ac,
        n > 1024,
        precision_mode,
        false,
        0.4,
    );
    build_boosted_sensitivity_coreset_with_provider(
        &provider,
        k,
        &w,
        epsilon,
        delta,
        n_trials,
        coreset_cap,
        is_metric,
        rng,
    )
}

/// Convenience wrapper returning `(indices, weights)`.
#[allow(clippy::too_many_arguments)]
pub fn build_sensitivity_coreset(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    epsilon: f64,
    delta: f64,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    rng: &mut FastRng,
) -> Result<(Vec<usize>, Vec<f64>), FastMedoidError> {
    let res = build_boosted_sensitivity_coreset(
        input,
        k,
        metric,
        epsilon,
        delta,
        None,
        10_000,
        is_metric,
        sample_weight,
        PrecisionMode::Auto,
        rng,
    )?;
    Ok((res.indices, res.weights))
}

// ---------------------------------------------------------------------------
// Stage B1: Bipartite Batched-FasterPAM over (W, X) / (W, C)
// ---------------------------------------------------------------------------

fn validate_unique_indices(
    arr: &[usize],
    n: usize,
    name: &str,
    min_len: usize,
) -> Result<(), FastMedoidError> {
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

fn bipartite_nearest_two(
    provider: &DistanceProvider,
    clients: &[usize],
    medoids: &[usize],
    force_f64: bool,
) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>) {
    let m = clients.len();
    let k = medoids.len();
    let mut n1 = vec![0usize; m];
    let mut n2 = vec![0usize; m];
    let mut d1 = vec![f64::INFINITY; m];
    let mut d2 = vec![f64::INFINITY; m];
    let m_blk = 2048usize;
    for r0 in (0..m).step_by(m_blk) {
        let r1 = (r0 + m_blk).min(m);
        let sub = if force_f64 {
            provider.row_subset_cols_f64(&clients[r0..r1], medoids)
        } else {
            provider.row_subset_cols(&clients[r0..r1], medoids)
        };
        for ri in 0..(r1 - r0) {
            let row = &sub[ri * k..(ri + 1) * k];
            let mut best_d = f64::INFINITY;
            let mut sec_d = f64::INFINITY;
            let mut s1 = 0usize;
            let mut s2 = 0usize;
            for (slot, &v) in row.iter().enumerate() {
                if v < best_d {
                    sec_d = best_d;
                    s2 = s1;
                    best_d = v;
                    s1 = slot;
                } else if v < sec_d {
                    sec_d = v;
                    s2 = slot;
                }
            }
            n1[r0 + ri] = s1;
            d1[r0 + ri] = best_d;
            n2[r0 + ri] = s2;
            d2[r0 + ri] = sec_d;
        }
    }
    (n1, n2, d1, d2)
}

fn bipartite_build_init(
    provider: &DistanceProvider,
    clients: &[usize],
    w_core: &[f64],
    cand_arr: &[usize],
    k: usize,
    deterministic: bool,
    rng: &mut FastRng,
) -> Vec<usize> {
    let m = clients.len();
    let n_cand = cand_arr.len();
    let pool_cap = k.max(n_cand.min(128));
    let pool: Vec<usize> = if n_cand <= pool_cap {
        cand_arr.to_vec()
    } else if deterministic {
        (0..pool_cap)
            .map(|t| {
                let idx = if pool_cap <= 1 {
                    0
                } else {
                    t * (n_cand - 1) / (pool_cap - 1)
                };
                cand_arr[idx]
            })
            .collect()
    } else {
        let mut idxs: Vec<usize> = (0..n_cand).collect();
        for i in 0..pool_cap {
            let j = i + rng.gen_range(n_cand - i);
            idxs.swap(i, j);
        }
        idxs.truncate(pool_cap);
        idxs.sort_unstable();
        idxs.into_iter().map(|i| cand_arr[i]).collect()
    };

    let p_len = pool.len();
    let m_blk = 2048usize;
    let mut cur_d1 = vec![f64::INFINITY; m];
    let mut chosen_p = vec![false; p_len];
    let mut out_meds = Vec::with_capacity(k);

    if m * p_len <= 2_000_000 {
        let d_pool = provider.row_subset_cols(clients, &pool);
        for j in 0..k {
            let mut costs = vec![0.0f64; p_len];
            for r in 0..m {
                let wr = w_core[r];
                if wr == 0.0 {
                    continue;
                }
                let row = &d_pool[r * p_len..(r + 1) * p_len];
                if j == 0 {
                    for p_i in 0..p_len {
                        costs[p_i] += wr * row[p_i];
                    }
                } else {
                    let cd = cur_d1[r];
                    for p_i in 0..p_len {
                        costs[p_i] += wr * cd.min(row[p_i]);
                    }
                }
            }
            let mut best_p = 0usize;
            let mut best_c = f64::INFINITY;
            for p_i in 0..p_len {
                if !chosen_p[p_i] && costs[p_i] < best_c {
                    best_c = costs[p_i];
                    best_p = p_i;
                }
            }
            out_meds.push(pool[best_p]);
            chosen_p[best_p] = true;
            if j + 1 < k {
                for r in 0..m {
                    let v = d_pool[r * p_len + best_p];
                    if v < cur_d1[r] {
                        cur_d1[r] = v;
                    }
                }
            }
        }
        return out_meds;
    }

    for j in 0..k {
        let mut costs = vec![0.0f64; p_len];
        for r0 in (0..m).step_by(m_blk) {
            let r1 = (r0 + m_blk).min(m);
            let tile = provider.row_subset_cols(&clients[r0..r1], &pool);
            for ri in 0..(r1 - r0) {
                let r = r0 + ri;
                let wr = w_core[r];
                if wr == 0.0 {
                    continue;
                }
                let row = &tile[ri * p_len..(ri + 1) * p_len];
                if j == 0 {
                    for p_i in 0..p_len {
                        costs[p_i] += wr * row[p_i];
                    }
                } else {
                    let cd = cur_d1[r];
                    for p_i in 0..p_len {
                        costs[p_i] += wr * cd.min(row[p_i]);
                    }
                }
            }
        }
        let mut best_p = 0usize;
        let mut best_c = f64::INFINITY;
        for p_i in 0..p_len {
            if !chosen_p[p_i] && costs[p_i] < best_c {
                best_c = costs[p_i];
                best_p = p_i;
            }
        }
        let best_cand = pool[best_p];
        out_meds.push(best_cand);
        chosen_p[best_p] = true;
        if j + 1 < k {
            for r0 in (0..m).step_by(m_blk) {
                let r1 = (r0 + m_blk).min(m);
                let col = provider.row_subset_cols(&clients[r0..r1], &[best_cand]);
                for ri in 0..(r1 - r0) {
                    let v = col[ri];
                    if v < cur_d1[r0 + ri] {
                        cur_d1[r0 + ri] = v;
                    }
                }
            }
        }
    }
    out_meds
}

/// Bipartite Batched-FasterPAM over weighted coreset clients `(W, w_tilde)` and facility pool `C <= X`,
/// reusing an existing `DistanceProvider`.
#[allow(clippy::too_many_arguments)]
pub fn bipartite_pam_with_provider(
    provider: &DistanceProvider,
    clients: &[usize],
    client_weights: &[f64],
    k: usize,
    candidates: Option<&[usize]>,
    init: BipartiteInit<'_>,
    batch_size: usize,
    tol: f64,
    max_iter: usize,
    is_metric: Option<bool>,
    ablation: &AblationConfig,
    rng: &mut FastRng,
) -> Result<SolveResult, FastMedoidError> {
    if batch_size == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "batch_size must be >= 1".to_string(),
        ));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "tol must be finite and >= 0, got {tol}"
        )));
    }
    if max_iter == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "max_iter must be >= 1".to_string(),
        ));
    }

    let n = provider.n;
    validate_k(k, n)?;
    validate_unique_indices(clients, n, "clients", 1)?;
    let m = clients.len();
    let w_core = validate_weights(Some(client_weights), m)?;

    let cand_arr: Vec<usize> = match candidates {
        None => (0..n).collect(),
        Some(c) => {
            validate_unique_indices(c, n, "candidates", k)?;
            c.to_vec()
        }
    };

    let evals_before = provider.evals();

    if k == cand_arr.len() {
        let mut sorted_meds = cand_arr;
        sorted_meds.sort_unstable();
        let force_f64 = provider.needs_f64_finalization || provider.use_f32_gemm();
        let (n1, _, d1, _) = bipartite_nearest_two(provider, clients, &sorted_meds, force_f64);
        let td: f64 = w_core.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
        return Ok(SolveResult {
            medoid_indices: sorted_meds.into_iter().map(|v| v as i64).collect(),
            labels: n1.into_iter().map(|v| v as i64).collect(),
            total_deviation: td,
            n_iter: 0,
            n_distance_evals: provider.evals().saturating_sub(evals_before),
            regime_used: "regime2_bipartite_pam".to_string(),
            converged: true,
            diagnostics: Vec::new(),
        });
    }

    if k == 1 {
        let n_cand = cand_arr.len();
        let mut costs = vec![0.0f64; n_cand];
        let b_blk = 256usize;
        let m_blk = 2048usize;
        for c0 in (0..n_cand).step_by(b_blk) {
            let c1 = (c0 + b_blk).min(n_cand);
            let batch_c = &cand_arr[c0..c1];
            let bc_len = batch_c.len();
            let mut acc = vec![0.0f64; bc_len];
            for r0 in (0..m).step_by(m_blk) {
                let r1 = (r0 + m_blk).min(m);
                let tile = provider.row_subset_cols(&clients[r0..r1], batch_c);
                for ri in 0..(r1 - r0) {
                    let wr = w_core[r0 + ri];
                    if wr == 0.0 {
                        continue;
                    }
                    let row = &tile[ri * bc_len..(ri + 1) * bc_len];
                    for j in 0..bc_len {
                        acc[j] += wr * row[j];
                    }
                }
            }
            costs[c0..c1].copy_from_slice(&acc);
        }
        let mut best_j = 0usize;
        let mut best_cost = costs[0];
        for (j, &c) in costs.iter().enumerate().skip(1) {
            if c < best_cost {
                best_cost = c;
                best_j = j;
            }
        }
        return Ok(SolveResult {
            medoid_indices: vec![cand_arr[best_j] as i64],
            labels: vec![0i64; m],
            total_deviation: best_cost,
            n_iter: 1,
            n_distance_evals: provider.evals().saturating_sub(evals_before),
            regime_used: "regime2_bipartite_pam".to_string(),
            converged: true,
            diagnostics: Vec::new(),
        });
    }

    let mut in_cand = vec![false; n];
    for &c in &cand_arr {
        in_cand[c] = true;
    }
    let clients_in_cands = candidates.is_none() || clients.iter().all(|&c| in_cand[c]);
    let allow_trishell = ablation.use_trishell
        && is_metric != Some(false)
        && provider.assumption_class != AssumptionClass::A3
        && !(provider.metric == MetricKind::Cosine && !ablation.use_p2_cosine_lift)
        && (!provider.is_precomputed || provider.certified);
    let p_exp: u8 = if matches!(provider.metric, MetricKind::SqEuclidean | MetricKind::Cosine) {
        2
    } else {
        1
    };
    let f64_abl = AblationConfig {
        precision_mode: PrecisionMode::F64,
        ..ablation.clone()
    };

    let mut medoids: Vec<usize> = match init {
        BipartiteInit::PamW => {
            if allow_trishell && (2..m.saturating_sub(1)).contains(&k) && clients_in_cands {
                let sub_prov = build_sub_provider(provider, clients, &f64_abl);
                let init_w = lab_init(&sub_prov, k, &w_core, rng);
                let res_w = trishell_pam_core(
                    &sub_prov,
                    &init_w,
                    &w_core,
                    p_exp,
                    tol,
                    max_iter,
                    ablation.trishell_eager_fallback,
                    Some(rng),
                    batch_size,
                    true,
                    ablation.use_trishell_anchor_net,
                    "regime1_trishell_fast_pam1",
                    "regime1_batched_faster_pam",
                );
                provider.add_evals(sub_prov.evals());
                res_w
                    .medoid_indices
                    .into_iter()
                    .map(|idx| clients[idx as usize])
                    .collect()
            } else if (2..m).contains(&k) && clients_in_cands {
                let sub_prov = build_sub_provider(provider, clients, ablation);
                let init_w = lab_init(&sub_prov, k, &w_core, rng);
                let res_w = batched_faster_pam_loop(
                    &sub_prov,
                    &init_w,
                    &w_core,
                    batch_size,
                    tol,
                    max_iter,
                    Some(rng),
                    true,
                    "regime1_batched_faster_pam",
                    None,
                );
                provider.add_evals(sub_prov.evals());
                res_w
                    .medoid_indices
                    .into_iter()
                    .map(|idx| clients[idx as usize])
                    .collect()
            } else if m == k && clients_in_cands {
                clients.to_vec()
            } else {
                bipartite_build_init(provider, clients, &w_core, &cand_arr, k, false, rng)
            }
        }
        BipartiteInit::Lab => {
            bipartite_build_init(provider, clients, &w_core, &cand_arr, k, false, rng)
        }
        BipartiteInit::Build => {
            bipartite_build_init(provider, clients, &w_core, &cand_arr, k, true, rng)
        }
        BipartiteInit::D1 => {
            if clients_in_cands && !provider.is_precomputed && m >= k {
                let sub_prov = build_sub_provider(provider, clients, &f64_abl);
                let sub_c = d1_seeding(&sub_prov, k, &w_core, rng, is_metric, 0.05, None);
                provider.add_evals(sub_prov.evals());
                sub_c.into_iter().map(|idx| clients[idx]).collect()
            } else if !provider.is_precomputed {
                let sub_prov = build_sub_provider(provider, &cand_arr, &f64_abl);
                let ones = vec![1.0f64; cand_arr.len()];
                let sub_c = d1_seeding(&sub_prov, k, &ones, rng, is_metric, 0.05, None);
                provider.add_evals(sub_prov.evals());
                sub_c.into_iter().map(|idx| cand_arr[idx]).collect()
            } else {
                bipartite_build_init(provider, clients, &w_core, &cand_arr, k, false, rng)
            }
        }
        BipartiteInit::Random => {
            let mut copy = cand_arr.clone();
            for i in 0..k {
                let j = i + rng.gen_range(copy.len() - i);
                copy.swap(i, j);
            }
            copy.truncate(k);
            copy
        }
        BipartiteInit::Explicit(arr) => {
            if arr.len() != k {
                return Err(FastMedoidError::InvalidParameter(format!(
                    "Explicit init must have length {k}, got {}",
                    arr.len()
                )));
            }
            validate_unique_indices(arr, n, "init", k)?;
            arr.to_vec()
        }
    };

    if allow_trishell
        && provider.gpu_accel().is_none()
        && (2..cand_arr.len().saturating_sub(1)).contains(&k)
    {
        let shuffle_non = !matches!(init, BipartiteInit::Build | BipartiteInit::Explicit(_));
        let mut res = trishell_bipartite_pam(
            provider,
            clients,
            &w_core,
            &cand_arr,
            &medoids,
            p_exp,
            tol,
            max_iter,
            ablation.trishell_eager_fallback,
            Some(rng),
            batch_size,
            shuffle_non,
            ablation.use_trishell_anchor_net,
            "regime2_bipartite_pam",
        );
        res.n_distance_evals = provider.evals().saturating_sub(evals_before);
        return Ok(res);
    }

    let mut is_medoid = vec![false; n];
    for &med in &medoids {
        is_medoid[med] = true;
    }

    let (mut n1, mut n2, mut d1, mut d2) =
        bipartite_nearest_two(provider, clients, &medoids, false);
    let mut td: f64 = w_core.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
    let mut removal_losses = compute_removal_losses(&n1, &d1, &d2, &w_core, k);

    let mut cand_pool: Vec<usize> = cand_arr
        .iter()
        .copied()
        .filter(|&c| !is_medoid[c])
        .collect();
    if !matches!(init, BipartiteInit::Build | BipartiteInit::Explicit(_)) {
        rng.shuffle(&mut cand_pool);
    }

    let mut num_non = cand_pool.len();
    if num_non == 0 {
        medoids.sort_unstable();
        let force_f64 = provider.needs_f64_finalization || provider.use_f32_gemm();
        let (n1_f, _, d1_f, _) = bipartite_nearest_two(provider, clients, &medoids, force_f64);
        let td_f: f64 = w_core.iter().zip(d1_f.iter()).map(|(&w, &d)| w * d).sum();
        return Ok(SolveResult {
            medoid_indices: medoids.into_iter().map(|v| v as i64).collect(),
            labels: n1_f.into_iter().map(|v| v as i64).collect(),
            total_deviation: td_f,
            n_iter: 0,
            n_distance_evals: provider.evals().saturating_sub(evals_before),
            regime_used: "regime2_bipartite_pam".to_string(),
            converged: true,
            diagnostics: Vec::new(),
        });
    }

    let mut pos = 0usize;
    let mut non_improving_examined = 0usize;
    let mut sweeps = 0usize;
    let mut converged = false;
    let m_blk = 2048usize;

    while sweeps < max_iter && num_non > 0 {
        let end = num_non.min(pos + batch_size);
        let batch = &cand_pool[pos..end];
        let b = batch.len();
        let (thresh, tie_tol) = pam_tolerances(tol, td);

        let mut delta_td_t = vec![0.0f64; b * k];
        for j in 0..b {
            delta_td_t[j * k..(j + 1) * k].copy_from_slice(&removal_losses);
        }
        let mut d_xc = vec![0.0f64; b];
        for r0 in (0..m).step_by(m_blk) {
            let r1 = (r0 + m_blk).min(m);
            let tile = provider.row_subset_cols(&clients[r0..r1], batch);
            let partial: Vec<(f64, Vec<f64>)> = (0..b)
                .into_par_iter()
                .map(|j| {
                    let mut loc_dxc = 0.0f64;
                    let mut loc_slots = vec![0.0f64; k];
                    for ri in 0..(r1 - r0) {
                        let o = r0 + ri;
                        let wo = w_core[o];
                        if wo == 0.0 {
                            continue;
                        }
                        let d_oc = tile[ri * b + j];
                        let d1_o = d1[o];
                        let d2_o = d2[o];
                        let own = n1[o];
                        if d_oc < d1_o {
                            loc_dxc += wo * (d_oc - d1_o);
                            loc_slots[own] += wo * (d1_o - d2_o);
                        } else if d_oc < d2_o {
                            loc_slots[own] += wo * (d_oc - d2_o);
                        }
                    }
                    (loc_dxc, loc_slots)
                })
                .collect();
            for (j, (dx, slots)) in partial.into_iter().enumerate() {
                d_xc[j] += dx;
                let dst = &mut delta_td_t[j * k..(j + 1) * k];
                for s in 0..k {
                    dst[s] += slots[s];
                }
            }
        }
        for j in 0..b {
            let dx = d_xc[j];
            let dst = &mut delta_td_t[j * k..(j + 1) * k];
            for s in 0..k {
                dst[s] += dx;
            }
        }

        let mut best_slot: isize = -1;
        let mut best_cand: isize = -1;
        let mut best_j = 0usize;
        let mut best_delta = 0.0f64;
        for slot in 0..k {
            for j in 0..b {
                let val = delta_td_t[j * k + slot];
                let better = if tie_tol <= 0.0 {
                    val < best_delta
                } else {
                    val < best_delta - tie_tol
                };
                if better {
                    best_delta = val;
                    best_slot = slot as isize;
                    best_cand = batch[j] as isize;
                    best_j = j;
                }
            }
        }

        let next_pos;
        if best_slot >= 0 && best_delta < thresh {
            let bs = best_slot as usize;
            let bc = best_cand as usize;
            let m_out = medoids[bs];
            let pool_idx = pos + best_j;

            medoids[bs] = bc;
            is_medoid[m_out] = false;
            is_medoid[bc] = true;

            if in_cand[m_out] {
                cand_pool[pool_idx] = m_out;
                next_pos = end;
            } else {
                cand_pool.remove(pool_idx);
                num_non = cand_pool.len();
                next_pos = end.saturating_sub(1);
            }

            let d_winner = provider.row_subset_cols(clients, &[bc]);
            let mut aff_local = Vec::new();
            for o in 0..m {
                if n1[o] == bs || n2[o] == bs {
                    aff_local.push(o);
                } else {
                    let d_c = d_winner[o];
                    let n1_u = n1[o];
                    let n2_u = n2[o];
                    let d1_u = d1[o];
                    let d2_u = d2[o];
                    let new_n1 = (d_c < d1_u) || (d_c == d1_u && bs < n1_u);
                    if new_n1 {
                        n2[o] = n1_u;
                        d2[o] = d1_u;
                        n1[o] = bs;
                        d1[o] = d_c;
                    } else if (d_c < d2_u) || (d_c == d2_u && bs < n2_u) {
                        n2[o] = bs;
                        d2[o] = d_c;
                    }
                }
            }

            if !aff_local.is_empty() {
                for a0 in (0..aff_local.len()).step_by(m_blk) {
                    let a1 = (a0 + m_blk).min(aff_local.len());
                    let sub_global: Vec<usize> =
                        aff_local[a0..a1].iter().map(|&li| clients[li]).collect();
                    let sub = provider.row_subset_cols(&sub_global, &medoids);
                    for (ri, &li) in aff_local[a0..a1].iter().enumerate() {
                        let row = &sub[ri * k..(ri + 1) * k];
                        let mut best_d = f64::INFINITY;
                        let mut sec_d = f64::INFINITY;
                        let mut s1 = 0usize;
                        let mut s2 = 0usize;
                        for (slot, &v) in row.iter().enumerate() {
                            if v < best_d {
                                sec_d = best_d;
                                s2 = s1;
                                best_d = v;
                                s1 = slot;
                            } else if v < sec_d {
                                sec_d = v;
                                s2 = slot;
                            }
                        }
                        n1[li] = s1;
                        d1[li] = best_d;
                        n2[li] = s2;
                        d2[li] = sec_d;
                    }
                }
            }

            td = w_core.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
            removal_losses = compute_removal_losses(&n1, &d1, &d2, &w_core, k);
            non_improving_examined = 0;
        } else {
            non_improving_examined += b;
            next_pos = end;
        }

        if next_pos >= num_non {
            pos = 0;
            sweeps += 1;
        } else {
            pos = next_pos;
        }

        if num_non == 0 || non_improving_examined >= num_non {
            converged = true;
            if sweeps == 0 {
                sweeps = 1;
            }
            break;
        }
    }

    medoids.sort_unstable();
    let force_f64 = provider.needs_f64_finalization || provider.use_f32_gemm();
    let (n1_f, _, d1_f, _) = bipartite_nearest_two(provider, clients, &medoids, force_f64);
    let td_f: f64 = w_core.iter().zip(d1_f.iter()).map(|(&w, &d)| w * d).sum();
    Ok(SolveResult {
        medoid_indices: medoids.into_iter().map(|v| v as i64).collect(),
        labels: n1_f.into_iter().map(|v| v as i64).collect(),
        total_deviation: td_f,
        n_iter: sweeps,
        n_distance_evals: provider.evals().saturating_sub(evals_before),
        regime_used: "regime2_bipartite_pam".to_string(),
        converged,
        diagnostics: Vec::new(),
    })
}

/// Bipartite Batched-FasterPAM over weighted coreset clients `(W, w_tilde)` and facility pool `C <= X`.
#[allow(clippy::too_many_arguments)]
pub fn bipartite_pam(
    input: SolveInput<'_>,
    clients: &[usize],
    client_weights: &[f64],
    k: usize,
    metric: MetricKind,
    candidates: Option<&[usize]>,
    init: BipartiteInit<'_>,
    batch_size: usize,
    tol: f64,
    max_iter: usize,
    is_metric: Option<bool>,
    ablation: &AblationConfig,
    rng: &mut FastRng,
) -> Result<SolveResult, FastMedoidError> {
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
                n > 1024,
                ablation.precision_mode,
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
                n > 1024,
                ablation.precision_mode,
                false,
                0.4,
            )
        }
    };

    bipartite_pam_with_provider(
        &provider,
        clients,
        client_weights,
        k,
        candidates,
        init,
        batch_size,
        tol,
        max_iter,
        is_metric,
        ablation,
        rng,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::pairwise_distances;

    fn make_blobs(n: usize, k: usize, d: usize, sep: f64, seed: u64) -> Vec<f64> {
        let mut rng = FastRng::from_seed(seed);
        let mut x = vec![0.0f64; n * d];
        for o in 0..n {
            let c = o % k;
            for u in 0..d {
                let center = if u == 0 { (c as f64) * sep } else { 0.0 };
                x[o * d + u] = center + (rng.next_f64() - 0.5);
            }
        }
        x
    }

    #[test]
    fn coreset_a3_rejection_and_exact_guards() {
        let x = make_blobs(30, 3, 4, 5.0, 11);
        let mut rng = FastRng::from_seed(11);
        assert!(matches!(
            build_boosted_sensitivity_coreset(
                SolveInput::FeaturesF64 { data: &x, n: 30, d: 4 },
                3,
                MetricKind::Euclidean,
                0.1,
                0.05,
                None,
                1000,
                Some(false),
                None,
                PrecisionMode::Auto,
                &mut rng,
            ),
            Err(FastMedoidError::InvalidParameter(_))
        ));
        assert!(matches!(
            build_boosted_sensitivity_coreset(
                SolveInput::FeaturesF64 { data: &x, n: 30, d: 4 },
                3,
                MetricKind::SqEuclidean,
                0.1,
                0.05,
                None,
                1000,
                Some(true),
                None,
                PrecisionMode::Auto,
                &mut rng,
            ),
            Err(FastMedoidError::InvalidParameter(_))
        ));

        // Small-n exact shortcut: n=7, k=4 -> (7/2) < 4
        let res_sm = build_boosted_sensitivity_coreset(
            SolveInput::FeaturesF64 {
                data: &x[..7 * 4],
                n: 7,
                d: 4,
            },
            4,
            MetricKind::Euclidean,
            0.1,
            0.05,
            None,
            1000,
            None,
            None,
            PrecisionMode::Auto,
            &mut rng,
        )
        .unwrap();
        assert!(res_sm.is_exact);
        assert!(res_sm.is_certified_coreset);
        assert_eq!(res_sm.indices.len(), 7);
    }

    #[test]
    fn coreset_collinear_cosine_collapse_and_outliers() {
        // Collinear cosine vectors -> seed_cost == 0.0, is_exact == true
        let mut x_col = vec![0.0f64; 90 * 4];
        for i in 0..90 {
            let scale = 1.0 + (i as f64) * 0.25;
            let dir = i % 3;
            x_col[i * 4 + dir] = scale;
        }
        let mut rng = FastRng::from_seed(42);
        let res_cos = build_boosted_sensitivity_coreset(
            SolveInput::FeaturesF64 {
                data: &x_col,
                n: 90,
                d: 4,
            },
            3,
            MetricKind::Cosine,
            0.1,
            0.05,
            None,
            1000,
            None,
            None,
            PrecisionMode::Auto,
            &mut rng,
        )
        .unwrap();
        assert_eq!(res_cos.seed_cost, 0.0);
        assert!(res_cos.is_exact);
        assert_eq!(res_cos.n_trials, 1);
        assert!(res_cos.is_certified_coreset);

        // 0.1% outlier cluster must be retained in sensitivity coreset
        let mut x_out = make_blobs(1000, 2, 6, 6.0, 203);
        x_out[999 * 6] = 1000.0;
        let res_out = build_boosted_sensitivity_coreset(
            SolveInput::FeaturesF64 {
                data: &x_out,
                n: 1000,
                d: 6,
            },
            3,
            MetricKind::Euclidean,
            0.05,
            0.05,
            None,
            500,
            None,
            None,
            PrecisionMode::Auto,
            &mut rng,
        )
        .unwrap();
        assert!(res_out.indices.contains(&999));
        let sum_w: f64 = res_out.weights.iter().sum();
        assert!((sum_w - 1000.0).abs() <= 1e-8);
        assert_eq!(res_out.n_trials, 6);
    }

    #[test]
    fn bipartite_pam_explicit_out_of_pool_and_k1_and_all_inits() {
        let n = 50usize;
        let d = 4usize;
        let x = make_blobs(n, 3, d, 6.0, 77);
        let clients: Vec<usize> = (0..n).step_by(2).collect(); // 25 even indices
        let w_core = vec![2.0f64; clients.len()];
        let cands: Vec<usize> = (1..n).step_by(2).collect(); // 25 odd indices (disjoint)
        let explicit_init = [0usize, 2, 4]; // outside cands!
        let mut rng = FastRng::from_seed(77);
        let abl = AblationConfig::default();

        let res_exp = bipartite_pam(
            SolveInput::FeaturesF64 { data: &x, n, d },
            &clients,
            &w_core,
            3,
            MetricKind::Euclidean,
            Some(&cands),
            BipartiteInit::Explicit(&explicit_init),
            16,
            1e-9,
            50,
            None,
            &abl,
            &mut rng,
        )
        .unwrap();
        assert_eq!(res_exp.regime_used, "regime2_bipartite_pam");
        assert_eq!(res_exp.medoid_indices.len(), 3);

        for init_mode in [
            BipartiteInit::PamW,
            BipartiteInit::Lab,
            BipartiteInit::Build,
            BipartiteInit::D1,
            BipartiteInit::Random,
        ] {
            let res = bipartite_pam(
                SolveInput::FeaturesF64 { data: &x, n, d },
                &clients,
                &w_core,
                3,
                MetricKind::Euclidean,
                None,
                init_mode,
                16,
                1e-9,
                50,
                None,
                &abl,
                &mut rng,
            )
            .unwrap();
            assert_eq!(res.medoid_indices.len(), 3);
            assert!(res.total_deviation.is_finite());
        }

        // k == 1 exact check against pairwise distances
        let d_mat =
            pairwise_distances(&x, n, None, d, MetricKind::Euclidean, PrecisionMode::F64, false)
                .unwrap();
        let res_k1 = bipartite_pam(
            SolveInput::PrecomputedF64 { data: &d_mat, n },
            &clients,
            &w_core,
            1,
            MetricKind::Precomputed,
            Some(&cands),
            BipartiteInit::PamW,
            16,
            1e-9,
            50,
            Some(true),
            &abl,
            &mut rng,
        )
        .unwrap();
        let best_c = res_k1.medoid_indices[0] as usize;
        assert!(cands.contains(&best_c));
        let mut min_cost = f64::INFINITY;
        for &c in &cands {
            let cost: f64 = clients
                .iter()
                .zip(w_core.iter())
                .map(|(&o, &w)| w * d_mat[o * n + c])
                .sum();
            if cost < min_cost {
                min_cost = cost;
            }
        }
        assert!((res_k1.total_deviation - min_cost).abs() <= 1e-9);
    }

    #[test]
    fn theorem6_certified_vs_auto_and_bipartite_trishell_reduction() {
        let n = 600usize;
        let d = 6usize;
        let k = 4usize;
        let x = make_blobs(n, k, d, 10.0, 4242);
        let w = vec![1.0f64; n];
        let prov = DistanceProvider::from_features_owned(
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

        // 1. Auto capped coreset: m < m_cert => is_certified_coreset = false, eps_eff >= 1.0 via m_direct
        let mut rng_auto = FastRng::from_seed(55);
        let res_auto = build_boosted_sensitivity_coreset_with_provider_certified(
            &prov,
            k,
            &w,
            0.1,
            0.05,
            None,
            120,
            None,
            false,
            &mut rng_auto,
        )
        .unwrap();
        assert!(!res_auto.is_certified_coreset);
        assert!(!res_auto.is_exact);
        assert!(res_auto.indices.len() <= 120);
        let m_cert = res_auto.m_bernstein.unwrap();
        assert!(m_cert > n / 2);
        assert!(
            res_auto.epsilon_eff >= 1.0,
            "capped coreset must report honest >= 1.0 epsilon_eff via m_direct, got {}",
            res_auto.epsilon_eff
        );

        // 2. Certified coreset when m_cert >= n/2 triggers exact full-X shortcut with m_bernstein = Some(m_cert)
        let mut rng_cert = FastRng::from_seed(55);
        let res_cert = build_boosted_sensitivity_coreset_with_provider_certified(
            &prov,
            k,
            &w,
            0.1,
            0.05,
            Some(1), // forced to boosted when certified=true
            120,     // bypassed when certified=true
            None,
            true,
            &mut rng_cert,
        )
        .unwrap();
        assert!(res_cert.is_exact);
        assert!(res_cert.is_certified_coreset);
        assert_eq!(res_cert.indices.len(), n);
        assert_eq!(res_cert.epsilon_eff, 0.0);
        assert_eq!(res_cert.m_bernstein, Some(m_cert));
        assert!(res_cert.n_trials >= 6);

        // 3. Quadratic inversion helper matches m_direct when eps_eff >= 1.0
        let b = compute_thm6_sample_bounds(100_000, 4, 4, 1, 20.0, 20.0, 21.0, 0.05, 0.1);
        assert!(b.m_cert <= b.m_direct);
        let eps_small_m = invert_effective_epsilon(&b, 0.1, 100);
        assert!(eps_small_m > 1.0);
        let eps_exact_m = invert_effective_epsilon(&b, 0.1, b.m_cert);
        assert!((eps_exact_m - 0.1).abs() <= 1e-12);

        // 4. Bipartite PAM with TriShell reduces distance evals vs unpruned with matching TD & medoids
        let clients: Vec<usize> = (0..n).step_by(3).collect();
        let w_core = vec![3.0f64; clients.len()];
        let init_exp = [0usize, 1, 2, 3];

        let mut abl_no_ts = AblationConfig::default();
        abl_no_ts.use_trishell = false;
        let mut rng_1 = FastRng::from_seed(9);
        let res_unpruned = bipartite_pam_with_provider(
            &prov,
            &clients,
            &w_core,
            k,
            None,
            BipartiteInit::Explicit(&init_exp),
            32,
            1e-9,
            50,
            None,
            &abl_no_ts,
            &mut rng_1,
        )
        .unwrap();

        let mut abl_ts = AblationConfig::default();
        abl_ts.use_trishell = true;
        abl_ts.trishell_eager_fallback = false;
        let mut rng_2 = FastRng::from_seed(9);
        let res_ts = bipartite_pam_with_provider(
            &prov,
            &clients,
            &w_core,
            k,
            None,
            BipartiteInit::Explicit(&init_exp),
            32,
            1e-9,
            50,
            None,
            &abl_ts,
            &mut rng_2,
        )
        .unwrap();

        assert_eq!(res_ts.medoid_indices, res_unpruned.medoid_indices);
        assert!((res_ts.total_deviation - res_unpruned.total_deviation).abs() <= 1e-10);
        assert!(
            res_ts.n_distance_evals < res_unpruned.n_distance_evals,
            "TriShell bipartite should cut evals: ts={} vs unpruned={}",
            res_ts.n_distance_evals,
            res_unpruned.n_distance_evals
        );
    }

    #[test]
    fn certified_large_epsilon_upgrades_to_exact_full_x() {
        let n = 400usize;
        let k = 2usize;
        let d = 6usize;
        let mut rng_data = FastRng::from_seed(10);
        let x: Vec<f64> = (0..n * d).map(|_| rng_data.next_f64() * 2.0 - 1.0).collect();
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
        let mut rng_c = FastRng::from_seed(0);
        let res = build_boosted_sensitivity_coreset_with_provider_certified(
            &prov,
            k,
            &w,
            10.0,
            0.05,
            None,
            128,
            None,
            true,
            &mut rng_c,
        )
        .unwrap();
        assert!(res.is_exact);
        assert!(res.is_certified_coreset);
        assert_eq!(res.indices.len(), n);
        assert_eq!(res.epsilon_eff, 0.0);
        assert!((res.r_w - 1.0).abs() <= 1e-12);
    }
}
