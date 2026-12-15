// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Pillar 2: `CV-Bandit++` & Sampling Solvers (`bandit_pam`, `clara`, `clarans`).
//!
//! Implements Theorems 4-5, 14, and 15.2 from `docs/BREAKTHROUGH_THEORY.md`:
//! - Non-positive residual control variates (`psi_o <= 0`) with O(1) lazy virtual arms
//! - d2-matched 1/3 Horvitz-Thompson mixture (`alpha_o <= 3`) & double renormalization
//! - Geometric-epoch Maurer-Pontil Empirical Bernstein pruning
//! - Deterministic t=0 1-shell metric pre-pruning (A1 p=1 / A2 p=2; strictly disabled under A3)
//! - Reference-hoisted, candidate-parallel, candidate-major SIMD/GEMM CV accumulation
//! - Theorem 15.2 bounded adaptive continuation

use std::f64::consts::PI;

use rayon::prelude::*;

use crate::distance::{l2_sq_f64_1x4, DistanceProvider};
use crate::init::lab_init;
use crate::pam::{
    batched_faster_pam_loop, compute_removal_losses, finalize_result, pam_tolerances,
    refresh_nearest_two_after_swap,
};
use crate::regime0::solve_regime0;
use crate::rng::{FastRng, WeightedPrefixSampler};
use crate::simd::{gemm_nt_f32_tile, gemm_nt_f64_tile, l1_f64, l2_f64, l2_sq_f64, l2_tile_nt_f64, linf_f64};
use crate::types::{
    AblationConfig, AssumptionClass, BanditPamOptions, CVBanditOptions, ClaraOptions,
    ClaransOptions, FastMedoidError, MetricKind, PrecisionMode, SolveInput, SolveResult,
};
use crate::validation::{
    validate_dissimilarity_matrix, validate_features_f32, validate_features_f64, validate_k,
    validate_metric_certification, validate_weights, ValidatedFeatures,
};

const M_REF_BLK: usize = 256;
const C_BLK: usize = 128;
const C_BLK_T0: usize = 256;
const T0_STREAM_BLK: usize = 4096;

fn build_bandit_provider(
    input: SolveInput<'_>,
    metric: MetricKind,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    ablation: &AblationConfig,
) -> Result<(DistanceProvider, Vec<f64>), FastMedoidError> {
    match input {
        SolveInput::PrecomputedF64 { data, n } => {
            if metric != MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(format!(
                    "PrecomputedF64 input requires metric='precomputed', got '{}'",
                    metric.as_str()
                )));
            }
            let d_mat = validate_dissimilarity_matrix(data, n)?;
            let (certified, ac) =
                validate_metric_certification(metric, is_metric, Some(&d_mat), n, true)?;
            let w = validate_weights(sample_weight, n)?;
            Ok((
                DistanceProvider::from_precomputed(&d_mat, n, certified, ac),
                w,
            ))
        }
        SolveInput::FeaturesF64 { data, n, d } => {
            if metric == MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f64(data, n, d)?;
            let (certified, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            let w = validate_weights(sample_weight, n)?;
            let feat = ValidatedFeatures::F64 {
                data: data.to_vec(),
                n,
                d,
            };
            let prov = DistanceProvider::from_features_owned(
                feat,
                metric,
                certified,
                ac,
                true,
                ablation.precision_mode,
                false,
                0.4,
            );
            Ok((prov, w))
        }
        SolveInput::FeaturesF32 { data, n, d } => {
            if metric == MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f32(data, n, d)?;
            let (certified, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            let w = validate_weights(sample_weight, n)?;
            let feat = ValidatedFeatures::F32 {
                data: data.to_vec(),
                n,
                d,
            };
            let prov = DistanceProvider::from_features_owned(
                feat,
                metric,
                certified,
                ac,
                true,
                ablation.precision_mode,
                false,
                0.4,
            );
            Ok((prov, w))
        }
    }
}

fn validate_cv_options(opts: &CVBanditOptions) -> Result<(), FastMedoidError> {
    if !opts.delta.is_finite() || opts.delta <= 0.0 || opts.delta >= 1.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "delta must satisfy 0 < delta < 1, got {}",
            opts.delta
        )));
    }
    if opts.top_q == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "top_q must be >= 1, got 0".to_string(),
        ));
    }
    if !opts.tol.is_finite() || opts.tol < 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "tol must be finite and >= 0, got {}",
            opts.tol
        )));
    }
    if !opts.eb_tol.is_finite() || opts.eb_tol < 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "eb_tol must be finite and >= 0, got {}",
            opts.eb_tol
        )));
    }
    Ok(())
}

/// Resolve `(allow_metric_prune, p_exponent)` under strict (A1)/(A2)/(A3) safety.
pub fn resolve_bandit_metric_prune(
    provider: &DistanceProvider,
    is_metric: Option<bool>,
    regime_used: &str,
) -> Result<(bool, u8), FastMedoidError> {
    if is_metric == Some(false)
        || regime_used.to_ascii_lowercase().contains("_a3")
    {
        return Ok((false, 1));
    }

    if provider.is_precomputed {
        if is_metric == Some(true) {
            if provider.certified {
                return Ok((true, 1));
            }
            let (cert, _) = validate_metric_certification(
                MetricKind::Precomputed,
                Some(true),
                provider.d_t_slice(),
                provider.n,
                true,
            )?;
            return Ok((cert, 1));
        }
        if provider.assumption_class == AssumptionClass::A3 {
            return Ok((false, 1));
        }
        return Ok((provider.certified, 1));
    }

    match provider.metric {
        MetricKind::Euclidean | MetricKind::Manhattan | MetricKind::Chebyshev => {
            if provider.assumption_class == AssumptionClass::A3 || !provider.certified {
                Ok((false, 1))
            } else {
                Ok((true, 1))
            }
        }
        MetricKind::SqEuclidean | MetricKind::Cosine => {
            if is_metric == Some(true) {
                return Err(FastMedoidError::InvalidParameter(format!(
                    "'{}' is not a strict triangle-inequality metric; is_metric=True is invalid",
                    provider.metric.as_str()
                )));
            }
            if provider.assumption_class == AssumptionClass::A3 {
                Ok((false, 1))
            } else {
                Ok((true, 2))
            }
        }
        MetricKind::Precomputed => unreachable!(),
    }
}

#[inline]
fn needs_f64_refresh(provider: &DistanceProvider, allow_metric_prune: bool) -> bool {
    if !allow_metric_prune || provider.is_precomputed {
        return false;
    }
    provider.needs_f64_finalization
}

/// 50/50 uniform + D^1 HT sampling distribution and weights `alpha_o <= 2`.
pub fn ht_ref_probs(w: &[f64], d1: &[f64], td: f64) -> (Vec<f64>, Vec<f64>, f64) {
    let n = w.len();
    let w_tot: f64 = w.iter().copied().sum();
    let mut p = vec![0.0f64; n];
    if td > 0.0 && td.is_finite() {
        for i in 0..n {
            let p_unif = w[i] / w_tot;
            p[i] = 0.5 * p_unif + 0.5 * (w[i] * d1[i].max(0.0) / td);
        }
    } else {
        for i in 0..n {
            p[i] = w[i] / w_tot;
        }
    }
    let p_sum: f64 = p.iter().copied().sum();
    if p_sum > 0.0 && p_sum.is_finite() {
        let inv = 1.0 / p_sum;
        for v in &mut p {
            *v *= inv;
        }
    } else {
        p.fill(1.0 / (n as f64));
    }
    let mut alpha = vec![0.0f64; n];
    for i in 0..n {
        if w[i] > 0.0 {
            alpha[i] = w[i] / (w_tot * p[i]).max(1e-300);
        }
    }
    (p, alpha, w_tot)
}

/// d_2-matched 1/3-mixture HT sampling distribution (`alpha_o <= 3`, double renormalization).
pub fn ht_d2_ref_probs(
    w: &[f64],
    d1: &[f64],
    d2: &[f64],
    td: f64,
    s2: f64,
) -> (Vec<f64>, Vec<f64>, f64) {
    let n = w.len();
    let w_tot: f64 = w.iter().copied().sum();
    let d1_bar = td / w_tot;
    let d2_bar = s2 / w_tot;

    let mut p = vec![0.0f64; n];
    let mut denom = vec![1.0f64; n];

    if td > 0.0 && s2 > 0.0 && td.is_finite() && s2.is_finite() {
        for i in 0..n {
            let d1_pos = d1[i].max(0.0);
            let d2_pos = d2[i].max(0.0);
            let p_unif = w[i] / w_tot;
            p[i] = (p_unif + w[i] * d1_pos / td + w[i] * d2_pos / s2) / 3.0;
            denom[i] = (1.0 + d1_pos / d1_bar + d2_pos / d2_bar) / 3.0;
        }
    } else if s2 > 0.0 && s2.is_finite() {
        for i in 0..n {
            let d2_pos = d2[i].max(0.0);
            let p_unif = w[i] / w_tot;
            p[i] = 0.5 * (p_unif + w[i] * d2_pos / s2);
            denom[i] = 0.5 * (1.0 + d2_pos / d2_bar);
        }
    } else {
        for i in 0..n {
            p[i] = w[i] / w_tot;
            denom[i] = 1.0;
        }
    }

    let p_sum: f64 = p.iter().copied().sum();
    let mut alpha = vec![0.0f64; n];
    if p_sum > 0.0 && p_sum.is_finite() {
        let inv_sum = 1.0 / p_sum;
        let mut p_renorm = 0.0f64;
        for v in &mut p {
            *v *= inv_sum;
            p_renorm += *v;
        }
        let eff_scale = if p_renorm != 1.0 && p_renorm > 0.0 {
            let inv_re = 1.0 / p_renorm;
            for v in &mut p {
                *v *= inv_re;
            }
            p_sum * p_renorm
        } else {
            p_sum
        };
        for i in 0..n {
            if w[i] > 0.0 {
                alpha[i] = eff_scale / denom[i].max(1e-300);
            }
        }
    } else {
        p.fill(1.0 / (n as f64));
        for i in 0..n {
            if w[i] > 0.0 {
                alpha[i] = w[i] / (w_tot * p[i]).max(1e-300);
            }
        }
    }
    (p, alpha, w_tot)
}

fn sample_refs_prefix(
    rng: &mut FastRng,
    p: &[f64],
    sampler: &WeightedPrefixSampler,
    count: usize,
    out: &mut Vec<usize>,
) {
    out.clear();
    out.reserve(count);
    for _ in 0..count {
        out.push(sampler.sample(p, rng));
    }
}

#[allow(clippy::too_many_arguments)]
fn l2_tile_nt_f64_fast(
    b_buf: &[f64],
    a_buf: &[f64],
    s_a_opt: Option<&[f64]>,
    out: &mut [f64],
    b_len: usize,
    a_len: usize,
    d: usize,
    squared: bool,
) {
    if d < 128 || b_len < 3 || a_len < 4 {
        l2_tile_nt_f64(b_buf, a_buf, out, b_len, a_len, d, squared);
        return;
    }
    let mut s_b = vec![0.0f64; b_len];
    for j in 0..b_len {
        let row = &b_buf[j * d..(j + 1) * d];
        let mut acc = 0.0f64;
        for &v in row {
            acc += v * v;
        }
        s_b[j] = acc;
    }
    let s_a_owned: Vec<f64>;
    let s_a: &[f64] = match s_a_opt {
        Some(s) => s,
        None => {
            s_a_owned = (0..a_len)
                .map(|r| {
                    let row = &a_buf[r * d..(r + 1) * d];
                    let mut acc = 0.0f64;
                    for &v in row {
                        acc += v * v;
                    }
                    acc
                })
                .collect();
            &s_a_owned
        }
    };
    gemm_nt_f64_tile(
        &b_buf[..b_len * d],
        &a_buf[..a_len * d],
        &mut out[..b_len * a_len],
        b_len,
        a_len,
        d,
    );
    let cancel_thr =
        (0.05f64).max(((2 * d + 8) as f64) * 1.1102230246251565e-16 / 1e-13).min(0.25);
    for j in 0..b_len {
        let sb = s_b[j];
        let b_row = &b_buf[j * d..(j + 1) * d];
        let out_row = &mut out[j * a_len..(j + 1) * a_len];
        for r in 0..a_len {
            let sum_s = sb + s_a[r];
            let d2 = (sum_s - 2.0 * out_row[r]).max(0.0);
            let sq = if !d2.is_finite() || !sum_s.is_finite() || d2 <= cancel_thr * sum_s {
                l2_sq_f64(b_row, &a_buf[r * d..(r + 1) * d]).max(0.0)
            } else {
                d2
            };
            out_row[r] = if squared { sq } else { sq.sqrt() };
        }
    }
}

struct Shell1Stats {
    cl_has_pos: Vec<bool>,
    cl_w: Vec<f64>,
    cl_rho_min: Vec<f64>,
    cl_rho_max: Vec<f64>,
    cl_rho2_min: Vec<f64>,
    cl_rho2_max: Vec<f64>,
    cl_tau1: Vec<f64>,
    cl_taup: Vec<f64>,
    cl_rem_loss: Vec<f64>,
}

fn compute_rho12_f64(
    provider: &DistanceProvider,
    medoids: &[usize],
    n1: &[usize],
    n2: &[usize],
    d1: &[f64],
    d2: &[f64],
    p_exp: u8,
) -> (Vec<f64>, Vec<f64>) {
    let n = provider.n;
    let k = medoids.len();
    if p_exp == 1 {
        let rho1: Vec<f64> = d1.iter().map(|&v| v.max(0.0)).collect();
        let rho2: Vec<f64> = if k <= 1 {
            vec![0.0; n]
        } else {
            d2.iter().map(|&v| v.max(0.0)).collect()
        };
        return (rho1, rho2);
    }

    if !provider.is_precomputed && provider.metric == MetricKind::Cosine {
        let prep = provider.cosine.as_ref().unwrap();
        let mut rho1 = vec![0.0f64; n];
        let mut rho2 = vec![0.0f64; n];
        rho1.par_iter_mut()
            .zip(rho2.par_iter_mut())
            .enumerate()
            .for_each(|(o, (r1, r2))| {
                let m1 = medoids[n1[o]];
                *r1 = prep.half_chord_pair(o, m1);
                if k > 1 {
                    let m2 = medoids[n2[o]];
                    *r2 = prep.half_chord_pair(o, m2);
                }
            });
        return (rho1, rho2);
    }

    let rho1: Vec<f64> = d1.iter().map(|&v| v.max(0.0).sqrt()).collect();
    let rho2: Vec<f64> = if k <= 1 {
        vec![0.0; n]
    } else {
        d2.iter().map(|&v| v.max(0.0).sqrt()).collect()
    };
    (rho1, rho2)
}

#[allow(clippy::too_many_arguments)]
fn pack_1shell_stats(
    n1: &[usize],
    d1: &[f64],
    rho1_all: &[f64],
    rho2_all: &[f64],
    w: &[f64],
    k: usize,
    removal_losses: &[f64],
) -> Shell1Stats {
    let mut cl_w = vec![0.0f64; k];
    let mut cl_rho_min = vec![f64::INFINITY; k];
    let mut cl_rho_max = vec![0.0f64; k];
    let mut cl_rho2_min = vec![f64::INFINITY; k];
    let mut cl_rho2_max = vec![0.0f64; k];
    let mut cl_tau1 = vec![0.0f64; k];
    let mut cl_taup = vec![0.0f64; k];

    for o in 0..n1.len() {
        let w_o = w[o];
        if w_o > 0.0 {
            let s = n1[o];
            let r1 = rho1_all[o];
            let r2 = rho2_all[o];
            cl_w[s] += w_o;
            cl_tau1[s] += w_o * r1;
            cl_taup[s] += w_o * d1[o].max(0.0);
            if r1 < cl_rho_min[s] {
                cl_rho_min[s] = r1;
            }
            if r1 > cl_rho_max[s] {
                cl_rho_max[s] = r1;
            }
            if r2 < cl_rho2_min[s] {
                cl_rho2_min[s] = r2;
            }
            if r2 > cl_rho2_max[s] {
                cl_rho2_max[s] = r2;
            }
        }
    }

    let mut cl_has_pos = vec![false; k];
    let mut cl_rem_loss = vec![0.0f64; k];
    for s in 0..k {
        if cl_w[s] > 0.0 {
            cl_has_pos[s] = true;
            cl_rem_loss[s] = removal_losses[s];
        } else {
            cl_rho_min[s] = 0.0;
            cl_rho2_min[s] = 0.0;
        }
    }

    Shell1Stats {
        cl_has_pos,
        cl_w,
        cl_rho_min,
        cl_rho_max,
        cl_rho2_min,
        cl_rho2_max,
        cl_tau1,
        cl_taup,
        cl_rem_loss,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_t0_lb_row(
    r_row: &[f64],
    stats: &Shell1Stats,
    p_exp: u8,
    thresh: f64,
    g_lb: &mut [f64],
    h_lb: &mut [f64],
    prefix_g: &mut [f64],
    suffix_g: &mut [f64],
    act_row: &mut [bool],
) -> bool {
    let k = r_row.len();
    const EPS_SCALE: f64 = 1e-11;
    for j in 0..k {
        if !stats.cl_has_pos[j] {
            g_lb[j] = 0.0;
            h_lb[j] = 0.0;
            continue;
        }
        let r_j = r_row[j];
        let s_rmin = stats.cl_rho_min[j];
        let s_rmax = stats.cl_rho_max[j];
        let s_r2min = stats.cl_rho2_min[j];
        let s_r2max = stats.cl_rho2_max[j];
        let s_w = stats.cl_w[j];
        let tau1 = stats.cl_tau1[j];
        let taup = stats.cl_taup[j];
        let rem_l = stats.cl_rem_loss[j];

        let mx_s = r_j.max(s_rmax).max(1.0);
        let eps_s = EPS_SCALE * mx_s;
        let r_lo = (r_j - eps_s).max(0.0);
        let r_hi = r_j + eps_s;

        let mut lb_s: f64;
        if r_j >= 2.0 * s_rmax + eps_s {
            lb_s = 0.0;
        } else if r_j <= 2.0 * s_rmin - eps_s {
            if p_exp == 1 {
                lb_s = (s_w * r_lo - 2.0 * tau1).max(-s_w * r_hi);
            } else {
                lb_s = s_w * r_j * r_j
                    - 2.0 * r_j * tau1
                    - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s) * s_w;
            }
            if lb_s > 0.0 {
                lb_s = 0.0;
            }
        } else {
            let psi_max = if p_exp == 1 {
                (r_lo - 2.0 * s_rmax).max(-r_hi)
            } else {
                (r_j * r_j - 2.0 * r_j * s_rmax - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s))
                    .min(0.0)
            };
            lb_s = (-taup).max(s_w * psi_max);
            if lb_s > 0.0 {
                lb_s = 0.0;
            }
        }

        let mx_own = mx_s.max(s_r2max);
        let eps_own = EPS_SCALE * mx_own;
        let hlb_s = if r_j >= s_rmax + s_r2max + eps_own {
            rem_l
        } else if r_j >= s_rmax + eps_own {
            let mut d_under = (r_j - s_rmax - eps_own).max(0.0);
            let (d2_min, d2_max) = if p_exp == 2 {
                d_under *= d_under;
                (s_r2min * s_r2min, s_r2max * s_r2max)
            } else {
                (s_r2min, s_r2max)
            };
            let gap2 = (d2_max - d_under).max(0.0);
            let c2_v = rem_l - s_w * gap2;
            let c3_v = s_w * d_under.min(d2_min) - taup;
            lb_s.max(c2_v).max(c3_v)
        } else {
            lb_s
        };

        g_lb[j] = lb_s;
        h_lb[j] = hlb_s;
    }

    prefix_g[0] = 0.0;
    for j in 1..k {
        prefix_g[j] = prefix_g[j - 1] + g_lb[j - 1];
    }
    suffix_g[k - 1] = 0.0;
    for j in (0..(k - 1)).rev() {
        suffix_g[j] = suffix_g[j + 1] + g_lb[j + 1];
    }
    let mut any_act = false;
    for i in 0..k {
        let lb_i = prefix_g[i] + suffix_g[i] + h_lb[i];
        let is_act = lb_i < thresh;
        act_row[i] = is_act;
        if is_act {
            any_act = true;
        }
    }
    any_act
}

#[allow(clippy::too_many_arguments)]
fn preprune_t0_cpu_chunk(
    provider: &DistanceProvider,
    medoids: &[usize],
    n1_eff: &[usize],
    rho1_all: &[f64],
    stats: &Shell1Stats,
    act_cands: &[usize],
    p_exp: u8,
    thresh: f64,
    use_l2_tile: bool,
    use_cos_tile: bool,
    m_buf: &[f64],
    m_norms: &[f64],
    act_virt: &mut [bool],
    keep: &mut [bool],
) {
    let k = medoids.len();
    let d = provider.d;
    let m_len = act_cands.len();
    if m_len == 0 {
        return;
    }
    struct T0Scratch {
        b_buf: Vec<f64>,
        r_tile: Vec<f64>,
        g_lb: Vec<f64>,
        h_lb: Vec<f64>,
        prefix_g: Vec<f64>,
        suffix_g: Vec<f64>,
    }

    act_cands
        .par_chunks(C_BLK_T0)
        .zip(act_virt[..m_len * k].par_chunks_mut(C_BLK_T0 * k))
        .zip(keep[..m_len].par_chunks_mut(C_BLK_T0))
        .for_each_init(
            || T0Scratch {
                b_buf: if use_l2_tile || use_cos_tile {
                    vec![0.0f64; C_BLK_T0 * d]
                } else {
                    Vec::new()
                },
                r_tile: vec![0.0f64; C_BLK_T0 * k],
                g_lb: vec![0.0f64; k],
                h_lb: vec![0.0f64; k],
                prefix_g: vec![0.0f64; k],
                suffix_g: vec![0.0f64; k],
            },
            |scr, ((c_chunk, virt_chunk), keep_chunk)| {
                let c_len = c_chunk.len();
                let r_tile = &mut scr.r_tile[..c_len * k];
                if use_l2_tile {
                    for (ci, &cand) in c_chunk.iter().enumerate() {
                        scr.b_buf[ci * d..(ci + 1) * d]
                            .copy_from_slice(&provider.x_f64[cand * d..(cand + 1) * d]);
                    }
                    l2_tile_nt_f64_fast(
                        &scr.b_buf[..c_len * d],
                        m_buf,
                        Some(m_norms),
                        r_tile,
                        c_len,
                        k,
                        d,
                        false,
                    );
                    for (ci, &cand) in c_chunk.iter().enumerate() {
                        for (j, &m) in medoids.iter().enumerate() {
                            if cand == m {
                                r_tile[ci * k + j] = 0.0;
                            }
                        }
                        r_tile[ci * k + n1_eff[cand]] = rho1_all[cand];
                    }
                } else if use_cos_tile {
                    let prep = provider.cosine.as_ref().unwrap();
                    for (ci, &cand) in c_chunk.iter().enumerate() {
                        scr.b_buf[ci * d..(ci + 1) * d].copy_from_slice(prep.row(cand));
                    }
                    l2_tile_nt_f64(&scr.b_buf[..c_len * d], m_buf, r_tile, c_len, k, d, true);
                    for (ci, &cand) in c_chunk.iter().enumerate() {
                        let zc = prep.zero_mask[cand];
                        for (j, &m) in medoids.iter().enumerate() {
                            if cand == m {
                                r_tile[ci * k + j] = 0.0;
                            } else if zc || prep.zero_mask[m] {
                                r_tile[ci * k + j] = if zc && prep.zero_mask[m] { 0.0 } else { 1.0 };
                            } else {
                                r_tile[ci * k + j] = (0.5 * r_tile[ci * k + j].max(0.0)).sqrt();
                            }
                        }
                        r_tile[ci * k + n1_eff[cand]] = rho1_all[cand];
                    }
                } else {
                    for (ci, &cand) in c_chunk.iter().enumerate() {
                        for (j, &m) in medoids.iter().enumerate() {
                            r_tile[ci * k + j] = provider.rho_pair(cand, m, p_exp);
                        }
                        r_tile[ci * k + n1_eff[cand]] = rho1_all[cand];
                    }
                }

                for ci in 0..c_len {
                    keep_chunk[ci] = eval_t0_lb_row(
                        &r_tile[ci * k..(ci + 1) * k],
                        stats,
                        p_exp,
                        thresh,
                        &mut scr.g_lb,
                        &mut scr.h_lb,
                        &mut scr.prefix_g,
                        &mut scr.suffix_g,
                        &mut virt_chunk[ci * k..(ci + 1) * k],
                    );
                }
            },
        );
}

#[allow(clippy::too_many_arguments)]
fn run_t0_metric_preprune(
    provider: &DistanceProvider,
    medoids: &[usize],
    n1: &[usize],
    n2: &[usize],
    d1: &[f64],
    d2: &[f64],
    w: &[f64],
    removal_losses: &[f64],
    act_cands: &[usize],
    m_act: usize,
    p_exp: u8,
    thresh: f64,
    act_virt: &mut [bool],
    keep: &mut [bool],
    already_f64: bool,
) {
    if m_act == 0 {
        return;
    }
    let k = medoids.len();
    let owned_f64;
    let (n1_eff, n2_eff, d1_eff, d2_eff, rem_eff): (&[usize], &[usize], &[f64], &[f64], Vec<f64>) =
        if !already_f64 && needs_f64_refresh(provider, true) {
            owned_f64 = provider.nearest_two_f64(medoids);
            let rem = compute_removal_losses(&owned_f64.0, &owned_f64.2, &owned_f64.3, w, k);
            (&owned_f64.0, &owned_f64.1, &owned_f64.2, &owned_f64.3, rem)
        } else {
            (n1, n2, d1, d2, removal_losses.to_vec())
        };

    let (rho1_all, rho2_all) =
        compute_rho12_f64(provider, medoids, n1_eff, n2_eff, d1_eff, d2_eff, p_exp);
    let stats = pack_1shell_stats(n1_eff, d1_eff, &rho1_all, &rho2_all, w, k, &rem_eff);

    provider.add_evals((m_act * k) as u64);

    let mut gpu_done_until = 0usize;
    if let Some(gpu) = provider.gpu_accel() {
        if !gpu.uses_f32_gemm()
            && !provider.is_precomputed
            && m_act.saturating_mul(k).saturating_mul(provider.d) >= provider.gpu_tile_ops_thresh()
            && matches!(
                provider.metric,
                MetricKind::Euclidean | MetricKind::SqEuclidean | MetricKind::Cosine
            )
        {
            let t0_metric = if provider.metric == MetricKind::SqEuclidean {
                Some(MetricKind::Euclidean)
            } else {
                None
            };
            let is_cos = provider.metric == MetricKind::Cosine;
            let cos_prep = provider.cosine.as_ref();
            let mut r_chunk = vec![0.0f64; m_act.min(T0_STREAM_BLK) * k];
            for c0 in (0..m_act).step_by(T0_STREAM_BLK) {
                let c1 = (c0 + T0_STREAM_BLK).min(m_act);
                let chunk_len = c1 - c0;
                let r_sl = &mut r_chunk[..chunk_len * k];
                if gpu
                    .eval_submatrix_f64(&act_cands[c0..c1], medoids, t0_metric, r_sl)
                    .is_some()
                {
                    act_cands[c0..c1]
                        .par_chunks(C_BLK_T0)
                        .zip(r_sl.par_chunks_mut(C_BLK_T0 * k))
                        .zip(act_virt[c0 * k..c1 * k].par_chunks_mut(C_BLK_T0 * k))
                        .zip(keep[c0..c1].par_chunks_mut(C_BLK_T0))
                        .for_each_init(
                            || {
                                (
                                    vec![0.0f64; k],
                                    vec![0.0f64; k],
                                    vec![0.0f64; k],
                                    vec![0.0f64; k],
                                )
                            },
                            |(g_lb, h_lb, prefix_g, suffix_g),
                             (((c_blk, r_blk), virt_blk), keep_blk)| {
                                for (ci, &cand) in c_blk.iter().enumerate() {
                                    let row = &mut r_blk[ci * k..(ci + 1) * k];
                                    if is_cos {
                                        let prep = cos_prep.unwrap();
                                        let zc = prep.zero_mask[cand];
                                        for (j, &m) in medoids.iter().enumerate() {
                                            if cand == m {
                                                row[j] = 0.0;
                                            } else if zc || prep.zero_mask[m] {
                                                row[j] = if zc && prep.zero_mask[m] { 0.0 } else { 1.0 };
                                            } else {
                                                row[j] = row[j].max(0.0).sqrt();
                                            }
                                        }
                                    }
                                    row[n1_eff[cand]] = rho1_all[cand];
                                    keep_blk[ci] = eval_t0_lb_row(
                                        row,
                                        &stats,
                                        p_exp,
                                        thresh,
                                        g_lb,
                                        h_lb,
                                        prefix_g,
                                        suffix_g,
                                        &mut virt_blk[ci * k..(ci + 1) * k],
                                    );
                                }
                            },
                        );
                    gpu_done_until = c1;
                } else {
                    break;
                }
            }
            if gpu_done_until == m_act {
                return;
            }
        }
    }

    let use_l2_tile = !provider.is_precomputed
        && matches!(provider.metric, MetricKind::Euclidean | MetricKind::SqEuclidean)
        && provider.d >= 4;
    let use_cos_tile =
        !provider.is_precomputed && provider.metric == MetricKind::Cosine && provider.d >= 4;
    let d = provider.d;
    let m_buf: Vec<f64> = if use_l2_tile {
        let mut buf = vec![0.0f64; k * d];
        for (j, &m) in medoids.iter().enumerate() {
            buf[j * d..(j + 1) * d].copy_from_slice(&provider.x_f64[m * d..(m + 1) * d]);
        }
        buf
    } else if use_cos_tile {
        let prep = provider.cosine.as_ref().unwrap();
        let mut buf = vec![0.0f64; k * d];
        for (j, &m) in medoids.iter().enumerate() {
            buf[j * d..(j + 1) * d].copy_from_slice(prep.row(m));
        }
        buf
    } else {
        Vec::new()
    };
    let m_norms: Vec<f64> = if use_l2_tile && d >= 128 {
        (0..k)
            .map(|j| m_buf[j * d..(j + 1) * d].iter().map(|&v| v * v).sum())
            .collect()
    } else {
        Vec::new()
    };

    preprune_t0_cpu_chunk(
        provider,
        medoids,
        n1_eff,
        &rho1_all,
        &stats,
        &act_cands[gpu_done_until..m_act],
        p_exp,
        thresh,
        use_l2_tile,
        use_cos_tile,
        &m_buf,
        &m_norms,
        &mut act_virt[gpu_done_until * k..m_act * k],
        &mut keep[gpu_done_until..m_act],
    );
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn stream_t0_metric_preprune(
    provider: &DistanceProvider,
    medoids: &[usize],
    n1: &[usize],
    n2: &[usize],
    d1: &[f64],
    d2: &[f64],
    w: &[f64],
    removal_losses: &[f64],
    non_medoids: &[usize],
    p_exp: u8,
    thresh: f64,
    already_f64: bool,
    out_cands: &mut Vec<usize>,
    out_virt: &mut Vec<bool>,
) -> usize {
    out_cands.clear();
    out_virt.clear();
    let total_non = non_medoids.len();
    if total_non == 0 {
        return 0;
    }

    let k = medoids.len();
    let owned_f64;
    let (n1_eff, n2_eff, d1_eff, d2_eff, rem_eff): (&[usize], &[usize], &[f64], &[f64], Vec<f64>) =
        if !already_f64 && needs_f64_refresh(provider, true) {
            owned_f64 = provider.nearest_two_f64(medoids);
            let rem = compute_removal_losses(&owned_f64.0, &owned_f64.2, &owned_f64.3, w, k);
            (&owned_f64.0, &owned_f64.1, &owned_f64.2, &owned_f64.3, rem)
        } else {
            (n1, n2, d1, d2, removal_losses.to_vec())
        };

    let (rho1_all, rho2_all) =
        compute_rho12_f64(provider, medoids, n1_eff, n2_eff, d1_eff, d2_eff, p_exp);
    let stats = pack_1shell_stats(n1_eff, d1_eff, &rho1_all, &rho2_all, w, k, &rem_eff);

    provider.add_evals((total_non * k) as u64);

    let blk_cap = total_non.min(T0_STREAM_BLK);
    let mut chunk_virt = vec![false; blk_cap * k];
    let mut chunk_keep = vec![false; blk_cap];

    let can_gpu_f64 = provider
        .gpu_accel()
        .is_some_and(|g| !g.uses_f32_gemm())
        && !provider.is_precomputed
        && total_non.saturating_mul(k).saturating_mul(provider.d) >= provider.gpu_tile_ops_thresh()
        && matches!(
            provider.metric,
            MetricKind::Euclidean | MetricKind::SqEuclidean | MetricKind::Cosine
        );
    let mut r_chunk = if can_gpu_f64 {
        vec![0.0f64; blk_cap * k]
    } else {
        Vec::new()
    };

    let use_l2_tile = !provider.is_precomputed
        && matches!(provider.metric, MetricKind::Euclidean | MetricKind::SqEuclidean)
        && provider.d >= 4;
    let use_cos_tile =
        !provider.is_precomputed && provider.metric == MetricKind::Cosine && provider.d >= 4;
    let d = provider.d;
    let m_buf: Vec<f64> = if use_l2_tile {
        let mut buf = vec![0.0f64; k * d];
        for (j, &m) in medoids.iter().enumerate() {
            buf[j * d..(j + 1) * d].copy_from_slice(&provider.x_f64[m * d..(m + 1) * d]);
        }
        buf
    } else if use_cos_tile {
        let prep = provider.cosine.as_ref().unwrap();
        let mut buf = vec![0.0f64; k * d];
        for (j, &m) in medoids.iter().enumerate() {
            buf[j * d..(j + 1) * d].copy_from_slice(prep.row(m));
        }
        buf
    } else {
        Vec::new()
    };
    let m_norms: Vec<f64> = if use_l2_tile && d >= 128 {
        (0..k)
            .map(|j| m_buf[j * d..(j + 1) * d].iter().map(|&v| v * v).sum())
            .collect()
    } else {
        Vec::new()
    };

    let t0_metric = if provider.metric == MetricKind::SqEuclidean {
        Some(MetricKind::Euclidean)
    } else {
        None
    };
    let is_cos = provider.metric == MetricKind::Cosine;
    let cos_prep = provider.cosine.as_ref();

    let mut n_arm_eff = 0usize;
    let mut gpu_ok = can_gpu_f64;

    for chunk in non_medoids.chunks(T0_STREAM_BLK) {
        let chunk_len = chunk.len();
        let virt_sl = &mut chunk_virt[..chunk_len * k];
        let keep_sl = &mut chunk_keep[..chunk_len];

        let mut handled_gpu = false;
        if gpu_ok {
            if let Some(gpu) = provider.gpu_accel() {
                let r_sl = &mut r_chunk[..chunk_len * k];
                if gpu
                    .eval_submatrix_f64(chunk, medoids, t0_metric, r_sl)
                    .is_some()
                {
                    chunk
                        .par_chunks(C_BLK_T0)
                        .zip(r_sl.par_chunks_mut(C_BLK_T0 * k))
                        .zip(virt_sl.par_chunks_mut(C_BLK_T0 * k))
                        .zip(keep_sl.par_chunks_mut(C_BLK_T0))
                        .for_each_init(
                            || {
                                (
                                    vec![0.0f64; k],
                                    vec![0.0f64; k],
                                    vec![0.0f64; k],
                                    vec![0.0f64; k],
                                )
                            },
                            |(g_lb, h_lb, prefix_g, suffix_g),
                             (((c_blk, r_blk), v_blk), k_blk)| {
                                for (ci, &cand) in c_blk.iter().enumerate() {
                                    let row = &mut r_blk[ci * k..(ci + 1) * k];
                                    if is_cos {
                                        let prep = cos_prep.unwrap();
                                        let zc = prep.zero_mask[cand];
                                        for (j, &m) in medoids.iter().enumerate() {
                                            if cand == m {
                                                row[j] = 0.0;
                                            } else if zc || prep.zero_mask[m] {
                                                row[j] = if zc && prep.zero_mask[m] { 0.0 } else { 1.0 };
                                            } else {
                                                row[j] = row[j].max(0.0).sqrt();
                                            }
                                        }
                                    }
                                    row[n1_eff[cand]] = rho1_all[cand];
                                    k_blk[ci] = eval_t0_lb_row(
                                        row,
                                        &stats,
                                        p_exp,
                                        thresh,
                                        g_lb,
                                        h_lb,
                                        prefix_g,
                                        suffix_g,
                                        &mut v_blk[ci * k..(ci + 1) * k],
                                    );
                                }
                            },
                        );
                    handled_gpu = true;
                } else {
                    gpu_ok = false;
                }
            }
        }

        if !handled_gpu {
            preprune_t0_cpu_chunk(
                provider,
                medoids,
                n1_eff,
                &rho1_all,
                &stats,
                chunk,
                p_exp,
                thresh,
                use_l2_tile,
                use_cos_tile,
                &m_buf,
                &m_norms,
                virt_sl,
                keep_sl,
            );
        }

        for (ci, &cand) in chunk.iter().enumerate() {
            if keep_sl[ci] {
                out_cands.push(cand);
                let src = &virt_sl[ci * k..(ci + 1) * k];
                out_virt.extend_from_slice(src);
                for &active in src {
                    if active {
                        n_arm_eff += 1;
                    }
                }
            }
        }
    }

    if out_cands.capacity() > 2 * out_cands.len().max(64) {
        out_cands.shrink_to(out_cands.len());
    }
    if out_virt.capacity() > 2 * out_virt.len().max(64) {
        out_virt.shrink_to(out_virt.len());
    }
    n_arm_eff
}

#[inline]
fn n_virt_bytes(k: usize) -> usize {
    (k + 7) / 8
}

#[inline]
fn virt_get(bits: &[u8], n_bytes: usize, j: usize, s: usize) -> bool {
    (bits[j * n_bytes + (s >> 3)] >> (s & 7)) & 1 != 0
}

#[inline]
fn virt_clear(bits: &mut [u8], n_bytes: usize, j: usize, s: usize) {
    bits[j * n_bytes + (s >> 3)] &= !(1u8 << (s & 7));
}

#[allow(clippy::too_many_arguments)]
fn stream_t0_metric_preprune_packed(
    provider: &DistanceProvider,
    medoids: &[usize],
    n1: &[usize],
    n2: &[usize],
    d1: &[f64],
    d2: &[f64],
    w: &[f64],
    removal_losses: &[f64],
    non_medoids: &[usize],
    p_exp: u8,
    thresh: f64,
    already_f64: bool,
    out_cands: &mut Vec<usize>,
    out_virt_bits: &mut Vec<u8>,
) -> usize {
    out_cands.clear();
    out_virt_bits.clear();
    let total_non = non_medoids.len();
    if total_non == 0 {
        return 0;
    }

    let k = medoids.len();
    let n_vb = n_virt_bytes(k);
    let owned_f64;
    let (n1_eff, n2_eff, d1_eff, d2_eff, rem_eff): (&[usize], &[usize], &[f64], &[f64], Vec<f64>) =
        if !already_f64 && needs_f64_refresh(provider, true) {
            owned_f64 = provider.nearest_two_f64(medoids);
            let rem = compute_removal_losses(&owned_f64.0, &owned_f64.2, &owned_f64.3, w, k);
            (&owned_f64.0, &owned_f64.1, &owned_f64.2, &owned_f64.3, rem)
        } else {
            (n1, n2, d1, d2, removal_losses.to_vec())
        };

    let (rho1_all, rho2_all) =
        compute_rho12_f64(provider, medoids, n1_eff, n2_eff, d1_eff, d2_eff, p_exp);
    let stats = pack_1shell_stats(n1_eff, d1_eff, &rho1_all, &rho2_all, w, k, &rem_eff);

    provider.add_evals((total_non * k) as u64);

    let blk_cap = total_non.min(T0_STREAM_BLK);
    let mut chunk_virt = vec![false; blk_cap * k];
    let mut chunk_keep = vec![false; blk_cap];

    let can_gpu_f64 = provider
        .gpu_accel()
        .is_some_and(|g| !g.uses_f32_gemm())
        && !provider.is_precomputed
        && total_non.saturating_mul(k).saturating_mul(provider.d) >= provider.gpu_tile_ops_thresh()
        && matches!(
            provider.metric,
            MetricKind::Euclidean | MetricKind::SqEuclidean | MetricKind::Cosine
        );
    let mut r_chunk = if can_gpu_f64 {
        vec![0.0f64; blk_cap * k]
    } else {
        Vec::new()
    };

    let use_l2_tile = !provider.is_precomputed
        && matches!(provider.metric, MetricKind::Euclidean | MetricKind::SqEuclidean)
        && provider.d >= 4;
    let use_cos_tile =
        !provider.is_precomputed && provider.metric == MetricKind::Cosine && provider.d >= 4;
    let d = provider.d;
    let m_buf: Vec<f64> = if use_l2_tile {
        let mut buf = vec![0.0f64; k * d];
        for (j, &m) in medoids.iter().enumerate() {
            buf[j * d..(j + 1) * d].copy_from_slice(&provider.x_f64[m * d..(m + 1) * d]);
        }
        buf
    } else if use_cos_tile {
        let prep = provider.cosine.as_ref().unwrap();
        let mut buf = vec![0.0f64; k * d];
        for (j, &m) in medoids.iter().enumerate() {
            buf[j * d..(j + 1) * d].copy_from_slice(prep.row(m));
        }
        buf
    } else {
        Vec::new()
    };
    let m_norms: Vec<f64> = if use_l2_tile && d >= 128 {
        (0..k)
            .map(|j| m_buf[j * d..(j + 1) * d].iter().map(|&v| v * v).sum())
            .collect()
    } else {
        Vec::new()
    };

    let t0_metric = if provider.metric == MetricKind::SqEuclidean {
        Some(MetricKind::Euclidean)
    } else {
        None
    };
    let is_cos = provider.metric == MetricKind::Cosine;
    let cos_prep = provider.cosine.as_ref();

    let mut n_arm_eff = 0usize;
    let mut gpu_ok = can_gpu_f64;

    for chunk in non_medoids.chunks(T0_STREAM_BLK) {
        let chunk_len = chunk.len();
        let virt_sl = &mut chunk_virt[..chunk_len * k];
        let keep_sl = &mut chunk_keep[..chunk_len];

        let mut handled_gpu = false;
        if gpu_ok {
            if let Some(gpu) = provider.gpu_accel() {
                let r_sl = &mut r_chunk[..chunk_len * k];
                if gpu
                    .eval_submatrix_f64(chunk, medoids, t0_metric, r_sl)
                    .is_some()
                {
                    chunk
                        .par_chunks(C_BLK_T0)
                        .zip(r_sl.par_chunks_mut(C_BLK_T0 * k))
                        .zip(virt_sl.par_chunks_mut(C_BLK_T0 * k))
                        .zip(keep_sl.par_chunks_mut(C_BLK_T0))
                        .for_each_init(
                            || {
                                (
                                    vec![0.0f64; k],
                                    vec![0.0f64; k],
                                    vec![0.0f64; k],
                                    vec![0.0f64; k],
                                )
                            },
                            |(g_lb, h_lb, prefix_g, suffix_g),
                             (((c_blk, r_blk), v_blk), k_blk)| {
                                for (ci, &cand) in c_blk.iter().enumerate() {
                                    let row = &mut r_blk[ci * k..(ci + 1) * k];
                                    if is_cos {
                                        let prep = cos_prep.unwrap();
                                        let zc = prep.zero_mask[cand];
                                        for (j, &m) in medoids.iter().enumerate() {
                                            if cand == m {
                                                row[j] = 0.0;
                                            } else if zc || prep.zero_mask[m] {
                                                row[j] = if zc && prep.zero_mask[m] { 0.0 } else { 1.0 };
                                            } else {
                                                row[j] = row[j].max(0.0).sqrt();
                                            }
                                        }
                                    }
                                    row[n1_eff[cand]] = rho1_all[cand];
                                    k_blk[ci] = eval_t0_lb_row(
                                        row,
                                        &stats,
                                        p_exp,
                                        thresh,
                                        g_lb,
                                        h_lb,
                                        prefix_g,
                                        suffix_g,
                                        &mut v_blk[ci * k..(ci + 1) * k],
                                    );
                                }
                            },
                        );
                    handled_gpu = true;
                } else {
                    gpu_ok = false;
                }
            }
        }

        if !handled_gpu {
            preprune_t0_cpu_chunk(
                provider,
                medoids,
                n1_eff,
                &rho1_all,
                &stats,
                chunk,
                p_exp,
                thresh,
                use_l2_tile,
                use_cos_tile,
                &m_buf,
                &m_norms,
                virt_sl,
                keep_sl,
            );
        }

        for (ci, &cand) in chunk.iter().enumerate() {
            if keep_sl[ci] {
                out_cands.push(cand);
                let src = &virt_sl[ci * k..(ci + 1) * k];
                let base = out_virt_bits.len();
                out_virt_bits.resize(base + n_vb, 0u8);
                let dst = &mut out_virt_bits[base..base + n_vb];
                for (s, &active) in src.iter().enumerate() {
                    if active {
                        dst[s >> 3] |= 1u8 << (s & 7);
                        n_arm_eff += 1;
                    }
                }
            }
        }
    }

    if out_cands.capacity() > 2 * out_cands.len().max(64) {
        out_cands.shrink_to(out_cands.len());
    }
    if out_virt_bits.capacity() > 2 * out_virt_bits.len().max(64) {
        out_virt_bits.shrink_to(out_virt_bits.len());
    }
    n_arm_eff
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate_cv_candidate_slice(
    dists_row: &[f64],
    d1_ref: &[f64],
    d2_ref: &[f64],
    a_ref: &[f64],
    n1_ref: &[usize],
    use_cv: bool,
    sigma_non: &mut f64,
    q_non: &mut f64,
    sigma_own: &mut [f64],
    q_own: &mut [f64],
) {
    let mut acc_sn = 0.0f64;
    let mut acc_qn = 0.0f64;
    let m_ref = dists_row.len();
    if use_cv {
        for r in 0..m_ref {
            let a_r = a_ref[r];
            if a_r == 0.0 {
                continue;
            }
            let d_oc = dists_row[r];
            let d1_r = d1_ref[r];
            let d2_r = d2_ref[r];
            if d_oc < d1_r {
                let z_non = a_r * (d_oc - d1_r);
                let d_own = a_r * (d1_r - d2_r);
                acc_sn += z_non;
                acc_qn += z_non * z_non;
                let s = n1_ref[r];
                sigma_own[s] += d_own;
                q_own[s] += d_own * (2.0 * z_non + d_own);
            } else if d_oc < d2_r {
                let d_own = a_r * (d_oc - d2_r);
                let s = n1_ref[r];
                sigma_own[s] += d_own;
                q_own[s] += d_own * d_own;
            }
        }
    } else {
        for r in 0..m_ref {
            let a_r = a_ref[r];
            if a_r == 0.0 {
                continue;
            }
            let d_oc = dists_row[r];
            let d1_r = d1_ref[r];
            if d_oc < d1_r {
                let z_non = a_r * (d_oc - d1_r);
                acc_sn += z_non;
                acc_qn += z_non * z_non;
            } else {
                let d2_r = d2_ref[r];
                let d_own = a_r * (d_oc.min(d2_r) - d1_r);
                if d_own != 0.0 {
                    let s = n1_ref[r];
                    sigma_own[s] += d_own;
                    q_own[s] += d_own * d_own;
                }
            }
        }
    }
    *sigma_non += acc_sn;
    *q_non += acc_qn;
}

/// Reference-hoisted, candidate-parallel, candidate-major (`[j * m_ref + r]`) CV accumulation.
#[allow(clippy::too_many_arguments)]
fn accumulate_cv_epoch(
    provider: &DistanceProvider,
    ref_all: &[usize],
    act_cands: &[usize],
    d1: &[f64],
    d2: &[f64],
    alpha: &[f64],
    n1: &[usize],
    k: usize,
    use_cv: bool,
    sigma_non: &mut [f64],
    q_non: &mut [f64],
    sigma_own: &mut [f64],
    q_own: &mut [f64],
) {
    let cur_step = ref_all.len();
    let m_act = act_cands.len();
    if cur_step == 0 || m_act == 0 {
        return;
    }
    provider.add_evals((cur_step * m_act) as u64);

    if let Some(gpu) = provider.gpu_accel() {
        if cur_step.saturating_mul(m_act).saturating_mul(provider.d)
            >= provider.gpu_tile_ops_thresh()
            && gpu
                .accumulate_cv_epoch_f64(
                    ref_all,
                    act_cands,
                    d1,
                    d2,
                    alpha,
                    n1,
                    k,
                    use_cv,
                    sigma_non,
                    q_non,
                    sigma_own,
                    q_own,
                )
                .is_some()
        {
            return;
        }
    }

    let d = provider.d;
    let l2_ctx = provider.l2_gemm_ctx();
    let use_f32_ctx = l2_ctx.is_some_and(|c| c.use_f32);
    let fallback_f64 = l2_ctx.is_some_and(|c| c.fallback_to_simd_f64);

    struct CvEpochScratch {
        b_f64: Vec<f64>,
        b_f32: Vec<f32>,
        tile_f64: Vec<f64>,
        tile_f32: Vec<f32>,
        flagged: Vec<(usize, usize)>,
    }

    for ref_chunk in ref_all.chunks(M_REF_BLK) {
        let m_ref = ref_chunk.len();
        let mut d1_ref = vec![0.0f64; m_ref];
        let mut d2_ref = vec![0.0f64; m_ref];
        let mut a_ref = vec![0.0f64; m_ref];
        let mut n1_ref = vec![0usize; m_ref];
        for (ri, &r_g) in ref_chunk.iter().enumerate() {
            d1_ref[ri] = d1[r_g];
            d2_ref[ri] = d2[r_g];
            a_ref[ri] = alpha[r_g];
            n1_ref[ri] = n1[r_g];
        }

        if let Some(d_t) = provider.d_t_slice() {
            let n = provider.n;
            act_cands
                .par_chunks(C_BLK)
                .zip(sigma_non.par_chunks_mut(C_BLK))
                .zip(q_non.par_chunks_mut(C_BLK))
                .zip(sigma_own.par_chunks_mut(C_BLK * k))
                .zip(q_own.par_chunks_mut(C_BLK * k))
                .for_each_init(
                    || vec![0.0f64; m_ref],
                    |row_dists, ((((c_blk, sn_blk), qn_blk), so_blk), qo_blk)| {
                        for (j, &c_g) in c_blk.iter().enumerate() {
                            let col = &d_t[c_g * n..(c_g + 1) * n];
                            for (r, &r_g) in ref_chunk.iter().enumerate() {
                                row_dists[r] = col[r_g];
                            }
                            accumulate_cv_candidate_slice(
                                row_dists,
                                &d1_ref,
                                &d2_ref,
                                &a_ref,
                                &n1_ref,
                                use_cv,
                                &mut sn_blk[j],
                                &mut qn_blk[j],
                                &mut so_blk[j * k..(j + 1) * k],
                                &mut qo_blk[j * k..(j + 1) * k],
                            );
                        }
                    },
                );
            continue;
        }

        if use_f32_ctx && !fallback_f64 {
            let ctx = l2_ctx.unwrap();
            let squared = provider.metric == MetricKind::SqEuclidean;
            let repair_enabled = ctx.repair_enabled;
            let thr = ctx.cancel_thr;

            let mut a_ref_f32 = vec![0.0f32; m_ref * d];
            let mut sr_f64 = vec![0.0f64; m_ref];
            for (ri, &r_g) in ref_chunk.iter().enumerate() {
                a_ref_f32[ri * d..(ri + 1) * d]
                    .copy_from_slice(&ctx.x_work_f32[r_g * d..(r_g + 1) * d]);
                sr_f64[ri] = ctx.s_f32[r_g] as f64;
            }
            let a_ref_f64_once: std::sync::OnceLock<(Vec<f64>, Vec<f64>)> =
                std::sync::OnceLock::new();

            act_cands
                .par_chunks(C_BLK)
                .zip(sigma_non.par_chunks_mut(C_BLK))
                .zip(q_non.par_chunks_mut(C_BLK))
                .zip(sigma_own.par_chunks_mut(C_BLK * k))
                .zip(q_own.par_chunks_mut(C_BLK * k))
                .for_each_init(
                    || CvEpochScratch {
                        b_f64: Vec::new(),
                        b_f32: vec![0.0f32; C_BLK * d],
                        tile_f64: vec![0.0f64; C_BLK * M_REF_BLK],
                        tile_f32: vec![0.0f32; C_BLK * M_REF_BLK],
                        flagged: Vec::new(),
                    },
                    |scr, ((((c_blk, sn_blk), qn_blk), so_blk), qo_blk)| {
                        let c_len = c_blk.len();
                        for (j, &c_g) in c_blk.iter().enumerate() {
                            scr.b_f32[j * d..(j + 1) * d]
                                .copy_from_slice(&ctx.x_work_f32[c_g * d..(c_g + 1) * d]);
                        }
                        let g_slice = &mut scr.tile_f32[..c_len * m_ref];
                        gemm_nt_f32_tile(&scr.b_f32[..c_len * d], &a_ref_f32, g_slice, c_len, m_ref, d);
                        let tile = &mut scr.tile_f64[..c_len * m_ref];
                        scr.flagged.clear();

                        for (j, &c_g) in c_blk.iter().enumerate() {
                            let sc = ctx.s_f32[c_g] as f64;
                            let g_row = &g_slice[j * m_ref..(j + 1) * m_ref];
                            let row_dists = &mut tile[j * m_ref..(j + 1) * m_ref];
                            for r in 0..m_ref {
                                if a_ref[r] == 0.0 {
                                    row_dists[r] = 0.0;
                                    continue;
                                }
                                let r_g = ref_chunk[r];
                                if r_g == c_g {
                                    row_dists[r] = 0.0;
                                } else {
                                    let sum_s = sr_f64[r] + sc;
                                    let d2_val = (sum_s - 2.0 * (g_row[r] as f64)).max(0.0);
                                    if repair_enabled
                                        && (!d2_val.is_finite()
                                            || !sum_s.is_finite()
                                            || d2_val <= thr * sum_s)
                                    {
                                        scr.flagged.push((j, r));
                                    } else {
                                        row_dists[r] = if squared { d2_val } else { d2_val.sqrt() };
                                    }
                                }
                            }
                        }

                        let tile_elems = c_len * m_ref;
                        if tile_elems >= 16 && scr.flagged.len() * 4 > tile_elems {
                            if scr.b_f64.len() < c_len * d {
                                scr.b_f64.resize(c_len * d, 0.0);
                            }
                            for (j, &c_g) in c_blk.iter().enumerate() {
                                scr.b_f64[j * d..(j + 1) * d]
                                    .copy_from_slice(&provider.x_f64[c_g * d..(c_g + 1) * d]);
                            }
                            let (a_f64, s_a_f64) = a_ref_f64_once.get_or_init(|| {
                                let mut a_buf = vec![0.0f64; m_ref * d];
                                let mut s_a = vec![0.0f64; m_ref];
                                for (ri, &r_g) in ref_chunk.iter().enumerate() {
                                    let src = &provider.x_f64[r_g * d..(r_g + 1) * d];
                                    a_buf[ri * d..(ri + 1) * d].copy_from_slice(src);
                                    s_a[ri] = src.iter().map(|&v| v * v).sum();
                                }
                                (a_buf, s_a)
                            });
                            l2_tile_nt_f64_fast(
                                &scr.b_f64[..c_len * d],
                                a_f64,
                                Some(s_a_f64),
                                tile,
                                c_len,
                                m_ref,
                                d,
                                squared,
                            );
                            for (j, &c_g) in c_blk.iter().enumerate() {
                                for (r, &r_g) in ref_chunk.iter().enumerate() {
                                    if r_g == c_g {
                                        tile[j * m_ref + r] = 0.0;
                                    }
                                }
                            }
                        } else {
                            let mut f_idx = 0usize;
                            let f_len = scr.flagged.len();
                            while f_idx < f_len {
                                let j = scr.flagged[f_idx].0;
                                let c_g = c_blk[j];
                                let xc = &provider.x_f64[c_g * d..(c_g + 1) * d];
                                let mut f_end = f_idx + 1;
                                while f_end < f_len && scr.flagged[f_end].0 == j {
                                    f_end += 1;
                                }
                                let row_off = j * m_ref;
                                while f_idx + 4 <= f_end {
                                    let r0 = scr.flagged[f_idx].1;
                                    let r1 = scr.flagged[f_idx + 1].1;
                                    let r2 = scr.flagged[f_idx + 2].1;
                                    let r3 = scr.flagged[f_idx + 3].1;
                                    let rg0 = ref_chunk[r0];
                                    let rg1 = ref_chunk[r1];
                                    let rg2 = ref_chunk[r2];
                                    let rg3 = ref_chunk[r3];
                                    let sqs = l2_sq_f64_1x4(
                                        xc,
                                        &provider.x_f64[rg0 * d..(rg0 + 1) * d],
                                        &provider.x_f64[rg1 * d..(rg1 + 1) * d],
                                        &provider.x_f64[rg2 * d..(rg2 + 1) * d],
                                        &provider.x_f64[rg3 * d..(rg3 + 1) * d],
                                    );
                                    let v0 = sqs[0].max(0.0);
                                    let v1 = sqs[1].max(0.0);
                                    let v2 = sqs[2].max(0.0);
                                    let v3 = sqs[3].max(0.0);
                                    tile[row_off + r0] = if squared { v0 } else { v0.sqrt() };
                                    tile[row_off + r1] = if squared { v1 } else { v1.sqrt() };
                                    tile[row_off + r2] = if squared { v2 } else { v2.sqrt() };
                                    tile[row_off + r3] = if squared { v3 } else { v3.sqrt() };
                                    f_idx += 4;
                                }
                                while f_idx < f_end {
                                    let r = scr.flagged[f_idx].1;
                                    let r_g = ref_chunk[r];
                                    let sq = l2_sq_f64(
                                        &provider.x_f64[r_g * d..(r_g + 1) * d],
                                        xc,
                                    )
                                    .max(0.0);
                                    tile[row_off + r] = if squared { sq } else { sq.sqrt() };
                                    f_idx += 1;
                                }
                            }
                        }

                        for j in 0..c_len {
                            accumulate_cv_candidate_slice(
                                &tile[j * m_ref..(j + 1) * m_ref],
                                &d1_ref,
                                &d2_ref,
                                &a_ref,
                                &n1_ref,
                                use_cv,
                                &mut sn_blk[j],
                                &mut qn_blk[j],
                                &mut so_blk[j * k..(j + 1) * k],
                                &mut qo_blk[j * k..(j + 1) * k],
                            );
                        }
                    },
                );
            continue;
        }

        if matches!(provider.metric, MetricKind::Euclidean | MetricKind::SqEuclidean) && d >= 4 {
            let squared = provider.metric == MetricKind::SqEuclidean;
            let mut a_ref_f64 = vec![0.0f64; m_ref * d];
            let mut s_a_f64 = vec![0.0f64; m_ref];
            for (ri, &r_g) in ref_chunk.iter().enumerate() {
                let src = &provider.x_f64[r_g * d..(r_g + 1) * d];
                a_ref_f64[ri * d..(ri + 1) * d].copy_from_slice(src);
                if d >= 128 {
                    s_a_f64[ri] = src.iter().map(|&v| v * v).sum();
                }
            }

            act_cands
                .par_chunks(C_BLK)
                .zip(sigma_non.par_chunks_mut(C_BLK))
                .zip(q_non.par_chunks_mut(C_BLK))
                .zip(sigma_own.par_chunks_mut(C_BLK * k))
                .zip(q_own.par_chunks_mut(C_BLK * k))
                .for_each_init(
                    || CvEpochScratch {
                        b_f64: vec![0.0f64; C_BLK * d],
                        b_f32: Vec::new(),
                        tile_f64: vec![0.0f64; C_BLK * M_REF_BLK],
                        tile_f32: Vec::new(),
                        flagged: Vec::new(),
                    },
                    |scr, ((((c_blk, sn_blk), qn_blk), so_blk), qo_blk)| {
                        let c_len = c_blk.len();
                        for (j, &c_g) in c_blk.iter().enumerate() {
                            scr.b_f64[j * d..(j + 1) * d]
                                .copy_from_slice(&provider.x_f64[c_g * d..(c_g + 1) * d]);
                        }
                        let tile = &mut scr.tile_f64[..c_len * m_ref];
                        l2_tile_nt_f64_fast(
                            &scr.b_f64[..c_len * d],
                            &a_ref_f64,
                            if d >= 128 { Some(&s_a_f64) } else { None },
                            tile,
                            c_len,
                            m_ref,
                            d,
                            squared,
                        );
                        for (j, &c_g) in c_blk.iter().enumerate() {
                            let row_dists = &mut tile[j * m_ref..(j + 1) * m_ref];
                            for (r, &r_g) in ref_chunk.iter().enumerate() {
                                if r_g == c_g {
                                    row_dists[r] = 0.0;
                                }
                            }
                            accumulate_cv_candidate_slice(
                                row_dists,
                                &d1_ref,
                                &d2_ref,
                                &a_ref,
                                &n1_ref,
                                use_cv,
                                &mut sn_blk[j],
                                &mut qn_blk[j],
                                &mut so_blk[j * k..(j + 1) * k],
                                &mut qo_blk[j * k..(j + 1) * k],
                            );
                        }
                    },
                );
            continue;
        }

        if provider.metric == MetricKind::Cosine
            && d >= 4
            && provider.cosine.as_ref().is_some_and(|p| !p.u32_data.is_empty())
        {
            let prep = provider.cosine.as_ref().unwrap();
            let mut a_ref_f32 = vec![0.0f32; m_ref * d];
            let mut z_ref = vec![false; m_ref];
            for (ri, &r_g) in ref_chunk.iter().enumerate() {
                a_ref_f32[ri * d..(ri + 1) * d]
                    .copy_from_slice(&prep.u32_data[r_g * d..(r_g + 1) * d]);
                z_ref[ri] = prep.zero_mask[r_g];
            }

            act_cands
                .par_chunks(C_BLK)
                .zip(sigma_non.par_chunks_mut(C_BLK))
                .zip(q_non.par_chunks_mut(C_BLK))
                .zip(sigma_own.par_chunks_mut(C_BLK * k))
                .zip(q_own.par_chunks_mut(C_BLK * k))
                .for_each_init(
                    || CvEpochScratch {
                        b_f64: Vec::new(),
                        b_f32: vec![0.0f32; C_BLK * d],
                        tile_f64: vec![0.0f64; M_REF_BLK],
                        tile_f32: vec![0.0f32; C_BLK * M_REF_BLK],
                        flagged: Vec::new(),
                    },
                    |scr, ((((c_blk, sn_blk), qn_blk), so_blk), qo_blk)| {
                        let c_len = c_blk.len();
                        let b_slice = if c_len == 1
                            || (c_blk[c_len - 1] >= c_blk[0]
                                && c_blk[c_len - 1] - c_blk[0] + 1 == c_len
                                && c_blk.windows(2).all(|w| w[1] == w[0] + 1))
                        {
                            &prep.u32_data[c_blk[0] * d..(c_blk[0] + c_len) * d]
                        } else {
                            for (j, &c_g) in c_blk.iter().enumerate() {
                                scr.b_f32[j * d..(j + 1) * d]
                                    .copy_from_slice(&prep.u32_data[c_g * d..(c_g + 1) * d]);
                            }
                            &scr.b_f32[..c_len * d]
                        };
                        let g_slice = &mut scr.tile_f32[..c_len * m_ref];
                        gemm_nt_f32_tile(b_slice, &a_ref_f32, g_slice, c_len, m_ref, d);
                        let row_dists = &mut scr.tile_f64[..m_ref];
                        for (j, &c_g) in c_blk.iter().enumerate() {
                            let zc = prep.zero_mask[c_g];
                            let g_row = &g_slice[j * m_ref..(j + 1) * m_ref];
                            for (r, &r_g) in ref_chunk.iter().enumerate() {
                                if a_ref[r] == 0.0 || r_g == c_g {
                                    row_dists[r] = 0.0;
                                } else if zc || z_ref[r] {
                                    row_dists[r] = if zc && z_ref[r] { 0.0 } else { 1.0 };
                                } else {
                                    let g = g_row[r];
                                    let dot = (g as f64).clamp(-1.0, 1.0);
                                    let d_cos = (1.0 - dot).clamp(0.0, 2.0);
                                    if prep.repair_enabled && (!g.is_finite() || d_cos <= 1e-3) {
                                        let hc = prep.half_chord_pair(r_g, c_g);
                                        row_dists[r] = (hc * hc).clamp(0.0, 2.0);
                                    } else {
                                        row_dists[r] = d_cos;
                                    }
                                }
                            }
                            accumulate_cv_candidate_slice(
                                row_dists,
                                &d1_ref,
                                &d2_ref,
                                &a_ref,
                                &n1_ref,
                                use_cv,
                                &mut sn_blk[j],
                                &mut qn_blk[j],
                                &mut so_blk[j * k..(j + 1) * k],
                                &mut qo_blk[j * k..(j + 1) * k],
                            );
                        }
                    },
                );
            continue;
        }

        if provider.metric == MetricKind::Cosine && d >= 4 {
            let prep = provider.cosine.as_ref().unwrap();
            let mut a_ref_f64 = vec![0.0f64; m_ref * d];
            let mut z_ref = vec![false; m_ref];
            for (ri, &r_g) in ref_chunk.iter().enumerate() {
                a_ref_f64[ri * d..(ri + 1) * d].copy_from_slice(prep.row(r_g));
                z_ref[ri] = prep.zero_mask[r_g];
            }

            act_cands
                .par_chunks(C_BLK)
                .zip(sigma_non.par_chunks_mut(C_BLK))
                .zip(q_non.par_chunks_mut(C_BLK))
                .zip(sigma_own.par_chunks_mut(C_BLK * k))
                .zip(q_own.par_chunks_mut(C_BLK * k))
                .for_each_init(
                    || CvEpochScratch {
                        b_f64: vec![0.0f64; C_BLK * d],
                        b_f32: Vec::new(),
                        tile_f64: vec![0.0f64; C_BLK * M_REF_BLK],
                        tile_f32: Vec::new(),
                        flagged: Vec::new(),
                    },
                    |scr, ((((c_blk, sn_blk), qn_blk), so_blk), qo_blk)| {
                        let c_len = c_blk.len();
                        let b_slice = if c_len == 1
                            || (c_blk[c_len - 1] >= c_blk[0]
                                && c_blk[c_len - 1] - c_blk[0] + 1 == c_len
                                && c_blk.windows(2).all(|w| w[1] == w[0] + 1))
                        {
                            &prep.u64_data[c_blk[0] * d..(c_blk[0] + c_len) * d]
                        } else {
                            for (j, &c_g) in c_blk.iter().enumerate() {
                                scr.b_f64[j * d..(j + 1) * d].copy_from_slice(prep.row(c_g));
                            }
                            &scr.b_f64[..c_len * d]
                        };
                        let tile = &mut scr.tile_f64[..c_len * m_ref];
                        gemm_nt_f64_tile(b_slice, &a_ref_f64, tile, c_len, m_ref, d);
                        for (j, &c_g) in c_blk.iter().enumerate() {
                            let zc = prep.zero_mask[c_g];
                            let row_dists = &mut tile[j * m_ref..(j + 1) * m_ref];
                            for (r, &r_g) in ref_chunk.iter().enumerate() {
                                if r_g == c_g {
                                    row_dists[r] = 0.0;
                                } else if zc || z_ref[r] {
                                    row_dists[r] = if zc && z_ref[r] { 0.0 } else { 1.0 };
                                } else {
                                    row_dists[r] = crate::distance::cosine_dist_from_dot(
                                        prep.row(c_g),
                                        prep.row(r_g),
                                        row_dists[r],
                                    );
                                }
                            }
                            accumulate_cv_candidate_slice(
                                row_dists,
                                &d1_ref,
                                &d2_ref,
                                &a_ref,
                                &n1_ref,
                                use_cv,
                                &mut sn_blk[j],
                                &mut qn_blk[j],
                                &mut so_blk[j * k..(j + 1) * k],
                                &mut qo_blk[j * k..(j + 1) * k],
                            );
                        }
                    },
                );
            continue;
        }

        // Manhattan / Chebyshev / d < 4 / fallback_to_simd_f64
        let mut a_ref_f64 = vec![0.0f64; m_ref * d];
        for (ri, &r_g) in ref_chunk.iter().enumerate() {
            a_ref_f64[ri * d..(ri + 1) * d]
                .copy_from_slice(&provider.x_f64[r_g * d..(r_g + 1) * d]);
        }
        act_cands
            .par_chunks(C_BLK)
            .zip(sigma_non.par_chunks_mut(C_BLK))
            .zip(q_non.par_chunks_mut(C_BLK))
            .zip(sigma_own.par_chunks_mut(C_BLK * k))
            .zip(q_own.par_chunks_mut(C_BLK * k))
            .for_each_init(
                || vec![0.0f64; m_ref],
                |row_dists, ((((c_blk, sn_blk), qn_blk), so_blk), qo_blk)| {
                    for (j, &c_g) in c_blk.iter().enumerate() {
                        let xc = &provider.x_f64[c_g * d..(c_g + 1) * d];
                        for (r, &r_g) in ref_chunk.iter().enumerate() {
                            if a_ref[r] == 0.0 {
                                row_dists[r] = 0.0;
                                continue;
                            }
                            if r_g == c_g {
                                row_dists[r] = 0.0;
                                continue;
                            }
                            let xr = &a_ref_f64[r * d..(r + 1) * d];
                            row_dists[r] = match provider.metric {
                                MetricKind::Manhattan => l1_f64(xr, xc),
                                MetricKind::Chebyshev => linf_f64(xr, xc),
                                MetricKind::Euclidean => l2_f64(xr, xc),
                                MetricKind::SqEuclidean => l2_sq_f64(xr, xc).max(0.0),
                                MetricKind::Cosine => {
                                    provider.cosine.as_ref().unwrap().cosine_pair(r_g, c_g)
                                }
                                MetricKind::Precomputed => unreachable!(),
                            };
                        }
                        accumulate_cv_candidate_slice(
                            row_dists,
                            &d1_ref,
                            &d2_ref,
                            &a_ref,
                            &n1_ref,
                            use_cv,
                            &mut sn_blk[j],
                            &mut qn_blk[j],
                            &mut so_blk[j * k..(j + 1) * k],
                            &mut qo_blk[j * k..(j + 1) * k],
                        );
                    }
                },
            );
    }
}

/// Reference-hoisted, candidate-parallel 1D HT estimator for `k == 1` and `bandit_pam` BUILD.
/// `mode_1medoid == true`: `z = a_r * d_oc`; `mode_1medoid == false`: `z = a_r * min(0, d_oc - d1_r)`.
fn accumulate_1d_ht_epoch(
    provider: &DistanceProvider,
    ref_all: &[usize],
    cands: &[usize],
    d1: &[f64],
    alpha: &[f64],
    mode_1medoid: bool,
    sum_c: &mut [f64],
    sq_c: &mut [f64],
) {
    let cur_step = ref_all.len();
    let m_act = cands.len();
    if cur_step == 0 || m_act == 0 {
        return;
    }
    provider.add_evals((cur_step * m_act) as u64);

    let d = provider.d;
    let l2_ctx = provider.l2_gemm_ctx();
    let use_f32_ctx = l2_ctx.is_some_and(|c| c.use_f32);
    let fallback_f64 = l2_ctx.is_some_and(|c| c.fallback_to_simd_f64);

    #[inline]
    fn accum_row(
        row_dists: &[f64],
        d1_ref: &[f64],
        a_ref: &[f64],
        mode_1medoid: bool,
        sum_out: &mut f64,
        sq_out: &mut f64,
    ) {
        let mut acc_s = 0.0f64;
        let mut acc_q = 0.0f64;
        for r in 0..row_dists.len() {
            let a_r = a_ref[r];
            if a_r == 0.0 {
                continue;
            }
            let z = if mode_1medoid {
                a_r * row_dists[r]
            } else {
                a_r * (row_dists[r] - d1_ref[r]).min(0.0)
            };
            acc_s += z;
            acc_q += z * z;
        }
        *sum_out += acc_s;
        *sq_out += acc_q;
    }

    if let Some(gpu) = provider.gpu_accel() {
        if cur_step.saturating_mul(m_act).saturating_mul(provider.d)
            >= provider.gpu_tile_ops_thresh()
        {
            let mut tile = vec![0.0f64; m_act * cur_step];
            if gpu.eval_submatrix_f64(cands, ref_all, None, &mut tile).is_some() {
                let d1_ref: Vec<f64> = if mode_1medoid {
                    Vec::new()
                } else {
                    ref_all.iter().map(|&r| d1[r]).collect()
                };
                let a_ref: Vec<f64> = ref_all.iter().map(|&r| alpha[r]).collect();
                sum_c
                    .par_iter_mut()
                    .zip(sq_c.par_iter_mut())
                    .zip(tile.par_chunks(cur_step))
                    .for_each(|((s_out, q_out), row_dists)| {
                        accum_row(row_dists, &d1_ref, &a_ref, mode_1medoid, s_out, q_out);
                    });
                return;
            }
        }
    }

    for ref_chunk in ref_all.chunks(M_REF_BLK) {
        let m_ref = ref_chunk.len();
        let mut d1_ref = vec![0.0f64; m_ref];
        let mut a_ref = vec![0.0f64; m_ref];
        for (ri, &r_g) in ref_chunk.iter().enumerate() {
            if !mode_1medoid {
                d1_ref[ri] = d1[r_g];
            }
            a_ref[ri] = alpha[r_g];
        }

        if let Some(d_t) = provider.d_t_slice() {
            let n = provider.n;
            cands
                .par_chunks(C_BLK)
                .zip(sum_c.par_chunks_mut(C_BLK))
                .zip(sq_c.par_chunks_mut(C_BLK))
                .for_each_init(
                    || vec![0.0f64; m_ref],
                    |row_dists, ((c_blk, s_blk), q_blk)| {
                        for (j, &c_g) in c_blk.iter().enumerate() {
                            let col = &d_t[c_g * n..(c_g + 1) * n];
                            for (r, &r_g) in ref_chunk.iter().enumerate() {
                                row_dists[r] = col[r_g];
                            }
                            accum_row(
                                row_dists,
                                &d1_ref,
                                &a_ref,
                                mode_1medoid,
                                &mut s_blk[j],
                                &mut q_blk[j],
                            );
                        }
                    },
                );
            continue;
        }

        if use_f32_ctx && !fallback_f64 {
            let ctx = l2_ctx.unwrap();
            let squared = provider.metric == MetricKind::SqEuclidean;
            let repair_enabled = ctx.repair_enabled;
            let thr = ctx.cancel_thr;
            let mut a_ref_f32 = vec![0.0f32; m_ref * d];
            let mut sr_f64 = vec![0.0f64; m_ref];
            for (ri, &r_g) in ref_chunk.iter().enumerate() {
                a_ref_f32[ri * d..(ri + 1) * d]
                    .copy_from_slice(&ctx.x_work_f32[r_g * d..(r_g + 1) * d]);
                sr_f64[ri] = ctx.s_f32[r_g] as f64;
            }
            cands
                .par_chunks(C_BLK)
                .zip(sum_c.par_chunks_mut(C_BLK))
                .zip(sq_c.par_chunks_mut(C_BLK))
                .for_each_init(
                    || (vec![0.0f32; C_BLK * d], vec![0.0f32; C_BLK * M_REF_BLK], vec![0.0f64; m_ref]),
                    |(b_f32, g_buf, row_dists), ((c_blk, s_blk), q_blk)| {
                        let c_len = c_blk.len();
                        for (j, &c_g) in c_blk.iter().enumerate() {
                            b_f32[j * d..(j + 1) * d]
                                .copy_from_slice(&ctx.x_work_f32[c_g * d..(c_g + 1) * d]);
                        }
                        let g_sl = &mut g_buf[..c_len * m_ref];
                        gemm_nt_f32_tile(&b_f32[..c_len * d], &a_ref_f32, g_sl, c_len, m_ref, d);
                        for (j, &c_g) in c_blk.iter().enumerate() {
                            let sc = ctx.s_f32[c_g] as f64;
                            let g_row = &g_sl[j * m_ref..(j + 1) * m_ref];
                            let xc_raw = &provider.x_f64[c_g * d..(c_g + 1) * d];
                            for (r, &r_g) in ref_chunk.iter().enumerate() {
                                if r_g == c_g {
                                    row_dists[r] = 0.0;
                                } else {
                                    let sum_s = sr_f64[r] + sc;
                                    let d2_val = (sum_s - 2.0 * (g_row[r] as f64)).max(0.0);
                                    if repair_enabled
                                        && (!d2_val.is_finite()
                                            || !sum_s.is_finite()
                                            || d2_val <= thr * sum_s)
                                    {
                                        let sq = l2_sq_f64(
                                            &provider.x_f64[r_g * d..(r_g + 1) * d],
                                            xc_raw,
                                        )
                                        .max(0.0);
                                        row_dists[r] = if squared { sq } else { sq.sqrt() };
                                    } else {
                                        row_dists[r] = if squared { d2_val } else { d2_val.sqrt() };
                                    }
                                }
                            }
                            accum_row(
                                row_dists,
                                &d1_ref,
                                &a_ref,
                                mode_1medoid,
                                &mut s_blk[j],
                                &mut q_blk[j],
                            );
                        }
                    },
                );
            continue;
        }

        if matches!(provider.metric, MetricKind::Euclidean | MetricKind::SqEuclidean) && d >= 4 {
            let squared = provider.metric == MetricKind::SqEuclidean;
            let mut a_ref_f64 = vec![0.0f64; m_ref * d];
            let mut s_a_f64 = vec![0.0f64; m_ref];
            for (ri, &r_g) in ref_chunk.iter().enumerate() {
                let src = &provider.x_f64[r_g * d..(r_g + 1) * d];
                a_ref_f64[ri * d..(ri + 1) * d].copy_from_slice(src);
                if d >= 128 {
                    s_a_f64[ri] = src.iter().map(|&v| v * v).sum();
                }
            }
            cands
                .par_chunks(C_BLK)
                .zip(sum_c.par_chunks_mut(C_BLK))
                .zip(sq_c.par_chunks_mut(C_BLK))
                .for_each_init(
                    || (vec![0.0f64; C_BLK * d], vec![0.0f64; C_BLK * M_REF_BLK]),
                    |(b_f64, tile), ((c_blk, s_blk), q_blk)| {
                        let c_len = c_blk.len();
                        for (j, &c_g) in c_blk.iter().enumerate() {
                            b_f64[j * d..(j + 1) * d]
                                .copy_from_slice(&provider.x_f64[c_g * d..(c_g + 1) * d]);
                        }
                        let t_sl = &mut tile[..c_len * m_ref];
                        l2_tile_nt_f64_fast(
                            &b_f64[..c_len * d],
                            &a_ref_f64,
                            if d >= 128 { Some(&s_a_f64) } else { None },
                            t_sl,
                            c_len,
                            m_ref,
                            d,
                            squared,
                        );
                        for (j, &c_g) in c_blk.iter().enumerate() {
                            let row_dists = &mut t_sl[j * m_ref..(j + 1) * m_ref];
                            for (r, &r_g) in ref_chunk.iter().enumerate() {
                                if r_g == c_g {
                                    row_dists[r] = 0.0;
                                }
                            }
                            accum_row(
                                row_dists,
                                &d1_ref,
                                &a_ref,
                                mode_1medoid,
                                &mut s_blk[j],
                                &mut q_blk[j],
                            );
                        }
                    },
                );
            continue;
        }

        if provider.metric == MetricKind::Cosine
            && d >= 4
            && provider.cosine.as_ref().is_some_and(|p| !p.u32_data.is_empty())
        {
            let prep = provider.cosine.as_ref().unwrap();
            let mut a_ref_f32 = vec![0.0f32; m_ref * d];
            let mut z_ref = vec![false; m_ref];
            for (ri, &r_g) in ref_chunk.iter().enumerate() {
                a_ref_f32[ri * d..(ri + 1) * d]
                    .copy_from_slice(&prep.u32_data[r_g * d..(r_g + 1) * d]);
                z_ref[ri] = prep.zero_mask[r_g];
            }
            cands
                .par_chunks(C_BLK)
                .zip(sum_c.par_chunks_mut(C_BLK))
                .zip(sq_c.par_chunks_mut(C_BLK))
                .for_each_init(
                    || {
                        (
                            vec![0.0f32; C_BLK * d],
                            vec![0.0f32; C_BLK * M_REF_BLK],
                            vec![0.0f64; m_ref],
                        )
                    },
                    |(b_f32, g_buf, row_dists), ((c_blk, s_blk), q_blk)| {
                        let c_len = c_blk.len();
                        let b_slice = if c_len == 1
                            || (c_blk[c_len - 1] >= c_blk[0]
                                && c_blk[c_len - 1] - c_blk[0] + 1 == c_len
                                && c_blk.windows(2).all(|w| w[1] == w[0] + 1))
                        {
                            &prep.u32_data[c_blk[0] * d..(c_blk[0] + c_len) * d]
                        } else {
                            for (j, &c_g) in c_blk.iter().enumerate() {
                                b_f32[j * d..(j + 1) * d]
                                    .copy_from_slice(&prep.u32_data[c_g * d..(c_g + 1) * d]);
                            }
                            &b_f32[..c_len * d]
                        };
                        let g_sl = &mut g_buf[..c_len * m_ref];
                        gemm_nt_f32_tile(b_slice, &a_ref_f32, g_sl, c_len, m_ref, d);
                        for (j, &c_g) in c_blk.iter().enumerate() {
                            let zc = prep.zero_mask[c_g];
                            let g_row = &g_sl[j * m_ref..(j + 1) * m_ref];
                            for (r, &r_g) in ref_chunk.iter().enumerate() {
                                if a_ref[r] == 0.0 || r_g == c_g {
                                    row_dists[r] = 0.0;
                                } else if zc || z_ref[r] {
                                    row_dists[r] = if zc && z_ref[r] { 0.0 } else { 1.0 };
                                } else {
                                    let g = g_row[r];
                                    let dot = (g as f64).clamp(-1.0, 1.0);
                                    let d_cos = (1.0 - dot).clamp(0.0, 2.0);
                                    if prep.repair_enabled && (!g.is_finite() || d_cos <= 1e-3) {
                                        let hc = prep.half_chord_pair(r_g, c_g);
                                        row_dists[r] = (hc * hc).clamp(0.0, 2.0);
                                    } else {
                                        row_dists[r] = d_cos;
                                    }
                                }
                            }
                            accum_row(
                                row_dists,
                                &d1_ref,
                                &a_ref,
                                mode_1medoid,
                                &mut s_blk[j],
                                &mut q_blk[j],
                            );
                        }
                    },
                );
            continue;
        }

        if provider.metric == MetricKind::Cosine && d >= 4 {
            let prep = provider.cosine.as_ref().unwrap();
            let mut a_ref_f64 = vec![0.0f64; m_ref * d];
            let mut z_ref = vec![false; m_ref];
            for (ri, &r_g) in ref_chunk.iter().enumerate() {
                a_ref_f64[ri * d..(ri + 1) * d].copy_from_slice(prep.row(r_g));
                z_ref[ri] = prep.zero_mask[r_g];
            }
            cands
                .par_chunks(C_BLK)
                .zip(sum_c.par_chunks_mut(C_BLK))
                .zip(sq_c.par_chunks_mut(C_BLK))
                .for_each_init(
                    || (vec![0.0f64; C_BLK * d], vec![0.0f64; C_BLK * M_REF_BLK]),
                    |(b_f64, tile), ((c_blk, s_blk), q_blk)| {
                        let c_len = c_blk.len();
                        let b_slice = if c_len == 1
                            || (c_blk[c_len - 1] >= c_blk[0]
                                && c_blk[c_len - 1] - c_blk[0] + 1 == c_len
                                && c_blk.windows(2).all(|w| w[1] == w[0] + 1))
                        {
                            &prep.u64_data[c_blk[0] * d..(c_blk[0] + c_len) * d]
                        } else {
                            for (j, &c_g) in c_blk.iter().enumerate() {
                                b_f64[j * d..(j + 1) * d].copy_from_slice(prep.row(c_g));
                            }
                            &b_f64[..c_len * d]
                        };
                        let t_sl = &mut tile[..c_len * m_ref];
                        gemm_nt_f64_tile(b_slice, &a_ref_f64, t_sl, c_len, m_ref, d);
                        for (j, &c_g) in c_blk.iter().enumerate() {
                            let zc = prep.zero_mask[c_g];
                            let row_dists = &mut t_sl[j * m_ref..(j + 1) * m_ref];
                            for (r, &r_g) in ref_chunk.iter().enumerate() {
                                if r_g == c_g {
                                    row_dists[r] = 0.0;
                                } else if zc || z_ref[r] {
                                    row_dists[r] = if zc && z_ref[r] { 0.0 } else { 1.0 };
                                } else {
                                    row_dists[r] = crate::distance::cosine_dist_from_dot(
                                        prep.row(c_g),
                                        prep.row(r_g),
                                        row_dists[r],
                                    );
                                }
                            }
                            accum_row(
                                row_dists,
                                &d1_ref,
                                &a_ref,
                                mode_1medoid,
                                &mut s_blk[j],
                                &mut q_blk[j],
                            );
                        }
                    },
                );
            continue;
        }

        cands
            .par_chunks(C_BLK)
            .zip(sum_c.par_chunks_mut(C_BLK))
            .zip(sq_c.par_chunks_mut(C_BLK))
            .for_each_init(
                || vec![0.0f64; m_ref],
                |row_dists, ((c_blk, s_blk), q_blk)| {
                    for (j, &c_g) in c_blk.iter().enumerate() {
                        for (r, &r_g) in ref_chunk.iter().enumerate() {
                            row_dists[r] = provider.pair_raw(r_g, c_g);
                        }
                        accum_row(
                            row_dists,
                            &d1_ref,
                            &a_ref,
                            mode_1medoid,
                            &mut s_blk[j],
                            &mut q_blk[j],
                        );
                    }
                },
            );
    }
}

#[allow(clippy::too_many_arguments)]
fn cv_bandit_eb_prune_packed(
    m_act: usize,
    k: usize,
    sigma_non: &[f64],
    q_non: &[f64],
    sigma_own: &[f64],
    q_own: &[f64],
    rem_mu: &[f64],
    act_virt_bits: &mut [u8],
    r_vec: &[f64],
    t_pulls: usize,
    log_term: f64,
    keep: &mut [bool],
) -> (f64, f64, usize) {
    if m_act == 0 {
        return (f64::INFINITY, f64::INFINITY, 0);
    }
    let n_vb = n_virt_bytes(k);
    let ft = t_pulls as f64;
    let ftm1 = (t_pulls.saturating_sub(1)).max(1) as f64;

    let mut min_ucbs = vec![f64::INFINITY; m_act];
    min_ucbs
        .par_iter_mut()
        .zip(sigma_non[..m_act].par_iter())
        .zip(q_non[..m_act].par_iter())
        .zip(sigma_own[..m_act * k].par_chunks(k))
        .zip(q_own[..m_act * k].par_chunks(k))
        .zip(act_virt_bits[..m_act * n_vb].par_chunks(n_vb))
        .for_each(|(((((mn_u, &sn), &qn), so), qo), av)| {
            let mut local_min_u = f64::INFINITY;
            for s in 0..k {
                if (av[s >> 3] >> (s & 7)) & 1 == 0 {
                    continue;
                }
                let s_val = sn + so[s];
                let q_val = qn + qo[s];
                let mu_psi = s_val / ft;
                let mu = rem_mu[s] + mu_psi;
                let r_s = r_vec[s];
                let ci = if r_s <= 0.0 {
                    0.0
                } else {
                    let var = ((q_val - s_val * mu_psi) / ftm1).max(0.0);
                    (2.0 * var * log_term / ft).sqrt() + (7.0 * r_s * log_term) / (3.0 * ftm1)
                };
                let u = mu + ci;
                if u < local_min_u {
                    local_min_u = u;
                }
            }
            *mn_u = local_min_u;
        });

    let best_ucb = min_ucbs.iter().copied().fold(f64::INFINITY, f64::min);
    if !best_ucb.is_finite() {
        keep[..m_act].fill(false);
        return (f64::INFINITY, f64::INFINITY, 0);
    }
    let thresh = best_ucb.min(0.0);

    let mut col_stats = vec![(f64::INFINITY, f64::INFINITY, f64::INFINITY, 0usize); m_act];
    col_stats
        .par_iter_mut()
        .zip(keep[..m_act].par_iter_mut())
        .zip(act_virt_bits[..m_act * n_vb].par_chunks_mut(n_vb))
        .zip(sigma_non[..m_act].par_iter())
        .zip(q_non[..m_act].par_iter())
        .zip(sigma_own[..m_act * k].par_chunks(k))
        .zip(q_own[..m_act * k].par_chunks(k))
        .for_each(|((((((stat, kp), av), &sn), &qn), so), qo)| {
            let mut any_keep = false;
            let mut mn_l = f64::INFINITY;
            let mut b_mu = f64::INFINITY;
            let mut b_u = f64::INFINITY;
            let mut cnt = 0usize;
            for s in 0..k {
                if (av[s >> 3] >> (s & 7)) & 1 == 0 {
                    continue;
                }
                let s_val = sn + so[s];
                let q_val = qn + qo[s];
                let mu_psi = s_val / ft;
                let mu = rem_mu[s] + mu_psi;
                let r_s = r_vec[s];
                let ci = if r_s <= 0.0 {
                    0.0
                } else {
                    let var = ((q_val - s_val * mu_psi) / ftm1).max(0.0);
                    (2.0 * var * log_term / ft).sqrt() + (7.0 * r_s * log_term) / (3.0 * ftm1)
                };
                let lcb = mu - ci;
                if lcb <= thresh {
                    any_keep = true;
                    cnt += 1;
                    if lcb < mn_l {
                        mn_l = lcb;
                    }
                    if mu < b_mu {
                        b_mu = mu;
                        b_u = mu + ci;
                    }
                } else {
                    av[s >> 3] &= !(1u8 << (s & 7));
                }
            }
            *kp = any_keep;
            *stat = (mn_l, b_mu, b_u, cnt);
        });

    let mut min_lcb = f64::INFINITY;
    let mut global_bstar_mu = f64::INFINITY;
    let mut ucb_bstar = f64::INFINITY;
    let mut n_surv = 0usize;
    for j in 0..m_act {
        if keep[j] {
            let (mn_l, b_mu, b_u, cnt) = col_stats[j];
            n_surv += cnt;
            if mn_l < min_lcb {
                min_lcb = mn_l;
            }
            if b_mu < global_bstar_mu {
                global_bstar_mu = b_mu;
                ucb_bstar = b_u;
            }
        }
    }
    if n_surv == 0 {
        (f64::INFINITY, f64::INFINITY, 0)
    } else {
        (ucb_bstar, min_lcb, n_surv)
    }
}

#[allow(clippy::too_many_arguments)]
fn compact_cv_state_packed(
    m_act: usize,
    k: usize,
    keep: &[bool],
    act_cands: &mut [usize],
    act_virt_bits: &mut [u8],
    sigma_non: &mut [f64],
    q_non: &mut [f64],
    sigma_own: &mut [f64],
    q_own: &mut [f64],
) -> usize {
    let n_vb = n_virt_bytes(k);
    let mut write_pos = 0usize;
    for j in 0..m_act {
        if keep[j] {
            if write_pos != j {
                act_cands[write_pos] = act_cands[j];
                sigma_non[write_pos] = sigma_non[j];
                q_non[write_pos] = q_non[j];
                let dst_vb = write_pos * n_vb;
                let src_vb = j * n_vb;
                act_virt_bits.copy_within(src_vb..src_vb + n_vb, dst_vb);
                let dst_off = write_pos * k;
                let src_off = j * k;
                sigma_own.copy_within(src_off..src_off + k, dst_off);
                q_own.copy_within(src_off..src_off + k, dst_off);
            }
            write_pos += 1;
        }
    }
    write_pos
}

#[allow(clippy::too_many_arguments)]
fn cv_bandit_eb_prune_csr(
    m_act: usize,
    sigma_non: &[f64],
    q_non: &[f64],
    sp_offsets: &[usize],
    sp_slots: &mut [u32],
    sp_so: &[f64],
    sp_qo: &[f64],
    rem_mu: &[f64],
    r_vec: &[f64],
    t_pulls: usize,
    log_term: f64,
    keep: &mut [bool],
) -> (f64, f64, usize) {
    if m_act == 0 {
        return (f64::INFINITY, f64::INFINITY, 0);
    }
    let ft = t_pulls as f64;
    let ftm1 = (t_pulls.saturating_sub(1)).max(1) as f64;

    let min_ucbs: Vec<f64> = (0..m_act)
        .into_par_iter()
        .map(|j| {
            let sn = sigma_non[j];
            let qn = q_non[j];
            let mut local_min_u = f64::INFINITY;
            for arm in sp_offsets[j]..sp_offsets[j + 1] {
                let s_u32 = sp_slots[arm];
                if s_u32 == u32::MAX {
                    continue;
                }
                let s = s_u32 as usize;
                let s_val = sn + sp_so[arm];
                let q_val = qn + sp_qo[arm];
                let mu_psi = s_val / ft;
                let mu = rem_mu[s] + mu_psi;
                let r_s = r_vec[s];
                let ci = if r_s <= 0.0 {
                    0.0
                } else {
                    let var = ((q_val - s_val * mu_psi) / ftm1).max(0.0);
                    (2.0 * var * log_term / ft).sqrt() + (7.0 * r_s * log_term) / (3.0 * ftm1)
                };
                let u = mu + ci;
                if u < local_min_u {
                    local_min_u = u;
                }
            }
            local_min_u
        })
        .collect();

    let best_ucb = min_ucbs.iter().copied().fold(f64::INFINITY, f64::min);
    if !best_ucb.is_finite() {
        keep[..m_act].fill(false);
        return (f64::INFINITY, f64::INFINITY, 0);
    }
    let thresh = best_ucb.min(0.0);

    let mut min_lcb = f64::INFINITY;
    let mut global_bstar_mu = f64::INFINITY;
    let mut ucb_bstar = f64::INFINITY;
    let mut n_surv = 0usize;

    for j in 0..m_act {
        let sn = sigma_non[j];
        let qn = q_non[j];
        let mut any_keep = false;
        let mut mn_l = f64::INFINITY;
        let mut b_mu = f64::INFINITY;
        let mut b_u = f64::INFINITY;
        let mut cnt = 0usize;
        for arm in sp_offsets[j]..sp_offsets[j + 1] {
            let s_u32 = sp_slots[arm];
            if s_u32 == u32::MAX {
                continue;
            }
            let s = s_u32 as usize;
            let s_val = sn + sp_so[arm];
            let q_val = qn + sp_qo[arm];
            let mu_psi = s_val / ft;
            let mu = rem_mu[s] + mu_psi;
            let r_s = r_vec[s];
            let ci = if r_s <= 0.0 {
                0.0
            } else {
                let var = ((q_val - s_val * mu_psi) / ftm1).max(0.0);
                (2.0 * var * log_term / ft).sqrt() + (7.0 * r_s * log_term) / (3.0 * ftm1)
            };
            let lcb = mu - ci;
            if lcb <= thresh {
                any_keep = true;
                cnt += 1;
                if lcb < mn_l {
                    mn_l = lcb;
                }
                if mu < b_mu {
                    b_mu = mu;
                    b_u = mu + ci;
                }
            } else {
                sp_slots[arm] = u32::MAX;
            }
        }
        keep[j] = any_keep;
        if any_keep {
            n_surv += cnt;
            if mn_l < min_lcb {
                min_lcb = mn_l;
            }
            if b_mu < global_bstar_mu {
                global_bstar_mu = b_mu;
                ucb_bstar = b_u;
            }
        }
    }

    if n_surv == 0 {
        (f64::INFINITY, f64::INFINITY, 0)
    } else {
        (ucb_bstar, min_lcb, n_surv)
    }
}

fn compact_cv_csr(
    m_act: usize,
    keep: &[bool],
    act_cands: &mut Vec<usize>,
    sigma_non: &mut Vec<f64>,
    q_non: &mut Vec<f64>,
    sp_offsets: &mut Vec<usize>,
    sp_slots: &mut Vec<u32>,
    sp_so: &mut Vec<f64>,
    sp_qo: &mut Vec<f64>,
) -> usize {
    let mut write_c = 0usize;
    let mut write_arm = 0usize;
    let mut prev_start = sp_offsets[0];
    sp_offsets[0] = 0;
    for j in 0..m_act {
        let start = prev_start;
        let end = sp_offsets[j + 1];
        prev_start = end;
        if keep[j] {
            act_cands[write_c] = act_cands[j];
            sigma_non[write_c] = sigma_non[j];
            q_non[write_c] = q_non[j];
            for arm in start..end {
                let s = sp_slots[arm];
                if s != u32::MAX {
                    sp_slots[write_arm] = s;
                    sp_so[write_arm] = sp_so[arm];
                    sp_qo[write_arm] = sp_qo[arm];
                    write_arm += 1;
                }
            }
            write_c += 1;
            sp_offsets[write_c] = write_arm;
        }
    }
    sp_offsets.truncate(write_c + 1);
    sp_slots.truncate(write_arm);
    sp_so.truncate(write_arm);
    sp_qo.truncate(write_arm);
    write_c
}

fn linspace_stride_indices(len: usize, num: usize, cont_iter: usize) -> Vec<usize> {
    if len == 0 || num == 0 {
        return Vec::new();
    }
    if len <= num {
        return (0..len).collect();
    }
    let shift = cont_iter % (len / num).max(1);
    let mut pos = Vec::with_capacity(num);
    if num == 1 {
        pos.push(shift % len);
    } else {
        let denom = (num - 1) as f64;
        let span = (len - 1) as f64;
        for i in 0..num {
            let raw = ((i as f64) * span / denom).floor() as usize;
            pos.push((raw + shift) % len);
        }
        pos.sort_unstable();
        pos.dedup();
    }
    pos
}

#[allow(clippy::too_many_arguments)]
fn build_continuation_pool(
    provider: &DistanceProvider,
    medoids: &[usize],
    n1: &[usize],
    n2: &[usize],
    d1: &[f64],
    w: &[f64],
    cluster_tds: &[f64],
    non_medoids: &[usize],
    q_cap: usize,
    k: usize,
    cont_iter: usize,
) -> (Vec<usize>, bool) {
    let num_non = non_medoids.len();
    let pool_cap = num_non.min(256usize.max(4 * q_cap).max(16 * k));
    if num_non <= pool_cap {
        return (non_medoids.to_vec(), true);
    }

    let hot_count = k.min(2usize.max((k / 4 + 1).min(4)));
    let mut cl_order: Vec<usize> = (0..k).collect();
    cl_order.sort_by(|&a, &b| cluster_tds[b].total_cmp(&cluster_tds[a]));
    let hot_clusters: Vec<usize> = cl_order.into_iter().take(hot_count).collect();
    let mut in_hot = vec![false; k];
    for &h in &hot_clusters {
        in_hot[h] = true;
    }

    let mut adj_clusters: Vec<usize> = Vec::new();
    let mut in_adj = vec![false; k];

    for &h in &hot_clusters {
        let mut scores_nb = vec![0.0f64; k];
        for o in 0..provider.n {
            let wo = w[o];
            if wo == 0.0 {
                continue;
            }
            if n1[o] == h && k > 1 {
                scores_nb[n2[o]] += wo;
            }
            if k > 1 && n2[o] == h {
                scores_nb[n1[o]] += wo;
            }
        }
        scores_nb[h] = -1.0;
        let mut nb_order: Vec<usize> = (0..k).collect();
        nb_order.sort_by(|&a, &b| scores_nb[b].total_cmp(&scores_nb[a]));
        for nb_int in nb_order.into_iter().take(2) {
            if scores_nb[nb_int] > 0.0 && !in_hot[nb_int] && !in_adj[nb_int] {
                adj_clusters.push(nb_int);
                in_adj[nb_int] = true;
            }
        }
    }

    if !hot_clusters.is_empty() && k > 1 {
        let hot_meds: Vec<usize> = hot_clusters.iter().map(|&h| medoids[h]).collect();
        let d_hm = provider.row_subset_cols_f64(&hot_meds, medoids);
        for (idx_h, &h) in hot_clusters.iter().enumerate() {
            let mut row_h = d_hm[idx_h * k..(idx_h + 1) * k].to_vec();
            row_h[h] = f64::INFINITY;
            let mut nb_order: Vec<usize> = (0..k).collect();
            nb_order.sort_by(|&a, &b| row_h[a].total_cmp(&row_h[b]));
            for nb_int in nb_order.into_iter().take(2) {
                if !in_hot[nb_int] && !in_adj[nb_int] && row_h[nb_int].is_finite() {
                    adj_clusters.push(nb_int);
                    in_adj[nb_int] = true;
                }
            }
        }
    }

    let mut target_clusters = hot_clusters;
    target_clusters.extend(adj_clusters);

    let n_target = ((0.75 * (pool_cap as f64)) as usize).min(pool_cap);
    let mut selected_mask = vec![false; provider.n];
    let mut selected: Vec<usize> = Vec::with_capacity(pool_cap);

    if !target_clusters.is_empty() {
        let quota_each = (n_target / target_clusters.len()).max(1);
        for c_slot in target_clusters {
            let c_pts: Vec<usize> = non_medoids
                .iter()
                .copied()
                .filter(|&idx| n1[idx] == c_slot)
                .collect();
            if c_pts.is_empty() {
                continue;
            }
            if c_pts.len() <= quota_each {
                for idx in c_pts {
                    if !selected_mask[idx] {
                        selected_mask[idx] = true;
                        selected.push(idx);
                    }
                }
            } else {
                let n_bdy = (quota_each / 3).max(1);
                let n_str = quota_each.saturating_sub(n_bdy);
                let mut scored: Vec<(f64, usize)> = c_pts
                    .iter()
                    .enumerate()
                    .map(|(li, &idx)| (w[idx] * d1[idx].max(0.0), li))
                    .collect();
                if n_bdy < scored.len() {
                    scored.select_nth_unstable_by(n_bdy - 1, |a, b| b.0.total_cmp(&a.0));
                }
                let mut is_bdy = vec![false; c_pts.len()];
                for &(_, li) in scored[..n_bdy].iter() {
                    is_bdy[li] = true;
                    let idx = c_pts[li];
                    if !selected_mask[idx] {
                        selected_mask[idx] = true;
                        selected.push(idx);
                    }
                }
                let rem_c: Vec<usize> = c_pts
                    .iter()
                    .enumerate()
                    .filter_map(|(li, &idx)| if !is_bdy[li] { Some(idx) } else { None })
                    .collect();
                for pos in linspace_stride_indices(rem_c.len(), n_str, cont_iter) {
                    let idx = rem_c[pos];
                    if !selected_mask[idx] {
                        selected_mask[idx] = true;
                        selected.push(idx);
                    }
                }
            }
        }
    }

    if selected.len() < pool_cap {
        let rem_budget = pool_cap - selected.len();
        let rem_non: Vec<usize> = non_medoids
            .iter()
            .copied()
            .filter(|&idx| !selected_mask[idx])
            .collect();
        for pos in linspace_stride_indices(rem_non.len(), rem_budget, cont_iter) {
            let idx = rem_non[pos];
            if !selected_mask[idx] {
                selected_mask[idx] = true;
                selected.push(idx);
            }
        }
    }

    if selected.is_empty() {
        return (non_medoids[..pool_cap].to_vec(), false);
    }
    selected.sort_unstable();
    selected.dedup();
    (selected, false)
}

/// Core CV-Bandit++ SWAP refiner operating on an existing `DistanceProvider`.
pub fn cv_bandit_swap_with_provider(
    provider: &DistanceProvider,
    medoids_init: &[usize],
    weights: &[f64],
    opts: &CVBanditOptions,
    ablation: &AblationConfig,
    rng: &mut FastRng,
) -> Result<SolveResult, FastMedoidError> {
    cv_bandit_swap_with_state(provider, medoids_init, weights, opts, ablation, rng, None)
}

#[allow(clippy::type_complexity)]
pub(crate) fn cv_bandit_swap_with_state(
    provider: &DistanceProvider,
    medoids_init: &[usize],
    weights: &[f64],
    opts: &CVBanditOptions,
    ablation: &AblationConfig,
    rng: &mut FastRng,
    precomputed_nearest_two: Option<(&[usize], (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>))>,
) -> Result<SolveResult, FastMedoidError> {
    let n = provider.n;
    if weights.len() != n {
        return Err(FastMedoidError::InvalidParameter(format!(
            "weights length {} does not match n={n}",
            weights.len()
        )));
    }
    validate_cv_options(opts)?;

    let k = medoids_init.len();
    validate_k(k, n)?;
    let mut medoids = medoids_init.to_vec();
    let mut is_medoid = vec![false; n];
    for &m in &medoids {
        if m >= n || is_medoid[m] {
            return Err(FastMedoidError::InvalidParameter(
                "medoid_indices must contain unique indices in [0, n)".to_string(),
            ));
        }
        is_medoid[m] = true;
    }

    let (allow_metric_prune, p_exp) =
        resolve_bandit_metric_prune(provider, opts.is_metric, &opts.regime_used)?;
    let disable_cos_lift = provider.metric == MetricKind::Cosine && !ablation.use_p2_cosine_lift;
    let run_t0_prune = allow_metric_prune && ablation.use_cv_t0_prune && !disable_cos_lift;
    let use_cv = ablation.use_cv_control_variate;
    let use_d2_ht = ablation.use_d2_ht_sampling;
    let adaptive_continuation = opts.adaptive_continuation && ablation.use_adaptive_continuation;
    let needs_f64_ref = needs_f64_refresh(provider, allow_metric_prune);
    let force_topq_f64 = matches!(ablation.precision_mode, PrecisionMode::F64);

    if k == n {
        return Ok(finalize_result(
            provider,
            &medoids,
            weights,
            0,
            &opts.regime_used,
            true,
        ));
    }
    if opts.max_iters == 0 {
        return Ok(finalize_with_f64_opt(
            provider,
            &medoids,
            weights,
            0,
            &opts.regime_used,
            false,
            needs_f64_ref,
        ));
    }

    let (mut n1, mut n2, mut d1, mut d2) = match precomputed_nearest_two {
        Some((ref_medoids, (pn1, pn2, pd1, pd2)))
            if ref_medoids == medoids.as_slice()
                && pn1.len() == n
                && pn2.len() == n
                && pd1.len() == n
                && pd2.len() == n =>
        {
            (pn1, pn2, pd1, pd2)
        }
        _ => {
            if needs_f64_ref {
                provider.nearest_two_f64(&medoids)
            } else if !provider.is_materialized() && n.saturating_mul(k) > 2_000_000 {
                provider.nearest_two_blocked(&medoids)
            } else {
                provider.nearest_two(&medoids)
            }
        }
    };

    let mut n_iter = 0usize;
    let mut converged = false;

    if k == 1 {
        let td: f64 = weights.iter().zip(d1.iter()).map(|(&wi, &di)| wi * di).sum();
        if td <= 0.0 {
            return Ok(finalize_with_f64_opt(
                provider,
                &medoids,
                weights,
                0,
                &opts.regime_used,
                true,
                needs_f64_ref,
            ));
        }
        let (thresh, tie_tol) = pam_tolerances(opts.tol, td);
        let thresh_eff = thresh.min(-tie_tol);
        if n <= 4096 {
            let costs = provider.one_medoid_costs(weights);
            let mut best_c = 0usize;
            let mut best_cost = costs[0];
            for (c, &val) in costs.iter().enumerate().skip(1) {
                if val < best_cost {
                    best_cost = val;
                    best_c = c;
                }
            }
            if best_cost - td < thresh_eff && best_c != medoids[0] {
                medoids[0] = best_c;
                n_iter = 1;
            }
            converged = true;
        } else {
            let non_medoids: Vec<usize> = (0..n).filter(|&i| !is_medoid[i]).collect();
            let (p, alpha, _) = ht_ref_probs(weights, &d1, td);
            let sampler = WeightedPrefixSampler::new(&p);
            let m_ref = n.min(opts.top_q.max(opts.tie_budget).max(64));
            let mut ref_idx = Vec::with_capacity(m_ref);
            sample_refs_prefix(rng, &p, &sampler, m_ref, &mut ref_idx);
            let mut sum_c = vec![0.0f64; non_medoids.len()];
            let mut sq_c = vec![0.0f64; non_medoids.len()];
            let d1_diff: Vec<f64> = Vec::new();
            // For k == 1 score = mean(a_ref * (d_oc - d1_ref)) = mean(a_ref * d_oc) - mean(a_ref * d1_ref)
            let mean_a_d1: f64 = ref_idx
                .iter()
                .map(|&r| alpha[r] * d1[r])
                .sum::<f64>()
                / (m_ref as f64);
            accumulate_1d_ht_epoch(
                provider,
                &ref_idx,
                &non_medoids,
                &d1_diff,
                &alpha,
                true,
                &mut sum_c,
                &mut sq_c,
            );
            let inv_m = 1.0 / (m_ref as f64);
            let mut scored: Vec<(f64, usize)> = non_medoids
                .iter()
                .enumerate()
                .map(|(j, &c)| (sum_c[j] * inv_m - mean_a_d1, c))
                .collect();
            let q = opts.top_q.min(non_medoids.len());
            if q < scored.len() {
                scored.select_nth_unstable_by(q - 1, |a, b| a.0.total_cmp(&b.0));
            }
            let verify_cands: Vec<usize> = scored[..q].iter().map(|p| p.1).collect();
            let mut costs = vec![0.0f64; verify_cands.len()];
            if needs_f64_ref {
                let b_len = verify_cands.len();
                let m_blk = 2048usize;
                for r0 in (0..n).step_by(m_blk) {
                    let r1 = (r0 + m_blk).min(n);
                    let rows: Vec<usize> = (r0..r1).collect();
                    let tile = provider.row_subset_cols_f64(&rows, &verify_cands);
                    for ri in 0..(r1 - r0) {
                        let w_o = weights[r0 + ri];
                        if w_o == 0.0 {
                            continue;
                        }
                        let row_t = &tile[ri * b_len..(ri + 1) * b_len];
                        for j in 0..b_len {
                            costs[j] += w_o * row_t[j];
                        }
                    }
                }
            } else {
                let cols = provider.cols_colmajor(&verify_cands);
                for j in 0..verify_cands.len() {
                    let col = &cols[j * n..(j + 1) * n];
                    costs[j] = weights.iter().zip(col.iter()).map(|(&wi, &di)| wi * di).sum();
                }
            }
            let mut best_j = 0usize;
            let mut best_cost = f64::INFINITY;
            for (j, &cost) in costs.iter().enumerate() {
                if cost < best_cost {
                    best_cost = cost;
                    best_j = j;
                }
            }
            if best_cost - td < thresh_eff {
                medoids[0] = verify_cands[best_j];
                n_iter = 1;
            }
            if non_medoids.len() <= opts.top_q {
                converged = true;
            }
        }
        return Ok(finalize_with_f64_opt(
            provider,
            &medoids,
            weights,
            n_iter,
            &opts.regime_used,
            converged,
            needs_f64_ref,
        ));
    }

    const BANDIT_CAP_BYTES: usize = 16 * 1024 * 1024;
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PostT0Mode {
        Dense,
        SparseCsr,
        Chunked2Pass,
    }

    let eff_budget = opts.tie_budget.min(n);
    let max_non = n - k;
    let mut buf_cands: Vec<usize> = Vec::new();
    let mut buf_virt_bits: Vec<u8> = Vec::new();
    let mut buf_sn: Vec<f64> = Vec::new();
    let mut buf_qn: Vec<f64> = Vec::new();
    let mut buf_so: Vec<f64> = Vec::new();
    let mut buf_qo: Vec<f64> = Vec::new();
    let mut buf_keep: Vec<bool> = Vec::new();
    let mut sp_offsets: Vec<usize> = Vec::new();
    let mut sp_slots: Vec<u32> = Vec::new();
    let mut sp_so: Vec<f64> = Vec::new();
    let mut sp_qo: Vec<f64> = Vec::new();
    let mut ref_all_buf: Vec<usize> = Vec::new();
    let mut ref_all_cum: Vec<usize> = Vec::new();
    let mut buf_scores: Vec<f64> = Vec::new();

    #[inline]
    fn resize_zero_f64(v: &mut Vec<f64>, len: usize) {
        v.resize(len, 0.0);
        v[..len].fill(0.0);
        if v.capacity() > 2 * len.max(64) {
            v.shrink_to(len);
        }
    }

    #[inline]
    fn resize_zero_bool(v: &mut Vec<bool>, len: usize, val: bool) {
        v.resize(len, val);
        v[..len].fill(val);
        if v.capacity() > 2 * len.max(64) {
            v.shrink_to(len);
        }
    }

    #[inline]
    fn free_vec_f64(v: &mut Vec<f64>) {
        v.clear();
        v.shrink_to_fit();
    }

    let mut basel_s = 1usize;
    let mut last_m_act = max_non;
    let mut last_all_exact_verified = false;

    for _it_idx in 0..opts.max_iters {
        let td: f64 = weights.iter().zip(d1.iter()).map(|(&wi, &di)| wi * di).sum();
        if td <= 0.0 {
            converged = true;
            break;
        }

        let s2: f64 = weights
            .iter()
            .zip(d2.iter())
            .map(|(&wi, &di)| wi * di.max(0.0))
            .sum();
        let (p, alpha, w_tot) = if use_d2_ht {
            ht_d2_ref_probs(weights, &d1, &d2, td, s2)
        } else {
            ht_ref_probs(weights, &d1, td)
        };
        let d1_bar = td / w_tot;
        let d2_bar = s2 / w_tot;

        let mut max_d2_cluster = vec![0.0f64; k];
        let mut has_pos_cluster = vec![false; k];
        for o in 0..n {
            if weights[o] > 0.0 {
                let s = n1[o];
                has_pos_cluster[s] = true;
                let v = d2[o].max(0.0);
                if v > max_d2_cluster[s] {
                    max_d2_cluster[s] = v;
                }
            }
        }
        let r_vec: Vec<f64> = (0..k)
            .map(|s| {
                if has_pos_cluster[s] {
                    if use_d2_ht {
                        3.0 * d1_bar.max(d2_bar.min(max_d2_cluster[s]))
                    } else {
                        2.0 * d1_bar.max(max_d2_cluster[s])
                    }
                } else if use_d2_ht {
                    3.0 * d1_bar
                } else {
                    2.0 * d1_bar
                }
            })
            .collect();

        let removal_losses = compute_removal_losses(&n1, &d1, &d2, weights, k);
        let rem_mu: Vec<f64> = if use_cv {
            removal_losses.iter().map(|&r| r / w_tot).collect()
        } else {
            vec![0.0f64; k]
        };

        let (thresh, tie_tol) = pam_tolerances(opts.tol, td);
        let thresh_eff = thresh.min(-tie_tol);
        let non_medoids: Vec<usize> = (0..n).filter(|&i| !is_medoid[i]).collect();
        let num_non = non_medoids.len();
        if num_non == 0 {
            converged = true;
            break;
        }

        let mut all_exact_verified = false;
        let mut m_act = num_non;
        let verify_cands: Vec<usize>;

        if eff_budget == 0 {
            let q = opts.top_q.min(num_non);
            if num_non <= q {
                verify_cands = non_medoids;
                all_exact_verified = true;
            } else {
                let mut p_cand_full = vec![0.0f64; n];
                let mut wd1_sum = 0.0f64;
                for &c in &non_medoids {
                    let v = weights[c] * d1[c].max(0.0);
                    p_cand_full[c] = v;
                    wd1_sum += v;
                }
                if wd1_sum > 0.0 {
                    for &c in &non_medoids {
                        p_cand_full[c] = 0.5 / (num_non as f64) + 0.5 * (p_cand_full[c] / wd1_sum);
                    }
                } else {
                    for &c in &non_medoids {
                        p_cand_full[c] = 1.0 / (num_non as f64);
                    }
                }
                verify_cands = rng.weighted_sample_without_replacement(&non_medoids, &p_cand_full, q);
            }
        } else if eff_budget == 1 {
            let sampler = WeightedPrefixSampler::new(&p);
            let ref_o = sampler.sample(&p, rng);
            let a_r = alpha[ref_o];
            let d1_r = d1[ref_o];
            let min_rem = rem_mu.iter().copied().fold(f64::INFINITY, f64::min);
            let mut scores = vec![0.0f64; num_non];
            provider.add_evals(num_non as u64);
            scores
                .par_iter_mut()
                .zip(non_medoids.par_iter())
                .for_each(|(sc, &c)| {
                    let d_oc = provider.pair_raw(ref_o, c);
                    let z_non = a_r * (d_oc - d1_r).min(0.0);
                    *sc = min_rem + z_non;
                });
            let q = opts.top_q.min(num_non);
            if num_non <= q {
                verify_cands = non_medoids;
                all_exact_verified = true;
            } else {
                let mut scored: Vec<(f64, usize)> =
                    scores.into_iter().zip(non_medoids.iter().copied()).collect();
                scored.select_nth_unstable_by(q - 1, |a, b| a.0.total_cmp(&b.0));
                verify_cands = scored[..q].iter().map(|p| p.1).collect();
            }
        } else {
            let mut n_arm = k * num_non;
            let mut n_arm_eff_val = n_arm;
            let delta_iter = if adaptive_continuation {
                let d_it = (6.0 * opts.delta) / (PI * PI * ((basel_s * basel_s) as f64));
                basel_s += 1;
                d_it
            } else {
                opts.delta / (opts.max_iters as f64)
            };

            let n_vb = n_virt_bytes(k);
            if run_t0_prune {
                let n_arm_eff = stream_t0_metric_preprune_packed(
                    provider,
                    &medoids,
                    &n1,
                    &n2,
                    &d1,
                    &d2,
                    weights,
                    &removal_losses,
                    &non_medoids,
                    p_exp,
                    thresh_eff,
                    needs_f64_ref,
                    &mut buf_cands,
                    &mut buf_virt_bits,
                );
                m_act = buf_cands.len();
                if m_act == 0 || n_arm_eff == 0 {
                    converged = true;
                    last_m_act = 0;
                    last_all_exact_verified = true;
                    break;
                }
                n_arm = n_arm_eff;
                n_arm_eff_val = n_arm_eff;
            } else {
                buf_cands.clear();
                buf_cands.extend_from_slice(&non_medoids);
                if buf_cands.capacity() > 2 * m_act.max(64) {
                    buf_cands.shrink_to(m_act);
                }
                buf_virt_bits.resize(m_act * n_vb, 0xFFu8);
                buf_virt_bits[..m_act * n_vb].fill(0xFFu8);
                if k % 8 != 0 {
                    let tail_mask = (1u8 << (k % 8)) - 1;
                    for j in 0..m_act {
                        buf_virt_bits[(j + 1) * n_vb - 1] = tail_mask;
                    }
                }
                if buf_virt_bits.capacity() > 2 * (m_act * n_vb).max(64) {
                    buf_virt_bits.shrink_to(m_act * n_vb);
                }
            }

            let post_mode = if run_t0_prune && m_act <= opts.top_q {
                buf_virt_bits.clear();
                buf_virt_bits.shrink_to_fit();
                free_vec_f64(&mut buf_sn);
                free_vec_f64(&mut buf_qn);
                free_vec_f64(&mut buf_so);
                free_vec_f64(&mut buf_qo);
                free_vec_f64(&mut sp_so);
                free_vec_f64(&mut sp_qo);
                sp_offsets.clear();
                sp_offsets.shrink_to_fit();
                sp_slots.clear();
                sp_slots.shrink_to_fit();
                buf_keep.clear();
                buf_keep.shrink_to_fit();
                PostT0Mode::Dense
            } else if m_act.saturating_mul(k).saturating_mul(17) <= BANDIT_CAP_BYTES {
                sp_offsets.clear();
                sp_offsets.shrink_to_fit();
                sp_slots.clear();
                sp_slots.shrink_to_fit();
                free_vec_f64(&mut sp_so);
                free_vec_f64(&mut sp_qo);
                resize_zero_f64(&mut buf_sn, m_act);
                resize_zero_f64(&mut buf_qn, m_act);
                resize_zero_f64(&mut buf_so, m_act * k);
                resize_zero_f64(&mut buf_qo, m_act * k);
                resize_zero_bool(&mut buf_keep, m_act, false);
                PostT0Mode::Dense
            } else if run_t0_prune && n_arm_eff_val.saturating_mul(24) <= BANDIT_CAP_BYTES {
                free_vec_f64(&mut buf_so);
                free_vec_f64(&mut buf_qo);
                sp_offsets.clear();
                sp_offsets.reserve(m_act + 1);
                sp_offsets.push(0);
                sp_slots.clear();
                sp_slots.reserve(n_arm_eff_val);
                for j in 0..m_act {
                    for s in 0..k {
                        if virt_get(&buf_virt_bits, n_vb, j, s) {
                            sp_slots.push(s as u32);
                        }
                    }
                    sp_offsets.push(sp_slots.len());
                }
                buf_virt_bits.clear();
                buf_virt_bits.shrink_to_fit();
                resize_zero_f64(&mut sp_so, sp_slots.len());
                resize_zero_f64(&mut sp_qo, sp_slots.len());
                resize_zero_f64(&mut buf_sn, m_act);
                resize_zero_f64(&mut buf_qn, m_act);
                resize_zero_bool(&mut buf_keep, m_act, false);
                PostT0Mode::SparseCsr
            } else {
                free_vec_f64(&mut buf_sn);
                free_vec_f64(&mut buf_qn);
                free_vec_f64(&mut buf_so);
                free_vec_f64(&mut buf_qo);
                free_vec_f64(&mut sp_so);
                free_vec_f64(&mut sp_qo);
                sp_offsets.clear();
                sp_offsets.shrink_to_fit();
                sp_slots.clear();
                sp_slots.shrink_to_fit();
                resize_zero_bool(&mut buf_keep, m_act, false);
                resize_zero_f64(&mut buf_scores, m_act);
                ref_all_cum.clear();
                PostT0Mode::Chunked2Pass
            };

            let mut t_pulls = 0usize;
            let mut epoch_r = 1usize;

            if !(run_t0_prune && m_act <= opts.top_q) {
                let sampler = WeightedPrefixSampler::new(&p);
                while t_pulls < eff_budget && m_act > 0 {
                    let shift = (epoch_r - 1).min(30);
                    let target_t = eff_budget.min(32usize.saturating_mul(1usize << shift));
                    let cur_step = target_t.saturating_sub(t_pulls);
                    if cur_step == 0 {
                        epoch_r += 1;
                        continue;
                    }

                    sample_refs_prefix(rng, &p, &sampler, cur_step, &mut ref_all_buf);
                    t_pulls = target_t;
                    let delta_r = (6.0 * delta_iter)
                        / (PI * PI * (n_arm as f64) * ((epoch_r * epoch_r) as f64));
                    let l_r = (4.0 / delta_r.max(1e-300)).ln();

                    match post_mode {
                        PostT0Mode::Dense => {
                            accumulate_cv_epoch(
                                provider,
                                &ref_all_buf,
                                &buf_cands[..m_act],
                                &d1,
                                &d2,
                                &alpha,
                                &n1,
                                k,
                                use_cv,
                                &mut buf_sn[..m_act],
                                &mut buf_qn[..m_act],
                                &mut buf_so[..m_act * k],
                                &mut buf_qo[..m_act * k],
                            );
                            if t_pulls >= 2 {
                                let (ucb_bstar, min_lcb, n_surv) = cv_bandit_eb_prune_packed(
                                    m_act,
                                    k,
                                    &buf_sn,
                                    &buf_qn,
                                    &buf_so,
                                    &buf_qo,
                                    &rem_mu,
                                    &mut buf_virt_bits,
                                    &r_vec,
                                    t_pulls,
                                    l_r,
                                    &mut buf_keep,
                                );
                                if !buf_keep[..m_act].iter().all(|&b| b) {
                                    m_act = compact_cv_state_packed(
                                        m_act,
                                        k,
                                        &buf_keep,
                                        &mut buf_cands,
                                        &mut buf_virt_bits,
                                        &mut buf_sn,
                                        &mut buf_qn,
                                        &mut buf_so,
                                        &mut buf_qo,
                                    );
                                }
                                if m_act == 0
                                    || m_act <= 1
                                    || n_surv <= 1
                                    || (opts.eb_tol > 0.0
                                        && ucb_bstar - min_lcb <= opts.eb_tol / w_tot)
                                    || t_pulls >= eff_budget
                                {
                                    break;
                                }
                            }
                        }
                        PostT0Mode::SparseCsr => {
                            let b_csr = (262_144 / k.max(1)).clamp(64, 512);
                            let mut tile_so = vec![0.0f64; b_csr.min(m_act) * k];
                            let mut tile_qo = vec![0.0f64; b_csr.min(m_act) * k];
                            for c_off in (0..m_act).step_by(b_csr) {
                                let c_end = (c_off + b_csr).min(m_act);
                                let c_len = c_end - c_off;
                                tile_so[..c_len * k].fill(0.0);
                                tile_qo[..c_len * k].fill(0.0);
                                accumulate_cv_epoch(
                                    provider,
                                    &ref_all_buf,
                                    &buf_cands[c_off..c_end],
                                    &d1,
                                    &d2,
                                    &alpha,
                                    &n1,
                                    k,
                                    use_cv,
                                    &mut buf_sn[c_off..c_end],
                                    &mut buf_qn[c_off..c_end],
                                    &mut tile_so[..c_len * k],
                                    &mut tile_qo[..c_len * k],
                                );
                                for ti in 0..c_len {
                                    let j = c_off + ti;
                                    let so_row = &tile_so[ti * k..(ti + 1) * k];
                                    let qo_row = &tile_qo[ti * k..(ti + 1) * k];
                                    for arm in sp_offsets[j]..sp_offsets[j + 1] {
                                        let s = sp_slots[arm];
                                        if s != u32::MAX {
                                            let su = s as usize;
                                            sp_so[arm] += so_row[su];
                                            sp_qo[arm] += qo_row[su];
                                        }
                                    }
                                }
                            }
                            if t_pulls >= 2 {
                                let (ucb_bstar, min_lcb, n_surv) = cv_bandit_eb_prune_csr(
                                    m_act,
                                    &buf_sn,
                                    &buf_qn,
                                    &sp_offsets,
                                    &mut sp_slots,
                                    &sp_so,
                                    &sp_qo,
                                    &rem_mu,
                                    &r_vec,
                                    t_pulls,
                                    l_r,
                                    &mut buf_keep,
                                );
                                if !buf_keep[..m_act].iter().all(|&b| b) {
                                    m_act = compact_cv_csr(
                                        m_act,
                                        &buf_keep,
                                        &mut buf_cands,
                                        &mut buf_sn,
                                        &mut buf_qn,
                                        &mut sp_offsets,
                                        &mut sp_slots,
                                        &mut sp_so,
                                        &mut sp_qo,
                                    );
                                }
                                if m_act == 0
                                    || m_act <= 1
                                    || n_surv <= 1
                                    || (opts.eb_tol > 0.0
                                        && ucb_bstar - min_lcb <= opts.eb_tol / w_tot)
                                    || t_pulls >= eff_budget
                                {
                                    break;
                                }
                            }
                        }
                        PostT0Mode::Chunked2Pass => {
                            ref_all_cum.extend_from_slice(&ref_all_buf);
                            let b_tile = (BANDIT_CAP_BYTES / (17 * k.max(1))).clamp(64, 2048);
                            let cap_len = b_tile.min(m_act);
                            let mut tile_sn = vec![0.0f64; cap_len];
                            let mut tile_qn = vec![0.0f64; cap_len];
                            let mut tile_so = vec![0.0f64; cap_len * k];
                            let mut tile_qo = vec![0.0f64; cap_len * k];
                            let ft = t_pulls as f64;
                            let ftm1 = (t_pulls.saturating_sub(1)).max(1) as f64;

                            // Pass 1: compute global best_ucb
                            let mut best_ucb = f64::INFINITY;
                            let single_chunk = m_act <= b_tile;
                            for c_off in (0..m_act).step_by(b_tile) {
                                let c_end = (c_off + b_tile).min(m_act);
                                let c_len = c_end - c_off;
                                tile_sn[..c_len].fill(0.0);
                                tile_qn[..c_len].fill(0.0);
                                tile_so[..c_len * k].fill(0.0);
                                tile_qo[..c_len * k].fill(0.0);
                                accumulate_cv_epoch(
                                    provider,
                                    &ref_all_cum,
                                    &buf_cands[c_off..c_end],
                                    &d1,
                                    &d2,
                                    &alpha,
                                    &n1,
                                    k,
                                    use_cv,
                                    &mut tile_sn[..c_len],
                                    &mut tile_qn[..c_len],
                                    &mut tile_so[..c_len * k],
                                    &mut tile_qo[..c_len * k],
                                );
                                let chunk_best: f64 = (0..c_len)
                                    .into_par_iter()
                                    .map(|ti| {
                                        let j = c_off + ti;
                                        let sn = tile_sn[ti];
                                        let qn = tile_qn[ti];
                                        let so = &tile_so[ti * k..(ti + 1) * k];
                                        let qo = &tile_qo[ti * k..(ti + 1) * k];
                                        let mut mn_u = f64::INFINITY;
                                        for s in 0..k {
                                            if !virt_get(&buf_virt_bits, n_vb, j, s) {
                                                continue;
                                            }
                                            let s_val = sn + so[s];
                                            let q_val = qn + qo[s];
                                            let mu_psi = s_val / ft;
                                            let mu = rem_mu[s] + mu_psi;
                                            let r_s = r_vec[s];
                                            let ci = if r_s <= 0.0 {
                                                0.0
                                            } else {
                                                let var = ((q_val - s_val * mu_psi) / ftm1).max(0.0);
                                                (2.0 * var * l_r / ft).sqrt()
                                                    + (7.0 * r_s * l_r) / (3.0 * ftm1)
                                            };
                                            let u = mu + ci;
                                            if u < mn_u {
                                                mn_u = u;
                                            }
                                        }
                                        mn_u
                                    })
                                    .reduce(|| f64::INFINITY, f64::min);
                                if chunk_best < best_ucb {
                                    best_ucb = chunk_best;
                                }
                            }

                            if !best_ucb.is_finite() {
                                m_act = 0;
                                break;
                            }
                            let thresh_eb = best_ucb.min(0.0);

                            // Pass 2: prune virtual arms & record candidate mean scores
                            let mut min_lcb = f64::INFINITY;
                            let mut global_bstar_mu = f64::INFINITY;
                            let mut ucb_bstar = f64::INFINITY;
                            let mut n_surv = 0usize;
                            for c_off in (0..m_act).step_by(b_tile) {
                                let c_end = (c_off + b_tile).min(m_act);
                                let c_len = c_end - c_off;
                                if !single_chunk {
                                    tile_sn[..c_len].fill(0.0);
                                    tile_qn[..c_len].fill(0.0);
                                    tile_so[..c_len * k].fill(0.0);
                                    tile_qo[..c_len * k].fill(0.0);
                                    accumulate_cv_epoch(
                                        provider,
                                        &ref_all_cum,
                                        &buf_cands[c_off..c_end],
                                        &d1,
                                        &d2,
                                        &alpha,
                                        &n1,
                                        k,
                                        use_cv,
                                        &mut tile_sn[..c_len],
                                        &mut tile_qn[..c_len],
                                        &mut tile_so[..c_len * k],
                                        &mut tile_qo[..c_len * k],
                                    );
                                }
                                for ti in 0..c_len {
                                    let j = c_off + ti;
                                    let sn = tile_sn[ti];
                                    let qn = tile_qn[ti];
                                    let so = &tile_so[ti * k..(ti + 1) * k];
                                    let qo = &tile_qo[ti * k..(ti + 1) * k];
                                    let mut any_keep = false;
                                    let mut mn_l = f64::INFINITY;
                                    let mut b_mu = f64::INFINITY;
                                    let mut b_u = f64::INFINITY;
                                    let mut cnt = 0usize;
                                    for s in 0..k {
                                        if !virt_get(&buf_virt_bits, n_vb, j, s) {
                                            continue;
                                        }
                                        let s_val = sn + so[s];
                                        let q_val = qn + qo[s];
                                        let mu_psi = s_val / ft;
                                        let mu = rem_mu[s] + mu_psi;
                                        let r_s = r_vec[s];
                                        let ci = if r_s <= 0.0 {
                                            0.0
                                        } else {
                                            let var = ((q_val - s_val * mu_psi) / ftm1).max(0.0);
                                            (2.0 * var * l_r / ft).sqrt()
                                                + (7.0 * r_s * l_r) / (3.0 * ftm1)
                                        };
                                        let lcb = mu - ci;
                                        if lcb <= thresh_eb {
                                            any_keep = true;
                                            cnt += 1;
                                            if lcb < mn_l {
                                                mn_l = lcb;
                                            }
                                            if mu < b_mu {
                                                b_mu = mu;
                                                b_u = mu + ci;
                                            }
                                        } else {
                                            virt_clear(&mut buf_virt_bits, n_vb, j, s);
                                        }
                                    }
                                    buf_keep[j] = any_keep;
                                    buf_scores[j] = b_mu;
                                    if any_keep {
                                        n_surv += cnt;
                                        if mn_l < min_lcb {
                                            min_lcb = mn_l;
                                        }
                                        if b_mu < global_bstar_mu {
                                            global_bstar_mu = b_mu;
                                            ucb_bstar = b_u;
                                        }
                                    }
                                }
                            }
                            if !buf_keep[..m_act].iter().all(|&b| b) {
                                let mut wp = 0usize;
                                for j in 0..m_act {
                                    if buf_keep[j] {
                                        if wp != j {
                                            buf_cands[wp] = buf_cands[j];
                                            buf_scores[wp] = buf_scores[j];
                                            buf_virt_bits.copy_within(
                                                j * n_vb..(j + 1) * n_vb,
                                                wp * n_vb,
                                            );
                                        }
                                        wp += 1;
                                    }
                                }
                                m_act = wp;
                            }
                            if m_act == 0
                                || m_act <= 1
                                || n_surv <= 1
                                || (opts.eb_tol > 0.0
                                    && ucb_bstar - min_lcb <= opts.eb_tol / w_tot)
                                || t_pulls >= eff_budget
                            {
                                break;
                            }
                        }
                    }
                    epoch_r += 1;
                }
            }

            if m_act == 0 {
                converged = true;
                last_m_act = 0;
                last_all_exact_verified = true;
                break;
            }

            let q = opts.top_q.min(m_act);
            if t_pulls >= n || m_act <= q {
                verify_cands = buf_cands[..m_act].to_vec();
                all_exact_verified = true;
            } else {
                let ft = t_pulls as f64;
                let mut scored: Vec<(f64, usize)> = match post_mode {
                    PostT0Mode::Dense => (0..m_act)
                        .map(|j| {
                            let mut mn = f64::INFINITY;
                            let off = j * k;
                            let sn = buf_sn[j];
                            for s in 0..k {
                                if virt_get(&buf_virt_bits, n_vb, j, s) {
                                    let v = rem_mu[s] + (sn + buf_so[off + s]) / ft;
                                    if v < mn {
                                        mn = v;
                                    }
                                }
                            }
                            (mn, buf_cands[j])
                        })
                        .collect(),
                    PostT0Mode::SparseCsr => (0..m_act)
                        .map(|j| {
                            let mut mn = f64::INFINITY;
                            let sn = buf_sn[j];
                            for arm in sp_offsets[j]..sp_offsets[j + 1] {
                                let s_u32 = sp_slots[arm];
                                if s_u32 != u32::MAX {
                                    let s = s_u32 as usize;
                                    let v = rem_mu[s] + (sn + sp_so[arm]) / ft;
                                    if v < mn {
                                        mn = v;
                                    }
                                }
                            }
                            (mn, buf_cands[j])
                        })
                        .collect(),
                    PostT0Mode::Chunked2Pass => (0..m_act)
                        .map(|j| (buf_scores[j], buf_cands[j]))
                        .collect(),
                };
                scored.select_nth_unstable_by(q - 1, |a, b| a.0.total_cmp(&b.0));
                verify_cands = scored[..q].iter().map(|p| p.1).collect();
            }
        }

        last_m_act = m_act;
        last_all_exact_verified = all_exact_verified;

        let (best_slot, best_cand, best_delta, d_winner) = if force_topq_f64 {
            provider.batched_swap_deltas_f64(
                &medoids,
                &verify_cands,
                &n1,
                &d1,
                &d2,
                weights,
                &removal_losses,
                tie_tol,
            )
        } else {
            provider.batched_swap_deltas(
                &medoids,
                &verify_cands,
                &n1,
                &d1,
                &d2,
                weights,
                &removal_losses,
                tie_tol,
            )
        };

        if best_slot < 0 || !(best_delta < thresh_eff) {
            if all_exact_verified {
                converged = true;
            }
            break;
        }

        let bs = best_slot as usize;
        let bc = best_cand as usize;
        let m_out = medoids[bs];
        medoids[bs] = bc;
        is_medoid[m_out] = false;
        is_medoid[bc] = true;
        if needs_f64_ref {
            if !force_topq_f64
                && (provider.is_materialized()
                    || provider.gpu_accel().is_some_and(|g| g.uses_f32_gemm()))
            {
                let mut d_winner_f64 = vec![0.0f64; n];
                provider.col_into_f64(bc, &mut d_winner_f64);
                provider.refresh_nearest_two_f64(
                    &medoids, bs, &d_winner_f64, &mut n1, &mut n2, &mut d1, &mut d2,
                );
            } else {
                provider.refresh_nearest_two_f64(
                    &medoids, bs, &d_winner, &mut n1, &mut n2, &mut d1, &mut d2,
                );
            }
        } else {
            refresh_nearest_two_after_swap(
                provider, &medoids, bs, &d_winner, &mut n1, &mut n2, &mut d1, &mut d2,
            );
        }
        n_iter += 1;
    }

    // Theorem 15 Part 2: Bounded adaptive continuation for near-tie imbalanced manifolds
    let i_max = 32usize.min(opts.max_iters + 2 * k);
    if adaptive_continuation && !converged && k >= 2 && opts.max_iters >= 1 && n_iter < i_max {
        let td: f64 = weights.iter().zip(d1.iter()).map(|(&wi, &di)| wi * di).sum();
        if td > 0.0 {
            let mut cluster_tds = vec![0.0f64; k];
            let mut cluster_w = vec![0.0f64; k];
            for o in 0..n {
                let wo = weights[o];
                if wo > 0.0 {
                    let s = n1[o];
                    cluster_w[s] += wo;
                    cluster_tds[s] += wo * d1[o].max(0.0);
                }
            }
            let pos_cl: Vec<f64> = (0..k)
                .filter(|&s| cluster_w[s] > 0.0)
                .map(|s| cluster_tds[s])
                .collect();
            let imbalance = if pos_cl.len() > 1 {
                let mx = pos_cl.iter().copied().fold(0.0f64, f64::max);
                let mn = pos_cl.iter().copied().fold(f64::INFINITY, f64::min);
                mx / mn.max(1e-12)
            } else {
                1.0
            };
            let should_continue = (n_iter == opts.max_iters)
                || (!last_all_exact_verified && last_m_act > opts.top_q && imbalance > 1.5);
            if should_continue {
                let mut cont_iter = 0usize;
                while n_iter < i_max {
                    let td_c: f64 = weights.iter().zip(d1.iter()).map(|(&wi, &di)| wi * di).sum();
                    if td_c <= 0.0 {
                        converged = true;
                        break;
                    }
                    let non_medoids: Vec<usize> = (0..n).filter(|&i| !is_medoid[i]).collect();
                    if non_medoids.is_empty() {
                        converged = true;
                        break;
                    }
                    let eps_cont = 1e-4;
                    let (base_thresh, tie_tol) = pam_tolerances(opts.tol, td_c);
                    let base_thresh_eff = base_thresh.min(-tie_tol);
                    let cont_thresh = base_thresh_eff.min(-eps_cont * td_c);
                    let removal_losses = compute_removal_losses(&n1, &d1, &d2, weights, k);
                    cluster_tds.fill(0.0);
                    for o in 0..n {
                        if weights[o] > 0.0 {
                            cluster_tds[n1[o]] += weights[o] * d1[o].max(0.0);
                        }
                    }

                    let (pool, pool_is_full) = build_continuation_pool(
                        provider,
                        &medoids,
                        &n1,
                        &n2,
                        &d1,
                        weights,
                        &cluster_tds,
                        &non_medoids,
                        opts.top_q,
                        k,
                        cont_iter,
                    );

                    let pool_eval: Vec<usize> = if run_t0_prune && !pool.is_empty() {
                        let m_pool = pool.len();
                        let mut pool_virt = vec![false; m_pool * k];
                        let mut pool_keep = vec![false; m_pool];
                        run_t0_metric_preprune(
                            provider,
                            &medoids,
                            &n1,
                            &n2,
                            &d1,
                            &d2,
                            weights,
                            &removal_losses,
                            &pool,
                            m_pool,
                            p_exp,
                            cont_thresh,
                            &mut pool_virt,
                            &mut pool_keep,
                            needs_f64_ref,
                        );
                        let filtered: Vec<usize> = pool
                            .iter()
                            .copied()
                            .zip(pool_keep.iter().copied())
                            .filter_map(|(c, kp)| if kp { Some(c) } else { None })
                            .collect();
                        if filtered.is_empty() {
                            if pool_is_full && cont_thresh >= base_thresh_eff {
                                converged = true;
                            }
                            break;
                        }
                        filtered
                    } else {
                        pool
                    };

                    let (best_slot, best_cand, best_delta, d_winner) = if force_topq_f64 {
                        provider.batched_swap_deltas_f64(
                            &medoids,
                            &pool_eval,
                            &n1,
                            &d1,
                            &d2,
                            weights,
                            &removal_losses,
                            tie_tol,
                        )
                    } else {
                        provider.batched_swap_deltas(
                            &medoids,
                            &pool_eval,
                            &n1,
                            &d1,
                            &d2,
                            weights,
                            &removal_losses,
                            tie_tol,
                        )
                    };

                    if best_slot < 0 || !(best_delta < cont_thresh) {
                        if pool_is_full && (best_slot < 0 || best_delta >= base_thresh_eff) {
                            converged = true;
                        }
                        break;
                    }

                    let bs = best_slot as usize;
                    let bc = best_cand as usize;
                    let m_out = medoids[bs];
                    medoids[bs] = bc;
                    is_medoid[m_out] = false;
                    is_medoid[bc] = true;
                    if needs_f64_ref {
                        if !force_topq_f64
                            && (provider.is_materialized()
                                || provider.gpu_accel().is_some_and(|g| g.uses_f32_gemm()))
                        {
                            let mut d_winner_f64 = vec![0.0f64; n];
                            provider.col_into_f64(bc, &mut d_winner_f64);
                            provider.refresh_nearest_two_f64(
                                &medoids,
                                bs,
                                &d_winner_f64,
                                &mut n1,
                                &mut n2,
                                &mut d1,
                                &mut d2,
                            );
                        } else {
                            provider.refresh_nearest_two_f64(
                                &medoids, bs, &d_winner, &mut n1, &mut n2, &mut d1, &mut d2,
                            );
                        }
                    } else {
                        refresh_nearest_two_after_swap(
                            provider, &medoids, bs, &d_winner, &mut n1, &mut n2, &mut d1, &mut d2,
                        );
                    }
                    n_iter += 1;
                    cont_iter += 1;
                }
            }
        }
    }

    Ok(finalize_with_f64_opt(
        provider,
        &medoids,
        weights,
        n_iter,
        &opts.regime_used,
        converged,
        needs_f64_ref,
    ))
}

fn finalize_with_f64_opt(
    provider: &DistanceProvider,
    medoids: &[usize],
    weights: &[f64],
    n_iter: usize,
    regime_used: &str,
    converged: bool,
    needs_f64_ref: bool,
) -> SolveResult {
    if !needs_f64_ref && !provider.needs_f64_finalization {
        return finalize_result(provider, medoids, weights, n_iter, regime_used, converged);
    }
    let mut sorted = medoids.to_vec();
    sorted.sort_unstable();
    let (n1, _, d1, _) = provider.nearest_two_f64(&sorted);
    let td: f64 = weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
    SolveResult {
        medoid_indices: sorted.into_iter().map(|v| v as i64).collect(),
        labels: n1.into_iter().map(|v| v as i64).collect(),
        total_deviation: td,
        n_iter,
        n_distance_evals: provider.evals(),
        regime_used: regime_used.to_string(),
        converged,
        diagnostics: Vec::new(),
    }
}

/// Alias matching M3 Scope / M3b naming.
pub fn safe_bandit_swap_with_provider(
    provider: &DistanceProvider,
    medoids_init: &[usize],
    weights: &[f64],
    opts: &CVBanditOptions,
    ablation: &AblationConfig,
    rng: &mut FastRng,
) -> Result<SolveResult, FastMedoidError> {
    cv_bandit_swap_with_state(provider, medoids_init, weights, opts, ablation, rng, None)
}

#[allow(clippy::type_complexity)]
pub(crate) fn safe_bandit_swap_with_state(
    provider: &DistanceProvider,
    medoids_init: &[usize],
    weights: &[f64],
    opts: &CVBanditOptions,
    ablation: &AblationConfig,
    rng: &mut FastRng,
    precomputed_nearest_two: Option<(&[usize], (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>))>,
) -> Result<SolveResult, FastMedoidError> {
    cv_bandit_swap_with_state(
        provider,
        medoids_init,
        weights,
        opts,
        ablation,
        rng,
        precomputed_nearest_two,
    )
}

fn bandit_1medoid_with_provider(
    provider: &DistanceProvider,
    w: &[f64],
    rng: &mut FastRng,
    batch_size: usize,
    delta: f64,
    tie_budget: usize,
) -> (usize, Vec<f64>) {
    let n = provider.n;
    if n <= 4096 {
        let costs = provider.one_medoid_costs(w);
        let mut m0 = 0usize;
        let mut best_c = costs[0];
        for (c, &v) in costs.iter().enumerate().skip(1) {
            if v < best_c {
                best_c = v;
                m0 = c;
            }
        }
        let mut d0 = vec![0.0f64; n];
        provider.col_into(m0, &mut d0);
        return (m0, d0);
    }

    let w_tot: f64 = w.iter().copied().sum();
    let p_w: Vec<f64> = w.iter().map(|&wi| wi / w_tot).collect();
    let alpha: Vec<f64> = w
        .iter()
        .zip(p_w.iter())
        .map(|(&wi, &pi)| {
            if wi > 0.0 {
                wi / (w_tot * pi).max(1e-300)
            } else {
                0.0
            }
        })
        .collect();
    let b0 = n.min(batch_size.max(32));
    let max_b = n.min(b0.max(tie_budget));
    let sampler = WeightedPrefixSampler::new(&p_w);
    let mut ref_idx = Vec::with_capacity(b0);
    sample_refs_prefix(rng, &p_w, &sampler, b0, &mut ref_idx);

    let all_cands: Vec<usize> = (0..n).collect();
    let mut sum_c = vec![0.0f64; n];
    let mut sq_c = vec![0.0f64; n];
    accumulate_1d_ht_epoch(
        provider,
        &ref_idx,
        &all_cands,
        &[],
        &alpha,
        true,
        &mut sum_c,
        &mut sq_c,
    );

    let t_pulls = b0;
    let ft = t_pulls as f64;
    let ftm1 = (t_pulls - 1).max(1) as f64;
    let mu_hat: Vec<f64> = sum_c.iter().map(|&s| s / ft).collect();

    let (surv_cands, surv_mu): (Vec<usize>, Vec<f64>) = if t_pulls < max_b && n > 32 {
        let log_term = (2.0 / delta).ln() + 2.0 * (n.max(2) as f64).ln();
        let mu_max = mu_hat.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mu_min = mu_hat.iter().copied().fold(f64::INFINITY, f64::min);
        let r_est = (mu_max - mu_min).max(1e-12);
        let mut lcb = vec![0.0f64; n];
        let mut best_ucb = f64::INFINITY;
        for c in 0..n {
            let var = ((sq_c[c] - (sum_c[c] * sum_c[c]) / ft) / ftm1).max(0.0);
            let ci = (2.0 * var * log_term / ft).sqrt() + (7.0 * r_est * log_term) / (3.0 * ftm1);
            lcb[c] = mu_hat[c] - ci;
            let u = mu_hat[c] + ci;
            if u < best_ucb {
                best_ucb = u;
            }
        }
        let mut sc = Vec::new();
        let mut sm = Vec::new();
        for c in 0..n {
            if lcb[c] <= best_ucb {
                sc.push(c);
                sm.push(mu_hat[c]);
            }
        }
        if sc.is_empty() {
            (all_cands, mu_hat)
        } else {
            (sc, sm)
        }
    } else {
        (all_cands, mu_hat)
    };

    let q = 32usize.min(surv_cands.len());
    let mut pairs: Vec<(f64, usize)> = surv_mu
        .into_iter()
        .zip(surv_cands.into_iter())
        .collect();
    if q < pairs.len() {
        pairs.select_nth_unstable_by(q - 1, |a, b| a.0.total_cmp(&b.0));
    }
    let verify_cands: Vec<usize> = pairs[..q].iter().map(|p| p.1).collect();
    let cols = provider.cols_colmajor(&verify_cands);
    let mut best_j = 0usize;
    let mut best_cost = f64::INFINITY;
    for j in 0..verify_cands.len() {
        let col = &cols[j * n..(j + 1) * n];
        let cost: f64 = w.iter().zip(col.iter()).map(|(&wi, &di)| wi * di).sum();
        if cost < best_cost {
            best_cost = cost;
            best_j = j;
        }
    }
    let m0 = verify_cands[best_j];
    let d0 = cols[best_j * n..(best_j + 1) * n].to_vec();
    (m0, d0)
}

/// Provider-accepting BanditPAM BUILD + SafeBandit++ SWAP.
pub fn bandit_pam_with_provider(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    opts: &BanditPamOptions,
    ablation: &AblationConfig,
    rng: &mut FastRng,
) -> Result<SolveResult, FastMedoidError> {
    let n = provider.n;
    if weights.len() != n {
        return Err(FastMedoidError::InvalidParameter(format!(
            "weights length {} does not match n={n}",
            weights.len()
        )));
    }
    validate_k(k, n)?;
    if !opts.delta.is_finite() || opts.delta <= 0.0 || opts.delta >= 1.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "delta must satisfy 0 < delta < 1, got {}",
            opts.delta
        )));
    }
    if opts.batch_size < 2 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "batch_size must be >= 2, got {}",
            opts.batch_size
        )));
    }
    if !opts.tol.is_finite() || opts.tol < 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "tol must be finite and >= 0, got {}",
            opts.tol
        )));
    }
    if matches!(provider.metric, MetricKind::SqEuclidean | MetricKind::Cosine)
        && opts.is_metric == Some(true)
    {
        return Err(FastMedoidError::InvalidParameter(format!(
            "'{}' is not a strict triangle-inequality metric; is_metric=True is invalid",
            provider.metric.as_str()
        )));
    }

    if k == n || k == n - 1 {
        let mut r0 = solve_regime0(provider, k, weights, false).unwrap();
        r0.regime_used = "baseline_bandit_pam".to_string();
        return Ok(r0);
    }

    let (m0, mut d1) =
        bandit_1medoid_with_provider(provider, weights, rng, opts.batch_size, opts.delta, opts.tie_budget);
    if k == 1 {
        return Ok(finalize_result(
            provider,
            &[m0],
            weights,
            0,
            "baseline_bandit_pam",
            true,
        ));
    }

    let mut medoids = Vec::with_capacity(k);
    medoids.push(m0);
    let mut is_medoid = vec![false; n];
    is_medoid[m0] = true;

    let step_b0 = n.min(if k <= 50 {
        opts.batch_size
    } else {
        32usize.max(opts.batch_size.min(64))
    });
    let top_verify = if k <= 50 { 32usize } else { 16usize };
    let mut d_new_buf = vec![0.0f64; n];
    let mut ref_idx = Vec::with_capacity(step_b0);

    for _ in 1..k {
        let non_meds: Vec<usize> = (0..n).filter(|&i| !is_medoid[i]).collect();
        if non_meds.len() == 1 {
            let nxt = non_meds[0];
            medoids.push(nxt);
            is_medoid[nxt] = true;
            provider.col_into(nxt, &mut d_new_buf);
            for o in 0..n {
                if d_new_buf[o] < d1[o] {
                    d1[o] = d_new_buf[o];
                }
            }
            continue;
        }

        let td: f64 = weights.iter().zip(d1.iter()).map(|(&wi, &di)| wi * di).sum();
        if td <= 0.0 {
            let nxt = non_meds
                .iter()
                .copied()
                .find(|&c| weights[c] > 0.0)
                .unwrap_or(non_meds[0]);
            medoids.push(nxt);
            is_medoid[nxt] = true;
            continue;
        }

        let (p, alpha, w_tot) = ht_ref_probs(weights, &d1, td);
        let r_bound = 2.0 * (td / w_tot);
        let sampler = WeightedPrefixSampler::new(&p);
        sample_refs_prefix(rng, &p, &sampler, step_b0, &mut ref_idx);

        let m_non = non_meds.len();
        let mut sum_c = vec![0.0f64; m_non];
        let mut sq_c = vec![0.0f64; m_non];
        accumulate_1d_ht_epoch(
            provider,
            &ref_idx,
            &non_meds,
            &d1,
            &alpha,
            false,
            &mut sum_c,
            &mut sq_c,
        );

        let f_b = step_b0 as f64;
        let f_bm1 = (step_b0 - 1).max(1) as f64;
        let log_term = (2.0 / opts.delta).ln() + (k as f64).ln() + 2.0 * (n.max(2) as f64).ln();

        let mut mu_hat = vec![0.0f64; m_non];
        let mut lcb = vec![0.0f64; m_non];
        let mut best_ucb = f64::INFINITY;
        for j in 0..m_non {
            let mu = sum_c[j] / f_b;
            mu_hat[j] = mu;
            let var = ((sq_c[j] - (sum_c[j] * sum_c[j]) / f_b) / f_bm1).max(0.0);
            let ci = (2.0 * var * log_term / f_b).sqrt() + (7.0 * r_bound * log_term) / (3.0 * f_bm1);
            lcb[j] = mu - ci;
            let u = mu + ci;
            if u < best_ucb {
                best_ucb = u;
            }
        }

        let mut surv: Vec<(f64, usize)> = Vec::new();
        for j in 0..m_non {
            if lcb[j] <= best_ucb {
                surv.push((mu_hat[j], non_meds[j]));
            }
        }
        if surv.is_empty() {
            surv = mu_hat.into_iter().zip(non_meds.into_iter()).collect();
        }

        let q = top_verify.min(surv.len());
        if q < surv.len() {
            surv.select_nth_unstable_by(q - 1, |a, b| a.0.total_cmp(&b.0));
        }
        let verify_cands: Vec<usize> = surv[..q].iter().map(|p| p.1).collect();
        let cols = provider.cols_colmajor(&verify_cands);
        let mut best_j = 0usize;
        let mut best_neg_gain = f64::INFINITY;
        for j in 0..verify_cands.len() {
            let col = &cols[j * n..(j + 1) * n];
            let mut neg_gain = 0.0f64;
            for o in 0..n {
                let wo = weights[o];
                if wo != 0.0 {
                    let diff = col[o] - d1[o];
                    if diff < 0.0 {
                        neg_gain += wo * diff;
                    }
                }
            }
            if neg_gain < best_neg_gain {
                best_neg_gain = neg_gain;
                best_j = j;
            }
        }
        let nxt = verify_cands[best_j];
        medoids.push(nxt);
        is_medoid[nxt] = true;
        let win_col = &cols[best_j * n..(best_j + 1) * n];
        for o in 0..n {
            if win_col[o] < d1[o] {
                d1[o] = win_col[o];
            }
        }
    }

    let cv_opts = CVBanditOptions {
        delta: opts.delta,
        max_iters: opts.max_iter,
        tie_budget: opts.tie_budget,
        tol: opts.tol,
        top_q: 64,
        eb_tol: 0.0,
        is_metric: opts.is_metric,
        adaptive_continuation: false,
        regime_used: "baseline_bandit_pam".to_string(),
    };
    cv_bandit_swap_with_provider(provider, &medoids, weights, &cv_opts, ablation, rng)
}

fn sample_uniform_without_replacement(rng: &mut FastRng, items: &[usize], size: usize) -> Vec<usize> {
    let m = items.len();
    if size >= m {
        return items.to_vec();
    }
    let mut copy = items.to_vec();
    for i in 0..size {
        let j = i + rng.gen_range(m - i);
        copy.swap(i, j);
    }
    copy.truncate(size);
    copy.sort_unstable();
    copy
}

pub(crate) fn build_sub_provider(
    provider: &DistanceProvider,
    sub_idx: &[usize],
    ablation: &AblationConfig,
) -> DistanceProvider {
    let m_sub = sub_idx.len();
    if provider.is_precomputed {
        let d_sub = provider.row_subset_cols_f64(sub_idx, sub_idx);
        DistanceProvider::from_precomputed(&d_sub, m_sub, provider.certified, provider.assumption_class)
    } else {
        let d = provider.d;
        let mut x_sub = vec![0.0f64; m_sub * d];
        for (si, &orig) in sub_idx.iter().enumerate() {
            x_sub[si * d..(si + 1) * d].copy_from_slice(provider.feature_row(orig));
        }
        let feat = ValidatedFeatures::F64 {
            data: x_sub,
            n: m_sub,
            d,
        };
        DistanceProvider::from_features_owned(
            feat,
            provider.metric,
            provider.certified,
            provider.assumption_class,
            false,
            ablation.precision_mode,
            false,
            0.4,
        )
    }
}

/// Standalone `cv_bandit_swap` entrypoint.
pub fn cv_bandit_swap(
    input: SolveInput<'_>,
    medoids_init: &[usize],
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    opts: &CVBanditOptions,
    ablation: &AblationConfig,
) -> Result<SolveResult, FastMedoidError> {
    let (provider, w) = build_bandit_provider(input, metric, opts.is_metric, sample_weight, ablation)?;
    let mut rng = FastRng::from_optional_seed(seed);
    cv_bandit_swap_with_provider(&provider, medoids_init, &w, opts, ablation, &mut rng)
}

/// Standalone `safe_bandit_swap` entrypoint.
pub fn safe_bandit_swap(
    input: SolveInput<'_>,
    medoids_init: &[usize],
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    opts: &CVBanditOptions,
    ablation: &AblationConfig,
) -> Result<SolveResult, FastMedoidError> {
    let (provider, w) = build_bandit_provider(input, metric, opts.is_metric, sample_weight, ablation)?;
    let mut rng = FastRng::from_optional_seed(seed);
    safe_bandit_swap_with_provider(&provider, medoids_init, &w, opts, ablation, &mut rng)
}

/// Standalone `bandit_pam` entrypoint.
pub fn bandit_pam(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    opts: &BanditPamOptions,
    ablation: &AblationConfig,
) -> Result<SolveResult, FastMedoidError> {
    let (provider, w) = build_bandit_provider(input, metric, opts.is_metric, sample_weight, ablation)?;
    let mut rng = FastRng::from_optional_seed(seed);
    bandit_pam_with_provider(&provider, k, &w, opts, ablation, &mut rng)
}

/// Provider-accepting CLARA baseline (subsampled FasterPAM scored on full dataset).
pub(crate) fn clara_with_provider(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    opts: &ClaraOptions,
    ablation: &AblationConfig,
    rng: &mut FastRng,
) -> Result<SolveResult, FastMedoidError> {
    if opts.n_samples == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "n_samples must be >= 1, got 0".to_string(),
        ));
    }
    if let Some(s) = opts.sample_size {
        if s == 0 {
            return Err(FastMedoidError::InvalidParameter(
                "sample_size must be >= 1, got 0".to_string(),
            ));
        }
    }
    if !opts.tol.is_finite() || opts.tol < 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "tol must be finite and >= 0, got {}",
            opts.tol
        )));
    }
    let n = provider.n;
    validate_k(k, n)?;
    if weights.len() != n {
        return Err(FastMedoidError::InvalidParameter(format!(
            "weights length {} does not match n={n}",
            weights.len()
        )));
    }

    if k == n || k == n - 1 || (k == 1 && n <= 4096) {
        let mut r0 = solve_regime0(provider, k, weights, false).unwrap();
        r0.regime_used = "baseline_clara".to_string();
        return Ok(r0);
    }

    let m_sub = match opts.sample_size {
        None => n.min((k + 1).max(40 + 2 * k)),
        Some(s) => n.min(k.max(s)),
    };

    if m_sub >= n {
        let init_m = lab_init(provider, k, weights, rng);
        return Ok(batched_faster_pam_loop(
            provider,
            &init_m,
            weights,
            opts.batch_size.max(1),
            opts.tol,
            opts.max_iter.max(1),
            Some(rng),
            true,
            "baseline_clara",
            None,
        ));
    }

    let pos_idx: Vec<usize> = (0..n).filter(|&i| weights[i] > 0.0).collect();
    let zero_idx: Vec<usize> = (0..n).filter(|&i| weights[i] <= 0.0).collect();
    let mut best_medoids: Option<Vec<usize>> = None;
    let mut best_td = f64::INFINITY;

    for _ in 0..opts.n_samples {
        let mut sub_idx = if pos_idx.len() >= m_sub {
            sample_uniform_without_replacement(rng, &pos_idx, m_sub)
        } else {
            let mut s = pos_idx.clone();
            let fill = sample_uniform_without_replacement(rng, &zero_idx, m_sub - pos_idx.len());
            s.extend(fill);
            s.sort_unstable();
            s
        };
        sub_idx.sort_unstable();
        let w_sub: Vec<f64> = sub_idx.iter().map(|&i| weights[i]).collect();
        let sub_prov = build_sub_provider(provider, &sub_idx, ablation);
        let init_sub = lab_init(&sub_prov, k, &w_sub, rng);
        let res_sub = batched_faster_pam_loop(
            &sub_prov,
            &init_sub,
            &w_sub,
            opts.batch_size.max(1),
            opts.tol,
            opts.max_iter.max(1),
            Some(rng),
            true,
            "baseline_clara",
            None,
        );
        provider.add_evals(res_sub.n_distance_evals);
        let cand_medoids: Vec<usize> = res_sub
            .medoid_indices
            .iter()
            .map(|&idx| sub_idx[idx as usize])
            .collect();
        let (_, _, d1, _) = provider.nearest_two(&cand_medoids);
        let td_full: f64 = weights.iter().zip(d1.iter()).map(|(&wi, &di)| wi * di).sum();
        if best_medoids.is_none() || td_full < best_td {
            best_td = td_full;
            best_medoids = Some(cand_medoids);
        }
    }

    Ok(finalize_result(
        provider,
        best_medoids.as_deref().unwrap(),
        weights,
        opts.n_samples,
        "baseline_clara",
        true,
    ))
}

/// Standalone `clara` entrypoint (subsampled FasterPAM scored on full dataset).
pub fn clara(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    opts: &ClaraOptions,
    ablation: &AblationConfig,
) -> Result<SolveResult, FastMedoidError> {
    if opts.n_samples == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "n_samples must be >= 1, got 0".to_string(),
        ));
    }
    if let Some(s) = opts.sample_size {
        if s == 0 {
            return Err(FastMedoidError::InvalidParameter(
                "sample_size must be >= 1, got 0".to_string(),
            ));
        }
    }
    if !opts.tol.is_finite() || opts.tol < 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "tol must be finite and >= 0, got {}",
            opts.tol
        )));
    }
    let (provider, w) = build_bandit_provider(input, metric, opts.is_metric, sample_weight, ablation)?;
    let mut rng = FastRng::from_optional_seed(seed);
    clara_with_provider(&provider, k, &w, opts, ablation, &mut rng)
}

/// Provider-accepting CLARANS baseline (randomized k-medoids local search).
pub(crate) fn clarans_with_provider(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    opts: &ClaransOptions,
    rng: &mut FastRng,
) -> Result<SolveResult, FastMedoidError> {
    if opts.num_local == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "num_local must be >= 1, got 0".to_string(),
        ));
    }
    if let Some(m) = opts.max_neighbor {
        if m == 0 {
            return Err(FastMedoidError::InvalidParameter(
                "max_neighbor must be >= 1, got 0".to_string(),
            ));
        }
    }
    if !opts.tol.is_finite() || opts.tol < 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "tol must be finite and >= 0, got {}",
            opts.tol
        )));
    }
    let n = provider.n;
    validate_k(k, n)?;
    if weights.len() != n {
        return Err(FastMedoidError::InvalidParameter(format!(
            "weights length {} does not match n={n}",
            weights.len()
        )));
    }

    let m_max = match opts.max_neighbor {
        None => 250usize.max(500usize.min((0.0125 * (k as f64) * ((n - k) as f64)).ceil() as usize)),
        Some(m) => m,
    };

    if k == n || k == n - 1 || (k == 1 && n <= 4096) {
        let mut r0 = solve_regime0(provider, k, weights, false).unwrap();
        r0.regime_used = "baseline_clarans".to_string();
        return Ok(r0);
    }

    if k == 1 {
        let mut best_c = 0usize;
        let mut best_td = f64::INFINITY;
        let mut col_buf = vec![0.0f64; n];
        for _ in 0..opts.num_local {
            let mut cur = rng.gen_range(n);
            provider.col_into(cur, &mut col_buf);
            let mut cur_td: f64 = weights.iter().zip(col_buf.iter()).map(|(&wi, &di)| wi * di).sum();
            let mut fail = 0usize;
            let mut swaps = 0usize;
            while fail < m_max && swaps < 1000 {
                let b_p = 64usize.min(m_max - fail).min((n - 1).max(1));
                let mut cands = Vec::with_capacity(b_p);
                for _ in 0..b_p {
                    let c = rng.gen_range(n);
                    if c != cur {
                        cands.push(c);
                    }
                }
                if cands.is_empty() {
                    fail += b_p;
                    continue;
                }
                let cols = provider.cols_colmajor(&cands);
                let (thresh, tie_tol) = pam_tolerances(opts.tol, cur_td);
                let thresh_eff = thresh.min(-tie_tol);
                let mut improved = false;
                for j in 0..cands.len() {
                    let col = &cols[j * n..(j + 1) * n];
                    let c_cost: f64 = weights.iter().zip(col.iter()).map(|(&wi, &di)| wi * di).sum();
                    if c_cost - cur_td < thresh_eff {
                        cur = cands[j];
                        cur_td = c_cost;
                        fail = 0;
                        swaps += 1;
                        improved = true;
                        break;
                    }
                    fail += 1;
                }
                if !improved && cands.len() < b_p {
                    fail += b_p - cands.len();
                }
            }
            if cur_td < best_td {
                best_td = cur_td;
                best_c = cur;
            }
        }
        return Ok(finalize_result(
            provider,
            &[best_c],
            weights,
            opts.num_local,
            "baseline_clarans",
            true,
        ));
    }

    let mut best_medoids: Option<Vec<usize>> = None;
    let mut best_td = f64::INFINITY;
    let mut total_swaps = 0usize;
    let max_swaps = 1000usize.max(10 * k);
    let mut d_winner = vec![0.0f64; n];

    for _ in 0..opts.num_local {
        let mut medoids = Vec::with_capacity(k);
        let mut is_medoid = vec![false; n];
        if k * 2 <= n {
            while medoids.len() < k {
                let idx = rng.gen_range(n);
                if !is_medoid[idx] {
                    is_medoid[idx] = true;
                    medoids.push(idx);
                }
            }
        } else {
            let mut all_idx: Vec<usize> = (0..n).collect();
            for i in 0..k {
                let j = i + rng.gen_range(n - i);
                all_idx.swap(i, j);
                let idx = all_idx[i];
                is_medoid[idx] = true;
                medoids.push(idx);
            }
        }
        let mut non_medoids: Vec<usize> = (0..n).filter(|&i| !is_medoid[i]).collect();
        let num_non = non_medoids.len();

        let (mut n1, mut n2, mut d1, mut d2) = provider.nearest_two(&medoids);
        let mut td: f64 = weights.iter().zip(d1.iter()).map(|(&wi, &di)| wi * di).sum();
        let mut removal_losses = compute_removal_losses(&n1, &d1, &d2, weights, k);

        let mut fail = 0usize;
        let mut swaps = 0usize;
        while fail < m_max && swaps < max_swaps {
            let b_p = 64usize.min(m_max - fail);
            let mut slots = Vec::with_capacity(b_p);
            let mut cand_pos = Vec::with_capacity(b_p);
            let mut uniq_cands: Vec<usize> = Vec::with_capacity(b_p);
            let mut inv = Vec::with_capacity(b_p);
            for _ in 0..b_p {
                slots.push(rng.gen_range(k));
                let pos = rng.gen_range(num_non);
                cand_pos.push(pos);
                let c = non_medoids[pos];
                let u_j = match uniq_cands.iter().position(|&x| x == c) {
                    Some(p) => p,
                    None => {
                        uniq_cands.push(c);
                        uniq_cands.len() - 1
                    }
                };
                inv.push(u_j);
            }

            let delta_mat = provider.batched_swap_delta_matrix(
                &medoids,
                &uniq_cands,
                &n1,
                &d1,
                &d2,
                weights,
                &removal_losses,
            );
            let (thresh, tie_tol) = pam_tolerances(opts.tol, td);
            let thresh_eff = thresh.min(-tie_tol);

            for p_idx in 0..b_p {
                let u_j = inv[p_idx];
                let slot = slots[p_idx];
                let delta_val = delta_mat[u_j * k + slot];
                if delta_val < thresh_eff {
                    let m_out = medoids[slot];
                    let best_cand = uniq_cands[u_j];
                    non_medoids[cand_pos[p_idx]] = m_out;
                    medoids[slot] = best_cand;
                    provider.col_into(best_cand, &mut d_winner);
                    refresh_nearest_two_after_swap(
                        provider, &medoids, slot, &d_winner, &mut n1, &mut n2, &mut d1, &mut d2,
                    );
                    td = weights.iter().zip(d1.iter()).map(|(&wi, &di)| wi * di).sum();
                    removal_losses = compute_removal_losses(&n1, &d1, &d2, weights, k);
                    fail = 0;
                    swaps += 1;
                    total_swaps += 1;
                    break;
                }
                fail += 1;
            }
        }

        if best_medoids.is_none() || td < best_td {
            best_td = td;
            best_medoids = Some(medoids);
        }
    }

    Ok(finalize_result(
        provider,
        best_medoids.as_deref().unwrap(),
        weights,
        total_swaps,
        "baseline_clarans",
        true,
    ))
}

/// Standalone `clarans` entrypoint (randomized k-medoids local search).
pub fn clarans(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    opts: &ClaransOptions,
    ablation: &AblationConfig,
) -> Result<SolveResult, FastMedoidError> {
    if opts.num_local == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "num_local must be >= 1, got 0".to_string(),
        ));
    }
    if let Some(m) = opts.max_neighbor {
        if m == 0 {
            return Err(FastMedoidError::InvalidParameter(
                "max_neighbor must be >= 1, got 0".to_string(),
            ));
        }
    }
    if !opts.tol.is_finite() || opts.tol < 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "tol must be finite and >= 0, got {}",
            opts.tol
        )));
    }
    let (provider, w) = build_bandit_provider(input, metric, opts.is_metric, sample_weight, ablation)?;
    let mut rng = FastRng::from_optional_seed(seed);
    clarans_with_provider(&provider, k, &w, opts, &mut rng)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::pairwise_distances;
    use crate::pam::classic_pam;
    use crate::types::{InitStrategy, PrecisionMode};

    fn make_blobs(n: usize, k: usize, d: usize, sep: f64, seed: u64) -> Vec<f64> {
        let mut rng = FastRng::from_seed(seed);
        let mut centers = vec![0.0f64; k * d];
        for i in 0..k {
            for u in 0..d {
                centers[i * d + u] = ((i as f64) * 1.9 + (rng.next_f64() - 0.5)) * sep;
            }
        }
        let mut x = vec![0.0f64; n * d];
        for o in 0..n {
            let c = o % k;
            for u in 0..d {
                x[o * d + u] = centers[c * d + u] + (rng.next_f64() - 0.5);
            }
        }
        x
    }

    fn eval_td_exact(x: &[f64], n: usize, d: usize, meds: &[i64], metric: MetricKind, w: &[f64]) -> f64 {
        let dists = pairwise_distances(x, n, None, d, metric, PrecisionMode::F64, false).unwrap();
        let mut td = 0.0;
        for o in 0..n {
            let mut best = f64::INFINITY;
            for &m in meds {
                let v = dists[o * n + (m as usize)];
                if v < best {
                    best = v;
                }
            }
            td += w[o] * best;
        }
        td
    }

    #[test]
    fn cv_bandit_swap_improves_poor_init_all_6_metrics() {
        let n = 180usize;
        let k = 4usize;
        let d = 6usize;
        let mut x = make_blobs(n, k, d, 8.0, 101);
        // Poor init: all 4 medoids in cluster 0 (indices 0, 4, 8, 12)
        let init_meds = vec![0usize, 4, 8, 12];
        let w = vec![1.0f64; n];

        for metric in [
            MetricKind::Euclidean,
            MetricKind::SqEuclidean,
            MetricKind::Manhattan,
            MetricKind::Cosine,
            MetricKind::Chebyshev,
        ] {
            let mut x_use = x.clone();
            if metric == MetricKind::Cosine {
                let mut rng = FastRng::from_seed(55);
                for o in 0..n {
                    let c = o % k;
                    for u in 0..d {
                        x_use[o * d + u] = if u == c { 1.0 } else { 0.0 } + (rng.next_f64() - 0.5) * 0.06;
                    }
                }
                // Zero-norm row (not in init_meds)
                for u in 0..d {
                    x_use[1 * d + u] = 0.0;
                }
            }
            let init_td = eval_td_exact(
                &x_use,
                n,
                d,
                &init_meds.iter().map(|&v| v as i64).collect::<Vec<_>>(),
                metric,
                &w,
            );
            let opts = CVBanditOptions {
                max_iters: 4,
                tie_budget: 250,
                ..CVBanditOptions::default()
            };
            let res = cv_bandit_swap(
                SolveInput::FeaturesF64 {
                    data: &x_use,
                    n,
                    d,
                },
                &init_meds,
                metric,
                None,
                Some(42),
                &opts,
                &AblationConfig::default(),
            )
            .unwrap();
            let check_td = eval_td_exact(&x_use, n, d, &res.medoid_indices, metric, &w);
            assert!((res.total_deviation - check_td).abs() <= 1e-9 * check_td.max(1.0));
            assert!(res.total_deviation < 0.7 * init_td);
        }

        // Precomputed
        let d_mat = pairwise_distances(&x, n, None, d, MetricKind::Euclidean, PrecisionMode::F64, false).unwrap();
        let init_td = eval_td_exact(
            &x,
            n,
            d,
            &init_meds.iter().map(|&v| v as i64).collect::<Vec<_>>(),
            MetricKind::Euclidean,
            &w,
        );
        let opts = CVBanditOptions {
            max_iters: 4,
            tie_budget: 250,
            ..CVBanditOptions::default()
        };
        let res_pre = cv_bandit_swap(
            SolveInput::PrecomputedF64 { data: &d_mat, n },
            &init_meds,
            MetricKind::Precomputed,
            None,
            Some(42),
            &opts,
            &AblationConfig::default(),
        )
        .unwrap();
        assert!(res_pre.total_deviation < 0.7 * init_td);
        let _ = &mut x;
    }

    #[test]
    fn cv_bandit_swap_zero_regression_from_pam_optimum() {
        let n = 60usize;
        let k = 4usize;
        let d = 5usize;
        let x = make_blobs(n, k, d, 9.0, 202);
        let feat = ValidatedFeatures::F64 {
            data: x.clone(),
            n,
            d,
        };
        let prov = DistanceProvider::from_features(
            &feat,
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            true,
            0.4,
        );
        let w = vec![1.0f64; n];
        let mut rng = FastRng::from_seed(7);
        let pam_res = classic_pam(&prov, k, &w, InitStrategy::Build, 1e-9, 100, &mut rng, None).unwrap();
        let init: Vec<usize> = pam_res.medoid_indices.iter().map(|&v| v as usize).collect();

        let res = cv_bandit_swap(
            SolveInput::FeaturesF64 { data: &x, n, d },
            &init,
            MetricKind::Euclidean,
            None,
            Some(7),
            &CVBanditOptions::default(),
            &AblationConfig::default(),
        )
        .unwrap();
        assert_eq!(res.n_iter, 0);
        assert!(res.converged);
        assert!(res.total_deviation <= pam_res.total_deviation + 1e-12);
    }

    #[test]
    fn cv_bandit_swap_a3_and_bad_triangle_precomputed() {
        // Asymmetric non-metric D (A3)
        let d_bad = vec![
            0.0, 1.0, 10.0, 10.0, 10.0,
            1.0, 0.0, 1.0, 10.0, 10.0,
            10.0, 1.0, 0.0, 1.0, 10.0,
            10.0, 10.0, 1.0, 0.0, 1.0,
            10.0, 10.0, 10.0, 1.0, 0.0,
        ];
        let res = cv_bandit_swap(
            SolveInput::PrecomputedF64 { data: &d_bad, n: 5 },
            &[0, 1],
            MetricKind::Precomputed,
            None,
            Some(1),
            &CVBanditOptions::default(),
            &AblationConfig::default(),
        )
        .unwrap();
        assert_eq!(res.medoid_indices.len(), 2);

        // is_metric=Some(true) rejected on SqEuclidean & Cosine
        let x = make_blobs(20, 3, 4, 5.0, 9);
        for m in [MetricKind::SqEuclidean, MetricKind::Cosine] {
            let mut opts = CVBanditOptions::default();
            opts.is_metric = Some(true);
            assert!(matches!(
                cv_bandit_swap(
                    SolveInput::FeaturesF64 { data: &x, n: 20, d: 4 },
                    &[0, 1, 2],
                    m,
                    None,
                    Some(1),
                    &opts,
                    &AblationConfig::default(),
                ),
                Err(FastMedoidError::InvalidParameter(_))
            ));
        }

        // is_metric=Some(false) works safely
        let mut opts_a3 = CVBanditOptions::default();
        opts_a3.is_metric = Some(false);
        let res_a3 = cv_bandit_swap(
            SolveInput::FeaturesF64 { data: &x, n: 20, d: 4 },
            &[0, 1, 2],
            MetricKind::Euclidean,
            None,
            Some(1),
            &opts_a3,
            &AblationConfig::default(),
        )
        .unwrap();
        assert_eq!(res_a3.medoid_indices.len(), 3);
    }

    #[test]
    fn cv_bandit_swap_edge_cases_weights_k1_kn_tie_budget() {
        let n = 80usize;
        let d = 5usize;
        let x = make_blobs(n, 3, d, 7.0, 303);
        let mut w = vec![1.0f64; n];
        for i in (0..n).step_by(3) {
            w[i] = 0.0; // >30% zero-weight rows
        }

        // Weighted + k=1
        let r_k1 = cv_bandit_swap(
            SolveInput::FeaturesF64 { data: &x, n, d },
            &[0],
            MetricKind::Euclidean,
            Some(&w),
            Some(3),
            &CVBanditOptions::default(),
            &AblationConfig::default(),
        )
        .unwrap();
        assert!(r_k1.converged);
        let td_k1 = eval_td_exact(&x, n, d, &r_k1.medoid_indices, MetricKind::Euclidean, &w);
        assert!((r_k1.total_deviation - td_k1).abs() <= 1e-9);

        // k == n
        let all_m: Vec<usize> = (0..10).collect();
        let r_kn = cv_bandit_swap(
            SolveInput::FeaturesF64 { data: &x[..10 * d], n: 10, d },
            &all_m,
            MetricKind::Euclidean,
            None,
            Some(3),
            &CVBanditOptions::default(),
            &AblationConfig::default(),
        )
        .unwrap();
        assert_eq!(r_kn.total_deviation, 0.0);
        assert!(r_kn.converged);

        // max_iters == 0 -> converged = false
        let mut opts_0 = CVBanditOptions::default();
        opts_0.max_iters = 0;
        let r_0it = cv_bandit_swap(
            SolveInput::FeaturesF64 { data: &x, n, d },
            &[0, 1, 2],
            MetricKind::Euclidean,
            None,
            Some(3),
            &opts_0,
            &AblationConfig::default(),
        )
        .unwrap();
        assert!(!r_0it.converged);
        assert_eq!(r_0it.n_iter, 0);

        // tie_budget == 0 and tie_budget == 1
        for tb in [0usize, 1] {
            let mut opts_tb = CVBanditOptions::default();
            opts_tb.tie_budget = tb;
            let r_tb = cv_bandit_swap(
                SolveInput::FeaturesF64 { data: &x, n, d },
                &[0, 1, 2],
                MetricKind::Euclidean,
                Some(&w),
                Some(3),
                &opts_tb,
                &AblationConfig::default(),
            )
            .unwrap();
            let td_tb = eval_td_exact(&x, n, d, &r_tb.medoid_indices, MetricKind::Euclidean, &w);
            assert!((r_tb.total_deviation - td_tb).abs() <= 1e-9);
        }

        // TD == 0.0 guard
        let mut x_dup = Vec::with_capacity(30 * d);
        for i in 0..30 {
            let src = i % 2;
            x_dup.extend_from_slice(&x[src * d..(src + 1) * d]);
        }
        let r_td0 = cv_bandit_swap(
            SolveInput::FeaturesF64 { data: &x_dup, n: 30, d },
            &[0, 1, 2],
            MetricKind::Euclidean,
            None,
            Some(3),
            &CVBanditOptions::default(),
            &AblationConfig::default(),
        )
        .unwrap();
        assert_eq!(r_td0.total_deviation, 0.0);
        assert!(r_td0.converged);

        // Invalid params
        let mut bad_opts = CVBanditOptions::default();
        bad_opts.delta = 0.0;
        assert!(cv_bandit_swap(
            SolveInput::FeaturesF64 { data: &x, n, d },
            &[0, 1, 2],
            MetricKind::Euclidean,
            None,
            Some(1),
            &bad_opts,
            &AblationConfig::default(),
        )
        .is_err());
        assert!(cv_bandit_swap(
            SolveInput::FeaturesF64 { data: &x, n, d },
            &[0, 1, 1],
            MetricKind::Euclidean,
            None,
            Some(1),
            &CVBanditOptions::default(),
            &AblationConfig::default(),
        )
        .is_err());
        assert!(cv_bandit_swap(
            SolveInput::FeaturesF64 { data: &x, n, d },
            &[0, 1, n],
            MetricKind::Euclidean,
            None,
            Some(1),
            &CVBanditOptions::default(),
            &AblationConfig::default(),
        )
        .is_err());
    }

    #[test]
    fn cv_bandit_swap_ablation_flags_and_f32_centered_dc_offset() {
        let n = 120usize;
        let k = 4usize;
        let d = 64usize;
        let mut x_dc = make_blobs(n, k, d, 2.0, 404);
        for v in &mut x_dc {
            *v += 1e5;
        }
        let init = vec![0usize, 4, 8, 12];
        let w = vec![1.0f64; n];
        let init_td = eval_td_exact(
            &x_dc,
            n,
            d,
            &init.iter().map(|&v| v as i64).collect::<Vec<_>>(),
            MetricKind::Euclidean,
            &w,
        );

        let mut abl_f32c = AblationConfig::default();
        abl_f32c.precision_mode = PrecisionMode::F32Centered;
        let r_f32c = cv_bandit_swap(
            SolveInput::FeaturesF64 { data: &x_dc, n, d },
            &init,
            MetricKind::Euclidean,
            None,
            Some(11),
            &CVBanditOptions::default(),
            &abl_f32c,
        )
        .unwrap();
        let td_check = eval_td_exact(&x_dc, n, d, &r_f32c.medoid_indices, MetricKind::Euclidean, &w);
        assert!((r_f32c.total_deviation - td_check).abs() <= 1e-6 * td_check.max(1.0));
        assert!(r_f32c.total_deviation < 0.7 * init_td);

        // Ablation mechanism toggles
        for abl in [
            {
                let mut a = AblationConfig::default();
                a.use_cv_t0_prune = false;
                a
            },
            {
                let mut a = AblationConfig::default();
                a.use_cv_control_variate = false;
                a
            },
            {
                let mut a = AblationConfig::default();
                a.use_d2_ht_sampling = false;
                a
            },
            {
                let mut a = AblationConfig::default();
                a.use_adaptive_continuation = false;
                a
            },
        ] {
            let mut opts_c = CVBanditOptions::default();
            opts_c.adaptive_continuation = true;
            let r = cv_bandit_swap(
                SolveInput::FeaturesF64 { data: &x_dc, n, d },
                &init,
                MetricKind::Euclidean,
                None,
                Some(11),
                &opts_c,
                &abl,
            )
            .unwrap();
            assert!(r.total_deviation < 0.75 * init_td);
        }
    }

    #[test]
    fn cv_bandit_swap_symmetric_ring_adaptive_continuation() {
        let n = 360usize;
        let _k = 4usize;
        let mut x = Vec::with_capacity(n * 2);
        let mut rng = FastRng::from_seed(13);
        for i in 0..n {
            let ang = 2.0 * PI * (i as f64) / (n as f64);
            x.push(10.0 * ang.cos() + (rng.next_f64() - 0.5) * 1e-5);
            x.push(10.0 * ang.sin() + (rng.next_f64() - 0.5) * 1e-5);
        }
        let init = vec![0usize, 30, 60, 90];
        let w = vec![1.0f64; n];
        let init_td = eval_td_exact(
            &x,
            n,
            2,
            &init.iter().map(|&v| v as i64).collect::<Vec<_>>(),
            MetricKind::Euclidean,
            &w,
        );
        let opts = CVBanditOptions {
            max_iters: 3,
            tie_budget: 100,
            adaptive_continuation: true,
            ..CVBanditOptions::default()
        };
        let res = cv_bandit_swap(
            SolveInput::FeaturesF64 { data: &x, n, d: 2 },
            &init,
            MetricKind::Euclidean,
            None,
            Some(13),
            &opts,
            &AblationConfig::default(),
        )
        .unwrap();
        assert!(res.total_deviation < init_td - 1e-4);
    }

    #[test]
    fn bandit_pam_clara_clarans_determinism_and_edges() {
        let n = 120usize;
        let d = 5usize;
        let k = 4usize;
        let x = make_blobs(n, k, d, 7.0, 505);
        let mut w = vec![1.0f64; n];
        for i in 10..n {
            if i % 2 == 0 {
                w[i] = 0.0;
            }
        }

        let r_bp1 = bandit_pam(
            SolveInput::FeaturesF64 { data: &x, n, d },
            k,
            MetricKind::Euclidean,
            Some(&w),
            Some(17),
            &BanditPamOptions::default(),
            &AblationConfig::default(),
        )
        .unwrap();
        let r_bp2 = bandit_pam(
            SolveInput::FeaturesF64 { data: &x, n, d },
            k,
            MetricKind::Euclidean,
            Some(&w),
            Some(17),
            &BanditPamOptions::default(),
            &AblationConfig::default(),
        )
        .unwrap();
        assert_eq!(r_bp1.medoid_indices, r_bp2.medoid_indices);
        assert_eq!(r_bp1.regime_used, "baseline_bandit_pam");

        // CLARA with sparse positive weights (pos_count < m_sub)
        let mut w_sparse = vec![0.0f64; n];
        for i in 0..8 {
            w_sparse[i * 10] = 1.0;
        }
        let r_cl = clara(
            SolveInput::FeaturesF64 { data: &x, n, d },
            k,
            MetricKind::Euclidean,
            Some(&w_sparse),
            Some(17),
            &ClaraOptions::default(),
            &AblationConfig::default(),
        )
        .unwrap();
        assert_eq!(r_cl.regime_used, "baseline_clara");
        assert_eq!(r_cl.medoid_indices.len(), k);

        // CLARANS on Precomputed & features
        let d_mat = pairwise_distances(&x, n, None, d, MetricKind::Euclidean, PrecisionMode::F64, false).unwrap();
        let r_cn = clarans(
            SolveInput::PrecomputedF64 { data: &d_mat, n },
            k,
            MetricKind::Precomputed,
            None,
            Some(17),
            &ClaransOptions::default(),
            &AblationConfig::default(),
        )
        .unwrap();
        assert_eq!(r_cn.regime_used, "baseline_clarans");
        assert_eq!(r_cn.medoid_indices.len(), k);
    }

    #[test]
    fn cv_bandit_k1_large_n_f32_centered_exact_f64_verification_and_cosine_cols_colmajor() {
        // 1. k == 1, n > 4096 under f32_centered + 1e5 DC offset with tight tol < 1e-6
        let n = 4500usize;
        let d = 16usize;
        let mut x_dc = make_blobs(n, 1, d, 0.5, 909);
        for v in &mut x_dc {
            *v += 1e5;
        }
        let ones = vec![1.0f64; n];
        let mut abl_f32c = AblationConfig::default();
        abl_f32c.precision_mode = PrecisionMode::F32Centered;

        let mut opts_tight = CVBanditOptions::default();
        opts_tight.tol = 1e-12;
        opts_tight.max_iters = 2;

        let r_init = cv_bandit_swap(
            SolveInput::FeaturesF64 { data: &x_dc, n, d },
            &[0],
            MetricKind::Euclidean,
            Some(&ones),
            Some(42),
            &opts_tight,
            &abl_f32c,
        )
        .unwrap();
        let meds_usize: Vec<usize> = r_init.medoid_indices.iter().map(|&m| m as usize).collect();
        let td_init = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_dc.clone(),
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
        )
        .nearest_two(&[0])
        .2
        .iter()
        .sum::<f64>();
        let td_final = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_dc.clone(),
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
        )
        .nearest_two(&meds_usize)
        .2
        .iter()
        .sum::<f64>();
        assert!((r_init.total_deviation - td_final).abs() <= 1e-8);
        assert!(r_init.total_deviation <= td_init + 1e-12);

        // Zero regression from the already-found medoid under tight tol = 1e-12
        let r_repeat = cv_bandit_swap(
            SolveInput::FeaturesF64 { data: &x_dc, n, d },
            &meds_usize,
            MetricKind::Euclidean,
            Some(&ones),
            Some(42),
            &opts_tight,
            &abl_f32c,
        )
        .unwrap();
        assert_eq!(r_repeat.medoid_indices, r_init.medoid_indices);
        assert!(r_repeat.total_deviation <= r_init.total_deviation + 1e-12);

        // 2. Cosine cols_colmajor GEMM parity vs scalar CosinePrep::cosine_pair (incl. zero-norm)
        let n_c = 300usize;
        let d_c = 64usize;
        let mut x_c = make_blobs(n_c, 4, d_c, 2.0, 313);
        for v in &mut x_c[..d_c] {
            *v = 0.0;
        }
        for v in &mut x_c[5 * d_c..6 * d_c] {
            *v = 0.0;
        }
        let prov = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_c,
                n: n_c,
                d: d_c,
            },
            MetricKind::Cosine,
            false,
            AssumptionClass::A2,
            false,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let cols = vec![0usize, 5, 7, 42, 123, 299];
        let cm = prov.cols_colmajor(&cols);
        let prep = prov.cosine.as_ref().unwrap();
        for (j, &c) in cols.iter().enumerate() {
            for o in 0..n_c {
                let got = cm[j * n_c + o];
                let exp = prep.cosine_pair(o, c);
                assert!(
                    (got - exp).abs() <= 1e-12,
                    "Cosine cols_colmajor mismatch at o={o}, c={c}: got={got}, exp={exp}"
                );
            }
        }
    }

    #[test]
    fn streaming_t0_preprune_and_mock_gpu_f64_guard_and_parity() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use crate::gpu::GpuDistanceAccel;
        use crate::simd::l2_f64;

        struct MockT0Gpu {
            x_f64: Vec<f64>,
            d: usize,
            mode: PrecisionMode,
            submat_calls: AtomicUsize,
            max_rows_seen: AtomicUsize,
            eval_col_calls: AtomicUsize,
        }

        impl GpuDistanceAccel for MockT0Gpu {
            fn eval_col_f64(&self, col: usize, d_out: &mut [f64]) -> Option<()> {
                self.eval_col_calls.fetch_add(1, Ordering::Relaxed);
                let n = self.x_f64.len() / self.d;
                let xc = &self.x_f64[col * self.d..(col + 1) * self.d];
                for o in 0..n {
                    d_out[o] = if o == col {
                        0.0
                    } else {
                        l2_f64(&self.x_f64[o * self.d..(o + 1) * self.d], xc)
                    };
                }
                Some(())
            }
            fn eval_submatrix_f64(
                &self,
                rows: &[usize],
                cols: &[usize],
                _metric_override: Option<MetricKind>,
                out: &mut [f64],
            ) -> Option<()> {
                self.submat_calls.fetch_add(1, Ordering::Relaxed);
                self.max_rows_seen.fetch_max(rows.len(), Ordering::Relaxed);
                let c_len = cols.len();
                for (ri, &r) in rows.iter().enumerate() {
                    let xr = &self.x_f64[r * self.d..(r + 1) * self.d];
                    for (cj, &c) in cols.iter().enumerate() {
                        out[ri * c_len + cj] = if r == c {
                            0.0
                        } else {
                            l2_f64(xr, &self.x_f64[c * self.d..(c + 1) * self.d])
                        };
                    }
                }
                Some(())
            }
            fn nearest_two_f64(
                &self,
                _medoids: &[usize],
            ) -> Option<(Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>)> {
                None
            }
            fn batched_swap_delta_matrix_f64(
                &self,
                _medoids: &[usize],
                _batch_cands: &[usize],
                _n1: &[usize],
                _d1: &[f64],
                _d2: &[f64],
                _weights: &[f64],
                _removal_losses: &[f64],
                _direct_hi: bool,
            ) -> Option<Vec<f64>> {
                None
            }
            fn accumulate_cv_epoch_f64(
                &self,
                _ref_all: &[usize],
                _act_cands: &[usize],
                _d1: &[f64],
                _d2: &[f64],
                _alpha: &[f64],
                _n1: &[usize],
                _k: usize,
                _use_cv: bool,
                _sigma_non: &mut [f64],
                _q_non: &mut [f64],
                _sigma_own: &mut [f64],
                _q_own: &mut [f64],
            ) -> Option<()> {
                None
            }
            fn bipartite_lagrangian_column_costs_f64(
                &self,
                _w_idx: &[usize],
                _w_core: &[f64],
                _lam: &[f64],
            ) -> Option<Vec<f64>> {
                None
            }
            fn eval_union_td_f64(
                &self,
                _weights: &[f64],
                _proposals: &[Vec<usize>],
            ) -> Option<Vec<f64>> {
                None
            }
            fn precision_mode(&self) -> PrecisionMode {
                self.mode
            }
        }

        // 1. Streaming t=0 parity vs non-streaming run_t0_metric_preprune at n=5000, k=16
        let n = 5000usize;
        let k = 16usize;
        let d = 4usize;
        let x = make_blobs(n, k, d, 10.0, 777);
        let w = vec![1.0f64; n];
        let mut init_meds: Vec<usize> = (0..k).collect();
        init_meds[k - 1] = k; // two in cluster 0, leaving cluster k-1 uncovered so arms survive t=0

        let prov = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x.clone(),
                n,
                d,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            true,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let (n1, n2, d1, d2) = prov.nearest_two_f64(&init_meds);
        let rem = compute_removal_losses(&n1, &d1, &d2, &w, k);
        let td: f64 = d1.iter().sum();
        let (thresh, _) = pam_tolerances(1e-9, td);
        let mut is_med = vec![false; n];
        for &m in &init_meds {
            is_med[m] = true;
        }
        let non_meds: Vec<usize> = (0..n).filter(|&i| !is_med[i]).collect();

        let mut virt_dense = vec![false; non_meds.len() * k];
        let mut keep_dense = vec![false; non_meds.len()];
        run_t0_metric_preprune(
            &prov,
            &init_meds,
            &n1,
            &n2,
            &d1,
            &d2,
            &w,
            &rem,
            &non_meds,
            non_meds.len(),
            1,
            thresh,
            &mut virt_dense,
            &mut keep_dense,
            true,
        );
        let exp_cands: Vec<usize> = non_meds
            .iter()
            .copied()
            .zip(keep_dense.iter().copied())
            .filter_map(|(c, kp)| if kp { Some(c) } else { None })
            .collect();
        let mut exp_virt = Vec::new();
        for (i, &kp) in keep_dense.iter().enumerate() {
            if kp {
                exp_virt.extend_from_slice(&virt_dense[i * k..(i + 1) * k]);
            }
        }
        let exp_arms = exp_virt.iter().filter(|&&b| b).count();

        let mut got_cands = Vec::new();
        let mut got_virt = Vec::new();
        let got_arms = stream_t0_metric_preprune(
            &prov,
            &init_meds,
            &n1,
            &n2,
            &d1,
            &d2,
            &w,
            &rem,
            &non_meds,
            1,
            thresh,
            true,
            &mut got_cands,
            &mut got_virt,
        );
        assert_eq!(got_cands, exp_cands);
        assert_eq!(got_virt, exp_virt);
        assert_eq!(got_arms, exp_arms);

        // 2. MockF32Gpu must be bypassed at t=0 pre-prune (strict f64 Theorem 14 mandate)
        let gpu_f32 = Arc::new(MockT0Gpu {
            x_f64: x.clone(),
            d,
            mode: PrecisionMode::F32Centered,
            submat_calls: AtomicUsize::new(0),
            max_rows_seen: AtomicUsize::new(0),
            eval_col_calls: AtomicUsize::new(0),
        });
        let mut prov_f32g = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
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
        prov_f32g.set_gpu(Some(gpu_f32.clone()));
        let mut c_g32 = Vec::new();
        let mut v_g32 = Vec::new();
        let arms_g32 = stream_t0_metric_preprune(
            &prov_f32g,
            &init_meds,
            &n1,
            &n2,
            &d1,
            &d2,
            &w,
            &rem,
            &non_meds,
            1,
            thresh,
            true,
            &mut c_g32,
            &mut v_g32,
        );
        assert_eq!(gpu_f32.submat_calls.load(Ordering::Relaxed), 0);
        assert_eq!(c_g32, exp_cands);
        assert_eq!(arms_g32, exp_arms);

        // 3. MockF64Gpu IS used in chunked T0_STREAM_BLK=4096 batches
        let gpu_f64 = Arc::new(MockT0Gpu {
            x_f64: x,
            d,
            mode: PrecisionMode::F64,
            submat_calls: AtomicUsize::new(0),
            max_rows_seen: AtomicUsize::new(0),
            eval_col_calls: AtomicUsize::new(0),
        });
        let mut prov_f64g = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: gpu_f64.x_f64.clone(),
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
        prov_f64g.set_gpu_policy(65_536, true);
        prov_f64g.set_gpu(Some(gpu_f64.clone()));
        let mut c_g64 = Vec::new();
        let mut v_g64 = Vec::new();
        let arms_g64 = stream_t0_metric_preprune(
            &prov_f64g,
            &init_meds,
            &n1,
            &n2,
            &d1,
            &d2,
            &w,
            &rem,
            &non_meds,
            1,
            thresh,
            true,
            &mut c_g64,
            &mut v_g64,
        );
        assert_eq!(gpu_f64.submat_calls.load(Ordering::Relaxed), 2); // 4984 -> 4096 + 888
        assert!(gpu_f64.max_rows_seen.load(Ordering::Relaxed) <= T0_STREAM_BLK);
        assert_eq!(c_g64, exp_cands);
        assert_eq!(arms_g64, exp_arms);

        // 4. End-to-end cv_bandit_swap when m_act <= top_q (zero epoch pulls needed)
        let mut opts_e2e = CVBanditOptions::default();
        opts_e2e.top_q = exp_cands.len().max(1);
        let mut rng_e2e = FastRng::from_seed(11);
        let r_e2e = cv_bandit_swap_with_provider(
            &prov,
            &init_meds,
            &w,
            &opts_e2e,
            &AblationConfig::default(),
            &mut rng_e2e,
        )
        .unwrap();
        assert!(r_e2e.total_deviation <= td);
    }

    #[test]
    fn high_d_auto_vs_f64_cv_bandit_and_bailout_and_pam_tolerances_parity() {
        let n = 160usize;
        let k = 4usize;
        let d = 128usize;

        // 1. L2 with 1e5 DC offset & >25% duplicate rows (exercises >25% bailout + KC-packed f64)
        let mut x_dc = make_blobs(n, k, d, 5.0, 616);
        for o in 0..n {
            if o % 3 == 0 {
                let src = (o % k) * d;
                x_dc.copy_within(src..src + d, o * d);
            }
        }
        for v in &mut x_dc {
            *v += 1e5;
        }
        let init = vec![0usize, 4, 8, 12];
        let opts = CVBanditOptions {
            max_iters: 4,
            tie_budget: 64,
            tol: 0.0, // tests pam_tolerances floor at tol == 0.0
            ..CVBanditOptions::default()
        };

        for metric in [MetricKind::Euclidean, MetricKind::SqEuclidean] {
            let mut abl_auto = AblationConfig::default();
            abl_auto.precision_mode = PrecisionMode::Auto;
            let r_auto = cv_bandit_swap(
                SolveInput::FeaturesF64 { data: &x_dc, n, d },
                &init,
                metric,
                None,
                Some(23),
                &opts,
                &abl_auto,
            )
            .unwrap();

            let mut abl_f64 = AblationConfig::default();
            abl_f64.precision_mode = PrecisionMode::F64;
            let r_f64 = cv_bandit_swap(
                SolveInput::FeaturesF64 { data: &x_dc, n, d },
                &init,
                metric,
                None,
                Some(23),
                &opts,
                &abl_f64,
            )
            .unwrap();

            let td_check = eval_td_exact(&x_dc, n, d, &r_auto.medoid_indices, metric, &vec![1.0; n]);
            assert!((r_auto.total_deviation - td_check).abs() <= 1e-10 * td_check.max(1.0));
            assert!(
                (r_auto.total_deviation - r_f64.total_deviation).abs()
                    <= 1e-4 * r_f64.total_deviation.max(1.0)
            );
        }

        // 2. Cosine d=128 with near-collinear + zero-norm rows (Auto u32_data + half_chord repair vs F64)
        let mut x_cos = make_blobs(n, k, d, 0.02, 717);
        for o in 0..n {
            if o % 2 == 0 {
                // near-collinear cluster 0 direction triggers <= 1e-3 half_chord_pair repair
                for u in 0..d {
                    x_cos[o * d + u] = if u == 0 { 1.0 } else { 1e-4 * ((o as f64) + 1.0) };
                }
            }
        }
        x_cos[1 * d..2 * d].fill(0.0); // zero-norm row

        let mut abl_auto = AblationConfig::default();
        abl_auto.precision_mode = PrecisionMode::Auto;
        let rc_auto = cv_bandit_swap(
            SolveInput::FeaturesF64 {
                data: &x_cos,
                n,
                d,
            },
            &[0, 1, 2, 3],
            MetricKind::Cosine,
            None,
            Some(29),
            &opts,
            &abl_auto,
        )
        .unwrap();

        let mut abl_f64 = AblationConfig::default();
        abl_f64.precision_mode = PrecisionMode::F64;
        let rc_f64 = cv_bandit_swap(
            SolveInput::FeaturesF64 {
                data: &x_cos,
                n,
                d,
            },
            &[0, 1, 2, 3],
            MetricKind::Cosine,
            None,
            Some(29),
            &opts,
            &abl_f64,
        )
        .unwrap();

        let td_cos_check = eval_td_exact(
            &x_cos,
            n,
            d,
            &rc_auto.medoid_indices,
            MetricKind::Cosine,
            &vec![1.0; n],
        );
        assert!((rc_auto.total_deviation - td_cos_check).abs() <= 1e-12);
        assert!(
            (rc_auto.total_deviation - rc_f64.total_deviation).abs()
                <= 1e-4 * rc_f64.total_deviation.max(1.0)
        );
    }

    #[test]
    fn materialized_auto_high_d_dc_offset_d_winner_f64_refresh_parity_and_thresh_eff() {
        // Fix 1 regression: Materialized provider at n=640, d=128, PrecisionMode::Auto, Euclidean + 1e5 DC offset.
        // Multiple CV-Bandit++ swaps must refresh d1/d2 in strict f64 (via d_winner_f64) so subsequent
        // already_f64=true t=0 pre-pruning matches strict PrecisionMode::F64 cleanly.
        let n = 640usize;
        let k = 6usize;
        let d = 128usize;
        let mut x = make_blobs(n, k, d, 8.0, 4242);
        for v in &mut x {
            *v += 1e5;
        }
        let w = vec![1.0f64; n];
        // Bad init: all 6 medoids inside cluster 0 -> guarantees multiple swaps across iterations
        let init_meds: Vec<usize> = (0..k).map(|i| i * k).collect();

        let prov_auto = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x.clone(),
                n,
                d,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false, // Materialized!
            PrecisionMode::Auto,
            false,
            0.4,
        );
        assert!(prov_auto.is_materialized());
        assert!(prov_auto.needs_f64_finalization);

        let prov_f64 = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x.clone(),
                n,
                d,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false, // Materialized!
            PrecisionMode::F64,
            false,
            0.4,
        );
        assert!(prov_f64.is_materialized());
        assert!(!prov_f64.needs_f64_finalization);

        let opts = CVBanditOptions {
            max_iters: 8,
            tie_budget: 64,
            top_q: 16,
            tol: 0.0,
            adaptive_continuation: false,
            ..CVBanditOptions::default()
        };
        let abl_auto = AblationConfig {
            precision_mode: PrecisionMode::Auto,
            ..AblationConfig::default()
        };
        let abl_f64 = AblationConfig {
            precision_mode: PrecisionMode::F64,
            ..AblationConfig::default()
        };

        let mut rng_a = FastRng::from_seed(314);
        let res_auto =
            cv_bandit_swap_with_provider(&prov_auto, &init_meds, &w, &opts, &abl_auto, &mut rng_a)
                .unwrap();

        let mut rng_f = FastRng::from_seed(314);
        let res_f64 =
            cv_bandit_swap_with_provider(&prov_f64, &init_meds, &w, &opts, &abl_f64, &mut rng_f)
                .unwrap();

        assert!(
            res_auto.n_iter >= 2,
            "expected >= 2 swaps to exercise already_f64 t=0 pre-prune, got {}",
            res_auto.n_iter
        );
        assert_eq!(res_auto.medoid_indices, res_f64.medoid_indices);
        assert!(
            (res_auto.total_deviation - res_f64.total_deviation).abs()
                <= 1e-10 * res_f64.total_deviation.max(1.0),
            "auto={}, f64={}",
            res_auto.total_deviation,
            res_f64.total_deviation
        );

        let meds_usize: Vec<usize> = res_auto.medoid_indices.iter().map(|&v| v as usize).collect();
        let (n1_a, n2_a, d1_a, d2_a) = prov_auto.nearest_two_f64(&meds_usize);
        let (n1_f, n2_f, d1_f, d2_f) = prov_f64.nearest_two_f64(&meds_usize);
        assert_eq!(n1_a, n1_f);
        assert_eq!(n2_a, n2_f);
        for o in 0..n {
            assert!((d1_a[o] - d1_f[o]).abs() <= 1e-11 * d1_f[o].max(1.0));
            assert!((d2_a[o] - d2_f[o]).abs() <= 1e-11 * d2_f[o].max(1.0));
        }

        // Fix 3 regression: Cosine GPU !uses_f32_gemm() t=0 pre-pruning parity (no 0.5* scaling)
        let n_cos = 300usize;
        let k_cos = 4usize;
        let d_cos = 64usize;
        let x_cos = make_blobs(n_cos, k_cos, d_cos, 3.0, 991);
        let w_cos = vec![1.0f64; n_cos];
        let meds_cos = vec![0usize, 1, 4, 5];
        struct MockCosF64Gpu {
            prep: crate::distance::CosinePrep,
            submat_calls: std::sync::atomic::AtomicUsize,
        }
        impl crate::gpu::GpuDistanceAccel for MockCosF64Gpu {
            fn eval_col_f64(&self, _col: usize, _d_out: &mut [f64]) -> Option<()> {
                None
            }
            fn eval_submatrix_f64(
                &self,
                rows: &[usize],
                cols: &[usize],
                _metric_override: Option<MetricKind>,
                out: &mut [f64],
            ) -> Option<()> {
                self.submat_calls
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let c_len = cols.len();
                for (ri, &r) in rows.iter().enumerate() {
                    for (cj, &c) in cols.iter().enumerate() {
                        out[ri * c_len + cj] = self.prep.cosine_pair(r, c);
                    }
                }
                Some(())
            }
            fn nearest_two_f64(
                &self,
                _medoids: &[usize],
            ) -> Option<(Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>)> {
                None
            }
            fn batched_swap_delta_matrix_f64(
                &self,
                _medoids: &[usize],
                _batch_cands: &[usize],
                _n1: &[usize],
                _d1: &[f64],
                _d2: &[f64],
                _weights: &[f64],
                _removal_losses: &[f64],
                _direct_hi: bool,
            ) -> Option<Vec<f64>> {
                None
            }
            fn accumulate_cv_epoch_f64(
                &self,
                _ref_all: &[usize],
                _act_cands: &[usize],
                _d1: &[f64],
                _d2: &[f64],
                _alpha: &[f64],
                _n1: &[usize],
                _k: usize,
                _use_cv: bool,
                _sigma_non: &mut [f64],
                _q_non: &mut [f64],
                _sigma_own: &mut [f64],
                _q_own: &mut [f64],
            ) -> Option<()> {
                None
            }
            fn bipartite_lagrangian_column_costs_f64(
                &self,
                _w_idx: &[usize],
                _w_core: &[f64],
                _lam: &[f64],
            ) -> Option<Vec<f64>> {
                None
            }
            fn eval_union_td_f64(
                &self,
                _weights: &[f64],
                _proposals: &[Vec<usize>],
            ) -> Option<Vec<f64>> {
                None
            }
            fn precision_mode(&self) -> PrecisionMode {
                PrecisionMode::F64
            }
        }
        let prep_cos = crate::distance::CosinePrep::from_f64_slice(&x_cos, n_cos, d_cos);
        let prov_cos_cpu = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_cos.clone(),
                n: n_cos,
                d: d_cos,
            },
            MetricKind::Cosine,
            false,
            AssumptionClass::A2,
            true,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let mut prov_cos_gpu = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_cos,
                n: n_cos,
                d: d_cos,
            },
            MetricKind::Cosine,
            false,
            AssumptionClass::A2,
            true,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let mock_cos_gpu = std::sync::Arc::new(MockCosF64Gpu {
            prep: prep_cos,
            submat_calls: std::sync::atomic::AtomicUsize::new(0),
        });
        prov_cos_gpu.set_gpu_policy(65_536, true);
        prov_cos_gpu.set_gpu(Some(mock_cos_gpu.clone()));
        let (cn1, cn2, cd1, cd2) = prov_cos_cpu.nearest_two_f64(&meds_cos);
        let crem = compute_removal_losses(&cn1, &cd1, &cd2, &w_cos, k_cos);
        let ctd: f64 = cd1.iter().sum();
        let (cth, ctt) = pam_tolerances(1e-9, ctd);
        let cth_eff = cth.min(-ctt);
        let mut is_mc = vec![false; n_cos];
        for &m in &meds_cos {
            is_mc[m] = true;
        }
        let cnon: Vec<usize> = (0..n_cos).filter(|&i| !is_mc[i]).collect();
        let mut out_c_cpu = Vec::new();
        let mut out_v_cpu = Vec::new();
        let a_cpu = stream_t0_metric_preprune(
            &prov_cos_cpu,
            &meds_cos,
            &cn1,
            &cn2,
            &cd1,
            &cd2,
            &w_cos,
            &crem,
            &cnon,
            2,
            cth_eff,
            true,
            &mut out_c_cpu,
            &mut out_v_cpu,
        );
        let mut out_c_gpu = Vec::new();
        let mut out_v_gpu = Vec::new();
        let a_gpu = stream_t0_metric_preprune(
            &prov_cos_gpu,
            &meds_cos,
            &cn1,
            &cn2,
            &cd1,
            &cd2,
            &w_cos,
            &crem,
            &cnon,
            2,
            cth_eff,
            true,
            &mut out_c_gpu,
            &mut out_v_gpu,
        );
        assert!(
            mock_cos_gpu
                .submat_calls
                .load(std::sync::atomic::Ordering::Relaxed)
                > 0
        );
        assert_eq!(a_gpu, a_cpu);
        assert_eq!(out_c_gpu, out_c_cpu);
        assert_eq!(out_v_gpu, out_v_cpu);

        // Fix 4 regression: k == 1 at tol == 0.0 must not accept sub-ULP -1e-15 improvement
        let mut d_k1 = vec![0.0f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    d_k1[i * 4 + j] = 1.0;
                }
            }
        }
        // Candidate 1 has tiny -1e-15 total cost improvement over candidate 0 (< tie_tol = 3e-14)
        d_k1[2 * 4 + 1] = 1.0 - 1e-15;
        let prov_k1 = DistanceProvider::from_precomputed(&d_k1, 4, false, AssumptionClass::A3);
        let opts_k1 = CVBanditOptions {
            tol: 0.0,
            max_iters: 3,
            ..CVBanditOptions::default()
        };
        let mut rng_k1 = FastRng::from_seed(5);
        let res_k1 = cv_bandit_swap_with_provider(
            &prov_k1,
            &[0],
            &[1.0; 4],
            &opts_k1,
            &AblationConfig::default(),
            &mut rng_k1,
        )
        .unwrap();
        assert_eq!(res_k1.n_iter, 0);
        assert_eq!(res_k1.medoid_indices, vec![0]);
    }
}
