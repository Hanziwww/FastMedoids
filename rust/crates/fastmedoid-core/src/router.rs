// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Unified Regimes 0–3 solver router matching `fast_kmedoids.router` precedence.

use crate::bandit::bandit_pam_with_provider;
use crate::distance::{DistanceProvider, L2GemmContext};
use crate::gpu::{DeviceKind, GpuAccelFactory};
use crate::high_k::{escape_local_traps_with_state, high_k_medoids_with_provider};
use crate::init::{d1_seeding, d1_seeding_with_voronoi, lab_init, resolve_init};
use crate::oracles::run_regime2_pipeline_with_provider;
use crate::pam::{
    batched_faster_pam_loop, classic_pam, fast_pam1_unpruned, faster_pam_small, park_jun,
};
use crate::regime0::{solve_regime0_duplicates, solve_regime0_with_options};
use crate::rng::FastRng;
use crate::trishell::trishell_pam_core;
use crate::types::{
    AblationConfig, AssumptionClass, BanditPamOptions, DiagnosticValue, FastMedoidError,
    InitStrategy, InternalSolveInput, MethodKind, MetricKind, OwnedSolveInput, PrecisionMode,
    RegimeConfig, SolveInput, SolveResult,
};
use crate::validation::{
    deduplicate_weighted_rows_f32, deduplicate_weighted_rows_f32_owned,
    deduplicate_weighted_rows_f64, deduplicate_weighted_rows_f64_owned,
    validate_dissimilarity_matrix, validate_dissimilarity_matrix_in_place, validate_epsilon,
    validate_features_f32, validate_features_f64, validate_k, validate_metric_certification,
    validate_regime_config, validate_weights, DedupData, ValidatedFeatures,
};

#[inline]
fn resolve_trishell_routing(
    metric: MetricKind,
    certified: bool,
    is_metric: Option<bool>,
    use_trishell: bool,
    use_p2_cosine_lift: bool,
) -> (bool, u8) {
    let explicit_opt_out = is_metric == Some(false);
    if !use_trishell || explicit_opt_out {
        return (false, 1);
    }
    match metric {
        MetricKind::Precomputed => (certified, 1),
        MetricKind::Euclidean | MetricKind::Manhattan | MetricKind::Chebyshev => (true, 1),
        MetricKind::SqEuclidean => (true, 2),
        MetricKind::Cosine => {
            if use_p2_cosine_lift {
                (true, 2)
            } else {
                (false, 1)
            }
        }
    }
}

/// Solve Regimes 0–3 with full validation, assumption checks, deduplication, Pillars 1–4,
/// and optional conditional GPU acceleration (`device`, `gpu_factory`).
#[allow(clippy::too_many_arguments)]
pub fn solve_with_options_with_gpu(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    method: MethodKind,
    epsilon: f64,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    config: &RegimeConfig,
    ablation: &AblationConfig,
    init: InitStrategy<'_>,
    eager_fallback_override: Option<bool>,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    solve_with_options_with_gpu_inner(
        InternalSolveInput::Borrowed(input),
        k,
        metric,
        method,
        epsilon,
        is_metric,
        sample_weight,
        seed,
        config,
        ablation,
        init,
        eager_fallback_override,
        device,
        gpu_factory,
    )
}

/// Owned-input variant of `solve_with_options_with_gpu` avoiding duplicate feature buffers.
#[allow(clippy::too_many_arguments)]
pub fn solve_owned_with_gpu(
    input: OwnedSolveInput,
    k: usize,
    metric: MetricKind,
    method: MethodKind,
    epsilon: f64,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    config: &RegimeConfig,
    ablation: &AblationConfig,
    init: InitStrategy<'_>,
    eager_fallback_override: Option<bool>,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    solve_with_options_with_gpu_inner(
        InternalSolveInput::Owned(input),
        k,
        metric,
        method,
        epsilon,
        is_metric,
        sample_weight,
        seed,
        config,
        ablation,
        init,
        eager_fallback_override,
        device,
        gpu_factory,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_with_options_with_gpu_inner(
    input: InternalSolveInput<'_>,
    k: usize,
    metric: MetricKind,
    method: MethodKind,
    epsilon: f64,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    config: &RegimeConfig,
    ablation: &AblationConfig,
    init: InitStrategy<'_>,
    eager_fallback_override: Option<bool>,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    let eps = validate_epsilon(epsilon)?;
    validate_regime_config(config)?;
    let eff_cfg = ablation.to_regime_config(config);

    if device == DeviceKind::Cuda && !gpu_factory.is_some_and(|f| f.is_available()) {
        return Err(FastMedoidError::CudaUnavailable(
            "CUDA device requested, but no compatible CUDA device is available".to_string(),
        ));
    }

    match input {
        InternalSolveInput::Borrowed(SolveInput::PrecomputedF64 { data, n }) => {
            if method == MethodKind::Coreset {
                return Err(FastMedoidError::InvalidParameter(
                    "method='coreset' requires feature matrix X, not metric='precomputed'"
                        .to_string(),
                ));
            }
            let d_mat = validate_dissimilarity_matrix(data, n)?;
            let (certified, ac) =
                validate_metric_certification(metric, is_metric, Some(&d_mat), n, true)?;
            validate_k(k, n)?;
            let w = validate_weights(sample_weight, n)?;
            let mut rng = FastRng::from_optional_seed(seed);
            let mut provider = DistanceProvider::from_precomputed_owned(d_mat, n, certified, ac);
            solve_core(
                &mut provider,
                None,
                true,
                k,
                eps,
                &w,
                &mut rng,
                method,
                is_metric,
                certified,
                ac,
                &eff_cfg,
                ablation,
                n,
                false,
                init,
                eager_fallback_override,
                None,
                false,
            )
        }
        InternalSolveInput::Owned(OwnedSolveInput::PrecomputedF64 { mut data, n }) => {
            if method == MethodKind::Coreset {
                return Err(FastMedoidError::InvalidParameter(
                    "method='coreset' requires feature matrix X, not metric='precomputed'"
                        .to_string(),
                ));
            }
            validate_dissimilarity_matrix_in_place(&mut data, n)?;
            let (certified, ac) =
                validate_metric_certification(metric, is_metric, Some(&data), n, true)?;
            validate_k(k, n)?;
            let w = validate_weights(sample_weight, n)?;
            let mut rng = FastRng::from_optional_seed(seed);
            let mut provider = DistanceProvider::from_precomputed_owned(data, n, certified, ac);
            solve_core(
                &mut provider,
                None,
                true,
                k,
                eps,
                &w,
                &mut rng,
                method,
                is_metric,
                certified,
                ac,
                &eff_cfg,
                ablation,
                n,
                false,
                init,
                eager_fallback_override,
                None,
                false,
            )
        }
        InternalSolveInput::Borrowed(SolveInput::FeaturesF64 { data, n, d }) => {
            if metric == MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f64(data, n, d)?;
            let (certified, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            if eff_cfg.certified && is_metric == Some(false) {
                return Err(FastMedoidError::InvalidParameter(
                    "certified=True requires certified A1/A2 metric/pseudometric; is_metric=False (A3) is invalid"
                        .to_string(),
                ));
            }
            validate_k(k, n)?;
            let w = validate_weights(sample_weight, n)?;
            let mut rng = FastRng::from_optional_seed(seed);

            if !matches!(init, InitStrategy::Explicit(_)) {
                let dedup = deduplicate_weighted_rows_f64(data, n, d, &w);
                if dedup.u <= k {
                    return Ok(solve_regime0_duplicates(
                        n,
                        k,
                        &dedup.first_idx,
                        &dedup.inverse,
                    ));
                }
                if dedup.u < n {
                    let sub = solve_feature_dispatch(
                        dedup.features,
                        k,
                        eps,
                        metric,
                        &dedup.w_unique,
                        &mut rng,
                        method,
                        is_metric,
                        certified,
                        ac,
                        &eff_cfg,
                        ablation,
                        n,
                        init,
                        eager_fallback_override,
                        device,
                        gpu_factory,
                    )?;
                    return Ok(remap_dedup_result(
                        sub,
                        k,
                        &dedup.first_idx,
                        &dedup.inverse,
                    ));
                }
                return solve_feature_dispatch(
                    dedup.features,
                    k,
                    eps,
                    metric,
                    &w,
                    &mut rng,
                    method,
                    is_metric,
                    certified,
                    ac,
                    &eff_cfg,
                    ablation,
                    n,
                    init,
                    eager_fallback_override,
                    device,
                    gpu_factory,
                );
            }

            let feat = ValidatedFeatures::F64 {
                data: data.to_vec(),
                n,
                d,
            };
            solve_feature_dispatch(
                feat,
                k,
                eps,
                metric,
                &w,
                &mut rng,
                method,
                is_metric,
                certified,
                ac,
                &eff_cfg,
                ablation,
                n,
                init,
                eager_fallback_override,
                device,
                gpu_factory,
            )
        }
        InternalSolveInput::Owned(OwnedSolveInput::FeaturesF64 { data, n, d }) => {
            if metric == MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f64(&data, n, d)?;
            let (certified, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            if eff_cfg.certified && is_metric == Some(false) {
                return Err(FastMedoidError::InvalidParameter(
                    "certified=True requires certified A1/A2 metric/pseudometric; is_metric=False (A3) is invalid"
                        .to_string(),
                ));
            }
            validate_k(k, n)?;
            let w = validate_weights(sample_weight, n)?;
            let mut rng = FastRng::from_optional_seed(seed);

            if !matches!(init, InitStrategy::Explicit(_)) {
                let dedup = deduplicate_weighted_rows_f64_owned(data, n, d, &w);
                if dedup.u <= k {
                    let DedupData {
                        features,
                        first_idx,
                        inverse,
                        ..
                    } = dedup;
                    drop(features);
                    return Ok(solve_regime0_duplicates(n, k, &first_idx, &inverse));
                }
                if dedup.u < n {
                    let sub = solve_feature_dispatch(
                        dedup.features,
                        k,
                        eps,
                        metric,
                        &dedup.w_unique,
                        &mut rng,
                        method,
                        is_metric,
                        certified,
                        ac,
                        &eff_cfg,
                        ablation,
                        n,
                        init,
                        eager_fallback_override,
                        device,
                        gpu_factory,
                    )?;
                    return Ok(remap_dedup_result(
                        sub,
                        k,
                        &dedup.first_idx,
                        &dedup.inverse,
                    ));
                }
                let DedupData {
                    features,
                    first_idx,
                    inverse,
                    w_unique,
                    ..
                } = dedup;
                drop(first_idx);
                drop(inverse);
                drop(w_unique);
                return solve_feature_dispatch(
                    features,
                    k,
                    eps,
                    metric,
                    &w,
                    &mut rng,
                    method,
                    is_metric,
                    certified,
                    ac,
                    &eff_cfg,
                    ablation,
                    n,
                    init,
                    eager_fallback_override,
                    device,
                    gpu_factory,
                );
            }

            let feat = ValidatedFeatures::F64 { data, n, d };
            solve_feature_dispatch(
                feat,
                k,
                eps,
                metric,
                &w,
                &mut rng,
                method,
                is_metric,
                certified,
                ac,
                &eff_cfg,
                ablation,
                n,
                init,
                eager_fallback_override,
                device,
                gpu_factory,
            )
        }
        InternalSolveInput::Borrowed(SolveInput::FeaturesF32 { data, n, d }) => {
            if metric == MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f32(data, n, d)?;
            let (certified, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            if eff_cfg.certified && is_metric == Some(false) {
                return Err(FastMedoidError::InvalidParameter(
                    "certified=True requires certified A1/A2 metric/pseudometric; is_metric=False (A3) is invalid"
                        .to_string(),
                ));
            }
            validate_k(k, n)?;
            let w = validate_weights(sample_weight, n)?;
            let mut rng = FastRng::from_optional_seed(seed);

            if !matches!(init, InitStrategy::Explicit(_)) {
                let dedup = deduplicate_weighted_rows_f32(data, n, d, &w);
                if dedup.u <= k {
                    return Ok(solve_regime0_duplicates(
                        n,
                        k,
                        &dedup.first_idx,
                        &dedup.inverse,
                    ));
                }
                if dedup.u < n {
                    let sub = solve_feature_dispatch(
                        dedup.features,
                        k,
                        eps,
                        metric,
                        &dedup.w_unique,
                        &mut rng,
                        method,
                        is_metric,
                        certified,
                        ac,
                        &eff_cfg,
                        ablation,
                        n,
                        init,
                        eager_fallback_override,
                        device,
                        gpu_factory,
                    )?;
                    return Ok(remap_dedup_result(
                        sub,
                        k,
                        &dedup.first_idx,
                        &dedup.inverse,
                    ));
                }
                return solve_feature_dispatch(
                    dedup.features,
                    k,
                    eps,
                    metric,
                    &w,
                    &mut rng,
                    method,
                    is_metric,
                    certified,
                    ac,
                    &eff_cfg,
                    ablation,
                    n,
                    init,
                    eager_fallback_override,
                    device,
                    gpu_factory,
                );
            }

            let feat = ValidatedFeatures::F32 {
                data: data.to_vec(),
                n,
                d,
            };
            solve_feature_dispatch(
                feat,
                k,
                eps,
                metric,
                &w,
                &mut rng,
                method,
                is_metric,
                certified,
                ac,
                &eff_cfg,
                ablation,
                n,
                init,
                eager_fallback_override,
                device,
                gpu_factory,
            )
        }
        InternalSolveInput::Owned(OwnedSolveInput::FeaturesF32 { data, n, d }) => {
            if metric == MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f32(&data, n, d)?;
            let (certified, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            if eff_cfg.certified && is_metric == Some(false) {
                return Err(FastMedoidError::InvalidParameter(
                    "certified=True requires certified A1/A2 metric/pseudometric; is_metric=False (A3) is invalid"
                        .to_string(),
                ));
            }
            validate_k(k, n)?;
            let w = validate_weights(sample_weight, n)?;
            let mut rng = FastRng::from_optional_seed(seed);

            if !matches!(init, InitStrategy::Explicit(_)) {
                let dedup = deduplicate_weighted_rows_f32_owned(data, n, d, &w);
                if dedup.u <= k {
                    let DedupData {
                        features,
                        first_idx,
                        inverse,
                        ..
                    } = dedup;
                    drop(features);
                    return Ok(solve_regime0_duplicates(n, k, &first_idx, &inverse));
                }
                if dedup.u < n {
                    let sub = solve_feature_dispatch(
                        dedup.features,
                        k,
                        eps,
                        metric,
                        &dedup.w_unique,
                        &mut rng,
                        method,
                        is_metric,
                        certified,
                        ac,
                        &eff_cfg,
                        ablation,
                        n,
                        init,
                        eager_fallback_override,
                        device,
                        gpu_factory,
                    )?;
                    return Ok(remap_dedup_result(
                        sub,
                        k,
                        &dedup.first_idx,
                        &dedup.inverse,
                    ));
                }
                let DedupData {
                    features,
                    first_idx,
                    inverse,
                    w_unique,
                    ..
                } = dedup;
                drop(first_idx);
                drop(inverse);
                drop(w_unique);
                return solve_feature_dispatch(
                    features,
                    k,
                    eps,
                    metric,
                    &w,
                    &mut rng,
                    method,
                    is_metric,
                    certified,
                    ac,
                    &eff_cfg,
                    ablation,
                    n,
                    init,
                    eager_fallback_override,
                    device,
                    gpu_factory,
                );
            }

            let feat = ValidatedFeatures::F32 { data, n, d };
            solve_feature_dispatch(
                feat,
                k,
                eps,
                metric,
                &w,
                &mut rng,
                method,
                is_metric,
                certified,
                ac,
                &eff_cfg,
                ablation,
                n,
                init,
                eager_fallback_override,
                device,
                gpu_factory,
            )
        }
    }
}

/// Solve Regimes 0–3 with full validation, assumption checks, deduplication, and Pillars 1–4.
#[allow(clippy::too_many_arguments)]
pub fn solve_with_options(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    method: MethodKind,
    epsilon: f64,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    config: &RegimeConfig,
    ablation: &AblationConfig,
    init: InitStrategy<'_>,
    eager_fallback_override: Option<bool>,
) -> Result<SolveResult, FastMedoidError> {
    solve_with_options_with_gpu(
        input,
        k,
        metric,
        method,
        epsilon,
        is_metric,
        sample_weight,
        seed,
        config,
        ablation,
        init,
        eager_fallback_override,
        DeviceKind::Auto,
        None,
    )
}

/// Standard `solve(...)` entrypoint using default `InitStrategy::Auto`.
pub fn solve(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    method: MethodKind,
    epsilon: f64,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    config: &RegimeConfig,
    ablation: &AblationConfig,
) -> Result<SolveResult, FastMedoidError> {
    solve_with_options(
        input,
        k,
        metric,
        method,
        epsilon,
        is_metric,
        sample_weight,
        seed,
        config,
        ablation,
        InitStrategy::Auto,
        None,
    )
}

fn remap_dedup_result(
    sub: SolveResult,
    k: usize,
    first_idx: &[usize],
    inverse: &[usize],
) -> SolveResult {
    let medoids_orig: Vec<usize> = sub
        .medoid_indices
        .iter()
        .map(|&m| first_idx[m as usize])
        .collect();
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by_key(|&slot| medoids_orig[slot]);
    let medoids_sorted: Vec<i64> = order.iter().map(|&slot| medoids_orig[slot] as i64).collect();
    let mut inv_order = vec![0i64; k];
    for (sorted_slot, &old_slot) in order.iter().enumerate() {
        inv_order[old_slot] = sorted_slot as i64;
    }
    let labels_orig: Vec<i64> = inverse
        .iter()
        .map(|&u_id| inv_order[sub.labels[u_id] as usize])
        .collect();

    SolveResult {
        medoid_indices: medoids_sorted,
        labels: labels_orig,
        total_deviation: sub.total_deviation,
        n_iter: sub.n_iter,
        n_distance_evals: sub.n_distance_evals,
        regime_used: sub.regime_used,
        converged: sub.converged,
        diagnostics: sub.diagnostics,
    }
}

#[inline]
fn attach_gpu_context(
    provider: &mut DistanceProvider,
    factory: &dyn GpuAccelFactory,
    precision_mode: PrecisionMode,
) {
    let cancel_thr =
        L2GemmContext::cancellation_threshold(provider.d, precision_mode != PrecisionMode::F64);
    if let Some(gpu_ctx) = factory.create_context_with_mode(
        provider.n,
        provider.d,
        provider.metric,
        provider.feature_data(),
        provider.cosine.as_ref(),
        cancel_thr,
        precision_mode,
    ) {
        provider.set_gpu(Some(gpu_ctx));
    }
}

fn estimate_trishell_pruned_frac(
    provider: &DistanceProvider,
    meds: &[usize],
    labels: &[usize],
    d1: &[f64],
    p: u8,
    weights: &[f64],
) -> f64 {
    let n = provider.n;
    let k = meds.len();
    if n == 0 || k < 2 {
        return 0.0;
    }
    let mut r_max = vec![0.0f64; k];
    for o in 0..n {
        if weights[o] <= 0.0 {
            continue;
        }
        let j = labels[o];
        let r1_o = if p == 2 {
            d1[o].max(0.0).sqrt()
        } else {
            d1[o].max(0.0)
        };
        if r1_o > r_max[j] {
            r_max[j] = r1_o;
        }
    }
    let mut r_med = vec![0.0f64; k * k];
    for i in 0..k {
        for j in (i + 1)..k {
            let r = provider.rho_pair(meds[i], meds[j], p);
            r_med[i * k + j] = r;
            r_med[j * k + i] = r;
        }
    }
    let mut is_med = vec![false; n];
    for &m in meds {
        if m < n {
            is_med[m] = true;
        }
    }
    let pos_non: Vec<usize> = (0..n)
        .filter(|&o| !is_med[o] && weights[o] > 0.0)
        .collect();
    if pos_non.is_empty() {
        return 0.0;
    }
    let sample_cap = 256usize.min(pos_non.len());
    let mut checked = 0usize;
    let mut pruned = 0usize;
    for si in 0..sample_cap {
        let o = pos_non[(si * pos_non.len()) / sample_cap];
        let own = labels[o];
        let r1_o = if p == 2 {
            d1[o].max(0.0).sqrt()
        } else {
            d1[o].max(0.0)
        };
        for j in 0..k {
            if j == own {
                continue;
            }
            checked += 1;
            if r_med[own * k + j] - r1_o >= 2.0 * r_max[j] {
                pruned += 1;
            }
        }
    }
    if checked == 0 {
        0.0
    } else {
        (pruned as f64) / (checked as f64)
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_feature_dispatch(
    features: ValidatedFeatures,
    k: usize,
    epsilon: f64,
    metric: MetricKind,
    weights: &[f64],
    rng: &mut FastRng,
    method: MethodKind,
    is_metric: Option<bool>,
    certified: bool,
    ac: AssumptionClass,
    eff_cfg: &RegimeConfig,
    ablation: &AblationConfig,
    orig_n: usize,
    init: InitStrategy<'_>,
    eager_fallback_override: Option<bool>,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    let n = features.n();
    let d = features.d();
    let input_is_f32 = features.is_f32();

    let explicit_a3 = is_metric == Some(false);
    let (allow_trishell, _) = resolve_trishell_routing(
        metric,
        certified,
        is_metric,
        eff_cfg.use_trishell,
        ablation.use_p2_cosine_lift,
    );

    let sqrt_n = (n as f64).sqrt().ceil() as usize;
    let is_regime3_auto = method == MethodKind::Auto
        && k > 1
        && k < n.saturating_sub(1)
        && n > eff_cfg.high_k_min_n
        && (k >= sqrt_n || k >= eff_cfg.high_k_threshold);
    let is_regime2_auto = method == MethodKind::Auto
        && k > 1
        && k < n.saturating_sub(1)
        && !is_regime3_auto
        && ((d > eff_cfg.regime1_high_d_threshold && n > eff_cfg.regime1_high_d_max_n)
            || n > eff_cfg.regime1_max_n);
    let is_explicit_r23 = matches!(
        method,
        MethodKind::Coreset | MethodKind::HighK | MethodKind::Bandit | MethodKind::SafeBandit
    );
    let is_k1_large = k == 1 && n > eff_cfg.regime1_max_n;
    let is_r23_or_large_k1 =
        is_explicit_r23 || is_regime3_auto || is_regime2_auto || is_k1_large;

    let gpu_eligible_metric = matches!(
        metric,
        MetricKind::Euclidean | MetricKind::SqEuclidean | MetricKind::Cosine
    );
    let is_regime2_eff = is_regime2_auto
        || matches!(
            method,
            MethodKind::Coreset | MethodKind::Bandit | MethodKind::SafeBandit
        );
    let is_regime3_eff = is_regime3_auto || method == MethodKind::HighK;
    let cpu_only_explicit_method = matches!(method, MethodKind::ClassicPam | MethodKind::ParkJun)
        || (device == DeviceKind::Auto
            && matches!(method, MethodKind::Trishell | MethodKind::FastPam1)
            && allow_trishell);
    let precision_allows_auto_gpu = ablation.precision_mode != PrecisionMode::F64;

    let wants_gpu = gpu_eligible_metric
        && !cpu_only_explicit_method
        && device != DeviceKind::Cpu
        && k > 1
        && k < n.saturating_sub(1)
        && gpu_factory.is_some_and(|f| f.is_available())
        && match device {
            DeviceKind::Cuda => n >= 64 && d >= 16,
            DeviceKind::Auto => {
                precision_allows_auto_gpu
                    && d >= 64
                    && n > 1024
                    && if is_regime3_eff {
                        n.saturating_mul(k).saturating_mul(d) >= eff_cfg.cuda_crossover_ops
                    } else if is_regime2_eff {
                        n.saturating_mul(n).saturating_mul(d)
                            >= eff_cfg.cuda_crossover_ops.saturating_mul(25)
                            && n.saturating_mul(d).saturating_mul(k.max(64))
                                >= eff_cfg.cuda_crossover_ops
                    } else {
                        n.saturating_mul(n).saturating_mul(d)
                            >= eff_cfg.cuda_resident_ops.saturating_mul(50)
                    }
            }
            DeviceKind::Cpu => false,
        };

    let r1_hybrid_probe = wants_gpu
        && device == DeviceKind::Auto
        && !is_r23_or_large_k1
        && !explicit_a3
        && allow_trishell
        && d <= 128
        && eff_cfg.cuda_resident_ops >= 2_000_000;

    let uses_trishell_auto = method == MethodKind::Auto
        && !explicit_a3
        && !is_r23_or_large_k1
        && (!wants_gpu || r1_hybrid_probe)
        && allow_trishell
        && n > 1024;
    let force_f64 = if is_r23_or_large_k1 || (wants_gpu && !r1_hybrid_probe) {
        false
    } else {
        (k == 1 && certified && n <= 4096)
            || matches!(
                method,
                MethodKind::FastPam1
                    | MethodKind::Trishell
                    | MethodKind::Exact
                    | MethodKind::FasterPam
                    | MethodKind::BatchedFasterPam
            ) && allow_trishell
            || uses_trishell_auto
    };
    let matrix_free = n > 1024
        && (wants_gpu
            || is_r23_or_large_k1
            || uses_trishell_auto
            || (matches!(
                method,
                MethodKind::FastPam1
                    | MethodKind::Trishell
                    | MethodKind::Exact
                    | MethodKind::FasterPam
                    | MethodKind::BatchedFasterPam
            ) && allow_trishell));

    let mut provider = DistanceProvider::from_features_owned(
        features,
        metric,
        certified,
        ac,
        matrix_free,
        ablation.precision_mode,
        force_f64,
        eff_cfg.ram_fraction,
    );
    provider.set_gpu_policy(eff_cfg.cuda_crossover_ops, device == DeviceKind::Cuda);

    if wants_gpu && !r1_hybrid_probe {
        if let Some(factory) = gpu_factory {
            attach_gpu_context(&mut provider, factory, ablation.precision_mode);
        }
    }

    let mut res = solve_core(
        &mut provider,
        None,
        false,
        k,
        epsilon,
        weights,
        rng,
        method,
        is_metric,
        certified,
        ac,
        eff_cfg,
        ablation,
        orig_n,
        input_is_f32,
        init,
        eager_fallback_override,
        if r1_hybrid_probe { gpu_factory } else { None },
        r1_hybrid_probe,
    )?;
    if provider.gpu_accel().is_some()
        && !res.regime_used.starts_with("regime0_")
        && !res.diagnostics.iter().any(|(key, _)| key == "cuda_used")
    {
        res.diagnostics
            .push(("cuda_used".to_string(), DiagnosticValue::Bool(true)));
    }
    Ok(res)
}

#[allow(clippy::too_many_arguments)]
fn apply_regime1_trap_escape(
    provider: &DistanceProvider,
    mut res: SolveResult,
    k: usize,
    n_eff: usize,
    weights: &[f64],
    pam_is_metric: Option<bool>,
    input_is_f32: bool,
    eff_cfg: &RegimeConfig,
    ablation: &AblationConfig,
    rng: &mut FastRng,
) -> Result<SolveResult, FastMedoidError> {
    if !ablation.use_trap_escape || n_eff < 200 || k < 2 || res.total_deviation <= 0.0 {
        return Ok(res);
    }
    let mut meds: Vec<usize> = res.medoid_indices.iter().map(|&m| m as usize).collect();
    let (mut n1, mut n2, mut d1, mut d2) = provider.nearest_two_blocked(&meds);
    let max_escapes = (k / 2).clamp(4, 8);
    let allow_1swap_split = !res.converged;
    let (td_new, n_esc) = escape_local_traps_with_state(
        provider,
        weights,
        input_is_f32,
        &mut meds,
        &mut n1,
        &mut n2,
        &mut d1,
        &mut d2,
        pam_is_metric,
        eff_cfg.tol,
        max_escapes,
        allow_1swap_split,
        rng,
    )?;
    res.n_distance_evals = provider.evals().max(res.n_distance_evals);
    if n_esc > 0 && td_new < res.total_deviation {
        let mut order_sort: Vec<usize> = (0..k).collect();
        order_sort.sort_by_key(|&slot| meds[slot]);
        let meds_sorted: Vec<i64> = order_sort.iter().map(|&slot| meds[slot] as i64).collect();
        let mut inv_sort = vec![0i64; k];
        for (new_slot, &old_slot) in order_sort.iter().enumerate() {
            inv_sort[old_slot] = new_slot as i64;
        }
        res.medoid_indices = meds_sorted;
        res.labels = n1.iter().map(|&s| inv_sort[s]).collect();
        res.total_deviation = td_new;
        res.n_iter += n_esc;
        res.diagnostics
            .push(("trap_escapes".to_string(), DiagnosticValue::Int(n_esc as i64)));
    }
    Ok(res)
}

#[allow(clippy::too_many_arguments)]
fn solve_core(
    provider: &mut DistanceProvider,
    _features: Option<&ValidatedFeatures>,
    is_precomputed: bool,
    k: usize,
    epsilon: f64,
    weights: &[f64],
    rng: &mut FastRng,
    method: MethodKind,
    is_metric: Option<bool>,
    certified: bool,
    _ac: AssumptionClass,
    eff_cfg: &RegimeConfig,
    ablation: &AblationConfig,
    orig_n: usize,
    input_is_f32: bool,
    init: InitStrategy<'_>,
    eager_fallback_override: Option<bool>,
    deferred_gpu_factory: Option<&dyn GpuAccelFactory>,
    r1_hybrid_probe: bool,
) -> Result<SolveResult, FastMedoidError> {
    let n = provider.n;
    let n_eff = n.max(orig_n);
    let explicit_a3 = (is_metric == Some(false)) || (is_precomputed && !certified);
    let pam_is_metric = if is_precomputed {
        Some(certified)
    } else {
        is_metric
    };
    let (allow_trishell, p) = resolve_trishell_routing(
        provider.metric,
        certified,
        is_metric,
        eff_cfg.use_trishell,
        ablation.use_p2_cosine_lift,
    );

    // 1. Regime 0 boundaries: k == n, k == n - 1, k == 1
    if let Some(r0) = solve_regime0_with_options(
        provider,
        k,
        weights,
        input_is_f32,
        eff_cfg,
        ablation,
        rng,
    ) {
        return Ok(r0);
    }

    // 2. Explicit methods
    let hk_max_iter = eff_cfg.max_iter.min(5).max(1);
    let hk_top_r = eff_cfg.top_r.max(1);
    match method {
        MethodKind::ClassicPam => {
            return classic_pam(
                provider,
                k,
                weights,
                init,
                eff_cfg.tol,
                eff_cfg.max_iter,
                rng,
                pam_is_metric,
            );
        }
        MethodKind::FastPam1 => {
            let init_strat = match init {
                InitStrategy::Auto => InitStrategy::Lab,
                other => other,
            };
            let meds = resolve_init(init_strat, provider, k, weights, rng, pam_is_metric)?;
            if allow_trishell {
                let eager = eager_fallback_override.unwrap_or(false);
                let shuffle_non =
                    matches!(init_strat, InitStrategy::Lab | InitStrategy::D1 | InitStrategy::Random);
                return Ok(trishell_pam_core(
                    provider,
                    &meds,
                    weights,
                    p,
                    eff_cfg.tol,
                    eff_cfg.max_iter,
                    eager,
                    Some(rng),
                    64,
                    shuffle_non,
                    ablation.use_trishell_anchor_net,
                    "regime1_trishell_fast_pam1",
                    "regime1_trishell_eager_fallback",
                ));
            }
            return Ok(fast_pam1_unpruned(
                provider,
                k,
                weights,
                &meds,
                eff_cfg.tol,
                eff_cfg.max_iter,
            ));
        }
        MethodKind::Trishell => {
            let init_strat = match init {
                InitStrategy::Auto => InitStrategy::Lab,
                other => other,
            };
            let meds = resolve_init(init_strat, provider, k, weights, rng, pam_is_metric)?;
            let eager = eager_fallback_override.unwrap_or(ablation.trishell_eager_fallback);
            let shuffle_non =
                matches!(init_strat, InitStrategy::Lab | InitStrategy::D1 | InitStrategy::Random);
            if allow_trishell {
                return Ok(trishell_pam_core(
                    provider,
                    &meds,
                    weights,
                    p,
                    eff_cfg.tol,
                    eff_cfg.max_iter,
                    eager,
                    Some(rng),
                    eff_cfg.batch_size,
                    shuffle_non,
                    ablation.use_trishell_anchor_net,
                    "regime1_trishell_fast_pam1",
                    "regime1_trishell_eager_fallback",
                ));
            }
            return Ok(fast_pam1_unpruned(
                provider,
                k,
                weights,
                &meds,
                eff_cfg.tol,
                eff_cfg.max_iter,
            ));
        }
        MethodKind::Exact | MethodKind::FasterPam | MethodKind::BatchedFasterPam => {
            let init_strat = match init {
                InitStrategy::Auto => InitStrategy::Lab,
                other => other,
            };
            let meds = if r1_hybrid_probe && allow_trishell && provider.gpu_accel().is_none() {
                if let Some(factory) = deferred_gpu_factory {
                    let (m, labels, d1) = if matches!(init_strat, InitStrategy::D1) {
                        let st = d1_seeding_with_voronoi(
                            provider,
                            k,
                            weights,
                            rng,
                            pam_is_metric,
                            0.05,
                            None,
                        );
                        (st.centers, st.labels, st.d1)
                    } else {
                        let m = resolve_init(init_strat, provider, k, weights, rng, pam_is_metric)?;
                        let (l, _, d1, _) = provider.nearest_two_f64(&m);
                        (m, l, d1)
                    };
                    let pruned_frac =
                        estimate_trishell_pruned_frac(provider, &m, &labels, &d1, p, weights);
                    if pruned_frac < 0.35 {
                        attach_gpu_context(provider, factory, ablation.precision_mode);
                    }
                    m
                } else {
                    resolve_init(init_strat, provider, k, weights, rng, pam_is_metric)?
                }
            } else {
                resolve_init(init_strat, provider, k, weights, rng, pam_is_metric)?
            };
            let shuffle_non = !matches!(init_strat, InitStrategy::Build | InitStrategy::Explicit(_));
            let regime = if eff_cfg.batch_size > 1 {
                "regime1_batched_faster_pam"
            } else {
                "regime1_faster_pam"
            };
            if allow_trishell && provider.gpu_accel().is_none() {
                return Ok(trishell_pam_core(
                    provider,
                    &meds,
                    weights,
                    p,
                    eff_cfg.tol,
                    eff_cfg.max_iter,
                    true,
                    Some(rng),
                    eff_cfg.batch_size,
                    shuffle_non,
                    ablation.use_trishell_anchor_net,
                    regime,
                    regime,
                ));
            }
            return Ok(batched_faster_pam_loop(
                provider,
                &meds,
                weights,
                eff_cfg.batch_size,
                eff_cfg.tol,
                eff_cfg.max_iter,
                Some(rng),
                shuffle_non,
                regime,
                None,
            ));
        }
        MethodKind::ParkJun => {
            return Ok(park_jun(provider, k, weights, eff_cfg.max_iter));
        }
        MethodKind::Coreset => {
            if is_precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "method='coreset' requires feature matrix X, not metric='precomputed'"
                        .to_string(),
                ));
            }
            return run_regime2_pipeline_with_provider(
                provider,
                input_is_f32,
                k,
                epsilon,
                is_metric,
                weights,
                rng,
                eff_cfg,
                ablation,
            );
        }
        MethodKind::HighK => {
            return high_k_medoids_with_provider(
                provider,
                weights,
                input_is_f32,
                k,
                eff_cfg.knn_k,
                eff_cfg.tol,
                hk_top_r,
                hk_max_iter,
                eff_cfg.small_cluster_batch_threshold,
                pam_is_metric,
                ablation,
                rng,
            );
        }
        MethodKind::Bandit | MethodKind::SafeBandit => {
            let mut opts = BanditPamOptions::default();
            opts.max_iter = 5;
            opts.tie_budget = eff_cfg.tie_budget;
            opts.tol = eff_cfg.tol;
            opts.is_metric = pam_is_metric;
            return bandit_pam_with_provider(provider, k, weights, &opts, ablation, rng);
        }
        MethodKind::Auto => {}
    }

    // 3. Auto routing
    if is_precomputed {
        if allow_trishell && n > eff_cfg.trishell_min_n {
            let meds = lab_init(provider, k, weights, rng);
            let eager = eager_fallback_override.unwrap_or(ablation.trishell_eager_fallback);
            let res = trishell_pam_core(
                provider,
                &meds,
                weights,
                1,
                eff_cfg.tol,
                eff_cfg.max_iter,
                eager,
                Some(rng),
                eff_cfg.batch_size,
                true,
                ablation.use_trishell_anchor_net,
                "regime1_trishell_fast_pam1",
                "regime1_trishell_eager_fallback",
            );
            return apply_regime1_trap_escape(
                provider,
                res,
                k,
                n_eff,
                weights,
                pam_is_metric,
                input_is_f32,
                eff_cfg,
                ablation,
                rng,
            );
        }
        if n <= 1024 {
            let res = faster_pam_small(
                provider,
                k,
                weights,
                rng,
                eff_cfg.tol,
                eff_cfg.max_iter,
                explicit_a3,
            );
            return apply_regime1_trap_escape(
                provider,
                res,
                k,
                n_eff,
                weights,
                pam_is_metric,
                input_is_f32,
                eff_cfg,
                ablation,
                rng,
            );
        }
        let init_pre = if n <= 2500 {
            InitStrategy::Build
        } else {
            InitStrategy::Lab
        };
        let meds = resolve_init(init_pre, provider, k, weights, rng, pam_is_metric)?;
        let shuffle_non = !matches!(init_pre, InitStrategy::Build);
        let res = batched_faster_pam_loop(
            provider,
            &meds,
            weights,
            eff_cfg.batch_size,
            eff_cfg.tol,
            eff_cfg.max_iter,
            Some(rng),
            shuffle_non,
            "regime1_batched_faster_pam",
            None,
        );
        return apply_regime1_trap_escape(
            provider,
            res,
            k,
            n_eff,
            weights,
            pam_is_metric,
            input_is_f32,
            eff_cfg,
            ablation,
            rng,
        );
    }

    // Feature Auto routing: Regime 3 -> Regime 2 (high-d) -> Regime 1 -> Regime 2 (large-n)
    let sqrt_n = (n as f64).sqrt().ceil() as usize;
    if n > eff_cfg.high_k_min_n && (k >= sqrt_n || k >= eff_cfg.high_k_threshold) {
        return high_k_medoids_with_provider(
            provider,
            weights,
            input_is_f32,
            k,
            eff_cfg.knn_k,
            eff_cfg.tol,
            hk_top_r,
            hk_max_iter,
            eff_cfg.small_cluster_batch_threshold,
            pam_is_metric,
            ablation,
            rng,
        );
    }
    if provider.d > eff_cfg.regime1_high_d_threshold && n > eff_cfg.regime1_high_d_max_n {
        return run_regime2_pipeline_with_provider(
            provider,
            input_is_f32,
            k,
            epsilon,
            is_metric,
            weights,
            rng,
            eff_cfg,
            ablation,
        );
    }
    if n > eff_cfg.regime1_max_n {
        return run_regime2_pipeline_with_provider(
            provider,
            input_is_f32,
            k,
            epsilon,
            is_metric,
            weights,
            rng,
            eff_cfg,
            ablation,
        );
    }

    // Regime 1 feature routing
    let wants_trishell = allow_trishell && n > eff_cfg.trishell_min_n;
    if !wants_trishell && n <= 1024 {
        let res = faster_pam_small(
            provider,
            k,
            weights,
            rng,
            eff_cfg.tol,
            eff_cfg.max_iter,
            explicit_a3,
        );
        return apply_regime1_trap_escape(
            provider,
            res,
            k,
            n_eff,
            weights,
            pam_is_metric,
            input_is_f32,
            eff_cfg,
            ablation,
            rng,
        );
    }

    let n_trials = if ablation.use_boosted_seeding {
        None
    } else {
        Some(1)
    };
    let meds = if !explicit_a3 && n_eff >= 200 && k >= 2 {
        if r1_hybrid_probe && provider.gpu_accel().is_none() {
            let seed_st =
                d1_seeding_with_voronoi(provider, k, weights, rng, pam_is_metric, 0.05, n_trials);
            let pruned_frac = estimate_trishell_pruned_frac(
                provider,
                &seed_st.centers,
                &seed_st.labels,
                &seed_st.d1,
                p,
                weights,
            );
            if pruned_frac < 0.35 {
                if let Some(factory) = deferred_gpu_factory {
                    attach_gpu_context(provider, factory, ablation.precision_mode);
                }
            }
            seed_st.centers
        } else {
            d1_seeding(provider, k, weights, rng, pam_is_metric, 0.05, n_trials)
        }
    } else {
        lab_init(provider, k, weights, rng)
    };

    if wants_trishell && provider.gpu_accel().is_none() {
        let eager = eager_fallback_override.unwrap_or(ablation.trishell_eager_fallback);
        let res = trishell_pam_core(
            provider,
            &meds,
            weights,
            p,
            eff_cfg.tol,
            eff_cfg.max_iter,
            eager,
            Some(rng),
            eff_cfg.batch_size,
            true,
            ablation.use_trishell_anchor_net,
            "regime1_trishell_fast_pam1",
            "regime1_trishell_eager_fallback",
        );
        return apply_regime1_trap_escape(
            provider,
            res,
            k,
            n_eff,
            weights,
            pam_is_metric,
            input_is_f32,
            eff_cfg,
            ablation,
            rng,
        );
    }

    if allow_trishell && provider.gpu_accel().is_none() {
        let res = trishell_pam_core(
            provider,
            &meds,
            weights,
            p,
            eff_cfg.tol,
            eff_cfg.max_iter,
            true,
            Some(rng),
            eff_cfg.batch_size,
            true,
            ablation.use_trishell_anchor_net,
            "regime1_batched_faster_pam",
            "regime1_batched_faster_pam",
        );
        return apply_regime1_trap_escape(
            provider,
            res,
            k,
            n_eff,
            weights,
            pam_is_metric,
            input_is_f32,
            eff_cfg,
            ablation,
            rng,
        );
    }

    let res = batched_faster_pam_loop(
        provider,
        &meds,
        weights,
        eff_cfg.batch_size,
        eff_cfg.tol,
        eff_cfg.max_iter,
        Some(rng),
        true,
        "regime1_batched_faster_pam",
        None,
    );
    apply_regime1_trap_escape(
        provider,
        res,
        k,
        n_eff,
        weights,
        pam_is_metric,
        input_is_f32,
        eff_cfg,
        ablation,
        rng,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_blobs(n: usize, k: usize, d: usize, seed: u64) -> Vec<f64> {
        let mut rng = FastRng::from_seed(seed);
        let mut x = Vec::with_capacity(n * d);
        for o in 0..n {
            let c = o % k;
            for u in 0..d {
                let shift = if u == 0 { (c as f64) * 8.0 } else { 0.0 };
                x.push(shift + (rng.next_f64() - 0.5) * 0.6);
            }
        }
        x
    }

    #[test]
    fn router_dispatches_regimes_0_to_3_and_coreset_a3_fallback() {
        let cfg = RegimeConfig::default();
        let abl = AblationConfig::default();

        // Regime 3 auto trigger: n=600 > 500, k=25 >= ceil(sqrt(600))=25
        let x3 = make_blobs(600, 25, 6, 301);
        let r3 = solve(
            SolveInput::FeaturesF64 {
                data: &x3,
                n: 600,
                d: 6,
            },
            25,
            MetricKind::Euclidean,
            MethodKind::Auto,
            0.05,
            None,
            None,
            Some(301),
            &cfg,
            &abl,
        )
        .unwrap();
        assert_eq!(r3.regime_used, "regime3_high_k");
        assert_eq!(r3.medoid_indices.len(), 25);

        // MethodKind::Coreset on is_metric=Some(false) -> regime2_cv_bandit_a3 (no error!)
        let x2 = make_blobs(120, 4, 6, 302);
        let r_coreset_a3 = solve(
            SolveInput::FeaturesF64 {
                data: &x2,
                n: 120,
                d: 6,
            },
            4,
            MetricKind::Euclidean,
            MethodKind::Coreset,
            0.05,
            Some(false),
            None,
            Some(302),
            &cfg,
            &abl,
        )
        .unwrap();
        assert_eq!(r_coreset_a3.regime_used, "regime2_cv_bandit_a3");
        assert!(r_coreset_a3.diagnostics.is_empty());

        // Cosine is_metric=None -> DualBridge A2 vs is_metric=Some(false) -> A3
        let r_cos_none = solve(
            SolveInput::FeaturesF64 {
                data: &x2,
                n: 120,
                d: 6,
            },
            4,
            MetricKind::Cosine,
            MethodKind::Coreset,
            0.05,
            None,
            None,
            Some(302),
            &cfg,
            &abl,
        )
        .unwrap();
        assert_eq!(r_cos_none.regime_used, "regime2_dualbridge_cv_bandit");
        assert!(!r_cos_none.diagnostics.is_empty());

        // MethodKind::Bandit / SafeBandit
        let r_bandit = solve(
            SolveInput::FeaturesF64 {
                data: &x2,
                n: 120,
                d: 6,
            },
            4,
            MetricKind::Euclidean,
            MethodKind::Bandit,
            0.05,
            None,
            None,
            Some(302),
            &cfg,
            &abl,
        )
        .unwrap();
        assert_eq!(r_bandit.regime_used, "baseline_bandit_pam");
    }

    use crate::distance::CosinePrep;
    use crate::gpu::GpuDistanceAccel;
    use std::sync::{Arc, Mutex};

    #[derive(Debug, Clone)]
    struct RecordedCreateCall {
        n: usize,
        d: usize,
        metric: MetricKind,
        x_len: usize,
        has_cosine: bool,
        precision_mode: PrecisionMode,
    }

    struct MockGpuAccel {
        mode: PrecisionMode,
    }

    impl GpuDistanceAccel for MockGpuAccel {
        fn eval_col_f64(&self, _col: usize, _d_out: &mut [f64]) -> Option<()> {
            None
        }
        fn eval_submatrix_f64(
            &self,
            _rows: &[usize],
            _cols: &[usize],
            _metric_override: Option<MetricKind>,
            _out: &mut [f64],
        ) -> Option<()> {
            None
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

    struct RecordingGpuFactory {
        calls: Mutex<Vec<RecordedCreateCall>>,
    }

    impl RecordingGpuFactory {
        fn new() -> Self {
            Self {
                calls: Mutex::new(Vec::new()),
            }
        }
        fn take_calls(&self) -> Vec<RecordedCreateCall> {
            let mut g = self.calls.lock().unwrap();
            std::mem::take(&mut *g)
        }
    }

    impl GpuAccelFactory for RecordingGpuFactory {
        fn is_available(&self) -> bool {
            true
        }
        fn create_context(
            &self,
            n: usize,
            d: usize,
            metric: MetricKind,
            x_f64: &[f64],
            cosine: Option<&CosinePrep>,
            cancel_thr: f64,
        ) -> Option<Arc<dyn GpuDistanceAccel>> {
            self.create_context_with_mode(
                n,
                d,
                metric,
                x_f64,
                cosine,
                cancel_thr,
                PrecisionMode::Auto,
            )
        }
        fn create_context_with_mode(
            &self,
            n: usize,
            d: usize,
            metric: MetricKind,
            x_f64: &[f64],
            cosine: Option<&CosinePrep>,
            _cancel_thr: f64,
            precision_mode: PrecisionMode,
        ) -> Option<Arc<dyn GpuDistanceAccel>> {
            self.calls.lock().unwrap().push(RecordedCreateCall {
                n,
                d,
                metric,
                x_len: x_f64.len(),
                has_cosine: cosine.is_some(),
                precision_mode,
            });
            Some(Arc::new(MockGpuAccel {
                mode: precision_mode,
            }))
        }
    }

    fn make_gaussian(n: usize, d: usize, seed: u64) -> Vec<f64> {
        let mut rng = FastRng::from_seed(seed);
        let mut x = Vec::with_capacity(n * d);
        for _ in 0..(n * d) {
            let u1 = rng.next_f64().max(1e-12);
            let u2 = rng.next_f64();
            x.push((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos());
        }
        x
    }

    fn has_cuda_used_diag(res: &SolveResult) -> bool {
        res.diagnostics.iter().any(|(k, v)| {
            k == "cuda_used" && matches!(v, DiagnosticValue::Bool(true))
        })
    }

    #[test]
    fn router_precision_f64_suppresses_auto_gpu_and_forwards_to_explicit_cuda() {
        let fac = RecordingGpuFactory::new();
        let n = 1100usize;
        let d = 64usize;
        let k = 8usize;
        let x = make_gaussian(n, d, 501);
        let mut cfg = RegimeConfig::default();
        cfg.cuda_crossover_ops = 100;
        cfg.cuda_resident_ops = 100;
        cfg.max_iter = 2;

        let mut abl_f64 = AblationConfig::default();
        abl_f64.precision_mode = PrecisionMode::F64;

        // DeviceKind::Auto + PrecisionMode::F64 must NEVER call GPU factory
        let res_auto = solve_with_options_with_gpu(
            SolveInput::FeaturesF64 { data: &x, n, d },
            k,
            MetricKind::Euclidean,
            MethodKind::Auto,
            0.05,
            None,
            None,
            Some(501),
            &cfg,
            &abl_f64,
            InitStrategy::Auto,
            None,
            DeviceKind::Auto,
            Some(&fac),
        )
        .unwrap();
        assert!(fac.take_calls().is_empty());
        assert!(!has_cuda_used_diag(&res_auto));

        // DeviceKind::Cuda + PrecisionMode::F64 must forward PrecisionMode::F64
        let res_cuda = solve_with_options_with_gpu(
            SolveInput::FeaturesF64 { data: &x, n, d },
            k,
            MetricKind::Euclidean,
            MethodKind::Auto,
            0.05,
            None,
            None,
            Some(501),
            &cfg,
            &abl_f64,
            InitStrategy::Auto,
            None,
            DeviceKind::Cuda,
            Some(&fac),
        )
        .unwrap();
        let calls = fac.take_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].precision_mode, PrecisionMode::F64);
        assert!(has_cuda_used_diag(&res_cuda));
    }

    #[test]
    fn router_config_cuda_crossover_and_resident_ops_control_auto_dispatch() {
        let fac = RecordingGpuFactory::new();
        let mut abl = AblationConfig::default();
        abl.precision_mode = PrecisionMode::Auto;

        // Regime 1: cuda_resident_ops toggle
        let n1 = 1200usize;
        let d1 = 64usize;
        let x1 = make_gaussian(n1, d1, 502);
        let mut cfg_cpu = RegimeConfig::default();
        cfg_cpu.max_iter = 2;
        cfg_cpu.cuda_crossover_ops = 10_000_000_000;
        cfg_cpu.cuda_resident_ops = 10_000_000_000;
        let r1_cpu = solve_with_options_with_gpu(
            SolveInput::FeaturesF64 {
                data: &x1,
                n: n1,
                d: d1,
            },
            8,
            MetricKind::Euclidean,
            MethodKind::Auto,
            0.05,
            None,
            None,
            Some(502),
            &cfg_cpu,
            &abl,
            InitStrategy::Auto,
            None,
            DeviceKind::Auto,
            Some(&fac),
        )
        .unwrap();
        assert!(fac.take_calls().is_empty());
        assert!(!has_cuda_used_diag(&r1_cpu));

        let mut cfg_gpu = RegimeConfig::default();
        cfg_gpu.max_iter = 2;
        cfg_gpu.cuda_crossover_ops = 100;
        cfg_gpu.cuda_resident_ops = 100;
        let r1_gpu = solve_with_options_with_gpu(
            SolveInput::FeaturesF64 {
                data: &x1,
                n: n1,
                d: d1,
            },
            8,
            MetricKind::Euclidean,
            MethodKind::Auto,
            0.05,
            None,
            None,
            Some(502),
            &cfg_gpu,
            &abl,
            InitStrategy::Auto,
            None,
            DeviceKind::Auto,
            Some(&fac),
        )
        .unwrap();
        assert_eq!(fac.take_calls().len(), 1);
        assert!(has_cuda_used_diag(&r1_gpu));

        // Regime 2: cuda_crossover_ops toggle
        let r2_cpu = solve_with_options_with_gpu(
            SolveInput::FeaturesF64 {
                data: &x1,
                n: n1,
                d: d1,
            },
            6,
            MetricKind::Euclidean,
            MethodKind::Coreset,
            0.1,
            None,
            None,
            Some(502),
            &cfg_cpu,
            &abl,
            InitStrategy::Auto,
            None,
            DeviceKind::Auto,
            Some(&fac),
        )
        .unwrap();
        assert!(fac.take_calls().is_empty());
        assert!(!has_cuda_used_diag(&r2_cpu));

        let r2_gpu = solve_with_options_with_gpu(
            SolveInput::FeaturesF64 {
                data: &x1,
                n: n1,
                d: d1,
            },
            6,
            MetricKind::Euclidean,
            MethodKind::Coreset,
            0.1,
            None,
            None,
            Some(502),
            &cfg_gpu,
            &abl,
            InitStrategy::Auto,
            None,
            DeviceKind::Auto,
            Some(&fac),
        )
        .unwrap();
        assert_eq!(fac.take_calls().len(), 1);
        assert!(has_cuda_used_diag(&r2_gpu));

        // Regime 3: BUG-S3-01a lifted — Auto + HighK dispatch to GPU when n*k*d >= cuda_crossover_ops
        let r3_cpu = solve_with_options_with_gpu(
            SolveInput::FeaturesF64 {
                data: &x1,
                n: n1,
                d: d1,
            },
            40,
            MetricKind::Euclidean,
            MethodKind::Auto,
            0.05,
            None,
            None,
            Some(502),
            &cfg_cpu,
            &abl,
            InitStrategy::Auto,
            None,
            DeviceKind::Auto,
            Some(&fac),
        )
        .unwrap();
        assert_eq!(r3_cpu.regime_used, "regime3_high_k");
        assert!(fac.take_calls().is_empty());
        assert!(!has_cuda_used_diag(&r3_cpu));

        let r3_gpu = solve_with_options_with_gpu(
            SolveInput::FeaturesF64 {
                data: &x1,
                n: n1,
                d: d1,
            },
            40,
            MetricKind::Euclidean,
            MethodKind::Auto,
            0.05,
            None,
            None,
            Some(502),
            &cfg_gpu,
            &abl,
            InitStrategy::Auto,
            None,
            DeviceKind::Auto,
            Some(&fac),
        )
        .unwrap();
        assert_eq!(r3_gpu.regime_used, "regime3_high_k");
        assert_eq!(fac.take_calls().len(), 1);
        assert!(has_cuda_used_diag(&r3_gpu));
    }

    #[test]
    fn router_cosine_forwards_non_empty_feature_data_to_gpu_factory() {
        let fac = RecordingGpuFactory::new();
        let n = 128usize;
        let d = 64usize;
        let x = make_gaussian(n, d, 503);
        let mut cfg = RegimeConfig::default();
        cfg.max_iter = 2;
        let abl = AblationConfig::default();

        let res = solve_with_options_with_gpu(
            SolveInput::FeaturesF64 { data: &x, n, d },
            4,
            MetricKind::Cosine,
            MethodKind::Auto,
            0.05,
            None,
            None,
            Some(503),
            &cfg,
            &abl,
            InitStrategy::Auto,
            None,
            DeviceKind::Cuda,
            Some(&fac),
        )
        .unwrap();
        let calls = fac.take_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!((calls[0].n, calls[0].d), (n, d));
        assert_eq!(calls[0].metric, MetricKind::Cosine);
        assert_eq!(calls[0].x_len, n * d);
        assert!(calls[0].has_cosine);
        assert!(has_cuda_used_diag(&res));
    }

    #[test]
    fn router_trap_escape_caps_max_escapes_at_8() {
        // Construct k = 50 clusters with 12 clear 2-medoid escape opportunities
        // (12 pairs of clusters where one cluster got 2 medoids and its neighbor got 0)
        let k = 50usize;
        let n_clusters = 50usize;
        let pts_per_cluster = 6usize;
        let n = n_clusters * pts_per_cluster; // 300 >= 200
        let d = 2usize;
        let mut x = vec![0.0f64; n * d];
        for c in 0..n_clusters {
            for r in 0..pts_per_cluster {
                let idx = c * pts_per_cluster + r;
                x[idx * d] = (c as f64) * 100.0 + (r as f64) * 0.1;
                x[idx * d + 1] = ((r % 2) as f64) * 0.1;
            }
        }
        // Medoids: clusters 0..12 get 2 medoids each, clusters 12..24 get 0, clusters 24..50 get 1 each
        let mut meds = Vec::with_capacity(k);
        for c in 0..12 {
            meds.push(c * pts_per_cluster);
            meds.push(c * pts_per_cluster + 1);
        }
        for c in 24..50 {
            meds.push(c * pts_per_cluster);
        }
        assert_eq!(meds.len(), k);

        let weights = vec![1.0f64; n];
        let feat = ValidatedFeatures::F64 { data: x, n, d };
        let provider = DistanceProvider::from_features_owned(
            feat,
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            true,
            0.4,
        );
        let (n1, _, d1, _) = provider.nearest_two_blocked(&meds);
        let td = weights.iter().zip(d1.iter()).map(|(&w, &dv)| w * dv).sum();
        let res = SolveResult {
            medoid_indices: meds.iter().map(|&m| m as i64).collect(),
            labels: n1.iter().map(|&s| s as i64).collect(),
            total_deviation: td,
            n_iter: 1,
            n_distance_evals: 0,
            regime_used: "regime1_batched_faster_pam".to_string(),
            converged: true,
            diagnostics: Vec::new(),
        };
        let cfg = RegimeConfig::default();
        let abl = AblationConfig::default();
        let mut rng = FastRng::from_seed(504);
        let out = apply_regime1_trap_escape(
            &provider,
            res,
            k,
            n,
            &weights,
            Some(true),
            false,
            &cfg,
            &abl,
            &mut rng,
        )
        .unwrap();
        let n_esc = out
            .diagnostics
            .iter()
            .find_map(|(key, val)| {
                if key == "trap_escapes" {
                    if let DiagnosticValue::Int(v) = val {
                        Some(*v)
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .expect("trap_escapes diagnostic");
        assert!(n_esc >= 1 && n_esc <= 8, "expected 1..=8 escapes, got {n_esc}");
    }

    #[test]
    fn router_regime1_hybrid_probe_blobs_cpu_vs_gaussian_gpu() {
        let fac = RecordingGpuFactory::new();
        let n = 2000usize;
        let d = 64usize;
        let k = 10usize;
        let mut cfg = RegimeConfig::default(); // cuda_resident_ops = 2_000_000
        cfg.max_iter = 2;
        let abl = AblationConfig::default();

        // Separated blobs: pruned_frac >= 0.35 -> stays on CPU TriShell with zero GPU upload
        let x_blobs = make_blobs(n, k, d, 505);
        let res_blobs = solve_with_options_with_gpu(
            SolveInput::FeaturesF64 {
                data: &x_blobs,
                n,
                d,
            },
            k,
            MetricKind::Euclidean,
            MethodKind::Auto,
            0.05,
            None,
            None,
            Some(505),
            &cfg,
            &abl,
            InitStrategy::Auto,
            None,
            DeviceKind::Auto,
            Some(&fac),
        )
        .unwrap();
        assert!(fac.take_calls().is_empty(), "blobs must stay on CPU TriShell");
        assert!(!has_cuda_used_diag(&res_blobs));

        // Isotropic Gaussian: pruned_frac < 0.35 -> lazily attaches GPU
        let x_gauss = make_gaussian(n, d, 506);
        let res_gauss = solve_with_options_with_gpu(
            SolveInput::FeaturesF64 {
                data: &x_gauss,
                n,
                d,
            },
            k,
            MetricKind::Euclidean,
            MethodKind::Auto,
            0.05,
            None,
            None,
            Some(506),
            &cfg,
            &abl,
            InitStrategy::Auto,
            None,
            DeviceKind::Auto,
            Some(&fac),
        )
        .unwrap();
        assert_eq!(fac.take_calls().len(), 1, "gaussian must lazily attach GPU");
        assert!(has_cuda_used_diag(&res_gauss));
    }

    #[test]
    fn rc6_solve_owned_with_gpu_matches_borrowed_solve() {
        let x = make_gaussian(60, 4, 909);
        let cfg = RegimeConfig::default();
        let abl = AblationConfig::default();
        let res_b = solve_with_options_with_gpu(
            SolveInput::FeaturesF64 {
                data: &x,
                n: 60,
                d: 4,
            },
            5,
            MetricKind::Euclidean,
            MethodKind::Auto,
            1e-9,
            None,
            None,
            Some(42),
            &cfg,
            &abl,
            InitStrategy::Auto,
            None,
            DeviceKind::Cpu,
            None,
        )
        .unwrap();
        let res_o = crate::solve_owned_with_gpu(
            crate::OwnedSolveInput::FeaturesF64 {
                data: x,
                n: 60,
                d: 4,
            },
            5,
            MetricKind::Euclidean,
            MethodKind::Auto,
            1e-9,
            None,
            None,
            Some(42),
            &cfg,
            &abl,
            InitStrategy::Auto,
            None,
            DeviceKind::Cpu,
            None,
        )
        .unwrap();
        assert_eq!(res_b.medoid_indices, res_o.medoid_indices);
        assert_eq!(res_b.labels, res_o.labels);
        assert!((res_b.total_deviation - res_o.total_deviation).abs() <= 1e-12);
    }

    #[test]
    fn certified_with_is_metric_false_rejects_u_le_k_duplicates() {
        let mut x = Vec::with_capacity(30 * 4);
        for u in 0..3 {
            for _ in 0..10 {
                x.extend_from_slice(&[u as f64, 0.0, 1.0, -1.0]);
            }
        }
        let mut cfg = RegimeConfig::default();
        cfg.certified = true;
        let abl = AblationConfig::default();
        for method in [MethodKind::Auto, MethodKind::Coreset] {
            let err = solve_with_options_with_gpu(
                SolveInput::FeaturesF64 {
                    data: &x,
                    n: 30,
                    d: 4,
                },
                3,
                MetricKind::Euclidean,
                method,
                0.1,
                Some(false),
                None,
                Some(0),
                &cfg,
                &abl,
                InitStrategy::Auto,
                None,
                DeviceKind::Cpu,
                None,
            )
            .unwrap_err();
            assert!(matches!(err, FastMedoidError::InvalidParameter(_)));
        }
    }
}
