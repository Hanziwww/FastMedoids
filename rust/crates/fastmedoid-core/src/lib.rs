// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! FastMedoid core Rust CPU engine: SIMD distance engine, Regime 0, Seeding,
//! Exact/PAM solvers, Pillars 1-4 (`TriShell`, `CV-Bandit++`, `DualBridge`, `SplitMerge-HighK`), and Regimes 0-3 router.

pub mod bandit;
pub mod coreset;
pub mod distance;
pub mod gpu;
pub mod high_k;
pub mod init;
pub mod oracles;
pub mod pam;
pub mod regime0;
pub mod rng;
pub mod router;
pub mod simd;
pub mod snapping;
pub mod trishell;
pub mod types;
pub mod validation;

pub use bandit::{
    bandit_pam, bandit_pam_with_provider, clara, clarans, cv_bandit_swap,
    cv_bandit_swap_with_provider, safe_bandit_swap, safe_bandit_swap_with_provider,
};
pub use coreset::{
    bipartite_pam, bipartite_pam_with_provider, build_boosted_sensitivity_coreset,
    build_boosted_sensitivity_coreset_with_provider,
    build_boosted_sensitivity_coreset_with_provider_certified, build_sensitivity_coreset,
    BipartiteInit,
};
pub use distance::{pairwise_distances, CosinePrep, DistanceProvider, L2GemmContext};
pub use gpu::{DeviceKind, GpuAccelFactory, GpuDistanceAccel};
pub use high_k::{
    escape_local_traps, escape_local_traps_owned_with_gpu, escape_local_traps_with_gpu,
    high_k_medoids, high_k_medoids_owned_with_gpu, high_k_medoids_with_gpu,
};
pub use init::{
    build_init, d1_seeding, d1_seeding_with_voronoi, lab_init, two_stage_importance_dp_seeding,
    two_stage_importance_dp_seeding_with_voronoi, D1SeedingWithState,
};
pub use oracles::{
    dual_bridge_escape_and_bound, dual_bridge_escape_and_bound_with_provider,
    regime2_cv_bandit_a3, run_regime2_pipeline,
};
pub use pam::{
    batched_faster_pam_loop, classic_pam, fast_pam1_unpruned, faster_pam_small, park_jun,
};
pub use regime0::trimed_1medoid;
pub use rng::FastRng;
pub use router::{solve, solve_owned_with_gpu, solve_with_options, solve_with_options_with_gpu};
pub use snapping::{
    batched_1medoid_exact, chebyshev_bnb_1medoid, coordinate_median, snap_clusters_to_medoids,
    snap_clusters_to_medoids_with_provider, weiszfeld_geometric_median,
};
pub use trishell::{trishell_bipartite_pam, trishell_pam_core};
pub use types::{
    AblationConfig, AblationFlags, AssumptionClass, BanditPamOptions, CVBanditOptions,
    ClaraOptions, ClaransOptions, CoreCapabilities, CoresetResult, DiagnosticValue, Diagnostics,
    DualBridgeResult, FastMedoidError, InitStrategy, MedoidDiagnostics, MedoidResult, MethodKind,
    MetricKind, OwnedSolveInput, PrecisionMode, RegimeConfig, SolveInput, SolveResult,
};
pub use validation::{
    validate_dissimilarity_matrix, validate_dissimilarity_matrix_in_place, validate_features_f32,
    validate_features_f64, validate_metric_certification, validate_weights, ValidatedFeatures,
};

/// Core library version matching the workspace Cargo package version.
pub const CORE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Return `true` when the runtime x86/x86_64 CPU supports AVX2 instructions.
pub fn has_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Return `true` when the runtime x86/x86_64 CPU supports FMA instructions.
pub fn has_fma() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Return the number of worker threads configured for the Rayon global pool.
pub fn rayon_threads() -> usize {
    rayon::current_num_threads().max(1)
}

/// Cap the global Rayon thread pool at 8 threads on high-core hybrid CPUs (`>= 16` logical CPUs)
/// to stay on P-cores without E-core straggler or SMT AVX2 contention, or 12 threads when `> 12`,
/// unless `RAYON_NUM_THREADS` is explicitly set by the caller.
pub fn init_default_thread_pool() {
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        if let Ok(avail) = std::thread::available_parallelism() {
            let n_avail = avail.get();
            if n_avail >= 16 {
                let _ = rayon::ThreadPoolBuilder::new()
                    .num_threads(8)
                    .build_global();
            } else if n_avail > 12 {
                let _ = rayon::ThreadPoolBuilder::new()
                    .num_threads(12)
                    .build_global();
            }
        }
    }
}

/// Return the core crate version string.
pub const fn core_version() -> &'static str {
    CORE_VERSION
}

/// Health-check marker for `fastmedoid-core`.
pub const fn core_ping() -> &'static str {
    "fastmedoid_core:ok"
}

/// Query runtime CPU and solver capabilities for `fastmedoid-core`.
pub fn capabilities() -> CoreCapabilities {
    CoreCapabilities {
        version: CORE_VERSION,
        core: true,
        solver: true,
        avx2: has_avx2(),
        fma: has_fma(),
        threads: rayon_threads(),
    }
}

/// Validate that CUDA is available when `device == DeviceKind::Cuda`.
pub fn validate_cuda_availability(
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<(), FastMedoidError> {
    if device == DeviceKind::Cuda && !gpu_factory.is_some_and(|f| f.is_available()) {
        return Err(FastMedoidError::CudaUnavailable(
            "CUDA device requested, but no compatible CUDA device is available".to_string(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_standalone_provider_with_gpu(
    input: SolveInput<'_>,
    metric: MetricKind,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    k_validate: Option<usize>,
    matrix_free_if: impl FnOnce(usize) -> bool,
    precision_mode: PrecisionMode,
    force_f64: bool,
    ram_fraction: f64,
    cuda_crossover_ops: usize,
    gpu_k_hint: usize,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<(DistanceProvider, Vec<f64>, bool), FastMedoidError> {
    build_standalone_provider_inner(
        types::InternalSolveInput::Borrowed(input),
        metric,
        is_metric,
        sample_weight,
        k_validate,
        matrix_free_if,
        precision_mode,
        force_f64,
        ram_fraction,
        cuda_crossover_ops,
        gpu_k_hint,
        device,
        gpu_factory,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_standalone_provider_owned_with_gpu(
    input: OwnedSolveInput,
    metric: MetricKind,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    k_validate: Option<usize>,
    matrix_free_if: impl FnOnce(usize) -> bool,
    precision_mode: PrecisionMode,
    force_f64: bool,
    ram_fraction: f64,
    cuda_crossover_ops: usize,
    gpu_k_hint: usize,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<(DistanceProvider, Vec<f64>, bool), FastMedoidError> {
    build_standalone_provider_inner(
        types::InternalSolveInput::Owned(input),
        metric,
        is_metric,
        sample_weight,
        k_validate,
        matrix_free_if,
        precision_mode,
        force_f64,
        ram_fraction,
        cuda_crossover_ops,
        gpu_k_hint,
        device,
        gpu_factory,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_standalone_provider_inner(
    input: types::InternalSolveInput<'_>,
    metric: MetricKind,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    k_validate: Option<usize>,
    matrix_free_if: impl FnOnce(usize) -> bool,
    precision_mode: PrecisionMode,
    force_f64: bool,
    ram_fraction: f64,
    cuda_crossover_ops: usize,
    gpu_k_hint: usize,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<(DistanceProvider, Vec<f64>, bool), FastMedoidError> {
    validate_cuda_availability(device, gpu_factory)?;

    let (mut provider, w, input_is_f32) = match input {
        types::InternalSolveInput::Borrowed(SolveInput::PrecomputedF64 { data, n }) => {
            if metric != MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "PrecomputedF64 input requires metric='precomputed'".to_string(),
                ));
            }
            let d_mat = validate_dissimilarity_matrix(data, n)?;
            let (cert, ac) =
                validate_metric_certification(metric, is_metric, Some(&d_mat), n, true)?;
            if let Some(k) = k_validate {
                validation::validate_k(k, n)?;
            }
            let w = validate_weights(sample_weight, n)?;
            (
                DistanceProvider::from_precomputed_owned(d_mat, n, cert, ac),
                w,
                false,
            )
        }
        types::InternalSolveInput::Owned(OwnedSolveInput::PrecomputedF64 { mut data, n }) => {
            if metric != MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "PrecomputedF64 input requires metric='precomputed'".to_string(),
                ));
            }
            validate_dissimilarity_matrix_in_place(&mut data, n)?;
            let (cert, ac) =
                validate_metric_certification(metric, is_metric, Some(&data), n, true)?;
            if let Some(k) = k_validate {
                validation::validate_k(k, n)?;
            }
            let w = validate_weights(sample_weight, n)?;
            (
                DistanceProvider::from_precomputed_owned(data, n, cert, ac),
                w,
                false,
            )
        }
        types::InternalSolveInput::Borrowed(SolveInput::FeaturesF64 { data, n, d }) => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f64(data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            if let Some(k) = k_validate {
                validation::validate_k(k, n)?;
            }
            let w = validate_weights(sample_weight, n)?;
            let feat = ValidatedFeatures::F64 {
                data: data.to_vec(),
                n,
                d,
            };
            let provider = DistanceProvider::from_features_owned(
                feat,
                metric,
                cert,
                ac,
                matrix_free_if(n),
                precision_mode,
                force_f64,
                ram_fraction,
            );
            (provider, w, false)
        }
        types::InternalSolveInput::Owned(OwnedSolveInput::FeaturesF64 { data, n, d }) => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f64(&data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            if let Some(k) = k_validate {
                validation::validate_k(k, n)?;
            }
            let w = validate_weights(sample_weight, n)?;
            let feat = ValidatedFeatures::F64 { data, n, d };
            let provider = DistanceProvider::from_features_owned(
                feat,
                metric,
                cert,
                ac,
                matrix_free_if(n),
                precision_mode,
                force_f64,
                ram_fraction,
            );
            (provider, w, false)
        }
        types::InternalSolveInput::Borrowed(SolveInput::FeaturesF32 { data, n, d }) => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f32(data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            if let Some(k) = k_validate {
                validation::validate_k(k, n)?;
            }
            let w = validate_weights(sample_weight, n)?;
            let feat = ValidatedFeatures::F32 {
                data: data.to_vec(),
                n,
                d,
            };
            let provider = DistanceProvider::from_features_owned(
                feat,
                metric,
                cert,
                ac,
                matrix_free_if(n),
                precision_mode,
                force_f64,
                ram_fraction,
            );
            (provider, w, true)
        }
        types::InternalSolveInput::Owned(OwnedSolveInput::FeaturesF32 { data, n, d }) => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f32(&data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            if let Some(k) = k_validate {
                validation::validate_k(k, n)?;
            }
            let w = validate_weights(sample_weight, n)?;
            let feat = ValidatedFeatures::F32 { data, n, d };
            let provider = DistanceProvider::from_features_owned(
                feat,
                metric,
                cert,
                ac,
                matrix_free_if(n),
                precision_mode,
                force_f64,
                ram_fraction,
            );
            (provider, w, true)
        }
    };

    provider.set_gpu_policy(cuda_crossover_ops, device == DeviceKind::Cuda);
    let gpu_eligible = !provider.is_precomputed
        && matches!(
            metric,
            MetricKind::Euclidean | MetricKind::SqEuclidean | MetricKind::Cosine
        );
    if gpu_eligible && device != DeviceKind::Cpu {
        if let Some(factory) = gpu_factory.filter(|f| f.is_available()) {
            let n = provider.n;
            let d = provider.d;
            let wants_gpu = match device {
                DeviceKind::Cuda => n >= 64 && d >= 16,
                DeviceKind::Auto => {
                    precision_mode != PrecisionMode::F64
                        && d >= 64
                        && n > 1024
                        && n.saturating_mul(gpu_k_hint.max(1)).saturating_mul(d)
                            >= cuda_crossover_ops
                }
                DeviceKind::Cpu => false,
            };
            if wants_gpu {
                let cancel_thr = L2GemmContext::cancellation_threshold(
                    d,
                    precision_mode != PrecisionMode::F64,
                );
                if let Some(ctx) = factory.create_context_with_mode(
                    n,
                    d,
                    metric,
                    provider.feature_data(),
                    provider.cosine.as_ref(),
                    cancel_thr,
                    precision_mode,
                ) {
                    provider.set_gpu(Some(ctx));
                }
            }
        }
    }

    Ok((provider, w, input_is_f32))
}

/// Standalone `d1_seeding` helper for direct PyO3 & unit callers.
pub fn d1_seeding_standalone(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    delta: f64,
    n_trials: Option<usize>,
) -> Result<Vec<i64>, FastMedoidError> {
    d1_seeding_standalone_with_gpu(
        input,
        k,
        metric,
        is_metric,
        sample_weight,
        seed,
        delta,
        n_trials,
        PrecisionMode::Auto,
        DeviceKind::Auto,
        None,
    )
}

/// GPU-enabled standalone `d1_seeding` helper.
#[allow(clippy::too_many_arguments)]
pub fn d1_seeding_standalone_with_gpu(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    delta: f64,
    n_trials: Option<usize>,
    precision_mode: PrecisionMode,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<Vec<i64>, FastMedoidError> {
    if !delta.is_finite() || delta <= 0.0 || delta > 1.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "delta must be in (0, 1], got {delta}"
        )));
    }
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        Some(k),
        |n| n > 1024,
        precision_mode,
        true,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k,
        device,
        gpu_factory,
    )?;
    let centers = d1_seeding(&provider, k, &w, &mut rng, is_metric, delta, n_trials);
    Ok(centers.into_iter().map(|v| v as i64).collect())
}

/// GPU-enabled standalone Theorem 13 Path A `two_stage_importance_dp_seeding` helper.
#[allow(clippy::too_many_arguments)]
pub fn two_stage_importance_dp_seeding_standalone_with_gpu(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    delta: f64,
    eps_0: f64,
    n_sub: Option<usize>,
    precision_mode: PrecisionMode,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<Vec<i64>, FastMedoidError> {
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        Some(k),
        |n| n > 1024,
        precision_mode,
        true,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k,
        device,
        gpu_factory,
    )?;
    let centers = two_stage_importance_dp_seeding(
        &provider,
        k,
        &w,
        &mut rng,
        is_metric,
        delta,
        eps_0,
        n_sub,
    )?;
    Ok(centers.into_iter().map(|v| v as i64).collect())
}

/// GPU-enabled standalone `build_init` helper.
#[allow(clippy::too_many_arguments)]
pub fn build_init_standalone_with_gpu(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    is_metric: Option<bool>,
    precision_mode: PrecisionMode,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<Vec<i64>, FastMedoidError> {
    let (provider, w, _) = build_standalone_provider_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        Some(k),
        |n| n > 1024,
        precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
    let centers = build_init(&provider, k, &w);
    Ok(centers.into_iter().map(|v| v as i64).collect())
}

/// GPU-enabled standalone `lab_init` helper.
#[allow(clippy::too_many_arguments)]
pub fn lab_init_standalone_with_gpu(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    is_metric: Option<bool>,
    precision_mode: PrecisionMode,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<Vec<i64>, FastMedoidError> {
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        Some(k),
        |n| n > 1024,
        precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
    let centers = lab_init(&provider, k, &w, &mut rng);
    Ok(centers.into_iter().map(|v| v as i64).collect())
}

/// GPU-enabled `safe_bandit_swap` helper.
#[allow(clippy::too_many_arguments)]
pub fn safe_bandit_swap_with_gpu(
    input: SolveInput<'_>,
    medoids_init: &[usize],
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    opts: &CVBanditOptions,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_with_gpu(
        input,
        metric,
        opts.is_metric,
        sample_weight,
        None,
        |_| true,
        ablation.precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        medoids_init.len().max(64),
        device,
        gpu_factory,
    )?;
    let mut res = safe_bandit_swap_with_provider(&provider, medoids_init, &w, opts, ablation, &mut rng)?;
    if provider.gpu_accel().is_some()
        && !res.regime_used.starts_with("regime0_")
        && !res.diagnostics.iter().any(|(key, _)| key == "cuda_used")
    {
        res.diagnostics
            .push(("cuda_used".to_string(), DiagnosticValue::Bool(true)));
    }
    Ok(res)
}

/// GPU-enabled `cv_bandit_swap` helper.
#[allow(clippy::too_many_arguments)]
pub fn cv_bandit_swap_with_gpu(
    input: SolveInput<'_>,
    medoids_init: &[usize],
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    opts: &CVBanditOptions,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_with_gpu(
        input,
        metric,
        opts.is_metric,
        sample_weight,
        None,
        |_| true,
        ablation.precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        medoids_init.len().max(64),
        device,
        gpu_factory,
    )?;
    let mut res = cv_bandit_swap_with_provider(&provider, medoids_init, &w, opts, ablation, &mut rng)?;
    if provider.gpu_accel().is_some()
        && !res.regime_used.starts_with("regime0_")
        && !res.diagnostics.iter().any(|(key, _)| key == "cuda_used")
    {
        res.diagnostics
            .push(("cuda_used".to_string(), DiagnosticValue::Bool(true)));
    }
    Ok(res)
}

/// GPU-enabled `bandit_pam` helper.
#[allow(clippy::too_many_arguments)]
pub fn bandit_pam_with_gpu(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    opts: &BanditPamOptions,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_with_gpu(
        input,
        metric,
        opts.is_metric,
        sample_weight,
        Some(k),
        |_| true,
        ablation.precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
    let mut res = bandit_pam_with_provider(&provider, k, &w, opts, ablation, &mut rng)?;
    if provider.gpu_accel().is_some()
        && !res.regime_used.starts_with("regime0_")
        && !res.diagnostics.iter().any(|(key, _)| key == "cuda_used")
    {
        res.diagnostics
            .push(("cuda_used".to_string(), DiagnosticValue::Bool(true)));
    }
    Ok(res)
}

/// GPU-enabled `clara` helper.
#[allow(clippy::too_many_arguments)]
pub fn clara_with_gpu(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    opts: &ClaraOptions,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_with_gpu(
        input,
        metric,
        opts.is_metric,
        sample_weight,
        Some(k),
        |_| true,
        ablation.precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
    bandit::clara_with_provider(&provider, k, &w, opts, ablation, &mut rng)
}

/// GPU-enabled `clarans` helper.
#[allow(clippy::too_many_arguments)]
pub fn clarans_with_gpu(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    opts: &ClaransOptions,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_with_gpu(
        input,
        metric,
        opts.is_metric,
        sample_weight,
        Some(k),
        |_| true,
        ablation.precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
    bandit::clarans_with_provider(&provider, k, &w, opts, &mut rng)
}

/// GPU-enabled `build_boosted_sensitivity_coreset` helper.
#[allow(clippy::too_many_arguments)]
pub fn build_boosted_sensitivity_coreset_with_gpu(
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
    certified: bool,
    rng: &mut FastRng,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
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
    if matches!(input, SolveInput::PrecomputedF64 { .. }) {
        return Err(FastMedoidError::InvalidParameter(
            "build_sensitivity_coreset does not support precomputed matrices".to_string(),
        ));
    }
    let (provider, w, _) = build_standalone_provider_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        Some(k),
        |n| n > 1024,
        precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
    build_boosted_sensitivity_coreset_with_provider_certified(
        &provider,
        k,
        &w,
        epsilon,
        delta,
        n_trials,
        coreset_cap,
        is_metric,
        certified,
        rng,
    )
}

/// GPU-enabled `bipartite_pam` helper.
#[allow(clippy::too_many_arguments)]
pub fn bipartite_pam_with_gpu(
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
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    let (provider, _, _) = build_standalone_provider_with_gpu(
        input,
        metric,
        is_metric,
        None,
        Some(k),
        |n| n > 1024,
        ablation.precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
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

/// GPU-enabled `dual_bridge_escape_and_bound` helper.
#[allow(clippy::too_many_arguments)]
pub fn dual_bridge_escape_and_bound_with_gpu(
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
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<DualBridgeResult, FastMedoidError> {
    let (provider, _, _) = build_standalone_provider_with_gpu(
        input,
        metric,
        is_metric,
        None,
        None,
        |n| n > 1024 || matches!(precision_mode, PrecisionMode::F32Uncentered),
        precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        medoids_init.len().max(64),
        device,
        gpu_factory,
    )?;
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

/// GPU-enabled `run_regime2_pipeline` helper.
#[allow(clippy::too_many_arguments)]
pub fn run_regime2_pipeline_with_gpu(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    epsilon: f64,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    config: &RegimeConfig,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    validation::validate_regime_config(config)?;
    let eps = validation::validate_epsilon(epsilon)?;
    let eff_cfg = ablation.to_regime_config(config);
    if !metric.is_feature_metric() || matches!(input, SolveInput::PrecomputedF64 { .. }) {
        return Err(FastMedoidError::InvalidParameter(
            "Regime 2 pipeline supports feature metrics only, not 'precomputed'".to_string(),
        ));
    }
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, input_is_f32) = build_standalone_provider_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        Some(k),
        |n| n > 1024 || matches!(ablation.precision_mode, PrecisionMode::F32Uncentered),
        ablation.precision_mode,
        false,
        eff_cfg.ram_fraction,
        eff_cfg.cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
    let mut res = oracles::run_regime2_pipeline_with_provider(
        &provider,
        input_is_f32,
        k,
        eps,
        is_metric,
        &w,
        &mut rng,
        &eff_cfg,
        ablation,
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

/// GPU-enabled `regime2_cv_bandit_a3` helper.
#[allow(clippy::too_many_arguments)]
pub fn regime2_cv_bandit_a3_with_gpu(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    config: &RegimeConfig,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    validation::validate_regime_config(config)?;
    let eff_cfg = ablation.to_regime_config(config);
    if !metric.is_feature_metric() || matches!(input, SolveInput::PrecomputedF64 { .. }) {
        return Err(FastMedoidError::InvalidParameter(
            "Regime 2 pipeline supports feature metrics only, not 'precomputed'".to_string(),
        ));
    }
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        Some(k),
        |n| n > 1024 || matches!(ablation.precision_mode, PrecisionMode::F32Uncentered),
        ablation.precision_mode,
        false,
        eff_cfg.ram_fraction,
        eff_cfg.cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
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
    if provider.gpu_accel().is_some() {
        res.diagnostics
            .push(("cuda_used".to_string(), DiagnosticValue::Bool(true)));
    }
    Ok(res)
}

/// GPU-enabled `snap_clusters_to_medoids` helper.
#[allow(clippy::too_many_arguments)]
pub fn snap_clusters_to_medoids_with_gpu(
    input: SolveInput<'_>,
    labels: &[usize],
    current_medoids: &[usize],
    metric: MetricKind,
    top_r: usize,
    sample_weight: Option<&[f64]>,
    is_metric: Option<bool>,
    use_linf_bnb: bool,
    precision_mode: PrecisionMode,
    rng: &mut FastRng,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<Vec<i64>, FastMedoidError> {
    let (provider, w, input_is_f32) = build_standalone_provider_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        None,
        |n| n > 1024,
        precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        current_medoids.len().max(64),
        device,
        gpu_factory,
    )?;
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

/// Owned-input variant of `d1_seeding_standalone_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn d1_seeding_standalone_owned_with_gpu(
    input: OwnedSolveInput,
    k: usize,
    metric: MetricKind,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    delta: f64,
    n_trials: Option<usize>,
    precision_mode: PrecisionMode,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<Vec<i64>, FastMedoidError> {
    if !delta.is_finite() || delta <= 0.0 || delta > 1.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "delta must be in (0, 1], got {delta}"
        )));
    }
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_owned_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        Some(k),
        |n| n > 1024,
        precision_mode,
        true,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k,
        device,
        gpu_factory,
    )?;
    let centers = d1_seeding(&provider, k, &w, &mut rng, is_metric, delta, n_trials);
    Ok(centers.into_iter().map(|v| v as i64).collect())
}

/// Owned-input variant of `two_stage_importance_dp_seeding_standalone_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn two_stage_importance_dp_seeding_standalone_owned_with_gpu(
    input: OwnedSolveInput,
    k: usize,
    metric: MetricKind,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    delta: f64,
    eps_0: f64,
    n_sub: Option<usize>,
    precision_mode: PrecisionMode,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<Vec<i64>, FastMedoidError> {
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_owned_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        Some(k),
        |n| n > 1024,
        precision_mode,
        true,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k,
        device,
        gpu_factory,
    )?;
    let centers = two_stage_importance_dp_seeding(
        &provider,
        k,
        &w,
        &mut rng,
        is_metric,
        delta,
        eps_0,
        n_sub,
    )?;
    Ok(centers.into_iter().map(|v| v as i64).collect())
}

/// Owned-input variant of `build_init_standalone_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn build_init_standalone_owned_with_gpu(
    input: OwnedSolveInput,
    k: usize,
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    is_metric: Option<bool>,
    precision_mode: PrecisionMode,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<Vec<i64>, FastMedoidError> {
    let (provider, w, _) = build_standalone_provider_owned_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        Some(k),
        |n| n > 1024,
        precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
    let centers = build_init(&provider, k, &w);
    Ok(centers.into_iter().map(|v| v as i64).collect())
}

/// Owned-input variant of `lab_init_standalone_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn lab_init_standalone_owned_with_gpu(
    input: OwnedSolveInput,
    k: usize,
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    is_metric: Option<bool>,
    precision_mode: PrecisionMode,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<Vec<i64>, FastMedoidError> {
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_owned_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        Some(k),
        |n| n > 1024,
        precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
    let centers = lab_init(&provider, k, &w, &mut rng);
    Ok(centers.into_iter().map(|v| v as i64).collect())
}

/// Owned-input variant of `safe_bandit_swap_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn safe_bandit_swap_owned_with_gpu(
    input: OwnedSolveInput,
    medoids_init: &[usize],
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    opts: &CVBanditOptions,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_owned_with_gpu(
        input,
        metric,
        opts.is_metric,
        sample_weight,
        None,
        |_| true,
        ablation.precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        medoids_init.len().max(64),
        device,
        gpu_factory,
    )?;
    let mut res =
        safe_bandit_swap_with_provider(&provider, medoids_init, &w, opts, ablation, &mut rng)?;
    if provider.gpu_accel().is_some()
        && !res.regime_used.starts_with("regime0_")
        && !res.diagnostics.iter().any(|(key, _)| key == "cuda_used")
    {
        res.diagnostics
            .push(("cuda_used".to_string(), DiagnosticValue::Bool(true)));
    }
    Ok(res)
}

/// Owned-input variant of `cv_bandit_swap_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn cv_bandit_swap_owned_with_gpu(
    input: OwnedSolveInput,
    medoids_init: &[usize],
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    opts: &CVBanditOptions,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_owned_with_gpu(
        input,
        metric,
        opts.is_metric,
        sample_weight,
        None,
        |_| true,
        ablation.precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        medoids_init.len().max(64),
        device,
        gpu_factory,
    )?;
    let mut res =
        cv_bandit_swap_with_provider(&provider, medoids_init, &w, opts, ablation, &mut rng)?;
    if provider.gpu_accel().is_some()
        && !res.regime_used.starts_with("regime0_")
        && !res.diagnostics.iter().any(|(key, _)| key == "cuda_used")
    {
        res.diagnostics
            .push(("cuda_used".to_string(), DiagnosticValue::Bool(true)));
    }
    Ok(res)
}

/// Owned-input variant of `bandit_pam_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn bandit_pam_owned_with_gpu(
    input: OwnedSolveInput,
    k: usize,
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    opts: &BanditPamOptions,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_owned_with_gpu(
        input,
        metric,
        opts.is_metric,
        sample_weight,
        Some(k),
        |_| true,
        ablation.precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
    let mut res = bandit_pam_with_provider(&provider, k, &w, opts, ablation, &mut rng)?;
    if provider.gpu_accel().is_some()
        && !res.regime_used.starts_with("regime0_")
        && !res.diagnostics.iter().any(|(key, _)| key == "cuda_used")
    {
        res.diagnostics
            .push(("cuda_used".to_string(), DiagnosticValue::Bool(true)));
    }
    Ok(res)
}

/// Owned-input variant of `clara_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn clara_owned_with_gpu(
    input: OwnedSolveInput,
    k: usize,
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    opts: &ClaraOptions,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_owned_with_gpu(
        input,
        metric,
        opts.is_metric,
        sample_weight,
        Some(k),
        |_| true,
        ablation.precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
    bandit::clara_with_provider(&provider, k, &w, opts, ablation, &mut rng)
}

/// Owned-input variant of `clarans_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn clarans_owned_with_gpu(
    input: OwnedSolveInput,
    k: usize,
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    opts: &ClaransOptions,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_owned_with_gpu(
        input,
        metric,
        opts.is_metric,
        sample_weight,
        Some(k),
        |_| true,
        ablation.precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
    bandit::clarans_with_provider(&provider, k, &w, opts, &mut rng)
}

/// Owned-input variant of `build_boosted_sensitivity_coreset_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn build_boosted_sensitivity_coreset_owned_with_gpu(
    input: OwnedSolveInput,
    k: usize,
    metric: MetricKind,
    epsilon: f64,
    delta: f64,
    n_trials: Option<usize>,
    coreset_cap: usize,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    precision_mode: PrecisionMode,
    certified: bool,
    rng: &mut FastRng,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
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
    if matches!(input, OwnedSolveInput::PrecomputedF64 { .. }) {
        return Err(FastMedoidError::InvalidParameter(
            "build_sensitivity_coreset does not support precomputed matrices".to_string(),
        ));
    }
    let (provider, w, _) = build_standalone_provider_owned_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        Some(k),
        |n| n > 1024,
        precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
    build_boosted_sensitivity_coreset_with_provider_certified(
        &provider,
        k,
        &w,
        epsilon,
        delta,
        n_trials,
        coreset_cap,
        is_metric,
        certified,
        rng,
    )
}

/// Owned-input variant of `bipartite_pam_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn bipartite_pam_owned_with_gpu(
    input: OwnedSolveInput,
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
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    let (provider, _, _) = build_standalone_provider_owned_with_gpu(
        input,
        metric,
        is_metric,
        None,
        Some(k),
        |n| n > 1024,
        ablation.precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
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

/// Owned-input variant of `dual_bridge_escape_and_bound_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn dual_bridge_escape_and_bound_owned_with_gpu(
    input: OwnedSolveInput,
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
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<DualBridgeResult, FastMedoidError> {
    let (provider, _, _) = build_standalone_provider_owned_with_gpu(
        input,
        metric,
        is_metric,
        None,
        None,
        |n| n > 1024 || matches!(precision_mode, PrecisionMode::F32Uncentered),
        precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        medoids_init.len().max(64),
        device,
        gpu_factory,
    )?;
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

/// Owned-input variant of `run_regime2_pipeline_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn run_regime2_pipeline_owned_with_gpu(
    input: OwnedSolveInput,
    k: usize,
    metric: MetricKind,
    epsilon: f64,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    config: &RegimeConfig,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    validation::validate_regime_config(config)?;
    let eps = validation::validate_epsilon(epsilon)?;
    let eff_cfg = ablation.to_regime_config(config);
    if !metric.is_feature_metric() || matches!(input, OwnedSolveInput::PrecomputedF64 { .. }) {
        return Err(FastMedoidError::InvalidParameter(
            "Regime 2 pipeline supports feature metrics only, not 'precomputed'".to_string(),
        ));
    }
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, input_is_f32) = build_standalone_provider_owned_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        Some(k),
        |n| n > 1024 || matches!(ablation.precision_mode, PrecisionMode::F32Uncentered),
        ablation.precision_mode,
        false,
        eff_cfg.ram_fraction,
        eff_cfg.cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
    let mut res = oracles::run_regime2_pipeline_with_provider(
        &provider,
        input_is_f32,
        k,
        eps,
        is_metric,
        &w,
        &mut rng,
        &eff_cfg,
        ablation,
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

/// Owned-input variant of `regime2_cv_bandit_a3_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn regime2_cv_bandit_a3_owned_with_gpu(
    input: OwnedSolveInput,
    k: usize,
    metric: MetricKind,
    is_metric: Option<bool>,
    sample_weight: Option<&[f64]>,
    seed: Option<u64>,
    config: &RegimeConfig,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    validation::validate_regime_config(config)?;
    let eff_cfg = ablation.to_regime_config(config);
    if !metric.is_feature_metric() || matches!(input, OwnedSolveInput::PrecomputedF64 { .. }) {
        return Err(FastMedoidError::InvalidParameter(
            "Regime 2 pipeline supports feature metrics only, not 'precomputed'".to_string(),
        ));
    }
    let mut rng = FastRng::from_optional_seed(seed);
    let (provider, w, _) = build_standalone_provider_owned_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        Some(k),
        |n| n > 1024 || matches!(ablation.precision_mode, PrecisionMode::F32Uncentered),
        ablation.precision_mode,
        false,
        eff_cfg.ram_fraction,
        eff_cfg.cuda_crossover_ops,
        k.max(64),
        device,
        gpu_factory,
    )?;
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
    if provider.gpu_accel().is_some() {
        res.diagnostics
            .push(("cuda_used".to_string(), DiagnosticValue::Bool(true)));
    }
    Ok(res)
}

/// Owned-input variant of `snap_clusters_to_medoids_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn snap_clusters_to_medoids_owned_with_gpu(
    input: OwnedSolveInput,
    labels: &[usize],
    current_medoids: &[usize],
    metric: MetricKind,
    top_r: usize,
    sample_weight: Option<&[f64]>,
    is_metric: Option<bool>,
    use_linf_bnb: bool,
    precision_mode: PrecisionMode,
    rng: &mut FastRng,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<Vec<i64>, FastMedoidError> {
    let (provider, w, input_is_f32) = build_standalone_provider_owned_with_gpu(
        input,
        metric,
        is_metric,
        sample_weight,
        None,
        |n| n > 1024,
        precision_mode,
        false,
        0.4,
        RegimeConfig::default().cuda_crossover_ops,
        current_medoids.len().max(64),
        device,
        gpu_factory,
    )?;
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

/// Standalone validated `coordinate_median` entrypoint.
pub fn coordinate_median_standalone(
    input: SolveInput<'_>,
    sample_weight: Option<&[f64]>,
) -> Result<Vec<f64>, FastMedoidError> {
    match input {
        SolveInput::PrecomputedF64 { .. } => Err(FastMedoidError::InvalidParameter(
            "coordinate_median requires feature matrix X, not precomputed".to_string(),
        )),
        SolveInput::FeaturesF64 { data, n, d } => {
            validate_features_f64(data, n, d)?;
            let w = validate_weights(sample_weight, n)?;
            Ok(coordinate_median(data, n, d, &w))
        }
        SolveInput::FeaturesF32 { data, n, d } => {
            validate_features_f32(data, n, d)?;
            let w = validate_weights(sample_weight, n)?;
            let x64: Vec<f64> = data.iter().map(|&v| v as f64).collect();
            Ok(coordinate_median(&x64, n, d, &w))
        }
    }
}

/// Standalone validated `weiszfeld_geometric_median` entrypoint.
pub fn weiszfeld_geometric_median_standalone(
    input: SolveInput<'_>,
    sample_weight: Option<&[f64]>,
    tol: f64,
    max_iter: usize,
) -> Result<Vec<f64>, FastMedoidError> {
    if !tol.is_finite() || tol <= 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "tol must be positive and finite, got {tol}"
        )));
    }
    if max_iter == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "max_iter must be >= 1, got 0".to_string(),
        ));
    }
    match input {
        SolveInput::PrecomputedF64 { .. } => Err(FastMedoidError::InvalidParameter(
            "weiszfeld_geometric_median requires feature matrix X, not precomputed".to_string(),
        )),
        SolveInput::FeaturesF64 { data, n, d } => {
            validate_features_f64(data, n, d)?;
            let w = validate_weights(sample_weight, n)?;
            Ok(weiszfeld_geometric_median(data, n, d, &w, tol, max_iter))
        }
        SolveInput::FeaturesF32 { data, n, d } => {
            validate_features_f32(data, n, d)?;
            let w = validate_weights(sample_weight, n)?;
            let x64: Vec<f64> = data.iter().map(|&v| v as f64).collect();
            Ok(weiszfeld_geometric_median(&x64, n, d, &w, tol, max_iter))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_blobs(n: usize, k: usize, d: usize, sep: f64, seed: u64) -> Vec<f64> {
        let mut rng = FastRng::from_seed(seed);
        let mut centers = vec![0.0f64; k * d];
        for i in 0..k {
            for u in 0..d {
                // deterministic spread
                centers[i * d + u] = ((i as f64) * 1.7 + (rng.next_f64() - 0.5)) * sep;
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
                let val = dists[o * n + (m as usize)];
                if val < best {
                    best = val;
                }
            }
            td += w[o] * best;
        }
        td
    }

    #[test]
    fn metric_parsing_and_axioms() {
        assert_eq!(MetricKind::parse("euclidean"), Ok(MetricKind::Euclidean));
        assert_eq!(MetricKind::parse("sqeuclidean"), Ok(MetricKind::SqEuclidean));
        assert_eq!(MetricKind::parse("manhattan"), Ok(MetricKind::Manhattan));
        assert_eq!(MetricKind::parse("cosine"), Ok(MetricKind::Cosine));
        assert_eq!(MetricKind::parse("chebyshev"), Ok(MetricKind::Chebyshev));
        assert_eq!(MetricKind::parse("precomputed"), Ok(MetricKind::Precomputed));
        assert!(MetricKind::parse("hamming").is_err());

        assert!(MetricKind::Euclidean.is_strict_metric());
        assert!(MetricKind::Manhattan.is_strict_metric());
        assert!(MetricKind::Chebyshev.is_strict_metric());
        assert!(!MetricKind::SqEuclidean.is_strict_metric());
        assert!(!MetricKind::Cosine.is_strict_metric());
        assert!(!MetricKind::Precomputed.is_strict_metric());
    }

    #[test]
    fn capabilities_and_ping_are_consistent() {
        assert_eq!(core_ping(), "fastmedoid_core:ok");
        assert_eq!(core_version(), "0.1.0");
        let caps = capabilities();
        assert!(caps.core);
        assert!(caps.solver);
        assert!(caps.threads >= 1);
        assert_eq!(caps.avx2, has_avx2());
        assert_eq!(caps.fma, has_fma());
    }

    #[test]
    fn validation_contracts_and_assumption_classes() {
        let x = make_blobs(10, 2, 4, 5.0, 1);
        assert!(validate_metric_certification(MetricKind::SqEuclidean, Some(true), None, 10, false).is_err());
        assert!(validate_metric_certification(MetricKind::Cosine, Some(true), None, 10, false).is_err());

        // Bad triangle precomputed
        let d_bad = vec![0.0, 1.0, 10.0, 1.0, 0.0, 1.0, 10.0, 1.0, 0.0];
        assert!(validate_metric_certification(MetricKind::Precomputed, Some(true), Some(&d_bad), 3, true).is_err());
        assert_eq!(
            validate_metric_certification(MetricKind::Precomputed, None, Some(&d_bad), 3, true).unwrap(),
            (false, AssumptionClass::A3)
        );
        assert_eq!(
            validate_metric_certification(MetricKind::Euclidean, Some(false), None, 10, false).unwrap(),
            (false, AssumptionClass::A3)
        );

        // Precomputed + coreset rejected
        assert!(matches!(
            solve(
                SolveInput::PrecomputedF64 { data: &d_bad, n: 3 },
                2,
                MetricKind::Precomputed,
                MethodKind::Coreset,
                0.05,
                None,
                None,
                Some(0),
                &RegimeConfig::default(),
                &AblationConfig::default(),
            ),
            Err(FastMedoidError::InvalidParameter(_))
        ));

        // FeaturesF64 / FeaturesF32 + MetricKind::Precomputed rejected (no unreachable! panic)
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        for inp in [
            SolveInput::FeaturesF64 { data: &x, n: 10, d: 4 },
            SolveInput::FeaturesF32 { data: &x32, n: 10, d: 4 },
        ] {
            assert!(matches!(
                solve_with_options(
                    inp,
                    2,
                    MetricKind::Precomputed,
                    MethodKind::Auto,
                    0.05,
                    None,
                    None,
                    Some(0),
                    &RegimeConfig::default(),
                    &AblationConfig::default(),
                    InitStrategy::Auto,
                    None,
                ),
                Err(FastMedoidError::InvalidParameter(_))
            ));
            assert!(matches!(
                d1_seeding_standalone(inp, 2, MetricKind::Precomputed, None, None, Some(0), 0.05, None),
                Err(FastMedoidError::InvalidParameter(_))
            ));
        }

        // pairwise_distances rejects NaN / Inf in x_a and x_b
        let mut x_nan = x.clone();
        x_nan[3] = f64::NAN;
        assert!(matches!(
            pairwise_distances(&x_nan, 10, None, 4, MetricKind::Euclidean, PrecisionMode::F64, false),
            Err(FastMedoidError::InvalidParameter(_))
        ));
        let mut x_inf = x.clone();
        x_inf[2] = f64::INFINITY;
        assert!(matches!(
            pairwise_distances(&x, 10, Some((&x_inf, 10)), 4, MetricKind::Euclidean, PrecisionMode::F64, false),
            Err(FastMedoidError::InvalidParameter(_))
        ));

        // Zero weights rejected
        let w_zero = vec![0.0; 10];
        assert!(matches!(
            solve(
                SolveInput::FeaturesF64 { data: &x, n: 10, d: 4 },
                2,
                MetricKind::Euclidean,
                MethodKind::Auto,
                0.05,
                None,
                Some(&w_zero),
                Some(0),
                &RegimeConfig::default(),
                &AblationConfig::default(),
            ),
            Err(FastMedoidError::InvalidParameter(_))
        ));
    }

    #[test]
    fn cosine_zero_norm_and_f32_centered_dc_offset_repair() {
        // Zero-norm + subnormal + near-collinear cosine
        let x_cos = vec![
            0.0, 0.0, 0.0,
            1e-16, -1e-16, 0.0,
            1.0, 0.0, 0.0,
            1.0, 1e-5, 0.0,
            0.0, 1.0, 0.0,
        ];
        let d_cos = pairwise_distances(&x_cos, 5, None, 3, MetricKind::Cosine, PrecisionMode::F64, false).unwrap();
        assert_eq!(d_cos[0 * 5 + 1], 0.0); // both zero -> 0.0
        assert_eq!(d_cos[0 * 5 + 2], 1.0); // zero vs unit -> 1.0
        assert_eq!(d_cos[2 * 5 + 4], 1.0); // orthogonal -> 1.0
        assert!(d_cos[2 * 5 + 3] < 1e-9);  // near-collinear -> ~5e-11

        // 1e5 DC offset with f32_centered Higham cancellation + f64 repair
        let n = 40usize;
        let d = 16usize;
        let mut x_dc = make_blobs(n, 4, d, 0.5, 77);
        for v in &mut x_dc {
            *v += 1e5;
        }
        let d_ref = pairwise_distances(&x_dc, n, None, d, MetricKind::Euclidean, PrecisionMode::F64, false).unwrap();
        let d_f32c = pairwise_distances(&x_dc, n, None, d, MetricKind::Euclidean, PrecisionMode::F32Centered, false).unwrap();
        for i in 0..(n * n) {
            assert!((d_ref[i] - d_f32c[i]).abs() <= 1e-4 * d_ref[i].max(1.0));
        }
    }

    #[test]
    fn regime0_and_duplicates_and_all_6_metrics() {
        let n = 60usize;
        let d = 6usize;
        let x = make_blobs(n, 4, d, 6.0, 42);
        let cfg = RegimeConfig::default();
        let abl = AblationConfig::default();

        // Deduplication u <= k -> regime0_duplicates (even when n > regime1_max_n)
        let mut x_dup = Vec::with_capacity(n * d);
        for i in 0..n {
            let src = i % 3;
            x_dup.extend_from_slice(&x[src * d..(src + 1) * d]);
        }
        // Negative zero normalization check
        x_dup[0] = -0.0;
        let res_dup = solve(
            SolveInput::FeaturesF64 { data: &x_dup, n, d },
            4,
            MetricKind::Euclidean,
            MethodKind::Auto,
            0.05,
            None,
            None,
            Some(0),
            &cfg,
            &abl,
        )
        .unwrap();
        assert_eq!(res_dup.regime_used, "regime0_duplicates");
        assert_eq!(res_dup.total_deviation, 0.0);
        assert_eq!(res_dup.medoid_indices.len(), 4);

        // k in {1, n-1, n}
        for k_edge in [1, n - 1, n] {
            let res = solve(
                SolveInput::FeaturesF64 { data: &x, n, d },
                k_edge,
                MetricKind::Euclidean,
                MethodKind::Auto,
                0.05,
                None,
                None,
                Some(12),
                &cfg,
                &abl,
            )
            .unwrap();
            assert!(res.regime_used.starts_with("regime0_"));
            let td_check = eval_td_exact(&x, n, d, &res.medoid_indices, MetricKind::Euclidean, &vec![1.0; n]);
            assert!((res.total_deviation - td_check).abs() <= 1e-9);
        }

        // All 6 metrics on k=4
        for metric in [
            MetricKind::Euclidean,
            MetricKind::SqEuclidean,
            MetricKind::Manhattan,
            MetricKind::Cosine,
            MetricKind::Chebyshev,
        ] {
            let res = solve(
                SolveInput::FeaturesF64 { data: &x, n, d },
                4,
                metric,
                MethodKind::Auto,
                0.05,
                None,
                None,
                Some(7),
                &cfg,
                &abl,
            )
            .unwrap();
            let td_check = eval_td_exact(&x, n, d, &res.medoid_indices, metric, &vec![1.0; n]);
            assert!((res.total_deviation - td_check).abs() <= 1e-9 * td_check.max(1.0));
        }

        // Precomputed
        let d_mat = pairwise_distances(&x, n, None, d, MetricKind::Euclidean, PrecisionMode::F64, false).unwrap();
        let res_pre = solve(
            SolveInput::PrecomputedF64 { data: &d_mat, n },
            4,
            MetricKind::Precomputed,
            MethodKind::Auto,
            0.05,
            Some(true),
            None,
            Some(7),
            &cfg,
            &abl,
        )
        .unwrap();
        assert_eq!(res_pre.medoid_indices.len(), 4);
    }

    #[test]
    fn trishell_mode_b_bit_exact_fast_pam1_parity_all_metrics_and_mode_a() {
        let n = 180usize;
        let d = 8usize;
        let k = 5usize;
        let x = make_blobs(n, k, d, 5.0, 2026);
        let mut w = vec![1.0f64; n];
        for i in (0..n).step_by(5) {
            w[i] = 0.0; // test zero-weight points
        }
        w[1] = 3.5;

        let init = vec![0usize, 15, 42, 99, 140];
        let cfg = RegimeConfig::default();

        for metric in [
            MetricKind::Euclidean,
            MetricKind::SqEuclidean,
            MetricKind::Manhattan,
            MetricKind::Cosine,
            MetricKind::Chebyshev,
        ] {
            let mut abl_unpruned = AblationConfig::default();
            abl_unpruned.use_trishell = false;
            let res_fp1 = solve_with_options(
                SolveInput::FeaturesF64 { data: &x, n, d },
                k,
                metric,
                MethodKind::FastPam1,
                0.05,
                None,
                Some(&w),
                Some(9),
                &cfg,
                &abl_unpruned,
                InitStrategy::Explicit(&init),
                None,
            )
            .unwrap();
            assert_eq!(res_fp1.regime_used, "regime1_fast_pam1");

            let mut abl_ts = AblationConfig::default();
            abl_ts.trishell_eager_fallback = false;
            let res_ts = solve_with_options(
                SolveInput::FeaturesF64 { data: &x, n, d },
                k,
                metric,
                MethodKind::FastPam1,
                0.05,
                None,
                Some(&w),
                Some(9),
                &cfg,
                &abl_ts,
                InitStrategy::Explicit(&init),
                Some(false),
            )
            .unwrap();
            assert_eq!(res_ts.regime_used, "regime1_trishell_fast_pam1");
            assert_eq!(res_ts.medoid_indices, res_fp1.medoid_indices);
            assert_eq!(res_ts.labels, res_fp1.labels);
            assert_eq!(res_ts.n_iter, res_fp1.n_iter);
            assert!((res_ts.total_deviation - res_fp1.total_deviation).abs() <= 1e-12);

            // Mode A eager
            let mut abl_mode_a = AblationConfig::default();
            abl_mode_a.trishell_eager_fallback = true;
            let res_a = solve_with_options(
                SolveInput::FeaturesF64 { data: &x, n, d },
                k,
                metric,
                MethodKind::Trishell,
                0.05,
                None,
                Some(&w),
                Some(9),
                &cfg,
                &abl_mode_a,
                InitStrategy::Explicit(&init),
                Some(true),
            )
            .unwrap();
            assert!(res_a.regime_used.contains("trishell"));
            assert!(res_a.total_deviation <= res_fp1.total_deviation + 1e-6);
        }
    }

    #[test]
    fn pam_variants_classic_faster_park_jun_and_a3_opt_out() {
        let n = 80usize;
        let d = 5usize;
        let k = 4usize;
        let x = make_blobs(n, k, d, 4.0, 99);
        let cfg = RegimeConfig::default();
        let abl = AblationConfig::default();

        let r_classic = solve(
            SolveInput::FeaturesF64 { data: &x, n, d },
            k,
            MetricKind::Euclidean,
            MethodKind::ClassicPam,
            0.05,
            None,
            None,
            Some(1),
            &cfg,
            &abl,
        )
        .unwrap();
        assert_eq!(r_classic.regime_used, "regime1_classic_pam");

        let r_pj = solve(
            SolveInput::FeaturesF64 { data: &x, n, d },
            k,
            MetricKind::Euclidean,
            MethodKind::ParkJun,
            0.05,
            None,
            None,
            Some(1),
            &cfg,
            &abl,
        )
        .unwrap();
        assert_eq!(r_pj.regime_used, "baseline_park_jun");

        // A3 explicit opt-out must NEVER use trishell
        let r_a3 = solve(
            SolveInput::FeaturesF64 { data: &x, n, d },
            k,
            MetricKind::Euclidean,
            MethodKind::FastPam1,
            0.05,
            Some(false),
            None,
            Some(1),
            &cfg,
            &abl,
        )
        .unwrap();
        assert_eq!(r_a3.regime_used, "regime1_fast_pam1");
        assert!((r_a3.total_deviation - r_classic.total_deviation).abs() <= 1e-9);
    }
}
