// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Core configuration, assumption classes, and result types for `fastmedoid-core`.

use thiserror::Error;

/// Supported dissimilarity metrics in FastMedoid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetricKind {
    Euclidean,
    SqEuclidean,
    Manhattan,
    Cosine,
    Chebyshev,
    Precomputed,
}

impl MetricKind {
    /// Parse a canonical metric name string into a `MetricKind`.
    pub fn parse(name: &str) -> Result<Self, FastMedoidError> {
        match name {
            "euclidean" => Ok(Self::Euclidean),
            "sqeuclidean" => Ok(Self::SqEuclidean),
            "manhattan" => Ok(Self::Manhattan),
            "cosine" => Ok(Self::Cosine),
            "chebyshev" => Ok(Self::Chebyshev),
            "precomputed" => Ok(Self::Precomputed),
            _ => Err(FastMedoidError::UnknownMetric(name.to_string())),
        }
    }

    /// Return the canonical string identifier for this metric.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Euclidean => "euclidean",
            Self::SqEuclidean => "sqeuclidean",
            Self::Manhattan => "manhattan",
            Self::Cosine => "cosine",
            Self::Chebyshev => "chebyshev",
            Self::Precomputed => "precomputed",
        }
    }

    /// Return `true` iff this dissimilarity satisfies metric axioms (M1)-(M4) by definition.
    pub const fn is_strict_metric(self) -> bool {
        matches!(self, Self::Euclidean | Self::Manhattan | Self::Chebyshev)
    }

    /// Return `true` iff this is a feature-space metric (not `precomputed`).
    pub const fn is_feature_metric(self) -> bool {
        !matches!(self, Self::Precomputed)
    }
}

/// Mathematical assumption class governing triangle-inequality pruning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AssumptionClass {
    /// (A1) Strict metric (`p = 1` triangle inequality holds).
    A1,
    /// (A2) Lifted pseudometric (`p = 2` square-root / half-chord lift holds).
    A2,
    /// (A3) Arbitrary non-negative dissimilarity (NO triangle pruning permitted).
    A3,
}

/// Floating-point precision & GEMM centering mode for feature distance evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrecisionMode {
    Auto,
    F64,
    F32Centered,
    F32Uncentered,
}

impl Default for PrecisionMode {
    fn default() -> Self {
        Self::Auto
    }
}

impl PrecisionMode {
    pub fn parse(name: &str) -> Result<Self, FastMedoidError> {
        match name {
            "auto" => Ok(Self::Auto),
            "f64" => Ok(Self::F64),
            "f32_centered" | "f32_guarded" => Ok(Self::F32Centered),
            "f32_uncentered" => Ok(Self::F32Uncentered),
            _ => Err(FastMedoidError::InvalidParameter(format!(
                "unknown precision_mode '{name}'; expected one of auto, f64, f32_centered, f32_guarded, f32_uncentered"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::F64 => "f64",
            Self::F32Centered => "f32_centered",
            Self::F32Uncentered => "f32_uncentered",
        }
    }

    /// Return `true` iff unpruned feature GEMM paths may use Higham-repaired `f32` GEMM.
    /// Pruned / strict paths must pass `force_f64 = true` or use explicit `_f64` methods.
    pub const fn allows_f32_gemm(self, d: usize, input_is_f32: bool, force_f64: bool) -> bool {
        if force_f64 {
            return false;
        }
        match self {
            Self::F64 => false,
            Self::F32Centered | Self::F32Uncentered => true,
            Self::Auto => d >= 64 || (input_is_f32 && d > 8),
        }
    }
}

/// Solver method selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MethodKind {
    Auto,
    Exact,
    FasterPam,
    BatchedFasterPam,
    FastPam1,
    ClassicPam,
    Coreset,
    HighK,
    Bandit,
    SafeBandit,
    Trishell,
    ParkJun,
}

impl MethodKind {
    pub fn parse(name: &str) -> Result<Self, FastMedoidError> {
        match name {
            "auto" => Ok(Self::Auto),
            "exact" => Ok(Self::Exact),
            "faster_pam" => Ok(Self::FasterPam),
            "batched_faster_pam" => Ok(Self::BatchedFasterPam),
            "fast_pam1" => Ok(Self::FastPam1),
            "classic_pam" | "pam" => Ok(Self::ClassicPam),
            "coreset" => Ok(Self::Coreset),
            "high_k" | "high-k" => Ok(Self::HighK),
            "bandit" => Ok(Self::Bandit),
            "safe_bandit" => Ok(Self::SafeBandit),
            "trishell" | "trishell_fast_pam1" => Ok(Self::Trishell),
            "park_jun" => Ok(Self::ParkJun),
            _ => Err(FastMedoidError::InvalidParameter(format!(
                "unknown method '{name}'"
            ))),
        }
    }
}

/// Errors returned by `fastmedoid-core`.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum FastMedoidError {
    #[error("unknown metric '{0}'")]
    UnknownMetric(String),
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
    #[error("CUDA error: {0}")]
    CudaUnavailable(String),
    #[error("not yet implemented: {0}")]
    NotImplemented(String),
}

/// Runtime CPU & engine capability summary for `fastmedoid-core`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoreCapabilities {
    pub version: &'static str,
    pub core: bool,
    pub solver: bool,
    pub avx2: bool,
    pub fma: bool,
    pub threads: usize,
}

/// 33-field routing and solver hyperparameter configuration matching `fast_kmedoids.types.RegimeConfig`.
#[derive(Debug, Clone, PartialEq)]
pub struct RegimeConfig {
    pub regime1_max_n: usize,
    pub ram_fraction: f64,
    pub high_k_threshold: usize,
    pub coreset_cap: usize,
    pub batch_size: usize,
    pub tol: f64,
    pub max_iter: usize,
    pub top_r: usize,
    pub knn_k: usize,
    pub tie_budget: usize,
    pub cuda_crossover_ops: usize,
    pub cuda_resident_ops: usize,
    pub cpu_tile_rows: usize,
    pub cpu_tile_cols: usize,
    pub cuda_tile_rows: usize,
    pub cuda_tile_cols: usize,
    pub high_k_min_n: usize,
    pub use_trishell: bool,
    pub trishell_min_n: usize,
    pub use_dual_bridge: bool,
    pub use_cv_bandit: bool,
    pub coreset_delta: f64,
    pub dual_bridge_max_m: usize,
    pub dual_bridge_max_iter: usize,
    pub dual_bridge_full_x_max_ops: usize,
    pub bipartite_full_x_max_ops: usize,
    pub small_cluster_batch_threshold: usize,
    pub eb_tol: f64,
    pub bandit_delta: f64,
    pub bandit_max_iters: usize,
    pub bandit_top_q: usize,
    pub regime1_high_d_threshold: usize,
    pub regime1_high_d_max_n: usize,
    pub certified: bool,
}

impl Default for RegimeConfig {
    fn default() -> Self {
        Self {
            regime1_max_n: 25_000,
            ram_fraction: 0.4,
            high_k_threshold: 250,
            coreset_cap: 10_000,
            batch_size: 64,
            tol: 1e-9,
            max_iter: 100,
            top_r: 8,
            knn_k: 32,
            tie_budget: 500,
            cuda_crossover_ops: 4_000_000,
            cuda_resident_ops: 2_000_000,
            cpu_tile_rows: 2048,
            cpu_tile_cols: 256,
            cuda_tile_rows: 4096,
            cuda_tile_cols: 512,
            high_k_min_n: 500,
            use_trishell: true,
            trishell_min_n: 10_000,
            use_dual_bridge: true,
            use_cv_bandit: true,
            coreset_delta: 0.05,
            dual_bridge_max_m: 1024,
            dual_bridge_max_iter: 40,
            dual_bridge_full_x_max_ops: 40_000_000,
            bipartite_full_x_max_ops: 10_000_000,
            small_cluster_batch_threshold: 512,
            eb_tol: 0.0,
            bandit_delta: 1e-3,
            bandit_max_iters: 3,
            bandit_top_q: 64,
            regime1_high_d_threshold: 32,
            regime1_high_d_max_n: 10_000,
            certified: false,
        }
    }
}

/// Mechanism toggle flags matching `fastmedoid.ablations.AblationConfig`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AblationConfig {
    pub use_trishell: bool,
    pub trishell_eager_fallback: bool,
    pub use_trishell_anchor_net: bool,
    pub use_p2_cosine_lift: bool,
    pub use_cv_bandit: bool,
    pub use_cv_t0_prune: bool,
    pub use_cv_control_variate: bool,
    pub use_d2_ht_sampling: bool,
    pub use_adaptive_continuation: bool,
    pub use_dual_bridge: bool,
    pub use_bipartite_pam: bool,
    pub use_boosted_seeding: bool,
    pub use_snapping: bool,
    pub snap_top_r: Option<usize>,
    pub use_linf_bnb: bool,
    pub use_high_k_regime: bool,
    pub use_high_k_knn_swap: bool,
    pub use_high_k_teleport: bool,
    pub use_trap_escape: bool,
    pub precision_mode: PrecisionMode,
}

impl Default for AblationConfig {
    fn default() -> Self {
        Self {
            use_trishell: true,
            trishell_eager_fallback: true,
            use_trishell_anchor_net: true,
            use_p2_cosine_lift: true,
            use_cv_bandit: true,
            use_cv_t0_prune: true,
            use_cv_control_variate: true,
            use_d2_ht_sampling: true,
            use_adaptive_continuation: true,
            use_dual_bridge: true,
            use_bipartite_pam: true,
            use_boosted_seeding: true,
            use_snapping: true,
            snap_top_r: None,
            use_linf_bnb: true,
            use_high_k_regime: true,
            use_high_k_knn_swap: true,
            use_high_k_teleport: true,
            use_trap_escape: true,
            precision_mode: PrecisionMode::Auto,
        }
    }
}

impl AblationConfig {
    /// Apply ablation toggles to a base `RegimeConfig`, matching Python `AblationConfig.to_regime_config`.
    pub fn to_regime_config(&self, base: &RegimeConfig) -> RegimeConfig {
        let mut out = base.clone();
        out.use_trishell = base.use_trishell && self.use_trishell;
        out.use_dual_bridge = base.use_dual_bridge && self.use_dual_bridge;
        out.use_cv_bandit = base.use_cv_bandit && self.use_cv_bandit;
        if !self.use_bipartite_pam {
            out.bipartite_full_x_max_ops = 0;
        }
        if let Some(r) = self.snap_top_r {
            out.top_r = r.max(1);
        }
        if !self.use_high_k_regime {
            out.high_k_min_n = base.high_k_min_n.max(1_000_000_000_000);
        }
        out
    }
}

/// Borrowed input matrix view passed to `fastmedoid-core`.
#[derive(Debug, Clone, Copy)]
pub enum SolveInput<'a> {
    FeaturesF64 {
        data: &'a [f64],
        n: usize,
        d: usize,
    },
    FeaturesF32 {
        data: &'a [f32],
        n: usize,
        d: usize,
    },
    PrecomputedF64 {
        data: &'a [f64],
        n: usize,
    },
}

/// Owned input matrix passed to `fastmedoid-core` to avoid duplicate feature allocations.
#[derive(Debug, Clone)]
pub enum OwnedSolveInput {
    FeaturesF64 {
        data: Vec<f64>,
        n: usize,
        d: usize,
    },
    FeaturesF32 {
        data: Vec<f32>,
        n: usize,
        d: usize,
    },
    PrecomputedF64 {
        data: Vec<f64>,
        n: usize,
    },
}

pub(crate) enum InternalSolveInput<'a> {
    Borrowed(SolveInput<'a>),
    Owned(OwnedSolveInput),
}

/// Initialization strategy for PAM solvers.
#[derive(Debug, Clone, Copy)]
pub enum InitStrategy<'a> {
    Auto,
    Build,
    Lab,
    Random,
    D1,
    Explicit(&'a [usize]),
}

/// Scalar value stored in `SolveResult::diagnostics`.
#[derive(Debug, Clone, PartialEq)]
pub enum DiagnosticValue {
    Float(f64),
    Int(i64),
    Bool(bool),
    Str(String),
}

/// Standardized solver output returned by `fastmedoid-core`.
#[derive(Debug, Clone, PartialEq)]
pub struct SolveResult {
    pub medoid_indices: Vec<i64>,
    pub labels: Vec<i64>,
    pub total_deviation: f64,
    pub n_iter: usize,
    pub n_distance_evals: u64,
    pub regime_used: String,
    pub converged: bool,
    pub diagnostics: Vec<(String, DiagnosticValue)>,
}

/// Alias matching M3 `AblationFlags` naming.
pub type AblationFlags = AblationConfig;

/// Alias matching Python/M3 `MedoidResult` naming.
pub type MedoidResult = SolveResult;

/// Options controlling `CV-Bandit++` / `safe_bandit_swap` refinement.
#[derive(Debug, Clone, PartialEq)]
pub struct CVBanditOptions {
    pub delta: f64,
    pub max_iters: usize,
    pub tie_budget: usize,
    pub tol: f64,
    pub top_q: usize,
    pub eb_tol: f64,
    pub is_metric: Option<bool>,
    pub adaptive_continuation: bool,
    pub regime_used: String,
}

impl Default for CVBanditOptions {
    fn default() -> Self {
        Self {
            delta: 1e-3,
            max_iters: 3,
            tie_budget: 500,
            tol: 1e-9,
            top_q: 64,
            eb_tol: 0.0,
            is_metric: None,
            adaptive_continuation: false,
            regime_used: "regime2_cv_bandit".to_string(),
        }
    }
}

impl CVBanditOptions {
    pub fn from_regime_config(
        cfg: &RegimeConfig,
        is_metric: Option<bool>,
        adaptive_continuation: bool,
        regime_used: impl Into<String>,
    ) -> Self {
        Self {
            delta: cfg.bandit_delta,
            max_iters: cfg.bandit_max_iters,
            tie_budget: cfg.tie_budget,
            tol: cfg.tol,
            top_q: cfg.bandit_top_q,
            eb_tol: cfg.eb_tol,
            is_metric,
            adaptive_continuation,
            regime_used: regime_used.into(),
        }
    }
}

/// Options controlling `bandit_pam` (Bandit BUILD + SafeBandit++ SWAP).
#[derive(Debug, Clone, PartialEq)]
pub struct BanditPamOptions {
    pub delta: f64,
    pub batch_size: usize,
    pub max_iter: usize,
    pub tie_budget: usize,
    pub tol: f64,
    pub is_metric: Option<bool>,
}

impl Default for BanditPamOptions {
    fn default() -> Self {
        Self {
            delta: 1e-3,
            batch_size: 100,
            max_iter: 5,
            tie_budget: 500,
            tol: 1e-9,
            is_metric: None,
        }
    }
}

/// Options controlling `clara` (subsampled FasterPAM).
#[derive(Debug, Clone, PartialEq)]
pub struct ClaraOptions {
    pub n_samples: usize,
    pub sample_size: Option<usize>,
    pub tol: f64,
    pub max_iter: usize,
    pub batch_size: usize,
    pub is_metric: Option<bool>,
}

impl Default for ClaraOptions {
    fn default() -> Self {
        Self {
            n_samples: 5,
            sample_size: None,
            tol: 1e-9,
            max_iter: 100,
            batch_size: 64,
            is_metric: None,
        }
    }
}

/// Options controlling `clarans` (randomized local search).
#[derive(Debug, Clone, PartialEq)]
pub struct ClaransOptions {
    pub num_local: usize,
    pub max_neighbor: Option<usize>,
    pub tol: f64,
    pub is_metric: Option<bool>,
}

impl Default for ClaransOptions {
    fn default() -> Self {
        Self {
            num_local: 2,
            max_neighbor: None,
            tol: 1e-9,
            is_metric: None,
        }
    }
}

/// Alias matching M3 `Diagnostics` naming.
pub type Diagnostics = MedoidDiagnostics;

/// Sensitivity coreset and Theorem 6 certificate metadata (`fast_kmedoids.coreset.CoresetResult`).
#[derive(Debug, Clone, PartialEq)]
pub struct CoresetResult {
    pub indices: Vec<usize>,
    pub weights: Vec<f64>,
    pub raw_weights: Vec<f64>,
    pub r_w: f64,
    pub epsilon: f64,
    pub epsilon_eff: f64,
    pub delta: f64,
    pub p_exponent: u8,
    pub n_trials: usize,
    pub alpha: f64,
    pub total_sensitivity: f64,
    pub seed_centers: Vec<usize>,
    pub seed_cost: f64,
    pub is_exact: bool,
    pub is_certified_coreset: bool,
    pub m_bernstein: Option<usize>,
    pub n_distance_evals: u64,
}

/// Certified Coreset-to-Full-Space Lagrangian bound & escape result (`fast_kmedoids.oracles.DualBridgeResult`).
#[derive(Debug, Clone, PartialEq)]
pub struct DualBridgeResult {
    pub medoid_indices: Vec<usize>,
    pub total_deviation: f64,
    pub dual_lower_bound: f64,
    pub duality_gap: f64,
    pub effective_epsilon: f64,
    pub rescaling_factor_rw: f64,
    pub certificate_delta: f64,
    pub certificate_pool: String,
    pub escaped: bool,
    pub l_w: f64,
    pub l_x: Option<f64>,
    pub n_distance_evals: u64,
}

/// Structured diagnostics builder for `SolveResult::diagnostics`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MedoidDiagnostics {
    pub dual_lower_bound: Option<f64>,
    pub duality_gap: Option<f64>,
    pub effective_epsilon: Option<f64>,
    pub rescaling_factor_rw: Option<f64>,
    pub certificate_delta: Option<f64>,
    pub certificate_pool: Option<String>,
    pub escaped: Option<bool>,
    pub coreset_size: Option<usize>,
    pub trap_escapes: Option<usize>,
    pub cv_t0_pruned_arms: Option<u64>,
    pub cv_epochs_run: Option<u64>,
    pub split_merge_min_removal_loss: Option<f64>,
    pub split_merge_max_gain_split: Option<f64>,
    pub split_merge_certificate_gap: Option<f64>,
    pub split_merge_teleports: Option<f64>,
    pub split_merge_certified: Option<f64>,
    pub certified_requested: Option<bool>,
    pub is_certified_coreset: Option<bool>,
    pub guarantee_tier: Option<String>,
    pub budget_bounded: Option<bool>,
    pub coreset_sample_bound_m: Option<usize>,
    pub bipartite_full_x_executed: Option<bool>,
    pub dual_full_x_executed: Option<bool>,
}

impl MedoidDiagnostics {
    pub fn to_vec(&self) -> Vec<(String, DiagnosticValue)> {
        let mut out = Vec::new();
        if let Some(v) = self.dual_lower_bound {
            out.push(("dual_lower_bound".to_string(), DiagnosticValue::Float(v)));
        }
        if let Some(v) = self.duality_gap {
            out.push(("duality_gap".to_string(), DiagnosticValue::Float(v)));
        }
        if let Some(v) = self.effective_epsilon {
            out.push(("effective_epsilon".to_string(), DiagnosticValue::Float(v)));
        }
        if let Some(v) = self.rescaling_factor_rw {
            out.push(("rescaling_factor_rw".to_string(), DiagnosticValue::Float(v)));
        }
        if let Some(v) = self.certificate_delta {
            out.push(("certificate_delta".to_string(), DiagnosticValue::Float(v)));
        }
        if let Some(ref s) = self.certificate_pool {
            out.push(("certificate_pool".to_string(), DiagnosticValue::Str(s.clone())));
        }
        if let Some(b) = self.escaped {
            out.push(("escaped".to_string(), DiagnosticValue::Bool(b)));
        }
        if let Some(n) = self.coreset_size {
            out.push(("coreset_size".to_string(), DiagnosticValue::Int(n as i64)));
        }
        if let Some(n) = self.trap_escapes {
            out.push(("trap_escapes".to_string(), DiagnosticValue::Int(n as i64)));
        }
        if let Some(n) = self.cv_t0_pruned_arms {
            out.push(("cv_t0_pruned_arms".to_string(), DiagnosticValue::Int(n as i64)));
        }
        if let Some(n) = self.cv_epochs_run {
            out.push(("cv_epochs_run".to_string(), DiagnosticValue::Int(n as i64)));
        }
        if let Some(v) = self.split_merge_min_removal_loss {
            out.push((
                "split_merge_min_removal_loss".to_string(),
                DiagnosticValue::Float(v),
            ));
        }
        if let Some(v) = self.split_merge_max_gain_split {
            out.push((
                "split_merge_max_gain_split".to_string(),
                DiagnosticValue::Float(v),
            ));
        }
        if let Some(v) = self.split_merge_certificate_gap {
            out.push((
                "split_merge_certificate_gap".to_string(),
                DiagnosticValue::Float(v),
            ));
        }
        if let Some(v) = self.split_merge_teleports {
            out.push(("split_merge_teleports".to_string(), DiagnosticValue::Float(v)));
        }
        if let Some(v) = self.split_merge_certified {
            out.push(("split_merge_certified".to_string(), DiagnosticValue::Float(v)));
        }
        if let Some(b) = self.certified_requested {
            out.push(("certified_requested".to_string(), DiagnosticValue::Bool(b)));
        }
        if let Some(b) = self.is_certified_coreset {
            out.push(("is_certified_coreset".to_string(), DiagnosticValue::Bool(b)));
        }
        if let Some(ref s) = self.guarantee_tier {
            out.push(("guarantee_tier".to_string(), DiagnosticValue::Str(s.clone())));
        }
        if let Some(b) = self.budget_bounded {
            out.push(("budget_bounded".to_string(), DiagnosticValue::Bool(b)));
        }
        if let Some(m) = self.coreset_sample_bound_m {
            out.push((
                "coreset_sample_bound_m".to_string(),
                DiagnosticValue::Int(m as i64),
            ));
        }
        if let Some(b) = self.bipartite_full_x_executed {
            out.push((
                "bipartite_full_x_executed".to_string(),
                DiagnosticValue::Bool(b),
            ));
        }
        if let Some(b) = self.dual_full_x_executed {
            out.push(("dual_full_x_executed".to_string(), DiagnosticValue::Bool(b)));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r3_config_and_diagnostics_defaults() {
        let cfg = RegimeConfig::default();
        assert!(!cfg.certified);

        let diag = MedoidDiagnostics::default();
        assert!(diag.to_vec().is_empty());

        let diag_r3 = MedoidDiagnostics {
            certified_requested: Some(true),
            is_certified_coreset: Some(true),
            guarantee_tier: Some("certified".to_string()),
            budget_bounded: Some(false),
            coreset_sample_bound_m: Some(2048),
            bipartite_full_x_executed: Some(true),
            dual_full_x_executed: Some(true),
            ..Default::default()
        };
        let entries = diag_r3.to_vec();
        assert_eq!(entries.len(), 7);
        assert!(entries.contains(&(
            "guarantee_tier".to_string(),
            DiagnosticValue::Str("certified".to_string())
        )));
        assert!(entries.contains(&(
            "coreset_sample_bound_m".to_string(),
            DiagnosticValue::Int(2048)
        )));
    }

    #[test]
    fn r5_precision_mode_allows_f32_gemm_contract() {
        assert!(!PrecisionMode::F64.allows_f32_gemm(128, true, false));
        assert!(!PrecisionMode::F64.allows_f32_gemm(128, false, false));

        assert!(PrecisionMode::F32Centered.allows_f32_gemm(4, false, false));
        assert!(PrecisionMode::F32Uncentered.allows_f32_gemm(4, false, false));
        assert!(!PrecisionMode::F32Centered.allows_f32_gemm(128, true, true));

        assert!(!PrecisionMode::Auto.allows_f32_gemm(8, true, false));
        assert!(PrecisionMode::Auto.allows_f32_gemm(9, true, false));
        assert!(!PrecisionMode::Auto.allows_f32_gemm(63, false, false));
        assert!(PrecisionMode::Auto.allows_f32_gemm(64, false, false));
        assert!(PrecisionMode::Auto.allows_f32_gemm(128, false, false));
        assert!(!PrecisionMode::Auto.allows_f32_gemm(128, false, true));
    }
}
