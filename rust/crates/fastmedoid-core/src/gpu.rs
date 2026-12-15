// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust GPU acceleration hook traits (`fastmedoid-core` has zero CUDA dependencies).

use std::sync::Arc;

use crate::distance::CosinePrep;
use crate::types::{FastMedoidError, MetricKind, PrecisionMode};

/// Execution device selector matching Python `device="auto"|"cpu"|"cuda"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    Auto,
    Cpu,
    Cuda,
}

impl Default for DeviceKind {
    fn default() -> Self {
        Self::Auto
    }
}

impl DeviceKind {
    pub fn parse(name: &str) -> Result<Self, FastMedoidError> {
        match name {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            _ => Err(FastMedoidError::InvalidParameter(format!(
                "unknown device '{name}'; expected one of ('auto', 'cpu', 'cuda')"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        }
    }
}

/// GPU-resident feature context providing exact `f64`-equivalent distance & reduction ops.
pub trait GpuDistanceAccel: Send + Sync {
    /// Evaluate single column `d_out[o] = d(o, col)` for all `o in 0..n`.
    /// Returns `None` if GPU bails out (e.g. >25% Higham repair or OOM) so CPU handles it.
    fn eval_col_f64(&self, col: usize, d_out: &mut [f64]) -> Option<()>;

    /// Evaluate row-major `out[ri * cols.len() + cj] = d(rows[ri], cols[cj])` in `f64`.
    fn eval_submatrix_f64(
        &self,
        rows: &[usize],
        cols: &[usize],
        metric_override: Option<MetricKind>,
        out: &mut [f64],
    ) -> Option<()>;

    /// Compute `(n1, n2, d1, d2)` for all `n` objects against `medoids`.
    fn nearest_two_f64(
        &self,
        medoids: &[usize],
    ) -> Option<(Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>)>;

    /// Compute `[j * k + slot]` FastPAM1 swap delta matrix for `batch_cands`.
    #[allow(clippy::too_many_arguments)]
    fn batched_swap_delta_matrix_f64(
        &self,
        medoids: &[usize],
        batch_cands: &[usize],
        n1: &[usize],
        d1: &[f64],
        d2: &[f64],
        weights: &[f64],
        removal_losses: &[f64],
        direct_hi: bool,
    ) -> Option<Vec<f64>>;

    /// Accumulate a `CV-Bandit++` epoch into `(sigma_non, q_non, sigma_own, q_own)`.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_cv_epoch_f64(
        &self,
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
    ) -> Option<()>;

    /// Compute bipartite Lagrangian column costs `c[j] = sum_i min(0, w_core[i] * d(w_idx[i], j) - lam[i])`.
    fn bipartite_lagrangian_column_costs_f64(
        &self,
        w_idx: &[usize],
        w_core: &[f64],
        lam: &[f64],
    ) -> Option<Vec<f64>>;

    /// Compute exact weighted `TD_X` for each proposal in `proposals`.
    fn eval_union_td_f64(
        &self,
        weights: &[f64],
        proposals: &[Vec<usize>],
    ) -> Option<Vec<f64>>;

    /// Precision mode backed by this GPU context.
    fn precision_mode(&self) -> PrecisionMode {
        PrecisionMode::F32Centered
    }

    /// Return `true` iff this GPU context computes distances via `f32` GEMM + repair.
    fn uses_f32_gemm(&self) -> bool {
        !matches!(self.precision_mode(), PrecisionMode::F64)
    }
}

/// Factory creating GPU-resident feature contexts for `fastmedoid-core`.
pub trait GpuAccelFactory: Send + Sync {
    /// Return `true` iff a compatible GPU device is available dynamically at runtime.
    fn is_available(&self) -> bool;

    /// Build a GPU-resident context for `(n, d, metric, x_f64, cosine)`.
    /// Returns `None` if extreme scale / VRAM limits require CPU `f64` fallback.
    fn create_context(
        &self,
        n: usize,
        d: usize,
        metric: MetricKind,
        x_f64: &[f64],
        cosine: Option<&CosinePrep>,
        cancel_thr: f64,
    ) -> Option<Arc<dyn GpuDistanceAccel>>;

    /// Build a GPU-resident context honoring `precision_mode`.
    /// Under `PrecisionMode::F64`, returns `None` by default so pure `f64` CPU executes.
    #[allow(clippy::too_many_arguments)]
    fn create_context_with_mode(
        &self,
        n: usize,
        d: usize,
        metric: MetricKind,
        x_f64: &[f64],
        cosine: Option<&CosinePrep>,
        cancel_thr: f64,
        precision_mode: PrecisionMode,
    ) -> Option<Arc<dyn GpuDistanceAccel>> {
        if matches!(precision_mode, PrecisionMode::F64) {
            return None;
        }
        self.create_context(n, d, metric, x_f64, cosine, cancel_thr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockAccel {
        mode: PrecisionMode,
    }

    impl GpuDistanceAccel for MockAccel {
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

    struct MockDefaultAccel;

    impl GpuDistanceAccel for MockDefaultAccel {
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
    }

    struct MockFactory;

    impl GpuAccelFactory for MockFactory {
        fn is_available(&self) -> bool {
            true
        }
        fn create_context(
            &self,
            _n: usize,
            _d: usize,
            _metric: MetricKind,
            _x_f64: &[f64],
            _cosine: Option<&CosinePrep>,
            _cancel_thr: f64,
        ) -> Option<Arc<dyn GpuDistanceAccel>> {
            Some(Arc::new(MockDefaultAccel))
        }
    }

    #[test]
    fn gpu_precision_mode_defaults_and_f64_guard() {
        let def = MockDefaultAccel;
        assert_eq!(def.precision_mode(), PrecisionMode::F32Centered);
        assert!(def.uses_f32_gemm());

        let f64_accel = MockAccel {
            mode: PrecisionMode::F64,
        };
        assert!(!f64_accel.uses_f32_gemm());

        let factory = MockFactory;
        assert!(factory
            .create_context_with_mode(10, 64, MetricKind::Euclidean, &[], None, 0.25, PrecisionMode::F64)
            .is_none());
        assert!(factory
            .create_context_with_mode(10, 64, MetricKind::Euclidean, &[], None, 0.25, PrecisionMode::Auto)
            .is_some());
    }
}
