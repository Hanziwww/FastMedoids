// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Conditional RTX 4090 (`sm_89`) CUDA FFI & GPU-resident solver context for FastMedoid.

use std::sync::Arc;

use fastmedoid_core::{
    CosinePrep, GpuAccelFactory, GpuDistanceAccel, MetricKind, PrecisionMode, CORE_VERSION,
};
#[cfg(feature = "cuda")]
use fastmedoid_core::L2GemmContext;
use thiserror::Error;

/// Errors returned by `fastmedoid-cuda`.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CudaError {
    #[error("CUDA backend is not enabled in this build (compile with `--features cuda`)")]
    FeatureDisabled,
    #[error("no compatible CUDA device is available")]
    DeviceUnavailable,
    #[error("CUDA runtime or cuBLAS failure (code {0})")]
    RuntimeFailure(i32),
}

#[cfg(feature = "cuda")]
mod ffi {
    use std::ffi::c_void;

    pub const FM_CUDA_OK: i32 = 0;
    pub const FM_METRIC_EUCLIDEAN: i32 = 0;
    pub const FM_METRIC_SQEUCLIDEAN: i32 = 1;
    pub const FM_METRIC_COSINE: i32 = 2;

    pub const FM_PREC_F32_CENTERED: i32 = 0;
    pub const FM_PREC_F32_UNCENTERED: i32 = 1;
    pub const FM_PREC_F64: i32 = 2;

    pub type FmCudaCtx = c_void;

    extern "C" {
        pub fn fm_cuda_device_count(
            out_count: *mut i32,
            out_major: *mut i32,
            out_minor: *mut i32,
        ) -> i32;

        #[allow(dead_code)]
        pub fn fm_cuda_ctx_create(
            out_ctx: *mut *mut FmCudaCtx,
            n: usize,
            d: usize,
            metric_code: i32,
            cancel_thr: f64,
            x_f32: *const f32,
            s_f32: *const f32,
            zero_mask: *const u8,
            x_raw_f64: *const f64,
            upload_raw_f64: i32,
        ) -> i32;

        pub fn fm_cuda_ctx_create_with_mode(
            out_ctx: *mut *mut FmCudaCtx,
            n: usize,
            d: usize,
            metric_code: i32,
            precision_mode: i32,
            cancel_thr: f64,
            x_f32: *const f32,
            s_f32: *const f32,
            zero_mask: *const u8,
            x_raw_f64: *const f64,
            s_f64: *const f64,
            upload_raw_f64: i32,
        ) -> i32;

        pub fn fm_cuda_ctx_destroy(ctx: *mut FmCudaCtx);

        pub fn fm_cuda_eval_col_f64(
            ctx: *mut FmCudaCtx,
            col: usize,
            x_raw_f64: *const f64,
            d_out: *mut f64,
        ) -> i32;

        pub fn fm_cuda_eval_submatrix_f64(
            ctx: *mut FmCudaCtx,
            rows: *const i32,
            m: usize,
            cols: *const i32,
            b: usize,
            metric_override: i32,
            x_raw_f64: *const f64,
            out: *mut f64,
        ) -> i32;

        pub fn fm_cuda_nearest_two_f64(
            ctx: *mut FmCudaCtx,
            medoids: *const i32,
            k: usize,
            x_raw_f64: *const f64,
            out_n1: *mut i32,
            out_n2: *mut i32,
            out_d1: *mut f64,
            out_d2: *mut f64,
        ) -> i32;

        pub fn fm_cuda_batched_swap_delta_matrix_f64(
            ctx: *mut FmCudaCtx,
            batch_cands: *const i32,
            b: usize,
            k: usize,
            n1: *const i32,
            d1: *const f64,
            d2: *const f64,
            weights: *const f64,
            removal_losses: *const f64,
            direct_hi: i32,
            x_raw_f64: *const f64,
            out_deltas: *mut f64,
        ) -> i32;

        pub fn fm_cuda_cv_epoch_accumulate_f64(
            ctx: *mut FmCudaCtx,
            ref_all: *const i32,
            n_ref: usize,
            act_cands: *const i32,
            m_act: usize,
            d1: *const f64,
            d2: *const f64,
            alpha: *const f64,
            n1: *const i32,
            k: usize,
            use_cv: i32,
            x_raw_f64: *const f64,
            sigma_non: *mut f64,
            q_non: *mut f64,
            sigma_own: *mut f64,
            q_own: *mut f64,
        ) -> i32;

        pub fn fm_cuda_bipartite_lagrangian_costs_f64(
            ctx: *mut FmCudaCtx,
            w_idx: *const i32,
            m: usize,
            w_core: *const f64,
            lam: *const f64,
            x_raw_f64: *const f64,
            out_c: *mut f64,
        ) -> i32;

        pub fn fm_cuda_eval_union_td_f64(
            ctx: *mut FmCudaCtx,
            weights: *const f64,
            u_cols: *const i32,
            u_len: usize,
            prop_offsets: *const i32,
            prop_local_cols: *const i32,
            p_len: usize,
            x_raw_f64: *const f64,
            out_tds: *mut f64,
        ) -> i32;
    }
}

/// Return `true` iff `fastmedoid-cuda` was compiled with the `cuda` feature enabled.
pub const fn cuda_compiled() -> bool {
    cfg!(feature = "cuda")
}

/// Return `true` iff native `sm_89` CUDA kernels are compiled and a compatible GPU (>= 7.0)
/// is dynamically visible at runtime (respecting `CUDA_VISIBLE_DEVICES`).
pub fn cuda_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        let mut count = 0i32;
        let mut major = 0i32;
        let mut minor = 0i32;
        let rc = unsafe { ffi::fm_cuda_device_count(&mut count, &mut major, &mut minor) };
        rc == ffi::FM_CUDA_OK && count > 0 && major >= 7
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Health-check marker for `fastmedoid-cuda`.
pub const fn cuda_ping() -> &'static str {
    if cfg!(feature = "cuda") {
        "fastmedoid_cuda:sm89"
    } else {
        "fastmedoid_cuda:disabled"
    }
}

/// Return the CUDA crate version string.
pub const fn cuda_version() -> &'static str {
    CORE_VERSION
}

/// Factory implementing `fastmedoid_core::GpuAccelFactory` backed by RTX 4090 (`sm_89`) CUDA.
#[derive(Debug, Default, Clone, Copy)]
pub struct CudaGpuFactory;

impl GpuAccelFactory for CudaGpuFactory {
    fn is_available(&self) -> bool {
        cuda_available()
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
        cancel_thr: f64,
        precision_mode: PrecisionMode,
    ) -> Option<Arc<dyn GpuDistanceAccel>> {
        #[cfg(feature = "cuda")]
        {
            CudaFeatureContext::try_new_with_mode(
                n,
                d,
                metric,
                x_f64,
                cosine,
                cancel_thr,
                precision_mode,
            )
            .map(|c| Arc::new(c) as Arc<dyn GpuDistanceAccel>)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (n, d, metric, x_f64, cosine, cancel_thr, precision_mode);
            None
        }
    }
}

#[cfg(feature = "cuda")]
struct RawCtxPtr(*mut ffi::FmCudaCtx);

#[cfg(feature = "cuda")]
unsafe impl Send for RawCtxPtr {}

#[cfg(feature = "cuda")]
impl Drop for RawCtxPtr {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ffi::fm_cuda_ctx_destroy(self.0) };
            self.0 = std::ptr::null_mut();
        }
    }
}

/// GPU-resident feature context (`cublasSgemm`/`cublasDgemm` with `CUBLAS_PEDANTIC_MATH`, Higham repair, `f64` reductions).
#[cfg(feature = "cuda")]
pub struct CudaFeatureContext {
    n: usize,
    precision_mode: PrecisionMode,
    ctx: std::sync::Mutex<RawCtxPtr>,
    x_raw_f64: Vec<f64>,
}

#[cfg(feature = "cuda")]
impl CudaFeatureContext {
    #[inline]
    fn raw_f64_ptr(&self) -> *const f64 {
        if self.x_raw_f64.is_empty() {
            std::ptr::null()
        } else {
            self.x_raw_f64.as_ptr()
        }
    }

    pub fn try_new(
        n: usize,
        d: usize,
        metric: MetricKind,
        x_f64: &[f64],
        cosine: Option<&CosinePrep>,
        cancel_thr: f64,
    ) -> Option<Self> {
        Self::try_new_with_mode(
            n,
            d,
            metric,
            x_f64,
            cosine,
            cancel_thr,
            PrecisionMode::Auto,
        )
    }

    pub fn try_new_with_mode(
        n: usize,
        d: usize,
        metric: MetricKind,
        x_f64: &[f64],
        cosine: Option<&CosinePrep>,
        cancel_thr: f64,
        precision_mode: PrecisionMode,
    ) -> Option<Self> {
        if !cuda_available() || n == 0 || d == 0 || n > (i32::MAX as usize) {
            return None;
        }
        let eff_mode = match precision_mode {
            PrecisionMode::Auto => PrecisionMode::F32Centered,
            other => other,
        };
        match metric {
            MetricKind::Cosine => {
                let prep = cosine?;
                if prep.u64_data.len() != n * d || prep.zero_mask.len() != n {
                    return None;
                }
                let z_u8: Vec<u8> = prep.zero_mask.iter().map(|&b| if b { 1 } else { 0 }).collect();
                let mut raw_ptr: *mut ffi::FmCudaCtx = std::ptr::null_mut();
                match eff_mode {
                    PrecisionMode::F64 => {
                        let rc = unsafe {
                            ffi::fm_cuda_ctx_create_with_mode(
                                &mut raw_ptr,
                                n,
                                d,
                                ffi::FM_METRIC_COSINE,
                                ffi::FM_PREC_F64,
                                cancel_thr,
                                std::ptr::null(),
                                std::ptr::null(),
                                z_u8.as_ptr(),
                                prep.u64_data.as_ptr(),
                                std::ptr::null(),
                                0,
                            )
                        };
                        if rc != ffi::FM_CUDA_OK || raw_ptr.is_null() {
                            return None;
                        }
                        Some(Self {
                            n,
                            precision_mode: PrecisionMode::F64,
                            ctx: std::sync::Mutex::new(RawCtxPtr(raw_ptr)),
                            x_raw_f64: Vec::new(),
                        })
                    }
                    PrecisionMode::F32Uncentered => {
                        let u_f32: Vec<f32> = if prep.u32_data.len() == n * d {
                            prep.u32_data.clone()
                        } else {
                            prep.u64_data.iter().map(|&v| v as f32).collect()
                        };
                        let rc = unsafe {
                            ffi::fm_cuda_ctx_create_with_mode(
                                &mut raw_ptr,
                                n,
                                d,
                                ffi::FM_METRIC_COSINE,
                                ffi::FM_PREC_F32_UNCENTERED,
                                -1.0,
                                u_f32.as_ptr(),
                                std::ptr::null(),
                                z_u8.as_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                                0,
                            )
                        };
                        if rc != ffi::FM_CUDA_OK || raw_ptr.is_null() {
                            return None;
                        }
                        Some(Self {
                            n,
                            precision_mode: PrecisionMode::F32Uncentered,
                            ctx: std::sync::Mutex::new(RawCtxPtr(raw_ptr)),
                            x_raw_f64: Vec::new(),
                        })
                    }
                    PrecisionMode::F32Centered | PrecisionMode::Auto => {
                        let u_f32: Vec<f32> = if prep.u32_data.len() == n * d {
                            prep.u32_data.clone()
                        } else {
                            prep.u64_data.iter().map(|&v| v as f32).collect()
                        };
                        let x_raw_f64 = prep.u64_data.clone();
                        let rc = unsafe {
                            ffi::fm_cuda_ctx_create_with_mode(
                                &mut raw_ptr,
                                n,
                                d,
                                ffi::FM_METRIC_COSINE,
                                ffi::FM_PREC_F32_CENTERED,
                                cancel_thr,
                                u_f32.as_ptr(),
                                std::ptr::null(),
                                z_u8.as_ptr(),
                                x_raw_f64.as_ptr(),
                                std::ptr::null(),
                                0,
                            )
                        };
                        if rc != ffi::FM_CUDA_OK || raw_ptr.is_null() {
                            return None;
                        }
                        Some(Self {
                            n,
                            precision_mode: PrecisionMode::F32Centered,
                            ctx: std::sync::Mutex::new(RawCtxPtr(raw_ptr)),
                            x_raw_f64,
                        })
                    }
                }
            }
            MetricKind::Euclidean | MetricKind::SqEuclidean => {
                if x_f64.len() != n * d {
                    return None;
                }
                let metric_code = if metric == MetricKind::SqEuclidean {
                    ffi::FM_METRIC_SQEUCLIDEAN
                } else {
                    ffi::FM_METRIC_EUCLIDEAN
                };
                let mut raw_ptr: *mut ffi::FmCudaCtx = std::ptr::null_mut();

                match eff_mode {
                    PrecisionMode::F32Uncentered => {
                        let mut x_f32 = vec![0.0f32; n * d];
                        let mut s_f32 = vec![0.0f32; n];
                        for i in 0..n {
                            let src = &x_f64[i * d..(i + 1) * d];
                            let dst = &mut x_f32[i * d..(i + 1) * d];
                            let mut sq = 0.0f64;
                            for u in 0..d {
                                let cf = src[u] as f32;
                                if !cf.is_finite() {
                                    return None;
                                }
                                dst[u] = cf;
                                sq += (cf as f64) * (cf as f64);
                            }
                            let sf = sq as f32;
                            if !sf.is_finite() {
                                return None;
                            }
                            s_f32[i] = sf;
                        }
                        let rc = unsafe {
                            ffi::fm_cuda_ctx_create_with_mode(
                                &mut raw_ptr,
                                n,
                                d,
                                metric_code,
                                ffi::FM_PREC_F32_UNCENTERED,
                                -1.0,
                                x_f32.as_ptr(),
                                s_f32.as_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                0,
                            )
                        };
                        if rc != ffi::FM_CUDA_OK || raw_ptr.is_null() {
                            return None;
                        }
                        Some(Self {
                            n,
                            precision_mode: PrecisionMode::F32Uncentered,
                            ctx: std::sync::Mutex::new(RawCtxPtr(raw_ptr)),
                            x_raw_f64: Vec::new(),
                        })
                    }
                    PrecisionMode::F64 => {
                        let mut max_raw = 0.0f64;
                        for &v in x_f64 {
                            if !v.is_finite() {
                                return None;
                            }
                            let av = v.abs();
                            if av > max_raw {
                                max_raw = av;
                            }
                        }
                        if max_raw > 1e150 {
                            return None;
                        }

                        let mut mu = vec![0.0f64; d];
                        for i in 0..n {
                            let row = &x_f64[i * d..(i + 1) * d];
                            for u in 0..d {
                                mu[u] += row[u];
                            }
                        }
                        let inv_n = 1.0 / (n as f64);
                        for m in &mut mu {
                            *m *= inv_n;
                        }

                        let mut xc64 = vec![0.0f64; n * d];
                        let mut s_f64 = vec![0.0f64; n];
                        for i in 0..n {
                            let src = &x_f64[i * d..(i + 1) * d];
                            let dst = &mut xc64[i * d..(i + 1) * d];
                            let mut sq = 0.0f64;
                            for u in 0..d {
                                let c = src[u] - mu[u];
                                dst[u] = c;
                                sq += c * c;
                            }
                            if !sq.is_finite() {
                                return None;
                            }
                            s_f64[i] = sq;
                        }
                        let eff_thr = L2GemmContext::cancellation_threshold(d, false);
                        let rc = unsafe {
                            ffi::fm_cuda_ctx_create_with_mode(
                                &mut raw_ptr,
                                n,
                                d,
                                metric_code,
                                ffi::FM_PREC_F64,
                                eff_thr,
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                xc64.as_ptr(),
                                s_f64.as_ptr(),
                                0,
                            )
                        };
                        if rc != ffi::FM_CUDA_OK || raw_ptr.is_null() {
                            return None;
                        }
                        Some(Self {
                            n,
                            precision_mode: PrecisionMode::F64,
                            ctx: std::sync::Mutex::new(RawCtxPtr(raw_ptr)),
                            x_raw_f64: Vec::new(),
                        })
                    }
                    PrecisionMode::F32Centered | PrecisionMode::Auto => {
                        let mut max_raw = 0.0f64;
                        for &v in x_f64 {
                            if !v.is_finite() {
                                return None;
                            }
                            let av = v.abs();
                            if av > max_raw {
                                max_raw = av;
                            }
                        }
                        if max_raw > 1e150 {
                            return None;
                        }

                        // Host f64 column-mean centering before f32 upload
                        let mut mu = vec![0.0f64; d];
                        for i in 0..n {
                            let row = &x_f64[i * d..(i + 1) * d];
                            for u in 0..d {
                                mu[u] += row[u];
                            }
                        }
                        let inv_n = 1.0 / (n as f64);
                        for m in &mut mu {
                            *m *= inv_n;
                        }

                        let mut x_f32 = vec![0.0f32; n * d];
                        let mut s_f32 = vec![0.0f32; n];
                        let mut row_norms = vec![0.0f64; n];
                        let mut max_abs = 0.0f64;
                        let mut max_norm = 0.0f64;
                        for i in 0..n {
                            let src = &x_f64[i * d..(i + 1) * d];
                            let dst = &mut x_f32[i * d..(i + 1) * d];
                            let mut sq64 = 0.0f64;
                            let mut sq32 = 0.0f64;
                            for u in 0..d {
                                let c = src[u] - mu[u];
                                let ac = c.abs();
                                if ac > max_abs {
                                    max_abs = ac;
                                }
                                sq64 += c * c;
                                let cf = c as f32;
                                if !cf.is_finite() {
                                    return None;
                                }
                                dst[u] = cf;
                                sq32 += (cf as f64) * (cf as f64);
                            }
                            let rn = sq64.max(0.0).sqrt();
                            row_norms[i] = rn;
                            if rn > max_norm {
                                max_norm = rn;
                            }
                            let sf = sq32 as f32;
                            if !sf.is_finite() {
                                return None;
                            }
                            s_f32[i] = sf;
                        }
                        if max_abs > 1e15 || (0.0 < max_abs && max_abs < 1e-15) {
                            return None;
                        }
                        let mid = n / 2;
                        let (_, med_ref, _) =
                            row_norms.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                        let med_norm = *med_ref;
                        if max_norm / med_norm.max(1e-12) > 1e4 {
                            return None;
                        }

                        let x_raw_f64 = x_f64.to_vec();
                        let rc = unsafe {
                            ffi::fm_cuda_ctx_create_with_mode(
                                &mut raw_ptr,
                                n,
                                d,
                                metric_code,
                                ffi::FM_PREC_F32_CENTERED,
                                cancel_thr,
                                x_f32.as_ptr(),
                                s_f32.as_ptr(),
                                std::ptr::null(),
                                x_raw_f64.as_ptr(),
                                std::ptr::null(),
                                0,
                            )
                        };
                        if rc != ffi::FM_CUDA_OK || raw_ptr.is_null() {
                            return None;
                        }
                        Some(Self {
                            n,
                            precision_mode: PrecisionMode::F32Centered,
                            ctx: std::sync::Mutex::new(RawCtxPtr(raw_ptr)),
                            x_raw_f64,
                        })
                    }
                }
            }
            _ => None,
        }
    }
}

#[cfg(feature = "cuda")]
fn to_i32_vec(slice: &[usize]) -> Option<Vec<i32>> {
    let mut out = Vec::with_capacity(slice.len());
    for &v in slice {
        if v > (i32::MAX as usize) {
            return None;
        }
        out.push(v as i32);
    }
    Some(out)
}

#[cfg(feature = "cuda")]
impl GpuDistanceAccel for CudaFeatureContext {
    fn precision_mode(&self) -> PrecisionMode {
        self.precision_mode
    }

    fn eval_col_f64(&self, col: usize, d_out: &mut [f64]) -> Option<()> {
        if col >= self.n || d_out.len() != self.n {
            return None;
        }
        let guard = self.ctx.lock().ok()?;
        let rc = unsafe {
            ffi::fm_cuda_eval_col_f64(guard.0, col, self.raw_f64_ptr(), d_out.as_mut_ptr())
        };
        if rc == ffi::FM_CUDA_OK { Some(()) } else { None }
    }

    fn eval_submatrix_f64(
        &self,
        rows: &[usize],
        cols: &[usize],
        metric_override: Option<MetricKind>,
        out: &mut [f64],
    ) -> Option<()> {
        let m = rows.len();
        let b = cols.len();
        if m == 0 || b == 0 {
            return Some(());
        }
        if out.len() != m * b {
            return None;
        }
        let m_code = match metric_override {
            None => -1i32,
            Some(MetricKind::Euclidean) => ffi::FM_METRIC_EUCLIDEAN,
            Some(MetricKind::SqEuclidean) => ffi::FM_METRIC_SQEUCLIDEAN,
            Some(MetricKind::Cosine) => ffi::FM_METRIC_COSINE,
            Some(_) => return None,
        };
        let rows_i32 = to_i32_vec(rows)?;
        let cols_i32 = to_i32_vec(cols)?;
        let guard = self.ctx.lock().ok()?;
        let rc = unsafe {
            ffi::fm_cuda_eval_submatrix_f64(
                guard.0,
                rows_i32.as_ptr(),
                m,
                cols_i32.as_ptr(),
                b,
                m_code,
                self.raw_f64_ptr(),
                out.as_mut_ptr(),
            )
        };
        if rc == ffi::FM_CUDA_OK { Some(()) } else { None }
    }

    fn nearest_two_f64(
        &self,
        medoids: &[usize],
    ) -> Option<(Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>)> {
        let k = medoids.len();
        if k == 0 {
            return None;
        }
        let meds_i32 = to_i32_vec(medoids)?;
        let mut n1_i32 = vec![0i32; self.n];
        let mut n2_i32 = vec![0i32; self.n];
        let mut d1 = vec![0.0f64; self.n];
        let mut d2 = vec![0.0f64; self.n];
        let guard = self.ctx.lock().ok()?;
        let rc = unsafe {
            ffi::fm_cuda_nearest_two_f64(
                guard.0,
                meds_i32.as_ptr(),
                k,
                self.raw_f64_ptr(),
                n1_i32.as_mut_ptr(),
                n2_i32.as_mut_ptr(),
                d1.as_mut_ptr(),
                d2.as_mut_ptr(),
            )
        };
        if rc != ffi::FM_CUDA_OK {
            return None;
        }
        let n1: Vec<usize> = n1_i32.into_iter().map(|v| v.max(0) as usize).collect();
        let n2: Vec<usize> = n2_i32.into_iter().map(|v| v.max(0) as usize).collect();
        Some((n1, n2, d1, d2))
    }

    fn batched_swap_delta_matrix_f64(
        &self,
        medoids: &[usize],
        batch_cands: &[usize],
        n1: &[usize],
        d1: &[f64],
        d2: &[f64],
        weights: &[f64],
        removal_losses: &[f64],
        _direct_hi: bool,
    ) -> Option<Vec<f64>> {
        let k = medoids.len();
        let b = batch_cands.len();
        if b == 0 || k == 0 || n1.len() != self.n || d1.len() != self.n || d2.len() != self.n
            || weights.len() != self.n || removal_losses.len() != k
        {
            return None;
        }
        let batch_i32 = to_i32_vec(batch_cands)?;
        let n1_i32 = to_i32_vec(n1)?;
        let mut out_deltas = vec![0.0f64; b * k];
        let guard = self.ctx.lock().ok()?;
        let rc = unsafe {
            ffi::fm_cuda_batched_swap_delta_matrix_f64(
                guard.0,
                batch_i32.as_ptr(),
                b,
                k,
                n1_i32.as_ptr(),
                d1.as_ptr(),
                d2.as_ptr(),
                weights.as_ptr(),
                removal_losses.as_ptr(),
                0,
                self.raw_f64_ptr(),
                out_deltas.as_mut_ptr(),
            )
        };
        if rc == ffi::FM_CUDA_OK { Some(out_deltas) } else { None }
    }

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
    ) -> Option<()> {
        let n_ref = ref_all.len();
        let m_act = act_cands.len();
        if n_ref == 0 || m_act == 0 || k == 0 {
            return Some(());
        }
        if sigma_non.len() < m_act || q_non.len() < m_act || sigma_own.len() < m_act * k || q_own.len() < m_act * k {
            return None;
        }
        let ref_i32 = to_i32_vec(ref_all)?;
        let act_i32 = to_i32_vec(act_cands)?;
        let n1_i32 = to_i32_vec(n1)?;
        let guard = self.ctx.lock().ok()?;
        let rc = unsafe {
            ffi::fm_cuda_cv_epoch_accumulate_f64(
                guard.0,
                ref_i32.as_ptr(),
                n_ref,
                act_i32.as_ptr(),
                m_act,
                d1.as_ptr(),
                d2.as_ptr(),
                alpha.as_ptr(),
                n1_i32.as_ptr(),
                k,
                if use_cv { 1 } else { 0 },
                self.raw_f64_ptr(),
                sigma_non.as_mut_ptr(),
                q_non.as_mut_ptr(),
                sigma_own.as_mut_ptr(),
                q_own.as_mut_ptr(),
            )
        };
        if rc == ffi::FM_CUDA_OK { Some(()) } else { None }
    }

    fn bipartite_lagrangian_column_costs_f64(
        &self,
        w_idx: &[usize],
        w_core: &[f64],
        lam: &[f64],
    ) -> Option<Vec<f64>> {
        let m = w_idx.len();
        if m == 0 {
            return Some(vec![0.0f64; self.n]);
        }
        let w_i32 = to_i32_vec(w_idx)?;
        let mut out_c = vec![0.0f64; self.n];
        let guard = self.ctx.lock().ok()?;
        let rc = unsafe {
            ffi::fm_cuda_bipartite_lagrangian_costs_f64(
                guard.0,
                w_i32.as_ptr(),
                m,
                w_core.as_ptr(),
                lam.as_ptr(),
                self.raw_f64_ptr(),
                out_c.as_mut_ptr(),
            )
        };
        if rc == ffi::FM_CUDA_OK { Some(out_c) } else { None }
    }

    fn eval_union_td_f64(
        &self,
        weights: &[f64],
        proposals: &[Vec<usize>],
    ) -> Option<Vec<f64>> {
        let p_len = proposals.len();
        if p_len == 0 {
            return Some(Vec::new());
        }
        let mut u_cols: Vec<usize> = proposals.iter().flat_map(|p| p.iter().copied()).collect();
        u_cols.sort_unstable();
        u_cols.dedup();
        if u_cols.is_empty() {
            return Some(vec![0.0f64; p_len]);
        }
        let u_i32 = to_i32_vec(&u_cols)?;
        let mut prop_offsets = Vec::with_capacity(p_len + 1);
        let mut prop_local_cols = Vec::new();
        prop_offsets.push(0i32);
        for p in proposals {
            for c in p {
                let pos = u_cols.binary_search(c).ok()?;
                prop_local_cols.push(pos as i32);
            }
            prop_offsets.push(prop_local_cols.len() as i32);
        }
        let mut out_tds = vec![0.0f64; p_len];
        let guard = self.ctx.lock().ok()?;
        let rc = unsafe {
            ffi::fm_cuda_eval_union_td_f64(
                guard.0,
                weights.as_ptr(),
                u_i32.as_ptr(),
                u_i32.len(),
                prop_offsets.as_ptr(),
                prop_local_cols.as_ptr(),
                p_len,
                self.raw_f64_ptr(),
                out_tds.as_mut_ptr(),
            )
        };
        if rc == ffi::FM_CUDA_OK { Some(out_tds) } else { None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_runtime_reports_feature_state() {
        assert_eq!(cuda_compiled(), cfg!(feature = "cuda"));
        #[cfg(not(feature = "cuda"))]
        {
            assert!(!cuda_available());
            assert_eq!(cuda_ping(), "fastmedoid_cuda:disabled");
        }
        #[cfg(feature = "cuda")]
        {
            assert_eq!(cuda_ping(), "fastmedoid_cuda:sm89");
            if cuda_available() {
                // Exact reproduction of make_gaussian_blobs(n=1200, k=12, d=64)
                let n = 1200usize;
                let d = 64usize;
                let k = 12usize;
                let mut state = 1004u64;
                let mut next_f = || -> f64 {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((state >> 11) as f64) / ((1u64 << 53) as f64)
                };
                let mut next_norm = || -> f64 {
                    let u1 = next_f().max(1e-12);
                    let u2 = next_f();
                    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
                };
                let mut centers = vec![0.0f64; k * d];
                for v in &mut centers {
                    *v = next_norm() * 8.0;
                }
                let mut x = vec![0.0f64; n * d];
                for i in 0..n {
                    let c = i % k;
                    for u in 0..d {
                        x[i * d + u] = centers[c * d + u] + next_norm() * 0.5;
                    }
                }
                let meds: Vec<usize> = (0..k).collect();
                let fac = CudaGpuFactory;
                let ctx = fac
                    .create_context(n, d, MetricKind::SqEuclidean, &x, None, 0.1)
                    .expect("ctx");
                let (_gn1, _gn2, gd1, _gd2) = ctx.nearest_two_f64(&meds).expect("nearest_two");
                let mut bad = 0usize;
                for o in 0..n {
                    let mut best = f64::INFINITY;
                    for &m in &meds {
                        let mut sq = 0.0f64;
                        for u in 0..d {
                            let diff = x[o * d + u] - x[m * d + u];
                            sq += diff * diff;
                        }
                        if sq < best {
                            best = sq;
                        }
                    }
                    if (gd1[o] - best).abs() > 1e-2 * best.max(1.0) {
                        bad += 1;
                    }
                }
                assert_eq!(bad, 0);

                // Also test full solve_with_options_with_gpu on Gaussian 1200
                let res = fastmedoid_core::solve_with_options_with_gpu(
                    fastmedoid_core::SolveInput::FeaturesF64 { data: &x, n, d },
                    k,
                    MetricKind::SqEuclidean,
                    fastmedoid_core::MethodKind::Auto,
                    0.05,
                    None,
                    None,
                    Some(1004),
                    &fastmedoid_core::RegimeConfig::default(),
                    &fastmedoid_core::AblationConfig::default(),
                    fastmedoid_core::InitStrategy::Auto,
                    None,
                    fastmedoid_core::DeviceKind::Cuda,
                    Some(&fac),
                ).expect("solve");
                let mut exact_td = 0.0f64;
                for o in 0..n {
                    let mut best = f64::INFINITY;
                    for &m in &res.medoid_indices {
                        let m = m as usize;
                        let mut sq = 0.0f64;
                        for u in 0..d {
                            let diff = x[o * d + u] - x[m * d + u];
                            sq += diff * diff;
                        }
                        if sq < best { best = sq; }
                    }
                    exact_td += best;
                }
                assert!((res.total_deviation - exact_td).abs() <= 1e-3 * exact_td.max(1.0));
            }
        }
        assert_eq!(cuda_version(), "0.1.0");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_precision_mode_f64_exact_parity_and_no_f32_gemm() {
        if !cuda_available() {
            return;
        }
        let fac = CudaGpuFactory;
        let n = 80usize;
        let d = 64usize;
        let mut x = vec![0.0f64; n * d];
        for i in 0..n {
            for u in 0..d {
                // Large 1e5 DC shift + fine 1e-4 variation + (1 + 2^-11) style precision
                let base = 100_000.0 + ((i % 5) as f64) * 1.25;
                let fine = ((i * 13 + u * 7) % 97) as f64 * 1e-4;
                x[i * d + u] = base + fine + if u == 0 { (i as f64) * 1e-6 } else { 0.0 };
            }
        }

        // Euclidean & SqEuclidean in PrecisionMode::F64
        for metric in [MetricKind::Euclidean, MetricKind::SqEuclidean] {
            let thr = L2GemmContext::cancellation_threshold(d, false);
            let ctx = fac
                .create_context_with_mode(n, d, metric, &x, None, thr, PrecisionMode::F64)
                .expect("F64 context");
            assert_eq!(ctx.precision_mode(), PrecisionMode::F64);
            assert!(!ctx.uses_f32_gemm());

            let mut col0 = vec![0.0f64; n];
            ctx.eval_col_f64(0, &mut col0).expect("eval_col_f64");
            for i in 0..n {
                let mut sq = 0.0f64;
                for u in 0..d {
                    let diff = x[i * d + u] - x[0 * d + u];
                    sq += diff * diff;
                }
                let expected = if metric == MetricKind::Euclidean {
                    sq.sqrt()
                } else {
                    sq
                };
                assert!(
                    (col0[i] - expected).abs() <= 1e-12 * expected.max(1.0),
                    "metric={metric:?} row={i} got={} exp={expected}",
                    col0[i]
                );
            }

            let meds = [0usize, 17, 41, 63];
            let (n1, _n2, d1, _d2) = ctx.nearest_two_f64(&meds).expect("nearest_two_f64");
            for i in 0..n {
                let mut best = f64::INFINITY;
                let mut best_s = 0usize;
                for (slot, &m) in meds.iter().enumerate() {
                    let mut sq = 0.0f64;
                    for u in 0..d {
                        let diff = x[i * d + u] - x[m * d + u];
                        sq += diff * diff;
                    }
                    let val = if metric == MetricKind::Euclidean {
                        sq.sqrt()
                    } else {
                        sq
                    };
                    if val < best {
                        best = val;
                        best_s = slot;
                    }
                }
                assert_eq!(n1[i], best_s);
                assert!((d1[i] - best).abs() <= 1e-12 * best.max(1.0));
            }
        }

        // Cosine in PrecisionMode::F64
        let mut x_cos = vec![0.0f64; n * d];
        for i in 0..n {
            x_cos[i * d] = 1.0;
            x_cos[i * d + 1] = (i as f64) * 1e-5;
            x_cos[i * d + 2] = ((i % 7) as f64) * 0.1;
        }
        x_cos[0..d].fill(0.0); // zero row
        let prep = CosinePrep::from_f64_vec(x_cos, n, d, true, true);
        let ctx_cos = fac
            .create_context_with_mode(
                n,
                d,
                MetricKind::Cosine,
                &[],
                Some(&prep),
                1e-3,
                PrecisionMode::F64,
            )
            .expect("F64 Cosine context");
        assert_eq!(ctx_cos.precision_mode(), PrecisionMode::F64);
        assert!(!ctx_cos.uses_f32_gemm());
        let rows: Vec<usize> = (0..n).collect();
        let cols = [0usize, 1, 2, 15];
        let mut sub = vec![0.0f64; n * cols.len()];
        ctx_cos
            .eval_submatrix_f64(&rows, &cols, None, &mut sub)
            .expect("eval_submatrix cosine");
        for (ri, &r) in rows.iter().enumerate() {
            for (cj, &c) in cols.iter().enumerate() {
                let got = sub[ri * cols.len() + cj];
                let exp = if r == c {
                    0.0
                } else {
                    let hc = prep.half_chord_pair(r, c);
                    if prep.cosine_pair(r, c) <= 1e-3 {
                        (hc * hc).clamp(0.0, 2.0)
                    } else {
                        prep.cosine_pair(r, c)
                    }
                };
                assert!(
                    (got - exp).abs() <= 1e-12,
                    "r={r} c={c} got={got} exp={exp}"
                );
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_precision_mode_f32_uncentered_skips_centering_and_repair() {
        if !cuda_available() {
            return;
        }
        let fac = CudaGpuFactory;
        let n = 64usize;
        let d = 64usize;

        // 1e6 DC offset with tiny 1e-3 deltas: F32Uncentered skips centering and repair,
        // whereas F32Centered repairs accurately.
        let mut x = vec![1_000_000.0f64; n * d];
        for i in 0..n {
            x[i * d] += (i as f64) * 1e-3;
        }
        let ctx_unc = fac
            .create_context_with_mode(
                n,
                d,
                MetricKind::SqEuclidean,
                &x,
                None,
                0.25,
                PrecisionMode::F32Uncentered,
            )
            .expect("F32Uncentered ctx");
        assert_eq!(ctx_unc.precision_mode(), PrecisionMode::F32Uncentered);
        assert!(ctx_unc.uses_f32_gemm());

        let mut col0_unc = vec![0.0f64; n];
        ctx_unc.eval_col_f64(0, &mut col0_unc).expect("eval_col unc");
        // Since 1e6 + i*1e-3 rounds identically in f32 (1e6 ulp ~ 0.0625), uncentered f32 gives 0.0
        assert_eq!(col0_unc[1], 0.0);

        let thr = L2GemmContext::cancellation_threshold(d, true);
        let ctx_cen = fac
            .create_context_with_mode(
                n,
                d,
                MetricKind::SqEuclidean,
                &x,
                None,
                thr,
                PrecisionMode::F32Centered,
            )
            .expect("F32Centered ctx");
        let mut col0_cen = vec![0.0f64; n];
        ctx_cen.eval_col_f64(0, &mut col0_cen).expect("eval_col cen");
        assert!((col0_cen[1] - 1e-6).abs() <= 1e-12);

        // Cosine tiny angle under F32Uncentered skips repair
        let mut x_cos = vec![0.0f64; n * d];
        for i in 0..n {
            x_cos[i * d] = 1.0;
            x_cos[i * d + 1] = (i as f64) * 1e-6;
        }
        let prep = CosinePrep::from_f64_vec(x_cos, n, d, true, false);
        let ctx_cos_unc = fac
            .create_context_with_mode(
                n,
                d,
                MetricKind::Cosine,
                &[],
                Some(&prep),
                1e-3,
                PrecisionMode::F32Uncentered,
            )
            .expect("F32Uncentered cosine");
        let mut sub = vec![0.0f64; 1];
        ctx_cos_unc
            .eval_submatrix_f64(&[0], &[1], None, &mut sub)
            .expect("submatrix cosine unc");
        // Without repair, f32 dot(1.0, 1.0) == 1.0 so distance collapses to 0.0
        assert_eq!(sub[0], 0.0);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_cosine_small_angle_half_chord_and_zero_norm_repair() {
        if !cuda_available() {
            return;
        }
        let fac = CudaGpuFactory;
        let n = 16usize;
        let d = 64usize;
        let mut x = vec![0.0f64; n * d];
        x[0 * d] = 1.0; // reference unit vector
        x[1 * d] = 1.0;
        x[1 * d + 1] = 1e-6; // angle ~ 1e-6 => half-chord^2 = 0.5 * 1e-12
        x[2 * d] = 1.0;
        x[2 * d + 1] = 1e-8; // angle ~ 1e-8 => half-chord^2 = 0.5 * 1e-16
        // row 3 is zero vector
        for i in 4..n {
            x[i * d + (i % d)] = 1.0;
        }

        let prep = CosinePrep::from_f64_vec(x, n, d, true, true);
        for mode in [PrecisionMode::F32Centered, PrecisionMode::F64] {
            let ctx = fac
                .create_context_with_mode(n, d, MetricKind::Cosine, &[], Some(&prep), 1e-3, mode)
                .expect("Cosine ctx");
            let mut sub = vec![0.0f64; 4];
            ctx.eval_submatrix_f64(&[0], &[0, 1, 2, 3], None, &mut sub)
                .expect("eval_submatrix");
            assert_eq!(sub[0], 0.0);
            let hc1 = prep.half_chord_pair(0, 1);
            let hc2 = prep.half_chord_pair(0, 2);
            assert!((sub[1] - hc1 * hc1).abs() <= 1e-18);
            assert!((sub[2] - hc2 * hc2).abs() <= 1e-20);
            assert!(sub[1] > 4e-13 && sub[2] > 4e-17);
            assert_eq!(sub[3], 1.0);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_eval_submatrix_metric_override_and_small_tile_guard() {
        if !cuda_available() {
            return;
        }
        let fac = CudaGpuFactory;
        let n = 12usize;
        let d = 64usize;
        // Identical rows -> 100% of off-diagonal pairs trigger cancellation repair
        let mut x = vec![1.0f64; n * d];
        x[10 * d] = 5.0;

        let ctx_sq = fac
            .create_context_with_mode(
                n,
                d,
                MetricKind::SqEuclidean,
                &x,
                None,
                0.25,
                PrecisionMode::Auto,
            )
            .expect("SqEuclidean ctx");

        // Valid SqEuclidean -> Euclidean metric_override (within Higham f32 bound <= 1e-4)
        let mut out_l2 = vec![0.0f64; 2];
        ctx_sq
            .eval_submatrix_f64(&[0, 1], &[10], Some(MetricKind::Euclidean), &mut out_l2)
            .expect("valid SqEuclidean -> Euclidean override");
        assert!((out_l2[0] - 4.0).abs() <= 1e-4, "got {}", out_l2[0]);
        assert!((out_l2[1] - 4.0).abs() <= 1e-4, "got {}", out_l2[1]);

        // Incompatible SqEuclidean -> Cosine metric_override must return None
        let mut out_bad = vec![0.0f64; 2];
        assert!(ctx_sq
            .eval_submatrix_f64(&[0, 1], &[10], Some(MetricKind::Cosine), &mut out_bad)
            .is_none());

        // Small tiles (1x1, 2x1, 1x3) with 100% flagged identical rows must NOT trigger FM_CUDA_ERR_HIGH_REPAIR
        let mut t11 = vec![0.0f64; 1];
        ctx_sq
            .eval_submatrix_f64(&[0], &[1], None, &mut t11)
            .expect("1x1 identical-row tile succeeds");
        assert_eq!(t11[0], 0.0);

        let mut t21 = vec![0.0f64; 2];
        ctx_sq
            .eval_submatrix_f64(&[0, 2], &[1], None, &mut t21)
            .expect("2x1 identical-row tile succeeds");
        assert_eq!(t21, vec![0.0, 0.0]);

        let mut t13 = vec![0.0f64; 3];
        ctx_sq
            .eval_submatrix_f64(&[0], &[1, 2, 3], None, &mut t13)
            .expect("1x3 identical-row tile succeeds");
        assert_eq!(t13, vec![0.0, 0.0, 0.0]);

        // Cosine -> Euclidean override must return None
        let prep = CosinePrep::from_f64_vec(x, n, d, true, true);
        let ctx_cos = fac
            .create_context_with_mode(
                n,
                d,
                MetricKind::Cosine,
                &[],
                Some(&prep),
                1e-3,
                PrecisionMode::Auto,
            )
            .expect("Cosine ctx");
        assert!(ctx_cos
            .eval_submatrix_f64(&[0], &[1], Some(MetricKind::Euclidean), &mut t11)
            .is_none());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_outlier_condition_ratio_fallback() {
        if !cuda_available() {
            return;
        }
        let fac = CudaGpuFactory;
        let n = 32usize;
        let d = 64usize;
        let mut x = vec![0.0f64; n * d];
        for i in 0..n {
            x[i * d] = ((i % 3) as f64) - 1.0;
        }
        // Symmetric extreme outliers so mu=0 and max_norm / med_norm > 1e4
        x[0] = 1e5;
        x[d] = -1e5;

        assert!(fac
            .create_context_with_mode(
                n,
                d,
                MetricKind::Euclidean,
                &x,
                None,
                0.25,
                PrecisionMode::Auto,
            )
            .is_none());
        assert!(fac
            .create_context_with_mode(
                n,
                d,
                MetricKind::SqEuclidean,
                &x,
                None,
                0.25,
                PrecisionMode::F32Centered,
            )
            .is_none());
        // PrecisionMode::F64 handles extreme outlier without f32 fallback
        assert!(fac
            .create_context_with_mode(
                n,
                d,
                MetricKind::Euclidean,
                &x,
                None,
                1e-3,
                PrecisionMode::F64,
            )
            .is_some());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_batched_swap_delta_direct_hi_parity() {
        if !cuda_available() {
            return;
        }
        let fac = CudaGpuFactory;
        let n = 64usize;
        let d = 64usize;
        let k = 6usize;
        let mut x = vec![0.0f64; n * d];
        let mut state = 4242u64;
        for v in &mut x {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
        }
        let ctx = fac
            .create_context_with_mode(
                n,
                d,
                MetricKind::Euclidean,
                &x,
                None,
                L2GemmContext::cancellation_threshold(d, false),
                PrecisionMode::F64,
            )
            .expect("F64 ctx");

        let meds: Vec<usize> = (0..k).collect();
        let (n1, _n2, d1, d2) = ctx.nearest_two_f64(&meds).expect("nearest_two");
        let weights: Vec<f64> = (0..n).map(|i| 1.0 + (i % 3) as f64 * 0.5).collect();
        let mut rem_losses = vec![0.0f64; k];
        for o in 0..n {
            rem_losses[n1[o]] += weights[o] * (d2[o] - d1[o]);
        }
        let cands = [6usize, 11, 25, 49];

        let deltas_fast = ctx
            .batched_swap_delta_matrix_f64(
                &meds,
                &cands,
                &n1,
                &d1,
                &d2,
                &weights,
                &rem_losses,
                false,
            )
            .expect("direct_hi=false");
        let deltas_direct = ctx
            .batched_swap_delta_matrix_f64(
                &meds,
                &cands,
                &n1,
                &d1,
                &d2,
                &weights,
                &rem_losses,
                true,
            )
            .expect("direct_hi=true");
        assert_eq!(deltas_fast.len(), deltas_direct.len());
        for (a, b) in deltas_fast.iter().zip(deltas_direct.iter()) {
            assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0));
        }

        // Verify against CPU reference
        for (j, &c) in cands.iter().enumerate() {
            for s in 0..k {
                let mut ref_delta = 0.0f64;
                for o in 0..n {
                    let mut sq = 0.0f64;
                    for u in 0..d {
                        let diff = x[o * d + u] - x[c * d + u];
                        sq += diff * diff;
                    }
                    let doc = if o == c { 0.0 } else { sq.sqrt() };
                    let new_d = if n1[o] == s {
                        doc.min(d2[o])
                    } else {
                        doc.min(d1[o])
                    };
                    ref_delta += weights[o] * (new_d - d1[o]);
                }
                assert!((deltas_fast[j * k + s] - ref_delta).abs() <= 1e-11 * ref_delta.abs().max(1.0));
            }
        }
    }
}
