// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Distance providers, scale-safe cosine normalization, guarded centered f32 GEMM + f64 repair,
//! and Rayon-parallel evaluation kernels.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use rayon::prelude::*;

use crate::gpu::GpuDistanceAccel;

use crate::simd::{
    col_cosine_chunk_f64, col_l2_chunk_f64, dot_f64, gemm_nt_f32_tile, gemm_nt_f64_tile,
    half_chord_f64, l1_f64, l2_f64, l2_sq_f64, l2_tile_nt_f64, linf_f64,
};
use crate::types::{AssumptionClass, FastMedoidError, MetricKind, PrecisionMode};
use crate::validation::{validate_features_f64, ValidatedFeatures};

const FALLBACK_RAM_BYTES: u64 = 1_610_612_736; // 1.5 GiB

/// Query OS available physical RAM in bytes without external crates (`BUG-S3-02b`).
pub fn os_available_ram_bytes() -> u64 {
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        // SAFETY: `dw_length` is initialized to the struct size and `status` is valid for writes.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status as *mut MemoryStatusEx) };
        if ok != 0 && status.ull_avail_phys > 0 {
            return status.ull_avail_phys;
        }
        FALLBACK_RAM_BYTES
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(contents) = std::fs::read_to_string("/proc/meminfo") {
            let mut mem_free_kb: Option<u64> = None;
            for line in contents.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        if kb > 0 {
                            return kb.saturating_mul(1024);
                        }
                    }
                } else if mem_free_kb.is_none() {
                    if let Some(rest) = line.strip_prefix("MemFree:") {
                        mem_free_kb = rest
                            .split_whitespace()
                            .next()
                            .and_then(|s| s.parse::<u64>().ok());
                    }
                }
            }
            if let Some(kb) = mem_free_kb {
                if kb > 0 {
                    return kb.saturating_mul(1024);
                }
            }
        }
        FALLBACK_RAM_BYTES
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        FALLBACK_RAM_BYTES
    }
}

/// Scale-safe `f64` unit-normalized vectors and deterministic zero-norm mask for `cosine`.
#[derive(Debug, Clone)]
pub struct CosinePrep {
    pub u64_data: Vec<f64>,
    pub u32_data: Vec<f32>,
    pub repair_enabled: bool,
    pub zero_mask: Vec<bool>,
    pub n: usize,
    pub d: usize,
}

#[inline]
pub(crate) fn cosine_dist_from_dot(u: &[f64], v: &[f64], dot: f64) -> f64 {
    let d_cos = (1.0 - dot.clamp(-1.0, 1.0)).clamp(0.0, 2.0);
    if d_cos <= 1e-3 {
        (0.5 * l2_sq_f64(u, v).max(0.0)).clamp(0.0, 2.0)
    } else {
        d_cos
    }
}

impl CosinePrep {
    /// Prepare scale-safe `f64` unit vectors matching `simd_kernels._prepare_cosine_unit`.
    pub fn from_f64_slice(x: &[f64], n: usize, d: usize) -> Self {
        Self::from_f64_vec(x.to_vec(), n, d, false, false)
    }

    /// Normalize owned `x` in-place into unit-normalized `u64_data` (avoiding $16nd$ allocation),
    /// optionally building uncentered `u32_data` for Higham-repaired `f32` GEMM.
    pub fn from_f64_vec(
        mut x: Vec<f64>,
        n: usize,
        d: usize,
        build_f32: bool,
        repair_enabled: bool,
    ) -> Self {
        let mut zero_mask = vec![false; n];
        if n > 0 && d > 0 {
            x.par_chunks_mut(d)
                .zip(zero_mask.par_iter_mut())
                .for_each(|(u_row, z_flag)| {
                    let mut max_abs = 0.0f64;
                    for &v in u_row.iter() {
                        let av = v.abs();
                        if av > max_abs {
                            max_abs = av;
                        }
                    }
                    if max_abs == 0.0 {
                        *z_flag = true;
                        u_row.fill(0.0);
                        return;
                    }
                    let inv_max = 1.0 / max_abs;
                    let mut sq_scaled = 0.0f64;
                    for dst in u_row.iter_mut() {
                        let s = *dst * inv_max;
                        *dst = s;
                        sq_scaled += s * s;
                    }
                    let norm_scaled = sq_scaled.sqrt();
                    let is_zero = (max_abs <= 1e-10) && (max_abs * norm_scaled <= 1e-15)
                        || norm_scaled == 0.0;
                    if is_zero {
                        *z_flag = true;
                        u_row.fill(0.0);
                    } else {
                        let inv_norm = 1.0 / norm_scaled;
                        for dst in u_row.iter_mut() {
                            *dst *= inv_norm;
                        }
                    }
                });
        }

        let u32_data = if build_f32 && n > 0 && d > 0 {
            x.par_iter().map(|&v| v as f32).collect()
        } else {
            Vec::new()
        };

        Self {
            u64_data: x,
            u32_data,
            repair_enabled,
            zero_mask,
            n,
            d,
        }
    }

    #[inline]
    pub fn row(&self, i: usize) -> &[f64] {
        &self.u64_data[i * self.d..(i + 1) * self.d]
    }

    #[inline]
    pub fn cosine_pair(&self, i: usize, j: usize) -> f64 {
        if i == j {
            return 0.0;
        }
        let zi = self.zero_mask[i];
        let zj = self.zero_mask[j];
        if zi || zj {
            return if zi && zj { 0.0 } else { 1.0 };
        }
        let dot = dot_f64(self.row(i), self.row(j));
        cosine_dist_from_dot(self.row(i), self.row(j), dot)
    }

    #[inline]
    pub fn half_chord_pair(&self, i: usize, j: usize) -> f64 {
        if i == j {
            return 0.0;
        }
        let zi = self.zero_mask[i];
        let zj = self.zero_mask[j];
        if zi || zj {
            return if zi && zj { 0.0 } else { 1.0 };
        }
        half_chord_f64(self.row(i), self.row(j))
    }

    /// Evaluate `(rows x cols)` cosine distance tile using uncentered `f32` GEMM + sparse `f64`
    /// half-chord repair (`1 - dot <= 1e-3`).
    pub fn eval_tile_into(
        &self,
        rows: &[usize],
        cols: &[usize],
        same_space: bool,
        out_row_major: &mut [f64],
    ) {
        let m = rows.len();
        let b = cols.len();
        if m == 0 || b == 0 {
            return;
        }
        let d = self.d;
        let mut b_buf = vec![0.0f32; b * d];
        for (cj, &c) in cols.iter().enumerate() {
            b_buf[cj * d..(cj + 1) * d].copy_from_slice(&self.u32_data[c * d..(c + 1) * d]);
        }

        let r_blk = 128usize;
        out_row_major
            .par_chunks_mut(r_blk * b)
            .enumerate()
            .for_each_init(
                || {
                    (
                        vec![0.0f32; r_blk * d],
                        vec![0.0f32; r_blk * b],
                        Vec::<(usize, usize)>::new(),
                        Vec::<f64>::new(),
                        None::<Vec<f64>>,
                    )
                },
                |(a_buf, g_buf, flagged, a_buf_f64, b_buf_f64), (bi, out_chunk)| {
                    let r0 = bi * r_blk;
                    let m_len = out_chunk.len() / b;
                    for ri in 0..m_len {
                        let r = rows[r0 + ri];
                        a_buf[ri * d..(ri + 1) * d]
                            .copy_from_slice(&self.u32_data[r * d..(r + 1) * d]);
                    }
                    gemm_nt_f32_tile(
                        &a_buf[..m_len * d],
                        &b_buf,
                        &mut g_buf[..m_len * b],
                        m_len,
                        b,
                        d,
                    );
                    flagged.clear();
                    for ri in 0..m_len {
                        let r = rows[r0 + ri];
                        let zr = self.zero_mask[r];
                        let out_row = &mut out_chunk[ri * b..(ri + 1) * b];
                        let g_row = &g_buf[ri * b..(ri + 1) * b];
                        for (cj, &c) in cols.iter().enumerate() {
                            if same_space && r == c {
                                out_row[cj] = 0.0;
                            } else if zr || self.zero_mask[c] {
                                out_row[cj] = if zr && self.zero_mask[c] { 0.0 } else { 1.0 };
                            } else {
                                let g = g_row[cj];
                                let dot = (g as f64).clamp(-1.0, 1.0);
                                let d_cos = (1.0 - dot).clamp(0.0, 2.0);
                                if self.repair_enabled && (!g.is_finite() || d_cos <= 1e-3) {
                                    flagged.push((ri, cj));
                                } else {
                                    out_row[cj] = d_cos;
                                }
                            }
                        }
                    }
                    let tile_elems = m_len * b;
                    if tile_elems >= 16 && flagged.len() * 4 > tile_elems {
                        let b_f64 = b_buf_f64.get_or_insert_with(|| {
                            let mut buf = vec![0.0f64; b * d];
                            for (cj, &c) in cols.iter().enumerate() {
                                buf[cj * d..(cj + 1) * d].copy_from_slice(self.row(c));
                            }
                            buf
                        });
                        if a_buf_f64.len() < m_len * d {
                            a_buf_f64.resize(m_len * d, 0.0);
                        }
                        for ri in 0..m_len {
                            let r = rows[r0 + ri];
                            a_buf_f64[ri * d..(ri + 1) * d].copy_from_slice(self.row(r));
                        }
                        gemm_nt_f64_tile(
                            &a_buf_f64[..m_len * d],
                            b_f64,
                            out_chunk,
                            m_len,
                            b,
                            d,
                        );
                        for ri in 0..m_len {
                            let r = rows[r0 + ri];
                            let zr = self.zero_mask[r];
                            let out_row = &mut out_chunk[ri * b..(ri + 1) * b];
                            for (cj, &c) in cols.iter().enumerate() {
                                if same_space && r == c {
                                    out_row[cj] = 0.0;
                                } else if zr || self.zero_mask[c] {
                                    out_row[cj] = if zr && self.zero_mask[c] { 0.0 } else { 1.0 };
                                } else {
                                    out_row[cj] =
                                        cosine_dist_from_dot(self.row(r), self.row(c), out_row[cj]);
                                }
                            }
                        }
                    } else {
                        for &(ri, cj) in flagged.iter() {
                            let r = rows[r0 + ri];
                            let c = cols[cj];
                            let hc = self.half_chord_pair(r, c);
                            out_chunk[ri * b + cj] = (hc * hc).clamp(0.0, 2.0);
                        }
                    }
                },
            );
    }
}

/// Cross-dataset cosine evaluation for `pairwise_distances(X_a, X_b, metric="cosine")`.
pub fn cosine_pair_cross(prep_a: &CosinePrep, i: usize, prep_b: &CosinePrep, j: usize) -> f64 {
    let zi = prep_a.zero_mask[i];
    let zj = prep_b.zero_mask[j];
    if zi || zj {
        return if zi && zj { 0.0 } else { 1.0 };
    }
    let dot = dot_f64(prep_a.row(i), prep_b.row(j));
    cosine_dist_from_dot(prep_a.row(i), prep_b.row(j), dot)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_sq_f64_1x4_avx2(
    r: &[f64],
    c0: &[f64],
    c1: &[f64],
    c2: &[f64],
    c3: &[f64],
) -> [f64; 4] {
    use std::arch::x86_64::*;
    let d = r.len();
    let pr = r.as_ptr();
    let p0 = c0.as_ptr();
    let p1 = c1.as_ptr();
    let p2 = c2.as_ptr();
    let p3 = c3.as_ptr();
    let mut a0 = _mm256_setzero_pd();
    let mut a1 = _mm256_setzero_pd();
    let mut a2 = _mm256_setzero_pd();
    let mut a3 = _mm256_setzero_pd();
    let mut u = 0usize;
    while u + 4 <= d {
        let vr = _mm256_loadu_pd(pr.add(u));
        let d0 = _mm256_sub_pd(vr, _mm256_loadu_pd(p0.add(u)));
        let d1 = _mm256_sub_pd(vr, _mm256_loadu_pd(p1.add(u)));
        let d2 = _mm256_sub_pd(vr, _mm256_loadu_pd(p2.add(u)));
        let d3 = _mm256_sub_pd(vr, _mm256_loadu_pd(p3.add(u)));
        a0 = _mm256_fmadd_pd(d0, d0, a0);
        a1 = _mm256_fmadd_pd(d1, d1, a1);
        a2 = _mm256_fmadd_pd(d2, d2, a2);
        a3 = _mm256_fmadd_pd(d3, d3, a3);
        u += 4;
    }
    let s01 = _mm256_hadd_pd(a0, a1);
    let s23 = _mm256_hadd_pd(a2, a3);
    let lo = _mm256_permute2f128_pd::<0x20>(s01, s23);
    let hi = _mm256_permute2f128_pd::<0x31>(s01, s23);
    let sum4 = _mm256_add_pd(lo, hi);
    let mut out = [0.0f64; 4];
    _mm256_storeu_pd(out.as_mut_ptr(), sum4);
    while u < d {
        let xr = *pr.add(u);
        let t0 = xr - *p0.add(u);
        let t1 = xr - *p1.add(u);
        let t2 = xr - *p2.add(u);
        let t3 = xr - *p3.add(u);
        out[0] += t0 * t0;
        out[1] += t1 * t1;
        out[2] += t2 * t2;
        out[3] += t3 * t3;
        u += 1;
    }
    out
}

/// Compute `4` squared Euclidean distances sharing row `r` so `r` stays hot in registers/L1.
#[inline]
pub(crate) fn l2_sq_f64_1x4(
    r: &[f64],
    c0: &[f64],
    c1: &[f64],
    c2: &[f64],
    c3: &[f64],
) -> [f64; 4] {
    debug_assert_eq!(r.len(), c0.len());
    debug_assert_eq!(r.len(), c1.len());
    debug_assert_eq!(r.len(), c2.len());
    debug_assert_eq!(r.len(), c3.len());
    #[cfg(target_arch = "x86_64")]
    {
        if r.len() >= 4 && crate::simd::simd_avx2_fma_supported() {
            return unsafe { l2_sq_f64_1x4_avx2(r, c0, c1, c2, c3) };
        }
    }
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    for u in 0..r.len() {
        let xr = r[u];
        let d0 = xr - c0[u];
        let d1 = xr - c1[u];
        let d2 = xr - c2[u];
        let d3 = xr - c3[u];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    [s0, s1, s2, s3]
}

/// Guarded centered `f32` (or uncentered `f32` / `f64` GEMM) context for L2/SqL2.
#[derive(Debug, Clone)]
pub struct L2GemmContext {
    pub n: usize,
    pub d: usize,
    pub centered: bool,
    pub repair_enabled: bool,
    pub use_f32: bool,
    pub x_work_f32: Vec<f32>,
    pub s_f32: Vec<f32>,
    pub x_work_f64: Vec<f64>,
    pub s_f64: Vec<f64>,
    pub cancel_thr: f64,
    pub fallback_to_simd_f64: bool,
}

impl L2GemmContext {
    /// Return Higham pairwise cancellation threshold matching `gemm_tiled._cancellation_threshold`.
    pub fn cancellation_threshold(d: usize, use_f32: bool) -> f64 {
        if use_f32 {
            let u = (f32::EPSILON as f64) * 0.5;
            ((2 * d + 8) as f64 * u / 1e-4).clamp(0.05, 0.25)
        } else {
            let u = f64::EPSILON * 0.5;
            ((2 * d + 8) as f64 * u / 1e-11).clamp(1e-3, 0.25)
        }
    }

    pub fn new(x_raw: &[f64], n: usize, d: usize, mode: PrecisionMode, input_is_f32: bool) -> Self {
        let mut centered = true;
        let mut repair_enabled = true;
        let use_f32 = mode.allows_f32_gemm(d, input_is_f32, false);
        if matches!(mode, PrecisionMode::F32Uncentered) {
            centered = false;
            repair_enabled = false;
        }

        if n == 0 || d == 0 {
            return Self {
                n,
                d,
                centered,
                repair_enabled,
                use_f32: false,
                x_work_f32: Vec::new(),
                s_f32: Vec::new(),
                x_work_f64: Vec::new(),
                s_f64: Vec::new(),
                cancel_thr: Self::cancellation_threshold(d, false),
                fallback_to_simd_f64: true,
            };
        }

        let fallback = || Self {
            n,
            d,
            centered,
            repair_enabled,
            use_f32: false,
            x_work_f32: Vec::new(),
            s_f32: Vec::new(),
            x_work_f64: Vec::new(),
            s_f64: Vec::new(),
            cancel_thr: Self::cancellation_threshold(d, false),
            fallback_to_simd_f64: true,
        };

        let (max_raw, mu_opt) = if centered {
            let n_tasks = if n.saturating_mul(d) < 16_384 {
                1
            } else {
                rayon::current_num_threads().max(1).min(n)
            };
            let base = n / n_tasks;
            let rem = n % n_tasks;
            let partials: Vec<(f64, Vec<f64>)> = (0..n_tasks)
                .into_par_iter()
                .map(|tid| {
                    let r0 = tid * base + tid.min(rem);
                    let r1 = r0 + base + usize::from(tid < rem);
                    let mut local_max = 0.0f64;
                    let mut local_mu = vec![0.0f64; d];
                    for i in r0..r1 {
                        let row = &x_raw[i * d..(i + 1) * d];
                        for u in 0..d {
                            let v = row[u];
                            let av = v.abs();
                            if av > local_max {
                                local_max = av;
                            }
                            local_mu[u] += v;
                        }
                    }
                    (local_max, local_mu)
                })
                .collect();
            let mut max_raw = 0.0f64;
            let mut mu = vec![0.0f64; d];
            for (lmax, lmu) in partials {
                if lmax > max_raw {
                    max_raw = lmax;
                }
                for u in 0..d {
                    mu[u] += lmu[u];
                }
            }
            let inv_n = 1.0 / (n as f64);
            for m in &mut mu {
                *m *= inv_n;
            }
            (max_raw, Some(mu))
        } else {
            let max_raw = x_raw
                .par_chunks(4096)
                .map(|ch| {
                    let mut lm = 0.0f64;
                    for &v in ch {
                        let av = v.abs();
                        if av > lm {
                            lm = av;
                        }
                    }
                    lm
                })
                .reduce(|| 0.0f64, |a, b| if b > a { b } else { a });
            (max_raw, None)
        };
        if repair_enabled && max_raw > 1e150 {
            return fallback();
        }

        let cancel_thr = Self::cancellation_threshold(d, use_f32);
        if use_f32 {
            const ROW_BLK: usize = 64;
            let mut x_work_f32 = vec![0.0f32; n * d];
            let mut s_f32 = vec![0.0f32; n];
            let mu_slice = mu_opt.as_deref();
            if repair_enabled {
                let mut row_norms = vec![0.0f64; n];
                let max_abs = x_work_f32
                    .par_chunks_mut(ROW_BLK * d)
                    .zip(s_f32.par_chunks_mut(ROW_BLK))
                    .zip(row_norms.par_chunks_mut(ROW_BLK))
                    .enumerate()
                    .fold(
                        || 0.0f64,
                        |mut lmax, (bi, ((x_blk, s_blk), rn_blk))| {
                            let r0 = bi * ROW_BLK;
                            let m_len = s_blk.len();
                            for local_i in 0..m_len {
                                let i = r0 + local_i;
                                let src = &x_raw[i * d..(i + 1) * d];
                                let dst_f32 = &mut x_blk[local_i * d..(local_i + 1) * d];
                                let mut norm_sq_f64 = 0.0f64;
                                let mut s_sum_f32 = 0.0f32;
                                if let Some(mu) = mu_slice {
                                    for u in 0..d {
                                        let v = src[u] - mu[u];
                                        let av = v.abs();
                                        if av > lmax {
                                            lmax = av;
                                        }
                                        norm_sq_f64 += v * v;
                                        let vf32 = v as f32;
                                        dst_f32[u] = vf32;
                                        s_sum_f32 += vf32 * vf32;
                                    }
                                } else {
                                    for u in 0..d {
                                        let v = src[u];
                                        let av = v.abs();
                                        if av > lmax {
                                            lmax = av;
                                        }
                                        norm_sq_f64 += v * v;
                                        let vf32 = v as f32;
                                        dst_f32[u] = vf32;
                                        s_sum_f32 += vf32 * vf32;
                                    }
                                }
                                s_blk[local_i] = s_sum_f32;
                                rn_blk[local_i] = norm_sq_f64.max(0.0).sqrt();
                            }
                            lmax
                        },
                    )
                    .reduce(|| 0.0f64, |a, b| if b > a { b } else { a });

                if max_abs > 1e15 || (0.0 < max_abs && max_abs < 1e-15) {
                    return fallback();
                }
                let max_norm = row_norms.iter().copied().fold(0.0f64, f64::max);
                let mid = n / 2;
                let (_, med_ref, _) =
                    row_norms.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                let med_norm = *med_ref;
                if max_norm / med_norm.max(1e-12) > 1e4 {
                    return fallback();
                }
            } else {
                x_work_f32
                    .par_chunks_mut(ROW_BLK * d)
                    .zip(s_f32.par_chunks_mut(ROW_BLK))
                    .enumerate()
                    .for_each(|(bi, (x_blk, s_blk))| {
                        let r0 = bi * ROW_BLK;
                        let m_len = s_blk.len();
                        for local_i in 0..m_len {
                            let i = r0 + local_i;
                            let src = &x_raw[i * d..(i + 1) * d];
                            let dst_f32 = &mut x_blk[local_i * d..(local_i + 1) * d];
                            let mut s_sum_f32 = 0.0f32;
                            if let Some(mu) = mu_slice {
                                for u in 0..d {
                                    let vf32 = (src[u] - mu[u]) as f32;
                                    dst_f32[u] = vf32;
                                    s_sum_f32 += vf32 * vf32;
                                }
                            } else {
                                for u in 0..d {
                                    let vf32 = src[u] as f32;
                                    dst_f32[u] = vf32;
                                    s_sum_f32 += vf32 * vf32;
                                }
                            }
                            s_blk[local_i] = s_sum_f32;
                        }
                    });
            }

            Self {
                n,
                d,
                centered,
                repair_enabled,
                use_f32: true,
                x_work_f32,
                s_f32,
                x_work_f64: Vec::new(),
                s_f64: Vec::new(),
                cancel_thr,
                fallback_to_simd_f64: false,
            }
        } else {
            let mut xc64 = if let Some(ref mu) = mu_opt {
                let mut centered_buf = vec![0.0f64; n * d];
                centered_buf
                    .par_chunks_mut(d)
                    .enumerate()
                    .for_each(|(i, dst)| {
                        let src = &x_raw[i * d..(i + 1) * d];
                        for u in 0..d {
                            dst[u] = src[u] - mu[u];
                        }
                    });
                centered_buf
            } else {
                x_raw.to_vec()
            };

            let max_abs = xc64
                .par_chunks(4096)
                .map(|ch| {
                    let mut lm = 0.0f64;
                    for &v in ch {
                        let av = v.abs();
                        if av > lm {
                            lm = av;
                        }
                    }
                    lm
                })
                .reduce(|| 0.0f64, |a, b| if b > a { b } else { a });

            if repair_enabled && (max_abs > 1e15 || (0.0 < max_abs && max_abs < 1e-15)) {
                drop(xc64);
                return fallback();
            }

            if repair_enabled {
                let mut row_norms: Vec<f64> = xc64
                    .par_chunks(d)
                    .map(|row| dot_f64(row, row).max(0.0).sqrt())
                    .collect();
                let max_norm = row_norms.iter().copied().fold(0.0f64, f64::max);
                let mid = n / 2;
                let (_, med_ref, _) =
                    row_norms.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                let med_norm = *med_ref;
                if max_norm / med_norm.max(1e-12) > 1e4 {
                    drop(xc64);
                    return fallback();
                }
            }

            let s_f64: Vec<f64> = xc64
                .par_chunks(d)
                .map(|row| row.iter().map(|&v| v * v).sum())
                .collect();
            let _ = &mut xc64;
            Self {
                n,
                d,
                centered,
                repair_enabled,
                use_f32: false,
                x_work_f32: Vec::new(),
                s_f32: Vec::new(),
                x_work_f64: xc64,
                s_f64,
                cancel_thr,
                fallback_to_simd_f64: false,
            }
        }
    }

    /// Evaluate a tile `(rows x cols)` of Euclidean or SqEuclidean distances,
    /// applying Higham cancellation detection and sparse `f64` repair from `x_raw`.
    pub fn eval_tile_into(
        &self,
        x_raw: &[f64],
        rows: &[usize],
        cols: &[usize],
        squared: bool,
        same_space: bool,
        out_row_major: &mut [f64],
    ) {
        let m = rows.len();
        let b = cols.len();
        if m == 0 || b == 0 {
            return;
        }
        let d = self.d;

        if self.fallback_to_simd_f64 {
            if d >= 4 && m >= 2 && b >= 4 {
                let mut b_buf = vec![0.0f64; b * d];
                for (cj, &c) in cols.iter().enumerate() {
                    b_buf[cj * d..(cj + 1) * d].copy_from_slice(&x_raw[c * d..(c + 1) * d]);
                }
                let r_blk = 128usize;
                out_row_major
                    .par_chunks_mut(r_blk * b)
                    .enumerate()
                    .for_each_init(
                        || vec![0.0f64; r_blk * d],
                        |a_buf, (bi, out_chunk)| {
                            let r0 = bi * r_blk;
                            let m_len = out_chunk.len() / b;
                            for ri in 0..m_len {
                                let r = rows[r0 + ri];
                                a_buf[ri * d..(ri + 1) * d]
                                    .copy_from_slice(&x_raw[r * d..(r + 1) * d]);
                            }
                            l2_tile_nt_f64(
                                &a_buf[..m_len * d],
                                &b_buf,
                                out_chunk,
                                m_len,
                                b,
                                d,
                                squared,
                            );
                            if same_space {
                                for ri in 0..m_len {
                                    let r = rows[r0 + ri];
                                    for (cj, &c) in cols.iter().enumerate() {
                                        if r == c {
                                            out_chunk[ri * b + cj] = 0.0;
                                        }
                                    }
                                }
                            }
                        },
                    );
            } else {
                out_row_major
                    .par_chunks_mut(b)
                    .enumerate()
                    .for_each(|(ri, out_row)| {
                        let r = rows[ri];
                        let xr = &x_raw[r * d..(r + 1) * d];
                        for (cj, &c) in cols.iter().enumerate() {
                            if same_space && r == c {
                                out_row[cj] = 0.0;
                            } else {
                                let sq = l2_sq_f64(xr, &x_raw[c * d..(c + 1) * d]).max(0.0);
                                out_row[cj] = if squared { sq } else { sq.sqrt() };
                            }
                        }
                    });
            }
            return;
        }

        if self.use_f32 {
            let mut b_buf = vec![0.0f32; b * d];
            for (cj, &c) in cols.iter().enumerate() {
                b_buf[cj * d..(cj + 1) * d].copy_from_slice(&self.x_work_f32[c * d..(c + 1) * d]);
            }
            let thr = self.cancel_thr;
            let r_blk = 128usize;
            out_row_major
                .par_chunks_mut(r_blk * b)
                .enumerate()
                .for_each_init(
                    || {
                        (
                            vec![0.0f32; r_blk * d],
                            vec![0.0f32; r_blk * b],
                            Vec::<(usize, usize)>::new(),
                            Vec::<f64>::new(),
                            None::<Vec<f64>>,
                        )
                    },
                    |(a_buf, g_buf, flagged, a_buf_f64, b_buf_f64), (bi, out_chunk)| {
                        let r0 = bi * r_blk;
                        let m_len = out_chunk.len() / b;
                        for ri in 0..m_len {
                            let r = rows[r0 + ri];
                            a_buf[ri * d..(ri + 1) * d]
                                .copy_from_slice(&self.x_work_f32[r * d..(r + 1) * d]);
                        }
                        gemm_nt_f32_tile(
                            &a_buf[..m_len * d],
                            &b_buf,
                            &mut g_buf[..m_len * b],
                            m_len,
                            b,
                            d,
                        );
                        flagged.clear();
                        for ri in 0..m_len {
                            let r = rows[r0 + ri];
                            let sr = self.s_f32[r] as f64;
                            let out_row = &mut out_chunk[ri * b..(ri + 1) * b];
                            let g_row = &g_buf[ri * b..(ri + 1) * b];
                            for cj in 0..b {
                                let c = cols[cj];
                                if same_space && r == c {
                                    out_row[cj] = 0.0;
                                    continue;
                                }
                                let sc = self.s_f32[c] as f64;
                                let sum_s = sr + sc;
                                let g = g_row[cj] as f64;
                                let d2 = (sum_s - 2.0 * g).max(0.0);
                                if self.repair_enabled
                                    && (!d2.is_finite() || !sum_s.is_finite() || d2 <= thr * sum_s)
                                {
                                    flagged.push((ri, cj));
                                } else {
                                    out_row[cj] = if squared { d2 } else { d2.sqrt() };
                                }
                            }
                        }
                        let tile_elems = m_len * b;
                        if tile_elems >= 16 && flagged.len() * 4 > tile_elems {
                            if d >= 4 && m_len >= 2 && b >= 4 {
                                let b_f64 = b_buf_f64.get_or_insert_with(|| {
                                    let mut buf = vec![0.0f64; b * d];
                                    for (cj, &c) in cols.iter().enumerate() {
                                        buf[cj * d..(cj + 1) * d]
                                            .copy_from_slice(&x_raw[c * d..(c + 1) * d]);
                                    }
                                    buf
                                });
                                if a_buf_f64.len() < m_len * d {
                                    a_buf_f64.resize(m_len * d, 0.0);
                                }
                                for ri in 0..m_len {
                                    let r = rows[r0 + ri];
                                    a_buf_f64[ri * d..(ri + 1) * d]
                                        .copy_from_slice(&x_raw[r * d..(r + 1) * d]);
                                }
                                l2_tile_nt_f64(
                                    &a_buf_f64[..m_len * d],
                                    b_f64,
                                    out_chunk,
                                    m_len,
                                    b,
                                    d,
                                    squared,
                                );
                                if same_space {
                                    for ri in 0..m_len {
                                        let r = rows[r0 + ri];
                                        for (cj, &c) in cols.iter().enumerate() {
                                            if r == c {
                                                out_chunk[ri * b + cj] = 0.0;
                                            }
                                        }
                                    }
                                }
                            } else {
                                for ri in 0..m_len {
                                    let r = rows[r0 + ri];
                                    let xr = &x_raw[r * d..(r + 1) * d];
                                    for (cj, &c) in cols.iter().enumerate() {
                                        if same_space && r == c {
                                            out_chunk[ri * b + cj] = 0.0;
                                        } else {
                                            let sq = l2_sq_f64(xr, &x_raw[c * d..(c + 1) * d])
                                                .max(0.0);
                                            out_chunk[ri * b + cj] =
                                                if squared { sq } else { sq.sqrt() };
                                        }
                                    }
                                }
                            }
                        } else {
                            let mut f_idx = 0usize;
                            let f_len = flagged.len();
                            while f_idx < f_len {
                                let ri = flagged[f_idx].0;
                                let r = rows[r0 + ri];
                                let xr = &x_raw[r * d..(r + 1) * d];
                                let mut f_end = f_idx + 1;
                                while f_end < f_len && flagged[f_end].0 == ri {
                                    f_end += 1;
                                }
                                let row_off = ri * b;
                                while f_idx + 4 <= f_end {
                                    let cj0 = flagged[f_idx].1;
                                    let cj1 = flagged[f_idx + 1].1;
                                    let cj2 = flagged[f_idx + 2].1;
                                    let cj3 = flagged[f_idx + 3].1;
                                    let c0 = cols[cj0];
                                    let c1 = cols[cj1];
                                    let c2 = cols[cj2];
                                    let c3 = cols[cj3];
                                    let sqs = l2_sq_f64_1x4(
                                        xr,
                                        &x_raw[c0 * d..(c0 + 1) * d],
                                        &x_raw[c1 * d..(c1 + 1) * d],
                                        &x_raw[c2 * d..(c2 + 1) * d],
                                        &x_raw[c3 * d..(c3 + 1) * d],
                                    );
                                    let v0 = sqs[0].max(0.0);
                                    let v1 = sqs[1].max(0.0);
                                    let v2 = sqs[2].max(0.0);
                                    let v3 = sqs[3].max(0.0);
                                    out_chunk[row_off + cj0] = if squared { v0 } else { v0.sqrt() };
                                    out_chunk[row_off + cj1] = if squared { v1 } else { v1.sqrt() };
                                    out_chunk[row_off + cj2] = if squared { v2 } else { v2.sqrt() };
                                    out_chunk[row_off + cj3] = if squared { v3 } else { v3.sqrt() };
                                    f_idx += 4;
                                }
                                while f_idx < f_end {
                                    let cj = flagged[f_idx].1;
                                    let c = cols[cj];
                                    let sq = l2_sq_f64(xr, &x_raw[c * d..(c + 1) * d]).max(0.0);
                                    out_chunk[row_off + cj] = if squared { sq } else { sq.sqrt() };
                                    f_idx += 1;
                                }
                            }
                        }
                    },
                );
        } else {
            let mut a_buf = vec![0.0f64; m * d];
            for (ri, &r) in rows.iter().enumerate() {
                a_buf[ri * d..(ri + 1) * d].copy_from_slice(&self.x_work_f64[r * d..(r + 1) * d]);
            }
            let mut b_buf = vec![0.0f64; b * d];
            for (cj, &c) in cols.iter().enumerate() {
                b_buf[cj * d..(cj + 1) * d].copy_from_slice(&self.x_work_f64[c * d..(c + 1) * d]);
            }
            gemm_nt_f64_tile(&a_buf, &b_buf, out_row_major, m, b, d);

            let thr = self.cancel_thr;
            let mut flagged: Vec<(usize, usize)> = Vec::new();
            for ri in 0..m {
                let r = rows[ri];
                let sr = self.s_f64[r];
                for cj in 0..b {
                    let c = cols[cj];
                    if same_space && r == c {
                        out_row_major[ri * b + cj] = 0.0;
                        continue;
                    }
                    let sc = self.s_f64[c];
                    let sum_s = sr + sc;
                    let g = out_row_major[ri * b + cj];
                    let d2 = (sum_s - 2.0 * g).max(0.0);
                    if self.repair_enabled
                        && (!d2.is_finite() || !sum_s.is_finite() || d2 <= thr * sum_s)
                    {
                        flagged.push((ri, cj));
                    } else {
                        out_row_major[ri * b + cj] = if squared { d2 } else { d2.sqrt() };
                    }
                }
            }
            if !flagged.is_empty() {
                for (ri, cj) in flagged {
                    let r = rows[ri];
                    let c = cols[cj];
                    let sq = l2_sq_f64(
                        &x_raw[r * d..(r + 1) * d],
                        &x_raw[c * d..(c + 1) * d],
                    )
                    .max(0.0);
                    out_row_major[ri * b + cj] = if squared { sq } else { sq.sqrt() };
                }
            }
        }
    }
}

/// Compute full pairwise distance matrix between `x_a (n_a x d)` and `x_b (n_b x d)` in `f64`.
pub fn pairwise_distances(
    x_a: &[f64],
    n_a: usize,
    x_b: Option<(&[f64], usize)>,
    d: usize,
    metric: MetricKind,
    precision_mode: PrecisionMode,
    input_is_f32: bool,
) -> Result<Vec<f64>, FastMedoidError> {
    if n_a == 0 || d == 0 || x_a.len() != n_a * d {
        return Err(FastMedoidError::InvalidParameter(
            "Invalid feature dimensions for pairwise_distances".to_string(),
        ));
    }
    if metric == MetricKind::Precomputed {
        return Err(FastMedoidError::InvalidParameter(
            "pairwise_distances does not support metric='precomputed'".to_string(),
        ));
    }
    validate_features_f64(x_a, n_a, d)?;
    let same = x_b.is_none();
    let (xb_slice, n_b) = match x_b {
        Some((sl, nb)) => {
            if nb == 0 || sl.len() != nb * d {
                return Err(FastMedoidError::InvalidParameter(
                    "Invalid X_b dimensions for pairwise_distances".to_string(),
                ));
            }
            validate_features_f64(sl, nb, d)?;
            (sl, nb)
        }
        None => (x_a, n_a),
    };

    let mut out = vec![0.0f64; n_a * n_b];
    if metric == MetricKind::Cosine {
        let prep_a = CosinePrep::from_f64_slice(x_a, n_a, d);
        if same {
            out.par_chunks_mut(n_b).enumerate().for_each(|(i, row)| {
                for j in 0..n_b {
                    row[j] = prep_a.cosine_pair(i, j);
                }
            });
        } else {
            let prep_b = CosinePrep::from_f64_slice(xb_slice, n_b, d);
            out.par_chunks_mut(n_b).enumerate().for_each(|(i, row)| {
                for j in 0..n_b {
                    row[j] = cosine_pair_cross(&prep_a, i, &prep_b, j);
                }
            });
        }
        return Ok(out);
    }

    if same
        && matches!(metric, MetricKind::Euclidean | MetricKind::SqEuclidean)
        && precision_mode.allows_f32_gemm(d, input_is_f32, false)
    {
        let ctx = L2GemmContext::new(x_a, n_a, d, precision_mode, input_is_f32);
        let rows: Vec<usize> = (0..n_a).collect();
        let cols: Vec<usize> = (0..n_b).collect();
        ctx.eval_tile_into(
            x_a,
            &rows,
            &cols,
            metric == MetricKind::SqEuclidean,
            true,
            &mut out,
        );
        return Ok(out);
    }

    out.par_chunks_mut(n_b).enumerate().for_each(|(i, row)| {
        let ai = &x_a[i * d..(i + 1) * d];
        for j in 0..n_b {
            if same && i == j {
                row[j] = 0.0;
                continue;
            }
            let bj = &xb_slice[j * d..(j + 1) * d];
            row[j] = match metric {
                MetricKind::Euclidean => l2_f64(ai, bj),
                MetricKind::SqEuclidean => l2_sq_f64(ai, bj).max(0.0),
                MetricKind::Manhattan => l1_f64(ai, bj),
                MetricKind::Chebyshev => linf_f64(ai, bj),
                MetricKind::Cosine | MetricKind::Precomputed => unreachable!(),
            };
        }
    });
    Ok(out)
}

#[derive(Debug)]
enum ProviderBackend {
    Materialized {
        /// Column-major (`d_t[c * n + o] = d(o, c)`) for contiguous candidate access.
        d_t: Vec<f64>,
        symmetric: bool,
    },
    FeatureTiled {
        l2_ctx: Option<L2GemmContext>,
    },
}

/// Unified distance provider supporting both materialized `D_T` and matrix-free tiled SIMD/GEMM.
pub struct DistanceProvider {
    pub n: usize,
    pub d: usize,
    pub metric: MetricKind,
    pub is_precomputed: bool,
    pub certified: bool,
    pub assumption_class: AssumptionClass,
    pub needs_f64_finalization: bool,
    pub cuda_crossover_ops: usize,
    pub cuda_force: bool,
    pub x_f64: Vec<f64>,
    pub cosine: Option<CosinePrep>,
    backend: ProviderBackend,
    gpu: Option<Arc<dyn GpuDistanceAccel>>,
    evals: AtomicU64,
}

impl fmt::Debug for DistanceProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DistanceProvider")
            .field("n", &self.n)
            .field("d", &self.d)
            .field("metric", &self.metric)
            .field("is_precomputed", &self.is_precomputed)
            .field("certified", &self.certified)
            .field("has_gpu", &self.gpu.is_some())
            .finish()
    }
}

/// Compute `(n1, n2, d1, d2)` from an already-evaluated column-major `[j * n + o]` buffer.
pub fn nearest_two_from_cols(
    cols_cm: &[f64],
    n: usize,
    k: usize,
) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>) {
    let mut n1 = vec![0usize; n];
    let mut n2 = vec![0usize; n];
    let mut d1 = vec![f64::INFINITY; n];
    let mut d2 = vec![f64::INFINITY; n];

    if k == 1 {
        d1.copy_from_slice(&cols_cm[..n]);
        return (n1, n2, d1, d2);
    }

    n1.par_iter_mut()
        .zip(n2.par_iter_mut())
        .zip(d1.par_iter_mut())
        .zip(d2.par_iter_mut())
        .enumerate()
        .for_each(|(o, (((p1, p2), v1), v2))| {
            let mut best_d = f64::INFINITY;
            let mut sec_d = f64::INFINITY;
            let mut bi = 0usize;
            let mut si = 0usize;
            for slot in 0..k {
                let val = cols_cm[slot * n + o];
                if val < best_d {
                    sec_d = best_d;
                    si = bi;
                    best_d = val;
                    bi = slot;
                } else if val < sec_d {
                    sec_d = val;
                    si = slot;
                }
            }
            *p1 = bi;
            *p2 = si;
            *v1 = best_d;
            *v2 = sec_d;
        });

    (n1, n2, d1, d2)
}

impl DistanceProvider {
    /// Build a provider from precomputed `D` (`n x n`, row=object, col=candidate).
    pub fn from_precomputed(
        d_mat: &[f64],
        n: usize,
        certified: bool,
        assumption_class: AssumptionClass,
    ) -> Self {
        let mut d_t = vec![0.0f64; n * n];
        for o in 0..n {
            for c in 0..n {
                d_t[c * n + o] = d_mat[o * n + c];
            }
        }
        Self {
            n,
            d: 0,
            metric: MetricKind::Precomputed,
            is_precomputed: true,
            certified,
            assumption_class,
            needs_f64_finalization: false,
            cuda_crossover_ops: 4_000_000,
            cuda_force: false,
            x_f64: Vec::new(),
            cosine: None,
            backend: ProviderBackend::Materialized {
                d_t,
                symmetric: certified,
            },
            gpu: None,
            evals: AtomicU64::new(0),
        }
    }

    /// Build a provider by taking ownership of precomputed `D` (`n x n`), transposing in-place.
    pub fn from_precomputed_owned(
        mut d_mat: Vec<f64>,
        n: usize,
        certified: bool,
        assumption_class: AssumptionClass,
    ) -> Self {
        for o in 0..n {
            for c in (o + 1)..n {
                d_mat.swap(o * n + c, c * n + o);
            }
        }
        Self {
            n,
            d: 0,
            metric: MetricKind::Precomputed,
            is_precomputed: true,
            certified,
            assumption_class,
            needs_f64_finalization: false,
            cuda_crossover_ops: 4_000_000,
            cuda_force: false,
            x_f64: Vec::new(),
            cosine: None,
            backend: ProviderBackend::Materialized {
                d_t: d_mat,
                symmetric: certified,
            },
            gpu: None,
            evals: AtomicU64::new(0),
        }
    }

    /// Build a provider from validated features, materializing `D_T` when within policy bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn from_features(
        features: &ValidatedFeatures,
        metric: MetricKind,
        certified: bool,
        assumption_class: AssumptionClass,
        matrix_free: bool,
        precision_mode: PrecisionMode,
        force_f64: bool,
        ram_fraction: f64,
    ) -> Self {
        let n = features.n();
        let d = features.d();
        let input_is_f32 = features.is_f32();
        let x_f64 = features.to_f64_vec();
        Self::from_x_f64(
            x_f64,
            n,
            d,
            input_is_f32,
            metric,
            certified,
            assumption_class,
            matrix_free,
            precision_mode,
            force_f64,
            ram_fraction,
        )
    }

    /// Build a provider by taking ownership of `ValidatedFeatures`, avoiding redundant copies.
    #[allow(clippy::too_many_arguments)]
    pub fn from_features_owned(
        features: ValidatedFeatures,
        metric: MetricKind,
        certified: bool,
        assumption_class: AssumptionClass,
        matrix_free: bool,
        precision_mode: PrecisionMode,
        force_f64: bool,
        ram_fraction: f64,
    ) -> Self {
        let n = features.n();
        let d = features.d();
        let input_is_f32 = features.is_f32();
        let x_f64 = features.into_f64_vec();
        Self::from_x_f64(
            x_f64,
            n,
            d,
            input_is_f32,
            metric,
            certified,
            assumption_class,
            matrix_free,
            precision_mode,
            force_f64,
            ram_fraction,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_x_f64(
        x_f64: Vec<f64>,
        n: usize,
        d: usize,
        input_is_f32: bool,
        metric: MetricKind,
        certified: bool,
        assumption_class: AssumptionClass,
        matrix_free: bool,
        precision_mode: PrecisionMode,
        force_f64: bool,
        ram_fraction: f64,
    ) -> Self {

        let effective_mode = if force_f64 {
            PrecisionMode::F64
        } else {
            precision_mode
        };

        let allow_f32_gemm = effective_mode.allows_f32_gemm(d, input_is_f32, false);
        let repair_enabled = !matches!(effective_mode, PrecisionMode::F32Uncentered);

        let (x_f64, cosine) = if metric == MetricKind::Cosine {
            let prep = CosinePrep::from_f64_vec(x_f64, n, d, allow_f32_gemm, repair_enabled);
            (Vec::new(), Some(prep))
        } else {
            (x_f64, None)
        };

        // Match _build_provider materialization policy using real OS available RAM (BUG-S3-02b)
        let avail_ram = os_available_ram_bytes() as f64;
        let max_bytes = (ram_fraction.max(0.0) * avail_ram).min(usize::MAX as f64) as usize;
        let mat_bytes = n.saturating_mul(n).saturating_mul(8);
        let cpu_mat_ok = (n <= 2048) || (d > 32);
        let should_materialize = !matrix_free && n <= 8192 && cpu_mat_ok && mat_bytes <= max_bytes;

        if should_materialize {
            let mut d_t = vec![0.0f64; n * n];
            let mut needs_f64_finalization = false;
            if metric == MetricKind::Cosine {
                let prep = cosine.as_ref().unwrap();
                let u_all = &prep.u64_data;
                let z_mask = &prep.zero_mask;
                let r_blk = 128usize;
                d_t.par_chunks_mut(r_blk * n)
                    .enumerate()
                    .for_each(|(bi, chunk)| {
                        let r0 = bi * r_blk;
                        let m_len = chunk.len() / n;
                        gemm_nt_f64_tile(&u_all[r0 * d..(r0 + m_len) * d], u_all, chunk, m_len, n, d);
                        for ri in 0..m_len {
                            let i = r0 + ri;
                            let zi = z_mask[i];
                            let row = &mut chunk[ri * n..(ri + 1) * n];
                            for j in 0..n {
                                if i == j {
                                    row[j] = 0.0;
                                } else if zi || z_mask[j] {
                                    row[j] = if zi && z_mask[j] { 0.0 } else { 1.0 };
                                } else {
                                    row[j] =
                                        cosine_dist_from_dot(prep.row(i), prep.row(j), row[j]);
                                }
                            }
                        }
                    });
            } else if matches!(metric, MetricKind::Euclidean | MetricKind::SqEuclidean)
                && allow_f32_gemm
            {
                let ctx = L2GemmContext::new(&x_f64, n, d, effective_mode, input_is_f32);
                needs_f64_finalization =
                    ctx.use_f32 && !ctx.fallback_to_simd_f64 && ctx.repair_enabled;
                let rows: Vec<usize> = (0..n).collect();
                let cols: Vec<usize> = (0..n).collect();
                // symmetric matrix, so row-major == col-major
                ctx.eval_tile_into(
                    &x_f64,
                    &rows,
                    &cols,
                    metric == MetricKind::SqEuclidean,
                    true,
                    &mut d_t,
                );
            } else if matches!(metric, MetricKind::Euclidean | MetricKind::SqEuclidean) {
                let squared = metric == MetricKind::SqEuclidean;
                let r_blk = 128usize;
                d_t.par_chunks_mut(r_blk * n)
                    .enumerate()
                    .for_each(|(bi, chunk)| {
                        let r0 = bi * r_blk;
                        let m_len = chunk.len() / n;
                        l2_tile_nt_f64(
                            &x_f64[r0 * d..(r0 + m_len) * d],
                            &x_f64,
                            chunk,
                            m_len,
                            n,
                            d,
                            squared,
                        );
                        for ri in 0..m_len {
                            chunk[ri * n + (r0 + ri)] = 0.0;
                        }
                    });
            } else {
                // Manhattan / Chebyshev: compute lower triangle in parallel (0..c), then mirror
                d_t.par_chunks_mut(n).enumerate().for_each(|(c, col)| {
                    let xc = &x_f64[c * d..(c + 1) * d];
                    col[c] = 0.0;
                    for o in 0..c {
                        let xo = &x_f64[o * d..(o + 1) * d];
                        col[o] = match metric {
                            MetricKind::Manhattan => l1_f64(xo, xc),
                            MetricKind::Chebyshev => linf_f64(xo, xc),
                            _ => unreachable!(),
                        };
                    }
                });
                for c in 0..n {
                    for o in 0..c {
                        d_t[o * n + c] = d_t[c * n + o];
                    }
                }
            }

            Self {
                n,
                d,
                metric,
                is_precomputed: false,
                certified,
                assumption_class,
                needs_f64_finalization,
                cuda_crossover_ops: 4_000_000,
                cuda_force: false,
                x_f64,
                cosine,
                backend: ProviderBackend::Materialized {
                    d_t,
                    symmetric: true,
                },
                gpu: None,
                evals: AtomicU64::new(0),
            }
        } else {
            let use_gemm_ctx = matches!(metric, MetricKind::Euclidean | MetricKind::SqEuclidean)
                && allow_f32_gemm;
            let l2_ctx = if use_gemm_ctx {
                Some(L2GemmContext::new(&x_f64, n, d, effective_mode, input_is_f32))
            } else {
                None
            };
            let needs_f64_finalization = l2_ctx
                .as_ref()
                .is_some_and(|c| c.use_f32 && !c.fallback_to_simd_f64 && c.repair_enabled)
                || cosine
                    .as_ref()
                    .is_some_and(|p| !p.u32_data.is_empty() && p.repair_enabled);
            Self {
                n,
                d,
                metric,
                is_precomputed: false,
                certified,
                assumption_class,
                needs_f64_finalization,
                cuda_crossover_ops: 4_000_000,
                cuda_force: false,
                x_f64,
                cosine,
                backend: ProviderBackend::FeatureTiled {
                    l2_ctx,
                },
                gpu: None,
                evals: AtomicU64::new(0),
            }
        }
    }

    #[inline]
    pub fn evals(&self) -> u64 {
        self.evals.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn add_evals(&self, count: u64) {
        self.evals.fetch_add(count, Ordering::Relaxed);
    }

    #[inline]
    pub fn is_materialized(&self) -> bool {
        matches!(self.backend, ProviderBackend::Materialized { .. })
    }

    #[inline]
    pub fn d_t_slice(&self) -> Option<&[f64]> {
        match &self.backend {
            ProviderBackend::Materialized { d_t, .. } => Some(d_t.as_slice()),
            ProviderBackend::FeatureTiled { .. } => None,
        }
    }

    /// Return the underlying feature matrix (`cosine.u64_data` when `x_f64` is elided on `Cosine`).
    #[inline]
    pub fn feature_data(&self) -> &[f64] {
        if self.metric == MetricKind::Cosine && self.x_f64.is_empty() {
            if let Some(ref prep) = self.cosine {
                return &prep.u64_data;
            }
        }
        &self.x_f64
    }

    /// Return row `i` of the underlying feature matrix.
    #[inline]
    pub fn feature_row(&self, i: usize) -> &[f64] {
        let data = self.feature_data();
        &data[i * self.d..(i + 1) * self.d]
    }

    #[inline]
    pub fn is_symmetric_materialized(&self) -> bool {
        match &self.backend {
            ProviderBackend::Materialized { symmetric, .. } => *symmetric,
            ProviderBackend::FeatureTiled { .. } => true,
        }
    }

    #[inline]
    pub fn l2_gemm_ctx(&self) -> Option<&L2GemmContext> {
        match &self.backend {
            ProviderBackend::FeatureTiled { l2_ctx } => l2_ctx.as_ref(),
            ProviderBackend::Materialized { .. } => None,
        }
    }

    #[inline]
    pub fn use_f32_gemm(&self) -> bool {
        matches!(
            &self.backend,
            ProviderBackend::FeatureTiled { l2_ctx: Some(ctx) }
                if ctx.use_f32 && !ctx.fallback_to_simd_f64
        ) || (matches!(self.backend, ProviderBackend::FeatureTiled { .. })
            && self.metric == MetricKind::Cosine
            && self.cosine.as_ref().is_some_and(|p| !p.u32_data.is_empty()))
    }

    #[inline]
    pub fn set_gpu_policy(&mut self, cuda_crossover_ops: usize, cuda_force: bool) {
        self.cuda_crossover_ops = cuda_crossover_ops;
        self.cuda_force = cuda_force;
    }

    #[inline]
    pub fn gpu_tile_ops_thresh(&self) -> usize {
        if self.cuda_force {
            65_536
        } else {
            self.cuda_crossover_ops.max(65_536)
        }
    }

    #[inline]
    pub fn set_gpu(&mut self, gpu: Option<Arc<dyn GpuDistanceAccel>>) {
        if let Some(ref g) = gpu {
            if g.uses_f32_gemm()
                && matches!(
                    self.metric,
                    MetricKind::Euclidean | MetricKind::SqEuclidean | MetricKind::Cosine
                )
            {
                self.needs_f64_finalization = true;
            }
        }
        self.gpu = gpu;
    }

    #[inline]
    pub fn gpu_accel(&self) -> Option<&dyn GpuDistanceAccel> {
        self.gpu.as_deref()
    }

    /// Evaluate single distance `d(object o, candidate c)` without incrementing eval counter.
    #[inline]
    pub fn pair_raw(&self, o: usize, c: usize) -> f64 {
        match &self.backend {
            ProviderBackend::Materialized { d_t, .. } => d_t[c * self.n + o],
            ProviderBackend::FeatureTiled { .. } => {
                if o == c {
                    return 0.0;
                }
                match self.metric {
                    MetricKind::Cosine => self.cosine.as_ref().unwrap().cosine_pair(o, c),
                    MetricKind::Euclidean => l2_f64(
                        &self.x_f64[o * self.d..(o + 1) * self.d],
                        &self.x_f64[c * self.d..(c + 1) * self.d],
                    ),
                    MetricKind::SqEuclidean => l2_sq_f64(
                        &self.x_f64[o * self.d..(o + 1) * self.d],
                        &self.x_f64[c * self.d..(c + 1) * self.d],
                    )
                    .max(0.0),
                    MetricKind::Manhattan => l1_f64(
                        &self.x_f64[o * self.d..(o + 1) * self.d],
                        &self.x_f64[c * self.d..(c + 1) * self.d],
                    ),
                    MetricKind::Chebyshev => linf_f64(
                        &self.x_f64[o * self.d..(o + 1) * self.d],
                        &self.x_f64[c * self.d..(c + 1) * self.d],
                    ),
                    MetricKind::Precomputed => unreachable!(),
                }
            }
        }
    }

    /// Evaluate single distance `d(object o, candidate c)` strictly in `f64` without incrementing eval counter.
    #[inline]
    pub fn pair_raw_f64(&self, o: usize, c: usize) -> f64 {
        if !self.needs_f64_finalization || self.is_precomputed {
            return self.pair_raw(o, c);
        }
        if o == c {
            return 0.0;
        }
        match self.metric {
            MetricKind::Cosine => self.cosine.as_ref().unwrap().cosine_pair(o, c),
            MetricKind::Euclidean => l2_f64(
                &self.x_f64[o * self.d..(o + 1) * self.d],
                &self.x_f64[c * self.d..(c + 1) * self.d],
            ),
            MetricKind::SqEuclidean => l2_sq_f64(
                &self.x_f64[o * self.d..(o + 1) * self.d],
                &self.x_f64[c * self.d..(c + 1) * self.d],
            )
            .max(0.0),
            MetricKind::Manhattan => l1_f64(
                &self.x_f64[o * self.d..(o + 1) * self.d],
                &self.x_f64[c * self.d..(c + 1) * self.d],
            ),
            MetricKind::Chebyshev => linf_f64(
                &self.x_f64[o * self.d..(o + 1) * self.d],
                &self.x_f64[c * self.d..(c + 1) * self.d],
            ),
            MetricKind::Precomputed => unreachable!(),
        }
    }

    /// Evaluate single half-chord / lifted distance `rho(a, b)` in `f64`.
    #[inline]
    pub fn rho_pair(&self, a: usize, b: usize, p: u8) -> f64 {
        if a == b {
            return 0.0;
        }
        if !self.needs_f64_finalization {
            if let ProviderBackend::Materialized { d_t, .. } = &self.backend {
                let d_val = d_t[b * self.n + a];
                if p == 1
                    || matches!(
                        self.metric,
                        MetricKind::Euclidean | MetricKind::Manhattan | MetricKind::Chebyshev
                    )
                {
                    return d_val;
                }
                if self.metric == MetricKind::Cosine {
                    if d_val > 1e-4 {
                        return d_val.max(0.0).sqrt();
                    }
                    return self.cosine.as_ref().unwrap().half_chord_pair(a, b);
                }
                return d_val.max(0.0).sqrt();
            }
        }
        if self.is_precomputed {
            let d = self.pair_raw(a, b);
            return if p == 1 { d } else { d.max(0.0).sqrt() };
        }
        match self.metric {
            MetricKind::Cosine => self.cosine.as_ref().unwrap().half_chord_pair(a, b),
            MetricKind::SqEuclidean => l2_f64(
                &self.x_f64[a * self.d..(a + 1) * self.d],
                &self.x_f64[b * self.d..(b + 1) * self.d],
            ),
            _ => self.pair_raw_f64(a, b),
        }
    }

    /// Fetch column `c` (`d(0..n, c)`) into `out` (`len = n`), incrementing `evals` by `n`.
    pub fn col_into(&self, c: usize, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.n);
        self.add_evals(self.n as u64);
        if let Some(gpu) = &self.gpu {
            if !self.is_precomputed && self.n >= 64 && (self.cuda_force || self.d >= 64) {
                if gpu.eval_col_f64(c, out).is_some() {
                    return;
                }
            }
        }
        match &self.backend {
            ProviderBackend::Materialized { d_t, .. } => {
                out.copy_from_slice(&d_t[c * self.n..(c + 1) * self.n]);
            }
            ProviderBackend::FeatureTiled { l2_ctx, .. } => {
                if let Some(ctx) = l2_ctx {
                    if ctx.use_f32 || ctx.fallback_to_simd_f64 {
                        let rows: Vec<usize> = (0..self.n).collect();
                        ctx.eval_tile_into(
                            &self.x_f64,
                            &rows,
                            &[c],
                            self.metric == MetricKind::SqEuclidean,
                            true,
                            out,
                        );
                        return;
                    }
                }
                if self.metric == MetricKind::Cosine {
                    let prep = self.cosine.as_ref().unwrap();
                    if !prep.u32_data.is_empty() {
                        let rows: Vec<usize> = (0..self.n).collect();
                        prep.eval_tile_into(&rows, &[c], true, out);
                        return;
                    }
                }
                self.col_into_f64_inner(c, out);
            }
        }
    }

    /// Fetch column `c` (`d(0..n, c)`) into `out` (`len = n`) strictly in `f64`,
    /// bypassing GPU and any `f32` GEMM context (e.g., for `TriShell`).
    pub fn col_into_f64(&self, c: usize, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.n);
        self.add_evals(self.n as u64);
        if !self.needs_f64_finalization {
            if let ProviderBackend::Materialized { d_t, .. } = &self.backend {
                out.copy_from_slice(&d_t[c * self.n..(c + 1) * self.n]);
                return;
            }
        }
        if self.is_precomputed {
            if let ProviderBackend::Materialized { d_t, .. } = &self.backend {
                out.copy_from_slice(&d_t[c * self.n..(c + 1) * self.n]);
                return;
            }
        }
        self.col_into_f64_inner(c, out);
    }

    fn col_into_f64_inner(&self, c: usize, out: &mut [f64]) {
        let n = self.n;
        let d = self.d;
        let use_par = n.saturating_mul(d) >= 1_000_000;
        let chunk_sz = 2048usize;
        match self.metric {
            MetricKind::Cosine => {
                let prep = self.cosine.as_ref().unwrap();
                let uc = prep.row(c);
                let zc = prep.zero_mask[c];
                if use_par {
                    out.par_chunks_mut(chunk_sz)
                        .enumerate()
                        .for_each(|(bi, chunk)| {
                            col_cosine_chunk_f64(
                                &prep.u64_data,
                                &prep.zero_mask,
                                uc,
                                zc,
                                chunk,
                                bi * chunk_sz,
                                c,
                                d,
                            );
                        });
                } else {
                    col_cosine_chunk_f64(&prep.u64_data, &prep.zero_mask, uc, zc, out, 0, c, d);
                }
            }
            MetricKind::Euclidean | MetricKind::SqEuclidean => {
                let squared = self.metric == MetricKind::SqEuclidean;
                let xc = &self.x_f64[c * d..(c + 1) * d];
                if use_par {
                    out.par_chunks_mut(chunk_sz)
                        .enumerate()
                        .for_each(|(bi, chunk)| {
                            col_l2_chunk_f64(
                                &self.x_f64,
                                xc,
                                chunk,
                                bi * chunk_sz,
                                c,
                                d,
                                squared,
                            );
                        });
                } else if n >= 4096 && n.saturating_mul(d) >= 120_000 {
                    let mid = n / 2;
                    let (o_lo, o_hi) = out.split_at_mut(mid);
                    let x_ref = &self.x_f64;
                    rayon::join(
                        || col_l2_chunk_f64(x_ref, xc, o_lo, 0, c, d, squared),
                        || col_l2_chunk_f64(x_ref, xc, o_hi, mid, c, d, squared),
                    );
                } else {
                    col_l2_chunk_f64(&self.x_f64, xc, out, 0, c, d, squared);
                }
            }
            MetricKind::Manhattan => {
                let xc = &self.x_f64[c * d..(c + 1) * d];
                out.par_iter_mut().enumerate().for_each(|(o, dst)| {
                    *dst = if o == c {
                        0.0
                    } else {
                        l1_f64(&self.x_f64[o * d..(o + 1) * d], xc)
                    };
                });
            }
            MetricKind::Chebyshev => {
                let xc = &self.x_f64[c * d..(c + 1) * d];
                out.par_iter_mut().enumerate().for_each(|(o, dst)| {
                    *dst = if o == c {
                        0.0
                    } else {
                        linf_f64(&self.x_f64[o * d..(o + 1) * d], xc)
                    };
                });
            }
            MetricKind::Precomputed => unreachable!(),
        }
    }

    /// Evaluate columns `cols` (`b` columns), returning column-major `[j * n + o]`.
    pub fn cols_colmajor(&self, cols: &[usize]) -> Vec<f64> {
        let b = cols.len();
        let n = self.n;
        self.add_evals((n * b) as u64);
        let mut out = vec![0.0f64; n * b];
        if b == 0 || n == 0 {
            return out;
        }
        match &self.backend {
            ProviderBackend::Materialized { d_t, .. } => {
                out.par_chunks_mut(n).enumerate().for_each(|(j, col_dst)| {
                    let c = cols[j];
                    col_dst.copy_from_slice(&d_t[c * n..(c + 1) * n]);
                });
            }
            ProviderBackend::FeatureTiled { l2_ctx, .. } => {
                if let Some(ctx) = l2_ctx {
                    if ctx.use_f32 && !ctx.fallback_to_simd_f64 {
                        let rows: Vec<usize> = (0..n).collect();
                        let mut rm = vec![0.0f64; n * b];
                        ctx.eval_tile_into(
                            &self.x_f64,
                            &rows,
                            cols,
                            self.metric == MetricKind::SqEuclidean,
                            true,
                            &mut rm,
                        );
                        out.par_chunks_mut(n).enumerate().for_each(|(j, col_dst)| {
                            for o in 0..n {
                                col_dst[o] = rm[o * b + j];
                            }
                        });
                        return out;
                    }
                }
                if self.metric == MetricKind::Cosine {
                    let prep = self.cosine.as_ref().unwrap();
                    if !prep.u32_data.is_empty() {
                        let rows: Vec<usize> = (0..n).collect();
                        let mut rm = vec![0.0f64; n * b];
                        prep.eval_tile_into(&rows, cols, true, &mut rm);
                        out.par_chunks_mut(n).enumerate().for_each(|(j, col_dst)| {
                            for o in 0..n {
                                col_dst[o] = rm[o * b + j];
                            }
                        });
                        return out;
                    }
                }
                self.cols_colmajor_f64_inner(cols, &mut out);
            }
        }
        out
    }

    /// Evaluate columns `cols` (`b` columns) strictly in `f64`, returning column-major `[j * n + o]`,
    /// bypassing GPU and any `f32` GEMM context (e.g., for `TriShell`).
    pub fn cols_colmajor_f64(&self, cols: &[usize]) -> Vec<f64> {
        let b = cols.len();
        let n = self.n;
        self.add_evals((n * b) as u64);
        let mut out = vec![0.0f64; n * b];
        if b == 0 || n == 0 {
            return out;
        }
        if !self.needs_f64_finalization || self.is_precomputed {
            if let ProviderBackend::Materialized { d_t, .. } = &self.backend {
                out.par_chunks_mut(n).enumerate().for_each(|(j, col_dst)| {
                    let c = cols[j];
                    col_dst.copy_from_slice(&d_t[c * n..(c + 1) * n]);
                });
                return out;
            }
        }
        self.cols_colmajor_f64_inner(cols, &mut out);
        out
    }

    fn cols_colmajor_f64_inner(&self, cols: &[usize], out: &mut [f64]) {
        let b = cols.len();
        let n = self.n;
        let d = self.d;
        if matches!(self.metric, MetricKind::Euclidean | MetricKind::SqEuclidean)
            && d >= 4
            && b >= 2
        {
            let squared = self.metric == MetricKind::SqEuclidean;
            let mut b_buf = vec![0.0f64; b * d];
            for (j, &c) in cols.iter().enumerate() {
                b_buf[j * d..(j + 1) * d].copy_from_slice(&self.x_f64[c * d..(c + 1) * d]);
            }
            let col_grp = 4usize;
            if n.saturating_mul(b).saturating_mul(d) >= 500_000 && b > col_grp {
                out.par_chunks_mut(col_grp * n)
                    .enumerate()
                    .for_each(|(gi, chunk)| {
                        let j0 = gi * col_grp;
                        let m_cols = chunk.len() / n;
                        l2_tile_nt_f64(
                            &b_buf[j0 * d..(j0 + m_cols) * d],
                            &self.x_f64,
                            chunk,
                            m_cols,
                            n,
                            d,
                            squared,
                        );
                        for jj in 0..m_cols {
                            let c = cols[j0 + jj];
                            chunk[jj * n + c] = 0.0;
                        }
                    });
            } else {
                l2_tile_nt_f64(&b_buf, &self.x_f64, out, b, n, d, squared);
                for (j, &c) in cols.iter().enumerate() {
                    out[j * n + c] = 0.0;
                }
            }
            return;
        }
        if self.metric == MetricKind::Cosine && d >= 4 && b >= 2 && n > 0 {
            let prep = self.cosine.as_ref().unwrap();
            let u_all = &prep.u64_data;
            let z_mask = &prep.zero_mask;
            let mut b_buf = vec![0.0f64; b * d];
            for (j, &c) in cols.iter().enumerate() {
                b_buf[j * d..(j + 1) * d].copy_from_slice(&u_all[c * d..(c + 1) * d]);
            }
            let r_blk = if n <= 6144 { 128usize } else { 256usize };
            let mut rm = vec![0.0f64; n * b];
            rm.par_chunks_mut(r_blk * b)
                .enumerate()
                .for_each(|(bi, chunk)| {
                    let r0 = bi * r_blk;
                    let m_len = chunk.len() / b;
                    let a_slice = &u_all[r0 * d..(r0 + m_len) * d];
                    gemm_nt_f64_tile(a_slice, &b_buf, chunk, m_len, b, d);
                    for ri in 0..m_len {
                        let o = r0 + ri;
                        let zo = z_mask[o];
                        let row_sl = &mut chunk[ri * b..(ri + 1) * b];
                        for (j, &c) in cols.iter().enumerate() {
                            if o == c {
                                row_sl[j] = 0.0;
                            } else if zo || z_mask[c] {
                                row_sl[j] = if zo && z_mask[c] { 0.0 } else { 1.0 };
                            } else {
                                row_sl[j] =
                                    cosine_dist_from_dot(prep.row(o), prep.row(c), row_sl[j]);
                            }
                        }
                    }
                });
            out.par_chunks_mut(n).enumerate().for_each(|(j, col_dst)| {
                for o in 0..n {
                    col_dst[o] = rm[o * b + j];
                }
            });
            return;
        }
        out.par_chunks_mut(n).enumerate().for_each(|(j, col_dst)| {
            let c = cols[j];
            match self.metric {
                MetricKind::Cosine => {
                    let prep = self.cosine.as_ref().unwrap();
                    for o in 0..n {
                        col_dst[o] = prep.cosine_pair(o, c);
                    }
                }
                MetricKind::Euclidean => {
                    let xc = &self.x_f64[c * d..(c + 1) * d];
                    for o in 0..n {
                        col_dst[o] = if o == c {
                            0.0
                        } else {
                            l2_f64(&self.x_f64[o * d..(o + 1) * d], xc)
                        };
                    }
                }
                MetricKind::SqEuclidean => {
                    let xc = &self.x_f64[c * d..(c + 1) * d];
                    for o in 0..n {
                        col_dst[o] = if o == c {
                            0.0
                        } else {
                            l2_sq_f64(&self.x_f64[o * d..(o + 1) * d], xc).max(0.0)
                        };
                    }
                }
                MetricKind::Manhattan => {
                    let xc = &self.x_f64[c * d..(c + 1) * d];
                    for o in 0..n {
                        col_dst[o] = if o == c {
                            0.0
                        } else {
                            l1_f64(&self.x_f64[o * d..(o + 1) * d], xc)
                        };
                    }
                }
                MetricKind::Chebyshev => {
                    let xc = &self.x_f64[c * d..(c + 1) * d];
                    for o in 0..n {
                        col_dst[o] = if o == c {
                            0.0
                        } else {
                            linf_f64(&self.x_f64[o * d..(o + 1) * d], xc)
                        };
                    }
                }
                MetricKind::Precomputed => unreachable!(),
            }
        });
    }

    /// Evaluate `(rows.len(), cols.len())` row-major submatrix `D[rows, cols]`.
    pub fn row_subset_cols(&self, rows: &[usize], cols: &[usize]) -> Vec<f64> {
        let m = rows.len();
        let b = cols.len();
        self.add_evals((m * b) as u64);
        let mut out = vec![0.0f64; m * b];
        if m == 0 || b == 0 {
            return out;
        }
        if let Some(gpu) = &self.gpu {
            if !self.is_precomputed
                && !(m <= 1024 && b <= 1024)
                && (self.cuda_force || self.d >= 64)
                && m.saturating_mul(b).saturating_mul(self.d) >= self.gpu_tile_ops_thresh()
            {
                if gpu.eval_submatrix_f64(rows, cols, None, &mut out).is_some() {
                    return out;
                }
            }
        }
        match &self.backend {
            ProviderBackend::Materialized { d_t, .. } => {
                let n = self.n;
                out.par_chunks_mut(b).enumerate().for_each(|(ri, out_row)| {
                    let r = rows[ri];
                    for (cj, &c) in cols.iter().enumerate() {
                        out_row[cj] = d_t[c * n + r];
                    }
                });
            }
            ProviderBackend::FeatureTiled { l2_ctx, .. } => {
                if let Some(ctx) = l2_ctx {
                    if ctx.use_f32 && !ctx.fallback_to_simd_f64 {
                        ctx.eval_tile_into(
                            &self.x_f64,
                            rows,
                            cols,
                            self.metric == MetricKind::SqEuclidean,
                            true,
                            &mut out,
                        );
                        return out;
                    }
                }
                if self.metric == MetricKind::Cosine {
                    let prep = self.cosine.as_ref().unwrap();
                    if !prep.u32_data.is_empty() {
                        prep.eval_tile_into(rows, cols, true, &mut out);
                        return out;
                    }
                }
                self.row_subset_cols_f64_inner(rows, cols, &mut out);
            }
        }
        out
    }

    /// Evaluate `(rows.len(), cols.len())` row-major submatrix `D[rows, cols]` strictly in `f64`.
    pub fn row_subset_cols_f64(&self, rows: &[usize], cols: &[usize]) -> Vec<f64> {
        let m = rows.len();
        let b = cols.len();
        self.add_evals((m * b) as u64);
        let mut out = vec![0.0f64; m * b];
        if m == 0 || b == 0 {
            return out;
        }
        if let Some(gpu) = &self.gpu {
            if !gpu.uses_f32_gemm()
                && !self.is_precomputed
                && !(m <= 1024 && b <= 1024)
                && (self.cuda_force || self.d >= 64)
                && m.saturating_mul(b).saturating_mul(self.d) >= self.gpu_tile_ops_thresh()
            {
                if gpu.eval_submatrix_f64(rows, cols, None, &mut out).is_some() {
                    return out;
                }
            }
        }
        match &self.backend {
            ProviderBackend::Materialized { d_t, .. } if !self.needs_f64_finalization => {
                let n = self.n;
                out.par_chunks_mut(b).enumerate().for_each(|(ri, out_row)| {
                    let r = rows[ri];
                    for (cj, &c) in cols.iter().enumerate() {
                        out_row[cj] = d_t[c * n + r];
                    }
                });
            }
            _ => {
                self.row_subset_cols_f64_inner(rows, cols, &mut out);
            }
        }
        out
    }

    fn row_subset_cols_f64_inner(&self, rows: &[usize], cols: &[usize], out: &mut [f64]) {
        let m = rows.len();
        let b = cols.len();
        let d = self.d;
        if matches!(self.metric, MetricKind::Euclidean | MetricKind::SqEuclidean)
            && d >= 4
            && m >= 2
            && b >= 4
        {
            let squared = self.metric == MetricKind::SqEuclidean;
            let mut b_buf = vec![0.0f64; b * d];
            for (cj, &c) in cols.iter().enumerate() {
                b_buf[cj * d..(cj + 1) * d].copy_from_slice(&self.x_f64[c * d..(c + 1) * d]);
            }
            let r_blk = 256usize;
            out.par_chunks_mut(r_blk * b)
                .enumerate()
                .for_each_init(
                    || vec![0.0f64; r_blk * d],
                    |a_buf, (bi, chunk)| {
                        let r0 = bi * r_blk;
                        let m_len = chunk.len() / b;
                        for ri in 0..m_len {
                            let r = rows[r0 + ri];
                            a_buf[ri * d..(ri + 1) * d]
                                .copy_from_slice(&self.x_f64[r * d..(r + 1) * d]);
                        }
                        l2_tile_nt_f64(
                            &a_buf[..m_len * d],
                            &b_buf,
                            chunk,
                            m_len,
                            b,
                            d,
                            squared,
                        );
                        for ri in 0..m_len {
                            let r = rows[r0 + ri];
                            for (cj, &c) in cols.iter().enumerate() {
                                if r == c {
                                    chunk[ri * b + cj] = 0.0;
                                }
                            }
                        }
                    },
                );
            return;
        }
        if self.metric == MetricKind::Cosine && d >= 4 && m >= 2 && b >= 4 {
            let prep = self.cosine.as_ref().unwrap();
            let u_all = &prep.u64_data;
            let z_mask = &prep.zero_mask;
            let mut b_buf = vec![0.0f64; b * d];
            for (cj, &c) in cols.iter().enumerate() {
                b_buf[cj * d..(cj + 1) * d].copy_from_slice(&u_all[c * d..(c + 1) * d]);
            }
            let r_blk = 256usize;
            out.par_chunks_mut(r_blk * b)
                .enumerate()
                .for_each_init(
                    || vec![0.0f64; r_blk * d],
                    |a_buf, (bi, chunk)| {
                        let r0 = bi * r_blk;
                        let m_len = chunk.len() / b;
                        for ri in 0..m_len {
                            let r = rows[r0 + ri];
                            a_buf[ri * d..(ri + 1) * d]
                                .copy_from_slice(&u_all[r * d..(r + 1) * d]);
                        }
                        gemm_nt_f64_tile(&a_buf[..m_len * d], &b_buf, chunk, m_len, b, d);
                        for ri in 0..m_len {
                            let r = rows[r0 + ri];
                            let zr = z_mask[r];
                            let row_sl = &mut chunk[ri * b..(ri + 1) * b];
                            for (cj, &c) in cols.iter().enumerate() {
                                if r == c {
                                    row_sl[cj] = 0.0;
                                } else if zr || z_mask[c] {
                                    row_sl[cj] = if zr && z_mask[c] { 0.0 } else { 1.0 };
                                } else {
                                    row_sl[cj] =
                                        cosine_dist_from_dot(prep.row(r), prep.row(c), row_sl[cj]);
                                }
                            }
                        }
                    },
                );
            return;
        }
        out.par_chunks_mut(b).enumerate().for_each(|(ri, out_row)| {
            let r = rows[ri];
            for (cj, &c) in cols.iter().enumerate() {
                out_row[cj] = self.pair_raw_f64(r, c);
            }
        });
    }

    /// Compute `(n1, n2, d1, d2)` for all `n` objects against `medoids`.
    pub fn nearest_two(&self, medoids: &[usize]) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>) {
        if let Some(gpu) = &self.gpu {
            if !self.is_precomputed && self.n >= 64 && medoids.len() >= 1 {
                if let Some(res) = gpu.nearest_two_f64(medoids) {
                    self.add_evals((self.n * medoids.len()) as u64);
                    return res;
                }
            }
        }
        let cols_cm = self.cols_colmajor(medoids);
        nearest_two_from_cols(&cols_cm, self.n, medoids.len())
    }

    /// Compute exact `f64` `(n1, n2, d1, d2)` for all `n` objects against `medoids`,
    /// bypassing any `f32` GEMM context (row-blocked to bound temporary memory).
    pub fn nearest_two_f64(
        &self,
        medoids: &[usize],
    ) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>) {
        let n = self.n;
        let k = medoids.len();
        if !self.needs_f64_finalization
            && !self.use_f32_gemm()
            && (n.saturating_mul(k) <= 2_000_000 || self.is_materialized())
        {
            return self.nearest_two(medoids);
        }
        self.nearest_two_blocked(medoids)
    }

    /// Memory-bounded row-blocked `(n1, n2, d1, d2)` against `medoids` in exact `f64`.
    /// Caps any temporary tile buffer at `<= 2_000_000` `f64` elements (`<= 16 MB`) so Regime 3
    /// never allocates an `n * k` distance matrix.
    pub fn nearest_two_blocked(
        &self,
        medoids: &[usize],
    ) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>) {
        let n = self.n;
        let k = medoids.len();
        let mut n1 = vec![0usize; n];
        let mut n2 = vec![0usize; n];
        let mut d1 = vec![f64::INFINITY; n];
        let mut d2 = vec![f64::INFINITY; n];
        if n == 0 || k == 0 {
            return (n1, n2, d1, d2);
        }
        if let Some(gpu) = &self.gpu {
            if !gpu.uses_f32_gemm() && !self.is_precomputed && n >= 64 {
                if let Some(res) = gpu.nearest_two_f64(medoids) {
                    self.add_evals((n * k) as u64);
                    return res;
                }
            }
        }

        if !self.needs_f64_finalization {
            if let ProviderBackend::Materialized { d_t, .. } = &self.backend {
                self.add_evals((n * k) as u64);
                if k == 1 {
                    let c = medoids[0];
                    d1.copy_from_slice(&d_t[c * n..(c + 1) * n]);
                    return (n1, n2, d1, d2);
                }
                n1.par_iter_mut()
                    .zip(n2.par_iter_mut())
                    .zip(d1.par_iter_mut())
                    .zip(d2.par_iter_mut())
                    .enumerate()
                    .for_each(|(o, (((p1, p2), v1), v2))| {
                        let mut best_d = f64::INFINITY;
                        let mut sec_d = f64::INFINITY;
                        let mut s1 = 0usize;
                        let mut s2 = 0usize;
                        for (slot, &m) in medoids.iter().enumerate() {
                            let v = d_t[m * n + o];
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
                        *p1 = s1;
                        *p2 = s2;
                        *v1 = best_d;
                        *v2 = sec_d;
                    });
                return (n1, n2, d1, d2);
            }
        }

        const MAX_TILE_ELEMS: usize = 2_000_000;
        let m_blk = (MAX_TILE_ELEMS / k).max(1).min(2048).min(n);
        for r0 in (0..n).step_by(m_blk) {
            let r1 = (r0 + m_blk).min(n);
            let rows: Vec<usize> = (r0..r1).collect();
            let tile = self.row_subset_cols_f64(&rows, medoids);
            if k == 1 {
                d1[r0..r1].copy_from_slice(&tile);
                continue;
            }
            n1[r0..r1]
                .par_iter_mut()
                .zip(n2[r0..r1].par_iter_mut())
                .zip(d1[r0..r1].par_iter_mut())
                .zip(d2[r0..r1].par_iter_mut())
                .zip(tile.par_chunks(k))
                .for_each(|((((p1, p2), v1), v2), row)| {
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
                    *p1 = s1;
                    *v1 = best_d;
                    *p2 = s2;
                    *v2 = sec_d;
                });
        }
        (n1, n2, d1, d2)
    }

    /// Incrementally update `(n1, n2, d1, d2)` strictly in `f64` after replacing `medoids[best_slot]`.
    #[allow(clippy::too_many_arguments)]
    pub fn refresh_nearest_two_f64(
        &self,
        medoids: &[usize],
        best_slot: usize,
        d_winner: &[f64],
        n1: &mut [usize],
        n2: &mut [usize],
        d1: &mut [f64],
        d2: &mut [f64],
    ) {
        let n = self.n;
        let k = medoids.len();
        let mut aff_idx = Vec::new();
        for o in 0..n {
            if n1[o] == best_slot || n2[o] == best_slot {
                aff_idx.push(o);
            } else {
                let d_c = d_winner[o];
                let n1_u = n1[o];
                let n2_u = n2[o];
                let d1_u = d1[o];
                let d2_u = d2[o];

                let is_new_n1 = (d_c < d1_u) || (d_c == d1_u && best_slot < n1_u);
                if is_new_n1 {
                    n2[o] = n1_u;
                    d2[o] = d1_u;
                    n1[o] = best_slot;
                    d1[o] = d_c;
                } else if (d_c < d2_u) || (d_c == d2_u && best_slot < n2_u) {
                    n2[o] = best_slot;
                    d2[o] = d_c;
                }
            }
        }

        if !aff_idx.is_empty() {
            if !self.needs_f64_finalization {
                if let ProviderBackend::Materialized { d_t, .. } = &self.backend {
                    self.add_evals((aff_idx.len() * k) as u64);
                    let res: Vec<(usize, usize, f64, f64)> = aff_idx
                        .par_iter()
                        .map(|&o| {
                            let mut best_d = f64::INFINITY;
                            let mut sec_d = f64::INFINITY;
                            let mut s1 = 0usize;
                            let mut s2 = 0usize;
                            for (slot, &m) in medoids.iter().enumerate() {
                                let v = d_t[m * n + o];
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
                            (s1, s2, best_d, sec_d)
                        })
                        .collect();
                    for (&o, (s1, s2, b1, b2)) in aff_idx.iter().zip(res.into_iter()) {
                        n1[o] = s1;
                        d1[o] = b1;
                        n2[o] = s2;
                        d2[o] = b2;
                    }
                    return;
                }
            }
            const MAX_TILE_ELEMS: usize = 2_000_000;
            let r_blk = (MAX_TILE_ELEMS / k.max(1)).max(1).min(aff_idx.len());
            for chunk in aff_idx.chunks(r_blk) {
                let sub = self.row_subset_cols_f64(chunk, medoids);
                let res: Vec<(usize, usize, f64, f64)> = sub
                    .par_chunks(k)
                    .map(|row| {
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
                        (s1, s2, best_d, sec_d)
                    })
                    .collect();
                for (&o, (s1, s2, b1, b2)) in chunk.iter().zip(res.into_iter()) {
                    n1[o] = s1;
                    d1[o] = b1;
                    n2[o] = s2;
                    d2[o] = b2;
                }
            }
        }
    }

    /// Compute exact 1-medoid objective `costs[c] = sum_o weights[o] * d(o, c)` for all `c in 0..n`.
    pub fn one_medoid_costs(&self, weights: &[f64]) -> Vec<f64> {
        let n = self.n;
        self.add_evals((n * n) as u64);
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![0.0];
        }
        match &self.backend {
            ProviderBackend::Materialized { d_t, .. } => (0..n)
                .into_par_iter()
                .map(|c| {
                    let col = &d_t[c * n..(c + 1) * n];
                    let mut sum = 0.0f64;
                    for o in 0..n {
                        let w = weights[o];
                        if w != 0.0 {
                            sum += w * col[o];
                        }
                    }
                    sum
                })
                .collect(),
            ProviderBackend::FeatureTiled { l2_ctx } => {
                let d = self.d;
                if (!self.use_f32_gemm() || self.needs_f64_finalization) && self.gpu.is_none() {
                    if self.metric == MetricKind::SqEuclidean {
                        let w_tot: f64 = weights.iter().copied().sum();
                        if w_tot <= 0.0 || !w_tot.is_finite() {
                            return vec![0.0; n];
                        }
                        let ref0 = &self.x_f64[0..d];
                        let mut mu_rel = vec![0.0f64; d];
                        for o in 0..n {
                            let wo = weights[o];
                            if wo != 0.0 {
                                let row = &self.x_f64[o * d..(o + 1) * d];
                                for u in 0..d {
                                    mu_rel[u] += wo * (row[u] - ref0[u]);
                                }
                            }
                        }
                        for v in &mut mu_rel {
                            *v /= w_tot;
                        }
                        let s0: f64 = (0..n)
                            .into_par_iter()
                            .map(|o| {
                                let wo = weights[o];
                                if wo == 0.0 {
                                    return 0.0;
                                }
                                let row = &self.x_f64[o * d..(o + 1) * d];
                                let mut sq = 0.0f64;
                                for u in 0..d {
                                    let diff = (row[u] - ref0[u]) - mu_rel[u];
                                    sq += diff * diff;
                                }
                                wo * sq
                            })
                            .sum();
                        return (0..n)
                            .into_par_iter()
                            .map(|c| {
                                let row = &self.x_f64[c * d..(c + 1) * d];
                                let mut sq = 0.0f64;
                                for u in 0..d {
                                    let diff = (row[u] - ref0[u]) - mu_rel[u];
                                    sq += diff * diff;
                                }
                                (s0 + w_tot * sq).max(0.0)
                            })
                            .collect();
                    }
                    if self.metric == MetricKind::Cosine {
                        let prep = self.cosine.as_ref().unwrap();
                        let w_tot: f64 = weights.iter().copied().sum();
                        if w_tot <= 0.0 || !w_tot.is_finite() {
                            return vec![0.0; n];
                        }
                        let mut w_plus = 0.0f64;
                        let mut v_bar = vec![0.0f64; d];
                        for o in 0..n {
                            let wo = weights[o];
                            if !prep.zero_mask[o] {
                                w_plus += wo;
                                if wo != 0.0 {
                                    let uo = prep.row(o);
                                    for u in 0..d {
                                        v_bar[u] += wo * uo[u];
                                    }
                                }
                            }
                        }
                        return (0..n)
                            .into_par_iter()
                            .map(|c| {
                                if prep.zero_mask[c] {
                                    w_plus
                                } else {
                                    let dot = dot_f64(prep.row(c), &v_bar);
                                    (w_tot - dot).max(0.0)
                                }
                            })
                            .collect();
                    }
                }

                // Symmetric upper-triangle 256x256 block-tiling for Euclidean/Manhattan/Chebyshev
                // (or f32-GEMM SqEuclidean/Cosine)
                const BLK: usize = 256;
                let n_blk = (n + BLK - 1) / BLK;
                let mut pairs = Vec::with_capacity(n_blk * (n_blk + 1) / 2);
                for bi in 0..n_blk {
                    for bj in bi..n_blk {
                        pairs.push((bi, bj));
                    }
                }
                let f32_l2_ctx = l2_ctx
                    .as_ref()
                    .filter(|c| c.use_f32 && !c.fallback_to_simd_f64);
                let use_cos_f32 = self.metric == MetricKind::Cosine
                    && self
                        .cosine
                        .as_ref()
                        .is_some_and(|p| !p.u32_data.is_empty());

                pairs
                    .into_par_iter()
                    .fold(
                        || {
                            (
                                vec![0.0f64; n],
                                vec![0.0f64; BLK * BLK],
                                vec![0usize; BLK],
                                vec![0usize; BLK],
                            )
                        },
                        |(mut costs, mut tile_buf, mut rows_idx, mut cols_idx), (bi, bj)| {
                            let r0 = bi * BLK;
                            let r1 = (r0 + BLK).min(n);
                            let m_len = r1 - r0;
                            let c0 = bj * BLK;
                            let c1 = (c0 + BLK).min(n);
                            let b_len = c1 - c0;
                            let tile = &mut tile_buf[..m_len * b_len];

                            if let Some(ctx) = f32_l2_ctx {
                                rows_idx.clear();
                                rows_idx.extend(r0..r1);
                                cols_idx.clear();
                                cols_idx.extend(c0..c1);
                                ctx.eval_tile_into(
                                    &self.x_f64,
                                    &rows_idx,
                                    &cols_idx,
                                    self.metric == MetricKind::SqEuclidean,
                                    true,
                                    tile,
                                );
                            } else if use_cos_f32 {
                                let prep = self.cosine.as_ref().unwrap();
                                rows_idx.clear();
                                rows_idx.extend(r0..r1);
                                cols_idx.clear();
                                cols_idx.extend(c0..c1);
                                prep.eval_tile_into(&rows_idx, &cols_idx, true, tile);
                            } else {
                                match self.metric {
                                    MetricKind::Euclidean | MetricKind::SqEuclidean => {
                                        l2_tile_nt_f64(
                                            &self.x_f64[r0 * d..r1 * d],
                                            &self.x_f64[c0 * d..c1 * d],
                                            tile,
                                            m_len,
                                            b_len,
                                            d,
                                            self.metric == MetricKind::SqEuclidean,
                                        );
                                    }
                                    MetricKind::Cosine => {
                                        let prep = self.cosine.as_ref().unwrap();
                                        let u_all = &prep.u64_data;
                                        let z_mask = &prep.zero_mask;
                                        gemm_nt_f64_tile(
                                            &u_all[r0 * d..r1 * d],
                                            &u_all[c0 * d..c1 * d],
                                            tile,
                                            m_len,
                                            b_len,
                                            d,
                                        );
                                        for ri in 0..m_len {
                                            let r = r0 + ri;
                                            let zr = z_mask[r];
                                            let row_sl = &mut tile[ri * b_len..(ri + 1) * b_len];
                                            for cj in 0..b_len {
                                                let c = c0 + cj;
                                                if r == c {
                                                    row_sl[cj] = 0.0;
                                                } else if zr || z_mask[c] {
                                                    row_sl[cj] = if zr && z_mask[c] {
                                                        0.0
                                                    } else {
                                                        1.0
                                                    };
                                                } else {
                                                    row_sl[cj] = cosine_dist_from_dot(
                                                        prep.row(r),
                                                        prep.row(c),
                                                        row_sl[cj],
                                                    );
                                                }
                                            }
                                        }
                                    }
                                    MetricKind::Manhattan => {
                                        for ri in 0..m_len {
                                            let r = r0 + ri;
                                            let xr = &self.x_f64[r * d..(r + 1) * d];
                                            let start_cj = if bi == bj { ri + 1 } else { 0 };
                                            for cj in start_cj..b_len {
                                                let c = c0 + cj;
                                                tile[ri * b_len + cj] =
                                                    l1_f64(xr, &self.x_f64[c * d..(c + 1) * d]);
                                            }
                                        }
                                    }
                                    MetricKind::Chebyshev => {
                                        for ri in 0..m_len {
                                            let r = r0 + ri;
                                            let xr = &self.x_f64[r * d..(r + 1) * d];
                                            let start_cj = if bi == bj { ri + 1 } else { 0 };
                                            for cj in start_cj..b_len {
                                                let c = c0 + cj;
                                                tile[ri * b_len + cj] =
                                                    linf_f64(xr, &self.x_f64[c * d..(c + 1) * d]);
                                            }
                                        }
                                    }
                                    MetricKind::Precomputed => unreachable!(),
                                }
                            }

                            if bi == bj {
                                for ri in 0..m_len {
                                    let r = r0 + ri;
                                    let wr = weights[r];
                                    let row_sl = &tile[ri * b_len..(ri + 1) * b_len];
                                    for cj in (ri + 1)..b_len {
                                        let c = c0 + cj;
                                        let d_val = row_sl[cj];
                                        let wc = weights[c];
                                        if wc != 0.0 {
                                            costs[r] += wc * d_val;
                                        }
                                        if wr != 0.0 {
                                            costs[c] += wr * d_val;
                                        }
                                    }
                                }
                            } else {
                                for ri in 0..m_len {
                                    let r = r0 + ri;
                                    let wr = weights[r];
                                    let row_sl = &tile[ri * b_len..(ri + 1) * b_len];
                                    for cj in 0..b_len {
                                        let c = c0 + cj;
                                        let d_val = row_sl[cj];
                                        let wc = weights[c];
                                        if wc != 0.0 {
                                            costs[r] += wc * d_val;
                                        }
                                        if wr != 0.0 {
                                            costs[c] += wr * d_val;
                                        }
                                    }
                                }
                            }
                            (costs, tile_buf, rows_idx, cols_idx)
                        },
                    )
                    .map(|(costs, _, _, _)| costs)
                    .reduce(
                        || vec![0.0f64; n],
                        |mut a, b| {
                            for i in 0..n {
                                a[i] += b[i];
                            }
                            a
                        },
                    )
            }
        }
    }

    /// Compute row sums `row_sums[o] = sum_l d(o, l)` (used by `park_jun`).
    pub fn row_sums(&self) -> Vec<f64> {
        let n = self.n;
        self.add_evals((n * n) as u64);
        match &self.backend {
            ProviderBackend::Materialized { d_t, symmetric } => {
                if *symmetric {
                    (0..n)
                        .into_par_iter()
                        .map(|o| d_t[o * n..(o + 1) * n].iter().copied().sum())
                        .collect()
                } else {
                    (0..n)
                        .into_par_iter()
                        .fold(
                            || vec![0.0f64; n],
                            |mut acc, c| {
                                let col = &d_t[c * n..(c + 1) * n];
                                for o in 0..n {
                                    acc[o] += col[o];
                                }
                                acc
                            },
                        )
                        .reduce(
                            || vec![0.0f64; n],
                            |mut a, b| {
                                for o in 0..n {
                                    a[o] += b[o];
                                }
                                a
                            },
                        )
                }
            }
            ProviderBackend::FeatureTiled { .. } => {
                let ones = vec![1.0f64; n];
                // Feature metrics are symmetric, so column sum == row sum!
                self.evals.fetch_sub((n * n) as u64, Ordering::Relaxed);
                self.one_medoid_costs(&ones)
            }
        }
    }

    /// Compute `[j * k + slot]` swap delta matrix for `batch_cands`.
    #[allow(clippy::too_many_arguments)]
    pub fn batched_swap_delta_matrix(
        &self,
        medoids: &[usize],
        batch_cands: &[usize],
        n1: &[usize],
        d1: &[f64],
        d2: &[f64],
        weights: &[f64],
        removal_losses: &[f64],
    ) -> Vec<f64> {
        self.batched_swap_delta_matrix_impl(
            medoids,
            batch_cands,
            n1,
            d1,
            d2,
            weights,
            removal_losses,
            1e-14,
            false,
        )
    }

    /// Exact `f64` `[j * k + slot]` swap delta matrix for `batch_cands`.
    #[allow(clippy::too_many_arguments)]
    pub fn batched_swap_delta_matrix_f64(
        &self,
        medoids: &[usize],
        batch_cands: &[usize],
        n1: &[usize],
        d1: &[f64],
        d2: &[f64],
        weights: &[f64],
        removal_losses: &[f64],
    ) -> Vec<f64> {
        self.batched_swap_delta_matrix_impl(
            medoids,
            batch_cands,
            n1,
            d1,
            d2,
            weights,
            removal_losses,
            1e-14,
            true,
        )
    }

    /// Parallel batched FastPAM1 swap delta evaluation over `batch_cands`.
    /// Returns `(best_slot, best_cand, best_delta, d_winner)` using canonical `(slot, cand)` selection.
    #[allow(clippy::too_many_arguments)]
    pub fn batched_swap_deltas(
        &self,
        medoids: &[usize],
        batch_cands: &[usize],
        n1: &[usize],
        d1: &[f64],
        d2: &[f64],
        weights: &[f64],
        removal_losses: &[f64],
        tie_tol: f64,
    ) -> (isize, isize, f64, Vec<f64>) {
        self.batched_swap_deltas_impl(
            medoids,
            batch_cands,
            n1,
            d1,
            d2,
            weights,
            removal_losses,
            tie_tol,
            false,
        )
    }

    /// Exact `f64` parallel batched FastPAM1 swap delta evaluation over `batch_cands`
    /// (bypassing any `f32` GEMM context).
    #[allow(clippy::too_many_arguments)]
    pub fn batched_swap_deltas_f64(
        &self,
        medoids: &[usize],
        batch_cands: &[usize],
        n1: &[usize],
        d1: &[f64],
        d2: &[f64],
        weights: &[f64],
        removal_losses: &[f64],
        tie_tol: f64,
    ) -> (isize, isize, f64, Vec<f64>) {
        self.batched_swap_deltas_impl(
            medoids,
            batch_cands,
            n1,
            d1,
            d2,
            weights,
            removal_losses,
            tie_tol,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn batched_swap_delta_matrix_impl(
        &self,
        medoids: &[usize],
        batch_cands: &[usize],
        n1: &[usize],
        d1: &[f64],
        d2: &[f64],
        weights: &[f64],
        removal_losses: &[f64],
        _tie_tol: f64,
        force_f64: bool,
    ) -> Vec<f64> {
        #[inline]
        fn neumaier_add(sum: &mut f64, comp: &mut f64, x: f64) {
            let t = *sum + x;
            if sum.abs() >= x.abs() {
                *comp += (*sum - t) + x;
            } else {
                *comp += (x - t) + *sum;
            }
            *sum = t;
        }

        let n = self.n;
        let k = medoids.len();
        let b = batch_cands.len();
        if b == 0 || k == 0 {
            return Vec::new();
        }
        self.add_evals((n * b) as u64);

        if let Some(gpu) = &self.gpu {
            if (!force_f64 || !gpu.uses_f32_gemm())
                && !self.is_precomputed
                && b >= 1
                && n >= 64
                && (self.cuda_force
                    || (self.d >= 64
                        && n.saturating_mul(b).saturating_mul(self.d)
                            >= self.gpu_tile_ops_thresh()))
            {
                if let Some(res) = gpu.batched_swap_delta_matrix_f64(
                    medoids,
                    batch_cands,
                    n1,
                    d1,
                    d2,
                    weights,
                    removal_losses,
                    false,
                ) {
                    return res;
                }
            }
        }

        let use_tiled_gemm_l2 = match &self.backend {
            ProviderBackend::FeatureTiled { .. } => matches!(
                self.metric,
                MetricKind::Cosine | MetricKind::Euclidean | MetricKind::SqEuclidean
            ),
            ProviderBackend::Materialized { .. } => false,
        };

        const CAND_CHUNK: usize = 256;
        let mut out_flat = vec![0.0f64; b * k];

        if use_tiled_gemm_l2 {
            let d = self.d;
            let is_cosine = self.metric == MetricKind::Cosine;
            let squared = self.metric == MetricKind::SqEuclidean;
            let f32_l2_ctx = match &self.backend {
                ProviderBackend::FeatureTiled { l2_ctx: Some(ctx) }
                    if !force_f64 && !is_cosine && ctx.use_f32 && !ctx.fallback_to_simd_f64 =>
                {
                    Some(ctx)
                }
                _ => None,
            };
            let f32_cos_prep = if !force_f64 && is_cosine {
                self.cosine.as_ref().filter(|p| !p.u32_data.is_empty())
            } else {
                None
            };
            let m_blk = if n <= 6144 { 128usize } else { 256usize };
            let n_chunks = if n == 0 { 0 } else { (n + m_blk - 1) / m_blk };

            for (c_idx, c_chunk) in batch_cands.chunks(CAND_CHUNK).enumerate() {
                let c_off = c_idx * CAND_CHUNK;
                let b_c = c_chunk.len();

                let (b_buf_f32, b_buf_f64) = if let Some(ctx) = f32_l2_ctx {
                    let mut buf = vec![0.0f32; b_c * d];
                    for (j, &c) in c_chunk.iter().enumerate() {
                        buf[j * d..(j + 1) * d].copy_from_slice(&ctx.x_work_f32[c * d..(c + 1) * d]);
                    }
                    (buf, Vec::new())
                } else if let Some(prep) = f32_cos_prep {
                    let mut buf = vec![0.0f32; b_c * d];
                    for (j, &c) in c_chunk.iter().enumerate() {
                        buf[j * d..(j + 1) * d]
                            .copy_from_slice(&prep.u32_data[c * d..(c + 1) * d]);
                    }
                    (buf, Vec::new())
                } else {
                    let src_data: &[f64] = if is_cosine {
                        &self.cosine.as_ref().unwrap().u64_data
                    } else {
                        &self.x_f64
                    };
                    let mut buf = vec![0.0f64; b_c * d];
                    for (j, &c) in c_chunk.iter().enumerate() {
                        buf[j * d..(j + 1) * d].copy_from_slice(&src_data[c * d..(c + 1) * d]);
                    }
                    (Vec::new(), buf)
                };

                struct TaskAccum {
                    slot_sum: Vec<f64>,
                    slot_comp: Vec<f64>,
                    dxc_sum: Vec<f64>,
                    dxc_comp: Vec<f64>,
                }

                let n_tasks = rayon::current_num_threads().max(1).min(n_chunks);
                let base_ch = if n_tasks > 0 { n_chunks / n_tasks } else { 0 };
                let rem_ch = if n_tasks > 0 { n_chunks % n_tasks } else { 0 };

                let reduced = (0..n_tasks)
                    .into_par_iter()
                    .map(|task_idx| {
                        let ch_start = task_idx * base_ch + task_idx.min(rem_ch);
                        let ch_end = ch_start + base_ch + usize::from(task_idx < rem_ch);

                        let mut slot_sum = vec![0.0f64; b_c * k];
                        let mut slot_comp = vec![0.0f64; b_c * k];
                        let mut dxc_sum = vec![0.0f64; b_c];
                        let mut dxc_comp = vec![0.0f64; b_c];
                        let mut g_buf_f32 = if f32_l2_ctx.is_some() || f32_cos_prep.is_some() {
                            vec![0.0f32; m_blk * b_c]
                        } else {
                            Vec::new()
                        };
                        let mut tile_f64 = vec![0.0f64; m_blk * b_c];
                        let mut flagged: Vec<(usize, usize)> = Vec::new();
                        let mut b_bail_f64: Option<Vec<f64>> = None;

                        for ch in ch_start..ch_end {
                            let r0 = ch * m_blk;
                            let r1 = (r0 + m_blk).min(n);
                            let m_len = r1 - r0;
                            let tile = &mut tile_f64[..m_len * b_c];

                            if let Some(ctx) = f32_l2_ctx {
                                let g_buf = &mut g_buf_f32[..m_len * b_c];
                                gemm_nt_f32_tile(
                                    &ctx.x_work_f32[r0 * d..r1 * d],
                                    &b_buf_f32,
                                    g_buf,
                                    m_len,
                                    b_c,
                                    d,
                                );
                                let thr = ctx.cancel_thr;
                                flagged.clear();
                                for ri in 0..m_len {
                                    let o = r0 + ri;
                                    let so = ctx.s_f32[o] as f64;
                                    let g_row = &g_buf[ri * b_c..(ri + 1) * b_c];
                                    let t_row = &mut tile[ri * b_c..(ri + 1) * b_c];
                                    for j in 0..b_c {
                                        let cand = c_chunk[j];
                                        if o == cand {
                                            t_row[j] = 0.0;
                                            continue;
                                        }
                                        let sc = ctx.s_f32[cand] as f64;
                                        let sum_s = so + sc;
                                        let d2 = (sum_s - 2.0 * (g_row[j] as f64)).max(0.0);
                                        if ctx.repair_enabled
                                            && (!d2.is_finite()
                                                || !sum_s.is_finite()
                                                || d2 <= thr * sum_s)
                                        {
                                            flagged.push((ri, j));
                                        } else {
                                            t_row[j] = if squared { d2 } else { d2.sqrt() };
                                        }
                                    }
                                }
                                let tile_elems = m_len * b_c;
                                if tile_elems >= 16 && flagged.len() * 4 > tile_elems {
                                    let b_f64 = b_bail_f64.get_or_insert_with(|| {
                                        let mut buf = vec![0.0f64; b_c * d];
                                        for (j, &cand) in c_chunk.iter().enumerate() {
                                            buf[j * d..(j + 1) * d]
                                                .copy_from_slice(&self.x_f64[cand * d..(cand + 1) * d]);
                                        }
                                        buf
                                    });
                                    l2_tile_nt_f64(
                                        &self.x_f64[r0 * d..r1 * d],
                                        b_f64,
                                        tile,
                                        m_len,
                                        b_c,
                                        d,
                                        squared,
                                    );
                                    for ri in 0..m_len {
                                        let o = r0 + ri;
                                        for (j, &cand) in c_chunk.iter().enumerate() {
                                            if o == cand {
                                                tile[ri * b_c + j] = 0.0;
                                            }
                                        }
                                    }
                                } else {
                                    let mut f_idx = 0usize;
                                    let f_len = flagged.len();
                                    while f_idx < f_len {
                                        let ri = flagged[f_idx].0;
                                        let o = r0 + ri;
                                        let xo = &self.x_f64[o * d..(o + 1) * d];
                                        let mut f_end = f_idx + 1;
                                        while f_end < f_len && flagged[f_end].0 == ri {
                                            f_end += 1;
                                        }
                                        let row_off = ri * b_c;
                                        while f_idx + 4 <= f_end {
                                            let j0 = flagged[f_idx].1;
                                            let j1 = flagged[f_idx + 1].1;
                                            let j2 = flagged[f_idx + 2].1;
                                            let j3 = flagged[f_idx + 3].1;
                                            let c0 = c_chunk[j0];
                                            let c1 = c_chunk[j1];
                                            let c2 = c_chunk[j2];
                                            let c3 = c_chunk[j3];
                                            let sqs = l2_sq_f64_1x4(
                                                xo,
                                                &self.x_f64[c0 * d..(c0 + 1) * d],
                                                &self.x_f64[c1 * d..(c1 + 1) * d],
                                                &self.x_f64[c2 * d..(c2 + 1) * d],
                                                &self.x_f64[c3 * d..(c3 + 1) * d],
                                            );
                                            let v0 = sqs[0].max(0.0);
                                            let v1 = sqs[1].max(0.0);
                                            let v2 = sqs[2].max(0.0);
                                            let v3 = sqs[3].max(0.0);
                                            tile[row_off + j0] =
                                                if squared { v0 } else { v0.sqrt() };
                                            tile[row_off + j1] =
                                                if squared { v1 } else { v1.sqrt() };
                                            tile[row_off + j2] =
                                                if squared { v2 } else { v2.sqrt() };
                                            tile[row_off + j3] =
                                                if squared { v3 } else { v3.sqrt() };
                                            f_idx += 4;
                                        }
                                        while f_idx < f_end {
                                            let j = flagged[f_idx].1;
                                            let cand = c_chunk[j];
                                            let sq = l2_sq_f64(
                                                xo,
                                                &self.x_f64[cand * d..(cand + 1) * d],
                                            )
                                            .max(0.0);
                                            tile[row_off + j] =
                                                if squared { sq } else { sq.sqrt() };
                                            f_idx += 1;
                                        }
                                    }
                                }
                            } else if let Some(prep) = f32_cos_prep {
                                let g_buf = &mut g_buf_f32[..m_len * b_c];
                                gemm_nt_f32_tile(
                                    &prep.u32_data[r0 * d..r1 * d],
                                    &b_buf_f32,
                                    g_buf,
                                    m_len,
                                    b_c,
                                    d,
                                );
                                let z_mask = &prep.zero_mask;
                                flagged.clear();
                                for ri in 0..m_len {
                                    let o = r0 + ri;
                                    let zo = z_mask[o];
                                    let g_row = &g_buf[ri * b_c..(ri + 1) * b_c];
                                    let t_row = &mut tile[ri * b_c..(ri + 1) * b_c];
                                    for j in 0..b_c {
                                        let cand = c_chunk[j];
                                        if o == cand {
                                            t_row[j] = 0.0;
                                        } else if zo || z_mask[cand] {
                                            t_row[j] = if zo && z_mask[cand] { 0.0 } else { 1.0 };
                                        } else {
                                            let g = g_row[j];
                                            let dot = (g as f64).clamp(-1.0, 1.0);
                                            let d_cos = (1.0 - dot).clamp(0.0, 2.0);
                                            if prep.repair_enabled
                                                && (!g.is_finite() || d_cos <= 1e-3)
                                            {
                                                flagged.push((ri, j));
                                            } else {
                                                t_row[j] = d_cos;
                                            }
                                        }
                                    }
                                }
                                let tile_elems = m_len * b_c;
                                if tile_elems >= 16 && flagged.len() * 4 > tile_elems {
                                    let b_f64 = b_bail_f64.get_or_insert_with(|| {
                                        let mut buf = vec![0.0f64; b_c * d];
                                        for (j, &cand) in c_chunk.iter().enumerate() {
                                            buf[j * d..(j + 1) * d]
                                                .copy_from_slice(prep.row(cand));
                                        }
                                        buf
                                    });
                                    gemm_nt_f64_tile(
                                        &prep.u64_data[r0 * d..r1 * d],
                                        b_f64,
                                        tile,
                                        m_len,
                                        b_c,
                                        d,
                                    );
                                    for ri in 0..m_len {
                                        let o = r0 + ri;
                                        let zo = z_mask[o];
                                        let t_row = &mut tile[ri * b_c..(ri + 1) * b_c];
                                        for j in 0..b_c {
                                            let cand = c_chunk[j];
                                            if o == cand {
                                                t_row[j] = 0.0;
                                            } else if zo || z_mask[cand] {
                                                t_row[j] =
                                                    if zo && z_mask[cand] { 0.0 } else { 1.0 };
                                            } else {
                                                t_row[j] = cosine_dist_from_dot(
                                                    prep.row(o),
                                                    prep.row(cand),
                                                    t_row[j],
                                                );
                                            }
                                        }
                                    }
                                } else {
                                    for &(ri, j) in flagged.iter() {
                                        let o = r0 + ri;
                                        let cand = c_chunk[j];
                                        let hc = prep.half_chord_pair(o, cand);
                                        tile[ri * b_c + j] = (hc * hc).clamp(0.0, 2.0);
                                    }
                                }
                            } else if is_cosine {
                                let prep = self.cosine.as_ref().unwrap();
                                gemm_nt_f64_tile(
                                    &prep.u64_data[r0 * d..r1 * d],
                                    &b_buf_f64,
                                    tile,
                                    m_len,
                                    b_c,
                                    d,
                                );
                                let z_mask = &prep.zero_mask;
                                for ri in 0..m_len {
                                    let o = r0 + ri;
                                    let zo = z_mask[o];
                                    let t_row = &mut tile[ri * b_c..(ri + 1) * b_c];
                                    for j in 0..b_c {
                                        let cand = c_chunk[j];
                                        if o == cand {
                                            t_row[j] = 0.0;
                                        } else if zo || z_mask[cand] {
                                            t_row[j] = if zo && z_mask[cand] { 0.0 } else { 1.0 };
                                        } else {
                                            t_row[j] = cosine_dist_from_dot(
                                                prep.row(o),
                                                prep.row(cand),
                                                t_row[j],
                                            );
                                        }
                                    }
                                }
                            } else {
                                l2_tile_nt_f64(
                                    &self.x_f64[r0 * d..r1 * d],
                                    &b_buf_f64,
                                    tile,
                                    m_len,
                                    b_c,
                                    d,
                                    squared,
                                );
                                for ri in 0..m_len {
                                    let o = r0 + ri;
                                    for (j, &cand) in c_chunk.iter().enumerate() {
                                        if o == cand {
                                            tile[ri * b_c + j] = 0.0;
                                        }
                                    }
                                }
                            }

                            for ri in 0..m_len {
                                let o = r0 + ri;
                                let w_o = weights[o];
                                if w_o == 0.0 {
                                    continue;
                                }
                                let d1_o = d1[o];
                                let d2_o = d2[o];
                                let own = n1[o];
                                let row_t = &tile[ri * b_c..(ri + 1) * b_c];
                                for j in 0..b_c {
                                    let d_oc = row_t[j];
                                    if d_oc < d1_o {
                                        neumaier_add(
                                            &mut dxc_sum[j],
                                            &mut dxc_comp[j],
                                            w_o * (d_oc - d1_o),
                                        );
                                        neumaier_add(
                                            &mut slot_sum[j * k + own],
                                            &mut slot_comp[j * k + own],
                                            w_o * (d1_o - d2_o),
                                        );
                                    } else if d_oc < d2_o {
                                        neumaier_add(
                                            &mut slot_sum[j * k + own],
                                            &mut slot_comp[j * k + own],
                                            w_o * (d_oc - d2_o),
                                        );
                                    }
                                }
                            }
                        }

                        TaskAccum {
                            slot_sum,
                            slot_comp,
                            dxc_sum,
                            dxc_comp,
                        }
                    })
                    .reduce_with(|mut a, b_acc| {
                        for j in 0..b_c {
                            neumaier_add(&mut a.dxc_sum[j], &mut a.dxc_comp[j], b_acc.dxc_sum[j]);
                            neumaier_add(&mut a.dxc_sum[j], &mut a.dxc_comp[j], b_acc.dxc_comp[j]);
                        }
                        for idx in 0..(b_c * k) {
                            neumaier_add(
                                &mut a.slot_sum[idx],
                                &mut a.slot_comp[idx],
                                b_acc.slot_sum[idx],
                            );
                            neumaier_add(
                                &mut a.slot_sum[idx],
                                &mut a.slot_comp[idx],
                                b_acc.slot_comp[idx],
                            );
                        }
                        a
                    });

                if let Some(reduced) = reduced {
                    for j in 0..b_c {
                        let dst = &mut out_flat[(c_off + j) * k..(c_off + j + 1) * k];
                        let dx_s = reduced.dxc_sum[j];
                        let dx_c = reduced.dxc_comp[j];
                        for s in 0..k {
                            let idx = j * k + s;
                            let mut sum = removal_losses[s];
                            let mut comp = 0.0f64;
                            neumaier_add(&mut sum, &mut comp, dx_s);
                            neumaier_add(&mut sum, &mut comp, dx_c);
                            neumaier_add(&mut sum, &mut comp, reduced.slot_sum[idx]);
                            neumaier_add(&mut sum, &mut comp, reduced.slot_comp[idx]);
                            dst[s] = sum + comp;
                        }
                    }
                } else {
                    for j in 0..b_c {
                        let dst = &mut out_flat[(c_off + j) * k..(c_off + j + 1) * k];
                        dst.copy_from_slice(removal_losses);
                    }
                }
            }
            out_flat
        } else {
            // Materialized D_T or Manhattan/Chebyshev per-candidate parallel path with O(1) Neumaier
            for (c_idx, c_chunk) in batch_cands.chunks(CAND_CHUNK).enumerate() {
                let c_off = c_idx * CAND_CHUNK;
                let b_c = c_chunk.len();
                out_flat[c_off * k..(c_off + b_c) * k]
                    .par_chunks_mut(k)
                    .enumerate()
                    .for_each(|(j, slots)| {
                        let cand = c_chunk[j];
                        let mut slot_sum = vec![0.0f64; k];
                        let mut slot_comp = vec![0.0f64; k];
                        let mut dxc_sum = 0.0f64;
                        let mut dxc_comp = 0.0f64;

                        let mut accum_o = |o: usize, d_oc: f64| {
                            let w_o = weights[o];
                            if w_o == 0.0 {
                                return;
                            }
                            let d1_o = d1[o];
                            let d2_o = d2[o];
                            let own = n1[o];
                            if d_oc < d1_o {
                                neumaier_add(&mut dxc_sum, &mut dxc_comp, w_o * (d_oc - d1_o));
                                neumaier_add(
                                    &mut slot_sum[own],
                                    &mut slot_comp[own],
                                    w_o * (d1_o - d2_o),
                                );
                            } else if d_oc < d2_o {
                                neumaier_add(
                                    &mut slot_sum[own],
                                    &mut slot_comp[own],
                                    w_o * (d_oc - d2_o),
                                );
                            }
                        };

                        match &self.backend {
                            ProviderBackend::Materialized { d_t, .. }
                                if !(force_f64 && self.needs_f64_finalization) =>
                            {
                                let col = &d_t[cand * n..(cand + 1) * n];
                                for o in 0..n {
                                    accum_o(o, col[o]);
                                }
                            }
                            _ => match self.metric {
                                MetricKind::Cosine => {
                                    let prep = self.cosine.as_ref().unwrap();
                                    for o in 0..n {
                                        accum_o(o, prep.cosine_pair(o, cand));
                                    }
                                }
                                MetricKind::Euclidean => {
                                    let xc = &self.x_f64[cand * self.d..(cand + 1) * self.d];
                                    for o in 0..n {
                                        let d_oc = if o == cand {
                                            0.0
                                        } else {
                                            l2_f64(&self.x_f64[o * self.d..(o + 1) * self.d], xc)
                                        };
                                        accum_o(o, d_oc);
                                    }
                                }
                                MetricKind::SqEuclidean => {
                                    let xc = &self.x_f64[cand * self.d..(cand + 1) * self.d];
                                    for o in 0..n {
                                        let d_oc = if o == cand {
                                            0.0
                                        } else {
                                            l2_sq_f64(
                                                &self.x_f64[o * self.d..(o + 1) * self.d],
                                                xc,
                                            )
                                            .max(0.0)
                                        };
                                        accum_o(o, d_oc);
                                    }
                                }
                                MetricKind::Manhattan => {
                                    let xc = &self.x_f64[cand * self.d..(cand + 1) * self.d];
                                    for o in 0..n {
                                        let d_oc = if o == cand {
                                            0.0
                                        } else {
                                            l1_f64(&self.x_f64[o * self.d..(o + 1) * self.d], xc)
                                        };
                                        accum_o(o, d_oc);
                                    }
                                }
                                MetricKind::Chebyshev => {
                                    let xc = &self.x_f64[cand * self.d..(cand + 1) * self.d];
                                    for o in 0..n {
                                        let d_oc = if o == cand {
                                            0.0
                                        } else {
                                            linf_f64(
                                                &self.x_f64[o * self.d..(o + 1) * self.d],
                                                xc,
                                            )
                                        };
                                        accum_o(o, d_oc);
                                    }
                                }
                                MetricKind::Precomputed => unreachable!(),
                            },
                        }
                        for s in 0..k {
                            let mut sum = removal_losses[s];
                            let mut comp = 0.0f64;
                            neumaier_add(&mut sum, &mut comp, dxc_sum);
                            neumaier_add(&mut sum, &mut comp, dxc_comp);
                            neumaier_add(&mut sum, &mut comp, slot_sum[s]);
                            neumaier_add(&mut sum, &mut comp, slot_comp[s]);
                            slots[s] = sum + comp;
                        }
                    });
            }
            out_flat
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn batched_swap_deltas_impl(
        &self,
        medoids: &[usize],
        batch_cands: &[usize],
        n1: &[usize],
        d1: &[f64],
        d2: &[f64],
        weights: &[f64],
        removal_losses: &[f64],
        tie_tol: f64,
        force_f64: bool,
    ) -> (isize, isize, f64, Vec<f64>) {
        let n = self.n;
        let k = medoids.len();
        let b = batch_cands.len();
        if b == 0 || k == 0 {
            return (-1, -1, 0.0, Vec::new());
        }
        let flat_deltas = self.batched_swap_delta_matrix_impl(
            medoids,
            batch_cands,
            n1,
            d1,
            d2,
            weights,
            removal_losses,
            tie_tol,
            force_f64,
        );

        // Canonical sequential `(slot, cand)` scan matching `select_best_swap_sequential`
        let mut best_slot: isize = -1;
        let mut best_cand: isize = -1;
        let mut best_delta = 0.0f64;

        for slot in 0..k {
            for j in 0..b {
                let val = flat_deltas[j * k + slot];
                let better = if tie_tol <= 0.0 {
                    val < best_delta
                } else {
                    val < best_delta - tie_tol
                };
                if better {
                    best_delta = val;
                    best_slot = slot as isize;
                    best_cand = batch_cands[j] as isize;
                }
            }
        }

        let mut d_winner = Vec::new();
        if best_slot >= 0 {
            d_winner.resize(n, 0.0);
            let win_c = best_cand as usize;
            let mut gpu_done = false;
            if let Some(gpu) = &self.gpu {
                if (!force_f64 || !gpu.uses_f32_gemm()) && !self.is_precomputed && n >= 64 {
                    gpu_done = gpu.eval_col_f64(win_c, &mut d_winner).is_some();
                }
            }
            if !gpu_done {
                // Already counted in batched evaluation; copy without double-counting evals
                match &self.backend {
                    ProviderBackend::Materialized { d_t, .. }
                        if !(force_f64 && self.needs_f64_finalization) =>
                    {
                        d_winner.copy_from_slice(&d_t[win_c * n..(win_c + 1) * n]);
                    }
                    _ => {
                        self.col_into_f64_inner(win_c, &mut d_winner);
                    }
                }
            }
        }
        let _ = medoids;
        (best_slot, best_cand, best_delta, d_winner)
    }

    /// Single-pass tiled bipartite Lagrangian column costs:
    /// `c[j] = sum_{i=0..m-1} min(0.0, w_core[i] * d(w_idx[i], j) - lam[i])` for all `j in 0..n`.
    /// Includes rows with `w_core[i] == 0.0` so `-lam[i]` contributes whenever `lam[i] > 0.0`.
    pub(crate) fn bipartite_lagrangian_column_costs(
        &self,
        w_idx: &[usize],
        w_core: &[f64],
        lam: &[f64],
    ) -> Vec<f64> {
        let n = self.n;
        let m = w_idx.len();
        debug_assert_eq!(m, w_core.len());
        debug_assert_eq!(m, lam.len());
        let mut c_vec = vec![0.0f64; n];
        if m == 0 || n == 0 {
            return c_vec;
        }
        if let Some(gpu) = &self.gpu {
            if !self.is_precomputed
                && m.saturating_mul(n).saturating_mul(self.d) >= self.gpu_tile_ops_thresh()
            {
                if let Some(res) = gpu.bipartite_lagrangian_column_costs_f64(w_idx, w_core, lam) {
                    self.add_evals((m * n) as u64);
                    return res;
                }
            }
        }
        match &self.backend {
            ProviderBackend::Materialized { d_t, .. } if !self.needs_f64_finalization => {
                self.add_evals((m * n) as u64);
                c_vec.par_iter_mut().enumerate().for_each(|(col, dst)| {
                    let col_slice = &d_t[col * n..(col + 1) * n];
                    let mut sum = 0.0f64;
                    for i in 0..m {
                        let v = w_core[i] * col_slice[w_idx[i]] - lam[i];
                        if v < 0.0 {
                            sum += v;
                        }
                    }
                    *dst = sum;
                });
            }
            _ => {
                let r_blk = 1024usize;
                let c_blk = 2048usize;
                for r0 in (0..m).step_by(r_blk) {
                    let r1 = (r0 + r_blk).min(m);
                    let rows = &w_idx[r0..r1];
                    let m_len = r1 - r0;
                    for c0 in (0..n).step_by(c_blk) {
                        let c1 = (c0 + c_blk).min(n);
                        let cols: Vec<usize> = (c0..c1).collect();
                        let b_len = cols.len();
                        let tile = self.row_subset_cols(rows, &cols);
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
            }
        }
        c_vec
    }

    /// Single-pass tiled exact full-space `TD_X` evaluation over `U = union(proposals)`.
    pub(crate) fn eval_union_td(&self, weights: &[f64], proposals: &[Vec<usize>]) -> Vec<f64> {
        let p_len = proposals.len();
        let mut out = vec![0.0f64; p_len];
        if p_len == 0 {
            return out;
        }
        let mut u_cols: Vec<usize> = proposals.iter().flat_map(|p| p.iter().copied()).collect();
        u_cols.sort_unstable();
        u_cols.dedup();
        if u_cols.is_empty() {
            return out;
        }
        let u_len = u_cols.len();
        let local_props: Vec<Vec<usize>> = proposals
            .iter()
            .map(|p| {
                p.iter()
                    .map(|c| u_cols.binary_search(c).unwrap())
                    .collect()
            })
            .collect();

        let n = self.n;
        if let Some(gpu) = &self.gpu {
            if !self.is_precomputed
                && n.saturating_mul(u_len).saturating_mul(self.d) >= self.gpu_tile_ops_thresh()
            {
                if let Some(res) = gpu.eval_union_td_f64(weights, proposals) {
                    self.add_evals((n * u_len) as u64);
                    return res;
                }
            }
        }
        match &self.backend {
            ProviderBackend::Materialized { d_t, .. } if !self.needs_f64_finalization => {
                self.add_evals((n * u_len) as u64);
                let chunk_sz = 1024usize;
                let partial: Vec<Vec<f64>> = (0..n)
                    .step_by(chunk_sz)
                    .collect::<Vec<_>>()
                    .into_par_iter()
                    .map(|r0| {
                        let r1 = (r0 + chunk_sz).min(n);
                        let mut acc = vec![0.0f64; p_len];
                        for o in r0..r1 {
                            let w_o = weights[o];
                            if w_o == 0.0 {
                                continue;
                            }
                            for (pi, lp) in local_props.iter().enumerate() {
                                let mut mn = f64::INFINITY;
                                for &uc in lp {
                                    let d_val = d_t[u_cols[uc] * n + o];
                                    if d_val < mn {
                                        mn = d_val;
                                    }
                                }
                                acc[pi] += w_o * mn;
                            }
                        }
                        acc
                    })
                    .collect();
                for acc in partial {
                    for pi in 0..p_len {
                        out[pi] += acc[pi];
                    }
                }
            }
            _ => {
                let m_blk = 2048usize;
                for r0 in (0..n).step_by(m_blk) {
                    let r1 = (r0 + m_blk).min(n);
                    let m_len = r1 - r0;
                    let rows: Vec<usize> = (r0..r1).collect();
                    let tile = self.row_subset_cols(&rows, &u_cols);
                    let block_acc = (0..m_len)
                        .into_par_iter()
                        .fold(
                            || vec![0.0f64; p_len],
                            |mut acc, ri| {
                                let w_o = weights[r0 + ri];
                                if w_o != 0.0 {
                                    let row_t = &tile[ri * u_len..(ri + 1) * u_len];
                                    for (pi, lp) in local_props.iter().enumerate() {
                                        let mut mn = f64::INFINITY;
                                        for &uc in lp {
                                            let d_val = row_t[uc];
                                            if d_val < mn {
                                                mn = d_val;
                                            }
                                        }
                                        acc[pi] += w_o * mn;
                                    }
                                }
                                acc
                            },
                        )
                        .reduce(
                            || vec![0.0f64; p_len],
                            |mut a, b_acc| {
                                for pi in 0..p_len {
                                    a[pi] += b_acc[pi];
                                }
                                a
                            },
                        );
                    for pi in 0..p_len {
                        out[pi] += block_acc[pi];
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::FastRng;

    #[test]
    fn os_available_ram_bytes_is_positive() {
        let bytes = os_available_ram_bytes();
        assert!(bytes >= 64 * 1024 * 1024, "unexpected RAM bytes: {bytes}");
    }

    #[test]
    fn f64_mode_skips_l2_gemm_ctx_and_auto_enables_at_d64() {
        let n = 80usize;
        let d = 128usize;
        let mut rng = FastRng::from_seed(11);
        let x: Vec<f64> = (0..n * d).map(|_| rng.next_f64() * 2.0 - 1.0).collect();

        // BUG-S2-01: PrecisionMode::F64 must not allocate L2GemmContext
        let prov_f64 = DistanceProvider::from_features(
            &ValidatedFeatures::F64 { data: x.clone(), n, d },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            true,
            PrecisionMode::F64,
            false,
            0.4,
        );
        assert!(prov_f64.l2_gemm_ctx().is_none());
        assert!(!prov_f64.use_f32_gemm());
        assert!(!prov_f64.needs_f64_finalization);

        // R5 / BUG-S1-07: PrecisionMode::Auto enables Higham-repaired f32 GEMM at d >= 64 on f64 input
        let prov_auto = DistanceProvider::from_features(
            &ValidatedFeatures::F64 { data: x.clone(), n, d },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            true,
            PrecisionMode::Auto,
            false,
            0.4,
        );
        assert!(prov_auto.use_f32_gemm());
        assert!(prov_auto.needs_f64_finalization);

        // force_f64 = true disables f32 GEMM under Auto
        let prov_forced = DistanceProvider::from_features(
            &ValidatedFeatures::F64 { data: x.clone(), n, d },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            true,
            PrecisionMode::Auto,
            true,
            0.4,
        );
        assert!(!prov_forced.use_f32_gemm());
        assert!(prov_forced.l2_gemm_ctx().is_none());

        // BUG-S2-07a: Cosine drops duplicate x_f64 and enables f32 GEMM at d >= 64 under Auto
        let prov_cos = DistanceProvider::from_features(
            &ValidatedFeatures::F64 { data: x, n, d },
            MetricKind::Cosine,
            false,
            AssumptionClass::A2,
            true,
            PrecisionMode::Auto,
            false,
            0.4,
        );
        assert!(prov_cos.x_f64.is_empty());
        assert_eq!(prov_cos.feature_data().len(), n * d);
        assert!(prov_cos.use_f32_gemm());
        assert!(prov_cos.needs_f64_finalization);
    }

    #[test]
    fn cosine_f32_gemm_and_tiny_angle_repair_match_f64() {
        let n = 90usize;
        let d = 64usize;
        let mut rng = FastRng::from_seed(23);
        let mut x: Vec<f64> = (0..n * d).map(|_| rng.next_f64() * 2.0 - 1.0).collect();
        // Zero-norm rows
        x[0..d].fill(0.0);
        x[d..2 * d].fill(0.0);
        // Tiny-angle pair (rows 2 and 3)
        for u in 0..d {
            x[3 * d + u] = x[2 * d + u] + 1e-8 * ((u as f64) + 1.0);
        }

        let prov_auto = DistanceProvider::from_features(
            &ValidatedFeatures::F64 { data: x.clone(), n, d },
            MetricKind::Cosine,
            false,
            AssumptionClass::A2,
            true,
            PrecisionMode::Auto,
            false,
            0.4,
        );
        let prov_f64 = DistanceProvider::from_features(
            &ValidatedFeatures::F64 { data: x, n, d },
            MetricKind::Cosine,
            false,
            AssumptionClass::A2,
            true,
            PrecisionMode::F64,
            false,
            0.4,
        );

        let mut c_auto = vec![0.0; n];
        let mut c_f64 = vec![0.0; n];
        prov_auto.col_into(2, &mut c_auto);
        prov_auto.col_into_f64(2, &mut c_f64);
        assert!((c_auto[3] - c_f64[3]).abs() <= 1e-12);
        assert_eq!(c_auto[0], 1.0);
        assert_eq!(c_auto[2], 0.0);

        let cols = [0usize, 1, 2, 3, 17, 42];
        let cm_auto = prov_auto.cols_colmajor(&cols);
        let cm_strict = prov_auto.cols_colmajor_f64(&cols);
        let cm_f64 = prov_f64.cols_colmajor(&cols);
        for i in 0..cm_auto.len() {
            assert_eq!(cm_strict[i], cm_f64[i]);
            assert!((cm_auto[i] - cm_f64[i]).abs() <= 1e-5);
        }

        let rows: Vec<usize> = (0..20).collect();
        let sub_auto = prov_auto.row_subset_cols(&rows, &cols);
        let sub_f64 = prov_f64.row_subset_cols_f64(&rows, &cols);
        for i in 0..sub_auto.len() {
            assert!((sub_auto[i] - sub_f64[i]).abs() <= 1e-5);
        }
        // Tiny-angle entry (row 2, col 3) must be repaired to f64 precision
        assert!((sub_auto[2 * cols.len() + 3] - sub_f64[2 * cols.len() + 3]).abs() <= 1e-12);
    }

    #[test]
    fn l2_eval_tile_into_parallel_higham_repair_matches_f64() {
        let n = 280usize;
        let d = 128usize;
        let mut rng = FastRng::from_seed(31);
        let mut x: Vec<f64> = (0..n * d)
            .map(|_| 1e6 + rng.next_f64() * 2.0 - 1.0)
            .collect();
        // Near-duplicate pair
        for u in 0..d {
            x[d + u] = x[u] + 1e-6;
        }
        let ctx = L2GemmContext::new(&x, n, d, PrecisionMode::Auto, false);
        assert!(ctx.use_f32);
        let rows: Vec<usize> = (0..n).collect();
        let cols: Vec<usize> = (0..n).collect();
        let mut out_f32 = vec![0.0f64; n * n];
        ctx.eval_tile_into(&x, &rows, &cols, false, true, &mut out_f32);

        let mut out_ref = vec![0.0f64; n * n];
        l2_tile_nt_f64(&x, &x, &mut out_ref, n, n, d, false);
        for i in 0..n {
            out_ref[i * n + i] = 0.0;
        }

        for i in 0..(n * n) {
            let err = (out_f32[i] - out_ref[i]).abs();
            assert!(
                err <= 1e-4 * out_ref[i].max(1.0),
                "Higham error too large at {i}: got={}, ref={}",
                out_f32[i],
                out_ref[i]
            );
        }
        // Repaired near-duplicate pair (0, 1)
        assert!((out_f32[1] - out_ref[1]).abs() <= 1e-12);
    }

    #[test]
    fn batched_swap_deltas_compensated_o1_and_b_gt_256() {
        let n = 340usize;
        let d = 64usize;
        let k = 6usize;
        let mut rng = FastRng::from_seed(47);
        let mut x: Vec<f64> = (0..n * d)
            .map(|_| 1e6 + rng.next_f64() * 0.5)
            .collect();
        // Inject large outlier to make removal_losses huge and trigger cancellation regimes
        for u in 0..d {
            x[u] = 2e6;
        }
        let weights: Vec<f64> = (0..n).map(|i| 1.0 + (i % 5) as f64).collect();
        let medoids = vec![0usize, 10, 50, 100, 150, 200];
        let mut is_med = vec![false; n];
        for &m in &medoids {
            is_med[m] = true;
        }
        let cands: Vec<usize> = (0..n).filter(|&i| !is_med[i]).collect();
        assert!(cands.len() > 256);

        let prov_auto = DistanceProvider::from_features(
            &ValidatedFeatures::F64 { data: x.clone(), n, d },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            true,
            PrecisionMode::Auto,
            false,
            0.4,
        );
        let prov_f64 = DistanceProvider::from_features(
            &ValidatedFeatures::F64 { data: x, n, d },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            true,
            PrecisionMode::F64,
            false,
            0.4,
        );

        let (n1, _n2, d1, d2) = prov_f64.nearest_two(&medoids);
        let mut rem = vec![0.0f64; k];
        for o in 0..n {
            rem[n1[o]] += weights[o] * (d2[o] - d1[o]);
        }

        let mat_f64 = prov_f64.batched_swap_delta_matrix(
            &medoids, &cands, &n1, &d1, &d2, &weights, &rem,
        );
        let mat_auto = prov_auto.batched_swap_delta_matrix(
            &medoids, &cands, &n1, &d1, &d2, &weights, &rem,
        );
        assert_eq!(mat_f64.len(), cands.len() * k);
        assert_eq!(mat_auto.len(), cands.len() * k);

        // Compare against naive direct O(nk) f64 computation with tol=0
        let mut best_naive_s = -1isize;
        let mut best_naive_c = -1isize;
        let mut best_naive_d = 0.0f64;
        for slot in 0..k {
            for (j, &c) in cands.iter().enumerate() {
                let mut sum = 0.0f64;
                for o in 0..n {
                    let doc = prov_f64.pair_raw_f64(o, c);
                    let g = if doc < d1[o] { weights[o] * (doc - d1[o]) } else { 0.0 };
                    let l_o = weights[o] * (doc.min(d2[o]) - d1[o]);
                    sum += if n1[o] == slot { l_o } else { g };
                }
                let got_f64 = mat_f64[j * k + slot];
                let scale = rem.iter().copied().fold(1.0f64, f64::max);
                assert!(
                    (got_f64 - sum).abs() <= 1e-11 * scale,
                    "compensated mismatch at ({j}, {slot}): got={got_f64}, naive={sum}"
                );
                let got_auto = mat_auto[j * k + slot];
                assert!(
                    (got_auto - sum).abs() <= 1e-4 * scale,
                    "auto f32 mismatch at ({j}, {slot}): got={got_auto}, naive={sum}"
                );
                if sum < best_naive_d {
                    best_naive_d = sum;
                    best_naive_s = slot as isize;
                    best_naive_c = c as isize;
                }
            }
        }
        let (bs, bc, bd, _) = prov_f64.batched_swap_deltas_f64(
            &medoids, &cands, &n1, &d1, &d2, &weights, &rem, 0.0,
        );
        assert_eq!((bs, bc), (best_naive_s, best_naive_c));
        assert!((bd - best_naive_d).abs() <= 1e-11 * best_naive_d.abs().max(1.0));
    }

    #[test]
    fn rho_pair_materialized_sqeuclidean_and_tiny_angle_cosine() {
        let n = 10usize;
        let d = 16usize;
        let mut rng = FastRng::from_seed(55);
        let mut x: Vec<f64> = (0..n * d).map(|_| rng.next_f64() * 2.0 - 1.0).collect();
        for u in 0..d {
            x[d + u] = x[u] + 1e-8 * ((u as f64) + 1.0);
        }

        for metric in [MetricKind::SqEuclidean, MetricKind::Cosine] {
            let mat = DistanceProvider::from_features(
                &ValidatedFeatures::F64 { data: x.clone(), n, d },
                metric,
                false,
                AssumptionClass::A2,
                false,
                PrecisionMode::F64,
                false,
                0.4,
            );
            let tiled = DistanceProvider::from_features(
                &ValidatedFeatures::F64 { data: x.clone(), n, d },
                metric,
                false,
                AssumptionClass::A2,
                true,
                PrecisionMode::F64,
                false,
                0.4,
            );
            assert!(mat.is_materialized());
            assert!(!tiled.is_materialized());
            for a in 0..n {
                for b in 0..n {
                    let r_mat = mat.rho_pair(a, b, 2);
                    let r_tiled = tiled.rho_pair(a, b, 2);
                    assert!(
                        (r_mat - r_tiled).abs() <= 1e-12,
                        "rho_pair mismatch ({a},{b}) for {metric:?}: mat={r_mat}, tiled={r_tiled}"
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_policy_gates_and_f64_guard() {
        use std::sync::atomic::{AtomicBool, Ordering as AtOrdering};

        struct RecordingGpu {
            col_called: AtomicBool,
            sub_called: AtomicBool,
            swap_called: AtomicBool,
            last_direct_hi: AtomicBool,
        }
        impl GpuDistanceAccel for RecordingGpu {
            fn eval_col_f64(&self, _col: usize, d_out: &mut [f64]) -> Option<()> {
                self.col_called.store(true, AtOrdering::SeqCst);
                d_out.fill(0.0);
                Some(())
            }
            fn eval_submatrix_f64(
                &self,
                _rows: &[usize],
                _cols: &[usize],
                _metric_override: Option<MetricKind>,
                out: &mut [f64],
            ) -> Option<()> {
                self.sub_called.store(true, AtOrdering::SeqCst);
                out.fill(0.0);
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
                medoids: &[usize],
                batch_cands: &[usize],
                _n1: &[usize],
                _d1: &[f64],
                _d2: &[f64],
                _weights: &[f64],
                _removal_losses: &[f64],
                direct_hi: bool,
            ) -> Option<Vec<f64>> {
                self.swap_called.store(true, AtOrdering::SeqCst);
                self.last_direct_hi.store(direct_hi, AtOrdering::SeqCst);
                Some(vec![0.0; batch_cands.len() * medoids.len()])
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

        let n = 1200usize;
        let d = 64usize;
        let x: Vec<f64> = (0..n * d).map(|i| (i % 13) as f64).collect();
        let mut prov = DistanceProvider::from_features(
            &ValidatedFeatures::F64 { data: x, n, d },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            true,
            PrecisionMode::Auto,
            false,
            0.4,
        );
        let rec = Arc::new(RecordingGpu {
            col_called: AtomicBool::new(false),
            sub_called: AtomicBool::new(false),
            swap_called: AtomicBool::new(false),
            last_direct_hi: AtomicBool::new(true),
        });
        prov.set_gpu(Some(rec.clone()));
        assert!(prov.needs_f64_finalization);

        // col_into_f64 must bypass GPU, col_into calls GPU
        let mut col = vec![0.0; n];
        prov.col_into_f64(0, &mut col);
        assert!(!rec.col_called.load(AtOrdering::SeqCst));
        prov.col_into(0, &mut col);
        assert!(rec.col_called.load(AtOrdering::SeqCst));

        // row_subset_cols skips GPU when m <= 1024 && b <= 1024
        let rows_small: Vec<usize> = (0..100).collect();
        let cols_small: Vec<usize> = (0..20).collect();
        let _ = prov.row_subset_cols(&rows_small, &cols_small);
        assert!(!rec.sub_called.load(AtOrdering::SeqCst));

        // row_subset_cols calls GPU when m > 1024 and ops >= gpu_tile_ops_thresh
        prov.set_gpu_policy(100_000, false);
        let rows_big: Vec<usize> = (0..1050).collect();
        let _ = prov.row_subset_cols(&rows_big, &cols_small);
        assert!(rec.sub_called.load(AtOrdering::SeqCst));

        // batched_swap_deltas_f64 bypasses f32-GEMM GPU; batched_swap_deltas passes direct_hi=false
        let medoids = vec![0, 1, 2];
        let n1 = vec![0; n];
        let d1 = vec![1.0; n];
        let d2 = vec![2.0; n];
        let w = vec![1.0; n];
        let rem = vec![1.0; 3];
        let _ = prov.batched_swap_deltas_f64(&medoids, &[5, 6], &n1, &d1, &d2, &w, &rem, 0.0);
        assert!(!rec.swap_called.load(AtOrdering::SeqCst));
        // b=2 => 1200 * 2 * 64 = 153_600 >= 100_000 => GPU called
        let _ = prov.batched_swap_deltas(&medoids, &[5, 6], &n1, &d1, &d2, &w, &rem, 0.0);
        assert!(rec.swap_called.load(AtOrdering::SeqCst));
        assert!(!rec.last_direct_hi.load(AtOrdering::SeqCst));

        // b=1 => 76_800 < 100_000 skipped when cuda_force=false, called when cuda_force=true
        rec.swap_called.store(false, AtOrdering::SeqCst);
        let _ = prov.batched_swap_deltas(&medoids, &[5], &n1, &d1, &d2, &w, &rem, 0.0);
        assert!(!rec.swap_called.load(AtOrdering::SeqCst));
        prov.set_gpu_policy(100_000, true);
        let _ = prov.batched_swap_deltas(&medoids, &[5], &n1, &d1, &d2, &w, &rem, 0.0);
        assert!(rec.swap_called.load(AtOrdering::SeqCst));
        assert!(!rec.last_direct_hi.load(AtOrdering::SeqCst));
    }

    #[test]
    fn one_medoid_costs_and_row_sums_exact_all_metrics() {
        let n = 40usize;
        let d = 12usize;
        let mut rng = FastRng::from_seed(71);
        let mut x: Vec<f64> = (0..n * d).map(|_| 1e3 + rng.next_f64() * 2.0 - 1.0).collect();
        x[0..d].fill(0.0);
        let w: Vec<f64> = (0..n).map(|i| if i % 5 == 0 { 0.0 } else { 1.5 + (i as f64) * 0.1 }).collect();

        for metric in [
            MetricKind::Euclidean,
            MetricKind::SqEuclidean,
            MetricKind::Manhattan,
            MetricKind::Chebyshev,
            MetricKind::Cosine,
        ] {
            let prov = DistanceProvider::from_features(
                &ValidatedFeatures::F64 { data: x.clone(), n, d },
                metric,
                metric.is_strict_metric(),
                if metric.is_strict_metric() { AssumptionClass::A1 } else { AssumptionClass::A2 },
                true,
                PrecisionMode::F64,
                false,
                0.4,
            );
            let costs = prov.one_medoid_costs(&w);
            for c in 0..n {
                let expected: f64 = (0..n).map(|o| w[o] * prov.pair_raw_f64(o, c)).sum();
                assert!(
                    (costs[c] - expected).abs() <= 1e-8 * expected.max(1.0),
                    "one_medoid_costs mismatch for {metric:?} at {c}: got={}, exp={expected}",
                    costs[c]
                );
            }
            let rsums = prov.row_sums();
            for o in 0..n {
                let expected: f64 = (0..n).map(|c| prov.pair_raw_f64(o, c)).sum();
                assert!(
                    (rsums[o] - expected).abs() <= 1e-8 * expected.max(1.0),
                    "row_sums mismatch for {metric:?} at {o}"
                );
            }
        }

        // Asymmetric Precomputed row_sums check
        let mut d_mat = vec![0.0f64; n * n];
        for o in 0..n {
            for c in 0..n {
                if o != c {
                    d_mat[o * n + c] = ((o * 7 + c * 13) % 31) as f64 + 0.5;
                }
            }
        }
        let asym = DistanceProvider::from_precomputed(&d_mat, n, false, AssumptionClass::A3);
        let rsums_asym = asym.row_sums();
        for o in 0..n {
            let expected: f64 = (0..n).map(|c| d_mat[o * n + c]).sum();
            assert!((rsums_asym[o] - expected).abs() <= 1e-12);
        }
    }

    #[test]
    fn bipartite_and_eval_union_td_auto_d64_matches_f64() {
        let n = 120usize;
        let d = 64usize;
        let mut rng = FastRng::from_seed(91);
        let x: Vec<f64> = (0..n * d).map(|_| 1e4 + rng.next_f64() * 2.0 - 1.0).collect();

        for metric in [MetricKind::Euclidean, MetricKind::SqEuclidean, MetricKind::Cosine] {
            let ac = if metric.is_strict_metric() {
                AssumptionClass::A1
            } else {
                AssumptionClass::A2
            };
            let prov_auto = DistanceProvider::from_features(
                &ValidatedFeatures::F64 { data: x.clone(), n, d },
                metric,
                metric.is_strict_metric(),
                ac,
                true,
                PrecisionMode::Auto,
                false,
                0.4,
            );
            let prov_f64 = DistanceProvider::from_features(
                &ValidatedFeatures::F64 { data: x.clone(), n, d },
                metric,
                metric.is_strict_metric(),
                ac,
                true,
                PrecisionMode::F64,
                false,
                0.4,
            );
            assert!(prov_auto.use_f32_gemm());
            assert!(!prov_f64.use_f32_gemm());

            let w_idx: Vec<usize> = (0..30).map(|i| i * 3).collect();
            let w_core: Vec<f64> = (0..30).map(|i| 1.0 + (i % 4) as f64).collect();
            let lam: Vec<f64> = (0..30).map(|i| 2.0 + (i % 5) as f64).collect();
            let c_auto = prov_auto.bipartite_lagrangian_column_costs(&w_idx, &w_core, &lam);
            let c_f64 = prov_f64.bipartite_lagrangian_column_costs(&w_idx, &w_core, &lam);
            for j in 0..n {
                let scale = c_f64[j].abs().max(1.0);
                assert!(
                    (c_auto[j] - c_f64[j]).abs() <= 1e-4 * scale,
                    "bipartite mismatch {metric:?} j={j}: auto={}, f64={}",
                    c_auto[j],
                    c_f64[j]
                );
            }

            let w_all = vec![1.0f64; n];
            let props = vec![vec![0, 5, 10], vec![1, 6, 11, 20]];
            let td_auto = prov_auto.eval_union_td(&w_all, &props);
            let td_f64 = prov_f64.eval_union_td(&w_all, &props);
            for pi in 0..props.len() {
                assert!(
                    (td_auto[pi] - td_f64[pi]).abs() <= 1e-4 * td_f64[pi].max(1.0),
                    "eval_union_td mismatch {metric:?} p={pi}"
                );
            }
        }
    }

    #[test]
    fn higham_theorem_h1_all_five_fallback_guards() {
        // 0. n == 0 || d == 0 guard
        let ctx_empty_n = L2GemmContext::new(&[], 0, 64, PrecisionMode::Auto, false);
        assert!(ctx_empty_n.fallback_to_simd_f64 && !ctx_empty_n.use_f32);
        let ctx_empty_d = L2GemmContext::new(&[], 10, 0, PrecisionMode::Auto, false);
        assert!(ctx_empty_d.fallback_to_simd_f64 && !ctx_empty_d.use_f32);

        let n = 100usize;
        let d = 64usize;
        let mut rng = FastRng::from_seed(1337);
        let base_x: Vec<f64> = (0..n * d).map(|_| rng.next_f64() * 2.0 - 1.0).collect();

        // 1. max_raw > 1e150
        let mut x_raw_huge = base_x.clone();
        x_raw_huge[0] = 2e150;
        x_raw_huge[d] = -1e150;
        let ctx_raw = L2GemmContext::new(&x_raw_huge, n, d, PrecisionMode::Auto, false);
        assert!(ctx_raw.fallback_to_simd_f64);
        assert!(!ctx_raw.use_f32);
        assert!(ctx_raw.x_work_f64.is_empty() && ctx_raw.s_f64.is_empty());
        let prov_raw = DistanceProvider::from_features(
            &ValidatedFeatures::F64 {
                data: x_raw_huge.clone(),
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
        assert!(!prov_raw.use_f32_gemm());
        let rows: Vec<usize> = (0..n).collect();
        let cols: Vec<usize> = (0..n).collect();
        let mut out = vec![0.0; n * n];
        ctx_raw.eval_tile_into(&x_raw_huge, &rows, &cols, false, true, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));

        // 2. max_abs > 1e15 (test 1e149 where centered sum_s would overflow to inf)
        let mut x_abs_huge = base_x.clone();
        for u in 0..d {
            x_abs_huge[u] = 1e149;
            x_abs_huge[d + u] = -1e149;
        }
        let ctx_abs_hi = L2GemmContext::new(&x_abs_huge, n, d, PrecisionMode::Auto, false);
        assert!(ctx_abs_hi.fallback_to_simd_f64);
        assert!(!ctx_abs_hi.use_f32);
        assert!(ctx_abs_hi.x_work_f64.is_empty() && ctx_abs_hi.s_f64.is_empty());
        let prov_abs_hi = DistanceProvider::from_features(
            &ValidatedFeatures::F64 {
                data: x_abs_huge.clone(),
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
        assert!(!prov_abs_hi.use_f32_gemm());
        ctx_abs_hi.eval_tile_into(&x_abs_huge, &rows, &cols, false, true, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));

        // 3. 0 < max_abs < 1e-15
        let x_tiny: Vec<f64> = base_x.iter().map(|&v| v * 1e-20).collect();
        let ctx_tiny = L2GemmContext::new(&x_tiny, n, d, PrecisionMode::Auto, false);
        assert!(ctx_tiny.fallback_to_simd_f64);
        assert!(!ctx_tiny.use_f32);
        assert!(ctx_tiny.x_work_f64.is_empty() && ctx_tiny.s_f64.is_empty());
        let prov_tiny = DistanceProvider::from_features(
            &ValidatedFeatures::F64 {
                data: x_tiny.clone(),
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
        assert!(!prov_tiny.use_f32_gemm());
        ctx_tiny.eval_tile_into(&x_tiny, &rows, &cols, false, true, &mut out);
        let mut ref_tiny = vec![0.0; n * n];
        l2_tile_nt_f64(&x_tiny, &x_tiny, &mut ref_tiny, n, n, d, false);
        for i in 0..n {
            ref_tiny[i * n + i] = 0.0;
        }
        for i in 0..(n * n) {
            assert!((out[i] - ref_tiny[i]).abs() <= 1e-12 * ref_tiny[i].max(1e-30));
        }

        // 4. Outlier condition ratio > 1e4 (1e5 opposite outliers + 1.0 bulk)
        let mut x_outlier: Vec<f64> = (0..n * d)
            .map(|_| 1.0 + 1e-2 * (rng.next_f64() * 2.0 - 1.0))
            .collect();
        for u in 0..d {
            x_outlier[u] = 1e5;
            x_outlier[d + u] = -1e5;
        }
        let ctx_out = L2GemmContext::new(&x_outlier, n, d, PrecisionMode::Auto, false);
        assert!(ctx_out.fallback_to_simd_f64);
        assert!(!ctx_out.use_f32);
        assert!(ctx_out.x_work_f64.is_empty() && ctx_out.s_f64.is_empty());
        let prov_out = DistanceProvider::from_features(
            &ValidatedFeatures::F64 {
                data: x_outlier.clone(),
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
        assert!(!prov_out.use_f32_gemm());
        ctx_out.eval_tile_into(&x_outlier, &rows, &cols, false, true, &mut out);
        let mut ref_out = vec![0.0; n * n];
        l2_tile_nt_f64(&x_outlier, &x_outlier, &mut ref_out, n, n, d, false);
        for i in 0..n {
            ref_out[i * n + i] = 0.0;
        }
        for i in 0..(n * n) {
            assert!((out[i] - ref_out[i]).abs() <= 1e-12 * ref_out[i].max(1.0));
        }

        // 5a. >25% tile sparse repair bailout for L2 & SqL2 (stays in use_f32, triggers tile bailout)
        let n_b = 150usize;
        let mut x_dense: Vec<f64> = (0..n_b * d)
            .map(|_| 1e4 + 0.05 * (rng.next_f64() * 2.0 - 1.0))
            .collect();
        for u in 0..d {
            x_dense[u] = 1e4 + 500.0;
        }
        for metric in [MetricKind::Euclidean, MetricKind::SqEuclidean] {
            let prov_auto = DistanceProvider::from_features(
                &ValidatedFeatures::F64 {
                    data: x_dense.clone(),
                    n: n_b,
                    d,
                },
                metric,
                true,
                AssumptionClass::A1,
                true,
                PrecisionMode::Auto,
                false,
                0.4,
            );
            let prov_f64 = DistanceProvider::from_features(
                &ValidatedFeatures::F64 {
                    data: x_dense.clone(),
                    n: n_b,
                    d,
                },
                metric,
                true,
                AssumptionClass::A1,
                true,
                PrecisionMode::F64,
                false,
                0.4,
            );
            assert!(prov_auto.use_f32_gemm());
            let r_b: Vec<usize> = (1..n_b).collect();
            let c_b: Vec<usize> = (1..40).collect();
            let sub_auto = prov_auto.row_subset_cols(&r_b, &c_b);
            let sub_f64 = prov_f64.row_subset_cols_f64(&r_b, &c_b);
            for i in 0..sub_auto.len() {
                assert!(
                    (sub_auto[i] - sub_f64[i]).abs() <= 1e-12 * sub_f64[i].max(1.0),
                    "L2 >25% bailout mismatch {metric:?} at {i}"
                );
            }

            let meds = vec![0usize, 10, 20, 30];
            let cands: Vec<usize> = (1..10).chain(40..n_b).collect();
            let (n1, _n2, d1, d2) = prov_f64.nearest_two(&meds);
            let w = vec![1.0; n_b];
            let mut rem = vec![0.0; meds.len()];
            for o in 0..n_b {
                rem[n1[o]] += w[o] * (d2[o] - d1[o]);
            }
            let mat_auto =
                prov_auto.batched_swap_delta_matrix(&meds, &cands, &n1, &d1, &d2, &w, &rem);
            let mat_f64 =
                prov_f64.batched_swap_delta_matrix(&meds, &cands, &n1, &d1, &d2, &w, &rem);
            let scale = rem.iter().copied().fold(1.0f64, f64::max);
            for i in 0..mat_auto.len() {
                assert!(
                    (mat_auto[i] - mat_f64[i]).abs() <= 1e-10 * scale,
                    "batched L2 >25% bailout mismatch {metric:?} at {i}"
                );
            }
        }

        // 5b. >25% tile sparse repair bailout for Cosine with zero-norm rows
        let mut x_cos = vec![0.0f64; n_b * d];
        for r in 2..n_b {
            x_cos[r * d] = 1.0;
            for u in 1..d {
                x_cos[r * d + u] = 1e-3 * (rng.next_f64() * 2.0 - 1.0);
            }
        }
        let prov_cos_auto = DistanceProvider::from_features(
            &ValidatedFeatures::F64 {
                data: x_cos.clone(),
                n: n_b,
                d,
            },
            MetricKind::Cosine,
            false,
            AssumptionClass::A2,
            true,
            PrecisionMode::Auto,
            false,
            0.4,
        );
        let prov_cos_f64 = DistanceProvider::from_features(
            &ValidatedFeatures::F64 {
                data: x_cos,
                n: n_b,
                d,
            },
            MetricKind::Cosine,
            false,
            AssumptionClass::A2,
            true,
            PrecisionMode::F64,
            false,
            0.4,
        );
        assert!(prov_cos_auto.use_f32_gemm());
        let r_c: Vec<usize> = (0..n_b).collect();
        let c_c: Vec<usize> = (0..32).collect();
        let cos_auto = prov_cos_auto.row_subset_cols(&r_c, &c_c);
        let cos_f64 = prov_cos_f64.row_subset_cols_f64(&r_c, &c_c);
        for i in 0..cos_auto.len() {
            assert!(
                (cos_auto[i] - cos_f64[i]).abs() <= 1e-12,
                "Cosine >25% bailout mismatch at {i}: auto={}, f64={}",
                cos_auto[i],
                cos_f64[i]
            );
        }
        // Check zero-norm semantics (row 0 vs rows 0, 1, and 2)
        assert_eq!(cos_auto[0], 0.0);
        assert_eq!(cos_auto[1], 0.0);
        assert_eq!(cos_auto[2], 1.0);

        let meds_c = vec![0usize, 5, 15, 25];
        let cands_c: Vec<usize> = (1..5).chain(30..n_b).collect();
        let (n1_c, _n2_c, d1_c, d2_c) = prov_cos_f64.nearest_two(&meds_c);
        let w_c = vec![1.0; n_b];
        let mut rem_c = vec![0.0; meds_c.len()];
        for o in 0..n_b {
            rem_c[n1_c[o]] += w_c[o] * (d2_c[o] - d1_c[o]);
        }
        let bmat_auto = prov_cos_auto
            .batched_swap_delta_matrix(&meds_c, &cands_c, &n1_c, &d1_c, &d2_c, &w_c, &rem_c);
        let bmat_f64 = prov_cos_f64
            .batched_swap_delta_matrix(&meds_c, &cands_c, &n1_c, &d1_c, &d2_c, &w_c, &rem_c);
        for i in 0..bmat_auto.len() {
            assert!(
                (bmat_auto[i] - bmat_f64[i]).abs() <= 1e-11,
                "batched Cosine >25% bailout mismatch at {i}: auto={}, f64={}",
                bmat_auto[i],
                bmat_f64[i]
            );
        }
    }

    #[test]
    fn strict_f64_methods_bypass_f32_gemm_gpu_mock() {
        use std::sync::atomic::{AtomicBool, Ordering as AtOrdering};

        struct MockF32Gpu {
            sub_called: AtomicBool,
            nt2_called: AtomicBool,
            n: usize,
        }
        impl GpuDistanceAccel for MockF32Gpu {
            fn eval_col_f64(&self, _col: usize, _d_out: &mut [f64]) -> Option<()> {
                None
            }
            fn eval_submatrix_f64(
                &self,
                _rows: &[usize],
                _cols: &[usize],
                _metric_override: Option<MetricKind>,
                out: &mut [f64],
            ) -> Option<()> {
                self.sub_called.store(true, AtOrdering::SeqCst);
                out.fill(999.0);
                Some(())
            }
            fn nearest_two_f64(
                &self,
                _medoids: &[usize],
            ) -> Option<(Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>)> {
                self.nt2_called.store(true, AtOrdering::SeqCst);
                Some((
                    vec![0; self.n],
                    vec![0; self.n],
                    vec![999.0; self.n],
                    vec![999.0; self.n],
                ))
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

        let n = 1200usize;
        let d = 64usize;
        let mut rng = FastRng::from_seed(555);
        let x: Vec<f64> = (0..n * d).map(|_| rng.next_f64() * 2.0 - 1.0).collect();

        let prov_ref = DistanceProvider::from_features(
            &ValidatedFeatures::F64 {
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
        let mut prov = DistanceProvider::from_features(
            &ValidatedFeatures::F64 { data: x, n, d },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            true,
            PrecisionMode::Auto,
            false,
            0.4,
        );
        let mock = Arc::new(MockF32Gpu {
            sub_called: AtomicBool::new(false),
            nt2_called: AtomicBool::new(false),
            n,
        });
        assert!(mock.uses_f32_gemm());
        prov.set_gpu(Some(mock.clone()));
        prov.set_gpu_policy(100_000, false);

        let rows_big: Vec<usize> = (0..1050).collect();
        let cols: Vec<usize> = (0..20).collect();
        let sub_f64 = prov.row_subset_cols_f64(&rows_big, &cols);
        assert!(!mock.sub_called.load(AtOrdering::SeqCst));
        let sub_ref = prov_ref.row_subset_cols_f64(&rows_big, &cols);
        assert_eq!(sub_f64, sub_ref);

        let sub_unpruned = prov.row_subset_cols(&rows_big, &cols);
        assert!(mock.sub_called.load(AtOrdering::SeqCst));
        assert_eq!(sub_unpruned[0], 999.0);

        let meds = vec![0usize, 10, 20, 30];
        let (n1_f64, n2_f64, d1_f64, d2_f64) = prov.nearest_two_f64(&meds);
        assert!(!mock.nt2_called.load(AtOrdering::SeqCst));
        let (n1_ref, n2_ref, d1_ref, d2_ref) = prov_ref.nearest_two_f64(&meds);
        assert_eq!((n1_f64, n2_f64), (n1_ref, n2_ref));
        assert_eq!((d1_f64, d2_f64), (d1_ref, d2_ref));

        let (_n1, _n2, d1_gpu, _d2) = prov.nearest_two(&meds);
        assert!(mock.nt2_called.load(AtOrdering::SeqCst));
        assert_eq!(d1_gpu[0], 999.0);
    }

    #[test]
    fn validated_features_f32_d16_auto_vs_f64() {
        let n = 80usize;
        let d = 16usize;
        let mut rng = FastRng::from_seed(777);
        let x: Vec<f32> = (0..n * d)
            .map(|_| (1e3 + rng.next_f64() * 2.0 - 1.0) as f32)
            .collect();

        for metric in [
            MetricKind::Euclidean,
            MetricKind::SqEuclidean,
            MetricKind::Cosine,
        ] {
            let ac = if metric.is_strict_metric() {
                AssumptionClass::A1
            } else {
                AssumptionClass::A2
            };
            let prov_auto = DistanceProvider::from_features(
                &ValidatedFeatures::F32 {
                    data: x.clone(),
                    n,
                    d,
                },
                metric,
                metric.is_strict_metric(),
                ac,
                true,
                PrecisionMode::Auto,
                false,
                0.4,
            );
            let prov_f64 = DistanceProvider::from_features(
                &ValidatedFeatures::F32 {
                    data: x.clone(),
                    n,
                    d,
                },
                metric,
                metric.is_strict_metric(),
                ac,
                true,
                PrecisionMode::F64,
                false,
                0.4,
            );
            assert!(prov_auto.use_f32_gemm());
            assert!(prov_auto.needs_f64_finalization);
            assert!(!prov_f64.use_f32_gemm());
            assert!(prov_f64.l2_gemm_ctx().is_none());
            assert!(!prov_f64.needs_f64_finalization);

            let cols = [0usize, 5, 17, 42];
            let cm_auto = prov_auto.cols_colmajor(&cols);
            let cm_f64 = prov_f64.cols_colmajor(&cols);
            for i in 0..cm_auto.len() {
                let scale = cm_f64[i].abs().max(1.0);
                assert!(
                    (cm_auto[i] - cm_f64[i]).abs() <= 1e-4 * scale,
                    "F32 d=16 Auto vs F64 mismatch {metric:?} at {i}: auto={}, f64={}",
                    cm_auto[i],
                    cm_f64[i]
                );
            }
        }
    }

    #[test]
    fn rc5_near_parallel_cosine_half_chord_precision() {
        let theta = 1e-7_f64;
        let x = vec![1.0, 0.0, theta.cos(), theta.sin(), 0.0, 1.0];
        let prep = CosinePrep::from_f64_slice(&x, 3, 2);
        let d_01 = prep.cosine_pair(0, 1);
        let d_cross = cosine_pair_cross(&prep, 0, &prep, 1);
        let expected = 0.5 * theta * theta;
        assert!(
            (d_01 - expected).abs() <= 1e-16,
            "cosine_pair lost precision at theta=1e-7: got {d_01}, expected {expected}"
        );
        assert!(
            (d_cross - expected).abs() <= 1e-16,
            "cosine_pair_cross lost precision at theta=1e-7: got {d_cross}, expected {expected}"
        );
    }

    #[test]
    fn l2_sq_f64_1x4_and_fused_ctx_match_f64_with_1x4_repair() {
        let mut rng = FastRng::from_seed(2026);
        for d in [3usize, 64usize, 131usize] {
            let r: Vec<f64> = (0..d).map(|_| rng.next_f64() * 10.0 - 5.0).collect();
            let cols: Vec<Vec<f64>> = (0..4)
                .map(|_| (0..d).map(|_| rng.next_f64() * 10.0 - 5.0).collect())
                .collect();
            let got = l2_sq_f64_1x4(&r, &cols[0], &cols[1], &cols[2], &cols[3]);
            for j in 0..4 {
                let exp = l2_sq_f64(&r, &cols[j]);
                assert!(
                    (got[j] - exp).abs() <= 1e-11 * exp.max(1.0),
                    "l2_sq_f64_1x4 mismatch at d={d} j={j}: got={}, exp={exp}",
                    got[j]
                );
            }
        }

        // Verify fused L2GemmContext::new + 1x4 flagged Higham repair (>4 consecutive flagged cols/row)
        let n = 80usize;
        let d = 128usize;
        let mut x = vec![0.0f64; n * d];
        for i in 0..n {
            let cl = i % 2;
            for u in 0..d {
                x[i * d + u] = 1e4 + (cl as f64) * 5.0 + (rng.next_f64() - 0.5) * 0.05;
            }
        }
        let ctx_auto = L2GemmContext::new(&x, n, d, PrecisionMode::Auto, false);
        assert!(ctx_auto.use_f32 && !ctx_auto.fallback_to_simd_f64);
        assert!(ctx_auto.x_work_f64.is_empty() && ctx_auto.s_f64.is_empty());
        let rows: Vec<usize> = (0..n).collect();
        let cols: Vec<usize> = (0..n).collect();
        let mut out_auto = vec![0.0f64; n * n];
        ctx_auto.eval_tile_into(&x, &rows, &cols, false, true, &mut out_auto);
        let mut out_ref = vec![0.0f64; n * n];
        l2_tile_nt_f64(&x, &x, &mut out_ref, n, n, d, false);
        for i in 0..n {
            out_ref[i * n + i] = 0.0;
        }
        for i in 0..(n * n) {
            assert!(
                (out_auto[i] - out_ref[i]).abs() <= 1e-4 * out_ref[i].max(1.0),
                "eval_tile_into mismatch at {i}: auto={}, ref={}",
                out_auto[i],
                out_ref[i]
            );
        }
    }
}
