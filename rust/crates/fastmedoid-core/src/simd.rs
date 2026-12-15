// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Runtime-dispatched AVX2 + FMA 256-bit SIMD kernels with portable scalar fallback.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
pub fn simd_avx2_fma_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn l2_sq_f64_scalar(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        acc += d * d;
    }
    acc
}

#[inline]
pub fn l1_f64_scalar(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x - y).abs();
    }
    acc
}

#[inline]
pub fn linf_f64_scalar(a: &[f64], b: &[f64]) -> f64 {
    let mut mx = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = (x - y).abs();
        if diff > mx {
            mx = diff;
        }
    }
    mx
}

#[inline]
pub fn dot_f64_scalar(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum_m256d(v: __m256d) -> f64 {
    let hi = _mm256_extractf128_pd::<1>(v);
    let lo = _mm256_castpd256_pd128(v);
    let sum2 = _mm_add_pd(lo, hi);
    let swapped = _mm_unpackhi_pd(sum2, sum2);
    let sum1 = _mm_add_sd(sum2, swapped);
    _mm_cvtsd_f64(sum1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum4_m256d(v0: __m256d, v1: __m256d, v2: __m256d, v3: __m256d) -> __m256d {
    let s01 = _mm256_hadd_pd(v0, v1);
    let s23 = _mm256_hadd_pd(v2, v3);
    let lo = _mm256_permute2f128_pd::<0x20>(s01, s23);
    let hi = _mm256_permute2f128_pd::<0x31>(s01, s23);
    _mm256_add_pd(lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hmax_m256d(v: __m256d) -> f64 {
    let hi = _mm256_extractf128_pd::<1>(v);
    let lo = _mm256_castpd256_pd128(v);
    let max2 = _mm_max_pd(lo, hi);
    let swapped = _mm_unpackhi_pd(max2, max2);
    let max1 = _mm_max_sd(max2, swapped);
    _mm_cvtsd_f64(max1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum_m256(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let hi2 = _mm_movehl_ps(sum2, sum2);
    let sum1 = _mm_add_ss(sum2, hi2);
    _mm_cvtss_f32(sum1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum4_m256(v0: __m256, v1: __m256, v2: __m256, v3: __m256) -> __m128 {
    let s01 = _mm256_hadd_ps(v0, v1);
    let s23 = _mm256_hadd_ps(v2, v3);
    let s0123 = _mm256_hadd_ps(s01, s23);
    let lo = _mm256_castps256_ps128(s0123);
    let hi = _mm256_extractf128_ps::<1>(s0123);
    _mm_add_ps(lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_sq_f64_avx2(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    while i + 8 <= n {
        let va0 = _mm256_loadu_pd(pa.add(i));
        let vb0 = _mm256_loadu_pd(pb.add(i));
        let d0 = _mm256_sub_pd(va0, vb0);
        acc0 = _mm256_fmadd_pd(d0, d0, acc0);

        let va1 = _mm256_loadu_pd(pa.add(i + 4));
        let vb1 = _mm256_loadu_pd(pb.add(i + 4));
        let d1 = _mm256_sub_pd(va1, vb1);
        acc1 = _mm256_fmadd_pd(d1, d1, acc1);
        i += 8;
    }
    while i + 4 <= n {
        let va = _mm256_loadu_pd(pa.add(i));
        let vb = _mm256_loadu_pd(pb.add(i));
        let d = _mm256_sub_pd(va, vb);
        acc0 = _mm256_fmadd_pd(d, d, acc0);
        i += 4;
    }
    let mut sum = hsum_m256d(_mm256_add_pd(acc0, acc1));
    while i < n {
        let d = *pa.add(i) - *pb.add(i);
        sum += d * d;
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn l1_f64_avx2(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let sign_mask = _mm256_set1_pd(-0.0);
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    while i + 8 <= n {
        let d0 = _mm256_sub_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)));
        acc0 = _mm256_add_pd(acc0, _mm256_andnot_pd(sign_mask, d0));

        let d1 = _mm256_sub_pd(
            _mm256_loadu_pd(pa.add(i + 4)),
            _mm256_loadu_pd(pb.add(i + 4)),
        );
        acc1 = _mm256_add_pd(acc1, _mm256_andnot_pd(sign_mask, d1));
        i += 8;
    }
    while i + 4 <= n {
        let d = _mm256_sub_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)));
        acc0 = _mm256_add_pd(acc0, _mm256_andnot_pd(sign_mask, d));
        i += 4;
    }
    let mut sum = hsum_m256d(_mm256_add_pd(acc0, acc1));
    while i < n {
        sum += (*pa.add(i) - *pb.add(i)).abs();
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linf_f64_avx2(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let sign_mask = _mm256_set1_pd(-0.0);
    let mut i = 0usize;
    let mut mx0 = _mm256_setzero_pd();
    let mut mx1 = _mm256_setzero_pd();
    while i + 8 <= n {
        let d0 = _mm256_sub_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)));
        mx0 = _mm256_max_pd(mx0, _mm256_andnot_pd(sign_mask, d0));

        let d1 = _mm256_sub_pd(
            _mm256_loadu_pd(pa.add(i + 4)),
            _mm256_loadu_pd(pb.add(i + 4)),
        );
        mx1 = _mm256_max_pd(mx1, _mm256_andnot_pd(sign_mask, d1));
        i += 8;
    }
    while i + 4 <= n {
        let d = _mm256_sub_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)));
        mx0 = _mm256_max_pd(mx0, _mm256_andnot_pd(sign_mask, d));
        i += 4;
    }
    let mut mx = hmax_m256d(_mm256_max_pd(mx0, mx1));
    while i < n {
        let diff = (*pa.add(i) - *pb.add(i)).abs();
        if diff > mx {
            mx = diff;
        }
        i += 1;
    }
    mx
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f64_avx2(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    while i + 8 <= n {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)), acc0);
        acc1 = _mm256_fmadd_pd(
            _mm256_loadu_pd(pa.add(i + 4)),
            _mm256_loadu_pd(pb.add(i + 4)),
            acc1,
        );
        i += 8;
    }
    while i + 4 <= n {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)), acc0);
        i += 4;
    }
    let mut sum = hsum_m256d(_mm256_add_pd(acc0, acc1));
    while i < n {
        sum += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
            acc1,
        );
        i += 16;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        i += 8;
    }
    let mut sum = hsum_m256(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    sum
}

/// Runtime-dispatched squared L2 distance in `f64`.
#[inline]
pub fn l2_sq_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() >= 4 && simd_avx2_fma_supported() {
            // SAFETY: runtime AVX2+FMA check passed; a.len() == b.len().
            return unsafe { l2_sq_f64_avx2(a, b) };
        }
    }
    l2_sq_f64_scalar(a, b)
}

/// Runtime-dispatched Euclidean L2 distance in `f64`.
#[inline]
pub fn l2_f64(a: &[f64], b: &[f64]) -> f64 {
    l2_sq_f64(a, b).max(0.0).sqrt()
}

/// Runtime-dispatched Manhattan L1 distance in `f64`.
#[inline]
pub fn l1_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() >= 4 && simd_avx2_fma_supported() {
            // SAFETY: runtime AVX2+FMA check passed; a.len() == b.len().
            return unsafe { l1_f64_avx2(a, b) };
        }
    }
    l1_f64_scalar(a, b)
}

/// Runtime-dispatched Chebyshev L_inf distance in `f64`.
#[inline]
pub fn linf_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() >= 4 && simd_avx2_fma_supported() {
            // SAFETY: runtime AVX2+FMA check passed; a.len() == b.len().
            return unsafe { linf_f64_avx2(a, b) };
        }
    }
    linf_f64_scalar(a, b)
}

/// Runtime-dispatched inner product in `f64`.
#[inline]
pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() >= 4 && simd_avx2_fma_supported() {
            // SAFETY: runtime AVX2+FMA check passed; a.len() == b.len().
            return unsafe { dot_f64_avx2(a, b) };
        }
    }
    dot_f64_scalar(a, b)
}

/// Runtime-dispatched half-chord squared distance `0.5 * ||u - v||^2` in `f64`.
#[inline]
pub fn half_chord_f64(u_a: &[f64], u_b: &[f64]) -> f64 {
    (0.5 * l2_sq_f64(u_a, u_b).max(0.0)).sqrt()
}

/// Runtime-dispatched inner product in `f32`.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() >= 8 && simd_avx2_fma_supported() {
            // SAFETY: runtime AVX2+FMA check passed; a.len() == b.len().
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

/// 2x4 register-blocked `A (m x d) * B^T (b x d)` micro-kernel in `f64` using AVX2+FMA (14 YMM, 0 spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_nt_4x4_f64_avx2(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    m: usize,
    n_col: usize,
    d: usize,
) {
    let mut i = 0usize;
    while i + 2 <= m {
        let a0 = a.as_ptr().add(i * d);
        let a1 = a.as_ptr().add((i + 1) * d);
        let mut j = 0usize;
        while j + 4 <= n_col {
            let b0 = b.as_ptr().add(j * d);
            let b1 = b.as_ptr().add((j + 1) * d);
            let b2 = b.as_ptr().add((j + 2) * d);
            let b3 = b.as_ptr().add((j + 3) * d);

            let mut c00 = _mm256_setzero_pd();
            let mut c01 = _mm256_setzero_pd();
            let mut c02 = _mm256_setzero_pd();
            let mut c03 = _mm256_setzero_pd();
            let mut c10 = _mm256_setzero_pd();
            let mut c11 = _mm256_setzero_pd();
            let mut c12 = _mm256_setzero_pd();
            let mut c13 = _mm256_setzero_pd();

            let mut u = 0usize;
            while u + 4 <= d {
                let va0 = _mm256_loadu_pd(a0.add(u));
                let va1 = _mm256_loadu_pd(a1.add(u));
                let vb0 = _mm256_loadu_pd(b0.add(u));
                let vb1 = _mm256_loadu_pd(b1.add(u));
                let vb2 = _mm256_loadu_pd(b2.add(u));
                let vb3 = _mm256_loadu_pd(b3.add(u));

                c00 = _mm256_fmadd_pd(va0, vb0, c00);
                c01 = _mm256_fmadd_pd(va0, vb1, c01);
                c02 = _mm256_fmadd_pd(va0, vb2, c02);
                c03 = _mm256_fmadd_pd(va0, vb3, c03);

                c10 = _mm256_fmadd_pd(va1, vb0, c10);
                c11 = _mm256_fmadd_pd(va1, vb1, c11);
                c12 = _mm256_fmadd_pd(va1, vb2, c12);
                c13 = _mm256_fmadd_pd(va1, vb3, c13);

                u += 4;
            }

            let mut s00 = hsum_m256d(c00);
            let mut s01 = hsum_m256d(c01);
            let mut s02 = hsum_m256d(c02);
            let mut s03 = hsum_m256d(c03);
            let mut s10 = hsum_m256d(c10);
            let mut s11 = hsum_m256d(c11);
            let mut s12 = hsum_m256d(c12);
            let mut s13 = hsum_m256d(c13);

            while u < d {
                let va0 = *a0.add(u);
                let va1 = *a1.add(u);
                let vb0 = *b0.add(u);
                let vb1 = *b1.add(u);
                let vb2 = *b2.add(u);
                let vb3 = *b3.add(u);
                s00 += va0 * vb0;
                s01 += va0 * vb1;
                s02 += va0 * vb2;
                s03 += va0 * vb3;
                s10 += va1 * vb0;
                s11 += va1 * vb1;
                s12 += va1 * vb2;
                s13 += va1 * vb3;
                u += 1;
            }

            c[i * n_col + j] = s00;
            c[i * n_col + j + 1] = s01;
            c[i * n_col + j + 2] = s02;
            c[i * n_col + j + 3] = s03;
            c[(i + 1) * n_col + j] = s10;
            c[(i + 1) * n_col + j + 1] = s11;
            c[(i + 1) * n_col + j + 2] = s12;
            c[(i + 1) * n_col + j + 3] = s13;
            j += 4;
        }
        while j < n_col {
            let bj = &b[j * d..(j + 1) * d];
            c[i * n_col + j] = dot_f64_avx2(&a[i * d..(i + 1) * d], bj);
            c[(i + 1) * n_col + j] = dot_f64_avx2(&a[(i + 1) * d..(i + 2) * d], bj);
            j += 1;
        }
        i += 2;
    }
    while i < m {
        let ai = &a[i * d..(i + 1) * d];
        for j in 0..n_col {
            c[i * n_col + j] = dot_f64_avx2(ai, &b[j * d..(j + 1) * d]);
        }
        i += 1;
    }
}

/// 2x4 register-blocked `A (m x d) * B^T (b x d)` micro-kernel in `f32` using AVX2+FMA (14 YMM, 0 spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_nt_4x4_f32_avx2(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n_col: usize,
    d: usize,
) {
    let mut i = 0usize;
    while i + 2 <= m {
        let a0 = a.as_ptr().add(i * d);
        let a1 = a.as_ptr().add((i + 1) * d);
        let mut j = 0usize;
        while j + 4 <= n_col {
            let b0 = b.as_ptr().add(j * d);
            let b1 = b.as_ptr().add((j + 1) * d);
            let b2 = b.as_ptr().add((j + 2) * d);
            let b3 = b.as_ptr().add((j + 3) * d);

            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c02 = _mm256_setzero_ps();
            let mut c03 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c12 = _mm256_setzero_ps();
            let mut c13 = _mm256_setzero_ps();

            let mut u = 0usize;
            while u + 8 <= d {
                let va0 = _mm256_loadu_ps(a0.add(u));
                let va1 = _mm256_loadu_ps(a1.add(u));
                let vb0 = _mm256_loadu_ps(b0.add(u));
                let vb1 = _mm256_loadu_ps(b1.add(u));
                let vb2 = _mm256_loadu_ps(b2.add(u));
                let vb3 = _mm256_loadu_ps(b3.add(u));

                c00 = _mm256_fmadd_ps(va0, vb0, c00);
                c01 = _mm256_fmadd_ps(va0, vb1, c01);
                c02 = _mm256_fmadd_ps(va0, vb2, c02);
                c03 = _mm256_fmadd_ps(va0, vb3, c03);

                c10 = _mm256_fmadd_ps(va1, vb0, c10);
                c11 = _mm256_fmadd_ps(va1, vb1, c11);
                c12 = _mm256_fmadd_ps(va1, vb2, c12);
                c13 = _mm256_fmadd_ps(va1, vb3, c13);

                u += 8;
            }

            let mut s00 = hsum_m256(c00);
            let mut s01 = hsum_m256(c01);
            let mut s02 = hsum_m256(c02);
            let mut s03 = hsum_m256(c03);
            let mut s10 = hsum_m256(c10);
            let mut s11 = hsum_m256(c11);
            let mut s12 = hsum_m256(c12);
            let mut s13 = hsum_m256(c13);

            while u < d {
                let va0 = *a0.add(u);
                let va1 = *a1.add(u);
                let vb0 = *b0.add(u);
                let vb1 = *b1.add(u);
                let vb2 = *b2.add(u);
                let vb3 = *b3.add(u);
                s00 += va0 * vb0;
                s01 += va0 * vb1;
                s02 += va0 * vb2;
                s03 += va0 * vb3;
                s10 += va1 * vb0;
                s11 += va1 * vb1;
                s12 += va1 * vb2;
                s13 += va1 * vb3;
                u += 1;
            }

            c[i * n_col + j] = s00;
            c[i * n_col + j + 1] = s01;
            c[i * n_col + j + 2] = s02;
            c[i * n_col + j + 3] = s03;
            c[(i + 1) * n_col + j] = s10;
            c[(i + 1) * n_col + j + 1] = s11;
            c[(i + 1) * n_col + j + 2] = s12;
            c[(i + 1) * n_col + j + 3] = s13;
            j += 4;
        }
        while j < n_col {
            let bj = &b[j * d..(j + 1) * d];
            c[i * n_col + j] = dot_f32_avx2(&a[i * d..(i + 1) * d], bj);
            c[(i + 1) * n_col + j] = dot_f32_avx2(&a[(i + 1) * d..(i + 2) * d], bj);
            j += 1;
        }
        i += 2;
    }
    while i < m {
        let ai = &a[i * d..(i + 1) * d];
        for j in 0..n_col {
            c[i * n_col + j] = dot_f32_avx2(ai, &b[j * d..(j + 1) * d]);
        }
        i += 1;
    }
}

/// 2x4 register-blocked L2 squared distance tile `C[i, j] = ||A[i] - B[j]||^2` in `f64` (13 YMM, 0 spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_sq_nt_4x4_f64_avx2(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    m: usize,
    n_col: usize,
    d: usize,
    sqrt_out: bool,
) {
    let mut i = 0usize;
    while i + 2 <= m {
        let a0 = a.as_ptr().add(i * d);
        let a1 = a.as_ptr().add((i + 1) * d);
        let mut j = 0usize;
        while j + 4 <= n_col {
            let b0 = b.as_ptr().add(j * d);
            let b1 = b.as_ptr().add((j + 1) * d);
            let b2 = b.as_ptr().add((j + 2) * d);
            let b3 = b.as_ptr().add((j + 3) * d);

            let mut c00 = _mm256_setzero_pd();
            let mut c01 = _mm256_setzero_pd();
            let mut c02 = _mm256_setzero_pd();
            let mut c03 = _mm256_setzero_pd();
            let mut c10 = _mm256_setzero_pd();
            let mut c11 = _mm256_setzero_pd();
            let mut c12 = _mm256_setzero_pd();
            let mut c13 = _mm256_setzero_pd();

            let mut u = 0usize;
            while u + 4 <= d {
                let va0 = _mm256_loadu_pd(a0.add(u));
                let va1 = _mm256_loadu_pd(a1.add(u));

                let vb0 = _mm256_loadu_pd(b0.add(u));
                let d00 = _mm256_sub_pd(va0, vb0);
                let d10 = _mm256_sub_pd(va1, vb0);
                c00 = _mm256_fmadd_pd(d00, d00, c00);
                c10 = _mm256_fmadd_pd(d10, d10, c10);

                let vb1 = _mm256_loadu_pd(b1.add(u));
                let d01 = _mm256_sub_pd(va0, vb1);
                let d11 = _mm256_sub_pd(va1, vb1);
                c01 = _mm256_fmadd_pd(d01, d01, c01);
                c11 = _mm256_fmadd_pd(d11, d11, c11);

                let vb2 = _mm256_loadu_pd(b2.add(u));
                let d02 = _mm256_sub_pd(va0, vb2);
                let d12 = _mm256_sub_pd(va1, vb2);
                c02 = _mm256_fmadd_pd(d02, d02, c02);
                c12 = _mm256_fmadd_pd(d12, d12, c12);

                let vb3 = _mm256_loadu_pd(b3.add(u));
                let d03 = _mm256_sub_pd(va0, vb3);
                let d13 = _mm256_sub_pd(va1, vb3);
                c03 = _mm256_fmadd_pd(d03, d03, c03);
                c13 = _mm256_fmadd_pd(d13, d13, c13);

                u += 4;
            }

            let mut v0 = hsum4_m256d(c00, c01, c02, c03);
            let mut v1 = hsum4_m256d(c10, c11, c12, c13);
            if u < d {
                let mut s0 = [0.0f64; 4];
                let mut s1 = [0.0f64; 4];
                _mm256_storeu_pd(s0.as_mut_ptr(), v0);
                _mm256_storeu_pd(s1.as_mut_ptr(), v1);
                while u < d {
                    let va0 = *a0.add(u);
                    let va1 = *a1.add(u);
                    let vb = [*b0.add(u), *b1.add(u), *b2.add(u), *b3.add(u)];
                    for col in 0..4 {
                        let d0 = va0 - vb[col];
                        let d1 = va1 - vb[col];
                        s0[col] += d0 * d0;
                        s1[col] += d1 * d1;
                    }
                    u += 1;
                }
                v0 = _mm256_loadu_pd(s0.as_ptr());
                v1 = _mm256_loadu_pd(s1.as_ptr());
            }
            let zero = _mm256_setzero_pd();
            v0 = _mm256_max_pd(v0, zero);
            v1 = _mm256_max_pd(v1, zero);
            if sqrt_out {
                v0 = _mm256_sqrt_pd(v0);
                v1 = _mm256_sqrt_pd(v1);
            }
            let c_ptr = c.as_mut_ptr();
            _mm256_storeu_pd(c_ptr.add(i * n_col + j), v0);
            _mm256_storeu_pd(c_ptr.add((i + 1) * n_col + j), v1);
            j += 4;
        }
        while j < n_col {
            let bj = &b[j * d..(j + 1) * d];
            for r in 0..2 {
                let v = l2_sq_f64_avx2(&a[(i + r) * d..(i + r + 1) * d], bj).max(0.0);
                c[(i + r) * n_col + j] = if sqrt_out { v.sqrt() } else { v };
            }
            j += 1;
        }
        i += 2;
    }
    while i < m {
        let ai = &a[i * d..(i + 1) * d];
        for j in 0..n_col {
            let v = l2_sq_f64_avx2(ai, &b[j * d..(j + 1) * d]).max(0.0);
            c[i * n_col + j] = if sqrt_out { v.sqrt() } else { v };
        }
        i += 1;
    }
}

/// Compute `C = L2(A, B^T)` or `SqL2(A, B^T)` where `A` is `(m, d)` and `B` is `(n_col, d)`.
pub fn l2_tile_nt_f64(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    m: usize,
    n_col: usize,
    d: usize,
    squared: bool,
) {
    debug_assert_eq!(a.len(), m * d);
    debug_assert_eq!(b.len(), n_col * d);
    debug_assert_eq!(c.len(), m * n_col);
    if m == 0 || n_col == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if d >= 4 && simd_avx2_fma_supported() {
            // SAFETY: runtime AVX2+FMA check passed; slice bounds checked above.
            unsafe { l2_sq_nt_4x4_f64_avx2(a, b, c, m, n_col, d, !squared) };
            return;
        }
    }
    for i in 0..m {
        let ai = &a[i * d..(i + 1) * d];
        for j in 0..n_col {
            let sq = l2_sq_f64_scalar(ai, &b[j * d..(j + 1) * d]).max(0.0);
            c[i * n_col + j] = if squared { sq } else { sq.sqrt() };
        }
    }
}

/// Blocked `3x4` AVX2+FMA `A (m x d) * B^T (n_col x d)` panel micro-kernel on `KC`-packed slices.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nt_3x4_panel_f64_avx2(
    a_pack: &[f64],
    b_pack: &[f64],
    c: &mut [f64],
    m_len: usize,
    n_len: usize,
    kc: usize,
    n_col_stride: usize,
    c_row_off: usize,
    c_col_off: usize,
) {
    let mut i = 0usize;
    while i + 3 <= m_len {
        let a0 = a_pack.as_ptr().add(i * kc);
        let a1 = a_pack.as_ptr().add((i + 1) * kc);
        let a2 = a_pack.as_ptr().add((i + 2) * kc);
        let mut j = 0usize;
        while j + 4 <= n_len {
            let b0 = b_pack.as_ptr().add(j * kc);
            let b1 = b_pack.as_ptr().add((j + 1) * kc);
            let b2 = b_pack.as_ptr().add((j + 2) * kc);
            let b3 = b_pack.as_ptr().add((j + 3) * kc);

            let mut c00 = _mm256_setzero_pd();
            let mut c01 = _mm256_setzero_pd();
            let mut c02 = _mm256_setzero_pd();
            let mut c03 = _mm256_setzero_pd();
            let mut c10 = _mm256_setzero_pd();
            let mut c11 = _mm256_setzero_pd();
            let mut c12 = _mm256_setzero_pd();
            let mut c13 = _mm256_setzero_pd();
            let mut c20 = _mm256_setzero_pd();
            let mut c21 = _mm256_setzero_pd();
            let mut c22 = _mm256_setzero_pd();
            let mut c23 = _mm256_setzero_pd();

            let mut u = 0usize;
            while u + 4 <= kc {
                let va0 = _mm256_loadu_pd(a0.add(u));
                let va1 = _mm256_loadu_pd(a1.add(u));
                let va2 = _mm256_loadu_pd(a2.add(u));

                let vb0 = _mm256_loadu_pd(b0.add(u));
                c00 = _mm256_fmadd_pd(va0, vb0, c00);
                c10 = _mm256_fmadd_pd(va1, vb0, c10);
                c20 = _mm256_fmadd_pd(va2, vb0, c20);

                let vb1 = _mm256_loadu_pd(b1.add(u));
                c01 = _mm256_fmadd_pd(va0, vb1, c01);
                c11 = _mm256_fmadd_pd(va1, vb1, c11);
                c21 = _mm256_fmadd_pd(va2, vb1, c21);

                let vb2 = _mm256_loadu_pd(b2.add(u));
                c02 = _mm256_fmadd_pd(va0, vb2, c02);
                c12 = _mm256_fmadd_pd(va1, vb2, c12);
                c22 = _mm256_fmadd_pd(va2, vb2, c22);

                let vb3 = _mm256_loadu_pd(b3.add(u));
                c03 = _mm256_fmadd_pd(va0, vb3, c03);
                c13 = _mm256_fmadd_pd(va1, vb3, c13);
                c23 = _mm256_fmadd_pd(va2, vb3, c23);

                u += 4;
            }

            let mut v0 = hsum4_m256d(c00, c01, c02, c03);
            let mut v1 = hsum4_m256d(c10, c11, c12, c13);
            let mut v2 = hsum4_m256d(c20, c21, c22, c23);

            if u < kc {
                let mut t0 = [0.0f64; 4];
                let mut t1 = [0.0f64; 4];
                let mut t2 = [0.0f64; 4];
                _mm256_storeu_pd(t0.as_mut_ptr(), v0);
                _mm256_storeu_pd(t1.as_mut_ptr(), v1);
                _mm256_storeu_pd(t2.as_mut_ptr(), v2);
                while u < kc {
                    let va0 = *a0.add(u);
                    let va1 = *a1.add(u);
                    let va2 = *a2.add(u);
                    let vb = [*b0.add(u), *b1.add(u), *b2.add(u), *b3.add(u)];
                    for col in 0..4 {
                        t0[col] += va0 * vb[col];
                        t1[col] += va1 * vb[col];
                        t2[col] += va2 * vb[col];
                    }
                    u += 1;
                }
                v0 = _mm256_loadu_pd(t0.as_ptr());
                v1 = _mm256_loadu_pd(t1.as_ptr());
                v2 = _mm256_loadu_pd(t2.as_ptr());
            }

            let cp = c.as_mut_ptr();
            let r0 = cp.add((c_row_off + i) * n_col_stride + c_col_off + j);
            let r1 = cp.add((c_row_off + i + 1) * n_col_stride + c_col_off + j);
            let r2 = cp.add((c_row_off + i + 2) * n_col_stride + c_col_off + j);
            _mm256_storeu_pd(r0, _mm256_add_pd(_mm256_loadu_pd(r0), v0));
            _mm256_storeu_pd(r1, _mm256_add_pd(_mm256_loadu_pd(r1), v1));
            _mm256_storeu_pd(r2, _mm256_add_pd(_mm256_loadu_pd(r2), v2));
            j += 4;
        }
        while j < n_len {
            let bj = &b_pack[j * kc..(j + 1) * kc];
            c[(c_row_off + i) * n_col_stride + c_col_off + j] +=
                dot_f64_avx2(&a_pack[i * kc..(i + 1) * kc], bj);
            c[(c_row_off + i + 1) * n_col_stride + c_col_off + j] +=
                dot_f64_avx2(&a_pack[(i + 1) * kc..(i + 2) * kc], bj);
            c[(c_row_off + i + 2) * n_col_stride + c_col_off + j] +=
                dot_f64_avx2(&a_pack[(i + 2) * kc..(i + 3) * kc], bj);
            j += 1;
        }
        i += 3;
    }
    while i < m_len {
        let ai = &a_pack[i * kc..(i + 1) * kc];
        for j in 0..n_len {
            c[(c_row_off + i) * n_col_stride + c_col_off + j] +=
                dot_f64_avx2(ai, &b_pack[j * kc..(j + 1) * kc]);
        }
        i += 1;
    }
}

/// Cache-blocked (`KC=192`, `MC=24`, `NC=128`) AVX2+FMA `A * B^T` eliminating 4K-aliasing/L1 thrashing for high `d`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_nt_packed_f64_avx2(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    m: usize,
    n_col: usize,
    d: usize,
) {
    const KC: usize = 192;
    const MC: usize = 24;
    const NC_PANEL: usize = 128;

    thread_local! {
        static GEMM_F64_SCRATCH: std::cell::RefCell<(Vec<f64>, Vec<f64>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }

    c.fill(0.0);
    let need_b = n_col.min(NC_PANEL) * KC;
    let need_a = m.min(MC) * KC;

    GEMM_F64_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (b_pack, a_pack) = &mut *guard;
        if b_pack.len() < need_b {
            b_pack.resize(need_b, 0.0);
        }
        if a_pack.len() < need_a {
            a_pack.resize(need_a, 0.0);
        }

        let mut j_blk = 0usize;
        while j_blk < n_col {
            let nc = (n_col - j_blk).min(NC_PANEL);
            let mut u0 = 0usize;
            while u0 < d {
                let kc = (d - u0).min(KC);
                for jj in 0..nc {
                    let src = &b[(j_blk + jj) * d + u0..(j_blk + jj) * d + u0 + kc];
                    b_pack[jj * kc..(jj + 1) * kc].copy_from_slice(src);
                }
                let mut i0 = 0usize;
                while i0 < m {
                    let mc = (m - i0).min(MC);
                    for ii in 0..mc {
                        let src = &a[(i0 + ii) * d + u0..(i0 + ii) * d + u0 + kc];
                        a_pack[ii * kc..(ii + 1) * kc].copy_from_slice(src);
                    }
                    gemm_nt_3x4_panel_f64_avx2(
                        &a_pack[..mc * kc],
                        &b_pack[..nc * kc],
                        c,
                        mc,
                        nc,
                        kc,
                        n_col,
                        i0,
                        j_blk,
                    );
                    i0 += MC;
                }
                u0 += KC;
            }
            j_blk += NC_PANEL;
        }
    });
}

/// Blocked `3x4` AVX2+FMA `A (m x d) * B^T (n_col x d)` panel micro-kernel in `f32` on `KC`-packed slices.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nt_3x4_panel_f32_avx2(
    a_pack: &[f32],
    b_pack: &[f32],
    c: &mut [f32],
    m_len: usize,
    n_len: usize,
    kc: usize,
    n_col_stride: usize,
    c_row_off: usize,
    c_col_off: usize,
) {
    let mut i = 0usize;
    while i + 3 <= m_len {
        let a0 = a_pack.as_ptr().add(i * kc);
        let a1 = a_pack.as_ptr().add((i + 1) * kc);
        let a2 = a_pack.as_ptr().add((i + 2) * kc);
        let mut j = 0usize;
        while j + 4 <= n_len {
            let b0 = b_pack.as_ptr().add(j * kc);
            let b1 = b_pack.as_ptr().add((j + 1) * kc);
            let b2 = b_pack.as_ptr().add((j + 2) * kc);
            let b3 = b_pack.as_ptr().add((j + 3) * kc);

            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c02 = _mm256_setzero_ps();
            let mut c03 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c12 = _mm256_setzero_ps();
            let mut c13 = _mm256_setzero_ps();
            let mut c20 = _mm256_setzero_ps();
            let mut c21 = _mm256_setzero_ps();
            let mut c22 = _mm256_setzero_ps();
            let mut c23 = _mm256_setzero_ps();

            let mut u = 0usize;
            while u + 8 <= kc {
                let va0 = _mm256_loadu_ps(a0.add(u));
                let va1 = _mm256_loadu_ps(a1.add(u));
                let va2 = _mm256_loadu_ps(a2.add(u));

                let vb0 = _mm256_loadu_ps(b0.add(u));
                c00 = _mm256_fmadd_ps(va0, vb0, c00);
                c10 = _mm256_fmadd_ps(va1, vb0, c10);
                c20 = _mm256_fmadd_ps(va2, vb0, c20);

                let vb1 = _mm256_loadu_ps(b1.add(u));
                c01 = _mm256_fmadd_ps(va0, vb1, c01);
                c11 = _mm256_fmadd_ps(va1, vb1, c11);
                c21 = _mm256_fmadd_ps(va2, vb1, c21);

                let vb2 = _mm256_loadu_ps(b2.add(u));
                c02 = _mm256_fmadd_ps(va0, vb2, c02);
                c12 = _mm256_fmadd_ps(va1, vb2, c12);
                c22 = _mm256_fmadd_ps(va2, vb2, c22);

                let vb3 = _mm256_loadu_ps(b3.add(u));
                c03 = _mm256_fmadd_ps(va0, vb3, c03);
                c13 = _mm256_fmadd_ps(va1, vb3, c13);
                c23 = _mm256_fmadd_ps(va2, vb3, c23);

                u += 8;
            }

            let mut v0 = hsum4_m256(c00, c01, c02, c03);
            let mut v1 = hsum4_m256(c10, c11, c12, c13);
            let mut v2 = hsum4_m256(c20, c21, c22, c23);

            if u < kc {
                let mut t0 = [0.0f32; 4];
                let mut t1 = [0.0f32; 4];
                let mut t2 = [0.0f32; 4];
                _mm_storeu_ps(t0.as_mut_ptr(), v0);
                _mm_storeu_ps(t1.as_mut_ptr(), v1);
                _mm_storeu_ps(t2.as_mut_ptr(), v2);
                while u < kc {
                    let va0 = *a0.add(u);
                    let va1 = *a1.add(u);
                    let va2 = *a2.add(u);
                    let vb = [*b0.add(u), *b1.add(u), *b2.add(u), *b3.add(u)];
                    for col in 0..4 {
                        t0[col] += va0 * vb[col];
                        t1[col] += va1 * vb[col];
                        t2[col] += va2 * vb[col];
                    }
                    u += 1;
                }
                v0 = _mm_loadu_ps(t0.as_ptr());
                v1 = _mm_loadu_ps(t1.as_ptr());
                v2 = _mm_loadu_ps(t2.as_ptr());
            }

            let cp = c.as_mut_ptr();
            let r0 = cp.add((c_row_off + i) * n_col_stride + c_col_off + j);
            let r1 = cp.add((c_row_off + i + 1) * n_col_stride + c_col_off + j);
            let r2 = cp.add((c_row_off + i + 2) * n_col_stride + c_col_off + j);
            _mm_storeu_ps(r0, _mm_add_ps(_mm_loadu_ps(r0), v0));
            _mm_storeu_ps(r1, _mm_add_ps(_mm_loadu_ps(r1), v1));
            _mm_storeu_ps(r2, _mm_add_ps(_mm_loadu_ps(r2), v2));
            j += 4;
        }
        while j < n_len {
            let bj = &b_pack[j * kc..(j + 1) * kc];
            c[(c_row_off + i) * n_col_stride + c_col_off + j] +=
                dot_f32_avx2(&a_pack[i * kc..(i + 1) * kc], bj);
            c[(c_row_off + i + 1) * n_col_stride + c_col_off + j] +=
                dot_f32_avx2(&a_pack[(i + 1) * kc..(i + 2) * kc], bj);
            c[(c_row_off + i + 2) * n_col_stride + c_col_off + j] +=
                dot_f32_avx2(&a_pack[(i + 2) * kc..(i + 3) * kc], bj);
            j += 1;
        }
        i += 3;
    }
    while i < m_len {
        let ai = &a_pack[i * kc..(i + 1) * kc];
        for j in 0..n_len {
            c[(c_row_off + i) * n_col_stride + c_col_off + j] +=
                dot_f32_avx2(ai, &b_pack[j * kc..(j + 1) * kc]);
        }
        i += 1;
    }
}

/// Cache-blocked (`KC=256`, `MC=24`, `NC=128`) AVX2+FMA `f32` `A * B^T` eliminating 4K-aliasing/L1 thrashing.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_nt_packed_f32_avx2(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n_col: usize,
    d: usize,
) {
    const KC: usize = 256;
    const MC: usize = 24;
    const NC_PANEL: usize = 128;

    thread_local! {
        static GEMM_F32_SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }

    c.fill(0.0);
    let need_b = n_col.min(NC_PANEL) * KC;
    let need_a = m.min(MC) * KC;

    GEMM_F32_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (b_pack, a_pack) = &mut *guard;
        if b_pack.len() < need_b {
            b_pack.resize(need_b, 0.0);
        }
        if a_pack.len() < need_a {
            a_pack.resize(need_a, 0.0);
        }

        let mut j_blk = 0usize;
        while j_blk < n_col {
            let nc = (n_col - j_blk).min(NC_PANEL);
            let mut u0 = 0usize;
            while u0 < d {
                let kc = (d - u0).min(KC);
                for jj in 0..nc {
                    let src = &b[(j_blk + jj) * d + u0..(j_blk + jj) * d + u0 + kc];
                    b_pack[jj * kc..(jj + 1) * kc].copy_from_slice(src);
                }
                let mut i0 = 0usize;
                while i0 < m {
                    let mc = (m - i0).min(MC);
                    for ii in 0..mc {
                        let src = &a[(i0 + ii) * d + u0..(i0 + ii) * d + u0 + kc];
                        a_pack[ii * kc..(ii + 1) * kc].copy_from_slice(src);
                    }
                    gemm_nt_3x4_panel_f32_avx2(
                        &a_pack[..mc * kc],
                        &b_pack[..nc * kc],
                        c,
                        mc,
                        nc,
                        kc,
                        n_col,
                        i0,
                        j_blk,
                    );
                    i0 += MC;
                }
                u0 += KC;
            }
            j_blk += NC_PANEL;
        }
    });
}

/// Compute `C = A * B^T` where `A` is `(m, d)` and `B` is `(n_col, d)` in `f64`.
pub fn gemm_nt_f64_tile(a: &[f64], b: &[f64], c: &mut [f64], m: usize, n_col: usize, d: usize) {
    debug_assert_eq!(a.len(), m * d);
    debug_assert_eq!(b.len(), n_col * d);
    debug_assert_eq!(c.len(), m * n_col);
    if m == 0 || n_col == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if d >= 4 && simd_avx2_fma_supported() {
            if d >= 128 && m >= 3 && n_col >= 4 {
                // SAFETY: runtime AVX2+FMA check passed; slice bounds checked above.
                unsafe { gemm_nt_packed_f64_avx2(a, b, c, m, n_col, d) };
            } else {
                // SAFETY: runtime AVX2+FMA check passed; slice bounds checked above.
                unsafe { gemm_nt_4x4_f64_avx2(a, b, c, m, n_col, d) };
            }
            return;
        }
    }
    for i in 0..m {
        let ai = &a[i * d..(i + 1) * d];
        for j in 0..n_col {
            c[i * n_col + j] = dot_f64_scalar(ai, &b[j * d..(j + 1) * d]);
        }
    }
}

/// Compute `C = A * B^T` where `A` is `(m, d)` and `B` is `(n_col, d)` in `f32`.
pub fn gemm_nt_f32_tile(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n_col: usize, d: usize) {
    debug_assert_eq!(a.len(), m * d);
    debug_assert_eq!(b.len(), n_col * d);
    debug_assert_eq!(c.len(), m * n_col);
    if m == 0 || n_col == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if d >= 8 && simd_avx2_fma_supported() {
            if d >= 128 && m >= 3 && n_col >= 4 {
                // SAFETY: runtime AVX2+FMA check passed; slice bounds checked above.
                unsafe { gemm_nt_packed_f32_avx2(a, b, c, m, n_col, d) };
            } else {
                // SAFETY: runtime AVX2+FMA check passed; slice bounds checked above.
                unsafe { gemm_nt_4x4_f32_avx2(a, b, c, m, n_col, d) };
            }
            return;
        }
    }
    for i in 0..m {
        let ai = &a[i * d..(i + 1) * d];
        for j in 0..n_col {
            c[i * n_col + j] = dot_f32_scalar(ai, &b[j * d..(j + 1) * d]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn trishell_cosine_g_avx2(
    cl_x: &[f64],
    cl_orig_idx: &[usize],
    cl_zero: &[u8],
    cl_w: &[f64],
    cl_d1: &[f64],
    lo: usize,
    e_j: usize,
    d: usize,
    c: usize,
    zc: bool,
    uc: &[f64],
) -> f64 {
    let mut g_val = 0.0f64;
    for pos in lo..e_j {
        let d_oc = if cl_orig_idx[pos] == c {
            0.0
        } else if zc || cl_zero[pos] != 0 {
            if zc && cl_zero[pos] != 0 { 0.0 } else { 1.0 }
        } else {
            let dot = dot_f64_avx2(&cl_x[pos * d..(pos + 1) * d], uc).clamp(-1.0, 1.0);
            (1.0 - dot).clamp(0.0, 2.0)
        };
        if d_oc < cl_d1[pos] {
            g_val += cl_w[pos] * (d_oc - cl_d1[pos]);
        }
    }
    g_val
}

/// Fused AVX2+FMA evaluation of non-owner `g_j(c)` over `[lo, e_j)` for cosine distance.
pub fn trishell_eval_g_cosine_range(
    cl_x: &[f64],
    cl_orig_idx: &[usize],
    cl_zero: &[u8],
    cl_w: &[f64],
    cl_d1: &[f64],
    lo: usize,
    e_j: usize,
    d: usize,
    c: usize,
    zc: bool,
    uc: &[f64],
) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if d >= 4 && simd_avx2_fma_supported() {
            // SAFETY: runtime AVX2+FMA check passed.
            return unsafe {
                trishell_cosine_g_avx2(cl_x, cl_orig_idx, cl_zero, cl_w, cl_d1, lo, e_j, d, c, zc, uc)
            };
        }
    }
    let mut g_val = 0.0f64;
    for pos in lo..e_j {
        let d_oc = if cl_orig_idx[pos] == c {
            0.0
        } else if zc || cl_zero[pos] != 0 {
            if zc && cl_zero[pos] != 0 { 0.0 } else { 1.0 }
        } else {
            let dot = dot_f64_scalar(&cl_x[pos * d..(pos + 1) * d], uc).clamp(-1.0, 1.0);
            (1.0 - dot).clamp(0.0, 2.0)
        };
        if d_oc < cl_d1[pos] {
            g_val += cl_w[pos] * (d_oc - cl_d1[pos]);
        }
    }
    g_val
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn trishell_cosine_h_avx2(
    cl_x: &[f64],
    cl_orig_idx: &[usize],
    cl_zero: &[u8],
    cl_w: &[f64],
    cl_d1: &[f64],
    cl_d2: &[f64],
    cl_rho1: &[f64],
    cl_rho2: &[f64],
    pt_s: usize,
    pt_e: usize,
    thr_sh: f64,
    d: usize,
    c: usize,
    zc: bool,
    uc: &[f64],
) -> (f64, u64) {
    let mut h_val = 0.0f64;
    let mut ev = 0u64;
    for pos in pt_s..pt_e {
        if cl_rho1[pos] + cl_rho2[pos] <= thr_sh {
            h_val += cl_w[pos] * (cl_d2[pos] - cl_d1[pos]);
        } else {
            let d_oc = if cl_orig_idx[pos] == c {
                0.0
            } else if zc || cl_zero[pos] != 0 {
                if zc && cl_zero[pos] != 0 { 0.0 } else { 1.0 }
            } else {
                let dot = dot_f64_avx2(&cl_x[pos * d..(pos + 1) * d], uc).clamp(-1.0, 1.0);
                (1.0 - dot).clamp(0.0, 2.0)
            };
            ev += 1;
            h_val += cl_w[pos] * (d_oc.min(cl_d2[pos]) - cl_d1[pos]);
        }
    }
    (h_val, ev)
}

/// Fused AVX2+FMA evaluation of owner shell `[pt_s, pt_e)` for cosine distance.
pub fn trishell_eval_h_cosine_range(
    cl_x: &[f64],
    cl_orig_idx: &[usize],
    cl_zero: &[u8],
    cl_w: &[f64],
    cl_d1: &[f64],
    cl_d2: &[f64],
    cl_rho1: &[f64],
    cl_rho2: &[f64],
    pt_s: usize,
    pt_e: usize,
    thr_sh: f64,
    d: usize,
    c: usize,
    zc: bool,
    uc: &[f64],
) -> (f64, u64) {
    #[cfg(target_arch = "x86_64")]
    {
        if d >= 4 && simd_avx2_fma_supported() {
            // SAFETY: runtime AVX2+FMA check passed.
            return unsafe {
                trishell_cosine_h_avx2(
                    cl_x, cl_orig_idx, cl_zero, cl_w, cl_d1, cl_d2, cl_rho1, cl_rho2, pt_s, pt_e,
                    thr_sh, d, c, zc, uc,
                )
            };
        }
    }
    let mut h_val = 0.0f64;
    let mut ev = 0u64;
    for pos in pt_s..pt_e {
        if cl_rho1[pos] + cl_rho2[pos] <= thr_sh {
            h_val += cl_w[pos] * (cl_d2[pos] - cl_d1[pos]);
        } else {
            let d_oc = if cl_orig_idx[pos] == c {
                0.0
            } else if zc || cl_zero[pos] != 0 {
                if zc && cl_zero[pos] != 0 { 0.0 } else { 1.0 }
            } else {
                let dot = dot_f64_scalar(&cl_x[pos * d..(pos + 1) * d], uc).clamp(-1.0, 1.0);
                (1.0 - dot).clamp(0.0, 2.0)
            };
            ev += 1;
            h_val += cl_w[pos] * (d_oc.min(cl_d2[pos]) - cl_d1[pos]);
        }
    }
    (h_val, ev)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn trishell_l2_g_avx2(
    cl_x: &[f64],
    cl_orig_idx: &[usize],
    cl_w: &[f64],
    cl_d1: &[f64],
    lo: usize,
    e_j: usize,
    d: usize,
    c: usize,
    xc: &[f64],
    squared: bool,
) -> f64 {
    let mut g_val = 0.0f64;
    for pos in lo..e_j {
        let d1_p = cl_d1[pos];
        if cl_orig_idx[pos] == c {
            if 0.0 < d1_p {
                g_val -= cl_w[pos] * d1_p;
            }
            continue;
        }
        let sq = l2_sq_f64_avx2(&cl_x[pos * d..(pos + 1) * d], xc).max(0.0);
        if squared {
            if sq < d1_p {
                g_val += cl_w[pos] * (sq - d1_p);
            }
        } else if sq < d1_p * d1_p {
            let d_oc = sq.sqrt();
            if d_oc < d1_p {
                g_val += cl_w[pos] * (d_oc - d1_p);
            }
        }
    }
    g_val
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn trishell_l2_g_batch4_avx2(
    cl_x: &[f64],
    cl_orig_idx: &[usize],
    cl_w: &[f64],
    cl_d1: &[f64],
    e_j: usize,
    d: usize,
    cands: [usize; 4],
    los: [usize; 4],
    m: usize,
    x_all: &[f64],
    squared: bool,
) -> ([f64; 4], u64) {
    let mut g_vals = [0.0f64; 4];
    let mut ev = 0u64;
    for i in 0..m {
        if e_j > los[i] {
            ev += (e_j - los[i]) as u64;
        }
    }
    let mut lo_min = los[0];
    let mut lo_max = los[0];
    for i in 1..m {
        if los[i] < lo_min {
            lo_min = los[i];
        }
        if los[i] > lo_max {
            lo_max = los[i];
        }
    }
    if lo_min >= e_j {
        return (g_vals, 0);
    }

    let p0 = x_all.as_ptr().add(cands[0] * d);
    let p1 = x_all.as_ptr().add(cands[1] * d);
    let p2 = x_all.as_ptr().add(cands[2] * d);
    let p3 = x_all.as_ptr().add(cands[3] * d);
    let ptrs = [p0, p1, p2, p3];
    let cl_ptr = cl_x.as_ptr();

    for pos in lo_min..lo_max.min(e_j) {
        let d1_p = cl_d1[pos];
        let thr = if squared { d1_p } else { d1_p * d1_p };
        let w_p = cl_w[pos];
        let orig = cl_orig_idx[pos];
        let row = &cl_x[pos * d..(pos + 1) * d];
        for i in 0..m {
            if pos >= los[i] {
                if orig == cands[i] {
                    if 0.0 < d1_p {
                        g_vals[i] -= w_p * d1_p;
                    }
                } else {
                    let sq = l2_sq_f64_avx2(row, std::slice::from_raw_parts(ptrs[i], d)).max(0.0);
                    if sq < thr {
                        let d_oc = if squared { sq } else { sq.sqrt() };
                        if d_oc < d1_p {
                            g_vals[i] += w_p * (d_oc - d1_p);
                        }
                    }
                }
            }
        }
    }

    let mut pos = lo_max;
    while pos + 2 <= e_j {
        let a0 = cl_ptr.add(pos * d);
        let a1 = cl_ptr.add((pos + 1) * d);

        let mut c00 = _mm256_setzero_pd();
        let mut c01 = _mm256_setzero_pd();
        let mut c02 = _mm256_setzero_pd();
        let mut c03 = _mm256_setzero_pd();
        let mut c10 = _mm256_setzero_pd();
        let mut c11 = _mm256_setzero_pd();
        let mut c12 = _mm256_setzero_pd();
        let mut c13 = _mm256_setzero_pd();

        let mut u = 0usize;
        while u + 4 <= d {
            let va0 = _mm256_loadu_pd(a0.add(u));
            let va1 = _mm256_loadu_pd(a1.add(u));

            let vb0 = _mm256_loadu_pd(p0.add(u));
            let d00 = _mm256_sub_pd(va0, vb0);
            let d10 = _mm256_sub_pd(va1, vb0);
            c00 = _mm256_fmadd_pd(d00, d00, c00);
            c10 = _mm256_fmadd_pd(d10, d10, c10);

            let vb1 = _mm256_loadu_pd(p1.add(u));
            let d01 = _mm256_sub_pd(va0, vb1);
            let d11 = _mm256_sub_pd(va1, vb1);
            c01 = _mm256_fmadd_pd(d01, d01, c01);
            c11 = _mm256_fmadd_pd(d11, d11, c11);

            let vb2 = _mm256_loadu_pd(p2.add(u));
            let d02 = _mm256_sub_pd(va0, vb2);
            let d12 = _mm256_sub_pd(va1, vb2);
            c02 = _mm256_fmadd_pd(d02, d02, c02);
            c12 = _mm256_fmadd_pd(d12, d12, c12);

            let vb3 = _mm256_loadu_pd(p3.add(u));
            let d03 = _mm256_sub_pd(va0, vb3);
            let d13 = _mm256_sub_pd(va1, vb3);
            c03 = _mm256_fmadd_pd(d03, d03, c03);
            c13 = _mm256_fmadd_pd(d13, d13, c13);

            u += 4;
        }

        let v0 = hsum4_m256d(c00, c01, c02, c03);
        let v1 = hsum4_m256d(c10, c11, c12, c13);
        let mut s0 = [0.0f64; 4];
        let mut s1 = [0.0f64; 4];
        _mm256_storeu_pd(s0.as_mut_ptr(), v0);
        _mm256_storeu_pd(s1.as_mut_ptr(), v1);
        while u < d {
            let va0 = *a0.add(u);
            let va1 = *a1.add(u);
            let vb = [*p0.add(u), *p1.add(u), *p2.add(u), *p3.add(u)];
            for i in 0..m {
                let d0 = va0 - vb[i];
                let d1 = va1 - vb[i];
                s0[i] += d0 * d0;
                s1[i] += d1 * d1;
            }
            u += 1;
        }

        let d1_0 = cl_d1[pos];
        let thr_0 = if squared { d1_0 } else { d1_0 * d1_0 };
        let orig_0 = cl_orig_idx[pos];
        let w_0 = cl_w[pos];
        for i in 0..m {
            let sq = s0[i].max(0.0);
            if sq < thr_0 {
                let d_oc = if orig_0 == cands[i] {
                    0.0
                } else if squared {
                    sq
                } else {
                    sq.sqrt()
                };
                if d_oc < d1_0 {
                    g_vals[i] += w_0 * (d_oc - d1_0);
                }
            }
        }

        let d1_1 = cl_d1[pos + 1];
        let thr_1 = if squared { d1_1 } else { d1_1 * d1_1 };
        let orig_1 = cl_orig_idx[pos + 1];
        let w_1 = cl_w[pos + 1];
        for i in 0..m {
            let sq = s1[i].max(0.0);
            if sq < thr_1 {
                let d_oc = if orig_1 == cands[i] {
                    0.0
                } else if squared {
                    sq
                } else {
                    sq.sqrt()
                };
                if d_oc < d1_1 {
                    g_vals[i] += w_1 * (d_oc - d1_1);
                }
            }
        }

        pos += 2;
    }

    while pos < e_j {
        let d1_p = cl_d1[pos];
        let thr = if squared { d1_p } else { d1_p * d1_p };
        let w_p = cl_w[pos];
        let orig = cl_orig_idx[pos];
        let row = &cl_x[pos * d..(pos + 1) * d];
        for i in 0..m {
            if orig == cands[i] {
                if 0.0 < d1_p {
                    g_vals[i] -= w_p * d1_p;
                }
            } else {
                let sq = l2_sq_f64_avx2(row, std::slice::from_raw_parts(ptrs[i], d)).max(0.0);
                if sq < thr {
                    let d_oc = if squared { sq } else { sq.sqrt() };
                    if d_oc < d1_p {
                        g_vals[i] += w_p * (d_oc - d1_p);
                    }
                }
            }
        }
        pos += 1;
    }

    (g_vals, ev)
}

/// Fused 2x4 AVX2+FMA evaluation of non-owner `g_j(cands[0..m])` for Euclidean / SqEuclidean.
#[allow(clippy::too_many_arguments)]
pub fn trishell_eval_g_l2_batch4(
    cl_x: &[f64],
    cl_orig_idx: &[usize],
    cl_w: &[f64],
    cl_d1: &[f64],
    e_j: usize,
    d: usize,
    cands_in: &[usize],
    los_in: &[usize],
    x_all: &[f64],
    squared: bool,
) -> ([f64; 4], u64) {
    let m = cands_in.len().min(4);
    if m == 0 {
        return ([0.0; 4], 0);
    }
    let mut cands = [cands_in[0]; 4];
    let mut los = [los_in[0]; 4];
    for i in 0..m {
        cands[i] = cands_in[i];
        los[i] = los_in[i];
    }
    #[cfg(target_arch = "x86_64")]
    {
        if d >= 4 && simd_avx2_fma_supported() {
            return unsafe {
                trishell_l2_g_batch4_avx2(
                    cl_x,
                    cl_orig_idx,
                    cl_w,
                    cl_d1,
                    e_j,
                    d,
                    cands,
                    los,
                    m,
                    x_all,
                    squared,
                )
            };
        }
    }
    let mut g_vals = [0.0f64; 4];
    let mut ev = 0u64;
    for i in 0..m {
        let c = cands[i];
        let lo = los[i];
        if lo >= e_j {
            continue;
        }
        ev += (e_j - lo) as u64;
        let xc = &x_all[c * d..(c + 1) * d];
        let mut g_val = 0.0f64;
        for pos in lo..e_j {
            let d1_p = cl_d1[pos];
            if cl_orig_idx[pos] == c {
                if 0.0 < d1_p {
                    g_val -= cl_w[pos] * d1_p;
                }
                continue;
            }
            let sq = l2_sq_f64_scalar(&cl_x[pos * d..(pos + 1) * d], xc).max(0.0);
            if squared {
                if sq < d1_p {
                    g_val += cl_w[pos] * (sq - d1_p);
                }
            } else if sq < d1_p * d1_p {
                let d_oc = sq.sqrt();
                if d_oc < d1_p {
                    g_val += cl_w[pos] * (d_oc - d1_p);
                }
            }
        }
        g_vals[i] = g_val;
    }
    (g_vals, ev)
}

/// Fused AVX2+FMA evaluation of non-owner `g_j(c)` over `[lo, e_j)` for Euclidean / SqEuclidean.
pub fn trishell_eval_g_l2_range(
    cl_x: &[f64],
    cl_orig_idx: &[usize],
    cl_w: &[f64],
    cl_d1: &[f64],
    lo: usize,
    e_j: usize,
    d: usize,
    c: usize,
    xc: &[f64],
    squared: bool,
) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if d >= 4 && simd_avx2_fma_supported() {
            // SAFETY: runtime AVX2+FMA check passed.
            return unsafe {
                trishell_l2_g_avx2(cl_x, cl_orig_idx, cl_w, cl_d1, lo, e_j, d, c, xc, squared)
            };
        }
    }
    let mut g_val = 0.0f64;
    for pos in lo..e_j {
        let d1_p = cl_d1[pos];
        if cl_orig_idx[pos] == c {
            if 0.0 < d1_p {
                g_val -= cl_w[pos] * d1_p;
            }
            continue;
        }
        let sq = l2_sq_f64_scalar(&cl_x[pos * d..(pos + 1) * d], xc).max(0.0);
        if squared {
            if sq < d1_p {
                g_val += cl_w[pos] * (sq - d1_p);
            }
        } else if sq < d1_p * d1_p {
            let d_oc = sq.sqrt();
            if d_oc < d1_p {
                g_val += cl_w[pos] * (d_oc - d1_p);
            }
        }
    }
    g_val
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn trishell_l2_h_avx2(
    cl_x: &[f64],
    cl_orig_idx: &[usize],
    cl_w: &[f64],
    cl_d1: &[f64],
    cl_d2: &[f64],
    cl_rho1: &[f64],
    cl_rho2: &[f64],
    pt_s: usize,
    pt_e: usize,
    thr_sh: f64,
    d: usize,
    c: usize,
    xc: &[f64],
    squared: bool,
) -> (f64, u64) {
    let mut h_val = 0.0f64;
    let mut ev = 0u64;
    let px = cl_x.as_ptr();
    let pc = xc.as_ptr();
    let mut h_acc = _mm256_setzero_pd();
    let zero_v = _mm256_setzero_pd();
    let mut pos = pt_s;

    while pos + 4 <= pt_e {
        let s0 = cl_rho1[pos] + cl_rho2[pos];
        let s1 = cl_rho1[pos + 1] + cl_rho2[pos + 1];
        let s2 = cl_rho1[pos + 2] + cl_rho2[pos + 2];
        let s3 = cl_rho1[pos + 3] + cl_rho2[pos + 3];
        if s0 > thr_sh && s1 > thr_sh && s2 > thr_sh && s3 > thr_sh {
            let x0 = px.add(pos * d);
            let x1 = px.add((pos + 1) * d);
            let x2 = px.add((pos + 2) * d);
            let x3 = px.add((pos + 3) * d);
            let mut a0 = _mm256_setzero_pd();
            let mut a1 = _mm256_setzero_pd();
            let mut a2 = _mm256_setzero_pd();
            let mut a3 = _mm256_setzero_pd();
            let mut u = 0usize;
            while u + 4 <= d {
                let vc = _mm256_loadu_pd(pc.add(u));
                let d0 = _mm256_sub_pd(_mm256_loadu_pd(x0.add(u)), vc);
                let d1 = _mm256_sub_pd(_mm256_loadu_pd(x1.add(u)), vc);
                let d2 = _mm256_sub_pd(_mm256_loadu_pd(x2.add(u)), vc);
                let d3 = _mm256_sub_pd(_mm256_loadu_pd(x3.add(u)), vc);
                a0 = _mm256_fmadd_pd(d0, d0, a0);
                a1 = _mm256_fmadd_pd(d1, d1, a1);
                a2 = _mm256_fmadd_pd(d2, d2, a2);
                a3 = _mm256_fmadd_pd(d3, d3, a3);
                u += 4;
            }
            let mut v = hsum4_m256d(a0, a1, a2, a3);
            if u < d {
                let mut sq = [0.0f64; 4];
                _mm256_storeu_pd(sq.as_mut_ptr(), v);
                while u < d {
                    let vc = *pc.add(u);
                    let d0 = *x0.add(u) - vc;
                    let d1 = *x1.add(u) - vc;
                    let d2 = *x2.add(u) - vc;
                    let d3 = *x3.add(u) - vc;
                    sq[0] += d0 * d0;
                    sq[1] += d1 * d1;
                    sq[2] += d2 * d2;
                    sq[3] += d3 * d3;
                    u += 1;
                }
                v = _mm256_loadu_pd(sq.as_ptr());
            }
            v = _mm256_max_pd(v, zero_v);
            let d_oc = if squared { v } else { _mm256_sqrt_pd(v) };
            let d1_v = _mm256_loadu_pd(cl_d1.as_ptr().add(pos));
            let d2_v = _mm256_loadu_pd(cl_d2.as_ptr().add(pos));
            let w_v = _mm256_loadu_pd(cl_w.as_ptr().add(pos));
            h_acc = _mm256_fmadd_pd(w_v, _mm256_sub_pd(_mm256_min_pd(d_oc, d2_v), d1_v), h_acc);
            ev += 4;
            pos += 4;
        } else {
            break;
        }
    }
    h_val += hsum_m256d(h_acc);

    while pos < pt_e {
        let d1_p = cl_d1[pos];
        let d2_p = cl_d2[pos];
        if cl_rho1[pos] + cl_rho2[pos] <= thr_sh {
            h_val += cl_w[pos] * (d2_p - d1_p);
        } else {
            ev += 1;
            if cl_orig_idx[pos] == c {
                h_val += cl_w[pos] * (-d1_p);
                pos += 1;
                continue;
            }
            let sq = l2_sq_f64_avx2(&cl_x[pos * d..(pos + 1) * d], xc).max(0.0);
            if squared {
                h_val += cl_w[pos] * (sq.min(d2_p) - d1_p);
            } else if sq >= d2_p * d2_p {
                h_val += cl_w[pos] * (d2_p - d1_p);
            } else {
                h_val += cl_w[pos] * (sq.sqrt().min(d2_p) - d1_p);
            }
        }
        pos += 1;
    }
    (h_val, ev)
}

/// Fused AVX2+FMA evaluation of owner shell `[pt_s, pt_e)` for Euclidean / SqEuclidean.
pub fn trishell_eval_h_l2_range(
    cl_x: &[f64],
    cl_orig_idx: &[usize],
    cl_w: &[f64],
    cl_d1: &[f64],
    cl_d2: &[f64],
    cl_rho1: &[f64],
    cl_rho2: &[f64],
    pt_s: usize,
    pt_e: usize,
    thr_sh: f64,
    d: usize,
    c: usize,
    xc: &[f64],
    squared: bool,
) -> (f64, u64) {
    #[cfg(target_arch = "x86_64")]
    {
        if d >= 4 && simd_avx2_fma_supported() {
            // SAFETY: runtime AVX2+FMA check passed.
            return unsafe {
                trishell_l2_h_avx2(
                    cl_x, cl_orig_idx, cl_w, cl_d1, cl_d2, cl_rho1, cl_rho2, pt_s, pt_e, thr_sh,
                    d, c, xc, squared,
                )
            };
        }
    }
    let mut h_val = 0.0f64;
    let mut ev = 0u64;
    for pos in pt_s..pt_e {
        let d1_p = cl_d1[pos];
        let d2_p = cl_d2[pos];
        if cl_rho1[pos] + cl_rho2[pos] <= thr_sh {
            h_val += cl_w[pos] * (d2_p - d1_p);
        } else {
            ev += 1;
            if cl_orig_idx[pos] == c {
                h_val += cl_w[pos] * (-d1_p);
                continue;
            }
            let sq = l2_sq_f64_scalar(&cl_x[pos * d..(pos + 1) * d], xc).max(0.0);
            if squared {
                h_val += cl_w[pos] * (sq.min(d2_p) - d1_p);
            } else if sq >= d2_p * d2_p {
                h_val += cl_w[pos] * (d2_p - d1_p);
            } else {
                h_val += cl_w[pos] * (sq.sqrt().min(d2_p) - d1_p);
            }
        }
    }
    (h_val, ev)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn trishell_owner_l2_all_shells_avx2(
    cl_x: &[f64],
    cl_orig_idx: &[usize],
    cl_w: &[f64],
    cl_d1: &[f64],
    cl_d2: &[f64],
    cl_rho1: &[f64],
    cl_rho2: &[f64],
    sh_pt_start: &[usize],
    sh_pt_end: &[usize],
    sh_rho_max: &[f64],
    sh_rho2_max: &[f64],
    sh_rem_loss: &[f64],
    sh_s: usize,
    sh_e: usize,
    r_slot: f64,
    eps_scale: f64,
    d: usize,
    c: usize,
    xc: &[f64],
    squared: bool,
) -> (f64, u64) {
    let mut h_val = 0.0f64;
    let mut ev = 0u64;
    for sh in sh_s..sh_e {
        let eps_sh = eps_scale * r_slot.max(sh_rho_max[sh]).max(sh_rho2_max[sh]).max(1.0);
        if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh {
            h_val += sh_rem_loss[sh];
            continue;
        }
        let (hv, he) = trishell_l2_h_avx2(
            cl_x,
            cl_orig_idx,
            cl_w,
            cl_d1,
            cl_d2,
            cl_rho1,
            cl_rho2,
            sh_pt_start[sh],
            sh_pt_end[sh],
            r_slot - eps_sh,
            d,
            c,
            xc,
            squared,
        );
        h_val += hv;
        ev += he;
    }
    (h_val, ev)
}

/// Evaluate all shells `[sh_s, sh_e)` of owner `slot` in one AVX2+FMA dispatch for L2 / SqL2.
#[allow(clippy::too_many_arguments)]
pub fn trishell_eval_owner_l2_shells(
    cl_x: &[f64],
    cl_orig_idx: &[usize],
    cl_w: &[f64],
    cl_d1: &[f64],
    cl_d2: &[f64],
    cl_rho1: &[f64],
    cl_rho2: &[f64],
    sh_pt_start: &[usize],
    sh_pt_end: &[usize],
    sh_rho_max: &[f64],
    sh_rho2_max: &[f64],
    sh_rem_loss: &[f64],
    sh_s: usize,
    sh_e: usize,
    r_slot: f64,
    eps_scale: f64,
    d: usize,
    c: usize,
    xc: &[f64],
    squared: bool,
) -> (f64, u64) {
    #[cfg(target_arch = "x86_64")]
    {
        if d >= 4 && simd_avx2_fma_supported() {
            return unsafe {
                trishell_owner_l2_all_shells_avx2(
                    cl_x, cl_orig_idx, cl_w, cl_d1, cl_d2, cl_rho1, cl_rho2, sh_pt_start,
                    sh_pt_end, sh_rho_max, sh_rho2_max, sh_rem_loss, sh_s, sh_e, r_slot,
                    eps_scale, d, c, xc, squared,
                )
            };
        }
    }
    let mut h_val = 0.0f64;
    let mut ev = 0u64;
    for sh in sh_s..sh_e {
        let eps_sh = eps_scale * r_slot.max(sh_rho_max[sh]).max(sh_rho2_max[sh]).max(1.0);
        if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh {
            h_val += sh_rem_loss[sh];
            continue;
        }
        let thr_sh = r_slot - eps_sh;
        for pos in sh_pt_start[sh]..sh_pt_end[sh] {
            let d1_p = cl_d1[pos];
            let d2_p = cl_d2[pos];
            if cl_rho1[pos] + cl_rho2[pos] <= thr_sh {
                h_val += cl_w[pos] * (d2_p - d1_p);
            } else {
                ev += 1;
                if cl_orig_idx[pos] == c {
                    h_val += cl_w[pos] * (-d1_p);
                    continue;
                }
                let sq = l2_sq_f64_scalar(&cl_x[pos * d..(pos + 1) * d], xc).max(0.0);
                if squared {
                    h_val += cl_w[pos] * (sq.min(d2_p) - d1_p);
                } else if sq >= d2_p * d2_p {
                    h_val += cl_w[pos] * (d2_p - d1_p);
                } else {
                    h_val += cl_w[pos] * (sq.sqrt().min(d2_p) - d1_p);
                }
            }
        }
    }
    (h_val, ev)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn trishell_owner_cosine_all_shells_avx2(
    cl_x: &[f64],
    cl_orig_idx: &[usize],
    cl_zero: &[u8],
    cl_w: &[f64],
    cl_d1: &[f64],
    cl_d2: &[f64],
    cl_rho1: &[f64],
    cl_rho2: &[f64],
    sh_pt_start: &[usize],
    sh_pt_end: &[usize],
    sh_rho_max: &[f64],
    sh_rho2_max: &[f64],
    sh_rem_loss: &[f64],
    sh_s: usize,
    sh_e: usize,
    r_slot: f64,
    eps_scale: f64,
    d: usize,
    c: usize,
    zc: bool,
    uc: &[f64],
) -> (f64, u64) {
    let mut h_val = 0.0f64;
    let mut ev = 0u64;
    for sh in sh_s..sh_e {
        let eps_sh = eps_scale * r_slot.max(sh_rho_max[sh]).max(sh_rho2_max[sh]).max(1.0);
        if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh {
            h_val += sh_rem_loss[sh];
            continue;
        }
        let (hv, he) = trishell_cosine_h_avx2(
            cl_x,
            cl_orig_idx,
            cl_zero,
            cl_w,
            cl_d1,
            cl_d2,
            cl_rho1,
            cl_rho2,
            sh_pt_start[sh],
            sh_pt_end[sh],
            r_slot - eps_sh,
            d,
            c,
            zc,
            uc,
        );
        h_val += hv;
        ev += he;
    }
    (h_val, ev)
}

/// Evaluate all shells `[sh_s, sh_e)` of owner `slot` in one AVX2+FMA dispatch for Cosine.
#[allow(clippy::too_many_arguments)]
pub fn trishell_eval_owner_cosine_shells(
    cl_x: &[f64],
    cl_orig_idx: &[usize],
    cl_zero: &[u8],
    cl_w: &[f64],
    cl_d1: &[f64],
    cl_d2: &[f64],
    cl_rho1: &[f64],
    cl_rho2: &[f64],
    sh_pt_start: &[usize],
    sh_pt_end: &[usize],
    sh_rho_max: &[f64],
    sh_rho2_max: &[f64],
    sh_rem_loss: &[f64],
    sh_s: usize,
    sh_e: usize,
    r_slot: f64,
    eps_scale: f64,
    d: usize,
    c: usize,
    zc: bool,
    uc: &[f64],
) -> (f64, u64) {
    #[cfg(target_arch = "x86_64")]
    {
        if d >= 4 && simd_avx2_fma_supported() {
            return unsafe {
                trishell_owner_cosine_all_shells_avx2(
                    cl_x, cl_orig_idx, cl_zero, cl_w, cl_d1, cl_d2, cl_rho1, cl_rho2,
                    sh_pt_start, sh_pt_end, sh_rho_max, sh_rho2_max, sh_rem_loss, sh_s, sh_e,
                    r_slot, eps_scale, d, c, zc, uc,
                )
            };
        }
    }
    let mut h_val = 0.0f64;
    let mut ev = 0u64;
    for sh in sh_s..sh_e {
        let eps_sh = eps_scale * r_slot.max(sh_rho_max[sh]).max(sh_rho2_max[sh]).max(1.0);
        if r_slot >= sh_rho_max[sh] + sh_rho2_max[sh] + eps_sh {
            h_val += sh_rem_loss[sh];
            continue;
        }
        let thr_sh = r_slot - eps_sh;
        for pos in sh_pt_start[sh]..sh_pt_end[sh] {
            if cl_rho1[pos] + cl_rho2[pos] <= thr_sh {
                h_val += cl_w[pos] * (cl_d2[pos] - cl_d1[pos]);
            } else {
                let d_oc = if cl_orig_idx[pos] == c {
                    0.0
                } else if zc || cl_zero[pos] != 0 {
                    if zc && cl_zero[pos] != 0 { 0.0 } else { 1.0 }
                } else {
                    let dot = dot_f64_scalar(&cl_x[pos * d..(pos + 1) * d], uc).clamp(-1.0, 1.0);
                    (1.0 - dot).clamp(0.0, 2.0)
                };
                ev += 1;
                h_val += cl_w[pos] * (d_oc.min(cl_d2[pos]) - cl_d1[pos]);
            }
        }
    }
    (h_val, ev)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn col_l2_chunk_avx2(
    x: &[f64],
    xc: &[f64],
    out: &mut [f64],
    r0: usize,
    c: usize,
    d: usize,
    squared: bool,
) {
    let m = out.len();
    let px = x.as_ptr();
    let pc = xc.as_ptr();
    let pout = out.as_mut_ptr();
    let mut ri = 0usize;
    while ri + 4 <= m {
        let o0 = r0 + ri;
        let x0 = px.add(o0 * d);
        let x1 = px.add((o0 + 1) * d);
        let x2 = px.add((o0 + 2) * d);
        let x3 = px.add((o0 + 3) * d);

        let mut a0 = _mm256_setzero_pd();
        let mut a1 = _mm256_setzero_pd();
        let mut a2 = _mm256_setzero_pd();
        let mut a3 = _mm256_setzero_pd();
        let mut u = 0usize;
        while u + 4 <= d {
            let vc = _mm256_loadu_pd(pc.add(u));
            let d0 = _mm256_sub_pd(_mm256_loadu_pd(x0.add(u)), vc);
            let d1 = _mm256_sub_pd(_mm256_loadu_pd(x1.add(u)), vc);
            let d2 = _mm256_sub_pd(_mm256_loadu_pd(x2.add(u)), vc);
            let d3 = _mm256_sub_pd(_mm256_loadu_pd(x3.add(u)), vc);
            a0 = _mm256_fmadd_pd(d0, d0, a0);
            a1 = _mm256_fmadd_pd(d1, d1, a1);
            a2 = _mm256_fmadd_pd(d2, d2, a2);
            a3 = _mm256_fmadd_pd(d3, d3, a3);
            u += 4;
        }
        let mut v = hsum4_m256d(a0, a1, a2, a3);
        if u < d {
            let mut s = [0.0f64; 4];
            _mm256_storeu_pd(s.as_mut_ptr(), v);
            while u < d {
                let vc = *pc.add(u);
                let d0 = *x0.add(u) - vc;
                let d1 = *x1.add(u) - vc;
                let d2 = *x2.add(u) - vc;
                let d3 = *x3.add(u) - vc;
                s[0] += d0 * d0;
                s[1] += d1 * d1;
                s[2] += d2 * d2;
                s[3] += d3 * d3;
                u += 1;
            }
            v = _mm256_loadu_pd(s.as_ptr());
        }
        v = _mm256_max_pd(v, _mm256_setzero_pd());
        if !squared {
            v = _mm256_sqrt_pd(v);
        }
        _mm256_storeu_pd(pout.add(ri), v);
        if c >= o0 && c < o0 + 4 {
            *pout.add(ri + (c - o0)) = 0.0;
        }
        ri += 4;
    }
    while ri < m {
        let o = r0 + ri;
        if o == c {
            *pout.add(ri) = 0.0;
        } else {
            let sq = l2_sq_f64_avx2(&x[o * d..(o + 1) * d], xc).max(0.0);
            *pout.add(ri) = if squared { sq } else { sq.sqrt() };
        }
        ri += 1;
    }
}

/// Chunked AVX2+FMA L2/SqL2 column evaluation for `[r0 .. r0 + out.len())`.
pub fn col_l2_chunk_f64(
    x: &[f64],
    xc: &[f64],
    out: &mut [f64],
    r0: usize,
    c: usize,
    d: usize,
    squared: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if d >= 4 && simd_avx2_fma_supported() {
            unsafe { col_l2_chunk_avx2(x, xc, out, r0, c, d, squared) };
            return;
        }
    }
    for (ri, dst) in out.iter_mut().enumerate() {
        let o = r0 + ri;
        if o == c {
            *dst = 0.0;
        } else {
            let sq = l2_sq_f64_scalar(&x[o * d..(o + 1) * d], xc).max(0.0);
            *dst = if squared { sq } else { sq.sqrt() };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn col_cosine_chunk_avx2(
    u: &[f64],
    z_mask: &[bool],
    uc: &[f64],
    zc: bool,
    out: &mut [f64],
    r0: usize,
    c: usize,
    d: usize,
) {
    for (ri, dst) in out.iter_mut().enumerate() {
        let o = r0 + ri;
        *dst = if o == c {
            0.0
        } else if zc || z_mask[o] {
            if zc && z_mask[o] { 0.0 } else { 1.0 }
        } else {
            let dot = dot_f64_avx2(&u[o * d..(o + 1) * d], uc).clamp(-1.0, 1.0);
            (1.0 - dot).clamp(0.0, 2.0)
        };
    }
}

/// Chunked AVX2+FMA cosine column evaluation for `[r0 .. r0 + out.len())`.
pub fn col_cosine_chunk_f64(
    u: &[f64],
    z_mask: &[bool],
    uc: &[f64],
    zc: bool,
    out: &mut [f64],
    r0: usize,
    c: usize,
    d: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if d >= 4 && simd_avx2_fma_supported() {
            unsafe { col_cosine_chunk_avx2(u, z_mask, uc, zc, out, r0, c, d) };
            return;
        }
    }
    for (ri, dst) in out.iter_mut().enumerate() {
        let o = r0 + ri;
        *dst = if o == c {
            0.0
        } else if zc || z_mask[o] {
            if zc && z_mask[o] { 0.0 } else { 1.0 }
        } else {
            let dot = dot_f64_scalar(&u[o * d..(o + 1) * d], uc).clamp(-1.0, 1.0);
            (1.0 - dot).clamp(0.0, 2.0)
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn d1_elkan_l2_chunk_avx2(
    x: &[f64],
    xc: &[f64],
    weights: &[f64],
    skip_cluster: &[bool],
    half_thr: &[f64],
    d1: &mut [f64],
    rho1: &mut [f64],
    labels: &mut [usize],
    r0: usize,
    nxt: usize,
    j: usize,
    d: usize,
    squared: bool,
) -> u64 {
    let mut ev = 0u64;
    let px = x.as_ptr();
    let pc = xc.as_ptr();
    let mut buf_ri = [0usize; 4];
    let mut buf_o = [0usize; 4];
    let mut buf_cnt = 0usize;

    for ri in 0..d1.len() {
        let o = r0 + ri;
        if weights[o] <= 0.0 {
            continue;
        }
        let cur_lbl = labels[ri];
        if skip_cluster[cur_lbl] || rho1[ri] <= half_thr[cur_lbl] {
            continue;
        }
        ev += 1;
        if o == nxt {
            d1[ri] = 0.0;
            rho1[ri] = 0.0;
            labels[ri] = j;
            continue;
        }
        buf_ri[buf_cnt] = ri;
        buf_o[buf_cnt] = o;
        buf_cnt += 1;
        if buf_cnt == 4 {
            let x0 = px.add(buf_o[0] * d);
            let x1 = px.add(buf_o[1] * d);
            let x2 = px.add(buf_o[2] * d);
            let x3 = px.add(buf_o[3] * d);
            let mut a0 = _mm256_setzero_pd();
            let mut a1 = _mm256_setzero_pd();
            let mut a2 = _mm256_setzero_pd();
            let mut a3 = _mm256_setzero_pd();
            let mut u = 0usize;
            while u + 4 <= d {
                let vc = _mm256_loadu_pd(pc.add(u));
                let d0 = _mm256_sub_pd(_mm256_loadu_pd(x0.add(u)), vc);
                let d1v = _mm256_sub_pd(_mm256_loadu_pd(x1.add(u)), vc);
                let d2 = _mm256_sub_pd(_mm256_loadu_pd(x2.add(u)), vc);
                let d3 = _mm256_sub_pd(_mm256_loadu_pd(x3.add(u)), vc);
                a0 = _mm256_fmadd_pd(d0, d0, a0);
                a1 = _mm256_fmadd_pd(d1v, d1v, a1);
                a2 = _mm256_fmadd_pd(d2, d2, a2);
                a3 = _mm256_fmadd_pd(d3, d3, a3);
                u += 4;
            }
            let v = hsum4_m256d(a0, a1, a2, a3);
            let v_clamped = _mm256_max_pd(v, _mm256_setzero_pd());
            let mut sqs = [0.0f64; 4];
            let mut d_ocs = [0.0f64; 4];
            _mm256_storeu_pd(sqs.as_mut_ptr(), v_clamped);
            if u < d {
                while u < d {
                    let vc = *pc.add(u);
                    let d0 = *x0.add(u) - vc;
                    let d1v = *x1.add(u) - vc;
                    let d2 = *x2.add(u) - vc;
                    let d3 = *x3.add(u) - vc;
                    sqs[0] += d0 * d0;
                    sqs[1] += d1v * d1v;
                    sqs[2] += d2 * d2;
                    sqs[3] += d3 * d3;
                    u += 1;
                }
                let v2 = _mm256_max_pd(_mm256_loadu_pd(sqs.as_ptr()), _mm256_setzero_pd());
                _mm256_storeu_pd(d_ocs.as_mut_ptr(), _mm256_sqrt_pd(v2));
                _mm256_storeu_pd(sqs.as_mut_ptr(), v2);
            } else {
                _mm256_storeu_pd(d_ocs.as_mut_ptr(), _mm256_sqrt_pd(v_clamped));
            }
            for bi in 0..4 {
                let r_i = buf_ri[bi];
                if squared {
                    let sq = sqs[bi];
                    if sq < d1[r_i] {
                        d1[r_i] = sq;
                        rho1[r_i] = d_ocs[bi];
                        labels[r_i] = j;
                    }
                } else {
                    let d_oc = d_ocs[bi];
                    if d_oc < d1[r_i] {
                        d1[r_i] = d_oc;
                        rho1[r_i] = d_oc;
                        labels[r_i] = j;
                    }
                }
            }
            buf_cnt = 0;
        }
    }

    for bi in 0..buf_cnt {
        let ri = buf_ri[bi];
        let o = buf_o[bi];
        let sq = l2_sq_f64_avx2(&x[o * d..(o + 1) * d], xc).max(0.0);
        if squared {
            if sq < d1[ri] {
                d1[ri] = sq;
                rho1[ri] = sq.sqrt();
                labels[ri] = j;
            }
        } else {
            let cur_d1 = d1[ri];
            if sq < cur_d1 * cur_d1 {
                let d_oc = sq.sqrt();
                if d_oc < cur_d1 {
                    d1[ri] = d_oc;
                    rho1[ri] = d_oc;
                    labels[ri] = j;
                }
            }
        }
    }
    ev
}

/// Chunked AVX2+FMA Elkan D^p seeding update for Euclidean / SqEuclidean.
#[allow(clippy::too_many_arguments)]
pub fn d1_elkan_l2_chunk_f64(
    x: &[f64],
    xc: &[f64],
    weights: &[f64],
    skip_cluster: &[bool],
    half_thr: &[f64],
    d1: &mut [f64],
    rho1: &mut [f64],
    labels: &mut [usize],
    r0: usize,
    nxt: usize,
    j: usize,
    d: usize,
    squared: bool,
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if d >= 4 && simd_avx2_fma_supported() {
            return unsafe {
                d1_elkan_l2_chunk_avx2(
                    x, xc, weights, skip_cluster, half_thr, d1, rho1, labels, r0, nxt, j, d,
                    squared,
                )
            };
        }
    }
    let mut ev = 0u64;
    for ri in 0..d1.len() {
        let o = r0 + ri;
        if weights[o] <= 0.0 {
            continue;
        }
        let cur_lbl = labels[ri];
        if skip_cluster[cur_lbl] || rho1[ri] <= half_thr[cur_lbl] {
            continue;
        }
        ev += 1;
        if o == nxt {
            d1[ri] = 0.0;
            rho1[ri] = 0.0;
            labels[ri] = j;
            continue;
        }
        let sq = l2_sq_f64_scalar(&x[o * d..(o + 1) * d], xc).max(0.0);
        if squared {
            if sq < d1[ri] {
                d1[ri] = sq;
                rho1[ri] = sq.sqrt();
                labels[ri] = j;
            }
        } else {
            let cur_d1 = d1[ri];
            if sq < cur_d1 * cur_d1 {
                let d_oc = sq.sqrt();
                if d_oc < cur_d1 {
                    d1[ri] = d_oc;
                    rho1[ri] = d_oc;
                    labels[ri] = j;
                }
            }
        }
    }
    ev
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_nt_f64_tile_packed_matches_scalar_tails() {
        for &(m, n_col, d) in &[
            (53usize, 135usize, 1027usize),
            (31, 29, 513),
            (3, 4, 193),
            (17, 19, 128),
        ] {
            let a: Vec<f64> = (0..m * d)
                .map(|idx| ((idx * 17 + 3) % 97) as f64 * 0.01 - 0.5)
                .collect();
            let b: Vec<f64> = (0..n_col * d)
                .map(|idx| ((idx * 31 + 7) % 89) as f64 * 0.01 - 0.45)
                .collect();
            let mut c = vec![123.0f64; m * n_col];
            gemm_nt_f64_tile(&a, &b, &mut c, m, n_col, d);
            for i in 0..m {
                for j in 0..n_col {
                    let expected =
                        dot_f64_scalar(&a[i * d..(i + 1) * d], &b[j * d..(j + 1) * d]);
                    let got = c[i * n_col + j];
                    assert!(
                        (got - expected).abs() <= 1e-10,
                        "mismatch at ({i}, {j}) for m={m}, n={n_col}, d={d}: got={got}, exp={expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn gemm_nt_f32_tile_packed_matches_scalar_tails() {
        for &(m, n_col, d) in &[
            (53usize, 135usize, 1024usize),
            (31, 29, 513),
            (25, 131, 257),
            (17, 19, 128),
            (3, 4, 263),
            (2, 5, 128),
            (5, 3, 256),
            (7, 9, 64),
        ] {
            let a: Vec<f32> = (0..m * d)
                .map(|idx| ((idx * 17 + 3) % 97) as f32 * 0.01 - 0.5)
                .collect();
            let b: Vec<f32> = (0..n_col * d)
                .map(|idx| ((idx * 31 + 7) % 89) as f32 * 0.01 - 0.45)
                .collect();
            let mut c = vec![999.0f32; m * n_col];
            gemm_nt_f32_tile(&a, &b, &mut c, m, n_col, d);
            for i in 0..m {
                for j in 0..n_col {
                    let expected =
                        dot_f32_scalar(&a[i * d..(i + 1) * d], &b[j * d..(j + 1) * d]);
                    let got = c[i * n_col + j];
                    assert!(
                        (got - expected).abs() <= 1e-4,
                        "f32 mismatch at ({i}, {j}) for m={m}, n={n_col}, d={d}: got={got}, exp={expected}"
                    );
                }
            }
        }
    }
}
