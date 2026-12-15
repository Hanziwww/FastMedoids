// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Input validation, assumption-class certification (A1/A2/A3), and exact row deduplication.

use rayon::prelude::*;

use crate::rng::FastRng;
use crate::types::{AssumptionClass, FastMedoidError, MetricKind, RegimeConfig};

/// Validated feature matrix storage (preserving `f32` or `f64` input precision).
#[derive(Debug, Clone)]
pub enum ValidatedFeatures {
    F64 { data: Vec<f64>, n: usize, d: usize },
    F32 { data: Vec<f32>, n: usize, d: usize },
}

impl ValidatedFeatures {
    pub fn n(&self) -> usize {
        match self {
            Self::F64 { n, .. } | Self::F32 { n, .. } => *n,
        }
    }

    pub fn d(&self) -> usize {
        match self {
            Self::F64 { d, .. } | Self::F32 { d, .. } => *d,
        }
    }

    pub fn is_f32(&self) -> bool {
        matches!(self, Self::F32 { .. })
    }

    pub fn to_f64_vec(&self) -> Vec<f64> {
        match self {
            Self::F64 { data, .. } => data.clone(),
            Self::F32 { data, .. } => data.iter().map(|&v| v as f64).collect(),
        }
    }

    pub fn into_f64_vec(self) -> Vec<f64> {
        match self {
            Self::F64 { data, .. } => data,
            Self::F32 { data, .. } => data.iter().map(|&v| v as f64).collect(),
        }
    }
}

/// Deduplicated weighted unique feature dataset preserving first-appearance indices.
#[derive(Debug, Clone)]
pub struct DedupData {
    pub features: ValidatedFeatures,
    pub w_unique: Vec<f64>,
    pub first_idx: Vec<usize>,
    pub inverse: Vec<usize>,
    pub u: usize,
}

/// Validate `1 <= k <= n`.
pub fn validate_k(k: usize, n: usize) -> Result<usize, FastMedoidError> {
    if k == 0 || k > n {
        return Err(FastMedoidError::InvalidParameter(format!(
            "k must satisfy 1 <= k <= n ({n}), got k={k}"
        )));
    }
    Ok(k)
}

/// Validate strictly positive finite `epsilon`.
pub fn validate_epsilon(epsilon: f64) -> Result<f64, FastMedoidError> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "epsilon must be strictly positive and finite, got {epsilon}"
        )));
    }
    Ok(epsilon)
}

/// Validate `RegimeConfig` scalar invariants.
pub fn validate_regime_config(cfg: &RegimeConfig) -> Result<(), FastMedoidError> {
    if cfg.batch_size == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "batch_size must be >= 1".to_string(),
        ));
    }
    if cfg.max_iter == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "max_iter must be >= 1".to_string(),
        ));
    }
    if !cfg.tol.is_finite() || cfg.tol < 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "tol must be finite and >= 0, got {}",
            cfg.tol
        )));
    }
    if !cfg.ram_fraction.is_finite() || cfg.ram_fraction <= 0.0 || cfg.ram_fraction > 1.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "ram_fraction must be in (0, 1], got {}",
            cfg.ram_fraction
        )));
    }
    if !cfg.coreset_delta.is_finite() || cfg.coreset_delta <= 0.0 || cfg.coreset_delta >= 1.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "coreset_delta must satisfy 0 < coreset_delta < 1, got {}",
            cfg.coreset_delta
        )));
    }
    if !cfg.bandit_delta.is_finite() || cfg.bandit_delta <= 0.0 || cfg.bandit_delta >= 1.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "bandit_delta must satisfy 0 < bandit_delta < 1, got {}",
            cfg.bandit_delta
        )));
    }
    if !cfg.eb_tol.is_finite() || cfg.eb_tol < 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "eb_tol must be finite and >= 0, got {}",
            cfg.eb_tol
        )));
    }
    if cfg.coreset_cap == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "coreset_cap must be >= 1".to_string(),
        ));
    }
    if cfg.bandit_top_q == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "bandit_top_q must be >= 1".to_string(),
        ));
    }
    if cfg.dual_bridge_max_m == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "dual_bridge_max_m must be >= 1".to_string(),
        ));
    }
    if cfg.dual_bridge_max_iter == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "dual_bridge_max_iter must be >= 1".to_string(),
        ));
    }
    Ok(())
}

/// Validate 2D non-empty finite `f64` feature slice.
pub fn validate_features_f64(data: &[f64], n: usize, d: usize) -> Result<(), FastMedoidError> {
    if n == 0 || d == 0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "X must be non-empty, got shape ({n}, {d})"
        )));
    }
    let expected = n.checked_mul(d).ok_or_else(|| {
        FastMedoidError::InvalidParameter("X dimensions overflow usize".to_string())
    })?;
    if data.len() != expected {
        return Err(FastMedoidError::InvalidParameter(format!(
            "X slice length {} does not match shape ({n}, {d})",
            data.len()
        )));
    }
    if data.iter().any(|&v| !v.is_finite()) {
        return Err(FastMedoidError::InvalidParameter(
            "X contains NaN or Inf values".to_string(),
        ));
    }
    Ok(())
}

/// Validate 2D non-empty finite `f32` feature slice.
pub fn validate_features_f32(data: &[f32], n: usize, d: usize) -> Result<(), FastMedoidError> {
    if n == 0 || d == 0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "X must be non-empty, got shape ({n}, {d})"
        )));
    }
    let expected = n.checked_mul(d).ok_or_else(|| {
        FastMedoidError::InvalidParameter("X dimensions overflow usize".to_string())
    })?;
    if data.len() != expected {
        return Err(FastMedoidError::InvalidParameter(format!(
            "X slice length {} does not match shape ({n}, {d})",
            data.len()
        )));
    }
    if data.iter().any(|&v| !v.is_finite()) {
        return Err(FastMedoidError::InvalidParameter(
            "X contains NaN or Inf values".to_string(),
        ));
    }
    Ok(())
}

/// Validate square, non-empty, finite, non-negative precomputed matrix `D`,
/// clamping `[-1e-12, 0.0)` to `0.0`.
pub fn validate_dissimilarity_matrix(
    data: &[f64],
    n: usize,
) -> Result<Vec<f64>, FastMedoidError> {
    if n == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "Precomputed D must be non-empty".to_string(),
        ));
    }
    let expected = n.checked_mul(n).ok_or_else(|| {
        FastMedoidError::InvalidParameter("D dimensions overflow usize".to_string())
    })?;
    if data.len() != expected {
        return Err(FastMedoidError::InvalidParameter(format!(
            "Precomputed D length {} does not match square shape ({n}, {n})",
            data.len()
        )));
    }
    let mut out = Vec::with_capacity(expected);
    for &v in data {
        if !v.is_finite() {
            return Err(FastMedoidError::InvalidParameter(
                "Precomputed D contains NaN or Inf values".to_string(),
            ));
        }
        if v < -1e-12 {
            return Err(FastMedoidError::InvalidParameter(
                "Precomputed D contains negative entries".to_string(),
            ));
        }
        out.push(if v < 0.0 { 0.0 } else { v });
    }
    Ok(out)
}

/// Validate square, non-empty, finite, non-negative precomputed matrix `D` in-place,
/// clamping `[-1e-12, 0.0)` to `0.0`.
pub fn validate_dissimilarity_matrix_in_place(
    data: &mut [f64],
    n: usize,
) -> Result<(), FastMedoidError> {
    if n == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "Precomputed D must be non-empty".to_string(),
        ));
    }
    let expected = n.checked_mul(n).ok_or_else(|| {
        FastMedoidError::InvalidParameter("D dimensions overflow usize".to_string())
    })?;
    if data.len() != expected {
        return Err(FastMedoidError::InvalidParameter(format!(
            "Precomputed D length {} does not match square shape ({n}, {n})",
            data.len()
        )));
    }
    for v in data.iter_mut() {
        if !v.is_finite() {
            return Err(FastMedoidError::InvalidParameter(
                "Precomputed D contains NaN or Inf values".to_string(),
            ));
        }
        if *v < -1e-12 {
            return Err(FastMedoidError::InvalidParameter(
                "Precomputed D contains negative entries".to_string(),
            ));
        }
        if *v < 0.0 {
            *v = 0.0;
        }
    }
    Ok(())
}

/// Validate optional sample weights of length `n`, returning a contiguous `f64` vector.
pub fn validate_weights(
    weights: Option<&[f64]>,
    n: usize,
) -> Result<Vec<f64>, FastMedoidError> {
    match weights {
        None => Ok(vec![1.0; n]),
        Some(w) => {
            if w.len() != n {
                return Err(FastMedoidError::InvalidParameter(format!(
                    "sample_weight must have shape ({n},), got ({},)",
                    w.len()
                )));
            }
            let mut sum = 0.0;
            for &v in w {
                if !v.is_finite() {
                    return Err(FastMedoidError::InvalidParameter(
                        "sample_weight contains NaN or Inf values".to_string(),
                    ));
                }
                if v < 0.0 {
                    return Err(FastMedoidError::InvalidParameter(
                        "sample_weight must be non-negative".to_string(),
                    ));
                }
                sum += v;
            }
            if sum <= 0.0 || !sum.is_finite() {
                return Err(FastMedoidError::InvalidParameter(
                    "sample_weight sum must be strictly positive".to_string(),
                ));
            }
            Ok(w.to_vec())
        }
    }
}

/// Validate `is_metric` certification and resolve `(certified, AssumptionClass)`.
///
/// Mirrors `fast_kmedoids.metrics.validate_metric_certification`:
/// - `SqEuclidean` and `Cosine` reject `is_metric = Some(true)` (A2, not A1).
/// - `Precomputed` with `is_metric = Some(true)` checks symmetry (`atol=1e-7, rtol=1e-6`),
///   zero diagonal (`<= 1e-7`), and triangle inequality (`n <= 40` exact, else 512 triples `seed=0`).
/// - `is_metric = Some(false)` or uncertified `Precomputed` resolves to `AssumptionClass::A3`.
pub fn validate_metric_certification(
    metric: MetricKind,
    is_metric: Option<bool>,
    d_mat: Option<&[f64]>,
    n: usize,
    spot_check: bool,
) -> Result<(bool, AssumptionClass), FastMedoidError> {
    match is_metric {
        None => {
            if metric.is_strict_metric() {
                Ok((true, AssumptionClass::A1))
            } else if matches!(metric, MetricKind::SqEuclidean | MetricKind::Cosine) {
                Ok((false, AssumptionClass::A2))
            } else {
                Ok((false, AssumptionClass::A3))
            }
        }
        Some(false) => Ok((false, AssumptionClass::A3)),
        Some(true) => {
            if matches!(metric, MetricKind::SqEuclidean | MetricKind::Cosine) {
                return Err(FastMedoidError::InvalidParameter(format!(
                    "Metric '{}' violates the triangle inequality and cannot be certified with is_metric=True",
                    metric.as_str()
                )));
            }
            if metric == MetricKind::Precomputed && spot_check {
                if let Some(d) = d_mat {
                    if d.len() != n * n {
                        return Err(FastMedoidError::InvalidParameter(
                            "Precomputed D dimension mismatch during certification".to_string(),
                        ));
                    }
                    // Symmetry & zero diagonal
                    for i in 0..n {
                        if d[i * n + i].abs() > 1e-7 {
                            return Err(FastMedoidError::InvalidParameter(
                                "Precomputed D with is_metric=True must have zero diagonal"
                                    .to_string(),
                            ));
                        }
                        for j in (i + 1)..n {
                            let a = d[i * n + j];
                            let b = d[j * n + i];
                            if (a - b).abs() > 1e-7 + 1e-6 * b.abs()
                                || (b - a).abs() > 1e-7 + 1e-6 * a.abs()
                            {
                                return Err(FastMedoidError::InvalidParameter(
                                    "Precomputed D with is_metric=True must be symmetric"
                                        .to_string(),
                                ));
                            }
                        }
                    }
                    if n >= 3 {
                        if n <= 40 {
                            for x in 0..n {
                                for y in 0..n {
                                    let d_xy = d[x * n + y];
                                    for z in 0..n {
                                        let d_xz = d[x * n + z];
                                        let d_yz = d[y * n + z];
                                        let tol = 1e-6 * d_xz.max(1.0);
                                        if d_xz > d_xy + d_yz + tol {
                                            return Err(FastMedoidError::InvalidParameter(
                                                "Precomputed D violates the triangle inequality"
                                                    .to_string(),
                                            ));
                                        }
                                    }
                                }
                            }
                        } else {
                            let mut rng = FastRng::from_seed(0);
                            for _ in 0..512 {
                                let x = rng.gen_range(n);
                                let y = rng.gen_range(n);
                                let z = rng.gen_range(n);
                                let d_xz = d[x * n + z];
                                let d_xy = d[x * n + y];
                                let d_yz = d[y * n + z];
                                let tol = 1e-6 * d_xz.max(1.0);
                                if d_xz > d_xy + d_yz + tol {
                                    return Err(FastMedoidError::InvalidParameter(
                                        "Precomputed D violates the triangle inequality"
                                            .to_string(),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            Ok((true, AssumptionClass::A1))
        }
    }
}

#[inline]
fn hash_f64_row(row: &[f64]) -> (u64, bool) {
    const NEG_ZERO: u64 = 0x8000_0000_0000_0000;
    const P0: u64 = 0x9E37_79B9_7F4A_7C15;
    const P1: u64 = 0xBF58_476D_1CE4_E5B9;
    let mut h0: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h1: u64 = 0x517c_c1b7_2722_0a95;
    let mut has_neg_zero = false;
    let len = row.len();
    let mut i = 0usize;
    while i + 2 <= len {
        let b0 = row[i].to_bits();
        let b1 = row[i + 1].to_bits();
        if b0 == NEG_ZERO || b1 == NEG_ZERO {
            has_neg_zero = true;
        }
        let k0 = if b0 == NEG_ZERO { 0 } else { b0 };
        let k1 = if b1 == NEG_ZERO { 0 } else { b1 };
        h0 = (h0 ^ k0).wrapping_mul(P0);
        h1 = (h1 ^ k1).wrapping_mul(P1);
        i += 2;
    }
    if i < len {
        let b0 = row[i].to_bits();
        if b0 == NEG_ZERO {
            has_neg_zero = true;
        }
        let k0 = if b0 == NEG_ZERO { 0 } else { b0 };
        h0 = (h0 ^ k0).wrapping_mul(P0);
    }
    (h0 ^ h1.rotate_left(31), has_neg_zero)
}

#[inline]
fn hash_f32_row(row: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in row {
        let bits = if v == 0.0 { 0u32 } else { v.to_bits() } as u64;
        h ^= bits;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

#[inline]
fn eq_f64_row(a: &[f64], b: &[f64]) -> bool {
    a.iter().zip(b.iter()).all(|(&x, &y)| x == y)
}

#[inline]
fn eq_f32_row(a: &[f32], b: &[f32]) -> bool {
    a.iter().zip(b.iter()).all(|(&x, &y)| x == y)
}

/// Collapse exact duplicate feature rows preserving first-appearance index order.
/// Normalizes `-0.0 -> +0.0` so signed zeros are treated identically.
pub fn deduplicate_weighted_rows_f64(data: &[f64], n: usize, d: usize, weights: &[f64]) -> DedupData {
    let cap = (n.saturating_mul(2)).max(16).next_power_of_two();
    let mask = cap - 1;
    let mut table = vec![u32::MAX; cap];
    let mut u_hashes: Vec<u64> = Vec::with_capacity(n);
    let mut first_idx: Vec<usize> = Vec::with_capacity(n);
    let mut inverse: Vec<usize> = vec![0; n];
    let mut w_unique: Vec<f64> = Vec::with_capacity(n);
    let mut x_unique: Vec<f64> = Vec::with_capacity(n * d);

    let hashes: Vec<(u64, bool)> = if n >= 4096 && d >= 4 {
        data.par_chunks(d).map(hash_f64_row).collect()
    } else {
        Vec::new()
    };

    for o in 0..n {
        let row = &data[o * d..(o + 1) * d];
        let (h, has_neg_zero) = if !hashes.is_empty() {
            hashes[o]
        } else {
            hash_f64_row(row)
        };
        let mut slot = (h as usize) & mask;
        let mut found_u = None;
        loop {
            let entry = table[slot];
            if entry == u32::MAX {
                break;
            }
            let u_id = entry as usize;
            if u_hashes[u_id] == h && eq_f64_row(row, &x_unique[u_id * d..(u_id + 1) * d]) {
                found_u = Some(u_id);
                break;
            }
            slot = (slot + 1) & mask;
        }
        match found_u {
            Some(u_id) => {
                inverse[o] = u_id;
                w_unique[u_id] += weights[o];
            }
            None => {
                let u_id = first_idx.len();
                first_idx.push(o);
                u_hashes.push(h);
                w_unique.push(weights[o]);
                let start = x_unique.len();
                x_unique.extend_from_slice(row);
                if has_neg_zero {
                    for v in &mut x_unique[start..] {
                        if *v == 0.0 {
                            *v = 0.0;
                        }
                    }
                }
                inverse[o] = u_id;
                table[slot] = u_id as u32;
            }
        }
    }

    let u = first_idx.len();
    DedupData {
        features: ValidatedFeatures::F64 {
            data: x_unique,
            n: u,
            d,
        },
        w_unique,
        first_idx,
        inverse,
        u,
    }
}

/// Collapse exact duplicate `f32` feature rows preserving first-appearance index order.
pub fn deduplicate_weighted_rows_f32(data: &[f32], n: usize, d: usize, weights: &[f64]) -> DedupData {
    let cap = (n.saturating_mul(2)).max(16).next_power_of_two();
    let mask = cap - 1;
    let mut table = vec![u32::MAX; cap];
    let mut u_hashes: Vec<u64> = Vec::with_capacity(n);
    let mut first_idx: Vec<usize> = Vec::with_capacity(n);
    let mut inverse: Vec<usize> = vec![0; n];
    let mut w_unique: Vec<f64> = Vec::with_capacity(n);
    let mut x_unique: Vec<f32> = Vec::with_capacity(n * d);

    for o in 0..n {
        let row = &data[o * d..(o + 1) * d];
        let h = hash_f32_row(row);
        let mut slot = (h as usize) & mask;
        let mut found_u = None;
        loop {
            let entry = table[slot];
            if entry == u32::MAX {
                break;
            }
            let u_id = entry as usize;
            if u_hashes[u_id] == h && eq_f32_row(row, &x_unique[u_id * d..(u_id + 1) * d]) {
                found_u = Some(u_id);
                break;
            }
            slot = (slot + 1) & mask;
        }
        match found_u {
            Some(u_id) => {
                inverse[o] = u_id;
                w_unique[u_id] += weights[o];
            }
            None => {
                let u_id = first_idx.len();
                first_idx.push(o);
                u_hashes.push(h);
                w_unique.push(weights[o]);
                let start = x_unique.len();
                x_unique.extend_from_slice(row);
                for v in &mut x_unique[start..] {
                    if *v == 0.0 {
                        *v = 0.0;
                    }
                }
                inverse[o] = u_id;
                table[slot] = u_id as u32;
            }
        }
    }

    let u = first_idx.len();
    DedupData {
        features: ValidatedFeatures::F32 {
            data: x_unique,
            n: u,
            d,
        },
        w_unique,
        first_idx,
        inverse,
        u,
    }
}

/// In-place variant of `deduplicate_weighted_rows_f64` consuming an owned `Vec<f64>`.
/// Performs zero row copies when `u == n` and compacts unique rows in-place when `u < n`.
pub fn deduplicate_weighted_rows_f64_owned(
    mut data: Vec<f64>,
    n: usize,
    d: usize,
    weights: &[f64],
) -> DedupData {
    let cap = (n.saturating_mul(2)).max(16).next_power_of_two();
    let mask = cap - 1;
    let mut table = vec![u32::MAX; cap];
    let mut u_hashes: Vec<u64> = Vec::with_capacity(n);
    let mut first_idx: Vec<usize> = Vec::with_capacity(n);
    let mut inverse: Vec<usize> = vec![0; n];
    let mut w_unique: Vec<f64> = Vec::with_capacity(n);

    let hashes: Vec<(u64, bool)> = if n >= 4096 && d >= 4 {
        data.par_chunks(d).map(hash_f64_row).collect()
    } else {
        Vec::new()
    };

    for o in 0..n {
        let (h, has_neg_zero) = if !hashes.is_empty() {
            hashes[o]
        } else {
            hash_f64_row(&data[o * d..(o + 1) * d])
        };
        let mut slot = (h as usize) & mask;
        let mut found_u = None;
        {
            let row = &data[o * d..(o + 1) * d];
            loop {
                let entry = table[slot];
                if entry == u32::MAX {
                    break;
                }
                let u_id = entry as usize;
                if u_hashes[u_id] == h && eq_f64_row(row, &data[u_id * d..(u_id + 1) * d]) {
                    found_u = Some(u_id);
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        match found_u {
            Some(u_id) => {
                inverse[o] = u_id;
                w_unique[u_id] += weights[o];
            }
            None => {
                let u_id = first_idx.len();
                first_idx.push(o);
                u_hashes.push(h);
                w_unique.push(weights[o]);
                if u_id < o {
                    data.copy_within(o * d..(o + 1) * d, u_id * d);
                }
                if has_neg_zero {
                    for v in &mut data[u_id * d..(u_id + 1) * d] {
                        if *v == 0.0 {
                            *v = 0.0;
                        }
                    }
                }
                inverse[o] = u_id;
                table[slot] = u_id as u32;
            }
        }
    }

    let u = first_idx.len();
    data.truncate(u * d);
    if u.saturating_mul(2) <= n {
        data.shrink_to_fit();
    }
    DedupData {
        features: ValidatedFeatures::F64 { data, n: u, d },
        w_unique,
        first_idx,
        inverse,
        u,
    }
}

/// In-place variant of `deduplicate_weighted_rows_f32` consuming an owned `Vec<f32>`.
pub fn deduplicate_weighted_rows_f32_owned(
    mut data: Vec<f32>,
    n: usize,
    d: usize,
    weights: &[f64],
) -> DedupData {
    let cap = (n.saturating_mul(2)).max(16).next_power_of_two();
    let mask = cap - 1;
    let mut table = vec![u32::MAX; cap];
    let mut u_hashes: Vec<u64> = Vec::with_capacity(n);
    let mut first_idx: Vec<usize> = Vec::with_capacity(n);
    let mut inverse: Vec<usize> = vec![0; n];
    let mut w_unique: Vec<f64> = Vec::with_capacity(n);

    for o in 0..n {
        let h = hash_f32_row(&data[o * d..(o + 1) * d]);
        let mut slot = (h as usize) & mask;
        let mut found_u = None;
        {
            let row = &data[o * d..(o + 1) * d];
            loop {
                let entry = table[slot];
                if entry == u32::MAX {
                    break;
                }
                let u_id = entry as usize;
                if u_hashes[u_id] == h && eq_f32_row(row, &data[u_id * d..(u_id + 1) * d]) {
                    found_u = Some(u_id);
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        match found_u {
            Some(u_id) => {
                inverse[o] = u_id;
                w_unique[u_id] += weights[o];
            }
            None => {
                let u_id = first_idx.len();
                first_idx.push(o);
                u_hashes.push(h);
                w_unique.push(weights[o]);
                if u_id < o {
                    data.copy_within(o * d..(o + 1) * d, u_id * d);
                }
                for v in &mut data[u_id * d..(u_id + 1) * d] {
                    if *v == 0.0 {
                        *v = 0.0;
                    }
                }
                inverse[o] = u_id;
                table[slot] = u_id as u32;
            }
        }
    }

    let u = first_idx.len();
    data.truncate(u * d);
    if u.saturating_mul(2) <= n {
        data.shrink_to_fit();
    }
    DedupData {
        features: ValidatedFeatures::F32 { data, n: u, d },
        w_unique,
        first_idx,
        inverse,
        u,
    }
}

#[cfg(test)]
mod rc1_rc6_tests {
    use super::*;

    #[test]
    fn rc1_validate_regime_config_boundaries() {
        let ok = RegimeConfig::default();
        assert!(validate_regime_config(&ok).is_ok());

        let mut allow_zero = RegimeConfig::default();
        allow_zero.bandit_max_iters = 0;
        allow_zero.eb_tol = 0.0;
        assert!(validate_regime_config(&allow_zero).is_ok());

        let mut bad_coreset_one = RegimeConfig::default();
        bad_coreset_one.coreset_delta = 1.0;
        assert!(validate_regime_config(&bad_coreset_one).is_err());

        let mut bad_bandit_zero = RegimeConfig::default();
        bad_bandit_zero.bandit_delta = 0.0;
        assert!(validate_regime_config(&bad_bandit_zero).is_err());

        let mut bad_eb = RegimeConfig::default();
        bad_eb.eb_tol = -1e-6;
        assert!(validate_regime_config(&bad_eb).is_err());

        let mut bad_cap = RegimeConfig::default();
        bad_cap.coreset_cap = 0;
        assert!(validate_regime_config(&bad_cap).is_err());

        let mut bad_top_q = RegimeConfig::default();
        bad_top_q.bandit_top_q = 0;
        assert!(validate_regime_config(&bad_top_q).is_err());

        let mut bad_db_m = RegimeConfig::default();
        bad_db_m.dual_bridge_max_m = 0;
        assert!(validate_regime_config(&bad_db_m).is_err());

        let mut bad_db_it = RegimeConfig::default();
        bad_db_it.dual_bridge_max_iter = 0;
        assert!(validate_regime_config(&bad_db_it).is_err());
    }

    #[test]
    fn rc6_deduplicate_weighted_rows_f64_owned_matches_borrowed() {
        let x = vec![
            1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 1.0, 2.0,
        ];
        let w = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = deduplicate_weighted_rows_f64(&x, 6, 2, &w);
        let o = deduplicate_weighted_rows_f64_owned(x, 6, 2, &w);
        assert_eq!(b.u, o.u);
        assert_eq!(b.w_unique, o.w_unique);
        assert_eq!(b.first_idx, o.first_idx);
        assert_eq!(b.inverse, o.inverse);
        assert_eq!(b.features.into_f64_vec(), o.features.into_f64_vec());
    }
}
