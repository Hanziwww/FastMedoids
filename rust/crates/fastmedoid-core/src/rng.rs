// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Deterministic `SplitMix64` + `Xoshiro256++` PRNG with zero external dependencies.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::time::{SystemTime, UNIX_EPOCH};

/// Fast deterministic 64-bit PRNG (`Xoshiro256++` seeded via `SplitMix64`).
#[derive(Debug, Clone)]
pub struct FastRng {
    s: [u64; 4],
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl FastRng {
    /// Construct a deterministic PRNG from an explicit 64-bit seed.
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut s = [0u64; 4];
        for slot in &mut s {
            *slot = splitmix64(&mut sm);
        }
        if s == [0, 0, 0, 0] {
            s[0] = 0xBF58_476D_1CE4_E5B9;
        }
        Self { s }
    }

    /// Construct a PRNG from an optional seed, using OS/process entropy when `None`.
    pub fn from_optional_seed(seed: Option<u64>) -> Self {
        match seed {
            Some(v) => Self::from_seed(v),
            None => {
                let mut h = RandomState::new().build_hasher();
                let nanos = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0xDEAD_BEEF_CAFE_BABEu64);
                h.write_u64(nanos);
                Self::from_seed(h.finish())
            }
        }
    }

    /// Generate next uniform `u64` via `Xoshiro256++`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Generate uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // Upper 53 bits scaled by 2^-53
        let mant = self.next_u64() >> 11;
        (mant as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Generate unbiased integer in `[0, upper)`.
    #[inline]
    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        let u = upper as u64;
        let zone = u64::MAX - (u64::MAX % u);
        loop {
            let r = self.next_u64();
            if r < zone {
                return (r % u) as usize;
            }
        }
    }

    /// Fisher-Yates shuffle of `slice`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }

    /// Sample one index from `[0, weights.len())` proportional to non-negative `weights`.
    /// Falls back to the first positive-weight index or `0` if rounding reaches the end.
    pub fn weighted_choice(&mut self, weights: &[f64]) -> usize {
        let n = weights.len();
        if n <= 1 {
            return 0;
        }
        let mut total = 0.0;
        for &w in weights {
            if w > 0.0 && w.is_finite() {
                total += w;
            }
        }
        self.weighted_choice_with_total(weights, total)
    }

    /// Sample one index proportional to `weights` using an already-computed `total` sum.
    #[inline]
    pub fn weighted_choice_with_total(&mut self, weights: &[f64], total: f64) -> usize {
        let n = weights.len();
        if n <= 1 {
            return 0;
        }
        if total <= 0.0 || !total.is_finite() {
            return self.gen_range(n);
        }
        let target = self.next_f64() * total;
        let mut acc = 0.0;
        let mut last_pos = 0usize;
        for (i, &w) in weights.iter().enumerate() {
            if w > 0.0 && w.is_finite() {
                last_pos = i;
                acc += w;
                if acc > target {
                    return i;
                }
            }
        }
        last_pos
    }

    /// Block-accelerated O(n / block_sz + block_sz) weighted choice matching `weighted_choice_with_total`.
    pub fn weighted_choice_blocked(
        &mut self,
        weights: &[f64],
        block_sums: &[f64],
        block_sz: usize,
        total: f64,
    ) -> usize {
        let n = weights.len();
        if !(total > 0.0) || !total.is_finite() {
            return self.gen_range(n);
        }
        let target = self.next_f64() * total;
        let mut acc = 0.0;
        let mut last_pos_blk = None;
        for (bi, &bs) in block_sums.iter().enumerate() {
            if bs > 0.0 && bs.is_finite() {
                last_pos_blk = Some(bi);
                if acc + bs > target {
                    let s = bi * block_sz;
                    let e = (s + block_sz).min(n);
                    let mut last_pos = s;
                    for (off, &w) in weights[s..e].iter().enumerate() {
                        if w > 0.0 && w.is_finite() {
                            last_pos = s + off;
                            acc += w;
                            if acc > target {
                                return last_pos;
                            }
                        }
                    }
                    return last_pos;
                }
                acc += bs;
            }
        }
        if let Some(bi) = last_pos_blk {
            let s = bi * block_sz;
            let e = (s + block_sz).min(n);
            for (off, &w) in weights[s..e].iter().enumerate().rev() {
                if w > 0.0 && w.is_finite() {
                    return s + off;
                }
            }
        }
        self.gen_range(n)
    }

    /// Sample `size` distinct items from `items` without replacement using `weights`.
    /// Uses reservoir Efraimidis-Spirakis key `u^(1/w)` (or uniform shuffle when weights are equal/zero).
    pub fn weighted_sample_without_replacement(
        &mut self,
        items: &[usize],
        weights: &[f64],
        size: usize,
    ) -> Vec<usize> {
        let m = items.len();
        if size >= m {
            return items.to_vec();
        }
        let mut pos_count = 0usize;
        for &idx in items {
            if weights[idx] > 0.0 {
                pos_count += 1;
            }
        }
        if pos_count < size {
            // Match Python fallback: uniform without replacement
            let mut copy = items.to_vec();
            for i in 0..size {
                let j = i + self.gen_range(m - i);
                copy.swap(i, j);
            }
            copy.truncate(size);
            copy.sort_unstable();
            return copy;
        }
        // Efraimidis-Spirakis weighted reservoir sampling (largest u^(1/w) => smallest -ln(u)/w)
        let mut keys: Vec<(f64, usize)> = Vec::with_capacity(m);
        for &idx in items {
            let w = weights[idx];
            let key = if w > 0.0 {
                let u = self.next_f64().max(f64::MIN_POSITIVE);
                -u.ln() / w
            } else {
                f64::INFINITY
            };
            keys.push((key, idx));
        }
        keys.select_nth_unstable_by(size - 1, |a, b| a.0.total_cmp(&b.0));
        let mut chosen: Vec<usize> = keys[..size].iter().map(|p| p.1).collect();
        chosen.sort_unstable();
        chosen
    }
}

/// Default block size for `WeightedPrefixSampler` matching `coreset`/`bandit` block sampling.
pub const PROB_BLK: usize = 128;

/// $O(\log(n / \text{PROB\_BLK}) + \text{PROB\_BLK})$ prefix-sum binary-search weighted sampler
/// with bit-exact parity to `FastRng::weighted_choice_blocked`.
#[derive(Debug, Clone)]
pub struct WeightedPrefixSampler {
    pub block_sz: usize,
    pub block_prefix: Vec<f64>,
    pub total: f64,
    pub n: usize,
    last_pos_blk: Option<usize>,
}

impl WeightedPrefixSampler {
    /// Build prefix sums over `weights` using the default `PROB_BLK = 128` block size.
    pub fn new(weights: &[f64]) -> Self {
        Self::with_block_size(weights, PROB_BLK)
    }

    /// Build prefix sums over `weights` using an explicit block size `block_sz`.
    pub fn with_block_size(weights: &[f64], block_sz: usize) -> Self {
        let n = weights.len();
        let bsz = block_sz.max(1);
        let n_blks = if n == 0 { 0 } else { (n + bsz - 1) / bsz };
        let mut block_prefix = Vec::with_capacity(n_blks);
        let mut acc = 0.0f64;
        let mut last_pos_blk = None;
        for (bi, chunk) in weights.chunks(bsz).enumerate() {
            let mut bs = 0.0f64;
            for &w in chunk {
                if w > 0.0 && w.is_finite() {
                    bs += w;
                }
            }
            if bs > 0.0 && bs.is_finite() {
                acc += bs;
                last_pos_blk = Some(bi);
            }
            block_prefix.push(acc);
        }
        Self {
            block_sz: bsz,
            block_prefix,
            total: acc,
            n,
            last_pos_blk,
        }
    }

    /// Build from precomputed `block_sums` (exact drop-in companion to `weighted_choice_blocked`).
    pub fn from_block_sums(block_sums: &[f64], block_sz: usize, n: usize) -> Self {
        let bsz = block_sz.max(1);
        let mut block_prefix = Vec::with_capacity(block_sums.len());
        let mut acc = 0.0f64;
        let mut last_pos_blk = None;
        for (bi, &bs) in block_sums.iter().enumerate() {
            if bs > 0.0 && bs.is_finite() {
                acc += bs;
                last_pos_blk = Some(bi);
            }
            block_prefix.push(acc);
        }
        Self {
            block_sz: bsz,
            block_prefix,
            total: acc,
            n,
            last_pos_blk,
        }
    }

    /// Sample one index in `0..n` proportional to `weights` in $O(\log(n/\text{block\_sz}) + \text{block\_sz})$.
    #[inline]
    pub fn sample(&self, weights: &[f64], rng: &mut FastRng) -> usize {
        let n = weights.len();
        if n <= 1 {
            return 0;
        }
        if !(self.total > 0.0) || !self.total.is_finite() || self.block_prefix.is_empty() {
            return rng.gen_range(n);
        }
        let target = rng.next_f64() * self.total;
        let bi = self.block_prefix.partition_point(|&ps| ps <= target);
        if bi < self.block_prefix.len() {
            let mut acc = if bi == 0 {
                0.0
            } else {
                self.block_prefix[bi - 1]
            };
            let s = bi * self.block_sz;
            let e = (s + self.block_sz).min(n);
            let mut last_pos = s;
            for (off, &w) in weights[s..e].iter().enumerate() {
                if w > 0.0 && w.is_finite() {
                    last_pos = s + off;
                    acc += w;
                    if acc > target {
                        return last_pos;
                    }
                }
            }
            return last_pos;
        }
        if let Some(lbi) = self.last_pos_blk {
            let s = lbi * self.block_sz;
            let e = (s + self.block_sz).min(n);
            for (off, &w) in weights[s..e].iter().enumerate().rev() {
                if w > 0.0 && w.is_finite() {
                    return s + off;
                }
            }
        }
        rng.gen_range(n)
    }
}

/// Vose's alias table for $O(n)$ construction and $O(1)$ categorical sampling.
#[derive(Debug, Clone)]
pub struct WeightedAliasTable {
    n: usize,
    prob: Vec<f64>,
    alias: Vec<usize>,
}

impl WeightedAliasTable {
    /// Construct Vose's alias table in $O(n)$ time from non-negative `weights`.
    pub fn from_weights(weights: &[f64]) -> Self {
        let n = weights.len();
        if n <= 1 {
            return Self {
                n,
                prob: vec![1.0; n],
                alias: (0..n).collect(),
            };
        }
        let mut total = 0.0f64;
        for &w in weights {
            if w > 0.0 && w.is_finite() {
                total += w;
            }
        }
        if !(total > 0.0) || !total.is_finite() {
            return Self {
                n,
                prob: vec![1.0; n],
                alias: (0..n).collect(),
            };
        }

        let scale = (n as f64) / total;
        let mut scaled = vec![0.0f64; n];
        let mut small = Vec::with_capacity(n);
        let mut large = Vec::with_capacity(n);
        for (i, &w) in weights.iter().enumerate() {
            let p = if w > 0.0 && w.is_finite() {
                w * scale
            } else {
                0.0
            };
            scaled[i] = p;
            if p < 1.0 {
                small.push(i);
            } else {
                large.push(i);
            }
        }

        let mut prob = vec![1.0f64; n];
        let mut alias: Vec<usize> = (0..n).collect();
        while let (Some(l), Some(g)) = (small.pop(), large.pop()) {
            prob[l] = scaled[l];
            alias[l] = g;
            scaled[g] = (scaled[g] + scaled[l]) - 1.0;
            if scaled[g] < 1.0 {
                small.push(g);
            } else {
                large.push(g);
            }
        }
        for g in large {
            prob[g] = 1.0;
            alias[g] = g;
        }
        for l in small {
            prob[l] = 1.0;
            alias[l] = l;
        }

        Self { n, prob, alias }
    }

    /// Sample one index in `0..n` in $O(1)$ time.
    #[inline]
    pub fn sample(&self, rng: &mut FastRng) -> usize {
        if self.n <= 1 {
            return 0;
        }
        let i = rng.gen_range(self.n);
        let coin = rng.next_f64();
        if coin < self.prob[i] {
            i
        } else {
            self.alias[i]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_sampler_matches_weighted_choice_blocked_bit_exact() {
        let n = 10_000usize;
        let mut rng_w = FastRng::from_seed(77);
        let mut weights = vec![0.0f64; n];
        for (i, w) in weights.iter_mut().enumerate() {
            if i % 7 != 0 {
                *w = (rng_w.next_f64() * 100.0).powi(2);
            }
        }
        // Leave an entire zero block in the middle
        for w in &mut weights[256..512] {
            *w = 0.0;
        }

        let mut block_sums = Vec::with_capacity((n + PROB_BLK - 1) / PROB_BLK);
        let mut total = 0.0f64;
        for chunk in weights.chunks(PROB_BLK) {
            let bs: f64 = chunk.iter().copied().sum();
            block_sums.push(bs);
            total += bs;
        }

        let sampler = WeightedPrefixSampler::new(&weights);
        let mut rng_a = FastRng::from_seed(12345);
        let mut rng_b = FastRng::from_seed(12345);
        for step in 0..2000 {
            let idx_old = rng_a.weighted_choice_blocked(&weights, &block_sums, PROB_BLK, total);
            let idx_new = sampler.sample(&weights, &mut rng_b);
            assert_eq!(idx_old, idx_new, "mismatch at step {step}");
        }
    }

    #[test]
    fn alias_table_matches_empirical_distribution_4sigma() {
        let weights = [0.0, 1.0, 3.0, 0.0, 6.0, 10.0, 2.5, 0.5];
        let total: f64 = weights.iter().sum();
        let table = WeightedAliasTable::from_weights(&weights);
        let mut rng = FastRng::from_seed(999);
        let draws = 100_000usize;
        let mut counts = vec![0usize; weights.len()];
        for _ in 0..draws {
            counts[table.sample(&mut rng)] += 1;
        }
        assert_eq!(counts[0], 0);
        assert_eq!(counts[3], 0);
        for (i, &w) in weights.iter().enumerate() {
            if w > 0.0 {
                let p = w / total;
                let expected = p * (draws as f64);
                let std = (expected * (1.0 - p)).sqrt();
                let diff = (counts[i] as f64 - expected).abs();
                assert!(
                    diff <= 4.0 * std,
                    "bin {i}: got={}, expected={expected}, diff={diff}, 4sigma={}",
                    counts[i],
                    4.0 * std
                );
            }
        }
    }

    #[test]
    fn samplers_handle_degenerate_and_zero_weights() {
        let empty: [f64; 0] = [];
        let p_empty = WeightedPrefixSampler::new(&empty);
        let a_empty = WeightedAliasTable::from_weights(&empty);
        let mut rng = FastRng::from_seed(1);
        assert_eq!(p_empty.sample(&empty, &mut rng), 0);
        assert_eq!(a_empty.sample(&mut rng), 0);

        let zeros = [0.0, 0.0, 0.0, 0.0];
        let p_zero = WeightedPrefixSampler::new(&zeros);
        let a_zero = WeightedAliasTable::from_weights(&zeros);
        for _ in 0..50 {
            assert!(p_zero.sample(&zeros, &mut rng) < 4);
            assert!(a_zero.sample(&mut rng) < 4);
        }
    }
}
