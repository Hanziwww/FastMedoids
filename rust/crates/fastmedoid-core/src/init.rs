// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Initialization strategies: Kaufman-Rousseeuw `build_init`, `lab_init`, and Elkan-pruned boosted `d1_seeding`.

use rayon::prelude::*;

use crate::bandit::build_sub_provider;
use crate::distance::DistanceProvider;
use crate::rng::{FastRng, WeightedAliasTable, WeightedPrefixSampler, PROB_BLK};
use crate::simd::{col_l2_chunk_f64, d1_elkan_l2_chunk_f64};
use crate::types::{
    AblationConfig, AssumptionClass, FastMedoidError, InitStrategy, MetricKind, PrecisionMode,
};
use crate::validation::{validate_k, validate_metric_certification};

/// Kaufman-Rousseeuw deterministic greedy BUILD initialization.
pub fn build_init(provider: &DistanceProvider, k: usize, weights: &[f64]) -> Vec<usize> {
    let n = provider.n;
    if k == n {
        return (0..n).collect();
    }

    let costs = provider.one_medoid_costs(weights);
    let mut first_idx = 0usize;
    let mut best_c = costs[0];
    for (c, &val) in costs.iter().enumerate().skip(1) {
        if val < best_c {
            best_c = val;
            first_idx = c;
        }
    }

    let mut medoids = Vec::with_capacity(k);
    medoids.push(first_idx);
    if k == 1 {
        return medoids;
    }

    let mut is_medoid = vec![false; n];
    is_medoid[first_idx] = true;
    let mut cur_nearest = vec![0.0f64; n];
    provider.col_into(first_idx, &mut cur_nearest);

    let tie_tol = 1e-14;
    let mut col_buf = vec![0.0f64; n];

    for _ in 1..k {
        let cands: Vec<usize> = (0..n).filter(|&i| !is_medoid[i]).collect();
        provider.add_evals((n * cands.len()) as u64);

        let gains: Vec<f64> = if let Some(d_t) = provider.d_t_slice() {
            cands
                .par_iter()
                .map(|&c| {
                    let col = &d_t[c * n..(c + 1) * n];
                    let mut acc = 0.0f64;
                    for o in 0..n {
                        let w_o = weights[o];
                        if w_o != 0.0 {
                            let diff = cur_nearest[o] - col[o];
                            if diff > 0.0 {
                                acc += w_o * diff;
                            }
                        }
                    }
                    acc
                })
                .collect()
        } else {
            cands
                .par_iter()
                .map(|&c| {
                    let mut acc = 0.0f64;
                    for o in 0..n {
                        let w_o = weights[o];
                        if w_o != 0.0 {
                            let diff = cur_nearest[o] - provider.pair_raw(o, c);
                            if diff > 0.0 {
                                acc += w_o * diff;
                            }
                        }
                    }
                    acc
                })
                .collect()
        };

        let mut best_cand: isize = -1;
        let mut best_gain = -1.0f64;
        for (&c, &g) in cands.iter().zip(gains.iter()) {
            if g > best_gain + tie_tol {
                best_gain = g;
                best_cand = c as isize;
            }
        }
        let chosen = if best_cand < 0 {
            cands[0]
        } else {
            best_cand as usize
        };

        medoids.push(chosen);
        is_medoid[chosen] = true;
        provider.col_into(chosen, &mut col_buf);
        for o in 0..n {
            if col_buf[o] < cur_nearest[o] {
                cur_nearest[o] = col_buf[o];
            }
        }
    }

    medoids
}

/// Linear Approximative BUILD (LAB) initialization (Schubert & Rousseeuw 2021).
pub fn lab_init(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    rng: &mut FastRng,
) -> Vec<usize> {
    let n = provider.n;
    if k == n {
        return (0..n).collect();
    }
    let s_lab = n.min((k + 1).max(10 + (n as f64).sqrt().ceil() as usize));
    if s_lab >= n {
        return build_init(provider, k, weights);
    }

    let mut medoids = Vec::with_capacity(k);
    let mut is_medoid = vec![false; n];

    let avail0: Vec<usize> = (0..n).collect();
    let s0 = rng.weighted_sample_without_replacement(&avail0, weights, s_lab);
    let d_s0 = provider.row_subset_cols(&s0, &s0);
    let m0 = s0.len();
    let mut best_local0 = 0usize;
    let mut best_cost0 = f64::INFINITY;
    for j in 0..m0 {
        let mut cost = 0.0f64;
        for i in 0..m0 {
            cost += weights[s0[i]] * d_s0[i * m0 + j];
        }
        if cost < best_cost0 {
            best_cost0 = cost;
            best_local0 = j;
        }
    }
    let first_idx = s0[best_local0];
    medoids.push(first_idx);
    is_medoid[first_idx] = true;

    if k == 1 {
        return medoids;
    }

    let mut avail: Vec<usize> = Vec::with_capacity(n);
    let mut gains: Vec<f64> = vec![0.0f64; s_lab];
    for _ in 1..k {
        avail.clear();
        for i in 0..n {
            if !is_medoid[i] {
                avail.push(i);
            }
        }
        let draw_sz = s_lab.min(avail.len());
        let sj = rng.weighted_sample_without_replacement(&avail, weights, draw_sz);
        let best_cand = if sj.len() == 1 {
            sj[0]
        } else {
            let mj = sj.len();
            let d_to_m = provider.row_subset_cols(&sj, &medoids);
            let m_len = medoids.len();
            let cur_nearest: Vec<f64> = if mj * m_len >= 16_384 {
                d_to_m
                    .par_chunks(m_len)
                    .map(|row| row.iter().copied().fold(f64::INFINITY, f64::min))
                    .collect()
            } else {
                d_to_m
                    .chunks(m_len)
                    .map(|row| row.iter().copied().fold(f64::INFINITY, f64::min))
                    .collect()
            };
            let d_sj = provider.row_subset_cols(&sj, &sj);
            gains[..mj].fill(0.0);
            if mj * mj >= 16_384 {
                let ch = (mj / 12).max(32);
                gains[..mj]
                    .par_chunks_mut(ch)
                    .enumerate()
                    .for_each(|(bi, g_blk)| {
                        let j0 = bi * ch;
                        let j1 = j0 + g_blk.len();
                        for i in 0..mj {
                            let wi = weights[sj[i]];
                            let cni = cur_nearest[i];
                            let row = &d_sj[i * mj + j0..i * mj + j1];
                            for (off, &d_val) in row.iter().enumerate() {
                                let diff = cni - d_val;
                                if diff > 0.0 {
                                    g_blk[off] += wi * diff;
                                }
                            }
                        }
                    });
            } else {
                for i in 0..mj {
                    let wi = weights[sj[i]];
                    let cni = cur_nearest[i];
                    let row = &d_sj[i * mj..(i + 1) * mj];
                    for (j_col, &d_val) in row.iter().enumerate() {
                        let diff = cni - d_val;
                        if diff > 0.0 {
                            gains[j_col] += wi * diff;
                        }
                    }
                }
            }
            let mut best_loc = 0usize;
            let mut best_gain = f64::NEG_INFINITY;
            for (j_col, &g) in gains[..mj].iter().enumerate() {
                if g > best_gain {
                    best_gain = g;
                    best_loc = j_col;
                }
            }
            sj[best_loc]
        };
        medoids.push(best_cand);
        is_medoid[best_cand] = true;
    }

    medoids
}

/// Voronoi assignment & cost state returned by `d1_seeding_with_voronoi`.
#[derive(Debug, Clone)]
pub struct D1SeedingWithState {
    pub centers: Vec<usize>,
    pub labels: Vec<usize>,
    pub d1: Vec<f64>,
    pub cost: f64,
    pub trials_run: usize,
}

#[inline]
fn cosine_pair_clamped(prep: &crate::distance::CosinePrep, o: usize, c: usize) -> (f64, f64) {
    if o == c {
        return (0.0, 0.0);
    }
    let zi = prep.zero_mask[o];
    let zj = prep.zero_mask[c];
    if zi || zj {
        return if zi && zj { (0.0, 0.0) } else { (1.0, 1.0) };
    }
    let mut d_oc = prep.cosine_pair(o, c);
    let mut rho_oc = if d_oc <= 1e-4 {
        let r = prep.half_chord_pair(o, c);
        d_oc = r * r;
        r
    } else {
        d_oc.sqrt()
    };
    if d_oc <= 1e-14 {
        d_oc = 0.0;
        rho_oc = 0.0;
    }
    (d_oc, rho_oc)
}

/// Boosted weighted D^p seeding (Elkan-pruned under A1/A2 on feature metrics; unpruned under A3 or precomputed).
pub fn d1_seeding(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    rng: &mut FastRng,
    is_metric: Option<bool>,
    delta: f64,
    n_trials_opt: Option<usize>,
) -> Vec<usize> {
    d1_seeding_with_voronoi(provider, k, weights, rng, is_metric, delta, n_trials_opt).centers
}

/// Boosted weighted D^p seeding returning full Voronoi state `(centers, labels, d1, cost, trials_run)`.
pub fn d1_seeding_with_voronoi(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    rng: &mut FastRng,
    is_metric: Option<bool>,
    delta: f64,
    n_trials_opt: Option<usize>,
) -> D1SeedingWithState {
    let n = provider.n;
    if k >= n {
        return D1SeedingWithState {
            centers: (0..n).collect(),
            labels: (0..n).collect(),
            d1: vec![0.0; n],
            cost: 0.0,
            trials_run: 0,
        };
    }

    let r_trials = n_trials_opt.unwrap_or_else(|| {
        let d_safe = delta.clamp(1e-12, 1.0);
        ((2.0 / d_safe).log2().ceil() as usize).max(1)
    });

    let allow_elkan = (is_metric != Some(false)) && !provider.is_precomputed;
    let p_exp: u8 = if matches!(provider.metric, MetricKind::SqEuclidean | MetricKind::Cosine) {
        2
    } else {
        1
    };

    let mut best_centers = vec![0usize; k];
    let mut best_labels = vec![0usize; n];
    let mut best_d1 = vec![0.0f64; n];
    let mut best_cost = f64::INFINITY;
    let mut trials_run = 0usize;

    let mut chosen = vec![false; n];
    let mut d1 = vec![0.0f64; n];
    let mut rho1 = vec![0.0f64; n];
    let mut labels = vec![0usize; n];
    let mut probs = vec![0.0f64; n];
    let mut blk_sums = vec![0.0f64; (n + PROB_BLK - 1) / PROB_BLK];
    let mut centers = vec![0usize; k];
    let mut skip_cluster = vec![false; k];
    let mut half_thr = vec![-1.0f64; k];
    let mut r_max = vec![0.0f64; k];
    let mut cl_has_pos = vec![false; k];
    let w_total: f64 = weights
        .iter()
        .copied()
        .filter(|&w| w > 0.0 && w.is_finite())
        .sum();
    let all_pos_w = weights.iter().all(|&w| w > 0.0);
    let use_par = n.saturating_mul(provider.d.max(1)) >= 1_000_000;
    let use_par_l2 = use_par || (n >= 4096 && n.saturating_mul(provider.d.max(1)) >= 65_536);
    let l2_chunk_sz = if n.saturating_mul(provider.d.max(1)) >= 600_000 {
        ((n + 7) / 8).max(512)
    } else {
        ((n + 3) / 4).max(1024)
    };
    let use_gpu_col = provider.gpu_accel().is_some() && n >= 256 && provider.d >= 64;
    let mut gpu_col_buf: Vec<f64> = if use_gpu_col {
        vec![0.0f64; n]
    } else {
        Vec::new()
    };

    for trial in 0..r_trials {
        trials_run += 1;
        chosen.fill(false);
        let first = rng.weighted_choice_with_total(weights, w_total);
        centers[0] = first;
        chosen[first] = true;
        labels.fill(0);

        if allow_elkan {
            r_max.fill(0.0);
            cl_has_pos.fill(false);

            let mut gpu_first_done = false;
            if use_gpu_col {
                if let Some(gpu) = provider.gpu_accel() {
                    if gpu.eval_col_f64(first, &mut d1).is_some() {
                        gpu_first_done = true;
                        for o in 0..n {
                            if weights[o] <= 0.0 || o == first {
                                d1[o] = 0.0;
                                rho1[o] = 0.0;
                            } else {
                                let dv = d1[o].max(0.0);
                                d1[o] = dv;
                                rho1[o] = if p_exp == 2 { dv.sqrt() } else { dv };
                            }
                        }
                    }
                }
            }
            let mut gpu_used_in_trial = gpu_first_done;

            if gpu_first_done {
                // handled on GPU
            } else if provider.metric == MetricKind::Cosine {
                let prep = provider.cosine.as_ref().unwrap();
                if use_par {
                    d1.par_iter_mut()
                        .zip(rho1.par_iter_mut())
                        .enumerate()
                        .for_each(|(o, (d_o, r_o))| {
                            if weights[o] <= 0.0 || o == first {
                                *d_o = 0.0;
                                *r_o = 0.0;
                            } else {
                                let (dv, rv) = cosine_pair_clamped(prep, o, first);
                                *d_o = dv;
                                *r_o = rv;
                            }
                        });
                } else {
                    for o in 0..n {
                        if weights[o] <= 0.0 || o == first {
                            d1[o] = 0.0;
                            rho1[o] = 0.0;
                        } else {
                            let (dv, rv) = cosine_pair_clamped(prep, o, first);
                            d1[o] = dv;
                            rho1[o] = rv;
                        }
                    }
                }
            } else if matches!(
                provider.metric,
                MetricKind::Euclidean | MetricKind::SqEuclidean
            ) {
                let squared = provider.metric == MetricKind::SqEuclidean;
                let d = provider.d;
                let xc = &provider.x_f64[first * d..(first + 1) * d];
                if use_par_l2 {
                    d1.par_chunks_mut(l2_chunk_sz)
                        .enumerate()
                        .for_each(|(bi, d1_c)| {
                            col_l2_chunk_f64(
                                &provider.x_f64,
                                xc,
                                d1_c,
                                bi * l2_chunk_sz,
                                first,
                                d,
                                squared,
                            );
                        });
                } else {
                    col_l2_chunk_f64(&provider.x_f64, xc, &mut d1, 0, first, d, squared);
                }
                if p_exp == 2 {
                    for o in 0..n {
                        if weights[o] <= 0.0 || o == first {
                            d1[o] = 0.0;
                            rho1[o] = 0.0;
                        } else {
                            rho1[o] = d1[o].sqrt();
                        }
                    }
                } else {
                    for o in 0..n {
                        if weights[o] <= 0.0 || o == first {
                            d1[o] = 0.0;
                            rho1[o] = 0.0;
                        } else {
                            rho1[o] = d1[o];
                        }
                    }
                }
            } else if use_par {
                d1.par_iter_mut()
                    .zip(rho1.par_iter_mut())
                    .enumerate()
                    .for_each(|(o, (d_o, r_o))| {
                        if weights[o] <= 0.0 || o == first {
                            *d_o = 0.0;
                            *r_o = 0.0;
                        } else {
                            let val = provider.pair_raw(o, first).max(0.0);
                            *d_o = val;
                            *r_o = if p_exp == 2 { val.sqrt() } else { val };
                        }
                    });
            } else {
                for o in 0..n {
                    if weights[o] <= 0.0 || o == first {
                        d1[o] = 0.0;
                        rho1[o] = 0.0;
                    } else {
                        let val = provider.pair_raw(o, first).max(0.0);
                        d1[o] = val;
                        rho1[o] = if p_exp == 2 { val.sqrt() } else { val };
                    }
                }
            }
            provider.add_evals(n as u64);

            let mut r0_max = 0.0f64;
            let mut has0 = false;
            for o in 0..n {
                if weights[o] > 0.0 {
                    has0 = true;
                    if rho1[o] > r0_max {
                        r0_max = rho1[o];
                    }
                }
            }
            r_max[0] = r0_max;
            cl_has_pos[0] = has0;

            let mut all_zero_pos = false;
            for j in 1..k {
                let mut tot = 0.0f64;
                for (bi, (p_blk, (w_blk, d1_blk))) in probs
                    .chunks_mut(PROB_BLK)
                    .zip(weights.chunks(PROB_BLK).zip(d1.chunks(PROB_BLK)))
                    .enumerate()
                {
                    let mut bsum = 0.0f64;
                    for ((dst, &w), &d_v) in p_blk.iter_mut().zip(w_blk.iter()).zip(d1_blk.iter()) {
                        let v = w * d_v;
                        *dst = v;
                        bsum += v;
                    }
                    blk_sums[bi] = bsum;
                    tot += bsum;
                }
                for &c_prev in &centers[..j] {
                    let pv = probs[c_prev];
                    if pv != 0.0 {
                        probs[c_prev] = 0.0;
                        blk_sums[c_prev / PROB_BLK] -= pv;
                        tot -= pv;
                    }
                }

                let nxt = if tot > 0.0 && tot.is_finite() {
                    let sampler = WeightedPrefixSampler::from_block_sums(&blk_sums, PROB_BLK, n);
                    sampler.sample(&probs, rng)
                } else {
                    all_zero_pos = true;
                    let avail_pos: Vec<usize> =
                        (0..n).filter(|&o| !chosen[o] && weights[o] > 0.0).collect();
                    if !avail_pos.is_empty() {
                        avail_pos[rng.gen_range(avail_pos.len())]
                    } else {
                        let avail: Vec<usize> = (0..n).filter(|&o| !chosen[o]).collect();
                        avail[rng.gen_range(avail.len())]
                    }
                };
                centers[j] = nxt;
                chosen[nxt] = true;

                if all_zero_pos {
                    continue;
                }

                let mut gpu_nxt_done = false;
                if use_gpu_col {
                    if let Some(gpu) = provider.gpu_accel() {
                        if gpu.eval_col_f64(nxt, &mut gpu_col_buf).is_some() {
                            gpu_nxt_done = true;
                            gpu_used_in_trial = true;
                        }
                    }
                }
                if !gpu_nxt_done {
                    if gpu_used_in_trial && provider.gpu_accel().is_some_and(|g| g.uses_f32_gemm()) {
                        // Prior GPU columns used f32 GEMM; disable Elkan bounds on mid-trial CPU fallback.
                        skip_cluster[..=j].fill(false);
                        half_thr[..=j].fill(-1.0);
                    } else {
                        for ell in 0..j {
                            let r_prev = provider.rho_pair(nxt, centers[ell], p_exp);
                            let eps_v = 1e-11 * r_prev.max(1.0);
                            skip_cluster[ell] =
                                !cl_has_pos[ell] || (r_prev >= 2.0 * r_max[ell] + eps_v);
                            half_thr[ell] = 0.5 * (r_prev - eps_v);
                        }
                        skip_cluster[j] = true;
                        half_thr[j] = -1.0;
                    }
                }

                let eval_count: u64 = if gpu_nxt_done {
                    for o in 0..n {
                        if weights[o] <= 0.0 {
                            continue;
                        }
                        let d_oc = if o == nxt { 0.0 } else { gpu_col_buf[o].max(0.0) };
                        if d_oc < d1[o] {
                            d1[o] = d_oc;
                            rho1[o] = if p_exp == 2 { d_oc.sqrt() } else { d_oc };
                            labels[o] = j;
                        }
                    }
                    n as u64
                } else if matches!(
                    provider.metric,
                    MetricKind::Euclidean | MetricKind::SqEuclidean
                ) {
                    let squared = provider.metric == MetricKind::SqEuclidean;
                    let d = provider.d;
                    let xc = &provider.x_f64[nxt * d..(nxt + 1) * d];
                    if use_par_l2 {
                        d1.par_chunks_mut(l2_chunk_sz)
                            .zip(rho1.par_chunks_mut(l2_chunk_sz))
                            .zip(labels.par_chunks_mut(l2_chunk_sz))
                            .enumerate()
                            .map(|(bi, ((d1_c, r1_c), lbl_c))| {
                                d1_elkan_l2_chunk_f64(
                                    &provider.x_f64,
                                    xc,
                                    weights,
                                    &skip_cluster[..=j],
                                    &half_thr[..=j],
                                    d1_c,
                                    r1_c,
                                    lbl_c,
                                    bi * l2_chunk_sz,
                                    nxt,
                                    j,
                                    d,
                                    squared,
                                )
                            })
                            .sum()
                    } else {
                        d1_elkan_l2_chunk_f64(
                            &provider.x_f64,
                            xc,
                            weights,
                            &skip_cluster[..=j],
                            &half_thr[..=j],
                            &mut d1,
                            &mut rho1,
                            &mut labels,
                            0,
                            nxt,
                            j,
                            d,
                            squared,
                        )
                    }
                } else if use_par {
                    d1.par_iter_mut()
                        .zip(rho1.par_iter_mut())
                        .zip(labels.par_iter_mut())
                        .enumerate()
                        .map(|(o, ((d_o, r_o), lbl))| {
                            if weights[o] <= 0.0 {
                                return 0u64;
                            }
                            let cur_lbl = *lbl;
                            if skip_cluster[cur_lbl] || *r_o <= half_thr[cur_lbl] {
                                return 0u64;
                            }
                            let (d_oc, rho_oc) = if o == nxt {
                                (0.0, 0.0)
                            } else if provider.metric == MetricKind::Cosine {
                                let prep = provider.cosine.as_ref().unwrap();
                                cosine_pair_clamped(prep, o, nxt)
                            } else {
                                let val = provider.pair_raw(o, nxt).max(0.0);
                                (val, if p_exp == 2 { val.sqrt() } else { val })
                            };
                            if d_oc < *d_o {
                                *d_o = d_oc;
                                *r_o = rho_oc;
                                *lbl = j;
                            }
                            1u64
                        })
                        .sum()
                } else {
                    let mut ev_loc = 0u64;
                    for o in 0..n {
                        if weights[o] <= 0.0 {
                            continue;
                        }
                        let cur_lbl = labels[o];
                        if skip_cluster[cur_lbl] || rho1[o] <= half_thr[cur_lbl] {
                            continue;
                        }
                        ev_loc += 1;
                        let (d_oc, rho_oc) = if o == nxt {
                            (0.0, 0.0)
                        } else if provider.metric == MetricKind::Cosine {
                            let prep = provider.cosine.as_ref().unwrap();
                            cosine_pair_clamped(prep, o, nxt)
                        } else {
                            let val = provider.pair_raw(o, nxt).max(0.0);
                            (val, if p_exp == 2 { val.sqrt() } else { val })
                        };
                        if d_oc < d1[o] {
                            d1[o] = d_oc;
                            rho1[o] = rho_oc;
                            labels[o] = j;
                        }
                    }
                    ev_loc
                };
                provider.add_evals(eval_count);

                r_max[..=j].fill(0.0);
                if all_pos_w {
                    cl_has_pos[..=j].fill(true);
                    for (&ell, &r1_v) in labels.iter().zip(rho1.iter()) {
                        if r1_v > r_max[ell] {
                            r_max[ell] = r1_v;
                        }
                    }
                } else {
                    cl_has_pos[..=j].fill(false);
                    for o in 0..n {
                        if weights[o] > 0.0 {
                            let ell = labels[o];
                            cl_has_pos[ell] = true;
                            if rho1[o] > r_max[ell] {
                                r_max[ell] = rho1[o];
                            }
                        }
                    }
                }
            }
        } else {
            // Unpruned D^p seeding (A3 or precomputed)
            provider.col_into(first, &mut d1);
            for v in &mut d1 {
                if *v < 0.0 || (provider.metric == MetricKind::Cosine && *v <= 1e-14) {
                    *v = 0.0;
                }
            }
            d1[first] = 0.0;

            for j in 1..k {
                let mut tot = 0.0f64;
                for o in 0..n {
                    if chosen[o] {
                        probs[o] = 0.0;
                    } else {
                        let v = weights[o] * d1[o];
                        probs[o] = v;
                        if v > 0.0 && v.is_finite() {
                            tot += v;
                        }
                    }
                }
                let nxt = if tot > 0.0 && tot.is_finite() {
                    WeightedPrefixSampler::new(&probs).sample(&probs, rng)
                } else {
                    let avail_pos: Vec<usize> =
                        (0..n).filter(|&o| !chosen[o] && weights[o] > 0.0).collect();
                    if !avail_pos.is_empty() {
                        avail_pos[rng.gen_range(avail_pos.len())]
                    } else {
                        let avail: Vec<usize> = (0..n).filter(|&o| !chosen[o]).collect();
                        avail[rng.gen_range(avail.len())]
                    }
                };
                centers[j] = nxt;
                chosen[nxt] = true;

                provider.add_evals(n as u64);
                let is_cos = provider.metric == MetricKind::Cosine;
                d1.par_iter_mut()
                    .zip(labels.par_iter_mut())
                    .enumerate()
                    .for_each(|(o, (d_o, lbl))| {
                        let mut v = if o == nxt && !provider.is_precomputed {
                            0.0
                        } else {
                            provider.pair_raw(o, nxt).max(0.0)
                        };
                        if is_cos && v <= 1e-14 {
                            v = 0.0;
                        }
                        if v < *d_o {
                            *d_o = v;
                            *lbl = j;
                        }
                    });
            }
        }

        let cost: f64 = weights
            .iter()
            .zip(d1.iter())
            .filter(|&(&w, _)| w > 0.0)
            .map(|(&w, &d)| w * d)
            .sum();
        if trial == 0 || cost < best_cost {
            best_cost = cost;
            best_centers.copy_from_slice(&centers);
            best_labels.copy_from_slice(&labels);
            best_d1.copy_from_slice(&d1);
        }
        if best_cost <= 0.0 {
            break;
        }
    }

    D1SeedingWithState {
        centers: best_centers,
        labels: best_labels,
        d1: best_d1,
        cost: best_cost,
        trials_run,
    }
}

/// Theorem 13 Path A sublinear two-stage importance $D^p$ seeding returning full Voronoi state.
///
/// Strictly requires (A1) or (A2) (`is_metric != Some(false)` and `provider.assumption_class != A3`).
#[allow(clippy::too_many_arguments)]
pub fn two_stage_importance_dp_seeding_with_voronoi(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    rng: &mut FastRng,
    is_metric: Option<bool>,
    delta: f64,
    eps_0: f64,
    n_sub_opt: Option<usize>,
) -> Result<D1SeedingWithState, FastMedoidError> {
    if is_metric == Some(false)
        || provider.assumption_class == AssumptionClass::A3
        || (provider.is_precomputed && !provider.certified)
    {
        return Err(FastMedoidError::InvalidParameter(
            "two_stage_importance_dp_seeding requires certified metric/pseudometric (A1/A2); A3 is forbidden"
                .to_string(),
        ));
    }
    if is_metric == Some(true) {
        validate_metric_certification(provider.metric, Some(true), None, provider.n, provider.is_precomputed)?;
    }
    let n = provider.n;
    validate_k(k, n)?;
    if weights.len() != n {
        return Err(FastMedoidError::InvalidParameter(format!(
            "weights length {} does not match n={n}",
            weights.len()
        )));
    }
    if !delta.is_finite() || delta <= 0.0 || delta > 1.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "delta must satisfy 0 < delta <= 1, got {delta}"
        )));
    }
    if !eps_0.is_finite() || eps_0 <= 0.0 || eps_0 > 0.5 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "eps_0 must satisfy 0 < eps_0 <= 0.5, got {eps_0}"
        )));
    }
    if weights.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(FastMedoidError::InvalidParameter(
            "sample_weight must be non-negative and finite".to_string(),
        ));
    }
    let w_total: f64 = weights.iter().copied().sum();
    if !w_total.is_finite() || w_total <= 0.0 {
        return Err(FastMedoidError::InvalidParameter(
            "sample_weight must have strictly positive finite sum".to_string(),
        ));
    }

    if k >= n {
        return Ok(D1SeedingWithState {
            centers: (0..n).collect(),
            labels: (0..n).collect(),
            d1: vec![0.0; n],
            cost: 0.0,
            trials_run: 0,
        });
    }

    // Stage 1: single 1-center residual pass in strict f64
    let a_1 = rng.weighted_choice_with_total(weights, w_total);
    let mut d_a1 = vec![0.0f64; n];
    provider.col_into_f64(a_1, &mut d_a1);
    let is_cos = provider.metric == MetricKind::Cosine;
    for (o, val) in d_a1.iter_mut().enumerate() {
        if o == a_1 && !provider.is_precomputed {
            *val = 0.0;
        } else {
            let mut v = val.max(0.0);
            if is_cos && v <= 1e-14 {
                v = 0.0;
            }
            *val = v;
        }
    }
    let c1_cost: f64 = weights
        .iter()
        .zip(d_a1.iter())
        .filter(|&(&w, _)| w > 0.0)
        .map(|(&w, &d)| w * d)
        .sum();

    if k == 1 {
        return Ok(D1SeedingWithState {
            centers: vec![a_1],
            labels: vec![0usize; n],
            d1: d_a1,
            cost: c1_cost,
            trials_run: 1,
        });
    }

    if c1_cost <= 0.0 || !c1_cost.is_finite() {
        let mut centers = Vec::with_capacity(k);
        let mut used = vec![false; n];
        centers.push(a_1);
        used[a_1] = true;
        for o in 0..n {
            if centers.len() == k {
                break;
            }
            if !used[o] && weights[o] > 0.0 {
                centers.push(o);
                used[o] = true;
            }
        }
        for o in 0..n {
            if centers.len() == k {
                break;
            }
            if !used[o] {
                centers.push(o);
                used[o] = true;
            }
        }
        return Ok(D1SeedingWithState {
            centers,
            labels: vec![0usize; n],
            d1: vec![0.0f64; n],
            cost: 0.0,
            trials_run: 1,
        });
    }

    // Stage 1b: 1/2 uniform + 1/2 d(x, a_1) importance mixture q_x and alias sampling
    let mut q = vec![0.0f64; n];
    let mut q_sum = 0.0f64;
    for o in 0..n {
        let wo = weights[o];
        if wo > 0.0 {
            let qo = 0.5 * (wo / w_total) + 0.5 * (wo * d_a1[o] / c1_cost);
            q[o] = qo;
            q_sum += qo;
        }
    }
    if q_sum > 0.0 && q_sum.is_finite() {
        let inv_q = 1.0 / q_sum;
        for v in &mut q {
            *v *= inv_q;
        }
    }

    let p_exp: u8 = if matches!(provider.metric, MetricKind::SqEuclidean | MetricKind::Cosine) {
        2
    } else {
        1
    };
    let b_p = if p_exp == 2 { 12.0 } else { 4.0 };
    let d_safe = delta.clamp(1e-12, 1.0);
    let n_sub = match n_sub_opt {
        Some(ns) => ns.clamp(k, n),
        None => {
            let f = ((2.0 * b_p * (1.0 + eps_0 / 3.0) / (eps_0 * eps_0))
                * ((k as f64) * (n.max(2) as f64).ln() + (8.0 / d_safe).ln()))
            .ceil();
            if f.is_finite() && f <= (n as f64) {
                (f as usize).clamp(k, n)
            } else {
                n
            }
        }
    };

    let q_table = WeightedAliasTable::from_weights(&q);
    let n_sub_f = n_sub as f64;
    let mut draws: Vec<(usize, f64)> = Vec::with_capacity(n_sub);
    for _ in 0..n_sub {
        let idx = q_table.sample(rng);
        let raw_w = if weights[idx] > 0.0 {
            weights[idx] / (n_sub_f * q[idx].max(1e-300))
        } else {
            0.0
        };
        draws.push((idx, raw_w));
    }
    draws.sort_by_key(|&(idx, _)| idx);

    let mut s0_pairs: Vec<(usize, f64)> = Vec::with_capacity(n_sub.max(k));
    for (idx, rw) in draws {
        if let Some(last) = s0_pairs.last_mut() {
            if last.0 == idx {
                last.1 += rw;
                continue;
            }
        }
        s0_pairs.push((idx, rw));
    }

    if s0_pairs.len() < k {
        let mut used = vec![false; n];
        for &(idx, _) in &s0_pairs {
            used[idx] = true;
        }
        for o in 0..n {
            if s0_pairs.len() == k {
                break;
            }
            if !used[o] && weights[o] > 0.0 {
                s0_pairs.push((o, 0.0));
                used[o] = true;
            }
        }
        for o in 0..n {
            if s0_pairs.len() == k {
                break;
            }
            if !used[o] {
                s0_pairs.push((o, 0.0));
                used[o] = true;
            }
        }
        s0_pairs.sort_by_key(|&(idx, _)| idx);
    }

    let s0_idx: Vec<usize> = s0_pairs.iter().map(|&(idx, _)| idx).collect();
    let w_s0: Vec<f64> = s0_pairs.iter().map(|&(_, rw)| rw).collect();

    // Stage 2: boosted strict-f64 Elkan D^p seeding on (S_0, w_S0)
    let sub_abl = AblationConfig {
        precision_mode: PrecisionMode::F64,
        ..Default::default()
    };
    let sub_prov = build_sub_provider(provider, &s0_idx, &sub_abl);
    let r_trials = ((4.0 / d_safe).log2().ceil() as usize).max(1);
    let sub_res = d1_seeding_with_voronoi(&sub_prov, k, &w_s0, rng, is_metric, delta, Some(r_trials));
    provider.add_evals(sub_prov.evals());
    let a_star: Vec<usize> = sub_res.centers.into_iter().map(|li| s0_idx[li]).collect();

    // Stage 3: single exact f64 O(n k c_d) assignment pass on (X, A*)
    let mut labels_out = vec![0usize; n];
    let mut d1_out = vec![0.0f64; n];
    let m_blk = (2_000_000 / k.max(1)).clamp(1, 2048).min(n);
    for r0 in (0..n).step_by(m_blk) {
        let r1 = (r0 + m_blk).min(n);
        let rows: Vec<usize> = (r0..r1).collect();
        let tile = provider.row_subset_cols_f64(&rows, &a_star);
        let row_len = r1 - r0;
        if row_len >= 256 {
            labels_out[r0..r1]
                .par_iter_mut()
                .zip(d1_out[r0..r1].par_iter_mut())
                .enumerate()
                .for_each(|(ri, (lbl, d1_slot))| {
                    let o = r0 + ri;
                    let row = &tile[ri * k..(ri + 1) * k];
                    let mut best_slot = 0usize;
                    let mut best_d = f64::INFINITY;
                    for (slot, &raw_v) in row.iter().enumerate() {
                        let mut v = if o == a_star[slot] && !provider.is_precomputed {
                            0.0
                        } else {
                            raw_v.max(0.0)
                        };
                        if is_cos && v <= 1e-14 {
                            v = 0.0;
                        }
                        if v < best_d {
                            best_d = v;
                            best_slot = slot;
                        }
                    }
                    *lbl = best_slot;
                    *d1_slot = best_d;
                });
        } else {
            for ri in 0..row_len {
                let o = r0 + ri;
                let row = &tile[ri * k..(ri + 1) * k];
                let mut best_slot = 0usize;
                let mut best_d = f64::INFINITY;
                for (slot, &raw_v) in row.iter().enumerate() {
                    let mut v = if o == a_star[slot] && !provider.is_precomputed {
                        0.0
                    } else {
                        raw_v.max(0.0)
                    };
                    if is_cos && v <= 1e-14 {
                        v = 0.0;
                    }
                    if v < best_d {
                        best_d = v;
                        best_slot = slot;
                    }
                }
                labels_out[o] = best_slot;
                d1_out[o] = best_d;
            }
        }
    }
    let cost: f64 = weights
        .iter()
        .zip(d1_out.iter())
        .filter(|&(&w, _)| w > 0.0)
        .map(|(&w, &d)| w * d)
        .sum();

    Ok(D1SeedingWithState {
        centers: a_star,
        labels: labels_out,
        d1: d1_out,
        cost,
        trials_run: sub_res.trials_run,
    })
}

/// Theorem 13 Path A sublinear two-stage importance $D^p$ seeding returning center indices.
#[allow(clippy::too_many_arguments)]
pub fn two_stage_importance_dp_seeding(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    rng: &mut FastRng,
    is_metric: Option<bool>,
    delta: f64,
    eps_0: f64,
    n_sub_opt: Option<usize>,
) -> Result<Vec<usize>, FastMedoidError> {
    Ok(two_stage_importance_dp_seeding_with_voronoi(
        provider, k, weights, rng, is_metric, delta, eps_0, n_sub_opt,
    )?
    .centers)
}

/// Resolve initial medoids from `InitStrategy`.
pub fn resolve_init(
    init: InitStrategy<'_>,
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    rng: &mut FastRng,
    is_metric: Option<bool>,
) -> Result<Vec<usize>, FastMedoidError> {
    let n = provider.n;
    match init {
        InitStrategy::Build => Ok(build_init(provider, k, weights)),
        InitStrategy::Lab | InitStrategy::Auto => Ok(lab_init(provider, k, weights, rng)),
        InitStrategy::D1 => Ok(d1_seeding(provider, k, weights, rng, is_metric, 0.05, None)),
        InitStrategy::Random => {
            let mut idx: Vec<usize> = (0..n).collect();
            for i in 0..k {
                let j = i + rng.gen_range(n - i);
                idx.swap(i, j);
            }
            idx.truncate(k);
            Ok(idx)
        }
        InitStrategy::Explicit(arr) => {
            if arr.len() != k {
                return Err(FastMedoidError::InvalidParameter(format!(
                    "Explicit init must have length {k}, got {}",
                    arr.len()
                )));
            }
            let mut seen = vec![false; n];
            for &m in arr {
                if m >= n || seen[m] {
                    return Err(FastMedoidError::InvalidParameter(
                        "Explicit init must contain unique indices in [0, n)".to_string(),
                    ));
                }
                seen[m] = true;
            }
            Ok(arr.to_vec())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use super::*;
    use crate::gpu::GpuDistanceAccel;
    use crate::simd::l2_f64;
    use crate::validation::ValidatedFeatures;

    struct MockGpu {
        n: usize,
        d: usize,
        x_f64: Vec<f64>,
        mode: PrecisionMode,
        fail_after: Option<usize>,
        eval_col_calls: AtomicUsize,
    }

    impl GpuDistanceAccel for MockGpu {
        fn eval_col_f64(&self, col: usize, d_out: &mut [f64]) -> Option<()> {
            let call_idx = self.eval_col_calls.fetch_add(1, Ordering::Relaxed);
            if let Some(lim) = self.fail_after {
                if call_idx >= lim {
                    return None;
                }
            }
            let xc = &self.x_f64[col * self.d..(col + 1) * self.d];
            for o in 0..self.n {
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

    fn make_blobs(n: usize, k: usize, d: usize, sep: f64, seed: u64) -> Vec<f64> {
        let mut rng = FastRng::from_seed(seed);
        let mut x = vec![0.0f64; n * d];
        for o in 0..n {
            let c = o % k;
            for u in 0..d {
                let shift = if u == 0 { (c as f64) * sep } else { 0.0 };
                x[o * d + u] = shift + (rng.next_f64() - 0.5) * 0.4;
            }
        }
        x
    }

    #[test]
    fn d1_seeding_gpu_col_skips_cpu_elkan_and_guards_mid_trial_f32_fallback() {
        let n = 300usize;
        let d = 64usize;
        let k = 8usize;
        let x = make_blobs(n, k, d, 20.0, 123);
        let w = vec![1.0f64; n];

        let prov_cpu = DistanceProvider::from_features_owned(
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
        let mut rng_cpu = FastRng::from_seed(7);
        let res_cpu = d1_seeding_with_voronoi(&prov_cpu, k, &w, &mut rng_cpu, None, 0.5, Some(2));
        let mut rng_cpu1 = FastRng::from_seed(7);
        let res_cpu1 = d1_seeding_with_voronoi(&prov_cpu, k, &w, &mut rng_cpu1, None, 0.5, Some(1));

        // Full GPU path: eval_col_f64 handles all k * r_trials columns
        let gpu_full = Arc::new(MockGpu {
            n,
            d,
            x_f64: x.clone(),
            mode: PrecisionMode::F32Centered,
            fail_after: None,
            eval_col_calls: AtomicUsize::new(0),
        });
        let mut prov_gpu = DistanceProvider::from_features_owned(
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
        prov_gpu.set_gpu(Some(gpu_full.clone()));
        let mut rng_gpu = FastRng::from_seed(7);
        let res_gpu = d1_seeding_with_voronoi(&prov_gpu, k, &w, &mut rng_gpu, None, 0.5, Some(2));
        assert_eq!(gpu_full.eval_col_calls.load(Ordering::Relaxed), k * 2);
        assert_eq!(prov_gpu.evals(), (k * n * 2) as u64);
        assert_eq!(res_gpu.centers, res_cpu.centers);
        assert!((res_gpu.cost - res_cpu.cost).abs() <= 1e-10);

        // Mid-trial GPU failure under uses_f32_gemm(): disables Elkan bounds on remaining j
        let gpu_fail_f32 = Arc::new(MockGpu {
            n,
            d,
            x_f64: x.clone(),
            mode: PrecisionMode::F32Centered,
            fail_after: Some(3),
            eval_col_calls: AtomicUsize::new(0),
        });
        let mut prov_fail_f32 = DistanceProvider::from_features_owned(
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
        prov_fail_f32.set_gpu(Some(gpu_fail_f32));
        let mut rng_f1 = FastRng::from_seed(7);
        let res_fail_f32 =
            d1_seeding_with_voronoi(&prov_fail_f32, k, &w, &mut rng_f1, None, 0.5, Some(1));
        assert_eq!(res_fail_f32.centers, res_cpu1.centers);
        assert_eq!(prov_fail_f32.evals(), (k * n) as u64);

        // Mid-trial GPU failure under PrecisionMode::F64 (!uses_f32_gemm()): Elkan bounds stay active
        let gpu_fail_f64 = Arc::new(MockGpu {
            n,
            d,
            x_f64: x.clone(),
            mode: PrecisionMode::F64,
            fail_after: Some(3),
            eval_col_calls: AtomicUsize::new(0),
        });
        let mut prov_fail_f64 = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 { data: x, n, d },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            true,
            PrecisionMode::F64,
            false,
            0.4,
        );
        prov_fail_f64.set_gpu(Some(gpu_fail_f64));
        let mut rng_f2 = FastRng::from_seed(7);
        let res_fail_f64 =
            d1_seeding_with_voronoi(&prov_fail_f64, k, &w, &mut rng_f2, None, 0.5, Some(1));
        assert_eq!(res_fail_f64.centers, res_cpu1.centers);
        assert!(prov_fail_f64.evals() < (k * n) as u64);
    }

    #[test]
    fn two_stage_path_a_contracts_edges_a3_and_outlier_recovery() {
        let n = 1000usize;
        let d = 6usize;
        let mut x = make_blobs(n, 2, d, 4.0, 99);
        // 0.1% far outlier cluster at index 999
        x[999 * d] = 2000.0;
        let w = vec![1.0f64; n];

        // 1. Outlier recovery across 10 seeds (Path A catches 2000.0 outlier reliably)
        let prov_euc = DistanceProvider::from_features_owned(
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
        let mut hits = 0usize;
        for seed in 0..10u64 {
            let mut rng = FastRng::from_seed(seed + 100);
            let res = two_stage_importance_dp_seeding_with_voronoi(
                &prov_euc,
                3,
                &w,
                &mut rng,
                None,
                0.05,
                0.2,
                Some(64),
            )
            .unwrap();
            assert_eq!(res.centers.len(), 3);
            assert_eq!(res.labels.len(), n);
            assert_eq!(res.d1.len(), n);
            if res.centers.contains(&999) {
                hits += 1;
            }
        }
        assert!(hits >= 9, "Path A outlier hit rate too low: {hits}/10");

        // 2. Padding when n_sub < k and zero-cost / k=1 / k=n edge cases
        let mut rng_edge = FastRng::from_seed(5);
        let res_pad = two_stage_importance_dp_seeding(
            &prov_euc,
            4,
            &w,
            &mut rng_edge,
            None,
            0.1,
            0.25,
            Some(2), // clamped to k=4
        )
        .unwrap();
        assert_eq!(res_pad.len(), 4);

        let res_k1 = two_stage_importance_dp_seeding_with_voronoi(
            &prov_euc,
            1,
            &w,
            &mut rng_edge,
            None,
            0.1,
            0.25,
            None,
        )
        .unwrap();
        assert_eq!(res_k1.centers.len(), 1);
        assert!(res_k1.cost > 0.0);

        let res_kn = two_stage_importance_dp_seeding_with_voronoi(
            &prov_euc,
            n,
            &w,
            &mut rng_edge,
            None,
            0.1,
            0.25,
            None,
        )
        .unwrap();
        assert_eq!(res_kn.centers.len(), n);
        assert_eq!(res_kn.cost, 0.0);

        // Zero-cost dataset (c1_cost == 0)
        let x_zero = vec![3.0f64; 30 * 4];
        let prov_zero = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_zero,
                n: 30,
                d: 4,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let w_30 = vec![1.0f64; 30];
        let res_zero = two_stage_importance_dp_seeding_with_voronoi(
            &prov_zero,
            3,
            &w_30,
            &mut rng_edge,
            None,
            0.1,
            0.25,
            None,
        )
        .unwrap();
        assert_eq!(res_zero.cost, 0.0);
        assert_eq!(res_zero.centers.len(), 3);

        // 3. A2 (SqEuclidean and Cosine with zero-norm rows)
        let mut x_cos = make_blobs(120, 3, 6, 3.0, 88);
        x_cos[0..6].fill(0.0);
        let prov_cos = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_cos,
                n: 120,
                d: 6,
            },
            MetricKind::Cosine,
            false,
            AssumptionClass::A2,
            false,
            PrecisionMode::Auto,
            false,
            0.4,
        );
        let w_cos = vec![1.0f64; 120];
        let res_cos = two_stage_importance_dp_seeding_with_voronoi(
            &prov_cos,
            3,
            &w_cos,
            &mut rng_edge,
            None,
            0.05,
            0.2,
            Some(32),
        )
        .unwrap();
        assert_eq!(res_cos.centers.len(), 3);
        assert!(res_cos.cost.is_finite());

        // 4. A3 and invalid is_metric=Some(true) on Cosine/SqEuclidean rejections
        assert!(two_stage_importance_dp_seeding_with_voronoi(
            &prov_euc,
            3,
            &w,
            &mut rng_edge,
            Some(false),
            0.1,
            0.2,
            None,
        )
        .is_err());
        assert!(two_stage_importance_dp_seeding_with_voronoi(
            &prov_cos,
            3,
            &w_cos,
            &mut rng_edge,
            Some(true),
            0.1,
            0.2,
            None,
        )
        .is_err());
    }
}
