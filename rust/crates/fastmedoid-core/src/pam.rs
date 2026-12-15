// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Exact & PAM solvers: `classic_pam`, `fast_pam1` (unpruned), `batched_faster_pam`,
//! `faster_pam_small`, and `park_jun`.

use rayon::prelude::*;

use crate::distance::DistanceProvider;
use crate::init::{build_init, d1_seeding, resolve_init};
use crate::rng::FastRng;
use crate::types::{FastMedoidError, InitStrategy, SolveResult};

/// Compute per-medoid removal loss `sum_{o: n1[o] == s} w[o] * (d2[o] - d1[o])` using Neumaier summation.
pub fn compute_removal_losses(
    n1: &[usize],
    d1: &[f64],
    d2: &[f64],
    weights: &[f64],
    k: usize,
) -> Vec<f64> {
    let mut rem = vec![0.0f64; k];
    let mut comp = vec![0.0f64; k];
    for o in 0..n1.len() {
        let w_o = weights[o];
        if w_o != 0.0 {
            let s = n1[o];
            let x = w_o * (d2[o] - d1[o]);
            let t = rem[s] + x;
            if rem[s].abs() >= x.abs() {
                comp[s] += (rem[s] - t) + x;
            } else {
                comp[s] += (x - t) + rem[s];
            }
            rem[s] = t;
        }
    }
    for s in 0..k {
        rem[s] += comp[s];
    }
    rem
}

/// Incrementally update `(n1, n2, d1, d2)` after replacing `medoids[best_slot]`,
/// matching `exact._refresh_nearest_two_after_swap` with smallest-slot tie-breaking.
pub fn refresh_nearest_two_after_swap(
    provider: &DistanceProvider,
    medoids: &[usize],
    best_slot: usize,
    d_winner: &[f64],
    n1: &mut [usize],
    n2: &mut [usize],
    d1: &mut [f64],
    d2: &mut [f64],
) {
    let n = provider.n;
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
        if let Some(d_t) = provider.d_t_slice() {
            provider.add_evals((aff_idx.len() * k) as u64);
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
        const MAX_TILE_ELEMS: usize = 2_000_000;
        let r_blk = (MAX_TILE_ELEMS / k.max(1)).max(1).min(aff_idx.len());
        for chunk in aff_idx.chunks(r_blk) {
            let sub = provider.row_subset_cols(chunk, medoids);
            for (ri, &o) in chunk.iter().enumerate() {
                let row = &sub[ri * k..(ri + 1) * k];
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
                n1[o] = s1;
                d1[o] = best_d;
                n2[o] = s2;
                d2[o] = sec_d;
            }
        }
    }
}

/// Sort `medoids` ascending and recompute exact `labels`, `total_deviation`, and `evals`.
pub fn finalize_result(
    provider: &DistanceProvider,
    medoids: &[usize],
    weights: &[f64],
    n_iter: usize,
    regime_used: &str,
    converged: bool,
) -> SolveResult {
    let mut sorted = medoids.to_vec();
    sorted.sort_unstable();
    let (n1, _, d1, _) = if provider.needs_f64_finalization || provider.use_f32_gemm() {
        provider.nearest_two_f64(&sorted)
    } else if !provider.is_materialized() && provider.n.saturating_mul(sorted.len()) > 2_000_000 {
        provider.nearest_two_blocked(&sorted)
    } else {
        provider.nearest_two(&sorted)
    };
    let td: f64 = weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
    SolveResult {
        medoid_indices: sorted.into_iter().map(|v| v as i64).collect(),
        labels: n1.into_iter().map(|v| v as i64).collect(),
        total_deviation: td,
        n_iter,
        n_distance_evals: provider.evals(),
        regime_used: regime_used.to_string(),
        converged,
        diagnostics: Vec::new(),
    }
}

/// Compute `thresh` and `tie_tol` matching `exact.py`.
#[inline]
pub fn pam_tolerances(tol: f64, td: f64) -> (f64, f64) {
    let scale = td.max(1.0);
    let thresh = if tol > 0.0 {
        -tol.max(1e-14) * scale
    } else {
        0.0
    };
    let tie_tol = if tol > 0.0 {
        (0.01 * tol).clamp(1e-14, 1e-12) * scale
    } else {
        1e-14 * scale
    };
    (thresh, tie_tol)
}

/// Classic Kaufman-Rousseeuw (1990) steepest-descent SWAP (`regime1_classic_pam`).
pub fn classic_pam(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    init: InitStrategy<'_>,
    tol: f64,
    max_iter: usize,
    rng: &mut FastRng,
    is_metric: Option<bool>,
) -> Result<SolveResult, FastMedoidError> {
    let n = provider.n;
    let init_strat = match init {
        InitStrategy::Auto => InitStrategy::Build,
        other => other,
    };
    let mut medoids = resolve_init(init_strat, provider, k, weights, rng, is_metric)?;
    let mut is_medoid = vec![false; n];
    for &m in &medoids {
        is_medoid[m] = true;
    }

    let (mut n1, mut n2, mut d1, mut d2) =
        if !provider.is_materialized() && n.saturating_mul(k) > 2_000_000 && !provider.use_f32_gemm()
        {
            provider.nearest_two_blocked(&medoids)
        } else {
            provider.nearest_two(&medoids)
        };
    let mut td: f64 = weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
    let mut converged = false;
    let mut n_iter = 0usize;

    for _ in 0..max_iter {
        let (thresh, tie_tol) = pam_tolerances(tol, td);
        let non_medoids: Vec<usize> = (0..n).filter(|&i| !is_medoid[i]).collect();
        let b = non_medoids.len();
        if b == 0 {
            converged = true;
            break;
        }

        let mut delta_flat = vec![0.0f64; b * k];
        if let Some(d_t) = provider.d_t_slice() {
            provider.add_evals((n * b) as u64);
            delta_flat
                .par_chunks_mut(k)
                .enumerate()
                .for_each(|(j, local)| {
                    let cand = non_medoids[j];
                    let col = &d_t[cand * n..(cand + 1) * n];
                    for o in 0..n {
                        let w_o = weights[o];
                        if w_o == 0.0 {
                            continue;
                        }
                        let d_oc = col[o];
                        let d1_o = d1[o];
                        let d2_o = d2[o];
                        let own = n1[o];
                        let g = if d_oc < d1_o { w_o * (d_oc - d1_o) } else { 0.0 };
                        let l_o = w_o * (d_oc.min(d2_o) - d1_o);
                        for slot in 0..k {
                            local[slot] += if slot == own { l_o } else { g };
                        }
                    }
                });
        } else {
            const CAND_TILE: usize = 64;
            const ROW_BLK: usize = 2048;
            for (chunk_idx, c_chunk) in non_medoids.chunks(CAND_TILE).enumerate() {
                let c_off = chunk_idx * CAND_TILE;
                let tb = c_chunk.len();
                for r0 in (0..n).step_by(ROW_BLK) {
                    let r1 = (r0 + ROW_BLK).min(n);
                    let m_len = r1 - r0;
                    let rows: Vec<usize> = (r0..r1).collect();
                    let tile = provider.row_subset_cols(&rows, c_chunk);
                    delta_flat[c_off * k..(c_off + tb) * k]
                        .par_chunks_mut(k)
                        .enumerate()
                        .for_each(|(j_loc, local)| {
                            for ri in 0..m_len {
                                let o = r0 + ri;
                                let w_o = weights[o];
                                if w_o == 0.0 {
                                    continue;
                                }
                                let d_oc = tile[ri * tb + j_loc];
                                let d1_o = d1[o];
                                let d2_o = d2[o];
                                let own = n1[o];
                                let g = if d_oc < d1_o { w_o * (d_oc - d1_o) } else { 0.0 };
                                let l_o = w_o * (d_oc.min(d2_o) - d1_o);
                                for slot in 0..k {
                                    local[slot] += if slot == own { l_o } else { g };
                                }
                            }
                        });
                }
            }
        }

        let mut best_slot: isize = -1;
        let mut best_cand: isize = -1;
        let mut best_delta = 0.0f64;

        for slot in 0..k {
            for (j, &cand) in non_medoids.iter().enumerate() {
                let val = delta_flat[j * k + slot];
                let better = if tie_tol <= 0.0 {
                    val < best_delta
                } else {
                    val < best_delta - tie_tol
                };
                if better {
                    best_delta = val;
                    best_slot = slot as isize;
                    best_cand = cand as isize;
                }
            }
        }

        if best_slot < 0 || !(best_delta < thresh) {
            converged = true;
            break;
        }

        let bs = best_slot as usize;
        let bc = best_cand as usize;
        let m_out = medoids[bs];
        medoids[bs] = bc;
        is_medoid[m_out] = false;
        is_medoid[bc] = true;

        if let Some(d_t) = provider.d_t_slice() {
            let d_winner = &d_t[bc * n..(bc + 1) * n];
            refresh_nearest_two_after_swap(
                provider, &medoids, bs, d_winner, &mut n1, &mut n2, &mut d1, &mut d2,
            );
        } else {
            let mut d_winner = vec![0.0f64; n];
            provider.col_into(bc, &mut d_winner);
            refresh_nearest_two_after_swap(
                provider, &medoids, bs, &d_winner, &mut n1, &mut n2, &mut d1, &mut d2,
            );
        }
        td = weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
        n_iter += 1;
    }

    Ok(finalize_result(
        provider,
        &medoids,
        weights,
        n_iter,
        "regime1_classic_pam",
        converged,
    ))
}

/// Unpruned FastPAM1 steepest-descent SWAP (`regime1_fast_pam1`).
pub fn fast_pam1_unpruned(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    medoids_init: &[usize],
    tol: f64,
    max_iter: usize,
) -> SolveResult {
    let n = provider.n;
    let mut medoids = medoids_init.to_vec();
    let mut is_medoid = vec![false; n];
    for &m in &medoids {
        is_medoid[m] = true;
    }

    let (mut n1, mut n2, mut d1, mut d2) = provider.nearest_two(&medoids);
    let mut td: f64 = weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
    let mut converged = false;
    let mut n_iter = 0usize;

    for _ in 0..max_iter {
        let (thresh, tie_tol) = pam_tolerances(tol, td);
        let non_medoids: Vec<usize> = (0..n).filter(|&i| !is_medoid[i]).collect();
        if non_medoids.is_empty() {
            converged = true;
            break;
        }
        let removal_losses = compute_removal_losses(&n1, &d1, &d2, weights, k);
        let (best_slot, best_cand, best_delta, d_winner) = provider.batched_swap_deltas(
            &medoids,
            &non_medoids,
            &n1,
            &d1,
            &d2,
            weights,
            &removal_losses,
            tie_tol,
        );

        if best_slot < 0 || !(best_delta < thresh) {
            converged = true;
            break;
        }

        let bs = best_slot as usize;
        let bc = best_cand as usize;
        let m_out = medoids[bs];
        medoids[bs] = bc;
        is_medoid[m_out] = false;
        is_medoid[bc] = true;
        refresh_nearest_two_after_swap(
            provider, &medoids, bs, &d_winner, &mut n1, &mut n2, &mut d1, &mut d2,
        );
        td = weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
        n_iter += 1;
    }

    finalize_result(
        provider,
        &medoids,
        weights,
        n_iter,
        "regime1_fast_pam1",
        converged,
    )
}

/// Batched-FasterPAM swap polish on an already-initialized provider and medoids.
pub fn batched_faster_pam_loop(
    provider: &DistanceProvider,
    medoids_init: &[usize],
    weights: &[f64],
    b_size: usize,
    tol: f64,
    max_iter: usize,
    rng: Option<&mut FastRng>,
    shuffle_non_medoids: bool,
    regime_name: &str,
    precomputed_state: Option<(Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>)>,
) -> SolveResult {
    let n = provider.n;
    let k = medoids_init.len();
    let mut meds = medoids_init.to_vec();
    let mut is_medoid = vec![false; n];
    for &m in &meds {
        is_medoid[m] = true;
    }

    let (mut n1, mut n2, mut d1, mut d2) = match precomputed_state {
        Some(s) => s,
        None => provider.nearest_two(&meds),
    };
    let mut td: f64 = weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
    let mut removal_losses = compute_removal_losses(&n1, &d1, &d2, weights, k);

    let mut non_medoids: Vec<usize> = (0..n).filter(|&i| !is_medoid[i]).collect();
    let num_non = non_medoids.len();
    if num_non == 0 {
        return finalize_result(provider, &meds, weights, 0, regime_name, true);
    }
    if shuffle_non_medoids {
        if let Some(r) = rng {
            r.shuffle(&mut non_medoids);
        }
    }

    let b_eff = b_size.max(1).min(num_non);
    let mut pos = 0usize;
    let mut non_improving_examined = 0usize;
    let mut sweeps = 0usize;
    let mut converged = false;
    let batches_per_sweep = (num_non + b_eff - 1) / b_eff;
    let max_batches = max_iter.max(1) * batches_per_sweep.max(1);

    for _ in 0..max_batches {
        let end = num_non.min(pos + b_eff);
        let batch = &non_medoids[pos..end];
        let (thresh, tie_tol) = pam_tolerances(tol, td);

        let (best_slot, best_cand, best_delta, d_winner) = provider.batched_swap_deltas(
            &meds,
            batch,
            &n1,
            &d1,
            &d2,
            weights,
            &removal_losses,
            tie_tol,
        );

        if best_slot >= 0 && best_delta < thresh {
            let bs = best_slot as usize;
            let bc = best_cand as usize;
            let m_out = meds[bs];
            if let Some(loc) = non_medoids[pos..end].iter().position(|&c| c == bc) {
                non_medoids[pos + loc] = m_out;
            }
            meds[bs] = bc;
            is_medoid[m_out] = false;
            is_medoid[bc] = true;

            refresh_nearest_two_after_swap(
                provider, &meds, bs, &d_winner, &mut n1, &mut n2, &mut d1, &mut d2,
            );
            td = weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
            removal_losses = compute_removal_losses(&n1, &d1, &d2, weights, k);
            non_improving_examined = 0;
        } else {
            non_improving_examined += batch.len();
        }

        if end == num_non {
            pos = 0;
            sweeps += 1;
        } else {
            pos = end;
        }

        if non_improving_examined >= num_non {
            converged = true;
            if sweeps == 0 {
                sweeps = 1;
            }
            break;
        }
        if sweeps >= max_iter {
            break;
        }
    }

    finalize_result(provider, &meds, weights, sweeps, regime_name, converged)
}

/// Fast small-`n` (`n <= 1024`) FasterPAM path matching `faster_pam_small_cpu` (`exact.py:4159-4203`).
pub fn faster_pam_small(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    rng: &mut FastRng,
    tol: f64,
    max_iter: usize,
    explicit_a3: bool,
) -> SolveResult {
    if explicit_a3 {
        let init_b = build_init(provider, k, weights);
        batched_faster_pam_loop(
            provider,
            &init_b,
            weights,
            64,
            tol,
            max_iter,
            None,
            false,
            "regime1_faster_pam_fast",
            None,
        )
    } else {
        let init_d1 = d1_seeding(provider, k, weights, rng, None, 0.05, Some(8));
        batched_faster_pam_loop(
            provider,
            &init_d1,
            weights,
            1,
            tol,
            max_iter,
            None,
            false,
            "regime1_faster_pam_fast",
            None,
        )
    }
}

/// Park & Jun (2009) weighted row-normalized initialization + alternating cluster 1-medoid updates.
pub fn park_jun(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    max_iter: usize,
) -> SolveResult {
    let n = provider.n;
    let row_sums = provider.row_sums();
    let w_eff: Vec<f64> = weights
        .iter()
        .zip(row_sums.iter())
        .map(|(&w, &rs)| if rs > 0.0 { w / rs } else { 0.0 })
        .collect();
    let v = provider.one_medoid_costs(&w_eff);

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut medoids: Vec<usize> = order[..k].to_vec();

    let mut converged = false;
    let mut n_iter = 0usize;

    for _ in 0..max_iter {
        let (labels, _, _, _) = if !provider.is_materialized()
            && n.saturating_mul(k) > 2_000_000
            && !provider.use_f32_gemm()
        {
            provider.nearest_two_blocked(&medoids)
        } else {
            provider.nearest_two(&medoids)
        };
        let mut new_medoids = medoids.clone();
        let mut clusters: Vec<Vec<usize>> = vec![Vec::new(); k];
        for (o, &lbl) in labels.iter().enumerate() {
            clusters[lbl].push(o);
        }

        for slot in 0..k {
            let members = &clusters[slot];
            let m_j = members.len();
            if m_j <= 1 {
                continue;
            }
            let mut best_local = 0usize;
            let mut best_cost = f64::INFINITY;
            if let Some(d_t) = provider.d_t_slice() {
                provider.add_evals((m_j * m_j) as u64);
                let costs: Vec<f64> = (0..m_j)
                    .into_par_iter()
                    .map(|col| {
                        let col_sl = &d_t[members[col] * n..(members[col] + 1) * n];
                        let mut cost = 0.0f64;
                        for &gr in members {
                            let w = weights[gr];
                            if w != 0.0 {
                                cost += w * col_sl[gr];
                            }
                        }
                        cost
                    })
                    .collect();
                for (col, &cost) in costs.iter().enumerate() {
                    if cost < best_cost {
                        best_cost = cost;
                        best_local = col;
                    }
                }
            } else if m_j <= 256 {
                let sub_d = provider.row_subset_cols(members, members);
                for col in 0..m_j {
                    let mut cost = 0.0f64;
                    for row in 0..m_j {
                        cost += weights[members[row]] * sub_d[row * m_j + col];
                    }
                    if cost < best_cost {
                        best_cost = cost;
                        best_local = col;
                    }
                }
            } else {
                const COL_TILE: usize = 64;
                const ROW_BLK: usize = 2048;
                for (chunk_idx, col_chunk) in members.chunks(COL_TILE).enumerate() {
                    let c_off = chunk_idx * COL_TILE;
                    let tb = col_chunk.len();
                    let mut chunk_costs = vec![0.0f64; tb];
                    for r0 in (0..m_j).step_by(ROW_BLK) {
                        let r1 = (r0 + ROW_BLK).min(m_j);
                        let tile = provider.row_subset_cols(&members[r0..r1], col_chunk);
                        for ri in 0..(r1 - r0) {
                            let w_r = weights[members[r0 + ri]];
                            if w_r == 0.0 {
                                continue;
                            }
                            let row_t = &tile[ri * tb..(ri + 1) * tb];
                            for cj in 0..tb {
                                chunk_costs[cj] += w_r * row_t[cj];
                            }
                        }
                    }
                    for (cj, &cost) in chunk_costs.iter().enumerate() {
                        if cost < best_cost {
                            best_cost = cost;
                            best_local = c_off + cj;
                        }
                    }
                }
            }
            new_medoids[slot] = members[best_local];
        }

        n_iter += 1;
        let mut old_s = medoids.clone();
        let mut new_s = new_medoids.clone();
        old_s.sort_unstable();
        new_s.sort_unstable();
        medoids = new_medoids;
        if old_s == new_s {
            converged = true;
            break;
        }
    }

    finalize_result(
        provider,
        &medoids,
        weights,
        n_iter,
        "baseline_park_jun",
        converged,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AssumptionClass, MetricKind, PrecisionMode};
    use crate::validation::ValidatedFeatures;

    #[test]
    fn pam_tolerances_clamp_matches_contract() {
        let (t1, tie1) = pam_tolerances(1e-15, 10.0);
        assert!((t1 - (-1e-13)).abs() <= 1e-25);
        assert!((tie1 - 1e-13).abs() <= 1e-25);

        let (t_tiny, tie_tiny) = pam_tolerances(1e-16, 10.0);
        assert!((t_tiny - (-1e-13)).abs() <= 1e-25);
        assert!(tie_tiny >= 1e-14 * 10.0);

        let (t2, tie2) = pam_tolerances(1e-4, 10.0);
        assert!((t2 - (-1e-3)).abs() <= 1e-15);
        assert!((tie2 - 1e-11).abs() <= 1e-23);

        let (t0, tie0) = pam_tolerances(0.0, 10.0);
        assert_eq!(t0, 0.0);
        assert!((tie0 - 1e-13).abs() <= 1e-25);

        for &td in &[0.1f64, 1.0, 100.0] {
            let scale = td.max(1.0);
            for &tol in &[0.0f64, 1e-18, 1e-14, 1e-9, 1e-3] {
                let (th, tie) = pam_tolerances(tol, td);
                assert!(tie >= 1e-14 * scale);
                if tol == 0.0 {
                    assert_eq!(th, 0.0);
                } else {
                    assert!(th <= -1e-14 * scale);
                }
            }
        }
    }

    #[test]
    fn classic_pam_and_park_jun_feature_tiled_vs_materialized_parity() {
        let n = 300usize;
        let d = 8usize;
        let k = 5usize;
        let mut rng = FastRng::from_seed(808);
        let x: Vec<f64> = (0..n * d).map(|_| rng.next_f64() * 2.0 - 1.0).collect();
        let weights: Vec<f64> = (0..n)
            .map(|i| if i % 6 == 0 { 0.0 } else { 1.0 + (i % 4) as f64 })
            .collect();

        for metric in [
            MetricKind::Euclidean,
            MetricKind::SqEuclidean,
            MetricKind::Manhattan,
            MetricKind::Cosine,
            MetricKind::Chebyshev,
        ] {
            let ac = if metric.is_strict_metric() {
                AssumptionClass::A1
            } else {
                AssumptionClass::A2
            };
            let mat = DistanceProvider::from_features(
                &ValidatedFeatures::F64 { data: x.clone(), n, d },
                metric,
                metric.is_strict_metric(),
                ac,
                false,
                PrecisionMode::F64,
                false,
                0.4,
            );
            let tiled = DistanceProvider::from_features(
                &ValidatedFeatures::F64 { data: x.clone(), n, d },
                metric,
                metric.is_strict_metric(),
                ac,
                true,
                PrecisionMode::F64,
                false,
                0.4,
            );
            assert!(mat.is_materialized());
            assert!(!tiled.is_materialized());

            for &tol in &[0.0, 1e-9] {
                let mut r_mat = FastRng::from_seed(42);
                let mut r_til = FastRng::from_seed(42);
                let res_mat = classic_pam(
                    &mat,
                    k,
                    &weights,
                    InitStrategy::Build,
                    tol,
                    20,
                    &mut r_mat,
                    Some(metric.is_strict_metric()),
                )
                .unwrap();
                let res_til = classic_pam(
                    &tiled,
                    k,
                    &weights,
                    InitStrategy::Build,
                    tol,
                    20,
                    &mut r_til,
                    Some(metric.is_strict_metric()),
                )
                .unwrap();
                assert_eq!(res_mat.medoid_indices, res_til.medoid_indices);
                assert!((res_mat.total_deviation - res_til.total_deviation).abs() <= 1e-11);
            }

            // Park & Jun with k=1 on n=300 so m_j = 300 > 256 exercises tiled cluster 1-medoid path
            let pj_mat_k1 = park_jun(&mat, 1, &weights, 10);
            let pj_til_k1 = park_jun(&tiled, 1, &weights, 10);
            assert_eq!(pj_mat_k1.medoid_indices, pj_til_k1.medoid_indices);
            assert!((pj_mat_k1.total_deviation - pj_til_k1.total_deviation).abs() <= 1e-10);

            let pj_mat = park_jun(&mat, k, &weights, 15);
            let pj_til = park_jun(&tiled, k, &weights, 15);
            assert_eq!(pj_mat.medoid_indices, pj_til.medoid_indices);
            assert!((pj_mat.total_deviation - pj_til.total_deviation).abs() <= 1e-10);
        }

        // Asymmetric Precomputed check for Park & Jun (is_metric = Some(false) / None)
        let n_a = 24usize;
        let mut d_asym = vec![0.0f64; n_a * n_a];
        for o in 0..n_a {
            for c in 0..n_a {
                if o != c {
                    d_asym[o * n_a + c] = ((o * 17 + c * 5) % 19) as f64 + 1.0;
                }
            }
        }
        let w_a = vec![1.0f64; n_a];
        let asym_prov = DistanceProvider::from_precomputed(&d_asym, n_a, false, AssumptionClass::A3);
        let pj_asym = park_jun(&asym_prov, 3, &w_a, 10);
        assert_eq!(pj_asym.medoid_indices.len(), 3);
        assert!(pj_asym.total_deviation.is_finite());
    }
}
