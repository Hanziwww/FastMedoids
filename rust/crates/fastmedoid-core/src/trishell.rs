// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Pillar 1: `TriShell-FastPAM1` (Mode B, bit-exact FastPAM1 parity) and
//! `TriShell-FasterPAM` (Mode A, mini-batch eager with piecewise `tau_eff` and adaptive bailout).

use rayon::prelude::*;

use crate::distance::{nearest_two_from_cols, DistanceProvider};
use crate::pam::{compute_removal_losses, finalize_result, pam_tolerances};
use crate::rng::FastRng;
use crate::simd::{
    l1_f64, linf_f64, trishell_eval_g_cosine_range, trishell_eval_g_l2_batch4,
    trishell_eval_g_l2_range, trishell_eval_owner_cosine_shells, trishell_eval_owner_l2_shells,
};
use crate::types::{MetricKind, SolveResult};

const MAX_SHELLS_PER_CLUSTER: usize = 16;

/// Per-cluster `16 * k` shell descriptors over positive-weight points (zero copy on clean clusters).
#[derive(Debug, Clone)]
pub struct TriShellShells {
    pub k: usize,
    pub n_pos: usize,
    pub x_dim: usize,
    pub is_cosine: bool,
    pub pos_idx: Vec<usize>,
    /// Optional local-client (`0..m`) -> global-provider (`0..n`) map for bipartite mode.
    pub client_map: Option<Vec<usize>>,
    /// Local client indices (`0..m`) per cluster when `client_map.is_some()`.
    pub cl_local_idx: Vec<Vec<usize>>,
    pub cl_orig_idx: Vec<Vec<usize>>,
    pub cl_w: Vec<Vec<f64>>,
    pub cl_d1: Vec<Vec<f64>>,
    pub cl_d2: Vec<Vec<f64>>,
    pub cl_rho1: Vec<Vec<f64>>,
    pub cl_rho2: Vec<Vec<f64>>,
    pub cl_x: Vec<Vec<f64>>,
    pub cl_zero: Vec<Vec<u8>>,
    pub cl_sh_start: Vec<usize>,
    pub cl_sh_end: Vec<usize>,
    pub cl_rho_max: Vec<f64>,
    pub cl_rho2_max: Vec<f64>,
    pub cl_rem_loss: Vec<f64>,
    pub sh_pt_start: Vec<usize>,
    pub sh_pt_end: Vec<usize>,
    pub sh_rho_min: Vec<f64>,
    pub sh_rho_max: Vec<f64>,
    pub sh_rho2_min: Vec<f64>,
    pub sh_rho2_max: Vec<f64>,
    pub sh_w: Vec<f64>,
    pub sh_tau1: Vec<f64>,
    pub sh_taup: Vec<f64>,
    pub sh_rem_loss: Vec<f64>,
}

impl TriShellShells {
    pub fn pack(
        provider: &DistanceProvider,
        pos_idx: Vec<usize>,
        n1: &[usize],
        d1: &[f64],
        d2: &[f64],
        rho1_all: &[f64],
        rho2_all: &[f64],
        weights: &[f64],
        k: usize,
    ) -> Self {
        Self::pack_with_map(
            provider,
            pos_idx,
            None,
            n1,
            d1,
            d2,
            rho1_all,
            rho2_all,
            weights,
            k,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pack_with_map(
        provider: &DistanceProvider,
        pos_idx: Vec<usize>,
        client_map: Option<Vec<usize>>,
        n1: &[usize],
        d1: &[f64],
        d2: &[f64],
        rho1_all: &[f64],
        rho2_all: &[f64],
        weights: &[f64],
        k: usize,
    ) -> Self {
        let n_pos = pos_idx.len();
        let cap_sh = MAX_SHELLS_PER_CLUSTER * k;
        let cl_sh_start: Vec<usize> = (0..k).map(|j| j * MAX_SHELLS_PER_CLUSTER).collect();
        let use_cl_x = !provider.is_precomputed && provider.d <= 64;
        let x_dim = if use_cl_x { provider.d } else { 0 };
        let is_cosine = provider.metric == MetricKind::Cosine;

        if n_pos == 0 {
            return Self {
                k,
                n_pos: 0,
                x_dim,
                is_cosine,
                pos_idx,
                client_map,
                cl_local_idx: vec![Vec::new(); k],
                cl_orig_idx: vec![Vec::new(); k],
                cl_w: vec![Vec::new(); k],
                cl_d1: vec![Vec::new(); k],
                cl_d2: vec![Vec::new(); k],
                cl_rho1: vec![Vec::new(); k],
                cl_rho2: vec![Vec::new(); k],
                cl_x: vec![Vec::new(); k],
                cl_zero: vec![Vec::new(); k],
                cl_sh_end: cl_sh_start.clone(),
                cl_sh_start,
                cl_rho_max: vec![0.0; k],
                cl_rho2_max: vec![0.0; k],
                cl_rem_loss: vec![0.0; k],
                sh_pt_start: vec![0; cap_sh],
                sh_pt_end: vec![0; cap_sh],
                sh_rho_min: vec![0.0; cap_sh],
                sh_rho_max: vec![0.0; cap_sh],
                sh_rho2_min: vec![0.0; cap_sh],
                sh_rho2_max: vec![0.0; cap_sh],
                sh_w: vec![0.0; cap_sh],
                sh_tau1: vec![0.0; cap_sh],
                sh_taup: vec![0.0; cap_sh],
                sh_rem_loss: vec![0.0; cap_sh],
            };
        }

        let mut counts = vec![0usize; k];
        for &o in &pos_idx {
            counts[n1[o]] += 1;
        }
        let mut cl_local_idx: Vec<Vec<usize>> = if client_map.is_some() {
            counts.iter().map(|&c| Vec::with_capacity(c)).collect()
        } else {
            vec![Vec::new(); k]
        };
        let mut cl_orig_idx: Vec<Vec<usize>> = counts.iter().map(|&c| Vec::with_capacity(c)).collect();
        if client_map.is_some() {
            for &li in &pos_idx {
                cl_local_idx[n1[li]].push(li);
            }
        } else {
            for &o in &pos_idx {
                cl_orig_idx[n1[o]].push(o);
            }
        }

        let mut cl_sh_end = cl_sh_start.clone();
        for j in 0..k {
            let b_j = if counts[j] > 0 {
                ((counts[j] + 31) / 32).clamp(1, MAX_SHELLS_PER_CLUSTER)
            } else {
                0
            };
            cl_sh_end[j] = cl_sh_start[j] + b_j;
        }

        let cl_w = vec![Vec::new(); k];
        let cl_d1 = vec![Vec::new(); k];
        let cl_d2 = vec![Vec::new(); k];
        let cl_rho1 = vec![Vec::new(); k];
        let cl_rho2 = vec![Vec::new(); k];
        let cl_x = vec![Vec::new(); k];
        let cl_zero = vec![Vec::new(); k];

        let mut shells = Self {
            k,
            n_pos,
            x_dim,
            is_cosine,
            pos_idx,
            client_map,
            cl_local_idx,
            cl_orig_idx,
            cl_w,
            cl_d1,
            cl_d2,
            cl_rho1,
            cl_rho2,
            cl_x,
            cl_zero,
            cl_sh_start,
            cl_sh_end,
            cl_rho_max: vec![0.0; k],
            cl_rho2_max: vec![0.0; k],
            cl_rem_loss: vec![0.0; k],
            sh_pt_start: vec![0; cap_sh],
            sh_pt_end: vec![0; cap_sh],
            sh_rho_min: vec![0.0; cap_sh],
            sh_rho_max: vec![0.0; cap_sh],
            sh_rho2_min: vec![0.0; cap_sh],
            sh_rho2_max: vec![0.0; cap_sh],
            sh_w: vec![0.0; cap_sh],
            sh_tau1: vec![0.0; cap_sh],
            sh_taup: vec![0.0; cap_sh],
            sh_rem_loss: vec![0.0; cap_sh],
        };

        let mut all_true = vec![true; k];
        let dummy_false = vec![false; k];
        if n_pos >= 4096 && k >= 2 {
            repack_clusters_par(
                &mut shells,
                provider,
                d1,
                d2,
                rho1_all,
                rho2_all,
                weights,
                &all_true,
                &dummy_false,
            );
        } else {
            repack_clusters_seq(
                &mut shells,
                provider,
                d1,
                d2,
                rho1_all,
                rho2_all,
                weights,
                &all_true,
                &dummy_false,
            );
        }
        let _ = &mut all_true;
        shells
    }

    /// Incrementally repack ONLY `dirty_g` / `dirty_h` clusters; clean clusters do ZERO work.
    pub fn repack_dirty(
        &mut self,
        provider: &DistanceProvider,
        n1: &[usize],
        d1: &[f64],
        d2: &[f64],
        rho1_all: &[f64],
        rho2_all: &[f64],
        weights: &[f64],
        dirty_g: &[bool],
        dirty_h: &[bool],
    ) {
        if self.n_pos == 0 {
            return;
        }
        let k = self.k;
        let has_dirty_g = dirty_g.iter().any(|&v| v);
        let dirty_g_cnt: usize = if has_dirty_g {
            (0..k).filter(|&j| dirty_g[j]).count()
        } else {
            0
        };
        let dirty_cnt: usize = (0..k).filter(|&j| dirty_g[j] || dirty_h[j]).count();
        if dirty_cnt == 0 {
            return;
        }

        if has_dirty_g {
            if self.client_map.is_some() {
                for j in 0..k {
                    if dirty_g[j] {
                        self.cl_local_idx[j].clear();
                    }
                }
                for &li in &self.pos_idx {
                    let j = n1[li];
                    if dirty_g[j] {
                        self.cl_local_idx[j].push(li);
                    }
                }
            } else {
                for j in 0..k {
                    if dirty_g[j] {
                        self.cl_orig_idx[j].clear();
                    }
                }
                for &o in &self.pos_idx {
                    let j = n1[o];
                    if dirty_g[j] {
                        self.cl_orig_idx[j].push(o);
                    }
                }
            }
        }

        if self.n_pos >= 8192 && dirty_g_cnt >= 2 {
            repack_clusters_par(
                self,
                provider,
                d1,
                d2,
                rho1_all,
                rho2_all,
                weights,
                dirty_g,
                dirty_h,
            );
        } else {
            repack_clusters_seq(
                self,
                provider,
                d1,
                d2,
                rho1_all,
                rho2_all,
                weights,
                dirty_g,
                dirty_h,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn repack_one_cluster(
    provider: &DistanceProvider,
    use_cl_x: bool,
    xd: usize,
    is_cosine: bool,
    client_map: Option<&[usize]>,
    d1: &[f64],
    d2: &[f64],
    rho1_all: &[f64],
    rho2_all: &[f64],
    weights: &[f64],
    is_dg: bool,
    is_dh: bool,
    pts_local: &mut Vec<usize>,
    pts: &mut Vec<usize>,
    cw: &mut Vec<f64>,
    cd1: &mut Vec<f64>,
    cd2: &mut Vec<f64>,
    cr1: &mut Vec<f64>,
    cr2: &mut Vec<f64>,
    cx: &mut Vec<f64>,
    cz: &mut Vec<u8>,
    cl_sh_start_j: usize,
    cl_sh_end_j: &mut usize,
    cl_rho_max_j: &mut f64,
    cl_rho2_max_j: &mut f64,
    cl_rem_loss_j: &mut f64,
    sh_pt_start: &mut [usize],
    sh_pt_end: &mut [usize],
    sh_rho_min: &mut [f64],
    sh_rho_max: &mut [f64],
    sh_rho2_min: &mut [f64],
    sh_rho2_max: &mut [f64],
    sh_w: &mut [f64],
    sh_tau1: &mut [f64],
    sh_taup: &mut [f64],
    sh_rem_loss: &mut [f64],
) {
    if is_dg {
        let m_j = if client_map.is_some() {
            pts_local.len()
        } else {
            pts.len()
        };
        let b_j = if m_j > 0 {
            ((m_j + 31) / 32).clamp(1, MAX_SHELLS_PER_CLUSTER)
        } else {
            0
        };
        *cl_sh_end_j = cl_sh_start_j + b_j;
        if m_j == 0 {
            if client_map.is_some() {
                pts.clear();
            }
            cw.clear();
            cd1.clear();
            cd2.clear();
            cr1.clear();
            cr2.clear();
            if use_cl_x {
                cx.clear();
                if is_cosine {
                    cz.clear();
                }
            }
            *cl_rho_max_j = 0.0;
            *cl_rho2_max_j = 0.0;
            *cl_rem_loss_j = 0.0;
            return;
        }
        if let Some(cmap) = client_map {
            if m_j > 1 {
                pts_local.sort_unstable_by(|&a, &b| rho1_all[a].total_cmp(&rho1_all[b]));
            }
            pts.resize(m_j, 0);
            cw.resize(m_j, 0.0);
            cd1.resize(m_j, 0.0);
            cd2.resize(m_j, 0.0);
            cr1.resize(m_j, 0.0);
            cr2.resize(m_j, 0.0);
            for (off, &li) in pts_local.iter().enumerate() {
                pts[off] = cmap[li];
                cw[off] = weights[li];
                cd1[off] = d1[li];
                cd2[off] = d2[li];
                cr1[off] = rho1_all[li];
                cr2[off] = rho2_all[li];
            }
        } else {
            if m_j > 1 {
                pts.sort_unstable_by(|&a, &b| rho1_all[a].total_cmp(&rho1_all[b]));
            }
            cw.resize(m_j, 0.0);
            cd1.resize(m_j, 0.0);
            cd2.resize(m_j, 0.0);
            cr1.resize(m_j, 0.0);
            cr2.resize(m_j, 0.0);
            for (off, &o) in pts.iter().enumerate() {
                cw[off] = weights[o];
                cd1[off] = d1[o];
                cd2[off] = d2[o];
                cr1[off] = rho1_all[o];
                cr2[off] = rho2_all[o];
            }
        }
        if use_cl_x {
            cx.resize(m_j * xd, 0.0);
            if is_cosine {
                let prep = provider.cosine.as_ref().unwrap();
                cz.resize(m_j, 0);
                for (off, &o) in pts.iter().enumerate() {
                    cx[off * xd..(off + 1) * xd].copy_from_slice(prep.row(o));
                    cz[off] = u8::from(prep.zero_mask[o]);
                }
            } else {
                for (off, &o) in pts.iter().enumerate() {
                    cx[off * xd..(off + 1) * xd]
                        .copy_from_slice(&provider.x_f64[o * xd..(o + 1) * xd]);
                }
            }
        }
    } else if is_dh {
        let m_j = pts.len();
        if m_j == 0 {
            *cl_rho_max_j = 0.0;
            *cl_rho2_max_j = 0.0;
            *cl_rem_loss_j = 0.0;
            return;
        }
        let idx_slice: &[usize] = if client_map.is_some() {
            pts_local.as_slice()
        } else {
            pts.as_slice()
        };
        for (off, &li) in idx_slice.iter().enumerate() {
            cd2[off] = d2[li];
            cr2[off] = rho2_all[li];
        }
    } else {
        return;
    }

    let m_j = pts.len();
    let b_j = *cl_sh_end_j - cl_sh_start_j;
    let mut c_rho_max = 0.0f64;
    let mut c_rho2_max = 0.0f64;
    let mut c_rem = 0.0f64;
    let upd_r1 = is_dg;

    for b in 0..b_j {
        let pt_s = (b * m_j) / b_j;
        let pt_e = ((b + 1) * m_j) / b_j;
        sh_pt_start[b] = pt_s;
        sh_pt_end[b] = pt_e;

        if upd_r1 {
            sh_rho_min[b] = cr1[pt_s];
            sh_rho_max[b] = cr1[pt_e - 1];
            if sh_rho_max[b] > c_rho_max {
                c_rho_max = sh_rho_max[b];
            }
        }

        let mut r2_min = f64::INFINITY;
        let mut r2_max = 0.0f64;
        let mut rem = 0.0f64;
        if upd_r1 {
            let mut w_sum = 0.0f64;
            let mut t1 = 0.0f64;
            let mut tp = 0.0f64;
            for pos in pt_s..pt_e {
                let w_o = cw[pos];
                let r1_o = cr1[pos];
                let r2_o = cr2[pos];
                let d1_o = cd1[pos];
                let d2_o = cd2[pos];
                if r2_o < r2_min {
                    r2_min = r2_o;
                }
                if r2_o > r2_max {
                    r2_max = r2_o;
                }
                w_sum += w_o;
                t1 += w_o * r1_o;
                tp += w_o * d1_o;
                rem += w_o * (d2_o - d1_o);
            }
            sh_w[b] = w_sum;
            sh_tau1[b] = t1;
            sh_taup[b] = tp;
        } else {
            for pos in pt_s..pt_e {
                let r2_o = cr2[pos];
                if r2_o < r2_min {
                    r2_min = r2_o;
                }
                if r2_o > r2_max {
                    r2_max = r2_o;
                }
                rem += cw[pos] * (cd2[pos] - cd1[pos]);
            }
        }
        sh_rho2_min[b] = r2_min;
        sh_rho2_max[b] = r2_max;
        sh_rem_loss[b] = rem;
        if r2_max > c_rho2_max {
            c_rho2_max = r2_max;
        }
        c_rem += rem;
    }
    if upd_r1 {
        *cl_rho_max_j = c_rho_max;
    }
    *cl_rho2_max_j = c_rho2_max;
    *cl_rem_loss_j = c_rem;
}

#[allow(clippy::too_many_arguments)]
fn repack_clusters_seq(
    shells: &mut TriShellShells,
    provider: &DistanceProvider,
    d1: &[f64],
    d2: &[f64],
    rho1_all: &[f64],
    rho2_all: &[f64],
    weights: &[f64],
    dirty_g: &[bool],
    dirty_h: &[bool],
) {
    let use_cl_x = !provider.is_precomputed && provider.d <= 64;
    let xd = shells.x_dim;
    let is_cosine = shells.is_cosine;
    let client_map = shells.client_map.as_deref();
    let k = shells.k;
    for j in 0..k {
        if !dirty_g[j] && !dirty_h[j] {
            continue;
        }
        let s0 = j * MAX_SHELLS_PER_CLUSTER;
        let s1 = s0 + MAX_SHELLS_PER_CLUSTER;
        repack_one_cluster(
            provider,
            use_cl_x,
            xd,
            is_cosine,
            client_map,
            d1,
            d2,
            rho1_all,
            rho2_all,
            weights,
            dirty_g[j],
            dirty_h[j],
            &mut shells.cl_local_idx[j],
            &mut shells.cl_orig_idx[j],
            &mut shells.cl_w[j],
            &mut shells.cl_d1[j],
            &mut shells.cl_d2[j],
            &mut shells.cl_rho1[j],
            &mut shells.cl_rho2[j],
            &mut shells.cl_x[j],
            &mut shells.cl_zero[j],
            shells.cl_sh_start[j],
            &mut shells.cl_sh_end[j],
            &mut shells.cl_rho_max[j],
            &mut shells.cl_rho2_max[j],
            &mut shells.cl_rem_loss[j],
            &mut shells.sh_pt_start[s0..s1],
            &mut shells.sh_pt_end[s0..s1],
            &mut shells.sh_rho_min[s0..s1],
            &mut shells.sh_rho_max[s0..s1],
            &mut shells.sh_rho2_min[s0..s1],
            &mut shells.sh_rho2_max[s0..s1],
            &mut shells.sh_w[s0..s1],
            &mut shells.sh_tau1[s0..s1],
            &mut shells.sh_taup[s0..s1],
            &mut shells.sh_rem_loss[s0..s1],
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn repack_clusters_par(
    shells: &mut TriShellShells,
    provider: &DistanceProvider,
    d1: &[f64],
    d2: &[f64],
    rho1_all: &[f64],
    rho2_all: &[f64],
    weights: &[f64],
    dirty_g: &[bool],
    dirty_h: &[bool],
) {
    let use_cl_x = !provider.is_precomputed && provider.d <= 64;
    let xd = shells.x_dim;
    let is_cosine = shells.is_cosine;
    let client_map = shells.client_map.as_deref();
    let cl_sh_start = &shells.cl_sh_start;

    shells
        .cl_local_idx
        .par_iter_mut()
        .zip(shells.cl_orig_idx.par_iter_mut())
        .zip(shells.cl_w.par_iter_mut())
        .zip(shells.cl_d1.par_iter_mut())
        .zip(shells.cl_d2.par_iter_mut())
        .zip(shells.cl_rho1.par_iter_mut())
        .zip(shells.cl_rho2.par_iter_mut())
        .zip(shells.cl_x.par_iter_mut())
        .zip(shells.cl_zero.par_iter_mut())
        .zip(shells.cl_sh_end.par_iter_mut())
        .zip(shells.cl_rho_max.par_iter_mut())
        .zip(shells.cl_rho2_max.par_iter_mut())
        .zip(shells.cl_rem_loss.par_iter_mut())
        .zip(shells.sh_pt_start.par_chunks_mut(MAX_SHELLS_PER_CLUSTER))
        .zip(shells.sh_pt_end.par_chunks_mut(MAX_SHELLS_PER_CLUSTER))
        .zip(shells.sh_rho_min.par_chunks_mut(MAX_SHELLS_PER_CLUSTER))
        .zip(shells.sh_rho_max.par_chunks_mut(MAX_SHELLS_PER_CLUSTER))
        .zip(shells.sh_rho2_min.par_chunks_mut(MAX_SHELLS_PER_CLUSTER))
        .zip(shells.sh_rho2_max.par_chunks_mut(MAX_SHELLS_PER_CLUSTER))
        .zip(shells.sh_w.par_chunks_mut(MAX_SHELLS_PER_CLUSTER))
        .zip(shells.sh_tau1.par_chunks_mut(MAX_SHELLS_PER_CLUSTER))
        .zip(shells.sh_taup.par_chunks_mut(MAX_SHELLS_PER_CLUSTER))
        .zip(shells.sh_rem_loss.par_chunks_mut(MAX_SHELLS_PER_CLUSTER))
        .enumerate()
        .for_each(
            |(
                j,
                (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    (
                                                        (
                                                            (
                                                                (
                                                                    (
                                                                        (
                                                                            (
                                                                                (
                                                                                    (
                                                                                        (
                                                                                            (
                                                                                                (
                                                                                                    (pts_loc, pts),
                                                                                                    cw,
                                                                                                ),
                                                                                                cd1,
                                                                                            ),
                                                                                            cd2,
                                                                                        ),
                                                                                        cr1,
                                                                                    ),
                                                                                    cr2,
                                                                                ),
                                                                                cx,
                                                                            ),
                                                                            cz,
                                                                        ),
                                                                        sh_end_j,
                                                                    ),
                                                                    rmax_j,
                                                                ),
                                                                r2max_j,
                                                            ),
                                                            rem_j,
                                                        ),
                                                        s_ps,
                                                    ),
                                                    s_pe,
                                                ),
                                                s_rmin,
                                            ),
                                            s_rmax,
                                        ),
                                        s_r2min,
                                    ),
                                    s_r2max,
                                ),
                                s_w,
                            ),
                            s_t1,
                        ),
                        s_tp,
                    ),
                    s_rem,
                ),
            )| {
                if !dirty_g[j] && !dirty_h[j] {
                    return;
                }
                repack_one_cluster(
                    provider,
                    use_cl_x,
                    xd,
                    is_cosine,
                    client_map,
                    d1,
                    d2,
                    rho1_all,
                    rho2_all,
                    weights,
                    dirty_g[j],
                    dirty_h[j],
                    pts_loc,
                    pts,
                    cw,
                    cd1,
                    cd2,
                    cr1,
                    cr2,
                    cx,
                    cz,
                    cl_sh_start[j],
                    sh_end_j,
                    rmax_j,
                    r2max_j,
                    rem_j,
                    s_ps,
                    s_pe,
                    s_rmin,
                    s_rmax,
                    s_r2min,
                    s_r2max,
                    s_w,
                    s_t1,
                    s_tp,
                    s_rem,
                );
            },
        );
}

/// Evaluate shell-based `(g_lb, h_lb)` bounds for candidate `c` against cluster `j`.
#[inline]
fn eval_cluster_shell_lb(
    shells: &TriShellShells,
    j: usize,
    r_j: f64,
    p: u8,
    eps_scale: f64,
    need_g: bool,
) -> (f64, f64, bool) {
    if shells.cl_orig_idx[j].is_empty() {
        return (0.0, 0.0, true);
    }
    let c_rmax = shells.cl_rho_max[j];
    let c_r2max = shells.cl_rho2_max[j];
    let eps_c = eps_scale * r_j.max(c_rmax).max(1.0);
    let eps_own_c = eps_scale * r_j.max(c_rmax).max(c_r2max).max(1.0);

    let zero_steal = r_j >= 2.0 * c_rmax + eps_c;
    if zero_steal && r_j >= c_rmax + c_r2max + eps_own_c {
        return (0.0, shells.cl_rem_loss[j], true);
    }

    if !need_g && zero_steal {
        let mut h_sum = 0.0f64;
        for sh in shells.cl_sh_start[j]..shells.cl_sh_end[j] {
            let s_rmax = shells.sh_rho_max[sh];
            let s_r2max = shells.sh_rho2_max[sh];
            let eps_own = eps_scale * r_j.max(s_rmax).max(s_r2max).max(1.0);
            if r_j >= s_rmax + s_r2max + eps_own {
                h_sum += shells.sh_rem_loss[sh];
            } else if r_j >= s_rmax + eps_own {
                let s_r2min = shells.sh_rho2_min[sh];
                let s_w = shells.sh_w[sh];
                let mut d_under = (r_j - s_rmax - eps_own).max(0.0);
                let (d2_min, d2_max) = if p == 2 {
                    d_under *= d_under;
                    (s_r2min * s_r2min, s_r2max * s_r2max)
                } else {
                    (s_r2min, s_r2max)
                };
                let gap2 = (d2_max - d_under).max(0.0);
                let c2 = shells.sh_rem_loss[sh] - s_w * gap2;
                let c3 = s_w * d_under.min(d2_min) - shells.sh_taup[sh];
                h_sum += 0.0f64.max(c2).max(c3);
            }
        }
        return (0.0, h_sum, true);
    }

    let mut g_sum = 0.0f64;
    let mut h_sum = 0.0f64;
    for sh in shells.cl_sh_start[j]..shells.cl_sh_end[j] {
        let s_rmin = shells.sh_rho_min[sh];
        let s_rmax = shells.sh_rho_max[sh];
        let s_r2min = shells.sh_rho2_min[sh];
        let s_r2max = shells.sh_rho2_max[sh];
        let s_w = shells.sh_w[sh];

        let eps_own = eps_scale * r_j.max(s_rmax).max(s_r2max).max(1.0);
        let fast_hlb = r_j >= s_rmax + s_r2max + eps_own;
        if !need_g && fast_hlb {
            h_sum += shells.sh_rem_loss[sh];
            continue;
        }

        let eps_s = eps_scale * r_j.max(s_rmax).max(1.0);
        let r_lo = (r_j - eps_s).max(0.0);
        let r_hi = r_j + eps_s;

        let lb_s = if zero_steal || r_j >= 2.0 * s_rmax + eps_s {
            0.0
        } else if r_j <= 2.0 * s_rmin - eps_s {
            let v = if p == 1 {
                (s_w * r_lo - 2.0 * shells.sh_tau1[sh]).max(-s_w * r_hi)
            } else {
                s_w * r_j * r_j
                    - 2.0 * r_j * shells.sh_tau1[sh]
                    - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s) * s_w
            };
            v.min(0.0)
        } else {
            let psi_max = if p == 1 {
                (r_lo - 2.0 * s_rmax).max(-r_hi)
            } else {
                (r_j * r_j
                    - 2.0 * r_j * s_rmax
                    - eps_s * (2.0 * s_rmax + 2.0 * r_j + eps_s))
                    .min(0.0)
            };
            (-shells.sh_taup[sh]).max(s_w * psi_max).min(0.0)
        };

        let hlb_s = if fast_hlb {
            shells.sh_rem_loss[sh]
        } else if r_j >= s_rmax + eps_own {
            let mut d_under = (r_j - s_rmax - eps_own).max(0.0);
            let (d2_min, d2_max) = if p == 2 {
                d_under *= d_under;
                (s_r2min * s_r2min, s_r2max * s_r2max)
            } else {
                (s_r2min, s_r2max)
            };
            let gap2 = (d2_max - d_under).max(0.0);
            let c2 = shells.sh_rem_loss[sh] - s_w * gap2;
            let c3 = s_w * d_under.min(d2_min) - shells.sh_taup[sh];
            lb_s.max(c2).max(c3)
        } else {
            lb_s
        };

        g_sum += lb_s;
        h_sum += hlb_s;
    }

    (g_sum, h_sum, zero_steal)
}

/// Incrementally update `g_lb_mat`, `h_lb_mat`, `g_cache`, `g_state` (stored candidate-major `[c * k + j]`).
fn compute_lb_split(
    r_cand_med: &[f64],
    cands: &[usize],
    is_medoid: &[bool],
    p: u8,
    eps_scale: f64,
    shells: &TriShellShells,
    g_lb_mat: &mut [f64],
    h_lb_mat: &mut [f64],
    g_cache: &mut [f64],
    g_state: &mut [u8],
    dirty_g: &[bool],
    dirty_h: &[bool],
    m_out: isize,
    full_init: bool,
) {
    let k = shells.k;
    if k == 0 || cands.is_empty() {
        return;
    }
    let n = r_cand_med.len() / k;
    let dirty_h_idx: Vec<usize> = if full_init {
        (0..k).collect()
    } else {
        (0..k).filter(|&j| dirty_h[j]).collect()
    };
    if !full_init && dirty_h_idx.is_empty() && m_out < 0 {
        return;
    }

    if !full_init && m_out >= 0 {
        let mo = m_out as usize;
        if !is_medoid[mo] {
            let off_mo = mo * k;
            for j in 0..k {
                let (g_v, h_v, zs) =
                    eval_cluster_shell_lb(shells, j, r_cand_med[j * n + mo], p, eps_scale, true);
                h_lb_mat[off_mo + j] = h_v;
                g_lb_mat[off_mo + j] = g_v;
                if zs {
                    g_cache[off_mo + j] = 0.0;
                    g_state[off_mo + j] = 1;
                } else {
                    g_state[off_mo + j] = 0;
                }
            }
        }
    }

    if dirty_h_idx.is_empty() {
        return;
    }

    let total_dirty_work = dirty_h_idx.len() * cands.len();
    if total_dirty_work >= 8_192 && n >= 1024 {
        let chunk_c = ((n + 7) / 8).max(512);
        let chunk_elems = chunk_c * k;
        g_lb_mat
            .par_chunks_mut(chunk_elems)
            .zip(h_lb_mat.par_chunks_mut(chunk_elems))
            .zip(g_cache.par_chunks_mut(chunk_elems))
            .zip(g_state.par_chunks_mut(chunk_elems))
            .enumerate()
            .for_each(|(bi, (((glb_c, hlb_c), gc_c), gs_c))| {
                let r0 = bi * chunk_c;
                let len = glb_c.len() / k;
                let med_slice = &is_medoid[r0..r0 + len];
                for &j in &dirty_h_idx {
                    let upd_g = full_init || dirty_g[j];
                    let rc_c = &r_cand_med[j * n + r0..j * n + r0 + len];
                    if shells.cl_orig_idx[j].is_empty() {
                        for idx in 0..len {
                            let out_i = idx * k + j;
                            if med_slice[idx] {
                                if upd_g {
                                    gs_c[out_i] = 0;
                                }
                                continue;
                            }
                            hlb_c[out_i] = 0.0;
                            if upd_g {
                                glb_c[out_i] = 0.0;
                                gc_c[out_i] = 0.0;
                                gs_c[out_i] = 1;
                            }
                        }
                        continue;
                    }
                    if !upd_g {
                        let c_rmax = shells.cl_rho_max[j];
                        let c_r2max = shells.cl_rho2_max[j];
                        let c_rem = shells.cl_rem_loss[j];
                        let sh_s = shells.cl_sh_start[j];
                        let sh_e = shells.cl_sh_end[j];
                        let b_j = (sh_e - sh_s).min(MAX_SHELLS_PER_CLUSTER);
                        let mut s_rmax_a = [0.0f64; MAX_SHELLS_PER_CLUSTER];
                        let mut s_r2min_a = [0.0f64; MAX_SHELLS_PER_CLUSTER];
                        let mut s_r2max_a = [0.0f64; MAX_SHELLS_PER_CLUSTER];
                        let mut s_w_a = [0.0f64; MAX_SHELLS_PER_CLUSTER];
                        let mut s_taup_a = [0.0f64; MAX_SHELLS_PER_CLUSTER];
                        let mut s_rem_a = [0.0f64; MAX_SHELLS_PER_CLUSTER];
                        for b in 0..b_j {
                            let sh = sh_s + b;
                            s_rmax_a[b] = shells.sh_rho_max[sh];
                            s_r2min_a[b] = shells.sh_rho2_min[sh];
                            s_r2max_a[b] = shells.sh_rho2_max[sh];
                            s_w_a[b] = shells.sh_w[sh];
                            s_taup_a[b] = shells.sh_taup[sh];
                            s_rem_a[b] = shells.sh_rem_loss[sh];
                        }
                        let zs_thr = 2.0 * c_rmax;
                        let own_thr = c_rmax + c_r2max;
                        for idx in 0..len {
                            if med_slice[idx] {
                                continue;
                            }
                            let r_j = rc_c[idx];
                            let eps_c = eps_scale * r_j.max(c_rmax).max(1.0);
                            let eps_own_c = eps_scale * r_j.max(c_rmax).max(c_r2max).max(1.0);
                            let zero_steal = r_j >= zs_thr + eps_c;
                            let out_i = idx * k + j;
                            if zero_steal && r_j >= own_thr + eps_own_c {
                                hlb_c[out_i] = c_rem;
                            } else if zero_steal {
                                let mut h_sum = 0.0f64;
                                for b in 0..b_j {
                                    let s_rmax = s_rmax_a[b];
                                    let s_r2max = s_r2max_a[b];
                                    let eps_own = eps_scale * r_j.max(s_rmax).max(s_r2max).max(1.0);
                                    if r_j >= s_rmax + s_r2max + eps_own {
                                        h_sum += s_rem_a[b];
                                    } else if r_j >= s_rmax + eps_own {
                                        let s_r2min = s_r2min_a[b];
                                        let s_w = s_w_a[b];
                                        let mut d_under = (r_j - s_rmax - eps_own).max(0.0);
                                        let (d2_min, d2_max) = if p == 2 {
                                            d_under *= d_under;
                                            (s_r2min * s_r2min, s_r2max * s_r2max)
                                        } else {
                                            (s_r2min, s_r2max)
                                        };
                                        let gap2 = (d2_max - d_under).max(0.0);
                                        let c2 = s_rem_a[b] - s_w * gap2;
                                        let c3 = s_w * d_under.min(d2_min) - s_taup_a[b];
                                        h_sum += 0.0f64.max(c2).max(c3);
                                    }
                                }
                                hlb_c[out_i] = h_sum;
                            } else {
                                let (_, h_v, _) = eval_cluster_shell_lb(shells, j, r_j, p, eps_scale, false);
                                hlb_c[out_i] = h_v;
                            }
                        }
                    } else {
                        for idx in 0..len {
                            let out_i = idx * k + j;
                            if med_slice[idx] {
                                gs_c[out_i] = 0;
                                continue;
                            }
                            let (g_v, h_v, zs) = eval_cluster_shell_lb(shells, j, rc_c[idx], p, eps_scale, true);
                            hlb_c[out_i] = h_v;
                            glb_c[out_i] = g_v;
                            if zs {
                                gc_c[out_i] = 0.0;
                                gs_c[out_i] = 1;
                            } else {
                                gs_c[out_i] = 0;
                            }
                        }
                    }
                }
            });
    } else {
        for &j in &dirty_h_idx {
            let upd_g = full_init || dirty_g[j];
            let rc_j = &r_cand_med[j * n..(j + 1) * n];
            for &c in cands {
                let out_i = c * k + j;
                let (g_v, h_v, zs) = eval_cluster_shell_lb(shells, j, rc_j[c], p, eps_scale, upd_g);
                h_lb_mat[out_i] = h_v;
                if upd_g {
                    g_lb_mat[out_i] = g_v;
                    if zs {
                        g_cache[out_i] = 0.0;
                        g_state[out_i] = 1;
                    } else {
                        g_state[out_i] = 0;
                    }
                }
            }
        }
    }
}

/// Aggregate `(k, cands.len())` lower bounds into preallocated `lb_out` via `prefix_g[i] + suffix_g[i] + h_lb[i]` (NEVER `total_g - g_lb[i]`).
fn aggregate_lb_batch_into(
    g_lb_mat: &[f64],
    h_lb_mat: &[f64],
    k: usize,
    cands: &[usize],
    lb_out: &mut Vec<f64>,
    pref: &mut Vec<f64>,
    suff: &mut Vec<f64>,
) {
    let m_c = cands.len();
    lb_out.resize(k * m_c, 0.0);
    if k == 0 || m_c == 0 {
        return;
    }
    pref.resize(k, 0.0);
    suff.resize(k, 0.0);
    for (idx, &c) in cands.iter().enumerate() {
        let base = c * k;
        let g_row = &g_lb_mat[base..base + k];
        let h_row = &h_lb_mat[base..base + k];
        pref[0] = 0.0;
        for j in 1..k {
            pref[j] = pref[j - 1] + g_row[j - 1];
        }
        suff[k - 1] = 0.0;
        for j in (0..(k - 1)).rev() {
            suff[j] = suff[j + 1] + g_row[j + 1];
        }
        for i in 0..k {
            lb_out[i * m_c + idx] = (pref[i] + suff[i]) + h_row[i];
        }
    }
}

/// Aggregate `(k, cands.len())` lower bounds via `prefix_g[i] + suffix_g[i] + h_lb[i]` (NEVER `total_g - g_lb[i]`).
fn aggregate_lb_batch(
    g_lb_mat: &[f64],
    h_lb_mat: &[f64],
    k: usize,
    cands: &[usize],
) -> Vec<f64> {
    let mut lb_out = Vec::new();
    let mut pref = Vec::new();
    let mut suff = Vec::new();
    aggregate_lb_batch_into(g_lb_mat, h_lb_mat, k, cands, &mut lb_out, &mut pref, &mut suff);
    lb_out
}

/// Aggregate `(k, m_t)` lower bounds stored row-major `[ti * k + j]` into `[j * m_t + ti]`
/// via `prefix_g[i] + suffix_g[i] + h_lb[i]`, avoiding `(0..m_t).collect()` allocations.
fn aggregate_lb_tile_into(
    g_lb_t: &[f64],
    h_lb_t: &[f64],
    k: usize,
    m_t: usize,
    lb_out: &mut Vec<f64>,
    pref: &mut Vec<f64>,
    suff: &mut Vec<f64>,
) {
    lb_out.resize(k * m_t, 0.0);
    if k == 0 || m_t == 0 {
        return;
    }
    pref.resize(k, 0.0);
    suff.resize(k, 0.0);
    for ti in 0..m_t {
        let base = ti * k;
        let g_row = &g_lb_t[base..base + k];
        let h_row = &h_lb_t[base..base + k];
        pref[0] = 0.0;
        for j in 1..k {
            pref[j] = pref[j - 1] + g_row[j - 1];
        }
        suff[k - 1] = 0.0;
        for j in (0..(k - 1)).rev() {
            suff[j] = suff[j + 1] + g_row[j + 1];
        }
        for i in 0..k {
            lb_out[i * m_t + ti] = (pref[i] + suff[i]) + h_row[i];
        }
    }
}

/// Parallelized tile lower-bound aggregation using hoisted `lb_row_tmp` scratch (`[ti * k + i]` -> `[i * m_t + ti]`).
fn aggregate_lb_tile_par_into(
    g_lb_t: &[f64],
    h_lb_t: &[f64],
    k: usize,
    m_t: usize,
    lb_out: &mut Vec<f64>,
    lb_row_tmp: &mut Vec<f64>,
    pref: &mut Vec<f64>,
    suff: &mut Vec<f64>,
) {
    if m_t.saturating_mul(k) < 8192 || k == 0 || m_t == 0 {
        aggregate_lb_tile_into(g_lb_t, h_lb_t, k, m_t, lb_out, pref, suff);
        return;
    }
    lb_out.resize(k * m_t, 0.0);
    lb_row_tmp.resize(m_t * k, 0.0);
    lb_row_tmp[..m_t * k]
        .par_chunks_mut(k)
        .enumerate()
        .for_each_init(
            || (vec![0.0f64; k], vec![0.0f64; k]),
            |(p_buf, s_buf), (ti, out_row)| {
                let base = ti * k;
                let g_row = &g_lb_t[base..base + k];
                let h_row = &h_lb_t[base..base + k];
                p_buf[0] = 0.0;
                for j in 1..k {
                    p_buf[j] = p_buf[j - 1] + g_row[j - 1];
                }
                s_buf[k - 1] = 0.0;
                for j in (0..(k - 1)).rev() {
                    s_buf[j] = s_buf[j + 1] + g_row[j + 1];
                }
                for i in 0..k {
                    out_row[i] = (p_buf[i] + s_buf[i]) + h_row[i];
                }
            },
        );
    let tmp_ref = &lb_row_tmp[..m_t * k];
    lb_out[..k * m_t]
        .par_chunks_mut(m_t)
        .enumerate()
        .for_each(|(i, dst)| {
            for ti in 0..m_t {
                dst[ti] = tmp_ref[ti * k + i];
            }
        });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum4_local_m256d(
    a0: std::arch::x86_64::__m256d,
    a1: std::arch::x86_64::__m256d,
    a2: std::arch::x86_64::__m256d,
    a3: std::arch::x86_64::__m256d,
) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    let t01 = _mm256_hadd_pd(a0, a1);
    let t23 = _mm256_hadd_pd(a2, a3);
    let lo = _mm256_permute2f128_pd(t01, t23, 0x20);
    let hi = _mm256_permute2f128_pd(t01, t23, 0x31);
    _mm256_add_pd(lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn l2_sq_1x4_avx2(
    px: *const f64,
    c0: *const f64,
    c1: *const f64,
    c2: *const f64,
    c3: *const f64,
    d: usize,
) -> (f64, f64, f64, f64) {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();
    let mut u = 0usize;
    while u + 4 <= d {
        let xv = _mm256_loadu_pd(px.add(u));
        let d0 = _mm256_sub_pd(xv, _mm256_loadu_pd(c0.add(u)));
        let d1 = _mm256_sub_pd(xv, _mm256_loadu_pd(c1.add(u)));
        let d2 = _mm256_sub_pd(xv, _mm256_loadu_pd(c2.add(u)));
        let d3 = _mm256_sub_pd(xv, _mm256_loadu_pd(c3.add(u)));
        acc0 = _mm256_fmadd_pd(d0, d0, acc0);
        acc1 = _mm256_fmadd_pd(d1, d1, acc1);
        acc2 = _mm256_fmadd_pd(d2, d2, acc2);
        acc3 = _mm256_fmadd_pd(d3, d3, acc3);
        u += 4;
    }
    let mut out = [0.0f64; 4];
    _mm256_storeu_pd(out.as_mut_ptr(), hsum4_local_m256d(acc0, acc1, acc2, acc3));
    let mut s0 = out[0];
    let mut s1 = out[1];
    let mut s2 = out[2];
    let mut s3 = out[3];
    while u < d {
        let xv = *px.add(u);
        let d0 = xv - *c0.add(u);
        let d1 = xv - *c1.add(u);
        let d2 = xv - *c2.add(u);
        let d3 = xv - *c3.add(u);
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        u += 1;
    }
    (s0, s1, s2, s3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn l2_sq_2x4_avx2_vec(
    a0: *const f64,
    a1: *const f64,
    c0: *const f64,
    c1: *const f64,
    c2: *const f64,
    c3: *const f64,
    d: usize,
) -> (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d) {
    use std::arch::x86_64::*;
    let mut acc00 = _mm256_setzero_pd();
    let mut acc01 = _mm256_setzero_pd();
    let mut acc02 = _mm256_setzero_pd();
    let mut acc03 = _mm256_setzero_pd();
    let mut acc10 = _mm256_setzero_pd();
    let mut acc11 = _mm256_setzero_pd();
    let mut acc12 = _mm256_setzero_pd();
    let mut acc13 = _mm256_setzero_pd();
    let mut u = 0usize;
    while u + 4 <= d {
        let va0 = _mm256_loadu_pd(a0.add(u));
        let va1 = _mm256_loadu_pd(a1.add(u));

        let vb0 = _mm256_loadu_pd(c0.add(u));
        let d00 = _mm256_sub_pd(va0, vb0);
        let d10 = _mm256_sub_pd(va1, vb0);
        acc00 = _mm256_fmadd_pd(d00, d00, acc00);
        acc10 = _mm256_fmadd_pd(d10, d10, acc10);

        let vb1 = _mm256_loadu_pd(c1.add(u));
        let d01 = _mm256_sub_pd(va0, vb1);
        let d11 = _mm256_sub_pd(va1, vb1);
        acc01 = _mm256_fmadd_pd(d01, d01, acc01);
        acc11 = _mm256_fmadd_pd(d11, d11, acc11);

        let vb2 = _mm256_loadu_pd(c2.add(u));
        let d02 = _mm256_sub_pd(va0, vb2);
        let d12 = _mm256_sub_pd(va1, vb2);
        acc02 = _mm256_fmadd_pd(d02, d02, acc02);
        acc12 = _mm256_fmadd_pd(d12, d12, acc12);

        let vb3 = _mm256_loadu_pd(c3.add(u));
        let d03 = _mm256_sub_pd(va0, vb3);
        let d13 = _mm256_sub_pd(va1, vb3);
        acc03 = _mm256_fmadd_pd(d03, d03, acc03);
        acc13 = _mm256_fmadd_pd(d13, d13, acc13);

        u += 4;
    }
    let mut v0 = hsum4_local_m256d(acc00, acc01, acc02, acc03);
    let mut v1 = hsum4_local_m256d(acc10, acc11, acc12, acc13);
    if u < d {
        let mut s0 = [0.0f64; 4];
        let mut s1 = [0.0f64; 4];
        _mm256_storeu_pd(s0.as_mut_ptr(), v0);
        _mm256_storeu_pd(s1.as_mut_ptr(), v1);
        while u < d {
            let va0 = *a0.add(u);
            let va1 = *a1.add(u);
            let b0 = *c0.add(u);
            let b1 = *c1.add(u);
            let b2 = *c2.add(u);
            let b3 = *c3.add(u);
            let d00 = va0 - b0;
            let d10 = va1 - b0;
            s0[0] += d00 * d00;
            s1[0] += d10 * d10;
            let d01 = va0 - b1;
            let d11 = va1 - b1;
            s0[1] += d01 * d01;
            s1[1] += d11 * d11;
            let d02 = va0 - b2;
            let d12 = va1 - b2;
            s0[2] += d02 * d02;
            s1[2] += d12 * d12;
            let d03 = va0 - b3;
            let d13 = va1 - b3;
            s0[3] += d03 * d03;
            s1[3] += d13 * d13;
            u += 1;
        }
        v0 = _mm256_loadu_pd(s0.as_ptr());
        v1 = _mm256_loadu_pd(s1.as_ptr());
    }
    (v0, v1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_owner_l2_shells_batch4_avx2(
    cl_x: &[f64],
    _co: &[usize],
    cw: &[f64],
    cd1: &[f64],
    cd2: &[f64],
    cr1: &[f64],
    cr2: &[f64],
    sh_pt_start: &[usize],
    sh_pt_end: &[usize],
    sh_rho_min: &[f64],
    sh_rho_max: &[f64],
    sh_rho2_min: &[f64],
    sh_rho2_max: &[f64],
    sh_rem_loss: &[f64],
    sh_s: usize,
    sh_e: usize,
    x_all: &[f64],
    d: usize,
    sq_mode: bool,
    eps_scale: f64,
    cands: [usize; 4],
    r_slots: [f64; 4],
    m: usize,
) -> ([f64; 4], u64) {
    use std::arch::x86_64::*;
    let mut h_vals = [0.0f64; 4];
    let mut ev = 0u64;
    let p0 = x_all.as_ptr().add(cands[0] * d);
    let p1 = x_all.as_ptr().add(cands[1] * d);
    let p2 = x_all.as_ptr().add(cands[2] * d);
    let p3 = x_all.as_ptr().add(cands[3] * d);
    let cl_ptr = cl_x.as_ptr();
    let zero_v = _mm256_setzero_pd();

    for sh in sh_s..sh_e {
        let s_rmin = sh_rho_min[sh];
        let s_rmax = sh_rho_max[sh];
        let s_r2min = sh_rho2_min[sh];
        let s_r2max = sh_rho2_max[sh];
        let mut pruned = [true; 4];
        let mut thr = [f64::INFINITY; 4];
        let mut thr_min = f64::INFINITY;
        let mut thr_max = f64::NEG_INFINITY;
        let mut any_active = false;
        let mut all_active_4 = m == 4;
        for i in 0..m {
            let r_i = r_slots[i];
            let eps_sh = eps_scale * r_i.max(s_rmax).max(s_r2max).max(1.0);
            if r_i >= s_rmax + s_r2max + eps_sh {
                h_vals[i] += sh_rem_loss[sh];
                all_active_4 = false;
            } else {
                pruned[i] = false;
                let t = r_i - eps_sh;
                thr[i] = t;
                if t < thr_min {
                    thr_min = t;
                }
                if t > thr_max {
                    thr_max = t;
                }
                any_active = true;
            }
        }
        if !any_active {
            continue;
        }
        let pt_s = sh_pt_start[sh];
        let pt_e = sh_pt_end[sh];
        let mut h_acc = _mm256_setzero_pd();
        let mut pos = pt_s;

        if all_active_4 && s_rmin + s_r2min > thr_max {
            ev += ((pt_e - pt_s) as u64) * 4;
            while pos + 2 <= pt_e {
                let (v0, v1) = l2_sq_2x4_avx2_vec(
                    cl_ptr.add(pos * d),
                    cl_ptr.add((pos + 1) * d),
                    p0,
                    p1,
                    p2,
                    p3,
                    d,
                );
                let vc0 = _mm256_max_pd(v0, zero_v);
                let vc1 = _mm256_max_pd(v1, zero_v);
                let d_oc0 = if sq_mode { vc0 } else { _mm256_sqrt_pd(vc0) };
                let d_oc1 = if sq_mode { vc1 } else { _mm256_sqrt_pd(vc1) };

                let d2_0 = _mm256_set1_pd(cd2[pos]);
                let d1_0 = _mm256_set1_pd(cd1[pos]);
                let w_0 = _mm256_set1_pd(cw[pos]);

                let d2_1 = _mm256_set1_pd(cd2[pos + 1]);
                let d1_1 = _mm256_set1_pd(cd1[pos + 1]);
                let w_1 = _mm256_set1_pd(cw[pos + 1]);

                h_acc = _mm256_fmadd_pd(
                    w_0,
                    _mm256_sub_pd(_mm256_min_pd(d_oc0, d2_0), d1_0),
                    h_acc,
                );
                h_acc = _mm256_fmadd_pd(
                    w_1,
                    _mm256_sub_pd(_mm256_min_pd(d_oc1, d2_1), d1_1),
                    h_acc,
                );
                pos += 2;
            }
            if pos < pt_e {
                let (sq0, sq1, sq2, sq3) = l2_sq_1x4_avx2(cl_ptr.add(pos * d), p0, p1, p2, p3, d);
                let vc = _mm256_max_pd(_mm256_setr_pd(sq0, sq1, sq2, sq3), zero_v);
                let d_oc = if sq_mode { vc } else { _mm256_sqrt_pd(vc) };
                let d2_v = _mm256_set1_pd(cd2[pos]);
                let d1_v = _mm256_set1_pd(cd1[pos]);
                h_acc = _mm256_fmadd_pd(
                    _mm256_set1_pd(cw[pos]),
                    _mm256_sub_pd(_mm256_min_pd(d_oc, d2_v), d1_v),
                    h_acc,
                );
            }
            let mut sh_out = [0.0f64; 4];
            _mm256_storeu_pd(sh_out.as_mut_ptr(), h_acc);
            h_vals[0] += sh_out[0];
            h_vals[1] += sh_out[1];
            h_vals[2] += sh_out[2];
            h_vals[3] += sh_out[3];
            continue;
        }

        let thr_v = _mm256_setr_pd(thr[0], thr[1], thr[2], thr[3]);
        let np_mask = _mm256_castsi256_pd(_mm256_setr_epi64x(
            if !pruned[0] { -1 } else { 0 },
            if !pruned[1] { -1 } else { 0 },
            if !pruned[2] { -1 } else { 0 },
            if !pruned[3] { -1 } else { 0 },
        ));
        while pos + 2 <= pt_e {
            let sr0 = cr1[pos] + cr2[pos];
            let sr1 = cr1[pos + 1] + cr2[pos + 1];
            let need0 = sr0 > thr_min;
            let need1 = sr1 > thr_min;
            if !need0 && !need1 {
                let comb_rem = cw[pos] * (cd2[pos] - cd1[pos])
                    + cw[pos + 1] * (cd2[pos + 1] - cd1[pos + 1]);
                let rem_v = _mm256_and_pd(np_mask, _mm256_set1_pd(comb_rem));
                h_acc = _mm256_add_pd(h_acc, rem_v);
                pos += 2;
                continue;
            }
            if need0 && need1 {
                let (v0, v1) = l2_sq_2x4_avx2_vec(
                    cl_ptr.add(pos * d),
                    cl_ptr.add((pos + 1) * d),
                    p0,
                    p1,
                    p2,
                    p3,
                    d,
                );
                let vc0 = _mm256_max_pd(v0, zero_v);
                let vc1 = _mm256_max_pd(v1, zero_v);
                let d_oc0 = if sq_mode { vc0 } else { _mm256_sqrt_pd(vc0) };
                let d_oc1 = if sq_mode { vc1 } else { _mm256_sqrt_pd(vc1) };

                let d2_0 = _mm256_set1_pd(cd2[pos]);
                let d1_0 = _mm256_set1_pd(cd1[pos]);
                let w_0 = _mm256_set1_pd(cw[pos]);

                let d2_1 = _mm256_set1_pd(cd2[pos + 1]);
                let d1_1 = _mm256_set1_pd(cd1[pos + 1]);
                let w_1 = _mm256_set1_pd(cw[pos + 1]);

                let ne0 = _mm256_and_pd(
                    np_mask,
                    _mm256_cmp_pd(_mm256_set1_pd(sr0), thr_v, _CMP_GT_OQ),
                );
                let ne1 = _mm256_and_pd(
                    np_mask,
                    _mm256_cmp_pd(_mm256_set1_pd(sr1), thr_v, _CMP_GT_OQ),
                );
                ev += ((_mm256_movemask_pd(ne0) as u32).count_ones()
                    + (_mm256_movemask_pd(ne1) as u32).count_ones()) as u64;

                let eff0 = _mm256_blendv_pd(d2_0, _mm256_min_pd(d_oc0, d2_0), ne0);
                let eff1 = _mm256_blendv_pd(d2_1, _mm256_min_pd(d_oc1, d2_1), ne1);
                if all_active_4 {
                    h_acc = _mm256_fmadd_pd(w_0, _mm256_sub_pd(eff0, d1_0), h_acc);
                    h_acc = _mm256_fmadd_pd(w_1, _mm256_sub_pd(eff1, d1_1), h_acc);
                } else {
                    let c0 = _mm256_and_pd(np_mask, _mm256_mul_pd(w_0, _mm256_sub_pd(eff0, d1_0)));
                    let c1 = _mm256_and_pd(np_mask, _mm256_mul_pd(w_1, _mm256_sub_pd(eff1, d1_1)));
                    h_acc = _mm256_add_pd(h_acc, _mm256_add_pd(c0, c1));
                }
                pos += 2;
                continue;
            }
            let act_pos = if need0 { pos } else { pos + 1 };
            let prn_pos = if need0 { pos + 1 } else { pos };
            let prn_rem = cw[prn_pos] * (cd2[prn_pos] - cd1[prn_pos]);
            let (sq0, sq1, sq2, sq3) = l2_sq_1x4_avx2(cl_ptr.add(act_pos * d), p0, p1, p2, p3, d);
            let vc = _mm256_max_pd(_mm256_setr_pd(sq0, sq1, sq2, sq3), zero_v);
            let d_oc = if sq_mode { vc } else { _mm256_sqrt_pd(vc) };
            let sr = cr1[act_pos] + cr2[act_pos];
            let ne = _mm256_and_pd(
                np_mask,
                _mm256_cmp_pd(_mm256_set1_pd(sr), thr_v, _CMP_GT_OQ),
            );
            ev += (_mm256_movemask_pd(ne) as u32).count_ones() as u64;
            let d2_v = _mm256_set1_pd(cd2[act_pos]);
            let d1_v = _mm256_set1_pd(cd1[act_pos]);
            let eff = _mm256_blendv_pd(d2_v, _mm256_min_pd(d_oc, d2_v), ne);
            let c_act = _mm256_mul_pd(_mm256_set1_pd(cw[act_pos]), _mm256_sub_pd(eff, d1_v));
            let comb = _mm256_and_pd(np_mask, _mm256_add_pd(c_act, _mm256_set1_pd(prn_rem)));
            h_acc = _mm256_add_pd(h_acc, comb);
            pos += 2;
        }
        if pos < pt_e {
            let sr = cr1[pos] + cr2[pos];
            if sr <= thr_min {
                let rem_v = _mm256_and_pd(
                    np_mask,
                    _mm256_set1_pd(cw[pos] * (cd2[pos] - cd1[pos])),
                );
                h_acc = _mm256_add_pd(h_acc, rem_v);
            } else {
                let (sq0, sq1, sq2, sq3) = l2_sq_1x4_avx2(cl_ptr.add(pos * d), p0, p1, p2, p3, d);
                let vc = _mm256_max_pd(_mm256_setr_pd(sq0, sq1, sq2, sq3), zero_v);
                let d_oc = if sq_mode { vc } else { _mm256_sqrt_pd(vc) };
                let ne = _mm256_and_pd(
                    np_mask,
                    _mm256_cmp_pd(_mm256_set1_pd(sr), thr_v, _CMP_GT_OQ),
                );
                ev += (_mm256_movemask_pd(ne) as u32).count_ones() as u64;
                let d2_v = _mm256_set1_pd(cd2[pos]);
                let d1_v = _mm256_set1_pd(cd1[pos]);
                let eff = _mm256_blendv_pd(d2_v, _mm256_min_pd(d_oc, d2_v), ne);
                let contrib = _mm256_and_pd(
                    np_mask,
                    _mm256_mul_pd(_mm256_set1_pd(cw[pos]), _mm256_sub_pd(eff, d1_v)),
                );
                h_acc = _mm256_add_pd(h_acc, contrib);
            }
        }
        let mut sh_out = [0.0f64; 4];
        _mm256_storeu_pd(sh_out.as_mut_ptr(), h_acc);
        for i in 0..m {
            h_vals[i] += sh_out[i];
        }
    }
    (h_vals, ev)
}

/// Evaluate exact `h_slot(c)` for a batch of 1..=4 candidates sharing the same owner cluster `slot`.
fn eval_owner_l2_shells_batch4(
    provider: &DistanceProvider,
    shells: &TriShellShells,
    slot: usize,
    cands_in: &[(f64, usize, f64)], // (lb_v, c, r_slot)
    eps_scale: f64,
) -> ([f64; 4], u64) {
    let m = cands_in.len().min(4);
    let mut h_out = [0.0f64; 4];
    if m == 0 || shells.cl_orig_idx[slot].is_empty() {
        return (h_out, 0);
    }

    let c_rmax = shells.cl_rho_max[slot];
    let c_r2max = shells.cl_rho2_max[slot];
    let mut active_cands = [cands_in[0].1; 4];
    let mut active_r = [cands_in[0].2; 4];
    let mut active_pos = [0usize; 4];
    let mut n_act = 0usize;
    for i in 0..m {
        let (_, c, r_s) = cands_in[i];
        let eps_own_c = eps_scale * r_s.max(c_rmax).max(c_r2max).max(1.0);
        if r_s >= c_rmax + c_r2max + eps_own_c {
            h_out[i] = shells.cl_rem_loss[slot];
        } else {
            active_cands[n_act] = c;
            active_r[n_act] = r_s;
            active_pos[n_act] = i;
            n_act += 1;
        }
    }
    if n_act == 0 {
        return (h_out, 0);
    }
    if n_act == 1 {
        let idx = active_pos[0];
        let (hv, ev) = eval_owner_candidate(provider, shells, slot, active_cands[0], active_r[0], eps_scale);
        h_out[idx] = hv;
        return (h_out, ev);
    }
    for j in n_act..4 {
        active_cands[j] = active_cands[0];
        active_r[j] = active_r[0];
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            let sh_s = shells.cl_sh_start[slot];
            let sh_e = shells.cl_sh_end[slot];
            let d = shells.x_dim;
            let sq_mode = provider.metric == MetricKind::SqEuclidean;
            let (vals, ev) = unsafe {
                eval_owner_l2_shells_batch4_avx2(
                    &shells.cl_x[slot],
                    &shells.cl_orig_idx[slot],
                    &shells.cl_w[slot],
                    &shells.cl_d1[slot],
                    &shells.cl_d2[slot],
                    &shells.cl_rho1[slot],
                    &shells.cl_rho2[slot],
                    &shells.sh_pt_start,
                    &shells.sh_pt_end,
                    &shells.sh_rho_min,
                    &shells.sh_rho_max,
                    &shells.sh_rho2_min,
                    &shells.sh_rho2_max,
                    &shells.sh_rem_loss,
                    sh_s,
                    sh_e,
                    &provider.x_f64,
                    d,
                    sq_mode,
                    eps_scale,
                    active_cands,
                    active_r,
                    n_act,
                )
            };
            for j in 0..n_act {
                h_out[active_pos[j]] = vals[j];
            }
            return (h_out, ev);
        }
    }

    let mut tot_ev = 0u64;
    for j in 0..n_act {
        let idx = active_pos[j];
        let (hv, ev) = eval_owner_candidate(provider, shells, slot, active_cands[j], active_r[j], eps_scale);
        h_out[idx] = hv;
        tot_ev += ev;
    }
    (h_out, tot_ev)
}

/// Evaluate exact `h_slot(c)` for a single candidate `c`, respecting owner-cluster invariants.
fn eval_owner_candidate(
    provider: &DistanceProvider,
    shells: &TriShellShells,
    slot: usize,
    c: usize,
    r_slot: f64,
    eps_scale: f64,
) -> (f64, u64) {
    let m_slot = shells.cl_orig_idx[slot].len();
    if m_slot == 0 {
        return (0.0, 0);
    }
    let eps_own_c =
        eps_scale * r_slot.max(shells.cl_rho_max[slot]).max(shells.cl_rho2_max[slot]).max(1.0);
    if r_slot >= shells.cl_rho_max[slot] + shells.cl_rho2_max[slot] + eps_own_c {
        return (shells.cl_rem_loss[slot], 0);
    }

    let sh_s = shells.cl_sh_start[slot];
    let sh_e = shells.cl_sh_end[slot];
    let has_cl_x = !shells.cl_x[slot].is_empty();
    let d = shells.x_dim;

    if has_cl_x {
        match provider.metric {
            MetricKind::Euclidean | MetricKind::SqEuclidean => {
                let xc = &provider.x_f64[c * d..(c + 1) * d];
                return trishell_eval_owner_l2_shells(
                    &shells.cl_x[slot],
                    &shells.cl_orig_idx[slot],
                    &shells.cl_w[slot],
                    &shells.cl_d1[slot],
                    &shells.cl_d2[slot],
                    &shells.cl_rho1[slot],
                    &shells.cl_rho2[slot],
                    &shells.sh_pt_start,
                    &shells.sh_pt_end,
                    &shells.sh_rho_max,
                    &shells.sh_rho2_max,
                    &shells.sh_rem_loss,
                    sh_s,
                    sh_e,
                    r_slot,
                    eps_scale,
                    d,
                    c,
                    xc,
                    provider.metric == MetricKind::SqEuclidean,
                );
            }
            MetricKind::Cosine => {
                let prep = provider.cosine.as_ref().unwrap();
                let zc = prep.zero_mask[c];
                let uc = prep.row(c);
                return trishell_eval_owner_cosine_shells(
                    &shells.cl_x[slot],
                    &shells.cl_orig_idx[slot],
                    &shells.cl_zero[slot],
                    &shells.cl_w[slot],
                    &shells.cl_d1[slot],
                    &shells.cl_d2[slot],
                    &shells.cl_rho1[slot],
                    &shells.cl_rho2[slot],
                    &shells.sh_pt_start,
                    &shells.sh_pt_end,
                    &shells.sh_rho_max,
                    &shells.sh_rho2_max,
                    &shells.sh_rem_loss,
                    sh_s,
                    sh_e,
                    r_slot,
                    eps_scale,
                    d,
                    c,
                    zc,
                    uc,
                );
            }
            _ => {}
        }
    }

    let mut h_val = 0.0f64;
    let mut ev = 0u64;
    let co = &shells.cl_orig_idx[slot];
    let cw = &shells.cl_w[slot];
    let cd1 = &shells.cl_d1[slot];
    let cd2 = &shells.cl_d2[slot];
    let cr1 = &shells.cl_rho1[slot];
    let cr2 = &shells.cl_rho2[slot];
    let cx = &shells.cl_x[slot];
    for sh in sh_s..sh_e {
        let eps_sh =
            eps_scale * r_slot.max(shells.sh_rho_max[sh]).max(shells.sh_rho2_max[sh]).max(1.0);
        if r_slot >= shells.sh_rho_max[sh] + shells.sh_rho2_max[sh] + eps_sh {
            h_val += shells.sh_rem_loss[sh];
            continue;
        }
        let pt_s = shells.sh_pt_start[sh];
        let pt_e = shells.sh_pt_end[sh];
        let thr_sh = r_slot - eps_sh;
        if !has_cl_x {
            for pos in pt_s..pt_e {
                if cr1[pos] + cr2[pos] <= thr_sh {
                    h_val += cw[pos] * (cd2[pos] - cd1[pos]);
                } else {
                    let d_oc = provider.pair_raw_f64(co[pos], c);
                    ev += 1;
                    h_val += cw[pos] * (d_oc.min(cd2[pos]) - cd1[pos]);
                }
            }
            continue;
        }
        let xc = &provider.x_f64[c * d..(c + 1) * d];
        match provider.metric {
            MetricKind::Manhattan => {
                for pos in pt_s..pt_e {
                    if cr1[pos] + cr2[pos] <= thr_sh {
                        h_val += cw[pos] * (cd2[pos] - cd1[pos]);
                    } else {
                        let d_oc = if co[pos] == c {
                            0.0
                        } else {
                            l1_f64(&cx[pos * d..(pos + 1) * d], xc)
                        };
                        ev += 1;
                        h_val += cw[pos] * (d_oc.min(cd2[pos]) - cd1[pos]);
                    }
                }
            }
            MetricKind::Chebyshev => {
                for pos in pt_s..pt_e {
                    if cr1[pos] + cr2[pos] <= thr_sh {
                        h_val += cw[pos] * (cd2[pos] - cd1[pos]);
                    } else {
                        let d_oc = if co[pos] == c {
                            0.0
                        } else {
                            linf_f64(&cx[pos * d..(pos + 1) * d], xc)
                        };
                        ev += 1;
                        h_val += cw[pos] * (d_oc.min(cd2[pos]) - cd1[pos]);
                    }
                }
            }
            _ => unreachable!(),
        }
    }
    (h_val, ev)
}

/// Evaluate exact non-owner `g_j(c)` for uncached `c` using `lo_j` strictly on non-owner clusters.
fn eval_nonowner_candidate(
    provider: &DistanceProvider,
    shells: &TriShellShells,
    j: usize,
    c: usize,
    r_j: f64,
    eps_scale: f64,
) -> (f64, u64) {
    let co = &shells.cl_orig_idx[j];
    let e_j = co.len();
    if e_j == 0 {
        return (0.0, 0);
    }
    let eps_j = eps_scale * r_j.max(shells.cl_rho_max[j]).max(1.0);
    let thr = 0.5 * (r_j - eps_j);
    let lo = shells.cl_rho1[j].partition_point(|&r| r <= thr);
    if lo >= e_j {
        return (0.0, 0);
    }
    let cw = &shells.cl_w[j];
    let cd1 = &shells.cl_d1[j];
    let mut g_val = 0.0f64;
    if shells.cl_x[j].is_empty() {
        for pos in lo..e_j {
            let d_oc = provider.pair_raw_f64(co[pos], c);
            if d_oc < cd1[pos] {
                g_val += cw[pos] * (d_oc - cd1[pos]);
            }
        }
        return (g_val, (e_j - lo) as u64);
    }

    let d = shells.x_dim;
    let cx = &shells.cl_x[j];
    match provider.metric {
        MetricKind::Cosine => {
            let prep = provider.cosine.as_ref().unwrap();
            let zc = prep.zero_mask[c];
            let uc = prep.row(c);
            g_val = trishell_eval_g_cosine_range(
                cx,
                co,
                &shells.cl_zero[j],
                cw,
                cd1,
                lo,
                e_j,
                d,
                c,
                zc,
                uc,
            );
        }
        MetricKind::Euclidean | MetricKind::SqEuclidean => {
            let xc = &provider.x_f64[c * d..(c + 1) * d];
            g_val = trishell_eval_g_l2_range(
                cx,
                co,
                cw,
                cd1,
                lo,
                e_j,
                d,
                c,
                xc,
                provider.metric == MetricKind::SqEuclidean,
            );
        }
        MetricKind::Manhattan => {
            let xc = &provider.x_f64[c * d..(c + 1) * d];
            for pos in lo..e_j {
                let d_oc = if co[pos] == c {
                    0.0
                } else {
                    l1_f64(&cx[pos * d..(pos + 1) * d], xc)
                };
                if d_oc < cd1[pos] {
                    g_val += cw[pos] * (d_oc - cd1[pos]);
                }
            }
        }
        MetricKind::Chebyshev => {
            let xc = &provider.x_f64[c * d..(c + 1) * d];
            for pos in lo..e_j {
                let d_oc = if co[pos] == c {
                    0.0
                } else {
                    linf_f64(&cx[pos * d..(pos + 1) * d], xc)
                };
                if d_oc < cd1[pos] {
                    g_val += cw[pos] * (d_oc - cd1[pos]);
                }
            }
        }
        MetricKind::Precomputed => unreachable!(),
    }
    (g_val, (e_j - lo) as u64)
}

/// Evaluate exact swap deltas for `b_cands` in `slot`, caching `g_cache` cleanly.
/// `cache_idx`: `None` => `cache_row = c_local`; `Some(loc)` => `cache_row = loc[idx]`.
/// `r_stride`: `n` (self-space) or `n_cand` (bipartite).
/// `cand_global`: `None` => `c_global = c_local`; `Some(map)` => `c_global = map[c_local]`.
#[allow(clippy::too_many_arguments)]
fn eval_slot_batch(
    provider: &DistanceProvider,
    shells: &TriShellShells,
    slot: usize,
    b_cands: &[usize],
    cache_idx: Option<&[usize]>,
    r_cand_med: &[f64],
    r_stride: usize,
    cand_global: Option<&[usize]>,
    eps_scale: f64,
    g_cache: &mut [f64],
    g_state: &mut [u8],
    anchor_h_cache: Option<&[(usize, f64)]>,
) -> (Vec<f64>, u64) {
    let m_b = b_cands.len();
    let k = shells.k;
    if m_b == 0 {
        return (Vec::new(), 0);
    }

    let m_slot = shells.cl_orig_idx[slot].len();
    let mut tot_eval = 0u64;
    let mut delta_vals = vec![0.0f64; m_b];

    // 1. Evaluate h_slot for b_cands
    if m_b >= 4 && m_b * m_slot >= 16_384 {
        let h_results: Vec<(f64, u64)> = b_cands
            .par_iter()
            .map(|&c_local| {
                let c_global = cand_global.map_or(c_local, |map| map[c_local]);
                if let Some(anc) = anchor_h_cache {
                    if let Some(&(_, hv)) = anc.iter().find(|&&(orig, _)| orig == c_global) {
                        return (hv, 0);
                    }
                }
                let r_slot = r_cand_med[slot * r_stride + c_local];
                eval_owner_candidate(provider, shells, slot, c_global, r_slot, eps_scale)
            })
            .collect();
        for (idx, &(hv, ev)) in h_results.iter().enumerate() {
            delta_vals[idx] = hv;
            tot_eval += ev;
        }
    } else {
        for (idx, &c_local) in b_cands.iter().enumerate() {
            let c_global = cand_global.map_or(c_local, |map| map[c_local]);
            let (hv, ev) = if let Some(anc) = anchor_h_cache {
                if let Some(&(_, cached_hv)) = anc.iter().find(|&&(orig, _)| orig == c_global) {
                    (cached_hv, 0)
                } else {
                    let r_slot = r_cand_med[slot * r_stride + c_local];
                    eval_owner_candidate(provider, shells, slot, c_global, r_slot, eps_scale)
                }
            } else {
                let r_slot = r_cand_med[slot * r_stride + c_local];
                eval_owner_candidate(provider, shells, slot, c_global, r_slot, eps_scale)
            };
            delta_vals[idx] = hv;
            tot_eval += ev;
        }
    }

    // 2. Collect ALL uncached non-owner (j, c_local, cache_row) tasks in ONE flat batch
    let mut uncached_tasks: Vec<(usize, usize, usize)> = Vec::new();
    for j in 0..k {
        if j == slot {
            continue;
        }
        for (idx, &c_local) in b_cands.iter().enumerate() {
            let cache_row = cache_idx.map_or(c_local, |loc| loc[idx]);
            if g_state[cache_row * k + j] == 0 {
                uncached_tasks.push((j, c_local, cache_row));
            }
        }
    }

    if !uncached_tasks.is_empty() {
        let est_work = uncached_tasks.len() * (shells.n_pos / k.max(1)).max(1);
        if uncached_tasks.len() >= 4 && est_work >= 16_384 {
            let ch_sz = (uncached_tasks.len() / 12).max(1);
            let g_res: Vec<Vec<(usize, usize, f64, u64)>> = uncached_tasks
                .par_chunks(ch_sz)
                .map(|ch| {
                    let mut out = Vec::with_capacity(ch.len());
                    for &(j, c_local, cache_row) in ch {
                        let c_global = cand_global.map_or(c_local, |map| map[c_local]);
                        let r_j = r_cand_med[j * r_stride + c_local];
                        let (gv, ev) =
                            eval_nonowner_candidate(provider, shells, j, c_global, r_j, eps_scale);
                        out.push((j, cache_row, gv, ev));
                    }
                    out
                })
                .collect();
            for chunk in g_res {
                for (j, cache_row, gv, ev) in chunk {
                    g_cache[cache_row * k + j] = gv;
                    g_state[cache_row * k + j] = 1;
                    tot_eval += ev;
                }
            }
        } else {
            for &(j, c_local, cache_row) in &uncached_tasks {
                let c_global = cand_global.map_or(c_local, |map| map[c_local]);
                let r_j = r_cand_med[j * r_stride + c_local];
                let (gv, ev) =
                    eval_nonowner_candidate(provider, shells, j, c_global, r_j, eps_scale);
                g_cache[cache_row * k + j] = gv;
                g_state[cache_row * k + j] = 1;
                tot_eval += ev;
            }
        }
    }

    for (idx, &c_local) in b_cands.iter().enumerate() {
        let cache_row = cache_idx.map_or(c_local, |loc| loc[idx]);
        let gc = &g_cache[cache_row * k..(cache_row + 1) * k];
        let mut s = 0.0f64;
        for j in 0..k {
            if j != slot {
                s += gc[j];
            }
        }
        delta_vals[idx] += s;
    }

    if !provider.is_precomputed {
        for (idx, &c_local) in b_cands.iter().enumerate() {
            if r_cand_med[slot * r_stride + c_local] == 0.0 {
                delta_vals[idx] = 0.0;
            }
        }
    }

    (delta_vals, tot_eval)
}

/// Tiled Mode B variant of `eval_slot_batch` using hoisted scratch and per-tile `uncached_js` /
/// sorted `nz_js` index lists to eliminate `O(k)` inner scans.
#[allow(clippy::too_many_arguments)]
fn eval_slot_batch_tiled(
    provider: &DistanceProvider,
    shells: &TriShellShells,
    slot: usize,
    b_cands: &[usize],
    b_loc_idx: &[usize],
    r_cand_med: &[f64],
    r_stride: usize,
    cand_global: Option<&[usize]>,
    eps_scale: f64,
    g_cache: &mut [f64],
    g_state: &mut [u8],
    uncached_js: &mut [Vec<usize>],
    nz_js: &mut [Vec<usize>],
    anchor_h_cache: Option<&[(usize, f64)]>,
    delta_vals: &mut Vec<f64>,
    uncached_tasks: &mut Vec<(usize, usize, usize)>,
) -> u64 {
    let m_b = b_cands.len();
    let k = shells.k;
    delta_vals.clear();
    if m_b == 0 {
        return 0;
    }

    let m_slot = shells.cl_orig_idx[slot].len();
    let mut tot_eval = 0u64;
    delta_vals.resize(m_b, 0.0);

    // 1. Evaluate h_slot for b_cands
    if m_b >= 4 && m_b * m_slot >= 16_384 {
        let h_results: Vec<(f64, u64)> = b_cands
            .par_iter()
            .map(|&c_local| {
                let c_global = cand_global.map_or(c_local, |map| map[c_local]);
                if let Some(anc) = anchor_h_cache {
                    if let Some(&(_, hv)) = anc.iter().find(|&&(orig, _)| orig == c_global) {
                        return (hv, 0);
                    }
                }
                let r_slot = r_cand_med[slot * r_stride + c_local];
                eval_owner_candidate(provider, shells, slot, c_global, r_slot, eps_scale)
            })
            .collect();
        for (idx, &(hv, ev)) in h_results.iter().enumerate() {
            delta_vals[idx] = hv;
            tot_eval += ev;
        }
    } else {
        for (idx, &c_local) in b_cands.iter().enumerate() {
            let c_global = cand_global.map_or(c_local, |map| map[c_local]);
            let (hv, ev) = if let Some(anc) = anchor_h_cache {
                if let Some(&(_, cached_hv)) = anc.iter().find(|&&(orig, _)| orig == c_global) {
                    (cached_hv, 0)
                } else {
                    let r_slot = r_cand_med[slot * r_stride + c_local];
                    eval_owner_candidate(provider, shells, slot, c_global, r_slot, eps_scale)
                }
            } else {
                let r_slot = r_cand_med[slot * r_stride + c_local];
                eval_owner_candidate(provider, shells, slot, c_global, r_slot, eps_scale)
            };
            delta_vals[idx] = hv;
            tot_eval += ev;
        }
    }

    // 2. Collect uncached non-owner (j, c_local, ti) tasks using per-ti uncached_js[ti]
    uncached_tasks.clear();
    for (idx, &c_local) in b_cands.iter().enumerate() {
        let ti = b_loc_idx[idx];
        for &j in &uncached_js[ti] {
            if j != slot && g_state[ti * k + j] == 0 {
                uncached_tasks.push((j, c_local, ti));
            }
        }
    }

    if !uncached_tasks.is_empty() {
        let insert_sorted = |vec_nz: &mut Vec<usize>, j: usize| {
            if vec_nz.last().is_none_or(|&last| j > last) {
                vec_nz.push(j);
            } else {
                let pos = vec_nz.partition_point(|&x| x < j);
                if pos == vec_nz.len() || vec_nz[pos] != j {
                    vec_nz.insert(pos, j);
                }
            }
        };

        let est_work = uncached_tasks.len() * (shells.n_pos / k.max(1)).max(1);
        if uncached_tasks.len() >= 4 && est_work >= 16_384 {
            let ch_sz = (uncached_tasks.len() / 12).max(1);
            let g_res: Vec<Vec<(usize, usize, f64, u64)>> = uncached_tasks
                .par_chunks(ch_sz)
                .map(|ch| {
                    let mut out = Vec::with_capacity(ch.len());
                    for &(j, c_local, ti) in ch {
                        let c_global = cand_global.map_or(c_local, |map| map[c_local]);
                        let r_j = r_cand_med[j * r_stride + c_local];
                        let (gv, ev) =
                            eval_nonowner_candidate(provider, shells, j, c_global, r_j, eps_scale);
                        out.push((j, ti, gv, ev));
                    }
                    out
                })
                .collect();
            for chunk in g_res {
                for (j, ti, gv, ev) in chunk {
                    g_cache[ti * k + j] = gv;
                    g_state[ti * k + j] = 1;
                    if gv != 0.0 {
                        insert_sorted(&mut nz_js[ti], j);
                    }
                    tot_eval += ev;
                }
            }
        } else {
            for &(j, c_local, ti) in uncached_tasks.iter() {
                let c_global = cand_global.map_or(c_local, |map| map[c_local]);
                let r_j = r_cand_med[j * r_stride + c_local];
                let (gv, ev) =
                    eval_nonowner_candidate(provider, shells, j, c_global, r_j, eps_scale);
                g_cache[ti * k + j] = gv;
                g_state[ti * k + j] = 1;
                if gv != 0.0 {
                    insert_sorted(&mut nz_js[ti], j);
                }
                tot_eval += ev;
            }
        }
        for &ti in b_loc_idx {
            uncached_js[ti].retain(|&j| g_state[ti * k + j] == 0);
        }
    }

    for (idx, &ti) in b_loc_idx.iter().enumerate() {
        let gc = &g_cache[ti * k..(ti + 1) * k];
        let mut s = 0.0f64;
        for &j in &nz_js[ti] {
            if j != slot {
                s += gc[j];
            }
        }
        delta_vals[idx] += s;
    }

    if !provider.is_precomputed {
        for (idx, &c_local) in b_cands.iter().enumerate() {
            if r_cand_med[slot * r_stride + c_local] == 0.0 {
                delta_vals[idx] = 0.0;
            }
        }
    }

    tot_eval
}

/// Prebuilt Theorem 3(2b) & 9(3) Lipschitz anchor-net for a single owner cluster `slot`.
struct SlotAnchorNet {
    anc_orig: Vec<usize>,
    anc_h: Vec<f64>,
    anc_sigma: Vec<f64>,
    anchor_h_cache: Vec<(usize, f64)>,
    r_slot_max: f64,
    w_slot: f64,
    sum_w_d2: f64,
    m_j: usize,
}

/// Build the `<= 16`-point farthest-point anchor net for `slot` once per sweep (`m_j >= 128`).
fn build_slot_anchor_net(
    provider: &DistanceProvider,
    shells: &TriShellShells,
    slot: usize,
    p: u8,
) -> (Option<SlotAnchorNet>, u64) {
    let m_j = shells.cl_orig_idx[slot].len();
    let max_anchors = 16usize;
    if m_j < 128 {
        return (None, 0);
    }

    let w_pts = &shells.cl_w[slot];
    let w_slot: f64 = w_pts.iter().sum();
    if w_slot <= 0.0 {
        return (None, 0);
    }

    let pts = &shells.cl_orig_idx[slot];
    let d1_pts = &shells.cl_d1[slot];
    let d2_pts = &shells.cl_d2[slot];
    let r_slot_max = shells.cl_rho_max[slot];
    let sum_w_d2: f64 = w_pts.iter().zip(d2_pts.iter()).map(|(&w, &d)| w * d).sum();

    let r_max = max_anchors.min(m_j);
    let mut min_rho_to_net = vec![f64::INFINITY; m_j];
    let mut anc_orig = Vec::with_capacity(r_max);
    let mut anc_h = Vec::with_capacity(r_max);
    let mut anc_sigma = Vec::with_capacity(r_max);
    let mut anchor_h_cache = Vec::with_capacity(r_max);
    let mut n_evals = 0u64;

    let mut a_pos = m_j - 1;
    for _ in 0..r_max {
        let p_orig = pts[a_pos];
        let mut sigma_p = 0.0f64;
        let mut h_p = 0.0f64;
        let mut nxt_pos = 0usize;
        let mut max_net = -1.0f64;

        for idx in 0..m_j {
            let o = pts[idx];
            let (d_op, rho_op) = if idx == a_pos {
                (0.0, 0.0)
            } else {
                let d = provider.pair_raw_f64(o, p_orig);
                let r = if p == 1 {
                    d
                } else {
                    provider.rho_pair(o, p_orig, p)
                };
                (d, r)
            };
            sigma_p += w_pts[idx] * rho_op;
            h_p += w_pts[idx] * (d_op.min(d2_pts[idx]) - d1_pts[idx]);
            if rho_op < min_rho_to_net[idx] {
                min_rho_to_net[idx] = rho_op;
            }
            if min_rho_to_net[idx] > max_net {
                max_net = min_rho_to_net[idx];
                nxt_pos = idx;
            }
        }
        n_evals += m_j as u64;
        anc_orig.push(p_orig);
        anc_h.push(h_p);
        anc_sigma.push(sigma_p);
        anchor_h_cache.push((p_orig, h_p));
        if max_net <= 0.0 {
            break;
        }
        a_pos = nxt_pos;
    }

    (
        Some(SlotAnchorNet {
            anc_orig,
            anc_h,
            anc_sigma,
            anchor_h_cache,
            r_slot_max,
            w_slot,
            sum_w_d2,
            m_j,
        }),
        n_evals,
    )
}

impl SlotAnchorNet {
    /// Apply prebuilt anchor-net bounds to prune `b_cands` against `tau_eff`.
    #[allow(clippy::too_many_arguments)]
    fn prune_chunk(
        &self,
        provider: &DistanceProvider,
        slot: usize,
        b_cands: &[usize],
        cache_idx: Option<&[usize]>,
        cand_global: Option<&[usize]>,
        lb_slot: &[f64],
        g_lb_mat: &[f64],
        h_lb_mat: &[f64],
        g_cache: &[f64],
        g_state: &[u8],
        tau_eff: f64,
        p: u8,
        eps_scale: f64,
        removal_loss_slot: f64,
        k: usize,
    ) -> (Vec<bool>, Vec<f64>, u64) {
        let m_surv = b_cands.len();
        let n_anc = self.anc_orig.len();
        if m_surv == 0 || n_anc == 0 {
            return (vec![true; m_surv], lb_slot.to_vec(), 0);
        }
        self.prune_chunk_indexed(
            provider,
            slot,
            b_cands,
            cache_idx,
            cand_global,
            lb_slot,
            g_lb_mat,
            h_lb_mat,
            g_cache,
            g_state,
            None,
            None,
            tau_eff,
            p,
            eps_scale,
            removal_loss_slot,
            k,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prune_chunk_indexed(
        &self,
        provider: &DistanceProvider,
        slot: usize,
        b_cands: &[usize],
        cache_idx: Option<&[usize]>,
        cand_global: Option<&[usize]>,
        lb_slot: &[f64],
        g_lb_mat: &[f64],
        h_lb_mat: &[f64],
        g_cache: &[f64],
        g_state: &[u8],
        uncached_js: Option<&[Vec<usize>]>,
        nz_js: Option<&[Vec<usize>]>,
        tau_eff: f64,
        p: u8,
        eps_scale: f64,
        removal_loss_slot: f64,
        k: usize,
    ) -> (Vec<bool>, Vec<f64>, u64) {
        let m_surv = b_cands.len();
        let n_anc = self.anc_orig.len();
        if m_surv == 0 || n_anc == 0 {
            return (vec![true; m_surv], lb_slot.to_vec(), 0);
        }

        let d_dim_eff = provider.d.max(1);
        let eps_mach = f64::EPSILON;
        let n_evals = (m_surv * n_anc) as u64;
        let mut surv_mask = vec![true; m_surv];
        let mut lb_tight = vec![0.0f64; m_surv];

        for (idx, &c_local) in b_cands.iter().enumerate() {
            let c_global = cand_global.map_or(c_local, |map| map[c_local]);
            let cache_row = cache_idx.map_or(c_local, |loc| loc[idx]);
            let off = cache_row * k;
            let mut g_other_lb = 0.0f64;
            if let (Some(ujs), Some(nzs)) = (uncached_js, nz_js) {
                for &j in &ujs[cache_row] {
                    if j != slot {
                        g_other_lb += if g_state[off + j] == 1 {
                            g_cache[off + j]
                        } else {
                            g_lb_mat[off + j]
                        };
                    }
                }
                for &j in &nzs[cache_row] {
                    if j != slot {
                        g_other_lb += g_cache[off + j];
                    }
                }
            } else {
                for j in 0..k {
                    if j == slot {
                        continue;
                    }
                    g_other_lb += if g_state[off + j] == 1 {
                        g_cache[off + j]
                    } else {
                        g_lb_mat[off + j]
                    };
                }
            }
            let mut h_best_lb = h_lb_mat[off + slot];

            for a_i in 0..n_anc {
                let p_orig = self.anc_orig[a_i];
                let rho_pc = if c_global == p_orig {
                    0.0
                } else {
                    provider.rho_pair(c_global, p_orig, p)
                };
                let h_val = self.anc_h[a_i];
                let sigma_val = self.anc_sigma[a_i];
                let mut eps_h = ((self.m_j + d_dim_eff.max(8)) as f64)
                    * eps_mach
                    * (h_val.abs() + removal_loss_slot + self.sum_w_d2);
                if provider.metric == MetricKind::Cosine {
                    eps_h += ((2 * d_dim_eff + 4) as f64) * self.w_slot * eps_mach;
                }
                let eps_anc = eps_scale * rho_pc.max(2.0 * self.r_slot_max).max(1.0);
                let lb_a = if p == 1 {
                    h_val - self.w_slot * (rho_pc + eps_anc) - eps_h
                } else {
                    h_val
                        - 2.0 * rho_pc * sigma_val
                        - 2.0 * (sigma_val + self.w_slot * (rho_pc + eps_anc)) * eps_anc
                        - self.w_slot * eps_anc * eps_anc
                        - eps_h
                };
                if lb_a > h_best_lb {
                    h_best_lb = lb_a;
                }
            }
            let tight = lb_slot[idx].max(g_other_lb + h_best_lb);
            lb_tight[idx] = tight;
            surv_mask[idx] = tight < tau_eff;
        }

        (surv_mask, lb_tight, n_evals)
    }
}

/// State struct for incremental TriShell execution.
struct TriShellState {
    n: usize,
    k: usize,
    p: u8,
    eps_scale: f64,
    medoids: Vec<usize>,
    is_medoid: Vec<bool>,
    n1: Vec<usize>,
    n2: Vec<usize>,
    d1: Vec<f64>,
    d2: Vec<f64>,
    td: f64,
    removal_losses: Vec<f64>,
    rho1_all: Vec<f64>,
    rho2_all: Vec<f64>,
    /// Cluster-major `[j * n + c]` distance/lifted distance to current medoids.
    r_cand_med: Vec<f64>,
    shells: TriShellShells,
    use_full_lb: bool,
    /// Candidate-major `[c * k + j]`.
    g_lb_mat: Vec<f64>,
    h_lb_mat: Vec<f64>,
    g_cache: Vec<f64>,
    g_state: Vec<u8>,
}

impl TriShellState {
    fn init(
        provider: &DistanceProvider,
        medoids_init: &[usize],
        weights: &[f64],
        p: u8,
        eps_scale: f64,
    ) -> Self {
        let n = provider.n;
        let k = medoids_init.len();
        let medoids = medoids_init.to_vec();
        let mut is_medoid = vec![false; n];
        for &m in &medoids {
            is_medoid[m] = true;
        }

        let (n1, n2, d1, d2, r_cand_med) = if p == 1 {
            let d_cols = provider.cols_colmajor_f64(&medoids);
            let (n1, n2, d1, d2) = nearest_two_from_cols(&d_cols, n, k);
            (n1, n2, d1, d2, d_cols)
        } else if provider.metric == MetricKind::SqEuclidean || provider.is_precomputed {
            let mut rcm = provider.cols_colmajor_f64(&medoids);
            let (n1, n2, d1, d2) = nearest_two_from_cols(&rcm, n, k);
            rcm.par_iter_mut().for_each(|v| *v = v.max(0.0).sqrt());
            (n1, n2, d1, d2, rcm)
        } else if provider.metric == MetricKind::Cosine {
            let prep = provider.cosine.as_ref().unwrap();
            let mut rcm = vec![0.0f64; k * n];
            rcm.par_chunks_mut(n)
                .enumerate()
                .for_each(|(j, row)| {
                    let mj = medoids[j];
                    for c in 0..n {
                        row[c] = prep.half_chord_pair(c, mj);
                    }
                });
            provider.add_evals((n * k) as u64);

            let mut n1 = vec![0usize; n];
            let mut n2 = vec![0usize; n];
            let mut d1 = vec![f64::INFINITY; n];
            let mut d2 = vec![f64::INFINITY; n];
            if k == 1 {
                let m0 = medoids[0];
                d1.par_iter_mut().enumerate().for_each(|(o, dst)| {
                    *dst = prep.cosine_pair(o, m0);
                });
            } else if k >= 2 {
                let tie_eps = 8.0 * ((provider.d + 2) as f64) * f64::EPSILON;
                n1.par_iter_mut()
                    .zip(n2.par_iter_mut())
                    .zip(d1.par_iter_mut())
                    .zip(d2.par_iter_mut())
                    .enumerate()
                    .for_each(|(o, (((p1, p2), v1), v2))| {
                        let mut r1_sq = f64::INFINITY;
                        let mut r2_sq = f64::INFINITY;
                        let mut r3_sq = f64::INFINITY;
                        let mut s1 = 0usize;
                        let mut s2 = 0usize;
                        for slot in 0..k {
                            let r = rcm[slot * n + o];
                            let r_sq = r * r;
                            if r_sq < r1_sq {
                                r3_sq = r2_sq;
                                r2_sq = r1_sq;
                                s2 = s1;
                                r1_sq = r_sq;
                                s1 = slot;
                            } else if r_sq < r2_sq {
                                r3_sq = r2_sq;
                                r2_sq = r_sq;
                                s2 = slot;
                            } else if r_sq < r3_sq {
                                r3_sq = r_sq;
                            }
                        }
                        let near_tie = (r2_sq - r1_sq) <= tie_eps
                            || (k >= 3 && (r3_sq - r2_sq) <= tie_eps);
                        if !near_tie {
                            let c1 = prep.cosine_pair(o, medoids[s1]);
                            let c2 = prep.cosine_pair(o, medoids[s2]);
                            if c1 < c2 || (c1 == c2 && s1 < s2) {
                                *p1 = s1;
                                *p2 = s2;
                                *v1 = c1;
                                *v2 = c2;
                                return;
                            }
                        }
                        let mut best_d = f64::INFINITY;
                        let mut sec_d = f64::INFINITY;
                        let mut bs1 = 0usize;
                        let mut bs2 = 0usize;
                        for (slot, &mj) in medoids.iter().enumerate() {
                            let v = prep.cosine_pair(o, mj);
                            if v < best_d {
                                sec_d = best_d;
                                bs2 = bs1;
                                best_d = v;
                                bs1 = slot;
                            } else if v < sec_d {
                                sec_d = v;
                                bs2 = slot;
                            }
                        }
                        *p1 = bs1;
                        *p2 = bs2;
                        *v1 = best_d;
                        *v2 = sec_d;
                    });
            }
            (n1, n2, d1, d2, rcm)
        } else {
            let d_cols = provider.cols_colmajor_f64(&medoids);
            let (n1, n2, d1, d2) = nearest_two_from_cols(&d_cols, n, k);
            let mut rcm = vec![0.0f64; k * n];
            rcm.par_chunks_mut(n)
                .enumerate()
                .for_each(|(j, row)| {
                    let mj = medoids[j];
                    for c in 0..n {
                        row[c] = provider.rho_pair(c, mj, p);
                    }
                });
            (n1, n2, d1, d2, rcm)
        };

        let td: f64 = weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
        let removal_losses = compute_removal_losses(&n1, &d1, &d2, weights, k);

        let mut rho1_all = vec![0.0f64; n];
        let mut rho2_all = vec![0.0f64; n];
        if p == 1 {
            rho1_all.copy_from_slice(&d1);
            rho2_all.copy_from_slice(&d2);
        } else {
            for o in 0..n {
                rho1_all[o] = r_cand_med[n1[o] * n + o];
                rho2_all[o] = r_cand_med[n2[o] * n + o];
            }
        }

        let pos_idx: Vec<usize> = (0..n).filter(|&i| weights[i] > 0.0).collect();
        let shells = TriShellShells::pack(provider, pos_idx, &n1, &d1, &d2, &rho1_all, &rho2_all, weights, k);

        let lb_bytes = 33usize.saturating_mul(k).saturating_mul(n);
        let use_full_lb = lb_bytes <= 256 * 1024 * 1024;

        let mut g_lb_mat = Vec::new();
        let mut h_lb_mat = Vec::new();
        let mut g_cache = Vec::new();
        let mut g_state = Vec::new();

        if use_full_lb {
            g_lb_mat.resize(n * k, 0.0);
            h_lb_mat.resize(n * k, 0.0);
            g_cache.resize(n * k, 0.0);
            g_state.resize(n * k, 0);
            let init_non: Vec<usize> = (0..n).filter(|&i| !is_medoid[i]).collect();
            let all_true = vec![true; k];
            compute_lb_split(
                &r_cand_med,
                &init_non,
                &is_medoid,
                p,
                eps_scale,
                &shells,
                &mut g_lb_mat,
                &mut h_lb_mat,
                &mut g_cache,
                &mut g_state,
                &all_true,
                &all_true,
                -1,
                true,
            );
        }

        Self {
            n,
            k,
            p,
            eps_scale,
            medoids,
            is_medoid,
            n1,
            n2,
            d1,
            d2,
            td,
            removal_losses,
            rho1_all,
            rho2_all,
            r_cand_med,
            shells,
            use_full_lb,
            g_lb_mat,
            h_lb_mat,
            g_cache,
            g_state,
        }
    }

    fn incremental_swap_update(
        &mut self,
        provider: &DistanceProvider,
        s: usize,
        c_in: usize,
        d_winner: &[f64],
        active_cands: &[usize],
        weights: &[f64],
    ) {
        let n = self.n;
        let k = self.k;
        let p = self.p;
        let m_out = self.medoids[s];
        self.medoids[s] = c_in;
        self.is_medoid[m_out] = false;
        self.is_medoid[c_in] = true;

        // 1. Single-column refresh of r_cand_med[s, :] (contiguous!)
        if p == 1 {
            self.r_cand_med[s * n..(s + 1) * n].copy_from_slice(d_winner);
        } else if provider.metric == MetricKind::SqEuclidean || provider.is_precomputed {
            let r_s = &mut self.r_cand_med[s * n..(s + 1) * n];
            for (dst, &dw) in r_s.iter_mut().zip(d_winner.iter()) {
                *dst = dw.max(0.0).sqrt();
            }
        } else if provider.metric == MetricKind::Cosine && !provider.is_precomputed {
            let prep = provider.cosine.as_ref().unwrap();
            let r_s = &mut self.r_cand_med[s * n..(s + 1) * n];
            r_s.par_chunks_mut(1024).enumerate().for_each(|(bi, chunk)| {
                let r0 = bi * 1024;
                for (ri, dst) in chunk.iter_mut().enumerate() {
                    *dst = prep.half_chord_pair(r0 + ri, c_in);
                }
            });
        } else {
            let r_s = &mut self.r_cand_med[s * n..(s + 1) * n];
            r_s.par_chunks_mut(1024).enumerate().for_each(|(bi, chunk)| {
                let r0 = bi * 1024;
                for (ri, dst) in chunk.iter_mut().enumerate() {
                    *dst = provider.rho_pair(r0 + ri, c_in, p);
                }
            });
        }

        // 2 & 3. Split refresh of (n1, n2, d1, d2), (rho1_all, rho2_all), and dirty masks
        let mut dirty_g = vec![false; k];
        let mut dirty_h = vec![false; k];
        dirty_g[s] = true;
        dirty_h[s] = true;

        let mut aff_idx = Vec::new();
        for o in 0..n {
            if self.n1[o] == s || self.n2[o] == s {
                aff_idx.push(o);
            } else {
                let d_c = d_winner[o];
                let old_n1 = self.n1[o];
                let old_n2 = self.n2[o];
                let d1_u = self.d1[o];
                let d2_u = self.d2[o];

                let new_n1 = (d_c < d1_u) || (d_c == d1_u && s < old_n1);
                let new_n2 = !new_n1 && ((d_c < d2_u) || (d_c == d2_u && s < old_n2));

                if new_n1 {
                    self.n2[o] = old_n1;
                    self.d2[o] = d1_u;
                    self.n1[o] = s;
                    self.d1[o] = d_c;
                    if p == 1 {
                        self.rho2_all[o] = d1_u;
                        self.rho1_all[o] = d_c;
                    } else {
                        self.rho2_all[o] = self.rho1_all[o];
                        self.rho1_all[o] = self.r_cand_med[s * n + o];
                    }
                    if weights[o] > 0.0 {
                        dirty_g[old_n1] = true;
                    }
                } else if new_n2 {
                    self.n2[o] = s;
                    self.d2[o] = d_c;
                    if p == 1 {
                        self.rho2_all[o] = d_c;
                    } else {
                        self.rho2_all[o] = self.r_cand_med[s * n + o];
                    }
                    if weights[o] > 0.0 {
                        dirty_h[old_n1] = true;
                    }
                }
            }
        }

        if !aff_idx.is_empty() {
            // Mode B & Mode A refresh aff_1 from exact distances d(x_o, m_j) (NEVER rho^2).
            // For p == 1, r_cand_med[slot * n + o] already holds exact d(x_o, m_slot).
            let m_aff = aff_idx.len();
            if p == 1 && m_aff >= 64 {
                let mut best_ds = vec![f64::INFINITY; m_aff];
                let mut sec_ds = vec![f64::INFINITY; m_aff];
                let mut s1s = vec![0usize; m_aff];
                let mut s2s = vec![0usize; m_aff];
                for slot in 0..k {
                    let r_slot = &self.r_cand_med[slot * n..(slot + 1) * n];
                    for (ri, &o) in aff_idx.iter().enumerate() {
                        let v = r_slot[o];
                        if v < best_ds[ri] {
                            sec_ds[ri] = best_ds[ri];
                            s2s[ri] = s1s[ri];
                            best_ds[ri] = v;
                            s1s[ri] = slot;
                        } else if v < sec_ds[ri] {
                            sec_ds[ri] = v;
                            s2s[ri] = slot;
                        }
                    }
                }
                for (ri, &o) in aff_idx.iter().enumerate() {
                    let old_n1_a = self.n1[o];
                    let s1 = s1s[ri];
                    let s2 = s2s[ri];
                    let bd = best_ds[ri];
                    let sd = sec_ds[ri];
                    self.n1[o] = s1;
                    self.d1[o] = bd;
                    self.n2[o] = s2;
                    self.d2[o] = sd;
                    self.rho1_all[o] = bd;
                    self.rho2_all[o] = sd;
                    if weights[o] > 0.0 {
                        if old_n1_a == s || s1 == s {
                            dirty_g[old_n1_a] = true;
                            dirty_g[s1] = true;
                        }
                        dirty_h[s1] = true;
                    }
                }
            } else if p == 1 {
                for &o in &aff_idx {
                    let old_n1_a = self.n1[o];
                    let mut best_d = f64::INFINITY;
                    let mut sec_d = f64::INFINITY;
                    let mut s1 = 0usize;
                    let mut s2 = 0usize;
                    for slot in 0..k {
                        let v = self.r_cand_med[slot * n + o];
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
                    self.n1[o] = s1;
                    self.d1[o] = best_d;
                    self.n2[o] = s2;
                    self.d2[o] = sec_d;
                    self.rho1_all[o] = best_d;
                    self.rho2_all[o] = sec_d;
                    if weights[o] > 0.0 {
                        if old_n1_a == s || s1 == s {
                            dirty_g[old_n1_a] = true;
                            dirty_g[s1] = true;
                        }
                        dirty_h[s1] = true;
                    }
                }
            } else if k == 1 {
                for &o in &aff_idx {
                    let old_n1_a = self.n1[o];
                    let bd = provider.pair_raw_f64(o, self.medoids[0]);
                    provider.add_evals(1);
                    self.n1[o] = 0;
                    self.d1[o] = bd;
                    self.n2[o] = 0;
                    self.d2[o] = f64::INFINITY;
                    self.rho1_all[o] = self.r_cand_med[o];
                    self.rho2_all[o] = f64::INFINITY;
                    if weights[o] > 0.0 {
                        if old_n1_a == s || 0 == s {
                            dirty_g[old_n1_a] = true;
                            dirty_g[0] = true;
                        }
                        dirty_h[0] = true;
                    }
                }
            } else {
                // p == 2: reuse cached r_cand_med with 3-nearest near-tie guard;
                // only near-tied rows fall back to full-row row_subset_cols_f64.
                let is_cosine = provider.metric == MetricKind::Cosine && !provider.is_precomputed;
                let mut tie_aff: Vec<usize> = Vec::new();
                for &o in &aff_idx {
                    let mut r1 = f64::INFINITY;
                    let mut r2 = f64::INFINITY;
                    let mut r3 = f64::INFINITY;
                    let mut s1 = 0usize;
                    let mut s2 = 0usize;
                    for slot in 0..k {
                        let r = self.r_cand_med[slot * n + o];
                        if r < r1 {
                            r3 = r2;
                            r2 = r1;
                            s2 = s1;
                            r1 = r;
                            s1 = slot;
                        } else if r < r2 {
                            r3 = r2;
                            r2 = r;
                            s2 = slot;
                        } else if r < r3 {
                            r3 = r;
                        }
                    }
                    let r1_sq = r1 * r1;
                    let r2_sq = r2 * r2;
                    let r3_sq = r3 * r3;
                    let tie_eps = if is_cosine {
                        8.0 * ((provider.d + 2) as f64) * f64::EPSILON
                    } else {
                        8.0 * f64::EPSILON * r2_sq.max(1.0)
                    };
                    let near_tie =
                        (r2_sq - r1_sq) <= tie_eps || (k >= 3 && (r3_sq - r2_sq) <= tie_eps);
                    if near_tie {
                        tie_aff.push(o);
                        continue;
                    }
                    let v1 = provider.pair_raw_f64(o, self.medoids[s1]);
                    let v2 = provider.pair_raw_f64(o, self.medoids[s2]);
                    if v1 > v2 || (v1 == v2 && s1 > s2) {
                        tie_aff.push(o);
                        continue;
                    }
                    provider.add_evals(2);
                    let old_n1_a = self.n1[o];
                    self.n1[o] = s1;
                    self.d1[o] = v1;
                    self.n2[o] = s2;
                    self.d2[o] = v2;
                    self.rho1_all[o] = r1;
                    self.rho2_all[o] = r2;
                    if weights[o] > 0.0 {
                        if old_n1_a == s || s1 == s {
                            dirty_g[old_n1_a] = true;
                            dirty_g[s1] = true;
                        }
                        dirty_h[s1] = true;
                    }
                }
                if !tie_aff.is_empty() {
                    let sub = provider.row_subset_cols_f64(&tie_aff, &self.medoids);
                    for (ri, &o) in tie_aff.iter().enumerate() {
                        let old_n1_a = self.n1[o];
                        let mut best_d = f64::INFINITY;
                        let mut sec_d = f64::INFINITY;
                        let mut s1 = 0usize;
                        let mut s2 = 0usize;
                        let row = &sub[ri * k..(ri + 1) * k];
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
                        self.n1[o] = s1;
                        self.d1[o] = best_d;
                        self.n2[o] = s2;
                        self.d2[o] = sec_d;
                        self.rho1_all[o] = self.r_cand_med[s1 * n + o];
                        self.rho2_all[o] = self.r_cand_med[s2 * n + o];
                        if weights[o] > 0.0 {
                            if old_n1_a == s || s1 == s {
                                dirty_g[old_n1_a] = true;
                                dirty_g[s1] = true;
                            }
                            dirty_h[s1] = true;
                        }
                    }
                }
            }
        }

        for j in 0..k {
            dirty_h[j] |= dirty_g[j];
        }
        self.td = weights.iter().zip(self.d1.iter()).map(|(&w, &d)| w * d).sum();

        // 4. Incremental shell repack
        self.shells.repack_dirty(
            provider,
            &self.n1,
            &self.d1,
            &self.d2,
            &self.rho1_all,
            &self.rho2_all,
            weights,
            &dirty_g,
            &dirty_h,
        );
        for j in 0..k {
            if dirty_h[j] {
                self.removal_losses[j] = self.shells.cl_rem_loss[j];
            }
        }

        // 5. Invalidate g_state and recompute dirty LB rows + m_out column
        if self.use_full_lb {
            for j in 0..k {
                if dirty_g[j] {
                    for c in 0..n {
                        self.g_state[c * k + j] = 0;
                    }
                }
                self.g_state[m_out * k + j] = 0;
            }
            compute_lb_split(
                &self.r_cand_med,
                active_cands,
                &self.is_medoid,
                p,
                self.eps_scale,
                &self.shells,
                &mut self.g_lb_mat,
                &mut self.h_lb_mat,
                &mut self.g_cache,
                &mut self.g_state,
                &dirty_g,
                &dirty_h,
                m_out as isize,
                false,
            );
        }
    }
}

/// Fetch `d_winner` column for candidate `best_cand` strictly in `f64`.
fn fetch_d_winner(provider: &DistanceProvider, best_cand: usize, d_winner_sp: Option<Vec<f64>>) -> Vec<f64> {
    if let Some(dw) = d_winner_sp {
        if dw.len() == provider.n {
            return dw;
        }
    }
    let mut out = vec![0.0f64; provider.n];
    provider.col_into_f64(best_cand, &mut out);
    out
}

/// Strict `f64` Batched-FasterPAM loop used for TriShell Mode A dense bailouts (Theorem 10).
#[allow(clippy::too_many_arguments)]
fn batched_faster_pam_loop_f64(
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
        None => provider.nearest_two_f64(&meds),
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
        let thresh_eff = thresh.min(-tie_tol);

        let (best_slot, best_cand, best_delta, d_winner) = provider.batched_swap_deltas_f64(
            &meds,
            batch,
            &n1,
            &d1,
            &d2,
            weights,
            &removal_losses,
            tie_tol,
        );

        if best_slot >= 0 && best_delta < thresh_eff {
            let bs = best_slot as usize;
            let bc = best_cand as usize;
            let m_out = meds[bs];
            if let Some(loc) = non_medoids[pos..end].iter().position(|&c| c == bc) {
                non_medoids[pos + loc] = m_out;
            }
            meds[bs] = bc;
            is_medoid[m_out] = false;
            is_medoid[bc] = true;

            let mut aff_idx = Vec::new();
            for o in 0..n {
                if n1[o] == bs || n2[o] == bs {
                    aff_idx.push(o);
                } else {
                    let d_c = d_winner[o];
                    let n1_u = n1[o];
                    let n2_u = n2[o];
                    let d1_u = d1[o];
                    let d2_u = d2[o];
                    if (d_c < d1_u) || (d_c == d1_u && bs < n1_u) {
                        n2[o] = n1_u;
                        d2[o] = d1_u;
                        n1[o] = bs;
                        d1[o] = d_c;
                    } else if (d_c < d2_u) || (d_c == d2_u && bs < n2_u) {
                        n2[o] = bs;
                        d2[o] = d_c;
                    }
                }
            }
            if !aff_idx.is_empty() {
                let r_blk = (2_000_000 / k.max(1)).max(1).min(aff_idx.len());
                for chunk in aff_idx.chunks(r_blk) {
                    let sub = provider.row_subset_cols_f64(chunk, &meds);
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

#[inline]
fn compute_tau_tile(global_min_delta: f64, tie_tol: f64) -> f64 {
    if global_min_delta < -tie_tol {
        let eps_u = 8.0 * f64::EPSILON * (global_min_delta.abs() + tie_tol);
        (global_min_delta + 2.0 * tie_tol + eps_u).min(-tie_tol)
    } else {
        -tie_tol
    }
}

/// Run `TriShell-FastPAM1` (Mode B, `eager_fallback = false`) or `TriShell-FasterPAM` (Mode A, `eager_fallback = true`).
///
/// # Preconditions
/// - `medoids_init` contains distinct indices in `0..provider.n`, and `weights.len() == provider.n`.
/// - Designed for `k >= 2`; `k < 2` is handled safely via an exact `f64` fallback without shell-LB `INFINITY - INFINITY` arithmetic.
#[allow(clippy::too_many_arguments)]
pub fn trishell_pam_core(
    provider: &DistanceProvider,
    medoids_init: &[usize],
    weights: &[f64],
    p: u8,
    tol: f64,
    max_iter: usize,
    eager_fallback: bool,
    rng: Option<&mut FastRng>,
    b_size: usize,
    shuffle_non_medoids: bool,
    allow_anchor: bool,
    regime_name: &str,
    fallback_regime_name: &str,
) -> SolveResult {
    trishell_pam_core_impl(
        provider,
        medoids_init,
        weights,
        p,
        tol,
        max_iter,
        eager_fallback,
        rng,
        b_size,
        shuffle_non_medoids,
        allow_anchor,
        regime_name,
        fallback_regime_name,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn trishell_pam_core_impl(
    provider: &DistanceProvider,
    medoids_init: &[usize],
    weights: &[f64],
    p: u8,
    tol: f64,
    max_iter: usize,
    eager_fallback: bool,
    rng: Option<&mut FastRng>,
    b_size: usize,
    shuffle_non_medoids: bool,
    allow_anchor: bool,
    regime_name: &str,
    fallback_regime_name: &str,
    force_tile_lb: bool,
) -> SolveResult {
    let n = provider.n;
    let k = medoids_init.len();
    let eps_scale = 1e-11f64;

    if k == 0 || n == 0 || weights.len() != n {
        let mut sorted = medoids_init.to_vec();
        sorted.sort_unstable();
        return SolveResult {
            medoid_indices: sorted.into_iter().map(|v| v as i64).collect(),
            labels: vec![0i64; n],
            total_deviation: 0.0,
            n_iter: 0,
            n_distance_evals: provider.evals(),
            regime_used: regime_name.to_string(),
            converged: true,
            diagnostics: Vec::new(),
        };
    }

    if k == 1 {
        if max_iter == 0 || n <= 1 {
            return finalize_result(provider, medoids_init, weights, 0, regime_name, n <= 1);
        }
        let mut costs = vec![0.0f64; n];
        let b_blk = 256usize;
        let m_blk = 2048usize;
        let all_idx: Vec<usize> = (0..n).collect();
        for c0 in (0..n).step_by(b_blk) {
            let c1 = (c0 + b_blk).min(n);
            let batch_c = &all_idx[c0..c1];
            let bc_len = batch_c.len();
            let mut acc = vec![0.0f64; bc_len];
            for r0 in (0..n).step_by(m_blk) {
                let r1 = (r0 + m_blk).min(n);
                let tile = provider.row_subset_cols_f64(&all_idx[r0..r1], batch_c);
                for ri in 0..(r1 - r0) {
                    let wr = weights[r0 + ri];
                    if wr == 0.0 {
                        continue;
                    }
                    let row = &tile[ri * bc_len..(ri + 1) * bc_len];
                    for j in 0..bc_len {
                        acc[j] += wr * row[j];
                    }
                }
            }
            costs[c0..c1].copy_from_slice(&acc);
        }
        let mut best_j = medoids_init[0];
        let mut best_cost = costs[best_j];
        for (j, &c) in costs.iter().enumerate() {
            if c < best_cost {
                best_cost = c;
                best_j = j;
            }
        }
        return SolveResult {
            medoid_indices: vec![best_j as i64],
            labels: vec![0i64; n],
            total_deviation: best_cost,
            n_iter: usize::from(best_j != medoids_init[0]),
            n_distance_evals: provider.evals(),
            regime_used: regime_name.to_string(),
            converged: true,
            diagnostics: Vec::new(),
        };
    }

    let mut state = TriShellState::init(provider, medoids_init, weights, p, eps_scale);
    if force_tile_lb {
        state.use_full_lb = false;
        state.g_lb_mat = Vec::new();
        state.h_lb_mat = Vec::new();
        state.g_cache = Vec::new();
        state.g_state = Vec::new();
    }

    // ------------------------------------------------------------------
    // Mode A: Eager TriShell-FasterPAM / Metric-Pruned Batched-FasterPAM
    // ------------------------------------------------------------------
    if eager_fallback {
        let mut non_medoids: Vec<usize> = (0..n).filter(|&i| !state.is_medoid[i]).collect();
        let num_non = non_medoids.len();
        if num_non == 0 {
            let meds = std::mem::take(&mut state.medoids);
            drop(state);
            return finalize_result(provider, &meds, weights, 0, regime_name, true);
        }

        // Initial bailout check (O(k * n) prefix+suffix, zero large-buffer allocation)
        if state.use_full_lb && num_non >= 64 && state.shells.n_pos > 0 {
            let (est_g, est_h) = non_medoids
                .par_chunks(2048)
                .map_init(
                    || (vec![0.0f64; k], vec![0.0f64; k]),
                    |(pref, suff), chunk| {
                        let mut eg = 0.0f64;
                        let mut eh = 0.0f64;
                        for &c in chunk {
                            let off = c * k;
                            let g_row = &state.g_lb_mat[off..off + k];
                            let h_row = &state.h_lb_mat[off..off + k];
                            let gs_row = &state.g_state[off..off + k];
                            pref[0] = 0.0;
                            for j in 1..k {
                                pref[j] = pref[j - 1] + g_row[j - 1];
                            }
                            suff[k - 1] = 0.0;
                            for j in (0..(k - 1)).rev() {
                                suff[j] = suff[j + 1] + g_row[j + 1];
                            }
                            let mut act_cnt = 0usize;
                            for j in 0..k {
                                let act_j = pref[j] + suff[j] + h_row[j] < 0.0;
                                if act_j {
                                    act_cnt += 1;
                                    eh += state.shells.cl_orig_idx[j].len() as f64;
                                }
                            }
                            if act_cnt > 0 {
                                for j in 0..k {
                                    let act_j = pref[j] + suff[j] + h_row[j] < 0.0;
                                    let other_act = act_cnt - usize::from(act_j);
                                    if other_act > 0 && gs_row[j] == 0 {
                                        eg += state.shells.cl_orig_idx[j].len() as f64;
                                    }
                                }
                            }
                        }
                        (eg, eh)
                    },
                )
                .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
            if (est_g + est_h) > 0.85 * (state.shells.n_pos * num_non) as f64 {
                let meds = std::mem::take(&mut state.medoids);
                let n1 = std::mem::take(&mut state.n1);
                let n2 = std::mem::take(&mut state.n2);
                let d1 = std::mem::take(&mut state.d1);
                let d2 = std::mem::take(&mut state.d2);
                drop(state);
                return batched_faster_pam_loop_f64(
                    provider,
                    &meds,
                    weights,
                    b_size,
                    tol,
                    max_iter,
                    rng,
                    shuffle_non_medoids,
                    fallback_regime_name,
                    Some((n1, n2, d1, d2)),
                );
            }
        }

        if shuffle_non_medoids {
            if let Some(r) = rng {
                r.shuffle(&mut non_medoids);
            }
        }

        let eff_b_size = if n >= 8000 && b_size == 64 {
            120
        } else if n >= 4000 && b_size == 64 {
            96
        } else {
            b_size
        };
        let b_step = eff_b_size.max(1).min(num_non);
        let mut pos = 0usize;
        let mut non_improving_examined = 0usize;
        let mut sweeps = 0usize;
        let mut converged = false;
        let batches_per_sweep = (num_non + b_step - 1) / b_step;
        let max_batches = max_iter.max(1) * batches_per_sweep.max(1);
        let n_pos_mode_a = state.shells.n_pos;
        let t_batch_thresh = if n_pos_mode_a <= 5000 && provider.d <= 4 {
            0.55
        } else {
            0.65
        };
        let mut consec_dense_batches = 0usize;
        let mut lb_batch: Vec<f64> = Vec::with_capacity(k * b_step);
        let mut pref_buf: Vec<f64> = Vec::with_capacity(k);
        let mut suff_buf: Vec<f64> = Vec::with_capacity(k);
        let mut g_lb_t: Vec<f64> = Vec::new();
        let mut h_lb_t: Vec<f64> = Vec::new();
        let mut g_cache_t: Vec<f64> = if state.use_full_lb {
            Vec::new()
        } else {
            vec![0.0f64; b_step * k]
        };
        let mut g_state_t: Vec<u8> = if state.use_full_lb {
            Vec::new()
        } else {
            vec![0u8; b_step * k]
        };
        let mut g_seen: Vec<u8> = Vec::with_capacity(b_step * k);
        let mut active_pairs: Vec<(f64, usize, usize, usize)> = Vec::with_capacity(b_step * k);
        let mut active_g_tasks: Vec<(usize, usize)> = Vec::with_capacity(b_step * k);
        let mut active_h_tasks: Vec<(f64, usize, usize)> = Vec::with_capacity(b_step * k);
        let mut g_by_j: Vec<Vec<(usize, usize)>> = vec![Vec::with_capacity(b_step); k];
        let mut h_by_slot: Vec<Vec<(f64, usize, f64)>> = vec![Vec::with_capacity(b_step); k];

        #[derive(Clone, Copy)]
        enum ModeAWork {
            G4 {
                j: usize,
                cands: [usize; 4],
                los: [usize; 4],
                len: usize,
            },
            G1 {
                j: usize,
                c: usize,
            },
            H4 {
                slot: usize,
                arr: [(f64, usize, f64); 4],
                len: usize,
            },
            H1 {
                lb_v: f64,
                slot: usize,
                c: usize,
                r_s: f64,
            },
        }
        enum ModeARes {
            G4 {
                j: usize,
                cands: [usize; 4],
                len: usize,
                vals: [f64; 4],
                ev: u64,
            },
            G1 {
                j: usize,
                c: usize,
                val: f64,
                ev: u64,
            },
            H4 {
                slot: usize,
                arr: [(f64, usize, f64); 4],
                len: usize,
                vals: [f64; 4],
                ev: u64,
            },
            H1 {
                lb_v: f64,
                slot: usize,
                c: usize,
                r_s: f64,
                val: f64,
                ev: u64,
            },
        }
        let mut work_items: Vec<ModeAWork> = Vec::with_capacity(b_step * k);
        let mut work_res: Vec<ModeARes> = Vec::with_capacity(b_step * k);

        for _ in 0..max_batches {
            let end = num_non.min(pos + b_step);
            let (thresh, tie_tol) = pam_tolerances(tol, state.td);
            let thresh_eff = thresh.min(-tie_tol);

            let mut best_slot: isize = -1;
            let mut best_cand: isize = -1;
            let mut best_delta = 0.0f64;
            let mut d_winner_sp: Option<Vec<f64>> = None;
            let mut did_dense = false;

            {
                if shuffle_non_medoids && end - pos > 1 {
                    non_medoids[pos..end].sort_unstable();
                }
                let batch = &non_medoids[pos..end];
                if state.use_full_lb {
                    aggregate_lb_batch_into(
                        &state.g_lb_mat,
                        &state.h_lb_mat,
                        k,
                        batch,
                        &mut lb_batch,
                        &mut pref_buf,
                        &mut suff_buf,
                    );
                } else {
                    // Low-RAM tiled Mode A batch: O(b_step * k) buffers only
                    let m_b_loc = batch.len();
                    g_lb_t.resize(k * m_b_loc, 0.0);
                    h_lb_t.resize(k * m_b_loc, 0.0);
                    g_cache_t.resize(k * m_b_loc, 0.0);
                    g_state_t.resize(k * m_b_loc, 0);
                    for (bi, &c) in batch.iter().enumerate() {
                        let base_t = bi * k;
                        for j in 0..k {
                            let (gv, hv, zs) = eval_cluster_shell_lb(
                                &state.shells,
                                j,
                                state.r_cand_med[j * n + c],
                                p,
                                eps_scale,
                                true,
                            );
                            g_lb_t[base_t + j] = gv;
                            h_lb_t[base_t + j] = hv;
                            if zs {
                                g_cache_t[base_t + j] = 0.0;
                                g_state_t[base_t + j] = 1;
                            } else {
                                g_state_t[base_t + j] = 0;
                            }
                        }
                    }
                    aggregate_lb_tile_into(
                        &g_lb_t,
                        &h_lb_t,
                        k,
                        m_b_loc,
                        &mut lb_batch,
                        &mut pref_buf,
                        &mut suff_buf,
                    );
                }

                let min_lb = lb_batch.iter().copied().fold(f64::INFINITY, f64::min);
                if min_lb < thresh_eff {
                    let m_b = batch.len();
                    if n_pos_mode_a > 0 {
                        let mut h_est = 0.0f64;
                        let mut g_est = 0.0f64;
                        for (bi, &c) in batch.iter().enumerate() {
                            let mut active_cnt = 0usize;
                            for j in 0..k {
                                if lb_batch[j * m_b + bi] < thresh_eff {
                                    active_cnt += 1;
                                }
                            }
                            for j in 0..k {
                                let m_j = state.shells.cl_orig_idx[j].len() as f64;
                                let act_j = lb_batch[j * m_b + bi] < thresh_eff;
                                if act_j {
                                    h_est += m_j;
                                }
                                let other_act = active_cnt - usize::from(act_j);
                                let gs_val = if state.use_full_lb {
                                    state.g_state[c * k + j]
                                } else {
                                    g_state_t[bi * k + j]
                                };
                                if other_act > 0 && gs_val == 0 {
                                    g_est += m_j;
                                }
                            }
                        }
                        if (h_est + g_est) > t_batch_thresh * (n_pos_mode_a * m_b) as f64 {
                            did_dense = true;
                            let rem_exact = compute_removal_losses(
                                &state.n1,
                                &state.d1,
                                &state.d2,
                                weights,
                                k,
                            );
                            let (bs, bc, bd, dw) = provider.batched_swap_deltas_f64(
                                &state.medoids,
                                batch,
                                &state.n1,
                                &state.d1,
                                &state.d2,
                                weights,
                                &rem_exact,
                                tie_tol,
                            );
                            if bs >= 0 && bd < thresh_eff {
                                let bs_u = bs as usize;
                                let bc_u = bc as usize;
                                if provider.is_precomputed || state.r_cand_med[bs_u * n + bc_u] != 0.0 {
                                    best_slot = bs;
                                    best_cand = bc;
                                    best_delta = bd;
                                    d_winner_sp = Some(dw);
                                }
                            }
                        }
                    }

                    if !did_dense {
                        let use_fused_parallel =
                            state.use_full_lb && !(allow_anchor && provider.d > 32 && b_step >= 64);

                        if use_fused_parallel {
                            active_pairs.clear();
                            for slot in 0..k {
                                for (bi, &c) in batch.iter().enumerate() {
                                    let lb_v = lb_batch[slot * m_b + bi];
                                    if lb_v < thresh_eff {
                                        active_pairs.push((lb_v, slot, bi, c));
                                    }
                                }
                            }

                            if !active_pairs.is_empty() {
                                let mut start_idx = 0usize;
                                if active_pairs.len() >= 12 {
                                    let n_probe = active_pairs.len().min(2);
                                    for p_i in 0..n_probe {
                                        let mut min_pos = p_i;
                                        let mut min_lb_v = active_pairs[p_i].0;
                                        for (idx, item) in active_pairs.iter().enumerate().skip(p_i + 1) {
                                            if item.0 < min_lb_v {
                                                min_lb_v = item.0;
                                                min_pos = idx;
                                            }
                                        }
                                        active_pairs.swap(p_i, min_pos);
                                        let (lb_p, slot_p, _bi_p, c_p) = active_pairs[p_i];
                                        let tau_now = if best_slot >= 0 && best_delta < thresh_eff {
                                            best_delta - tie_tol
                                        } else {
                                            thresh_eff
                                        };
                                        if lb_p >= tau_now {
                                            start_idx = p_i;
                                            break;
                                        }
                                        let mut probe_ev = 0u64;
                                        if provider.is_precomputed
                                            || state.r_cand_med[slot_p * n + c_p] != 0.0
                                        {
                                            let mut sum_gp = 0.0f64;
                                            let off_cp = c_p * k;
                                            for j in 0..k {
                                                if j == slot_p {
                                                    continue;
                                                }
                                                if state.g_state[off_cp + j] == 0 {
                                                    let r_j = state.r_cand_med[j * n + c_p];
                                                    let (gv, ev) = eval_nonowner_candidate(
                                                        provider,
                                                        &state.shells,
                                                        j,
                                                        c_p,
                                                        r_j,
                                                        eps_scale,
                                                    );
                                                    state.g_cache[off_cp + j] = gv;
                                                    state.g_state[off_cp + j] = 1;
                                                    probe_ev += ev;
                                                }
                                                sum_gp += state.g_cache[off_cp + j];
                                            }
                                            let (hvp, ev_hp) = eval_owner_candidate(
                                                provider,
                                                &state.shells,
                                                slot_p,
                                                c_p,
                                                state.r_cand_med[slot_p * n + c_p],
                                                eps_scale,
                                            );
                                            probe_ev += ev_hp;
                                            let val_p = hvp + sum_gp;
                                            if val_p < tau_now {
                                                best_delta = val_p;
                                                best_slot = slot_p as isize;
                                                best_cand = c_p as isize;
                                                provider.add_evals(probe_ev);
                                                start_idx = p_i + 1;
                                                break;
                                            }
                                        }
                                        provider.add_evals(probe_ev);
                                        start_idx = p_i + 1;
                                    }
                                }

                                let tau_cur = if best_slot >= 0 && best_delta < thresh_eff {
                                    best_delta - tie_tol
                                } else {
                                    thresh_eff
                                };

                                g_seen.clear();
                                g_seen.resize(m_b * k, 0);
                                active_g_tasks.clear();
                                active_h_tasks.clear();
                                for &(lb_v, slot, bi, c) in &active_pairs[start_idx..] {
                                    if lb_v < tau_cur {
                                        active_h_tasks.push((lb_v, slot, c));
                                        let off_c = c * k;
                                        for j in 0..k {
                                            if j != slot
                                                && state.g_state[off_c + j] == 0
                                                && g_seen[bi * k + j] == 0
                                            {
                                                g_seen[bi * k + j] = 1;
                                                active_g_tasks.push((j, c));
                                            }
                                        }
                                    }
                                }

                                let is_l2_fast = (provider.metric == MetricKind::Euclidean
                                    || provider.metric == MetricKind::SqEuclidean)
                                    && !provider.is_precomputed
                                    && state.shells.x_dim > 0;
                                let sq_mode = provider.metric == MetricKind::SqEuclidean;

                                work_items.clear();
                                let mut est_pts = 0usize;

                                if is_l2_fast {
                                    for v in &mut g_by_j {
                                        v.clear();
                                    }
                                    for &(j, c) in &active_g_tasks {
                                        let e_j = state.shells.cl_orig_idx[j].len();
                                        if e_j == 0 {
                                            state.g_cache[c * k + j] = 0.0;
                                            state.g_state[c * k + j] = 1;
                                            continue;
                                        }
                                        let r_j = state.r_cand_med[j * n + c];
                                        let eps_j =
                                            eps_scale * r_j.max(state.shells.cl_rho_max[j]).max(1.0);
                                        let thr = 0.5 * (r_j - eps_j);
                                        let lo =
                                            state.shells.cl_rho1[j].partition_point(|&r| r <= thr);
                                        if lo >= e_j {
                                            state.g_cache[c * k + j] = 0.0;
                                            state.g_state[c * k + j] = 1;
                                        } else {
                                            est_pts += e_j - lo;
                                            g_by_j[j].push((lo, c));
                                        }
                                    }
                                    for (j, pts) in g_by_j.iter_mut().enumerate() {
                                        if pts.is_empty() {
                                            continue;
                                        }
                                        if pts.len() > 4 {
                                            pts.sort_unstable_by_key(|&(lo, _)| lo);
                                        }
                                        for ch in pts.chunks(4) {
                                            let mut cands = [ch[0].1; 4];
                                            let mut los = [ch[0].0; 4];
                                            for (i, &(lo_i, c_i)) in ch.iter().enumerate() {
                                                cands[i] = c_i;
                                                los[i] = lo_i;
                                            }
                                            work_items.push(ModeAWork::G4 {
                                                j,
                                                cands,
                                                los,
                                                len: ch.len(),
                                            });
                                        }
                                    }

                                    for v in &mut h_by_slot {
                                        v.clear();
                                    }
                                    for &(lb_v, slot, c) in &active_h_tasks {
                                        let r_s = state.r_cand_med[slot * n + c];
                                        let m_slot = state.shells.cl_orig_idx[slot].len();
                                        let eps_own_c = eps_scale
                                            * r_s
                                                .max(state.shells.cl_rho_max[slot])
                                                .max(state.shells.cl_rho2_max[slot])
                                                .max(1.0);
                                        if m_slot == 0
                                            || r_s
                                                >= state.shells.cl_rho_max[slot]
                                                    + state.shells.cl_rho2_max[slot]
                                                    + eps_own_c
                                        {
                                            h_by_slot[slot].push((lb_v, c, r_s));
                                        } else {
                                            est_pts += m_slot;
                                            h_by_slot[slot].push((lb_v, c, r_s));
                                        }
                                    }
                                    for (slot, pts) in h_by_slot.iter().enumerate() {
                                        for ch in pts.chunks(4) {
                                            let mut arr = [ch[0]; 4];
                                            for (i, &it) in ch.iter().enumerate() {
                                                arr[i] = it;
                                            }
                                            work_items.push(ModeAWork::H4 {
                                                slot,
                                                arr,
                                                len: ch.len(),
                                            });
                                        }
                                    }
                                } else {
                                    for &(j, c) in &active_g_tasks {
                                        est_pts += (state.shells.cl_orig_idx[j].len() / 4).max(1);
                                        work_items.push(ModeAWork::G1 { j, c });
                                    }
                                    for &(lb_v, slot, c) in &active_h_tasks {
                                        est_pts += (state.shells.cl_orig_idx[slot].len() / 2).max(1);
                                        work_items.push(ModeAWork::H1 {
                                            lb_v,
                                            slot,
                                            c,
                                            r_s: state.r_cand_med[slot * n + c],
                                        });
                                    }
                                }

                                if !work_items.is_empty() {
                                    let d_eff = provider.d.max(1);
                                    let use_par_fused = est_pts.saturating_mul(d_eff) >= 120_000
                                        && work_items.len() >= 8;
                                    if use_par_fused {
                                        work_res.clear();
                                        work_items
                                            .par_iter()
                                            .with_min_len(1)
                                            .map(|&item| match item {
                                                ModeAWork::G4 { j, cands, los, len } => {
                                                    let e_j = state.shells.cl_orig_idx[j].len();
                                                    let (vals, ev) = trishell_eval_g_l2_batch4(
                                                        &state.shells.cl_x[j],
                                                        &state.shells.cl_orig_idx[j],
                                                        &state.shells.cl_w[j],
                                                        &state.shells.cl_d1[j],
                                                        e_j,
                                                        state.shells.x_dim,
                                                        &cands[..len],
                                                        &los[..len],
                                                        &provider.x_f64,
                                                        sq_mode,
                                                    );
                                                    ModeARes::G4 {
                                                        j,
                                                        cands,
                                                        len,
                                                        vals,
                                                        ev,
                                                    }
                                                }
                                                ModeAWork::G1 { j, c } => {
                                                    let r_j = state.r_cand_med[j * n + c];
                                                    let (val, ev) = eval_nonowner_candidate(
                                                        provider,
                                                        &state.shells,
                                                        j,
                                                        c,
                                                        r_j,
                                                        eps_scale,
                                                    );
                                                    ModeARes::G1 { j, c, val, ev }
                                                }
                                                ModeAWork::H4 { slot, arr, len } => {
                                                    let (vals, ev) = eval_owner_l2_shells_batch4(
                                                        provider,
                                                        &state.shells,
                                                        slot,
                                                        &arr[..len],
                                                        eps_scale,
                                                    );
                                                    ModeARes::H4 {
                                                        slot,
                                                        arr,
                                                        len,
                                                        vals,
                                                        ev,
                                                    }
                                                }
                                                ModeAWork::H1 {
                                                    lb_v,
                                                    slot,
                                                    c,
                                                    r_s,
                                                } => {
                                                    let (val, ev) = eval_owner_candidate(
                                                        provider,
                                                        &state.shells,
                                                        slot,
                                                        c,
                                                        r_s,
                                                        eps_scale,
                                                    );
                                                    ModeARes::H1 {
                                                        lb_v,
                                                        slot,
                                                        c,
                                                        r_s,
                                                        val,
                                                        ev,
                                                    }
                                                }
                                            })
                                            .collect_into_vec(&mut work_res);

                                        let mut tot_ev = 0u64;
                                        for res in &work_res {
                                            match *res {
                                                ModeARes::G4 {
                                                    j,
                                                    cands,
                                                    len,
                                                    vals,
                                                    ev,
                                                } => {
                                                    tot_ev += ev;
                                                    for i in 0..len {
                                                        let c = cands[i];
                                                        state.g_cache[c * k + j] = vals[i];
                                                        state.g_state[c * k + j] = 1;
                                                    }
                                                }
                                                ModeARes::G1 { j, c, val, ev } => {
                                                    tot_ev += ev;
                                                    state.g_cache[c * k + j] = val;
                                                    state.g_state[c * k + j] = 1;
                                                }
                                                _ => {}
                                            }
                                        }
                                        for res in &work_res {
                                            match *res {
                                                ModeARes::H4 {
                                                    slot,
                                                    arr,
                                                    len,
                                                    vals,
                                                    ev,
                                                } => {
                                                    tot_ev += ev;
                                                    for i in 0..len {
                                                        let (lb_v, c, r_s) = arr[i];
                                                        let tau_in = if best_slot >= 0
                                                            && best_delta < thresh_eff
                                                        {
                                                            best_delta - tie_tol
                                                        } else {
                                                            thresh_eff
                                                        };
                                                        if lb_v >= tau_in {
                                                            continue;
                                                        }
                                                        let val = if r_s == 0.0 {
                                                            0.0
                                                        } else {
                                                            let gc = &state.g_cache[c * k..(c + 1) * k];
                                                            let mut sum_g = 0.0f64;
                                                            for j in 0..k {
                                                                if j != slot {
                                                                    sum_g += gc[j];
                                                                }
                                                            }
                                                            vals[i] + sum_g
                                                        };
                                                        if val < tau_in {
                                                            best_delta = val;
                                                            best_slot = slot as isize;
                                                            best_cand = c as isize;
                                                        }
                                                    }
                                                }
                                                ModeARes::H1 {
                                                    lb_v,
                                                    slot,
                                                    c,
                                                    r_s,
                                                    val: hv,
                                                    ev,
                                                } => {
                                                    tot_ev += ev;
                                                    let tau_in =
                                                        if best_slot >= 0 && best_delta < thresh_eff
                                                        {
                                                            best_delta - tie_tol
                                                        } else {
                                                            thresh_eff
                                                        };
                                                    if lb_v >= tau_in {
                                                        continue;
                                                    }
                                                    let val = if !provider.is_precomputed
                                                        && r_s == 0.0
                                                    {
                                                        0.0
                                                    } else {
                                                        let gc = &state.g_cache[c * k..(c + 1) * k];
                                                        let mut sum_g = 0.0f64;
                                                        for j in 0..k {
                                                            if j != slot {
                                                                sum_g += gc[j];
                                                            }
                                                        }
                                                        hv + sum_g
                                                    };
                                                    if val < tau_in {
                                                        best_delta = val;
                                                        best_slot = slot as isize;
                                                        best_cand = c as isize;
                                                    }
                                                }
                                                _ => {}
                                            }
                                        }
                                        provider.add_evals(tot_ev);
                                    } else {
                                        let mut tot_ev = 0u64;
                                        for &item in &work_items {
                                            match item {
                                                ModeAWork::G4 { j, cands, los, len } => {
                                                    let e_j = state.shells.cl_orig_idx[j].len();
                                                    let (vals, ev) = trishell_eval_g_l2_batch4(
                                                        &state.shells.cl_x[j],
                                                        &state.shells.cl_orig_idx[j],
                                                        &state.shells.cl_w[j],
                                                        &state.shells.cl_d1[j],
                                                        e_j,
                                                        state.shells.x_dim,
                                                        &cands[..len],
                                                        &los[..len],
                                                        &provider.x_f64,
                                                        sq_mode,
                                                    );
                                                    tot_ev += ev;
                                                    for i in 0..len {
                                                        let c = cands[i];
                                                        state.g_cache[c * k + j] = vals[i];
                                                        state.g_state[c * k + j] = 1;
                                                    }
                                                }
                                                ModeAWork::G1 { j, c } => {
                                                    let r_j = state.r_cand_med[j * n + c];
                                                    let (val, ev) = eval_nonowner_candidate(
                                                        provider,
                                                        &state.shells,
                                                        j,
                                                        c,
                                                        r_j,
                                                        eps_scale,
                                                    );
                                                    tot_ev += ev;
                                                    state.g_cache[c * k + j] = val;
                                                    state.g_state[c * k + j] = 1;
                                                }
                                                ModeAWork::H4 { slot, arr, len } => {
                                                    let (vals, ev) = eval_owner_l2_shells_batch4(
                                                        provider,
                                                        &state.shells,
                                                        slot,
                                                        &arr[..len],
                                                        eps_scale,
                                                    );
                                                    tot_ev += ev;
                                                    for i in 0..len {
                                                        let (lb_v, c, r_s) = arr[i];
                                                        let tau_in = if best_slot >= 0
                                                            && best_delta < thresh_eff
                                                        {
                                                            best_delta - tie_tol
                                                        } else {
                                                            thresh_eff
                                                        };
                                                        if lb_v >= tau_in {
                                                            continue;
                                                        }
                                                        let val = if r_s == 0.0 {
                                                            0.0
                                                        } else {
                                                            let gc = &state.g_cache[c * k..(c + 1) * k];
                                                            let mut sum_g = 0.0f64;
                                                            for j in 0..k {
                                                                if j != slot {
                                                                    sum_g += gc[j];
                                                                }
                                                            }
                                                            vals[i] + sum_g
                                                        };
                                                        if val < tau_in {
                                                            best_delta = val;
                                                            best_slot = slot as isize;
                                                            best_cand = c as isize;
                                                        }
                                                    }
                                                }
                                                ModeAWork::H1 {
                                                    lb_v,
                                                    slot,
                                                    c,
                                                    r_s,
                                                } => {
                                                    let tau_in =
                                                        if best_slot >= 0 && best_delta < thresh_eff
                                                        {
                                                            best_delta - tie_tol
                                                        } else {
                                                            thresh_eff
                                                        };
                                                    if lb_v >= tau_in {
                                                        continue;
                                                    }
                                                    let (hv, ev) = eval_owner_candidate(
                                                        provider,
                                                        &state.shells,
                                                        slot,
                                                        c,
                                                        r_s,
                                                        eps_scale,
                                                    );
                                                    tot_ev += ev;
                                                    let val = if !provider.is_precomputed
                                                        && r_s == 0.0
                                                    {
                                                        0.0
                                                    } else {
                                                        let gc = &state.g_cache[c * k..(c + 1) * k];
                                                        let mut sum_g = 0.0f64;
                                                        for j in 0..k {
                                                            if j != slot {
                                                                sum_g += gc[j];
                                                            }
                                                        }
                                                        hv + sum_g
                                                    };
                                                    if val < tau_in {
                                                        best_delta = val;
                                                        best_slot = slot as isize;
                                                        best_cand = c as isize;
                                                    }
                                                }
                                            }
                                        }
                                        provider.add_evals(tot_ev);
                                    }
                                }
                            }
                        } else {
                            for slot in 0..k {
                                let tau_eff = if best_slot >= 0 && best_delta < thresh_eff {
                                    best_delta - tie_tol
                                } else {
                                    thresh_eff
                                };
                                let mut b_cands = Vec::new();
                                let mut b_loc_idx = Vec::new();
                                let mut lb_slot_surv = Vec::new();
                                for (bi, &c) in batch.iter().enumerate() {
                                    let lb_v = lb_batch[slot * m_b + bi];
                                    if lb_v < tau_eff {
                                        b_cands.push(c);
                                        b_loc_idx.push(bi);
                                        lb_slot_surv.push(lb_v);
                                    }
                                }
                                if b_cands.is_empty() {
                                    continue;
                                }

                                let m_slot = state.shells.cl_orig_idx[slot].len();
                                let (anchor_net, ev_anc) = if allow_anchor
                                    && provider.d > 32
                                    && b_step >= 64
                                    && b_cands.len() >= 64
                                    && m_slot >= 128
                                {
                                    build_slot_anchor_net(provider, &state.shells, slot, p)
                                } else {
                                    (None, 0)
                                };
                                provider.add_evals(ev_anc);
                                if let Some(ref net) = anchor_net {
                                    let (mask, tight, ev_q) = if state.use_full_lb {
                                        net.prune_chunk(
                                            provider,
                                            slot,
                                            &b_cands,
                                            None,
                                            None,
                                            &lb_slot_surv,
                                            &state.g_lb_mat,
                                            &state.h_lb_mat,
                                            &state.g_cache,
                                            &state.g_state,
                                            tau_eff,
                                            p,
                                            eps_scale,
                                            state.removal_losses[slot],
                                            k,
                                        )
                                    } else {
                                        net.prune_chunk(
                                            provider,
                                            slot,
                                            &b_cands,
                                            Some(&b_loc_idx),
                                            None,
                                            &lb_slot_surv,
                                            &g_lb_t,
                                            &h_lb_t,
                                            &g_cache_t,
                                            &g_state_t,
                                            tau_eff,
                                            p,
                                            eps_scale,
                                            state.removal_losses[slot],
                                            k,
                                        )
                                    };
                                    provider.add_evals(ev_q);
                                    let mut next_cands = Vec::new();
                                    let mut next_loc = Vec::new();
                                    let mut next_lb = Vec::new();
                                    for (idx, &keep) in mask.iter().enumerate() {
                                        if keep {
                                            next_cands.push(b_cands[idx]);
                                            next_loc.push(b_loc_idx[idx]);
                                            next_lb.push(tight[idx]);
                                        }
                                    }
                                    b_cands = next_cands;
                                    b_loc_idx = next_loc;
                                    lb_slot_surv = next_lb;
                                    if b_cands.is_empty() {
                                        continue;
                                    }
                                }
                                let anchor_h_ref =
                                    anchor_net.as_ref().map(|n_ref| n_ref.anchor_h_cache.as_slice());

                                let (delta_vals, ev) = if state.use_full_lb {
                                    eval_slot_batch(
                                        provider,
                                        &state.shells,
                                        slot,
                                        &b_cands,
                                        None,
                                        &state.r_cand_med,
                                        n,
                                        None,
                                        eps_scale,
                                        &mut state.g_cache,
                                        &mut state.g_state,
                                        anchor_h_ref,
                                    )
                                } else {
                                    eval_slot_batch(
                                        provider,
                                        &state.shells,
                                        slot,
                                        &b_cands,
                                        Some(&b_loc_idx),
                                        &state.r_cand_med,
                                        n,
                                        None,
                                        eps_scale,
                                        &mut g_cache_t,
                                        &mut g_state_t,
                                        anchor_h_ref,
                                    )
                                };
                                provider.add_evals(ev);

                                for (idx, &val) in delta_vals.iter().enumerate() {
                                    let tau_cur = if best_slot >= 0 && best_delta < thresh_eff {
                                        best_delta - tie_tol
                                    } else {
                                        thresh_eff
                                    };
                                    if lb_slot_surv[idx] >= tau_cur {
                                        continue;
                                    }
                                    if val < tau_cur {
                                        best_delta = val;
                                        best_slot = slot as isize;
                                        best_cand = b_cands[idx] as isize;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if did_dense {
                consec_dense_batches += 1;
            } else {
                consec_dense_batches = 0;
            }

            if best_slot >= 0 {
                let bs = best_slot as usize;
                let bc = best_cand as usize;
                let m_out = state.medoids[bs];
                if let Some(loc) = non_medoids[pos..end].iter().position(|&c| c == bc) {
                    non_medoids[pos + loc] = m_out;
                }
                let d_winner = fetch_d_winner(provider, bc, d_winner_sp);
                state.incremental_swap_update(provider, bs, bc, &d_winner, &non_medoids, weights);
                non_improving_examined = 0;
            } else {
                non_improving_examined += end - pos;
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
            if consec_dense_batches >= 6 {
                let meds = std::mem::take(&mut state.medoids);
                let n1 = std::mem::take(&mut state.n1);
                let n2 = std::mem::take(&mut state.n2);
                let d1 = std::mem::take(&mut state.d1);
                let d2 = std::mem::take(&mut state.d2);
                drop(state);
                return batched_faster_pam_loop_f64(
                    provider,
                    &meds,
                    weights,
                    b_size,
                    tol,
                    (max_iter - sweeps).max(1),
                    None,
                    shuffle_non_medoids,
                    fallback_regime_name,
                    Some((n1, n2, d1, d2)),
                );
            }
        }

        let meds = std::mem::take(&mut state.medoids);
        drop(state);
        return finalize_result(provider, &meds, weights, sweeps, regime_name, converged);
    }

    // ------------------------------------------------------------------
    // Mode B: Canonical TriShell-FastPAM1 (100% bit-exact FastPAM1 parity)
    // ------------------------------------------------------------------
    let mut converged = false;
    let mut n_iter = 0usize;
    let b_eval = 64usize;

    for _ in 0..max_iter {
        let (thresh, tie_tol) = pam_tolerances(tol, state.td);
        let thresh_eff = thresh.min(-tie_tol);
        let non_medoids: Vec<usize> = (0..n).filter(|&i| !state.is_medoid[i]).collect();
        let n_cand = non_medoids.len();
        if n_cand == 0 {
            converged = true;
            break;
        }

        let mut best_slot: isize = -1;
        let mut best_cand: isize = -1;
        let mut best_seq_delta = 0.0f64;
        let mut d_winner_sp: Option<Vec<f64>> = None;

        if state.use_full_lb {
            let lb_mat_sweep =
                aggregate_lb_batch(&state.g_lb_mat, &state.h_lb_mat, k, &non_medoids);

            let mut fallback_single_pass = false;
            if n_cand >= 64 && state.shells.n_pos > 0 {
                let mut est_g = 0.0f64;
                let mut est_h = 0.0f64;
                for j in 0..k {
                    let m_j = state.shells.cl_orig_idx[j].len() as f64;
                    let mut g_cnt = 0usize;
                    let mut h_cnt = 0usize;
                    for (c_pos, &c) in non_medoids.iter().enumerate() {
                        if state.g_state[c * k + j] == 0 {
                            g_cnt += 1;
                        }
                        if lb_mat_sweep[j * n_cand + c_pos] < 0.0 {
                            h_cnt += 1;
                        }
                    }
                    est_g += m_j * (g_cnt as f64);
                    est_h += m_j * (h_cnt as f64);
                }
                if (est_g + est_h) > 0.50 * (state.shells.n_pos * n_cand) as f64 {
                    fallback_single_pass = true;
                }
            }

            if fallback_single_pass {
                let rem_exact =
                    compute_removal_losses(&state.n1, &state.d1, &state.d2, weights, k);
                let (bs, bc, bd, dw) = provider.batched_swap_deltas_f64(
                    &state.medoids,
                    &non_medoids,
                    &state.n1,
                    &state.d1,
                    &state.d2,
                    weights,
                    &rem_exact,
                    tie_tol,
                );
                best_slot = bs;
                best_cand = bc;
                best_seq_delta = bd;
                d_winner_sp = Some(dw);
            } else {
                for slot in 0..k {
                    let lb_slot = &lb_mat_sweep[slot * n_cand..(slot + 1) * n_cand];
                    let surv: Vec<usize> = (0..n_cand)
                        .filter(|&i| lb_slot[i] < best_seq_delta - tie_tol)
                        .collect();
                    if surv.is_empty() {
                        continue;
                    }
                    let rem_slot = state.removal_losses[slot];
                    let m_slot = state.shells.cl_orig_idx[slot].len();

                    // Hoist anchor-net build once per slot per sweep (BUG-S1-02)
                    let (anchor_net, ev_anc_build) =
                        if allow_anchor && surv.len() >= 64 && m_slot >= 128 {
                            build_slot_anchor_net(provider, &state.shells, slot, p)
                        } else {
                            (None, 0)
                        };
                    provider.add_evals(ev_anc_build);
                    let anchor_h_ref =
                        anchor_net.as_ref().map(|net| net.anchor_h_cache.as_slice());

                    for chunk in surv.chunks(b_eval) {
                        let mut b_cands = Vec::new();
                        let mut lb_chunk = Vec::new();
                        for &pos_i in chunk {
                            if lb_slot[pos_i] < best_seq_delta - tie_tol {
                                b_cands.push(non_medoids[pos_i]);
                                lb_chunk.push(lb_slot[pos_i]);
                            }
                        }
                        if b_cands.is_empty() {
                            continue;
                        }

                        if let Some(ref net) = anchor_net {
                            let (mask, tight, ev_q) = net.prune_chunk(
                                provider,
                                slot,
                                &b_cands,
                                None,
                                None,
                                &lb_chunk,
                                &state.g_lb_mat,
                                &state.h_lb_mat,
                                &state.g_cache,
                                &state.g_state,
                                best_seq_delta - tie_tol,
                                p,
                                eps_scale,
                                rem_slot,
                                k,
                            );
                            provider.add_evals(ev_q);
                            let mut next_c = Vec::new();
                            let mut next_lb = Vec::new();
                            for (idx, &keep) in mask.iter().enumerate() {
                                if keep {
                                    next_c.push(b_cands[idx]);
                                    next_lb.push(tight[idx]);
                                }
                            }
                            b_cands = next_c;
                            lb_chunk = next_lb;
                            if b_cands.is_empty() {
                                continue;
                            }
                        }

                        // Mode B uses uniform deterministic reduction
                        let (delta_vals, ev) = eval_slot_batch(
                            provider,
                            &state.shells,
                            slot,
                            &b_cands,
                            None,
                            &state.r_cand_med,
                            n,
                            None,
                            eps_scale,
                            &mut state.g_cache,
                            &mut state.g_state,
                            anchor_h_ref,
                        );
                        provider.add_evals(ev);

                        for (idx, &val) in delta_vals.iter().enumerate() {
                            if lb_chunk[idx] >= best_seq_delta - tie_tol {
                                continue;
                            }
                            if val < best_seq_delta - tie_tol {
                                best_seq_delta = val;
                                best_slot = slot as isize;
                                best_cand = b_cands[idx] as isize;
                            }
                        }
                    }
                }
            }
        } else {
            // Low-RAM tiled Mode B: strided 256-cand probe + chunked fallback OR outer candidate tile
            let mut fallback_single_pass = false;
            if n_cand >= 64 && state.shells.n_pos > 0 {
                let s_cnt = n_cand.min(256);
                let shells_ref = &state.shells;
                let rcm_ref = &state.r_cand_med;
                let (est_g, est_h) = (0..s_cnt)
                    .into_par_iter()
                    .map_init(
                        || {
                            (
                                vec![0.0f64; k],
                                vec![0.0f64; k],
                                vec![0.0f64; k],
                                vec![0.0f64; k],
                            )
                        },
                        |(g_row, h_row, pref, suff), si| {
                            let c = non_medoids[(si * n_cand) / s_cnt];
                            let mut g_cnt_w = 0.0f64;
                            let mut h_cnt_w = 0.0f64;
                            for j in 0..k {
                                let (gv, hv, zs) = eval_cluster_shell_lb(
                                    shells_ref,
                                    j,
                                    rcm_ref[j * n + c],
                                    p,
                                    eps_scale,
                                    true,
                                );
                                g_row[j] = gv;
                                h_row[j] = hv;
                                if !zs {
                                    g_cnt_w += shells_ref.cl_orig_idx[j].len() as f64;
                                }
                            }
                            pref[0] = 0.0;
                            for j in 1..k {
                                pref[j] = pref[j - 1] + g_row[j - 1];
                            }
                            suff[k - 1] = 0.0;
                            for j in (0..(k - 1)).rev() {
                                suff[j] = suff[j + 1] + g_row[j + 1];
                            }
                            for j in 0..k {
                                if (pref[j] + suff[j]) + h_row[j] < 0.0 {
                                    h_cnt_w += shells_ref.cl_orig_idx[j].len() as f64;
                                }
                            }
                            (g_cnt_w, h_cnt_w)
                        },
                    )
                    .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
                if (est_g + est_h) > 0.50 * (state.shells.n_pos * s_cnt) as f64 {
                    fallback_single_pass = true;
                }
            }

            if fallback_single_pass {
                let rem_exact =
                    compute_removal_losses(&state.n1, &state.d1, &state.d2, weights, k);
                let cand_blk = (2_000_000 / k.max(1)).clamp(64, 2048);
                let mut slot_min = vec![0.0f64; k];
                let mut slot_records: Vec<Vec<(usize, f64)>> = vec![Vec::new(); k];
                let mut global_min_delta = 0.0f64;
                for c_chunk in non_medoids.chunks(cand_blk) {
                    let flat_deltas = provider.batched_swap_delta_matrix_f64(
                        &state.medoids,
                        c_chunk,
                        &state.n1,
                        &state.d1,
                        &state.d2,
                        weights,
                        &rem_exact,
                    );
                    for slot in 0..k {
                        for (j, &c) in c_chunk.iter().enumerate() {
                            let val = flat_deltas[j * k + slot];
                            let tau_tile_now = compute_tau_tile(global_min_delta, tie_tol);
                            if val < slot_min[slot] && val < tau_tile_now {
                                slot_min[slot] = val;
                                slot_records[slot].push((c, val));
                            }
                            if val < global_min_delta {
                                global_min_delta = val;
                            }
                        }
                    }
                }
                for (slot, recs) in slot_records.iter().enumerate() {
                    for &(c, val) in recs {
                        if val < best_seq_delta - tie_tol {
                            best_seq_delta = val;
                            best_slot = slot as isize;
                            best_cand = c as isize;
                        }
                    }
                }
            } else {
                let b_tile = ((16 * 1024 * 1024) / (k.max(1) * 32)).clamp(64, 512);
                let mut g_lb_t = vec![0.0f64; b_tile * k];
                let mut h_lb_t = vec![0.0f64; b_tile * k];
                let mut g_cache_t = vec![0.0f64; b_tile * k];
                let mut g_state_t = vec![0u8; b_tile * k];
                let mut lb_tile: Vec<f64> = Vec::with_capacity(b_tile * k);
                let mut lb_row_tmp: Vec<f64> = Vec::new();
                let mut pref_buf: Vec<f64> = Vec::with_capacity(k);
                let mut suff_buf: Vec<f64> = Vec::with_capacity(k);
                let mut uncached_js_t: Vec<Vec<usize>> = vec![Vec::new(); b_tile];
                let mut nz_js_t: Vec<Vec<usize>> = vec![Vec::new(); b_tile];
                let mut surv_ti: Vec<usize> = Vec::with_capacity(b_tile);
                let mut b_cands: Vec<usize> = Vec::with_capacity(b_eval);
                let mut b_loc_idx: Vec<usize> = Vec::with_capacity(b_eval);
                let mut lb_chunk: Vec<f64> = Vec::with_capacity(b_eval);
                let mut delta_vals: Vec<f64> = Vec::with_capacity(b_eval);
                let mut uncached_tasks: Vec<(usize, usize, usize)> = Vec::new();
                let mut next_c: Vec<usize> = Vec::with_capacity(b_eval);
                let mut next_loc: Vec<usize> = Vec::with_capacity(b_eval);
                let mut next_lb: Vec<f64> = Vec::with_capacity(b_eval);
                let mut slot_min = vec![0.0f64; k];
                let mut slot_records: Vec<Vec<(usize, f64)>> = vec![Vec::new(); k];
                let mut slot_anchors: Vec<Option<SlotAnchorNet>> = (0..k).map(|_| None).collect();
                let mut slot_anchor_built = vec![false; k];
                let mut global_min_delta = 0.0f64;

                for tile in non_medoids.chunks(b_tile) {
                    let m_t = tile.len();
                    g_state_t[..m_t * k].fill(0);
                    if m_t * k >= 8192 {
                        let shells_ref = &state.shells;
                        let rcm_ref = &state.r_cand_med;
                        g_lb_t[..m_t * k]
                            .par_chunks_mut(k)
                            .zip(h_lb_t[..m_t * k].par_chunks_mut(k))
                            .zip(g_cache_t[..m_t * k].par_chunks_mut(k))
                            .zip(g_state_t[..m_t * k].par_chunks_mut(k))
                            .zip(uncached_js_t[..m_t].par_iter_mut())
                            .zip(nz_js_t[..m_t].par_iter_mut())
                            .enumerate()
                            .for_each(|(ti, (((((glb_r, hlb_r), gc_r), gs_r), ujs), nzs))| {
                                ujs.clear();
                                nzs.clear();
                                let c = tile[ti];
                                for j in 0..k {
                                    let (gv, hv, zs) = eval_cluster_shell_lb(
                                        shells_ref,
                                        j,
                                        rcm_ref[j * n + c],
                                        p,
                                        eps_scale,
                                        true,
                                    );
                                    glb_r[j] = gv;
                                    hlb_r[j] = hv;
                                    if zs {
                                        gc_r[j] = 0.0;
                                        gs_r[j] = 1;
                                    } else {
                                        ujs.push(j);
                                    }
                                }
                            });
                    } else {
                        for (ti, &c) in tile.iter().enumerate() {
                            uncached_js_t[ti].clear();
                            nz_js_t[ti].clear();
                            let base_t = ti * k;
                            for j in 0..k {
                                let (gv, hv, zs) = eval_cluster_shell_lb(
                                    &state.shells,
                                    j,
                                    state.r_cand_med[j * n + c],
                                    p,
                                    eps_scale,
                                    true,
                                );
                                g_lb_t[base_t + j] = gv;
                                h_lb_t[base_t + j] = hv;
                                if zs {
                                    g_cache_t[base_t + j] = 0.0;
                                    g_state_t[base_t + j] = 1;
                                } else {
                                    uncached_js_t[ti].push(j);
                                }
                            }
                        }
                    }
                    aggregate_lb_tile_par_into(
                        &g_lb_t,
                        &h_lb_t,
                        k,
                        m_t,
                        &mut lb_tile,
                        &mut lb_row_tmp,
                        &mut pref_buf,
                        &mut suff_buf,
                    );

                    let mut prefix_slot_min = -tie_tol;
                    for slot in 0..k {
                        let tau_tile = compute_tau_tile(global_min_delta, tie_tol);
                        prefix_slot_min = prefix_slot_min.min(slot_min[slot]);
                        let tau_slot = tau_tile.min(prefix_slot_min);
                        let lb_slot = &lb_tile[slot * m_t..(slot + 1) * m_t];
                        surv_ti.clear();
                        for ti in 0..m_t {
                            if lb_slot[ti] < tau_slot {
                                surv_ti.push(ti);
                            }
                        }
                        if surv_ti.is_empty() {
                            continue;
                        }

                        let rem_slot = state.removal_losses[slot];
                        let m_slot = state.shells.cl_orig_idx[slot].len();
                        if allow_anchor
                            && !slot_anchor_built[slot]
                            && surv_ti.len() >= 64
                            && m_slot >= 128
                        {
                            let (net, ev_anc) =
                                build_slot_anchor_net(provider, &state.shells, slot, p);
                            provider.add_evals(ev_anc);
                            slot_anchors[slot] = net;
                            slot_anchor_built[slot] = true;
                        }
                        let anchor_h_ref = slot_anchors[slot]
                            .as_ref()
                            .map(|net| net.anchor_h_cache.as_slice());

                        for chunk in surv_ti.chunks(b_eval) {
                            let tau_tile_cur = compute_tau_tile(global_min_delta, tie_tol);
                            let tau_cur = tau_tile_cur.min(prefix_slot_min).min(slot_min[slot]);

                            b_cands.clear();
                            b_loc_idx.clear();
                            lb_chunk.clear();
                            for &ti in chunk {
                                if lb_slot[ti] < tau_cur {
                                    b_cands.push(tile[ti]);
                                    b_loc_idx.push(ti);
                                    lb_chunk.push(lb_slot[ti]);
                                }
                            }
                            if b_cands.is_empty() {
                                continue;
                            }

                            if let Some(ref net) = slot_anchors[slot] {
                                let (mask, tight, ev_q) = net.prune_chunk_indexed(
                                    provider,
                                    slot,
                                    &b_cands,
                                    Some(&b_loc_idx),
                                    None,
                                    &lb_chunk,
                                    &g_lb_t,
                                    &h_lb_t,
                                    &g_cache_t,
                                    &g_state_t,
                                    Some(&uncached_js_t),
                                    Some(&nz_js_t),
                                    tau_cur,
                                    p,
                                    eps_scale,
                                    rem_slot,
                                    k,
                                );
                                provider.add_evals(ev_q);
                                next_c.clear();
                                next_loc.clear();
                                next_lb.clear();
                                for (idx, &keep) in mask.iter().enumerate() {
                                    if keep {
                                        next_c.push(b_cands[idx]);
                                        next_loc.push(b_loc_idx[idx]);
                                        next_lb.push(tight[idx]);
                                    }
                                }
                                std::mem::swap(&mut b_cands, &mut next_c);
                                std::mem::swap(&mut b_loc_idx, &mut next_loc);
                                std::mem::swap(&mut lb_chunk, &mut next_lb);
                                if b_cands.is_empty() {
                                    continue;
                                }
                            }

                            let ev = eval_slot_batch_tiled(
                                provider,
                                &state.shells,
                                slot,
                                &b_cands,
                                &b_loc_idx,
                                &state.r_cand_med,
                                n,
                                None,
                                eps_scale,
                                &mut g_cache_t,
                                &mut g_state_t,
                                &mut uncached_js_t,
                                &mut nz_js_t,
                                anchor_h_ref,
                                &mut delta_vals,
                                &mut uncached_tasks,
                            );
                            provider.add_evals(ev);

                            for (idx, &val) in delta_vals.iter().enumerate() {
                                let c = b_cands[idx];
                                let tau_tile_now = compute_tau_tile(global_min_delta, tie_tol);
                                if val < slot_min[slot] && val < tau_tile_now {
                                    slot_min[slot] = val;
                                    slot_records[slot].push((c, val));
                                }
                                if val < global_min_delta {
                                    global_min_delta = val;
                                }
                            }
                        }
                        prefix_slot_min = prefix_slot_min.min(slot_min[slot]);
                    }
                }

                // Canonical (slot, cand) replay preserving 100% bit-exact tie-chain parity
                for (slot, recs) in slot_records.iter().enumerate() {
                    for &(c, val) in recs {
                        if val < best_seq_delta - tie_tol {
                            best_seq_delta = val;
                            best_slot = slot as isize;
                            best_cand = c as isize;
                        }
                    }
                }
            }
        }

        if best_slot < 0 || !(best_seq_delta < thresh_eff) {
            converged = true;
            break;
        }

        let bs = best_slot as usize;
        let bc = best_cand as usize;
        let d_winner = fetch_d_winner(provider, bc, d_winner_sp);
        let next_non: Vec<usize> = (0..n)
            .filter(|&i| i != bc && (!state.is_medoid[i] || i == state.medoids[bs]))
            .collect();
        state.incremental_swap_update(provider, bs, bc, &d_winner, &next_non, weights);
        n_iter += 1;
    }

    let meds = std::mem::take(&mut state.medoids);
    drop(state);
    finalize_result(provider, &meds, weights, n_iter, regime_name, converged)
}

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

/// Strict `f64` nearest-two assignment for bipartite `(clients, medoids)`.
fn bipartite_nearest_two_f64(
    provider: &DistanceProvider,
    clients: &[usize],
    medoids: &[usize],
) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>) {
    let m = clients.len();
    let k = medoids.len();
    let mut n1 = vec![0usize; m];
    let mut n2 = vec![0usize; m];
    let mut d1 = vec![f64::INFINITY; m];
    let mut d2 = vec![f64::INFINITY; m];
    if m == 0 || k == 0 {
        return (n1, n2, d1, d2);
    }
    let m_blk = (2_000_000 / k.max(1)).clamp(1, 2048);
    for r0 in (0..m).step_by(m_blk) {
        let r1 = (r0 + m_blk).min(m);
        let sub = provider.row_subset_cols_f64(&clients[r0..r1], medoids);
        for ri in 0..(r1 - r0) {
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
            n1[r0 + ri] = s1;
            d1[r0 + ri] = best_d;
            n2[r0 + ri] = s2;
            d2[r0 + ri] = sec_d;
        }
    }
    (n1, n2, d1, d2)
}

/// Strict `f64` batched swap deltas over `(clients, batch_global)` with Neumaier accumulation.
#[allow(clippy::too_many_arguments)]
fn bipartite_batched_swap_deltas_f64(
    provider: &DistanceProvider,
    clients: &[usize],
    client_weights: &[f64],
    batch_global: &[usize],
    n1: &[usize],
    d1: &[f64],
    d2: &[f64],
    removal_losses: &[f64],
    tie_tol: f64,
) -> (isize, usize, f64) {
    let m = clients.len();
    let b = batch_global.len();
    let k = removal_losses.len();
    if m == 0 || b == 0 || k == 0 {
        return (-1, 0, 0.0);
    }

    let mut delta_td_t = vec![0.0f64; b * k];
    let mut delta_comp_t = vec![0.0f64; b * k];
    for j in 0..b {
        delta_td_t[j * k..(j + 1) * k].copy_from_slice(removal_losses);
    }
    let mut d_xc = vec![0.0f64; b];
    let mut d_xc_comp = vec![0.0f64; b];
    let m_blk = (2_000_000 / b.max(1)).clamp(1, 2048);

    for r0 in (0..m).step_by(m_blk) {
        let r1 = (r0 + m_blk).min(m);
        let tile = provider.row_subset_cols_f64(&clients[r0..r1], batch_global);
        let partial: Vec<(f64, Vec<f64>)> = (0..b)
            .into_par_iter()
            .map(|j| {
                let mut loc_dxc = 0.0f64;
                let mut loc_dxc_c = 0.0f64;
                let mut loc_slots = vec![0.0f64; k];
                let mut loc_slots_c = vec![0.0f64; k];
                for ri in 0..(r1 - r0) {
                    let o = r0 + ri;
                    let wo = client_weights[o];
                    if wo == 0.0 {
                        continue;
                    }
                    let d_oc = tile[ri * b + j];
                    let d1_o = d1[o];
                    let d2_o = d2[o];
                    let own = n1[o];
                    if d_oc < d1_o {
                        neumaier_add(&mut loc_dxc, &mut loc_dxc_c, wo * (d_oc - d1_o));
                        neumaier_add(&mut loc_slots[own], &mut loc_slots_c[own], wo * (d1_o - d2_o));
                    } else if d_oc < d2_o {
                        neumaier_add(&mut loc_slots[own], &mut loc_slots_c[own], wo * (d_oc - d2_o));
                    }
                }
                for s in 0..k {
                    loc_slots[s] += loc_slots_c[s];
                }
                (loc_dxc + loc_dxc_c, loc_slots)
            })
            .collect();
        for (j, (dx, slots)) in partial.into_iter().enumerate() {
            neumaier_add(&mut d_xc[j], &mut d_xc_comp[j], dx);
            let dst = &mut delta_td_t[j * k..(j + 1) * k];
            let cmp = &mut delta_comp_t[j * k..(j + 1) * k];
            for s in 0..k {
                neumaier_add(&mut dst[s], &mut cmp[s], slots[s]);
            }
        }
    }

    for j in 0..b {
        let dx = d_xc[j] + d_xc_comp[j];
        let dst = &mut delta_td_t[j * k..(j + 1) * k];
        let cmp = &mut delta_comp_t[j * k..(j + 1) * k];
        for s in 0..k {
            neumaier_add(&mut dst[s], &mut cmp[s], dx);
            dst[s] += cmp[s];
        }
    }

    let mut best_slot: isize = -1;
    let mut best_j = 0usize;
    let mut best_delta = 0.0f64;
    for slot in 0..k {
        for j in 0..b {
            let val = delta_td_t[j * k + slot];
            let better = if tie_tol <= 0.0 {
                val < best_delta
            } else {
                val < best_delta - tie_tol
            };
            if better {
                best_delta = val;
                best_slot = slot as isize;
                best_j = j;
            }
        }
    }
    (best_slot, best_j, best_delta)
}

struct BipartiteTriShellState {
    m: usize,
    n_cand: usize,
    k: usize,
    p: u8,
    eps_scale: f64,
    medoids: Vec<usize>,
    is_medoid_global: Vec<bool>,
    is_medoid_cand: Vec<bool>,
    in_cand: Vec<bool>,
    cand_slot_of: Vec<usize>,
    n1: Vec<usize>,
    n2: Vec<usize>,
    d1: Vec<f64>,
    d2: Vec<f64>,
    td: f64,
    removal_losses: Vec<f64>,
    rho1_all: Vec<f64>,
    rho2_all: Vec<f64>,
    /// Optional `[slot * m + li]` strict-`f64` client-to-medoid distances (`<= 32 MiB`).
    d_cli_med: Option<Vec<f64>>,
    /// Candidate-to-medoid lifted distances `[j * n_cand + c_local]`.
    r_cand_med: Vec<f64>,
    shells: TriShellShells,
    use_full_lb: bool,
    g_lb_mat: Vec<f64>,
    h_lb_mat: Vec<f64>,
    g_cache: Vec<f64>,
    g_state: Vec<u8>,
}

impl BipartiteTriShellState {
    #[allow(clippy::too_many_arguments)]
    fn init(
        provider: &DistanceProvider,
        clients: &[usize],
        client_weights: &[f64],
        candidates: &[usize],
        medoids_init: &[usize],
        p: u8,
        eps_scale: f64,
        force_tile_lb: bool,
    ) -> Self {
        let n = provider.n;
        let m = clients.len();
        let n_cand = candidates.len();
        let k = medoids_init.len();
        let medoids = medoids_init.to_vec();

        let mut is_medoid_global = vec![false; n];
        for &mg in &medoids {
            is_medoid_global[mg] = true;
        }
        let mut in_cand = vec![false; n];
        let mut cand_slot_of = vec![usize::MAX; n];
        let mut is_medoid_cand = vec![false; n_cand];
        for (cl, &cg) in candidates.iter().enumerate() {
            in_cand[cg] = true;
            cand_slot_of[cg] = cl;
            is_medoid_cand[cl] = is_medoid_global[cg];
        }

        let d_cli_bytes = 8usize.saturating_mul(k).saturating_mul(m);
        let (n1, n2, d1, d2, d_cli_med) = if d_cli_bytes <= 32 * 1024 * 1024 {
            let mut dcm = vec![0.0f64; k * m];
            let m_blk = (2_000_000 / k.max(1)).clamp(1, 2048);
            for r0 in (0..m).step_by(m_blk) {
                let r1 = (r0 + m_blk).min(m);
                let sub = provider.row_subset_cols_f64(&clients[r0..r1], &medoids);
                for ri in 0..(r1 - r0) {
                    let li = r0 + ri;
                    for j in 0..k {
                        dcm[j * m + li] = sub[ri * k + j];
                    }
                }
            }
            let (n1, n2, d1, d2) = nearest_two_from_cols(&dcm, m, k);
            (n1, n2, d1, d2, Some(dcm))
        } else {
            let (n1, n2, d1, d2) = bipartite_nearest_two_f64(provider, clients, &medoids);
            (n1, n2, d1, d2, None)
        };

        let td: f64 = client_weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
        let removal_losses = compute_removal_losses(&n1, &d1, &d2, client_weights, k);

        let mut rho1_all = vec![0.0f64; m];
        let mut rho2_all = vec![0.0f64; m];
        if p == 1 {
            rho1_all.copy_from_slice(&d1);
            rho2_all.copy_from_slice(&d2);
        } else if provider.metric == MetricKind::SqEuclidean || provider.is_precomputed {
            for li in 0..m {
                rho1_all[li] = d1[li].max(0.0).sqrt();
                rho2_all[li] = d2[li].max(0.0).sqrt();
            }
        } else {
            for li in 0..m {
                let cg = clients[li];
                rho1_all[li] = provider.rho_pair(cg, medoids[n1[li]], p);
                rho2_all[li] = provider.rho_pair(cg, medoids[n2[li]], p);
            }
        }

        let pos_idx: Vec<usize> = (0..m).filter(|&li| client_weights[li] > 0.0).collect();
        let shells = TriShellShells::pack_with_map(
            provider,
            pos_idx,
            Some(clients.to_vec()),
            &n1,
            &d1,
            &d2,
            &rho1_all,
            &rho2_all,
            client_weights,
            k,
        );

        let r_cand_med = if p != 1 && provider.metric == MetricKind::Cosine && !provider.is_precomputed {
            let prep = provider.cosine.as_ref().unwrap();
            let mut rcm = vec![0.0f64; k * n_cand];
            rcm.par_chunks_mut(n_cand).enumerate().for_each(|(j, row)| {
                let mj = medoids[j];
                for (cl, &cg) in candidates.iter().enumerate() {
                    row[cl] = prep.half_chord_pair(cg, mj);
                }
            });
            provider.add_evals((n_cand * k) as u64);
            rcm
        } else {
            let mut rcm = vec![0.0f64; k * n_cand];
            let c_blk = (2_000_000 / k.max(1)).clamp(1, 2048);
            for r0 in (0..n_cand).step_by(c_blk) {
                let r1 = (r0 + c_blk).min(n_cand);
                let sub = provider.row_subset_cols_f64(&candidates[r0..r1], &medoids);
                for ri in 0..(r1 - r0) {
                    let cl = r0 + ri;
                    for j in 0..k {
                        let v = sub[ri * k + j];
                        rcm[j * n_cand + cl] = if p == 1 { v } else { v.max(0.0).sqrt() };
                    }
                }
            }
            rcm
        };

        let lb_bytes = 33usize.saturating_mul(k).saturating_mul(n_cand);
        let use_full_lb = !force_tile_lb && (lb_bytes <= 256 * 1024 * 1024);
        let mut g_lb_mat = Vec::new();
        let mut h_lb_mat = Vec::new();
        let mut g_cache = Vec::new();
        let mut g_state = Vec::new();

        if use_full_lb {
            g_lb_mat.resize(n_cand * k, 0.0);
            h_lb_mat.resize(n_cand * k, 0.0);
            g_cache.resize(n_cand * k, 0.0);
            g_state.resize(n_cand * k, 0);
            let init_non: Vec<usize> = (0..n_cand).filter(|&cl| !is_medoid_cand[cl]).collect();
            let all_true = vec![true; k];
            compute_lb_split(
                &r_cand_med,
                &init_non,
                &is_medoid_cand,
                p,
                eps_scale,
                &shells,
                &mut g_lb_mat,
                &mut h_lb_mat,
                &mut g_cache,
                &mut g_state,
                &all_true,
                &all_true,
                -1,
                true,
            );
        }

        Self {
            m,
            n_cand,
            k,
            p,
            eps_scale,
            medoids,
            is_medoid_global,
            is_medoid_cand,
            in_cand,
            cand_slot_of,
            n1,
            n2,
            d1,
            d2,
            td,
            removal_losses,
            rho1_all,
            rho2_all,
            d_cli_med,
            r_cand_med,
            shells,
            use_full_lb,
            g_lb_mat,
            h_lb_mat,
            g_cache,
            g_state,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn incremental_swap_update(
        &mut self,
        provider: &DistanceProvider,
        clients: &[usize],
        client_weights: &[f64],
        candidates: &[usize],
        s: usize,
        bc_local: usize,
        active_cands_local: &[usize],
    ) {
        let m = self.m;
        let n_cand = self.n_cand;
        let k = self.k;
        let p = self.p;
        let bc_global = candidates[bc_local];
        let m_out = self.medoids[s];

        self.medoids[s] = bc_global;
        self.is_medoid_global[m_out] = false;
        self.is_medoid_global[bc_global] = true;
        self.is_medoid_cand[bc_local] = true;
        let m_out_local = if self.in_cand[m_out] {
            let ml = self.cand_slot_of[m_out];
            self.is_medoid_cand[ml] = false;
            ml as isize
        } else {
            -1
        };

        // 1. Refresh column `s` of candidate matrix `r_cand_med`
        if p != 1 && provider.metric == MetricKind::Cosine && !provider.is_precomputed {
            let prep = provider.cosine.as_ref().unwrap();
            let r_s = &mut self.r_cand_med[s * n_cand..(s + 1) * n_cand];
            r_s.par_chunks_mut(1024).enumerate().for_each(|(bi, chunk)| {
                let c0 = bi * 1024;
                for (ri, dst) in chunk.iter_mut().enumerate() {
                    *dst = prep.half_chord_pair(candidates[c0 + ri], bc_global);
                }
            });
            provider.add_evals(n_cand as u64);
        } else {
            let c_blk = 2048usize;
            for r0 in (0..n_cand).step_by(c_blk) {
                let r1 = (r0 + c_blk).min(n_cand);
                let sub = provider.row_subset_cols_f64(&candidates[r0..r1], &[bc_global]);
                let dst = &mut self.r_cand_med[s * n_cand + r0..s * n_cand + r1];
                if p == 1 {
                    dst.copy_from_slice(&sub);
                } else {
                    for (d_out, &v) in dst.iter_mut().zip(sub.iter()) {
                        *d_out = v.max(0.0).sqrt();
                    }
                }
            }
        }

        // 2. Fetch strict-f64 client column `d_winner_cli`
        let mut d_winner_cli = vec![0.0f64; m];
        let m_blk = 2048usize;
        for r0 in (0..m).step_by(m_blk) {
            let r1 = (r0 + m_blk).min(m);
            let sub = provider.row_subset_cols_f64(&clients[r0..r1], &[bc_global]);
            d_winner_cli[r0..r1].copy_from_slice(&sub);
        }
        if let Some(ref mut dcm) = self.d_cli_med {
            dcm[s * m..(s + 1) * m].copy_from_slice(&d_winner_cli);
        }

        // 3. Refresh client-side (n1, n2, d1, d2, rho1_all, rho2_all) & dirty masks
        let mut dirty_g = vec![false; k];
        let mut dirty_h = vec![false; k];
        dirty_g[s] = true;
        dirty_h[s] = true;

        let mut aff_local = Vec::new();
        for li in 0..m {
            if self.n1[li] == s || self.n2[li] == s {
                aff_local.push(li);
            } else {
                let d_c = d_winner_cli[li];
                let old_n1 = self.n1[li];
                let old_n2 = self.n2[li];
                let d1_u = self.d1[li];
                let d2_u = self.d2[li];
                let new_n1 = (d_c < d1_u) || (d_c == d1_u && s < old_n1);
                let new_n2 = !new_n1 && ((d_c < d2_u) || (d_c == d2_u && s < old_n2));

                if new_n1 {
                    self.n2[li] = old_n1;
                    self.d2[li] = d1_u;
                    self.n1[li] = s;
                    self.d1[li] = d_c;
                    if p == 1 {
                        self.rho2_all[li] = d1_u;
                        self.rho1_all[li] = d_c;
                    } else {
                        self.rho2_all[li] = self.rho1_all[li];
                        self.rho1_all[li] = if provider.metric == MetricKind::SqEuclidean
                            || provider.is_precomputed
                        {
                            d_c.max(0.0).sqrt()
                        } else {
                            provider.rho_pair(clients[li], bc_global, p)
                        };
                    }
                    if client_weights[li] > 0.0 {
                        dirty_g[old_n1] = true;
                    }
                } else if new_n2 {
                    self.n2[li] = s;
                    self.d2[li] = d_c;
                    if p == 1 {
                        self.rho2_all[li] = d_c;
                    } else {
                        self.rho2_all[li] = if provider.metric == MetricKind::SqEuclidean
                            || provider.is_precomputed
                        {
                            d_c.max(0.0).sqrt()
                        } else {
                            provider.rho_pair(clients[li], bc_global, p)
                        };
                    }
                    if client_weights[li] > 0.0 {
                        dirty_h[old_n1] = true;
                    }
                }
            }
        }

        if !aff_local.is_empty() {
            if let Some(ref dcm) = self.d_cli_med {
                for &li in &aff_local {
                    let old_n1_a = self.n1[li];
                    let mut best_d = f64::INFINITY;
                    let mut sec_d = f64::INFINITY;
                    let mut s1 = 0usize;
                    let mut s2 = 0usize;
                    for slot in 0..k {
                        let v = dcm[slot * m + li];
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
                    self.n1[li] = s1;
                    self.d1[li] = best_d;
                    self.n2[li] = s2;
                    self.d2[li] = sec_d;
                    if p == 1 {
                        self.rho1_all[li] = best_d;
                        self.rho2_all[li] = sec_d;
                    } else if provider.metric == MetricKind::SqEuclidean || provider.is_precomputed {
                        self.rho1_all[li] = best_d.max(0.0).sqrt();
                        self.rho2_all[li] = sec_d.max(0.0).sqrt();
                    } else {
                        let cg = clients[li];
                        self.rho1_all[li] = provider.rho_pair(cg, self.medoids[s1], p);
                        self.rho2_all[li] = provider.rho_pair(cg, self.medoids[s2], p);
                    }
                    if client_weights[li] > 0.0 {
                        if old_n1_a == s || s1 == s {
                            dirty_g[old_n1_a] = true;
                            dirty_g[s1] = true;
                        }
                        dirty_h[s1] = true;
                    }
                }
            } else {
                let a_blk = (2_000_000 / k.max(1)).clamp(1, 2048);
                for chunk in aff_local.chunks(a_blk) {
                    let sub_global: Vec<usize> = chunk.iter().map(|&li| clients[li]).collect();
                    let sub = provider.row_subset_cols_f64(&sub_global, &self.medoids);
                    for (ri, &li) in chunk.iter().enumerate() {
                        let old_n1_a = self.n1[li];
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
                        self.n1[li] = s1;
                        self.d1[li] = best_d;
                        self.n2[li] = s2;
                        self.d2[li] = sec_d;
                        if p == 1 {
                            self.rho1_all[li] = best_d;
                            self.rho2_all[li] = sec_d;
                        } else if provider.metric == MetricKind::SqEuclidean
                            || provider.is_precomputed
                        {
                            self.rho1_all[li] = best_d.max(0.0).sqrt();
                            self.rho2_all[li] = sec_d.max(0.0).sqrt();
                        } else {
                            let cg = clients[li];
                            self.rho1_all[li] = provider.rho_pair(cg, self.medoids[s1], p);
                            self.rho2_all[li] = provider.rho_pair(cg, self.medoids[s2], p);
                        }
                        if client_weights[li] > 0.0 {
                            if old_n1_a == s || s1 == s {
                                dirty_g[old_n1_a] = true;
                                dirty_g[s1] = true;
                            }
                            dirty_h[s1] = true;
                        }
                    }
                }
            }
        }

        for j in 0..k {
            dirty_h[j] |= dirty_g[j];
        }
        self.td = client_weights
            .iter()
            .zip(self.d1.iter())
            .map(|(&w, &d)| w * d)
            .sum();

        // 4. Incremental shell repack
        self.shells.repack_dirty(
            provider,
            &self.n1,
            &self.d1,
            &self.d2,
            &self.rho1_all,
            &self.rho2_all,
            client_weights,
            &dirty_g,
            &dirty_h,
        );
        for j in 0..k {
            if dirty_h[j] {
                self.removal_losses[j] = self.shells.cl_rem_loss[j];
            }
        }

        // 5. Invalidate g_state and recompute dirty LB rows + optional m_out_local column
        if self.use_full_lb {
            for j in 0..k {
                if dirty_g[j] {
                    for cl in 0..n_cand {
                        self.g_state[cl * k + j] = 0;
                    }
                }
                if m_out_local >= 0 {
                    self.g_state[(m_out_local as usize) * k + j] = 0;
                }
            }
            compute_lb_split(
                &self.r_cand_med,
                active_cands_local,
                &self.is_medoid_cand,
                p,
                self.eps_scale,
                &self.shells,
                &mut self.g_lb_mat,
                &mut self.h_lb_mat,
                &mut self.g_cache,
                &mut self.g_state,
                &dirty_g,
                &dirty_h,
                m_out_local,
                false,
            );
        }
    }
}

fn finalize_bipartite_result(
    provider: &DistanceProvider,
    clients: &[usize],
    client_weights: &[f64],
    medoids: &[usize],
    n_iter: usize,
    regime_used: &str,
    converged: bool,
    evals_before: u64,
) -> SolveResult {
    let mut sorted = medoids.to_vec();
    sorted.sort_unstable();
    let (n1_f, _, d1_f, _) = bipartite_nearest_two_f64(provider, clients, &sorted);
    let td_f: f64 = client_weights.iter().zip(d1_f.iter()).map(|(&w, &d)| w * d).sum();
    SolveResult {
        medoid_indices: sorted.into_iter().map(|v| v as i64).collect(),
        labels: n1_f.into_iter().map(|v| v as i64).collect(),
        total_deviation: td_f,
        n_iter,
        n_distance_evals: provider.evals().saturating_sub(evals_before),
        regime_used: regime_used.to_string(),
        converged,
        diagnostics: Vec::new(),
    }
}

/// Strict-`f64` unpruned bipartite Batched-FasterPAM fallback loop used when Mode A bails out.
#[allow(clippy::too_many_arguments)]
fn bipartite_faster_pam_loop_f64(
    provider: &DistanceProvider,
    clients: &[usize],
    client_weights: &[f64],
    candidates: &[usize],
    mut state: BipartiteTriShellState,
    mut non_medoids_local: Vec<usize>,
    mut pos: usize,
    mut sweeps: usize,
    b_size: usize,
    tol: f64,
    max_iter: usize,
    shuffle_non_medoids: bool,
    rng: Option<&mut FastRng>,
    regime_name: &str,
    evals_before: u64,
) -> SolveResult {
    let m = state.m;
    let k = state.k;
    let mut num_non = non_medoids_local.len();
    if num_non == 0 {
        return finalize_bipartite_result(
            provider,
            clients,
            client_weights,
            &state.medoids,
            sweeps,
            regime_name,
            true,
            evals_before,
        );
    }
    if shuffle_non_medoids {
        if let Some(r) = rng {
            r.shuffle(&mut non_medoids_local);
        }
    }
    let b_eff = b_size.max(1).min(num_non);
    let mut non_improving_examined = 0usize;
    let mut converged = false;
    let batches_per_sweep = (num_non + b_eff - 1) / b_eff;
    let max_batches = max_iter.max(1) * batches_per_sweep.max(1);
    let mut batch_global: Vec<usize> = Vec::with_capacity(b_eff);

    for _ in 0..max_batches {
        if num_non == 0 {
            converged = true;
            if sweeps == 0 {
                sweeps = 1;
            }
            break;
        }
        let end = num_non.min(pos + b_eff);
        let batch_loc = &non_medoids_local[pos..end];
        let b = batch_loc.len();
        batch_global.clear();
        for &cl in batch_loc {
            batch_global.push(candidates[cl]);
        }
        let (thresh, tie_tol) = pam_tolerances(tol, state.td);
        let thresh_eff = thresh.min(-tie_tol);

        let (best_slot, best_j, best_delta) = bipartite_batched_swap_deltas_f64(
            provider,
            clients,
            client_weights,
            &batch_global,
            &state.n1,
            &state.d1,
            &state.d2,
            &state.removal_losses,
            tie_tol,
        );

        let next_pos;
        if best_slot >= 0 && best_delta < thresh_eff {
            let bs = best_slot as usize;
            let bc_local = batch_loc[best_j];
            let bc_global = candidates[bc_local];
            let m_out = state.medoids[bs];
            let pool_idx = pos + best_j;

            state.medoids[bs] = bc_global;
            state.is_medoid_global[m_out] = false;
            state.is_medoid_global[bc_global] = true;
            if state.in_cand[m_out] {
                non_medoids_local[pool_idx] = state.cand_slot_of[m_out];
                next_pos = end;
            } else {
                non_medoids_local.remove(pool_idx);
                num_non = non_medoids_local.len();
                next_pos = end.saturating_sub(1);
            }

            let mut d_winner_cli = vec![0.0f64; m];
            for r0 in (0..m).step_by(2048) {
                let r1 = (r0 + 2048).min(m);
                let sub = provider.row_subset_cols_f64(&clients[r0..r1], &[bc_global]);
                d_winner_cli[r0..r1].copy_from_slice(&sub);
            }
            if let Some(ref mut dcm) = state.d_cli_med {
                dcm[bs * m..(bs + 1) * m].copy_from_slice(&d_winner_cli);
            }
            let mut aff_local = Vec::new();
            for li in 0..m {
                if state.n1[li] == bs || state.n2[li] == bs {
                    aff_local.push(li);
                } else {
                    let d_c = d_winner_cli[li];
                    let n1_u = state.n1[li];
                    let n2_u = state.n2[li];
                    let d1_u = state.d1[li];
                    let d2_u = state.d2[li];
                    if (d_c < d1_u) || (d_c == d1_u && bs < n1_u) {
                        state.n2[li] = n1_u;
                        state.d2[li] = d1_u;
                        state.n1[li] = bs;
                        state.d1[li] = d_c;
                    } else if (d_c < d2_u) || (d_c == d2_u && bs < n2_u) {
                        state.n2[li] = bs;
                        state.d2[li] = d_c;
                    }
                }
            }
            if !aff_local.is_empty() {
                if let Some(ref dcm) = state.d_cli_med {
                    for &li in &aff_local {
                        let mut best_d = f64::INFINITY;
                        let mut sec_d = f64::INFINITY;
                        let mut s1 = 0usize;
                        let mut s2 = 0usize;
                        for slot in 0..k {
                            let v = dcm[slot * m + li];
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
                        state.n1[li] = s1;
                        state.d1[li] = best_d;
                        state.n2[li] = s2;
                        state.d2[li] = sec_d;
                    }
                } else {
                    let a_blk = (2_000_000 / k.max(1)).clamp(1, 2048);
                    for chunk in aff_local.chunks(a_blk) {
                        let sub_global: Vec<usize> = chunk.iter().map(|&li| clients[li]).collect();
                        let sub = provider.row_subset_cols_f64(&sub_global, &state.medoids);
                        for (ri, &li) in chunk.iter().enumerate() {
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
                            state.n1[li] = s1;
                            state.d1[li] = best_d;
                            state.n2[li] = s2;
                            state.d2[li] = sec_d;
                        }
                    }
                }
            }
            state.td = client_weights
                .iter()
                .zip(state.d1.iter())
                .map(|(&w, &d)| w * d)
                .sum();
            state.removal_losses =
                compute_removal_losses(&state.n1, &state.d1, &state.d2, client_weights, k);
            non_improving_examined = 0;
        } else {
            non_improving_examined += b;
            next_pos = end;
        }

        if next_pos >= num_non {
            pos = 0;
            sweeps += 1;
        } else {
            pos = next_pos;
        }

        if num_non == 0 || non_improving_examined >= num_non {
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

    finalize_bipartite_result(
        provider,
        clients,
        client_weights,
        &state.medoids,
        sweeps,
        regime_name,
        converged,
        evals_before,
    )
}

/// Bipartite `TriShell` PAM solver over weighted clients `(clients, client_weights)` and
/// facility pool `candidates` with strict `f64` guarantees (Theorem 10) and `!use_full_lb` tiling.
#[allow(clippy::too_many_arguments)]
pub fn trishell_bipartite_pam(
    provider: &DistanceProvider,
    clients: &[usize],
    client_weights: &[f64],
    candidates: &[usize],
    medoids_init: &[usize],
    p: u8,
    tol: f64,
    max_iter: usize,
    eager_fallback: bool,
    rng: Option<&mut FastRng>,
    b_size: usize,
    shuffle_non_medoids: bool,
    allow_anchor: bool,
    regime_name: &str,
) -> SolveResult {
    trishell_bipartite_pam_impl(
        provider,
        clients,
        client_weights,
        candidates,
        medoids_init,
        p,
        tol,
        max_iter,
        eager_fallback,
        rng,
        b_size,
        shuffle_non_medoids,
        allow_anchor,
        regime_name,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn trishell_bipartite_pam_impl(
    provider: &DistanceProvider,
    clients: &[usize],
    client_weights: &[f64],
    candidates: &[usize],
    medoids_init: &[usize],
    p: u8,
    tol: f64,
    max_iter: usize,
    eager_fallback: bool,
    rng: Option<&mut FastRng>,
    b_size: usize,
    shuffle_non_medoids: bool,
    allow_anchor: bool,
    regime_name: &str,
    force_tile_lb: bool,
) -> SolveResult {
    let evals_before = provider.evals();
    let p = if p == 2 { 2 } else { 1 };
    let m = clients.len();
    let n_cand = candidates.len();
    let k = medoids_init.len();
    let w_tot: f64 = client_weights.iter().sum();

    if k == 0 || m == 0 || n_cand == 0 || client_weights.len() != m || w_tot <= 0.0 {
        let mut sorted = medoids_init.to_vec();
        sorted.sort_unstable();
        let labels = if k > 0 && m > 0 {
            let (n1, _, _, _) = bipartite_nearest_two_f64(provider, clients, &sorted);
            n1.into_iter().map(|v| v as i64).collect()
        } else {
            vec![0i64; m]
        };
        return SolveResult {
            medoid_indices: sorted.into_iter().map(|v| v as i64).collect(),
            labels,
            total_deviation: 0.0,
            n_iter: 0,
            n_distance_evals: provider.evals().saturating_sub(evals_before),
            regime_used: regime_name.to_string(),
            converged: true,
            diagnostics: Vec::new(),
        };
    }

    if k == 1 {
        let mut costs = vec![0.0f64; n_cand];
        let b_blk = 256usize;
        let m_blk = 2048usize;
        for c0 in (0..n_cand).step_by(b_blk) {
            let c1 = (c0 + b_blk).min(n_cand);
            let batch_c = &candidates[c0..c1];
            let bc_len = batch_c.len();
            let mut acc = vec![0.0f64; bc_len];
            for r0 in (0..m).step_by(m_blk) {
                let r1 = (r0 + m_blk).min(m);
                let tile = provider.row_subset_cols_f64(&clients[r0..r1], batch_c);
                for ri in 0..(r1 - r0) {
                    let wr = client_weights[r0 + ri];
                    if wr == 0.0 {
                        continue;
                    }
                    let row = &tile[ri * bc_len..(ri + 1) * bc_len];
                    for j in 0..bc_len {
                        acc[j] += wr * row[j];
                    }
                }
            }
            costs[c0..c1].copy_from_slice(&acc);
        }
        let mut best_j = 0usize;
        let mut best_cost = costs[0];
        for (j, &c) in costs.iter().enumerate().skip(1) {
            if c < best_cost {
                best_cost = c;
                best_j = j;
            }
        }
        return SolveResult {
            medoid_indices: vec![candidates[best_j] as i64],
            labels: vec![0i64; m],
            total_deviation: best_cost,
            n_iter: 1,
            n_distance_evals: provider.evals().saturating_sub(evals_before),
            regime_used: regime_name.to_string(),
            converged: true,
            diagnostics: Vec::new(),
        };
    }

    let eps_scale = 1e-11f64;
    let mut state = BipartiteTriShellState::init(
        provider,
        clients,
        client_weights,
        candidates,
        medoids_init,
        p,
        eps_scale,
        force_tile_lb,
    );

    let init_non_local: Vec<usize> = (0..n_cand)
        .filter(|&cl| !state.is_medoid_cand[cl])
        .collect();
    if init_non_local.is_empty() {
        return finalize_bipartite_result(
            provider,
            clients,
            client_weights,
            &state.medoids,
            0,
            regime_name,
            true,
            evals_before,
        );
    }

    // ------------------------------------------------------------------
    // Mode A: Eager Bipartite TriShell-FasterPAM
    // ------------------------------------------------------------------
    if eager_fallback {
        let mut non_medoids_local = init_non_local;
        let mut num_non = non_medoids_local.len();

        // Initial bailout check
        if state.use_full_lb && num_non >= 64 && state.shells.n_pos > 0 {
            let (est_g, est_h) = non_medoids_local
                .par_chunks(2048)
                .map_init(
                    || (vec![0.0f64; k], vec![0.0f64; k]),
                    |(pref, suff), chunk| {
                        let mut eg = 0.0f64;
                        let mut eh = 0.0f64;
                        for &cl in chunk {
                            let off = cl * k;
                            let g_row = &state.g_lb_mat[off..off + k];
                            let h_row = &state.h_lb_mat[off..off + k];
                            let gs_row = &state.g_state[off..off + k];
                            pref[0] = 0.0;
                            for j in 1..k {
                                pref[j] = pref[j - 1] + g_row[j - 1];
                            }
                            suff[k - 1] = 0.0;
                            for j in (0..(k - 1)).rev() {
                                suff[j] = suff[j + 1] + g_row[j + 1];
                            }
                            let mut act_cnt = 0usize;
                            for j in 0..k {
                                let act_j = pref[j] + suff[j] + h_row[j] < 0.0;
                                if act_j {
                                    act_cnt += 1;
                                    eh += state.shells.cl_orig_idx[j].len() as f64;
                                }
                            }
                            if act_cnt > 0 {
                                for j in 0..k {
                                    let act_j = pref[j] + suff[j] + h_row[j] < 0.0;
                                    let other_act = act_cnt - usize::from(act_j);
                                    if other_act > 0 && gs_row[j] == 0 {
                                        eg += state.shells.cl_orig_idx[j].len() as f64;
                                    }
                                }
                            }
                        }
                        (eg, eh)
                    },
                )
                .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
            if (est_g + est_h) > 0.85 * (state.shells.n_pos * num_non) as f64 {
                return bipartite_faster_pam_loop_f64(
                    provider,
                    clients,
                    client_weights,
                    candidates,
                    state,
                    non_medoids_local,
                    0,
                    0,
                    b_size,
                    tol,
                    max_iter,
                    shuffle_non_medoids,
                    rng,
                    regime_name,
                    evals_before,
                );
            }
        }

        if shuffle_non_medoids {
            if let Some(r) = rng {
                r.shuffle(&mut non_medoids_local);
            }
        }

        let eff_b_size = if n_cand >= 8000 && b_size == 64 {
            120
        } else if n_cand >= 4000 && b_size == 64 {
            96
        } else {
            b_size
        };
        let b_step = eff_b_size.max(1).min(num_non);
        let mut pos = 0usize;
        let mut non_improving_examined = 0usize;
        let mut sweeps = 0usize;
        let mut converged = false;
        let batches_per_sweep = (num_non + b_step - 1) / b_step;
        let max_batches = max_iter.max(1) * batches_per_sweep.max(1);
        let n_pos_mode_a = state.shells.n_pos;
        let t_batch_thresh = if n_pos_mode_a <= 5000 && provider.d <= 4 {
            0.55
        } else {
            0.65
        };
        let mut consec_dense_batches = 0usize;
        let mut lb_batch: Vec<f64> = Vec::with_capacity(k * b_step);
        let mut pref_buf: Vec<f64> = Vec::with_capacity(k);
        let mut suff_buf: Vec<f64> = Vec::with_capacity(k);
        let mut g_lb_t: Vec<f64> = Vec::new();
        let mut h_lb_t: Vec<f64> = Vec::new();
        let mut g_cache_t: Vec<f64> = if state.use_full_lb {
            Vec::new()
        } else {
            vec![0.0f64; b_step * k]
        };
        let mut g_state_t: Vec<u8> = if state.use_full_lb {
            Vec::new()
        } else {
            vec![0u8; b_step * k]
        };
        let mut batch_global: Vec<usize> = Vec::with_capacity(b_step);

        for _ in 0..max_batches {
            if num_non == 0 {
                converged = true;
                if sweeps == 0 {
                    sweeps = 1;
                }
                break;
            }
            let end = num_non.min(pos + b_step);
            let (thresh, tie_tol) = pam_tolerances(tol, state.td);
            let thresh_eff = thresh.min(-tie_tol);

            let mut best_slot: isize = -1;
            let mut best_cand_local: isize = -1;
            let mut best_pool_idx: usize = 0;
            let mut best_delta = 0.0f64;
            let mut did_dense = false;

            {
                if shuffle_non_medoids && end - pos > 1 {
                    non_medoids_local[pos..end].sort_unstable();
                }
                let batch_loc = &non_medoids_local[pos..end];
                let m_b = batch_loc.len();

                if state.use_full_lb {
                    aggregate_lb_batch_into(
                        &state.g_lb_mat,
                        &state.h_lb_mat,
                        k,
                        batch_loc,
                        &mut lb_batch,
                        &mut pref_buf,
                        &mut suff_buf,
                    );
                } else {
                    g_lb_t.resize(k * m_b, 0.0);
                    h_lb_t.resize(k * m_b, 0.0);
                    g_cache_t.resize(k * m_b, 0.0);
                    g_state_t.resize(k * m_b, 0);
                    for (bi, &cl) in batch_loc.iter().enumerate() {
                        let base_t = bi * k;
                        for j in 0..k {
                            let (gv, hv, zs) = eval_cluster_shell_lb(
                                &state.shells,
                                j,
                                state.r_cand_med[j * n_cand + cl],
                                p,
                                eps_scale,
                                true,
                            );
                            g_lb_t[base_t + j] = gv;
                            h_lb_t[base_t + j] = hv;
                            if zs {
                                g_cache_t[base_t + j] = 0.0;
                                g_state_t[base_t + j] = 1;
                            } else {
                                g_state_t[base_t + j] = 0;
                            }
                        }
                    }
                    aggregate_lb_tile_into(
                        &g_lb_t,
                        &h_lb_t,
                        k,
                        m_b,
                        &mut lb_batch,
                        &mut pref_buf,
                        &mut suff_buf,
                    );
                }

                let min_lb = lb_batch.iter().copied().fold(f64::INFINITY, f64::min);
                if min_lb < thresh_eff {
                    if n_pos_mode_a > 0 {
                        let mut h_est = 0.0f64;
                        let mut g_est = 0.0f64;
                        for (bi, &cl) in batch_loc.iter().enumerate() {
                            let mut active_cnt = 0usize;
                            for j in 0..k {
                                if lb_batch[j * m_b + bi] < thresh_eff {
                                    active_cnt += 1;
                                }
                            }
                            for j in 0..k {
                                let m_j = state.shells.cl_orig_idx[j].len() as f64;
                                let act_j = lb_batch[j * m_b + bi] < thresh_eff;
                                if act_j {
                                    h_est += m_j;
                                }
                                let other_act = active_cnt - usize::from(act_j);
                                let gs_val = if state.use_full_lb {
                                    state.g_state[cl * k + j]
                                } else {
                                    g_state_t[bi * k + j]
                                };
                                if other_act > 0 && gs_val == 0 {
                                    g_est += m_j;
                                }
                            }
                        }
                        if (h_est + g_est) > t_batch_thresh * (n_pos_mode_a * m_b) as f64 {
                            did_dense = true;
                            batch_global.clear();
                            for &cl in batch_loc {
                                batch_global.push(candidates[cl]);
                            }
                            let (bs, bj, bd) = bipartite_batched_swap_deltas_f64(
                                provider,
                                clients,
                                client_weights,
                                &batch_global,
                                &state.n1,
                                &state.d1,
                                &state.d2,
                                &state.removal_losses,
                                tie_tol,
                            );
                            if bs >= 0 && bd < thresh_eff {
                                let bs_u = bs as usize;
                                let bc_loc = batch_loc[bj];
                                if provider.is_precomputed
                                    || state.r_cand_med[bs_u * n_cand + bc_loc] != 0.0
                                {
                                    best_slot = bs;
                                    best_cand_local = bc_loc as isize;
                                    best_pool_idx = pos + bj;
                                    best_delta = bd;
                                }
                            }
                        }
                    }

                    if !did_dense {
                        for slot in 0..k {
                            let tau_eff = if best_slot >= 0 && best_delta < thresh_eff {
                                best_delta - tie_tol
                            } else {
                                thresh_eff
                            };
                            let mut b_cands = Vec::new();
                            let mut b_loc_idx = Vec::new();
                            let mut b_pool_idx = Vec::new();
                            let mut lb_slot_surv = Vec::new();
                            for (bi, &cl) in batch_loc.iter().enumerate() {
                                let lb_v = lb_batch[slot * m_b + bi];
                                if lb_v < tau_eff {
                                    b_cands.push(cl);
                                    b_loc_idx.push(bi);
                                    b_pool_idx.push(pos + bi);
                                    lb_slot_surv.push(lb_v);
                                }
                            }
                            if b_cands.is_empty() {
                                continue;
                            }

                            let m_slot = state.shells.cl_orig_idx[slot].len();
                            let (anchor_net, ev_anc) = if allow_anchor
                                && provider.d > 32
                                && b_step >= 64
                                && b_cands.len() >= 64
                                && m_slot >= 128
                            {
                                build_slot_anchor_net(provider, &state.shells, slot, p)
                            } else {
                                (None, 0)
                            };
                            provider.add_evals(ev_anc);
                            if let Some(ref net) = anchor_net {
                                let (mask, tight, ev_q) = if state.use_full_lb {
                                    net.prune_chunk(
                                        provider,
                                        slot,
                                        &b_cands,
                                        None,
                                        Some(candidates),
                                        &lb_slot_surv,
                                        &state.g_lb_mat,
                                        &state.h_lb_mat,
                                        &state.g_cache,
                                        &state.g_state,
                                        tau_eff,
                                        p,
                                        eps_scale,
                                        state.removal_losses[slot],
                                        k,
                                    )
                                } else {
                                    net.prune_chunk(
                                        provider,
                                        slot,
                                        &b_cands,
                                        Some(&b_loc_idx),
                                        Some(candidates),
                                        &lb_slot_surv,
                                        &g_lb_t,
                                        &h_lb_t,
                                        &g_cache_t,
                                        &g_state_t,
                                        tau_eff,
                                        p,
                                        eps_scale,
                                        state.removal_losses[slot],
                                        k,
                                    )
                                };
                                provider.add_evals(ev_q);
                                let mut next_c = Vec::new();
                                let mut next_loc = Vec::new();
                                let mut next_pool = Vec::new();
                                let mut next_lb = Vec::new();
                                for (idx, &keep) in mask.iter().enumerate() {
                                    if keep {
                                        next_c.push(b_cands[idx]);
                                        next_loc.push(b_loc_idx[idx]);
                                        next_pool.push(b_pool_idx[idx]);
                                        next_lb.push(tight[idx]);
                                    }
                                }
                                b_cands = next_c;
                                b_loc_idx = next_loc;
                                b_pool_idx = next_pool;
                                lb_slot_surv = next_lb;
                                if b_cands.is_empty() {
                                    continue;
                                }
                            }
                            let anchor_h_ref =
                                anchor_net.as_ref().map(|n_ref| n_ref.anchor_h_cache.as_slice());

                            let (delta_vals, ev) = if state.use_full_lb {
                                eval_slot_batch(
                                    provider,
                                    &state.shells,
                                    slot,
                                    &b_cands,
                                    None,
                                    &state.r_cand_med,
                                    n_cand,
                                    Some(candidates),
                                    eps_scale,
                                    &mut state.g_cache,
                                    &mut state.g_state,
                                    anchor_h_ref,
                                )
                            } else {
                                eval_slot_batch(
                                    provider,
                                    &state.shells,
                                    slot,
                                    &b_cands,
                                    Some(&b_loc_idx),
                                    &state.r_cand_med,
                                    n_cand,
                                    Some(candidates),
                                    eps_scale,
                                    &mut g_cache_t,
                                    &mut g_state_t,
                                    anchor_h_ref,
                                )
                            };
                            provider.add_evals(ev);

                            for (idx, &val) in delta_vals.iter().enumerate() {
                                let tau_cur = if best_slot >= 0 && best_delta < thresh_eff {
                                    best_delta - tie_tol
                                } else {
                                    thresh_eff
                                };
                                if lb_slot_surv[idx] >= tau_cur {
                                    continue;
                                }
                                if val < tau_cur {
                                    best_delta = val;
                                    best_slot = slot as isize;
                                    best_cand_local = b_cands[idx] as isize;
                                    best_pool_idx = b_pool_idx[idx];
                                }
                            }
                        }
                    }
                }
            }

            if did_dense {
                consec_dense_batches += 1;
            } else {
                consec_dense_batches = 0;
            }

            let next_pos;
            if best_slot >= 0 {
                let bs = best_slot as usize;
                let bc_local = best_cand_local as usize;
                let m_out = state.medoids[bs];
                if state.in_cand[m_out] {
                    non_medoids_local[best_pool_idx] = state.cand_slot_of[m_out];
                    next_pos = end;
                } else {
                    non_medoids_local.remove(best_pool_idx);
                    num_non = non_medoids_local.len();
                    next_pos = end.saturating_sub(1);
                }
                state.incremental_swap_update(
                    provider,
                    clients,
                    client_weights,
                    candidates,
                    bs,
                    bc_local,
                    &non_medoids_local,
                );
                non_improving_examined = 0;
            } else {
                non_improving_examined += end - pos;
                next_pos = end;
            }

            if next_pos >= num_non {
                pos = 0;
                sweeps += 1;
            } else {
                pos = next_pos;
            }

            if num_non == 0 || non_improving_examined >= num_non {
                converged = true;
                if sweeps == 0 {
                    sweeps = 1;
                }
                break;
            }
            if sweeps >= max_iter {
                break;
            }
            if consec_dense_batches >= 6 {
                return bipartite_faster_pam_loop_f64(
                    provider,
                    clients,
                    client_weights,
                    candidates,
                    state,
                    non_medoids_local,
                    pos,
                    sweeps,
                    b_size,
                    tol,
                    max_iter,
                    shuffle_non_medoids,
                    None,
                    regime_name,
                    evals_before,
                );
            }
        }

        return finalize_bipartite_result(
            provider,
            clients,
            client_weights,
            &state.medoids,
            sweeps,
            regime_name,
            converged,
            evals_before,
        );
    }

    // ------------------------------------------------------------------
    // Mode B: Canonical Bipartite TriShell-FastPAM1
    // ------------------------------------------------------------------
    let mut converged = false;
    let mut n_iter = 0usize;
    let b_eval = 64usize;

    for _ in 0..max_iter {
        let (thresh, tie_tol) = pam_tolerances(tol, state.td);
        let thresh_eff = thresh.min(-tie_tol);
        let non_medoids_local: Vec<usize> = (0..n_cand)
            .filter(|&cl| !state.is_medoid_cand[cl])
            .collect();
        let num_non = non_medoids_local.len();
        if num_non == 0 {
            converged = true;
            break;
        }

        let mut best_slot: isize = -1;
        let mut best_cand_local: isize = -1;
        let mut best_seq_delta = 0.0f64;

        if state.use_full_lb {
            let lb_mat_sweep = aggregate_lb_batch(
                &state.g_lb_mat,
                &state.h_lb_mat,
                k,
                &non_medoids_local,
            );

            let mut fallback_single_pass = false;
            if num_non >= 64 && state.shells.n_pos > 0 {
                let mut est_g = 0.0f64;
                let mut est_h = 0.0f64;
                for j in 0..k {
                    let m_j = state.shells.cl_orig_idx[j].len() as f64;
                    let mut g_cnt = 0usize;
                    let mut h_cnt = 0usize;
                    for (c_pos, &cl) in non_medoids_local.iter().enumerate() {
                        if state.g_state[cl * k + j] == 0 {
                            g_cnt += 1;
                        }
                        if lb_mat_sweep[j * num_non + c_pos] < 0.0 {
                            h_cnt += 1;
                        }
                    }
                    est_g += m_j * (g_cnt as f64);
                    est_h += m_j * (h_cnt as f64);
                }
                if (est_g + est_h) > 0.50 * (state.shells.n_pos * num_non) as f64 {
                    fallback_single_pass = true;
                }
            }

            if fallback_single_pass {
                let batch_global: Vec<usize> =
                    non_medoids_local.iter().map(|&cl| candidates[cl]).collect();
                let (bs, bj, bd) = bipartite_batched_swap_deltas_f64(
                    provider,
                    clients,
                    client_weights,
                    &batch_global,
                    &state.n1,
                    &state.d1,
                    &state.d2,
                    &state.removal_losses,
                    tie_tol,
                );
                if bs >= 0 {
                    best_slot = bs;
                    best_cand_local = non_medoids_local[bj] as isize;
                    best_seq_delta = bd;
                }
            } else {
                for slot in 0..k {
                    let lb_slot = &lb_mat_sweep[slot * num_non..(slot + 1) * num_non];
                    let surv: Vec<usize> = (0..num_non)
                        .filter(|&i| lb_slot[i] < best_seq_delta - tie_tol)
                        .collect();
                    if surv.is_empty() {
                        continue;
                    }
                    let rem_slot = state.removal_losses[slot];
                    let m_slot = state.shells.cl_orig_idx[slot].len();
                    let (anchor_net, ev_anc_build) =
                        if allow_anchor && surv.len() >= 64 && m_slot >= 128 {
                            build_slot_anchor_net(provider, &state.shells, slot, p)
                        } else {
                            (None, 0)
                        };
                    provider.add_evals(ev_anc_build);
                    let anchor_h_ref =
                        anchor_net.as_ref().map(|net| net.anchor_h_cache.as_slice());

                    for chunk in surv.chunks(b_eval) {
                        let mut b_cands = Vec::new();
                        let mut lb_chunk = Vec::new();
                        for &pos_i in chunk {
                            if lb_slot[pos_i] < best_seq_delta - tie_tol {
                                b_cands.push(non_medoids_local[pos_i]);
                                lb_chunk.push(lb_slot[pos_i]);
                            }
                        }
                        if b_cands.is_empty() {
                            continue;
                        }

                        if let Some(ref net) = anchor_net {
                            let (mask, tight, ev_q) = net.prune_chunk(
                                provider,
                                slot,
                                &b_cands,
                                None,
                                Some(candidates),
                                &lb_chunk,
                                &state.g_lb_mat,
                                &state.h_lb_mat,
                                &state.g_cache,
                                &state.g_state,
                                best_seq_delta - tie_tol,
                                p,
                                eps_scale,
                                rem_slot,
                                k,
                            );
                            provider.add_evals(ev_q);
                            let mut next_c = Vec::new();
                            let mut next_lb = Vec::new();
                            for (idx, &keep) in mask.iter().enumerate() {
                                if keep {
                                    next_c.push(b_cands[idx]);
                                    next_lb.push(tight[idx]);
                                }
                            }
                            b_cands = next_c;
                            lb_chunk = next_lb;
                            if b_cands.is_empty() {
                                continue;
                            }
                        }

                        let (delta_vals, ev) = eval_slot_batch(
                            provider,
                            &state.shells,
                            slot,
                            &b_cands,
                            None,
                            &state.r_cand_med,
                            n_cand,
                            Some(candidates),
                            eps_scale,
                            &mut state.g_cache,
                            &mut state.g_state,
                            anchor_h_ref,
                        );
                        provider.add_evals(ev);

                        for (idx, &val) in delta_vals.iter().enumerate() {
                            if lb_chunk[idx] >= best_seq_delta - tie_tol {
                                continue;
                            }
                            if val < best_seq_delta - tie_tol {
                                best_seq_delta = val;
                                best_slot = slot as isize;
                                best_cand_local = b_cands[idx] as isize;
                            }
                        }
                    }
                }
            }
        } else {
            let b_tile = ((16 * 1024 * 1024) / (k.max(1) * 32)).clamp(64, 512);
            let mut g_lb_t = vec![0.0f64; b_tile * k];
            let mut h_lb_t = vec![0.0f64; b_tile * k];
            let mut g_cache_t = vec![0.0f64; b_tile * k];
            let mut g_state_t = vec![0u8; b_tile * k];
            let mut lb_tile: Vec<f64> = Vec::with_capacity(b_tile * k);
            let mut pref_buf: Vec<f64> = Vec::with_capacity(k);
            let mut suff_buf: Vec<f64> = Vec::with_capacity(k);
            let mut slot_min = vec![0.0f64; k];
            let mut slot_records: Vec<Vec<(usize, f64)>> = vec![Vec::new(); k];
            let mut slot_anchors: Vec<Option<SlotAnchorNet>> = (0..k).map(|_| None).collect();
            let mut slot_anchor_built = vec![false; k];
            let mut global_min_delta = 0.0f64;

            for tile in non_medoids_local.chunks(b_tile) {
                let m_t = tile.len();
                g_state_t[..m_t * k].fill(0);
                for (ti, &cl) in tile.iter().enumerate() {
                    let base_t = ti * k;
                    for j in 0..k {
                        let (gv, hv, zs) = eval_cluster_shell_lb(
                            &state.shells,
                            j,
                            state.r_cand_med[j * n_cand + cl],
                            p,
                            eps_scale,
                            true,
                        );
                        g_lb_t[base_t + j] = gv;
                        h_lb_t[base_t + j] = hv;
                        if zs {
                            g_cache_t[base_t + j] = 0.0;
                            g_state_t[base_t + j] = 1;
                        }
                    }
                }
                aggregate_lb_tile_into(
                    &g_lb_t,
                    &h_lb_t,
                    k,
                    m_t,
                    &mut lb_tile,
                    &mut pref_buf,
                    &mut suff_buf,
                );

                let mut prefix_slot_min = -tie_tol;
                for slot in 0..k {
                    let tau_tile = compute_tau_tile(global_min_delta, tie_tol);
                    prefix_slot_min = prefix_slot_min.min(slot_min[slot]);
                    let tau_slot = tau_tile.min(prefix_slot_min);
                    let lb_slot = &lb_tile[slot * m_t..(slot + 1) * m_t];
                    let surv_ti: Vec<usize> =
                        (0..m_t).filter(|&ti| lb_slot[ti] < tau_slot).collect();
                    if surv_ti.is_empty() {
                        continue;
                    }
                    let rem_slot = state.removal_losses[slot];
                    let m_slot = state.shells.cl_orig_idx[slot].len();
                    if allow_anchor && !slot_anchor_built[slot] && surv_ti.len() >= 64 && m_slot >= 128
                    {
                        let (net, ev_anc) = build_slot_anchor_net(provider, &state.shells, slot, p);
                        provider.add_evals(ev_anc);
                        slot_anchors[slot] = net;
                        slot_anchor_built[slot] = true;
                    }
                    let anchor_h_ref = slot_anchors[slot]
                        .as_ref()
                        .map(|net| net.anchor_h_cache.as_slice());

                    for chunk in surv_ti.chunks(b_eval) {
                        let tau_tile_cur = compute_tau_tile(global_min_delta, tie_tol);
                        let tau_cur = tau_tile_cur.min(prefix_slot_min).min(slot_min[slot]);

                        let mut b_cands = Vec::new();
                        let mut b_loc_idx = Vec::new();
                        let mut lb_chunk = Vec::new();
                        for &ti in chunk {
                            if lb_slot[ti] < tau_cur {
                                b_cands.push(tile[ti]);
                                b_loc_idx.push(ti);
                                lb_chunk.push(lb_slot[ti]);
                            }
                        }
                        if b_cands.is_empty() {
                            continue;
                        }
                        if let Some(ref net) = slot_anchors[slot] {
                            let (mask, tight, ev_q) = net.prune_chunk(
                                provider,
                                slot,
                                &b_cands,
                                Some(&b_loc_idx),
                                Some(candidates),
                                &lb_chunk,
                                &g_lb_t,
                                &h_lb_t,
                                &g_cache_t,
                                &g_state_t,
                                tau_cur,
                                p,
                                eps_scale,
                                rem_slot,
                                k,
                            );
                            provider.add_evals(ev_q);
                            let mut next_c = Vec::new();
                            let mut next_loc = Vec::new();
                            let mut next_lb = Vec::new();
                            for (idx, &keep) in mask.iter().enumerate() {
                                if keep {
                                    next_c.push(b_cands[idx]);
                                    next_loc.push(b_loc_idx[idx]);
                                    next_lb.push(tight[idx]);
                                }
                            }
                            b_cands = next_c;
                            b_loc_idx = next_loc;
                            lb_chunk = next_lb;
                            if b_cands.is_empty() {
                                continue;
                            }
                        }

                        let (delta_vals, ev) = eval_slot_batch(
                            provider,
                            &state.shells,
                            slot,
                            &b_cands,
                            Some(&b_loc_idx),
                            &state.r_cand_med,
                            n_cand,
                            Some(candidates),
                            eps_scale,
                            &mut g_cache_t,
                            &mut g_state_t,
                            anchor_h_ref,
                        );
                        provider.add_evals(ev);

                        for (idx, &val) in delta_vals.iter().enumerate() {
                            let cl = b_cands[idx];
                            let tau_tile_now = compute_tau_tile(global_min_delta, tie_tol);
                            if val < slot_min[slot] {
                                slot_min[slot] = val;
                                if val < tau_tile_now {
                                    slot_records[slot].push((cl, val));
                                }
                            }
                            if val < global_min_delta {
                                global_min_delta = val;
                            }
                        }
                    }
                    prefix_slot_min = prefix_slot_min.min(slot_min[slot]);
                }
            }

            for (slot, recs) in slot_records.iter().enumerate() {
                for &(cl, val) in recs {
                    if val < best_seq_delta - tie_tol {
                        best_seq_delta = val;
                        best_slot = slot as isize;
                        best_cand_local = cl as isize;
                    }
                }
            }
        }

        if best_slot < 0 || !(best_seq_delta < thresh_eff) {
            converged = true;
            break;
        }

        let bs = best_slot as usize;
        let bc_local = best_cand_local as usize;
        let next_non_local: Vec<usize> = (0..n_cand)
            .filter(|&cl| {
                cl != bc_local
                    && (!state.is_medoid_cand[cl] || candidates[cl] == state.medoids[bs])
            })
            .collect();
        state.incremental_swap_update(
            provider,
            clients,
            client_weights,
            candidates,
            bs,
            bc_local,
            &next_non_local,
        );
        n_iter += 1;
    }

    finalize_bipartite_result(
        provider,
        clients,
        client_weights,
        &state.medoids,
        n_iter,
        regime_name,
        converged,
        evals_before,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coreset::{bipartite_pam_with_provider, BipartiteInit};
    use crate::distance::pairwise_distances;
    use crate::pam::fast_pam1_unpruned;
    use crate::types::{AblationConfig, AssumptionClass, PrecisionMode};
    use crate::validation::ValidatedFeatures;

    fn make_clustered_f64(n: usize, k: usize, d: usize, spread: f64, seed: u64) -> Vec<f64> {
        let mut rng = FastRng::from_seed(seed);
        let mut centers = vec![0.0f64; k * d];
        for c in 0..k {
            for j in 0..d {
                centers[c * d + j] = (rng.next_f64() * 2.0 - 1.0) * spread;
            }
        }
        let mut x = vec![0.0f64; n * d];
        for i in 0..n {
            let c = i % k;
            for j in 0..d {
                x[i * d + j] = centers[c * d + j] + (rng.next_f64() * 2.0 - 1.0) * 0.6;
            }
        }
        x
    }

    fn build_f64_provider(x: &[f64], n: usize, d: usize, metric: MetricKind, force_tiled: bool) -> DistanceProvider {
        let ac = if metric.is_strict_metric() {
            AssumptionClass::A1
        } else {
            AssumptionClass::A2
        };
        DistanceProvider::from_features(
            &ValidatedFeatures::F64 {
                data: x.to_vec(),
                n,
                d,
            },
            metric,
            metric.is_strict_metric(),
            ac,
            force_tiled,
            PrecisionMode::F64,
            false,
            0.4,
        )
    }

    fn p_for(metric: MetricKind) -> u8 {
        if matches!(metric, MetricKind::SqEuclidean | MetricKind::Cosine) {
            2
        } else {
            1
        }
    }

    fn bipartite_fast_pam1_oracle(
        provider: &DistanceProvider,
        clients: &[usize],
        client_weights: &[f64],
        candidates: &[usize],
        medoids_init: &[usize],
        tol: f64,
        max_iter: usize,
    ) -> SolveResult {
        let evals_before = provider.evals();
        let n = provider.n;
        let k = medoids_init.len();
        let mut medoids = medoids_init.to_vec();
        let mut is_med = vec![false; n];
        for &m in &medoids {
            is_med[m] = true;
        }
        let (mut n1, _, mut d1, mut d2) = bipartite_nearest_two_f64(provider, clients, &medoids);
        let mut td: f64 = client_weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
        let mut converged = false;
        let mut n_iter = 0usize;
        for _ in 0..max_iter {
            let (thresh, tie_tol) = pam_tolerances(tol, td);
            let thresh_eff = thresh.min(-tie_tol);
            let rem = compute_removal_losses(&n1, &d1, &d2, client_weights, k);
            let non_meds: Vec<usize> = candidates.iter().copied().filter(|&c| !is_med[c]).collect();
            if non_meds.is_empty() {
                converged = true;
                break;
            }
            let (bs, bj, bd) = bipartite_batched_swap_deltas_f64(
                provider,
                clients,
                client_weights,
                &non_meds,
                &n1,
                &d1,
                &d2,
                &rem,
                tie_tol,
            );
            if bs < 0 || !(bd < thresh_eff) {
                converged = true;
                break;
            }
            let bs_u = bs as usize;
            let bc = non_meds[bj];
            let m_out = medoids[bs_u];
            medoids[bs_u] = bc;
            is_med[m_out] = false;
            is_med[bc] = true;
            let (nn1, _, nd1, nd2) = bipartite_nearest_two_f64(provider, clients, &medoids);
            n1 = nn1;
            d1 = nd1;
            d2 = nd2;
            td = client_weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum();
            n_iter += 1;
        }
        finalize_bipartite_result(
            provider,
            clients,
            client_weights,
            &medoids,
            n_iter,
            "oracle",
            converged,
            evals_before,
        )
    }

    #[test]
    fn trishell_mode_b_tiled_lb_bit_exact_parity_all_metrics() {
        let n = 260usize;
        let d = 10usize;
        let k = 6usize;
        let x = make_clustered_f64(n, k, d, 6.0, 2026);
        let mut w = vec![1.0f64; n];
        for i in (0..n).step_by(7) {
            w[i] = 0.0;
        }
        w[3] = 2.5;
        let init = vec![1usize, 40, 81, 122, 163, 204];

        for metric in [
            MetricKind::Euclidean,
            MetricKind::SqEuclidean,
            MetricKind::Manhattan,
            MetricKind::Cosine,
            MetricKind::Chebyshev,
        ] {
            let p = p_for(metric);
            for &tol in &[0.05, 1e-16] {
                let p_fp1 = build_f64_provider(&x, n, d, metric, true);
                let p_full = build_f64_provider(&x, n, d, metric, true);
                let p_tile = build_f64_provider(&x, n, d, metric, true);

                let res_fp1 = fast_pam1_unpruned(&p_fp1, k, &w, &init, tol, 30);
                let res_full = trishell_pam_core_impl(
                    &p_full,
                    &init,
                    &w,
                    p,
                    tol,
                    30,
                    false,
                    None,
                    64,
                    false,
                    true,
                    "ts_full",
                    "fb",
                    false,
                );
                let res_tile = trishell_pam_core_impl(
                    &p_tile,
                    &init,
                    &w,
                    p,
                    tol,
                    30,
                    false,
                    None,
                    64,
                    false,
                    true,
                    "ts_tile",
                    "fb",
                    true,
                );

                assert_eq!(res_tile.medoid_indices, res_full.medoid_indices);
                assert_eq!(res_tile.labels, res_full.labels);
                assert_eq!(res_tile.n_iter, res_full.n_iter);
                assert!((res_tile.total_deviation - res_full.total_deviation).abs() <= 1e-12);

                assert_eq!(res_tile.medoid_indices, res_fp1.medoid_indices);
                assert_eq!(res_tile.labels, res_fp1.labels);
                assert_eq!(res_tile.n_iter, res_fp1.n_iter);
                assert!((res_tile.total_deviation - res_fp1.total_deviation).abs() <= 1e-12);
            }
        }

        // Certified Precomputed metric parity
        let d_mat = pairwise_distances(&x, n, None, d, MetricKind::Euclidean, PrecisionMode::F64, false).unwrap();
        let p_pre_fp1 = DistanceProvider::from_precomputed(&d_mat, n, true, AssumptionClass::A1);
        let p_pre_tile = DistanceProvider::from_precomputed(&d_mat, n, true, AssumptionClass::A1);
        let r_fp1 = fast_pam1_unpruned(&p_pre_fp1, k, &w, &init, 0.05, 30);
        let r_tile = trishell_pam_core_impl(
            &p_pre_tile,
            &init,
            &w,
            1,
            0.05,
            30,
            false,
            None,
            64,
            false,
            true,
            "ts_pre_tile",
            "fb",
            true,
        );
        assert_eq!(r_tile.medoid_indices, r_fp1.medoid_indices);
        assert_eq!(r_tile.labels, r_fp1.labels);
        assert_eq!(r_tile.n_iter, r_fp1.n_iter);
        assert!((r_tile.total_deviation - r_fp1.total_deviation).abs() <= 1e-12);

        // Multi-tile verification (n = 750 > b_tile = 512)
        let n_big = 750usize;
        let k_big = 8usize;
        let x_big = make_clustered_f64(n_big, k_big, 8, 8.0, 991);
        let w_big = vec![1.0f64; n_big];
        let init_big: Vec<usize> = (0..k_big).map(|j| j * 80).collect();
        let pb_full = build_f64_provider(&x_big, n_big, 8, MetricKind::Euclidean, true);
        let pb_tile = build_f64_provider(&x_big, n_big, 8, MetricKind::Euclidean, true);
        let rf = trishell_pam_core_impl(
            &pb_full, &init_big, &w_big, 1, 0.01, 20, false, None, 64, false, true, "full", "fb", false,
        );
        let rt = trishell_pam_core_impl(
            &pb_tile, &init_big, &w_big, 1, 0.01, 20, false, None, 64, false, true, "tile", "fb", true,
        );
        assert_eq!(rt.medoid_indices, rf.medoid_indices);
        assert_eq!(rt.labels, rf.labels);
        assert_eq!(rt.n_iter, rf.n_iter);
        // Verify tiled Mode B does not blow up evals to O(k^2 (n-k))
        assert!(
            (rt.n_distance_evals as f64) <= 1.35 * (rf.n_distance_evals as f64),
            "tiled evals={} full evals={}",
            rt.n_distance_evals,
            rf.n_distance_evals
        );
    }

    #[test]
    fn trishell_mode_a_tiled_lb_and_anchor_net_gate_m1_lock() {
        let n = 400usize;
        let d = 40usize;
        let k = 3usize;
        let x = make_clustered_f64(n, k, d, 7.0, 31415);
        let mut w = vec![1.0f64; n];
        w[0] = 0.0;
        let init = vec![1usize, 130, 260];

        // 1. Mode A !use_full_lb 1-swap optimality across metrics
        for metric in [MetricKind::Euclidean, MetricKind::SqEuclidean, MetricKind::Cosine] {
            let prov = build_f64_provider(&x, n, d, metric, true);
            let mut rng = FastRng::from_seed(17);
            let res = trishell_pam_core_impl(
                &prov,
                &init,
                &w,
                p_for(metric),
                0.0,
                30,
                true,
                Some(&mut rng),
                64,
                true,
                true,
                "mode_a_tile",
                "fb",
                true,
            );
            assert!(res.converged);
            let meds: Vec<usize> = res.medoid_indices.iter().map(|&v| v as usize).collect();
            let (n1, _, d1, d2) = prov.nearest_two_f64(&meds);
            let td: f64 = w.iter().zip(d1.iter()).map(|(&wi, &di)| wi * di).sum();
            let (thresh, tie_tol) = pam_tolerances(0.0, td);
            let thresh_eff = thresh.min(-tie_tol);
            let rem = compute_removal_losses(&n1, &d1, &d2, &w, k);
            let mut is_med = vec![false; n];
            for &m in &meds {
                is_med[m] = true;
            }
            let non_med: Vec<usize> = (0..n).filter(|&i| !is_med[i]).collect();
            let (_, _, bd, _) =
                prov.batched_swap_deltas_f64(&meds, &non_med, &n1, &d1, &d2, &w, &rem, tie_tol);
            assert!(bd >= thresh_eff - 1e-11, "Mode A tiled not 1-swap optimal: bd={bd}");
        }

        // 2. M1 Monograph lock: b_step == 64 (batch_size == 64) & m_slot >= 128 triggers Mode A anchor net
        let n_anc = 720usize;
        let x_anc = make_clustered_f64(n_anc, 3, d, 8.0, 2718);
        let w_anc = vec![1.0f64; n_anc];
        let init_anc = vec![0usize, 1, 2];
        let p_anc = build_f64_provider(&x_anc, n_anc, d, MetricKind::Euclidean, true);
        let p_no_anc = build_f64_provider(&x_anc, n_anc, d, MetricKind::Euclidean, true);
        let mut r1 = FastRng::from_seed(55);
        let mut r2 = FastRng::from_seed(55);
        let res_anc = trishell_pam_core(
            &p_anc, &init_anc, &w_anc, 1, 0.0, 20, true, Some(&mut r1), 64, true, true, "ma", "fb",
        );
        let res_no_anc = trishell_pam_core(
            &p_no_anc, &init_anc, &w_anc, 1, 0.0, 20, true, Some(&mut r2), 64, true, false, "ma", "fb",
        );
        assert!(res_anc.converged);
        assert!(res_no_anc.converged);
        assert!(
            res_anc.n_distance_evals <= res_no_anc.n_distance_evals,
            "Expected anchor-net at b_step==64, m_slot>=128 to reduce/match evals: anc={}, no_anc={}",
            res_anc.n_distance_evals,
            res_no_anc.n_distance_evals
        );
    }

    #[test]
    fn trishell_mode_b_anchor_net_hoist_parity_and_evals() {
        // Low-intrinsic-dimension clusters in d=40 so shell LBs leave large surv (>=128)
        // and the hoisted 16-point Lipschitz anchor net prunes candidates effectively.
        let n = 600usize;
        let d = 40usize;
        let k = 3usize;
        let x_low = make_clustered_f64(n, k, 2, 12.0, 4242);
        let mut x = vec![0.0f64; n * d];
        for i in 0..n {
            x[i * d] = x_low[i * 2];
            x[i * d + 1] = x_low[i * 2 + 1];
        }
        let w = vec![1.0f64; n];
        let init = vec![0usize, 1, 2];

        for force_tile in [false, true] {
            let p_fp1 = build_f64_provider(&x, n, d, MetricKind::Euclidean, true);
            let p_anc = build_f64_provider(&x, n, d, MetricKind::Euclidean, true);
            let p_no = build_f64_provider(&x, n, d, MetricKind::Euclidean, true);

            let r_fp1 = fast_pam1_unpruned(&p_fp1, k, &w, &init, 0.01, 20);
            let r_anc = trishell_pam_core_impl(
                &p_anc, &init, &w, 1, 0.01, 20, false, None, 64, false, true, "anc", "fb", force_tile,
            );
            let r_no = trishell_pam_core_impl(
                &p_no, &init, &w, 1, 0.01, 20, false, None, 64, false, false, "no", "fb", force_tile,
            );
            assert_eq!(r_anc.medoid_indices, r_fp1.medoid_indices);
            assert_eq!(r_anc.labels, r_fp1.labels);
            assert_eq!(r_anc.n_iter, r_fp1.n_iter);
            assert_eq!(r_no.medoid_indices, r_fp1.medoid_indices);
            assert!((r_anc.total_deviation - r_fp1.total_deviation).abs() <= 1e-11);
            assert!(
                r_anc.n_distance_evals <= r_no.n_distance_evals,
                "force_tile={force_tile}: anc evals={} > no_anc evals={}",
                r_anc.n_distance_evals,
                r_no.n_distance_evals
            );
        }
    }

    #[test]
    fn trishell_p2_single_pass_init_and_swap_near_tie_guard() {
        let n = 120usize;
        let d = 6usize;
        let k = 4usize;
        let mut x = make_clustered_f64(n, k, d, 5.0, 777);
        // Inject near-identical unit vectors & zero-norm vectors to exercise 3-nearest tie guard
        for j in 0..d {
            x[10 * d + j] = x[0 * d + j];
            x[11 * d + j] = x[0 * d + j] + 1e-15 * ((j + 1) as f64);
            x[12 * d + j] = 0.0;
        }
        let w = vec![1.0f64; n];
        let init = vec![0usize, 11, 45, 90];

        for metric in [MetricKind::SqEuclidean, MetricKind::Cosine] {
            let prov_init = build_f64_provider(&x, n, d, metric, true);
            assert_eq!(prov_init.evals(), 0);
            let _state = TriShellState::init(&prov_init, &init, &w, 2, 1e-11);
            // Single-pass init: exactly n * k evals (not 2 * n * k!)
            assert_eq!(prov_init.evals(), (n * k) as u64);

            let prov_fp1 = build_f64_provider(&x, n, d, metric, true);
            let prov_ts = build_f64_provider(&x, n, d, metric, true);
            let r_fp1 = fast_pam1_unpruned(&prov_fp1, k, &w, &init, 0.0, 25);
            let r_ts = trishell_pam_core(
                &prov_ts, &init, &w, 2, 0.0, 25, false, None, 64, false, true, "ts", "fb",
            );
            assert_eq!(r_ts.medoid_indices, r_fp1.medoid_indices);
            assert_eq!(r_ts.labels, r_fp1.labels);
            assert_eq!(r_ts.n_iter, r_fp1.n_iter);
            assert!((r_ts.total_deviation - r_fp1.total_deviation).abs() <= 1e-12);
        }
    }

    #[test]
    fn trishell_strict_f64_under_auto_f32_gemm_dc_offset() {
        let n = 200usize;
        let d = 64usize;
        let k = 4usize;
        let mut x_f64 = make_clustered_f64(n, k, d, 4.0, 888);
        // Large DC offset (1e5) where f32 cancellation corrupts L2/Cosine distances
        for v in &mut x_f64 {
            *v += 1.0e5;
        }
        let w = vec![1.0f64; n];
        let init = vec![2usize, 50, 100, 150];

        for metric in [MetricKind::Euclidean, MetricKind::SqEuclidean, MetricKind::Cosine] {
            let prov_auto = DistanceProvider::from_features(
                &ValidatedFeatures::F64 {
                    data: x_f64.clone(),
                    n,
                    d,
                },
                metric,
                metric.is_strict_metric(),
                if metric.is_strict_metric() {
                    AssumptionClass::A1
                } else {
                    AssumptionClass::A2
                },
                true,
                PrecisionMode::Auto,
                false,
                0.4,
            );
            let prov_f64 = build_f64_provider(&x_f64, n, d, metric, true);
            assert!(prov_auto.use_f32_gemm());
            assert!(prov_auto.needs_f64_finalization);

            // Mode B parity under Auto vs F64
            let rb_auto = trishell_pam_core(
                &prov_auto,
                &init,
                &w,
                p_for(metric),
                0.0,
                25,
                false,
                None,
                64,
                false,
                true,
                "ts_auto",
                "fb",
            );
            let rb_f64 = trishell_pam_core(
                &prov_f64,
                &init,
                &w,
                p_for(metric),
                0.0,
                25,
                false,
                None,
                64,
                false,
                true,
                "ts_f64",
                "fb",
            );
            assert_eq!(rb_auto.medoid_indices, rb_f64.medoid_indices);
            assert_eq!(rb_auto.labels, rb_f64.labels);
            assert_eq!(rb_auto.n_iter, rb_f64.n_iter);
            assert!((rb_auto.total_deviation - rb_f64.total_deviation).abs() <= 1e-9);

            // Bipartite Mode B parity under Auto vs F64
            let clients: Vec<usize> = (0..n).step_by(2).collect();
            let cw = vec![1.0f64; clients.len()];
            let cands: Vec<usize> = (0..n).collect();
            let rbp_auto = trishell_bipartite_pam(
                &prov_auto,
                &clients,
                &cw,
                &cands,
                &init,
                p_for(metric),
                0.0,
                25,
                false,
                None,
                64,
                false,
                true,
                "bp_auto",
            );
            let rbp_f64 = trishell_bipartite_pam(
                &prov_f64,
                &clients,
                &cw,
                &cands,
                &init,
                p_for(metric),
                0.0,
                25,
                false,
                None,
                64,
                false,
                true,
                "bp_f64",
            );
            assert_eq!(rbp_auto.medoid_indices, rbp_f64.medoid_indices);
            assert_eq!(rbp_auto.labels, rbp_f64.labels);
            assert_eq!(rbp_auto.n_iter, rbp_f64.n_iter);
            assert!((rbp_auto.total_deviation - rbp_f64.total_deviation).abs() <= 1e-9);
        }
    }

    #[test]
    fn trishell_sub_ulp_tau_tol_s1_no_cycling() {
        // Equidistant points on S^1 (unit circle in R^2) with sub-ULP tol = 1e-16 and tol = 0.0
        let n = 64usize;
        let d = 2usize;
        let mut x = vec![0.0f64; n * d];
        for i in 0..n {
            let theta = 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
            x[i * 2] = theta.cos();
            x[i * 2 + 1] = theta.sin();
        }
        let w = vec![1.0f64; n];
        let init = vec![0usize, 16, 32, 48];
        let clients: Vec<usize> = (0..n).collect();
        let cands: Vec<usize> = (0..n).collect();

        for metric in [MetricKind::Cosine, MetricKind::SqEuclidean] {
            let prov = build_f64_provider(&x, n, d, metric, true);
            for &tol in &[1e-16, 0.0] {
                let rb = trishell_pam_core(
                    &prov, &init, &w, 2, tol, 20, false, None, 64, false, true, "mb", "fb",
                );
                assert!(rb.converged);
                assert!(rb.n_iter < 20);

                let mut rng = FastRng::from_seed(11);
                let ra = trishell_pam_core(
                    &prov,
                    &init,
                    &w,
                    2,
                    tol,
                    20,
                    true,
                    Some(&mut rng),
                    64,
                    true,
                    true,
                    "ma",
                    "fb",
                );
                assert!(ra.converged);

                let rbp = trishell_bipartite_pam(
                    &prov, &clients, &w, &cands, &init, 2, tol, 20, false, None, 64, false, true, "bp",
                );
                assert!(rbp.converged);
                assert!(rbp.n_iter < 20);
            }
        }
    }

    #[test]
    fn trishell_bipartite_pam_parity_and_edge_cases() {
        let n = 160usize;
        let d = 8usize;
        let k = 4usize;
        let x = make_clustered_f64(n, k, d, 6.0, 2027);

        let clients: Vec<usize> = (0..n).step_by(2).collect(); // even indices
        let m = clients.len();
        let mut cw = vec![1.0f64; m];
        for i in (0..m).step_by(6) {
            cw[i] = 0.0; // zero-weight clients must still get valid labels
        }
        cw[1] = 3.0;
        let cands_disjoint: Vec<usize> = (1..n).step_by(2).collect(); // odd indices
        let explicit_out_of_pool = vec![0usize, 2, 4, 6]; // outside odd cands_disjoint!
        let cands_all: Vec<usize> = (0..n).collect();
        let init_in_pool = vec![1usize, 41, 81, 121];

        for metric in [
            MetricKind::Euclidean,
            MetricKind::SqEuclidean,
            MetricKind::Manhattan,
            MetricKind::Cosine,
            MetricKind::Chebyshev,
        ] {
            let p = p_for(metric);
            let prov = build_f64_provider(&x, n, d, metric, true);

            // 1. Mode B full vs tiled vs exact FastPAM1 oracle (disjoint clients/cands + out-of-pool init)
            let eb_o = prov.evals();
            let r_oracle = bipartite_fast_pam1_oracle(
                &prov,
                &clients,
                &cw,
                &cands_disjoint,
                &explicit_out_of_pool,
                0.05,
                25,
            );
            assert_eq!(prov.evals() - eb_o, r_oracle.n_distance_evals);

            for force_tile in [false, true] {
                let eb = prov.evals();
                let r_ts = trishell_bipartite_pam_impl(
                    &prov,
                    &clients,
                    &cw,
                    &cands_disjoint,
                    &explicit_out_of_pool,
                    p,
                    0.05,
                    25,
                    false,
                    None,
                    64,
                    false,
                    true,
                    "bp_mode_b",
                    force_tile,
                );
                assert_eq!(prov.evals() - eb, r_ts.n_distance_evals);
                assert_eq!(r_ts.labels.len(), m);
                assert_eq!(r_ts.medoid_indices, r_oracle.medoid_indices);
                assert_eq!(r_ts.labels, r_oracle.labels);
                assert_eq!(r_ts.n_iter, r_oracle.n_iter);
                assert!((r_ts.total_deviation - r_oracle.total_deviation).abs() <= 1e-11);
            }

            // 2. Mode A full vs tiled & bipartite_pam_with_provider comparison
            let mut rng_bp = FastRng::from_seed(77);
            let abl = AblationConfig::default();
            let r_bp = bipartite_pam_with_provider(
                &prov,
                &clients,
                &cw,
                k,
                Some(&cands_disjoint),
                BipartiteInit::Explicit(&explicit_out_of_pool),
                32,
                0.05,
                25,
                Some(metric.is_strict_metric()),
                &abl,
                &mut rng_bp,
            )
            .unwrap();

            for force_tile in [false, true] {
                let mut rng_a = FastRng::from_seed(77);
                let r_a = trishell_bipartite_pam_impl(
                    &prov,
                    &clients,
                    &cw,
                    &cands_disjoint,
                    &explicit_out_of_pool,
                    p,
                    0.05,
                    25,
                    true,
                    Some(&mut rng_a),
                    32,
                    true,
                    true,
                    "bp_mode_a",
                    force_tile,
                );
                assert!(r_a.converged);
                assert_eq!(r_a.labels.len(), m);
                // Check 1-swap local optimality over (clients, cands_disjoint)
                let meds: Vec<usize> = r_a.medoid_indices.iter().map(|&v| v as usize).collect();
                let mut is_med = vec![false; n];
                for &mv in &meds {
                    is_med[mv] = true;
                }
                let non_med: Vec<usize> =
                    cands_disjoint.iter().copied().filter(|&c| !is_med[c]).collect();
                let (n1, _, d1, d2) = bipartite_nearest_two_f64(&prov, &clients, &meds);
                let td: f64 = cw.iter().zip(d1.iter()).map(|(&wi, &di)| wi * di).sum();
                let (thresh, tie_tol) = pam_tolerances(0.05, td);
                let thresh_eff = thresh.min(-tie_tol);
                let rem = compute_removal_losses(&n1, &d1, &d2, &cw, k);
                let (_, _, bd) = bipartite_batched_swap_deltas_f64(
                    &prov, &clients, &cw, &non_med, &n1, &d1, &d2, &rem, tie_tol,
                );
                assert!(bd >= thresh_eff - 1e-11, "Mode A bipartite not 1-swap optimal: bd={bd}");
                assert!(r_a.total_deviation <= r_bp.total_deviation + 1.0);
            }
        }

        // 3. Edge cases: k == 1, k == candidates.len() (num_non == 0), and certified Precomputed
        let prov_euc = build_f64_provider(&x, n, d, MetricKind::Euclidean, true);
        let r_k1 = trishell_bipartite_pam(
            &prov_euc, &clients, &cw, &cands_all, &[10usize], 1, 0.0, 10, false, None, 64, false, true, "k1",
        );
        assert_eq!(r_k1.medoid_indices.len(), 1);
        assert_eq!(r_k1.labels, vec![0i64; m]);
        assert!(r_k1.converged);

        let r_all = trishell_bipartite_pam(
            &prov_euc,
            &clients,
            &cw,
            &init_in_pool,
            &init_in_pool,
            1,
            0.0,
            10,
            false,
            None,
            64,
            false,
            true,
            "num_non_0",
        );
        assert_eq!(r_all.medoid_indices, vec![1, 41, 81, 121]);
        assert_eq!(r_all.n_iter, 0);
        assert!(r_all.converged);

        let d_mat = pairwise_distances(&x, n, None, d, MetricKind::Euclidean, PrecisionMode::F64, false).unwrap();
        let prov_pre = DistanceProvider::from_precomputed(&d_mat, n, true, AssumptionClass::A1);
        let r_pre_oracle = bipartite_fast_pam1_oracle(
            &prov_pre, &clients, &cw, &cands_disjoint, &explicit_out_of_pool, 0.05, 25,
        );
        let r_pre_ts = trishell_bipartite_pam(
            &prov_pre, &clients, &cw, &cands_disjoint, &explicit_out_of_pool, 1, 0.05, 25, false, None, 64, false, true, "bp_pre",
        );
        assert_eq!(r_pre_ts.medoid_indices, r_pre_oracle.medoid_indices);
        assert_eq!(r_pre_ts.labels, r_pre_oracle.labels);
        assert_eq!(r_pre_ts.n_iter, r_pre_oracle.n_iter);
        assert!((r_pre_ts.total_deviation - r_pre_oracle.total_deviation).abs() <= 1e-11);
    }

    #[test]
    fn trishell_mode_b_tiled_tau_tile_boundary_and_ulp_tie_chain_parity() {
        // Multi-tile (b_tile = 512, n = 2950, k = 3 => 6 tiles) / multi-slot tie-chain:
        // Cluster 0 = {0, 3, 6}, Cluster 1 = {1, 4, 5}, Cluster 2 = {2, 7..n}.
        // x_g > r0 ensures o = 3, 4, 5, 6 stay in owner slot (never enter d_oc < d1_o).
        // Tile 0: c_g = 10 at slot = 1 has delta = G = -540.0
        // Tile 1: c_A = 600 at slot = 0 has delta = G + 2.0 * tie_tol (exact) or +1 ULP (perturbed)
        // Tile 2: c_B = 1200 at slot = 0 has delta = G + tie_tol
        // Canonical FastPAM1 accepts c_A (blocking c_B), then accepts c_g.
        let n = 2950usize;
        let k = 3usize;
        let init = vec![0usize, 1, 2];
        let c_g = 10usize;
        let c_a = 600usize;
        let c_b = 1200usize;
        let d_m2 = 650.0f64; // d(0, 2) = d(1, 2) = 650.0
        let r0 = 950.0f64;
        let r1 = 950.0f64;
        let r2 = 1295.0f64;
        let d_far = 1300.0f64;
        let x_g = 1002.5f64;
        let g_val = d_m2 + (x_g - r1) + (x_g - r1) - r2; // -540.0 exact
        let tol = 1e-4f64; // thresh = -1e-4 * td (~ -381.5 > -540.0), tie_tol = 1e-12 * td
        let ulp_g = 2.0f64.powi(-43); // ULP in [512, 1024)

        for ulp_perturbed in [false, true] {
            let w = vec![1.0f64; n];
            let td_rest = 2.0 * r0 + 2.0 * r1 + ((n - 8) as f64) * r2; // 3_813_690.0
            let d7_2 = if !ulp_perturbed {
                // Make td = 1e12 * 2^-18 so tie_tol = 1e-12 * td = 2^-18 is an exact power of 2.
                let td_target = 1_000_000_000_000.0 * 2.0f64.powi(-18);
                td_target - td_rest
            } else {
                // Shift td so tie_tol = 1e-12 * td has fractional part ~0.6 ULP at 540.0,
                // making (G + tie_tol) round UP and (G + 2*tie_tol) round DOWN.
                let td_target = (33_554_432.6 * ulp_g) / 1e-12;
                td_target - td_rest
            };
            assert!((650.0..=d_far).contains(&d7_2));
            let td_init = td_rest + d7_2;
            let (_, tie_tol) = pam_tolerances(tol, td_init);

            let (val_a_target, val_b_target) = if !ulp_perturbed {
                (g_val + 2.0 * tie_tol, g_val + tie_tol)
            } else {
                // 1 ULP ABOVE (g_val + 2.0 * tie_tol) (negative float => to_bits() - 1)
                let va = f64::from_bits((g_val + 2.0 * tie_tol).to_bits() - 1);
                let vb = g_val + tie_tol;
                (va, vb)
            };
            let x_a = val_a_target + (r0 - d_m2) + (r0 - x_g) + r2;
            let x_b = val_b_target + (r0 - d_m2) + (r0 - x_g) + r2;

            // Verify exact tie-chain inequalities before building the metric matrix
            let val_a = d_m2 + (x_a - r0) + (x_g - r0) - r2;
            let val_b = d_m2 + (x_b - r0) + (x_g - r0) - r2;
            assert!(val_a < 0.0 - tie_tol);
            assert!(!(val_b < val_a - tie_tol), "c_A must block c_B (ulp_perturbed={ulp_perturbed})");
            assert!(g_val < val_a - tie_tol, "c_g must beat c_A (ulp_perturbed={ulp_perturbed})");
            assert!(!(g_val < val_b - tie_tol), "c_B would block c_g if c_A were dropped (ulp_perturbed={ulp_perturbed})");
            if ulp_perturbed {
                assert!(val_a > g_val + 2.0 * tie_tol);
            } else {
                assert_eq!(val_a, g_val + 2.0 * tie_tol);
                assert_eq!(val_b, g_val + tie_tol);
            }

            let mut d_mat = vec![d_far; n * n];
            for i in 0..n {
                d_mat[i * n + i] = 0.0;
            }
            let mut set_sym = |u: usize, v: usize, dist: f64| {
                d_mat[u * n + v] = dist;
                d_mat[v * n + u] = dist;
            };
            set_sym(0, 2, d_m2);
            set_sym(1, 2, d_m2);
            set_sym(3, 0, r0);
            set_sym(6, 0, r0);
            set_sym(4, 1, r1);
            set_sym(5, 1, r1);
            set_sym(7, 2, d7_2);
            for o in 8..n {
                set_sym(o, 2, r2);
            }
            set_sym(4, c_g, x_g);
            set_sym(5, c_g, x_g);
            set_sym(3, c_a, x_a);
            set_sym(6, c_a, x_g);
            set_sym(3, c_b, x_b);
            set_sym(6, c_b, x_g);

            let clients: Vec<usize> = (0..n).collect();
            let cands: Vec<usize> = (0..n).collect();

            for &max_it in &[1usize, 10usize] {
                let prov_fp1 = DistanceProvider::from_precomputed(&d_mat, n, true, AssumptionClass::A1);
                let prov_tile = DistanceProvider::from_precomputed(&d_mat, n, true, AssumptionClass::A1);
                let prov_bp_oracle = DistanceProvider::from_precomputed(&d_mat, n, true, AssumptionClass::A1);
                let prov_bp_tile = DistanceProvider::from_precomputed(&d_mat, n, true, AssumptionClass::A1);

                let r_fp1 = fast_pam1_unpruned(&prov_fp1, k, &w, &init, tol, max_it);
                let r_tile = trishell_pam_core_impl(
                    &prov_tile, &init, &w, 1, tol, max_it, false, None, 64, false, true, "mb_tile", "fb", true,
                );
                assert_eq!(r_tile.medoid_indices, r_fp1.medoid_indices);
                assert_eq!(r_tile.labels, r_fp1.labels);
                assert_eq!(r_tile.n_iter, r_fp1.n_iter);
                assert_eq!(r_tile.total_deviation.to_bits(), r_fp1.total_deviation.to_bits());
                if max_it == 1 {
                    // Winner of sweep 1 must be c_g (10) in slot 1 -> sorted [0, 2, 10]
                    assert_eq!(r_tile.medoid_indices, vec![0, 2, c_g as i64]);
                }

                let r_bp_oracle = bipartite_fast_pam1_oracle(
                    &prov_bp_oracle, &clients, &w, &cands, &init, tol, max_it,
                );
                let r_bp_tile = trishell_bipartite_pam_impl(
                    &prov_bp_tile, &clients, &w, &cands, &init, 1, tol, max_it, false, None, 64, false, true, "bp_tile", true,
                );
                assert_eq!(r_bp_tile.medoid_indices, r_bp_oracle.medoid_indices);
                assert_eq!(r_bp_tile.labels, r_bp_oracle.labels);
                assert_eq!(r_bp_tile.n_iter, r_bp_oracle.n_iter);
                assert_eq!(r_bp_tile.total_deviation.to_bits(), r_bp_oracle.total_deviation.to_bits());

                let prov_bp_prov = DistanceProvider::from_precomputed(&d_mat, n, true, AssumptionClass::A1);
                let abl = AblationConfig::default();
                let mut rng_bp = FastRng::from_seed(1);
                let r_bp_prov = bipartite_pam_with_provider(
                    &prov_bp_prov,
                    &clients,
                    &w,
                    k,
                    Some(&cands),
                    BipartiteInit::Explicit(&init),
                    n,
                    tol,
                    max_it,
                    Some(true),
                    &abl,
                    &mut rng_bp,
                )
                .unwrap();
                assert_eq!(r_bp_tile.medoid_indices, r_bp_prov.medoid_indices);
                assert_eq!(r_bp_tile.labels, r_bp_prov.labels);
                assert_eq!(r_bp_tile.total_deviation.to_bits(), r_bp_prov.total_deviation.to_bits());
            }
        }
    }

    #[test]
    fn trishell_mode_b_tiled_anchor_net_hoist_isolation() {
        // Isolate Mode B !use_full_lb (force_tile_lb = true) with m_slot >= 128 and surv >= 128.
        let n = 1500usize;
        let d = 40usize;
        let k = 4usize;
        let mut rng = FastRng::from_seed(9001);
        let centers = [(-20.0, -20.0), (-20.0, 20.0), (20.0, -20.0), (20.0, 20.0)];
        let mut x = vec![0.0f64; n * d];
        for i in 0..n {
            let cl = i % k;
            let (cx, cy) = centers[cl];
            if i < k {
                // Boundary initial medoids so many points survive LB and anchor net prunes effectively
                x[i * d] = cx + 1.4;
                x[i * d + 1] = cy;
            } else {
                let ang = 2.0 * std::f64::consts::PI * rng.next_f64();
                let rad = 1.2 * rng.next_f64().sqrt();
                x[i * d] = cx + rad * ang.cos();
                x[i * d + 1] = cy + rad * ang.sin();
            }
        }
        let w = vec![1.0f64; n];
        let init = vec![0usize, 1, 2, 3];
        let clients: Vec<usize> = (0..n).collect();
        let cands: Vec<usize> = (0..n).collect();

        let p_fp1 = build_f64_provider(&x, n, d, MetricKind::Euclidean, true);
        let p_anc = build_f64_provider(&x, n, d, MetricKind::Euclidean, true);
        let p_no = build_f64_provider(&x, n, d, MetricKind::Euclidean, true);
        let r_fp1 = fast_pam1_unpruned(&p_fp1, k, &w, &init, 0.0, 15);
        let r_anc = trishell_pam_core_impl(
            &p_anc, &init, &w, 1, 0.0, 15, false, None, 64, false, true, "mb_tile_anc", "fb", true,
        );
        let r_no = trishell_pam_core_impl(
            &p_no, &init, &w, 1, 0.0, 15, false, None, 64, false, false, "mb_tile_no", "fb", true,
        );
        assert_eq!(r_anc.medoid_indices, r_fp1.medoid_indices);
        assert_eq!(r_anc.labels, r_fp1.labels);
        assert_eq!(r_anc.n_iter, r_fp1.n_iter);
        assert_eq!(r_anc.total_deviation.to_bits(), r_fp1.total_deviation.to_bits());
        assert_eq!(r_no.medoid_indices, r_fp1.medoid_indices);
        assert_eq!(r_no.labels, r_fp1.labels);
        assert!(
            r_anc.n_distance_evals < r_no.n_distance_evals,
            "Mode B !use_full_lb anchor net should strictly reduce evals: anc={} vs no={}",
            r_anc.n_distance_evals,
            r_no.n_distance_evals
        );

        let p_bp_oracle = build_f64_provider(&x, n, d, MetricKind::Euclidean, true);
        let p_bp_anc = build_f64_provider(&x, n, d, MetricKind::Euclidean, true);
        let p_bp_no = build_f64_provider(&x, n, d, MetricKind::Euclidean, true);
        let r_bp_oracle = bipartite_fast_pam1_oracle(&p_bp_oracle, &clients, &w, &cands, &init, 0.0, 15);
        let r_bp_anc = trishell_bipartite_pam_impl(
            &p_bp_anc, &clients, &w, &cands, &init, 1, 0.0, 15, false, None, 64, false, true, "bp_tile_anc", true,
        );
        let r_bp_no = trishell_bipartite_pam_impl(
            &p_bp_no, &clients, &w, &cands, &init, 1, 0.0, 15, false, None, 64, false, false, "bp_tile_no", true,
        );
        assert_eq!(r_bp_anc.medoid_indices, r_bp_oracle.medoid_indices);
        assert_eq!(r_bp_anc.labels, r_bp_oracle.labels);
        assert_eq!(r_bp_anc.n_iter, r_bp_oracle.n_iter);
        assert_eq!(r_bp_anc.total_deviation.to_bits(), r_bp_oracle.total_deviation.to_bits());
        assert_eq!(r_bp_no.medoid_indices, r_bp_oracle.medoid_indices);
        assert!(
            r_bp_anc.n_distance_evals < r_bp_no.n_distance_evals,
            "Bipartite Mode B !use_full_lb anchor net should strictly reduce evals: anc={} vs no={}",
            r_bp_anc.n_distance_evals,
            r_bp_no.n_distance_evals
        );
    }

    #[test]
    fn trishell_pam_core_k_lt_2_guard() {
        let n = 48usize;
        let d = 6usize;
        let x = make_clustered_f64(n, 3, d, 5.0, 1337);
        let w = vec![1.0f64; n];

        for metric in [MetricKind::Euclidean, MetricKind::SqEuclidean, MetricKind::Cosine] {
            let prov = build_f64_provider(&x, n, d, metric, true);
            let r_k0 = trishell_pam_core(
                &prov, &[], &w, p_for(metric), 0.0, 10, false, None, 64, false, true, "k0", "fb",
            );
            assert!(r_k0.converged);
            assert!(r_k0.medoid_indices.is_empty());
            assert!(!r_k0.total_deviation.is_nan());

            for &eager in &[false, true] {
                let r_k1 = trishell_pam_core(
                    &prov, &[0usize], &w, p_for(metric), 0.0, 10, eager, None, 64, false, true, "k1", "fb",
                );
                assert!(r_k1.converged);
                assert_eq!(r_k1.medoid_indices.len(), 1);
                assert_eq!(r_k1.labels, vec![0i64; n]);
                assert!(r_k1.total_deviation.is_finite());

                let mut best_cost = f64::INFINITY;
                for c in 0..n {
                    let cost: f64 = (0..n).map(|o| w[o] * prov.pair_raw_f64(o, c)).sum();
                    if cost < best_cost {
                        best_cost = cost;
                    }
                }
                assert!((r_k1.total_deviation - best_cost).abs() <= 1e-11);
            }

            let r_k1_0 = trishell_pam_core(
                &prov, &[7usize], &w, p_for(metric), 0.0, 0, false, None, 64, false, true, "k1_0", "fb",
            );
            assert_eq!(r_k1_0.medoid_indices, vec![7i64]);
            assert!(r_k1_0.total_deviation.is_finite());
        }
    }
}
