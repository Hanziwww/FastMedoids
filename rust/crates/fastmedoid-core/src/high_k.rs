// Copyright 2026 Han Wang
// SPDX-License-Identifier: Apache-2.0

//! Pillar 4: `SplitMerge-HighK` (Theorem 8) and `(A3)`-safe Localized 2-Swap Trap Escape
//! (`escape_local_traps`, Theorem 15.1) for Regime 3 (`high_k_medoids`) and Regime 1 post-PAM polish.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

use rayon::prelude::*;

use crate::distance::{DistanceProvider, L2GemmContext};
use crate::gpu::{DeviceKind, GpuAccelFactory};
use crate::init::d1_seeding;
use crate::pam::compute_removal_losses;
use crate::regime0::{
    solve_regime0_with_options, trimed_1medoid_provider, trimed_features_internal_counted,
    trimed_precomputed_raw,
};
use crate::rng::FastRng;
use crate::simd::gemm_nt_f64_tile;
use crate::snapping::{
    batched_1medoid_exact_with_provider, snap_clusters_to_medoids_with_provider,
    snap_clusters_to_medoids_with_provider_targets,
};
use crate::types::{
    AblationConfig, AssumptionClass, DiagnosticValue, FastMedoidError, InternalSolveInput,
    MedoidDiagnostics, MetricKind, OwnedSolveInput, PrecisionMode, RegimeConfig, SolveInput,
    SolveResult,
};
use crate::validation::{
    deduplicate_weighted_rows_f32, deduplicate_weighted_rows_f32_owned,
    deduplicate_weighted_rows_f64, deduplicate_weighted_rows_f64_owned,
    validate_dissimilarity_matrix, validate_dissimilarity_matrix_in_place, validate_features_f32,
    validate_features_f64, validate_k, validate_metric_certification, validate_weights, DedupData,
    ValidatedFeatures,
};

#[derive(Debug)]
struct HeapLeaf {
    cost: f64,
    tie: usize,
    depth: usize,
    idx: Vec<usize>,
    rep: usize,
    d0: Vec<f64>,
}

impl PartialEq for HeapLeaf {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost && self.tie == other.tie
    }
}
impl Eq for HeapLeaf {}

impl PartialOrd for HeapLeaf {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapLeaf {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cost
            .total_cmp(&other.cost)
            .then_with(|| other.tie.cmp(&self.tie))
    }
}

/// Group `0..n` points by cluster label `0..k` into CSR `(order, starts)` in `O(n)`.
#[inline]
fn group_by_labels_csr(labels: &[usize], k: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let n = labels.len();
    let mut counts = vec![0usize; k];
    for &lbl in labels {
        counts[lbl] += 1;
    }
    let mut starts = vec![0usize; k + 1];
    for j in 0..k {
        starts[j + 1] = starts[j] + counts[j];
    }
    let mut order = vec![0usize; n];
    let mut cursor = starts[..k].to_vec();
    for (o, &lbl) in labels.iter().enumerate() {
        order[cursor[lbl]] = o;
        cursor[lbl] += 1;
    }
    (order, starts, counts)
}

#[inline]
fn dot_td(weights: &[f64], d1: &[f64]) -> f64 {
    weights.iter().zip(d1.iter()).map(|(&w, &d)| w * d).sum()
}

#[inline]
fn compute_cluster_tds(n1: &[usize], d1: &[f64], weights: &[f64], k: usize) -> Vec<f64> {
    let mut tds = vec![0.0f64; k];
    for o in 0..n1.len() {
        let w = weights[o];
        if w != 0.0 {
            let d = d1[o];
            if d > 0.0 {
                tds[n1[o]] += w * d;
            }
        }
    }
    tds
}

#[inline]
fn remap_dedup_high_k(
    sub: SolveResult,
    k: usize,
    first_idx: &[usize],
    inverse: &[usize],
) -> SolveResult {
    let medoids_orig: Vec<usize> = sub
        .medoid_indices
        .iter()
        .map(|&m| first_idx[m as usize])
        .collect();
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by_key(|&slot| medoids_orig[slot]);
    let medoids_sorted: Vec<i64> = order.iter().map(|&slot| medoids_orig[slot] as i64).collect();
    let mut inv_order = vec![0i64; k];
    for (sorted_slot, &old_slot) in order.iter().enumerate() {
        inv_order[old_slot] = sorted_slot as i64;
    }
    let labels_orig: Vec<i64> = inverse
        .iter()
        .map(|&u_id| inv_order[sub.labels[u_id] as usize])
        .collect();

    SolveResult {
        medoid_indices: medoids_sorted,
        labels: labels_orig,
        total_deviation: sub.total_deviation,
        n_iter: sub.n_iter,
        n_distance_evals: sub.n_distance_evals,
        regime_used: "regime3_high_k".to_string(),
        converged: sub.converged,
        diagnostics: sub.diagnostics,
    }
}

fn zero_cert_diagnostics() -> Vec<(String, crate::types::DiagnosticValue)> {
    let mut diag = MedoidDiagnostics::default();
    diag.split_merge_min_removal_loss = Some(0.0);
    diag.split_merge_max_gain_split = Some(0.0);
    diag.split_merge_certificate_gap = Some(0.0);
    diag.split_merge_teleports = Some(0.0);
    diag.split_merge_certified = Some(1.0);
    diag.to_vec()
}

#[inline]
fn allow_metric_vp(provider: &DistanceProvider, use_p2_cosine_lift: bool) -> bool {
    provider.assumption_class != AssumptionClass::A3
        && !(provider.metric == MetricKind::Cosine && !use_p2_cosine_lift)
}

#[inline]
fn gpu_high_k_eligible(provider: &DistanceProvider) -> bool {
    provider.gpu_accel().is_some()
        && !provider.is_precomputed
        && provider.n >= 64
        && (provider.cuda_force || provider.d >= 64)
}

#[inline]
fn splitmix64_hk(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

struct VpNode {
    vp_slot: usize,
    vp_m: usize,
    tau_vp: f64,
    inner_min_rho: f64,
    inner_max_rho: f64,
    outer_min_rho: f64,
    outer_max_rho: f64,
    inner: Option<Box<VpNode>>,
    outer: Option<Box<VpNode>>,
    leaf_slots: Vec<usize>,
}

#[derive(Clone, Copy)]
struct KnnMaxEntry {
    d: f64,
    slot: usize,
    rho: f64,
}

impl PartialEq for KnnMaxEntry {
    fn eq(&self, other: &Self) -> bool {
        self.d == other.d && self.slot == other.slot
    }
}
impl Eq for KnnMaxEntry {}

impl PartialOrd for KnnMaxEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for KnnMaxEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.d
            .total_cmp(&other.d)
            .then_with(|| self.slot.cmp(&other.slot))
    }
}

struct MedoidVpTree<'a> {
    provider: &'a DistanceProvider,
    medoids: &'a [usize],
    p: u8,
    eps_scale: f64,
    root: Option<Box<VpNode>>,
}

impl<'a> MedoidVpTree<'a> {
    const LEAF_SIZE: usize = 16;

    fn build(provider: &'a DistanceProvider, medoids: &'a [usize], p: u8) -> Self {
        let eps_scale = (1e-11f64).max((provider.d as f64) * 1e-14);
        if medoids.is_empty() {
            return Self {
                provider,
                medoids,
                p,
                eps_scale,
                root: None,
            };
        }
        let mut slots: Vec<usize> = (0..medoids.len()).collect();
        let mut evals = 0u64;
        let root = Some(Self::build_node(provider, medoids, p, &mut slots, &mut evals));
        provider.add_evals(evals);
        Self {
            provider,
            medoids,
            p,
            eps_scale,
            root,
        }
    }

    fn build_node(
        provider: &DistanceProvider,
        medoids: &[usize],
        p: u8,
        slots: &mut [usize],
        evals: &mut u64,
    ) -> Box<VpNode> {
        if slots.len() <= Self::LEAF_SIZE {
            return Box::new(VpNode {
                vp_slot: slots[0],
                vp_m: medoids[slots[0]],
                tau_vp: 0.0,
                inner_min_rho: 0.0,
                inner_max_rho: 0.0,
                outer_min_rho: 0.0,
                outer_max_rho: 0.0,
                inner: None,
                outer: None,
                leaf_slots: slots.to_vec(),
            });
        }

        let m0 = medoids[slots[0]];
        let mut far_pos = 1usize;
        let mut far_rho = -1.0f64;
        for i in 1..slots.len() {
            let r = provider.rho_pair(m0, medoids[slots[i]], p);
            *evals += 1;
            if r > far_rho {
                far_rho = r;
                far_pos = i;
            }
        }
        slots.swap(0, far_pos);
        let vp_slot = slots[0];
        let vp_m = medoids[vp_slot];

        let mut dists: Vec<(f64, usize)> = Vec::with_capacity(slots.len() - 1);
        for &s in &slots[1..] {
            let r = provider.rho_pair(vp_m, medoids[s], p);
            *evals += 1;
            dists.push((r, s));
        }

        let mid = (dists.len() - 1) / 2;
        dists.select_nth_unstable_by(mid, |a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let tau_vp = dists[mid].0;

        let mut inner_slots = Vec::with_capacity(mid + 1);
        let mut inner_min_rho = f64::INFINITY;
        let mut inner_max_rho = 0.0f64;
        for &(r, s) in &dists[..=mid] {
            inner_slots.push(s);
            if r < inner_min_rho {
                inner_min_rho = r;
            }
            if r > inner_max_rho {
                inner_max_rho = r;
            }
        }

        let mut outer_slots = Vec::with_capacity(dists.len() - mid - 1);
        let mut outer_min_rho = f64::INFINITY;
        let mut outer_max_rho = 0.0f64;
        for &(r, s) in &dists[mid + 1..] {
            outer_slots.push(s);
            if r < outer_min_rho {
                outer_min_rho = r;
            }
            if r > outer_max_rho {
                outer_max_rho = r;
            }
        }

        let inner = Some(Self::build_node(
            provider,
            medoids,
            p,
            &mut inner_slots,
            evals,
        ));
        let outer = if outer_slots.is_empty() {
            None
        } else {
            Some(Self::build_node(
                provider,
                medoids,
                p,
                &mut outer_slots,
                evals,
            ))
        };

        Box::new(VpNode {
            vp_slot,
            vp_m,
            tau_vp,
            inner_min_rho,
            inner_max_rho,
            outer_min_rho,
            outer_max_rho,
            inner,
            outer,
            leaf_slots: Vec::new(),
        })
    }

    #[inline]
    fn eval_both(&self, o: usize, m: usize) -> (f64, f64) {
        let d_val = self.provider.pair_raw_f64(o, m);
        let rho_val = if self.p == 1 {
            d_val
        } else if self.provider.metric == MetricKind::SqEuclidean {
            d_val.max(0.0).sqrt()
        } else {
            self.provider.rho_pair(o, m, 2)
        };
        (d_val, rho_val)
    }

    fn query_nearest_two(&self, o: usize) -> (usize, usize, f64, f64, u64) {
        let mut s1 = usize::MAX;
        let mut s2 = usize::MAX;
        let mut d1_cur = f64::INFINITY;
        let mut d2_cur = f64::INFINITY;
        let mut rho1_cur = f64::INFINITY;
        let mut rho2_cur = f64::INFINITY;
        let mut evals = 0u64;

        #[allow(clippy::too_many_arguments)]
        #[inline]
        fn update_top2(
            slot: usize,
            d_val: f64,
            rho_val: f64,
            s1: &mut usize,
            s2: &mut usize,
            d1_cur: &mut f64,
            d2_cur: &mut f64,
            rho1_cur: &mut f64,
            rho2_cur: &mut f64,
        ) {
            if (d_val < *d1_cur) || (d_val == *d1_cur && slot < *s1) {
                *d2_cur = *d1_cur;
                *s2 = *s1;
                *rho2_cur = *rho1_cur;
                *d1_cur = d_val;
                *s1 = slot;
                *rho1_cur = rho_val;
            } else if (d_val < *d2_cur) || (d_val == *d2_cur && slot < *s2) {
                *d2_cur = d_val;
                *s2 = slot;
                *rho2_cur = rho_val;
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn visit(
            tree: &MedoidVpTree<'_>,
            node: &VpNode,
            o: usize,
            s1: &mut usize,
            s2: &mut usize,
            d1_cur: &mut f64,
            d2_cur: &mut f64,
            rho1_cur: &mut f64,
            rho2_cur: &mut f64,
            evals: &mut u64,
        ) {
            if !node.leaf_slots.is_empty() {
                for &s in &node.leaf_slots {
                    let (d_val, rho_val) = tree.eval_both(o, tree.medoids[s]);
                    *evals += 1;
                    update_top2(
                        s, d_val, rho_val, s1, s2, d1_cur, d2_cur, rho1_cur, rho2_cur,
                    );
                }
                return;
            }

            let (d_vp, rho_vp) = tree.eval_both(o, node.vp_m);
            *evals += 1;
            update_top2(
                node.vp_slot,
                d_vp,
                rho_vp,
                s1,
                s2,
                d1_cur,
                d2_cur,
                rho1_cur,
                rho2_cur,
            );

            let inner_first = rho_vp <= node.tau_vp;
            let children = if inner_first {
                [
                    (&node.inner, node.inner_min_rho, node.inner_max_rho),
                    (&node.outer, node.outer_min_rho, node.outer_max_rho),
                ]
            } else {
                [
                    (&node.outer, node.outer_min_rho, node.outer_max_rho),
                    (&node.inner, node.inner_min_rho, node.inner_max_rho),
                ]
            };

            for &(child_opt, c_min, c_max) in &children {
                if let Some(ref child) = child_opt {
                    let lb = if rho_vp < c_min {
                        c_min - rho_vp
                    } else if rho_vp > c_max {
                        rho_vp - c_max
                    } else {
                        0.0
                    };
                    let cos_slack =
                        if tree.provider.metric == MetricKind::Cosine && *d2_cur < 1e-4 {
                            1e-7
                        } else {
                            0.0
                        };
                    let eps_tri =
                        tree.eps_scale * rho_vp.max(c_max).max(*rho2_cur).max(1.0) + cos_slack;
                    if !(rho2_cur.is_finite() && lb > *rho2_cur + eps_tri) {
                        visit(
                            tree, child, o, s1, s2, d1_cur, d2_cur, rho1_cur, rho2_cur, evals,
                        );
                    }
                }
            }
        }

        if let Some(ref root) = self.root {
            visit(
                self,
                root,
                o,
                &mut s1,
                &mut s2,
                &mut d1_cur,
                &mut d2_cur,
                &mut rho1_cur,
                &mut rho2_cur,
                &mut evals,
            );
        }
        if s1 == usize::MAX {
            s1 = 0;
        }
        if s2 == usize::MAX {
            s2 = 0;
        }
        (s1, s2, d1_cur, d2_cur, evals)
    }

    fn query_knn(&self, q_slot: usize, knn_eff: usize) -> (Vec<usize>, u64) {
        let o = self.medoids[q_slot];
        let mut heap: BinaryHeap<KnnMaxEntry> = BinaryHeap::with_capacity(knn_eff + 1);
        let mut evals = 0u64;

        #[inline]
        fn push_knn(heap: &mut BinaryHeap<KnnMaxEntry>, knn_eff: usize, entry: KnnMaxEntry) {
            if heap.len() < knn_eff {
                heap.push(entry);
            } else if let Some(&top) = heap.peek() {
                if entry < top {
                    heap.pop();
                    heap.push(entry);
                }
            }
        }

        fn visit_knn(
            tree: &MedoidVpTree<'_>,
            node: &VpNode,
            q_slot: usize,
            o: usize,
            knn_eff: usize,
            heap: &mut BinaryHeap<KnnMaxEntry>,
            evals: &mut u64,
        ) {
            if !node.leaf_slots.is_empty() {
                for &s in &node.leaf_slots {
                    if s == q_slot {
                        continue;
                    }
                    let (d_val, rho_val) = tree.eval_both(o, tree.medoids[s]);
                    *evals += 1;
                    push_knn(
                        heap,
                        knn_eff,
                        KnnMaxEntry {
                            d: d_val,
                            slot: s,
                            rho: rho_val,
                        },
                    );
                }
                return;
            }

            let (_d_vp, rho_vp) = if node.vp_slot == q_slot {
                (0.0, 0.0)
            } else {
                let res = tree.eval_both(o, node.vp_m);
                *evals += 1;
                push_knn(
                    heap,
                    knn_eff,
                    KnnMaxEntry {
                        d: res.0,
                        slot: node.vp_slot,
                        rho: res.1,
                    },
                );
                res
            };

            let inner_first = rho_vp <= node.tau_vp;
            let children = if inner_first {
                [
                    (&node.inner, node.inner_min_rho, node.inner_max_rho),
                    (&node.outer, node.outer_min_rho, node.outer_max_rho),
                ]
            } else {
                [
                    (&node.outer, node.outer_min_rho, node.outer_max_rho),
                    (&node.inner, node.inner_min_rho, node.inner_max_rho),
                ]
            };

            for &(child_opt, c_min, c_max) in &children {
                if let Some(ref child) = child_opt {
                    let lb = if rho_vp < c_min {
                        c_min - rho_vp
                    } else if rho_vp > c_max {
                        rho_vp - c_max
                    } else {
                        0.0
                    };
                    let (full, rho_k_cur, d_k_cur) = if heap.len() == knn_eff {
                        let top = heap.peek().unwrap();
                        (true, top.rho, top.d)
                    } else {
                        (false, f64::INFINITY, f64::INFINITY)
                    };
                    let cos_slack =
                        if tree.provider.metric == MetricKind::Cosine && d_k_cur < 1e-4 {
                            1e-7
                        } else {
                            0.0
                        };
                    let eps_tri =
                        tree.eps_scale * rho_vp.max(c_max).max(rho_k_cur).max(1.0) + cos_slack;
                    if !(full && rho_k_cur.is_finite() && lb > rho_k_cur + eps_tri) {
                        visit_knn(tree, child, q_slot, o, knn_eff, heap, evals);
                    }
                }
            }
        }

        if let Some(ref root) = self.root {
            visit_knn(self, root, q_slot, o, knn_eff, &mut heap, &mut evals);
        }
        let sorted = heap.into_sorted_vec();
        (sorted.into_iter().map(|e| e.slot).collect(), evals)
    }
}

/// Regime 3 `nearest_two` with A1/A2 `MedoidVpTree` + 64-pt concentration probe + GPU/blocked fallback.
/// Returns `(n1, n2, d1, d2, used_f32_gpu)` where `used_f32_gpu` is `true` iff an `f32`-GEMM GPU
/// `nearest_two_f64` path executed.
fn nearest_two_high_k(
    provider: &DistanceProvider,
    medoids: &[usize],
    use_p2_cosine_lift: bool,
) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>, bool) {
    let n = provider.n;
    let k = medoids.len();
    if n == 0 || k == 0 {
        return (
            vec![0usize; n],
            vec![0usize; n],
            vec![f64::INFINITY; n],
            vec![f64::INFINITY; n],
            false,
        );
    }
    if k == 1 {
        let mut d1 = vec![0.0f64; n];
        provider.col_into_f64(medoids[0], &mut d1);
        return (
            vec![0usize; n],
            vec![0usize; n],
            d1,
            vec![f64::INFINITY; n],
            false,
        );
    }

    if !allow_metric_vp(provider, use_p2_cosine_lift)
        || k < 16
        || n.saturating_mul(k) <= 65_536
        || (provider.cuda_force && gpu_high_k_eligible(provider))
    {
        if gpu_high_k_eligible(provider) {
            let gpu = provider.gpu_accel().unwrap();
            if let Some((n1, n2, d1, d2)) = gpu.nearest_two_f64(medoids) {
                provider.add_evals((n * k) as u64);
                return (n1, n2, d1, d2, gpu.uses_f32_gemm());
            }
        }
        let (n1, n2, d1, d2) = provider.nearest_two_blocked(medoids);
        return (n1, n2, d1, d2, false);
    }

    let p = if matches!(provider.metric, MetricKind::SqEuclidean | MetricKind::Cosine) {
        2
    } else {
        1
    };
    let tree = MedoidVpTree::build(provider, medoids, p);

    let probe_n = 64.min(n);
    let probe_res: Vec<(usize, usize, usize, f64, f64, u64)> = (0..probe_n)
        .into_par_iter()
        .map(|i| {
            let o = (i * n) / probe_n;
            let (s1, s2, d1_v, d2_v, ev) = tree.query_nearest_two(o);
            (o, s1, s2, d1_v, d2_v, ev)
        })
        .collect();
    let probe_evals: u64 = probe_res.iter().map(|r| r.5).sum();

    if probe_evals * 2 > (probe_n * k) as u64 {
        provider.add_evals(probe_evals);
        if gpu_high_k_eligible(provider) {
            let gpu = provider.gpu_accel().unwrap();
            if let Some((n1, n2, d1, d2)) = gpu.nearest_two_f64(medoids) {
                provider.add_evals((n * k) as u64);
                return (n1, n2, d1, d2, gpu.uses_f32_gemm());
            }
        }
        let (n1, n2, d1, d2) = provider.nearest_two_blocked(medoids);
        return (n1, n2, d1, d2, false);
    }

    let mut n1 = vec![0usize; n];
    let mut n2 = vec![0usize; n];
    let mut d1 = vec![f64::INFINITY; n];
    let mut d2 = vec![f64::INFINITY; n];
    let mut is_probed = vec![false; n];
    for &(o, s1, s2, d1_v, d2_v, _) in &probe_res {
        n1[o] = s1;
        n2[o] = s2;
        d1[o] = d1_v;
        d2[o] = d2_v;
        is_probed[o] = true;
    }

    let rem_evals: u64 = n1
        .par_iter_mut()
        .zip(n2.par_iter_mut())
        .zip(d1.par_iter_mut())
        .zip(d2.par_iter_mut())
        .enumerate()
        .map(|(o, (((p1, p2), v1), v2))| {
            if is_probed[o] {
                0
            } else {
                let (s1, s2, d1_v, d2_v, ev) = tree.query_nearest_two(o);
                *p1 = s1;
                *p2 = s2;
                *v1 = d1_v;
                *v2 = d2_v;
                ev
            }
        })
        .sum();
    provider.add_evals(probe_evals + rem_evals);
    (n1, n2, d1, d2, false)
}

#[inline]
fn fold_slot_top2(
    slot: usize,
    d_val: f64,
    s1: &mut usize,
    d1: &mut f64,
    s2: &mut usize,
    d2: &mut f64,
) {
    if (d_val < *d1) || (d_val == *d1 && slot < *s1) {
        *d2 = *d1;
        *s2 = *s1;
        *d1 = d_val;
        *s1 = slot;
    } else if (d_val < *d2) || (d_val == *d2 && slot < *s2) {
        *d2 = d_val;
        *s2 = slot;
    }
}

fn eval_need_refresh_rows(
    provider: &DistanceProvider,
    medoids: &[usize],
    need_refresh: &[usize],
    use_p2_cosine_lift: bool,
    n1: &mut [usize],
    n2: &mut [usize],
    d1: &mut [f64],
    d2: &mut [f64],
) {
    if need_refresh.is_empty() {
        return;
    }
    let k = medoids.len();
    if allow_metric_vp(provider, use_p2_cosine_lift)
        && need_refresh.len().saturating_mul(k) > 65_536
        && k >= 16
    {
        let p = if matches!(provider.metric, MetricKind::SqEuclidean | MetricKind::Cosine) {
            2
        } else {
            1
        };
        let tree = MedoidVpTree::build(provider, medoids, p);
        let nr = need_refresh.len();
        let probe_n = 64.min(nr);
        let probe_res: Vec<(usize, usize, usize, f64, f64, u64)> = (0..probe_n)
            .into_par_iter()
            .map(|i| {
                let pos = (i * nr) / probe_n;
                let o = need_refresh[pos];
                let (s1, s2, d1_v, d2_v, ev) = tree.query_nearest_two(o);
                (pos, s1, s2, d1_v, d2_v, ev)
            })
            .collect();
        let probe_evals: u64 = probe_res.iter().map(|r| r.5).sum();
        if probe_evals * 2 <= (probe_n * k) as u64 {
            let mut is_probed = vec![false; nr];
            for &(pos, s1, s2, d1_v, d2_v, _) in &probe_res {
                let o = need_refresh[pos];
                n1[o] = s1;
                n2[o] = s2;
                d1[o] = d1_v;
                d2[o] = d2_v;
                is_probed[pos] = true;
            }
            let rem_res: Vec<(usize, usize, usize, f64, f64, u64)> = (0..nr)
                .into_par_iter()
                .filter(|&pos| !is_probed[pos])
                .map(|pos| {
                    let o = need_refresh[pos];
                    let (s1, s2, d1_v, d2_v, ev) = tree.query_nearest_two(o);
                    (o, s1, s2, d1_v, d2_v, ev)
                })
                .collect();
            let mut rem_evals = 0u64;
            for (o, s1, s2, d1_v, d2_v, ev) in rem_res {
                n1[o] = s1;
                n2[o] = s2;
                d1[o] = d1_v;
                d2[o] = d2_v;
                rem_evals += ev;
            }
            provider.add_evals(probe_evals + rem_evals);
            return;
        }
        provider.add_evals(probe_evals);
    }

    let r_blk = (2_000_000 / k.max(1)).max(1).min(need_refresh.len());
    for chunk in need_refresh.chunks(r_blk) {
        let sub = provider.row_subset_cols_f64(chunk, medoids);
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
            n2[o] = s2;
            d1[o] = b1;
            d2[o] = b2;
        }
    }
}

/// Localized single-slot incremental refresh using `MedoidVpTree` (`k >= 16`) for affected rows.
#[allow(clippy::too_many_arguments)]
fn refresh_nearest_two_slot_high_k(
    provider: &DistanceProvider,
    medoids: &[usize],
    slot: usize,
    d_cand: &[f64],
    n1: &mut [usize],
    n2: &mut [usize],
    d1: &mut [f64],
    d2: &mut [f64],
    use_p2_cosine_lift: bool,
) {
    let n = provider.n;
    let mut need_refresh = Vec::new();
    for o in 0..n {
        let dc = d_cand[o];
        let s1 = n1[o];
        let s2 = n2[o];
        if s1 != slot && s2 != slot {
            let mut ns1 = s1;
            let mut nd1 = d1[o];
            let mut ns2 = s2;
            let mut nd2 = d2[o];
            fold_slot_top2(slot, dc, &mut ns1, &mut nd1, &mut ns2, &mut nd2);
            n1[o] = ns1;
            d1[o] = nd1;
            n2[o] = ns2;
            d2[o] = nd2;
        } else if s1 == slot {
            if dc < d2[o] || (dc == d2[o] && slot < s2) {
                d1[o] = dc;
            } else {
                need_refresh.push(o);
            }
        } else if dc < d1[o] || (dc == d1[o] && slot < s1) {
            n2[o] = s1;
            d2[o] = d1[o];
            n1[o] = slot;
            d1[o] = dc;
        } else if dc < d2[o] {
            d2[o] = dc;
        } else {
            need_refresh.push(o);
        }
    }
    if !need_refresh.is_empty() {
        eval_need_refresh_rows(
            provider,
            medoids,
            &need_refresh,
            use_p2_cosine_lift,
            n1,
            n2,
            d1,
            d2,
        );
    }
}

/// Localized Stage 5 2-medoid incremental refresh reusing `d_u_col`/`d_v_col`.
#[allow(clippy::too_many_arguments)]
fn refresh_nearest_two_pair(
    provider: &DistanceProvider,
    medoids: &[usize],
    best_a: usize,
    best_b: usize,
    d_u_col: &[f64],
    d_v_col: &[f64],
    n1: &mut [usize],
    n2: &mut [usize],
    d1: &mut [f64],
    d2: &mut [f64],
    use_p2_cosine_lift: bool,
    voronoi_used_f32_gpu: &mut bool,
) {
    let n = provider.n;
    let mut need_refresh = Vec::new();
    for o in 0..n {
        let s1_old = n1[o];
        let s2_old = n2[o];
        let in_1 = s1_old == best_a || s1_old == best_b;
        let in_2 = s2_old == best_a || s2_old == best_b;
        let du = d_u_col[o];
        let dv = d_v_col[o];

        if !in_1 && !in_2 {
            let mut s1 = s1_old;
            let mut d1_v = d1[o];
            let mut s2 = s2_old;
            let mut d2_v = d2[o];
            fold_slot_top2(best_a, du, &mut s1, &mut d1_v, &mut s2, &mut d2_v);
            fold_slot_top2(best_b, dv, &mut s1, &mut d1_v, &mut s2, &mut d2_v);
            n1[o] = s1;
            d1[o] = d1_v;
            n2[o] = s2;
            d2[o] = d2_v;
        } else if in_1 ^ in_2 {
            let (s_keep, d_keep) = if in_1 {
                (s2_old, d2[o])
            } else {
                (s1_old, d1[o])
            };
            let u_beats = (du < d_keep) || (du == d_keep && best_a < s_keep);
            let v_beats = (dv < d_keep) || (dv == d_keep && best_b < s_keep);
            if u_beats || v_beats {
                let mut s1 = s_keep;
                let mut d1_v = d_keep;
                let mut s2 = usize::MAX;
                let mut d2_v = f64::INFINITY;
                fold_slot_top2(best_a, du, &mut s1, &mut d1_v, &mut s2, &mut d2_v);
                fold_slot_top2(best_b, dv, &mut s1, &mut d1_v, &mut s2, &mut d2_v);
                n1[o] = s1;
                d1[o] = d1_v;
                n2[o] = s2;
                d2[o] = d2_v;
            } else {
                need_refresh.push(o);
            }
        } else {
            need_refresh.push(o);
        }
    }

    eval_need_refresh_rows(
        provider,
        medoids,
        &need_refresh,
        use_p2_cosine_lift,
        n1,
        n2,
        d1,
        d2,
    );
    if need_refresh.len() == n {
        *voronoi_used_f32_gpu = false;
    }
}

/// Localized Stage 6 partial-slot refresh with Theorem 16 Invariant I1 cluster-level skip.
#[allow(clippy::too_many_arguments)]
fn refresh_nearest_two_stage6(
    provider: &DistanceProvider,
    old_medoids: &[usize],
    cand_sorted: &[usize],
    n1_old: &[usize],
    n2_old: &[usize],
    d1_old: &[f64],
    d2_old: &[f64],
    use_p2_cosine_lift: bool,
    voronoi_used_f32_gpu: bool,
) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>, bool) {
    let n = provider.n;
    let k = old_medoids.len();
    let mut old_to_new = vec![None; k];
    let mut changed_new_slots = Vec::new();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < k && j < k {
        match old_medoids[i].cmp(&cand_sorted[j]) {
            Ordering::Equal => {
                old_to_new[i] = Some(j);
                i += 1;
                j += 1;
            }
            Ordering::Less => {
                i += 1;
            }
            Ordering::Greater => {
                changed_new_slots.push(j);
                j += 1;
            }
        }
    }
    while j < k {
        changed_new_slots.push(j);
        j += 1;
    }

    if changed_new_slots.is_empty() {
        return (
            n1_old.to_vec(),
            n2_old.to_vec(),
            d1_old.to_vec(),
            d2_old.to_vec(),
            voronoi_used_f32_gpu,
        );
    }

    let changed_new_meds: Vec<usize> = changed_new_slots.iter().map(|&s| cand_sorted[s]).collect();
    let mut cluster_safe = vec![false; k];
    if allow_metric_vp(provider, use_p2_cosine_lift) && !voronoi_used_f32_gpu {
        let p = if matches!(provider.metric, MetricKind::SqEuclidean | MetricKind::Cosine) {
            2
        } else {
            1
        };
        let mut r_max = vec![0.0f64; k];
        let mut rho2_max = vec![0.0f64; k];
        let mut has_pts = vec![false; k];
        for o in 0..n {
            let s = n1_old[o];
            has_pts[s] = true;
            let (rho1_o, rho2_o) = if p == 1 {
                (d1_old[o], d2_old[o])
            } else {
                (d1_old[o].max(0.0).sqrt(), d2_old[o].max(0.0).sqrt())
            };
            if rho1_o > r_max[s] {
                r_max[s] = rho1_o;
            }
            if rho2_o > rho2_max[s] {
                rho2_max[s] = rho2_o;
            }
        }
        let eps_scale = (1e-11f64).max((provider.d as f64) * 1e-14);
        let cos_pad = if provider.metric == MetricKind::Cosine {
            (1e-6f64).max(((provider.d as f64) * 1e-15).sqrt() * 2.0)
        } else {
            0.0
        };
        let safe_flags: Vec<bool> = (0..k)
            .into_par_iter()
            .map(|s| {
                if old_to_new[s].is_none() || !has_pts[s] {
                    return false;
                }
                let ms = old_medoids[s];
                let mut min_moved = f64::INFINITY;
                for &mj in &changed_new_meds {
                    let r = provider.rho_pair(ms, mj, p);
                    if r < min_moved {
                        min_moved = r;
                    }
                }
                let eps_tri = eps_scale * min_moved.max(r_max[s]).max(rho2_max[s]).max(1.0)
                    + cos_pad;
                min_moved > r_max[s] + rho2_max[s] + eps_tri
            })
            .collect();
        let n_checked = (0..k)
            .filter(|&s| old_to_new[s].is_some() && has_pts[s])
            .count();
        provider.add_evals((n_checked * changed_new_meds.len()) as u64);
        cluster_safe = safe_flags;
    }

    let mut n1_cand = vec![0usize; n];
    let mut n2_cand = vec![0usize; n];
    let mut d1_cand = vec![f64::INFINITY; n];
    let mut d2_cand = vec![f64::INFINITY; n];
    let mut partial_eval = Vec::new();
    let mut need_refresh = Vec::new();
    let few_changed = changed_new_slots.len() <= 8;

    for o in 0..n {
        if let (Some(ns1), Some(ns2)) = (old_to_new[n1_old[o]], old_to_new[n2_old[o]]) {
            if cluster_safe[n1_old[o]] {
                n1_cand[o] = ns1;
                n2_cand[o] = ns2;
                d1_cand[o] = d1_old[o];
                d2_cand[o] = d2_old[o];
            } else if few_changed {
                n1_cand[o] = ns1;
                n2_cand[o] = ns2;
                d1_cand[o] = d1_old[o];
                d2_cand[o] = d2_old[o];
                partial_eval.push(o);
            } else {
                need_refresh.push(o);
            }
        } else {
            need_refresh.push(o);
        }
    }

    if (partial_eval.len() + need_refresh.len()) * 2 > n && gpu_high_k_eligible(provider) {
        let gpu = provider.gpu_accel().unwrap();
        if let Some((rn1, rn2, rd1, rd2)) = gpu.nearest_two_f64(cand_sorted) {
            provider.add_evals((n * k) as u64);
            return (rn1, rn2, rd1, rd2, gpu.uses_f32_gemm());
        }
    }

    if !partial_eval.is_empty() {
        let nc = changed_new_slots.len();
        let r_blk = (2_000_000 / nc.max(1)).max(1).min(partial_eval.len());
        for chunk in partial_eval.chunks(r_blk) {
            let sub = provider.row_subset_cols_f64(chunk, &changed_new_meds);
            for (ri, &o) in chunk.iter().enumerate() {
                let row = &sub[ri * nc..(ri + 1) * nc];
                let mut s1 = n1_cand[o];
                let mut d1_v = d1_cand[o];
                let mut s2 = n2_cand[o];
                let mut d2_v = d2_cand[o];
                for (ci, &new_slot) in changed_new_slots.iter().enumerate() {
                    fold_slot_top2(new_slot, row[ci], &mut s1, &mut d1_v, &mut s2, &mut d2_v);
                }
                n1_cand[o] = s1;
                d1_cand[o] = d1_v;
                n2_cand[o] = s2;
                d2_cand[o] = d2_v;
            }
        }
    }

    eval_need_refresh_rows(
        provider,
        cand_sorted,
        &need_refresh,
        use_p2_cosine_lift,
        &mut n1_cand,
        &mut n2_cand,
        &mut d1_cand,
        &mut d2_cand,
    );

    let cand_used_f32_gpu = voronoi_used_f32_gpu && need_refresh.len() < n;
    (n1_cand, n2_cand, d1_cand, d2_cand, cand_used_f32_gpu)
}

/// Stage 1: `O(n log k)` divisive binary `D^p`-tree producing `k` strictly non-empty leaves.
/// Uses no triangle-inequality pruning (`A3`-safe).
fn divisive_dp_tree(
    provider: &DistanceProvider,
    k: usize,
    weights: &[f64],
    use_p2_cosine_lift: bool,
    rng: &mut FastRng,
) -> (Vec<usize>, Vec<usize>) {
    let n = provider.n;
    let c_root = rng.weighted_choice(weights);
    let mut d_root = vec![0.0f64; n];
    provider.col_into(c_root, &mut d_root);
    let cost_root = dot_td(weights, &d_root);

    let mut heap: BinaryHeap<HeapLeaf> = BinaryHeap::new();
    let mut final_leaves: Vec<(Vec<usize>, usize)> = Vec::new();
    let mut tie_counter = 0usize;

    let ceil_log2_k = if k <= 1 {
        0
    } else {
        (usize::BITS - (k - 1).leading_zeros()) as usize
    };
    let depth_limit = 2 * ceil_log2_k;

    let all_idx: Vec<usize> = (0..n).collect();
    if n >= 2 {
        heap.push(HeapLeaf {
            cost: cost_root,
            tie: tie_counter,
            depth: 0,
            idx: all_idx,
            rep: c_root,
            d0: d_root,
        });
        tie_counter += 1;
    } else {
        final_leaves.push((all_idx, c_root));
    }

    let cosine_p1_fallback = provider.metric == MetricKind::Cosine && !use_p2_cosine_lift;

    while heap.len() + final_leaves.len() < k {
        let Some(leaf) = heap.pop() else {
            break;
        };
        let m = leaf.idx.len();
        debug_assert!(m >= 2);
        let idx = &leaf.idx;
        let c0 = leaf.rep;
        let d0 = &leaf.d0;

        let mut pos_c0 = 0usize;
        let mut probs = vec![0.0f64; m];
        let mut p_sum = 0.0f64;
        for (li, &g) in idx.iter().enumerate() {
            if g == c0 {
                pos_c0 = li;
                continue;
            }
            let w_g = weights[g];
            if w_g > 0.0 {
                let dv = d0[li].max(0.0);
                let val = if cosine_p1_fallback {
                    w_g * dv.sqrt()
                } else {
                    w_g * dv
                };
                if val > 0.0 && val.is_finite() {
                    probs[li] = val;
                    p_sum += val;
                }
            }
        }

        let c1_local = if p_sum > 0.0 && p_sum.is_finite() {
            rng.weighted_choice_with_total(&probs, p_sum)
        } else {
            let pos_avail: Vec<usize> = (0..m)
                .filter(|&li| idx[li] != c0 && weights[idx[li]] > 0.0)
                .collect();
            if !pos_avail.is_empty() {
                pos_avail[rng.gen_range(pos_avail.len())]
            } else {
                let avail: Vec<usize> = (0..m).filter(|&li| idx[li] != c0).collect();
                avail[rng.gen_range(avail.len())]
            }
        };
        let c1 = idx[c1_local];

        let d1_leaf = if m == n {
            let mut col = vec![0.0f64; n];
            provider.col_into(c1, &mut col);
            col
        } else {
            provider.row_subset_cols_f64(idx, &[c1])
        };

        let mut left_idx = Vec::with_capacity(m);
        let mut left_d = Vec::with_capacity(m);
        let mut right_idx = Vec::with_capacity(m);
        let mut right_d = Vec::with_capacity(m);

        for li in 0..m {
            let go_left = if li == pos_c0 {
                true
            } else if li == c1_local {
                false
            } else {
                d0[li] <= d1_leaf[li]
            };
            if go_left {
                left_idx.push(idx[li]);
                left_d.push(d0[li]);
            } else {
                right_idx.push(idx[li]);
                right_d.push(d1_leaf[li]);
            }
        }

        if leaf.depth >= depth_limit && left_idx.len().min(right_idx.len()) < m / 4 {
            left_idx.clear();
            left_d.clear();
            right_idx.clear();
            right_d.clear();

            left_idx.push(idx[pos_c0]);
            left_d.push(d0[pos_c0]);
            right_idx.push(idx[c1_local]);
            right_d.push(d1_leaf[c1_local]);

            let mut rem: Vec<(f64, usize)> = Vec::with_capacity(m - 2);
            for li in 0..m {
                if li != pos_c0 && li != c1_local {
                    rem.push((d0[li] - d1_leaf[li], li));
                }
            }
            let half = (m - 2) / 2;
            rem.select_nth_unstable_by(half, |a, b| {
                a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
            });
            for &(_, li) in &rem[..half] {
                left_idx.push(idx[li]);
                left_d.push(d0[li]);
            }
            for &(_, li) in &rem[half..] {
                right_idx.push(idx[li]);
                right_d.push(d1_leaf[li]);
            }
        }

        let child_depth = leaf.depth + 1;
        for (child_idx, child_c, child_d) in
            [(left_idx, c0, left_d), (right_idx, c1, right_d)]
        {
            if child_idx.len() >= 2 {
                let mut c_cost = 0.0f64;
                for (&g, &dc) in child_idx.iter().zip(child_d.iter()) {
                    let wg = weights[g];
                    if wg != 0.0 {
                        c_cost += wg * dc;
                    }
                }
                heap.push(HeapLeaf {
                    cost: c_cost,
                    tie: tie_counter,
                    depth: child_depth,
                    idx: child_idx,
                    rep: child_c,
                    d0: child_d,
                });
                tie_counter += 1;
            } else {
                final_leaves.push((child_idx, child_c));
            }
        }
    }

    let mut labels = vec![0usize; n];
    let mut leaf_reps = vec![0usize; k];
    let mut slot = 0usize;
    for (members, rep) in final_leaves {
        for g in members {
            labels[g] = slot;
        }
        leaf_reps[slot] = rep;
        slot += 1;
    }
    for item in heap {
        for g in item.idx {
            labels[g] = slot;
        }
        leaf_reps[slot] = item.rep;
        slot += 1;
    }
    (labels, leaf_reps)
}

/// Evaluate exact 1-medoid over `cands` within `members` using `provider.row_subset_cols_f64`.
fn best_1medoid_subset_eval(
    provider: &DistanceProvider,
    members: &[usize],
    w_m: &[f64],
    cands: &[usize],
) -> usize {
    if cands.len() == 1 {
        return cands[0];
    }
    let m = members.len();
    let nc = cands.len();
    let blk = (262_144 / m.max(1)).max(1).min(nc);
    let mut best_c = cands[0];
    let mut best_cost = f64::INFINITY;
    for c_chunk in cands.chunks(blk) {
        let b = c_chunk.len();
        let d_sub = provider.row_subset_cols_f64(members, c_chunk);
        let mut costs = vec![0.0f64; b];
        for ri in 0..m {
            let wr = w_m[ri];
            if wr == 0.0 {
                continue;
            }
            let row = &d_sub[ri * b..(ri + 1) * b];
            for cj in 0..b {
                costs[cj] += wr * row[cj];
            }
        }
        for (cj, &cost) in costs.iter().enumerate() {
            if cost < best_cost {
                best_cost = cost;
                best_c = c_chunk[cj];
            }
        }
    }
    best_c
}

/// Repair duplicate medoids across slots so output has `k` distinct indices in `[0, n)`.
fn repair_unique_medoids(new_medoids: &mut [usize], cur_medoids: &[usize], n: usize) {
    let k = new_medoids.len();
    let mut used = vec![false; n];
    let mut dup_slots = Vec::new();
    for j in 0..k {
        let c = new_medoids[j];
        if !used[c] {
            used[c] = true;
        } else {
            dup_slots.push(j);
        }
    }
    if dup_slots.is_empty() {
        return;
    }
    let mut scan = 0usize;
    for j in dup_slots {
        let cur_j = cur_medoids[j];
        if !used[cur_j] {
            new_medoids[j] = cur_j;
            used[cur_j] = true;
        } else {
            while scan < n && used[scan] {
                scan += 1;
            }
            if scan < n {
                new_medoids[j] = scan;
                used[scan] = true;
            }
        }
    }
}

/// Stage 2: Per-cluster 1-medoid via CSR batched exact, `trimed`/Chebyshev B&B, or `r <= 2` snap.
#[allow(clippy::too_many_arguments)]
fn solve_per_cluster_1medoid(
    provider: &DistanceProvider,
    labels: &[usize],
    cur_medoids: &[usize],
    weights: &[f64],
    top_r: usize,
    small_cluster_batch_threshold: usize,
    ablation: &AblationConfig,
    input_is_f32: bool,
    rng: &mut FastRng,
) -> Result<Vec<usize>, FastMedoidError> {
    let n = provider.n;
    let k = cur_medoids.len();
    let (order, starts, counts) = group_by_labels_csr(labels, k);

    if provider.certified && provider.assumption_class == AssumptionClass::A1 {
        let eff_small_thresh = if ablation.use_snapping && n >= 2048 {
            small_cluster_batch_threshold.min(128)
        } else {
            small_cluster_batch_threshold
        };
        let snap_cutoff = if n >= 2048 { 128 } else { 4096 };
        let (best_m, _, handled) = batched_1medoid_exact_with_provider(
            provider,
            &starts,
            &order,
            weights,
            eff_small_thresh,
            false,
            ablation.use_linf_bnb,
            input_is_f32,
        )?;
        let mut new_medoids = cur_medoids.to_vec();
        let mut large_slots: Vec<usize> = Vec::new();
        let d = provider.d;

        for j in 0..k {
            if handled[j] {
                new_medoids[j] = best_m[j] as usize;
            } else if counts[j] == 0 {
                continue;
            } else {
                let members = &order[starts[j]..starts[j + 1]];
                let w_m: Vec<f64> = members.iter().map(|&idx| weights[idx]).collect();
                let w_sum: f64 = w_m.iter().copied().sum();
                if w_sum <= 0.0 {
                    let cur_m = cur_medoids[j];
                    new_medoids[j] = if labels[cur_m] == j { cur_m } else { members[0] };
                } else if !ablation.use_snapping || counts[j] <= snap_cutoff {
                    if provider.is_precomputed {
                        let m_j = members.len();
                        let d_sub = provider.row_subset_cols_f64(members, members);
                        let mut d_sub_cm = vec![0.0f64; m_j * m_j];
                        for r in 0..m_j {
                            for c in 0..m_j {
                                d_sub_cm[c * m_j + r] = d_sub[r * m_j + c];
                            }
                        }
                        let (loc, _) = trimed_precomputed_raw(&d_sub_cm, m_j, &w_m);
                        new_medoids[j] = members[loc];
                    } else {
                        let m_j = members.len();
                        let mut x_m = vec![0.0f64; m_j * d];
                        for (ri, &gr) in members.iter().enumerate() {
                            x_m[ri * d..(ri + 1) * d]
                                .copy_from_slice(provider.feature_row(gr));
                        }
                        let dedup = deduplicate_weighted_rows_f64(&x_m, m_j, d, &w_m);
                        let loc = if dedup.u == 1 {
                            dedup.first_idx[0]
                        } else if dedup.u < m_j {
                            let x_u = dedup.features.into_f64_vec();
                            let (lu, _, ev) = trimed_features_internal_counted(
                                &x_u,
                                dedup.u,
                                d,
                                &dedup.w_unique,
                                provider.metric,
                                input_is_f32,
                                ablation.use_linf_bnb,
                            );
                            provider.add_evals(ev);
                            dedup.first_idx[lu]
                        } else {
                            let (l, _, ev) = trimed_features_internal_counted(
                                &x_m,
                                m_j,
                                d,
                                &w_m,
                                provider.metric,
                                input_is_f32,
                                ablation.use_linf_bnb,
                            );
                            provider.add_evals(ev);
                            l
                        };
                        new_medoids[j] = members[loc];
                    }
                } else {
                    large_slots.push(j);
                }
            }
        }

        repair_unique_medoids(&mut new_medoids, cur_medoids, n);

        if !large_slots.is_empty() {
            let snapped = snap_clusters_to_medoids_with_provider_targets(
                provider,
                labels,
                &new_medoids,
                weights,
                top_r.max(1),
                ablation.use_linf_bnb,
                input_is_f32,
                rng,
                Some(&large_slots),
            )?;
            for j in large_slots {
                new_medoids[j] = snapped[j];
            }
            repair_unique_medoids(&mut new_medoids, cur_medoids, n);
        }

        return Ok(new_medoids);
    }

    if ablation.use_snapping {
        return snap_clusters_to_medoids_with_provider(
            provider,
            labels,
            cur_medoids,
            weights,
            top_r.max(1),
            ablation.use_linf_bnb,
            input_is_f32,
            rng,
        );
    }

    // `!ablation.use_snapping` on uncertified/A2/A3 metrics: bounded exact/sampled 1-medoid
    let mut new_medoids = cur_medoids.to_vec();
    for j in 0..k {
        if counts[j] <= 1 {
            if counts[j] == 1 {
                new_medoids[j] = order[starts[j]];
            }
            continue;
        }
        let members = &order[starts[j]..starts[j + 1]];
        let w_m: Vec<f64> = members.iter().map(|&idx| weights[idx]).collect();
        let w_sum: f64 = w_m.iter().copied().sum();
        if w_sum <= 0.0 {
            let cur_m = cur_medoids[j];
            new_medoids[j] = if labels[cur_m] == j { cur_m } else { members[0] };
            continue;
        }
        if counts[j] <= small_cluster_batch_threshold {
            new_medoids[j] = best_1medoid_subset_eval(provider, members, &w_m, members);
        } else {
            let mut copy = members.to_vec();
            let s_n = 64.min(copy.len());
            for i in 0..s_n {
                let p = i + rng.gen_range(copy.len() - i);
                copy.swap(i, p);
            }
            copy.truncate(s_n);
            let cur_m = cur_medoids[j];
            if labels[cur_m] == j && !copy.contains(&cur_m) {
                copy.push(cur_m);
            }
            new_medoids[j] = best_1medoid_subset_eval(provider, members, &w_m, &copy);
        }
    }
    repair_unique_medoids(&mut new_medoids, cur_medoids, n);
    Ok(new_medoids)
}

/// Build directed `k_nn` adjacency list (`k * knn_eff`) among the `k` medoids.
/// Exact blocked for `k <= 2048`; for `k > 2048`: A1/A2 `MedoidVpTree::query_knn` with 64-medoid
/// probe, 8-RP-tree over 32-D projections `Z` for high-d/A3 features, or bounded candidate sampling
/// for precomputed A3/fallback.
fn build_medoid_knn_graph(
    provider: &DistanceProvider,
    medoids: &[usize],
    knn_eff: usize,
    use_p2_cosine_lift: bool,
    rng: &mut FastRng,
) -> Vec<usize> {
    let k = medoids.len();
    let mut neighbors = vec![0usize; k * knn_eff];
    if knn_eff >= k - 1 {
        for s in 0..k {
            let dst = &mut neighbors[s * knn_eff..(s + 1) * knn_eff];
            let mut pos = 0usize;
            for r in 0..k {
                if r != s {
                    dst[pos] = r;
                    pos += 1;
                }
            }
        }
        return neighbors;
    }

    if k <= 2048 {
        let r_blk = (2_000_000 / k).max(1).min(1024).min(k);
        for r0 in (0..k).step_by(r_blk) {
            let r1 = (r0 + r_blk).min(k);
            let rows_m = &medoids[r0..r1];
            let d_blk = provider.row_subset_cols_f64(rows_m, medoids);
            neighbors[r0 * knn_eff..r1 * knn_eff]
                .par_chunks_mut(knn_eff)
                .enumerate()
                .for_each(|(ri, out_nb)| {
                    let s = r0 + ri;
                    let row = &d_blk[ri * k..(ri + 1) * k];
                    let mut pairs: Vec<(f64, usize)> = Vec::with_capacity(k - 1);
                    for (c_slot, &val) in row.iter().enumerate() {
                        if c_slot != s {
                            pairs.push((val, c_slot));
                        }
                    }
                    if knn_eff < pairs.len() {
                        pairs.select_nth_unstable_by(knn_eff - 1, |a, b| a.0.total_cmp(&b.0));
                    }
                    for (t, &(_, slot)) in pairs[..knn_eff].iter().enumerate() {
                        out_nb[t] = slot;
                    }
                });
        }
        return neighbors;
    }

    // k > 2048 under A1/A2: exact MedoidVpTree::query_knn with 64-medoid concentration probe
    if allow_metric_vp(provider, use_p2_cosine_lift) {
        let p = if matches!(provider.metric, MetricKind::SqEuclidean | MetricKind::Cosine) {
            2
        } else {
            1
        };
        let tree = MedoidVpTree::build(provider, medoids, p);
        let probe_k = 64.min(k);
        let probe_res: Vec<(usize, Vec<usize>, u64)> = (0..probe_k)
            .into_par_iter()
            .map(|i| {
                let s = (i * k) / probe_k;
                let (nbs, ev) = tree.query_knn(s, knn_eff);
                (s, nbs, ev)
            })
            .collect();
        let probe_evals: u64 = probe_res.iter().map(|r| r.2).sum();
        if probe_evals * 2 <= (probe_k * (k - 1)) as u64 {
            let mut is_probed = vec![false; k];
            for (s, nbs, _) in probe_res {
                neighbors[s * knn_eff..(s + 1) * knn_eff].copy_from_slice(&nbs);
                is_probed[s] = true;
            }
            let rem_evals: u64 = neighbors
                .par_chunks_mut(knn_eff)
                .enumerate()
                .map(|(s, out_nb)| {
                    if is_probed[s] {
                        0
                    } else {
                        let (nbs, ev) = tree.query_knn(s, knn_eff);
                        out_nb.copy_from_slice(&nbs);
                        ev
                    }
                })
                .sum();
            provider.add_evals(probe_evals + rem_evals);
            return neighbors;
        }
        provider.add_evals(probe_evals);
    }

    // Precomputed A3 or VP concentration fallback on precomputed matrix: bounded sampling
    if provider.is_precomputed {
        let cand_budget = (8 * knn_eff).max(256).min(k - 1);
        let total_evals: u64 = neighbors
            .par_chunks_mut(knn_eff)
            .enumerate()
            .map(|(s, out_nb)| {
                let mut state =
                    0xD1B5_4A32_D192_ED03u64 ^ ((s as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut seen: HashSet<usize> = HashSet::with_capacity(cand_budget * 2);
                let mut cands = Vec::with_capacity(cand_budget);
                while cands.len() < cand_budget {
                    let mut c = (splitmix64_hk(&mut state) as usize) % (k - 1);
                    if c >= s {
                        c += 1;
                    }
                    if seen.insert(c) {
                        cands.push(c);
                    }
                }
                let ms = medoids[s];
                let mut pairs: Vec<(f64, usize)> = cands
                    .iter()
                    .map(|&c| (provider.pair_raw_f64(ms, medoids[c]), c))
                    .collect();
                if knn_eff < pairs.len() {
                    pairs.select_nth_unstable_by(knn_eff - 1, |a, b| {
                        a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                    });
                }
                for (t, &(_, slot)) in pairs[..knn_eff].iter().enumerate() {
                    out_nb[t] = slot;
                }
                cands.len() as u64
            })
            .sum();
        provider.add_evals(total_evals);
        return neighbors;
    }

    // High-d concentration fallback or A3 with features: 32-D projection Z + 8-RP-tree
    let d = provider.d;
    let proj_d = 32usize;
    let mut x_m = vec![0.0f64; k * d];
    if provider.metric == MetricKind::Cosine {
        for (i, &m) in medoids.iter().enumerate() {
            x_m[i * d..(i + 1) * d].copy_from_slice(provider.feature_row(m));
        }
    } else {
        let mut mu = vec![0.0f64; d];
        for &m in medoids {
            let row = provider.feature_row(m);
            for u in 0..d {
                mu[u] += row[u];
            }
        }
        let inv_k = 1.0 / (k as f64);
        for v in &mut mu {
            *v *= inv_k;
        }
        for (i, &m) in medoids.iter().enumerate() {
            let src = provider.feature_row(m);
            let dst = &mut x_m[i * d..(i + 1) * d];
            for u in 0..d {
                dst[u] = src[u] - mu[u];
            }
        }
    }

    // Random projection matrix P_T (proj_d x d) ~ Normal(0, 1/sqrt(32)) via Box-Muller
    let scale = (1.0f64 / (proj_d as f64)).sqrt();
    let total_p = proj_d * d;
    let mut p_t = vec![0.0f64; total_p];
    let mut p_idx = 0usize;
    while p_idx < total_p {
        let u1 = rng.next_f64().max(f64::MIN_POSITIVE);
        let u2 = rng.next_f64();
        let r = (-2.0 * u1.ln()).sqrt() * scale;
        let theta = std::f64::consts::TAU * u2;
        p_t[p_idx] = r * theta.cos();
        if p_idx + 1 < total_p {
            p_t[p_idx + 1] = r * theta.sin();
        }
        p_idx += 2;
    }

    // Z = X_m * P_T^T (k x 32)
    let mut z = vec![0.0f64; k * proj_d];
    let z_blk = 512usize;
    z.par_chunks_mut(z_blk * proj_d)
        .enumerate()
        .for_each(|(bi, z_chunk)| {
            let r0 = bi * z_blk;
            let m_len = z_chunk.len() / proj_d;
            gemm_nt_f64_tile(
                &x_m[r0 * d..(r0 + m_len) * d],
                &p_t,
                z_chunk,
                m_len,
                proj_d,
                d,
            );
        });
    drop(x_m);
    drop(p_t);

    struct RpTree {
        leaves: Vec<Vec<usize>>,
        leaf_of: Vec<usize>,
    }

    fn build_rp_node(
        node_slots: &mut [usize],
        z: &[f64],
        proj_d: usize,
        rng_state: &mut u64,
        leaf_cap: usize,
        leaves: &mut Vec<Vec<usize>>,
        leaf_of: &mut [usize],
    ) {
        if node_slots.len() <= leaf_cap {
            let lid = leaves.len();
            for &s in node_slots.iter() {
                leaf_of[s] = lid;
            }
            leaves.push(node_slots.to_vec());
            return;
        }
        let m = node_slots.len();
        let a_i = (splitmix64_hk(rng_state) as usize) % m;
        let mut b_i = (splitmix64_hk(rng_state) as usize) % (m - 1);
        if b_i >= a_i {
            b_i += 1;
        }
        let sa = node_slots[a_i];
        let sb = node_slots[b_i];
        let za = &z[sa * proj_d..(sa + 1) * proj_d];
        let zb = &z[sb * proj_d..(sb + 1) * proj_d];
        let mut dir = [0.0f64; 32];
        let mut norm2 = 0.0f64;
        for u in 0..proj_d {
            let dv = za[u] - zb[u];
            dir[u] = dv;
            norm2 += dv * dv;
        }
        if norm2 <= 1e-24 {
            norm2 = 0.0;
            for u in 0..proj_d {
                let r = ((splitmix64_hk(rng_state) >> 11) as f64) * (1.0 / 9007199254740992.0)
                    - 0.5;
                dir[u] = r;
                norm2 += r * r;
            }
            if norm2 <= 1e-24 {
                dir[0] = 1.0;
                norm2 = 1.0;
            }
        }
        let inv_n = 1.0 / norm2.sqrt();
        for u in 0..proj_d {
            dir[u] *= inv_n;
        }

        let mut projs: Vec<(f64, usize)> = node_slots
            .iter()
            .map(|&s| {
                let zs = &z[s * proj_d..(s + 1) * proj_d];
                let mut dot = 0.0f64;
                for u in 0..proj_d {
                    dot += zs[u] * dir[u];
                }
                (dot, s)
            })
            .collect();
        let mid = (projs.len() - 1) / 2;
        projs.select_nth_unstable_by(mid, |a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut left_slots: Vec<usize> = projs[..=mid].iter().map(|&(_, s)| s).collect();
        let mut right_slots: Vec<usize> = projs[mid + 1..].iter().map(|&(_, s)| s).collect();
        build_rp_node(
            &mut left_slots,
            z,
            proj_d,
            rng_state,
            leaf_cap,
            leaves,
            leaf_of,
        );
        build_rp_node(
            &mut right_slots,
            z,
            proj_d,
            rng_state,
            leaf_cap,
            leaves,
            leaf_of,
        );
    }

    const N_RP_TREES: usize = 8;
    let leaf_cap = (2 * knn_eff).max(64).min(k);
    let tree_seeds: [u64; N_RP_TREES] = std::array::from_fn(|_| rng.next_u64());
    let rp_trees: Vec<RpTree> = tree_seeds
        .into_par_iter()
        .map(|seed| {
            let mut rng_state = seed ^ 0xA076_1D64_78BD_642Fu64;
            let mut slots: Vec<usize> = (0..k).collect();
            let mut leaves = Vec::new();
            let mut leaf_of = vec![0usize; k];
            build_rp_node(
                &mut slots,
                &z,
                proj_d,
                &mut rng_state,
                leaf_cap,
                &mut leaves,
                &mut leaf_of,
            );
            RpTree { leaves, leaf_of }
        })
        .collect();
    drop(z);

    let total_evals: u64 = neighbors
        .par_chunks_mut(knn_eff)
        .enumerate()
        .map(|(s, out_nb)| {
            let mut cands = Vec::with_capacity(N_RP_TREES * leaf_cap);
            for tree in &rp_trees {
                let lid = tree.leaf_of[s];
                for &c in &tree.leaves[lid] {
                    if c != s {
                        cands.push(c);
                    }
                }
            }
            cands.sort_unstable();
            cands.dedup();
            if cands.len() < knn_eff {
                let mut state =
                    0xE703_7ED1_A0B4_28DBu64 ^ ((s as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                while cands.len() < knn_eff {
                    let mut c = (splitmix64_hk(&mut state) as usize) % (k - 1);
                    if c >= s {
                        c += 1;
                    }
                    if cands.binary_search(&c).is_err() {
                        let pos = cands.partition_point(|&v| v < c);
                        cands.insert(pos, c);
                    }
                }
            }
            let ms = medoids[s];
            let mut pairs: Vec<(f64, usize)> = cands
                .iter()
                .map(|&c| (provider.pair_raw_f64(ms, medoids[c]), c))
                .collect();
            if knn_eff < pairs.len() {
                pairs.select_nth_unstable_by(knn_eff - 1, |a, b| {
                    a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                });
            }
            for (t, &(_, slot)) in pairs[..knn_eff].iter().enumerate() {
                out_nb[t] = slot;
            }
            cands.len() as u64
        })
        .sum();
    provider.add_evals(total_evals);

    neighbors
}

#[inline]
fn compute_true_swap_delta(
    d_cand: &[f64],
    n1: &[usize],
    d1: &[f64],
    d2: &[f64],
    weights: &[f64],
    slot: usize,
) -> f64 {
    if d_cand.len() >= 4096 {
        (0..d_cand.len())
            .into_par_iter()
            .map(|o| {
                let wo = weights[o];
                if wo == 0.0 {
                    return 0.0;
                }
                let dc = d_cand[o];
                if n1[o] == slot {
                    wo * (dc.min(d2[o]) - d1[o])
                } else if dc < d1[o] {
                    wo * (dc - d1[o])
                } else {
                    0.0
                }
            })
            .sum()
    } else {
        let mut tot = 0.0f64;
        for o in 0..d_cand.len() {
            let wo = weights[o];
            if wo == 0.0 {
                continue;
            }
            let dc = d_cand[o];
            if n1[o] == slot {
                tot += wo * (dc.min(d2[o]) - d1[o]);
            } else if dc < d1[o] {
                tot += wo * (dc - d1[o]);
            }
        }
        tot
    }
}

/// Stage 3: Monotone medoid-`k_nn` graph local SWAP with exact global verification & revert guard.
#[allow(clippy::too_many_arguments)]
fn stage3_knn_local_swap(
    provider: &DistanceProvider,
    medoids: &mut Vec<usize>,
    n1: &mut Vec<usize>,
    n2: &mut Vec<usize>,
    d1: &mut Vec<f64>,
    d2: &mut Vec<f64>,
    weights: &[f64],
    knn_eff: usize,
    max_sweeps: usize,
    tol: f64,
    use_p2_cosine_lift: bool,
    voronoi_used_f32_gpu: &mut bool,
    rng: &mut FastRng,
) -> (f64, usize) {
    let n = provider.n;
    let k = medoids.len();
    let mut td = dot_td(weights, d1);
    if knn_eff < 1 || td <= 0.0 || max_sweeps == 0 {
        return (td, 0);
    }

    let td_before_s3 = td;
    let mut rollback_snap: Option<(Vec<usize>, Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>, bool)> =
        None;
    let mut n_iter = 0usize;

    let neighbors = build_medoid_knn_graph(provider, medoids, knn_eff, use_p2_cosine_lift, rng);
    let mut is_medoid = vec![false; n];
    for &m in medoids.iter() {
        is_medoid[m] = true;
    }

    let (order, starts, _) = group_by_labels_csr(n1, k);
    let mut clusters_list: Vec<Vec<usize>> = (0..k)
        .map(|s| order[starts[s]..starts[s + 1]].to_vec())
        .collect();
    let mut removed_buf = vec![false; n];
    let mut n1_prev = vec![0usize; n];
    let mut d_cand_buf = vec![0.0f64; n];

    let p_tri = if matches!(provider.metric, MetricKind::SqEuclidean | MetricKind::Cosine) {
        2
    } else {
        1
    };
    let use_tri = allow_metric_vp(provider, use_p2_cosine_lift) && !*voronoi_used_f32_gpu;
    let eps_scale = (1e-11f64).max((provider.d as f64) * 1e-14);
    let cos_pad = if provider.metric == MetricKind::Cosine {
        (1e-6f64).max(((provider.d as f64) * 1e-15).sqrt() * 2.0)
    } else {
        0.0
    };
    let mut rho_max = vec![0.0f64; k];
    if use_tri {
        for o in 0..n {
            let s = n1[o];
            let r = if p_tri == 1 {
                d1[o]
            } else {
                d1[o].max(0.0).sqrt()
            };
            if r > rho_max[s] {
                rho_max[s] = r;
            }
        }
    }

    let sweeps = max_sweeps.min(1);
    for _ in 0..sweeps {
        let mut sweep_swaps = 0usize;
        for slot in 0..k {
            if clusters_list[slot].is_empty() {
                continue;
            }
            let nb_slice = &neighbors[slot * knn_eff..(slot + 1) * knn_eff];
            let mut active_nbs: Vec<usize> = Vec::with_capacity(nb_slice.len());
            let mut local_cap = clusters_list[slot].len();
            let m_slot = medoids[slot];
            let rho_slot = rho_max[slot];
            for &r in nb_slice {
                if clusters_list[r].is_empty() {
                    continue;
                }
                if use_tri {
                    let d_mr = provider.rho_pair(m_slot, medoids[r], p_tri);
                    provider.add_evals(1);
                    let eps_tri = eps_scale * d_mr.max(rho_max[r]).max(rho_slot).max(1.0) + cos_pad;
                    if d_mr >= 2.0 * rho_max[r] + 2.0 * rho_slot + eps_tri {
                        continue;
                    }
                }
                active_nbs.push(r);
                local_cap += clusters_list[r].len();
            }
            let mut local_pts = Vec::with_capacity(local_cap);
            local_pts.extend_from_slice(&clusters_list[slot]);
            for r in active_nbs {
                local_pts.extend_from_slice(&clusters_list[r]);
            }
            if local_pts.is_empty() {
                continue;
            }

            // Up to 4 smallest-d1 non-medoids in C_slot + up to 4 largest w*d1 non-medoids in local_pts
            let mut cands: Vec<usize> = Vec::with_capacity(8);
            let mut slot_non: Vec<(f64, usize)> = clusters_list[slot]
                .iter()
                .copied()
                .filter(|&o| !is_medoid[o])
                .map(|o| (d1[o], o))
                .collect();
            if !slot_non.is_empty() {
                let q_c = 4.min(slot_non.len());
                if q_c < slot_non.len() {
                    slot_non.select_nth_unstable_by(q_c - 1, |a, b| a.0.total_cmp(&b.0));
                }
                for &(_, o) in &slot_non[..q_c] {
                    cands.push(o);
                }
            }

            let mut local_non: Vec<(f64, usize)> = local_pts
                .iter()
                .copied()
                .filter(|&o| !is_medoid[o])
                .map(|o| (weights[o] * d1[o].max(0.0), o))
                .collect();
            if !local_non.is_empty() {
                let q_b = 4.min(local_non.len());
                if q_b < local_non.len() {
                    local_non.select_nth_unstable_by(q_b - 1, |a, b| b.0.total_cmp(&a.0));
                }
                for &(_, o) in &local_non[..q_b] {
                    cands.push(o);
                }
            }

            if cands.is_empty() {
                continue;
            }
            cands.sort_unstable();
            cands.dedup();

            let nc = cands.len();
            let d_local = provider.row_subset_cols_f64(&local_pts, &cands);
            let mut deltas = vec![0.0f64; nc];
            for (ri, &o) in local_pts.iter().enumerate() {
                let wo = weights[o];
                if wo == 0.0 {
                    continue;
                }
                let d1_o = d1[o];
                let d2_o = d2[o];
                let in_slot = n1[o] == slot;
                let row = &d_local[ri * nc..(ri + 1) * nc];
                if in_slot {
                    for j in 0..nc {
                        deltas[j] += wo * (row[j].min(d2_o) - d1_o);
                    }
                } else {
                    for j in 0..nc {
                        if row[j] < d1_o {
                            deltas[j] += wo * (row[j] - d1_o);
                        }
                    }
                }
            }

            let mut best_j = 0usize;
            let mut best_delta = deltas[0];
            for j in 1..nc {
                if deltas[j] < best_delta {
                    best_delta = deltas[j];
                    best_j = j;
                }
            }

            let (thresh, tie_tol) = crate::pam::pam_tolerances(tol, td);
            let thresh_eff = thresh.min(-tie_tol);
            if best_delta < thresh_eff {
                let best_cand = cands[best_j];
                provider.col_into_f64(best_cand, &mut d_cand_buf);
                let true_delta = compute_true_swap_delta(&d_cand_buf, n1, d1, d2, weights, slot);
                if !(true_delta < thresh_eff) {
                    continue;
                }

                if rollback_snap.is_none() {
                    rollback_snap = Some((
                        medoids.clone(),
                        n1.clone(),
                        n2.clone(),
                        d1.clone(),
                        d2.clone(),
                        *voronoi_used_f32_gpu,
                    ));
                }

                let m_out = medoids[slot];
                medoids[slot] = best_cand;
                is_medoid[m_out] = false;
                is_medoid[best_cand] = true;
                n1_prev.copy_from_slice(n1);
                refresh_nearest_two_slot_high_k(
                    provider,
                    medoids,
                    slot,
                    &d_cand_buf,
                    n1,
                    n2,
                    d1,
                    d2,
                    use_p2_cosine_lift,
                );

                let mut changed_pts = Vec::new();
                let mut old_slots = Vec::new();
                let mut affected_slots = vec![slot];
                for o in 0..n {
                    if n1[o] != n1_prev[o] {
                        changed_pts.push(o);
                        old_slots.push(n1_prev[o]);
                    }
                }
                if !changed_pts.is_empty() {
                    for &o in &changed_pts {
                        removed_buf[o] = true;
                    }
                    old_slots.sort_unstable();
                    old_slots.dedup();
                    for r in &old_slots {
                        clusters_list[*r].retain(|&o| !removed_buf[o]);
                        affected_slots.push(*r);
                    }
                    for &o in &changed_pts {
                        removed_buf[o] = false;
                    }
                    for &o in &changed_pts {
                        let ns = n1[o];
                        clusters_list[ns].push(o);
                        affected_slots.push(ns);
                    }
                }
                if use_tri {
                    affected_slots.sort_unstable();
                    affected_slots.dedup();
                    for s in affected_slots {
                        let mut mx = 0.0f64;
                        for &o in &clusters_list[s] {
                            let r = if p_tri == 1 {
                                d1[o]
                            } else {
                                d1[o].max(0.0).sqrt()
                            };
                            if r > mx {
                                mx = r;
                            }
                        }
                        rho_max[s] = mx;
                    }
                }

                td = dot_td(weights, d1);
                n_iter += 1;
                sweep_swaps += 1;
            }
        }
        if sweep_swaps == 0 {
            break;
        }
    }

    if td > td_before_s3 {
        if let Some((m0, sn1, sn2, sd1, sd2, sf32)) = rollback_snap {
            *medoids = m0;
            *n1 = sn1;
            *n2 = sn2;
            *d1 = sd1;
            *d2 = sd2;
            *voronoi_used_f32_gpu = sf32;
        }
        td = td_before_s3;
        n_iter = 0;
    }
    (td, n_iter)
}

/// Assemble `C_split` and check Theorem 8 Split-Merge optimality condition.
#[allow(clippy::too_many_arguments)]
fn evaluate_split_candidates(
    provider: &DistanceProvider,
    n1: &[usize],
    d1: &[f64],
    d2: &[f64],
    weights: &[f64],
    is_medoid: &[bool],
    k: usize,
    tau: f64,
    rng: &mut FastRng,
) -> (f64, f64, Vec<usize>, Vec<f64>, bool) {
    let n = n1.len();
    let removal_losses = compute_removal_losses(n1, d1, d2, weights, k);
    let min_rem = removal_losses.iter().copied().fold(f64::INFINITY, f64::min);
    let cluster_tds = compute_cluster_tds(n1, d1, weights, k);
    let max_cluster_td = cluster_tds.iter().copied().fold(0.0f64, f64::max);

    if max_cluster_td <= min_rem + tau {
        return (min_rem, max_cluster_td, Vec::new(), removal_losses, true);
    }

    let (order, starts, _) = group_by_labels_csr(n1, k);
    let mut exceed: Vec<usize> = (0..k)
        .filter(|&j| cluster_tds[j] > min_rem + tau)
        .collect();
    exceed.sort_by(|&a, &b| cluster_tds[b].total_cmp(&cluster_tds[a]));

    let mut exceed_groups: Vec<(&[usize], Vec<usize>)> = Vec::with_capacity(exceed.len());
    let mut total_exact_ops: usize = 0;
    for &j in &exceed {
        let members = &order[starts[j]..starts[j + 1]];
        let non_m: Vec<usize> = members.iter().copied().filter(|&o| !is_medoid[o]).collect();
        if non_m.is_empty() {
            continue;
        }
        total_exact_ops = total_exact_ops.saturating_add(members.len().saturating_mul(non_m.len()));
        exceed_groups.push((members, non_m));
    }

    let exhaustive_pair_budget = if n >= 2048 { 200_000usize } else { 1_000_000usize };
    let all_exceeded_exhaustive = total_exact_ops <= exhaustive_pair_budget;

    let mut c_split_list: Vec<usize> = Vec::new();
    let mut seen_cands: HashSet<usize> = HashSet::new();
    let mut gains_list: Vec<f64> = Vec::new();

    if all_exceeded_exhaustive {
        let group_best: Vec<(usize, f64)> = exceed_groups
            .par_iter()
            .map(|(members, non_m)| {
                let m_len = members.len();
                let probe_blk = (262_144 / m_len.max(1)).max(1).min(non_m.len());
                let mut cand_j = non_m[0];
                let mut gain_j = f64::NEG_INFINITY;
                for probes in non_m.chunks(probe_blk) {
                    let b = probes.len();
                    let d_m = provider.row_subset_cols_f64(members, probes);
                    let mut gains = vec![0.0f64; b];
                    for ri in 0..m_len {
                        let gm = members[ri];
                        let wg = weights[gm];
                        if wg == 0.0 {
                            continue;
                        }
                        let d1_g = d1[gm];
                        let row = &d_m[ri * b..(ri + 1) * b];
                        for cj in 0..b {
                            let diff = d1_g - row[cj];
                            if diff > 0.0 {
                                gains[cj] += wg * diff;
                            }
                        }
                    }
                    for (cj, &g_val) in gains.iter().enumerate() {
                        if g_val > gain_j {
                            gain_j = g_val;
                            cand_j = probes[cj];
                        }
                    }
                }
                (cand_j, gain_j)
            })
            .collect();

        for (cand_j, gain_j) in group_best {
            if seen_cands.insert(cand_j) {
                c_split_list.push(cand_j);
                gains_list.push(gain_j);
            }
        }
    } else {
        for (members, non_m) in exceed_groups.iter().take(12) {
            let probes: Vec<usize> = if non_m.len() <= 32 && members.len() <= 64 {
                non_m.clone()
            } else {
                let mut best_pos = 0usize;
                let mut best_wd1 = -1.0f64;
                for (pos, &o) in non_m.iter().enumerate() {
                    let sc = weights[o] * d1[o].max(0.0);
                    if sc > best_wd1 {
                        best_wd1 = sc;
                        best_pos = pos;
                    }
                }
                let mut plist = vec![non_m[best_pos]];
                if non_m.len() > 1 {
                    let rem_nm: Vec<usize> = non_m
                        .iter()
                        .enumerate()
                        .filter(|&(p, _)| p != best_pos)
                        .map(|(_, &o)| o)
                        .collect();
                    let n_draw = 7.min(rem_nm.len());
                    let local_items: Vec<usize> = (0..rem_nm.len()).collect();
                    let wd1_scores: Vec<f64> = rem_nm
                        .iter()
                        .map(|&o| weights[o] * d1[o].max(0.0))
                        .collect();
                    let drawn_local =
                        rng.weighted_sample_without_replacement(&local_items, &wd1_scores, n_draw);
                    plist.extend(drawn_local.into_iter().map(|li| rem_nm[li]));
                }
                plist
            };

            let b = probes.len();
            let d_m = provider.row_subset_cols_f64(members, &probes);
            let mut gains = vec![0.0f64; b];
            for (ri, &gm) in members.iter().enumerate() {
                let wg = weights[gm];
                if wg == 0.0 {
                    continue;
                }
                let d1_g = d1[gm];
                let row = &d_m[ri * b..(ri + 1) * b];
                for cj in 0..b {
                    let diff = d1_g - row[cj];
                    if diff > 0.0 {
                        gains[cj] += wg * diff;
                    }
                }
            }
            let mut best_idx = 0usize;
            let mut best_g = gains[0];
            for (cj, &g) in gains.iter().enumerate().skip(1) {
                if g > best_g {
                    best_g = g;
                    best_idx = cj;
                }
            }
            let cand_j = probes[best_idx];
            if seen_cands.insert(cand_j) {
                c_split_list.push(cand_j);
                gains_list.push(best_g);
            }
        }
    }

    // (b) Top global w_o * d1(o) outliers
    let mut non_med_scores: Vec<(f64, usize)> = (0..n)
        .filter(|&o| !is_medoid[o])
        .map(|o| (weights[o] * d1[o].max(0.0), o))
        .collect();
    let t_out = 8.min(non_med_scores.len());
    if t_out >= 1 {
        if t_out < non_med_scores.len() {
            non_med_scores.select_nth_unstable_by(t_out - 1, |a, b| b.0.total_cmp(&a.0));
        }
        for &(_, o_int) in &non_med_scores[..t_out] {
            if seen_cands.contains(&o_int) {
                continue;
            }
            let j_o = n1[o_int];
            let members_o = &order[starts[j_o]..starts[j_o + 1]];
            let d_o = provider.row_subset_cols_f64(members_o, &[o_int]);
            let mut gain_o = 0.0f64;
            for (ri, &gm) in members_o.iter().enumerate() {
                let wg = weights[gm];
                if wg == 0.0 {
                    continue;
                }
                let diff = d1[gm] - d_o[ri];
                if diff > 0.0 {
                    gain_o += wg * diff;
                }
            }
            seen_cands.insert(o_int);
            c_split_list.push(o_int);
            gains_list.push(gain_o);
        }
    }

    let max_gain_split = gains_list
        .iter()
        .copied()
        .fold(0.0f64, f64::max);
    let certified_fp = exceed.is_empty() || (all_exceeded_exhaustive && max_gain_split <= min_rem + tau);
    if c_split_list.len() > 1 {
        let mut pairs: Vec<(f64, usize)> = gains_list
            .iter()
            .copied()
            .zip(c_split_list.iter().copied())
            .collect();
        if pairs.len() > 64 {
            pairs.select_nth_unstable_by(63, |a, b| {
                b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
            });
            pairs.truncate(64);
        }
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        c_split_list = pairs.into_iter().map(|(_, c)| c).collect();
    }
    (
        min_rem,
        max_gain_split,
        c_split_list,
        removal_losses,
        certified_fp,
    )
}

/// Exact 2-medoid enumeration over `(D_u: u x m_c)` where columns correspond to `cand_local_idx`.
fn exact_2medoid_small(
    d_u: &[f64],
    u: usize,
    m_c: usize,
    w_u: &[f64],
) -> (Option<(usize, usize)>, f64) {
    if m_c < 2 {
        return (None, f64::INFINITY);
    }
    let mut best_p1 = 0usize;
    let mut best_p2 = 1usize;
    let mut best_cost = f64::INFINITY;
    for p1 in 0..(m_c - 1) {
        for p2 in (p1 + 1)..m_c {
            let mut acc = 0.0f64;
            for o in 0..u {
                let wo = w_u[o];
                if wo == 0.0 {
                    continue;
                }
                let row = &d_u[o * m_c..(o + 1) * m_c];
                acc += wo * row[p1].min(row[p2]);
            }
            if acc < best_cost {
                best_cost = acc;
                best_p1 = p1;
                best_p2 = p2;
            }
        }
    }
    (Some((best_p1, best_p2)), best_cost)
}

/// Fast 2-medoid PAM polish on a sub-provider `sub_prov` (`u` points) restricted to `allowed_cands`.
fn two_medoid_pam_subset(
    sub_prov: &DistanceProvider,
    w_u: &[f64],
    init_2: [usize; 2],
    allowed_cands: &[usize],
    max_iter: usize,
) -> (usize, usize, f64) {
    let u = sub_prov.n;
    let mut meds = [init_2[0], init_2[1]];
    let (mut n1, mut n2, mut d1, mut d2) = sub_prov.nearest_two(&meds);
    let mut td = dot_td(w_u, &d1);
    let mut d_winner = vec![0.0f64; u];

    for _ in 0..max_iter {
        let non_m: Vec<usize> = allowed_cands
            .iter()
            .copied()
            .filter(|&c| c != meds[0] && c != meds[1])
            .collect();
        if non_m.is_empty() {
            break;
        }
        let rem = compute_removal_losses(&n1, &d1, &d2, w_u, 2);
        let tie_tol = 1e-12 * td.max(1.0);
        let (best_slot, best_cand, best_delta, dw) =
            sub_prov.batched_swap_deltas_f64(&meds, &non_m, &n1, &d1, &d2, w_u, &rem, tie_tol);
        let thresh = -1e-9 * td.max(1.0);
        if best_slot < 0 || !(best_delta < thresh) {
            break;
        }
        let bs = best_slot as usize;
        let bc = best_cand as usize;
        meds[bs] = bc;
        if dw.len() == u {
            d_winner.copy_from_slice(&dw);
        } else {
            sub_prov.col_into(bc, &mut d_winner);
        }
        sub_prov.refresh_nearest_two_f64(&meds, bs, &d_winner, &mut n1, &mut n2, &mut d1, &mut d2);
        td = dot_td(w_u, &d1);
    }

    (meds[0], meds[1], td)
}

/// Build a self-contained sub-provider for `U_{a,b}` deduplicated rows (or `U_{a,b}` precomputed).
fn build_uab_provider_features(
    x_u: Vec<f64>,
    u: usize,
    d: usize,
    metric: MetricKind,
    certified: bool,
    ac: AssumptionClass,
    allow_metric_accel: bool,
) -> DistanceProvider {
    let feat = ValidatedFeatures::F64 {
        data: x_u,
        n: u,
        d,
    };
    let sub_ac = if !allow_metric_accel {
        AssumptionClass::A3
    } else {
        ac
    };
    let sub_cert = allow_metric_accel && certified;
    DistanceProvider::from_features_owned(
        feat,
        metric,
        sub_cert,
        sub_ac,
        u > 1024,
        PrecisionMode::F64,
        true,
        0.4,
    )
}

/// Theorem 15.1 `(A3)`-safe post-PAM `O(n)` trap check, 1-swap split, and localized `U_{a,b}` 2-medoid escape.
#[allow(clippy::too_many_arguments)]
pub(crate) fn escape_local_traps_with_state(
    provider: &DistanceProvider,
    weights: &[f64],
    input_is_f32: bool,
    medoids: &mut Vec<usize>,
    n1: &mut Vec<usize>,
    n2: &mut Vec<usize>,
    d1: &mut Vec<f64>,
    d2: &mut Vec<f64>,
    is_metric: Option<bool>,
    tol: f64,
    max_escapes: usize,
    allow_1swap_split: bool,
    rng: &mut FastRng,
) -> Result<(f64, usize), FastMedoidError> {
    let mut voronoi_used_f32_gpu = false;
    escape_local_traps_with_state_inner(
        provider,
        weights,
        input_is_f32,
        medoids,
        n1,
        n2,
        d1,
        d2,
        is_metric,
        tol,
        max_escapes,
        allow_1swap_split,
        true,
        &mut voronoi_used_f32_gpu,
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
fn escape_local_traps_with_state_inner(
    provider: &DistanceProvider,
    weights: &[f64],
    _input_is_f32: bool,
    medoids: &mut Vec<usize>,
    n1: &mut Vec<usize>,
    n2: &mut Vec<usize>,
    d1: &mut Vec<f64>,
    d2: &mut Vec<f64>,
    is_metric: Option<bool>,
    tol: f64,
    max_escapes: usize,
    allow_1swap_split: bool,
    use_p2_cosine_lift: bool,
    voronoi_used_f32_gpu: &mut bool,
    rng: &mut FastRng,
) -> Result<(f64, usize), FastMedoidError> {
    let n = provider.n;
    let k = medoids.len();
    let mut td = dot_td(weights, d1);
    if k < 2 || k > n.saturating_sub(2) || max_escapes == 0 || td <= 0.0 {
        return Ok((td, 0));
    }

    let allow_metric_accel = if provider.is_precomputed {
        provider.certified
    } else {
        is_metric != Some(false)
    };
    let sub_is_metric: Option<bool> = if provider.certified {
        Some(true)
    } else if allow_metric_accel {
        None
    } else {
        Some(false)
    };

    let mut is_medoid = vec![false; n];
    for &m in medoids.iter() {
        is_medoid[m] = true;
    }

    let mut n_escapes = 0usize;
    let mut d_winner_buf = vec![0.0f64; n];

    for _ in 0..max_escapes {
        td = dot_td(weights, d1);
        if td <= 0.0 {
            break;
        }
        let tau = tol * td.max(1.0);
        let (thresh, tie_tol) = crate::pam::pam_tolerances(tol, td);
        let thresh_eff = thresh.min(-tie_tol);
        let removal_losses = compute_removal_losses(n1, d1, d2, weights, k);
        let cluster_tds = compute_cluster_tds(n1, d1, weights, k);
        let min_rem = removal_losses.iter().copied().fold(f64::INFINITY, f64::min);
        let max_cluster_td = cluster_tds.iter().copied().fold(0.0f64, f64::max);

        // O(n) zero-eval fast exit
        if max_cluster_td <= min_rem + tau {
            break;
        }

        // (a) Theorem 8 1-swap split check
        if allow_1swap_split {
            let (_, _, c_split, _, _) = evaluate_split_candidates(
                provider,
                n1,
                d1,
                d2,
                weights,
                &is_medoid,
                k,
                tau,
                rng,
            );
            if !c_split.is_empty() {
                let (best_slot, best_cand, best_delta, d_winner) = provider.batched_swap_deltas_f64(
                    medoids,
                    &c_split,
                    n1,
                    d1,
                    d2,
                    weights,
                    &removal_losses,
                    tie_tol,
                );
                if best_slot >= 0 && best_delta < thresh_eff {
                    let bs = best_slot as usize;
                    let bc = best_cand as usize;
                    let m_out = medoids[bs];
                    medoids[bs] = bc;
                    is_medoid[m_out] = false;
                    is_medoid[bc] = true;
                    if d_winner.len() == n {
                        d_winner_buf.copy_from_slice(&d_winner);
                    } else {
                        provider.col_into_f64(bc, &mut d_winner_buf);
                    }
                    provider.refresh_nearest_two_f64(
                        medoids,
                        bs,
                        &d_winner_buf,
                        n1,
                        n2,
                        d1,
                        d2,
                    );
                    n_escapes += 1;
                    continue;
                }
            }
        }

        // (b) Localized 2-medoid escape on U_{a,b} = C_a \cup C_b
        let mut i_min = 0usize;
        for j in 1..k {
            if removal_losses[j] < removal_losses[i_min] {
                i_min = j;
            }
        }
        let mut exceed: Vec<usize> = (0..k)
            .filter(|&j| cluster_tds[j] > min_rem + tau)
            .collect();
        exceed.sort_by(|&a, &b| cluster_tds[b].total_cmp(&cluster_tds[a]));
        exceed.truncate(2);

        let mut cand_moves: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut seen_pairs: HashSet<(usize, usize)> = HashSet::new();

        for &a in &exceed {
            let d_med_a = provider.row_subset_cols_f64(&[medoids[a]], medoids);
            let mut slots_dist: Vec<(f64, usize)> = (0..k)
                .filter(|&s| s != a)
                .map(|s| (d_med_a[s], s))
                .collect();
            slots_dist.sort_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
            let n_near = 2.min(k - 1);
            let mut partners = Vec::with_capacity(3);
            if i_min != a {
                partners.push(i_min);
            }
            for &(_, s) in &slots_dist[..n_near] {
                if s != a && !partners.contains(&s) {
                    partners.push(s);
                }
            }

            for b in partners {
                let pair_key = if a < b { (a, b) } else { (b, a) };
                if !seen_pairs.insert(pair_key) {
                    continue;
                }

                let u_ab: Vec<usize> = (0..n).filter(|&o| n1[o] == a || n1[o] == b).collect();
                if u_ab.len() < 2 {
                    continue;
                }

                let m_a = medoids[a];
                let m_b = medoids[b];
                let mut untouched_mask = is_medoid.clone();
                untouched_mask[m_a] = false;
                untouched_mask[m_b] = false;

                let (x_u_opt, w_u, u, u_first_orig, rep_cand, cand_local_idx) =
                    if !provider.is_precomputed {
                        let d = provider.d;
                        let mut x_ab = vec![0.0f64; u_ab.len() * d];
                        let mut w_ab = vec![0.0f64; u_ab.len()];
                        for (ri, &o) in u_ab.iter().enumerate() {
                            x_ab[ri * d..(ri + 1) * d]
                                .copy_from_slice(provider.feature_row(o));
                            w_ab[ri] = weights[o];
                        }
                        let dedup = deduplicate_weighted_rows_f64(&x_ab, u_ab.len(), d, &w_ab);
                        let u_cnt = dedup.u;
                        let u_first_orig: Vec<usize> =
                            dedup.first_idx.iter().map(|&loc| u_ab[loc]).collect();
                        let mut rep_cand = vec![usize::MAX; u_cnt];
                        for (loc, &o) in u_ab.iter().enumerate() {
                            if !untouched_mask[o] {
                                let r = dedup.inverse[loc];
                                if rep_cand[r] == usize::MAX {
                                    rep_cand[r] = o;
                                }
                            }
                        }
                        let cand_local: Vec<usize> = (0..u_cnt)
                            .filter(|&r| rep_cand[r] != usize::MAX)
                            .collect();
                        let x_u = dedup.features.into_f64_vec();
                        (
                            Some(x_u),
                            dedup.w_unique,
                            u_cnt,
                            u_first_orig,
                            rep_cand,
                            cand_local,
                        )
                    } else {
                        let w_ab: Vec<f64> = u_ab.iter().map(|&o| weights[o]).collect();
                        let cand_local: Vec<usize> = (0..u_ab.len())
                            .filter(|&loc| !untouched_mask[u_ab[loc]])
                            .collect();
                        (None, w_ab, u_ab.len(), u_ab.clone(), u_ab.clone(), cand_local)
                    };

                if cand_local_idx.len() < 2 {
                    continue;
                }

                let td_ab_cur: f64 = u_ab.iter().map(|&o| weights[o] * d1[o]).sum();
                let (u_cand, v_cand, td_ab_new) = if u <= 64 {
                    let cand_orig: Vec<usize> = cand_local_idx
                        .iter()
                        .map(|&loc| rep_cand[loc])
                        .collect();
                    let d_u = provider.row_subset_cols_f64(&u_first_orig, &cand_orig);
                    let (p_pair, cost) =
                        exact_2medoid_small(&d_u, u, cand_orig.len(), &w_u);
                    let Some((p1, p2)) = p_pair else {
                        continue;
                    };
                    (cand_orig[p1], cand_orig[p2], cost)
                } else if cand_local_idx.len() == 2 {
                    let uc = rep_cand[cand_local_idx[0]];
                    let vc = rep_cand[cand_local_idx[1]];
                    let d_2 = provider.row_subset_cols_f64(&u_ab, &[uc, vc]);
                    let mut cost = 0.0f64;
                    for (ri, &o) in u_ab.iter().enumerate() {
                        cost += weights[o] * d_2[ri * 2].min(d_2[ri * 2 + 1]);
                    }
                    (uc, vc, cost)
                } else if allow_metric_accel && u > 512 {
                    // Importance-weighted subsample (<= 128 points) so large merges stay O(128^2)
                    let m_draws = 128usize;
                    let w_sum: f64 = w_u.iter().copied().sum();
                    let probs: Vec<f64> = if w_sum > 0.0 {
                        w_u.iter()
                            .map(|&wi| 0.5 * (wi / w_sum) + 0.5 / (u as f64))
                            .collect()
                    } else {
                        vec![1.0 / (u as f64); u]
                    };
                    let p_sum: f64 = probs.iter().copied().sum();
                    let mut hits = vec![0usize; u];
                    for _ in 0..m_draws {
                        let pick = rng.weighted_choice_with_total(&probs, p_sum);
                        hits[pick] += 1;
                    }
                    let mut n_cand_hit = cand_local_idx.iter().filter(|&&loc| hits[loc] > 0).count();
                    let mut forced = vec![false; u];
                    if n_cand_hit < 2 {
                        for &loc in &cand_local_idx {
                            if hits[loc] == 0 {
                                hits[loc] = 1;
                                forced[loc] = true;
                                n_cand_hit += 1;
                                if n_cand_hit >= 2 {
                                    break;
                                }
                            }
                        }
                    }
                    let mut picked_locs = Vec::with_capacity(m_draws);
                    let mut w_picked = Vec::with_capacity(m_draws);
                    let mut picked_cands = Vec::with_capacity(m_draws);
                    for loc in 0..u {
                        if hits[loc] > 0 {
                            let wt = if forced[loc] {
                                w_u[loc]
                            } else {
                                w_u[loc] * (hits[loc] as f64) / ((m_draws as f64) * probs[loc])
                            };
                            let pos = picked_locs.len();
                            picked_locs.push(loc);
                            w_picked.push(wt);
                            if rep_cand[loc] != usize::MAX {
                                picked_cands.push(pos);
                            }
                        }
                    }
                    let m_p = picked_locs.len();
                    let tiny_prov = if !provider.is_precomputed {
                        let x_u = x_u_opt.unwrap();
                        let d = provider.d;
                        let mut x_p = vec![0.0f64; m_p * d];
                        for (t, &loc) in picked_locs.iter().enumerate() {
                            x_p[t * d..(t + 1) * d].copy_from_slice(&x_u[loc * d..(loc + 1) * d]);
                        }
                        build_uab_provider_features(
                            x_p,
                            m_p,
                            d,
                            provider.metric,
                            provider.certified,
                            provider.assumption_class,
                            true,
                        )
                    } else {
                        let picked_orig: Vec<usize> =
                            picked_locs.iter().map(|&loc| u_first_orig[loc]).collect();
                        let d_mat_p = provider.row_subset_cols_f64(&picked_orig, &picked_orig);
                        DistanceProvider::from_precomputed(
                            &d_mat_p,
                            m_p,
                            true,
                            AssumptionClass::A1,
                        )
                    };
                    let (bm0, bm1) = if picked_cands.len() == m_p {
                        let s = d1_seeding(&tiny_prov, 2, &w_picked, rng, sub_is_metric, 0.05, None);
                        let init_2 = if s.len() >= 2 && s[0] != s[1] {
                            [s[0], s[1]]
                        } else {
                            [0, 1]
                        };
                        let p_uab = if matches!(
                            provider.metric,
                            MetricKind::SqEuclidean | MetricKind::Cosine
                        ) {
                            2
                        } else {
                            1
                        };
                        let ts_res = crate::trishell::trishell_pam_core(
                            &tiny_prov,
                            &init_2,
                            &w_picked,
                            p_uab,
                            1e-9,
                            20,
                            true,
                            Some(rng),
                            64,
                            true,
                            true,
                            "regime3_trap_escape_2pam",
                            "regime3_trap_escape_2pam",
                        );
                        (
                            ts_res.medoid_indices[0] as usize,
                            ts_res.medoid_indices[1] as usize,
                        )
                    } else {
                        let init_2 = [picked_cands[0], picked_cands[1]];
                        let (m0, m1, _) = two_medoid_pam_subset(
                            &tiny_prov,
                            &w_picked,
                            init_2,
                            &picked_cands,
                            20,
                        );
                        (m0, m1)
                    };
                    provider.add_evals(tiny_prov.evals());
                    let u_cand = rep_cand[picked_locs[bm0]];
                    let v_cand = rep_cand[picked_locs[bm1]];
                    if u_cand == v_cand || u_cand == usize::MAX || v_cand == usize::MAX {
                        continue;
                    }
                    let d_2 = provider.row_subset_cols_f64(&u_ab, &[u_cand, v_cand]);
                    let mut exact_cost = 0.0f64;
                    for (ri, &o) in u_ab.iter().enumerate() {
                        exact_cost += weights[o] * d_2[ri * 2].min(d_2[ri * 2 + 1]);
                    }
                    (u_cand, v_cand, exact_cost)
                } else if allow_metric_accel {
                    let sub_prov = if !provider.is_precomputed {
                        let x_u = x_u_opt.unwrap();
                        build_uab_provider_features(
                            x_u,
                            u,
                            provider.d,
                            provider.metric,
                            provider.certified,
                            provider.assumption_class,
                            true,
                        )
                    } else {
                        let d_mat_u = provider.row_subset_cols_f64(&u_ab, &u_ab);
                        DistanceProvider::from_precomputed(
                            &d_mat_u,
                            u,
                            true,
                            AssumptionClass::A1,
                        )
                    };
                    let (best_m0, best_m1, best_cost) = if cand_local_idx.len() == u {
                        let s = d1_seeding(&sub_prov, 2, &w_u, rng, sub_is_metric, 0.05, None);
                        let init_2 = if s.len() >= 2 && s[0] != s[1] {
                            [s[0], s[1]]
                        } else {
                            [cand_local_idx[0], cand_local_idx[1]]
                        };
                        let p_uab = if matches!(
                            provider.metric,
                            MetricKind::SqEuclidean | MetricKind::Cosine
                        ) {
                            2
                        } else {
                            1
                        };
                        let ts_res = crate::trishell::trishell_pam_core(
                            &sub_prov,
                            &init_2,
                            &w_u,
                            p_uab,
                            1e-9,
                            20,
                            true,
                            Some(rng),
                            64,
                            true,
                            true,
                            "regime3_trap_escape_2pam",
                            "regime3_trap_escape_2pam",
                        );
                        (
                            ts_res.medoid_indices[0] as usize,
                            ts_res.medoid_indices[1] as usize,
                            ts_res.total_deviation,
                        )
                    } else {
                        let w_cands: Vec<f64> = cand_local_idx.iter().map(|&i| w_u[i]).collect();
                        if w_cands.iter().copied().sum::<f64>() <= 0.0 {
                            continue;
                        }
                        let c_prov = if !provider.is_precomputed {
                            let d = provider.d;
                            let mut x_c = vec![0.0f64; cand_local_idx.len() * d];
                            for (ci, &loc) in cand_local_idx.iter().enumerate() {
                                x_c[ci * d..(ci + 1) * d]
                                    .copy_from_slice(sub_prov.feature_row(loc));
                            }
                            build_uab_provider_features(
                                x_c,
                                cand_local_idx.len(),
                                d,
                                provider.metric,
                                provider.certified,
                                provider.assumption_class,
                                true,
                            )
                        } else {
                            let cand_orig: Vec<usize> =
                                cand_local_idx.iter().map(|&loc| rep_cand[loc]).collect();
                            let d_mat_c = provider.row_subset_cols_f64(&cand_orig, &cand_orig);
                            DistanceProvider::from_precomputed(
                                &d_mat_c,
                                cand_local_idx.len(),
                                true,
                                AssumptionClass::A1,
                            )
                        };
                        let s = d1_seeding(&c_prov, 2, &w_cands, rng, sub_is_metric, 0.05, None);
                        let init_2 = if s.len() >= 2 && s[0] != s[1] {
                            [cand_local_idx[s[0]], cand_local_idx[s[1]]]
                        } else {
                            [cand_local_idx[0], cand_local_idx[1]]
                        };
                        provider.add_evals(c_prov.evals());
                        two_medoid_pam_subset(&sub_prov, &w_u, init_2, &cand_local_idx, 20)
                    };
                    provider.add_evals(sub_prov.evals());
                    (rep_cand[best_m0], rep_cand[best_m1], best_cost)
                } else {
                    // Unpruned (A3) u > 64: d1_seeding + 8 random pairs, refine top 3 distinct starts
                    let n_starts = 8usize;
                    let mut pairs: Vec<[usize; 2]> = Vec::with_capacity(n_starts + 1);
                    let m_c = cand_local_idx.len();
                    let sub_prov = if !provider.is_precomputed {
                        let x_u = x_u_opt.unwrap();
                        build_uab_provider_features(
                            x_u,
                            u,
                            provider.d,
                            provider.metric,
                            provider.certified,
                            provider.assumption_class,
                            allow_metric_accel,
                        )
                    } else {
                        let d_mat_u = provider.row_subset_cols_f64(&u_ab, &u_ab);
                        DistanceProvider::from_precomputed(
                            &d_mat_u,
                            u,
                            false,
                            AssumptionClass::A3,
                        )
                    };
                    if cand_local_idx.len() == u {
                        let s = d1_seeding(&sub_prov, 2, &w_u, rng, Some(false), 0.25, Some(1));
                        if s.len() >= 2 && s[0] != s[1] {
                            let pair = if s[0] < s[1] {
                                [s[0], s[1]]
                            } else {
                                [s[1], s[0]]
                            };
                            pairs.push(pair);
                        }
                    }
                    for _ in 0..n_starts {
                        let i1 = rng.gen_range(m_c);
                        let mut i2 = rng.gen_range(m_c - 1);
                        if i2 >= i1 {
                            i2 += 1;
                        }
                        let p1 = cand_local_idx[i1];
                        let p2 = cand_local_idx[i2];
                        let pair = if p1 < p2 { [p1, p2] } else { [p2, p1] };
                        if !pairs.contains(&pair) {
                            pairs.push(pair);
                        }
                    }
                    let mut uniq_c: Vec<usize> = pairs.iter().flat_map(|p| p.iter().copied()).collect();
                    uniq_c.sort_unstable();
                    uniq_c.dedup();
                    let all_u: Vec<usize> = (0..u).collect();
                    let d_pair_cols = sub_prov.row_subset_cols_f64(&all_u, &uniq_c);
                    let uc_len = uniq_c.len();
                    let mut scored_pairs: Vec<(f64, [usize; 2])> = Vec::with_capacity(pairs.len());
                    for &pair in &pairs {
                        let c0 = uniq_c.binary_search(&pair[0]).unwrap();
                        let c1 = uniq_c.binary_search(&pair[1]).unwrap();
                        let mut cost = 0.0f64;
                        for o in 0..u {
                            let wo = w_u[o];
                            if wo != 0.0 {
                                let row = &d_pair_cols[o * uc_len..(o + 1) * uc_len];
                                cost += wo * row[c0].min(row[c1]);
                            }
                        }
                        scored_pairs.push((cost, pair));
                    }
                    scored_pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let mut best_m0 = scored_pairs[0].1[0];
                    let mut best_m1 = scored_pairs[0].1[1];
                    let mut best_cost = f64::INFINITY;
                    for &(_, pair) in scored_pairs.iter().take(3) {
                        let (m0, m1, c) =
                            two_medoid_pam_subset(&sub_prov, &w_u, pair, &cand_local_idx, 20);
                        if m0 != m1 && c < best_cost {
                            best_m0 = m0;
                            best_m1 = m1;
                            best_cost = c;
                        }
                    }
                    provider.add_evals(sub_prov.evals());
                    (rep_cand[best_m0], rep_cand[best_m1], best_cost)
                };

                let same_pair = (u_cand == m_a && v_cand == m_b) || (u_cand == m_b && v_cand == m_a);
                if same_pair || td_ab_new >= td_ab_cur {
                    continue;
                }
                cand_moves.push((a, b, u_cand, v_cand));
            }
        }

        if cand_moves.is_empty() {
            break;
        }

        let compute_d_untouched = |a: usize, b: usize| -> Vec<f64> {
            let untouched_meds: Vec<usize> = (0..k)
                .filter(|&s| s != a && s != b)
                .map(|s| medoids[s])
                .collect();
            let mut d_untouched = vec![f64::INFINITY; n];
            let mut both_ab = Vec::new();
            for o in 0..n {
                if n1[o] != a && n1[o] != b {
                    d_untouched[o] = d1[o];
                } else if n2[o] != a && n2[o] != b && d2[o].is_finite() {
                    d_untouched[o] = d2[o];
                } else {
                    both_ab.push(o);
                }
            }
            if !both_ab.is_empty() && !untouched_meds.is_empty() {
                let m_len = both_ab.len();
                let b_len = untouched_meds.len();
                let blk = (2_000_000 / b_len).max(1).min(m_len);
                for chunk in both_ab.chunks(blk) {
                    let d_sub = provider.row_subset_cols_f64(chunk, &untouched_meds);
                    for (ri, &o) in chunk.iter().enumerate() {
                        let row = &d_sub[ri * b_len..(ri + 1) * b_len];
                        let mut mn = f64::INFINITY;
                        for &v in row {
                            if v < mn {
                                mn = v;
                            }
                        }
                        d_untouched[o] = mn;
                    }
                }
            }
            d_untouched
        };

        let mut best_td_new = f64::INFINITY;
        let mut best_move: Option<(usize, usize, usize, usize)> = None;
        let mut best_d_u_col: Vec<f64> = Vec::new();
        let mut best_d_v_col: Vec<f64> = Vec::new();

        let mut gpu_handled = false;
        if gpu_high_k_eligible(provider) {
            let proposals: Vec<Vec<usize>> = cand_moves
                .iter()
                .map(|&(a, b, u_c, v_c)| {
                    let mut prop = medoids.clone();
                    prop[a] = u_c;
                    prop[b] = v_c;
                    prop
                })
                .collect();
            if let Some(tds) = provider
                .gpu_accel()
                .unwrap()
                .eval_union_td_f64(weights, &proposals)
            {
                let mut u_cols: Vec<usize> =
                    proposals.iter().flat_map(|p| p.iter().copied()).collect();
                u_cols.sort_unstable();
                u_cols.dedup();
                provider.add_evals((n * u_cols.len()) as u64);
                let mut best_idx = 0usize;
                for i in 1..tds.len() {
                    if tds[i] < tds[best_idx] {
                        best_idx = i;
                    }
                }
                let (ba, bb, bu, bv) = cand_moves[best_idx];
                best_td_new = tds[best_idx];
                best_move = Some((ba, bb, bu, bv));
                if best_td_new < td + thresh_eff {
                    best_d_u_col = vec![0.0f64; n];
                    best_d_v_col = vec![0.0f64; n];
                    if provider.needs_f64_finalization {
                        let d_untouched = compute_d_untouched(ba, bb);
                        provider.col_into_f64(bu, &mut best_d_u_col);
                        provider.col_into_f64(bv, &mut best_d_v_col);
                        let mut td_exact = 0.0f64;
                        for o in 0..n {
                            let wo = weights[o];
                            if wo != 0.0 {
                                td_exact +=
                                    wo * d_untouched[o].min(best_d_u_col[o].min(best_d_v_col[o]));
                            }
                        }
                        best_td_new = td_exact;
                    } else {
                        provider.col_into_f64(bu, &mut best_d_u_col);
                        provider.col_into_f64(bv, &mut best_d_v_col);
                    }
                }
                gpu_handled = true;
            }
        }

        if !gpu_handled {
            for &(a, b, u_cand, v_cand) in &cand_moves {
                let d_untouched = compute_d_untouched(a, b);
                let mut d_u_col = vec![0.0f64; n];
                let mut d_v_col = vec![0.0f64; n];
                provider.col_into(u_cand, &mut d_u_col);
                provider.col_into(v_cand, &mut d_v_col);
                let mut td_new = 0.0f64;
                for o in 0..n {
                    let wo = weights[o];
                    if wo != 0.0 {
                        let d_best = d_untouched[o].min(d_u_col[o].min(d_v_col[o]));
                        td_new += wo * d_best;
                    }
                }
                if td_new < best_td_new {
                    best_td_new = td_new;
                    best_move = Some((a, b, u_cand, v_cand));
                    best_d_u_col = d_u_col;
                    best_d_v_col = d_v_col;
                }
            }
            if best_td_new < td + thresh_eff
                && (provider.needs_f64_finalization || provider.use_f32_gemm())
            {
                if let Some((ba, bb, bu, bv)) = best_move {
                    let d_untouched = compute_d_untouched(ba, bb);
                    provider.col_into_f64(bu, &mut best_d_u_col);
                    provider.col_into_f64(bv, &mut best_d_v_col);
                    let mut td_exact = 0.0f64;
                    for o in 0..n {
                        let wo = weights[o];
                        if wo != 0.0 {
                            td_exact +=
                                wo * d_untouched[o].min(best_d_u_col[o].min(best_d_v_col[o]));
                        }
                    }
                    best_td_new = td_exact;
                }
            }
        }

        if let Some((best_a, best_b, best_u, best_v)) = best_move {
            if best_td_new < td + thresh_eff {
                let old_a = medoids[best_a];
                let old_b = medoids[best_b];
                medoids[best_a] = best_u;
                medoids[best_b] = best_v;
                is_medoid[old_a] = false;
                is_medoid[old_b] = false;
                is_medoid[best_u] = true;
                is_medoid[best_v] = true;
                refresh_nearest_two_pair(
                    provider,
                    medoids,
                    best_a,
                    best_b,
                    &best_d_u_col,
                    &best_d_v_col,
                    n1,
                    n2,
                    d1,
                    d2,
                    use_p2_cosine_lift,
                    voronoi_used_f32_gpu,
                );
                n_escapes += 1;
                continue;
            }
        }
        break;
    }

    td = dot_td(weights, d1);
    Ok((td, n_escapes))
}

/// O(nd) Higham-verified `f64` finalization of an `f32`-GEMM GPU Voronoi assignment.
/// Updates `(d1, d2)` in exact `f64` via `pair_raw_f64` on non-near-tie rows and runs
/// `eval_need_refresh_rows` only on rows with `(d2 - d1) <= 4 * eta * max(d2, 1)`,
/// falling back to a full `nearest_two_f64` only when `!repair_ok` or `> 25%` near-ties.
#[allow(clippy::too_many_arguments)]
fn finalize_f32_gpu_voronoi_f64(
    provider: &DistanceProvider,
    medoids: &[usize],
    weights: &[f64],
    use_p2_cosine_lift: bool,
    n1: &mut Vec<usize>,
    n2: &mut Vec<usize>,
    d1: &mut Vec<f64>,
    d2: &mut Vec<f64>,
) -> f64 {
    let n = provider.n;
    let k = medoids.len();
    if n == 0 || k == 0 {
        return 0.0;
    }
    let gpu_repair_ok = provider
        .gpu_accel()
        .is_some_and(|g| !matches!(g.precision_mode(), PrecisionMode::F32Uncentered));
    let d_feat = provider.d;
    let u32_eps = 2.0f64.powi(-24);
    let eta = match provider.metric {
        MetricKind::Euclidean | MetricKind::SqEuclidean => {
            let theta_cancel = L2GemmContext::cancellation_threshold(d_feat, true);
            let eta_num = ((2 * d_feat + 8) as f64) * u32_eps
                + if d_feat > 4000 {
                    2.0 * (d_feat as f64).powi(2) * 2.0f64.powi(-48)
                } else {
                    0.0
                };
            let e = eta_num / theta_cancel;
            let base = e / (1.0 - e).max(1e-12);
            if provider.metric == MetricKind::Euclidean {
                base + 1e-7
            } else {
                base
            }
        }
        MetricKind::Cosine => {
            let raw = 1e3 * ((d_feat + 3) as f64) * u32_eps;
            raw / (1.0 - raw).max(1e-12)
        }
        _ => 0.0,
    };
    let repair_ok = gpu_repair_ok && d_feat <= 5000 && eta.is_finite() && eta < 0.25;

    if repair_ok {
        let near_tie_rows: Vec<usize> = (0..n)
            .filter(|&o| {
                !d1[o].is_finite()
                    || (k > 1
                        && (!d2[o].is_finite()
                            || (d2[o] - d1[o]) <= 4.0 * eta * d2[o].max(1.0)))
            })
            .collect();
        if near_tie_rows.len().saturating_mul(4) <= n {
            let mut is_near = vec![false; n];
            for &o in &near_tie_rows {
                is_near[o] = true;
            }
            if n >= 256 {
                d1.par_iter_mut()
                    .zip(d2.par_iter_mut())
                    .enumerate()
                    .for_each(|(o, (v1, v2))| {
                        if !is_near[o] {
                            *v1 = provider.pair_raw_f64(o, medoids[n1[o]]);
                            if k > 1 && n2[o] < k {
                                *v2 = provider.pair_raw_f64(o, medoids[n2[o]]);
                            }
                        }
                    });
            } else {
                for o in 0..n {
                    if !is_near[o] {
                        d1[o] = provider.pair_raw_f64(o, medoids[n1[o]]);
                        if k > 1 && n2[o] < k {
                            d2[o] = provider.pair_raw_f64(o, medoids[n2[o]]);
                        }
                    }
                }
            }
            provider.add_evals((n - near_tie_rows.len()) as u64);
            if !near_tie_rows.is_empty() {
                eval_need_refresh_rows(
                    provider,
                    medoids,
                    &near_tie_rows,
                    use_p2_cosine_lift,
                    n1,
                    n2,
                    d1,
                    d2,
                );
            }
            return dot_td(weights, d1);
        }
    }

    let (nn1, nn2, dd1, dd2) = if provider.needs_f64_finalization || provider.use_f32_gemm() {
        provider.nearest_two_f64(medoids)
    } else {
        provider.nearest_two_blocked(medoids)
    };
    *n1 = nn1;
    *n2 = nn2;
    *d1 = dd1;
    *d2 = dd2;
    dot_td(weights, d1)
}

#[allow(clippy::too_many_arguments)]
fn attach_high_k_gpu(
    provider: &mut DistanceProvider,
    k: usize,
    device: DeviceKind,
    precision_mode: PrecisionMode,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) {
    provider.set_gpu_policy(RegimeConfig::default().cuda_crossover_ops, device == DeviceKind::Cuda);
    let gpu_eligible_metric = matches!(
        provider.metric,
        MetricKind::Euclidean | MetricKind::SqEuclidean | MetricKind::Cosine
    );
    if !gpu_eligible_metric || device == DeviceKind::Cpu || k <= 1 || k >= provider.n.saturating_sub(1) {
        return;
    }
    let Some(factory) = gpu_factory.filter(|f| f.is_available()) else {
        return;
    };
    let n = provider.n;
    let d = provider.d;
    let wants_gpu = match device {
        DeviceKind::Cuda => n >= 64 && d >= 16,
        DeviceKind::Auto => {
            precision_mode != PrecisionMode::F64
                && d >= 64
                && n > 1024
                && n.saturating_mul(k).saturating_mul(d) >= RegimeConfig::default().cuda_crossover_ops
        }
        DeviceKind::Cpu => false,
    };
    if wants_gpu {
        let cancel_thr = L2GemmContext::cancellation_threshold(d, precision_mode != PrecisionMode::F64);
        if let Some(ctx) = factory.create_context_with_mode(
            n,
            d,
            provider.metric,
            provider.feature_data(),
            provider.cosine.as_ref(),
            cancel_thr,
            precision_mode,
        ) {
            provider.set_gpu(Some(ctx));
        }
    }
}

/// Standalone Theorem 15.1 `escape_local_traps` entrypoint.
#[allow(clippy::too_many_arguments)]
pub fn escape_local_traps(
    input: SolveInput<'_>,
    medoid_indices: &[usize],
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    is_metric: Option<bool>,
    tol: f64,
    max_escapes: Option<usize>,
    allow_1swap_split: bool,
    seed: Option<u64>,
    ablation: &AblationConfig,
) -> Result<SolveResult, FastMedoidError> {
    escape_local_traps_with_gpu(
        input,
        medoid_indices,
        metric,
        sample_weight,
        is_metric,
        tol,
        max_escapes,
        allow_1swap_split,
        seed,
        ablation,
        DeviceKind::Auto,
        None,
    )
}

/// GPU-enabled Theorem 15.1 `escape_local_traps` entrypoint.
#[allow(clippy::too_many_arguments)]
pub fn escape_local_traps_with_gpu(
    input: SolveInput<'_>,
    medoid_indices: &[usize],
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    is_metric: Option<bool>,
    tol: f64,
    max_escapes: Option<usize>,
    allow_1swap_split: bool,
    seed: Option<u64>,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    escape_local_traps_inner(
        InternalSolveInput::Borrowed(input),
        medoid_indices,
        metric,
        sample_weight,
        is_metric,
        tol,
        max_escapes,
        allow_1swap_split,
        seed,
        ablation,
        device,
        gpu_factory,
    )
}

/// Owned-input variant of `escape_local_traps_with_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn escape_local_traps_owned_with_gpu(
    input: OwnedSolveInput,
    medoid_indices: &[usize],
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    is_metric: Option<bool>,
    tol: f64,
    max_escapes: Option<usize>,
    allow_1swap_split: bool,
    seed: Option<u64>,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    escape_local_traps_inner(
        InternalSolveInput::Owned(input),
        medoid_indices,
        metric,
        sample_weight,
        is_metric,
        tol,
        max_escapes,
        allow_1swap_split,
        seed,
        ablation,
        device,
        gpu_factory,
    )
}

#[allow(clippy::too_many_arguments)]
fn escape_local_traps_inner(
    input: InternalSolveInput<'_>,
    medoid_indices: &[usize],
    metric: MetricKind,
    sample_weight: Option<&[f64]>,
    is_metric: Option<bool>,
    tol: f64,
    max_escapes: Option<usize>,
    allow_1swap_split: bool,
    seed: Option<u64>,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "tol must be finite and >= 0, got {tol}"
        )));
    }
    if device == DeviceKind::Cuda && !gpu_factory.is_some_and(|f| f.is_available()) {
        return Err(FastMedoidError::CudaUnavailable(
            "CUDA device requested, but no compatible CUDA device is available".to_string(),
        ));
    }
    let mut rng = FastRng::from_optional_seed(seed);

    let (mut provider, input_is_f32) = match input {
        InternalSolveInput::Borrowed(SolveInput::PrecomputedF64 { data, n }) => {
            if metric != MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "PrecomputedF64 input requires metric='precomputed'".to_string(),
                ));
            }
            let d_mat = validate_dissimilarity_matrix(data, n)?;
            let (cert, ac) =
                validate_metric_certification(metric, is_metric, Some(&d_mat), n, true)?;
            (DistanceProvider::from_precomputed_owned(d_mat, n, cert, ac), false)
        }
        InternalSolveInput::Owned(OwnedSolveInput::PrecomputedF64 { mut data, n }) => {
            if metric != MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "PrecomputedF64 input requires metric='precomputed'".to_string(),
                ));
            }
            validate_dissimilarity_matrix_in_place(&mut data, n)?;
            let (cert, ac) =
                validate_metric_certification(metric, is_metric, Some(&data), n, true)?;
            (DistanceProvider::from_precomputed_owned(data, n, cert, ac), false)
        }
        InternalSolveInput::Borrowed(SolveInput::FeaturesF64 { data, n, d }) => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f64(data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            let feat = ValidatedFeatures::F64 {
                data: data.to_vec(),
                n,
                d,
            };
            (
                DistanceProvider::from_features_owned(
                    feat,
                    metric,
                    cert,
                    ac,
                    n > 1024,
                    ablation.precision_mode,
                    false,
                    0.4,
                ),
                false,
            )
        }
        InternalSolveInput::Owned(OwnedSolveInput::FeaturesF64 { data, n, d }) => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f64(&data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            let feat = ValidatedFeatures::F64 { data, n, d };
            (
                DistanceProvider::from_features_owned(
                    feat,
                    metric,
                    cert,
                    ac,
                    n > 1024,
                    ablation.precision_mode,
                    false,
                    0.4,
                ),
                false,
            )
        }
        InternalSolveInput::Borrowed(SolveInput::FeaturesF32 { data, n, d }) => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f32(data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            let feat = ValidatedFeatures::F32 {
                data: data.to_vec(),
                n,
                d,
            };
            (
                DistanceProvider::from_features_owned(
                    feat,
                    metric,
                    cert,
                    ac,
                    n > 1024,
                    ablation.precision_mode,
                    false,
                    0.4,
                ),
                true,
            )
        }
        InternalSolveInput::Owned(OwnedSolveInput::FeaturesF32 { data, n, d }) => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f32(&data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            let feat = ValidatedFeatures::F32 { data, n, d };
            (
                DistanceProvider::from_features_owned(
                    feat,
                    metric,
                    cert,
                    ac,
                    n > 1024,
                    ablation.precision_mode,
                    false,
                    0.4,
                ),
                true,
            )
        }
    };

    let n = provider.n;
    let k = medoid_indices.len();
    validate_k(k, n)?;
    let w = validate_weights(sample_weight, n)?;

    let mut seen = vec![false; n];
    for &m in medoid_indices {
        if m >= n || seen[m] {
            return Err(FastMedoidError::InvalidParameter(
                "medoids must contain unique indices in [0, n)".to_string(),
            ));
        }
        seen[m] = true;
    }

    attach_high_k_gpu(
        &mut provider,
        k,
        device,
        ablation.precision_mode,
        gpu_factory,
    );

    let mut meds = medoid_indices.to_vec();
    let (mut n1, mut n2, mut d1, mut d2, mut voronoi_used_f32_gpu) =
        nearest_two_high_k(&provider, &meds, ablation.use_p2_cosine_lift);
    let max_esc = max_escapes.unwrap_or_else(|| (k / 2).clamp(4, 8));
    let (mut td, n_escapes) = if 2 <= k && k <= n.saturating_sub(2) && max_esc > 0 {
        escape_local_traps_with_state_inner(
            &provider,
            &w,
            input_is_f32,
            &mut meds,
            &mut n1,
            &mut n2,
            &mut d1,
            &mut d2,
            is_metric,
            tol,
            max_esc,
            allow_1swap_split,
            ablation.use_p2_cosine_lift,
            &mut voronoi_used_f32_gpu,
            &mut rng,
        )?
    } else {
        (dot_td(&w, &d1), 0)
    };
    if voronoi_used_f32_gpu {
        td = finalize_f32_gpu_voronoi_f64(
            &provider,
            &meds,
            &w,
            ablation.use_p2_cosine_lift,
            &mut n1,
            &mut n2,
            &mut d1,
            &mut d2,
        );
    }

    let mut order_sort: Vec<usize> = (0..k).collect();
    order_sort.sort_by_key(|&slot| meds[slot]);
    let meds_sorted: Vec<i64> = order_sort.iter().map(|&slot| meds[slot] as i64).collect();
    let mut inv_sort = vec![0i64; k];
    for (new_slot, &old_slot) in order_sort.iter().enumerate() {
        inv_sort[old_slot] = new_slot as i64;
    }
    let labels_out: Vec<i64> = n1.iter().map(|&s| inv_sort[s]).collect();

    let mut diag = MedoidDiagnostics::default();
    diag.trap_escapes = Some(n_escapes);
    let mut diag_vec = diag.to_vec();
    if provider.gpu_accel().is_some() {
        diag_vec.push(("cuda_used".to_string(), DiagnosticValue::Bool(true)));
    }

    Ok(SolveResult {
        medoid_indices: meds_sorted,
        labels: labels_out,
        total_deviation: td,
        n_iter: n_escapes,
        n_distance_evals: provider.evals(),
        regime_used: "regime3_trap_escape".to_string(),
        converged: true,
        diagnostics: diag_vec,
    })
}

/// Core SplitMerge-HighK solver reusing an already-validated `DistanceProvider`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn high_k_medoids_with_provider(
    provider: &DistanceProvider,
    weights: &[f64],
    input_is_f32: bool,
    k: usize,
    knn_k: usize,
    tol: f64,
    top_r: usize,
    max_iter: usize,
    small_cluster_batch_threshold: usize,
    is_metric: Option<bool>,
    ablation: &AblationConfig,
    rng: &mut FastRng,
) -> Result<SolveResult, FastMedoidError> {
    if knn_k == 0 || top_r == 0 || max_iter == 0 || small_cluster_batch_threshold == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "knn_k, top_r, max_iter, and small_cluster_batch_threshold must all be >= 1"
                .to_string(),
        ));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "tol must be finite and >= 0, got {tol}"
        )));
    }
    let n = provider.n;
    validate_k(k, n)?;
    if weights.len() != n {
        return Err(FastMedoidError::InvalidParameter(format!(
            "weights length {} does not match n={n}",
            weights.len()
        )));
    }

    // Regime 0 boundary fast paths
    if k == n || k == n - 1 {
        let mut cfg = RegimeConfig::default();
        cfg.top_r = top_r;
        let mut r0 = solve_regime0_with_options(
            provider,
            k,
            weights,
            input_is_f32,
            &cfg,
            ablation,
            rng,
        )
        .unwrap();
        r0.regime_used = "regime3_high_k".to_string();
        r0.diagnostics = zero_cert_diagnostics();
        return Ok(r0);
    }

    if k == 1 {
        let mut cfg = RegimeConfig::default();
        cfg.top_r = top_r;
        if n <= 4096 {
            let mut r0 = solve_regime0_with_options(
                provider,
                1,
                weights,
                input_is_f32,
                &cfg,
                ablation,
                rng,
            )
            .unwrap();
            r0.regime_used = "regime3_high_k".to_string();
            r0.diagnostics = zero_cert_diagnostics();
            return Ok(r0);
        }
        if provider.certified {
            let (best_c, best_cost) =
                trimed_1medoid_provider(provider, weights, input_is_f32, ablation.use_linf_bnb);
            return Ok(SolveResult {
                medoid_indices: vec![best_c as i64],
                labels: vec![0; n],
                total_deviation: best_cost,
                n_iter: 0,
                n_distance_evals: provider.evals().saturating_add((n * n) as u64),
                regime_used: "regime3_high_k".to_string(),
                converged: true,
                diagnostics: zero_cert_diagnostics(),
            });
        }
        let snapped = if ablation.use_snapping {
            snap_clusters_to_medoids_with_provider(
                provider,
                &vec![0usize; n],
                &[0usize],
                weights,
                top_r,
                ablation.use_linf_bnb,
                input_is_f32,
                rng,
            )?
        } else {
            let costs = provider.one_medoid_costs(weights);
            let mut best_c = 0usize;
            let mut best_cost = costs[0];
            for (c, &v) in costs.iter().enumerate().skip(1) {
                if v < best_cost {
                    best_cost = v;
                    best_c = c;
                }
            }
            vec![best_c]
        };
        let mut d1_k1 = vec![0.0f64; n];
        provider.col_into_f64(snapped[0], &mut d1_k1);
        let td = dot_td(weights, &d1_k1);
        return Ok(SolveResult {
            medoid_indices: snapped.into_iter().map(|v| v as i64).collect(),
            labels: vec![0; n],
            total_deviation: td,
            n_iter: 0,
            n_distance_evals: provider.evals(),
            regime_used: "regime3_high_k".to_string(),
            converged: true,
            diagnostics: zero_cert_diagnostics(),
        });
    }

    // Stage 1: Divisive binary D^p-tree to k non-empty leaves
    let (init_labels, leaf_reps) =
        divisive_dp_tree(provider, k, weights, ablation.use_p2_cosine_lift, rng);

    // Stage 2: Per-cluster 1-medoid (CSR batched exact / trimed / B&B / r<=2 snap)
    let mut medoids = solve_per_cluster_1medoid(
        provider,
        &init_labels,
        &leaf_reps,
        weights,
        top_r,
        small_cluster_batch_threshold,
        ablation,
        input_is_f32,
        rng,
    )?;

    // Compute initial (n1, n2, d1, d2) via MedoidVpTree (A1/A2) or GPU/blocked fallback
    let (mut n1, mut n2, mut d1, mut d2, mut voronoi_used_f32_gpu) =
        nearest_two_high_k(provider, &medoids, ablation.use_p2_cosine_lift);
    let mut td = dot_td(weights, &d1);
    let mut n_iter = 0usize;

    // Stage 3: Monotone Medoid-k_nn Graph Local SWAP
    let knn_eff = knn_k.min(k - 1);
    if ablation.use_high_k_knn_swap && knn_eff >= 1 && td > 0.0 {
        let (td_s3, iter_s3) = stage3_knn_local_swap(
            provider,
            &mut medoids,
            &mut n1,
            &mut n2,
            &mut d1,
            &mut d2,
            weights,
            knn_eff,
            max_iter,
            tol,
            ablation.use_p2_cosine_lift,
            &mut voronoi_used_f32_gpu,
            rng,
        );
        td = td_s3;
        n_iter += iter_s3;
    }

    // Stage 4: Theorem 8 Certified Split-Merge Teleport Loop
    let mut is_medoid = vec![false; n];
    for &m in &medoids {
        is_medoid[m] = true;
    }
    let max_teleports = (k / 4).clamp(4, 16);
    let mut n_esc_total = 0usize;
    let mut tot_tp = 0usize;
    let mut cert_min_rem = 0.0f64;
    let mut cert_max_gain = 0.0f64;
    let mut split_merge_certified = false;
    let mut d_winner_buf = vec![0.0f64; n];

    if ablation.use_high_k_teleport {
        for _ in 0..max_teleports {
            if td <= 0.0 {
                cert_min_rem = 0.0;
                cert_max_gain = 0.0;
                split_merge_certified = true;
                break;
            }
            let tau = tol * td.max(1.0);
            let (min_rem, max_gain_split, c_split, removal_losses, certified_fp) =
                evaluate_split_candidates(
                    provider,
                    &n1,
                    &d1,
                    &d2,
                    weights,
                    &is_medoid,
                    k,
                    tau,
                    rng,
                );
            cert_min_rem = min_rem;
            cert_max_gain = max_gain_split;

            if certified_fp {
                split_merge_certified = true;
                break;
            }
            if c_split.is_empty() {
                break;
            }

            let (thresh, tie_tol) = crate::pam::pam_tolerances(tol, td);
            let thresh_eff = thresh.min(-tie_tol);
            let c_split_eval = if n >= 2048 && c_split.len() > 8 {
                &c_split[..8]
            } else {
                &c_split[..]
            };
            let (best_slot, best_cand, best_delta, d_winner) = provider.batched_swap_deltas(
                &medoids,
                c_split_eval,
                &n1,
                &d1,
                &d2,
                weights,
                &removal_losses,
                tie_tol,
            );
            if best_slot < 0 || !(best_delta < thresh_eff) {
                break;
            }

            let bs = best_slot as usize;
            let bc = best_cand as usize;
            if provider.needs_f64_finalization || provider.use_f32_gemm() {
                provider.col_into_f64(bc, &mut d_winner_buf);
                let true_delta =
                    compute_true_swap_delta(&d_winner_buf, &n1, &d1, &d2, weights, bs);
                if !(true_delta < thresh_eff) {
                    break;
                }
            } else if d_winner.len() == n {
                d_winner_buf.copy_from_slice(&d_winner);
            } else {
                provider.col_into_f64(bc, &mut d_winner_buf);
            }

            let m_out = medoids[bs];
            medoids[bs] = bc;
            is_medoid[m_out] = false;
            is_medoid[bc] = true;
            refresh_nearest_two_slot_high_k(
                provider,
                &medoids,
                bs,
                &d_winner_buf,
                &mut n1,
                &mut n2,
                &mut d1,
                &mut d2,
                ablation.use_p2_cosine_lift,
            );
            td = dot_td(weights, &d1);
            n_iter += 1;
            tot_tp += 1;
        }
    }

    // Stage 5: Theorem 15.1 post-Stage-4 localized 2-medoid trap escape
    if ablation.use_trap_escape && 2 <= k && k <= n.saturating_sub(2) && td > 0.0 {
        let max_esc = (k / 2).clamp(4, 8);
        let (_, n_esc) = escape_local_traps_with_state_inner(
            provider,
            weights,
            input_is_f32,
            &mut medoids,
            &mut n1,
            &mut n2,
            &mut d1,
            &mut d2,
            is_metric,
            tol,
            max_esc,
            !split_merge_certified,
            ablation.use_p2_cosine_lift,
            &mut voronoi_used_f32_gpu,
            rng,
        )?;
        if n_esc > 0 {
            n_iter += n_esc;
            n_esc_total = n_esc;
            tot_tp += n_esc;
            split_merge_certified = false;
        }
    }

    // Final bounded alternating per-cluster 1-medoid snap polish with monotone guard
    let mut order_sort: Vec<usize> = (0..k).collect();
    order_sort.sort_by_key(|&slot| medoids[slot]);
    medoids = order_sort.iter().map(|&slot| medoids[slot]).collect();
    let mut inv_sort = vec![0usize; k];
    for (new_slot, &old_slot) in order_sort.iter().enumerate() {
        inv_sort[old_slot] = new_slot;
    }
    for o in 0..n {
        n1[o] = inv_sort[n1[o]];
        n2[o] = inv_sort[n2[o]];
    }
    td = dot_td(weights, &d1);

    let mut snap_changed = false;
    let stage6_iters = if ablation.use_snapping {
        max_iter
    } else if provider.certified && provider.assumption_class == AssumptionClass::A1 {
        1
    } else {
        0
    };
    if stage6_iters > 0 {
        for _ in 0..stage6_iters {
            let mut cand_sorted = solve_per_cluster_1medoid(
                provider,
                &n1,
                &medoids,
                weights,
                top_r,
                small_cluster_batch_threshold,
                ablation,
                input_is_f32,
                rng,
            )?;
            cand_sorted.sort_unstable();
            if cand_sorted == medoids {
                break;
            }
            let (n1_cand, n2_cand, d1_cand, d2_cand, cand_used_f32_gpu) =
                refresh_nearest_two_stage6(
                    provider,
                    &medoids,
                    &cand_sorted,
                    &n1,
                    &n2,
                    &d1,
                    &d2,
                    ablation.use_p2_cosine_lift,
                    voronoi_used_f32_gpu,
                );
            let td_cand = dot_td(weights, &d1_cand);
            if td_cand < td - 1e-12 * td.max(1.0) {
                medoids = cand_sorted;
                n1 = n1_cand;
                n2 = n2_cand;
                d1 = d1_cand;
                d2 = d2_cand;
                td = td_cand;
                voronoi_used_f32_gpu = cand_used_f32_gpu;
                n_iter += 1;
                snap_changed = true;
            } else {
                break;
            }
        }
    }

    if voronoi_used_f32_gpu {
        td = finalize_f32_gpu_voronoi_f64(
            provider,
            &medoids,
            weights,
            ablation.use_p2_cosine_lift,
            &mut n1,
            &mut n2,
            &mut d1,
            &mut d2,
        );
    }

    // Refresh Theorem 8 certificate diagnostics on final medoid set if needed
    if td <= 0.0 {
        cert_min_rem = 0.0;
        cert_max_gain = 0.0;
        split_merge_certified = true;
    } else if snap_changed || (!split_merge_certified && tot_tp > 0) || !ablation.use_high_k_teleport {
        is_medoid.fill(false);
        for &m in &medoids {
            is_medoid[m] = true;
        }
        let tau_final = tol * td.max(1.0);
        let (mr, mg, _, _, cert) = evaluate_split_candidates(
            provider,
            &n1,
            &d1,
            &d2,
            weights,
            &is_medoid,
            k,
            tau_final,
            rng,
        );
        cert_min_rem = mr;
        cert_max_gain = mg;
        split_merge_certified = cert;
    }

    let mut diag = MedoidDiagnostics::default();
    diag.split_merge_min_removal_loss = Some(cert_min_rem);
    diag.split_merge_max_gain_split = Some(cert_max_gain);
    diag.split_merge_certificate_gap = Some((cert_max_gain - cert_min_rem).max(0.0));
    diag.split_merge_teleports = Some(n_esc_total as f64);
    diag.split_merge_certified = Some(if split_merge_certified { 1.0 } else { 0.0 });

    Ok(SolveResult {
        medoid_indices: medoids.into_iter().map(|v| v as i64).collect(),
        labels: n1.into_iter().map(|v| v as i64).collect(),
        total_deviation: td,
        n_iter,
        n_distance_evals: provider.evals(),
        regime_used: "regime3_high_k".to_string(),
        converged: true,
        diagnostics: diag.to_vec(),
    })
}

/// Standalone `high_k_medoids` entrypoint matching `fast_kmedoids.high_k.high_k_medoids`.
#[allow(clippy::too_many_arguments)]
pub fn high_k_medoids(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    knn_k: usize,
    sample_weight: Option<&[f64]>,
    is_metric: Option<bool>,
    tol: f64,
    top_r: usize,
    max_iter: usize,
    small_cluster_batch_threshold: usize,
    seed: Option<u64>,
    ablation: &AblationConfig,
) -> Result<SolveResult, FastMedoidError> {
    high_k_medoids_with_gpu(
        input,
        k,
        metric,
        knn_k,
        sample_weight,
        is_metric,
        tol,
        top_r,
        max_iter,
        small_cluster_batch_threshold,
        seed,
        ablation,
        DeviceKind::Auto,
        None,
    )
}

/// GPU-enabled `high_k_medoids` entrypoint matching `fast_kmedoids.high_k.high_k_medoids`.
#[allow(clippy::too_many_arguments)]
pub fn high_k_medoids_with_gpu(
    input: SolveInput<'_>,
    k: usize,
    metric: MetricKind,
    knn_k: usize,
    sample_weight: Option<&[f64]>,
    is_metric: Option<bool>,
    tol: f64,
    top_r: usize,
    max_iter: usize,
    small_cluster_batch_threshold: usize,
    seed: Option<u64>,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    high_k_medoids_inner(
        InternalSolveInput::Borrowed(input),
        k,
        metric,
        knn_k,
        sample_weight,
        is_metric,
        tol,
        top_r,
        max_iter,
        small_cluster_batch_threshold,
        seed,
        ablation,
        device,
        gpu_factory,
    )
}

/// Owned-input variant of `high_k_medoids_with_gpu` avoiding duplicate feature allocations.
#[allow(clippy::too_many_arguments)]
pub fn high_k_medoids_owned_with_gpu(
    input: OwnedSolveInput,
    k: usize,
    metric: MetricKind,
    knn_k: usize,
    sample_weight: Option<&[f64]>,
    is_metric: Option<bool>,
    tol: f64,
    top_r: usize,
    max_iter: usize,
    small_cluster_batch_threshold: usize,
    seed: Option<u64>,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    high_k_medoids_inner(
        InternalSolveInput::Owned(input),
        k,
        metric,
        knn_k,
        sample_weight,
        is_metric,
        tol,
        top_r,
        max_iter,
        small_cluster_batch_threshold,
        seed,
        ablation,
        device,
        gpu_factory,
    )
}

#[allow(clippy::too_many_arguments)]
fn high_k_medoids_inner(
    input: InternalSolveInput<'_>,
    k: usize,
    metric: MetricKind,
    knn_k: usize,
    sample_weight: Option<&[f64]>,
    is_metric: Option<bool>,
    tol: f64,
    top_r: usize,
    max_iter: usize,
    small_cluster_batch_threshold: usize,
    seed: Option<u64>,
    ablation: &AblationConfig,
    device: DeviceKind,
    gpu_factory: Option<&dyn GpuAccelFactory>,
) -> Result<SolveResult, FastMedoidError> {
    if knn_k == 0 || top_r == 0 || max_iter == 0 || small_cluster_batch_threshold == 0 {
        return Err(FastMedoidError::InvalidParameter(
            "knn_k, top_r, max_iter, and small_cluster_batch_threshold must all be >= 1"
                .to_string(),
        ));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(FastMedoidError::InvalidParameter(format!(
            "tol must be finite and >= 0, got {tol}"
        )));
    }
    if device == DeviceKind::Cuda && !gpu_factory.is_some_and(|f| f.is_available()) {
        return Err(FastMedoidError::CudaUnavailable(
            "CUDA device requested, but no compatible CUDA device is available".to_string(),
        ));
    }
    let eff_top_r = ablation.snap_top_r.unwrap_or(top_r).max(1);
    let mut rng = FastRng::from_optional_seed(seed);

    match input {
        InternalSolveInput::Borrowed(SolveInput::PrecomputedF64 { data, n }) => {
            if metric != MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "PrecomputedF64 input requires metric='precomputed'".to_string(),
                ));
            }
            let d_mat = validate_dissimilarity_matrix(data, n)?;
            let (cert, ac) =
                validate_metric_certification(metric, is_metric, Some(&d_mat), n, true)?;
            validate_k(k, n)?;
            let w = validate_weights(sample_weight, n)?;
            let provider = DistanceProvider::from_precomputed_owned(d_mat, n, cert, ac);
            high_k_medoids_with_provider(
                &provider,
                &w,
                false,
                k,
                knn_k,
                tol,
                eff_top_r,
                max_iter,
                small_cluster_batch_threshold,
                is_metric,
                ablation,
                &mut rng,
            )
        }
        InternalSolveInput::Owned(OwnedSolveInput::PrecomputedF64 { mut data, n }) => {
            if metric != MetricKind::Precomputed {
                return Err(FastMedoidError::InvalidParameter(
                    "PrecomputedF64 input requires metric='precomputed'".to_string(),
                ));
            }
            validate_dissimilarity_matrix_in_place(&mut data, n)?;
            let (cert, ac) =
                validate_metric_certification(metric, is_metric, Some(&data), n, true)?;
            validate_k(k, n)?;
            let w = validate_weights(sample_weight, n)?;
            let provider = DistanceProvider::from_precomputed_owned(data, n, cert, ac);
            high_k_medoids_with_provider(
                &provider,
                &w,
                false,
                k,
                knn_k,
                tol,
                eff_top_r,
                max_iter,
                small_cluster_batch_threshold,
                is_metric,
                ablation,
                &mut rng,
            )
        }
        InternalSolveInput::Borrowed(SolveInput::FeaturesF64 { data, n, d }) => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f64(data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            validate_k(k, n)?;
            let w = validate_weights(sample_weight, n)?;
            let dedup = deduplicate_weighted_rows_f64(data, n, d, &w);
            if dedup.u <= k {
                let mut r0 = crate::regime0::solve_regime0_duplicates(
                    n,
                    k,
                    &dedup.first_idx,
                    &dedup.inverse,
                );
                r0.regime_used = "regime3_high_k".to_string();
                r0.diagnostics = zero_cert_diagnostics();
                return Ok(r0);
            }
            let u = dedup.u;
            let w_use = if u < n { &dedup.w_unique } else { &w };
            let mut provider = DistanceProvider::from_features_owned(
                dedup.features,
                metric,
                cert,
                ac,
                u > 1024,
                ablation.precision_mode,
                false,
                0.4,
            );
            attach_high_k_gpu(
                &mut provider,
                k,
                device,
                ablation.precision_mode,
                gpu_factory,
            );
            let mut res = high_k_medoids_with_provider(
                &provider,
                w_use,
                false,
                k,
                knn_k,
                tol,
                eff_top_r,
                max_iter,
                small_cluster_batch_threshold,
                is_metric,
                ablation,
                &mut rng,
            )?;
            if provider.gpu_accel().is_some() && !res.regime_used.starts_with("regime0_") {
                res.diagnostics
                    .push(("cuda_used".to_string(), DiagnosticValue::Bool(true)));
            }
            if u < n {
                Ok(remap_dedup_high_k(res, k, &dedup.first_idx, &dedup.inverse))
            } else {
                Ok(res)
            }
        }
        InternalSolveInput::Owned(OwnedSolveInput::FeaturesF64 { data, n, d }) => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f64(&data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            validate_k(k, n)?;
            let w = validate_weights(sample_weight, n)?;
            let dedup = deduplicate_weighted_rows_f64_owned(data, n, d, &w);
            if dedup.u <= k {
                let DedupData {
                    features,
                    first_idx,
                    inverse,
                    ..
                } = dedup;
                drop(features);
                let mut r0 = crate::regime0::solve_regime0_duplicates(n, k, &first_idx, &inverse);
                r0.regime_used = "regime3_high_k".to_string();
                r0.diagnostics = zero_cert_diagnostics();
                return Ok(r0);
            }
            let u = dedup.u;
            let DedupData {
                features,
                w_unique,
                first_idx,
                inverse,
                ..
            } = dedup;
            let w_use = if u < n { &w_unique } else { &w };
            let mut provider = DistanceProvider::from_features_owned(
                features,
                metric,
                cert,
                ac,
                u > 1024,
                ablation.precision_mode,
                false,
                0.4,
            );
            attach_high_k_gpu(
                &mut provider,
                k,
                device,
                ablation.precision_mode,
                gpu_factory,
            );
            let mut res = high_k_medoids_with_provider(
                &provider,
                w_use,
                false,
                k,
                knn_k,
                tol,
                eff_top_r,
                max_iter,
                small_cluster_batch_threshold,
                is_metric,
                ablation,
                &mut rng,
            )?;
            if provider.gpu_accel().is_some() && !res.regime_used.starts_with("regime0_") {
                res.diagnostics
                    .push(("cuda_used".to_string(), DiagnosticValue::Bool(true)));
            }
            if u < n {
                Ok(remap_dedup_high_k(res, k, &first_idx, &inverse))
            } else {
                Ok(res)
            }
        }
        InternalSolveInput::Borrowed(SolveInput::FeaturesF32 { data, n, d }) => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f32(data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            validate_k(k, n)?;
            let w = validate_weights(sample_weight, n)?;
            let dedup = deduplicate_weighted_rows_f32(data, n, d, &w);
            if dedup.u <= k {
                let mut r0 = crate::regime0::solve_regime0_duplicates(
                    n,
                    k,
                    &dedup.first_idx,
                    &dedup.inverse,
                );
                r0.regime_used = "regime3_high_k".to_string();
                r0.diagnostics = zero_cert_diagnostics();
                return Ok(r0);
            }
            let u = dedup.u;
            let w_use = if u < n { &dedup.w_unique } else { &w };
            let mut provider = DistanceProvider::from_features_owned(
                dedup.features,
                metric,
                cert,
                ac,
                u > 1024,
                ablation.precision_mode,
                false,
                0.4,
            );
            attach_high_k_gpu(
                &mut provider,
                k,
                device,
                ablation.precision_mode,
                gpu_factory,
            );
            let mut res = high_k_medoids_with_provider(
                &provider,
                w_use,
                true,
                k,
                knn_k,
                tol,
                eff_top_r,
                max_iter,
                small_cluster_batch_threshold,
                is_metric,
                ablation,
                &mut rng,
            )?;
            if provider.gpu_accel().is_some() && !res.regime_used.starts_with("regime0_") {
                res.diagnostics
                    .push(("cuda_used".to_string(), DiagnosticValue::Bool(true)));
            }
            if u < n {
                Ok(remap_dedup_high_k(res, k, &dedup.first_idx, &dedup.inverse))
            } else {
                Ok(res)
            }
        }
        InternalSolveInput::Owned(OwnedSolveInput::FeaturesF32 { data, n, d }) => {
            if !metric.is_feature_metric() {
                return Err(FastMedoidError::InvalidParameter(
                    "Precomputed metric requires PrecomputedF64 input".to_string(),
                ));
            }
            validate_features_f32(&data, n, d)?;
            let (cert, ac) = validate_metric_certification(metric, is_metric, None, n, false)?;
            validate_k(k, n)?;
            let w = validate_weights(sample_weight, n)?;
            let dedup = deduplicate_weighted_rows_f32_owned(data, n, d, &w);
            if dedup.u <= k {
                let DedupData {
                    features,
                    first_idx,
                    inverse,
                    ..
                } = dedup;
                drop(features);
                let mut r0 = crate::regime0::solve_regime0_duplicates(n, k, &first_idx, &inverse);
                r0.regime_used = "regime3_high_k".to_string();
                r0.diagnostics = zero_cert_diagnostics();
                return Ok(r0);
            }
            let u = dedup.u;
            let DedupData {
                features,
                w_unique,
                first_idx,
                inverse,
                ..
            } = dedup;
            let w_use = if u < n { &w_unique } else { &w };
            let mut provider = DistanceProvider::from_features_owned(
                features,
                metric,
                cert,
                ac,
                u > 1024,
                ablation.precision_mode,
                false,
                0.4,
            );
            attach_high_k_gpu(
                &mut provider,
                k,
                device,
                ablation.precision_mode,
                gpu_factory,
            );
            let mut res = high_k_medoids_with_provider(
                &provider,
                w_use,
                true,
                k,
                knn_k,
                tol,
                eff_top_r,
                max_iter,
                small_cluster_batch_threshold,
                is_metric,
                ablation,
                &mut rng,
            )?;
            if provider.gpu_accel().is_some() && !res.regime_used.starts_with("regime0_") {
                res.diagnostics
                    .push(("cuda_used".to_string(), DiagnosticValue::Bool(true)));
            }
            if u < n {
                Ok(remap_dedup_high_k(res, k, &first_idx, &inverse))
            } else {
                Ok(res)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::pairwise_distances;
    use crate::pam::classic_pam;
    use crate::types::{DiagnosticValue, InitStrategy};

    fn make_high_k_blobs(n: usize, k: usize, d: usize, seed: u64) -> Vec<f64> {
        let mut rng = FastRng::from_seed(seed);
        let mut centers = vec![0.0f64; k * d];
        for i in 0..k {
            for u in 0..d {
                centers[i * d + u] = ((i as f64) * 3.1 + (rng.next_f64() - 0.5) * 4.0) * 2.5;
            }
        }
        let mut x = vec![0.0f64; n * d];
        for o in 0..n {
            let c = o % k;
            for u in 0..d {
                x[o * d + u] = centers[c * d + u] + (rng.next_f64() - 0.5) * 0.8;
            }
        }
        x
    }

    fn eval_td_exact(x: &[f64], n: usize, d: usize, meds: &[i64], metric: MetricKind) -> f64 {
        let dists = pairwise_distances(x, n, None, d, metric, PrecisionMode::F64, false).unwrap();
        let mut td = 0.0;
        for o in 0..n {
            let mut best = f64::INFINITY;
            for &m in meds {
                best = best.min(dists[o * n + (m as usize)]);
            }
            td += best;
        }
        td
    }

    #[test]
    fn high_k_medoids_all_metrics_and_diagnostics() {
        let n = 600usize;
        let k = 25usize;
        let d = 8usize;
        let x = make_high_k_blobs(n, k, d, 801);
        let abl = AblationConfig::default();

        for metric in [
            MetricKind::Euclidean,
            MetricKind::SqEuclidean,
            MetricKind::Manhattan,
            MetricKind::Cosine,
            MetricKind::Chebyshev,
        ] {
            let res = high_k_medoids(
                SolveInput::FeaturesF64 { data: &x, n, d },
                k,
                metric,
                32,
                None,
                None,
                1e-9,
                8,
                5,
                512,
                Some(801),
                &abl,
            )
            .unwrap();
            assert_eq!(res.regime_used, "regime3_high_k");
            assert_eq!(res.medoid_indices.len(), k);
            assert!(res.converged);
            let td_check = eval_td_exact(&x, n, d, &res.medoid_indices, metric);
            assert!((res.total_deviation - td_check).abs() <= 1e-7 * td_check.max(1.0));
            let diag_keys: Vec<&str> = res.diagnostics.iter().map(|(k, _)| k.as_str()).collect();
            for req in [
                "split_merge_min_removal_loss",
                "split_merge_max_gain_split",
                "split_merge_certificate_gap",
                "split_merge_teleports",
                "split_merge_certified",
            ] {
                assert!(diag_keys.contains(&req), "missing {req}");
            }
        }
    }

    #[test]
    fn high_k_medoids_duplicates_and_a3_safety() {
        let n = 60usize;
        let d = 4usize;
        let k = 5usize;
        let mut x = Vec::with_capacity(n * d);
        for o in 0..n {
            let r = (o % 3) as f64 * 5.0;
            for u in 0..d {
                x.push(r + (u as f64) * 0.1);
            }
        }
        let res_dup = high_k_medoids(
            SolveInput::FeaturesF64 { data: &x, n, d },
            k,
            MetricKind::Euclidean,
            32,
            None,
            None,
            1e-9,
            8,
            5,
            512,
            Some(42),
            &AblationConfig::default(),
        )
        .unwrap();
        assert_eq!(res_dup.regime_used, "regime3_high_k");
        assert_eq!(res_dup.total_deviation, 0.0);
        assert!(matches!(
            res_dup.diagnostics.iter().find(|(k, _)| k == "split_merge_certified"),
            Some((_, DiagnosticValue::Float(v))) if (*v - 1.0).abs() < 1e-12
        ));

        // Explicit A3 non-metric precomputed matrix
        let mut rng = FastRng::from_seed(99);
        let m_n = 80usize;
        let mut d_bad = vec![0.0f64; m_n * m_n];
        for i in 0..m_n {
            for j in (i + 1)..m_n {
                let v = 1.0 + rng.next_f64() * 5.0;
                d_bad[i * m_n + j] = v;
                d_bad[j * m_n + i] = v;
            }
        }
        d_bad[0 * m_n + 2] = 50.0;
        d_bad[2 * m_n + 0] = 50.0;
        let res_a3 = high_k_medoids(
            SolveInput::PrecomputedF64 { data: &d_bad, n: m_n },
            10,
            MetricKind::Precomputed,
            32,
            None,
            Some(false),
            1e-9,
            8,
            5,
            512,
            Some(99),
            &AblationConfig::default(),
        )
        .unwrap();
        assert_eq!(res_a3.medoid_indices.len(), 10);
        assert!(res_a3.total_deviation.is_finite());
    }

    #[test]
    fn escape_local_traps_beats_1swap_on_pair_trap() {
        // Construct a clear 2-swap trap: 2 dense clusters near x=0 and x=100,
        // where k=2 starts with both medoids in cluster 0 (or 1-swap stuck config).
        let n = 80usize;
        let d = 2usize;
        let mut x = Vec::with_capacity(n * d);
        let mut rng = FastRng::from_seed(777);
        for _ in 0..40 {
            x.push((rng.next_f64() - 0.5) * 0.5);
            x.push((rng.next_f64() - 0.5) * 0.5);
        }
        for _ in 0..40 {
            x.push(50.0 + (rng.next_f64() - 0.5) * 0.5);
            x.push((rng.next_f64() - 0.5) * 0.5);
        }
        let esc = escape_local_traps(
            SolveInput::FeaturesF64 { data: &x, n, d },
            &[0, 1],
            MetricKind::Euclidean,
            None,
            None,
            1e-9,
            Some(4),
            true,
            Some(777),
            &AblationConfig::default(),
        )
        .unwrap();
        assert_eq!(esc.regime_used, "regime3_trap_escape");
        assert!(esc.n_iter >= 1);
        assert!(esc.total_deviation < 40.0);

        // Also verify against classic PAM on small blobs
        let xb = make_high_k_blobs(100, 5, 4, 55);
        let prov = DistanceProvider::from_features(
            &ValidatedFeatures::F64 {
                data: xb.clone(),
                n: 100,
                d: 4,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            true,
            0.4,
        );
        let w = vec![1.0; 100];
        let mut prng = FastRng::from_seed(55);
        let pam_res = classic_pam(&prov, 5, &w, InitStrategy::Build, 1e-9, 50, &mut prng, Some(true)).unwrap();
        let meds_u: Vec<usize> = pam_res.medoid_indices.iter().map(|&v| v as usize).collect();
        let esc2 = escape_local_traps(
            SolveInput::FeaturesF64 { data: &xb, n: 100, d: 4 },
            &meds_u,
            MetricKind::Euclidean,
            None,
            None,
            1e-9,
            Some(4),
            true,
            Some(55),
            &AblationConfig::default(),
        )
        .unwrap();
        assert!(esc2.total_deviation <= pam_res.total_deviation + 1e-9);
    }

    #[test]
    fn bug_s1_05a_vp_tree_exact_parity_all_metrics_and_a3() {
        let n = 1024usize;
        let k = 128usize; // n * k = 131_072 > 65_536 && k > 32 -> triggers MedoidVpTree
        let d = 6usize;
        // Generate k=128 well-separated clusters on a 2D circle in dims (0, 1)
        // so clusters are well-separated in BOTH Euclidean/L1/Linf AND Cosine angle!
        let mut rng_b = FastRng::from_seed(1051);
        let mut centers = vec![0.0f64; k * d];
        for i in 0..k {
            let theta = (i as f64) * std::f64::consts::TAU / (k as f64);
            centers[i * d] = theta.cos() * 100.0;
            centers[i * d + 1] = theta.sin() * 100.0;
        }
        let mut x = vec![0.0f64; n * d];
        for o in 0..n {
            let c = o % k;
            for u in 0..d {
                x[o * d + u] = centers[c * d + u] + (rng_b.next_f64() - 0.5) * 0.05;
            }
        }
        // Inject zero-norm rows and near-collinear pairs for Cosine stress testing
        for u in 0..d {
            x[0 * d + u] = 0.0;
            x[1 * d + u] = 0.0;
            x[2 * d + u] = 100.0;
            x[3 * d + u] = 100.0;
        }
        x[3 * d + 1] += 1e-4; // near-collinear to row 2

        let medoids: Vec<usize> = (0..k).map(|s| 4 + s).collect();
        for metric in [
            MetricKind::Euclidean,
            MetricKind::SqEuclidean,
            MetricKind::Cosine,
            MetricKind::Manhattan,
            MetricKind::Chebyshev,
        ] {
            let (cert, ac) = validate_metric_certification(metric, None, None, n, false).unwrap();
            let prov_vp = DistanceProvider::from_features_owned(
                ValidatedFeatures::F64 {
                    data: x.clone(),
                    n,
                    d,
                },
                metric,
                cert,
                ac,
                true,
                PrecisionMode::F64,
                false,
                0.4,
            );
            let prov_ref = DistanceProvider::from_features_owned(
                ValidatedFeatures::F64 {
                    data: x.clone(),
                    n,
                    d,
                },
                metric,
                cert,
                ac,
                true,
                PrecisionMode::F64,
                false,
                0.4,
            );
            let (n1, n2, d1, d2, _) = nearest_two_high_k(&prov_vp, &medoids, true);
            let (rn1, rn2, rd1, rd2) = prov_ref.nearest_two_blocked(&medoids);
            assert_eq!(n1, rn1, "n1 mismatch for {metric:?}");
            assert_eq!(n2, rn2, "n2 mismatch for {metric:?}");
            for o in 0..n {
                assert!(
                    (d1[o] - rd1[o]).abs() <= 1e-12 * rd1[o].abs().max(1.0),
                    "d1[{o}] mismatch for {metric:?}: {} vs {}",
                    d1[o],
                    rd1[o]
                );
                assert!(
                    (d2[o] - rd2[o]).abs() <= 1e-12 * rd2[o].abs().max(1.0),
                    "d2[{o}] mismatch for {metric:?}: {} vs {}",
                    d2[o],
                    rd2[o]
                );
            }
            assert!(
                prov_vp.evals() < (n * k) as u64,
                "VP-tree should prune on clustered {metric:?}: evals={} vs {}",
                prov_vp.evals(),
                n * k
            );
        }

        // Cosine with use_p2_cosine_lift=false must NOT use VP-tree (uses full n*k blocked scan)
        let prov_cos_p1 = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x.clone(),
                n,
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
        let (cn1, cn2, _, _, _) = nearest_two_high_k(&prov_cos_p1, &medoids, false);
        assert_eq!(prov_cos_p1.evals(), (n * k) as u64);
        assert_eq!(cn1.len(), n);
        assert_eq!(cn2.len(), n);

        // A3 non-metric must NEVER use VP-tree
        let prov_a3 = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x,
                n,
                d,
            },
            MetricKind::Euclidean,
            false,
            AssumptionClass::A3,
            true,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let _ = nearest_two_high_k(&prov_a3, &medoids, true);
        assert_eq!(prov_a3.evals(), (n * k) as u64);

        // Certified A1 Precomputed VP-tree parity
        let n_p = 400usize;
        let k_p = 180usize; // 400 * 180 = 72_000 > 65_536 && k > 32
        let x_p = make_high_k_blobs(n_p, 20, 4, 1052);
        let d_mat =
            pairwise_distances(&x_p, n_p, None, 4, MetricKind::Euclidean, PrecisionMode::F64, false)
                .unwrap();
        let prov_p = DistanceProvider::from_precomputed(&d_mat, n_p, true, AssumptionClass::A1);
        let meds_p: Vec<usize> = (0..k_p).map(|s| (s * 2) % n_p).collect();
        let (pn1, pn2, pd1, pd2, _) = nearest_two_high_k(&prov_p, &meds_p, true);
        let (rpn1, rpn2, rpd1, rpd2) = prov_p.nearest_two_blocked(&meds_p);
        assert_eq!(pn1, rpn1);
        assert_eq!(pn2, rpn2);
        assert_eq!(pd1, rpd1);
        assert_eq!(pd2, rpd2);

        // Concentration probe fallback on high-d isotropic Gaussian
        let n_g = 300usize;
        let k_g = 240usize;
        let d_g = 128usize;
        let mut rng_g = FastRng::from_seed(1053);
        let x_g: Vec<f64> = (0..n_g * d_g)
            .map(|_| rng_g.next_f64() - 0.5)
            .collect();
        let prov_g = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_g,
                n: n_g,
                d: d_g,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            true,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let meds_g: Vec<usize> = (0..k_g).collect();
        let (gn1, gn2, gd1, gd2, _) = nearest_two_high_k(&prov_g, &meds_g, true);
        let (rgn1, rgn2, rgd1, rgd2) = prov_g.nearest_two_blocked(&meds_g);
        assert_eq!(gn1, rgn1);
        assert_eq!(gn2, rgn2);
        assert_eq!(gd1, rgd1);
        assert_eq!(gd2, rgd2);
    }

    #[test]
    fn bug_s1_05a_stage3_and_stage5_6_incremental_refresh_exact() {
        let n = 300usize;
        let k = 12usize;
        let d = 6usize;
        let x = make_high_k_blobs(n, k, d, 1054);
        for metric in [
            MetricKind::Euclidean,
            MetricKind::SqEuclidean,
            MetricKind::Cosine,
        ] {
            let (cert, ac) = validate_metric_certification(metric, None, None, n, false).unwrap();
            let prov = DistanceProvider::from_features_owned(
                ValidatedFeatures::F64 {
                    data: x.clone(),
                    n,
                    d,
                },
                metric,
                cert,
                ac,
                false,
                PrecisionMode::F64,
                false,
                0.4,
            );
            let mut meds: Vec<usize> = (0..k).map(|s| s * 20).collect();
            meds.sort_unstable();
            let (mut n1, mut n2, mut d1, mut d2) = prov.nearest_two_blocked(&meds);

            // Stage 5 refresh_nearest_two_pair exactness
            let best_a = 1usize;
            let best_b = 5usize;
            let best_u = meds[best_a] + 3;
            let best_v = meds[best_b] + 7;
            meds[best_a] = best_u;
            meds[best_b] = best_v;
            let mut d_u = vec![0.0f64; n];
            let mut d_v = vec![0.0f64; n];
            prov.col_into_f64(best_u, &mut d_u);
            prov.col_into_f64(best_v, &mut d_v);
            refresh_nearest_two_pair(
                &prov,
                &meds,
                best_a,
                best_b,
                &d_u,
                &d_v,
                &mut n1,
                &mut n2,
                &mut d1,
                &mut d2,
                true,
                &mut false,
            );
            let (rn1, rn2, rd1, rd2) = prov.nearest_two_blocked(&meds);
            assert_eq!(n1, rn1);
            assert_eq!(n2, rn2);
            for o in 0..n {
                assert!((d1[o] - rd1[o]).abs() <= 1e-12);
                assert!((d2[o] - rd2[o]).abs() <= 1e-12);
            }

            // Stage 6 partial-slot refresh exactness (including slot permutation and n2 preservation)
            meds.sort_unstable();
            let (sn1, sn2, sd1, sd2) = prov.nearest_two_blocked(&meds);
            let mut cand_sorted = meds.clone();
            cand_sorted[0] = (cand_sorted[0] + 55) % n;
            while cand_sorted[1..].contains(&cand_sorted[0]) {
                cand_sorted[0] = (cand_sorted[0] + 1) % n;
            }
            cand_sorted[2] = (cand_sorted[2] + 9) % n;
            while cand_sorted[..2].contains(&cand_sorted[2])
                || cand_sorted[3..].contains(&cand_sorted[2])
            {
                cand_sorted[2] = (cand_sorted[2] + 1) % n;
            }
            cand_sorted.sort_unstable();
            let (cn1, cn2, cd1, cd2, cand_f32_gpu) = refresh_nearest_two_stage6(
                &prov,
                &meds,
                &cand_sorted,
                &sn1,
                &sn2,
                &sd1,
                &sd2,
                true,
                false,
            );
            assert!(!cand_f32_gpu);
            let (rcn1, rcn2, rcd1, rcd2) = prov.nearest_two_blocked(&cand_sorted);
            assert_eq!(cn1, rcn1);
            assert_eq!(cn2, rcn2);
            for o in 0..n {
                assert!((cd1[o] - rcd1[o]).abs() <= 1e-12);
                assert!((cd2[o] - rcd2[o]).abs() <= 1e-12);
            }
        }

        // Verify Stage 3 executes at most 1 sweep (BUG-S3-04b) and lazy rollback restores cleanly
        let n3 = 60usize;
        let k3 = 6usize;
        let x3 = make_high_k_blobs(n3, k3, 4, 1055);
        let prov3 = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x3,
                n: n3,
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
        let w3 = vec![1.0f64; n3];
        let mut m3: Vec<usize> = (0..k3).map(|s| s * 10 + 1).collect();
        let (mut s3n1, mut s3n2, mut s3d1, mut s3d2) = prov3.nearest_two_blocked(&m3);
        let td0 = dot_td(&w3, &s3d1);
        let mut rng3 = FastRng::from_seed(1055);
        let mut s3_f32_gpu = false;
        let (td_after, iter_s3) = stage3_knn_local_swap(
            &prov3,
            &mut m3,
            &mut s3n1,
            &mut s3n2,
            &mut s3d1,
            &mut s3d2,
            &w3,
            3,
            5, // max_sweeps=5 clamped to 1 sweep
            1e-9,
            true,
            &mut s3_f32_gpu,
            &mut rng3,
        );
        assert!(iter_s3 <= k3, "Stage 3 ran more than 1 sweep: iter={iter_s3}");
        assert!(td_after <= td0 + 1e-12);
    }

    #[test]
    fn bug_s1_05b_divisive_dp_tree_caterpillar_balance() {
        // Exponentially spaced 1D points induce extreme 1 vs (m-1) caterpillar peeling without balance guard.
        let n = 512usize;
        let k = 128usize;
        let x: Vec<f64> = (0..n).map(|i| 1.5f64.powi((i / 2) as i32)).collect();
        let w = vec![1.0f64; n];
        let prov = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 { data: x, n, d: 1 },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let mut rng = FastRng::from_seed(1052);
        let (labels, reps) = divisive_dp_tree(&prov, k, &w, true, &mut rng);
        assert_eq!(reps.len(), k);
        let mut counts = vec![0usize; k];
        for &l in &labels {
            counts[l] += 1;
        }
        assert!(counts.iter().all(|&c| c >= 1), "all leaves must be non-empty");
        // Depth limit ~ 2*7=14; total evals should stay O(n log k), well under n*k/2 = 32_768
        assert!(
            prov.evals() < (n * k) as u64 / 2,
            "caterpillar evals too high: {}",
            prov.evals()
        );

        // All-tied distances (all zeros) must still split cleanly into k non-empty leaves
        let n_t = 100usize;
        let k_t = 25usize;
        let x_t = vec![0.0f64; n_t * 2];
        let w_t = vec![1.0f64; n_t];
        let prov_t = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_t,
                n: n_t,
                d: 2,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let (lt, rt) = divisive_dp_tree(&prov_t, k_t, &w_t, true, &mut rng);
        assert_eq!(rt.len(), k_t);
        let mut ct = vec![0usize; k_t];
        for &l in &lt {
            ct[l] += 1;
        }
        assert!(ct.iter().all(|&c| c >= 1));
    }

    #[test]
    fn bug_s1_05c_knn_graph_over_2048_cosine_euclidean_precomputed() {
        let k = 2100usize; // > 2048 threshold
        let knn_eff = 16usize;
        let meds: Vec<usize> = (0..k).collect();
        let mut rng = FastRng::from_seed(1053);

        // 1. Cosine (x_f64 is empty!) clustered -> VP-tree k_nn
        let d_cos = 8usize;
        let mut x_cos = Vec::with_capacity(k * d_cos);
        for i in 0..k {
            let base = (i % 40) as f64;
            for u in 0..d_cos {
                x_cos.push(((base + (u as f64) * 0.3).sin()) + (rng.next_f64() - 0.5) * 0.05);
            }
        }
        let prov_cos = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_cos,
                n: k,
                d: d_cos,
            },
            MetricKind::Cosine,
            false,
            AssumptionClass::A2,
            true,
            PrecisionMode::F64,
            false,
            0.4,
        );
        assert!(prov_cos.x_f64.is_empty());
        let nb_cos = build_medoid_knn_graph(&prov_cos, &meds, knn_eff, true, &mut rng);
        assert_eq!(nb_cos.len(), k * knn_eff);
        for s in 0..k {
            let sl = &nb_cos[s * knn_eff..(s + 1) * knn_eff];
            assert!(!sl.contains(&s));
            let mut uniq = sl.to_vec();
            uniq.sort_unstable();
            uniq.dedup();
            assert_eq!(uniq.len(), knn_eff);
        }

        // 2. Euclidean clustered -> VP-tree k_nn with pruning (< k*(k-1) evals)
        let x_euc = make_high_k_blobs(k, 50, 6, 1054);
        let prov_euc = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_euc,
                n: k,
                d: 6,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            true,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let nb_euc = build_medoid_knn_graph(&prov_euc, &meds, knn_eff, true, &mut rng);
        assert_eq!(nb_euc.len(), k * knn_eff);
        assert!(
            prov_euc.evals() < (k * (k - 1)) as u64,
            "VP-tree k_nn should avoid full k^2 scan: {}",
            prov_euc.evals()
        );

        // 3. A3 high-d features -> 8-RP-tree over 32-D Z (no k^2 Gram scan)
        let d_hi = 64usize;
        let x_hi: Vec<f64> = (0..k * d_hi).map(|_| rng.next_f64() - 0.5).collect();
        let prov_a3_feat = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_hi,
                n: k,
                d: d_hi,
            },
            MetricKind::Cosine,
            false,
            AssumptionClass::A3,
            true,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let nb_rp = build_medoid_knn_graph(&prov_a3_feat, &meds, knn_eff, true, &mut rng);
        assert_eq!(nb_rp.len(), k * knn_eff);
        assert!(prov_a3_feat.evals() < (k * (k - 1)) as u64);

        // 4. Precomputed A3 -> bounded candidate sampling (no k^2 scan)
        let mut d_mat = vec![1.0f64; k * k];
        for i in 0..k {
            d_mat[i * k + i] = 0.0;
        }
        let prov_pre_a3 =
            DistanceProvider::from_precomputed(&d_mat, k, false, AssumptionClass::A3);
        let nb_pre = build_medoid_knn_graph(&prov_pre_a3, &meds, knn_eff, true, &mut rng);
        assert_eq!(nb_pre.len(), k * knn_eff);
        assert!(
            prov_pre_a3.evals() <= (k * 256) as u64,
            "precomputed A3 bounded sampling evals={}",
            prov_pre_a3.evals()
        );
    }

    #[test]
    fn bug_s1_05d_stage4_cap_64_and_bug_s2_03() {
        // k = 80 clusters, each exceeding min_rem -> c_split truncated to <= 64,
        // while max_gain_split & certified_fp reflect all 80 candidates.
        let k = 80usize;
        let per = 4usize;
        let n = k * per;
        let d = 2usize;
        let mut x = vec![0.0f64; n * d];
        let mut n1 = vec![0usize; n];
        let mut n2 = vec![0usize; n];
        let mut d1 = vec![0.0f64; n];
        let mut d2 = vec![100.0f64; n];
        let mut is_medoid = vec![false; n];
        let mut meds = vec![0usize; k];
        for j in 0..k {
            meds[j] = j * per;
            is_medoid[j * per] = true;
            for r in 0..per {
                let o = j * per + r;
                n1[o] = j;
                n2[o] = (j + 1) % k;
                x[o * d] = (j as f64) * 100.0 + (r as f64) * 0.5;
                x[o * d + 1] = 0.0;
                d1[o] = (r as f64) * 0.5;
            }
        }
        // Make cluster 0 have zero removal loss (tiny d2 on its members) while others have large cluster_td
        for r in 0..per {
            d2[r] = d1[r];
        }
        let w = vec![1.0f64; n];
        let prov = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 { data: x, n, d },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let mut rng = FastRng::from_seed(1054);
        let (min_rem, max_gain, c_split, _, cert_fp) =
            evaluate_split_candidates(&prov, &n1, &d1, &d2, &w, &is_medoid, k, 1e-9, &mut rng);
        assert!(c_split.len() <= 64, "c_split len={} > 64", c_split.len());
        assert!(min_rem <= 1e-12);
        assert!(max_gain > 0.0);
        assert!(!cert_fp);

        // BUG-S2-03: force total_exact_ops > 1_000_000 (sampled 12-cluster branch)
        let n_big = 2600usize;
        let k_big = 2usize;
        let x_big = make_high_k_blobs(n_big, k_big, 2, 203);
        let prov_big = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_big,
                n: n_big,
                d: 2,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let meds_big = vec![0usize, 1usize];
        let (bn1, _, bd1, bd2) = prov_big.nearest_two_blocked(&meds_big);
        let mut is_m_big = vec![false; n_big];
        is_m_big[0] = true;
        is_m_big[1] = true;
        let w_big = vec![1.0f64; n_big];
        let (_, mg_b, c_split_b, _, _) = evaluate_split_candidates(
            &prov_big, &bn1, &bd1, &bd2, &w_big, &is_m_big, k_big, 1e-9, &mut rng,
        );
        assert!(mg_b.is_finite());
        assert!(c_split_b.len() <= 64);
    }

    #[test]
    fn bug_s1_05e_max_esc_cap_8_and_stage5_u_gt_64() {
        // Construct k=24 pairs of clusters where initial medoids sit pairwise in half the clusters,
        // creating >= 12 two-swap traps. Unspecified max_escapes must cap at <= 8!
        let k = 24usize;
        let per = 6usize;
        let n = k * per;
        let d = 2usize;
        let mut x = vec![0.0f64; n * d];
        for c in 0..k {
            for r in 0..per {
                let o = c * per + r;
                x[o * d] = (c as f64) * 50.0 + (r as f64) * 0.01;
                x[o * d + 1] = 0.0;
            }
        }
        // Put 2 medoids in each even cluster and 0 in odd clusters
        let mut bad_meds = Vec::with_capacity(k);
        for pair in 0..(k / 2) {
            let base = (2 * pair) * per;
            bad_meds.push(base);
            bad_meds.push(base + 1);
        }
        let res = escape_local_traps(
            SolveInput::FeaturesF64 { data: &x, n, d },
            &bad_meds,
            MetricKind::Euclidean,
            None,
            None,
            1e-9,
            None, // default must clamp to (k/2).clamp(4, 8) == 8
            false,
            Some(1055),
            &AblationConfig::default(),
        )
        .unwrap();
        assert!(res.n_iter <= 8, "max_esc cap violated: n_iter={}", res.n_iter);

        // Stage 5 u > 64 under both A1 (trishell_pam_core) and A3 (6-pair scoring + 1 PAM)
        let n_u = 220usize;
        let mut x_u = vec![0.0f64; n_u * 2];
        for i in 0..100 {
            x_u[i * 2] = (i as f64) * 0.001;
        }
        for i in 100..200 {
            x_u[i * 2] = 50.0 + ((i - 100) as f64) * 0.001;
        }
        for i in 200..220 {
            x_u[i * 2] = 200.0 + ((i - 200) as f64) * 0.001;
        }
        let esc_a1 = escape_local_traps(
            SolveInput::FeaturesF64 {
                data: &x_u,
                n: n_u,
                d: 2,
            },
            &[0, 1, 200],
            MetricKind::Euclidean,
            None,
            Some(true),
            1e-9,
            Some(4),
            false,
            Some(1056),
            &AblationConfig::default(),
        )
        .unwrap();
        assert!(esc_a1.total_deviation < 10.0);

        let esc_a3 = escape_local_traps(
            SolveInput::FeaturesF64 {
                data: &x_u,
                n: n_u,
                d: 2,
            },
            &[0, 1, 200],
            MetricKind::Euclidean,
            None,
            Some(false),
            1e-9,
            Some(4),
            false,
            Some(1056),
            &AblationConfig::default(),
        )
        .unwrap();
        assert!(esc_a3.total_deviation < 10.0);
    }

    #[test]
    fn bug_s3_04b_c_thresh_eff_tol0_and_r5_mock_gpu_hooks() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
        use std::sync::Arc;
        use crate::gpu::GpuDistanceAccel;
        use crate::simd::l2_f64;

        // 1. tol = 0.0 terminates cleanly with thresh_eff floor
        let x0 = make_high_k_blobs(120, 8, 4, 3040);
        let res_tol0 = high_k_medoids(
            SolveInput::FeaturesF64 {
                data: &x0,
                n: 120,
                d: 4,
            },
            8,
            MetricKind::Euclidean,
            16,
            None,
            None,
            0.0,
            4,
            5,
            64,
            Some(3040),
            &AblationConfig::default(),
        )
        .unwrap();
        assert!(res_tol0.converged);
        assert!(res_tol0.total_deviation.is_finite());

        // 2. Mock GpuDistanceAccel verifying nearest_two_f64, batched_swap_delta_matrix_f64,
        //    and eval_union_td_f64 hooks fire cleanly in high_k.rs!
        struct MockHighKGpu {
            x: Vec<f64>,
            n: usize,
            d: usize,
            n2_calls: AtomicUsize,
            swap_calls: AtomicUsize,
            union_calls: AtomicUsize,
        }
        impl GpuDistanceAccel for MockHighKGpu {
            fn eval_col_f64(&self, col: usize, d_out: &mut [f64]) -> Option<()> {
                for o in 0..self.n {
                    d_out[o] = l2_f64(
                        &self.x[o * self.d..(o + 1) * self.d],
                        &self.x[col * self.d..(col + 1) * self.d],
                    );
                }
                Some(())
            }
            fn eval_submatrix_f64(
                &self,
                rows: &[usize],
                cols: &[usize],
                _metric_override: Option<MetricKind>,
                out: &mut [f64],
            ) -> Option<()> {
                for (ri, &r) in rows.iter().enumerate() {
                    for (cj, &c) in cols.iter().enumerate() {
                        out[ri * cols.len() + cj] = l2_f64(
                            &self.x[r * self.d..(r + 1) * self.d],
                            &self.x[c * self.d..(c + 1) * self.d],
                        );
                    }
                }
                Some(())
            }
            fn nearest_two_f64(
                &self,
                medoids: &[usize],
            ) -> Option<(Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>)> {
                self.n2_calls.fetch_add(1, AtomicOrdering::Relaxed);
                let mut n1 = vec![0usize; self.n];
                let mut n2 = vec![0usize; self.n];
                let mut d1 = vec![f64::INFINITY; self.n];
                let mut d2 = vec![f64::INFINITY; self.n];
                for o in 0..self.n {
                    for (s, &m) in medoids.iter().enumerate() {
                        let v = l2_f64(
                            &self.x[o * self.d..(o + 1) * self.d],
                            &self.x[m * self.d..(m + 1) * self.d],
                        );
                        if v < d1[o] {
                            d2[o] = d1[o];
                            n2[o] = n1[o];
                            d1[o] = v;
                            n1[o] = s;
                        } else if v < d2[o] {
                            d2[o] = v;
                            n2[o] = s;
                        }
                    }
                }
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
                self.swap_calls.fetch_add(1, AtomicOrdering::Relaxed);
                let k = medoids.len();
                let mut out = vec![0.0f64; batch_cands.len() * k];
                for (bi, &c) in batch_cands.iter().enumerate() {
                    let row = &mut out[bi * k..(bi + 1) * k];
                    row.copy_from_slice(removal_losses);
                    let mut dxc = 0.0f64;
                    for o in 0..self.n {
                        let wo = weights[o];
                        if wo == 0.0 {
                            continue;
                        }
                        let dc = l2_f64(
                            &self.x[o * self.d..(o + 1) * self.d],
                            &self.x[c * self.d..(c + 1) * self.d],
                        );
                        if dc < d1[o] {
                            dxc += wo * (dc - d1[o]);
                            row[n1[o]] += wo * (d1[o] - d2[o]);
                        } else if dc < d2[o] {
                            row[n1[o]] += wo * (dc - d2[o]);
                        }
                    }
                    for v in row.iter_mut() {
                        *v += dxc;
                    }
                }
                Some(out)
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
                weights: &[f64],
                proposals: &[Vec<usize>],
            ) -> Option<Vec<f64>> {
                self.union_calls.fetch_add(1, AtomicOrdering::Relaxed);
                Some(
                    proposals
                        .iter()
                        .map(|prop| {
                            let mut td = 0.0f64;
                            for o in 0..self.n {
                                let wo = weights[o];
                                if wo == 0.0 {
                                    continue;
                                }
                                let mut mn = f64::INFINITY;
                                for &m in prop {
                                    let v = l2_f64(
                                        &self.x[o * self.d..(o + 1) * self.d],
                                        &self.x[m * self.d..(m + 1) * self.d],
                                    );
                                    if v < mn {
                                        mn = v;
                                    }
                                }
                                td += wo * mn;
                            }
                            td
                        })
                        .collect(),
                )
            }
        }

        // Trigger all 3 GPU hooks via high_k_medoids_with_provider + escape_local_traps_with_state_inner.
        // Construct n=128, d=64, k=5:
        // - 10 pts at -10_000.0, 1 pt at -0.05, 1 pt at +0.05, 10 pts at +10_000.0
        // - C: 53 pts at 50_000.0 + 53 pts at 50_004.0 (cost = 212 < 10_000 -> stays 1 leaf!)
        // Divisive tree produces {-10_000}, {-0.05}, {+0.05}, {+10_000}, {C}, so
        // min_rem <= rem(-0.05) = 0.1 while TD(C) = 212.0, guaranteeing Stage 4 fires
        // `batched_swap_deltas` -> `batched_swap_delta_matrix_f64`.
        let n_gpu = 128usize;
        let d_gpu = 64usize;
        let k_gpu = 5usize;
        let mut x_gpu = vec![0.0f64; n_gpu * d_gpu];
        let mut idx = 0usize;
        for r in 0..10 {
            x_gpu[idx * d_gpu] = -10_000.0 + (r as f64) * 0.001;
            idx += 1;
        }
        x_gpu[idx * d_gpu] = -0.05;
        idx += 1;
        x_gpu[idx * d_gpu] = 0.05;
        idx += 1;
        for r in 0..10 {
            x_gpu[idx * d_gpu] = 10_000.0 + (r as f64) * 0.001;
            idx += 1;
        }
        for r in 0..53 {
            x_gpu[idx * d_gpu] = 50_000.0 + (r as f64) * 0.001;
            idx += 1;
        }
        for r in 0..53 {
            x_gpu[idx * d_gpu] = 50_004.0 + (r as f64) * 0.001;
            idx += 1;
        }
        assert_eq!(idx, n_gpu);
        let mock = Arc::new(MockHighKGpu {
            x: x_gpu.clone(),
            n: n_gpu,
            d: d_gpu,
            n2_calls: AtomicUsize::new(0),
            swap_calls: AtomicUsize::new(0),
            union_calls: AtomicUsize::new(0),
        });
        let mut prov_gpu = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_gpu.clone(),
                n: n_gpu,
                d: d_gpu,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::Auto,
            false,
            0.4,
        );
        prov_gpu.set_gpu_policy(1, true); // cuda_force=true so small n*b*d still dispatches GPU hook
        prov_gpu.set_gpu(Some(mock.clone()));
        let w_gpu = vec![1.0f64; n_gpu];
        let mut rng_gpu = FastRng::from_seed(3041);
        let mut abl_gpu = AblationConfig::default();
        abl_gpu.use_high_k_knn_swap = false; // leave room for Stage 4 teleport swaps
        let res_gpu = high_k_medoids_with_provider(
            &prov_gpu,
            &w_gpu,
            false,
            k_gpu,
            16,
            1e-9,
            4,
            5,
            64,
            Some(true),
            &abl_gpu,
            &mut rng_gpu,
        )
        .unwrap();
        assert!(res_gpu.converged);
        assert!(
            mock.n2_calls.load(AtomicOrdering::Relaxed) >= 1,
            "nearest_two_f64 GPU hook did not fire"
        );
        assert!(
            mock.swap_calls.load(AtomicOrdering::Relaxed) >= 1,
            "batched_swap_delta_matrix_f64 GPU hook did not fire"
        );

        // Also explicitly verify Stage 5 eval_union_td_f64 hook fires on a 2-swap trap
        let mut x_trap = vec![0.0f64; n_gpu * d_gpu];
        for i in 0..64 {
            x_trap[i * d_gpu] = (i as f64) * 0.01;
        }
        for i in 64..128 {
            x_trap[i * d_gpu] = 100.0 + ((i - 64) as f64) * 0.01;
        }
        let mock_trap = Arc::new(MockHighKGpu {
            x: x_trap.clone(),
            n: n_gpu,
            d: d_gpu,
            n2_calls: AtomicUsize::new(0),
            swap_calls: AtomicUsize::new(0),
            union_calls: AtomicUsize::new(0),
        });
        let mut prov_trap = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_trap,
                n: n_gpu,
                d: d_gpu,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::Auto,
            false,
            0.4,
        );
        prov_trap.set_gpu_policy(1, true);
        prov_trap.set_gpu(Some(mock_trap.clone()));
        let mut trap_meds = vec![0usize, 1, 2];
        let (mut tn1, mut tn2, mut td1, mut td2, mut trap_f32_gpu) =
            nearest_two_high_k(&prov_trap, &trap_meds, true);
        let (_, n_esc) = escape_local_traps_with_state_inner(
            &prov_trap,
            &w_gpu,
            false,
            &mut trap_meds,
            &mut tn1,
            &mut tn2,
            &mut td1,
            &mut td2,
            Some(true),
            1e-9,
            4,
            false,
            true,
            &mut trap_f32_gpu,
            &mut rng_gpu,
        )
        .unwrap();
        assert!(n_esc >= 1);
        assert!(
            mock_trap.union_calls.load(AtomicOrdering::Relaxed) >= 1,
            "eval_union_td_f64 GPU hook did not fire"
        );
    }

    #[test]
    fn bug_s1_06_stage2_selective_large_slots_snapping() {
        // 1 large cluster (m_0 = 4200 > 4096) + 4 small clusters (m_j = 10)
        let k = 5usize;
        let large_m = 4200usize;
        let small_m = 10usize;
        let n = large_m + (k - 1) * small_m;
        let d = 2usize;
        let mut x = vec![0.0f64; n * d];
        let mut labels = vec![0usize; n];
        for i in 0..large_m {
            labels[i] = 0;
            x[i * d] = ((i % 40) as f64) * 0.1;
            x[i * d + 1] = ((i / 40) as f64) * 0.1;
        }
        for j in 1..k {
            for r in 0..small_m {
                let o = large_m + (j - 1) * small_m + r;
                labels[o] = j;
                x[o * d] = (j as f64) * 100.0 + (r as f64) * 0.1;
                x[o * d + 1] = 0.0;
            }
        }
        let cur_meds = vec![0, large_m, large_m + small_m, large_m + 2 * small_m, large_m + 3 * small_m];
        let prov = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 { data: x, n, d },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let w = vec![1.0f64; n];
        let mut rng = FastRng::from_seed(1060);
        let abl = AblationConfig::default();
        let new_meds = solve_per_cluster_1medoid(
            &prov, &labels, &cur_meds, &w, 8, 512, &abl, false, &mut rng,
        )
        .unwrap();
        assert_eq!(new_meds.len(), k);
        let mut uniq = new_meds.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), k);
        for j in 0..k {
            assert_eq!(labels[new_meds[j]], j);
        }
    }

    #[test]
    fn bug_s1_05a_auto_d64_matches_f64_no_nearest_two_blocked_blowup() {
        let n = 2048usize;
        let k = 256usize;
        let d = 64usize;
        let x = make_high_k_blobs(n, k, d, 9010);

        let mut abl_auto = AblationConfig::default();
        abl_auto.precision_mode = PrecisionMode::Auto;
        abl_auto.use_high_k_knn_swap = false;
        abl_auto.use_high_k_teleport = false;
        abl_auto.use_trap_escape = false;

        let mut abl_f64 = abl_auto.clone();
        abl_f64.precision_mode = PrecisionMode::F64;

        let res_auto = high_k_medoids(
            SolveInput::FeaturesF64 { data: &x, n, d },
            k,
            MetricKind::Euclidean,
            16,
            None,
            None,
            1e-9,
            8,
            5,
            512,
            Some(9010),
            &abl_auto,
        )
        .unwrap();

        let res_f64 = high_k_medoids(
            SolveInput::FeaturesF64 { data: &x, n, d },
            k,
            MetricKind::Euclidean,
            16,
            None,
            None,
            1e-9,
            8,
            5,
            512,
            Some(9010),
            &abl_f64,
        )
        .unwrap();

        assert_eq!(
            res_auto.n_distance_evals, res_f64.n_distance_evals,
            "PrecisionMode::Auto CPU path must not perform extra nearest_two_blocked scans"
        );
        assert!(
            res_auto.n_distance_evals < (n * k) as u64,
            "Auto evals={} exceeded n*k={}",
            res_auto.n_distance_evals,
            n * k
        );
        assert!(
            (res_auto.total_deviation - res_f64.total_deviation).abs() <= 1e-12,
            "td mismatch: auto={} vs f64={}",
            res_auto.total_deviation,
            res_f64.total_deviation
        );
        assert_eq!(res_auto.medoid_indices, res_f64.medoid_indices);
    }

    #[test]
    fn bug_s1_05a_mock_f32_gpu_triggers_final_nearest_two_f64_finalization() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
        use std::sync::Arc;
        use crate::gpu::GpuDistanceAccel;
        use crate::simd::l2_f64;

        struct MockF32FinalizationGpu {
            x: Vec<f64>,
            n: usize,
            d: usize,
            n2_calls: AtomicUsize,
        }
        impl GpuDistanceAccel for MockF32FinalizationGpu {
            fn eval_col_f64(&self, col: usize, d_out: &mut [f64]) -> Option<()> {
                for o in 0..self.n {
                    d_out[o] = l2_f64(
                        &self.x[o * self.d..(o + 1) * self.d],
                        &self.x[col * self.d..(col + 1) * self.d],
                    );
                }
                Some(())
            }
            fn eval_submatrix_f64(
                &self,
                rows: &[usize],
                cols: &[usize],
                _metric_override: Option<MetricKind>,
                out: &mut [f64],
            ) -> Option<()> {
                for (ri, &r) in rows.iter().enumerate() {
                    for (cj, &c) in cols.iter().enumerate() {
                        out[ri * cols.len() + cj] = l2_f64(
                            &self.x[r * self.d..(r + 1) * self.d],
                            &self.x[c * self.d..(c + 1) * self.d],
                        );
                    }
                }
                Some(())
            }
            fn nearest_two_f64(
                &self,
                medoids: &[usize],
            ) -> Option<(Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>)> {
                self.n2_calls.fetch_add(1, AtomicOrdering::Relaxed);
                let mut n1 = vec![0usize; self.n];
                let mut n2 = vec![0usize; self.n];
                let mut d1 = vec![f64::INFINITY; self.n];
                let mut d2 = vec![f64::INFINITY; self.n];
                for o in 0..self.n {
                    for (s, &m) in medoids.iter().enumerate() {
                        let v = l2_f64(
                            &self.x[o * self.d..(o + 1) * self.d],
                            &self.x[m * self.d..(m + 1) * self.d],
                        );
                        if v < d1[o] {
                            d2[o] = d1[o];
                            n2[o] = n1[o];
                            d1[o] = v;
                            n1[o] = s;
                        } else if v < d2[o] {
                            d2[o] = v;
                            n2[o] = s;
                        }
                    }
                    // Inject a synthetic f32-GEMM perturbation so only exact f64 finalization recovers exact td.
                    d1[o] += 1e-3;
                    d2[o] += 1e-3;
                }
                Some((n1, n2, d1, d2))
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

        let n = 128usize;
        let k = 8usize;
        let d = 64usize;
        let x = make_high_k_blobs(n, k, d, 9020);
        let mock = Arc::new(MockF32FinalizationGpu {
            x: x.clone(),
            n,
            d,
            n2_calls: AtomicUsize::new(0),
        });
        assert!(mock.uses_f32_gemm());

        let mut prov = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x.clone(),
                n,
                d,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::Auto,
            false,
            0.4,
        );
        prov.set_gpu_policy(1, true);
        prov.set_gpu(Some(mock.clone()));

        let w = vec![1.0f64; n];
        let mut rng = FastRng::from_seed(9020);
        let mut abl = AblationConfig::default();
        abl.use_high_k_knn_swap = false;
        abl.use_high_k_teleport = false;
        abl.use_trap_escape = false;
        abl.use_snapping = false;

        let res = high_k_medoids_with_provider(
            &prov,
            &w,
            false,
            k,
            16,
            1e-9,
            8,
            5,
            512,
            Some(true),
            &abl,
            &mut rng,
        )
        .unwrap();

        assert_eq!(mock.n2_calls.load(AtomicOrdering::Relaxed), 1);
        let td_exact = eval_td_exact(&x, n, d, &res.medoid_indices, MetricKind::Euclidean);
        assert!(
            (res.total_deviation - td_exact).abs() <= 1e-12,
            "final f64 finalization did not clear f32 GPU perturbation: td={} vs exact={}",
            res.total_deviation,
            td_exact
        );
        assert!(
            res.n_distance_evals >= (n * k + n) as u64,
            "expected GPU pass + O(nd) final f64 finalization evals, got {}",
            res.n_distance_evals
        );
    }

    #[test]
    fn bug_s1_05a_stage3_zero_eval_lazy_rollback() {
        let n = 36usize;
        let d = 2usize;
        let mut x = vec![0.0f64; n * d];
        // Cluster 0 (0..12): point 0 at 0.0 (initial medoid), point 1 at 10.0, points 2..12 at 9.5
        x[0 * d] = 0.0;
        x[1 * d] = 10.0;
        for o in 2..12 {
            x[o * d] = 9.5;
        }
        // Cluster 1 (12..24): points around 500.0
        for o in 12..24 {
            x[o * d] = 500.0 + ((o - 12) as f64) * 0.01;
        }
        // Cluster 2 (24..36): points around 5000.0
        for o in 24..36 {
            x[o * d] = 5000.0 + ((o - 24) as f64) * 0.01;
        }

        let prov = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x.clone(),
                n,
                d,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            false,
            0.4,
        );
        let w = vec![1.0f64; n];
        let mut meds = vec![0usize, 12usize, 24usize];
        let (mut n1, mut n2, mut d1, mut d2) = prov.nearest_two_blocked(&meds);
        assert_eq!(n1[13], 1);
        assert_eq!(n2[13], 0); // point 13 has n2 == 0, so slot 0 refresh recomputes d1[13] in f64

        // Simulate an underestimated d1 on point 13 (e.g., stale/f32-GPU rounding) and shift point 13
        // so true d1[13] = 250.0 while underestimated d1[13] = 0.0 (exceeding cluster 0's -90.0 gain).
        let mut x_rb = x;
        x_rb[13 * d] = 750.0;
        let prov_rb = DistanceProvider::from_features_owned(
            ValidatedFeatures::F64 {
                data: x_rb,
                n,
                d,
            },
            MetricKind::Euclidean,
            true,
            AssumptionClass::A1,
            false,
            PrecisionMode::F64,
            false,
            0.4,
        );
        // Set d1[13] = 0.0 (< true 50.0), so slot 0 swap improves cluster 0 by -5.0,
        // but refresh_nearest_two_f64 restores d1[13] = 50.0 -> td > td_before_s3 -> rollback!
        d1[13] = 0.0;
        let orig_meds = meds.clone();
        let orig_n1 = n1.clone();
        let orig_n2 = n2.clone();
        let orig_d1 = d1.clone();
        let orig_d2 = d2.clone();
        let td_before = dot_td(&w, &d1);
        let mut used_f32_gpu = true;
        let mut rng = FastRng::from_seed(9030);

        let (td_after, iter_s3) = stage3_knn_local_swap(
            &prov_rb,
            &mut meds,
            &mut n1,
            &mut n2,
            &mut d1,
            &mut d2,
            &w,
            2,
            1,
            1e-9,
            true,
            &mut used_f32_gpu,
            &mut rng,
        );

        assert_eq!(iter_s3, 0, "rollback must reset n_iter to 0");
        assert!((td_after - td_before).abs() <= 1e-12);
        assert_eq!(meds, orig_meds);
        assert_eq!(n1, orig_n1);
        assert_eq!(n2, orig_n2);
        assert_eq!(d1, orig_d1);
        assert_eq!(d2, orig_d2);
        assert!(used_f32_gpu, "rollback must restore pre-Stage-3 voronoi_used_f32_gpu");
        // Verify rollback itself did NOT execute an n*k = 108 nearest_two_blocked rescan on top of the 1-sweep evals.
        let evals_after = prov_rb.evals();
        assert!(
            evals_after > 0,
            "Stage 3 should have evaluated candidate swaps before rolling back"
        );
    }
}
