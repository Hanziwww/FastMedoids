# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Supplementary Fig. 1 (139.7 x 97 mm) - robustness matrix.

Median gap to the best-known loss for each method (rows) on every stress-test instance (a, 21 columns) and every
real-data instance (b, 25 columns), on one set of rows: the fifteen leaderboard methods in rating order, then the
seven variants and second implementations that were run on these suites. Slate ramp: within 0.1 %, 0.1-1 %,
1-10 %, over 10 %. Magenta: no seed finished (time limit, memory guard or crash). Pale: the method does not apply
(dissimilarity or weights). Hatched: not run - matrix-based methods were skipped above n = 5,000 (PAM above 2,000)
by a fixed harness cutoff, not for lack of memory, and BanditPAM was run in the standard suite only. A white dot
marks a cell whose worst seed is over 10 % although its median is not.
For the three instances with an exact ILP optimum (Trap n = 120, Asym. n = 100, Digits-200) the gap is to the optimum.
A dagger marks a method implemented in this repository.
Run: D:/pymol/python.exe paper/src/supp1_robustness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import elo  # noqa: E402
from figlib import figstyle as fs, palette as pal, qc  # noqa: E402
from figlib.common import DAGGER_NOTE, bench, finish, label  # noqa: E402

SD = qc.SourceData("SupplementaryFig1")
VARIANTS = ["fastmedoid_cuda", "faster_pam", "fast_pam1", "kmedoids_fasterpam_build",
            "sklearn_extra_kmedoids_alternate", "faiss_kmeans_snap", "kmeans_plus_snap"]
CW, CH = 2.35, 3.0                      # cell size, mm
X0 = 27.6                               # left edge of the stress block
BLOCK_GAP = 2.0                         # between the stress and the real block
GROUP_GAP = 3.4                         # between the leaderboard rows and the variant rows (carries a heading)
TOP = 4.4                               # below the panel titles
LAB_H = 16.5                            # height reserved for the rotated column labels

# (dataset_tag, n, d, metric, column label), in display order
STRESS = [
    ("outlier_01pct", None, None, "euclidean", "Outliers L2"),
    ("outlier_01pct", None, None, "manhattan", "Outliers L1"),
    ("bimodal_70_30_outliers", None, None, "euclidean", "Bimodal L2"),
    ("bimodal_70_30_outliers", None, None, "sqeuclidean", "Bimodal L2²"),
    ("symmetric_ring_manifold", None, 2, "euclidean", "Rings 2-D"),
    ("symmetric_ring_manifold", None, 3, "euclidean", "Rings 3-D"),
    ("arya_1swap_trap", 120, None, "euclidean", "Trap n = 120"),
    ("arya_1swap_trap", 465, None, "euclidean", "Trap n = 465"),
    ("arya_1swap_trap", 4960, None, "euclidean", "Trap n = 5k"),
    ("pareto_heavy_weights", None, None, "euclidean", "Weights L2"),
    ("pareto_heavy_weights", None, None, "manhattan", "Weights L1"),
    ("high_d_128_1024", None, 128, "euclidean", "d = 128 L2"),
    ("high_d_128_1024", None, 128, "sqeuclidean", "d = 128 L2²"),
    ("high_d_128_1024", None, 128, "cosine", "d = 128 cos"),
    ("high_d_128_1024", None, 128, "chebyshev", "d = 128 L∞"),
    ("high_d_128_1024", None, 1024, "euclidean", "d = 1k L2"),
    ("high_d_128_1024", None, 1024, "sqeuclidean", "d = 1k L2²"),
    ("high_d_128_1024", None, 1024, "cosine", "d = 1k cos"),
    ("high_d_128_1024", None, 1024, "chebyshev", "d = 1k L∞"),
    ("asymmetric_precomputed", 100, None, "precomputed", "Asym. n = 100"),
    ("asymmetric_precomputed", 2000, None, "precomputed", "Asym. n = 2k"),
]
REAL = [
    ("digits_200", None, None, "euclidean", "Digits-200"),
    ("digits", None, None, "euclidean", "Digits"),
    ("mnist", None, None, "euclidean", "MNIST L2"),
    ("mnist", None, None, "manhattan", "MNIST L1"),
    ("fashion_mnist", None, None, "euclidean", "F-MNIST L2"),
    ("fashion_mnist", None, None, "sqeuclidean", "F-MNIST L2²"),
    ("text_embeddings_d256", None, None, "cosine", "Text-256 cos"),
    ("text_embeddings_d256", None, None, "sqeuclidean", "Text-256 L2²"),
    ("text_embeddings_d512", None, None, "cosine", "Text-512 cos"),
    ("scrna_seq", None, None, "euclidean", "scRNA L2"),
    ("scrna_seq", None, None, "cosine", "scRNA cos"),
    ("vehicle", None, None, "euclidean", "Vehicle L2"),
    ("vehicle", None, None, "manhattan", "Vehicle L1"),
    ("abalone", None, None, "euclidean", "Abalone L2"),
    ("abalone", None, None, "manhattan", "Abalone L1"),
    ("cal_housing", None, None, "euclidean", "Housing L2"),
    ("cal_housing", None, None, "manhattan", "Housing L1"),
    ("covtype", None, None, "euclidean", "Covtype L2"),
    ("covtype", None, None, "manhattan", "Covtype L1"),
    ("geospatial_highk_k200", None, None, "euclidean", "Geo k = 200 L2"),
    ("geospatial_highk_k200", None, None, "manhattan", "Geo k = 200 L1"),
    ("geospatial_highk_k2000", None, None, "euclidean", "Geo k = 2k L2"),
    ("graph_shortest_path", None, None, "precomputed", "Road graph"),
    ("asymmetric_kl_dtw", None, None, "precomputed", "KL divergence"),
    ("dtw_trajectory", None, None, "precomputed", "DTW"),
]


def lookup(d, spec, method):
    """The cell of one method on one instance, or None when the harness did not schedule it there."""
    tag, n, dim, metric, _ = spec
    q = d[(d["dataset_tag"] == tag) & (d["metric"] == metric) & (d["method"] == method)]
    if n is not None:
        q = q[q["n"] == n]
    if dim is not None:
        q = q[q["d"] == dim]
    assert len(q) <= 1, (spec, method, len(q))
    return q.iloc[0] if len(q) else None


def rows_of():
    rank = {m: i for i, m in enumerate(elo.leaderboard()["method"])}
    return sorted(elo.MAIN, key=rank.get), VARIANTS


def block(cv, letter, title, suite, specs, x0, y0, methods_main, methods_var, names):
    cv.letter(x0 - 3.0 if letter != "a" else 0, 0, letter, title)
    c = D.cells()
    d = c[c["suite"] == suite]
    n_rows = len(methods_main) + len(methods_var)
    h = CH * n_rows + GROUP_GAP
    ax = cv.axes(x0, y0, CW * len(specs), h)
    ax.set_axis_off()
    ax.set_xlim(0, CW * len(specs))
    ax.set_ylim(h, 0)
    stats = {}
    for i, m in enumerate(methods_main + methods_var):
        top = i * CH + (GROUP_GAP if i >= len(methods_main) else 0.0)
        if names:
            cv.text(x0 - 1.0, y0 + top + CH / 2, label(m), size=fs.PT_SMALL, ha="right", va="center",
                    fontweight="bold" if m == D.FM else "normal")
        st_m = {k: 0 for k in ("g0", "g1", "g2", "g3", "failed", "unsupported", "not run", "unstable")}
        for j, spec in enumerate(specs):
            row = lookup(d, spec, m)
            st = D.NOT_RUN if row is None else row["st"]
            xy = (j * CW, top)
            kw = dict(edgecolor=pal.WHITE, linewidth=0.45)
            worst = None
            if st in (D.OK, D.PARTIAL):
                b = D.quality_bin(row["gap"])
                st_m[b] += 1
                ax.add_patch(Rectangle(xy, CW, CH, facecolor=pal.GAP[b], **kw))
                if row["gap"] <= 10 and row["gap_max"] > 10:
                    st_m["unstable"] += 1
                    ax.scatter(xy[0] + CW / 2, top + CH / 2, s=2.4, color=pal.WHITE, linewidths=0, zorder=3)
                val, worst = f"{row['gap']:.3f}", float(row["gap_max"])
            elif st in D.FAILED:
                st_m["failed"] += 1
                ax.add_patch(Rectangle(xy, CW, CH, facecolor=pal.FAILED, **kw))
                val = "did not finish"
            elif st == D.UNSUPPORTED:
                st_m["unsupported"] += 1
                ax.add_patch(Rectangle(xy, CW, CH, facecolor=pal.NOT_APPLICABLE, **kw))
                val = "not applicable"
            else:
                st_m["not run"] += 1
                ax.add_patch(Rectangle(xy, CW, CH, facecolor=pal.WHITE, edgecolor=pal.NOT_RUN_HATCH, linewidth=0.0,
                                       hatch="//////"))
                ax.add_patch(Rectangle(xy, CW, CH, facecolor="none", **kw))
                val = "not run"
            SD.add(letter, label(m), instance=spec[-1], median_gap_percent_or_status=val,
                   worst_seed_gap_percent=worst)
        stats[label(m)] = st_m
    for j, spec in enumerate(specs):
        cv.text(x0 + (j + 0.5) * CW, y0 - 0.9, spec[-1], size=fs.PT_SMALL, rotation=90, ha="center", va="bottom")
    return y0 + h, stats


def main():
    main_rows, var_rows = rows_of()
    y0 = TOP + LAB_H
    xb = X0 + CW * len(STRESS) + BLOCK_GAP
    h = CH * (len(main_rows) + len(var_rows)) + GROUP_GAP
    cv = fs.Canvas(fs.FULL, y0 + h + 10.6)
    end, st_a = block(cv, "a", "Stress tests", "hard", STRESS, X0, y0, main_rows, var_rows, names=True)
    _, st_b = block(cv, "b", "Real data", "realworld", REAL, xb, y0, main_rows, var_rows, names=False)
    cv.text(X0 + 0.2, y0 + CH * len(main_rows) + GROUP_GAP / 2, "Variants and second implementations",
            size=fs.PT_SMALL, ha="left", va="center", color=pal.TEXT2)
    yk = end + 4.2
    x = cv.key(X0, yk, [([{"kind": "box", "fc": pal.GAP[b], "size": 1.6}], pal.GAP_LABEL[b])
                        for b in ("g0", "g1", "g2", "g3")], gap=2.2) + 2.4
    x = cv.key(x, yk, [([{"kind": "box", "fc": pal.FAILED, "size": 1.6}], "did not finish"),
                       ([{"kind": "box", "fc": pal.NOT_APPLICABLE, "size": 1.6}], "not applicable")], gap=2.2) + 2.4
    cv.box(x, yk - 0.8, 1.6, 1.6, pal.WHITE, ec=pal.NOT_RUN_HATCH, lw=0.25, hatch="//////")
    cv.text(x + 2.3, yk, "not run", size=fs.PT_SMALL, ha="left", va="center")
    fs.fits(x + 2.3 + fs.text_width("not run", fs.PT_SMALL), fs.FULL - 0.3, "key row 1")
    x, yk = X0, yk + 3.3
    cv.box(x, yk - 0.8, 1.6, 1.6, pal.GAP["g2"])
    cv.mark(x + 0.8, yk, s=2.4, marker="o", fc=pal.WHITE, ec=pal.WHITE, lw=0.0)
    cv.text(x + 2.3, yk, "worst seed over 10%", size=fs.PT_SMALL, ha="left", va="center")
    x += 2.3 + fs.text_width("worst seed over 10%", fs.PT_SMALL) + 2.4
    cv.text(x, yk, DAGGER_NOTE, size=fs.PT_SMALL, ha="left", va="center")
    SD.source(bench("results_hard_records.csv"), bench("results_realworld_records.csv"))
    finish(cv, "SupplementaryFig1", SD, kind="supplementary")
    return {"stress": st_a, "real": st_b}


if __name__ == "__main__":
    import pprint
    pprint.pprint(main(), width=170, compact=True)
