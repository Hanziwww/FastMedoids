# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Supplementary Fig. 4 (139.7 x 107 mm) - validity checks on the benchmark itself.

  a  first-call overhead hidden in the archived wall time: wall minus (matrix build + solve), median over all runs,
     on the first repeat of a worker and on later repeats, for every method whose first repeat carries more than
     5 ms; the last row spans the medians of the other thirteen timed methods. Ten baselines are not warmed up by
     the harness and carry 1.7-2.3 s on their first repeat; every time in this paper therefore uses build + solve.
  b  the same instance and seeds timed in different benchmark sessions (suites): FastMedoids' median time in each.
     Sessions differ by up to about 2x, which sets the tie band of Supplementary Fig. 2.
  c  outcomes, over the same 416 runs as Fig. 1b, of the eleven benchmarked methods that are not on the leaderboard
     because they are variants or second implementations of its entries: FastMedoids on the GPU, in certified mode
     and as the archived Python engine; FastMedoids' own PAM kernels called directly; FasterPAM with BUILD
     initialisation; the scikit-learn-extra PAM and alternate solvers; faiss k-means with its default random
     initialisation and k-means++ seeding without Lloyd iterations, each followed by snapping.
  d  FastMedoids' time against n on planted blobs (k = 20, d = 16, Euclidean): median and range over seeds, marker
     = solver path the router took. Open square: the n = 25,000 instance sent down the large-n path instead of the
     PAM path the router picks by default.
  e  certified mode on two n = 5,000 instances: time against the duality gap as a share of the loss (last seed).
     In the main benchmark the certified runs of the three n = 100,000 instances exceeded the 120 s limit.
Run: D:/pymol/python.exe paper/src/supp4_validity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import elo  # noqa: E402
from figlib import figstyle as fs, palette as pal, qc  # noqa: E402
from figlib.common import DAGGER_NOTE, M, bench, finish, fmt_count, label, log_axis, ylab  # noqa: E402

SD = qc.SourceData("SupplementaryFig4")
DASH = (0, (2, 1.5))
# Layout grid (mm): two rows; a and c share the label column and the left edge of their plot areas.
R1 = 0.0
TOP1, H1 = R1 + 7.0, 36.0
R2 = TOP1 + H1 + 15.6
TOP2, H2 = R2 + 7.0, 30.5
X_LAB, X_AX = 35.0, 36.0
OVERHEAD_MIN = 0.005                    # s: a method is listed in panel a above this first-repeat overhead


def panel_a(cv):
    cv.letter(0, R1, "a", "First-call overhead in archived wall time")
    r = D.records()
    ok = r[r["st"].eq(D.OK) & (r["method"] != "highs_ilp")]
    med = {}
    for m, q in ok.groupby("method"):
        med[m] = (float(q[q["repeat"] == 0]["overhead"].median()), float(q[q["repeat"] > 0]["overhead"].median()),
                  int(len(q)))
    listed = sorted([m for m in med if med[m][0] > OVERHEAD_MIN], key=lambda m: -med[m][0])
    rest = [m for m in med if m not in listed]
    x0, y0, w, h = X_AX, TOP1, 30.0, H1
    ax = cv.axes(x0, y0, w, h)
    fs.clean(ax, left=False)
    n = len(listed) + 1
    floor = 1.2e-4
    for i, m in enumerate(listed):
        y = n - 1 - i
        first, later = max(med[m][0], floor), max(med[m][1], floor)
        cv.text(X_LAB, y0 + (i + 0.5) / n * h, label(m), size=fs.PT_SMALL, ha="right", va="center")
        ax.plot([later, first], [y, y], color=pal.RULE, lw=0.8, zorder=2, solid_capstyle="butt")
        ax.scatter([later], [y], s=8, facecolors=pal.WHITE, edgecolors=pal.TEXT2, linewidths=0.7, zorder=3)
        ax.scatter([first], [y], s=8, color=pal.TEXT, linewidths=0, zorder=4)
        SD.add("a", label(m), runs=med[m][2], overhead_first_repeat_s=round(med[m][0], 5),
               overhead_later_repeats_s=round(med[m][1], 5))
    hi = max(max(med[m][0], med[m][1]) for m in rest)
    cv.text(X_LAB, y0 + (n - 0.5) / n * h, f"FastMedoids and {len(rest) - 1} others", size=fs.PT_SMALL, ha="right",
            va="center")
    ax.plot([floor, max(hi, floor)], [0, 0], color=pal.TEXT2, lw=1.0, zorder=3, solid_capstyle="butt")
    SD.add("a", "other methods", methods=[label(m) for m in rest], largest_median_overhead_s=round(hi, 5))
    log_axis(ax, "x", [1e-3, 1e-1, 1], ["1 ms", "0.1 s", "1 s"], (8e-5, 5))
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("Wall time beyond build + solve", labelpad=0.8)
    x = cv.key(1.0, y0 + h + 9.0, [([{"kind": "mark", "s": 8, "fc": pal.TEXT, "ec": pal.TEXT}], "first repeat"),
                                   ([{"kind": "mark", "s": 8, "fc": pal.WHITE, "ec": pal.TEXT2, "lw": 0.7}], "later repeats"),
                                   ([{"kind": "hline", "w": 3.0, "colour": pal.TEXT2, "lw": 1.0}], "range of medians")],
               gap=2.4)
    cv.text(x + 2.4, y0 + h + 9.0, DAGGER_NOTE, size=fs.PT_SMALL, ha="left", va="center")
    return dict(listed={label(m): [round(med[m][0], 3), round(med[m][1], 4)] for m in listed},
                others=[label(m) for m in rest], others_largest_median_s=round(hi, 4))


def inst_name(r) -> str:
    base = "Covtype" if r["dataset_tag"] == "covtype_1m" else "Blobs"
    extra = f", k {r['k']}" if r["k"] != 20 else ""
    met = ", cosine" if r["metric"] == "cosine" else ""
    return f"{base}, n {fmt_count(r['n'])}{extra}{met}"


def panel_b(cv):
    cv.letter(71.0, R1, "b", "One instance, several sessions")
    c = D.cells()
    f = c[(c["method"] == D.FM) & c["suite"].isin(D.SUITES_8T)]
    g = f.groupby(D.INST, sort=False)
    multi = [(k, v) for k, v in g if v["suite"].nunique() > 1 or len(v) > 1]
    multi.sort(key=lambda kv: (kv[1]["n"].iloc[0], kv[1]["k"].iloc[0], kv[1]["metric"].iloc[0]))
    n = len(multi)
    x0, y0, w, h = 106.0, TOP1, 32.6, H1
    ax = cv.axes(x0, y0, w, h)
    fs.clean(ax, left=False)
    spreads = []
    for i, (_, v) in enumerate(multi):
        y = n - 1 - i
        cv.text(x0 - 1.0, y0 + (i + 0.5) / n * h, inst_name(v.iloc[0]), size=fs.PT_SMALL, ha="right", va="center")
        t = v["t"].to_numpy(float)
        ax.plot([t.min(), t.max()], [y, y], color=pal.tint(pal.FM, 0.5), lw=0.8, zorder=2, solid_capstyle="butt")
        ax.scatter(t, [y] * len(t), s=8, color=pal.FM, edgecolors=pal.WHITE, linewidths=0.3, zorder=3)
        spreads.append(t.max() / t.min())
        SD.add("b", inst_name(v.iloc[0]), sessions=int(len(t)), times_s=[round(float(x), 3) for x in t],
               max_over_min=round(float(t.max() / t.min()), 3))
    log_axis(ax, "x", [0.3, 1, 3, 10], ["0.3", "1", "3", "10"], (0.2, 20))
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("FastMedoids time (s)", labelpad=0.8)
    return float(np.max(spreads)), float(np.median(spreads))


C_METHODS = list(elo.EXTRA)             # the eleven rated methods that are not on the leaderboard
SEGMENTS = ["g0", "g1", "g2", "g3", "failed", "unsupported", "not_run"]
SEG_COL = dict(pal.GAP, failed=pal.FAILED, unsupported=pal.NOT_APPLICABLE, not_run=pal.WHITE)


def panel_c(cv):
    cv.letter(0, R2, "c", "Variants and second implementations")
    r = D.run_grid().copy()
    r["oc"] = [D.run_outcome(a, b) for a, b in zip(r["st"], r["gap"])]
    tab = r[r["method"].isin(C_METHODS)].pivot_table(index="method", columns="oc", values="n", aggfunc="size",
                                                     fill_value=0)
    tab = tab.reindex(columns=SEGMENTS, fill_value=0).reindex(C_METHODS)
    share = tab.div(tab.sum(axis=1), axis=0) * 100
    within1 = share["g0"] + share["g1"]
    x0, y0, w, h = X_AX, TOP2, 22.0, H2
    ax = cv.axes(x0, y0, w, h)
    fs.clean(ax, left=False)
    n = len(C_METHODS)
    out = {}
    for i, m in enumerate(C_METHODS):
        y = n - 1 - i
        left = 0.0
        for seg in SEGMENTS:
            v = share.loc[m, seg]
            if v <= 0:
                continue
            ax.add_patch(Rectangle((left, y - 0.31), v, 0.62, facecolor=SEG_COL[seg], edgecolor=pal.WHITE, linewidth=0.3,
                                   zorder=2))
            if seg == "not_run":
                ax.add_patch(Rectangle((left, y - 0.31), v, 0.62, facecolor="none", edgecolor=pal.NOT_RUN_HATCH,
                                       linewidth=0.0, hatch="//////", zorder=3))
            left += v
        cv.text(X_LAB, y0 + (i + 0.5) / n * h, label(m), size=fs.PT_SMALL, ha="right", va="center")
        cv.text(x0 + w + 4.6, y0 + (i + 0.5) / n * h, f"{within1[m]:.0f}", size=fs.PT_SMALL, ha="right", va="center")
        out[label(m)] = {s_: int(tab.loc[m, s_]) for s_ in SEGMENTS}
        SD.add("c", label(m), runs=int(tab.loc[m].sum()),
               **{f"runs {s_.replace('_', ' ')}": int(tab.loc[m, s_]) for s_ in SEGMENTS},
               within_1_percent_share=round(float(within1[m]), 2))
    cv.text(x0 + w + 4.6, y0 - 1.7, "≤1%", size=fs.PT_SMALL, ha="right", va="center")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Runs (%)", labelpad=0.8)
    yk = y0 + h + 9.0
    cv.key(1.0, yk, [([{"kind": "box", "fc": pal.GAP[b], "size": 1.5}], pal.GAP_LABEL[b]) for b in ("g0", "g1", "g2", "g3")],
           gap=1.8)
    xh = cv.key(1.0, yk + 3.3, [([{"kind": "box", "fc": pal.FAILED, "size": 1.5}], "did not finish"),
                                ([{"kind": "box", "fc": pal.NOT_APPLICABLE, "size": 1.5}], "not applicable")], gap=1.8) + 1.8
    cv.box(xh, yk + 3.3 - 0.75, 1.5, 1.5, pal.WHITE, ec=pal.NOT_RUN_HATCH, lw=0.25, hatch="//////")
    cv.text(xh + 2.3, yk + 3.3, "not run", size=fs.PT_SMALL, ha="left", va="center")
    return out


PATH = {"regime1": ("o", "PAM swaps"), "regime2": ("s", "Coreset → refine")}


def panel_d(cv):
    cv.letter(69.0, R2, "d", "Solver path against n")
    c = D.cells()
    b = c[(c["dataset_tag"] == "gaussian_blobs") & (c["k"] == 20) & (c["d"] == 16) & (c["metric"] == "euclidean")
          & (c["method"] == D.FM)]
    b = b[((b["suite"] == "scaling") & (b["regime_tag"] == "scale_n")) | ((b["suite"] == "standard") & (b["n"] <= 5000))]
    b = b.sort_values("n")
    x0, y0, w, h = 80.0, TOP2, 28.0, H2
    ax = cv.axes(x0, y0, w, h)
    fs.clean(ax)
    ax.plot(b["n"], b["t"], color=pal.tint(pal.FM, 0.45), lw=0.8, zorder=2)
    for r in b.itertuples():
        marker, name = PATH[r.regime_used[:7]]
        ax.plot([r.n, r.n], [r.t_min, r.t_max], color=pal.tint(pal.FM, 0.45), lw=0.6, zorder=2, solid_capstyle="butt")
        ax.scatter([r.n], [r.t], marker=marker, s=10 if marker == "o" else 8, color=pal.FM, edgecolors=pal.WHITE,
                   linewidths=0.3, zorder=3)
        SD.add("d", "FastMedoids, default routing", n=int(r.n), time_s=float(r.t), time_s_min=float(r.t_min),
               time_s_max=float(r.t_max), solver_path=name)
    t = D.scaling_tracks()
    forced = t[(t["track"] == "d_scaling_high_d") & (t["device"] == "cpu") & (t["n"] == 25000) & (t["d"] == 16)].iloc[0]
    ax.scatter([25000], [forced["mean_time_s"]], marker="s", s=9, facecolors=pal.WHITE, edgecolors=pal.FM,
               linewidths=0.8, zorder=4)
    SD.add("d", "FastMedoids, large-n path forced", n=25000, time_s=float(forced["mean_time_s"]),
           solver_path=PATH["regime2"][1])
    log_axis(ax, "x", [1e3, 1e4, 1e5, 1e6], ["1,000", "10k", "100k", "1M"], (330, 1.6e6))
    log_axis(ax, "y", [0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"], (0.006, 16))
    ax.set_xlabel("Points n", labelpad=0.8)
    ylab(cv, 71.0, y0, h, "FastMedoids time (s)")
    yk = y0 + h + 9.0
    cv.key(70.0, yk, [([{"kind": "mark", "s": 10, "marker": "o", "fc": pal.FM, "ec": pal.FM}], PATH["regime1"][1]),
                      ([{"kind": "mark", "s": 8, "marker": "s", "fc": pal.FM, "ec": pal.FM}], PATH["regime2"][1])], gap=2.2)
    cv.key(70.0, yk + 3.3, [([{"kind": "mark", "s": 9, "marker": "s", "fc": pal.WHITE, "ec": pal.FM, "lw": 0.8}],
                             "n = 25,000 forced onto it")])
    fm25 = b[b["n"] == 25000].iloc[0]
    return dict(default_25k_s=round(float(fm25["t"]), 3), forced_25k_s=round(float(forced["mean_time_s"]), 3),
                default_100k_s=round(float(b[b["n"] == 100000]["t"].iloc[0]), 3))


def panel_e(cv):
    cv.letter(113.0, R2, "e", "Certified mode")
    a = D.ablations()
    x0, y0, w, h = 123.1, TOP2, 15.5, H2
    ax = cv.axes(x0, y0, w, h)
    fs.clean(ax)
    out = []
    for tag in ("gaussian_blobs", "bimodal_70_30_outliers"):
        q = a[(a["ablation_id"] == "A3") & (a["dataset_tag"] == tag) & (a["n"] == 5000)]
        p0 = q[q["variant"] == "A3_auto_full"].iloc[0]
        p1 = q[q["variant"] == "A3_certified_full"].iloc[0]
        pts = [(float(np.median(p["seed_times"])), 100.0 * float(p["duality_gap"]) / float(p["mean_td"])) for p in (p0, p1)]
        ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], color=pal.tint(pal.FM, 0.5), lw=0.8, zorder=2)
        ax.scatter(*pts[0], s=10, facecolors=pal.WHITE, edgecolors=pal.FM, linewidths=0.7, zorder=3)
        ax.scatter(*pts[1], s=10, color=pal.FM, linewidths=0, zorder=3)
        out.append((tag, pts))
        SD.add("e", tag.replace("_", " "), default_time_s=pts[0][0], default_dual_gap_percent_of_loss=pts[0][1],
               certified_time_s=pts[1][0], certified_dual_gap_percent_of_loss=pts[1][1])
    log_axis(ax, "x", [0.1, 1, 10], ["0.1", "1", "10"], (0.08, 12))
    log_axis(ax, "y", [0.1, 1, 10, 100], ["0.1", "1", "10", "100"], (0.04, 200))
    ax.set_xlabel("Time (s)", labelpad=0.8)
    ylab(cv, 114.6, y0, h, "Duality gap (% of loss)")
    ax.annotate("default", xy=out[0][1][0], xytext=(4, 0), textcoords="offset points", ha="left", va="center",
                fontsize=fs.PT_SMALL, color=pal.TEXT)
    ax.annotate("certified", xy=out[0][1][1], xytext=(-4, 0), textcoords="offset points", ha="right", va="center",
                fontsize=fs.PT_SMALL, color=pal.TEXT)
    return out


def main():
    cv = fs.Canvas(fs.FULL, TOP2 + H2 + 9.0 + 3.3 + 2.4)
    overhead = panel_a(cv)
    spread = panel_b(cv)
    variants = panel_c(cv)
    path = panel_d(cv)
    cert = panel_e(cv)
    SD.source(*[bench(f"results_{s}_records.csv") for s in D.SUITES_8T], bench("results_ablations.json"),
              bench("results_ablations_scaling.csv"))
    finish(cv, "SupplementaryFig4", SD, kind="supplementary")
    return dict(first_call_overhead=overhead, session_spread_max_median=spread, variants=variants, solver_path=path,
                certified=cert)


if __name__ == "__main__":
    import pprint
    pprint.pprint(main(), width=140)
