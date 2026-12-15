# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Figure 1 (139.7 x 71 mm) - what was benchmarked and how every method fared.

  a  the 98 distinct eight-thread instances in the (n, k) plane; marker = solver path FastMedoids took; shading =
     its dispatch regions (high k: k >= min(250, sqrt n) and n > 500; large n: n > 25,000); the charcoal bar marks the
     range in which the matrix-based methods (FasterPAM, FastPAM1, PAM, Alternating) were run (n <= 5,000, a harness
     cutoff; PAM n <= 2,000)
  b  outcome of all 416 benchmark runs (98 instances x 3 or 5 seeds) for each of the fifteen methods of the
     leaderboard: gap to the best-known loss in four bins, runs that did not finish, runs the method does not apply
     to, and runs it was not given (hatched: the cutoff above, or a suite the harness left the method out of -
     BanditPAM ran in the standard suite only); the number is the share of the 416 runs within 1 %
  c  time relative to FastMedoids on the instances both finished (paired by seed): median and interquartile range
     across instances
A dagger marks a method implemented in this repository (data.IN_HOUSE).
Time is matrix build + solve (first-call overhead of unwarmed baselines excluded); see data.py.
Run: D:/pymol/python.exe paper/src/fig1_overview.py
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
from figlib.common import DAGGER_NOTE, M, bench, colour, finish, fmt_count, label, log_axis, ylab  # noqa: E402

SD = qc.SourceData("Figure1")
METHODS = list(elo.MAIN)                # the fifteen methods of the leaderboard (Fig. 2)
ROW = 3.0                               # row pitch of panels b and c, mm
Y0, H_AX = 6.6, ROW * len(METHODS)      # all three plot areas share top and height
KEY_Y = Y0 + H_AX + 8.6                 # first key row
H_FIG = KEY_Y + 2 * 3.3 + 2.4
# columns (mm): a | b labels, bars, share | c
A_X, A_W = 9.6, 33.0
B_LETTER, B_X, B_W = 47.0, 79.6, 25.0
C_LETTER, C_X, C_W = 112.6, 115.6, 23.0
SEGMENTS = ["g0", "g1", "g2", "g3", "failed", "unsupported", "not_run"]
SEG_COL = dict(pal.GAP, failed=pal.FAILED, unsupported=pal.NOT_APPLICABLE, not_run=pal.WHITE)


def regime_class(regime_used: str) -> str:
    if regime_used.startswith("regime3"):
        return "high_k"
    if regime_used == "regime2_cv_bandit_a3":
        return "refine"
    if regime_used.startswith("regime2"):
        return "coreset"
    return "pam"


PATH_GLYPH = {"pam": ("o", True, 8.0), "coreset": ("s", True, 6.5), "refine": ("s", False, 5.0), "high_k": ("^", True, 9.0)}
PATH_NAME = {"pam": "PAM swaps", "coreset": "Coreset → refine", "refine": "Refine only", "high_k": "High-k split–merge"}


def panel_a(cv):
    cv.letter(0, 0, "a", "Benchmark instances")
    d = D.distinct()
    f = d[d["method"] == D.FM].copy()
    f["path"] = f["regime_used"].map(regime_class)
    x0, w = A_X, A_W
    ax = cv.axes(x0, Y0, w, H_AX)
    fs.clean(ax)
    xlo, xhi, ylo, yhi = 60, 2.2e6, 2.2, 9000
    nn = np.logspace(np.log10(500), np.log10(xhi), 300)
    kcut = np.minimum(250, np.ceil(np.sqrt(nn)))
    ax.fill_between(nn, kcut, yhi, color=pal.REGION_DARK, lw=0, zorder=0)
    big = nn >= 25000
    ax.fill_between(nn[big], ylo, kcut[big], color=pal.REGION, lw=0, zorder=0)
    for (n, k), grp in f.groupby(["n", "k"]):
        cls = [c for c in ("pam", "coreset", "refine", "high_k") if c in set(grp["path"])]
        for j, c in enumerate(cls):
            off = ((len(cls) - 1) / 2 - j) * 0.14                  # vertical dodge (decades) when paths share (n, k)
            marker, filled, s = PATH_GLYPH[c]
            ax.scatter(n, k * 10 ** off, marker=marker, s=s, facecolors=pal.FM if filled else pal.WHITE,
                       edgecolors=pal.WHITE if filled else pal.FM, linewidths=0.3 if filled else 0.7, zorder=3,
                       clip_on=False)
    log_axis(ax, "x", [100, 1e4, 1e6], ["100", "10k", "1M"], (xlo, xhi))
    log_axis(ax, "y", [5, 20, 250, 2000], ["5", "20", "250", "2,000"], (ylo, yhi))
    ax.yaxis.set_minor_locator(__import__("matplotlib").ticker.NullLocator())
    ax.set_xlabel("Points n", labelpad=0.8)
    ylab(cv, 1.6, Y0, H_AX, "Medoids k")
    ax.text(1.7e6, 320, "high k", ha="right", va="bottom", fontsize=fs.PT_SMALL, color=pal.TEXT2)
    ax.text(1.7e6, 3.0, "large n", ha="right", va="bottom", fontsize=fs.PT_SMALL, color=pal.TEXT2)
    # range in which the matrix-based methods were run
    ax.add_patch(Rectangle((xlo, ylo), 5000 - xlo, ylo * 0.16, facecolor=pal.FPAM, edgecolor="none", zorder=4,
                           clip_on=False))
    counts = f["path"].value_counts().to_dict()
    yk = KEY_Y
    cv.key(1.0, yk, [([{"kind": "mark", "s": PATH_GLYPH[c][2], "marker": PATH_GLYPH[c][0],
                        "fc": pal.FM if PATH_GLYPH[c][1] else pal.WHITE, "ec": pal.FM,
                        "lw": 0.3 if PATH_GLYPH[c][1] else 0.7}], PATH_NAME[c]) for c in ("pam", "coreset")], gap=2.0)
    cv.key(1.0, yk + 3.3, [([{"kind": "mark", "s": PATH_GLYPH[c][2], "marker": PATH_GLYPH[c][0],
                              "fc": pal.FM if PATH_GLYPH[c][1] else pal.WHITE, "ec": pal.FM,
                              "lw": 0.3 if PATH_GLYPH[c][1] else 0.7}], PATH_NAME[c]) for c in ("high_k", "refine")],
           gap=2.0)
    cv.key(1.0, yk + 6.6, [([{"kind": "box", "fc": pal.FPAM, "size": 1.4}], "matrix-based methods run (n ≤ 5,000)")])
    for c, n_inst in counts.items():
        SD.add("a", PATH_NAME[c], instances=int(n_inst))
    for r in f.itertuples():
        SD.add("a", "instance", dataset=r.dataset_tag.replace("_", " "), n=int(r.n), k=int(r.k), d=int(r.d),
               metric=r.metric, path=PATH_NAME[r.path])
    return counts


def outcomes():
    """Outcome counts of each method over the same 416 runs (data.run_grid)."""
    r = D.run_grid().copy()
    r["oc"] = [D.run_outcome(a, b) for a, b in zip(r["st"], r["gap"])]
    tab = r[r["method"].isin(METHODS)].pivot_table(index="method", columns="oc", values="n", aggfunc="size",
                                                   fill_value=0)
    tab = tab.reindex(columns=SEGMENTS, fill_value=0).reindex(METHODS)
    assert (tab.sum(axis=1) == tab.sum(axis=1).iloc[0]).all()
    share = tab.div(tab.sum(axis=1), axis=0) * 100
    within1 = share["g0"] + share["g1"]
    order = within1.sort_values(ascending=False, kind="stable").index.tolist()
    return tab, share, within1, order


def panel_b(cv, tab, share, within1, order):
    cv.letter(B_LETTER, 0, "b", "Gap to best-known loss, all runs")
    x0, w = B_X, B_W
    ax = cv.axes(x0, Y0, w, H_AX)
    fs.clean(ax, left=False)
    n = len(order)
    for i, m in enumerate(order):
        y = n - 1 - i
        left = 0.0
        for seg in SEGMENTS:
            v = share.loc[m, seg]
            if v <= 0:
                continue
            ax.add_patch(Rectangle((left, y - 0.3), v, 0.6, facecolor=SEG_COL[seg], edgecolor=pal.WHITE, linewidth=0.3,
                                   zorder=2))
            if seg == "not_run":
                ax.add_patch(Rectangle((left, y - 0.3), v, 0.6, facecolor="none", edgecolor=pal.NOT_RUN_HATCH,
                                       linewidth=0.0, hatch="//////", zorder=3))
            left += v
        cv.text(x0 - 1.0, Y0 + (i + 0.5) / n * H_AX, label(m), size=fs.PT_SMALL, ha="right", va="center",
                fontweight="bold" if m == D.FM else "normal")
        cv.text(x0 + w + 4.6, Y0 + (i + 0.5) / n * H_AX, f"{within1[m]:.0f}", size=fs.PT_SMALL, ha="right", va="center",
                fontweight="bold" if m == D.FM else "normal")
        SD.add("b", label(m), runs=int(tab.loc[m].sum()), **{f"runs {s.replace('_', ' ')}": int(tab.loc[m, s]) for s in SEGMENTS},
               within_1_percent_share=round(float(within1[m]), 2))
    cv.text(x0 + w + 4.6, Y0 - 1.7, "≤1%", size=fs.PT_SMALL, ha="right", va="center")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Runs (%)", labelpad=0.8)
    yk = KEY_Y
    xk = B_LETTER + 1.0
    cv.key(xk, yk, [([{"kind": "box", "fc": pal.GAP[b], "size": 1.5}], pal.GAP_LABEL[b]) for b in ("g0", "g1", "g2", "g3")],
           gap=1.8)
    xh = cv.key(xk, yk + 3.3, [([{"kind": "box", "fc": pal.FAILED, "size": 1.5}], "did not finish"),
                               ([{"kind": "box", "fc": pal.NOT_APPLICABLE, "size": 1.5}], "not applicable")], gap=1.8) + 1.8
    # hatched key box for 'not run'
    cv.box(xh, yk + 3.3 - 0.75, 1.5, 1.5, pal.WHITE, ec=pal.NOT_RUN_HATCH, lw=0.25, hatch="//////")
    cv.text(xh + 2.3, yk + 3.3, "not run", size=fs.PT_SMALL, ha="left", va="center")
    cv.text(xk, yk + 6.6, DAGGER_NOTE, size=fs.PT_SMALL, ha="left", va="center")


def panel_c(cv, order):
    cv.letter(C_LETTER, 0, "c", "Relative time")
    x0, w = C_X, C_W
    ax = cv.axes(x0, Y0, w, H_AX)
    fs.clean(ax, left=False)
    n = len(order)
    ax.axvline(1, color=pal.TEXT2, lw=0.45, ls=(0, (2, 1.5)), zorder=1)
    out = {}
    for i, m in enumerate(order):
        y = n - 1 - i
        if m == D.FM:
            ax.scatter([1], [y], zorder=3, **{k: v for k, v in dict(marker="o", s=10, facecolors=pal.FM,
                                                                   edgecolors=pal.WHITE, linewidths=0.3).items()})
            continue
        p = D.paired(m)
        q1, med, q3 = np.percentile(p["time_ratio"], [25, 50, 75])
        col = colour(m)
        ax.plot([q1, q3], [y, y], color=pal.tint(col, 0.25), lw=0.9, solid_capstyle="butt", zorder=2)
        _, c, marker, filled = M[m]
        ax.scatter([med], [y], marker=marker, s=10, facecolors=c if filled else pal.WHITE,
                   edgecolors=pal.WHITE if filled else c, linewidths=0.3 if filled else 0.7, zorder=3)
        out[m] = (float(q1), float(med), float(q3), int(len(p)))
        SD.add("c", label(m), instances=int(len(p)), time_ratio_q1=float(q1), time_ratio_median=float(med),
               time_ratio_q3=float(q3))
    log_axis(ax, "x", [0.1, 1, 10, 100], ["0.1", "1", "10", "100"], (0.04, 160))
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xlabel("Time ÷ FastMedoids", labelpad=0.8)
    cv.text(x0 + 0.3, Y0 - 1.7, "faster", size=fs.PT_SMALL, ha="left", va="center", color=pal.TEXT2)
    cv.text(x0 + w, Y0 - 1.7, "slower", size=fs.PT_SMALL, ha="right", va="center", color=pal.TEXT2)
    return out


def main():
    cv = fs.Canvas(fs.FULL, H_FIG)
    counts = panel_a(cv)
    tab, share, within1, order = outcomes()
    panel_b(cv, tab, share, within1, order)
    times = panel_c(cv, order)
    SD.source(*[bench(f"results_{s}_records.csv") for s in D.SUITES_8T])
    finish(cv, "Figure1", SD)
    return counts, {m: round(float(within1[m]), 1) for m in order}, times


if __name__ == "__main__":
    import pprint
    pprint.pprint(main(), width=150)
