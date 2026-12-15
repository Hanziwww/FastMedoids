# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Figure 3 (139.7 x 128 mm) - where the lead comes from. Six panels on one grid: two list panels in the left
column, four trajectory panels with identical plot areas in the middle and right columns.

  a  rating gap to FastMedoids of each of the other fourteen leaderboard methods within each problem class (Elo
     fitted on the games of that class only; classes overlap; inst. = instances). Small n: n <= 5,000; large n:
     n >= 100,000; large k: k >= 250; not L2: Manhattan, Chebyshev or precomputed. Marks that would overlap are
     moved apart vertically. A cross at the left edge is a method that lost every game of the class because it
     cannot run there (matrix beyond the memory cap, or dissimilarity not supported); a method without a game in a
     class (BanditPAM on real and stress data) has no mark.
  b, c  loss against time as n grows, on Covtype (10k to 1M; rows beyond 581,012 are jittered copies) and on planted
     blobs (500 to 1M); k = 20, Euclidean. Each method is one path: thin and pale at the smallest n, thick and solid
     with the method's marker at the largest; dots are the measured sizes. Down and left is better.
  e, f  the same plane as k grows: planted blobs (n = 25,000; k = 20 to 5,000) and real geospatial points
     (n = 434,874; k = 200 and 2,000). A cross on the dashed line is a method that did not finish k = 2,000 within
     the 120 s limit.
  d  solve time with one component removed over time with it, on instances that take that solver path by default;
     a printed percentage is the loss increase without the component.
A path is drawn for every leaderboard method that finished at least three sizes of a sweep (both sizes in f);
matrix-based methods ran only n <= 5,000 and BanditPAM only the standard suite, so they appear in c or not at all.
k-means++ seeding + snap (e) and faiss k-means + snap (f) stand in where k-means + snap was not run or did not
finish. A dagger marks a method implemented in this repository.
Times are matrix build + solve, medians over seeds; the gap is to the best loss any method found. Panel c joins the
standard, scaling and large suites (sessions differ by up to 2x in time, Supplementary Fig. 4b).
Run: D:/pymol/python.exe paper/src/fig3_evidence.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import elo  # noqa: E402
import supp5_ablations as abl  # noqa: E402
from figlib import figstyle as fs, palette as pal, qc  # noqa: E402
from figlib.common import DAGGER_NOTE, M, bench, comet, finish, gap_axis, key_mark, label, log_axis, ylab  # noqa: E402

SD = qc.SourceData("Figure3")
DASH = (0, (2, 1.5))
# Layout grid (mm): three columns, two rows, every plot area AX_H tall; the four trajectory panels share AX_W.
AX_H = 40.0
R1, R2 = 0.0, 56.5                      # row tops (panel letters)
TOP1, TOP2 = R1 + 6.6, R2 + 6.6
C1_LETTER, C1_LAB, C1_AX, C1_W = 0.0, 27.0, 28.0, 24.5
AX_W = 30.0
C2_LETTER, C2_AX = 57.0, 68.5
C3_LETTER, C3_AX = 102.6, 108.6
# trajectory panels: identical plot areas, ranges fitted to each panel's data (time in s, gap in %)
T_AXES = {
    "b": dict(xlim=(0.011, 32.0), xticks=[0.1, 1, 10], ylim=(-0.5, 34.0), yticks=(0, 1, 10)),
    "c": dict(xlim=(0.004, 300.0), xticks=[0.01, 0.1, 1, 10, 100], ylim=(-0.5, 40.0), yticks=(0, 1, 10)),
    "e": dict(xlim=(0.016, 95.0), xticks=[0.1, 1, 10], ylim=(-0.5, 520.0), yticks=(0, 1, 10, 100)),
    "f": dict(xlim=(1.1, 175.0), xticks=[10, 100], ylim=(-0.5, 75.0), yticks=(0, 1, 10)),
}
LIMIT_S = 120.0
MIN_SIZES = 3                           # a path needs this many finished sizes of a sweep

ROSTER = list(elo.MAIN)                 # the fifteen leaderboard methods, FastMedoids first
A_METHODS = [m for m in ROSTER if m != D.FM]
CLASS_NAME = {"All": "All", "n ≤ 5k": "Small n", "n ≥ 100k": "Large n", "k ≥ 250": "Large k", "Not L2": "Not L2",
              "Real": "Real data", "Stress": "Stress tests"}
STAND_INS = ["faiss_kmeans_snap", "kmeans_plus_snap"]


def rank_order(methods):
    """Leaderboard order (best first); stand-ins after the roster."""
    rank = {m: i for i, m in enumerate(elo.leaderboard()["method"])}
    return sorted(methods, key=lambda m: rank.get(m, 99))


def dodge(xs, width):
    """Levels 0, +1, -1, +2, ... such that marks closer than `width` in x do not share a level; the first entry
    (FastMedoids) keeps level 0."""
    levels, placed = {}, []
    for i in [0] + sorted(range(1, len(xs)), key=lambda j: -xs[j]):
        for lev in (0, 1, -1, 2, -2, 3, -3):
            if all(abs(xs[i] - xs[j]) >= width or levels[j] != lev for j in placed):
                break
        levels[i] = lev
        placed.append(i)
    return [levels[i] for i in range(len(xs))]


def panel_a(cv):
    cv.letter(C1_LETTER, R1, "a", "Rating gap by problem class")
    bc = elo.by_class()
    ax = cv.axes(C1_AX, TOP1, C1_W, AX_H)
    fs.clean(ax, left=False)
    ax.axvline(0, color=pal.FM, lw=0.6, zorder=1)
    n = len(CLASS_NAME)
    lo, hi, rail = -1290.0, 90.0, -1235.0
    mark_w = 1.15 / (C1_W / (hi - lo))                 # one marker width in Elo
    step = 0.9 / (AX_H / n)                            # vertical dodge of 0.9 mm, in rows
    out = {}
    for i, (cls, name) in enumerate(CLASS_NAME.items()):
        y = n - 1 - i
        q = bc[bc["cls"] == cls].set_index("method")
        fm = float(q.loc[D.FM, "elo"])
        cv.text(C1_LAB - 5.2, TOP1 + (i + 0.5) / n * AX_H, name, size=fs.PT_SMALL, ha="right", va="center")
        cv.text(C1_LAB, TOP1 + (i + 0.5) / n * AX_H, str(int(q["instances"].iloc[0])), size=fs.PT_SMALL, ha="right",
                va="center", color=pal.TEXT2)
        played = [m for m in A_METHODS if q.loc[m, "games"] > 0]
        stuck = [m for m in played if q.loc[m, "win_rate"] == 0]
        shown = [m for m in played if m not in stuck]
        gaps = [float(q.loc[m, "elo"]) - fm for m in shown]
        levels = dodge([0.0] + gaps, mark_w)[1:]
        ax.plot([min(gaps), 0], [y, y], color=pal.RULE, lw=0.35, zorder=0)
        for j, m in enumerate(stuck):
            off = (j - (len(stuck) - 1) / 2) * step
            ax.scatter([rail], [y + off], marker="x", s=7, color=M[m][1], linewidths=0.8, zorder=3, clip_on=False)
        for m, gap, lev in zip(shown, gaps, levels):
            _, col, marker, filled = M[m]
            ax.scatter([gap], [y + lev * step], marker=marker, s=8, zorder=3, facecolors=col if filled else pal.WHITE,
                       edgecolors=pal.WHITE if filled else col, linewidths=0.3 if filled else 0.7)
        ax.scatter([0], [y], marker="o", s=11, color=pal.FM, edgecolors=pal.WHITE, linewidths=0.3, zorder=4)
        table = {label(m): (None if m not in played else ("lost every game" if m in stuck else
                                                         round(float(q.loc[m, "elo"]) - fm, 1))) for m in A_METHODS}
        best = max(zip(gaps, shown))
        out[name] = dict(instances=int(q["instances"].iloc[0]), runner_up=label(best[1]), runner_up_gap=round(best[0], 1),
                         fastmedoids_win_percent=round(float(q.loc[D.FM, "win_rate"]), 1),
                         cannot_run=[label(m) for m in stuck],
                         no_games=[label(m) for m in A_METHODS if m not in played])
        SD.add("a", name, instances=int(q["instances"].iloc[0]),
               fastmedoids_win_percent=round(float(q.loc[D.FM, "win_rate"]), 1),
               **{f"gap {k}": ("no game" if v is None else v) for k, v in table.items()})
    cv.text(C1_LAB, TOP1 - 1.7, "inst.", size=fs.PT_SMALL, ha="right", va="center", color=pal.TEXT2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks([-1000, -500, 0])
    ax.set_xticklabels([f"{fs.MINUS}1,000", f"{fs.MINUS}500", "0"])
    ax.set_xlabel("Elo relative to FastMedoids", labelpad=0.8)
    return out


def traj_axes(cv, letter, x0, y0, ylabel_x=None):
    ax = cv.axes(x0, y0, AX_W, AX_H)
    fs.clean(ax)
    spec = T_AXES[letter]
    log_axis(ax, "x", spec["xticks"], [f"{t:g}" for t in spec["xticks"]], spec["xlim"])
    gap_axis(ax, "y", linthresh=1.0, ticks=spec["yticks"], lim=spec["ylim"], linscale=0.9)
    ax.set_xlabel("Time (s)", labelpad=0.8)
    if ylabel_x is not None:
        ylab(cv, ylabel_x, y0, AX_H, "Loss above best-known (%)")
    return ax


def ends(ax, x, y, text, dx=0.0, dy=-3.6, ha="center", va="top"):
    """Name one end of the FastMedoids path with its n or k."""
    ax.annotate(text, xy=(x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=fs.PT_SMALL,
                color=pal.TEXT2, zorder=7)


def sweep_methods(rows, axis, extra=()):
    """Leaderboard methods (and the given stand-ins) with at least MIN_SIZES finished sizes, weakest first so
    that the stronger paths are drawn on top."""
    ok = rows[rows["st"].eq(D.OK)]
    cnt = ok.groupby("method")[axis].nunique()
    keep = [m for m in ROSTER + list(extra) if cnt.get(m, 0) >= MIN_SIZES]
    return rank_order(keep)[::-1]


def sweep_panel(cv, letter, title, x_letter, x0, y0, rows, axis, labels, extra=(), ylabel_x=None):
    cv.letter(x_letter, y0 - 6.6, letter, title)
    ax = traj_axes(cv, letter, x0, y0, ylabel_x)
    out = {}
    for m in sweep_methods(rows, axis, extra):
        q = rows[(rows["method"] == m) & rows["st"].eq(D.OK)].sort_values(axis)
        comet(ax, m, q["t"].to_numpy(), q["gap"].to_numpy(), 6 if m == D.FM else 3)
        for r in q.itertuples():
            SD.add(letter, label(m), **{axis: int(getattr(r, axis))}, time_s=float(r.t), time_s_min=float(r.t_min),
                   time_s_max=float(r.t_max), gap_percent=float(r.gap), gap_percent_max=float(r.gap_max),
                   suite=r.suite)
        out[m] = dict(values=q[axis].tolist(), t=q["t"].round(3).tolist(), gap=q["gap"].round(2).tolist())
        if m == D.FM:
            near_edge = q["t"].iloc[0] < 3.5 * T_AXES[letter]["xlim"][0]
            ends(ax, q["t"].iloc[0], q["gap"].iloc[0], labels[0], dx=-1.5 if near_edge else 0.0,
                 ha="left" if near_edge else "center")
            ends(ax, q["t"].iloc[-1], q["gap"].iloc[-1], labels[1])
    return ax, out


def panel_b(cv):
    c = D.cells()
    rows = c[(c["suite"] == "scaling") & (c["regime_tag"] == "scale_n_real")]
    ax, out = sweep_panel(cv, "b", "As n grows: Covtype", C2_LETTER, C2_AX, TOP1, rows, "n", ("n = 10k", "1M"),
                          ylabel_x=C2_LETTER + 2.2)
    ax.annotate("", xy=(0.014, -0.3), xytext=(0.034, 0.8), zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=pal.TEXT2, lw=0.5, mutation_scale=4.5, shrinkA=0, shrinkB=0))
    ax.text(0.04, 0.86, "better", fontsize=fs.PT_SMALL, color=pal.TEXT2, ha="left", va="center")
    return out


def blobs_by_n():
    """Planted blobs, k = 20, d = 16, Euclidean, at every n any suite ran: one row per (method, n), taken from the
    scaling suite's n sweep where it has the size, otherwise from the standard suite, otherwise from the large one."""
    c = D.cells()
    b = c[(c["dataset_tag"] == "gaussian_blobs") & (c["k"] == 20) & (c["d"] == 16) & (c["metric"] == "euclidean")]
    b = b[((b["suite"] == "scaling") & (b["regime_tag"] == "scale_n")) | b["suite"].isin(["standard", "large"])].copy()
    b["_pri"] = b["suite"].map({"scaling": 0, "standard": 1, "large": 2})
    return b.sort_values("_pri").drop_duplicates(["method", "n"], keep="first").drop(columns="_pri")


def panel_c(cv):
    return sweep_panel(cv, "c", "As n grows: planted blobs", C3_LETTER, C3_AX, TOP1, blobs_by_n(), "n",
                       ("n = 500", "1M"))[1]


def panel_e(cv):
    c = D.cells()
    rows = c[(c["suite"] == "scaling") & (c["regime_tag"] == "scale_k")]
    return sweep_panel(cv, "e", "As k grows: planted blobs", C2_LETTER, C2_AX, TOP2, rows, "k", ("k = 20", "5k"),
                       extra=["kmeans_plus_snap"], ylabel_x=C2_LETTER + 2.2)[1]


def panel_f(cv):
    cv.letter(C3_LETTER, R2, "f", "As k grows: geospatial")
    ax = traj_axes(cv, "f", C3_AX, TOP2)
    c = D.cells()
    g = c[c["dataset_tag"].str.startswith("geospatial") & (c["metric"] == "euclidean")]
    ax.axvline(LIMIT_S, color=pal.TEXT2, lw=0.45, ls=DASH, zorder=1)
    out, absent = {}, []
    stalled = 0
    for m in rank_order(ROSTER + ["faiss_kmeans_snap"])[::-1]:
        a = g[(g["method"] == m) & (g["k"] == 200)]
        b = g[(g["method"] == m) & (g["k"] == 2000)]
        if not len(a) or a.iloc[0]["st"] != D.OK:              # not run here, or did not finish even k = 200
            absent.append((label(m), "not run" if not len(a) else str(a.iloc[0]["st"])))
            continue
        a, b = a.iloc[0], b.iloc[0]
        z = 6 if m == D.FM else 3
        done = b["st"] == D.OK
        if done:
            comet(ax, m, [a["t"], b["t"]], [a["gap"], b["gap"]], z)
        else:                                   # did not finish k = 2,000: glyph at k = 200, cross at the time limit
            comet(ax, m, [a["t"], LIMIT_S], [a["gap"], a["gap"]], z, head=False)
            _, col, marker, filled = M[m]
            ax.scatter(a["t"], a["gap"], marker=marker, s=9, zorder=z + 1, facecolors=col if filled else pal.WHITE,
                       edgecolors=pal.WHITE if filled else col, linewidths=0.3 if filled else 0.8)
            ax.scatter(LIMIT_S, a["gap"], marker="x", s=11, color=col, linewidths=0.9, zorder=z + 1, clip_on=False)
            stalled += 1
        SD.add("f", label(m), k200_time_s=float(a["t"]), k200_gap_percent=float(a["gap"]), k2000_status=str(b["st"]),
               k2000_time_s=float(b["t"]) if done else None, k2000_gap_percent=float(b["gap"]) if done else None)
        out[m] = dict(k200=(round(float(a["t"]), 2), round(float(a["gap"]), 2)),
                      k2000=(round(float(b["t"]), 2), round(float(b["gap"]), 2)) if done else str(b["st"]))
        if m == D.FM:
            ends(ax, a["t"], a["gap"], "k = 200", dx=-3.0, dy=2.0, ha="right", va="center")
            ends(ax, b["t"], b["gap"], "2k")
    for name, why in absent:
        SD.add("f", name, k200_status=why)
    out["no path"] = absent
    return out


D_ROWS = ["High-k solver", "L∞ branch-and-bound", "Centered single precision", "Snapping", "Dual bridge",
          "Adaptive continuation", "Trap escape", "Bandit sub-steps", "Bipartite PAM", "Boosted seeding",
          "Bandit refinement", "Split–merge teleport", "kNN-restricted swaps"]


def panel_d(cv):
    cv.letter(C1_LETTER, R2, "d", "What each component buys")
    recs = [r for r in abl.table() if r["default"]]
    ax = cv.axes(C1_AX, TOP2, C1_W, AX_H)
    fs.clean(ax, left=False)
    ax.axvline(1, color=pal.TEXT2, lw=0.45, ls=DASH, zorder=1)
    n = len(D_ROWS)
    out = {}
    for i, row in enumerate(D_ROWS):
        pts = sorted([r for r in recs if r["row"] == row], key=lambda q: q["ratio"])
        assert pts, row
        cv.text(C1_LAB, TOP2 + (i + 0.5) / n * AX_H, row, size=fs.PT_SMALL, ha="right", va="center")
        offs = np.linspace(-0.26, 0.26, len(pts)) if len(pts) > 1 else [0.0]
        worst = max(p["dloss"] for p in pts)
        for off, p in zip(offs, pts):
            y = n - 1 - i - off
            helps = p["dloss"] > abl.LOSS_EPS or p["ratio"] >= 1.1
            col = pal.FM if helps else pal.MUTED
            ax.plot([p["lo"], p["hi"]], [y, y], color=pal.tint(col, 0.35), lw=0.8, solid_capstyle="butt", zorder=2)
            ax.scatter([p["ratio"]], [y], s=7, color=col, linewidths=0, zorder=3)
            SD.add("d", row, instance=p["work"], time_ratio=round(p["ratio"], 4), time_ratio_min=round(p["lo"], 4),
                   time_ratio_max=round(p["hi"], 4), loss_change_percent=round(p["dloss"], 4), helps=bool(helps))
        if worst > abl.LOSS_EPS:
            txt = f"+{worst:.0f}%" if worst >= 20 else f"+{worst:.1f}%"
            ax.text(30.0, n - 1 - i, txt, ha="right", va="center", fontsize=fs.PT_SMALL, color=pal.TEXT)
        out[row] = [round(p["ratio"], 2) for p in pts]
    ax.set_ylim(-0.6, n - 0.4)
    log_axis(ax, "x", [1, 10], ["1", "10"], (0.36, 32))
    ax.set_xlabel("Time without ÷ with", labelpad=0.8)
    return out


KEY_ROWS = 3


def keys(cv, y):
    """Three rows naming every method drawn (leaderboard order, then the two stand-ins), filled to the width of the
    figure, and one row on how to read the paths, the crosses and the component dots."""
    items = [([key_mark(m, 8)], label(m)) for m in rank_order(ROSTER) + STAND_INS]
    gap = 2.6
    width = [fs.text_width(lab, fs.PT_SMALL) + 8 ** 0.5 * 25.4 / 72 + 0.8 + gap for _, lab in items]
    n = len(items)
    def spread(i, j):                                  # longest row first, then how unequal the rows are
        w = [sum(width[:i]), sum(width[i:j]), sum(width[j:])]
        return (round(max(w), 1), max(w) - min(w))
    i, j = min(((i, j) for i in range(1, n - 1) for j in range(i + 1, n)), key=lambda ij: spread(*ij))
    rows = [items[:i], items[i:j], items[j:]]
    for i, row in enumerate(rows):
        end = cv.key(1.0, y + 3.4 * i, row, gap=gap)
        fs.fits(end, fs.FULL - 0.5, f"key row {i + 1}")
    # last row: how to read the figure
    x, yy = 1.0, y + 3.4 * len(rows)
    for i, (lw, f) in enumerate(((0.35, 0.6), (0.65, 0.3), (1.0, 0.0))):
        cv.line([x + i * 1.6, x + (i + 1) * 1.6], [yy, yy], colour=pal.tint(pal.TEXT2, f), lw=lw)
    cv.mark(x + 4.8, yy, s=9, marker="o", fc=pal.TEXT2, ec=pal.TEXT2, lw=0.0)
    x += 6.6
    t = "smallest to largest n or k"
    cv.text(x, yy, t, size=fs.PT_SMALL, ha="left", va="center")
    x += fs.text_width(t, fs.PT_SMALL) + 2.6
    cv.mark(x + 1.0, yy, s=10, marker="x", fc=pal.TEXT2, ec=pal.TEXT2, lw=0.8)
    t = "cannot run (a), over 120 s (f)"
    cv.text(x + 2.8, yy, t, size=fs.PT_SMALL, ha="left", va="center")
    x += 2.8 + fs.text_width(t, fs.PT_SMALL) + 2.6
    x = cv.key(x, yy, [([{"kind": "mark", "s": 7, "fc": pal.FM, "ec": pal.FM}], "helps (d)"),
                       ([{"kind": "mark", "s": 7, "fc": pal.MUTED, "ec": pal.MUTED}], "no benefit (d)")], gap=2.2) + 2.6
    cv.text(x, yy, DAGGER_NOTE, size=fs.PT_SMALL, ha="left", va="center")


def main():
    cv = fs.Canvas(fs.FULL, TOP2 + AX_H + 10.2 + 3.4 * KEY_ROWS + 2.6)
    out = dict(a=panel_a(cv), b=panel_b(cv), c=panel_c(cv), d=panel_d(cv), e=panel_e(cv), f=panel_f(cv))
    keys(cv, TOP2 + AX_H + 10.2)
    SD.source(*[bench(f"results_{s}_records.csv") for s in D.SUITES_8T], bench("results_ablations.json"))
    finish(cv, "Figure3", SD)
    return out


if __name__ == "__main__":
    import pprint
    pprint.pprint(main(), width=150, compact=True)
