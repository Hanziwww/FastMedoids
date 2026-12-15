# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Figure 2 (139.7 x 120 mm) - FastMedoids on a k-medoids leaderboard.

Aggregate Elo ratings from every pairwise game between the fifteen published algorithms of the benchmark on its 98
instances (elo.py: the lower loss wins, losses within 0.1 % draw, a method that cannot finish an instance loses
it; Bradley-Terry fit, mean rating 1000, 95 % bootstrap interval over instances). A dagger marks a method
implemented in this repository; BanditPAM and BanditPAM++ are budget-limited reimplementations and BanditPAM was
run on 24 instances only.

  a  leaderboard: rating with its interval; Elo, share of games won (draws count half) and share of the 416
     benchmark runs the method finished
  b  head-to-head, on the rows of panel a: share of games the row method wins against the column method (column
     numbers = ranks; the diagonal carries each method's marker; hatched = the pair never met)
  c  rating against year of first publication; the line is the best rating to date (the state of the art);
     numbers are the ranks of panel a
  d  rating against run time relative to FastMedoids (median over shared instances); the line is the Pareto
     frontier (no other method is both higher rated and faster); marker area = share of runs finished
Panels a and b share their rows, panels c and d their rating axis.
Run: D:/pymol/python.exe paper/src/fig2_leaderboard.py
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
from figlib.common import DAGGER_NOTE, M, bench, finish, log_axis, tag_points, ylab  # noqa: E402

SD = qc.SourceData("Figure2")
DASH = (0, (2, 1.5))
# Layout grid (mm). Two blocks share one split in both rows: the leaderboard and the time line on the left, the
# head-to-head matrix and the run-time plot on the right, the two right-hand plot areas equally wide.
ROW = 3.0                                 # leaderboard row = matrix cell
N = len(elo.MAIN)
H_A = ROW * N
TOP_A = 9.6                               # top of the leaderboard rows and of the matrix
RB = TOP_A + H_A + 13.0                   # panel letters of the second row
TOP_B, AX_H = RB + 7.0, 38.0
X_LEFT = 12.0                             # left edge of the time-line plot area
X_BAR, W_BAR = 33.5, 22.5                 # rating axis of the leaderboard
X_ELO, X_WIN, X_SPLIT_L = 62.8, 70.6, 79.6    # right edges of the three number columns; end of the left block
X_LETTER_R, X_AX_R, X_RIGHT = 83.2, 93.6, 138.6
ELO_LIM = (540, 1480)
ELO_TICKS = [600, 800, 1000, 1200, 1400]
ELO_LABELS = ["600", "800", "1,000", "1,200", "1,400"]


def glyph(ax, m, x, y, s=10.0, z=4):
    _, col, marker, filled = M[m]
    ax.scatter([x], [y], marker=marker, s=s, zorder=z, facecolors=col if filled else pal.WHITE,
               edgecolors=pal.WHITE if filled else col, linewidths=0.3 if filled else 0.7, clip_on=False)


def panel_a(cv, t):
    cv.letter(0, 0, "a", "Leaderboard")
    n = len(t)
    ax = cv.axes(X_BAR, TOP_A, W_BAR, H_A)
    fs.clean(ax, left=False)
    ax.axvline(1000, color=pal.TEXT2, lw=0.45, ls=DASH, zorder=1)
    cols = [(X_ELO, "Elo"), (X_WIN, "Win %"), (X_SPLIT_L, "Done %")]
    for xc, name in cols:
        cv.text(xc, TOP_A - 1.7, name, size=fs.PT_SMALL, ha="right", va="center")
    for i, r in enumerate(t.itertuples()):
        y = n - 1 - i
        yy = TOP_A + (i + 0.5) * ROW
        fm = r.method == D.FM
        _, col, marker, filled = M[r.method]
        cv.text(3.2, yy, str(i + 1), size=fs.PT_SMALL, ha="right", va="center", color=pal.TEXT2)
        cv.mark(5.4, yy, s=9.0, marker=marker, fc=col if filled else pal.WHITE, ec=col, lw=0.3 if filled else 0.7)
        cv.text(7.4, yy, r.label, size=fs.PT_SMALL, ha="left", va="center", fontweight="bold" if fm else "normal")
        ax.plot([r.lo, r.hi], [y, y], color=pal.tint(col, 0.3), lw=0.9, solid_capstyle="butt", zorder=2)
        ax.scatter([r.elo], [y], s=7, color=col, linewidths=0, zorder=4)
        for (xc, _), v in zip(cols, (r.elo, r.win_rate, r.solved)):
            cv.text(xc, yy, f"{v:,.0f}", size=fs.PT_SMALL, ha="right", va="center",
                    fontweight="bold" if fm else "normal")
        SD.add("a", r.label, rank=i + 1, elo=round(float(r.elo), 1), elo_low=round(float(r.lo), 1),
               elo_high=round(float(r.hi), 1), win_share_percent=round(float(r.win_rate), 1),
               games=round(float(r.games), 1), instances_run=int(r.instances),
               runs_finished_percent_of_416=round(float(r.solved), 1))
    ax.set_xlim(*ELO_LIM)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks([600, 1000, 1400])
    ax.set_xticklabels(["600", "1,000", "1,400"])
    ax.set_xlabel("Elo rating", labelpad=0.8)
    cv.text(1.0, TOP_A + H_A + 7.2, DAGGER_NOTE, size=fs.PT_SMALL, ha="left", va="center")


def panel_b(cv, t):
    cv.letter(X_LETTER_R, 0, "b", "Head-to-head")
    methods = tuple(t["method"])
    P, G = elo.win_matrix(methods)
    n = len(methods)
    x0, y0 = X_AX_R, TOP_A
    ax = cv.axes(x0, y0, ROW * n, ROW * n)
    ax.set_axis_off()
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    cmap = pal.DIVERGING
    for i in range(n):
        cv.text(x0 - 1.0, y0 + (i + 0.5) * ROW, str(i + 1), size=fs.PT_SMALL, ha="right", va="center", color=pal.TEXT2)
        cv.text(x0 + (i + 0.5) * ROW, y0 - 1.7, str(i + 1), size=fs.PT_SMALL, ha="center", va="center", color=pal.TEXT2)
        glyph(ax, methods[i], i + 0.5, i + 0.5, s=7.0)
        for j in range(n):
            if i == j:
                continue
            if not G[i, j] > 0:
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=pal.WHITE, edgecolor=pal.NOT_RUN_HATCH, linewidth=0.0,
                                       hatch="//////"))
                SD.add("b", t["label"].iloc[i], against=t["label"].iloc[j], win_share_percent=None, games=0.0)
                continue
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=cmap(P[i, j] / 100.0), edgecolor=pal.WHITE, linewidth=0.4))
            SD.add("b", t["label"].iloc[i], against=t["label"].iloc[j], win_share_percent=round(float(P[i, j]), 1),
                   games=round(float(G[i, j]), 1))
    fs.colorbar(cv, x0 + 6.0, y0 + ROW * n + 2.0, ROW * n - 12.0, 1.3, cmap, 0, 100,
                label="Row wins against column (%)", ticks=[0, 50, 100], label_side="bottom")
    return P


# names written beside their points in panel c (dx, dy in points, alignment); the other methods carry their rank
NAMED_C = {
    "fastmedoid_cpu": (-4.5, 0, "right", "center"), "onebatch": (-3.5, 5.0, "right", "bottom"),
    "pamae_ref": (-4.5, 0, "right", "center"), "clarans": (0, 6.5, "center", "bottom"),
    "pyclustering_pam": (-4.5, 0, "right", "center"),
}


def tags(t, named, xcol, radius):
    pts = []
    for r in t.itertuples():
        p = dict(x=float(getattr(r, xcol)), y=float(r.elo), lo=float(r.lo), hi=float(r.hi), r=radius(r))
        if r.method in named:
            p.update(text=r.label, at=named[r.method], weight="bold" if r.method == D.FM else "normal")
        else:
            p.update(text=str(int(r.rank)), colour=pal.TEXT2)
        pts.append(p)
    return pts


def step_segments(xs, ys):
    """The horizontal and vertical pieces of a post-step line, for tag_points(avoid=)."""
    segs = []
    for i in range(len(xs) - 1):
        segs.append((xs[i], ys[i], xs[i + 1], ys[i]))
        segs.append((xs[i + 1], ys[i], xs[i + 1], ys[i + 1]))
    return segs


def panel_c(cv, t):
    cv.letter(0, RB, "c", "State of the art over time")
    x0, y0, w, h = X_LEFT, TOP_B, X_SPLIT_L - X_LEFT, AX_H
    ax = cv.axes(x0, y0, w, h)
    fs.clean(ax)
    q = t.dropna(subset=["year"]).sort_values(["year", "elo"])
    years, best, holder, cur = [], [], [], -np.inf
    for yr, g in q.groupby("year"):
        top = g.loc[g["elo"].idxmax()]
        if float(top["elo"]) > cur:
            cur = float(top["elo"])
            holder.append((int(yr), top["label"], round(cur, 1)))
        years.append(yr)
        best.append(cur)
    xs = np.array(years + [2029.5])
    ys = np.array(best + [best[-1]])
    ax.fill_between(xs, ELO_LIM[0], ys, step="post", color=pal.REGION, lw=0, zorder=0)
    ax.step(xs, ys, where="post", color=pal.TEXT, lw=0.8, zorder=2)
    for r in q.itertuples():
        ax.plot([r.year, r.year], [r.lo, r.hi], color=pal.tint(M[r.method][1], 0.45), lw=0.6, zorder=3,
                solid_capstyle="butt")
        glyph(ax, r.method, r.year, r.elo, s=12)
        SD.add("c", r.label, year=int(r.year), elo=round(float(r.elo), 1))
    fm = float(t[t["method"] == D.FM]["elo"].iloc[0])
    prev = float(q[q["method"] != D.FM]["elo"].max())
    ax.set_xlim(1981.5, 2029.5)
    ax.set_ylim(*ELO_LIM)
    ax.set_xticks([1990, 2000, 2010, 2020])
    ax.set_yticks(ELO_TICKS)
    ax.set_yticklabels(ELO_LABELS)
    ax.set_xlabel("Year of publication", labelpad=0.8)
    ylab(cv, 2.0, y0, h, "Elo rating")
    ax.text(2025.5, prev + 0.64 * (fm - prev), f"+{fm - prev:.0f}", ha="right", va="center", fontsize=fs.PT_SMALL,
            color=pal.TEXT)
    tag_points(ax, tags(t[t["year"].notna()], NAMED_C, "year", lambda r: 12 ** 0.5 / 2), avoid=step_segments(xs, ys))
    SD.add("c", "state of the art", steps=[f"{y}: {name} {e}" for y, name, e in holder],
           gain_over_previous_best=round(fm - prev, 1))
    return fm - prev, holder


NAMED_D = {"fastmedoid_cpu": (-4.5, 0, "right", "center"), "bandit_pam_ref": (0, 7.5, "center", "bottom"),
           "bandit_pam_pp_ref": (0, -6.5, "center", "top")}


def size_of(share: float) -> float:
    """Marker area (points squared) from the share of runs finished (25 % -> 5, 100 % -> 20)."""
    return 5.0 + 15.0 * (max(share, 20.0) - 25.0) / 75.0


def panel_d(cv, t):
    cv.letter(X_LETTER_R, RB, "d", "Rating against run time")
    x0, y0, w, h = X_AX_R, TOP_B, X_RIGHT - X_AX_R, AX_H
    ax = cv.axes(x0, y0, w, h)
    fs.clean(ax)
    q = t.sort_values(["rel_time", "elo"], ascending=[True, False])
    fx, fy, cur = [], [], -np.inf
    for r in q.itertuples():
        if r.elo > cur:
            cur = float(r.elo)
            fx.append(float(r.rel_time))
            fy.append(cur)
    xs, ys = np.array(fx + [90.0]), np.array(fy + [fy[-1]])
    ax.fill_between(xs, ELO_LIM[0], ys, step="post", color=pal.REGION, lw=0, zorder=0)
    ax.step(xs, ys, where="post", color=pal.TEXT, lw=0.8, zorder=2)
    for r in t.itertuples():
        ax.plot([r.rel_time, r.rel_time], [r.lo, r.hi], color=pal.tint(M[r.method][1], 0.45), lw=0.6, zorder=3,
                solid_capstyle="butt")
        glyph(ax, r.method, r.rel_time, r.elo, s=size_of(r.solved))
        SD.add("d", r.label, time_relative_to_fastmedoids=round(float(r.rel_time), 3), elo=round(float(r.elo), 1),
               runs_finished_percent_of_416=round(float(r.solved), 1), on_frontier=bool(r.elo in fy))
    log_axis(ax, "x", [0.1, 1, 10], ["0.1", "1", "10"], (0.07, 80))
    ax.set_ylim(*ELO_LIM)
    ax.set_yticks(ELO_TICKS)
    ax.set_yticklabels(ELO_LABELS)
    ax.set_xlabel("Time ÷ FastMedoids", labelpad=0.8)
    ylab(cv, X_LETTER_R + 1.6, y0, h, "Elo rating")
    # marker-size key in the empty lower right; the rank tags stay off it
    kx, ky = x0 + 19.5, y0 + h - 8.2
    tag_points(ax, tags(t, NAMED_D, "rel_time", lambda r: size_of(r.solved) ** 0.5 / 2),
               avoid=step_segments(xs, ys) + [(1.4, ELO_LIM[0], 80.0, 750.0)])
    cv.text(kx, ky, "Runs finished", size=fs.PT_SMALL, ha="left", va="center")
    xk = kx
    for sh in (25, 50, 100):
        cv.mark(xk + 1.0, ky + 3.4, s=size_of(sh), marker="o", fc=pal.TEXT2, ec=pal.TEXT2, lw=0.0)
        cv.text(xk + 2.6, ky + 3.4, f"{sh}%", size=fs.PT_SMALL, ha="left", va="center")
        xk += 2.6 + fs.text_width(f"{sh}%", fs.PT_SMALL) + 1.6
    return [m for m in t["method"] if float(t[t["method"] == m]["elo"].iloc[0]) in fy]


def main():
    t = elo.leaderboard()
    cv = fs.Canvas(fs.FULL, TOP_B + AX_H + 8.6)
    panel_a(cv, t)
    P = panel_b(cv, t)
    gain, holder = panel_c(cv, t)
    frontier = panel_d(cv, t)
    SD.source(*[bench(f"results_{s}_records.csv") for s in D.SUITES_8T])
    finish(cv, "Figure2", SD)
    return dict(leaderboard=[dict(rank=i + 1, method=r.label, elo=round(float(r.elo), 1), low=round(float(r.lo), 1),
                                  high=round(float(r.hi), 1), win_percent=round(float(r.win_rate), 1),
                                  finished_percent_of_416_runs=round(float(r.solved), 1), instances_run=int(r.instances),
                                  rel_time=round(float(r.rel_time), 2),
                                  year=None if r.year != r.year else int(r.year)) for i, r in enumerate(t.itertuples())],
                gain_over_previous_best=round(float(gain), 1), state_of_the_art_steps=holder,
                pareto_frontier=[M[m][0] for m in frontier],
                fastmedoids_win_percent_by_opponent={t["label"].iloc[j]: round(float(P[0, j]), 1)
                                                     for j in range(1, len(t))})


if __name__ == "__main__":
    import pprint
    pprint.pprint(main(), width=150, compact=True)
