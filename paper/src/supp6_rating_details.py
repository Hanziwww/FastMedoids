# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Supplementary Fig. 6 (139.7 x 112 mm) - the rating in detail, and where every method was run.

  a  every one of the 27 methods of the benchmark. The fifteen of the leaderboard (Fig. 2) and the eleven variants
     and second implementations are rated together, with the mean of the fifteen kept at 1000 so that both
     leaderboards share a scale; the ILP is an optimum reference and is not rated. The strip on the right is the
     share of each suite's instances the method finished (hatched: the harness did not schedule it there).
     Near-duplicates pull each other together: FastMedoids ties with its own GPU run and with seven PAM-family
     entries on small n, which is why its rating is lower here than in Fig. 2.
  b  the fifteen leaderboard methods under three game rules - the main rule (a method that cannot finish an
     instance loses it), games both methods finished only, and the main rule with draws on loss broken by time
     (faster by 1.5x wins) - and, last column, the main rule on the roster without the five in-house
     implementations. FastMedoids is first in all four; when unfinished instances are ignored, FasterPAM, which
     only ran for n <= 5,000, is level with it.
  c  share of the 1,000 bootstrap resamples (over instances) in which each leaderboard method holds each rank.
A dagger marks a method implemented in this repository.
Run: D:/pymol/python.exe paper/src/supp6_rating_details.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import elo  # noqa: E402
from figlib import figstyle as fs, palette as pal, qc  # noqa: E402
from figlib.common import DAGGER_NOTE, M, bench, finish, ylab  # noqa: E402

SD = qc.SourceData("SupplementaryFig6")
DASH = (0, (2, 1.5))
# Layout grid (mm): the list of all methods on the left; two stacked panels on the right that end where it ends.
ROW = 3.0
TOP = 14.6                                # first row of panel a (rotated suite names above it)
X_BAR, W_BAR = 33.0, 16.5
X_ELO, X_WIN = 55.2, 62.8
X_STRIP, CELL = 65.6, 2.6
X_LETTER_R, X_RIGHT = 87.0, 138.6
ELO_LIM = (540, 1480)
SUITES = [("standard", "Standard"), ("hard", "Stress"), ("realworld", "Real"), ("large", "Large"), ("1m", "1M"),
          ("scaling", "Scaling"), ("1t", "1 thread")]
RULES = [("solve", "Main\nrule"), ("finished", "Finished\nonly"), ("time", "Time-\naware")]
SHARE = LinearSegmentedColormap.from_list("share", [pal.WHITE, pal.GAP["g0"], pal.GAP["g2"], pal.GAP["g3"]])


def coverage():
    """Per method and suite: (instances finished, instances of the suite). A missing key means the method was not
    run in that suite at all: the harness did not schedule it, or skipped every instance (matrix cutoff, ILP cap)."""
    c = D.cells()
    cell = D.CELL[1:]                                   # an instance of a suite, with its regime tag
    size = c.groupby("suite")[cell].apply(lambda q: len(q.drop_duplicates()))
    out = {}
    for (m, s), q in c.groupby(["method", "suite"]):
        if q["st"].isin([D.NOT_RUN, D.ILP_CAP]).all():
            continue
        out[(m, s)] = (int(q["st"].eq(D.OK).sum()), int(size[s]))
    return out


def panel_a(cv, t):
    cv.letter(0, 0, "a", "Every method of the benchmark")
    cov = coverage()
    methods = list(t["method"]) + list(elo.REFERENCE)
    n = len(methods)
    h = n * ROW
    ax = cv.axes(X_BAR, TOP, W_BAR, h)
    fs.clean(ax, left=False)
    ax.axvline(1000, color=pal.TEXT2, lw=0.45, ls=DASH, zorder=1)
    for xc, name in ((X_ELO, "Elo"), (X_WIN, "Win %")):
        cv.text(xc, TOP - 1.7, name, size=fs.PT_SMALL, ha="right", va="center")
    for j, (_, name) in enumerate(SUITES):
        cv.text(X_STRIP + (j + 0.5) * CELL, TOP - 0.9, name, size=fs.PT_SMALL, rotation=90, ha="center", va="bottom")
    strip = cv.axes(X_STRIP, TOP, CELL * len(SUITES), h)
    strip.set_axis_off()
    strip.set_xlim(0, len(SUITES))
    strip.set_ylim(n, 0)
    rows = {r.method: r for r in t.itertuples()}
    for i, m in enumerate(methods):
        y = n - 1 - i
        yy = TOP + (i + 0.5) * ROW
        _, col, marker, filled = M[m]
        name = M[m][0]
        rated = m in rows
        bold = "bold" if m == D.FM else "normal"
        cv.text(3.2, yy, str(i + 1) if rated else "–", size=fs.PT_SMALL, ha="right", va="center", color=pal.TEXT2)
        cv.mark(5.4, yy, s=8.0, marker=marker, fc=col if filled else pal.WHITE, ec=col, lw=0.3 if filled else 0.7)
        cv.text(7.4, yy, name, size=fs.PT_SMALL, ha="left", va="center", fontweight=bold,
                color=pal.TEXT if m in elo.MAIN else pal.TEXT2)
        if rated:
            r = rows[m]
            ax.plot([r.lo, r.hi], [y, y], color=pal.tint(col, 0.3), lw=0.9, solid_capstyle="butt", zorder=2)
            ax.scatter([r.elo], [y], s=7, color=col, linewidths=0, zorder=4)
            for xc, v in ((X_ELO, r.elo), (X_WIN, r.win_rate)):
                cv.text(xc, yy, f"{v:,.0f}", size=fs.PT_SMALL, ha="right", va="center", fontweight=bold)
        else:
            cv.text(X_WIN, yy, "reference, not rated", size=fs.PT_SMALL, ha="right", va="center", color=pal.TEXT2)
        suites = {}
        for j, (s, sname) in enumerate(SUITES):
            if (m, s) not in cov:
                strip.add_patch(Rectangle((j, i), 1, 1, facecolor=pal.WHITE, edgecolor=pal.NOT_RUN_HATCH, linewidth=0.0,
                                          hatch="//////"))
                strip.add_patch(Rectangle((j, i), 1, 1, facecolor="none", edgecolor=pal.WHITE, linewidth=0.45))
                suites[sname] = "not scheduled"
                continue
            done, total = cov[(m, s)]
            strip.add_patch(Rectangle((j, i), 1, 1, facecolor=SHARE(done / total), edgecolor=pal.WHITE, linewidth=0.45))
            suites[sname] = f"{done}/{total}"
        SD.add("a", name, rank=i + 1 if rated else None, elo=round(float(rows[m].elo), 1) if rated else None,
               elo_low=round(float(rows[m].lo), 1) if rated else None,
               elo_high=round(float(rows[m].hi), 1) if rated else None,
               win_share_percent=round(float(rows[m].win_rate), 1) if rated else None,
               games=round(float(rows[m].games), 1) if rated else None,
               on_leaderboard=m in elo.MAIN, **{f"finished {k}": v for k, v in suites.items()})
    ax.set_xlim(*ELO_LIM)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks([600, 1000, 1400])
    ax.set_xticklabels(["600", "1,000", "1,400"])
    ax.set_xlabel("Elo rating", labelpad=0.8)
    fs.colorbar(cv, X_STRIP + 1.0, TOP + h + 2.0, CELL * len(SUITES) - 2.0, 1.3, SHARE, 0, 100,
                label="Finished (%)", ticks=[0, 100], label_side="bottom")
    return TOP + h


def panel_b(cv, bottom):
    cv.letter(X_LETTER_R, 0, "b", "Game rule and roster")
    methods = tuple(elo.MAIN)
    x0, y0, w, h = 99.0, 7.0, X_RIGHT - 99.0, 30.0
    ax = cv.axes(x0, y0, w, h)
    fs.clean(ax)
    tabs = [elo.ratings(methods, rule=rule, boot=0).set_index("method")["elo"] for rule, _ in RULES]
    tabs.append(elo.ratings(elo.INDEPENDENT, boot=0).set_index("method")["elo"])
    names = [name for _, name in RULES] + ["Without\n† methods"]
    order = sorted(methods, key=lambda m: -tabs[0][m])
    out = {}
    for m in order[::-1]:
        _, col, marker, filled = M[m]
        ys = [float(tb[m]) if m in tb.index else np.nan for tb in tabs]
        xs = np.arange(len(tabs), dtype=float)
        ok = np.isfinite(ys)
        fm = m == D.FM
        ax.plot(xs[ok], np.array(ys)[ok], color=col if fm else pal.tint(col, 0.25), lw=1.0 if fm else 0.6,
                zorder=5 if fm else 2)
        ax.scatter(xs[ok], np.array(ys)[ok], marker=marker, s=8, zorder=6 if fm else 3,
                   facecolors=col if filled else pal.WHITE, edgecolors=pal.WHITE if filled else col,
                   linewidths=0.3 if filled else 0.7)
        out[M[m][0]] = [None if not o else round(v, 1) for v, o in zip(ys, ok)]
        SD.add("b", M[m][0], **{name.replace("\n", " ").replace("- ", "-"): (round(v, 1) if o else None)
                                for name, v, o in zip(names, ys, ok)})
    ax.set_xlim(-0.35, len(tabs) - 0.65)
    ax.set_xticks(range(len(tabs)))
    ax.set_xticklabels(names, linespacing=1.0)
    ax.set_ylim(480, 1480)
    ax.set_yticks([600, 1000, 1400])
    ax.set_yticklabels(["600", "1,000", "1,400"])
    ylab(cv, X_LETTER_R + 2.2, y0, h, "Elo rating")
    return out, y0 + h


def panel_c(cv, bottom):
    methods = tuple(elo.leaderboard()["method"])
    n = len(methods)
    h = n * 2.8
    top = bottom - h
    cv.letter(X_LETTER_R, top - 7.4, "c", "Rank across bootstrap resamples")
    R = elo.rank_shares(tuple(elo.MAIN))
    idx = {m: i for i, m in enumerate(elo.MAIN)}
    x0 = 115.2
    w = X_RIGHT - x0
    ax = cv.axes(x0, top, w, h)
    fs.clean(ax, left=False)
    out = {}
    for i, m in enumerate(methods):
        cv.text(x0 - 1.0, top + (i + 0.5) / n * h, M[m][0], size=fs.PT_SMALL, ha="right", va="center",
                fontweight="bold" if m == D.FM else "normal")
        shares = R[idx[m]]
        for r in range(n):
            if shares[r] > 0:
                ax.add_patch(Rectangle((r + 0.5, i), 1, 1, facecolor=SHARE(shares[r] / 100.0), edgecolor=pal.WHITE,
                                       linewidth=0.3))
        top_rank = int(np.argmax(shares)) + 1
        out[M[m][0]] = dict(most_frequent_rank=top_rank, share_percent=round(float(shares.max()), 1),
                            rank_range=[int(np.nonzero(shares)[0].min()) + 1, int(np.nonzero(shares)[0].max()) + 1])
        SD.add("c", M[m][0], **{f"rank {r + 1}": round(float(shares[r]), 1) for r in range(n)})
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(n, 0)
    ax.set_xticks([1, 5, 10, 15])
    ax.set_xlabel("Rank", labelpad=0.8)
    fs.colorbar(cv, X_LETTER_R + 1.0, bottom + 2.0, 14.0, 1.3, SHARE, 0, 100, label="Resamples (%)", ticks=[0, 100],
                label_side="bottom")
    return out


def main():
    t = elo.full_leaderboard()
    bottom = TOP + (len(t) + len(elo.REFERENCE)) * ROW
    cv = fs.Canvas(fs.FULL, bottom + 8.6 + 3.6)
    panel_a(cv, t)
    rules, _ = panel_b(cv, bottom)
    ranks = panel_c(cv, bottom)
    cv.text(1.0, bottom + 9.6, DAGGER_NOTE + "; grey name: variant or second implementation, not on the leaderboard",
            size=fs.PT_SMALL, ha="left", va="center")
    SD.source(*[bench(f"results_{s}_records.csv") for s in D.ALL_SUITES])
    finish(cv, "SupplementaryFig6", SD, kind="supplementary")
    return dict(all_methods=[dict(rank=i + 1, method=r.label, elo=round(float(r.elo), 1), low=round(float(r.lo), 1),
                                  high=round(float(r.hi), 1), win_percent=round(float(r.win_rate), 1),
                                  instances_run=int(r.instances)) for i, r in enumerate(t.itertuples())],
                rules_main_finished_time_independent=rules, bootstrap_ranks=ranks)


if __name__ == "__main__":
    import pprint
    pprint.pprint(main(), width=150, compact=True)
