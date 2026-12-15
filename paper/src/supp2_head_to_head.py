# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Supplementary Fig. 2 (139.7 x 98 mm) - FastMedoids against each of the other fourteen leaderboard methods on
every instance both finished: fourteen small panels on one pair of axes, in rating order, and a reading guide.

Each dot is one instance: x = baseline time / FastMedoids time, y = baseline loss relative to FastMedoids (%), both
paired by seed and summarised by the median over seeds. Shape = kind of data. The shaded cross is the tie band (time
within 1.5x, the run-to-run spread seen when the same instance is timed in different suites; loss within 0.1 %).
The corner numbers count the instances outside the time band:
  top right     slower and no better  (FastMedoids ahead)
  top left      faster but worse loss (a trade-off)
  bottom left   faster and no worse   (the baseline ahead)
  bottom right  slower but better loss (a trade-off)
The matrix-based methods were run only for n <= 5,000 (PAM n <= 2,000) and BanditPAM on the standard suite only, so
their panels hold fewer instances. Time is matrix build + solve. A dagger marks a method implemented in this
repository.
Run: D:/pymol/python.exe paper/src/supp2_head_to_head.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import elo  # noqa: E402
from figlib import figstyle as fs, palette as pal, qc  # noqa: E402
from figlib.common import DAGGER_NOTE, M, bench, colour, finish, gap_axis, label, log_axis, ylab  # noqa: E402

SD = qc.SourceData("SupplementaryFig2")
KIND = {"real": ("o", 6.5, "Real data"), "blobs": ("s", 5.5, "Planted blobs"), "stress": ("^", 7.0, "Stress tests")}
TIE_T, TIE_L = 1.5, 0.1
XLIM, YLIM = (0.004, 800), (-25, 4000)
# Layout grid (mm): five columns, three rows, identical plot areas; headers 2.4 mm above each.
W_AX, H_AX = 22.6, 22.0
COLS = [12.0 + i * (W_AX + 3.3) for i in range(5)]
ROWS = [5.4 + i * (H_AX + 6.4) for i in range(3)]
SHORT = {"sklearn_minibatch_kmeans_snap": "Mini-batch k-means"}


def classify(p):
    slow, fast = p["time_ratio"] >= TIE_T, p["time_ratio"] <= 1 / TIE_T
    return dict(fastmedoids_ahead=int((slow & (p["loss_diff"] >= -TIE_L)).sum()),
                faster_but_worse=int((fast & (p["loss_diff"] > TIE_L)).sum()),
                baseline_ahead=int((fast & (p["loss_diff"] <= TIE_L)).sum()),
                slower_but_better=int((slow & (p["loss_diff"] < -TIE_L)).sum()),
                time_within_band=int((~slow & ~fast).sum()))


def axes(cv, r, c):
    ax = cv.axes(COLS[c], ROWS[r], W_AX, H_AX)
    fs.clean(ax)
    ax.axvspan(1 / TIE_T, TIE_T, color=pal.REGION_DARK, lw=0, zorder=0)
    ax.axhspan(-TIE_L, TIE_L, color=pal.REGION_DARK, lw=0, zorder=0)
    log_axis(ax, "x", [0.01, 1, 100], ["0.01", "1", "100"], XLIM)
    gap_axis(ax, "y", linthresh=0.1, ticks=(-10, -1, 0, 1, 10, 100, 1000), lim=YLIM, linscale=0.45)
    ax.set_yticklabels([f"{fs.MINUS}10", f"{fs.MINUS}1", "0", "1", "10", "100", "1,000"])
    if c > 0:
        ax.set_yticklabels([])
    if r < len(ROWS) - 1:
        ax.set_xticklabels([])
    return ax


def header(cv, r, c, m=None, text=None):
    x, y = COLS[c], ROWS[r] - 2.4
    if m is not None:
        _, col, marker, filled = M[m]
        cv.mark(x + 0.9, y, s=8.0, marker=marker, fc=col if filled else pal.WHITE, ec=col, lw=0.3 if filled else 0.7)
        cv.text(x + 2.6, y, SHORT.get(m, label(m)), size=fs.PT_SMALL, ha="left", va="center")
    else:
        cv.text(x, y, text, size=fs.PT_SMALL, ha="left", va="center", color=pal.TEXT2)


def corner(ax, where, text, **kw):
    x, ha = (0.04, "left") if "left" in where else (0.96, "right")
    y, va = (0.955, "top") if "top" in where else (0.045, "bottom")
    ax.text(x, y, text, ha=ha, va=va, transform=ax.transAxes, fontsize=fs.PT_SMALL, color=pal.TEXT,
            path_effects=fs.halo(1.2), zorder=6, **kw)


def main():
    cv = fs.Canvas(fs.FULL, ROWS[-1] + H_AX + 8.4 + 5.6)
    rank = {m: i for i, m in enumerate(elo.leaderboard()["method"])}
    methods = sorted([m for m in elo.MAIN if m != D.FM], key=rank.get)
    out = {}
    for i, m in enumerate(methods):
        r, c = divmod(i, 5)
        ax = axes(cv, r, c)
        header(cv, r, c, m)
        p = D.paired(m)
        cnt = classify(p)
        x = p["time_ratio"].clip(XLIM[0] * 1.4, XLIM[1] / 1.4)
        y = p["loss_diff"].clip(YLIM[0] / 1.3, YLIM[1] / 1.4)
        for kind, (marker, s, _) in KIND.items():
            q = p["kind"] == kind
            ax.scatter(x[q], y[q], marker=marker, s=s, facecolors=colour(m), edgecolors=pal.WHITE, linewidths=0.25,
                       zorder=3)
        corner(ax, "top right", str(cnt["fastmedoids_ahead"]))
        corner(ax, "top left", str(cnt["faster_but_worse"]))
        corner(ax, "bottom left", str(cnt["baseline_ahead"]))
        corner(ax, "bottom right", str(cnt["slower_but_better"]))
        out[label(m)] = dict(instances=int(len(p)), **cnt)
        SD.add(label(m), "counts", **out[label(m)])
        for row in p.itertuples():
            SD.add(label(m), "instance", dataset=row.dataset_tag.replace("_", " "), n=int(row.n), k=int(row.k),
                   d=int(row.d), metric=row.metric, kind=row.kind, time_ratio=round(float(row.time_ratio), 4),
                   loss_difference_percent=round(float(row.loss_diff), 4))
    # the last slot explains the four corners
    r, c = divmod(len(methods), 5)
    ax = axes(cv, r, c)
    header(cv, r, c, text="How to read a panel")
    for where, lines in (("top right", ("slower,", "no better")), ("top left", ("faster,", "worse")),
                         ("bottom left", ("faster,", "no worse")), ("bottom right", ("slower,", "better"))):
        corner(ax, where, chr(10).join(lines), linespacing=1.0)
    for y0 in ROWS:
        ylab(cv, 2.0, y0, H_AX, "Loss vs FastMedoids (%)")
    cv.text((COLS[0] + COLS[-1] + W_AX) / 2, ROWS[-1] + H_AX + 5.6, "Time ÷ FastMedoids", size=fs.PT, ha="center",
            va="center")
    yk = ROWS[-1] + H_AX + 10.6
    x = cv.key(1.0, yk, [([{"kind": "mark", "s": s, "marker": mk, "fc": pal.TEXT2, "ec": pal.TEXT2}], name)
                         for mk, s, name in KIND.values()], gap=2.6) + 2.6
    x = cv.key(x, yk, [([{"kind": "box", "fc": pal.REGION_DARK, "size": 1.6}], "tie: time within 1.5×, loss within 0.1%")]) + 2.6
    x = cv.key(x, yk, [([], "corner numbers: instances")]) + 2.6
    cv.text(x, yk, DAGGER_NOTE, size=fs.PT_SMALL, ha="left", va="center")
    fs.fits(x + fs.text_width(DAGGER_NOTE, fs.PT_SMALL), fs.FULL - 0.3, "key row")
    SD.source(*[bench(f"results_{s}_records.csv") for s in D.SUITES_8T])
    finish(cv, "SupplementaryFig2", SD, kind="supplementary")
    return out


if __name__ == "__main__":
    import pprint
    pprint.pprint(main(), width=160)
