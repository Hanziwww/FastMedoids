# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Supplementary Fig. 5 (139.7 x 82 mm) - what each component buys, in full.

Solve time with one component removed, relative to the full solver on the same instance: the dot is the ratio of the
median times over 3 seeds, the bar the range of the three removed-component runs. Right of the dashed line the solver
is slower without the component. A brick-red dot helps (at least 1.1x slower without it, or a worse loss); a grey dot
shows no measurable benefit on that instance. A printed percentage is the increase in loss when the component is
removed (no number: loss unchanged to within 0.05 %).

  a  instances that take the shown solver path under default routing
  b  instances on which the ablation harness forced the solver path with a threshold override (shell pruning is
     switched on only above n = 10,000 by default; the large-n path only above n = 25,000, or 10,000 when d > 32),
     so these do not describe default behaviour
All instances are planted blobs except the swap-trap and bimodal-outlier instances.
Run: D:/pymol/python.exe paper/src/supp5_ablations.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
from figlib import figstyle as fs, palette as pal, qc  # noqa: E402
from figlib.common import bench, finish, log_axis  # noqa: E402

SD = qc.SourceData("SupplementaryFig5")
FULL = {"A1": "A1_full", "A2": "A2_full", "A3": "A3_auto_full", "A4": "A4_full", "A5": "A5_full"}
ROWS = {
    "A5_no_high_k": "High-k solver",
    "A5_no_knn_swap": "kNN-restricted swaps",
    "A5_no_teleport": "Split–merge teleport",
    "A5_no_trap_escape": "Trap escape",
    "A4_no_snapping": "Snapping",
    "A4_no_linf_bnb": "L∞ branch-and-bound",
    "A3_no_dual_bridge": "Dual bridge",
    "A3_no_bipartite_pam": "Bipartite PAM",
    "A3_no_boosted_seeding": "Boosted seeding",
    "A2_no_cv_bandit": "Bandit refinement",
    "A2_no_adaptive_cont": "Adaptive continuation",
    "A2_no_control_variate": "Bandit sub-steps",
    "A2_no_d2_ht": "Bandit sub-steps",
    "A2_no_t0_prune": "Bandit sub-steps",
    "A6_f32_uncentered": "Centered single precision",
    "A6_cuda_f32_uncentered": "Centered single precision",
    "A1_no_trishell": "Shell pruning",
    "A1_no_eager": "Eager bailout",
    "A1_no_anchor_net": "Anchor net",
    "A1_no_p2_lift": "√d lift",
}
GROUPS_A = [
    ("High-k path", ["High-k solver", "kNN-restricted swaps", "Split–merge teleport", "Trap escape"]),
    ("Large-n path", ["Snapping", "L∞ branch-and-bound", "Dual bridge", "Bipartite PAM", "Boosted seeding",
                      "Bandit refinement", "Adaptive continuation", "Bandit sub-steps"]),
    ("Numerics", ["Centered single precision"]),
]
GROUPS_B = [
    ("PAM path", ["Shell pruning", "Eager bailout", "Anchor net", "√d lift"]),
    ("Large-n path", ["Dual bridge", "Bipartite PAM", "Boosted seeding"]),
]
WORK = ["dataset_tag", "n", "k", "d", "metric"]
LOSS_EPS = 0.05
SLOT = 3.6                          # mm per row
Y0 = 6.4


def default_path(row) -> bool:
    """True when the instance takes this solver path without the harness override."""
    if row["ablation_id"] == "A1":
        return False
    if row["ablation_id"] in ("A2", "A3", "A4", "A6"):
        return bool(row["n"] > 25000 or (row["d"] > 32 and row["n"] > 10000))
    return True


def table():
    a = D.ablations()
    recs = []
    for _, r in a.iterrows():
        v = r["variant"]
        if v not in ROWS:
            continue
        if v == "A4_no_linf_bnb" and r["metric"] != "chebyshev":
            continue
        if v.startswith("A6") and r["dataset_tag"] != "shifted_1e5":
            continue
        full_name = ("A6_cuda_auto" if r["device"] == "cuda" else "A6_auto") if v.startswith("A6") else FULL[r["ablation_id"]]
        f = a[(a["variant"] == full_name) & (a[WORK] == r[WORK]).all(axis=1)]
        assert len(f) == 1, (v, len(f))
        f = f.iloc[0]
        base = float(np.median(f["seed_times"]))
        t = np.asarray(r["seed_times"], dtype=float)
        recs.append(dict(row=ROWS[v], ratio=float(np.median(t)) / base, lo=float(t.min()) / base,
                         hi=float(t.max()) / base, dloss=100.0 * (r["mean_td"] / f["mean_td"] - 1.0),
                         default=default_path(r),
                         work=f"{r['dataset_tag'].replace('_', ' ')}, n {r['n']}, k {r['k']}, d {r['d']}, {r['metric']}, {r['device']}"))
    return recs


def forest(cv, letter, title, x_letter, x_lab, x0, w, groups, recs, default, xlim, ticks):
    cv.letter(x_letter, 0, letter, title)
    n_slots = sum(len(rows) + 1 for _, rows in groups) + 0.5
    h = n_slots * SLOT
    ax = cv.axes(x0, Y0, w, h)
    fs.clean(ax, left=False)
    ax.axvline(1, color=pal.TEXT2, lw=0.45, ls=(0, (2, 1.5)), zorder=1)
    slot = 0
    for gname, rows in groups:
        cv.text(x_lab, Y0 + (slot + 0.5) * SLOT, gname, size=fs.PT_SMALL, ha="left", va="center", color=pal.TEXT2)
        slot += 1
        for row in rows:
            pts = sorted([r for r in recs if r["row"] == row and r["default"] == default], key=lambda q: q["ratio"])
            assert pts, (row, default)
            offs = np.linspace(-0.34, 0.34, len(pts)) if len(pts) > 1 else [0.0]
            cv.text(x0 - 1.0, Y0 + (slot + 0.5) * SLOT, row, size=fs.PT_SMALL, ha="right", va="center")
            n_worse = sum(q["dloss"] > LOSS_EPS for q in pts)
            seen = 0
            for off, p in zip(offs, pts):
                y = slot + 0.5 + off
                worse = p["dloss"] > LOSS_EPS
                helps = worse or p["ratio"] >= 1.1
                col = pal.FM if helps else pal.MUTED
                ax.plot([p["lo"], p["hi"]], [y, y], color=pal.tint(col, 0.35), lw=0.8, solid_capstyle="butt", zorder=2)
                ax.scatter([p["ratio"]], [y], s=8, color=col, linewidths=0, zorder=3)
                if worse:
                    txt = f"+{p['dloss']:.0f}%" if p["dloss"] >= 20 else f"+{p['dloss']:.1f}%"
                    ax.annotate(txt, xy=(max(p["hi"], p["ratio"]), y), xytext=(2.2, 0), textcoords="offset points",
                                ha="left", va="center", fontsize=fs.PT_SMALL, color=pal.TEXT)
                    seen += 1
                SD.add(letter, row, instance=p["work"], time_ratio=round(p["ratio"], 4),
                       time_ratio_min=round(p["lo"], 4), time_ratio_max=round(p["hi"], 4),
                       loss_change_percent=round(p["dloss"], 4), helps=bool(helps))
            slot += 1
    ax.set_ylim(n_slots, 0)
    log_axis(ax, "x", ticks, [f"{t:g}" for t in ticks], xlim)
    ax.set_xlabel("Time without ÷ with", labelpad=0.8)
    return Y0 + h


def main():
    recs = table()
    n_a = sum(len(r) + 1 for _, r in GROUPS_A) + 0.5
    cv = fs.Canvas(fs.FULL, Y0 + n_a * SLOT + 8.4 + 4.6)
    end = forest(cv, "a", "Default routing", 0, 1.0, 38.5, 43.0, GROUPS_A, recs, True, (0.36, 34), [0.5, 1, 2, 5, 10, 20])
    forest(cv, "b", "Solver path forced", 88.0, 89.0, 114.0, 24.0, GROUPS_B, recs, False, (0.36, 14), [0.5, 1, 2, 5, 10])
    yk = end + 8.6
    x = cv.key(1.0, yk, [([{"kind": "mark", "s": 8, "fc": pal.FM, "ec": pal.FM}], "slower or worse loss without it"),
                         ([{"kind": "mark", "s": 8, "fc": pal.MUTED, "ec": pal.MUTED}], "no measurable benefit"),
                         ([{"kind": "hline", "w": 3.2, "colour": pal.tint(pal.MUTED, 0.35), "lw": 0.8}], "range of 3 seeds")],
               gap=2.6)
    cv.text(x + 2.6, yk, "+5.6%: loss increase", size=fs.PT_SMALL, ha="left", va="center")
    SD.source(bench("results_ablations.json"))
    finish(cv, "SupplementaryFig5", SD, kind="supplementary")
    return recs


if __name__ == "__main__":
    for r in main():
        print(f"{r['row']:26s} {r['ratio']:6.2f} [{r['lo']:.2f}, {r['hi']:.2f}] dloss {r['dloss']:+8.3f}%  "
              f"{'default' if r['default'] else 'forced '}  {r['work']}")
