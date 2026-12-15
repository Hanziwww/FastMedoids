# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Supplementary Fig. 3 (139.7 x 113 mm) - small n, exact optima, numerics and hardware.

  a  gap to the exact optimum (HiGHS ILP) on the three instances small enough to solve exactly, for the fifteen
     leaderboard methods; one dot per seed (5 seeds), tick = median, a triangle at the right edge is a seed beyond
     the axis. k-means then snap does not apply to the precomputed asymmetric instance; BanditPAM was not run on
     these instances.
  b  time at n = 5,000 (planted blobs, d = 16, Euclidean; k = 5, 20, 250) of FastMedoids, its variants, its own
     PAM kernels called directly, and the matrix-based baselines. The pale bar is the single-threaded SciPy matrix
     build the harness charges the kmedoids-package methods (dot = build + solve). All reach the best-known loss
     unless a percentage is printed; a cross is a method that did not finish within 120 s. PAM (pyclustering) was
     run only up to n = 2,000.
  c  data shifted by 1e5 (n = 25,000, d = 128): loss error of each arithmetic mode relative to double precision,
     on CPU and GPU. Uncentered single precision loses the answer to cancellation.
  d  time against dimension d on CPU (8 threads) and GPU (n = 25,000, k = 20, planted blobs, Euclidean).
  e  one thread: time and gap of every method run in the single-thread suite on its six instances.
Time is matrix build + solve, median over seeds. A dagger marks a method implemented in this repository.
Run: D:/pymol/python.exe paper/src/supp3_small_n_numerics.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import elo  # noqa: E402
from figlib import figstyle as fs, palette as pal, qc  # noqa: E402
from figlib.common import DAGGER_NOTE, M, bench, finish, gap_axis, key_mark, label, log_axis, ylab  # noqa: E402

SD = qc.SourceData("SupplementaryFig3")
DASH = (0, (2, 1.5))
# Layout grid (mm): two list panels with three sub-axes each in the first row (same top, same height); three
# panels with a common plot height in the second row.
R1 = 0.0
TOP1, H1 = R1 + 10.0, 40.5                # 15 rows of 2.7 mm
R2 = TOP1 + H1 + 14.6
TOP2, H2 = R2 + 7.0, 26.0
A_LAB, A_X, A_W, A_GAP = 27.0, 28.0, 13.4, 2.4
B_LETTER, B_LAB, B_X, B_W, B_GAP = 73.6, 99.0, 100.0, 11.5, 2.0
LIMIT_S = 120.0

ILP = [("arya_1swap_trap", "Swap trap", "n = 120"), ("asymmetric_precomputed", "Asymmetric", "n = 100"),
       ("digits_200", "Digits", "n = 200")]
GAP_MAX = 400.0


def rank_order(methods):
    rank = {m: i for i, m in enumerate(elo.leaderboard()["method"])}
    return sorted(methods, key=lambda m: rank.get(m, 99))


def panel_a(cv):
    cv.letter(0, R1, "a", "Gap to the exact optimum")
    methods = rank_order(elo.MAIN)
    g = D.run_grid()
    r = D.records()
    ilp_inst = r[(r["method"] == "highs_ilp") & r["st"].eq(D.OK)][D.INST].drop_duplicates()
    n = len(methods)
    for i, m in enumerate(methods):
        cv.text(A_LAB, TOP1 + (i + 0.5) / n * H1, label(m), size=fs.PT_SMALL, ha="right", va="center",
                fontweight="bold" if m == D.FM else "normal")
    for j, (tag, name, size) in enumerate(ILP):
        title = f"{name}, {size}"
        x0 = A_X + j * (A_W + A_GAP)
        ax = cv.axes(x0, TOP1, A_W, H1)
        fs.clean(ax, left=False)
        cv.text(x0 + A_W / 2, TOP1 - 4.3, name, size=fs.PT_SMALL, ha="center", va="center")
        cv.text(x0 + A_W / 2, TOP1 - 1.7, size, size=fs.PT_SMALL, ha="center", va="center")
        inst = ilp_inst[ilp_inst["dataset_tag"] == tag].iloc[0]
        q = g[(g[D.INST] == inst[D.INST]).all(axis=1)]
        for i, m in enumerate(methods):
            y = n - 1 - i
            rows = q[q["method"] == m]
            v = rows[rows["st"].eq(D.OK)]["gap"].to_numpy(float)
            if len(v) == 0:
                why = "n/a" if rows["st"].eq(D.UNSUPPORTED).all() else "not run"
                ax.text(0.5, y, why, ha="left", va="center", fontsize=fs.PT_SMALL, color=pal.TEXT2)
                SD.add("a", label(m), instance=title, status="not applicable" if why == "n/a" else why)
                continue
            offs = np.linspace(-0.24, 0.24, len(v))
            inside = v <= GAP_MAX
            ax.scatter(v[inside], y + offs[inside], s=4.5, color=M[m][1], linewidths=0, zorder=3)
            ax.scatter(np.full((~inside).sum(), GAP_MAX), y + offs[~inside], marker=">", s=6, color=M[m][1],
                       linewidths=0, zorder=3, clip_on=False)
            med = min(float(np.median(v)), GAP_MAX)
            ax.plot([med] * 2, [y - 0.38, y + 0.38], color=pal.TEXT, lw=0.8, zorder=4, solid_capstyle="butt")
            SD.add("a", label(m), instance=title, median_gap_percent=float(np.median(v)), seeds=int(len(v)),
                   seed_gaps_percent=[round(float(x), 4) for x in v])
        gap_axis(ax, "x", linthresh=1.0, ticks=(0, 1, 10, 100), lim=(-0.25, GAP_MAX * 1.25), linscale=0.9)
        ax.set_ylim(-0.5, n - 0.5)
    cv.text(A_X + (3 * A_W + 2 * A_GAP) / 2, TOP1 + H1 + 5.6, "Loss above optimum (%)", size=fs.PT, ha="center",
            va="center")
    yk = TOP1 + H1 + 9.6
    x = cv.key(1.0, yk, [([{"kind": "mark", "s": 4.5, "fc": pal.TEXT2, "ec": pal.TEXT2, "lw": 0.0}], "seed"),
                         ([{"kind": "vline", "h": 2.0, "colour": pal.TEXT, "lw": 0.8}], "median")], gap=2.4) + 2.4
    cv.text(x, yk, DAGGER_NOTE, size=fs.PT_SMALL, ha="left", va="center")


B_METHODS = ["fastmedoid_cpu", "fastmedoid_cuda", "fastmedoid_certified", "fastmedoid_v2_python", "faster_pam",
             "fast_pam1", "classic_pam", "kmedoids_fasterpam_random", "kmedoids_fasterpam_build", "kmedoids_fastpam1",
             "pyclustering_pam", "sklearn_extra_kmedoids_pam", "kmedoids_alternating",
             "sklearn_extra_kmedoids_alternate"]
B_LABEL = {"pyclustering_pam": "PAM (pyclustering)"}


def panel_b(cv):
    cv.letter(B_LETTER, R1, "b", "Time at n = 5,000")
    c = D.cells()
    s5 = c[(c["suite"] == "standard") & (c["n"] == 5000) & (c["metric"] == "euclidean") & (c["d"] == 16)]
    n = len(B_METHODS)
    for i, m in enumerate(B_METHODS):
        cv.text(B_LAB, TOP1 + (i + 0.5) / n * H1, B_LABEL.get(m, label(m)), size=fs.PT_SMALL, ha="right", va="center",
                fontweight="bold" if m == D.FM else "normal")
    out = {}
    for j, k in enumerate((5, 20, 250)):
        x0 = B_X + j * (B_W + B_GAP)
        ax = cv.axes(x0, TOP1, B_W, H1)
        fs.clean(ax, left=False)
        cv.text(x0 + B_W / 2, TOP1 - 1.7, f"k = {k}", size=fs.PT_SMALL, ha="center", va="center")
        fm_t = float(s5[(s5["k"] == k) & (s5["method"] == D.FM)]["t"].iloc[0])
        ax.axvline(fm_t, color=pal.tint(pal.FM, 0.55), lw=0.45, zorder=1)
        for i, m in enumerate(B_METHODS):
            y = n - 1 - i
            row = s5[(s5["k"] == k) & (s5["method"] == m)].iloc[0]
            _, col, marker, filled = M[m]
            if row["st"] == D.NOT_RUN:
                ax.text(0.5, y, "not run", ha="left", va="center", fontsize=fs.PT_SMALL, color=pal.TEXT2)
                SD.add("b", label(m), shown_as=B_LABEL.get(m, label(m)), k=int(k), status="not run (n > 2,000)")
                continue
            if row["st"] != D.OK:
                ax.scatter([LIMIT_S], [y], marker="x", s=9, color=col, linewidths=0.8, zorder=3, clip_on=False)
                SD.add("b", label(m), shown_as=B_LABEL.get(m, label(m)), k=int(k), status=str(row["st"]))
                continue
            if row["t_dist"] > 0.02 * row["t"]:
                ax.plot([row["t_solver"], row["t"]], [y, y], color=pal.tint(col, 0.6), lw=1.0, solid_capstyle="butt",
                        zorder=2)
            ax.scatter([row["t"]], [y], marker=marker, s=8, zorder=3, facecolors=col if filled else pal.WHITE,
                       edgecolors=pal.WHITE if filled else col, linewidths=0.3 if filled else 0.7)
            if row["gap"] > 0.1:
                txt = f"+{row['gap']:.0f}%" if row["gap"] >= 10 else f"+{row['gap']:.1f}%"
                ax.annotate(txt, xy=(row["t"], y), xytext=(3.2, 0), textcoords="offset points", ha="left",
                            va="center_baseline", fontsize=fs.PT_SMALL, color=pal.TEXT)
            SD.add("b", label(m), shown_as=B_LABEL.get(m, label(m)), k=int(k), time_s=float(row["t"]), matrix_build_s=float(row["t_dist"]),
                   solve_s=float(row["t_solver"]), gap_percent=float(row["gap"]))
            out[(m, k)] = round(float(row["t"]), 3)
        log_axis(ax, "x", [0.1, 10], ["0.1", "10"], (0.022, 220))
        ax.set_ylim(-0.5, n - 0.5)
    cv.text(B_X + (3 * B_W + 2 * B_GAP) / 2, TOP1 + H1 + 5.6, "Time (s)", size=fs.PT, ha="center", va="center")
    yk = TOP1 + H1 + 9.6
    x = cv.key(B_LETTER + 1.0, yk, [([{"kind": "hline", "w": 3.0, "colour": pal.tint(pal.FPAM, 0.6), "lw": 1.0}],
                                     "matrix build"),
                                    ([{"kind": "vline", "h": 2.0, "colour": pal.tint(pal.FM, 0.55), "lw": 0.45}],
                                     "FastMedoids")], gap=2.4) + 2.4
    cv.mark(x + 1.0, yk, s=9, marker="x", fc=pal.TEXT2, ec=pal.TEXT2, lw=0.8)
    cv.text(x + 2.6, yk, "over 120 s", size=fs.PT_SMALL, ha="left", va="center")
    return {f"{label(m)}, k = {k}": v for (m, k), v in out.items()}


PREC = [("auto", "Automatic"), ("f64", "Double"), ("f32_centered", "Single, centered"),
        ("f32_uncentered", "Single, uncentered")]


def panel_c(cv):
    cv.letter(0, R2, "c", "Single precision, shifted data")
    a = D.ablations()
    a = a[(a["ablation_id"] == "A6") & (a["dataset_tag"] == "shifted_1e5")]
    x0, y0, w, h = 26.0, TOP2, 17.0, H2
    ax = cv.axes(x0, y0, w, h)
    fs.clean(ax, left=False)
    ref = float(a[a["variant"] == "A6_f64"]["mean_td"].iloc[0])
    for i, (mode, name) in enumerate(PREC):
        y = len(PREC) - 1 - i
        cv.text(x0 - 1.0, y0 + (i + 0.5) / len(PREC) * h, name, size=fs.PT_SMALL, ha="right", va="center")
        for dev, filled, off in (("cpu", True, 0.2), ("cuda", False, -0.2)):
            v = a[(a["variant"] == ("A6_" if dev == "cpu" else "A6_cuda_") + mode)]
            err = 100.0 * (float(v["mean_td"].iloc[0]) / ref - 1.0)
            ax.scatter([err], [y + off], s=9, marker="o", facecolors=pal.FM if filled else pal.WHITE,
                       edgecolors=pal.FM, linewidths=0.3 if filled else 0.7, zorder=3)
            if i == 0:                              # name the two markers once, where they are drawn first
                ax.annotate("CPU" if filled else "GPU", xy=(err, y + off), xytext=(4.0, 0), textcoords="offset points",
                            ha="left", va="center_baseline", fontsize=fs.PT_SMALL, color=pal.TEXT)
            SD.add("c", name, device="CPU" if dev == "cpu" else "GPU", loss_error_percent=round(err, 4))
    gap_axis(ax, "x", linthresh=1.0, ticks=(0, 10, 100), lim=(-0.4, 600), linscale=0.6)
    ax.set_ylim(-0.6, len(PREC) - 0.4)
    ax.set_xlabel("Loss error (%)", labelpad=0.8)


def panel_d(cv):
    cv.letter(47.5, R2, "d", "Dimension")
    c = D.cells()
    s = c[(c["suite"] == "scaling") & (c["regime_tag"] == "scale_d")]
    x0, y0, w, h = 56.0, TOP2, 21.0, H2
    ax = cv.axes(x0, y0, w, h)
    fs.clean(ax)
    for m, name, end, at in (("fastmedoid_cuda", "GPU", 0, (3.5, 2.5, "left", "bottom")),
                             ("fastmedoid_cpu", "CPU, 8 threads", -1, (-3.5, 2.5, "right", "bottom"))):
        q = s[s["method"] == m].sort_values("d")
        _, col, marker, filled = M[m]
        ax.plot(q["d"], q["t"], color=col, lw=0.8, ls="-" if filled else DASH, zorder=2)
        ax.scatter(q["d"], q["t"], s=9, marker=marker, facecolors=col if filled else pal.WHITE,
                   edgecolors=pal.WHITE if filled else col, linewidths=0.3 if filled else 0.7, zorder=3)
        ax.annotate(name, xy=(q["d"].iloc[end], q["t"].iloc[end]), xytext=at[:2], textcoords="offset points", ha=at[2],
                    va=at[3], fontsize=fs.PT_SMALL, color=pal.TEXT)
        for r in q.itertuples():
            SD.add("d", name, d=int(r.d), time_s=float(r.t), time_s_min=float(r.t_min), time_s_max=float(r.t_max))
    log_axis(ax, "x", [16, 128, 1024], ["16", "128", "1,024"], (11, 1500))
    ax.xaxis.set_minor_locator(__import__("matplotlib").ticker.NullLocator())
    ax.set_ylim(0, 3.4)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("Dimension d", labelpad=0.8)
    ylab(cv, 49.6, y0, h, "Time (s)")


ONE_T = [("gaussian_blobs", 5000, 20, "Blobs, n 5k, k 20"), ("gaussian_blobs", 25000, 20, "Blobs, n 25k, d 32"),
         ("gaussian_blobs", 25000, 500, "Blobs, n 25k, k 500"), ("covtype_25k", 25000, 7, "Covtype, n 25k"),
         ("text_embeddings_10k_d256", 10000, 20, "Text, n 10k, cos"), ("mnist_10k", 10000, 10, "MNIST, n 10k")]
E_X, E_WT, E_WG, E_GAP = 105.5, 15.0, 15.0, 3.0


def dodge(vals, width, to_pos):
    """Levels 0, +1, -1, ... so that marks closer than `width` (in to_pos units) do not share a level."""
    pos = [to_pos(v) for v in vals]
    levels, placed = {}, []
    for i in sorted(range(len(pos)), key=lambda j: pos[j]):
        for lev in (0, 1, -1, 2, -2, 3, -3):
            if all(abs(pos[i] - pos[j]) >= width or levels[j] != lev for j in placed):
                break
        levels[i] = lev
        placed.append(i)
    return [levels[i] for i in range(len(pos))]


def panel_e(cv):
    cv.letter(81.0, R2, "e", "One thread")
    c = D.cells()
    t = c[c["suite"] == "1t"]
    methods = rank_order([m for m in M if m in set(t["method"])])
    y0, h = TOP2, H2
    xt, xg = E_X, E_X + E_WT + E_GAP
    ax_t, ax_g = cv.axes(xt, y0, E_WT, h), cv.axes(xg, y0, E_WG, h)
    fs.clean(ax_t, left=False)
    fs.clean(ax_g, left=False)
    log_axis(ax_t, "x", [0.1, 1, 10], ["0.1", "1", "10"], (0.006, 60))
    gap_axis(ax_g, "x", linthresh=1.0, ticks=(0, 1, 10, 100), lim=(-0.3, 520), linscale=0.9)
    n = len(ONE_T)
    step = 0.85 / (h / n)                          # vertical dodge of 0.85 mm, in rows
    for i, (tag, nn, k, name) in enumerate(ONE_T):
        y = n - 1 - i
        cv.text(xt - 1.0, y0 + (i + 0.5) / n * h, name, size=fs.PT_SMALL, ha="right", va="center")
        rows = []
        for m in methods:
            q = t[(t["dataset_tag"] == tag) & (t["n"] == nn) & (t["k"] == k) & (t["method"] == m)]
            if len(q) == 1 and q.iloc[0]["st"] == D.OK:
                rows.append((m, float(q.iloc[0]["t"]), float(q.iloc[0]["gap"])))
                SD.add("e", label(m), instance=name, time_s=rows[-1][1], gap_percent=rows[-1][2])
            elif len(q) == 1:
                SD.add("e", label(m), instance=name, status=str(q.iloc[0]["st"]))
        for ax, col_i, width in ((ax_t, 1, E_WT), (ax_g, 2, E_WG)):
            vals = [r[col_i] for r in rows]
            mm_per = lambda v, ax=ax, width=width: ax.transAxes.inverted().transform(ax.transData.transform((v, 0)))[0] * width
            for (m, *_), v, lev in zip(rows, vals, dodge(vals, 1.15, mm_per)):
                _, col, marker, filled = M[m]
                if marker == "x":
                    ax.scatter([v], [y + lev * step], marker="x", s=7, color=col, linewidths=0.8,
                               zorder=4 if m == D.FM else 3)
                else:
                    ax.scatter([v], [y + lev * step], s=7.5, marker=marker, facecolors=col if filled else pal.WHITE,
                               edgecolors=pal.WHITE if filled else col, linewidths=0.3 if filled else 0.7,
                               zorder=4 if m == D.FM else 3)
    for ax in (ax_t, ax_g):
        ax.set_ylim(-0.6, n - 0.4)
    ax_t.set_xlabel("Time (s)", labelpad=0.8)
    ax_g.set_xlabel("Gap (%)", labelpad=0.8)
    return methods


def keys(cv, methods, y):
    """Two rows naming the methods of panel e."""
    items = [([key_mark(m, 8)], label(m)) for m in methods]
    gap = 2.6
    width = [fs.text_width(lab, fs.PT_SMALL) + 8 ** 0.5 * 25.4 / 72 + 0.8 + gap for _, lab in items]
    i = min(range(1, len(items)), key=lambda j: abs(sum(width[:j]) - sum(width[j:])))
    x0 = 47.5
    for r, row in enumerate((items[:i], items[i:])):
        end = cv.key(x0, y + 3.3 * r, row, gap=gap)
        fs.fits(end, fs.FULL - 0.4, f"key row {r + 1}")
    cv.text(1.0, y, "Methods of panel e:", size=fs.PT_SMALL, ha="left", va="center", color=pal.TEXT2)


def main():
    cv = fs.Canvas(fs.FULL, TOP2 + H2 + 9.0 + 3.3 + 2.6)
    panel_a(cv)
    times = panel_b(cv)
    panel_c(cv)
    panel_d(cv)
    methods = panel_e(cv)
    keys(cv, methods, TOP2 + H2 + 9.0)
    SD.source(bench("results_hard_records.csv"), bench("results_realworld_records.csv"),
              bench("results_standard_records.csv"), bench("results_scaling_records.csv"),
              bench("results_1t_records.csv"), bench("results_ablations.json"))
    finish(cv, "SupplementaryFig3", SD, kind="supplementary")
    return dict(time_at_5000_s=times, one_thread_methods=[label(m) for m in methods])


if __name__ == "__main__":
    import pprint
    pprint.pprint(main(), width=150, compact=True)
