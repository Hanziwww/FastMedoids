# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Shared pieces of the FastMedoids figure scripts: output folders, the method registry, axis helpers, and finish()
(QC, export, colour-vision previews, source data and a JSON report). finish() is adapted (copy) from
D:/mfsd2b_figure/scripts/figlib/common.py."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import figstyle as fs, palette as pal, qc

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "paper" / "figures"
DIRS = {"main": OUT / "main", "supplementary": OUT / "supplementary"}
PREVIEW, SOURCE, QC_DIR = OUT / "previews", OUT / "source_data", OUT / "qc_reports"

NAME = "FastMedoids"          # display name of the method (the package is `fastmedoid`)

# method -> (label, colour, marker, filled). A dagger marks an implementation written in this repository
# (data.IN_HOUSE); labels agree with elo.MAIN / elo.EXTRA (checked by make_figures).
DAGGER_NOTE = "† implemented in-house"
M = {
    "fastmedoid_cpu": (NAME, pal.FM, "o", True),
    "fastmedoid_cuda": (f"{NAME} (GPU)", pal.FM, "o", False),
    "fastmedoid_certified": (f"{NAME}, certified", pal.FM, "D", False),
    "fastmedoid_v2_python": (f"{NAME} v2 (Python)", pal.FM, "s", False),
    "faster_pam": ("FasterPAM (own kernel)", pal.tint(pal.FM, 0.45), "s", True),
    "fast_pam1": ("FastPAM1 (own kernel)", pal.tint(pal.FM, 0.45), "s", False),
    "classic_pam": ("PAM (own kernel)", pal.tint(pal.FM, 0.45), "D", False),
    "onebatch": ("OneBatchPAM", pal.ONEBATCH, "^", True),
    "pamae_ref": ("PAMAE†", pal.PAMAE, "<", True),
    "bandit_pam_ref": ("BanditPAM†", pal.BANDIT, ">", True),
    "bandit_pam_pp_ref": ("BanditPAM++†", pal.BANDIT, ">", False),
    "kmedoids_fasterpam_random": ("FasterPAM", pal.FPAM, "s", True),
    "kmedoids_fasterpam_build": ("FasterPAM, BUILD init", pal.FPAM, "p", False),
    "kmedoids_fastpam1": ("FastPAM1", pal.FPAM, "s", False),
    "pyclustering_pam": ("PAM", pal.FPAM, "D", False),
    "sklearn_extra_kmedoids_pam": ("PAM (sklearn-extra)", pal.MUTED, "D", False),
    "kmedoids_alternating": ("Alternating", pal.MUTED, "X", True),
    "sklearn_extra_kmedoids_alternate": ("Alternate (sklearn-extra)", pal.MUTED, "X", False),
    "sklearn_kmeans_snap": ("k-means + snap", pal.KMEANS, "D", True),
    "sklearn_minibatch_kmeans_snap": ("Mini-batch k-means + snap", pal.KMEANS, "D", False),
    "faiss_kmeans_snap": ("faiss k-means + snap", pal.KMEANS, "v", False),
    "kmeans_plus_snap": ("k-means++ seeding + snap", pal.KMEANS, "x", True),
    "coreset_fasterpam": ("Coreset + FasterPAM", pal.CORESET, "v", True),
    "kmedoids_fasterclara": ("FasterCLARA", pal.CLARA, "h", True),
    "clara": ("CLARA†", pal.CLARA, "h", False),
    "clarans": ("CLARANS†", pal.CLARANS, "p", True),
    "highs_ilp": ("Optimum (ILP)", pal.TEXT, "*", True),
}


def label(m: str) -> str:
    return M[m][0]


def colour(m: str) -> str:
    return M[m][1]


def glyph(m: str, s: float = 9.0) -> dict:
    """Scatter keyword arguments for a method: filled marker with a thin white edge, or an open marker."""
    _, c, marker, filled = M[m]
    if marker == "x":
        return dict(marker="x", s=s, color=c, linewidths=0.8)
    return dict(marker=marker, s=s, facecolors=c if filled else pal.WHITE, edgecolors=pal.WHITE if filled else c,
                linewidths=0.3 if filled else 0.7)


def key_mark(m: str, s: float = 9.0) -> dict:
    """Key glyph (Canvas.key) matching glyph()."""
    _, c, marker, filled = M[m]
    return {"kind": "mark", "s": s, "marker": marker, "fc": c if filled else pal.WHITE, "ec": c,
            "lw": 0.3 if filled else 0.7}


def key_line(m: str, w: float = 3.2, s: float = 9.0) -> dict:
    """Key glyph for a line series with its marker."""
    _, c, marker, filled = M[m]
    return {"kind": "hline", "w": w, "colour": c, "lw": 0.9, "ls": "-" if filled else (0, (3, 1.2)),
            "mark_fc": c if filled else pal.WHITE, "marker": marker, "s": s, "mlw": 0.3 if filled else 0.7}


def comet(ax, m, xs, ys, z, head=True, steps=8):
    """One method's path through the time-loss plane: thin and pale at the start of the sweep, thick and solid at
    its end, a dot at every measured point and the method's glyph at the head (the largest n or k). Each leg is
    drawn in short pieces, straight on the page, so that width and tint change smoothly along the whole path."""
    _, col, marker, filled = M[m]
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    k = len(xs)
    disp = ax.transData.transform(np.column_stack([xs, ys]))
    inv = ax.transData.inverted()
    for i in range(k - 1):
        for j in range(steps):
            f0, f1 = (i + j / steps) / (k - 1), (i + (j + 1) / steps) / (k - 1)
            seg = inv.transform(np.vstack([disp[i] + (disp[i + 1] - disp[i]) * j / steps,
                                           disp[i] + (disp[i + 1] - disp[i]) * (j + 1) / steps]))
            fm = 0.5 * (f0 + f1)
            ax.plot(seg[:, 0], seg[:, 1], color=pal.tint(col, 0.62 * (1 - fm)), lw=0.3 + 0.7 * fm, zorder=z,
                    solid_capstyle="round")
    for i in range(k - 1):
        f = i / max(k - 1, 1)
        ax.scatter(xs[i], ys[i], s=1.8 + 2.6 * f, color=pal.tint(col, 0.62 * (1 - f)), linewidths=0, zorder=z + 0.5)
    if head:
        if marker == "x":
            ax.scatter(xs[-1], ys[-1], marker="x", s=11, color=col, linewidths=0.9, zorder=z + 1)
        else:
            ax.scatter(xs[-1], ys[-1], marker=marker, s=15, zorder=z + 1, facecolors=col if filled else pal.WHITE,
                       edgecolors=pal.WHITE if filled else col, linewidths=0.3 if filled else 0.8)


def _box(px: float, py: float, dx: float, dy: float, ha: str, va: str, w: float, h: float) -> tuple:
    """Box (x0, y0, x1, y1), in points, of a text of size w x h anchored at (px + dx, py + dy)."""
    x = px + dx
    y = py + dy
    x0 = x if ha == "left" else (x - w if ha == "right" else x - w / 2)
    y0 = y if va == "bottom" else (y - h if va == "top" else y - h / 2)
    return (x0, y0, x0 + w, y0 + h)


def _overlap(a: tuple, b: tuple) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def tag_points(ax, points: list[dict], size: float | None = None, halo: float = 1.2, avoid=()) -> None:
    """Label scatter points without covering another point, an interval bar, a drawn line or another label.

    points: dicts with x, y (data), text, r (marker radius in points) and optionally lo, hi (ends of a vertical
    interval through the point, data units), weight, and at = (dx, dy, ha, va) to fix the label's place by hand.
    avoid: line segments (x0, y0, x1, y1) in data units that labels should stay off (a step line, say).
    Labels with `at` are placed first; every other label takes, of eight positions round its point, the one that
    overlaps least and stays clear of the other points (ties go to the side positions). Call after the axis limits
    are final."""
    size = size or fs.PT_SMALL
    k = 72.0 / ax.figure.dpi
    h = 0.74 * size                                            # digit and capital height of Arial

    def disp(x, y):
        p = ax.transData.transform((x, y))
        return p[0] * k, p[1] * k

    lim = ax.get_window_extent()
    inside = (lim.x0 * k, lim.y0 * k, lim.x1 * k, lim.y1 * k)
    taken = []
    for x0, y0, x1, y1 in avoid:
        (a0, b0), (a1, b1) = disp(x0, y0), disp(x1, y1)
        taken.append((min(a0, a1) - 0.7, min(b0, b1) - 0.7, max(a0, a1) + 0.7, max(b0, b1) + 0.7))
    for p in points:
        px, py = disp(p["x"], p["y"])
        p["_p"] = (px, py)
        r = p.get("r", 2.0)
        taken.append((px - r, py - r, px + r, py + r))
        if "lo" in p:
            taken.append((px - 0.6, disp(p["x"], p["lo"])[1], px + 0.6, disp(p["x"], p["hi"])[1]))
    order = [p for p in points if p.get("at")] + [p for p in points if not p.get("at")]
    for p in order:
        px, py = p["_p"]
        r = p.get("r", 2.0)
        w = fs.text_width(p["text"], size, p.get("weight", "normal")) * 72.0 / 25.4
        if p.get("at"):
            cands = [p["at"]]
        else:
            g, d = r + 1.6, 0.72 * (r + 1.2)
            cands = [(g, 0, "left", "center"), (-g, 0, "right", "center"), (d, d, "left", "bottom"),
                     (-d, d, "right", "bottom"), (d, -d, "left", "top"), (-d, -d, "right", "top"),
                     (0, g, "center", "bottom"), (0, -g, "center", "top")]
        own = (px - r, py - r, px + r, py + r)
        best, best_cost = None, None
        for i, (dx, dy, ha, va) in enumerate(cands):
            b = _box(px, py, dx, dy, ha, va, w, h)
            cost = sum(_overlap(b, t) for t in taken if t != own) + 1e-3 * i
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            for q in points:                                   # stay nearer to its own point than to any other
                if q is not p:
                    dist = np.hypot(cx - q["_p"][0], cy - q["_p"][1])
                    cost += 3.0 * max(0.0, 1.0 - dist / 9.0)
            cost += 50.0 * (max(0.0, inside[0] - b[0]) + max(0.0, b[2] - inside[2])
                            + max(0.0, inside[1] - b[1]) + max(0.0, b[3] - inside[3]))
            if best_cost is None or cost < best_cost:
                best, best_cost = (dx, dy, ha, va, b), cost
        dx, dy, ha, va, b = best
        taken.append(b)
        ax.annotate(p["text"], xy=(p["x"], p["y"]), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    va="center_baseline" if va == "center" else va, fontsize=size, color=p.get("colour", pal.TEXT),
                    fontweight=p.get("weight", "normal"), path_effects=fs.halo(halo) if halo else None, zorder=7)


def fmt_count(v: float) -> str:
    """1,000 / 25k / 1M tick labels for n and k."""
    if v >= 1e6:
        return f"{v / 1e6:g}M"
    if v >= 1e4:
        return f"{v / 1e3:g}k"
    return f"{v:,.0f}"


def log_axis(ax, which: str, ticks, labels=None, lim=None) -> None:
    """A log axis with explicit ticks, unlabelled minor ticks and optional limits."""
    getattr(ax, f"set_{which}scale")("log")
    if lim is not None:
        getattr(ax, f"set_{which}lim")(*lim)
    getattr(ax, f"set_{which}ticks")(list(ticks))
    getattr(ax, f"set_{which}ticklabels")([f"{t:g}" for t in ticks] if labels is None else list(labels))
    fs.minor(ax, x=(which == "x"), y=(which == "y"))


def gap_axis(ax, which: str = "y", linthresh: float = 0.1, ticks=(0, 0.1, 1, 10, 100), lim=None,
             linscale: float = 0.5) -> None:
    """Symmetric-log axis for the gap to the best-known loss (linear below linthresh, so that 0 has a place)."""
    getattr(ax, f"set_{which}scale")("symlog", linthresh=linthresh, linscale=linscale)
    getattr(ax, f"set_{which}ticks")(list(ticks))
    getattr(ax, f"set_{which}ticklabels")([f"{t:g}" for t in ticks])
    getattr(ax, "xaxis" if which == "x" else "yaxis").set_minor_locator(__import__("matplotlib").ticker.NullLocator())
    if lim is not None:
        getattr(ax, f"set_{which}lim")(*lim)


def ylab(cv, x: float, y0: float, h: float, s: str, size: float | None = None):
    """A rotated y-axis label centred on the axes, placed in mm (keeps label columns aligned across panels)."""
    return cv.text(x, y0 + h / 2, s, size=size or fs.PT, rotation=90, ha="center", va="center")


def finish(cv: "fs.Canvas", name: str, sd: "qc.SourceData", kind: str = "main", allow_overlap: tuple = (),
           allow_names: tuple = ()) -> list[str]:
    issues = qc.check(cv, allow_overlap=allow_overlap, allow_names=allow_names)
    files = cv.save(DIRS[kind], name, preview_dir=PREVIEW, jpg=False)
    sd.write(SOURCE)
    report = dict(figure=name, issues=issues, files=[f.relative_to(ROOT).as_posix() for f in files],
                  inputs=sd.inputs, size_mm=[cv.w, cv.h])
    QC_DIR.mkdir(parents=True, exist_ok=True)
    (QC_DIR / f"{name}_qc.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str),
                                            encoding="utf-8", newline="\n")
    print(f"[{name}] {len(issues)} QC issue(s)")
    for i in issues:
        print("   -", i)
    cv.close()
    return issues


def bench(name: str) -> Path:
    return ROOT / "benchmarks" / name
