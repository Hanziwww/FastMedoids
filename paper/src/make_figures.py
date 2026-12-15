# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Build every figure of the FastMedoids paper: three main figures and six supplementary ones.

Order: (1) verify the archived benchmark tables against known values (data.verify) and stop on any mismatch;
(2) run the palette gate and check that the method names of the figures and of the rating agree; (3) build the
figures, each of which runs the layout QC and writes PDF, SVG, PNG, a 300-dpi preview, the plotted numbers
(source_data/*.csv) and a QC report; (4) check from those plotted numbers that every one of the 27 benchmarked
methods is drawn somewhere and every leaderboard method in each main figure; (5) write numbers.json, the headline
values quoted in NARRATIVE.md.

Run:  D:/pymol/python.exe paper/src/make_figures.py            (all figures)
      D:/pymol/python.exe paper/src/make_figures.py Figure2    (one figure)
"""
from __future__ import annotations

import csv
import importlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import elo  # noqa: E402
from figlib import palette as pal  # noqa: E402
from figlib.common import M, OUT, QC_DIR, SOURCE  # noqa: E402

FIGURES = {
    "Figure1": "fig1_overview",                     # benchmark map, outcome of every run, relative time
    "Figure2": "fig2_leaderboard",                  # Elo leaderboard, head-to-head, state of the art, Pareto frontier
    "Figure3": "fig3_evidence",                     # rating by problem class, scaling in n and k, components
    "SupplementaryFig1": "supp1_robustness",        # per-instance robustness matrix, 22 methods
    "SupplementaryFig2": "supp2_head_to_head",      # per-instance time ratio against loss difference, 14 baselines
    "SupplementaryFig3": "supp3_small_n_numerics",  # exact optima, n = 5,000, precision, dimension, one thread
    "SupplementaryFig4": "supp4_validity",          # timing overhead, repeatability, variants, solver path, certified
    "SupplementaryFig5": "supp5_ablations",         # every component, default and forced paths
    "SupplementaryFig6": "supp6_rating_details",    # all 27 methods and where they ran, game rules, rank certainty
}
MAIN_FIGURES = ("Figure1", "Figure2", "Figure3")


def _plain(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def headline() -> dict:
    """Values quoted in the narrative, computed on the figures' own definitions."""
    runs = D.run_grid()
    out = {}
    for m in elo.MAIN:
        q = runs[runs["method"] == m]
        fin = q[q["st"].eq(D.OK)]
        out[M[m][0]] = dict(runs=int(len(q)), finished=int(len(fin)),
                            within_0p1=int((fin["gap"] <= 0.1).sum()), within_1=int((fin["gap"] <= 1.0).sum()),
                            failed=int(q["st"].isin(D.FAILED).sum()), not_applicable=int((q["st"] == D.UNSUPPORTED).sum()),
                            not_run=int((q["st"] == D.NOT_RUN).sum()),
                            of_which_never_scheduled=int((~q["scheduled"]).sum()))
    d = D.distinct()
    fm = d[d["method"] == D.FM]
    by_kind = {}
    for kind, g in fm.groupby("kind"):
        by_kind[kind] = dict(instances=int(len(g)), median_gap_within_0p1=int((g["gap"] <= 0.1).sum()),
                             median_gap_within_1=int((g["gap"] <= 1.0).sum()), worst_median_gap=float(g["gap"].max()))
    c = D.cells()
    big = c[(c["n"] == 1000000) & (c["k"] == 2000) & c["st"].eq(D.OK)][["method", "t", "gap"]]
    return dict(per_method_runs=out, fastmedoids_by_data_kind=by_kind,
                planted_1m_k2000={M[r.method][0]: [round(float(r.t), 1), round(float(r.gap), 1)] for r in big.itertuples()})


def check_names() -> None:
    """One name per method: the figure registry and the rating rosters must agree, and cover all 27 methods."""
    names = {**elo.MAIN, **elo.EXTRA, **elo.REFERENCE}
    benchmarked = set(D.records()["method"].unique())
    assert set(names) == benchmarked, sorted(set(names) ^ benchmarked)
    assert set(M) == benchmarked, sorted(set(M) ^ benchmarked)
    wrong = [(m, M[m][0], names[m][0]) for m in names if M[m][0] != names[m][0]]
    assert not wrong, wrong
    dagger = {m for m in M if M[m][0].endswith("†")}
    assert dagger == set(D.IN_HOUSE), sorted(dagger ^ set(D.IN_HOUSE))
    labels = [v[0] for v in M.values()]
    assert len(set(labels)) == len(labels), "two methods share a display name"


def methods_drawn() -> dict:
    """Which figures draw each method, read back from the plotted numbers (source_data/*.csv): a name counts when
    it is a panel, a series, an opponent, an entry of a list, or a column of per-method values."""
    labels = {v[0] for v in M.values()}
    seen = {lab: [] for lab in labels}
    for name in FIGURES:
        path = SOURCE / f"{name}.csv"
        if not path.exists():
            continue
        found = set()
        with open(path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for col in reader.fieldnames or []:
                found.add(col[4:] if col.startswith("gap ") else col)
            for row in reader:
                for key in ("panel", "series", "against", "methods"):
                    for part in (row.get(key) or "").split(";"):
                        found.add(part.strip())
        for lab in labels & found:
            seen[lab].append(name)
    return seen


def check_coverage(seen: dict) -> list[str]:
    """Problems with the coverage of methods by figures (empty when every method is drawn where it should be)."""
    bad = [f"{lab} is drawn in no figure" for lab, figs in seen.items() if not figs]
    for m in elo.MAIN:
        missing = [f for f in MAIN_FIGURES if f not in seen[M[m][0]]]
        if missing:
            bad.append(f"{M[m][0]} (leaderboard) is missing from {', '.join(missing)}")
    return bad


def main(only: list[str]) -> int:
    print("== verify archived tables")
    nums = {"verify": D.verify()}
    print("== palette gate and method names")
    rows, failed = pal.check()
    if failed:
        raise AssertionError(f"palette gate failed: {failed}")
    check_names()
    print(f"  ok   {len(rows)} palette checks, {len(M)} method names")
    nums["headline"] = headline()
    issues = {}
    for name, module in FIGURES.items():
        if only and name not in only:
            continue
        print(f"== {name}")
        nums[name] = importlib.import_module(module).main()
        rep = json.loads((QC_DIR / f"{name}_qc.json").read_text(encoding="utf-8"))
        issues[name] = rep["issues"]
    seen = methods_drawn()
    gaps = [] if only else check_coverage(seen)
    if not only:
        order = list(elo.MAIN) + list(elo.EXTRA) + list(elo.REFERENCE)
        nums["methods_by_figure"] = {M[m][0]: seen[M[m][0]] for m in order}
        (OUT / "numbers.json").write_text(json.dumps(nums, indent=1, default=_plain), encoding="utf-8", newline="\n")
    bad = {k: v for k, v in issues.items() if v}
    print("== summary")
    for k, v in issues.items():
        print(f"  {'ok  ' if not v else 'QC  '} {k}: {len(v)} issue(s)")
    if not only:
        print(f"  {'ok  ' if not gaps else 'FAIL'} all {len(seen)} methods drawn; every leaderboard method in Figures 1-3")
        for g in gaps:
            print("        " + g)
    stray = [p.name for p in (D.BENCH).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg", ".eps", ".pdf"}]
    print(f"  {'ok  ' if not stray else 'FAIL'} no figure files directly in benchmarks/ {stray or ''}")
    return 1 if (bad or stray or gaps) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
