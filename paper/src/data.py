# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Data layer for the FastMedoids paper figures.

Reads the archived benchmark tables in ``benchmarks/`` (read-only), normalises
statuses, recomputes the gap to the best-known loss per instance and seed, and
checks a set of known values so a silent filter bug cannot produce a wrong
figure.

Definitions used by every figure
--------------------------------
instance   (dataset_tag, n, k, d, metric, weighted). The same instance can be
           scheduled in several suites; synthetic data are regenerated from
           seed 42 + repeat, so equal (instance, repeat) means equal data.
gap        100 * (loss / best - 1), where ``best`` is the lowest oracle loss
           any method reached on that instance and repeat in any suite.
           It is a gap to the best-known loss, not to the optimum.
time       dist_matrix_time_sec + solver_only_time_sec. The archived
           ``wall_time_sec`` additionally contains 1.7-2.3 s of first-call
           overhead on repeat 0 for ten baselines that the harness does not
           warm up (FastMedoids and the kmedoids package are warmed), so it is
           kept only as ``wall``.
centre     median over seeds; ranges are min-max (3 or 5 seeds).

Method provenance that the figures must respect
-----------------------------------------------
faster_pam, fast_pam1      the legacy wrappers call the same Rust kernels that
                           FastMedoids dispatches to: not independent baselines.
coreset_fasterpam          FastMedoids' own coreset builder + kmedoids FasterPAM.
bandit_pam_ref, bandit_pam_pp_ref, pamae_ref
                           in-house reimplementations (is_reference = true).
gaussian_blobs             planted: exactly k balanced clusters, centres
                           N(0, 8^2) per dimension, noise 0.6.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks"

# Priority order used when the same instance appears in several suites.
SUITES_8T = ["standard", "hard", "realworld", "large", "1m", "scaling"]
SUITE_1T = "1t"
ALL_SUITES = SUITES_8T + [SUITE_1T]

INST = ["dataset_tag", "n", "k", "d", "metric", "weighted"]
CELL = ["suite", "regime_tag"] + INST

FM = "fastmedoid_cpu"

# status classes, in drawing order
OK, PARTIAL = "ok", "partial"
TIMEOUT, MEMORY, CRASH = "timeout", "memory", "crash"
UNSUPPORTED, NOT_RUN, ILP_CAP = "unsupported", "not_run", "ilp_cap"
FAILED = (TIMEOUT, MEMORY, CRASH)

# Methods that need the whole n x n dissimilarity matrix: the harness's DENSE_O_N2_METHODS and
# EXTERNAL_O_N2_METHODS (benchmarks/run_benchmarks.py, lines 129-146). The harness skips them above n = 5,000
# (pyclustering above 2,000) and leaves most of them out of the large-n suites altogether.
MATRIX_BASED = frozenset({
    "classic_pam", "fast_pam1", "faster_pam", "kmedoids_fasterpam_random", "kmedoids_fasterpam_build",
    "kmedoids_fastpam1", "kmedoids_alternating", "sklearn_extra_kmedoids_pam", "sklearn_extra_kmedoids_alternate",
    "pyclustering_pam",
})
# Published algorithms implemented in this repository instead of taken from their authors' or a library's code:
# the three the harness tags is_reference (budget-limited reimplementations; BanditPAM and BanditPAM++ run 5 swap
# iterations with a 400-point reference cap) and CLARA / CLARANS, which the harness runs from fast_kmedoids.bandit
# (run_benchmarks.py, lines 837-844). Every figure marks them with a dagger.
IN_HOUSE = frozenset({"bandit_pam_ref", "bandit_pam_pp_ref", "pamae_ref", "clara", "clarans"})


def norm_status(s: str) -> str:
    """Collapse the archive's status strings to eight classes."""
    if s == "ok":
        return OK
    if s.startswith("partial"):
        return PARTIAL
    if s == "TIMEOUT":
        return TIMEOUT
    if s == "OOM_GUARD":
        return MEMORY
    if s.startswith("error"):
        return CRASH
    if s == "skipped_o_n2_memory_cap":
        # A fixed n > 5,000 cutoff in the harness, not a measured memory failure.
        return NOT_RUN
    if s in ("skipped_metric_unsupported", "skipped_weights_unsupported"):
        return UNSUPPORTED
    if s == "skipped_ilp_n_cap":
        return ILP_CAP
    raise ValueError(f"unknown status {s!r}")


def data_kind(suite: str, dataset_tag: str) -> str:
    """'blobs' (planted Gaussian clusters), 'stress' (adversarial synthetic) or 'real'."""
    if dataset_tag in ("gaussian_blobs", "high_k_blobs"):
        return "blobs"
    if suite == "hard":
        return "stress"
    return "real"


@lru_cache(maxsize=1)
def records() -> pd.DataFrame:
    """One row per (suite, cell, method, repeat) with recomputed ``gap``."""
    frames = []
    for s in ALL_SUITES:
        f = pd.read_csv(BENCH / f"results_{s}_records.csv")
        f["suite"] = s
        frames.append(f)
    r = pd.concat(frames, ignore_index=True)
    r["st"] = r["status"].map(norm_status)
    r["td"] = r["oracle_total_deviation"]
    ok = r["st"].eq(OK) & r["valid_medoids"].astype(bool)
    best = (
        r[ok].groupby(INST + ["repeat"], sort=False)["td"].min().rename("best_td").reset_index()
    )
    r = r.merge(best, on=INST + ["repeat"], how="left")
    r["gap"] = np.where(
        ok & (r["best_td"] > 0), 100.0 * (r["td"] / r["best_td"] - 1.0), np.nan
    )
    r.loc[ok & (r["best_td"] == 0), "gap"] = 0.0
    # A timeout row stores the limit as its time: never treat it as a measurement.
    r["wall"] = np.where(ok, r["wall_time_sec"], np.nan)
    r["solver_time"] = np.where(ok, r["solver_only_time_sec"], np.nan)
    r["dist_time"] = np.where(ok, r["dist_matrix_time_sec"], np.nan)
    r["time"] = r["solver_time"] + r["dist_time"]
    r["overhead"] = r["wall"] - r["time"]
    r["kind"] = [data_kind(s, t) for s, t in zip(r["suite"], r["dataset_tag"])]
    return r


@lru_cache(maxsize=1)
def summary() -> pd.DataFrame:
    """The archived per-cell summary (used for statuses and cross-checks only)."""
    s = pd.read_csv(BENCH / "results_publication.csv")
    s["st"] = s["status"].map(norm_status)
    return s


def _cell_status(st: pd.Series) -> str:
    vals = list(st)
    n_ok = sum(v == OK for v in vals)
    if n_ok == len(vals):
        return OK
    if n_ok > 0:
        return PARTIAL
    return vals[0]


@lru_cache(maxsize=1)
def cells() -> pd.DataFrame:
    """One row per (suite, regime_tag, instance, method)."""
    r = records()
    g = r.groupby(CELL + ["method"], sort=False)
    out = g.agg(
        st=("st", _cell_status),
        n_rep=("repeat", "size"),
        n_ok=("st", lambda s: int((s == OK).sum())),
        gap=("gap", "median"),
        gap_min=("gap", "min"),
        gap_max=("gap", "max"),
        gap_mean=("gap", "mean"),
        t=("time", "median"),
        t_min=("time", "min"),
        t_max=("time", "max"),
        t_mean=("time", "mean"),
        t_solver=("solver_time", "median"),
        t_dist=("dist_time", "median"),
        td=("td", "mean"),
        evals=("n_distance_evals", "mean"),
        regime_used=("regime_used", lambda s: s.dropna().mode().iat[0] if s.notna().any() else ""),
        kind=("kind", "first"),
    ).reset_index()
    return out


def _suite_rank(df: pd.DataFrame) -> pd.Series:
    order = {s: i for i, s in enumerate(ALL_SUITES)}
    tag = {"scale_n": 0, "scale_k": 1, "scale_d": 2}
    return df["suite"].map(order) * 10 + df["regime_tag"].map(tag).fillna(0)


@lru_cache(maxsize=1)
def distinct() -> pd.DataFrame:
    """Eight-thread cells de-duplicated to one row per (instance, method).

    When an instance was scheduled in several suites the row comes from the
    first suite in ``SUITES_8T`` order in which that method was scheduled.
    """
    c = cells()
    c = c[c["suite"].isin(SUITES_8T)].copy()
    c["_rank"] = _suite_rank(c)
    c = c.sort_values("_rank").drop_duplicates(INST + ["method"], keep="first")
    return c.drop(columns="_rank").reset_index(drop=True)


@lru_cache(maxsize=1)
def distinct_runs() -> pd.DataFrame:
    """Per-repeat rows behind ``distinct()`` (unit of the coverage counts)."""
    d = distinct()[CELL + ["method"]]
    return records().merge(d, on=CELL + ["method"], how="inner")


@lru_cache(maxsize=1)
def run_grid() -> pd.DataFrame:
    """Every (instance, seed, method) of the eight-thread benchmark: 98 instances x 3 or 5 seeds = 416 runs per
    method, the runs FastMedoids was given. A pair the harness never scheduled (a method left out of a suite) has
    ``scheduled`` False and st = NOT_RUN, so that every method is counted over the same 416 runs."""
    r = distinct_runs()
    base = r[r["method"] == FM][INST + ["repeat", "kind"]]
    grid = base.merge(pd.DataFrame({"method": sorted(r["method"].unique())}), how="cross")
    cols = INST + ["repeat", "method", "suite", "st", "gap", "time", "td"]
    out = grid.merge(r[cols], on=INST + ["repeat", "method"], how="left", validate="one_to_one")
    out["scheduled"] = out["st"].notna()
    out["st"] = out["st"].fillna(NOT_RUN)
    return out


def paired(base: str, ref: str = FM) -> pd.DataFrame:
    """Per distinct cell, baseline versus reference on the same data and seed.

    time_ratio = median over seeds of t_base / t_ref   (>1: baseline slower)
    loss_diff  = median over seeds of 100*(td_base/td_ref - 1)  (>0: baseline worse)
    Only seeds where both finished are used.
    """
    r = distinct_runs()
    key = CELL + ["repeat"]
    a = r[(r["method"] == base) & r["st"].eq(OK)][key + ["time", "td", "kind"]]
    b = r[(r["method"] == ref) & r["st"].eq(OK)][INST + ["repeat", "time", "td"]]
    m = a.merge(b, on=INST + ["repeat"], suffixes=("", "_ref"))
    m["time_ratio"] = m["time"] / m["time_ref"]
    m["loss_diff"] = 100.0 * (m["td"] / m["td_ref"] - 1.0)
    return (
        m.groupby(INST, sort=False)
        .agg(time_ratio=("time_ratio", "median"), loss_diff=("loss_diff", "median"),
             kind=("kind", "first"), seeds=("repeat", "size"))
        .reset_index()
    )


def quality_bin(gap: float) -> str:
    if gap <= 0.1:
        return "g0"   # within 0.1 %
    if gap <= 1.0:
        return "g1"   # within 1 %
    if gap <= 10.0:
        return "g2"   # within 10 %
    return "g3"       # worse


def run_outcome(st: str, gap: float) -> str:
    """Outcome class of one run: a quality bin, 'failed', 'unsupported' or 'not_run'."""
    if st == OK:
        return quality_bin(gap)
    if st in FAILED:
        return "failed"
    return st


@lru_cache(maxsize=1)
def ablations() -> pd.DataFrame:
    """Ablation rows with per-seed times (list) from results_ablations.json."""
    with open(BENCH / "results_ablations.json", encoding="utf-8") as fh:
        j = json.load(fh)
    rows = []
    for rec in j["records"]:
        ss = rec.get("seed_stats") or {}
        row = {k: v for k, v in rec.items() if k != "seed_stats"}
        row["seed_times"] = list(ss.get("times_s", []))
        row["seed_tds"] = list(ss.get("tds", []))
        row["seed_evals"] = list(ss.get("evals", []))
        rows.append(row)
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def scaling_tracks() -> pd.DataFrame:
    return pd.read_csv(BENCH / "results_ablations_scaling.csv")


@lru_cache(maxsize=1)
def gpu_profile() -> pd.DataFrame:
    return pd.read_csv(BENCH / "results_gpu_profiling.csv")


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #

def _close(a: float, b: float, rel: float = 2e-3) -> bool:
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-12)


def verify(verbose: bool = True) -> dict:
    """Assert known values from the archive; return headline numbers."""
    r, s, c = records(), summary(), cells()
    checks: list[tuple[str, bool, str]] = []

    def chk(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), detail))

    chk("records == 9548", len(r) == 9548, str(len(r)))
    chk("summary rows == 2208", len(s) == 2208, str(len(s)))
    vc = r["status"].value_counts().to_dict()
    expect = {
        "ok": 6815, "skipped_o_n2_memory_cap": 1705, "skipped_metric_unsupported": 529,
        "skipped_ilp_n_cap": 317, "TIMEOUT": 94, "skipped_weights_unsupported": 70,
        "error: SubprocessError: rc=3221225477": 12, "OOM_GUARD": 6,
    }
    chk("status counts match report", vc == expect, str(vc))

    fm_s = s[s["method"] == FM]
    chk("FastMedoids ok in 116/116 scheduled cells",
        len(fm_s) == 116 and fm_s["status"].eq("ok").all(), str(fm_s["status"].value_counts().to_dict()))

    # archive-defined coverage (mean gap per cell, per-suite best), 8 threads
    f8 = fm_s[fm_s["threads"] == 8]
    cov = (int((f8["rel_gap_pct"] <= 0.1).sum()), int((f8["rel_gap_pct"] <= 1.0).sum()), len(f8))
    chk("archive coverage 92 / 106 / 110", cov == (92, 106, 110), str(cov))

    def mean_t(method: str, **q) -> float:
        m = s[s["method"] == method]
        for k, v in q.items():
            m = m[m[k] == v]
        assert len(m) == 1, (method, q, len(m))
        return float(m["mean_end_to_end_time_s"].iat[0])

    q5k = dict(suite="standard", n=5000, k=20, metric="euclidean")
    chk("5k/k=20 FastMedoids 0.181 s", _close(mean_t(FM, **q5k), 0.181073))
    chk("5k/k=20 in-repo FasterPAM 0.113 s", _close(mean_t("faster_pam", **q5k), 0.1131, 5e-3))
    chk("5k/k=20 kmedoids FasterPAM 1.408 s", _close(mean_t("kmedoids_fasterpam_random", **q5k), 1.4075, 5e-3))
    chk("geospatial k=2000 FastMedoids 29.33 s",
        _close(mean_t(FM, suite="realworld", dataset_tag="geospatial_highk_k2000"), 29.332, 5e-3))

    a = ablations()
    hk = a[(a["variant"] == "A5_no_high_k")]
    chk("ablation rows == 68, all ok", len(a) == 68 and a["status"].eq("ok").all())
    chk("high-k ablation speedup 0.049", len(hk) == 1 and _close(float(hk["speedup_vs_full"].iat[0]), 0.048804))
    t = scaling_tracks()
    al = t[(t["track"] == "n_scaling_regime2") & (t["device"] == "cpu")]["fitted_alpha_time"].iat[0]
    chk("Regime-2 exponent 0.7246", _close(float(al), 0.7246, 1e-3), str(al))

    # the same (instance, repeat) carries the same data in every suite
    okf = r[(r["method"] == FM) & r["st"].eq(OK)]
    g = okf.groupby(INST + ["repeat"])["td"].agg(["min", "max", "count"])
    multi = g[g["count"] > 1]
    rel = ((multi["max"] - multi["min"]) / multi["min"]).max()
    chk("cross-suite FastMedoids loss identical", rel < 1e-9, f"max rel diff {rel:.2e} over {len(multi)} groups")

    # recomputed gap equals the archived per-record gap where an instance has one suite
    nsuite = r.groupby(INST)["suite"].nunique().rename("ns").reset_index()
    rr = r.merge(nsuite, on=INST)
    single = rr[(rr["ns"] == 1) & rr["st"].eq(OK)]
    dmax = float((single["gap"] - single["rel_gap_pct"]).abs().max())
    chk("recomputed gap == archived gap (single-suite instances)", dmax < 1e-6, f"max abs diff {dmax:.2e}")

    # FastMedoids carries no hidden overhead; unwarmed baselines do, on repeat 0 only
    okr = r[r["st"].eq(OK)]
    fm_over = float(okr[okr["method"] == FM]["overhead"].abs().max())
    chk("FastMedoids wall == build + solve (within 5 ms)", fm_over < 5e-3, f"{fm_over:.4f}")
    ob = okr[okr["method"] == "onebatch"]
    o0 = float(ob[ob["repeat"] == 0]["overhead"].median())
    o1 = float(ob[ob["repeat"] > 0]["overhead"].median())
    chk("OneBatchPAM first-call overhead ~1.8 s on repeat 0 only", 1.5 < o0 < 2.1 and o1 < 0.01, f"{o0:.3f} / {o1:.4f}")

    d = distinct()
    n_inst = d[INST].drop_duplicates().shape[0]
    chk("98 distinct eight-thread instances", n_inst == 98, str(n_inst))
    fd = d[d["method"] == FM]
    chk("FastMedoids present and ok on every distinct instance",
        len(fd) == n_inst and fd["st"].eq(OK).all())

    # the common grid: every method on FastMedoids' 416 runs, and no run of any method outside it
    g = run_grid()
    n_methods = r["method"].nunique()
    chk("27 benchmarked methods", n_methods == 27, str(n_methods))
    chk("run grid == 416 runs x 27 methods", len(g) == 416 * n_methods, str(len(g)))
    chk("every archived eight-thread run is on the grid", int(g["scheduled"].sum()) == len(distinct_runs()),
        f"{int(g['scheduled'].sum())} / {len(distinct_runs())}")
    known = set(r["method"].unique())
    chk("matrix-based and in-house method names exist", MATRIX_BASED <= known and IN_HOUSE <= known,
        str(sorted((MATRIX_BASED | IN_HOUSE) - known)))
    big_ok = g[g["method"].isin(MATRIX_BASED) & g["st"].eq(OK)]["n"].max()
    chk("no matrix-based method finished above n = 5,000", big_ok <= 5000, str(big_ok))

    failed = [x for x in checks if not x[1]]
    if verbose:
        for name, good, detail in checks:
            print(("  ok   " if good else "  FAIL ") + name + (f"  [{detail}]" if (detail and not good) else ""))
    if failed:
        raise AssertionError("verification failed: " + "; ".join(f"{n} [{d_}]" for n, _, d_ in failed))

    # headline numbers on the figures' own definitions (distinct instances)
    runs = distinct_runs()
    fr = runs[runs["method"] == FM]
    nums = {
        "records": len(r),
        "distinct_instances": int(n_inst),
        "fm_runs": int(len(fr)),
        "fm_runs_within_0p1": int((fr["gap"] <= 0.1).sum()),
        "fm_runs_within_1": int((fr["gap"] <= 1.0).sum()),
        "fm_runs_failed": int((~fr["st"].eq(OK)).sum()),
        "fm_cells_median_within_0p1": int((fd["gap"] <= 0.1).sum()),
        "fm_cells_median_within_1": int((fd["gap"] <= 1.0).sum()),
        "fm_cells_max_median_gap": float(fd["gap"].max()),
        "archive_coverage_runs": list(cov),
    }
    return nums


if __name__ == "__main__":
    import pprint

    pprint.pprint(verify())
