# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Aggregate Elo ratings of k-medoids methods, computed from the benchmark archive the way model leaderboards
compute them from pairwise battles.

A game is one pair of methods on one benchmark instance. Per seed:
  both finished          the lower loss wins; losses within TIE percent of each other are a draw
  one finished, the other could not
                         the finisher wins: the other hit the time limit, the memory guard or crashed, does not
                         support the dissimilarity or the weights, or is matrix-based (data.MATRIX_BASED) on an
                         instance whose n x n matrix exceeds the benchmark's memory cap (n > N_FIT)
  one finished, the other was not run although it could have been
                         no game: matrix-based methods for 5,000 < n <= N_FIT (the harness's cutoff), and any
                         other method on an instance of a suite the harness did not schedule it in
  neither finished       no game
The rule depends on the method and the instance only, never on whether the harness wrote a "skipped" row or no row
at all (data.run_grid gives every method all 416 runs). The seeds of an instance are averaged, so every instance
counts once per pair. Ratings are the Bradley-Terry maximum-likelihood strengths (order-independent Elo, draws as
half wins) on the 400 / log10 scale, with the mean of the rated methods at 1000 and one virtual drawn game against a
rating-1000 opponent as a weak prior, so a method that never wins still gets a finite rating. Intervals are 95 %
percentile bootstrap over instances.

Variants (rule=): "solve" as above (default); "finished" counts only games both methods finished; "time" breaks a
draw on loss by time (faster by at least TIME_TIE wins).

Fits are cached in paper/src/.cache, keyed by this file, data.py, the archive files and the arguments.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import data as D

TIE = 0.1                 # percent: losses this close are a draw
TIME_TIE = 1.5            # run-to-run spread of the same instance across benchmark sessions
N_FIT = 30_696            # largest n whose float64 n x n matrix fits the benchmark's 7.02 GiB memory cap
SCALE = 400.0 / np.log(10.0)
BOOT = 1000
CACHE = Path(__file__).resolve().parent / ".cache"

# Main roster: every published algorithm in the benchmark, once (label, year of first publication). A dagger marks
# an implementation written in this repository (data.IN_HOUSE); BanditPAM and BanditPAM++ are budget-limited
# (5 swap iterations, 400-point reference cap) and BanditPAM was run on the standard suite only.
MAIN = {
    "fastmedoid_cpu": ("FastMedoids", 2026),
    "onebatch": ("OneBatchPAM", 2025),
    "bandit_pam_pp_ref": ("BanditPAM++†", 2023),
    "kmedoids_fasterpam_random": ("FasterPAM", 2021),
    "kmedoids_fasterclara": ("FasterCLARA", 2021),
    "bandit_pam_ref": ("BanditPAM†", 2020),
    "kmedoids_fastpam1": ("FastPAM1", 2019),
    "pamae_ref": ("PAMAE†", 2017),
    "sklearn_minibatch_kmeans_snap": ("Mini-batch k-means + snap", 2010),
    "kmedoids_alternating": ("Alternating", 2009),
    "sklearn_kmeans_snap": ("k-means + snap", 2007),
    "clarans": ("CLARANS†", 1994),
    "clara": ("CLARA†", 1990),
    "pyclustering_pam": ("PAM", 1987),
    "coreset_fasterpam": ("Coreset + FasterPAM", None),
}
# The other eleven rated methods: FastMedoids' own variants and kernels, and second implementations or variants of
# the algorithms above. With the ILP (an optimum reference on three instances, not rated) that is all 27.
EXTRA = {
    "fastmedoid_cuda": ("FastMedoids (GPU)", None),
    "fastmedoid_certified": ("FastMedoids, certified", None),
    "fastmedoid_v2_python": ("FastMedoids v2 (Python)", None),
    "faster_pam": ("FasterPAM (own kernel)", None),
    "fast_pam1": ("FastPAM1 (own kernel)", None),
    "classic_pam": ("PAM (own kernel)", None),
    "kmedoids_fasterpam_build": ("FasterPAM, BUILD init", None),
    "sklearn_extra_kmedoids_pam": ("PAM (sklearn-extra)", None),
    "sklearn_extra_kmedoids_alternate": ("Alternate (sklearn-extra)", None),
    "faiss_kmeans_snap": ("faiss k-means + snap", None),
    "kmeans_plus_snap": ("k-means++ seeding + snap", None),
}
REFERENCE = {"highs_ilp": ("Optimum (ILP)", None)}
INDEPENDENT = tuple(m for m in MAIN if m not in D.IN_HOUSE)      # main roster without in-house implementations

CLASSES = {
    "All": lambda r: np.ones(len(r), bool),
    "n ≤ 5k": lambda r: (r["n"] <= 5000).to_numpy(),
    "n ≥ 100k": lambda r: (r["n"] >= 100000).to_numpy(),
    "k ≥ 250": lambda r: (r["k"] >= 250).to_numpy(),
    "Not L2": lambda r: r["metric"].isin(["manhattan", "chebyshev", "precomputed"]).to_numpy(),
    "Real": lambda r: (r["kind"] == "real").to_numpy(),
    "Stress": lambda r: (r["kind"] == "stress").to_numpy(),
}


def _state(method: str, st: str, n: int) -> str:
    if st == D.OK:
        return "ok"
    if st in D.FAILED or st == D.UNSUPPORTED:
        return "fail"
    if st == D.NOT_RUN and method in D.MATRIX_BASED and n > N_FIT:
        return "fail"                  # its matrix does not fit, whether or not the harness scheduled the run
    return "skip"                      # not run although it could have been (or an ILP beyond its size cap)


@lru_cache(maxsize=16)
def games(methods: tuple, rule: str = "solve"):
    """(instances, S): S[g, i, j] = score of method i against method j on instance g (win 1, draw 0.5, averaged
    over the instance's seeds; S[g, i, j] + S[g, j, i] is the weight of that game, at most 1)."""
    g = D.run_grid()
    g = g[g["method"].isin(methods)]
    idx = {m: i for i, m in enumerate(methods)}
    m_n = len(methods)
    insts, mats = [], []
    for key, grp in g.groupby(D.INST, sort=False):
        n = int(key[1])
        reps = sorted(grp["repeat"].unique())
        S = np.zeros((m_n, m_n))
        for rep in reps:
            q = grp[grp["repeat"] == rep]
            state = np.full(m_n, "skip", dtype=object)
            td = np.full(m_n, np.nan)
            tt = np.full(m_n, np.nan)
            for row in q.itertuples():
                i = idx[row.method]
                state[i] = _state(row.method, row.st, n)
                td[i], tt[i] = row.td, row.time
            ok, fail = state == "ok", state == "fail"
            # one finished, the other could not
            if rule != "finished":
                S += np.outer(ok, fail).astype(float)
            # both finished
            a, b = np.meshgrid(td, td, indexing="ij")
            both = np.outer(ok, ok) & ~np.eye(m_n, dtype=bool)
            with np.errstate(invalid="ignore", divide="ignore"):
                lo = np.minimum(a, b)
                rel = np.where(lo > 0, 100.0 * np.abs(a - b) / lo, np.where(a == b, 0.0, np.inf))
            draw = both & (rel <= TIE)
            win = both & ~draw & (a < b)
            S += win.astype(float)
            if rule == "time":
                ta, tb = np.meshgrid(tt, tt, indexing="ij")
                faster = draw & (tb >= TIME_TIE * ta)
                slower = draw & (ta >= TIME_TIE * tb)
                S += faster.astype(float) + 0.5 * (draw & ~faster & ~slower)
            else:
                S += 0.5 * draw
        insts.append(tuple(key) + (grp["kind"].iloc[0],))
        mats.append(S / len(reps))
    inst = pd.DataFrame(insts, columns=D.INST + ["kind"])
    return inst, np.stack(mats)


def bradley_terry(W: np.ndarray, prior: float = 0.5, iters: int = 20000, tol: float = 1e-11,
                  p0: np.ndarray | None = None) -> np.ndarray:
    """Strengths p from a score matrix W (W[i, j] = games-weighted score of i against j), by minorisation-
    maximisation, with `prior` virtual wins and losses against a fixed opponent of strength 1. `p0` warm-starts
    the iteration (used by the bootstrap)."""
    N = W + W.T
    wins = W.sum(axis=1) + prior
    p = np.ones(W.shape[0]) if p0 is None else np.asarray(p0, float).copy()
    for _ in range(iters):
        denom = (N / (p[:, None] + p[None, :])).sum(axis=1) + 2.0 * prior / (p + 1.0)
        new = wins / denom
        if np.max(np.abs(np.log(new) - np.log(p))) < tol:
            p = new
            break
        p = new
    return p


def to_elo(p: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Elo scale with the mean rating of the `anchor` methods (boolean mask) at 1000."""
    e = SCALE * np.log(p)
    return e - e[anchor].mean() + 1000.0


@lru_cache(maxsize=1)
def _fingerprint() -> str:
    h = hashlib.sha256()
    for p in (Path(__file__), Path(D.__file__)):
        h.update(p.read_bytes())
    for s in D.SUITES_8T:
        st = (D.BENCH / f"results_{s}_records.csv").stat()
        h.update(f"{s}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


_MEMO: dict = {}


def _fit(methods: tuple, rule: str, mask: np.ndarray | None, anchor: tuple | None, boot: int, seed: int) -> dict:
    """The fit behind ratings(): arrays elo, win_rate, games, lo, hi and the bootstrap draws (boot x methods)."""
    mask_key = None if mask is None else np.packbits(np.asarray(mask, bool)).tobytes().hex()
    key = hashlib.sha256(repr((_fingerprint(), methods, rule, mask_key, anchor, boot, seed)).encode()).hexdigest()[:24]
    if key in _MEMO:
        return _MEMO[key]
    path = CACHE / f"elo_{key}.npz"
    if path.exists():
        with np.load(path) as z:
            out = {k: z[k] for k in z.files}
        _MEMO[key] = out
        return out
    _, S = games(methods, rule)
    if mask is not None:
        S = S[mask]
    m_n = len(methods)
    anc = np.array([m in (anchor or methods) for m in methods])
    W = S.sum(axis=0)
    use = (W + W.T).sum(axis=1) > 0
    elo = np.full(m_n, np.nan)
    p_full = np.ones(m_n)
    p_full[use] = bradley_terry(W[np.ix_(use, use)])
    elo[use] = to_elo(p_full[use], anc[use])
    draws = np.full((boot, m_n), np.nan)
    if boot:
        rng = np.random.default_rng(seed)
        g = S.shape[0]
        for b in range(boot):
            Wb = S[rng.integers(0, g, g)].sum(axis=0)
            ub = use & ((Wb + Wb.T).sum(axis=1) > 0)
            if ub.sum() < 2 or not anc[ub].any():
                continue
            draws[b, ub] = to_elo(bradley_terry(Wb[np.ix_(ub, ub)], iters=5000, tol=1e-5, p0=p_full[ub]), anc[ub])
    N = W + W.T
    with np.errstate(invalid="ignore", divide="ignore"):
        win_rate = 100.0 * W.sum(axis=1) / N.sum(axis=1)
        lo = np.nanpercentile(draws, 2.5, axis=0) if boot else np.full(m_n, np.nan)
        hi = np.nanpercentile(draws, 97.5, axis=0) if boot else np.full(m_n, np.nan)
    out = dict(elo=elo, win_rate=win_rate, games=N.sum(axis=1), lo=lo, hi=hi, draws=draws)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    _MEMO[key] = out
    return out


def ratings(methods: tuple, rule: str = "solve", mask: np.ndarray | None = None, anchor: tuple | None = None,
            boot: int = BOOT, seed: int = 0) -> pd.DataFrame:
    """Rating table for `methods` on the instances selected by `mask` (default all)."""
    f = _fit(tuple(methods), rule, mask, None if anchor is None else tuple(anchor), boot, seed)
    out = pd.DataFrame({"method": methods, "elo": f["elo"], "win_rate": f["win_rate"], "games": f["games"]})
    if boot:
        out["lo"], out["hi"] = f["lo"], f["hi"]
    return out


def rank_shares(methods: tuple, rule: str = "solve", anchor: tuple | None = None, boot: int = BOOT,
                seed: int = 0) -> np.ndarray:
    """R[i, r] = share (percent) of bootstrap resamples in which method i holds rank r + 1 (rating order; a method
    without a game in a resample is left out of it)."""
    d = _fit(tuple(methods), rule, None, None if anchor is None else tuple(anchor), boot, seed)["draws"]
    m_n = len(methods)
    R = np.zeros((m_n, m_n))
    for row in d:
        ok = np.isfinite(row)
        order = np.argsort(-np.where(ok, row, -np.inf), kind="stable")
        for r, i in enumerate(order):
            if ok[i]:
                R[i, r] += 1
    return 100.0 * R / len(d)


def win_matrix(methods: tuple, rule: str = "solve") -> tuple[np.ndarray, np.ndarray]:
    """(P, N): P[i, j] = share of games i wins against j in percent (draws half), N[i, j] = games played."""
    _, S = games(methods, rule)
    W = S.sum(axis=0)
    N = W + W.T
    with np.errstate(invalid="ignore", divide="ignore"):
        P = 100.0 * W / N
    return P, N


def solved_share(methods: tuple) -> dict:
    """Share (percent) of the benchmark's 416 runs (98 instances x seeds) each method finished. Runs the method
    was not given count as not finished, so the number is comparable across methods."""
    g = D.run_grid()
    ok = g[g["st"].eq(D.OK)].groupby("method").size()
    total = int((g["method"] == D.FM).sum())
    return {m: 100.0 * float(ok.get(m, 0)) / total for m in methods}


def instances_played(methods: tuple) -> dict:
    """Number of the 98 instances on which each method was run (finished or not)."""
    g = D.run_grid()
    ran = g[g["scheduled"] & ~g["st"].isin([D.NOT_RUN, D.UNSUPPORTED, D.ILP_CAP])]
    cnt = ran.drop_duplicates(D.INST + ["method"]).groupby("method").size()
    return {m: int(cnt.get(m, 0)) for m in methods}


def relative_time(methods: tuple) -> dict:
    """Median over shared instances of time / FastMedoids time, paired by seed (FastMedoids = 1)."""
    out = {}
    for m in methods:
        out[m] = 1.0 if m == D.FM else float(D.paired(m)["time_ratio"].median())
    return out


def _decorate(t: pd.DataFrame, names: dict) -> pd.DataFrame:
    methods = tuple(t["method"])
    t["label"] = [names[m][0] for m in methods]
    t["year"] = [names[m][1] for m in methods]
    sol, rel, ran = solved_share(methods), relative_time(methods), instances_played(methods)
    t["solved"] = [sol[m] for m in methods]
    t["rel_time"] = [rel[m] for m in methods]
    t["instances"] = [ran[m] for m in methods]
    t = t.sort_values("elo", ascending=False).reset_index(drop=True)
    t["rank"] = np.arange(1, len(t) + 1)
    return t


@lru_cache(maxsize=1)
def leaderboard() -> pd.DataFrame:
    """Main leaderboard: rating with interval, win rate, share of the benchmark finished, relative time, year."""
    return _decorate(ratings(tuple(MAIN)), MAIN)


@lru_cache(maxsize=1)
def full_leaderboard() -> pd.DataFrame:
    """All 26 rated methods; the mean of the main roster stays at 1000 so both leaderboards share a scale."""
    names = {**MAIN, **EXTRA}
    return _decorate(ratings(tuple(names), anchor=tuple(MAIN)), names)


@lru_cache(maxsize=1)
def by_class() -> pd.DataFrame:
    """Rating of every main-roster method within each problem class (long table)."""
    methods = tuple(MAIN)
    inst, _ = games(methods)
    rows = []
    for name, fn in CLASSES.items():
        mask = fn(inst)
        t = ratings(methods, mask=mask, boot=0)
        t["cls"], t["instances"] = name, int(mask.sum())
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    print(leaderboard().round(1).to_string())
    print(by_class().pivot_table(index="method", columns="cls", values="elo").round(0)
          .reindex(columns=list(CLASSES)).to_string())
    print(full_leaderboard().round(1).to_string())
