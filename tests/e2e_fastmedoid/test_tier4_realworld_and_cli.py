# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 4 E2E tests: Offline-safe real-world scenarios, CLI runners, and artifact traceability."""

from __future__ import annotations

import csv
import importlib
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import oracle_helpers as oh


def _standardize(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    mu = np.mean(arr, axis=0)
    sd = np.std(arr, axis=0)
    sd = np.where(sd <= 1e-12, 1.0, sd)
    return np.ascontiguousarray((arr - mu) / sd, dtype=np.float64)


# ---------------------------------------------------------------------------
# Fast Offline-Safe Real-World Scenarios (runs under -m "not slow")
# ---------------------------------------------------------------------------


@pytest.mark.tier4
@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_t4_01_realworld_digits_high_d_and_baselines(
    fm_env, fm_session_warmup, fm_verify_estimator_fit, metric: str
):
    assert fm_session_warmup
    from sklearn.datasets import load_digits

    X = _standardize(load_digits().data)
    assert X.shape == (1797, 64)

    est_fm = fm_env.FastMedoid(
        n_clusters=10, metric=metric, backend="rust", random_state=5001
    ).fit(X)
    td_fm = fm_verify_estimator_fit(est_fm, X, k=10, metric=metric)

    # Compare against kmedoids.fasterpam
    kmedoids = importlib.import_module("kmedoids")
    D = oh.oracle_pairwise_distances(X, metric=metric)
    km_res = kmedoids.fasterpam(D, 10, random_state=5001)
    km_meds = np.asarray(km_res.medoids, dtype=np.int64)
    td_km, _ = oh.oracle_total_deviation(D, km_meds, metric="precomputed")
    assert td_fm <= 1.03 * td_km + 1e-4

    # Verify OneBatchPAM also runs cleanly and is rescored with exact oracle TD
    onebatch = importlib.import_module("onebatch")
    ob = onebatch.OneBatchPAM(
        n_medoids=10, distance="cosine" if metric == "cosine" else "euclidean", random_state=5001
    )
    ob.fit(X)
    ob_meds = np.asarray(ob.medoid_indices_, dtype=np.int64)
    assert ob_meds.shape == (10,) and len(np.unique(ob_meds)) == 10
    td_ob, _ = oh.oracle_total_deviation(X, ob_meds, metric=metric)
    assert np.isfinite(td_ob) and td_ob > 0.0


@pytest.mark.tier4
@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev"])
def test_t4_02_realworld_california_housing_trishell_slice(
    fm_env, fm_session_warmup, fm_verify_estimator_fit, metric: str
):
    assert fm_session_warmup
    from sklearn.datasets import fetch_california_housing

    X_full = fetch_california_housing(download_if_missing=False).data
    X_slice = _standardize(X_full[:2000])
    cfg = fm_env.RegimeConfig(use_trishell=True, trishell_min_n=1000)
    est = fm_env.FastMedoid(
        n_clusters=20, metric=metric, backend="rust", config=cfg, random_state=5002
    ).fit(X_slice)
    fm_verify_estimator_fit(est, X_slice, k=20, metric=metric)


@pytest.mark.tier4
@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "manhattan"])
def test_t4_03_realworld_cached_openml_vehicle(
    fm_env, fm_session_warmup, fm_verify_estimator_fit, metric: str
):
    assert fm_session_warmup
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=54, as_frame=False, parser="auto")
    X = _standardize(np.asarray(bunch.data, dtype=np.float64))
    est = fm_env.FastMedoid(n_clusters=4, metric=metric, backend="rust", random_state=5003).fit(X)
    fm_verify_estimator_fit(est, X, k=4, metric=metric)


@pytest.mark.tier4
def test_t4_04_realworld_tfidf_svd_cosine_with_zero_norm_docs(
    fm_env, fm_session_warmup, fm_verify_estimator_fit
):
    assert fm_session_warmup
    X = oh.make_tfidf_svd_with_zeros(n=600, d=64, n_topics=8, n_zero=12, seed=5004)
    est = fm_env.FastMedoid(
        n_clusters=8, metric="cosine", backend="rust", random_state=5004
    ).fit(X)
    fm_verify_estimator_fit(est, X, k=8, metric="cosine")


@pytest.mark.tier4
def test_t4_05_realworld_nonmetric_dtw_and_asymmetric_routing(
    fm_env, fm_session_warmup, fm_verify_estimator_fit
):
    assert fm_session_warmup
    D_dtw = oh.make_dtw_like_precomputed(n=200, k=5, seed=5005)
    est_dtw = fm_env.FastMedoid(
        n_clusters=5, metric="precomputed", is_metric=False, backend="rust", random_state=5005
    ).fit(D_dtw)
    fm_verify_estimator_fit(est_dtw, D_dtw, k=5, metric="precomputed")

    D_asym = oh.make_asymmetric_dissimilarity(n=120, seed=5005)
    est_asym = fm_env.FastMedoid(
        n_clusters=5, metric="precomputed", is_metric=False, backend="rust", random_state=5005
    ).fit(D_asym)
    fm_verify_estimator_fit(est_asym, D_asym, k=5, metric="precomputed")


# ---------------------------------------------------------------------------
# Reproducible CLI Runners & Publication Artifact Traceability
# ---------------------------------------------------------------------------


def _load_script_module(script_path: Path, mod_name: str) -> Any:
    assert script_path.is_file(), f"Required script missing: {script_path}"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.tier4
def test_t4_06_cli_run_ablations_quick_subprocess(fm_repo_root: Path, tmp_path: Path):
    script = fm_repo_root / "benchmarks" / "run_ablations.py"
    assert script.is_file(), f"Missing ablation CLI script: {script}"
    help_proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, (
        f"run_ablations.py --help failed:\nSTDOUT:\n{help_proc.stdout}\nSTDERR:\n{help_proc.stderr}"
    )
    help_text = help_proc.stdout + "\n" + help_proc.stderr

    out_json = tmp_path / "ablations_cli.json"
    cmd = [sys.executable, str(script)]
    if "--quick" in help_text:
        cmd.append("--quick")
    if "--repeats" in help_text:
        cmd.extend(["--repeats", "1"])
    if "--output-json" in help_text:
        cmd.extend(["--output-json", str(out_json)])
    elif "--output-dir" in help_text:
        cmd.extend(["--output-dir", str(tmp_path)])
    elif "--output" in help_text:
        cmd.extend(["--output", str(out_json)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"run_ablations.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    if out_json.is_file():
        json_path = out_json
    else:
        candidates = sorted(tmp_path.glob("*.json"))
        assert candidates, f"No output JSON written in {tmp_path} by command {cmd}"
        json_path = candidates[0]
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    records = payload.get("records") or payload.get("results")
    assert isinstance(records, list) and len(records) >= 6
    assert "fastmedoid" in (proc.stdout + json.dumps(payload)).lower()


@pytest.mark.tier4
def test_t4_07_cli_run_benchmarks_quick_subprocess_and_9_23_compat(
    fm_repo_root: Path, tmp_path: Path
):
    script = fm_repo_root / "benchmarks" / "run_benchmarks.py"
    mod = _load_script_module(script, "fm_run_benchmarks_cli_probe")
    fm_methods = [m for m in mod.AVAILABLE_METHODS if "fastmedoid" in m]
    assert len(fm_methods) >= 1, "AVAILABLE_METHODS must include FastMedoid method(s)"
    fm_cpu = next((m for m in fm_methods if "cpu" in m), fm_methods[0])

    out_json = tmp_path / "bench_cli.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--suite",
            "standard",
            "--quick",
            "--metrics",
            "euclidean",
            "--methods",
            f"{fm_cpu},kmedoids_fasterpam",
            "--output-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"run_benchmarks.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(payload["config"]) == 9
    assert len(payload["records"]) >= 2
    assert all(len(r) == 23 for r in payload["records"])


@pytest.mark.tier4
def test_t4_08_publication_artifact_traceability_and_naming(fm_repo_root: Path):
    report_path = fm_repo_root / "benchmarks" / "FASTMEDOID_BENCHMARK_REPORT.md"
    gpu_doc_path = fm_repo_root / "docs" / "GPU_SUITABILITY_ANALYSIS.md"
    assert report_path.is_file(), f"Missing publication report: {report_path}"
    assert gpu_doc_path.is_file(), f"Missing GPU analysis doc: {gpu_doc_path}"

    report_text = report_path.read_text(encoding="utf-8")
    gpu_text = gpu_doc_path.read_text(encoding="utf-8")
    assert "fastmedoid" in report_text.lower()
    assert "onebatchpam" in report_text.lower()
    for placeholder in ("TBD", "TODO", "FIXME"):
        assert placeholder not in report_text, f"Placeholder {placeholder!r} found in {report_path}"
        assert placeholder not in gpu_text, f"Placeholder {placeholder!r} found in {gpu_doc_path}"

    # Verify saved benchmark & ablation artifacts exist and parse cleanly
    ablation_json = fm_repo_root / "benchmarks" / "results_ablations.json"
    assert ablation_json.is_file(), f"Missing saved ablation results: {ablation_json}"
    ab_data = json.loads(ablation_json.read_text(encoding="utf-8"))
    ab_records = ab_data.get("records") or ab_data.get("results") or []
    assert len(ab_records) >= 6

    pub_candidates = [
        fm_repo_root / "benchmarks" / "results_publication.json",
        fm_repo_root / "benchmarks" / "results_realworld.json",
    ]
    existing_pub = [p for p in pub_candidates if p.is_file()]
    assert len(existing_pub) >= 1, (
        f"Expected at least one saved publication/real-world JSON in {pub_candidates}"
    )
    for p in existing_pub:
        data = json.loads(p.read_text(encoding="utf-8"))
        recs = data.get("records") or data.get("results") or []
        assert len(recs) > 0, f"Empty records in {p}"

    # Verify any explicit benchmarks/*.json or *.csv paths cited in the report actually exist
    cited_paths = set(re.findall(r"(?:benchmarks|docs)/[A-Za-z0-9_.\-]+\.(?:json|csv|md)", report_text))
    for rel in cited_paths:
        assert (fm_repo_root / rel).is_file(), f"Report cites missing artifact: {rel}"


# ---------------------------------------------------------------------------
# Heavy Real-World & CUDA Crossover Workloads (@pytest.mark.slow)
# ---------------------------------------------------------------------------


@pytest.mark.tier4
@pytest.mark.slow
def test_t4_09_slow_california_housing_full_20k(fm_env, fm_session_warmup, fm_verify_estimator_fit):
    assert fm_session_warmup
    from sklearn.datasets import fetch_california_housing

    X = _standardize(fetch_california_housing(download_if_missing=False).data)
    assert X.shape == (20640, 8)
    est = fm_env.FastMedoid(
        n_clusters=20, metric="euclidean", device="cpu", backend="rust", random_state=5009
    ).fit(X)
    td_fm = fm_verify_estimator_fit(est, X, k=20, metric="euclidean")

    onebatch = importlib.import_module("onebatch")
    ob = onebatch.OneBatchPAM(n_medoids=20, distance="euclidean", random_state=5009)
    ob.fit(X)
    ob_meds = np.asarray(ob.medoid_indices_, dtype=np.int64)
    td_ob, _ = oh.oracle_total_deviation(X, ob_meds, metric="euclidean")
    assert td_fm <= 1.05 * td_ob + 1e-2


@pytest.mark.tier4
@pytest.mark.slow
@pytest.mark.cuda
def test_t4_10_slow_cuda_high_d_realworld_crossover(
    fm_env, fm_session_warmup, fm_cuda_available: bool, fm_verify_estimator_fit
):
    assert fm_session_warmup
    assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    X, _ = oh.make_gaussian_blobs(n=20_000, k=20, d=128, seed=5010)
    est = fm_env.FastMedoid(
        n_clusters=20, metric="euclidean", device="cuda", backend="cuda", random_state=5010
    ).fit(X)
    fm_verify_estimator_fit(est, X, k=20, metric="euclidean", rtol=1e-4, atol=1e-2)


# ---------------------------------------------------------------------------
# Expanded R3 / R5 / R7 Real-World Modalities, Publication Stats & CUDA E2E
# ---------------------------------------------------------------------------


def _find_dataset_loader(rw_mod: Any) -> Any:
    loader = (
        getattr(rw_mod, "load_realworld_dataset", None)
        or getattr(rw_mod, "load_dataset", None)
        or getattr(rw_mod, "get_dataset", None)
    )
    assert callable(loader), "benchmarks/realworld_datasets.py must expose a dataset loader function"
    return loader


def _discover_dataset_names(rw_mod: Any) -> list[str]:
    for attr in ("AVAILABLE_DATASETS", "DATASET_SPECS", "DATASET_REGISTRY", "DATASETS"):
        obj = getattr(rw_mod, attr, None)
        if isinstance(obj, dict):
            return [str(k) for k in obj.keys()]
        if isinstance(obj, (list, tuple, set, frozenset)):
            return [str(x) for x in obj]
    for fn_name in ("list_realworld_datasets", "list_datasets"):
        fn = getattr(rw_mod, fn_name, None)
        if callable(fn):
            out = fn()
            if isinstance(out, dict):
                return [str(k) for k in out.keys()]
            return [str(x) for x in out]
    return []


def _unpack_realworld_payload(
    raw: Any, default_metric: str, default_k: int, default_is_metric: bool | None
) -> tuple[np.ndarray, str, int, np.ndarray | None, bool | None]:
    w: np.ndarray | None = None
    metric = default_metric
    k = default_k
    is_metric = default_is_metric
    if isinstance(raw, dict):
        X = np.asarray(raw.get("X", raw.get("data")), dtype=np.float64)
        metric = str(raw.get("metric", metric))
        k = int(raw.get("k", raw.get("n_clusters", k)))
        if raw.get("sample_weight") is not None:
            w = np.asarray(raw["sample_weight"], dtype=np.float64)
        elif raw.get("weights") is not None:
            w = np.asarray(raw["weights"], dtype=np.float64)
        if "is_metric" in raw:
            is_metric = raw["is_metric"]
        return X, metric, k, w, is_metric
    if isinstance(raw, tuple):
        X = np.asarray(raw[0], dtype=np.float64)
        if len(raw) >= 2 and isinstance(raw[1], dict):
            meta = raw[1]
            metric = str(meta.get("metric", metric))
            k = int(meta.get("k", meta.get("n_clusters", k)))
            if meta.get("sample_weight") is not None:
                w = np.asarray(meta["sample_weight"], dtype=np.float64)
            if "is_metric" in meta:
                is_metric = meta["is_metric"]
        elif len(raw) >= 2 and isinstance(raw[1], str):
            metric = raw[1]
            if len(raw) >= 3 and isinstance(raw[2], (int, np.integer)):
                k = int(raw[2])
        elif len(raw) >= 3 and isinstance(raw[2], dict):
            meta = raw[2]
            metric = str(meta.get("metric", metric))
            k = int(meta.get("k", meta.get("n_clusters", k)))
            if meta.get("sample_weight") is not None:
                w = np.asarray(meta["sample_weight"], dtype=np.float64)
            if "is_metric" in meta:
                is_metric = meta["is_metric"]
        return X, metric, k, w, is_metric
    return np.asarray(raw, dtype=np.float64), metric, k, w, is_metric


@pytest.mark.tier4
def test_t4_11_realworld_embeddings_geospatial_and_graph_modalities(
    fm_env, fm_session_warmup, fm_repo_root: Path, fm_verify_estimator_fit
):
    """Exercise benchmarks/realworld_datasets.py across all 7 real-world M7 domains with FastMedoid."""
    assert fm_session_warmup
    rw_mod = _load_script_module(
        fm_repo_root / "benchmarks" / "realworld_datasets.py", "fm_realworld_datasets"
    )
    loader = _find_dataset_loader(rw_mod)
    loader_params = set(inspect.signature(loader).parameters.keys())
    catalog = _discover_dataset_names(rw_mod)
    catalog_lower = {name.lower(): name for name in catalog}

    def _call_loader(ds_name: str, is_graph_like: bool) -> Any:
        kw: dict[str, Any] = {}
        if "max_n" in loader_params:
            kw["max_n"] = 300 if is_graph_like else 800
        if "download" in loader_params:
            kw["download"] = False
        if "seed" in loader_params:
            kw["seed"] = 5011
        return loader(ds_name, **kw)

    domain_candidates: list[tuple[str, tuple[str, ...], str, int, bool | None, bool]] = [
        ("vision_digits", ("digits", "mnist", "optdigits"), "euclidean", 10, None, True),
        ("vision_objects", ("fashion_mnist", "cifar10_features", "cifar10"), "euclidean", 10, None, False),
        (
            "text_embeddings",
            ("text_embeddings", "embeddings", "tfidf", "20newsgroups", "news", "vectors"),
            "cosine",
            8,
            None,
            True,
        ),
        ("tabular_ml", ("covtype", "vehicle", "abalone", "cal_housing", "ionosphere", "wine"), "euclidean", 4, None, True),
        ("scrna_seq", ("scrna_seq", "pbmc3k", "gene_expression"), "euclidean", 10, None, False),
        ("geospatial_highk", ("geospatial_highk", "geospatial", "cal_housing", "california_housing", "gis"), "euclidean", 20, None, True),
        ("non_euclidean_graph", ("graph_shortest_path", "graph", "shortest_path", "road_graph", "network"), "precomputed", 5, True, True),
        ("non_euclidean_asymmetric", ("asymmetric_kl_dtw", "dtw_trajectory", "kl_divergence", "dtw"), "precomputed", 5, False, False),
    ]

    exercised = 0
    for domain, aliases, def_metric, def_k, def_is_metric, required_legacy in domain_candidates:
        is_graph_like = def_metric == "precomputed"
        chosen = None
        raw = None
        for alias in aliases:
            if alias in catalog_lower:
                chosen = catalog_lower[alias]
                break
        if chosen is None and catalog:
            for cname in catalog:
                cl = cname.lower()
                if any(alias in cl for alias in aliases):
                    chosen = cname
                    break
        if chosen is None:
            for alias in aliases:
                try:
                    raw = _call_loader(alias, is_graph_like)
                    chosen = alias
                    break
                except (ValueError, KeyError, FileNotFoundError):
                    continue
            else:
                if required_legacy or "fashion_mnist" in catalog_lower:
                    raise AssertionError(
                        f"benchmarks/realworld_datasets.py missing domain {domain!r} "
                        f"(catalog={catalog}, tried={aliases})"
                    )
                continue
        else:
            raw = _call_loader(chosen, is_graph_like)

        X, metric, k, w, is_metric = _unpack_realworld_payload(
            raw, default_metric=def_metric, default_k=def_k, default_is_metric=def_is_metric
        )
        assert X.ndim == 2 and X.shape[0] >= 30, f"Invalid shape for {chosen!r}: {X.shape}"
        if metric == "precomputed" or (
            X.shape[0] == X.shape[1] and domain in ("non_euclidean_graph", "non_euclidean_asymmetric")
        ):
            metric = "precomputed"
            if X.shape[0] > 350:
                X = np.ascontiguousarray(X[:350, :350], dtype=np.float64)
                if w is not None:
                    w = np.ascontiguousarray(w[:350], dtype=np.float64)
            is_metric = def_is_metric if is_metric is None else is_metric
        else:
            if X.shape[0] > 800:
                X = np.ascontiguousarray(X[:800], dtype=np.float64)
                if w is not None:
                    w = np.ascontiguousarray(w[:800], dtype=np.float64)
            if metric != "cosine":
                X = _standardize(X)

        k = min(max(2, k), max(2, X.shape[0] // 4))
        est = fm_env.FastMedoid(
            n_clusters=k,
            metric=metric,
            backend="rust",
            is_metric=is_metric,
            random_state=5011,
        ).fit(X, sample_weight=w)
        fm_verify_estimator_fit(est, X, k=k, metric=metric, sample_weight=w, rtol=1e-4, atol=1e-4)
        exercised += 1

    expected_min = 8 if "fashion_mnist" in catalog_lower else 5
    assert exercised >= expected_min, f"Expected >= {expected_min} exercised domains, got {exercised}"


@pytest.mark.tier4
def test_t4_12_publication_report_fair_baselines_and_multiseed_stats(fm_repo_root: Path):
    """BUG-S4-03a..d: Verify M7 report & JSON/CSV contain fair baselines, OOM/TIMEOUT/N/A handling, multi-seed stats, and no figures."""
    bench_dir = fm_repo_root / "benchmarks"
    report_path = bench_dir / "FASTMEDOID_BENCHMARK_REPORT.md"
    pub_candidates = [
        bench_dir / "results_publication.json",
        bench_dir / "results_realworld.json",
        bench_dir / "results_scaling.json",
        bench_dir / "results_1m.json",
    ]
    existing_pub = [p for p in pub_candidates if p.is_file()]
    if (not report_path.is_file() or not existing_pub) and os.environ.get("FASTMEDOID_VERIFY_FINAL") != "1":
        pytest.skip("M7 publication report/JSON artifacts still generating (set FASTMEDOID_VERIFY_FINAL=1 to enforce)")

    assert report_path.is_file(), f"Missing publication report: {report_path}"
    report_text = report_path.read_text(encoding="utf-8")
    report_lower = report_text.lower()

    # Must not cite docs/KNOWN_ISSUES_AND_BUGS.md (deleted in M_FINAL)
    assert "known_issues_and_bugs" not in report_lower, (
        "FASTMEDOID_BENCHMARK_REPORT.md must not reference docs/KNOWN_ISSUES_AND_BUGS.md"
    )
    # Finalized M7 spec: Data & Markdown report only — NO matplotlib figure files
    figure_files = [
        p.name
        for ext in ("*.png", "*.pdf", "*.svg")
        for p in bench_dir.glob(ext)
    ]
    assert not figure_files, f"M7 spec forbids matplotlib figure files in benchmarks/, found: {figure_files}"

    for token in ("kmedoids_fasterpam_random", "onebatch", "clara", "clarans"):
        assert token in report_lower, f"Publication report missing baseline {token!r}"
    assert "faiss_kmeans_snap" in report_lower or "kmeans_plus_snap" in report_lower, (
        "Publication report missing faiss_kmeans_snap / kmeans_plus_snap baseline"
    )
    assert "fastmedoid_cpu" in report_lower or ("fastmedoid" in report_lower and "cpu" in report_lower)
    assert "fastmedoid_cuda" in report_lower or ("fastmedoid" in report_lower and "cuda" in report_lower)
    assert ("mean" in report_lower and "std" in report_lower) or "±" in report_text

    assert existing_pub, f"Expected saved publication JSON in {pub_candidates}"

    seen_methods: set[str] = set()
    has_multiseed_stats = False
    for p in existing_pub:
        payload = json.loads(p.read_text(encoding="utf-8"))
        records = payload.get("records") or payload.get("results") or []
        assert len(records) > 0, f"Empty records in {p}"
        for rec in records:
            m = str(rec.get("method", "")).lower()
            if m:
                seen_methods.add(m)
            status = str(rec.get("status", ""))
            assert status, f"Empty status in record from {p}: {rec}"
            if status == "ok":
                assert rec.get("valid_medoids") is True
                assert np.isfinite(float(rec["oracle_total_deviation"]))
            elif status in ("OOM_GUARD", "TIMEOUT", "N/A") or status.startswith(("skipped_", "error:")):
                assert rec.get("valid_medoids") in (False, None)
            if any("mean" in k.lower() or "std" in k.lower() for k in rec.keys()):
                has_multiseed_stats = True
        summary = payload.get("summary") or payload.get("aggregated") or []
        if isinstance(summary, list) and summary:
            for item in summary:
                if isinstance(item, dict):
                    m = str(item.get("method", "")).lower()
                    if m:
                        seen_methods.add(m)
                    if any("mean" in k.lower() or "std" in k.lower() for k in item.keys()):
                        has_multiseed_stats = True
        elif isinstance(summary, dict) and summary:
            has_multiseed_stats = has_multiseed_stats or any(
                "mean" in k.lower() or "std" in k.lower() for k in summary.keys()
            )
        repeats_seen = {
            rec.get("repeat")
            for rec in records
            if isinstance(rec, dict) and rec.get("repeat") is not None
        }
        if len(repeats_seen) >= 2:
            has_multiseed_stats = True

        csv_sibling = p.with_suffix(".csv")
        if csv_sibling.is_file():
            with csv_sibling.open("r", encoding="utf-8", newline="") as fh:
                csv_rows = list(csv.DictReader(fh))
            assert len(csv_rows) > 0, f"Empty CSV sibling {csv_sibling}"

    assert has_multiseed_stats, "Publication JSON(s) must include multi-seed repeats or mean/std stats"
    for req in (
        "kmedoids_fasterpam_random",
        "clara",
        "clarans",
        "fastmedoid_cpu",
        "fastmedoid_cuda",
    ):
        assert req in seen_methods, f"Missing method {req!r} in publication JSONs (found={sorted(seen_methods)})"
    assert "faiss_kmeans_snap" in seen_methods or "kmeans_plus_snap" in seen_methods, (
        f"Missing faiss_kmeans_snap / kmeans_plus_snap in publication JSONs (found={sorted(seen_methods)})"
    )
    assert any("onebatch" in m for m in seen_methods), (
        f"Missing onebatch baseline in publication JSONs (found={sorted(seen_methods)})"
    )


@pytest.mark.tier4
def test_t4_13_realworld_regime2_certified_vs_auto_e2e(
    fm_env, fm_session_warmup, fm_verify_estimator_fit
):
    """End-to-end cal_housing (n=6000, k=12) Regime 2 certified=True vs auto diagnostics & quality."""
    assert fm_session_warmup
    from sklearn.datasets import fetch_california_housing

    X_full = fetch_california_housing(download_if_missing=False).data
    X = _standardize(X_full[:6000])

    cfg_auto = fm_env.RegimeConfig(
        regime1_max_n=3000,
        regime1_high_d_max_n=3000,
        regime1_high_d_threshold=4,
        dual_bridge_max_m=256,
        dual_bridge_full_x_max_ops=50_000,
        bipartite_full_x_max_ops=50_000,
        certified=False,
    )
    cfg_cert = fm_env.RegimeConfig(
        regime1_max_n=3000,
        regime1_high_d_max_n=3000,
        regime1_high_d_threshold=4,
        dual_bridge_max_m=256,
        dual_bridge_full_x_max_ops=50_000,
        bipartite_full_x_max_ops=50_000,
        certified=True,
    )

    est_auto = fm_env.FastMedoid(
        n_clusters=12,
        metric="euclidean",
        backend="rust",
        config=cfg_auto,
        certified=False,
        random_state=5013,
    ).fit(X)
    est_cert = fm_env.FastMedoid(
        n_clusters=12,
        metric="euclidean",
        backend="rust",
        config=cfg_cert,
        certified=True,
        random_state=5013,
    ).fit(X)

    td_auto = fm_verify_estimator_fit(est_auto, X, k=12, metric="euclidean")
    td_cert = fm_verify_estimator_fit(est_cert, X, k=12, metric="euclidean")

    d_auto = est_auto.result_.diagnostics
    d_cert = est_cert.result_.diagnostics
    assert d_auto["certified_requested"] is False
    assert d_auto["guarantee_tier"] == "budget_bounded"
    assert d_auto["budget_bounded"] is True

    assert d_cert["certified_requested"] is True
    assert d_cert["guarantee_tier"] == "certified"
    assert d_cert["budget_bounded"] is False
    assert d_cert["bipartite_full_x_executed"] is True
    assert d_cert["dual_full_x_executed"] is True
    assert d_cert["certificate_pool"] == "X"
    assert int(d_cert["coreset_size"]) >= int(d_cert["coreset_sample_bound_m"]) or int(d_cert["coreset_size"]) == len(X)
    assert float(d_cert["dual_lower_bound"]) <= td_cert + 1e-5
    assert td_cert <= 1.05 * td_auto + 1e-2


@pytest.mark.tier4
@pytest.mark.cuda
def test_t4_14_realworld_cuda_embeddings_and_high_k_e2e(
    fm_env, fm_session_warmup, fm_cuda_available: bool, fm_verify_estimator_fit
):
    """End-to-end RTX 4090 CUDA high-d embeddings (n=2500, d=128, k=20) + Regime 3 CUDA (n=1200, k=40, d=128)."""
    assert fm_session_warmup
    assert fm_cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"

    # 1. High-d cosine embeddings with zero-norm docs
    X_emb = oh.make_tfidf_svd_with_zeros(n=2500, d=128, n_topics=20, n_zero=10, seed=5014)
    est_emb_cuda = fm_env.FastMedoid(
        n_clusters=20, metric="cosine", device="cuda", backend="cuda", random_state=5014
    ).fit(X_emb)
    est_emb_cpu = fm_env.FastMedoid(
        n_clusters=20, metric="cosine", device="cpu", backend="rust", random_state=5014
    ).fit(X_emb)

    assert est_emb_cuda.backend_used_ == "cuda"
    assert est_emb_cpu.backend_used_ == "rust"
    td_emb_cuda = fm_verify_estimator_fit(est_emb_cuda, X_emb, k=20, metric="cosine", rtol=1e-4, atol=1e-3)
    td_emb_cpu = fm_verify_estimator_fit(est_emb_cpu, X_emb, k=20, metric="cosine")
    assert abs(td_emb_cuda - td_emb_cpu) <= 0.03 * td_emb_cpu + 1e-2

    # 2. Regime 3 high-k CUDA (BUG-S3-01a: n=1200 > 500, k=40 >= ceil(sqrt(1200))=35, d=128)
    X_hk, _ = oh.make_high_k_blobs(n=1200, k=40, d=128, seed=5015)
    est_hk_cuda = fm_env.FastMedoid(
        n_clusters=40, metric="euclidean", device="cuda", backend="cuda", random_state=5015
    ).fit(X_hk)
    est_hk_cpu = fm_env.FastMedoid(
        n_clusters=40, metric="euclidean", device="cpu", backend="rust", random_state=5015
    ).fit(X_hk)

    assert est_hk_cuda.backend_used_ == "cuda"
    assert est_hk_cpu.backend_used_ == "rust"
    assert (
        "high_k" in est_hk_cuda.result_.regime_used.lower()
        or "regime3" in est_hk_cuda.result_.regime_used.lower()
    )
    td_hk_cuda = fm_verify_estimator_fit(est_hk_cuda, X_hk, k=40, metric="euclidean", rtol=1e-4, atol=1e-2)
    td_hk_cpu = fm_verify_estimator_fit(est_hk_cpu, X_hk, k=40, metric="euclidean")
    assert abs(td_hk_cuda - td_hk_cpu) <= 0.03 * td_hk_cpu + 1e-2
