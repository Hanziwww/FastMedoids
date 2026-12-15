# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 4 E2E tests for R7 (fair multi-seed benchmarks, real-world datasets, 4-pillar ablations) & R1/R6 docs.

Complements `test_v2_benchmark_e2e.py` without duplicating its v2 standard/hard/large checks.
Invariant: NEVER import `fast_kmedoids`, `fastmedoid`, or `torch` at module top-level.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest


_PLACEHOLDER_RE = re.compile(r"\b(TBD|TODO|FIXME)\b")

EXPECTED_CONFIG_KEYS = frozenset(
    {
        "suite",
        "regimes",
        "quick",
        "metrics",
        "methods",
        "repeats",
        "seed",
        "max_dense_n",
        "measure_memory",
    }
)

EXPECTED_RECORD_KEYS = frozenset(
    {
        "n",
        "k",
        "d",
        "metric",
        "method",
        "dataset_tag",
        "weighted",
        "status",
        "oracle_total_deviation",
        "reported_total_deviation",
        "reported_vs_oracle_diff",
        "rel_gap_pct",
        "rel_gap_vs_fast_pam1_pct",
        "wall_time_sec",
        "dist_matrix_time_sec",
        "solver_only_time_sec",
        "peak_cpu_mem_mb",
        "peak_gpu_mem_mb",
        "valid_medoids",
        "regime_used",
        "n_distance_evals",
        "regime_tag",
        "repeat",
    }
)


def _load_script(path: Path, mod_name: str) -> Any:
    assert path.is_file(), f"Required script missing: {path}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_9_23_schema(payload: dict[str, Any]) -> None:
    assert set(payload["config"].keys()) == EXPECTED_CONFIG_KEYS
    assert len(payload["config"]) == 9
    assert isinstance(payload["records"], list) and len(payload["records"]) > 0
    for rec in payload["records"]:
        assert set(rec.keys()) == EXPECTED_RECORD_KEYS
        assert len(rec) == 23


# ---------------------------------------------------------------------------
# R7: Fair Publication Benchmarks & 9/23 Schema Preservation
# ---------------------------------------------------------------------------


@pytest.mark.tier4
def test_r7_benchmarks_new_fair_baselines_and_9_23_schema(repo_root: Path):
    rb = _load_script(repo_root / "benchmarks" / "run_benchmarks.py", "r7_run_benchmarks")

    # 4-Tier Baseline Portfolio + M7 suites
    for required_method in (
        # Tier 1: FastMedoid Family
        "fastmedoid_cpu",
        "fastmedoid_cuda",
        "fastmedoid_certified",
        "fastmedoid_v2_python",
        # Tier 2: Academic SOTA
        "kmedoids_fasterpam_random",
        "kmedoids_fasterpam_build",
        "kmedoids_fastpam1",
        "kmedoids_fasterclara",
        "onebatch",
        "bandit_pam_ref",
        "bandit_pam_pp_ref",
        "coreset_fasterpam",
        # Tier 3: Industry & Production Workhorses
        "faiss_kmeans_snap",
        "sklearn_kmeans_snap",
        "sklearn_minibatch_kmeans_snap",
        "kmeans_plus_snap",
        "kmedoids_alternating",
        "pyclustering_pam",
        "pamae_ref",
        # Tier 4: Classical & Exact Oracles
        "classic_pam",
        "fast_pam1",
        "faster_pam",
        "clara",
        "clarans",
        "highs_ilp",
    ):
        assert required_method in rb.AVAILABLE_METHODS, (
            f"Missing R7 method {required_method!r} in AVAILABLE_METHODS"
        )

    for suite_name in ("standard", "hard", "large", "all", "realworld", "scaling", "1m", "publication"):
        assert suite_name in rb.SUITE_CHOICES, f"Missing M7 suite {suite_name!r}"

    methods = [
        "fastmedoid_cpu",
        "kmedoids_fasterpam_random",
        "onebatch",
        "faiss_kmeans_snap",
        "kmeans_plus_snap",
    ]
    payload = rb.run_benchmark_suite(
        suite="standard",
        n_list=[60],
        k_list=[4],
        d_list=[6],
        metrics=["euclidean"],
        methods=methods,
        seed=42,
    )
    _assert_9_23_schema(payload)
    assert len(payload["records"]) == len(methods)

    by_method = {r["method"]: r for r in payload["records"]}
    assert set(by_method.keys()) == set(methods)
    for meth, rec in by_method.items():
        if meth == "faiss_kmeans_snap" and rec["status"] == "skipped_not_installed":
            continue
        assert rec["status"] == "ok", f"{meth} failed with status={rec['status']!r}"
        assert rec["valid_medoids"] is True
        oracle_td = rec["oracle_total_deviation"]
        assert oracle_td is not None and np.isfinite(oracle_td) and oracle_td >= 0.0
        assert rec["reported_vs_oracle_diff"] <= 1e-5 * max(1.0, oracle_td)
        assert rec["wall_time_sec"] is not None and rec["wall_time_sec"] >= 0.0
        assert rec["solver_only_time_sec"] is not None and rec["solver_only_time_sec"] >= 0.0
        assert rec["dist_matrix_time_sec"] is not None and rec["dist_matrix_time_sec"] >= 0.0

    # Metric-restricted N/A and O(n^2) memory-cap guardrails
    assert (
        rb._check_preflight_status(
            "faiss_kmeans_snap", 60, 4, "manhattan", max_dense_n=5000, max_ilp_n=40, is_weighted=False
        )
        == "skipped_metric_unsupported"
    )
    assert (
        rb._check_preflight_status(
            "fast_pam1", 6000, 4, "euclidean", max_dense_n=5000, max_ilp_n=40, is_weighted=False
        )
        == "skipped_o_n2_memory_cap"
    )
    dummy_rec = dict(payload["records"][0])
    dummy_rec["status"] = "skipped_metric_unsupported"
    dummy_rec["oracle_total_deviation"] = None
    assert "N/A" in rb.format_summary_table([dummy_rec])

    # Confirm kmedoids_fasterpam_random init="random", OOM_GUARD, and TIMEOUT support
    rb_src = (repo_root / "benchmarks" / "run_benchmarks.py").read_text(encoding="utf-8")
    assert 'init="random"' in rb_src or "init='random'" in rb_src
    assert "OOM_GUARD" in rb_src and "TIMEOUT" in rb_src


@pytest.mark.tier4
def test_r7_benchmarks_multi_seed_mean_std_aggregation(repo_root: Path, tmp_path: Path):
    rb = _load_script(repo_root / "benchmarks" / "run_benchmarks.py", "r7_run_benchmarks_ms")
    methods = ["fastmedoid_cpu", "kmedoids_fasterpam_random"]
    payload = rb.run_benchmark_suite(
        suite="standard",
        n_list=[60],
        k_list=[4],
        d_list=[6],
        metrics=["euclidean"],
        methods=methods,
        repeats=3,
        seed=100,
    )
    _assert_9_23_schema(payload)
    assert payload["config"]["repeats"] == 3
    assert len(payload["records"]) == 6
    assert "summary" in payload and len(payload["summary"]) == len(methods)
    assert "publication_meta" in payload

    for meth in methods:
        recs = [r for r in payload["records"] if r["method"] == meth]
        assert {int(r["repeat"]) for r in recs} == {0, 1, 2}
        assert all(r["status"] == "ok" and r["valid_medoids"] is True for r in recs)
        tds = np.array([float(r["oracle_total_deviation"]) for r in recs], dtype=np.float64)
        times = np.array([float(r["wall_time_sec"]) for r in recs], dtype=np.float64)
        assert np.isfinite(np.mean(tds)) and np.std(tds) >= 0.0
        assert np.isfinite(np.mean(times)) and np.std(times) >= 0.0

    summary_by_method = {row["method"]: row for row in payload["summary"]}
    assert set(summary_by_method.keys()) == set(methods)
    for meth, srow in summary_by_method.items():
        assert srow["status"] == "ok"
        assert srow["repeats"] == 3
        assert srow["mean_td"] is not None and srow["std_td"] is not None and srow["median_td"] is not None
        assert srow["mean_end_to_end_time_s"] is not None and srow["mean_solver_only_time_s"] is not None
        assert len(srow["seed_stats"]["seeds"]) == 3

    csv_out = tmp_path / "r7_summary.csv"
    rb.write_csv_report(payload, csv_out)
    assert csv_out.is_file()
    assert (tmp_path / "r7_summary_records.csv").is_file()


@pytest.mark.tier4
@pytest.mark.cuda
def test_r7_benchmarks_fastmedoid_cuda_runner(repo_root: Path, cuda_available: bool):
    if not cuda_available:
        pytest.skip("CUDA device not available")
    rb = _load_script(repo_root / "benchmarks" / "run_benchmarks.py", "r7_run_benchmarks_cuda")
    payload = rb.run_benchmark_suite(
        suite="standard",
        n_list=[200],
        k_list=[5],
        d_list=[64],
        metrics=["euclidean"],
        methods=["fastmedoid_cuda"],
        seed=42,
    )
    _assert_9_23_schema(payload)
    assert len(payload["records"]) == 1
    rec = payload["records"][0]
    assert rec["status"] == "ok", f"fastmedoid_cuda failed: {rec['status']}"
    assert rec["valid_medoids"] is True
    assert rec["reported_vs_oracle_diff"] <= 1e-4 * max(1.0, rec["oracle_total_deviation"])


# ---------------------------------------------------------------------------
# R7: Offline Multi-Modal Real-World Datasets & 4-Pillar Ablations
# ---------------------------------------------------------------------------


@pytest.mark.tier4
def test_r7_realworld_datasets_offline_multi_modal_loaders(
    repo_root: Path, verify_medoid_result
):
    rw_path = repo_root / "benchmarks" / "realworld_datasets.py"
    rw = _load_script(rw_path, "r7_realworld_datasets")
    fm = importlib.import_module("fastmedoid")

    loaded_specs: list[tuple[str, np.ndarray, int, str, Any]] = []

    # Discover dataset registry or loader entrypoint cleanly
    for attr in ("load_realworld_datasets", "get_realworld_datasets", "load_all_datasets"):
        fn = getattr(rw, attr, None)
        if callable(fn):
            try:
                items = fn(quick=True)
            except TypeError:
                items = fn()
            if isinstance(items, dict):
                iter_items = list(items.items())
            else:
                iter_items = [
                    (getattr(it, "name", f"ds_{i}"), it) for i, it in enumerate(items)
                ]
            for name, item in iter_items:
                if isinstance(item, dict):
                    arr = np.asarray(item.get("data", item.get("X", item.get("D"))), dtype=np.float64)
                    k = int(item.get("k", 5))
                    metric = str(item.get("metric", "euclidean"))
                    is_metric = item.get("is_metric", None)
                else:
                    arr = np.asarray(
                        getattr(item, "data", getattr(item, "X", getattr(item, "D"))),
                        dtype=np.float64,
                    )
                    k = int(getattr(item, "k", 5))
                    metric = str(getattr(item, "metric", "euclidean"))
                    is_metric = getattr(item, "is_metric", None)
                loaded_specs.append((str(name), arr, k, metric, is_metric))
            break

    if not loaded_specs:
        # Fallback: inspect load_* functions exposed by realworld_datasets.py
        for fname in sorted(dir(rw)):
            if not fname.startswith("load_"):
                continue
            fn = getattr(rw, fname)
            if not callable(fn):
                continue
            out = fn()
            if isinstance(out, dict):
                arr = np.asarray(out.get("data", out.get("X", out.get("D"))), dtype=np.float64)
                k = int(out.get("k", 5))
                metric = str(out.get("metric", "euclidean"))
                is_metric = out.get("is_metric", None)
            elif isinstance(out, tuple):
                arr = np.asarray(out[0], dtype=np.float64)
                k = int(out[1]) if len(out) > 1 and isinstance(out[1], (int, np.integer)) else 5
                metric = str(out[2]) if len(out) > 2 and isinstance(out[2], str) else "euclidean"
                is_metric = None
            else:
                arr = np.asarray(out, dtype=np.float64)
                k, metric, is_metric = 5, "euclidean", None
            loaded_specs.append((fname, arr, k, metric, is_metric))

    assert len(loaded_specs) >= 7, (
        f"Expected >= 7 offline real-world datasets across 7 domains, got {len(loaded_specs)}"
    )
    if hasattr(rw, "AVAILABLE_DATASETS"):
        domains = {str(spec["domain"]) for spec in rw.AVAILABLE_DATASETS.values()}
        for req_domain in (
            "vision_digits",
            "vision_objects",
            "text_embeddings",
            "tabular_ml",
            "scrna_seq",
            "geospatial_highk",
            "non_euclidean_graph",
            "non_euclidean_asymmetric",
            "scale_1m",
        ):
            assert req_domain in domains, f"Missing M7 domain {req_domain!r} in AVAILABLE_DATASETS"
    joined_names = " ".join(name.lower() for name, *_ in loaded_specs)
    modality_hits = sum(
        1
        for kw in ("digit", "housing", "covtype", "geo", "embed", "graph", "mnist", "scrna", "asymmetric")
        if kw in joined_names
    )
    assert modality_hits >= 5, f"Expected multi-modal realworld datasets, found {[s[0] for s in loaded_specs]}"

    for name, arr, k, metric, is_metric in loaded_specs:
        assert arr.ndim == 2 and arr.shape[0] > k >= 2
        assert np.all(np.isfinite(arr)), f"Non-finite values in dataset {name}"
        # Slice large datasets so E2E verification stays fast while testing real data
        if metric == "precomputed" and arr.shape[0] > 400:
            sub = np.ascontiguousarray(arr[:400, :400])
            k_eff = min(k, 10)
        elif metric != "precomputed" and arr.shape[0] > 1000:
            sub = np.ascontiguousarray(arr[:1000])
            k_eff = min(k, 10)
        else:
            sub = np.ascontiguousarray(arr)
            k_eff = min(k, sub.shape[0] - 1)
        est = fm.FastMedoid(
            n_clusters=k_eff,
            metric=metric,
            is_metric=is_metric,
            backend="rust",
            random_state=42,
        ).fit(sub)
        verify_medoid_result(est.result_, sub, k=k_eff, metric=metric)


@pytest.mark.tier4
def test_r7_run_ablations_4_pillar_cli_and_report(repo_root: Path, tmp_path: Path):
    script = repo_root / "benchmarks" / "run_ablations.py"
    assert script.is_file(), f"Missing {script}"

    help_proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, f"--help failed:\n{help_proc.stderr}"
    help_text = help_proc.stdout + "\n" + help_proc.stderr

    out_json = tmp_path / "r7_ablations.json"
    out_csv = tmp_path / "r7_ablations.csv"
    cmd = [sys.executable, str(script)]
    if "--quick" in help_text:
        cmd.append("--quick")
    if "--repeats" in help_text:
        cmd.extend(["--repeats", "1"])
    if "--no-cuda" in help_text:
        cmd.append("--no-cuda")
    if "--output-json" in help_text:
        cmd.extend(["--output-json", str(out_json)])
    elif "--output-dir" in help_text:
        cmd.extend(["--output-dir", str(tmp_path)])
    elif "--output" in help_text:
        cmd.extend(["--output", str(out_json)])
    if "--output-csv" in help_text:
        cmd.extend(["--output-csv", str(out_csv)])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    assert proc.returncode == 0, f"run_ablations.py failed:\n{proc.stdout}\n{proc.stderr}"

    if not out_json.is_file():
        jsons = sorted(tmp_path.glob("*.json"))
        assert jsons, f"No ablation JSON written in {tmp_path}"
        out_json = jsons[0]

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    records = payload.get("records") or payload.get("results") or []
    assert isinstance(records, list) and len(records) >= 4
    ablation_ids = payload.get("summary", {}).get("ablation_ids_covered", [])
    for aid in ("A1", "A2", "A3", "A4", "A5", "A6"):
        assert aid in ablation_ids, f"Missing ablation pillar {aid!r}"
    if "--output-csv" in help_text:
        assert out_csv.is_file()

    bench_dir = repo_root / "benchmarks"
    report_path = bench_dir / "FASTMEDOID_BENCHMARK_REPORT.md"
    assert report_path.is_file(), f"Missing {report_path}"
    report_text = report_path.read_text(encoding="utf-8")
    assert len(report_text.strip()) > 500
    assert not _PLACEHOLDER_RE.findall(report_text)
    # No Matplotlib figures policy in M7 deliverables
    fig_exts = {".png", ".jpg", ".jpeg", ".svg", ".eps", ".pdf"}
    fig_files = [p for p in bench_dir.iterdir() if p.is_file() and p.suffix.lower() in fig_exts]
    assert not fig_files, f"Unexpected figure files in benchmarks/: {fig_files}"


# ---------------------------------------------------------------------------
# R1 & R6: Foundational Monograph, GPU Suitability, and Final Cleanup Gate
# ---------------------------------------------------------------------------


@pytest.mark.tier4
def test_r1_r6_docs_monograph_gpu_suitability_and_cleanup_gate(docs_dir: Path):
    monograph_path = docs_dir / "FOUNDATIONAL_THEORY_MONOGRAPH.md"
    assert monograph_path.is_file(), f"Missing {monograph_path}"
    mono_text = monograph_path.read_text(encoding="utf-8")
    assert len(mono_text.encode("utf-8")) > 10_000, "FOUNDATIONAL_THEORY_MONOGRAPH.md too short"
    mono_placeholders = _PLACEHOLDER_RE.findall(mono_text)
    assert not mono_placeholders, f"Placeholders in monograph: {mono_placeholders}"
    mono_lower = mono_text.lower()
    for kw in ("theorem", "higham", "trishell", "dualbridge", "bandit", "splitmerge"):
        assert kw in mono_lower, f"Monograph missing key topic {kw!r}"

    gpu_doc_path = docs_dir / "GPU_SUITABILITY_ANALYSIS.md"
    assert gpu_doc_path.is_file(), f"Missing {gpu_doc_path}"
    gpu_text = gpu_doc_path.read_text(encoding="utf-8")
    gpu_placeholders = _PLACEHOLDER_RE.findall(gpu_text)
    assert not gpu_placeholders, f"Placeholders in GPU_SUITABILITY_ANALYSIS.md: {gpu_placeholders}"

    if os.environ.get("FASTMEDOID_VERIFY_FINAL") == "1":
        known_issues = docs_dir / "KNOWN_ISSUES_AND_BUGS.md"
        assert not known_issues.exists(), (
            f"FASTMEDOID_VERIFY_FINAL=1 requires {known_issues} to be deleted"
        )
