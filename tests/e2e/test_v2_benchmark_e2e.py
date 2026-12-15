# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 4 E2E tests: Benchmark harness contracts, schema parity, skip rules, and hard workloads."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import oracle_utils as ou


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

_BENCH_MOD_CACHE: Any = None


def _load_run_benchmarks(repo_root: Path) -> Any:
    """Lazily load `benchmarks/run_benchmarks.py` without top-level `fast_kmedoids` import."""
    global _BENCH_MOD_CACHE
    if _BENCH_MOD_CACHE is not None:
        return _BENCH_MOD_CACHE
    script_path = repo_root / "benchmarks" / "run_benchmarks.py"
    spec = importlib.util.spec_from_file_location("run_benchmarks_e2e_lazy", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _BENCH_MOD_CACHE = mod
    return mod


def _assert_benchmark_payload_schema(payload: dict[str, Any], repo_root: Path) -> None:
    assert "config" in payload and "records" in payload
    assert isinstance(payload["config"], dict)
    assert isinstance(payload["records"], list) and len(payload["records"]) > 0
    assert set(payload["config"].keys()) == EXPECTED_CONFIG_KEYS
    assert len(payload["config"]) == 9

    for rec in payload["records"]:
        assert set(rec.keys()) == EXPECTED_RECORD_KEYS
        assert len(rec) == 23

    ref_std = repo_root / "benchmarks" / "results_standard.json"
    if ref_std.is_file():
        ref_payload = json.loads(ref_std.read_text(encoding="utf-8"))
        assert set(payload["config"].keys()) == set(ref_payload["config"].keys())
        assert set(payload["records"][0].keys()) == set(ref_payload["records"][0].keys())


@pytest.mark.tier4
def test_v2_t4_01_benchmark_cli_quick_standard_subprocess(fk_env, repo_root: Path, tmp_path: Path):
    assert fk_env.GeoBanditMedoids is not None
    script = repo_root / "benchmarks" / "run_benchmarks.py"
    out_json = tmp_path / "std_quick.json"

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
            "geobandit_cpu,fast_pam1",
            "--output-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Benchmark CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_json.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    _assert_benchmark_payload_schema(payload, repo_root)

    assert payload["config"]["suite"] == "standard"
    assert payload["config"]["quick"] is True
    assert payload["config"]["metrics"] == ["euclidean"]
    assert payload["config"]["methods"] == ["geobandit_cpu", "fast_pam1"]

    records = payload["records"]
    assert len(records) == 8  # (n=200, 1000) x (k=5, 20) x 2 methods
    for rec in records:
        assert rec["status"] == "ok"
        assert rec["valid_medoids"] is True
        oracle_td = rec["oracle_total_deviation"]
        assert oracle_td is not None and np.isfinite(oracle_td) and oracle_td >= 0.0
        assert rec["reported_vs_oracle_diff"] <= 1e-6 * max(1.0, oracle_td)
        assert rec["rel_gap_pct"] is not None and rec["rel_gap_pct"] >= 0.0
        assert rec["wall_time_sec"] is not None and rec["wall_time_sec"] >= 0.0
        assert isinstance(rec["regime_used"], str) and len(rec["regime_used"]) > 0


@pytest.mark.tier4
def test_v2_t4_02_benchmark_programmatic_standard_and_schema_parity(fk_env, repo_root: Path):
    rb = _load_run_benchmarks(repo_root)
    metrics = ["euclidean", "manhattan", "cosine"]
    methods = ["geobandit_cpu", "fast_pam1", "faster_pam", "clara"]

    payload = rb.run_benchmark_suite(
        suite="standard",
        n_list=[60],
        k_list=[3],
        d_list=[4],
        metrics=metrics,
        methods=methods,
        seed=42,
    )
    _assert_benchmark_payload_schema(payload, repo_root)
    assert len(payload["records"]) == len(metrics) * len(methods)

    for metric in metrics:
        cell = {r["method"]: r for r in payload["records"] if r["metric"] == metric}
        assert set(cell.keys()) == set(methods)
        for meth, rec in cell.items():
            assert rec["status"] == "ok", f"{metric}/{meth} status={rec['status']}"
            assert rec["valid_medoids"] is True
            assert rec["weighted"] is False
            assert rec["dataset_tag"] == "gaussian_blobs"
            assert rec["reported_vs_oracle_diff"] <= 1e-6 * max(1.0, rec["oracle_total_deviation"])

        # Independently recompute oracle_total_deviation on generated deterministic data
        X = rb.generate_benchmark_data(n=60, k=3, d=4, metric=metric, seed=42)
        est = fk_env.GeoBanditMedoids(
            n_clusters=3, metric=metric, method="auto", device="cpu", random_state=42
        ).fit(X)
        indep_geo_td, _ = ou.oracle_total_deviation(X, est.medoid_indices_, metric=metric)
        assert np.isclose(
            indep_geo_td, cell["geobandit_cpu"]["oracle_total_deviation"], rtol=1e-9, atol=1e-9
        )

        res_fp1 = fk_env.exact.fast_pam1(X, k=3, metric=metric, init="build", random_state=42)
        indep_fp1_td, _ = ou.oracle_total_deviation(X, res_fp1.medoid_indices, metric=metric)
        assert np.isclose(
            indep_fp1_td, cell["fast_pam1"]["oracle_total_deviation"], rtol=1e-9, atol=1e-9
        )

        geo_td = cell["geobandit_cpu"]["oracle_total_deviation"]
        fp1_td = cell["fast_pam1"]["oracle_total_deviation"]
        clara_td = cell["clara"]["oracle_total_deviation"]
        assert np.isclose(geo_td, fp1_td, rtol=1e-6, atol=1e-6)
        assert geo_td <= clara_td + 1e-7


@pytest.mark.tier4
def test_v2_t4_03_benchmark_hard_workloads_all_8_tags(fk_env, repo_root: Path):
    rb = _load_run_benchmarks(repo_root)

    payload_80 = rb.run_benchmark_suite(
        suite="hard",
        quick=True,
        n_list=[80],
        metrics=["euclidean", "sqeuclidean", "chebyshev", "precomputed"],
        methods=["geobandit_cpu", "faster_pam", "highs_ilp"],
        seed=42,
    )
    _assert_benchmark_payload_schema(payload_80, repo_root)

    expected_hard_tags = {
        "outlier_01pct",
        "bimodal_70_30_outliers",
        "symmetric_ring_manifold",
        "arya_1swap_trap",
        "pareto_heavy_weights",
        "high_d_128_1024",
        "asymmetric_precomputed",
    }
    observed_tags = {r["dataset_tag"] for r in payload_80["records"]}
    assert expected_hard_tags.issubset(observed_tags)

    # Also verify the 8th `generate_hard_workload` tag ("gaussian_blobs") directly
    X_gb, w_gb, im_gb = rb.generate_hard_workload("gaussian_blobs", n=80, k=5, d=8, metric="euclidean", seed=42)
    assert w_gb is None and im_gb is None
    est_gb = fk_env.GeoBanditMedoids(n_clusters=5, metric="euclidean", method="auto", device="cpu", random_state=42).fit(X_gb)
    gb_td, _ = ou.oracle_total_deviation(X_gb, est_gb.medoid_indices_, metric="euclidean")
    assert np.isclose(est_gb.inertia_, gb_td, rtol=1e-7, atol=1e-9)

    for rec in payload_80["records"]:
        if rec["dataset_tag"] == "pareto_heavy_weights":
            assert rec["weighted"] is True
        else:
            assert rec["weighted"] is False

        if rec["method"] == "highs_ilp":
            assert rec["status"] == "skipped_ilp_n_cap"
            assert rec["valid_medoids"] is False
            assert rec["oracle_total_deviation"] is None
        else:
            assert rec["status"] == "ok"
            assert rec["valid_medoids"] is True
            oracle_td = rec["oracle_total_deviation"]
            assert oracle_td is not None and np.isfinite(oracle_td)
            assert rec["reported_vs_oracle_diff"] <= 1e-5 * max(1.0, oracle_td)

    # n=24: highs_ilp runs and matches exact optimum
    payload_24 = rb.run_benchmark_suite(
        suite="hard",
        quick=True,
        n_list=[24],
        metrics=["euclidean"],
        methods=["geobandit_cpu", "highs_ilp"],
        seed=42,
    )
    _assert_benchmark_payload_schema(payload_24, repo_root)
    ilp_24 = [r for r in payload_24["records"] if r["method"] == "highs_ilp"]
    assert len(ilp_24) > 0
    for rec in ilp_24:
        assert rec["status"] == "ok"
        assert rec["valid_medoids"] is True
        assert rec["rel_gap_pct"] == pytest.approx(0.0, abs=1e-7)

    # Independent oracle_exact_ilp check on n=24 arya_1swap_trap
    X_a24, _, _ = rb.generate_hard_workload("arya_1swap_trap", n=24, k=10, d=2, metric="euclidean", seed=42)
    D_a24 = ou.oracle_pairwise_distances(X_a24, metric="euclidean")
    _, exact_a24_td = ou.oracle_exact_ilp(D_a24, k=10)
    arya_ilp_rec = next(
        r for r in ilp_24 if r["dataset_tag"] == "arya_1swap_trap"
    )
    assert np.isclose(arya_ilp_rec["oracle_total_deviation"], exact_a24_td, rtol=1e-7, atol=1e-9)

    # Verify external no-weights skip contract on pareto_heavy_weights
    payload_ext = rb.run_benchmark_suite(
        suite="hard",
        quick=True,
        n_list=[30],
        metrics=["euclidean"],
        methods=["geobandit_cpu", "kmedoids_fasterpam"],
        seed=42,
    )
    pareto_ext = [
        r
        for r in payload_ext["records"]
        if r["dataset_tag"] == "pareto_heavy_weights" and r["method"] == "kmedoids_fasterpam"
    ]
    assert len(pareto_ext) == 1
    assert pareto_ext[0]["weighted"] is True
    assert pareto_ext[0]["status"] in ("skipped_weights_unsupported", "skipped_not_installed")


@pytest.mark.tier4
def test_v2_t4_04_benchmark_large_style_and_skip_contracts(fk_env, repo_root: Path):
    assert fk_env.GeoBanditMedoids is not None
    rb = _load_run_benchmarks(repo_root)

    payload = rb.run_benchmark_suite(
        suite="large",
        n_list=[1200],
        k_list=[10],
        d_list=[16],
        metrics=["euclidean", "cosine"],
        methods=["geobandit_cpu", "faster_pam", "clara"],
        max_dense_n=500,
        measure_memory=True,
        seed=42,
    )
    _assert_benchmark_payload_schema(payload, repo_root)
    assert len(payload["records"]) == 6

    for metric in ("euclidean", "cosine"):
        cell = {r["method"]: r for r in payload["records"] if r["metric"] == metric}
        fp = cell["faster_pam"]
        assert fp["status"] == "skipped_o_n2_memory_cap"
        assert fp["valid_medoids"] is False
        assert fp["oracle_total_deviation"] is None

        for meth in ("geobandit_cpu", "clara"):
            rec = cell[meth]
            assert rec["status"] == "ok"
            assert rec["valid_medoids"] is True
            assert rec["peak_cpu_mem_mb"] is not None and rec["peak_cpu_mem_mb"] >= 0.0
            assert rec["reported_vs_oracle_diff"] <= 1e-6 * max(1.0, rec["oracle_total_deviation"])

        assert (
            cell["geobandit_cpu"]["oracle_total_deviation"]
            <= 1.05 * cell["clara"]["oracle_total_deviation"] + 1e-7
        )

    # Skip contract: k >= n in suite skips cells cleanly, and _run_single_method emits skipped_k_ge_n
    payload_k_ge_n = rb.run_benchmark_suite(
        suite="standard",
        n_list=[20],
        k_list=[20],
        d_list=[4],
        metrics=["euclidean"],
        methods=["geobandit_cpu"],
        seed=42,
    )
    assert payload_k_ge_n["records"] == []

    X_small = rb.generate_benchmark_data(n=20, k=4, d=4, metric="euclidean", seed=42)
    rec_k_gt_n = rb._run_single_method(
        method="geobandit_cpu",
        X=X_small,
        k=21,
        metric="euclidean",
        seed=42,
        max_dense_n=500,
    )
    assert rec_k_gt_n["status"] == "skipped_k_ge_n"
    assert rec_k_gt_n["valid_medoids"] is False

    # Skip contract: precomputed with n > max_dense_n emits skipped_o_n2_memory_cap
    payload_pre = rb.run_benchmark_suite(
        suite="standard",
        n_list=[100],
        k_list=[4],
        d_list=[4],
        metrics=["precomputed"],
        methods=["geobandit_cpu"],
        max_dense_n=50,
        seed=42,
    )
    assert len(payload_pre["records"]) == 1
    assert payload_pre["records"][0]["status"] == "skipped_o_n2_memory_cap"
    assert payload_pre["records"][0]["valid_medoids"] is False
    assert payload_pre["records"][0]["oracle_total_deviation"] is None


@pytest.mark.tier4
def test_v2_t4_05_realworld_hard_workloads_and_v1_json_contracts(
    fk_env, verify_medoid_result, repo_root: Path
):
    rb = _load_run_benchmarks(repo_root)

    # 1. arya_1swap_trap (n=310, k=10, d=2, euclidean)
    X_arya, _, _ = rb.generate_hard_workload(
        "arya_1swap_trap", n=310, k=10, d=2, metric="euclidean", seed=0
    )
    est_arya = fk_env.GeoBanditMedoids(
        n_clusters=10, metric="euclidean", method="auto", device="cpu", random_state=0
    ).fit(X_arya)
    c_arya = verify_medoid_result(est_arya.result_, X_arya, k=10, metric="euclidean")
    chk_arya = rb.chunked_oracle_total_deviation(X_arya, est_arya.medoid_indices_, metric="euclidean")
    assert np.isclose(c_arya, chk_arya, rtol=1e-9, atol=1e-9)
    rand_arya = rb.chunked_oracle_total_deviation(
        X_arya, np.arange(10, dtype=np.int64), metric="euclidean"
    )
    fp_arya = fk_env.exact.faster_pam(X_arya, k=10, metric="euclidean", random_state=0)
    c_fp_arya = verify_medoid_result(fp_arya, X_arya, k=10, metric="euclidean")
    assert c_arya < 0.65 * rand_arya
    assert c_arya <= 1.05 * c_fp_arya + 1e-7

    # 2. symmetric_ring_manifold (n=400, k=20, d=2 and d=3, euclidean)
    for dim in (2, 3):
        X_ring, _, _ = rb.generate_hard_workload(
            "symmetric_ring_manifold", n=400, k=20, d=dim, metric="euclidean", seed=42
        )
        est_ring = fk_env.GeoBanditMedoids(
            n_clusters=20, metric="euclidean", method="auto", device="cpu", random_state=42
        ).fit(X_ring)
        c_ring = verify_medoid_result(est_ring.result_, X_ring, k=20, metric="euclidean")
        chk_ring = rb.chunked_oracle_total_deviation(
            X_ring, est_ring.medoid_indices_, metric="euclidean"
        )
        assert np.isclose(c_ring, chk_ring, rtol=1e-9, atol=1e-9)
        if dim == 2:
            rand_ring = rb.chunked_oracle_total_deviation(
                X_ring, np.arange(20, dtype=np.int64), metric="euclidean"
            )
            assert c_ring < 0.50 * rand_ring
        else:
            # For d=3 torus, u/v are i.i.d. uniform, so compare against both a clustered slice
            # (>50% improvement) and faster_pam parity (<= 1.05x).
            clustered_slice = np.argsort(X_ring[:, 0])[:20]
            base_ring = rb.chunked_oracle_total_deviation(
                X_ring, clustered_slice, metric="euclidean"
            )
            assert c_ring < 0.50 * base_ring
            fp_ring = fk_env.exact.faster_pam(X_ring, k=20, metric="euclidean", random_state=42)
            c_fp_ring = verify_medoid_result(fp_ring, X_ring, k=20, metric="euclidean")
            assert c_ring <= 1.05 * c_fp_ring + 1e-7

    # 3. pareto_heavy_weights (n=1500, k=10, d=8, euclidean)
    X_par, w_par, _ = rb.generate_hard_workload(
        "pareto_heavy_weights", n=1500, k=10, d=8, metric="euclidean", seed=42
    )
    assert w_par is not None
    est_par = fk_env.GeoBanditMedoids(
        n_clusters=10, metric="euclidean", method="auto", device="cpu", random_state=42
    ).fit(X_par, sample_weight=w_par)
    c_par = verify_medoid_result(
        est_par.result_, X_par, k=10, metric="euclidean", sample_weight=w_par
    )
    chk_par = rb.chunked_oracle_total_deviation(
        X_par, est_par.medoid_indices_, metric="euclidean", sample_weight=w_par
    )
    assert np.isclose(c_par, chk_par, rtol=1e-9, atol=1e-9)
    rand_par = rb.chunked_oracle_total_deviation(
        X_par, np.arange(10, dtype=np.int64), metric="euclidean", sample_weight=w_par
    )
    assert c_par < 0.60 * rand_par

    # 4. high_d_128_1024 chebyshev (n=300, k=8, d=256)
    X_hi, _, _ = rb.generate_hard_workload(
        "high_d_128_1024", n=300, k=8, d=256, metric="chebyshev", seed=42
    )
    est_hi = fk_env.GeoBanditMedoids(
        n_clusters=8, metric="chebyshev", method="auto", device="cpu", random_state=42
    ).fit(X_hi)
    c_hi = verify_medoid_result(est_hi.result_, X_hi, k=8, metric="chebyshev")
    chk_hi = rb.chunked_oracle_total_deviation(X_hi, est_hi.medoid_indices_, metric="chebyshev")
    assert np.isclose(c_hi, chk_hi, rtol=1e-9, atol=1e-9)
    fp_hi = fk_env.exact.faster_pam(X_hi, k=8, metric="chebyshev", random_state=42)
    c_fp_hi = verify_medoid_result(fp_hi, X_hi, k=8, metric="chebyshev")
    assert c_hi <= 1.05 * c_fp_hi + 1e-7

    # 5. asymmetric_precomputed (n=150, k=5, is_metric=False)
    D_asym, _, im_asym = rb.generate_hard_workload(
        "asymmetric_precomputed", n=150, k=5, d=150, metric="precomputed", seed=42
    )
    assert im_asym is False
    est_asym = fk_env.GeoBanditMedoids(
        n_clusters=5, metric="precomputed", method="auto", device="cpu", is_metric=False, random_state=42
    ).fit(D_asym)
    c_asym = verify_medoid_result(est_asym.result_, D_asym, k=5, metric="precomputed")
    chk_asym = rb.chunked_oracle_total_deviation(
        D_asym, est_asym.medoid_indices_, metric="precomputed"
    )
    assert np.isclose(c_asym, chk_asym, rtol=1e-9, atol=1e-9)
    fp_asym = fk_env.exact.faster_pam(
        D_asym, k=5, metric="precomputed", is_metric=False, random_state=42
    )
    c_fp_asym = verify_medoid_result(fp_asym, D_asym, k=5, metric="precomputed")
    assert c_asym <= 1.05 * c_fp_asym + 1e-7

    # 6. Read-only validation of existing benchmark result snapshots
    for fname in ("results_standard.json", "results_hard.json", "results_large.json"):
        snap_path = repo_root / "benchmarks" / fname
        if not snap_path.is_file():
            continue
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        _assert_benchmark_payload_schema(snap, repo_root)
        ok_recs = [r for r in snap["records"] if r["status"] == "ok"]
        assert len(ok_recs) > 0, f"No 'ok' records in {fname}"
        for rec in ok_recs:
            assert rec["valid_medoids"] is True
            otd = rec["oracle_total_deviation"]
            assert otd is not None and np.isfinite(otd) and otd >= 0.0
            assert rec["reported_vs_oracle_diff"] <= 1e-4 * max(1.0, otd)
