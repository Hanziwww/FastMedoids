# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 4 E2E tests: Real-world application workloads + benchmark runner smoke test."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import oracle_utils as ou


@pytest.mark.tier4
@pytest.mark.slow
def test_t4_01_high_d_normalized_text_image_embeddings_cosine(fk_env, verify_medoid_result):
    rng = np.random.default_rng(4001)
    centers = rng.normal(0.0, 1.0, size=(10, 128))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    labels_true = np.arange(5000) % 10
    rng.shuffle(labels_true)

    X = centers[labels_true] + rng.normal(0.0, 0.15, size=(5000, 128))
    # 5% uniform spherical noise
    noise_idx = rng.choice(5000, size=250, replace=False)
    X[noise_idx] = rng.normal(0.0, 1.0, size=(250, 128))
    X /= np.linalg.norm(X, axis=1, keepdims=True)

    est = fk_env.GeoBanditMedoids(n_clusters=10, metric="cosine", method="auto", random_state=4001).fit(X)
    c_geo = verify_medoid_result(est.result_, X, k=10, metric="cosine", rtol=1e-4, atol=1e-5)

    res_clara = fk_env.bandit.clara(X, k=10, metric="cosine", random_state=4001)
    c_clara = verify_medoid_result(res_clara, X, k=10, metric="cosine", rtol=1e-4, atol=1e-5)
    assert c_geo <= c_clara * 1.02 + 1e-6
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(10, dtype=np.int64), metric="cosine")
    assert c_geo < 0.92 * rand_cost


@pytest.mark.tier4
@pytest.mark.slow
def test_t4_02_spatial_gis_urban_facility_location_manhattan(fk_env, verify_medoid_result):
    rng = np.random.default_rng(4002)
    hotspots = rng.uniform(-50.0, 50.0, size=(15, 2))
    counts = np.full(15, 380, dtype=np.int64)
    counts[0] = 680  # dense urban core
    pts = [hotspots[i] + rng.normal(0.0, 0.8, size=(counts[i], 2)) for i in range(15)]
    rural = rng.uniform(-80.0, 80.0, size=(6000 - int(counts.sum()), 2))
    X = np.vstack(pts + [rural])

    est = fk_env.GeoBanditMedoids(n_clusters=15, metric="manhattan", method="auto", random_state=4002).fit(X)
    c_geo = verify_medoid_result(est.result_, X, k=15, metric="manhattan")

    res_clara = fk_env.bandit.clara(X, k=15, metric="manhattan", random_state=4002)
    c_clara = verify_medoid_result(res_clara, X, k=15, metric="manhattan")
    assert c_geo <= c_clara * 1.02 + 1e-6
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(15, dtype=np.int64), metric="manhattan")
    assert c_geo < 0.75 * rand_cost


@pytest.mark.tier4
@pytest.mark.slow
def test_t4_03_imbalanced_multimodal_rare_anomaly_cluster(fk_env, verify_medoid_result):
    rng = np.random.default_rng(4003)
    n_major = 998
    major_centers = np.array(
        [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]], dtype=np.float64
    )
    parts = []
    for c in major_centers:
        base = np.zeros((n_major, 16), dtype=np.float64)
        base[:, :2] = c
        parts.append(base + rng.normal(0.0, 0.4, size=(n_major, 16)))

    # Rare 0.2% anomaly cluster (8 points at distance ~200)
    anom = np.zeros((8, 16), dtype=np.float64)
    anom[:, 0] = 200.0
    anom += rng.normal(0.0, 0.2, size=(8, 16))
    X = np.vstack(parts + [anom])
    anom_indices = set(range(4 * n_major, 4 * n_major + 8))

    est = fk_env.GeoBanditMedoids(n_clusters=5, metric="euclidean", method="auto", random_state=4003).fit(X)
    c_geo = verify_medoid_result(est.result_, X, k=5, metric="euclidean")
    assert any(int(m) in anom_indices for m in est.medoid_indices_), "Missed 0.2% rare anomaly mode"

    res_clara = fk_env.bandit.clara(X, k=5, metric="euclidean", random_state=4003)
    c_clara, _ = ou.oracle_total_deviation(X, res_clara.medoid_indices, metric="euclidean")
    assert c_geo <= c_clara + 1e-6
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(5, dtype=np.int64), metric="euclidean")
    assert c_geo < 0.75 * rand_cost


@pytest.mark.tier4
@pytest.mark.slow
def test_t4_04_large_n_high_k_codebook_quantization(fk_env, verify_medoid_result):
    X, _ = ou.make_high_k_blobs(n=5000, k=250, d=16, spread=0.25, seed=4004)
    est = fk_env.GeoBanditMedoids(n_clusters=250, metric="euclidean", method="auto", random_state=4004).fit(X)
    cost = verify_medoid_result(est.result_, X, k=250, metric="euclidean")

    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(250, dtype=np.int64), metric="euclidean")
    assert cost < 0.5 * rand_cost


@pytest.mark.tier4
@pytest.mark.slow
def test_t4_05_sensor_telemetry_1e5_dc_offset_large_n(fk_env, verify_medoid_result):
    X, _ = ou.make_offset_data(n=10000, k=8, d=20, offset=1e5, spread=0.6, separation=6.0, seed=4005)
    est = fk_env.GeoBanditMedoids(
        n_clusters=8, metric="euclidean", method="auto", device="auto", random_state=4005
    ).fit(X)
    cost_shifted = verify_medoid_result(est.result_, X, k=8, metric="euclidean", rtol=1e-3, atol=1e-2)

    X_unshifted = X - X.mean(axis=0)
    est_ref = fk_env.GeoBanditMedoids(
        n_clusters=8, metric="euclidean", method="auto", device="auto", random_state=4005
    ).fit(X_unshifted)
    cost_unshifted = verify_medoid_result(
        est_ref.result_, X_unshifted, k=8, metric="euclidean", rtol=1e-3, atol=1e-2
    )
    assert cost_shifted <= 1.05 * cost_unshifted + 1e-6
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(8, dtype=np.int64), metric="euclidean")
    assert cost_shifted < 0.75 * rand_cost


@pytest.mark.tier4
def test_t4_06_weighted_customer_segmentation_pareto(fk_env, verify_medoid_result):
    X, _ = ou.make_gaussian_blobs(n=3000, k=6, d=8, spread=0.7, separation=6.0, seed=4006)
    rng = np.random.default_rng(4006)
    revenue_weights = rng.pareto(a=1.8, size=3000) + 1.0

    est = fk_env.GeoBanditMedoids(n_clusters=6, metric="euclidean", method="auto", random_state=4006).fit(
        X, sample_weight=revenue_weights
    )
    cost = verify_medoid_result(est.result_, X, k=6, metric="euclidean", sample_weight=revenue_weights)
    rand_cost, _ = ou.oracle_total_deviation(
        X, np.arange(6, dtype=np.int64), metric="euclidean", sample_weight=revenue_weights
    )
    assert cost < 0.75 * rand_cost


@pytest.mark.tier4
def test_t4_07_asymmetric_supply_chain_routing_matrix(fk_env, verify_medoid_result):
    D = ou.make_asymmetric_dissimilarity(n=120, seed=4007)
    est = fk_env.GeoBanditMedoids(n_clusters=5, metric="precomputed", is_metric=False, random_state=4007).fit(D)
    c_geo = verify_medoid_result(est.result_, D, k=5, metric="precomputed")

    res_fp = fk_env.exact.faster_pam(D, k=5, metric="precomputed", random_state=4007)
    c_fp = verify_medoid_result(res_fp, D, k=5, metric="precomputed")
    assert c_geo <= c_fp * 1.02 + 1e-8
    _, pam_cost, _ = ou.oracle_classic_pam(D, k=5)
    assert c_geo <= pam_cost * 1.05 + 1e-8


@pytest.mark.tier4
@pytest.mark.cuda
@pytest.mark.slow
def test_t4_08_gpu_accelerated_high_d_clustering_rtx4090(fk_env, cuda_available, verify_medoid_result):
    assert cuda_available, "CUDA RTX 4090 required for @pytest.mark.cuda test"
    X, _ = ou.make_gaussian_blobs(n=6000, k=12, d=256, spread=0.7, separation=6.0, seed=4008)

    est_gpu = fk_env.GeoBanditMedoids(
        n_clusters=12, metric="euclidean", method="auto", device="cuda", random_state=4008
    ).fit(X)
    c_gpu = verify_medoid_result(est_gpu.result_, X, k=12, metric="euclidean", rtol=1e-3, atol=1e-2)

    est_cpu = fk_env.GeoBanditMedoids(
        n_clusters=12, metric="euclidean", method="auto", device="cpu", random_state=4008
    ).fit(X)
    c_cpu = verify_medoid_result(est_cpu.result_, X, k=12, metric="euclidean", rtol=1e-3, atol=1e-2)

    assert abs(c_gpu - c_cpu) <= 0.02 * c_cpu + 1e-2
    rand_cost, _ = ou.oracle_total_deviation(X, np.arange(12, dtype=np.int64), metric="euclidean")
    assert c_gpu < 0.75 * rand_cost


@pytest.mark.tier4
def test_t4_09_benchmark_runner_quick_smoke(fk_env, repo_root: Path, tmp_path: Path):
    assert fk_env.GeoBanditMedoids is not None
    script = repo_root / "benchmarks" / "run_benchmarks.py"
    out_json = tmp_path / "bench_quick.json"

    proc = subprocess.run(
        [sys.executable, str(script), "--quick", "--output-json", str(out_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Benchmark failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_json.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "records" in payload and len(payload["records"]) > 0
    ok_records = [r for r in payload["records"] if r["status"] == "ok"]
    assert len(ok_records) > 0
    for rec in ok_records:
        assert rec["valid_medoids"] is True
        assert np.isfinite(rec["oracle_total_deviation"])
        assert rec["reported_vs_oracle_diff"] <= 1e-3 * max(1.0, rec["oracle_total_deviation"])
        assert rec["wall_time_sec"] >= 0.0
