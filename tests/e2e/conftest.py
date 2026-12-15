# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Shared pytest configuration, fixtures, and runtime import helpers for E2E tests.

Design guarantees:
1. Never imports `fast_kmedoids` at module top-level so `--collect-only` and
   `-m oracle` succeed before `fast_kmedoids` is implemented.
2. Uses NO `pytest.importorskip`: Tiers 1-4 import `fast_kmedoids` at test
   execution time via `fk_env` and fail loudly if the package or any
   contracted submodule is missing or broken.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

_E2E_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _E2E_DIR.parents[1]

for _p in (str(_E2E_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import oracle_utils  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers even if invoked with an external config file."""
    markers = [
        "oracle: standalone reference oracle self-consistency checks",
        "tier1: isolated happy-path feature tests across FE-1..FE-11",
        "tier2: boundary, corner-case, numerical guardrail, and adversarial tests",
        "tier3: cross-feature pairwise integration tests",
        "tier4: real-world E2E workloads and benchmark runner smoke tests",
        "cuda: tests targeting NVIDIA CUDA GPU acceleration",
        "slow: computationally heavier E2E workloads",
    ]
    for marker in markers:
        config.addinivalue_line("markers", marker)


class FastKMedoidsEnv:
    """Lazy runtime loader for `fast_kmedoids` submodules and public contracts."""

    def __init__(self) -> None:
        self.root_pkg = importlib.import_module("fast_kmedoids")

    def module(self, submodule: str) -> Any:
        return importlib.import_module(f"fast_kmedoids.{submodule}")

    @property
    def types(self) -> Any:
        return self.module("types")

    @property
    def metrics(self) -> Any:
        return self.module("metrics")

    @property
    def backends(self) -> Any:
        return self.module("backends")

    @property
    def gemm_tiled(self) -> Any:
        return self.module("backends.gemm_tiled")

    @property
    def simd_kernels(self) -> Any:
        return self.module("backends.simd_kernels")

    @property
    def exact(self) -> Any:
        return self.module("exact")

    @property
    def oracles(self) -> Any:
        return self.module("oracles")

    @property
    def pruning(self) -> Any:
        return self.module("pruning")

    @property
    def coreset(self) -> Any:
        return self.module("coreset")

    @property
    def snapping(self) -> Any:
        return self.module("snapping")

    @property
    def bandit(self) -> Any:
        return self.module("bandit")

    @property
    def high_k(self) -> Any:
        return self.module("high_k")

    @property
    def router(self) -> Any:
        return self.module("router")

    @property
    def GeoBanditMedoids(self) -> Any:
        return self.router.GeoBanditMedoids


@pytest.fixture
def fk_env() -> FastKMedoidsEnv:
    """Runtime loader for `fast_kmedoids` (fails loudly if package is absent)."""
    return FastKMedoidsEnv()


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return _REPO_ROOT


@pytest.fixture(scope="session")
def docs_dir(repo_root: Path) -> Path:
    return repo_root / "docs"


@pytest.fixture
def cuda_available() -> bool:
    import torch

    return bool(torch.cuda.is_available())


def assert_valid_medoid_result(
    result: Any,
    D_or_X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    sample_weight: Optional[np.ndarray] = None,
    rtol: float = 1e-5,
    atol: float = 1e-7,
) -> float:
    """Verify structural and mathematical invariants on a `MedoidResult`."""
    n = D_or_X.shape[0]
    medoids = np.asarray(result.medoid_indices)
    labels = np.asarray(result.labels)

    assert medoids.ndim == 1, f"Expected 1D medoid_indices, got shape {medoids.shape}"
    assert medoids.shape[0] == k, f"Expected {k} medoids, got {medoids.shape[0]}"
    assert np.issubdtype(medoids.dtype, np.integer), f"Expected integer dtype, got {medoids.dtype}"
    assert np.all((medoids >= 0) & (medoids < n)), "medoid_indices out of bounds [0, n)"
    assert len(np.unique(medoids)) == k, f"medoid_indices must be unique, got {medoids}"

    assert labels.shape == (n,), f"Expected labels shape ({n},), got {labels.shape}"
    assert np.issubdtype(labels.dtype, np.integer), f"Expected integer labels dtype, got {labels.dtype}"
    assert np.all((labels >= 0) & (labels < k)), "labels out of bounds [0, k)"

    assert np.isfinite(result.total_deviation), f"total_deviation not finite: {result.total_deviation}"
    assert result.total_deviation >= -1e-12, f"Negative total_deviation: {result.total_deviation}"
    assert isinstance(result.n_iter, (int, np.integer)) and result.n_iter >= 0
    assert isinstance(result.n_distance_evals, (int, np.integer)) and result.n_distance_evals >= 0
    assert isinstance(result.regime_used, str) and len(result.regime_used.strip()) > 0
    assert isinstance(result.converged, (bool, np.bool_))

    oracle_cost, oracle_labels = oracle_utils.oracle_total_deviation(
        D_or_X, medoids, metric=metric, sample_weight=sample_weight
    )
    assert np.isclose(result.total_deviation, oracle_cost, rtol=rtol, atol=atol), (
        f"Reported total_deviation={result.total_deviation} disagrees with "
        f"oracle_total_deviation={oracle_cost} (metric={metric})"
    )

    w = oracle_utils._validate_weights(sample_weight, n)
    gap_tol = 1e-9 if rtol <= 1e-5 else max(1e-9, float(atol))
    if metric == "precomputed":
        D_arr = oracle_utils._validate_dissimilarity_matrix(D_or_X)
        sub = D_arr[:, medoids]
        assigned_d = sub[np.arange(n), labels]
        induced_cost = float(np.sum(w * assigned_d))
        if k > 1:
            part = np.partition(sub, 1, axis=1)
            unambiguous = (part[:, 1] - part[:, 0]) > gap_tol
        else:
            unambiguous = np.ones(n, dtype=bool)
    else:
        X_arr = oracle_utils._validate_2d_features(D_or_X, "X")
        M_pts = X_arr[medoids]
        induced_cost = 0.0
        unambiguous = np.ones(n, dtype=bool)
        step = 4096
        for start in range(0, n, step):
            end = min(n, start + step)
            d_chunk = oracle_utils.oracle_pairwise_distances(X_arr[start:end], M_pts, metric=metric)
            lbl_chunk = labels[start:end]
            assigned_d = d_chunk[np.arange(end - start), lbl_chunk]
            induced_cost += float(np.sum(w[start:end] * assigned_d))
            if k > 1:
                part = np.partition(d_chunk, 1, axis=1)
                unambiguous[start:end] = (part[:, 1] - part[:, 0]) > gap_tol

    assert np.isclose(induced_cost, oracle_cost, rtol=rtol, atol=atol), (
        f"Induced label assignment cost={induced_cost} disagrees with "
        f"oracle_total_deviation={oracle_cost} (metric={metric})"
    )
    if k > 1 and np.any(unambiguous):
        mismatches = int(np.sum(labels[unambiguous] != oracle_labels[unambiguous]))
        assert np.array_equal(labels[unambiguous], oracle_labels[unambiguous]), (
            f"result.labels disagrees with oracle_labels on {mismatches}/{int(np.sum(unambiguous))} "
            f"unambiguous points (gap > {gap_tol}, metric={metric})"
        )
    return oracle_cost


@pytest.fixture
def verify_medoid_result():
    return assert_valid_medoid_result
