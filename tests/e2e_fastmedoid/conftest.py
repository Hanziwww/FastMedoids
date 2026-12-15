# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Shared pytest configuration, lazy runtime loaders, and standalone oracle fixtures.

Design guarantees:
1. Never imports `fastmedoid`, `fast_kmedoids`, or `torch` at module top-level so
   `--collect-only` and `-m oracle` succeed cleanly before M1-M6 complete.
2. Uses NO `pytest.importorskip` in `fm_env` or `fk_env`: Tiers 1-4 fail loudly
   if a contracted module, export, or Rust/CUDA deliverable is missing.
3. All fixture names are prefixed (`fm_*` / `fk_*`) so root `pytest tests/`
   collection never collides with `tests/e2e/conftest.py`.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import pytest

_E2E_FM_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _E2E_FM_DIR.parents[1]

for _p in (str(_E2E_FM_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import oracle_helpers  # noqa: E402  (stdlib + numpy + scipy ONLY)


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers even when invoked without `-c tests/e2e_fastmedoid/pytest.ini`."""
    markers = [
        "oracle: standalone float64 reference oracle self-consistency checks",
        "tier1: isolated happy-path API, compatibility, ablation, CUDA, and solver feature tests",
        "tier2: boundary, validation ValueError, numerical guardrail, A3, and adversarial tests",
        "tier3: cross-feature pairwise integration, multi-backend equivalence, and speedup tests",
        "tier4: real-world E2E workloads, CLI runners, and publication artifact traceability tests",
        "cuda: tests targeting NVIDIA RTX 4090 CUDA acceleration",
        "slow: computationally heavier multi-10k, heavy CUDA crossover, and large real-world E2E workloads",
    ]
    for marker in markers:
        config.addinivalue_line("markers", marker)


class FastMedoidEnv:
    """Lazy runtime loader for `fastmedoid` public APIs (no `pytest.importorskip`)."""

    def __init__(self) -> None:
        self.root_pkg = importlib.import_module("fastmedoid")

    def module(self, submodule: str) -> Any:
        return importlib.import_module(f"fastmedoid.{submodule}")

    @property
    def FastMedoid(self) -> Any:
        return getattr(self.root_pkg, "FastMedoid")

    @property
    def RegimeConfig(self) -> Any:
        return getattr(self.root_pkg, "RegimeConfig")

    @property
    def MedoidResult(self) -> Any:
        return getattr(self.root_pkg, "MedoidResult")

    @property
    def CoresetResult(self) -> Any:
        return getattr(self.root_pkg, "CoresetResult")

    @property
    def DualBridgeResult(self) -> Any:
        return getattr(self.root_pkg, "DualBridgeResult")

    @property
    def AblationConfig(self) -> Any:
        return getattr(self.root_pkg, "AblationConfig")

    @property
    def rust_ext(self) -> Any:
        return importlib.import_module("fastmedoid._fastmedoid_rs")


class FastKMedoidsCompatEnv:
    """Lazy runtime loader for backwards-compatible `fast_kmedoids`."""

    def __init__(self) -> None:
        self.root_pkg = importlib.import_module("fast_kmedoids")

    def module(self, submodule: str) -> Any:
        return importlib.import_module(f"fast_kmedoids.{submodule}")

    @property
    def GeoBanditMedoids(self) -> Any:
        return getattr(self.root_pkg, "GeoBanditMedoids")


@pytest.fixture
def fm_env() -> FastMedoidEnv:
    """Runtime loader for `fastmedoid` (fails loudly if package is absent)."""
    return FastMedoidEnv()


@pytest.fixture
def fk_env() -> FastKMedoidsCompatEnv:
    """Runtime loader for backwards-compatible `fast_kmedoids`."""
    return FastKMedoidsCompatEnv()


@pytest.fixture(scope="session")
def fm_repo_root() -> Path:
    return _REPO_ROOT


@pytest.fixture
def fm_cuda_available() -> bool:
    import torch

    return bool(torch.cuda.is_available())


@pytest.fixture
def fm_verify_medoid_result():
    return oracle_helpers.assert_valid_medoid_result


@pytest.fixture
def fm_verify_estimator_fit():
    return oracle_helpers.assert_valid_estimator_fit


@pytest.fixture(scope="session")
def fm_session_warmup() -> bool:
    """One-time session warmup for Rust/Rayon, Python/Numba, and optional CUDA init."""
    fm_pkg = importlib.import_module("fastmedoid")
    FastMedoid = getattr(fm_pkg, "FastMedoid")
    X_w, _ = oracle_helpers.make_gaussian_blobs(n=48, k=3, d=8, seed=7)
    for backend in ("rust", "python"):
        est = FastMedoid(n_clusters=3, metric="euclidean", backend=backend, random_state=7)
        est.fit(X_w)
    import torch

    if torch.cuda.is_available():
        X_gpu, _ = oracle_helpers.make_gaussian_blobs(n=128, k=4, d=64, seed=7)
        est_gpu = FastMedoid(
            n_clusters=4, metric="euclidean", device="cuda", backend="auto", random_state=7
        )
        est_gpu.fit(X_gpu)
        torch.cuda.synchronize()
    return True
