# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 E2E tests for FE-1 (MATHEMATICAL_STRATEGIES.md) and FE-2 (DESIGN_PLAN.md)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest


_PLACEHOLDER_RE = re.compile(r"\b(TBD|TODO|FIXME|XXX)\b")


def _read_doc(docs_dir: Path, filename: str) -> str:
    path = docs_dir / filename
    assert path.is_file(), f"Required documentation file missing: {path}"
    text = path.read_text(encoding="utf-8")
    assert len(text.strip()) > 0, f"Documentation file is empty: {path}"
    return text


# ---------------------------------------------------------------------------
# FE-1: Mathematical Strategy Exploration & Critical Analysis (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_fe1_01_strategies_doc_exists_and_no_placeholders(docs_dir: Path):
    text = _read_doc(docs_dir, "MATHEMATICAL_STRATEGIES.md")
    assert len(text.encode("utf-8")) > 5000, "MATHEMATICAL_STRATEGIES.md too short (<5 KB)"
    matches = _PLACEHOLDER_RE.findall(text)
    assert len(matches) == 0, f"Found unresolved placeholder tokens: {matches}"


@pytest.mark.tier1
def test_t1_fe1_02_strategies_covers_all_8_families(docs_dir: Path):
    text = _read_doc(docs_dir, "MATHEMATICAL_STRATEGIES.md").lower()
    required_keywords = [
        "pam",
        "fastpam1",
        "fasterpam",
        "lab",
        "park",
        "trimed",
        "elkan",
        "ilp",
        "lagrangian",
        "clara",
        "clarans",
        "banditpam",
        "coreset",
        "sensitivity",
        "weiszfeld",
        "hnsw",
        "gemm",
        "cuda",
    ]
    missing = [kw for kw in required_keywords if kw not in text]
    assert not missing, f"MATHEMATICAL_STRATEGIES.md missing strategy coverage: {missing}"


@pytest.mark.tier1
def test_t1_fe1_03_strategies_states_assumptions_and_complexity(docs_dir: Path):
    text = _read_doc(docs_dir, "MATHEMATICAL_STRATEGIES.md")
    lower = text.lower()
    assert "assumption" in lower or "triangle inequality" in lower
    assert "time complexity" in lower or "asymptotic" in lower
    assert "space complexity" in lower or "memory" in lower
    big_o_hits = re.findall(r"O\([^)]+\)", text)
    assert len(big_o_hits) >= 12, f"Expected >=12 Big-O complexity expressions, found {len(big_o_hits)}"


@pytest.mark.tier1
def test_t1_fe1_04_strategies_states_guarantees_and_failure_modes(docs_dir: Path):
    text = _read_doc(docs_dir, "MATHEMATICAL_STRATEGIES.md").lower()
    for required in ("guarantee", "approximation", "failure mode", "bottleneck"):
        assert required in text, f"Expected rubric concept {required!r} in MATHEMATICAL_STRATEGIES.md"


@pytest.mark.tier1
def test_t1_fe1_05_strategies_mathematical_internal_consistency(docs_dir: Path):
    text = _read_doc(docs_dir, "MATHEMATICAL_STRATEGIES.md").lower()
    assert "triangle inequality" in text
    assert "mean-center" in text or "mean center" in text or "centering" in text
    assert "n^2" in text or "n^{2}" in text or "o(n^2)" in text


# ---------------------------------------------------------------------------
# FE-2: Structured Algorithmic Design Plan (5 tests)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_t1_fe2_01_design_plan_exists_and_no_placeholders(docs_dir: Path):
    text = _read_doc(docs_dir, "DESIGN_PLAN.md")
    assert len(text.encode("utf-8")) > 3000, "DESIGN_PLAN.md too short (<3 KB)"
    matches = _PLACEHOLDER_RE.findall(text)
    assert len(matches) == 0, f"Found unresolved placeholder tokens: {matches}"


@pytest.mark.tier1
def test_t1_fe2_02_design_plan_specifies_3_regime_router(docs_dir: Path):
    text = _read_doc(docs_dir, "DESIGN_PLAN.md").lower()
    assert "regime" in text
    assert "coreset" in text
    assert "high" in text and "250" in text
    assert "bandit" in text


@pytest.mark.tier1
def test_t1_fe2_03_design_plan_public_interface_alignment(docs_dir: Path):
    text = _read_doc(docs_dir, "DESIGN_PLAN.md")
    required_symbols = [
        "GeoBanditMedoids",
        "MedoidResult",
        "is_metric_dissimilarity",
        "faster_pam",
        "fast_pam1",
        "tiled_pairwise_distances",
        "build_sensitivity_coreset",
        "snap_clusters_to_medoids",
        "trimed_1medoid",
        "safe_bandit_swap",
        "high_k_medoids",
    ]
    missing = [sym for sym in required_symbols if sym not in text]
    assert not missing, f"DESIGN_PLAN.md missing contracted interface symbols: {missing}"


@pytest.mark.tier1
def test_t1_fe2_04_design_plan_numerical_guardrails(docs_dir: Path):
    text = _read_doc(docs_dir, "DESIGN_PLAN.md").lower()
    for term in ("is_metric", "duplicate", "weight", "asymmetric"):
        assert term in text, f"DESIGN_PLAN.md missing numerical/edge guardrail for {term!r}"
    assert "center" in text or "cancellation" in text


@pytest.mark.tier1
def test_t1_fe2_05_design_plan_verification_and_benchmark_methodology(docs_dir: Path):
    text = _read_doc(docs_dir, "DESIGN_PLAN.md").lower()
    for baseline in ("fastpam1", "park", "clara", "clarans", "banditpam"):
        assert baseline in text, f"DESIGN_PLAN.md missing benchmark baseline {baseline!r}"
    assert "highs" in text or "ilp" in text or "lagrangian" in text
