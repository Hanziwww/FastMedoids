# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the unified `fastmedoid` API, `AblationConfig`, `_compat`, and `_fastmedoid_rs`."""

from __future__ import annotations

import numpy as np
import pytest

import fast_kmedoids
import fastmedoid
from fast_kmedoids import GeoBanditMedoids
from fast_kmedoids.metrics import FEATURE_METRICS, VALID_METRICS
from fastmedoid import (
    AblationConfig,
    CoresetResult,
    DualBridgeResult,
    FastMedoid,
    MedoidResult,
    RegimeConfig,
    cuda_backend_available,
    get_backend_info,
    has_rust_extension,
    rust_solver_available,
)
from fastmedoid._compat import (
    VALID_BACKENDS,
    VALID_DEVICES,
    VALID_METHODS,
    normalize_medoid_result,
    rust_tuple_to_medoid_result,
)
from fastmedoid.ablations import VALID_PRECISION_MODES


def _make_blobs(n: int, k: int, d: int, sep: float = 8.0, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, sep, size=(k, d))
    assign = np.arange(n) % k
    X = centers[assign] + rng.normal(0.0, 0.5, size=(n, d))
    return X[rng.permutation(n)].astype(np.float64)


def _eval_td(X_or_D: np.ndarray, meds: np.ndarray, metric: str, w: np.ndarray | None = None) -> float:
    if metric == "precomputed":
        d1 = np.min(X_or_D[:, meds], axis=1)
    else:
        D_sub = fastmedoid.tiled_pairwise_distances(
            X_or_D, X_or_D[meds], metric=metric, device="cpu", dtype=np.float64
        )
        d1 = np.min(D_sub, axis=1)
    if w is None:
        return float(np.sum(d1))
    return float(np.dot(w, d1))


def _assert_valid_result(
    res: MedoidResult,
    X_or_D: np.ndarray,
    k: int,
    metric: str,
    w: np.ndarray | None = None,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> None:
    n = X_or_D.shape[0]
    assert isinstance(res, MedoidResult)
    assert res.medoid_indices.shape == (k,)
    assert res.medoid_indices.dtype == np.int64
    assert np.all((res.medoid_indices >= 0) & (res.medoid_indices < n))
    assert len(np.unique(res.medoid_indices)) == k
    assert np.all(res.medoid_indices[:-1] < res.medoid_indices[1:])
    assert res.labels.shape == (n,)
    assert res.labels.dtype == np.int64
    assert np.all((res.labels >= 0) & (res.labels < k))
    td_ref = _eval_td(X_or_D, res.medoid_indices, metric, w=w)
    assert np.isclose(res.total_deviation, td_ref, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# 1. Public exports & version
# ---------------------------------------------------------------------------


def test_fastmedoid_exports_and_version() -> None:
    assert fastmedoid.__version__ == "0.1.0"
    expected_core = {
        "__version__",
        "FastMedoid",
        "AblationConfig",
        "GeoBanditMedoids",
        "has_rust_extension",
        "rust_solver_available",
        "cuda_backend_available",
        "get_backend_info",
        "MetricName",
        "MetricSpec",
        "MedoidResult",
        "RegimeConfig",
        "CoresetResult",
        "DualBridgeResult",
        "is_metric_dissimilarity",
        "get_metric_spec",
        "tiled_pairwise_distances",
        "build_init",
        "lab_init",
        "classic_pam",
        "fast_pam1",
        "trishell_fast_pam1",
        "batched_faster_pam",
        "faster_pam",
        "park_jun",
        "ilp_kmedoids",
        "solve_kmedoids_ilp",
        "lagrangian_dual_lower_bound",
        "lagrangian_dual_bound",
        "dual_bridge_escape_and_bound",
        "trimed_1medoid",
        "batched_1medoid_exact",
        "d1_seeding",
        "build_sensitivity_coreset",
        "build_boosted_sensitivity_coreset",
        "bipartite_pam",
        "snap_clusters_to_medoids",
        "coordinate_median",
        "weiszfeld_geometric_median",
        "safe_bandit_swap",
        "cv_bandit_swap",
        "bandit_pam",
        "clara",
        "clarans",
        "high_k_medoids",
    }
    assert expected_core.issubset(set(fastmedoid.__all__))
    for sym in fastmedoid.__all__:
        assert hasattr(fastmedoid, sym)
    assert fastmedoid.GeoBanditMedoids is GeoBanditMedoids
    assert fastmedoid.MedoidResult is MedoidResult
    assert fastmedoid.RegimeConfig is RegimeConfig
    assert fastmedoid.CoresetResult is CoresetResult
    assert fastmedoid.DualBridgeResult is DualBridgeResult


# ---------------------------------------------------------------------------
# 2. Rust extension probe (_fastmedoid_rs)
# ---------------------------------------------------------------------------


def test_fastmedoid_rust_extension_probe() -> None:
    info = get_backend_info()
    assert set(info.keys()) == {
        "rust_extension",
        "rust_version",
        "rust_solver",
        "cuda_available",
        "python_available",
    }
    assert isinstance(info["rust_extension"], bool)
    assert isinstance(info["rust_solver"], bool)
    assert isinstance(info["cuda_available"], bool)
    assert info["python_available"] is True

    if has_rust_extension():
        rs = fastmedoid._fastmedoid_rs
        assert rs is not None
        assert rs.ping() == "fastmedoid_rs:ok"
        assert rs.version() == "0.1.0"
        assert info["rust_version"] == "0.1.0"
        caps = rs.capabilities()
        assert isinstance(caps, dict)
        assert caps["core"] is True
        assert caps["solver"] is True
        assert 0 in caps["regimes"] and 1 in caps["regimes"]
        assert isinstance(caps["cuda"], bool)
        assert isinstance(caps["avx2"], bool)
        assert isinstance(caps["fma"], bool)
        assert int(caps["threads"]) >= 1
        meta = rs.metadata()
        assert meta["package"] == "fastmedoid"
        assert meta["module"] == "fastmedoid._fastmedoid_rs"
        assert meta["core_ping"] == "fastmedoid_core:ok"


# ---------------------------------------------------------------------------
# 3. Parity with GeoBanditMedoids across all 6 metrics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", VALID_METRICS)
def test_fastmedoid_parity_with_geobandit_all_metrics(metric: str) -> None:
    X = _make_blobs(n=120, k=4, d=6, seed=101)
    if metric == "cosine":
        X[0] = 0.0
    if metric == "precomputed":
        data = fastmedoid.tiled_pairwise_distances(
            X, X, metric="euclidean", device="cpu", dtype=np.float64
        )
    else:
        data = X

    est_unfit = FastMedoid(n_clusters=4, metric=metric)
    with pytest.raises(AttributeError):
        _ = est_unfit.medoid_indices_

    ref = GeoBanditMedoids(n_clusters=4, metric=metric, random_state=42).fit(data)

    for backend in ("auto", "python"):
        est = FastMedoid(n_clusters=4, metric=metric, backend=backend, random_state=42)
        fitted = est.fit(data)
        assert fitted is est
        expected_backend = "rust" if (backend == "auto" and rust_solver_available()) else "python"
        assert est.backend_used_ == expected_backend
        if expected_backend == "rust":
            assert np.array_equal(est.medoid_indices_, ref.medoid_indices_)
            assert np.array_equal(est.labels_, ref.labels_)
            assert est.result_.regime_used == ref.result_.regime_used
        assert np.isclose(est.inertia_, ref.result_.total_deviation, rtol=1e-6, atol=1e-8)
        _assert_valid_result(est.result_, data, k=4, metric=metric)

        labels_fp = FastMedoid(
            n_clusters=4, metric=metric, backend=backend, random_state=42
        ).fit_predict(data)
        assert np.array_equal(labels_fp, est.labels_)
        if expected_backend == "rust":
            assert np.array_equal(labels_fp, ref.labels_)


# ---------------------------------------------------------------------------
# 4. Weights, duplicates, boundaries, A3, and float32 determinism
# ---------------------------------------------------------------------------


def test_fastmedoid_weights_duplicates_boundaries_determinism() -> None:
    X = _make_blobs(n=80, k=4, d=5, seed=808)

    # k in {1, n-1, n}
    for is_m in (None, False):
        for k_edge in (1, 79, 80):
            est = FastMedoid(
                n_clusters=k_edge, metric="euclidean", is_metric=is_m, random_state=808
            ).fit(X)
            ref = GeoBanditMedoids(
                n_clusters=k_edge, metric="euclidean", is_metric=is_m, random_state=808
            ).fit(X)
            assert np.array_equal(est.medoid_indices_, ref.medoid_indices_)
            assert est.result_.regime_used.startswith("regime0_")
            _assert_valid_result(est.result_, X, k=k_edge, metric="euclidean")

    # u <= k duplicates -> regime0_duplicates
    X_u4 = np.repeat(X[:4], 8, axis=0)
    est_u4 = FastMedoid(n_clusters=6, metric="euclidean", random_state=808).fit(X_u4)
    assert est_u4.result_.regime_used == "regime0_duplicates"
    assert est_u4.inertia_ == pytest.approx(0.0, abs=1e-12)
    _assert_valid_result(est_u4.result_, X_u4, k=6, metric="euclidean")

    # Sample weights with zeros
    w = np.linspace(0.5, 2.0, len(X))
    w[::4] = 0.0
    est_w = FastMedoid(n_clusters=4, metric="manhattan", random_state=808).fit(
        X, sample_weight=w
    )
    ref_w = GeoBanditMedoids(n_clusters=4, metric="manhattan", random_state=808).fit(
        X, sample_weight=w
    )
    assert np.array_equal(est_w.medoid_indices_, ref_w.medoid_indices_)
    assert est_w.inertia_ == pytest.approx(ref_w.inertia_, rel=1e-12, abs=1e-12)
    _assert_valid_result(est_w.result_, X, k=4, metric="manhattan", w=w)

    # float32 determinism across all 5 feature metrics
    X32 = _make_blobs(n=90, k=4, d=6, seed=909).astype(np.float32)
    X32[0] = 0.0
    for metric in FEATURE_METRICS:
        e1 = FastMedoid(n_clusters=4, metric=metric, random_state=909).fit(X32)
        e2 = FastMedoid(n_clusters=4, metric=metric, random_state=909).fit(X32)
        assert np.array_equal(e1.medoid_indices_, e2.medoid_indices_)
        _assert_valid_result(
            e1.result_, X32.astype(np.float64), k=4, metric=metric, rtol=1e-5, atol=1e-5
        )


# ---------------------------------------------------------------------------
# 5. Backend dispatch & validation contracts
# ---------------------------------------------------------------------------


def test_fastmedoid_backend_dispatch_and_validation_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X = _make_blobs(n=40, k=3, d=4, seed=12)

    # Explicit backend="rust" raises NotImplementedError in M1 when extension built
    if has_rust_extension() and not rust_solver_available():
        with pytest.raises(NotImplementedError):
            FastMedoid(n_clusters=3, backend="rust").fit(X)

    # Missing rust extension raises RuntimeError on backend="rust"
    monkeypatch.setattr("fastmedoid.estimator.has_rust_extension", lambda: False)
    with pytest.raises(RuntimeError):
        FastMedoid(n_clusters=3, backend="rust").fit(X)
    monkeypatch.undo()

    # Contradictory backend/device combinations
    with pytest.raises(ValueError):
        FastMedoid(n_clusters=3, backend="cuda", device="cpu").fit(X)

    # CUDA unavailable error
    monkeypatch.setattr("fastmedoid.estimator.cuda_backend_available", lambda: False)
    with pytest.raises(RuntimeError):
        FastMedoid(n_clusters=3, backend="rust", device="cuda").fit(X)
    with pytest.raises(RuntimeError):
        FastMedoid(n_clusters=3, backend="cuda").fit(X)
    with pytest.raises(RuntimeError):
        FastMedoid(n_clusters=3, backend="auto", device="cuda").fit(X)
    monkeypatch.undo()

    # Post-M6: backend="rust", device="cuda" succeeds when CUDA is available, else raises RuntimeError
    if cuda_backend_available():
        est_cu = FastMedoid(n_clusters=3, backend="cuda", random_state=12).fit(X)
        est_rust_cu = FastMedoid(n_clusters=3, backend="rust", device="cuda", random_state=12).fit(X)
        ref_cu = GeoBanditMedoids(n_clusters=3, device="cuda", random_state=12).fit(X)
        assert est_cu.backend_used_ == "cuda"
        assert est_rust_cu.backend_used_ == "rust"
        assert np.array_equal(est_cu.medoid_indices_, ref_cu.medoid_indices_)
        assert np.array_equal(est_rust_cu.medoid_indices_, ref_cu.medoid_indices_)
        _assert_valid_result(est_rust_cu.result_, X, k=3, metric="euclidean")
    else:
        with pytest.raises(RuntimeError):
            FastMedoid(n_clusters=3, backend="rust", device="cuda").fit(X)

    # Hyperparameter validation errors
    assert set(VALID_BACKENDS) == {"auto", "rust", "cuda", "python"}
    assert set(VALID_DEVICES) == {"auto", "cpu", "cuda"}
    assert "auto" in VALID_METHODS

    with pytest.raises(ValueError):
        FastMedoid(n_clusters=3, backend="wasm").fit(X)
    with pytest.raises(ValueError):
        FastMedoid(n_clusters=3, device="tpu").fit(X)
    with pytest.raises(ValueError):
        FastMedoid(n_clusters=3, metric="jaccard").fit(X)
    with pytest.raises(ValueError):
        FastMedoid(n_clusters=3, method="unknown_method").fit(X)
    for bad_eps in (0.0, -0.1, True, float("nan"), float("inf"), "0.05"):
        with pytest.raises(ValueError):
            FastMedoid(n_clusters=3, epsilon=bad_eps).fit(X)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FastMedoid(n_clusters=3, config={"tol": 1e-6}).fit(X)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FastMedoid(n_clusters=3, ablation={"use_trishell": False}).fit(X)  # type: ignore[arg-type]

    # k, sample_weight, metric certification, and precomputed+coreset validation errors
    with pytest.raises(ValueError):
        FastMedoid(n_clusters=0).fit(X)
    with pytest.raises(ValueError):
        FastMedoid(n_clusters=len(X) + 1).fit(X)
    with pytest.raises(ValueError):
        FastMedoid(n_clusters=3).fit(X, sample_weight=np.zeros(len(X)))
    with pytest.raises(ValueError):
        FastMedoid(n_clusters=3, metric="sqeuclidean", is_metric=True).fit(X)
    with pytest.raises(ValueError):
        FastMedoid(n_clusters=3, metric="cosine", is_metric=True).fit(X)

    D_tri_bad = np.array(
        [
            [0.0, 1.0, 10.0],
            [1.0, 0.0, 1.0],
            [10.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    with pytest.raises(ValueError):
        FastMedoid(n_clusters=2, metric="precomputed", is_metric=True).fit(D_tri_bad)
    with pytest.raises(ValueError):
        FastMedoid(n_clusters=2, metric="precomputed", method="coreset").fit(D_tri_bad)


# ---------------------------------------------------------------------------
# 6. AblationConfig validation & RegimeConfig mapping
# ---------------------------------------------------------------------------


def test_ablation_config_validation_and_regime_mapping() -> None:
    default_abl = AblationConfig()
    assert default_abl.is_default() is True
    assert default_abl.precision_mode == "auto"
    assert set(VALID_PRECISION_MODES) == {"auto", "f64", "f32_centered", "f32_uncentered"}
    d = default_abl.to_dict()
    assert d["use_trishell"] is True
    assert d["snap_top_r"] is None

    # Strict validation errors
    with pytest.raises(ValueError):
        AblationConfig(use_trishell=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AblationConfig(snap_top_r=0)
    with pytest.raises(ValueError):
        AblationConfig(snap_top_r=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AblationConfig(precision_mode="fp16")  # type: ignore[arg-type]

    # Mapping immutability & field propagation
    base = RegimeConfig()
    abl = AblationConfig(
        use_trishell=False,
        use_cv_bandit=False,
        use_dual_bridge=False,
        use_bipartite_pam=False,
        use_snapping=False,
        snap_top_r=16,
        use_high_k_regime=False,
    )
    assert abl.is_default() is False
    mapped = abl.to_regime_config(base)
    assert base.use_trishell is True
    assert base.top_r == 8
    assert mapped.use_trishell is False
    assert mapped.use_cv_bandit is False
    assert mapped.use_dual_bridge is False
    assert mapped.bipartite_full_x_max_ops == 0
    assert mapped.top_r == 16
    assert mapped.high_k_min_n >= 10**12

    # use_snapping=False without snap_top_r must keep top_r >= 1 for snapping.py compatibility
    no_snap = AblationConfig(use_snapping=False)
    assert no_snap.to_regime_config(base).top_r >= 1

    # End-to-end FastMedoid runs with AblationConfig variants
    X = _make_blobs(n=150, k=5, d=6, seed=313)

    # Regime 3 toggle (high_k_min_n=50, high_k_threshold=5)
    r3_default = FastMedoid(
        n_clusters=5,
        metric="euclidean",
        random_state=313,
        config=RegimeConfig(regime1_max_n=80, trishell_min_n=50, high_k_min_n=50, high_k_threshold=5),
        ablation=AblationConfig(),
    ).fit(X)
    assert r3_default.result_.regime_used == "regime3_high_k"
    _assert_valid_result(r3_default.result_, X, k=5, metric="euclidean")

    r3_off = FastMedoid(
        n_clusters=5,
        metric="euclidean",
        random_state=313,
        config=RegimeConfig(regime1_max_n=80, trishell_min_n=50, high_k_min_n=50, high_k_threshold=5),
        ablation=AblationConfig(use_high_k_regime=False),
    ).fit(X)
    assert r3_off.result_.regime_used != "regime3_high_k"
    assert r3_off.result_.regime_used.startswith("regime2_")
    _assert_valid_result(r3_off.result_, X, k=5, metric="euclidean")

    # Regime 1 ablations (high_k_min_n=1000 ensures Regime 1 runs instead of Regime 3)
    r1_cfg = RegimeConfig(
        regime1_max_n=200, trishell_min_n=50, high_k_min_n=1000, high_k_threshold=5
    )
    r1_default = FastMedoid(
        n_clusters=5,
        metric="euclidean",
        random_state=313,
        config=r1_cfg,
        ablation=AblationConfig(),
    ).fit(X)
    assert "trishell" in r1_default.result_.regime_used
    _assert_valid_result(r1_default.result_, X, k=5, metric="euclidean")

    r1_no_trishell = FastMedoid(
        n_clusters=5,
        metric="euclidean",
        random_state=313,
        config=r1_cfg,
        ablation=AblationConfig(use_trishell=False),
    ).fit(X)
    assert r1_no_trishell.result_.regime_used.startswith("regime1_")
    assert "trishell" not in r1_no_trishell.result_.regime_used
    _assert_valid_result(r1_no_trishell.result_, X, k=5, metric="euclidean")

    # Regime 2 ablations (high_k_min_n=1000 ensures Regime 2 runs instead of Regime 3)
    r2_cfg = RegimeConfig(
        regime1_max_n=80, trishell_min_n=50, high_k_min_n=1000, high_k_threshold=5
    )
    r2_default = FastMedoid(
        n_clusters=5,
        metric="euclidean",
        random_state=313,
        config=r2_cfg,
        ablation=AblationConfig(),
    ).fit(X)
    assert r2_default.result_.regime_used == "regime2_dualbridge_cv_bandit"
    _assert_valid_result(r2_default.result_, X, k=5, metric="euclidean")

    r2_no_db = FastMedoid(
        n_clusters=5,
        metric="euclidean",
        random_state=313,
        config=r2_cfg,
        ablation=AblationConfig(use_dual_bridge=False),
    ).fit(X)
    assert "dualbridge" not in r2_no_db.result_.regime_used
    assert r2_no_db.result_.regime_used == "regime2_coreset_snap_bandit"
    _assert_valid_result(r2_no_db.result_, X, k=5, metric="euclidean")

    r2_no_bandit = FastMedoid(
        n_clusters=5,
        metric="euclidean",
        random_state=313,
        config=r2_cfg,
        ablation=AblationConfig(use_cv_bandit=False),
    ).fit(X)
    assert "bandit" not in r2_no_bandit.result_.regime_used
    assert r2_no_bandit.result_.regime_used == "regime2_dualbridge"
    _assert_valid_result(r2_no_bandit.result_, X, k=5, metric="euclidean")

    for variant in (
        AblationConfig(use_bipartite_pam=False),
        AblationConfig(snap_top_r=4),
    ):
        est_r2 = FastMedoid(
            n_clusters=5,
            metric="euclidean",
            random_state=313,
            config=r2_cfg,
            ablation=variant,
        ).fit(X)
        assert est_r2.result_.regime_used.startswith("regime2_")
        _assert_valid_result(est_r2.result_, X, k=5, metric="euclidean")


# ---------------------------------------------------------------------------
# 7. _compat helpers, Rust seed folding, & fast_kmedoids 44-symbol preservation
# ---------------------------------------------------------------------------


def test_compat_helpers_and_fast_kmedoids_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = (
        np.array([2, 7], dtype=np.int32),
        np.array([0, 0, 1, 1], dtype=np.int32),
        3.5,
        2,
        16,
        "rust_regime1",
        True,
        {"seed": 0},
    )
    res = rust_tuple_to_medoid_result(raw)
    assert isinstance(res, MedoidResult)
    assert res.medoid_indices.dtype == np.int64
    assert res.labels.dtype == np.int64
    assert res.total_deviation == pytest.approx(3.5)
    assert res.regime_used == "rust_regime1"
    assert res.diagnostics == {"seed": 0}

    norm = normalize_medoid_result(res)
    assert norm.medoid_indices.flags.c_contiguous
    assert norm.labels.flags.c_contiguous

    # Tuple shape / dimensionality / diagnostics validation
    with pytest.raises(ValueError):
        rust_tuple_to_medoid_result((np.array([0]),))
    with pytest.raises(ValueError):
        rust_tuple_to_medoid_result((np.array([[0]]), np.array([0]), 0.0, 0, 0, "r", True, {}))
    with pytest.raises(ValueError):
        rust_tuple_to_medoid_result((np.array([0]), np.array([0]), 0.0, 0, 0, "r", True, "bad"))

    # Array dtype & non-negativity validation (reject float, bool, string, object, negative, uint64 overflow)
    for bad_meds in (
        np.array([0.7, 1.9], dtype=np.float64),
        [0.5, 1.5],
        np.array([True, False], dtype=np.bool_),
        np.array(["0", "1"]),
        np.array([0, None], dtype=object),
        np.array([-1, 0], dtype=np.int64),
        np.array([2**63], dtype=np.uint64),
    ):
        with pytest.raises(ValueError):
            rust_tuple_to_medoid_result((bad_meds, np.array([0, 1]), 1.0, 1, 2, "r", True, {}))

    for bad_labels in (
        np.array([0.0, 1.0], dtype=np.float32),
        np.array([False, True], dtype=np.bool_),
        np.array(["0", "1"]),
        np.array([0, -1], dtype=np.int64),
        np.array([2**63], dtype=np.uint64),
    ):
        with pytest.raises(ValueError):
            rust_tuple_to_medoid_result((np.array([0, 1]), bad_labels, 1.0, 1, 2, "r", True, {}))

    # Scalar validation (td finite & >= 0, no bool/overflow; n_iter & n_distance_evals >= 0, no bool;
    # regime_used non-empty str; converged bool)
    for bad_td in (float("nan"), float("inf"), -1.0, True, "1.0", 1 + 2j, 10**400):
        with pytest.raises(ValueError):
            rust_tuple_to_medoid_result(
                (np.array([0, 1]), np.array([0, 1]), bad_td, 1, 2, "r", True, {})
            )
    for bad_regime in ("", None, 123, ["r"]):
        with pytest.raises(ValueError):
            rust_tuple_to_medoid_result(
                (np.array([0, 1]), np.array([0, 1]), 1.0, 1, 2, bad_regime, True, {})
            )
    for bad_conv in ("false", 1, 0, None):
        with pytest.raises(ValueError):
            rust_tuple_to_medoid_result(
                (np.array([0, 1]), np.array([0, 1]), 1.0, 1, 2, "r", bad_conv, {})
            )
    for bad_count in (-1, True, False, 1.5, "2"):
        with pytest.raises(ValueError):
            rust_tuple_to_medoid_result(
                (np.array([0, 1]), np.array([0, 1]), 1.0, bad_count, 2, "r", True, {})
            )
        with pytest.raises(ValueError):
            rust_tuple_to_medoid_result(
                (np.array([0, 1]), np.array([0, 1]), 1.0, 1, bad_count, "r", True, {})
            )

    # Large integer seed (>= 2**64) must deterministically fold into [0, 2**64 - 1]
    seen_seeds: list[int | None] = []

    class _FakeRs:
        @staticmethod
        def solve(X_in, **kwargs):  # type: ignore[no-untyped-def]
            seen_seeds.append(kwargs["seed"])
            return (
                np.array([0, 1], dtype=np.int64),
                np.zeros(len(X_in), dtype=np.int64),
                1.0,
                1,
                2,
                "rust_stub",
                True,
                {},
            )

    monkeypatch.setattr("fastmedoid.estimator._rs", _FakeRs())
    monkeypatch.setattr("fastmedoid.estimator.has_rust_extension", lambda: True)
    monkeypatch.setattr("fastmedoid.estimator.rust_solver_available", lambda: True)

    X_small = _make_blobs(n=12, k=2, d=3, seed=7)
    huge_seed = (1 << 65) + 12345
    expected_folded = int(
        np.random.default_rng(huge_seed).integers(0, np.iinfo(np.uint64).max, dtype=np.uint64)
    )
    FastMedoid(n_clusters=2, backend="rust", random_state=huge_seed).fit(X_small)
    FastMedoid(n_clusters=2, backend="rust", random_state=huge_seed).fit(X_small)
    assert len(seen_seeds) == 2
    assert seen_seeds[0] == expected_folded
    assert seen_seeds[1] == expected_folded
    assert 0 <= seen_seeds[0] < (1 << 64)

    assert len(fast_kmedoids.__all__) == 44
    assert "FastMedoid" not in fast_kmedoids.__all__
