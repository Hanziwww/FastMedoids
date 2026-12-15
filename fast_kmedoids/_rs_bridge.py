# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Shared Rust FFI bridge, validation, and array/result conversion helpers."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from fast_kmedoids.types import MedoidResult

_rs_mod: Any = None
_rs_checked: bool = False


def _load_rs() -> Any:
    global _rs_mod, _rs_checked
    if not _rs_checked:
        _rs_checked = True
        try:
            from fastmedoid import _fastmedoid_rs as _mod

            _rs_mod = _mod
        except ImportError:  # pragma: no cover
            _rs_mod = None
    return _rs_mod


VALID_PRECISION_MODES: tuple[str, ...] = ("auto", "f64", "f32_centered", "f32_uncentered")
VALID_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")


def get_rs() -> Any:
    """Return the compiled `fastmedoid._fastmedoid_rs` extension or raise RuntimeError."""
    mod = _load_rs()
    if mod is None:
        raise RuntimeError(
            "fastmedoid._fastmedoid_rs extension is not built; run scripts/build_rust.ps1"
        )
    return mod


def has_rs() -> bool:
    """Return True iff `fastmedoid._fastmedoid_rs` is loaded."""
    return _load_rs() is not None


def validate_strict_bool(val: Any, name: str) -> bool:
    """Validate that `val` is a strict bool (not int/float/str)."""
    if not isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {type(val).__name__}")
    return bool(val)


def validate_device_str(device: str) -> str:
    """Validate device selector string."""
    if not isinstance(device, str) or device not in VALID_DEVICES:
        raise ValueError(f"Unknown device {device!r}; expected one of {VALID_DEVICES}")
    return device


def validate_precision_mode(precision_mode: Optional[str]) -> Optional[str]:
    """Validate optional precision_mode string."""
    if precision_mode is None:
        return None
    if not isinstance(precision_mode, str) or precision_mode not in VALID_PRECISION_MODES:
        raise ValueError(
            f"precision_mode must be one of {VALID_PRECISION_MODES} or None, got {precision_mode!r}"
        )
    return precision_mode


def validate_non_bool_int(val: Any, name: str, min_val: int) -> int:
    """Validate an integer >= min_val (rejecting bools)."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_val}, got {type(val).__name__}")
    out = int(val)
    if out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out}")
    return out


def validate_non_bool_float(
    val: Any,
    name: str,
    min_val: Optional[float] = None,
    strict_min: bool = False,
    max_val: Optional[float] = None,
    strict_max: bool = False,
) -> float:
    """Validate a finite real float (rejecting bools)."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite float, got {type(val).__name__}")
    out = float(val)
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None:
        if (strict_min and out <= min_val) or (not strict_min and out < min_val):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must satisfy {name} {op} {min_val}, got {out}")
    if max_val is not None:
        if (strict_max and out >= max_val) or (not strict_max and out > max_val):
            op = "<" if strict_max else "<="
            raise ValueError(f"{name} must satisfy {name} {op} {max_val}, got {out}")
    return out


def fold_rng_to_seed(rng: Any = None, random_state: Any = None) -> Optional[int]:
    """Fold an optional `(rng, random_state)` seed or `np.random.Generator` into a u64 seed."""
    if rng is not None and random_state is not None and rng is not random_state:
        raise ValueError("Pass only one of 'rng' or 'random_state'")
    raw = random_state if rng is None else rng
    if raw is None:
        return None
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(
            f"random_state must be int, Generator, or None, got {type(raw).__name__}"
        )
    if isinstance(raw, (int, np.integer)):
        s = int(raw)
        if s < 0:
            raise ValueError(f"seed must be non-negative, got {s}")
        if s < 2**64:
            return s
        return int(
            np.random.default_rng(s).integers(0, np.iinfo(np.uint64).max, dtype=np.uint64)
        )
    if isinstance(raw, np.random.Generator) or callable(getattr(raw, "integers", None)):
        return int(raw.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
    raise ValueError(
        f"random_state must be int, Generator, or None, got {type(raw).__name__}"
    )


def resolve_weights_pair(
    weights: Any = None, sample_weight: Any = None
) -> Optional[np.ndarray]:
    """Resolve mutually exclusive `(weights, sample_weight)` to contiguous float64 or None."""
    if weights is not None and sample_weight is not None and weights is not sample_weight:
        raise ValueError("Pass only one of 'weights' or 'sample_weight'")
    raw = sample_weight if weights is None else weights
    if raw is None:
        return None
    try:
        arr = np.asarray(raw)
    except Exception as exc:
        raise ValueError(f"sample_weight could not be converted to an array: {exc}") from exc
    if arr.ndim != 1:
        raise ValueError(f"sample_weight must be 1D, got shape {arr.shape}")
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(f"sample_weight must have real numeric dtype, got {arr.dtype}")
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError("sample_weight contains NaN or Inf values")
    return out


def prep_2d_array(
    data: Any, name: str = "data", force_f64: bool = False
) -> np.ndarray:
    """Validate and normalize a 2D numeric array, preserving contiguous float32 unless forced."""
    try:
        arr = np.asarray(data)
    except Exception as exc:
        raise ValueError(f"{name} could not be converted to an array: {exc}") from exc
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(f"{name} must have real numeric dtype, got {arr.dtype}")
    if not force_f64 and arr.dtype == np.dtype(np.float32):
        out = np.ascontiguousarray(arr, dtype=np.float32)
    else:
        out = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return out


def prep_int_1d_array(data: Any, name: str = "indices") -> np.ndarray:
    """Validate and convert a 1D non-bool integer array to contiguous int64."""
    try:
        arr = np.asarray(data)
    except Exception as exc:
        raise ValueError(f"{name} could not be converted to an array: {exc}") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must be a 1D integer array, got {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.int64)


def tuple_to_medoid_result(raw: tuple[Any, ...]) -> MedoidResult:
    """Convert an 8-element PyO3 solver tuple into `fast_kmedoids.types.MedoidResult`."""
    meds, labels, td, n_iter, n_evals, regime_used, converged, diag = raw
    return MedoidResult(
        medoid_indices=np.ascontiguousarray(meds, dtype=np.int64),
        labels=np.ascontiguousarray(labels, dtype=np.int64),
        total_deviation=float(td),
        n_iter=int(n_iter),
        n_distance_evals=int(n_evals),
        regime_used=str(regime_used),
        converged=bool(converged),
        diagnostics=dict(diag or {}),
    )


def build_ablation_dict(
    precision_mode: Optional[str] = None, **flags: Any
) -> Optional[dict[str, Any]]:
    """Build an optional ablation dictionary for PyO3 entrypoints."""
    out: dict[str, Any] = {}
    p_mode = validate_precision_mode(precision_mode)
    if p_mode is not None:
        out["precision_mode"] = p_mode
    for k, v in flags.items():
        if v is not None:
            out[k] = v
    return out or None


__all__ = [
    "VALID_DEVICES",
    "VALID_PRECISION_MODES",
    "build_ablation_dict",
    "fold_rng_to_seed",
    "get_rs",
    "has_rs",
    "prep_2d_array",
    "prep_int_1d_array",
    "resolve_weights_pair",
    "tuple_to_medoid_result",
    "validate_device_str",
    "validate_non_bool_float",
    "validate_non_bool_int",
    "validate_precision_mode",
    "validate_strict_bool",
]
