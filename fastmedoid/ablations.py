# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Ablation configuration dataclasses and RegimeConfig mappings for FastMedoid."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Literal, Optional

import numpy as np

from fastmedoid._compat import RegimeConfig, validate_regime_config

PrecisionMode = Literal["auto", "f64", "f32_centered", "f32_uncentered"]
VALID_PRECISION_MODES: tuple[str, ...] = ("auto", "f64", "f32_centered", "f32_uncentered")

_BOOL_FIELDS: tuple[str, ...] = (
    "use_trishell",
    "trishell_eager_fallback",
    "use_trishell_anchor_net",
    "use_p2_cosine_lift",
    "use_cv_bandit",
    "use_cv_t0_prune",
    "use_cv_control_variate",
    "use_d2_ht_sampling",
    "use_adaptive_continuation",
    "use_dual_bridge",
    "use_bipartite_pam",
    "use_boosted_seeding",
    "use_snapping",
    "use_linf_bnb",
    "use_high_k_regime",
    "use_high_k_knn_swap",
    "use_high_k_teleport",
    "use_trap_escape",
)


@dataclass(frozen=True)
class AblationConfig:
    """Toggleable mechanism controls across FastMedoid algorithmic pillars (A1-A6)."""

    # A1: TriShell / p=2 lift
    use_trishell: bool = True
    trishell_eager_fallback: bool = True
    use_trishell_anchor_net: bool = True
    use_p2_cosine_lift: bool = True

    # A2: CV-Bandit++
    use_cv_bandit: bool = True
    use_cv_t0_prune: bool = True
    use_cv_control_variate: bool = True
    use_d2_ht_sampling: bool = True
    use_adaptive_continuation: bool = True

    # A3: DualBridge
    use_dual_bridge: bool = True
    use_bipartite_pam: bool = True
    use_boosted_seeding: bool = True

    # A4: Stage C Snapping & L_inf B&B
    use_snapping: bool = True
    snap_top_r: Optional[int] = None
    use_linf_bnb: bool = True

    # A5: SplitMerge-HighK & 2-Swap Trap Escape
    use_high_k_regime: bool = True
    use_high_k_knn_swap: bool = True
    use_high_k_teleport: bool = True
    use_trap_escape: bool = True

    # A6: Precision Mode
    precision_mode: PrecisionMode = "auto"

    def __post_init__(self) -> None:
        for fname in _BOOL_FIELDS:
            val = getattr(self, fname)
            if not isinstance(val, bool):
                raise ValueError(
                    f"{fname} must be a Python bool, got {type(val).__name__}"
                )

        if self.snap_top_r is not None:
            if isinstance(self.snap_top_r, (bool, np.bool_)) or not isinstance(
                self.snap_top_r, (int, np.integer)
            ):
                raise ValueError(
                    f"snap_top_r must be an integer >= 1 or None, got {type(self.snap_top_r).__name__}"
                )
            r_int = int(self.snap_top_r)
            if r_int < 1:
                raise ValueError(f"snap_top_r must be >= 1, got {r_int}")
            object.__setattr__(self, "snap_top_r", r_int)

        if (
            not isinstance(self.precision_mode, str)
            or self.precision_mode not in VALID_PRECISION_MODES
        ):
            raise ValueError(
                f"precision_mode must be one of {VALID_PRECISION_MODES}, got {self.precision_mode!r}"
            )

    def to_regime_config(self, base: Optional[RegimeConfig] = None) -> RegimeConfig:
        """Return a new RegimeConfig with applicable ablation toggles applied."""
        src = validate_regime_config(base)
        top_r_val = int(self.snap_top_r) if self.snap_top_r is not None else src.top_r
        if top_r_val < 1:
            raise ValueError(f"top_r must be >= 1, got {top_r_val}")
        return replace(
            src,
            use_trishell=bool(src.use_trishell and self.use_trishell),
            use_dual_bridge=bool(src.use_dual_bridge and self.use_dual_bridge),
            use_cv_bandit=bool(src.use_cv_bandit and self.use_cv_bandit),
            bipartite_full_x_max_ops=(
                0 if not self.use_bipartite_pam else src.bipartite_full_x_max_ops
            ),
            top_r=top_r_val,
            high_k_min_n=(
                max(int(src.high_k_min_n), 10**12)
                if not self.use_high_k_regime
                else src.high_k_min_n
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable dict representation of all ablation flags."""
        return asdict(self)

    def is_default(self) -> bool:
        """Return True iff every field matches the default AblationConfig."""
        return self == AblationConfig()


assert tuple(
    f.name for f in fields(AblationConfig) if f.name not in ("snap_top_r", "precision_mode")
) == _BOOL_FIELDS

__all__ = [
    "PrecisionMode",
    "VALID_PRECISION_MODES",
    "AblationConfig",
]
