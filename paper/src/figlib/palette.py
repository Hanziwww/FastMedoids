# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Semantic colour system for the FastMedoids figures (single source of truth), in the MFSD2B house style:
one strong colour for the method the paper is about, charcoal for the exact reference, muted tones for the other
baselines, greys for context. Colour means the same thing in every figure; text stays black.

  FastMedoids = brick red; FasterPAM (the exact swap search it is measured against) = charcoal;
  OneBatchPAM = blue; k-means then snap (all variants) = ochre; coreset then FasterPAM = tan;
  CLARA family = light blue; CLARANS = light grey; BanditPAM family = green; PAMAE = plum.
  Gap to best-known loss = slate ramp, light (within 0.1 %) to dark (over 10 %);
  did not finish = magenta; not applicable = pale grey; not run = hatched white.

The gate (check()) is the reference project's: CIE76 >= 10 under protan / deutan / tritan simulation for the
categorical set, and a monotonic ramp.
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb

# ---------------------------------------------------------------- ink
TEXT, TEXT2, MUTED, AXIS = "#1A1A1A", "#4D4D4D", "#8C8C8C", "#333333"
RULE, PANEL_BG, NEUTRAL = "#D9D9D9", "#F4F5F7", "#BDBDBD"
WHITE = "#FFFFFF"

# ---------------------------------------------------------------- methods
FM = "#B03A2E"
FPAM = "#2E2E2E"
ONEBATCH = "#3F78B5"
KMEANS = "#C98A16"
CORESET = "#A99172"
CLARA = "#7EC3E6"
CLARANS = "#BDBDBD"
BANDIT = "#5FA34A"
PAMAE = "#8F5A8C"
METHOD = {"FastMedoids": FM, "FasterPAM": FPAM, "OneBatchPAM": ONEBATCH, "k-means + snap": KMEANS,
          "Coreset + FasterPAM": CORESET, "CLARA family": CLARA, "CLARANS": CLARANS, "BanditPAM family": BANDIT,
          "PAMAE": PAMAE}

# ---------------------------------------------------------------- outcomes
GAP = {"g0": "#CBD2DC", "g1": "#98A4B6", "g2": "#5E6C84", "g3": "#1F2838"}
GAP_LABEL = {"g0": "within 0.1%", "g1": "0.1–1%", "g2": "1–10%", "g3": "over 10%"}
FAILED = "#C2185B"
NOT_APPLICABLE = "#F3EBDD"
NOT_RUN_HATCH = "#B5B5B5"

# head-to-head win share: below 50 % blue, above 50 % red (the reference project's diverging map)
DIVERGING = LinearSegmentedColormap.from_list("fm_div", ["#2166AC", "#6EA6CD", "#F7F7F7", "#E7836F", "#B2182B"])

# ---------------------------------------------------------------- regions and marks
REGION = "#F1F2F4"            # shaded dispatch regions, tie bands
REGION_DARK = "#E3E5E9"
WORSE = FAILED                # a removal that worsens the loss


def tint(hex_colour: str, f: float) -> str:
    """Mix with white: f = 0 -> colour, f = 1 -> white."""
    c = np.array(to_rgb(hex_colour))
    return to_hex(c + (1 - c) * f)


def shade(hex_colour: str, f: float) -> str:
    """Mix with black: f = 0 -> colour, f = 1 -> black."""
    c = np.array(to_rgb(hex_colour))
    return to_hex(c * (1 - f))


def check(min_delta: float = 10.0) -> tuple[list[dict], list]:
    """Run the palette gate; returns (rows, failures). Greyscale is reported but not gated (as in the reference)."""
    from . import qc
    rows, failed = [], []
    sets = {"methods": (METHOD, WHITE), "gap ramp": (GAP, WHITE),
            "outcomes": ({**GAP, "failed": FAILED, "not applicable": NOT_APPLICABLE}, None)}
    for name, (cols, bg) in sets.items():
        res = qc.distinguishable(cols, min_delta, background=bg)
        for vision, r in res.items():
            rows.append(dict(set=name, vision=vision, min_delta_e=round(r["min"], 1),
                             below="; ".join(f"{a}~{b} ({d})" for a, b, d in r["below"])))
            if r["below"] and vision != "greyscale":
                failed.append((name, vision, r["below"]))
    L = qc.lab(np.array([to_rgb(GAP[k]) for k in ("g0", "g1", "g2", "g3")]))[:, 0]
    if not np.all(np.diff(L) < 0):
        failed.append(("gap ramp", "L*", "not monotonic"))
    return rows, failed
