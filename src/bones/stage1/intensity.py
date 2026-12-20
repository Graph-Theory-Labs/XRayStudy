"""Turn processed pixel values into an approximate attenuation image.

Attenuation here is the line integral of the attenuation coefficient along each ray,
in nepers: 0 for open air, about 1-2 through a foot and 4-5 through the thickest part
of the ankle. It's measured against the local air level, so the per-image exposure
scaling (the S value) cancels out.

What doesn't cancel is Fujifilm's contrast curve and edge enhancement, which aren't
documented. This module assumes a straight-line curve with one shared scale for every
image, so the values are approximate. The 3D fit compares images by normalized
cross-correlation, which ignores each image's overall gain and offset.

The scale assumes the stored range spans 2 decades of exposure (a typical Fujifilm
latitude), divided by the recorded contrast amount GA.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

LN10 = math.log(10.0)
ASSUMED_LATITUDE_DECADES = 2.0
BITS_RANGE = 4095.0


def scale_nepers_per_unit(gradation_amount: float | None) -> float:
    ga = gradation_amount if gradation_amount and gradation_amount > 0 else 1.0
    return LN10 * ASSUMED_LATITUDE_DECADES / (BITS_RANGE * ga)


def to_attenuation(
    a: np.ndarray, air_map: np.ndarray, valid: np.ndarray, body: np.ndarray, gradation_amount: float | None
) -> tuple[np.ndarray, dict[str, Any]]:
    scale = scale_nepers_per_unit(gradation_amount)
    attn = ((air_map - a.astype(np.float32)) * scale).astype(np.float32)
    attn[~valid] = np.nan
    inside = attn[body] if body.any() else attn[valid]
    info = {
        "method": "linear, shared scale",
        "units": "nepers (line integral of attenuation; 0 = open air)",
        "scale_nepers_per_unit": scale,
        "assumptions": [
            f"stored range spans {ASSUMED_LATITUDE_DECADES:g} decades of exposure",
            "contrast curve is a straight line with slope GA",
            "edge enhancement ignored",
        ],
        "confidence": "low: the scale and the straight line are assumptions",
        "scale_uncertainty_fraction": 0.3,
        "anatomy_median": float(np.nanmedian(inside)),
        "anatomy_p99": float(np.nanpercentile(inside, 99)),
    }
    return attn, info
