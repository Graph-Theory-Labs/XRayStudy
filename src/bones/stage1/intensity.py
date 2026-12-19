"""Turn processed pixel values into an approximate attenuation image.

Attenuation here is the line integral of the attenuation coefficient along each ray,
in nepers: 0 for open air, about 1-2 through a foot and 4-5 through the thickest part
of the ankle. It's measured against the local air level, so the per-image exposure
scaling (the S value) cancels out.

What doesn't cancel is Fujifilm's contrast curve and edge enhancement, which aren't
documented. This module assumes a straight-line curve with one shared scale for every
image. That makes the result a starting point, not a measurement: the 3D fit later
learns each image's real curve.

The scale assumes the stored range spans 2 decades of exposure (a typical Fujifilm
latitude), divided by the recorded contrast amount GA. A per-image latitude read from
private field (0025,1012) was tested and rejected: it made views of the same exam less
consistent, not more (see ``consistency_check``).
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
        "confidence": "low: a starting point for the 3D fit, which learns each image's real curve",
        "scale_uncertainty_fraction": 0.3,
        "anatomy_median": float(np.nanmedian(inside)),
        "anatomy_p99": float(np.nanpercentile(inside, 99)),
    }
    return attn, info


def consistency_check(per_image: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare views of the same exam: total attenuation over the anatomy should roughly match.

    For an object fully inside the field, summing a projection's line integrals over the
    detector gives the object's total attenuation, whatever the angle. Here the leg is cut
    off at different heights in different views, so agreement can only be rough. Each entry
    needs ``exam``, ``integral_shared`` and ``integral_latitude`` (sums over the anatomy, in
    nepers x mm^2 at the detector).
    """
    exams: dict[str, list[tuple[float, float]]] = {}
    for item in per_image:
        exams.setdefault(item["exam"], []).append((item["integral_shared"], item["integral_latitude"]))
    out: dict[str, Any] = {}
    better_shared = 0
    for exam, vals in exams.items():
        v = np.array(vals)
        cv = v.std(axis=0) / v.mean(axis=0)
        out[exam] = {
            "spread_shared_scale_percent": round(float(cv[0]) * 100, 1),
            "spread_latitude_candidate_percent": round(float(cv[1]) * 100, 1),
        }
        better_shared += int(cv[0] <= cv[1])
    out["summary"] = (
        f"The shared scale gave the tighter spread in {better_shared} of {len(exams)} exams, "
        "so the per-image latitude candidate isn't used."
        if better_shared * 2 > len(exams)
        else f"The latitude candidate gave the tighter spread in {len(exams) - better_shared} of "
        f"{len(exams)} exams; consider switching to it."
    )
    return out
