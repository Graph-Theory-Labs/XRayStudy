"""Landmark template measured from the CT feet, for the atlas fit.

Averages each catalog landmark over the 60 feet (left feet mirrored), in the same frames and
format as the hand-made catalog/foot_template.json, and adds the spread between people. The sesamoids aren't
labeled in the CT data, so they're placed relative to the 1st metatarsal head using the offsets
from the hand-made template.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


def build_template(feet_dir: Path, hand_template: dict[str, Any]) -> dict[str, Any]:
    feet = [json.loads(p.read_text()) for p in sorted(feet_dir.glob("*.json"))]
    names = sorted({k for f in feet for k in f["points"]})
    points, spread, counts = {}, {}, {}
    for k in names:
        vals = np.array([f["points"][k] for f in feet if k in f["points"]], float)
        points[k] = vals.mean(0)
        spread[k] = vals.std(0, ddof=1)
        counts[k] = len(vals)
    for k in ("sesamoid_inner", "sesamoid_outer"):
        off = np.array(hand_template["points"][k]) - np.array(hand_template["points"]["mt1_head"])
        points[k] = points["mt1_head"] + off
        spread[k] = spread["mt1_head"] + 2.0
        counts[k] = 0
    lines = {}
    for k in ("tibia_axis", "fibula_axis"):
        ls = [f["lines"][k] for f in feet if k in f.get("lines", {})]
        d = np.mean([l["direction"] for l in ls], axis=0)
        lines[k] = {
            "point": np.round(np.mean([l["point"] for l in ls], axis=0), 2).tolist(),
            "direction": np.round(d / np.linalg.norm(d), 4).tolist(),
            "n": len(ls),
        }
    ankle = np.mean([f["ankle_center"] for f in feet], axis=0)
    rel = Rotation.from_matrix(np.stack([np.array(f["foot_in_leg_rotation"]) for f in feet]))
    rv = np.degrees(rel.as_rotvec())
    length = np.array(
        [
            np.array(f["points"]["hallux_tip"])[1] - np.array(f["points"]["calc_back"])[1]
            for f in feet
            if "hallux_tip" in f["points"]
        ]
    )
    return {
        "about": "Average 3D layout of the catalog landmarks, measured from 60 feet in 30 cadaver CT scans "
        "(BoneHub/vsd-feet-seg, CC BY-NC-SA 4.0; Fischer 2023). Left feet mirrored to right. Same frames "
        "and format as catalog/foot_template.json. 'spread_mm' is the standard deviation between people "
        "per axis. Sesamoids are not in the CT labels: they are placed from the 1st metatarsal head using "
        "the hand-made template's offsets.",
        "frame": "x lateral, y anterior, z superior; origin at the top of the talar dome; leg landmarks in the "
        "leg frame (z normal to the tibia's ankle joint surface), foot landmarks in the foot frame (plantar plane "
        "flat), which coincide with the ankle at 90 degrees",
        "units": "mm",
        "source_feet": len(feet),
        "ankle_center": np.round(ankle, 2).tolist(),
        "points": {k: np.round(v, 2).tolist() for k, v in sorted(points.items())},
        "spread_mm": {k: np.round(v, 2).tolist() for k, v in sorted(spread.items())},
        "count": counts,
        "lines": lines,
        "bone_length_heel_to_big_toe_mm": {
            "mean": round(float(length.mean()), 1),
            "sd": round(float(length.std(ddof=1)), 1),
        },
        "cadaver_foot_in_leg_rotation_deg": {
            "note": "foot frame relative to leg frame in the scans (rotation vector about leg x, y, z); "
            "cadaver ankles are usually pointed, so this is not a standing posture",
            "mean": np.round(rv.mean(0), 1).tolist(),
            "sd": np.round(rv.std(0, ddof=1), 1).tolist(),
        },
    }


def compare(ct: dict[str, Any], hand: dict[str, Any]) -> dict[str, float]:
    return {
        k: round(float(np.linalg.norm(np.array(ct["points"][k]) - np.array(v))), 1)
        for k, v in hand["points"].items()
        if k in ct["points"]
    }
