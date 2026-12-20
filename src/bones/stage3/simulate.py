"""Simulated landmark annotations with known truth, for building and testing stage 3.

Each simulated subject gets a randomly varied foot shape, view angles drawn around the
standard positioning, a foot that moves at the ankle between shots, a random height above the
detector and a central ray near the field center. Landmarks are projected through the geometry
of a set of films (sizes and field centers, from the stage 1 manifest or ``standard_manifest``),
kept only where they'd be visible, given a random confidence and matching noise, and written in the format of
``data/stage2/annotations.json``. Truth is returned separately.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bones.stage1 import canonical
from bones.stage3 import geometry as g

CONFIDENCE_MIX = {"sure": 0.55, "approx": 0.35, "guess": 0.10}
DROPOUT = 0.15
EDGE_MARGIN_MM = 10.0
GROUP_JITTER_MM = {"hallux": 3.0, "sesamoids": 2.0}  # others 1.0
VIEW_SAMPLERS = {
    # view key: a random (angle, tilt) in degrees
    "foot-ap": lambda r: (r.normal(0, 5), r.uniform(0, 12)),
    "foot-oblique": lambda r: (r.uniform(25, 45), r.normal(3, 4)),
    "foot-lateral": lambda r: (-90 + r.normal(0, 7), r.normal(0, 5)),
    "ankle-ap": lambda r: (r.normal(0, 7), r.normal(0, 4)),
    "ankle-oblique": lambda r: (r.uniform(12, 45), r.normal(0, 4)),
    "ankle-lateral": lambda r: (-90 + r.normal(0, 7), r.normal(0, 4)),
}


def standard_manifest() -> dict[str, Any]:
    """Twelve films of ordinary size, three views of each foot and ankle, for simulating without any real X-rays."""
    spacing = 0.15
    images = []
    for side in ("left", "right"):
        for part in ("ankle", "foot"):
            for n, code in enumerate(("ap", "oblique", "lateral"), 1):
                cols, rows = (2400, 1700) if (part, code) == ("foot", "lateral") else (1700, 2400)
                images.append(
                    {
                        "name": f"{side}-{part}-{n}-{code}_sim",
                        "exam": {"key": f"{side}-{part}", "side": side, "part": part},
                        "view": {"code": code},
                        "geometry": {
                            "rows": rows,
                            "cols": cols,
                            "imager_pixel_spacing_mm": [spacing, spacing],
                            "source_to_detector_mm": 1000.0,
                        },
                        "central_ray": {
                            "value_px": [(cols - 1) / 2, (rows - 1) / 2],
                            "sigma_px": [10.0 / spacing, 10.0 / spacing],
                        },
                        "canonical": {
                            "mirrored": side == "left",
                            "matrix_canonical_from_original": canonical.matrix(side == "left", cols).tolist(),
                        },
                    }
                )
    return {"stage": 1, "images": images}


def _subject(template: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    scale = rng.uniform(0.9, 1.1) * rng.normal(1.0, 0.04, 3)
    points = {k: np.array(v, float) * scale + rng.normal(0, 3.0, 3) for k, v in template["points"].items()}
    lines = {}
    for k, ln in template["lines"].items():
        d = np.array(ln["direction"], float)
        d = g.rot(rng.normal(0, 3 * g.DEG, 3)) @ (d / np.linalg.norm(d))
        lines[k] = {"point": np.array(ln["point"], float) * scale + rng.normal(0, 3.0, 3), "direction": d}
    return {"points": points, "lines": lines, "ankle_center": np.array(template["ankle_center"], float) * scale}


def _clip_segment(
    p0: np.ndarray, p1: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Liang-Barsky clip of a 2D segment to a box."""
    d = p1 - p0
    t0, t1 = 0.0, 1.0
    for i in range(2):
        for p, q in ((-d[i], p0[i] - lo[i]), (d[i], hi[i] - p0[i])):
            if abs(p) < 1e-12:
                if q < 0:
                    return None
                continue
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    if t0 >= t1:
        return None
    return p0 + t0 * d, p0 + t1 * d


def simulate(
    manifest: dict[str, Any], catalog: dict[str, Any], template: dict[str, Any], seed: int
) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    groups = {item["id"]: item["group"] for item in catalog["points"] + catalog["lines"]}
    levels = catalog["confidence_levels"]
    conf_names = list(CONFIDENCE_MIX)
    conf_p = np.array([CONFIDENCE_MIX[c] for c in conf_names])

    annotations: dict[str, Any] = {"version": 1, "catalogVersion": catalog["version"], "updated": None, "images": {}}
    truth: dict[str, Any] = {"seed": seed, "sides": {}}

    for side in sorted({r["exam"]["side"] for r in manifest["images"]}):
        subj = _subject(template, rng)
        a = subj["ankle_center"]
        side_truth: dict[str, Any] = {
            "points": {k: v.tolist() for k, v in subj["points"].items()},
            "lines": {
                k: {"point": v["point"].tolist(), "direction": v["direction"].tolist()}
                for k, v in subj["lines"].items()
            },
            "ankle_center": a.tolist(),
            "views": {},
        }
        for rec in [r for r in manifest["images"] if r["exam"]["side"] == side]:
            name = rec["name"]
            key = f"{rec['exam']['part']}-{rec['view']['code']}"
            nv = g.NOMINAL_VIEWS[key]
            spacing = rec["geometry"]["imager_pixel_spacing_mm"][0]
            sid = rec["geometry"]["source_to_detector_mm"]
            size_mm = np.array([rec["geometry"]["cols"], rec["geometry"]["rows"]]) * spacing

            angle, tilt = VIEW_SAMPLERS[key](rng)
            d = g.view_direction(key, angle, tilt)
            roll = rng.normal(0, 8) * g.DEG
            r_cam_body = g.rot_z(roll) @ g.camera_from_direction(d, np.array(nv["down"], float))

            # Foot relative to leg: flexion (about x), eversion (about y), adduction (about z).
            flex = rng.normal(-8, 8) if key.startswith("foot") else rng.normal(0, 6)
            phi = np.array([flex, rng.normal(0, 4), rng.normal(0, 4)]) * g.DEG
            r_phi = g.rot(phi)
            tau = rng.normal(0, 1.5, 3)
            r_cam_leg = r_cam_body @ r_phi.T if nv["body"] == "foot" else r_cam_body

            def foot_to_leg(x: np.ndarray) -> np.ndarray:
                return r_phi @ (x - a) + a + tau

            body_pts = [v for k, v in subj["points"].items() if (groups[k] == "leg") == (nv["body"] == "leg")]
            centroid_body = np.mean(body_pts, axis=0)
            centroid_leg = foot_to_leg(centroid_body) if nv["body"] == "foot" else centroid_body

            c_stage1 = np.array(rec["central_ray"]["value_px"]) * spacing
            c_sigma = np.array(rec["central_ray"]["sigma_px"]) * spacing
            c_true = c_stage1 + rng.normal(0, 0.6 * c_sigma)
            height = rng.uniform(25, 70)
            target = c_true + rng.normal(0, [15, 25])
            zc = sid - height
            xc = np.array([*((target - c_true) * zc / sid), zc])
            t = xc - r_cam_leg @ centroid_leg

            jitter = {
                grp: rng.normal(0, GROUP_JITTER_MM.get(grp, 1.0), 3)
                for grp in sorted(set(groups.values()))
                if grp != "leg"
            }

            def to_leg(pid: str) -> np.ndarray:
                x = subj["points"][pid]
                if groups[pid] == "leg":
                    return x
                return foot_to_leg(x + jitter[groups[pid]])

            def to_detector(x_leg: np.ndarray) -> np.ndarray:
                return g.project(r_cam_leg @ x_leg + t, sid, c_true)

            marks: dict[str, Any] = {"points": {}, "lines": {}, "notVisible": []}
            lo, hi = np.full(2, EDGE_MARGIN_MM), size_mm - EDGE_MARGIN_MM
            for item in catalog["points"]:
                pid = item["id"]
                if key not in item["views"]:
                    continue
                uv = to_detector(to_leg(pid))
                if np.any(uv < lo) or np.any(uv > hi):
                    continue
                if rng.random() < DROPOUT:
                    marks["notVisible"].append(pid)
                    continue
                conf = conf_names[rng.choice(len(conf_names), p=conf_p)]
                uv_obs = uv + rng.normal(0, levels[conf]["sigma_mm"], 2)
                marks["points"][pid] = {
                    "x": uv_obs[0] / spacing,
                    "y": uv_obs[1] / spacing,
                    "confidence": conf,
                    "updated": "sim",
                }
            for item in catalog["lines"]:
                lid = item["id"]
                if key not in item["views"]:
                    continue
                ln = subj["lines"][lid]
                p0 = to_detector(ln["point"] - 20 * ln["direction"])
                p1 = to_detector(ln["point"] + 200 * ln["direction"])
                clipped = _clip_segment(p0, p1, lo, hi)
                if clipped is None or np.linalg.norm(clipped[1] - clipped[0]) < 40:
                    continue
                conf = conf_names[rng.choice(len(conf_names), p=conf_p)]
                q0, q1 = clipped
                normal = np.array([-(q1 - q0)[1], (q1 - q0)[0]]) / np.linalg.norm(q1 - q0)
                q0 = q0 + normal * rng.normal(0, levels[conf]["sigma_mm"])
                q1 = q1 + normal * rng.normal(0, levels[conf]["sigma_mm"])
                marks["lines"][lid] = {
                    "p0": (q0 / spacing).tolist(),
                    "p1": (q1 / spacing).tolist(),
                    "confidence": conf,
                    "updated": "sim",
                }
            annotations["images"][name] = marks

            side_truth["views"][name] = {
                "view_key": key,
                "body": nv["body"],
                "angle_deg": angle,
                "tilt_deg": tilt,
                "direction_body": d.tolist(),
                "R_cam_from_leg": r_cam_leg.tolist(),
                "t_mm": t.tolist(),
                "central_ray_mm": c_true.tolist(),
                "sid_mm": sid,
                "foot_rotvec_leg": phi.tolist(),
                "foot_translation_mm": tau.tolist(),
                "height_of_body_centroid_mm": height,
            }
        truth["sides"][side] = side_truth
    return annotations, truth


def true_point_in_view(side_truth: dict[str, Any], view: str, x_body: np.ndarray, body: str) -> np.ndarray:
    """Camera coordinates of a body-frame point in a simulated view (ignores group jitter)."""
    v = side_truth["views"][view]
    a = np.array(side_truth["ankle_center"])
    x = np.asarray(x_body, float)
    if body == "foot":
        x = g.rot(np.array(v["foot_rotvec_leg"])) @ (x - a) + a + np.array(v["foot_translation_mm"])
    return np.array(v["R_cam_from_leg"]) @ x + np.array(v["t_mm"])
