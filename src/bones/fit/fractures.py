"""Locate the fractures in data/findings/fractures.json on a fitted foot.

Each fracture is marked in 2D on the X-rays where it shows. Every mark becomes a ray through the
fitted camera of its view, expressed in the foot's body frame (undoing that shot's foot pose),
and the break is the point closest to all of its rays. ``bones.fit.breaks`` cuts it into the bone.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bones.fit import fit

FINDINGS = Path("data/findings/fractures.json")
ANNOTATIONS = Path("data/stage2/annotations.json")
LABELS = {
    "mt5": "Break at the base of the 5th metatarsal",
    "talus": "Break in the neck of the talus",
}  # unless the findings give one

Ray = tuple[np.ndarray, np.ndarray, float]  # origin, unit direction, weight


def findings(side: str) -> list[dict[str, Any]]:
    """The fractures listed for one side, if there is a findings file."""
    if not FINDINGS.exists():
        return []
    return [f for f in json.loads(FINDINGS.read_text())["fractures"] if f["side"] == side]


def bone_of(finding: dict[str, Any]) -> str:
    """The atlas bone a finding is on. Two are supported: the base of the 5th metatarsal and the talar neck."""
    for bone in LABELS:
        if bone in finding["id"]:
            return bone
    raise SystemExit(f"{FINDINGS}: the id {finding['id']!r} must contain one of: {', '.join(LABELS)}")


def marked_views(finding: dict[str, Any]) -> list[str]:
    """Views where the break is visible, surely or not, and its center is marked."""
    return [
        n for n, v in finding.get("views", {}).items() if v.get("center_px") and v.get("visible") not in (False, None)
    ]


def ray_in_foot(st: fit.FitState, view_name: str, px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Origin and unit direction, in the foot frame, of the ray through a film pixel."""
    i = next(k for k, v in enumerate(st.views) if v.view.name == view_name)
    v = st.views[i].view
    with torch.no_grad():
        r_cam, t_cam, r_phi, a, tau = (x.cpu().numpy().astype(float) for x in fit.view_pose(st, i))
    uv = np.asarray(px, float) * v.film_pixel_mm
    d_cam = np.array([(uv[0] - v.principal[0]) / v.sid, (uv[1] - v.principal[1]) / v.sid, 1.0])

    def to_foot(p_cam: np.ndarray) -> np.ndarray:
        leg = r_cam.T @ (p_cam - t_cam)
        return r_phi.T @ (leg - a - tau) + a

    o = to_foot(np.zeros(3))
    d = to_foot(d_cam * 900.0) - o
    return o, d / np.linalg.norm(d)


def triangulate(rays: list[Ray]) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least-squares point closest to all rays, and its distance from each."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d, w in rays:
        P = np.eye(3) - np.outer(d, d)
        A += w * P
        b += w * P @ o
    p = np.linalg.solve(A, b)
    dist = np.array([np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (p - o)) for o, d, _ in rays])
    return p, dist


def break_center(st: fit.FitState, finding: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """The break's position in the foot frame, and how far each view's ray passes from it (mm)."""
    views = marked_views(finding)
    if len(views) < 2:
        raise SystemExit(
            f"{FINDINGS}: {finding['id']} needs center_px on at least two views where the break is visible"
        )
    rays = []
    for n in views:
        sigma = float(finding["views"][n].get("uncertainty_mm") or 3.0)
        rays.append((*ray_in_foot(st, n, finding["views"][n]["center_px"]), 1.0 / sigma**2))
    return triangulate(rays)


def tuberosity(st: fit.FitState, views: list[str]) -> np.ndarray:
    """The tip of the 5th metatarsal's base, triangulated from its stage 2 marks on the given views."""
    images = json.loads(ANNOTATIONS.read_text())["images"]
    marks = {n: images.get(n, {}).get("points", {}).get("mt5_tuberosity") for n in views}
    rays = [(*ray_in_foot(st, n, [m["x"], m["y"]]), 1.0) for n, m in marks.items() if m]
    if len(rays) < 2:
        raise SystemExit(
            f"A 5th metatarsal break needs mt5_tuberosity marked in {ANNOTATIONS} on at least two of: {', '.join(views)}"
        )
    return triangulate(rays)[0]


def record(st: fit.FitState, finding: dict[str, Any]) -> dict[str, Any]:
    """The app's entry for one fracture, without the fields that describe how it is drawn."""
    _, miss = break_center(st, finding)
    bone = bone_of(finding)
    return {
        "id": finding["id"],
        "side": finding["side"],
        "bone": bone,
        "label": finding.get("label") or LABELS[bone],
        **{k: finding[k] for k in ("confidence", "part_of_bone", "note") if finding.get(k)},
        "views_used": marked_views(finding),
        "ray_miss_mm": np.round(miss, 1).tolist(),
        "uncertainty_mm": round(float(max(3.0, np.sqrt(np.mean(miss**2)) * 1.5)), 1),
    }


def load_fit(side: str) -> fit.FitState:
    """Rebuild a side's fit state and restore its saved parameters."""
    st = fit.load_state(side)
    path = Path("data/fit") / f"{side}.json"
    saved = json.loads(path.read_text())["params"]
    if saved.keys() != st.params.keys():
        raise SystemExit(
            f"{path} doesn't match the films or this version of the fit (missing: {sorted(st.params.keys() - saved.keys())}, "
            f"unknown: {sorted(saved.keys() - st.params.keys())}). Run `bones-fit run --side {side}` again."
        )
    with torch.no_grad():
        for k, v in saved.items():
            st.params[k].copy_(torch.tensor(v, dtype=torch.float32, device=st.params[k].device))
    return st
