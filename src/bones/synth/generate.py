"""Random simulated films of one CT foot, with every landmark's true pixel position.

Positioning follows ``bones.stage3.simulate``: view angles drawn around the six standard views,
a random roll, height above the detector and centering. Foot views are aimed relative to the
foot, ankle views relative to the leg. The ankle is bent to a posture drawn around standing
(``bones.synth.pose``), since the cadaver feet were scanned pointed, and the foot's size is varied.

Beam hardness (how much bone stands out) and overall attenuation are randomized too, because
the real films' contrast curve is unknown.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np
import torch
from scipy.optimize import brentq

from bones.stage3 import geometry as g
from bones.stage3.simulate import VIEW_SAMPLERS
from bones.synth import drr, pose as P
from bones.synth.volume import FootVolume

VIEW_KEYS = tuple(g.NOMINAL_VIEWS)
SID_MM = 1000.0
# Film sizes to draw from, width and height in mm. The larger is used for 3 films in 10.
DETECTORS_MM = ((256.95, 363.9), (350.4, 425.4))
LANDSCAPE = {"foot-lateral"}
EDGE_MARGIN_MM = 5.0
# Toes raised relative to the leg, degrees (mean, sd), as stage 3's simulation draws it.
FLEXION_DEG = {"foot": (-8.0, 8.0), "leg": (0.0, 6.0)}
MAX_BEND_DEG = 80.0


@dataclass
class View:
    key: str
    shape: tuple[int, int]  # rows, cols
    pixel_mm: float
    principal_mm: np.ndarray
    cam_from_world: np.ndarray  # 4x4
    params: dict[str, float]


def sample_view(fv: FootVolume, key: str, groups: dict[str, str], rng: np.random.Generator, pixel_mm: float) -> View:
    nv = g.NOMINAL_VIEWS[key]
    body = nv["body"]
    angle, tilt = VIEW_SAMPLERS[key](rng)
    roll = rng.normal(0, 8)
    r_cam_body = g.rot_z(roll * g.DEG) @ g.camera_from_direction(
        g.view_direction(key, angle, tilt), np.array(nv["down"], float)
    )
    size = rng.uniform(0.92, 1.14)  # relative to this CT foot

    w, h = DETECTORS_MM[int(rng.random() < 0.3)]
    if key in LANDSCAPE:
        w, h = h, w
    shape = (int(round(h / pixel_mm)), int(round(w / pixel_mm)))
    c = np.array([w, h]) / 2 + rng.normal(0, 10, 2)
    height = rng.uniform(25, 70)
    target = c + rng.normal(0, [15, 25])

    # Aim at the middle of the view's own landmarks (foot or leg).
    o, r = fv.body_frame(body)
    pts = [
        fv.to_world(v, "leg" if groups.get(k) == "leg" else "foot")
        for k, v in fv.landmarks["points"].items()
        if (groups.get(k) == "leg") == (body == "leg")
    ]
    center_body = size * (r @ (np.mean(pts, axis=0) - o))
    zc = SID_MM - height
    t = np.array([*((target - c) * zc / SID_MM), zc]) - r_cam_body @ center_body

    m = np.eye(4)  # camera = R_cam_body @ (size * r (world - o)) + t
    m[:3, :3] = size * r_cam_body @ r
    m[:3, 3] = t - m[:3, :3] @ o
    return View(
        key=key,
        shape=shape,
        pixel_mm=pixel_mm,
        principal_mm=c,
        cam_from_world=m,
        params={
            "angle_deg": float(angle),
            "tilt_deg": float(tilt),
            "roll_deg": float(roll),
            "size": float(size),
            "height_mm": float(height),
        },
    )


def project(view: View, world: np.ndarray) -> np.ndarray:
    """World points (N, 3) -> pixel coordinates (N, 2), x = column, y = row."""
    x = np.asarray(world, float) @ view.cam_from_world[:3, :3].T + view.cam_from_world[:3, 3]
    return g.project(x, SID_MM, view.principal_mm) / view.pixel_mm


def labels(fv: FootVolume, view: View, catalog: dict[str, Any]) -> dict[str, Any]:
    """Landmark pixel positions. ``usual`` = the catalog lists the landmark for this kind of view."""
    groups = {i["id"]: i["group"] for i in catalog["points"] + catalog["lines"]}
    usual = {i["id"]: view.key in i["views"] for i in catalog["points"] + catalog["lines"]}
    world = fv.landmark_world(groups)
    rows, cols = view.shape
    edge = EDGE_MARGIN_MM / view.pixel_mm

    def inside(p: np.ndarray) -> bool:
        return bool(edge <= p[0] <= cols - 1 - edge and edge <= p[1] <= rows - 1 - edge)

    points = {}
    for pid, xw in world.items():
        p = project(view, xw[None])[0]
        points[pid] = {
            "x": round(float(p[0]), 2),
            "y": round(float(p[1]), 2),
            "in_field": inside(p),
            "usual": usual.get(pid, False),
        }
    lines = {}
    for lid, ln in fv.landmarks["lines"].items():
        d = np.asarray(ln["direction"], float)
        half = ln["length_mm"] / 2
        ends = fv.to_world(np.array([np.asarray(ln["point"]) - half * d, np.asarray(ln["point"]) + half * d]), "leg")
        p = project(view, ends)
        lines[lid] = {
            "p0": p[0].round(2).tolist(),
            "p1": p[1].round(2).tolist(),
            "in_field": inside(p[0]) and inside(p[1]),
            "usual": usual.get(lid, False),
        }
    return {"points": points, "lines": lines}


def render_view(
    vol: drr.Volume, fv: FootVolume, view: View, rng: np.random.Generator
) -> tuple[torch.Tensor, dict[str, float]]:
    beam = {"mu_water_per_mm": float(rng.uniform(0.02, 0.03)), "bone_gain": float(rng.uniform(1.0, 2.5))}
    vox_from_cam = np.linalg.inv(fv.world_from_vox) @ np.linalg.inv(view.cam_from_world)
    attn = drr.render(
        vol,
        vox_from_cam,
        SID_MM,
        view.principal_mm,
        view.shape,
        view.pixel_mm,
        mu_water=beam["mu_water_per_mm"],
        bone_gain=beam["bone_gain"],
    )
    return attn, beam


@dataclass
class Source:
    """One foot's scan on the GPU."""

    fv: FootVolume
    dens: torch.Tensor
    blend: torch.Tensor


def to_source(fv: FootVolume, device: str) -> Source:
    return Source(fv, torch.as_tensor(fv.dens, device=device), torch.as_tensor(fv.blend, device=device))


def scan_posture(src: Source) -> tuple[drr.Volume, FootVolume]:
    fv = src.fv
    return drr.Volume(src.dens, fv.extend_axis, fv.extend_dir, fv.extend_widen), fv


def posed(src: Source, flexion_deg: float) -> tuple[drr.Volume, FootVolume, float]:
    """The foot bent at the ankle to ``flexion_deg`` (0 = ankle at 90 degrees). Also returns the angle turned."""
    fv = src.fv
    med, lat = (fv.to_world(fv.landmarks["points"][k], "leg") for k in ("med_malleolus_tip", "lat_malleolus_tip"))
    center, axis = (med + lat) / 2, (lat - med) / np.linalg.norm(lat - med)
    if axis @ fv.foot.r_leg[0] < 0:
        axis = -axis  # along the leg's lateral axis, so a positive turn raises the toes

    # The joint axis isn't exactly the leg's lateral axis, so solve for the turn that gives the posture asked for.
    def miss(turn_deg: float) -> float:
        return P.flexion_deg(fv.foot.r_leg, fv.foot.r_foot @ g.rot(axis * turn_deg * g.DEG).T) - flexion_deg

    turn = (
        float(brentq(miss, -MAX_BEND_DEG, MAX_BEND_DEG))
        if miss(-MAX_BEND_DEG) * miss(MAX_BEND_DEG) < 0
        else float(np.clip(-miss(0.0), -MAX_BEND_DEG, MAX_BEND_DEG))
    )
    dens, world_from_vox = P.warp(
        src.dens,
        src.blend,
        fv.world_from_vox,
        center,
        axis,
        turn * g.DEG,
        fv.extend_axis,
        fv.extend_dir,
        fv.extend_widen,
    )
    r = g.rot(axis * turn * g.DEG)
    foot = replace(fv.foot, origin_foot=center + r @ (fv.foot.origin_foot - center), r_foot=fv.foot.r_foot @ r.T)
    widen = fv.extend_widen
    if widen is not None:  # the posed grid is larger, so the same point has a new voxel index
        moved = np.linalg.inv(world_from_vox) @ fv.world_from_vox @ np.array([*widen.center, 1.0])
        widen = replace(widen, center=moved[:3])
    out = replace(fv, foot=foot, world_from_vox=world_from_vox, extend_widen=widen)
    return drr.Volume(dens, fv.extend_axis, fv.extend_dir, widen), out, turn


def display(attn: np.ndarray, sharpen: float = 0.0) -> np.ndarray:
    """8-bit picture with bone white, stretched over the anatomy (as stage 1 previews are)."""
    a = np.nan_to_num(np.asarray(attn, np.float32), nan=0.0)
    if sharpen > 0:
        a = a + sharpen * (a - cv2.GaussianBlur(a, (0, 0), 3.0))
    body = a > 0.05
    lo, hi = np.percentile(a[body], [0.5, 99.5]) if body.sum() > 100 else (0.0, 1.0)
    return (np.clip((a - 0.5 * lo) / max(hi - 0.5 * lo, 1e-6), 0, 1) * 255).astype(np.uint8)
