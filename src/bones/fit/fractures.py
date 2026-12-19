"""Place the fracture sites (data/findings/fractures.json) on the fitted 3D models.

Each fracture was marked in 2D on the X-rays where it shows. Here every mark is turned into a
ray through the fitted camera of its view, the rays are expressed in the foot's body frame
(undoing that shot's foot pose), and the point closest to all of them is found. That point is
then placed on the fitted bone: a ring around the 5th metatarsal for the transverse break, a
spot on the talus surface for the talar neck. Output is in the GLB's coordinates so the app can
draw it on the model.

The atlas bones are healthy shapes, so the break itself isn't in the geometry; the markers show
where it is.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bones.atlas.export import TO_GLTF
from bones.fit import fit as F

FINDINGS = Path("data/findings/fractures.json")
LABELS = {"mt5": "Break at the base of the 5th metatarsal", "talus": "Break in the neck of the talus"}  # unless the findings give one
SPACING_MM = 0.15


def _rays_in_foot(st: F.FitState, view_name: str, px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i = next(k for k, v in enumerate(st.views) if v.view.name == view_name)
    v = st.views[i].view
    with torch.no_grad():
        r_cam, t_cam, r_phi, a, tau = (x.cpu().numpy().astype(float) for x in F._view_pose(st, i))
    uv = np.asarray(px, float) * SPACING_MM
    d_cam = np.array([(uv[0] - v.principal[0]) / v.sid, (uv[1] - v.principal[1]) / v.sid, 1.0])

    def to_foot(p_cam: np.ndarray) -> np.ndarray:
        leg = r_cam.T @ (p_cam - t_cam)
        return r_phi.T @ (leg - a - tau) + a

    o = to_foot(np.zeros(3))
    d = to_foot(d_cam * 900.0) - o
    return o, d / np.linalg.norm(d)


def bone_of(finding: dict[str, Any]) -> str:
    """The atlas bone a finding is on. Two are supported: the base of the 5th metatarsal and the talar neck."""
    return "mt5" if "mt5" in finding["id"] else "talus"


def triangulate(rays: list[tuple[np.ndarray, np.ndarray, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least-squares point closest to all rays; returns the point and per-ray distances."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d, w in rays:
        P = np.eye(3) - np.outer(d, d)
        A += w * P
        b += w * P @ o
    p = np.linalg.solve(A, b)
    dist = np.array([np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (p - o)) for o, d, _ in rays])
    return p, dist


def _axis(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = points.mean(0)
    _, _, vt = np.linalg.svd(points - c, full_matrices=False)
    ax = vt[0] if vt[0][1] > 0 else -vt[0]  # toward the toes
    return c, ax


def _tuberosity(st: F.FitState, views: list[str]) -> np.ndarray | None:
    """Triangulate the stage 2 tuberosity marks of the 5th metatarsal from the given views."""
    try:
        ann = json.loads(Path("data/stage2/annotations.json").read_text())["images"]
    except FileNotFoundError:
        return None
    rays = []
    for n in views:
        m = ann.get(n, {}).get("points", {}).get("mt5_tuberosity")
        if m:
            o, d = _rays_in_foot(st, n, [m["x"], m["y"]])
            rays.append((o, d, 1.0))
    return triangulate(rays)[0] if len(rays) >= 2 else None


def place(st: F.FitState, findings: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    findings = findings or json.loads(FINDINGS.read_text())
    side = st.side.side
    meshes = F.bone_meshes(st, step=1)
    mirror = np.array([-1.0, 1.0, 1.0]) if side == "left" else np.ones(3)
    to_gltf = lambda p: ((np.asarray(p) * mirror) @ TO_GLTF.T).tolist()
    out = []
    for f in findings["fractures"]:
        if f["side"] != side:
            continue
        rays = []
        for name, v in f.get("views", {}).items():
            if not v.get("centre_px") or v.get("visible") in (False, None):
                continue
            o, d = _rays_in_foot(st, name, v["centre_px"])
            sig = float(v.get("uncertainty_mm") or 3.0)
            rays.append((o, d, 1.0 / sig**2))
        if len(rays) < 2:
            continue
        p, dist = triangulate(rays)
        bone = bone_of(f)
        verts, _ = meshes[bone]
        rec: dict[str, Any] = {
            "id": f["id"],
            "side": side,
            "bone": bone,
            "label": f.get("label") or LABELS[bone],
            "confidence": f.get("confidence"),
            "part_of_bone": f.get("part_of_bone"),
            "views_used": [n for n, v in f["views"].items() if v.get("centre_px") and v.get("visible") not in (False, None)],
            "ray_miss_mm": np.round(dist, 1).tolist(),
            "uncertainty_mm": round(float(max(3.0, np.sqrt(np.mean(dist**2)) * 1.5)), 1),
            "point_mm": np.round(p, 2).tolist(),
        }
        if bone == "mt5":
            # Place the ring by anatomy: the break's distance from the tip of the tuberosity (the
            # bump at the base), measured in 3D between the triangulated break and the triangulated
            # tuberosity marks, laid off from the model's own tuberosity tip. The average bone
            # shape can be a few mm short at the base, so the raw triangulated point may sit near
            # or past the model's bone end.
            c, ax = _axis(verts)
            tip_t = float(((verts - c) @ ax).min())
            tub = _tuberosity(st, rec["views_used"])
            if tub is not None:
                dist = float((p - tub) @ ax)
                rec["tuberosity_mark_beyond_model_end_mm"] = round(tip_t - float((tub - c) @ ax), 1)
            else:
                dist = float(f.get("distance_from_tuberosity_tip_mm", {}).get("value", 7.6))
            centre = c + (tip_t + dist) * ax
            ring_pts = verts[np.abs((verts - centre) @ ax) < 0.8]
            radial = ring_pts - centre - np.outer((ring_pts - centre) @ ax, ax)
            radius = float(np.median(np.linalg.norm(radial, axis=1))) + 0.8
            rec.update(
                kind="ring",
                centre_gltf=to_gltf(centre),
                axis_gltf=((ax * mirror) @ (TO_GLTF / 0.001).T).tolist(),
                radius_m=radius * 0.001,
                distance_from_tuberosity_tip_mm=round(dist, 1),
                note=f"Transverse break about {dist:.1f} mm from the tip of the bump at the base of the bone "
                "(measured between the marks on the X-rays), shown as a ring around the bone."
                + (
                    " A second break leaves it at the outer edge and runs at a slant to the joint with the cuboid, "
                    "leaving a thin wedge of bone between them."
                    if any(v.get("second_polyline_px") for v in f["views"].values())
                    else ""
                ),
            )
        else:
            k = int(np.argmin(np.linalg.norm(verts - p, axis=1)))
            rec.update(
                kind="spot",
                centre_gltf=to_gltf(verts[k]),
                distance_to_bone_surface_mm=round(float(np.linalg.norm(verts[k] - p)), 1),
                radius_m=float(rec["uncertainty_mm"]) * 0.001,
                note="Cortical break in the neck; the sphere shows the uncertainty of the position.",
            )
        out.append(rec)
    return out


def load_fit(side: str) -> F.FitState:
    """Rebuild a side's fit state and restore its saved parameters."""
    from bones.fit.render import load_bones
    from bones.fit.scene import load_side

    s, _, _ = load_side(side, 2.0)
    st = F.build_state(s, load_bones(Path("data/atlas")))
    report = json.loads((Path("data/fit") / f"{side}.json").read_text())
    saved = report["params"]
    for b in st.bones.values():  # fits saved before shape modes were made size-neutral keep their old shapes
        b.keep_volume = bool(report.get("shape_keeps_volume", False))
    with torch.no_grad():
        for k, v in saved.items():
            if k in st.params:
                st.params[k].copy_(torch.tensor(v, dtype=torch.float32, device=st.params[k].device))
    return st
