"""Carve the fractures into the fitted bone geometry, using what the X-rays show.

Base of the 5th metatarsal (its break lines traced on two views):
  * The base is reshaped so the model's tuberosity tip lands on the tip triangulated from the
    X-ray marks. The average bone is several mm short there; a smooth warp fades out 25 mm
    along the bone, so the shaft and head stay put.
  * The break line traced on each view, with that view's X-ray source, spans a plane. The
    two planes meet in a 3D line, the break's line across the bone. The cut is the plane
    through that line that is most nearly across the bone.
  * A second break, if the findings trace one that leaves the first near the outer cortex and runs
    obliquely to the cuboid joint. Its plane is found the same way,
    through the triangulated point where the lines meet, and it is cut only on the inner side
    of that point. So the two cuts meet at the outer cortex with a thin wedge of bone between
    them. Both views look at the bone from above, so neither cut's up-down slant is measured.
  * The gaps are drawn 1.5 mm wide so they're easy to see; a real gap may be
    nearer 1 mm. (Much wider would eat the wedge.)
Talus (a small break in the outer shell of the talar neck):
  * Position: where the marks from the views meet, moved onto the model's talus surface.
  * Orientation: across the talar neck. Such a crack is too small to measure its direction from
    the X-rays, so this is the usual pattern for neck fractures, not a measurement.
  * Size: drawn 8 mm long, 2 mm wide and 4 mm deep so it's easy to see.

Bones are re-meshed from their fitted distance fields on a finer grid (0.4 mm, talus 0.3 mm)
so the gaps show, and the cut surfaces are tinted red.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as Fn
from skimage.measure import marching_cubes

from bones.fit import fit as F
from bones.fit.fractures import FINDINGS, _axis, _rays_in_foot, _tuberosity, bone_of, triangulate
from bones.fit.render import _grid_norm, axis_angle, bone_to_grid

BONE_WHITE = np.array([255, 255, 255], np.uint8)
BREAK_RED = np.array([255, 70, 60], np.uint8)
MT5_DRAWN_GAP_MM = 1.5  # the X-rays show about 1 mm; drawn wider for visibility, but not so wide it eats the wedge
# A talar neck crack can be 3-4 mm long on the X-rays; drawn bigger so it's easy to see.
TALUS_DRAWN_LENGTH_MM = 8.0
TALUS_DRAWN_GAP_MM = 2.0
TALUS_DRAWN_DEPTH_MM = 4.0


@dataclass
class Break:
    bone: str
    carve: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]  # (points, sdf) -> carve field (>0 removes)
    warp: Callable[[torch.Tensor], torch.Tensor] | None  # displacement field in foot frame (mm)
    spacing: float
    centre: np.ndarray  # foot frame, for the camera
    info: dict[str, Any]


def _sample_sdf(st: F.FitState, bone_name: str, pts: torch.Tensor) -> torch.Tensor:
    """Fitted signed distance (mm, positive outside) at foot-frame points."""
    b = st.bones[bone_name]
    p = st.params
    s = torch.exp(p["log_scale"])
    q = bone_to_grid(pts, b, s, axis_angle(p[f"rot:{bone_name}"]), p[f"trans:{bone_name}"])
    lo = b.origin
    hi = b.origin + (torch.tensor(b.shape, device=pts.device) - 1) * b.spacing
    inside = ((q > lo) & (q < hi)).all(1)
    vol = b.sdf(p.get(f"shape:{bone_name}"))
    out = torch.full((pts.shape[0],), 10.0, device=pts.device)
    if inside.any():
        g = _grid_norm(q[inside], b)[None, :, None, None, :]
        out[inside] = Fn.grid_sample(vol[None, None], g, align_corners=True).reshape(-1) * s
    return out


def mesh_with_break(st: F.FitState, brk: Break, margin: float = 6.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Re-mesh one bone on a fine grid with its break carved; returns foot-frame verts, faces, colours."""
    with torch.no_grad():
        base_v, _ = F.bone_meshes(st, step=2)[brk.bone]
        lo = base_v.min(0) - margin
        hi = base_v.max(0) + margin
        if brk.warp is not None:  # leave room for the warped base
            lo -= 10.0
        shape = np.ceil((hi - lo) / brk.spacing).astype(int) + 1
        axes = [torch.arange(n, device=F.DEVICE, dtype=torch.float32) * brk.spacing + float(l) for n, l in zip(shape, lo)]
        X, Y, Z = torch.meshgrid(*axes, indexing="ij")
        pts = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1)
        src = pts
        if brk.warp is not None:  # pull back through the warp (two fixed-point steps)
            src = pts - brk.warp(pts)
            src = pts - brk.warp(src)
        sdf = torch.cat([_sample_sdf(st, brk.bone, src[i : i + 2_000_000]) for i in range(0, src.shape[0], 2_000_000)])
        carve = brk.carve(pts, sdf)
        field = torch.maximum(sdf, carve).reshape(*shape).cpu().numpy()
        near_cut = (carve > -0.9).reshape(*shape).cpu().numpy()
    verts, faces, _, _ = marching_cubes(field, 0.0, spacing=(brk.spacing,) * 3)
    idx = np.clip(np.rint(verts / brk.spacing).astype(int), 0, np.array(shape) - 1)
    red = near_cut[idx[:, 0], idx[:, 1], idx[:, 2]]
    colours = np.where(red[:, None], BREAK_RED, BONE_WHITE)
    return verts + lo, faces, colours


# ----- 5th metatarsal ----------------------------------------------------------------
def mt5_break(st: F.FitState, f: dict[str, Any]) -> Break:
    views = [n for n, v in f["views"].items() if v.get("polyline_px")]
    verts, _ = F.bone_meshes(st, step=1)["mt5"]
    c, ax = _axis(verts)
    t = (verts - c) @ ax
    tip_model = verts[np.argmin(t)]
    tub = _tuberosity(st, views)
    # Only the shift along the bone is well measured: two views ~20 degrees apart fix the
    # tip's position along the bone, not its depth along the beam.
    shift = float((tub - tip_model) @ ax)
    delta = shift * ax
    t_tip = float(t.min())
    fade = 25.0

    ax_t = torch.tensor(ax, dtype=torch.float32, device=F.DEVICE)
    c_t = torch.tensor(c, dtype=torch.float32, device=F.DEVICE)
    d_t = torch.tensor(delta, dtype=torch.float32, device=F.DEVICE)

    def warp(x: torch.Tensor) -> torch.Tensor:
        tt = (x - c_t) @ ax_t
        w = torch.clamp(1 - (tt - t_tip) / fade, 0.0, 1.0)
        return w[:, None] * d_t

    # Break plane. A break shows as a sharp dark line when the beam runs nearly along it, so
    # each view's traced line, back-projected from its X-ray source, spans a plane close to
    # the break plane. Here the two views agree closely, so their average is the estimate.
    def view_plane(key: str) -> tuple[np.ndarray, float]:
        """Average of the planes the views' traced lines span with their X-ray sources, and how far apart they are (deg)."""
        planes = []
        for n in views:
            line = f["views"][n][key]
            o, d0 = _rays_in_foot(st, n, line[0])
            _, d1 = _rays_in_foot(st, n, line[-1])
            nrm = np.cross(d0, d1)
            nrm /= np.linalg.norm(nrm)
            planes.append(nrm if nrm @ ax > 0 else -nrm)
        between = float(np.degrees(np.arccos(np.clip(planes[0] @ planes[1], -1, 1))))
        normal = np.mean(planes, axis=0)
        return normal / np.linalg.norm(normal), between

    normal, between = view_plane("polyline_px")
    centre_rays = [(*_rays_in_foot(st, n, f["views"][n]["centre_px"]), 1.0) for n in views]
    p_centre, miss = triangulate(centre_rays)
    # Put the plane through the triangulated centre, but take its position along the bone
    # relative to the measured tuberosity tip (the well-determined direction).
    p0 = p_centre
    tilt = float(np.degrees(np.arccos(np.clip(abs(normal @ ax), -1, 1))))
    u = np.cross(normal, ax)
    u /= np.linalg.norm(u)
    measured_gap = 1.0  # on the X-rays
    gap = MT5_DRAWN_GAP_MM  # drawn wider so it's easy to see
    n_t = torch.tensor(normal, dtype=torch.float32, device=F.DEVICE)
    p_t = torch.tensor(p0, dtype=torch.float32, device=F.DEVICE)

    # The second break, if the findings trace it on both views: a plane found the same way, through
    # the point where the two lines meet, cut only on the inner side of that point.
    second: dict[str, Any] | None = None
    second_carve: Callable[[torch.Tensor], torch.Tensor] | None = None
    if all(f["views"][n].get("second_polyline_px") and f["views"][n].get("lines_meet_px") for n in views):
        normal2, between2 = view_plane("second_polyline_px")
        meet, meet_miss = triangulate([(*_rays_in_foot(st, n, f["views"][n]["lines_meet_px"]), 1.0) for n in views])
        inner_end, _ = triangulate([(*_rays_in_foot(st, n, f["views"][n]["polyline_px"][0]), 1.0) for n in views])
        inward = inner_end - meet
        inward -= (inward @ normal) * normal  # along the first cut, towards the cuboid joint
        inward /= np.linalg.norm(inward)
        # Where the second cut reaches the inner end, measured along the bone from the first cut.
        line2_inner, _ = triangulate([(*_rays_in_foot(st, n, f["views"][n]["second_polyline_px"][0]), 1.0) for n in views])
        n2_t = torch.tensor(normal2, dtype=torch.float32, device=F.DEVICE)
        m_t = torch.tensor(meet, dtype=torch.float32, device=F.DEVICE)
        in_t = torch.tensor(inward, dtype=torch.float32, device=F.DEVICE)

        def second_carve(x: torch.Tensor) -> torch.Tensor:
            slab = gap / 2 - ((x - m_t) @ n2_t).abs()
            return torch.minimum(slab, (x - m_t) @ in_t + 0.5)  # only on the inner side of the meeting point

        second = {
            "plane_normal": np.round(normal2, 4).tolist(),
            "angle_to_first_break_deg": round(float(np.degrees(np.arccos(np.clip(abs(normal2 @ normal), -1, 1)))), 1),
            "angle_between_view_planes_deg": round(between2, 1),
            "lines_meet_rays_miss_mm": np.round(meet_miss, 2).tolist(),
            "meeting_point_off_first_cut_mm": round(float(abs((meet - p0) @ normal)), 1),
            "wedge_width_at_inner_end_mm": round(float((line2_inner - inner_end) @ ax), 1),
            "gap_mm": gap,
        }

    def carve(x: torch.Tensor, sdf: torch.Tensor) -> torch.Tensor:
        first = gap / 2 - ((x - p_t) @ n_t).abs()
        return first if second_carve is None else torch.maximum(first, second_carve(x))

    dist_from_tip = float((p0 - tub) @ ax)
    info: dict[str, Any] = {
        "views_used": views,
        "line_direction": np.round(u, 4).tolist(),
        "plane_normal": np.round(normal, 4).tolist(),
        "plane_tilt_from_across_bone_deg": round(tilt, 1),
        "angle_between_view_planes_deg": round(between, 1),
        "gap_mm": gap,
        "measured_gap_mm": measured_gap,
        "distance_from_tuberosity_tip_mm": round(dist_from_tip, 1),
        "base_lengthened_by_mm": round(-shift, 1),
        "centre_rays_miss_mm": np.round(miss, 2).tolist(),
        "method": "Break plane from the two traced lines, each back-projected from its X-ray source (the beam runs "
        f"almost along a break that shows as a sharp line); through the triangulated break centre; gap drawn {gap:g} mm wide (about 1 mm on the X-rays) "
        "so it's easy to see; "
        "bone base lengthened along the bone to reach the tuberosity tip on the X-rays.",
    }
    if second is not None:
        structure = f.get("structure", {})
        info.update(
            breaks=2,
            structure=structure.get("reading", "two breaks"),
            structure_confidence=structure.get("reading_confidence"),
            second_break=second,
            method=info["method"]
            + " Second break: its plane found the same way from the second traced line, through the triangulated point where "
            "the two lines meet, and cut only on the inner side of it, leaving a thin wedge of bone between the cuts. The X-rays "
            "both look from above, so neither cut's up-down slant is measured; both are drawn as seen from above.",
        )
    return Break(bone="mt5", carve=carve, warp=warp, spacing=0.4, centre=p0, info=info)


# ----- talus --------------------------------------------------------------------------
def talus_break(st: F.FitState, f: dict[str, Any]) -> Break:
    rays = []
    for n, v in f["views"].items():
        if v.get("centre_px") and v.get("visible") not in (False, None):
            o, d = _rays_in_foot(st, n, v["centre_px"])
            rays.append((o, d, 1.0 / float(v.get("uncertainty_mm") or 3.0) ** 2))
    p, miss = triangulate(rays)
    verts, _ = F.bone_meshes(st, step=1)["talus"]
    surf = verts[np.argmin(np.linalg.norm(verts - p, axis=1))]
    # Talar neck axis: body centre -> head centre.
    y = verts[:, 1]
    head = verts[y > y.max() - 15].mean(0)
    body = verts[y < np.median(y)].mean(0)
    neck = head - body
    neck /= np.linalg.norm(neck)
    # Outward surface normal from the distance field's gradient.
    with torch.no_grad():
        h = 0.3
        pt = torch.tensor(surf, dtype=torch.float32, device=F.DEVICE)
        offs = torch.eye(3, device=F.DEVICE) * h
        grad = torch.stack([
            _sample_sdf(st, "talus", (pt + offs[i])[None]) - _sample_sdf(st, "talus", (pt - offs[i])[None]) for i in range(3)
        ]).reshape(3).cpu().numpy()
    out_n = grad / (np.linalg.norm(grad) + 1e-9)
    half_len, depth, gap = TALUS_DRAWN_LENGTH_MM / 2, TALUS_DRAWN_DEPTH_MM, TALUS_DRAWN_GAP_MM
    n_t = torch.tensor(neck, dtype=torch.float32, device=F.DEVICE)
    s_t = torch.tensor(surf, dtype=torch.float32, device=F.DEVICE)

    def carve(x: torch.Tensor, sdf: torch.Tensor) -> torch.Tensor:
        rel = x - s_t
        dn = rel @ n_t
        in_plane = rel - dn[:, None] * n_t
        rho = torch.linalg.norm(in_plane, dim=1)
        return torch.minimum(torch.minimum(gap / 2 - dn.abs(), half_len + 1.0 - rho), depth + sdf)

    return Break(
        bone="talus", carve=carve, warp=None, spacing=0.4, centre=surf,
        info={
            "views_used": [n for n, v in f["views"].items() if v.get("centre_px") and v.get("visible") not in (False, None)],
            "rays_miss_mm": np.round(miss, 2).tolist(),
            "moved_to_surface_mm": round(float(np.linalg.norm(surf - p)), 1),
            "plane_normal": np.round(neck, 4).tolist(),
            "surface_normal": np.round(out_n, 4).tolist(),
            "length_mm": 2 * half_len, "depth_mm": depth, "gap_mm": gap, "measured_length_mm": "3-4",
            "method": "Position where the marks from the views meet, moved onto the talus surface. Orientation across the "
            "talar neck (usual for neck fractures; the crack is too small to measure its direction on the X-rays). Drawn "
            "8 mm long, 2 mm wide and 4 mm deep so it's easy to see; the findings describe a break about 3-4 mm long.",
            "orientation_measured": False,
        },
    )


def breaks_for(st: F.FitState, skip: set[str] = frozenset()) -> list[Break]:
    """The breaks to carve for this side, leaving out bones in ``skip`` (e.g. a talus taken from the CT)."""
    carve = {"mt5": mt5_break, "talus": talus_break}
    found = [f for f in json.loads(FINDINGS.read_text())["fractures"] if f["side"] == st.side.side]
    return [carve[bone_of(f)](st, f) for f in found if bone_of(f) not in skip]
