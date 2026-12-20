"""Cut the fractures into the fitted bones.

5th metatarsal, base:
  * The base is stretched along the bone until its tip is level with the tip triangulated from the
    X-ray marks. The stretch fades out 25 mm along the bone.
  * The break line traced on a view spans a plane with that view's X-ray source. The cut is the
    average of the views' planes, through the triangulated center of the break.
  * A second break that leaves the first is found the same way, through the point where the two
    lines meet, and cut only on the inner side of that point.
  * The slant of a cut along the beams isn't measured, only its course across the films.
Talus, neck:
  * The break is placed on the bone surface nearest the triangulated point and drawn across the
    neck, the usual direction for a neck fracture. Its real direction isn't measured.

The bone is meshed again from its distance field on a finer grid, and the cut surfaces are red.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from skimage.measure import marching_cubes

from bones.fit import fit
from bones.fit.fractures import bone_of, break_center, ray_in_foot, triangulate, tuberosity
from bones.fit.render import axis_angle, bone_to_grid, grid_norm

BONE_WHITE = np.array([255, 255, 255], np.uint8)
BREAK_RED = np.array([255, 70, 60], np.uint8)
MESH_MM = 0.4
MT5_STRETCH_MM = 25.0  # length of the 5th metatarsal's base over which the stretch fades out
# Breaks are drawn at fixed sizes, larger than real ones usually are, so they can be seen on the whole foot.
MT5_GAP_MM = 1.5  # a wider gap would swallow the wedge between two breaks
TALUS_LENGTH_MM = 8.0
TALUS_GAP_MM = 2.0
TALUS_DEPTH_MM = 4.0


@dataclass
class Break:
    bone: str
    carve: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]  # (points, sdf) -> carve field (>0 removes)
    center: np.ndarray  # foot frame
    normal: np.ndarray  # of the cut, foot frame
    warp: Callable[[torch.Tensor], torch.Tensor] | None = None  # displacement field in foot frame (mm)
    look_from: np.ndarray | None = None  # direction the app looks from, foot frame
    wedge_width_mm: float | None = None  # between two breaks, at the inner edge of the bone


def _tensor(a: np.ndarray) -> torch.Tensor:
    return torch.tensor(a, dtype=torch.float32, device=fit.DEVICE)


def _sample_sdf(st: fit.FitState, bone_name: str, pts: torch.Tensor) -> torch.Tensor:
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
        g = grid_norm(q[inside], b)[None, :, None, None, :]
        out[inside] = F.grid_sample(vol[None, None], g, align_corners=True).reshape(-1) * s
    return out


def mesh_with_break(st: fit.FitState, brk: Break, margin: float = 6.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Re-mesh one bone on a fine grid with its break carved; returns foot-frame verts, faces, colors."""
    with torch.no_grad():
        base_v, _ = fit.bone_meshes(st, step=2)[brk.bone]
        lo = base_v.min(0) - margin
        hi = base_v.max(0) + margin
        if brk.warp is not None:  # leave room for the warped base
            lo -= 10.0
        shape = np.ceil((hi - lo) / MESH_MM).astype(int) + 1
        axes = [torch.arange(n, device=fit.DEVICE, dtype=torch.float32) * MESH_MM + float(l) for n, l in zip(shape, lo)]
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
    verts, faces, _, _ = marching_cubes(field, 0.0, spacing=(MESH_MM,) * 3)
    idx = np.clip(np.rint(verts / MESH_MM).astype(int), 0, np.array(shape) - 1)
    red = near_cut[idx[:, 0], idx[:, 1], idx[:, 2]]
    colors = np.where(red[:, None], BREAK_RED, BONE_WHITE)
    return verts + lo, faces, colors


# ----- 5th metatarsal ----------------------------------------------------------------
def _toward_toes(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A long bone's center and its long axis, pointing toward the toes."""
    c = verts.mean(0)
    _, _, vt = np.linalg.svd(verts - c, full_matrices=False)
    return c, vt[0] if vt[0][1] > 0 else -vt[0]


def mt5_break(st: fit.FitState, f: dict[str, Any]) -> Break:
    views = [n for n, v in f["views"].items() if v.get("polyline_px")]
    if len(views) < 2:
        raise SystemExit(f"{f['id']} needs its break line (polyline_px) traced on two views")
    verts, _ = fit.bone_meshes(st, step=1)["mt5"]
    c, ax = _toward_toes(verts)
    t = (verts - c) @ ax
    # Only the shift along the bone is used: views from similar angles don't fix the tip's depth along the beam.
    shift = float((tuberosity(st, views) - verts[np.argmin(t)]) @ ax)
    t_tip = float(t.min())
    ax_t, c_t, d_t = _tensor(ax), _tensor(c), _tensor(shift * ax)

    def warp(x: torch.Tensor) -> torch.Tensor:
        tt = (x - c_t) @ ax_t
        w = torch.clamp(1 - (tt - t_tip) / MT5_STRETCH_MM, 0.0, 1.0)
        return w[:, None] * d_t

    def cut_normal(key: str) -> np.ndarray:
        """Normal of the cut along a traced line: a break shows as a sharp line when the beam runs nearly along it."""
        planes = []
        for n in views:
            line = f["views"][n][key]
            _, d0 = ray_in_foot(st, n, line[0])
            _, d1 = ray_in_foot(st, n, line[-1])
            nrm = np.cross(d0, d1)
            nrm /= np.linalg.norm(nrm)
            planes.append(nrm if nrm @ ax > 0 else -nrm)
        mean = np.mean(planes, axis=0)
        return mean / np.linalg.norm(mean)

    def meeting_point(px: Callable[[dict[str, Any]], Any]) -> np.ndarray:
        """Where the rays through one marked pixel per view meet."""
        return triangulate([(*ray_in_foot(st, n, px(f["views"][n])), 1.0) for n in views])[0]

    normal = cut_normal("polyline_px")
    center = meeting_point(lambda v: v["center_px"])
    n_t, p_t = _tensor(normal), _tensor(center)

    def first(x: torch.Tensor) -> torch.Tensor:
        return MT5_GAP_MM / 2 - ((x - p_t) @ n_t).abs()

    if not all(f["views"][n].get("second_polyline_px") and f["views"][n].get("lines_meet_px") for n in views):
        return Break("mt5", lambda x, sdf: first(x), center, np.round(normal, 4), warp)

    normal2 = cut_normal("second_polyline_px")
    meet = meeting_point(lambda v: v["lines_meet_px"])
    inner_end = meeting_point(lambda v: v["polyline_px"][0])
    inner_end2 = meeting_point(lambda v: v["second_polyline_px"][0])
    inward = inner_end - meet
    inward -= (inward @ normal) * normal  # along the first cut, toward the cuboid joint
    inward /= np.linalg.norm(inward)
    n2_t, m_t, in_t = _tensor(normal2), _tensor(meet), _tensor(inward)

    def both(x: torch.Tensor, sdf: torch.Tensor) -> torch.Tensor:
        slab = MT5_GAP_MM / 2 - ((x - m_t) @ n2_t).abs()
        second = torch.minimum(slab, (x - m_t) @ in_t + 0.5)  # only on the inner side of the meeting point
        return torch.maximum(first(x), second)

    above = np.array([0.35, 0.0, 1.0])  # a little to the outside, where both breaks show
    return Break(
        "mt5",
        both,
        center,
        np.round(normal, 4),
        warp,
        look_from=above / np.linalg.norm(above),
        wedge_width_mm=round(float((inner_end2 - inner_end) @ ax), 1),
    )


# ----- talus --------------------------------------------------------------------------
def talus_break(st: fit.FitState, f: dict[str, Any]) -> Break:
    p, _ = break_center(st, f)
    verts, _ = fit.bone_meshes(st, step=1)["talus"]
    surf = verts[np.argmin(np.linalg.norm(verts - p, axis=1))]
    # Talar neck axis: body center -> head center.
    y = verts[:, 1]
    head = verts[y > y.max() - 15].mean(0)
    body = verts[y < np.median(y)].mean(0)
    neck = head - body
    neck /= np.linalg.norm(neck)
    # Outward surface normal from the distance field's gradient.
    with torch.no_grad():
        pt = _tensor(surf)
        offs = torch.eye(3, device=fit.DEVICE) * 0.3
        grad = (
            torch.stack(
                [
                    _sample_sdf(st, "talus", (pt + offs[i])[None]) - _sample_sdf(st, "talus", (pt - offs[i])[None])
                    for i in range(3)
                ]
            )
            .reshape(3)
            .cpu()
            .numpy()
        )
    n_t, s_t = _tensor(neck), _tensor(surf)

    def carve(x: torch.Tensor, sdf: torch.Tensor) -> torch.Tensor:
        rel = x - s_t
        dn = rel @ n_t
        in_plane = rel - dn[:, None] * n_t
        rho = torch.linalg.norm(in_plane, dim=1)
        return torch.minimum(
            torch.minimum(TALUS_GAP_MM / 2 - dn.abs(), TALUS_LENGTH_MM / 2 + 1.0 - rho), TALUS_DEPTH_MM + sdf
        )

    outward = grad / (np.linalg.norm(grad) + 1e-9)
    return Break("talus", carve, surf, np.round(neck, 4), look_from=np.round(outward, 4))


def find_break(st: fit.FitState, finding: dict[str, Any]) -> Break:
    return {"mt5": mt5_break, "talus": talus_break}[bone_of(finding)](st, finding)
