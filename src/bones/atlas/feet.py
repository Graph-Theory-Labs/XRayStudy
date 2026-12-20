"""Read one foot from the CT dataset: bone masks, surfaces, anatomical frames and landmarks.

Dataset: BoneHub/vsd-feet-seg (30 cadaver CT scans, both feet labeled, 28 bones per side;
CC BY-NC-SA 4.0; Fischer 2023, doi:10.1038/s41597-023-02669-z). Left feet are mirrored
(x -> -x in RAS world coordinates) so every foot is handled as a right foot, matching the
stage 1 canonical images.

Frames, matching catalog/foot_template.json (x lateral, y anterior, z superior, origin at the
top of the talar dome):
  * foot frame: y runs from the calcaneus centroid to the 2nd metatarsal head, projected onto
    the plantar plane (through the bottoms of the 1st and 5th metatarsal heads and of the heel);
    z is that plane's normal, pointing up; x = y cross z points laterally.
  * leg frame: z is the tibia's long axis pointing up; x is the foot's x projected
    perpendicular to it, so with the ankle at 90 degrees the two frames coincide.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

DATASET = Path("data/ct/vsd-feet-seg/feet_ct")

# Our bone keys -> dataset label stem (side suffix _L / _R added).
BONES: dict[str, str] = {
    "tibia": "Tibia",
    "fibula": "Fibula",
    "talus": "Talus",
    "calcaneus": "Calcaneus",
    "navicular": "Navicular",
    "cuboid": "Cuboid",
    "cuneiform_medial": "Medial_Cuneiform",
    "cuneiform_intermediate": "Intermediate_Cuneiform",
    "cuneiform_lateral": "Lateral_Cuneiform",
    **{f"mt{i}": f"Metatarsal_{i}" for i in range(1, 6)},
    "phalanx_1_1": "Phalange_Foot_1_1",
    "phalanx_1_2": "Phalange_Foot_1_2",
    **{f"phalanx_{t}_{s}": f"Phalange_Foot_{t}_{s}" for t in range(2, 6) for s in range(1, 4)},
}
LEG_BONES = ("tibia", "fibula")
# The line between the ankle-bone tips sits this far from the foot's x axis on average,
# measured over the 60 CT feet (sd 8.6 degrees).
BIMALLEOLAR_TO_FOOT_X_DEG = 17.8


@dataclass
class Bone:
    mask: np.ndarray  # bool crop
    ct: np.ndarray  # int16 crop, Hounsfield units
    affine: np.ndarray  # crop voxel index -> world mm (RAS, mirrored for left feet)
    verts: np.ndarray  # surface vertices, world mm
    faces: np.ndarray
    volume_ml: float


@dataclass
class Foot:
    case: str
    side: str  # "left" or "right"
    bones: dict[str, Bone]
    origin_foot: np.ndarray = field(default_factory=lambda: np.zeros(3))  # world point
    origin_leg: np.ndarray = field(default_factory=lambda: np.zeros(3))
    r_foot: np.ndarray = field(default_factory=lambda: np.eye(3))  # rows: foot axes in world
    r_leg: np.ndarray = field(default_factory=lambda: np.eye(3))

    @property
    def key(self) -> str:
        return f"{self.case}_{self.side[0].upper()}"

    def to_foot(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p) - self.origin_foot) @ self.r_foot.T

    def to_leg(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p) - self.origin_leg) @ self.r_leg.T

    def leg_from_foot(self) -> tuple[np.ndarray, np.ndarray]:
        """R, t with leg coordinates = R @ foot coordinates + t, in this scan's posture."""
        r = self.r_leg @ self.r_foot.T
        return r, self.r_leg @ (self.origin_foot - self.origin_leg)

    def frame_points(self, bone: str) -> np.ndarray:
        v = self.bones[bone].verts
        return self.to_leg(v) if bone in LEG_BONES else self.to_foot(v)


def label_ids() -> dict[str, int]:
    return json.loads((DATASET / "dataset.json").read_text())["labels"]


def cases() -> list[str]:
    return sorted(p.name.split(".")[0] for p in (DATASET / "labelsTr").glob("*.nii.gz"))


def _surface(mask: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    smooth = ndi.gaussian_filter(np.pad(mask, 2).astype(np.float32), 0.7)
    verts, faces, _, _ = marching_cubes(smooth, 0.5)
    verts -= 2  # undo the pad
    world = np.c_[verts, np.ones(len(verts))] @ affine.T
    return world[:, :3], faces


def load_case(case: str, ids: dict[str, int] | None = None) -> list[Foot]:
    ids = ids or label_ids()
    lab_img = nib.load(DATASET / "labelsTr" / f"{case}.nii.gz")
    lab = np.asarray(lab_img.dataobj).astype(np.uint8)
    ct = np.asarray(nib.load(DATASET / "imagesTr" / f"{case}_0000.nii.gz").dataobj)
    feet = []
    objects = ndi.find_objects(lab)
    voxel_ml = float(np.prod(lab_img.header.get_zooms()[:3])) / 1000.0
    for side, suffix in (("left", "L"), ("right", "R")):
        mirror = np.diag([-1.0, 1, 1, 1]) if side == "left" else np.eye(4)
        bones: dict[str, Bone] = {}
        for key, stem in BONES.items():
            lid = ids[f"{stem}_{suffix}"]
            sl = objects[lid - 1] if lid - 1 < len(objects) else None
            if sl is None:
                continue
            sl = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in sl)
            m = lab[sl] == lid
            if m.sum() < 20:
                continue
            shift = np.eye(4)
            shift[:3, 3] = [s.start for s in sl]
            aff = mirror @ lab_img.affine @ shift
            verts, faces = _surface(m, aff)
            if side == "left":
                faces = faces[:, ::-1]  # mirroring flips handedness; keep outward normals
            bones[key] = Bone(m, np.asarray(ct[sl], dtype=np.int16), aff, verts, faces, float(m.sum()) * voxel_ml)
        foot = Foot(case, side, bones)
        compute_frames(foot)
        feet.append(foot)
    return feet


def _axis(points: np.ndarray) -> np.ndarray:
    c = points - points.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return vt[0]


def _plane_normal(points: np.ndarray, iters: int = 4) -> np.ndarray:
    """Robust plane fit: refit after dropping the points farthest from the plane."""
    p = points
    for _ in range(iters):
        c = p.mean(0)
        _, _, vt = np.linalg.svd(p - c, full_matrices=False)
        n = vt[2]
        d = np.abs((points - c) @ n)
        p = points[d <= max(np.quantile(d, 0.75), 1.0)]
    return n


def _end(points: np.ndarray, axis: np.ndarray, frac: float, distal: bool = True) -> np.ndarray:
    t = points @ axis
    cut = np.quantile(t, 1 - frac) if distal else np.quantile(t, frac)
    sel = t >= cut if distal else t <= cut
    return points[sel]


def compute_frames(foot: Foot) -> None:
    b = foot.bones
    tib = b["tibia"].verts
    talus = b["talus"].verts
    # Leg "up": the normal of the tibia's ankle joint surface (plafond). The scans show only
    # about 60 mm of shaft, too little for a reliable shaft axis; the plafond is a well-defined
    # anatomical plane, and the average shaft direction in this frame is stored in the template.
    from scipy.spatial import cKDTree

    z_leg = _axis(tib)
    if (tib.mean(0) - talus.mean(0)) @ z_leg < 0:
        z_leg = -z_leg
    talus_tree = cKDTree(talus)
    near_talus = talus_tree.query(tib, distance_upper_bound=4.0)[0] < 4.0
    for _ in range(2):
        low = tib[np.argmin(tib @ z_leg)]
        pts = tib[near_talus & ((tib - low) @ z_leg > 8.0)]
        if len(pts) < 30:
            break
        normal = _plane_normal(pts)
        z_leg = normal if normal @ z_leg > 0 else -normal
    # Foot long axis: calcaneus centroid -> 2nd metatarsal head.
    calc = b["calcaneus"].verts
    c_calc = calc.mean(0)
    heads = {}
    for i in (1, 2, 5):
        v = b[f"mt{i}"].verts
        ax = _axis(v)
        if (v.mean(0) - c_calc) @ ax < 0:
            ax = -ax
        heads[i] = _end(v, ax, 0.12)
    y0 = heads[2].mean(0) - c_calc
    y0 /= np.linalg.norm(y0)
    # Plantar plane through the bottoms of the 1st and 5th heads and the heel (lowest = most
    # opposite the leg axis).
    def lowest(v: np.ndarray) -> np.ndarray:
        return v[np.argmin(v @ z_leg)]

    heel_region = calc[(calc - c_calc) @ y0 < np.quantile((calc - c_calc) @ y0, 0.3)]
    p_heel, p1, p5 = lowest(heel_region), lowest(heads[1]), lowest(heads[5])
    n = np.cross(p1 - p_heel, p5 - p_heel)
    n /= np.linalg.norm(n)
    if n @ (talus.mean(0) - p_heel) < 0:
        n = -n
    x_f = np.cross(y0, n)
    x_f /= np.linalg.norm(x_f)
    y_f = np.cross(n, x_f)
    foot.r_foot = np.stack([x_f, y_f, n])
    # Foot origin: center of the top cap of the talar dome (a talus-fixed point).
    zt = talus @ n
    foot.origin_foot = talus[zt >= zt.max() - 2.0].mean(0)

    # Leg x: the line between the ankle-bone tips, turned to match the foot's x on average.
    med = tib[np.argmin(tib @ z_leg)]
    fib = b["fibula"].verts
    lat = fib[np.argmin(fib @ z_leg)]
    bm = lat - med
    bm -= (bm @ z_leg) * z_leg
    bm /= np.linalg.norm(bm)
    a = np.radians(BIMALLEOLAR_TO_FOOT_X_DEG)
    x_l = np.cos(a) * bm + np.sin(a) * np.cross(z_leg, bm)
    foot.r_leg = np.stack([x_l, np.cross(z_leg, x_l), z_leg])
    # Leg origin: just below the center of the tibia's ankle joint surface (a tibia-fixed point
    # that sits on the top of the talar dome when the ankle is at 90 degrees).
    from scipy.spatial import cKDTree

    tree = cKDTree(talus)
    near = tree.query(tib, distance_upper_bound=4.0)[0] < 4.0
    above = (tib - med) @ z_leg > 8.0
    plafond = tib[near & above]
    if len(plafond) >= 10:
        c = plafond.mean(0)
        gap = tree.query(c)[0]
        foot.origin_leg = c - gap * z_leg
    else:
        foot.origin_leg = foot.origin_foot.copy()


# ----- landmarks -----------------------------------------------------------------------
DOME_BAND_MM = 8.0  # the dome's top: the talus within this depth of its highest point
DOME_SLAB_MM = 1.5  # half-width of the slice down the dome's middle
DOME_SOFT_MM = 1.5  # how far below the slice's highest point still counts toward "the top"
NECK_DIP_MM = 1.5  # a dip this deep in the slice's upper edge is the talar neck


def ankle_hinge(foot: Foot) -> np.ndarray:
    """Unit vector (world) from the inner to the outer ankle-bone tip: the line the ankle bends about."""
    tib, fib = foot.bones["tibia"].verts, foot.bones["fibula"].verts
    z = foot.r_leg[2]
    d = fib[np.argmin(fib @ z)] - tib[np.argmin(tib @ z)]
    return d / np.linalg.norm(d)


def _neck(fwd: np.ndarray, up: np.ndarray, bin_mm: float = 1.0) -> float | None:
    """Forward position of the deepest dip in a profile's upper edge (the talar neck, between the
    dome and the head), or None if no dip is NECK_DIP_MM deep."""
    k = ((fwd - fwd.min()) / bin_mm).astype(int)
    edge = np.full(k.max() + 1, -np.inf)
    np.maximum.at(edge, k, up)
    keep = np.isfinite(edge)
    at = fwd.min() + (np.arange(len(edge)) + 0.5) * bin_mm
    edge, at = edge[keep], at[keep]
    depth = np.minimum(np.maximum.accumulate(edge), np.maximum.accumulate(edge[::-1])[::-1]) - edge
    i = int(np.argmax(depth))
    return float(at[i]) if depth[i] >= NECK_DIP_MM else None


def dome_top(foot: Foot) -> np.ndarray:
    """Top of the talar dome, a talus surface point in world mm.

    Across the dome it is halfway between the dome's two edges, measured along the ankle's hinge
    (the line through the ankle-bone tips). "Up" is square to that hinge and to the foot's long
    axis. So only the talus and the leg bones decide where across the dome the point sits:
    turning the heel and forefoot under the talus, as the cadaver feet are, doesn't slide it
    onto one edge, as it would the highest point above the sole. Front to back it is the center of the
    highest part of the dome, behind the dip of the talar neck, so a talus whose head rises nearly
    as high as the dome doesn't pull it forward.
    """
    ta = foot.bones["talus"].verts
    a = ankle_hinge(foot)
    y = foot.r_foot[1] - (foot.r_foot[1] @ a) * a
    y /= np.linalg.norm(y)
    up = np.cross(a, y)
    if up @ foot.r_foot[2] < 0:
        up = -up
    fwd = np.cross(up, a)
    if fwd @ foot.r_foot[1] < 0:
        fwd = -fwd
    h, s, u = ta @ up, ta @ a, ta @ fwd
    dome = np.ones(len(ta), bool)
    for _ in range(3):  # where the dome's middle is decides where the neck is, and back
        top = dome & (h >= h[dome].max() - DOME_BAND_MM)
        mid = 0.5 * (np.quantile(s[top], 0.02) + np.quantile(s[top], 0.98))
        slab = np.abs(s - mid) <= DOME_SLAB_MM
        neck = _neck(u[slab], h[slab])
        dome = u < neck if neck is not None else np.ones(len(ta), bool)
    idx = np.where(slab & dome)[0]
    hs, us = h[idx], u[idx]
    w = np.exp((hs - hs.max()) / DOME_SOFT_MM)
    u0 = (w * us).sum() / w.sum()
    near = np.abs(us - u0) <= 1.0
    if not near.any():
        near = np.abs(us - u0) <= np.abs(us - u0).min()
    return ta[idx[near][np.argmax(hs[near])]]


def _argmax(points: np.ndarray, score: np.ndarray) -> np.ndarray:
    return points[int(np.argmax(score))]


def _mt_ends(points_foot: np.ndarray, frac: float = 0.15) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ax = _axis(points_foot)
    if ax[1] < 0:  # point toward the toes
        ax = -ax
    return _end(points_foot, ax, frac, distal=False).mean(0), _end(points_foot, ax, frac).mean(0), ax


def landmarks(foot: Foot) -> dict[str, Any]:
    """Catalog landmarks in body frames (leg landmarks in the leg frame, the rest in the foot frame)."""
    b = foot.bones
    P = {k: foot.frame_points(k) for k in b}
    out: dict[str, list[float]] = {}

    tib, fib = P["tibia"], P["fibula"]
    out["med_malleolus_tip"] = tib[np.argmin(tib[:, 2])]
    out["lat_malleolus_tip"] = fib[np.argmin(fib[:, 2])]
    # Plafond: downward-facing tibia surface over the talus, away from the medial malleolus.
    talus_leg = foot.to_leg(b["talus"].verts)
    from scipy.spatial import cKDTree

    near = cKDTree(talus_leg).query(tib, distance_upper_bound=4.0)[0] < 4.0
    above = tib[:, 2] > out["med_malleolus_tip"][2] + 8
    plafond = tib[near & above]
    if len(plafond) >= 10:
        mid = plafond.mean(0)
        out["tibia_plafond_mid"] = plafond[np.argmin(np.linalg.norm(plafond[:, :2] - mid[:2], axis=1) - 0.1 * plafond[:, 2])]
        out["tibia_plafond_front"] = plafond[np.argmax(plafond[:, 1])]
        out["tibia_plafond_back"] = plafond[np.argmin(plafond[:, 1])]

    ta = P["talus"]
    out["talus_dome_top"] = foot.to_foot(dome_top(foot))
    out["talus_head_front"] = ta[np.argmax(ta[:, 1])]
    out["talus_posterior_process"] = ta[np.argmin(ta[:, 1])]
    body = ta[np.abs(ta[:, 1] - np.median(ta[:, 1])) < 15]
    out["talus_lateral_process"] = _argmax(body, 0.8 * body[:, 0] - 0.6 * body[:, 2])

    ca = P["calcaneus"]
    out["calc_back"] = ca[np.argmin(ca[:, 1])]
    out["calc_bottom"] = ca[np.argmin(ca[:, 2])]
    out["calc_front_tip"] = _argmax(ca, ca[:, 1] + 0.5 * ca[:, 2])
    out["sustentaculum_tip"] = ca[np.argmin(ca[:, 0])]
    out["navicular_tuberosity"] = _argmax(P["navicular"], -P["navicular"][:, 0] - 0.3 * P["navicular"][:, 2])
    out["cuboid_outer"] = P["cuboid"][np.argmax(P["cuboid"][:, 0])]
    for i in range(1, 6):
        base, head, ax = _mt_ends(P[f"mt{i}"])
        out[f"mt{i}_base"], out[f"mt{i}_head"] = base, head
        if i == 5:
            v = P["mt5"]
            out["mt5_tuberosity"] = _argmax(v, -(v @ ax) + 0.3 * v[:, 0])
    if "phalanx_1_2" in P:
        out["hallux_tip"] = P["phalanx_1_2"][np.argmax(P["phalanx_1_2"][:, 1])]

    lines = {}
    for bone in ("tibia", "fibula"):
        # Line through the centers of 4 mm slices of the shaft (above the joint, below the scan's cut).
        v = P[bone]
        top = v[:, 2].max() - 5
        centers = []
        for s in np.arange(15 if bone == "tibia" else 25, top, 4):
            sl = v[(v[:, 2] >= s) & (v[:, 2] < s + 4)]
            if len(sl) >= 30:
                centers.append(sl.mean(0))
        if len(centers) >= 5:
            c = np.array(centers)
            d = _axis(c)
            if d[2] < 0:
                d = -d
            lines[f"{bone}_axis"] = {"point": c.mean(0).tolist(), "direction": d.tolist(), "length_mm": float(np.ptp(c[:, 2]))}
    ankle_center = (np.asarray(out["med_malleolus_tip"]) + np.asarray(out["lat_malleolus_tip"])) / 2
    rel, trans = foot.leg_from_foot()
    return {
        "points": {k: np.round(np.asarray(v, float), 2).tolist() for k, v in out.items()},
        "lines": lines,
        "ankle_center": ankle_center.round(2).tolist(),
        "foot_in_leg_rotation": rel.round(5).tolist(),
        "foot_in_leg_translation_mm": np.round(trans, 2).tolist(),
    }
