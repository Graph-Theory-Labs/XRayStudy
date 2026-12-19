"""The right talus from a CT of the same ankle, with its breaks, placed into the fitted right foot.

The X-ray fit gives every bone an atlas shape. Where there is also a CT of the ankle, the model can
show the real talus and its real breaks instead of a crack drawn onto the atlas shape:

1. **Fuse.** Three 1 mm bone series (sagittal, coronal and axial reformats) are each sharp in
   two directions and coarse (1 mm) in the third, a different one in each. They are resampled
   onto one 0.3 mm grid around the talus and averaged, which is sharp in every direction.
2. **Segment.** Bone is above 200 HU (marrow pockets filled). Shrinking bone by 3.5 mm leaves one
   core per bone; a watershed on the CT values grows them back until they meet at the dark joint
   lines. Loose bone pieces that no core reaches are given to the talus when they lie within 2 mm
   of it and nearer to it than to any other bone.
3. **Breaks.** The areas read as broken on the CT slices are listed in ``talus.json``. Inside them, the
   surface is red where it lines an open gap at least 0.6 mm deep, where a thin dark line in the
   bone (a black top-hat over 300 HU, at least 2 mm³, open to the surface) has been cut out, and
   on any separate piece. Nothing is drawn wider than the CT shows. The bone is filled solid below
   0.9 mm, so marrow spaces don't become hidden inner surfaces, and every piece faces outward.
4. **Place.** The talus is aligned to the fitted talus by scaled ICP on its unbroken surface. It
   is scaled to match the fitted foot (the fit's talus is a few percent larger than the real one),
   so it sits in the fitted joints; the scale and the shape difference are recorded.

``uv run bones-fit ct-talus`` builds ``data/ct/ankle/talus_ct.npz`` and re-exports the right foot.
It needs the NIfTI series and ``talus.json`` in ``data/ct/ankle/`` (docs/pipeline.md).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import trimesh
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
from skimage.morphology import ball
from skimage.segmentation import watershed

CT_DIR = Path("data/ct/ankle")
CONFIG = CT_DIR / "talus.json"
OUT = CT_DIR / "talus_ct.npz"
FUSED = CT_DIR / "talus_region_fused_0p3mm.nii.gz"

GRID_MM = 0.3  # fused grid
MESH_MM = 0.4  # meshing grid: about the triangle count of the fitted talus
BONE_HU = 200.0
CORE_MM = 3.5  # shrink that leaves one core per bone
BOX_HALF_MM = 45.0



def config() -> dict[str, Any]:
    """What belongs to this scan and not to the method: ``talus.json`` beside the scan (docs/pipeline.md gives its format)."""
    return json.loads(CONFIG.read_text())


# ----- 1. fuse ---------------------------------------------------------------------------------
def fuse(ct_dir: Path = CT_DIR, sp: float = GRID_MM, half: float = BOX_HALF_MM) -> tuple[np.ndarray, np.ndarray]:
    """Average the bone series on one world-aligned RAS grid (cubic splines; -2048 padding left out)."""
    cfg = config()
    centre = np.asarray(cfg["talus_ras"])
    n = int(round(2 * half / sp)) + 1
    origin = centre - half
    acc = np.zeros((n, n, n), np.float32)
    cnt = np.zeros((n, n, n), np.float32)
    ax = np.arange(n) * sp
    X, Y = np.meshgrid(ax + origin[0], ax + origin[1], indexing="ij")
    for name in cfg["series"]:
        img = nib.load(ct_dir / name)
        v = np.asarray(img.dataobj).astype(np.float32)
        inv = np.linalg.inv(img.affine)
        corners = np.array(list(itertools.product([0, 2 * half], repeat=3))) + origin
        vc = corners @ inv[:3, :3].T + inv[:3, 3]
        lo = np.maximum(np.floor(vc.min(0)).astype(int) - 3, 0)
        hi = np.minimum(np.ceil(vc.max(0)).astype(int) + 4, v.shape)
        sub = v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        pad = sub == -2048
        coeffs = ndi.spline_filter(np.where(pad, -1000, sub), order=3)
        top = (np.array(sub.shape) - 1)[:, None]
        for k in range(n):
            w = np.stack([X.ravel(), Y.ravel(), np.full(X.size, origin[2] + k * sp)])
            q = inv[:3, :3] @ w + inv[:3, 3:] - lo[:, None]
            val = ndi.map_coordinates(coeffs, q, order=3, prefilter=False, mode="nearest")
            ok = np.all((q >= 0) & (q <= top), axis=0)
            ok &= ndi.map_coordinates(pad.astype(np.float32), q, order=0, mode="constant", cval=1) < 0.5
            acc[:, :, k] += np.where(ok, val, 0).reshape(n, n)
            cnt[:, :, k] += ok.reshape(n, n)
    fused = np.where(cnt > 0, acc / np.maximum(cnt, 1), -1000).astype(np.float32)
    aff = np.diag([sp, sp, sp, 1.0])
    aff[:3, 3] = origin
    return fused, aff


def load_fused(rebuild: bool = False) -> tuple[np.ndarray, np.ndarray]:
    if FUSED.exists() and not rebuild:
        img = nib.load(FUSED)
        return np.asarray(img.dataobj).astype(np.float32), img.affine
    v, aff = fuse()
    img = nib.Nifti1Image(np.round(v).astype(np.int16), aff)
    img.set_qform(aff, 1)
    img.set_sform(aff, 1)
    nib.save(img, FUSED)
    return v, aff


# ----- 2. segment ------------------------------------------------------------------------------
def segment(v: np.ndarray, aff: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Talus mask (with its loose pieces) and the mask of every other bone."""
    sp = float(aff[0, 0])
    vs = ndi.gaussian_filter(v, 0.8)
    bone = ndi.binary_fill_holes(vs > BONE_HU)
    markers, _ = ndi.label(ndi.distance_transform_edt(bone) * sp > CORE_MM)
    seed = tuple(np.round((np.asarray(config()["talus_ras"]) - aff[:3, 3]) / sp).astype(int))
    tal = markers[seed]
    if not tal:
        raise RuntimeError("the talus seed point is not inside a bone core")
    ws = watershed(-vs, markers, mask=bone)
    talus = ws == tal
    other = (ws > 0) & ~talus
    free, n = ndi.label(bone & (ws == 0))
    added = 0
    if n:
        idx = np.arange(1, n + 1)
        vol = np.bincount(free.ravel(), minlength=n + 1)[1:] * sp**3
        d_tal = ndi.minimum(ndi.distance_transform_edt(~talus) * sp, free, idx)
        d_oth = ndi.minimum(ndi.distance_transform_edt(~other) * sp, free, idx)
        take = np.zeros(n + 1, bool)
        take[1:] = (vol >= 0.5) & (d_tal <= 2.0) & (d_tal < d_oth)
        talus |= take[free]
        added = int(take.sum())
    info = {"talus_volume_ml": round(float(talus.sum()) * sp**3 / 1000, 2), "loose_pieces_added": added}
    return talus, other, info


# ----- 3. breaks and mesh ------------------------------------------------------------------------
def _site_zone(shape: tuple[int, ...], origin: np.ndarray, sp: float, sites: list[dict[str, Any]]) -> np.ndarray:
    axes = [origin[i] + np.arange(shape[i]) * sp for i in range(3)]
    zone = np.zeros(shape, bool)
    for s in sites:
        c, r = np.asarray(s["ras"]), s["radius_mm"]
        d2 = ((axes[0] - c[0]) ** 2)[:, None, None] + ((axes[1] - c[1]) ** 2)[None, :, None] + ((axes[2] - c[2]) ** 2)[None, None, :]
        zone |= d2 <= r * r
    return zone


def _majority(mesh: trimesh.Trimesh, red: np.ndarray, rounds: int = 2) -> np.ndarray:
    """Remove lone red faces and fill lone white ones, using each face's three neighbours."""
    adj = mesh.face_adjacency
    for _ in range(rounds):
        n_red = np.zeros(len(red), int)
        np.add.at(n_red, adj[:, 0], red[adj[:, 1]])
        np.add.at(n_red, adj[:, 1], red[adj[:, 0]])
        red = (red & (n_red >= 1)) | (n_red >= 2)
    return red


def fracture_mesh(v: np.ndarray, aff: np.ndarray, talus: np.ndarray, other: np.ndarray, sites: list[dict[str, Any]]) -> dict[str, Any]:
    sp = float(aff[0, 0])
    idx = np.argwhere(talus)
    lo, hi = idx.min(0) - 8, idx.max(0) + 9
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    origin = aff[:3, 3] + lo * sp
    T, O = talus[sl], other[sl]
    vs = ndi.gaussian_filter(v, 0.8)[sl]
    v6 = ndi.gaussian_filter(v, 0.6)[sl]
    zone = _site_zone(T.shape, origin, sp, sites)

    # open gaps: inside the talus closed over 1.5 mm, outside the bone, at least 0.6 mm deep
    E = ndi.binary_closing(np.pad(T, 6), structure=ball(5))[6:-6, 6:-6, 6:-6]
    gap = E & ~T & zone & (ndi.distance_transform_edt(E) * sp >= 0.6)
    # thin dark lines inside the bone that open onto its surface
    tophat = ndi.grey_closing(v6, footprint=ball(4)) - v6
    cand = (tophat > 300) & T & zone
    lab, n = ndi.label(cand, structure=np.ones((3, 3, 3)))
    keep = np.zeros(n + 1, bool)
    if n:
        ids = np.arange(1, n + 1)
        size = ndi.sum(cand, lab, ids) * sp**3
        opens = ndi.maximum(ndi.binary_dilation(~T, iterations=2), lab, ids)
        keep[1:] = (size >= 2.0) & opens
    crack = keep[lab]

    region = ndi.binary_dilation(T, iterations=2) & ~O & ~crack
    # Solid inside: marrow spaces deeper than 0.9 mm would otherwise become hidden inner surfaces and
    # tunnels, which clutter the see-through view. The cracks stay open.
    solid = ndi.binary_erosion(T, iterations=3) & ~ndi.binary_dilation(crack)
    field = np.where(region, np.where(solid, np.maximum(vs, 600.0), vs), -1000.0).astype(np.float32)
    # resample to the meshing grid (same origin)
    m_shape = (np.floor((np.array(field.shape) - 1) * sp / MESH_MM) + 1).astype(int)
    g = np.meshgrid(*[np.arange(k) * MESH_MM / sp for k in m_shape], indexing="ij")
    field_m = ndi.map_coordinates(field, np.stack(g), order=1)
    verts, faces, _, _ = marching_cubes(field_m, BONE_HU, spacing=(MESH_MM,) * 3)
    mesh = trimesh.Trimesh(verts + origin, faces, process=True)

    # keep the talus and its pieces; drop specks (under 1 mm³, or under 5 mm³ away from the breaks)
    at = np.array([s["ras"] for s in sites])
    radii = np.array([s["radius_mm"] for s in sites])
    kept = []
    for p in mesh.split(only_watertight=False):
        if len(p.faces) < 20:
            continue
        vol = abs(p.volume) if p.is_watertight else 0.0
        near = np.min(np.linalg.norm(p.vertices.mean(0) - at, axis=1) - radii) <= 2.0
        if vol >= 5.0 or (vol >= 1.0 and near):
            if p.volume < 0:  # outward-facing triangles, like the fitted bones (marching cubes mixes them)
                p.invert()
            kept.append(p)
    kept.sort(key=lambda p: -len(p.faces))
    piece = np.concatenate([np.full(len(p.faces), i) for i, p in enumerate(kept)])
    mesh = trimesh.util.concatenate(kept)
    trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53, iterations=20)

    broken = gap | ndi.binary_dilation(crack)
    pts = np.argwhere(broken) * sp + origin
    d, _ = cKDTree(pts).query(mesh.triangles_center, distance_upper_bound=0.6)
    red = _majority(mesh, np.isfinite(d) | (piece > 0))
    return {
        "verts": np.asarray(mesh.vertices), "faces": np.asarray(mesh.faces), "red": red,
        "info": {
            "pieces": len(kept), "piece_volumes_mm3": [round(abs(p.volume), 1) for p in kept[1:] if p.is_watertight],
            "main_body_tunnels": int((2 - kept[0].euler_number) // 2),
            "open_gap_mm3": round(float(gap.sum()) * sp**3, 1), "cut_lines": int(keep.sum()),
            "cut_line_mm3": round(float(crack.sum()) * sp**3, 1), "red_fraction": round(float(red.mean()), 3),
        },
    }


def build(rebuild_fused: bool = False) -> dict[str, Any]:
    """Segment the talus, find its breaks and mesh it, in scanner RAS mm. Writes ``OUT``."""
    v, aff = load_fused(rebuild_fused)
    talus, other, seg_info = segment(v, aff)
    sites = config()["sites"]
    m = fracture_mesh(v, aff, talus, other, sites)
    info = {**seg_info, **m["info"], "sites": sites, "grid_mm": GRID_MM, "mesh_mm": MESH_MM, "bone_hu": BONE_HU}
    np.savez_compressed(OUT, verts=m["verts"], faces=m["faces"], red=m["red"], info=json.dumps(info))
    return info


# ----- 4. place --------------------------------------------------------------------------------
def similarity(a: np.ndarray, b: np.ndarray, scale: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """s, R, t minimising |s R a + t - b|² (Umeyama)."""
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A / len(a))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (A**2).sum(1).mean()) if scale else 1.0
    return s, R, mb - s * R @ ma


def _icp(src: np.ndarray, tree: cKDTree, dst: np.ndarray, s: float, R: np.ndarray, t: np.ndarray,
         scale: bool, iters: int = 60) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    for _ in range(iters):
        d, j = tree.query(s * src @ R.T + t)
        keep = d <= np.quantile(d, 0.9)
        s, R, t = similarity(src[keep], dst[j[keep]], scale)
    d, _ = tree.query(s * src @ R.T + t)
    return s, R, t, d


def align(ct_verts: np.ndarray, ct_faces: np.ndarray, red: np.ndarray, fit_verts: np.ndarray) -> dict[str, Any]:
    """Scaled ICP of the CT talus's unbroken surface onto the fitted talus, from the best of 4 PCA starts."""
    rng = np.random.default_rng(0)
    white = np.unique(ct_faces[~red].ravel())
    src = ct_verts[rng.choice(white, min(6000, len(white)), replace=False)]
    tree = cKDTree(fit_verts)

    def axes(x: np.ndarray) -> np.ndarray:
        return np.linalg.eigh(np.cov((x - x.mean(0)).T))[1][:, ::-1]

    Va, Vb = axes(ct_verts), axes(fit_verts)
    best = None
    for signs in itertools.product([1, -1], repeat=3):
        R0 = Vb @ np.diag(signs) @ Va.T
        if np.linalg.det(R0) < 0:
            continue
        s, R, t, d = _icp(src, tree, fit_verts, 1.0, R0, fit_verts.mean(0) - R0 @ ct_verts.mean(0), scale=True)
        rms = float(np.sqrt((d**2).mean()))
        if best is None or rms < best[0]:
            best = (rms, s, R, t, d)
    rms, s, R, t, d = best
    _, Rr, tr, dr = _icp(src, tree, fit_verts, 1.0, R, t, scale=False)
    # shape difference both ways, unbroken surface only on the CT side
    placed = s * ct_verts @ R.T + t
    to_fit = d
    to_ct, _ = cKDTree(placed[white]).query(fit_verts)
    return {
        "s": s, "R": R, "t": t,
        "stats": {
            "scale_to_fitted_foot": round(s, 3),
            "rms_mm": round(rms, 2),
            "true_size": {"rms_mm": round(float(np.sqrt((dr**2).mean())), 2), "median_mm": round(float(np.median(dr)), 2),
                          "p95_mm": round(float(np.percentile(dr, 95)), 2)},
            "fitted_vs_real_shape_mm": {"median": round(float(np.median(np.r_[to_fit, to_ct])), 2),
                                        "p95": round(float(np.percentile(np.r_[to_fit, to_ct], 95)), 2)},
            "rotation_from_scan_deg": round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), 1),
        },
    }


def placed_talus(fit_talus_verts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """The CT talus in the fitted foot's frame: vertices, faces, per-vertex red flag, and the alignment."""
    z = np.load(OUT)
    verts, faces, red = z["verts"], z["faces"], z["red"]
    a = align(verts, faces, red, fit_talus_verts)
    placed = a["s"] * verts @ a["R"].T + a["t"]
    share = np.zeros(len(verts))
    count = np.zeros(len(verts))
    np.add.at(share, faces.ravel(), np.repeat(red.astype(float), 3))
    np.add.at(count, faces.ravel(), 1)
    red_v = share >= 0.5 * np.maximum(count, 1)
    built = json.loads(str(z["info"]))
    sites = (np.array([s["ras"] for s in built["sites"]]) * a["s"]) @ a["R"].T + a["t"]
    return placed, faces, red_v, {**a["stats"], "build": built, "sites_foot_mm": sites.round(2).tolist()}


ZOOM_MM = 110.0  # camera distance for "Zoom to it": the breaks span about 25 mm; this shows the whole talus
# "Zoom to it" looks from the inner side, a little from the front and above (foot frame: x lateral,
# y forward, z up): it shows the top of the neck and the inner edge with no other bone in the way.
VIEW_FROM = np.array([-1.0, 0.35, 0.45]) / np.linalg.norm([-1.0, 0.35, 0.45])


def record(placed: np.ndarray, faces: np.ndarray, red_v: np.ndarray, info: dict[str, Any]) -> dict[str, Any]:
    """The talus entry for <side>_fractures.json, in the fitted foot's frame (mm); the caller converts to glTF."""
    cfg = config()
    centre = placed[red_v].mean(0)
    return {
        "id": "right_talus", "side": "right", "bone": "talus", "kind": "ct", "source": "ct",
        "label": cfg["label"],
        "confidence": "clear on the CT",
        "part_of_bone": cfg["where"] + ": " + "; ".join(s["text"] for s in info["build"]["sites"]) + ".",
        "views_used": [cfg["scan"]],
        "ray_miss_mm": [],
        "uncertainty_mm": info["rms_mm"],
        "centre_mm": centre,
        "view_dir_mm": VIEW_FROM,
        "radius_mm": 8.0,  # the marker halo; the breaks themselves are red on the bone
        "zoom_distance_mm": ZOOM_MM,
        "note": "The talus as segmented from the CT, with its breaks in red; placed into the fitted foot.",
        "ct": info,
    }
