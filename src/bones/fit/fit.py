"""Fit the bone atlas to one side's X-rays.

1. Landmark placement: the atlas is scaled to the foot's size (from stage 3) and each bone is
   shifted (and, with 3+ landmarks, turned) toward the stage 3 landmark estimates. Bones without
   landmarks follow their neighbors.
2. Image refinement: bone shapes (first 5 modes), the cameras and the foot's pose in each shot are
   adjusted so simulated X-rays match the real ones. ``MODES`` lists what else may move. Size
   normally stays at the stage 3 value, because a bigger foot closer to the detector casts the same
   shadow as a smaller one further away; a free distance along each view's beam (``cam_depth``)
   takes up the magnification instead. Images are compared after high-pass filtering (bone edges),
   by normalized cross-correlation, inside the area the modeled bones cover, away from the skin
   outline and the upper leg (which the atlas lacks). Toes are left out: they curl differently in
   every shot.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

from bones.align import rigid
from bones.atlas.feet import BONES
from bones.fit.render import DEVICE, AtlasBone, axis_angle, grid_to_body, load_bones, render_view
from bones.fit.scene import LANDMARK_BONE, TOES, Side, View, load_side

FIT_BONES = tuple(b for b in BONES if b not in TOES)
LEG_LIMIT_MM = 45.0

# Prior standard deviations (relative to the landmark placement / stage 3 solution).
SIG_BONE_ROT = math.radians(4.0)
SIG_BONE_TRANS = 3.0
SIG_CAM_ROT = math.radians(1.5)
SIG_CAM_TRANS = 2.0
SIG_CAM_DEPTH = 60.0  # along the beam: sets the magnification, which the films don't record
SIG_FOOT_ROT = math.radians(4.0)
SIG_FOOT_TRANS = 2.0
SIG_LOG_SCALE = 0.03
DATA_WEIGHT = 60.0  # per view, on (1 - correlation)


# ----- 1. landmark placement --------------------------------------------------------------
def landmark_placement(side: Side, bones: dict[str, AtlasBone]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    s = side.scale
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    centers = {n: b.center.cpu().numpy() * s for n, b in bones.items()}
    for name in bones:
        ids = [k for k, b in LANDMARK_BONE.items() if b == name and k in side.landmarks and k in side.template]
        if not ids:
            continue
        src = np.array([side.template[k] * s for k in ids])
        dst = np.array([side.landmarks[k] for k in ids])
        c = centers[name]
        n = len(ids)
        rv = np.zeros(3)
        if n >= 3:
            a_, b_ = src - c, dst - c
            rv = Rotation.from_matrix(rigid(a_, b_)[0]).as_rotvec() * (n / (n + 3))
            r = Rotation.from_rotvec(rv).as_matrix()
            t = (b_.mean(0) - a_.mean(0) @ r.T) * (n / (n + 1))
        else:
            t = (dst - src).mean(0) * (n / (n + 1))
        out[name] = (rv, t)
    # Bones without landmarks follow their neighbors (inverse-distance weighting).
    known = list(out)
    for name in bones:
        if name in out:
            continue
        w = np.array([1.0 / (np.sum((centers[name] - centers[k]) ** 2) + 400.0) for k in known])
        t = np.sum([wi * out[k][1] for wi, k in zip(w, known)], axis=0) / w.sum()
        out[name] = (np.zeros(3), t)
    return out


# ----- 2. image refinement ------------------------------------------------------------------
def _gauss_kernel(sigma_px: float) -> torch.Tensor:
    r = max(1, int(math.ceil(3 * sigma_px)))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=DEVICE)
    k = torch.exp(-0.5 * (x / sigma_px) ** 2)
    return k / k.sum()


def blur(img: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    x = img[None, None]
    r = k.numel() // 2
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return x[0, 0]


def highpass(img: torch.Tensor, mask: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    m = mask.float()
    x = torch.where(mask, img, torch.zeros_like(img))
    low = blur(x * m, k) / blur(m, k).clamp_min(1e-3)
    return (img - low) * m


def ncc(a: torch.Tensor, b: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    ws = w.sum().clamp_min(1.0)
    am, bm = (a * w).sum() / ws, (b * w).sum() / ws
    da, db = a - am, b - bm
    return (w * da * db).sum() / torch.sqrt((w * da * da).sum() * (w * db * db).sum() + 1e-12)


@dataclass
class ViewTensors:
    view: View
    rays: torch.Tensor
    shape: tuple[int, int]
    image: torch.Tensor
    usable: torch.Tensor  # finite, in the anatomy, away from the skin outline
    toe_mask: torch.Tensor | None = None
    z_range: tuple[float, float] = (0.0, 0.0)


@dataclass
class FitState:
    side: Side
    bones: dict[str, AtlasBone]
    views: list[ViewTensors]
    params: dict[str, torch.Tensor]
    init: dict[str, torch.Tensor]


def load_state(side: str, root: Path = Path(".")) -> FitState:
    """One side of the films under ``root``, with the atlas placed on its landmarks and not yet fitted to the images."""
    return build_state(load_side(side, 2.0, root), load_bones(Path("data/atlas")))


def build_state(side: Side, bones: dict[str, AtlasBone]) -> FitState:
    place = landmark_placement(side, bones)
    p: dict[str, torch.Tensor] = {"log_scale": torch.tensor(math.log(side.scale), device=DEVICE)}
    for n in bones:
        p[f"rot:{n}"] = torch.tensor(place[n][0], dtype=torch.float32, device=DEVICE)
        p[f"trans:{n}"] = torch.tensor(place[n][1], dtype=torch.float32, device=DEVICE)
        if n in FIT_BONES:
            p[f"shape:{n}"] = torch.zeros(bones[n].modes.shape[0], device=DEVICE)
    vts = []
    for i, v in enumerate(side.views):
        p[f"cam_rot:{i}"] = torch.zeros(3, device=DEVICE)
        p[f"cam_trans:{i}"] = torch.zeros(3, device=DEVICE)
        p[f"cam_depth:{i}"] = torch.zeros(1, device=DEVICE)
        p[f"foot_rot:{i}"] = torch.tensor(v.phi, dtype=torch.float32, device=DEVICE)
        p[f"foot_trans:{i}"] = torch.tensor(v.tau, dtype=torch.float32, device=DEVICE)
        uu, vv = np.meshgrid(v.u, v.v)
        dirs = np.stack([(uu - v.principal[0]) / v.sid, (vv - v.principal[1]) / v.sid, np.ones_like(uu)], -1).reshape(
            -1, 3
        )
        img = torch.tensor(np.nan_to_num(v.image, nan=0.0), device=DEVICE)
        usable = torch.tensor(np.isfinite(v.image) & v.anatomy & ~v.skin_band, device=DEVICE)
        vts.append(ViewTensors(v, torch.tensor(dirs, dtype=torch.float32, device=DEVICE), v.image.shape, img, usable))
    init = {k: t.detach().clone() for k, t in p.items()}
    for t in p.values():
        t.requires_grad_(True)
    st = FitState(side, bones, vts, p, init)
    for i, vt in enumerate(st.views):
        vt.z_range = _z_range(st, i)
    return st


def view_pose(st: FitState, i: int) -> tuple[torch.Tensor, ...]:
    v = st.views[i].view
    p = st.params
    r0 = torch.tensor(v.r_cam_leg, dtype=torch.float32, device=DEVICE)
    t0 = torch.tensor(v.t_cam, dtype=torch.float32, device=DEVICE)
    r_cam = axis_angle(p[f"cam_rot:{i}"]) @ r0
    t_cam = axis_angle(p[f"cam_rot:{i}"]) @ t0 + p[f"cam_trans:{i}"] + F.pad(p[f"cam_depth:{i}"], (2, 0))
    r_phi = axis_angle(p[f"foot_rot:{i}"])
    a = torch.tensor(st.side.ankle_center, dtype=torch.float32, device=DEVICE)
    return r_cam, t_cam, r_phi, a, p[f"foot_trans:{i}"]


def _z_range(st: FitState, i: int) -> tuple[float, float]:
    with torch.no_grad():
        r_cam, t_cam, r_phi, a, tau = view_pose(st, i)
        s = torch.exp(st.params["log_scale"])
        zs = []
        for n, b in st.bones.items():
            c = b.corners * s
            if not b.is_leg:
                c = (c - a) @ r_phi.T + a + tau
            zs.append((c @ r_cam.T + t_cam)[:, 2])
        z = torch.cat(zs)
        return float(z.min()) - 10.0, float(z.max()) + 10.0


def render(
    st: FitState, i: int, names: tuple[str, ...], edge_mm: float, dz: float
) -> tuple[torch.Tensor, torch.Tensor]:
    r_cam, t_cam, r_phi, a, tau = view_pose(st, i)
    p = st.params
    vt = st.views[i]
    sub = {n: st.bones[n] for n in names}
    img, upper = render_view(
        vt.rays,
        vt.z_range,
        dz,
        r_cam,
        t_cam,
        r_phi,
        a,
        tau,
        sub,
        torch.exp(p["log_scale"]),
        {n: axis_angle(p[f"rot:{n}"]) for n in names},
        {n: p[f"trans:{n}"] for n in names},
        {n: p[f"shape:{n}"] for n in names if f"shape:{n}" in p},
        edge_mm,
        LEG_LIMIT_MM,
    )
    return img.reshape(vt.shape), upper.reshape(vt.shape)


def roi_mask(st: FitState, i: int, rendered: torch.Tensor, upper: torch.Tensor, reach_mm: float = 6.0) -> torch.Tensor:
    vt = st.views[i]
    if vt.toe_mask is None:
        with torch.no_grad():
            toes, _ = render(st, i, TOES, 0.5, 2.0)
            k = _gauss_kernel(4.0 / vt.view.pixel_mm)
            vt.toe_mask = blur((toes > 1e-3).float(), k) > 0.05
    near_bone = blur((rendered.detach() > 1e-3).float(), _gauss_kernel(reach_mm / vt.view.pixel_mm)) > 0.02
    return vt.usable & near_bone & ~upper & ~vt.toe_mask


@dataclass
class Scale:
    """One step of the coarse-to-fine schedule."""

    hp_mm: float  # high-pass: remove structure wider than this
    smooth_mm: float  # then blur both images by this much
    reach_mm: float  # compare within this distance of the simulated bones
    edge_mm: float  # softness of the simulated bone surfaces
    dz: float  # ray step
    lr: float  # step-size multiplier


SCHEDULE = [
    Scale(12.0, 3.0, 15.0, 1.0, 1.5, 1.0),
    Scale(7.0, 2.0, 10.0, 0.7, 1.0, 0.5),
    Scale(5.0, 1.0, 7.0, 0.5, 0.75, 0.25),
]
FINE = SCHEDULE[-1]


def view_score(st: FitState, i: int, sc: Scale = FINE) -> tuple[torch.Tensor, dict]:
    vt = st.views[i]
    rendered, upper = render(st, i, FIT_BONES, sc.edge_mm, sc.dz)
    roi = roi_mask(st, i, rendered, upper, sc.reach_mm)
    k = _gauss_kernel(sc.hp_mm / vt.view.pixel_mm)
    valid = vt.usable
    hp_obs = highpass(vt.image, valid, k)
    hp_ren = highpass(rendered, valid, k)
    if sc.smooth_mm > 0:
        ks = _gauss_kernel(sc.smooth_mm / vt.view.pixel_mm)
        hp_obs, hp_ren = blur(hp_obs, ks), blur(hp_ren, ks)
    c = ncc(hp_obs, hp_ren, roi.float())
    return c, {"rendered": rendered.detach(), "roi": roi, "hp_obs": hp_obs.detach(), "hp_ren": hp_ren.detach()}


def prior_loss(st: FitState) -> torch.Tensor:
    p, p0 = st.params, st.init
    terms = [((p["log_scale"] - p0["log_scale"]) / SIG_LOG_SCALE) ** 2]
    for n in st.bones:
        terms.append((((p[f"rot:{n}"] - p0[f"rot:{n}"]) / SIG_BONE_ROT) ** 2).sum())
        terms.append((((p[f"trans:{n}"] - p0[f"trans:{n}"]) / SIG_BONE_TRANS) ** 2).sum())
        if f"shape:{n}" in p:
            terms.append((p[f"shape:{n}"] ** 2).sum())  # coefficients are in standard deviations
    for i in range(len(st.views)):
        terms.append(((p[f"cam_rot:{i}"] / SIG_CAM_ROT) ** 2).sum())
        terms.append(((p[f"cam_trans:{i}"] / SIG_CAM_TRANS) ** 2).sum())
        terms.append(((p[f"cam_depth:{i}"] / SIG_CAM_DEPTH) ** 2).sum())
        terms.append((((p[f"foot_rot:{i}"] - p0[f"foot_rot:{i}"]) / SIG_FOOT_ROT) ** 2).sum())
        terms.append((((p[f"foot_trans:{i}"] - p0[f"foot_trans:{i}"]) / SIG_FOOT_TRANS) ** 2).sum())
    return 0.5 * torch.stack(terms).sum()


def optimize(st: FitState, iters: int, sc: Scale, views: list[int] | None = None, log=print, train=None) -> None:
    """Adam on the selected parameters (``train(name) -> bool``; default all) against ``views``."""
    views = list(range(len(st.views))) if views is None else views
    train = train or (lambda k: True)
    groups = [
        {"params": [st.params["log_scale"]], "lr": 0.002 * sc.lr},
        {
            "params": [
                t
                for k, t in st.params.items()
                if k.startswith("rot:") or k.startswith("cam_rot:") or k.startswith("foot_rot:")
            ],
            "lr": 0.004 * sc.lr,
        },
        {
            "params": [
                t
                for k, t in st.params.items()
                if k.startswith("trans:") or k.startswith("cam_trans:") or k.startswith("foot_trans:")
            ],
            "lr": 0.15 * sc.lr,
        },
        {"params": [t for k, t in st.params.items() if k.startswith("shape:")], "lr": 0.05 * sc.lr},
        {"params": [t for k, t in st.params.items() if k.startswith("cam_depth:")], "lr": 2.0 * sc.lr},
    ]
    keep = {id(t) for k, t in st.params.items() if train(k)}
    groups = [dict(gr, params=[t for t in gr["params"] if id(t) in keep]) for gr in groups]
    groups = [gr for gr in groups if gr["params"]]
    opt = torch.optim.Adam(groups)
    t0 = time.time()
    for it in range(iters):
        opt.zero_grad()
        scores = []
        for i in views:
            st.views[i].z_range = _z_range(st, i)  # the bones move along the beam as cam_depth changes
            c, _ = view_score(st, i, sc)
            (DATA_WEIGHT * (1 - c)).backward()
            scores.append(float(c.detach()))
        pl = prior_loss(st)
        pl.backward()
        opt.step()
        if it % 10 == 0 or it == iters - 1:
            log(
                f"    iter {it:3d}  mean correlation {np.mean(scores):.4f}  prior {float(pl.detach()):.2f}  ({time.time() - t0:.0f}s)"
            )


def scores(st: FitState, sc: Scale = FINE, views: list[int] | None = None) -> list[float]:
    views = list(range(len(st.views))) if views is None else views
    with torch.no_grad():
        return [float(view_score(st, i, sc)[0]) for i in views]


def overlay_png(st: FitState, i: int, path: Path, sc: Scale = FINE) -> None:
    """Real (left), simulated (middle) and both (right: red real, green simulated) bone edges."""
    with torch.no_grad():
        _, info = view_score(st, i, sc)

    def norm(x: torch.Tensor, m: torch.Tensor) -> np.ndarray:
        a, mm = x.cpu().numpy(), m.cpu().numpy()
        lo, hi = np.percentile(a[mm], [2, 98]) if mm.any() else (a.min(), a.max())
        return (np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)

    obs, ren = norm(info["hp_obs"], info["roi"]), norm(info["hp_ren"], info["roi"])
    roi = info["roi"].cpu().numpy()
    mix = np.dstack([obs, ren, np.minimum(obs, ren) // 2])
    mix[~roi] = (mix[~roi] * 0.3).astype(np.uint8)
    im = np.hstack([np.dstack([obs] * 3), np.dstack([ren] * 3), mix])
    Image.fromarray(im).resize((im.shape[1] * 2, im.shape[0] * 2), Image.Resampling.NEAREST).save(path)


def view_params(i: int) -> set[str]:
    return {f"cam_rot:{i}", f"cam_trans:{i}", f"cam_depth:{i}", f"foot_rot:{i}", f"foot_trans:{i}"}


MODES = {
    # Everything but overall size: bone shapes, each bone's position, cameras, foot pose per shot.
    "full": lambda k: k != "log_scale",
    # Bones stay where the landmarks put them; only shape modes and the per-shot camera
    # (including its distance) and foot pose are refined.
    "conservative": lambda k: k != "log_scale" and not (k.startswith("rot:") or k.startswith("trans:")),
    # For comparison: size is refined too, and drifts with magnification.
    "conservative-free-size": lambda k: not (k.startswith("rot:") or k.startswith("trans:")),
}


def fit_side(
    st: FitState, mode: str, iters: tuple[int, ...] = (40, 40, 40), views: list[int] | None = None, log=print
) -> None:
    """Run the coarse-to-fine schedule on what ``MODES[mode]`` lets move."""
    for sc, n in zip(SCHEDULE, iters):
        log(f"  scale: high-pass {sc.hp_mm:g} mm, smooth {sc.smooth_mm:g} mm, {n} iterations")
        optimize(st, n, sc, views=views, log=log, train=MODES[mode])


def register_view(st: FitState, i: int, iters: tuple[int, ...] = (25, 25, 25), log=lambda s: None) -> float:
    """Re-align one view's camera and foot pose with the bones frozen; return its correlation."""
    names = view_params(i)
    for sc, n in zip(SCHEDULE, iters):
        optimize(st, n, sc, views=[i], log=log, train=lambda k: k in names)
    return scores(st, FINE, [i])[0]


def bone_meshes(st: FitState, step: int = 2) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Fitted bone surfaces in the body frame (mm; left sides still mirrored as right feet)."""
    out = {}
    with torch.no_grad():
        s = torch.exp(st.params["log_scale"])
        for n, b in st.bones.items():
            sdf = b.sdf(st.params.get(f"shape:{n}")).cpu().numpy()
            verts, faces, _, _ = marching_cubes(sdf, 0.0, spacing=(b.spacing,) * 3, step_size=step)
            q = torch.tensor(verts, dtype=torch.float32, device=DEVICE) + b.origin
            body = grid_to_body(q, b, s, axis_angle(st.params[f"rot:{n}"]), st.params[f"trans:{n}"])
            out[n] = (body.cpu().numpy(), faces)
    return out
