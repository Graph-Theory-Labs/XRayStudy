"""Bend a CT foot at the ankle, so simulated films aren't stuck in the cadaver's pointed posture.

The leg (tibia, fibula) stays put and the foot turns about the line through the two ankle-bone
tips, which is close to the real ankle joint's axis. Every voxel has a weight: 0 on the leg
bones, 1 on the foot bones, and in the soft tissue between a value set by which bones are
nearer. A voxel turns by its weight times the angle, so bones move rigidly and the tissue
around the joint stretches or bunches smoothly.

The posed volume is resampled once per film (GPU, a fraction of a second). Where the front of
the ankle folds as the foot comes up, foot tissue wins; real skin creases there instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi


def flexion_deg(r_leg: np.ndarray, r_foot: np.ndarray) -> float:
    """How far the toes are raised relative to the leg: 0 = ankle at 90 degrees, negative = pointed."""
    y = r_leg @ r_foot[1]  # the foot's forward axis, in leg coordinates
    return float(np.degrees(np.arctan2(y[2], y[1])))


def blend_weights(leg_bone: np.ndarray, foot_bone: np.ndarray, zooms: np.ndarray) -> np.ndarray:
    d_leg = ndi.distance_transform_edt(~leg_bone, sampling=zooms)
    d_foot = ndi.distance_transform_edt(~foot_bone, sampling=zooms)
    ratio = d_leg / (d_leg + d_foot + 1e-6)
    return np.clip((ratio - 0.25) / 0.5, 0, 1).astype(np.float32)  # bones and their surroundings stay rigid


def _rotate(v: torch.Tensor, k: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues: each row of v turned about unit axis k by its own angle."""
    c, s = torch.cos(angle)[:, None], torch.sin(angle)[:, None]
    return v * c + torch.linalg.cross(k.expand_as(v), v) * s + k * (v @ k)[:, None] * (1 - c)


@dataclass
class Widening:
    """How the continued leg widens: soft tissue outside an ellipse around the shin bones is stretched outward."""

    center: np.ndarray  # voxel index on the face the leg leaves through: the middle of the shin bones there
    metric: (
        np.ndarray
    )  # 3x3: offset @ metric @ offset = 1 on the ellipse; inside it, where the bones are, nothing changes
    growth: float  # stretch added per voxel traveled past the face, at the face
    settle: float  # voxels past the face over which the stretching levels off


def stretch(over, widen: Widening):
    """How far the tissue outside the ellipse is stretched, ``over`` voxels past the face (1 = not at all)."""
    exp = torch.exp if isinstance(over, torch.Tensor) else np.exp
    return 1.0 + widen.growth * widen.settle * (1.0 - exp(-over / widen.settle))


def slide_back(
    idx: torch.Tensor,
    shape: torch.Tensor,
    axis: int | None,
    direction: torch.Tensor | None,
    widen: Widening | None = None,
) -> torch.Tensor:
    """Points past the face the leg leaves through read that face's slice, slid along the leg.

    With ``widen``, a point outside the ellipse reads from nearer the ellipse, along the line
    from its center, so the tissue there appears stretched outward.
    """
    if axis is None or direction is None:
        return idx
    t = direction / direction[axis].abs()
    over = ((idx[..., axis] - (shape[axis] - 1)) if t[axis] > 0 else -idx[..., axis]).clamp(min=0)
    idx = idx - over[..., None] * t
    if widen is not None and widen.growth != 0.0:
        c = torch.as_tensor(np.asarray(widen.center), dtype=idx.dtype, device=idx.device)
        m = torch.as_tensor(np.asarray(widen.metric), dtype=idx.dtype, device=idx.device)
        off = idx - c
        off[..., axis] = 0.0
        r = ((off @ m) * off).sum(-1).clamp(min=1e-12).sqrt()  # 1 on the ellipse
        r_src = torch.where(r > 1, 1 + (r - 1) / stretch(over, widen), r)
        idx = idx + off * (r_src / r - 1.0)[..., None]
    return idx


def _sample(vol: torch.Tensor, idx: torch.Tensor, padding: str) -> torch.Tensor:
    n = torch.tensor(vol.shape, dtype=torch.float32, device=vol.device) - 1
    grid = (2 * idx / n - 1).flip(-1)[None, :, None, None, :]
    return F.grid_sample(vol[None, None], grid, mode="bilinear", padding_mode=padding, align_corners=True).reshape(-1)


def warp(
    dens: torch.Tensor,  # (X, Y, Z)
    weight: torch.Tensor,  # (X, Y, Z), 0 = leg .. 1 = foot
    world_from_vox: np.ndarray,
    center: np.ndarray,  # a point on the joint axis, world mm
    axis: np.ndarray,  # unit joint axis, world
    angle_rad: float,
    extend_axis: int | None = None,
    extend_dir: np.ndarray | None = None,
    extend_widen: Widening | None = None,
    margin: int = 6,
    chunk: int = 4_000_000,
) -> tuple[torch.Tensor, np.ndarray]:
    """The volume with the foot turned by ``angle_rad``, on a grid grown to hold it, and its new voxel -> world matrix."""
    dev = dens.device
    f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
    A, Ainv = f32(world_from_vox), f32(np.linalg.inv(world_from_vox))
    c, k = f32(center), f32(axis)
    t = f32(extend_dir) if extend_dir is not None else None
    n = torch.tensor(dens.shape, device=dev)

    # Where does the foot end up? Grow the grid to hold it.
    src = ((dens > 0) & (weight > 0.3)).nonzero()[::7]
    moved = c + _rotate(
        src.float() @ A[:3, :3].T + A[:3, 3] - c, k, angle_rad * weight[src[:, 0], src[:, 1], src[:, 2]]
    )
    moved = moved @ Ainv[:3, :3].T + Ainv[:3, 3]
    if len(src):
        pad_lo = (-(moved.amin(0).floor() - margin)).clamp(min=0).long()
        pad_hi = (moved.amax(0).ceil() + margin - (n - 1)).clamp(min=0).long()
    else:
        pad_lo = pad_hi = torch.zeros(3, dtype=torch.long, device=dev)
    shape = n + pad_lo + pad_hi
    shift = np.eye(4)
    shift[:3, 3] = -pad_lo.cpu().numpy()
    new_world_from_vox = world_from_vox @ shift
    B = f32(new_world_from_vox)

    def src_index(p_world: torch.Tensor) -> torch.Tensor:
        return slide_back(p_world @ Ainv[:3, :3].T + Ainv[:3, 3], n.float(), extend_axis, t, extend_widen)

    out = torch.zeros(int(shape.prod()), device=dev)
    sx, sy, sz = (int(s) for s in shape)
    for start in range(0, out.shape[0], chunk):
        flat = torch.arange(start, min(start + chunk, out.shape[0]), device=dev)
        ijk = torch.stack([flat // (sy * sz), (flat // sz) % sy, flat % sz], 1).float()
        x = ijk @ B[:3, :3].T + B[:3, 3]
        v = x - c
        # Start from whichever rigid answer is self-consistent, then settle the in-between tissue.
        as_foot = _sample(weight, src_index(c + _rotate(v, k, torch.full_like(v[:, 0], -angle_rad))), "border")
        as_leg = _sample(weight, src_index(x), "border")
        one, zero = torch.ones_like(as_foot), torch.zeros_like(as_foot)
        wgt = torch.where(as_foot > 0.5, one, torch.where(as_leg < 0.5, zero, 0.5 * one))
        wgt = torch.where(as_leg < 0.05, zero, wgt)  # bone beats soft tissue where the two would overlap
        wgt = torch.where(as_foot > 0.95, one, wgt)
        for _ in range(8):  # damped, so tissue pulled both ways settles instead of flipping
            p = c + _rotate(v, k, -angle_rad * wgt)
            wgt = 0.5 * (wgt + _sample(weight, src_index(p), "border"))
        p = c + _rotate(v, k, -angle_rad * wgt)
        out[flat] = _sample(dens, src_index(p), "zeros")
    return out.reshape(sx, sy, sz), new_world_from_vox
