"""Differentiable X-ray simulator for the atlas bones (PyTorch, GPU).

Each bone is a signed distance field (mean shape + shape modes) and a density map in Hounsfield
units, on its own grid. For every detector pixel a ray is traced from the X-ray source; points
along it are mapped into each bone's grid, where the bone's extra attenuation over soft tissue
(proportional to its Hounsfield value, inside a softened surface) is summed. Soft tissue is not
modeled: the fit compares high-pass filtered images, where bone edges dominate.

Pose chain for a point P in camera coordinates:
    leg      = R_cam^T (P - t_cam)
    foot     = R_phi^T (leg - a - tau) + a                 (foot bones only)
    personal = scaled, corrected atlas placement:  body = R_b (s (A q + b) - c) + c + t_b
so the bone grid coordinate is  q = A^T ((R_b^T (body - c - t_b) + c) / s - b).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bones.atlas.feet import BONES, LEG_BONES

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MU_WATER_PER_MM = 0.02  # effective, ~60 keV; the fit's image comparison ignores overall gain, so it needn't be exact
N_MODES = 5


def axis_angle(v: torch.Tensor) -> torch.Tensor:
    """Rotation matrix from a rotation vector (Rodrigues), differentiable at zero."""
    theta = torch.sqrt((v * v).sum() + 1e-12)
    k = v / theta
    K = torch.zeros(3, 3, dtype=v.dtype, device=v.device)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    I = torch.eye(3, dtype=v.dtype, device=v.device)
    return I + torch.sin(theta) * K + (1 - torch.cos(theta)) * (K @ K)


@dataclass
class AtlasBone:
    name: str
    is_leg: bool
    sdf_mean: torch.Tensor  # (X, Y, Z)
    modes: torch.Tensor  # (K, X, Y, Z), unit-norm
    mode_std: torch.Tensor  # (K,)
    hu: torch.Tensor  # (1, 1, X, Y, Z)
    origin: torch.Tensor  # (3,)
    spacing: float
    shape: tuple[int, int, int]
    A: torch.Tensor  # mean placement: body = A q + b
    b: torch.Tensor
    center: torch.Tensor  # bone center in body coordinates (mean placement)
    corners: torch.Tensor  # (8, 3) grid corners in body coordinates (mean placement)

    def sdf(self, coeffs: torch.Tensor | None) -> torch.Tensor:
        """Signed distance grid for these mode coefficients (standard deviations).

        The atlas modes carry size as well as shape, and the films can't tell a bigger bone from
        a closer one, so the surface is moved in or out by one constant distance until the bone
        encloses the mean shape's volume again. Size then comes only from the overall scale.
        """
        s = self.sdf_mean
        if coeffs is None:
            return s
        k = coeffs.shape[0]
        s = s + torch.tensordot(coeffs * self.mode_std[:k], self.modes[:k], dims=1)
        target = _soft_volume(self.sdf_mean, self.spacing)
        for _ in range(3):  # Newton: volume changes by (surface area x shift)
            inside = torch.sigmoid(-s / self.spacing)
            area = (inside * (1 - inside)).sum().clamp_min(1.0)  # in cells: d(volume) / d(shift / spacing)
            s = s + (inside.sum() - target) / area * self.spacing
        return s


def _soft_volume(sdf: torch.Tensor, spacing: float) -> torch.Tensor:
    """Number of grid cells inside the surface, with a one-cell soft edge."""
    return torch.sigmoid(-sdf / spacing).sum()


def load_bones(
    atlas: Path, device: str = DEVICE, n_modes: int = N_MODES, names: tuple[str, ...] = tuple(BONES)
) -> dict[str, AtlasBone]:
    out = {}
    for name in names:
        z = np.load(atlas / "bones" / f"{name}.npz")
        shape = tuple(int(s) for s in z["grid_shape"])
        hu = z["mean_hu"].astype(np.float32)
        hu = np.where(np.isfinite(hu), hu, 300.0)  # rare unseen cells inside the mean surface
        origin = z["grid_origin"].astype(np.float32)
        spacing = float(z["grid_spacing"])
        A, b = z["pose_rotation"].astype(np.float32), z["pose_translation"].astype(np.float32)
        sdf = z["mean_sdf"].astype(np.float32)
        inside = np.argwhere(sdf < 0)
        center = A @ (origin + inside.mean(0) * spacing) + b
        ext = (np.array(shape) - 1) * spacing
        corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], np.float32) * ext + origin
        t = lambda a: torch.as_tensor(a, device=device)
        out[name] = AtlasBone(
            name=name,
            is_leg=name in LEG_BONES,
            sdf_mean=t(sdf),
            modes=t(z["modes"][:n_modes].astype(np.float32)),
            mode_std=t(z["mode_std"][:n_modes].astype(np.float32)),
            hu=t(hu)[None, None],
            origin=t(origin),
            spacing=spacing,
            shape=shape,
            A=t(A),
            b=t(b),
            center=t(center.astype(np.float32)),
            corners=t((corners @ A.T + b).astype(np.float32)),
        )
    return out


def grid_norm(q: torch.Tensor, bone: AtlasBone) -> torch.Tensor:
    """Grid coordinates (mm) -> grid_sample's normalized (z, y, x) order for an (X, Y, Z) volume."""
    idx = (q - bone.origin) / bone.spacing
    n = torch.tensor(bone.shape, device=q.device, dtype=q.dtype) - 1
    norm = 2 * idx / n - 1
    return norm.flip(-1)


def bone_to_grid(
    points_body: torch.Tensor, bone: AtlasBone, scale: torch.Tensor, r_b: torch.Tensor, t_b: torch.Tensor
) -> torch.Tensor:
    """Inverse of body = R_b (s (A q + b) - s c) + s c + t_b: the bone turns about its own scaled center."""
    c = bone.center * scale
    local = (points_body - c - t_b) @ r_b + c  # R_b^T (x - c - t) + c
    return ((local / scale) - bone.b) @ bone.A  # A^T (. / s - b)


def grid_to_body(
    q: torch.Tensor, bone: AtlasBone, scale: torch.Tensor, r_b: torch.Tensor, t_b: torch.Tensor
) -> torch.Tensor:
    c = bone.center * scale
    x = (q @ bone.A.T + bone.b) * scale
    return (x - c) @ r_b.T + c + t_b


def render_view(
    rays_dir: torch.Tensor,  # (R, 3) camera-frame directions with z = 1
    z_range: tuple[float, float],
    dz: float,
    r_cam: torch.Tensor,
    t_cam: torch.Tensor,
    r_phi: torch.Tensor,
    a: torch.Tensor,
    tau: torch.Tensor,
    bones: dict[str, AtlasBone],
    scale: torch.Tensor,
    bone_rot: dict[str, torch.Tensor],
    bone_trans: dict[str, torch.Tensor],
    coeffs: dict[str, torch.Tensor],
    edge_mm: float,
    leg_limit_mm: float,
    chunk: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bone attenuation per ray (nepers) and a mask of rays crossing the leg above ``leg_limit_mm``."""
    device = rays_dir.device
    R = rays_dir.shape[0]
    zs = torch.arange(z_range[0] + dz / 2, z_range[1], dz, device=device)
    seg = torch.linalg.norm(rays_dir, dim=1) * dz  # path length per step, per ray
    total = torch.zeros(R, device=device)
    upper = torch.zeros(R, dtype=torch.bool, device=device)
    sdfs = {n: bones[n].sdf(coeffs.get(n)) for n in bones}
    for start in range(0, R, chunk):
        d = rays_dir[start : start + chunk]
        P = d[:, None, :] * zs[None, :, None]  # (r, s, 3) camera frame
        leg = (P.reshape(-1, 3) - t_cam) @ r_cam  # R^T (P - t)
        foot = (leg - a - tau) @ r_phi + a
        acc = torch.zeros(d.shape[0] * zs.shape[0], device=device)
        for name, bone in bones.items():
            body = leg if bone.is_leg else foot
            # Find the points inside this bone's grid without tracking gradients, then map just
            # those (keeps memory down: most points miss most bones).
            with torch.no_grad():
                q_all = bone_to_grid(body, bone, scale, bone_rot[name], bone_trans[name])
                lo = bone.origin
                hi = bone.origin + (torch.tensor(bone.shape, device=device) - 1) * bone.spacing
                inside = ((q_all > lo) & (q_all < hi)).all(dim=1)
                if bone.is_leg:
                    inside = inside & ~(body[:, 2] > leg_limit_mm)
                sel = inside.nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            q = bone_to_grid(body[sel], bone, scale, bone_rot[name], bone_trans[name])
            grid = grid_norm(q, bone)[None, :, None, None, :]
            sd = F.grid_sample(sdfs[name][None, None], grid, align_corners=True, padding_mode="border").reshape(-1)
            hu = F.grid_sample(bone.hu, grid, align_corners=True, padding_mode="border").reshape(-1)
            occ = torch.sigmoid(-sd * scale / edge_mm)
            mu = MU_WATER_PER_MM * torch.relu(hu) / 1000.0 * occ
            acc = acc.index_add(0, sel, mu)
        per_ray = acc.reshape(d.shape[0], zs.shape[0]).sum(1) * seg[start : start + chunk]
        total = total.index_copy(0, torch.arange(start, start + d.shape[0], device=device), per_ray)
        # Rays through the leg above the modeled part (where the real tibia/fibula continue).
        legz = leg.reshape(d.shape[0], zs.shape[0], 3)
        near_axis = (legz[..., 2] > leg_limit_mm) & (legz[..., 0].abs() < 45) & (legz[..., 1].abs() < 40)
        upper[start : start + d.shape[0]] = near_axis.any(1)
    return total, upper
