"""Simulated X-rays from a CT volume (cone beam ray casting, PyTorch).

For every detector pixel a ray runs from the X-ray source to the pixel. The CT is sampled along
the part of the ray inside the volume, each sample's Hounsfield value is turned into an
attenuation coefficient, and the sum times the step length is the pixel's attenuation in nepers
(0 = open air), the same unit as the stage 1 ``attn.tif`` images.

Camera convention as in ``bones.stage3.geometry``: origin at the source, z toward the detector,
x and y along image columns and rows, detector point (mm) = sid * X[:2] / X[2] + c. Pixel (0, 0)
is the centre of the top-left pixel.

The scans stop about 60 mm above the ankle, where real films show much more leg. A volume can
therefore be continued past one face: points beyond it read the face's slice, slid along a
given direction (the shin bone's axis), which gives a straight leg. Its soft tissue can widen
as it goes, at a rate measured from the scan (``bones.synth.pose.Widening``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from bones.synth.pose import Widening, slide_back, stretch


@dataclass
class Volume:
    dens: torch.Tensor  # (X, Y, Z) Hounsfield units + 1000, so 0 = air
    vox_from_world: np.ndarray  # 4x4: voxel index = M @ world mm
    extend_axis: int | None = None  # voxel axis the leg leaves the volume along
    extend_dir: np.ndarray | None = None  # leg direction in voxel units, pointing out of the volume
    extend_widen: Widening | None = None  # how the continued leg's soft tissue widens (None: constant cross-section)

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.dens.shape)  # type: ignore[return-value]


def hu_to_mu(dens: torch.Tensor, mu_water: float, bone_gain: float) -> torch.Tensor:
    """Attenuation per mm. Below water: scaled by density. Above: water plus a bone part.

    ``bone_gain`` > 1 makes bone stand out more than its CT number says, as it does at the lower
    beam energies of a foot X-ray (CT is taken at about twice the energy).
    """
    hu = dens - 1000.0
    return mu_water * torch.where(hu > 0, 1.0 + bone_gain * hu / 1000.0, dens.clamp(min=0) / 1000.0)


def render(
    vol: Volume,
    vox_from_cam: np.ndarray,  # 4x4: voxel index = M @ camera mm
    sid: float,
    principal_mm: np.ndarray,
    shape: tuple[int, int],  # rows, cols
    pixel_mm: float,
    mu_water: float = 0.025,
    bone_gain: float = 1.5,
    extend_mm: float = 250.0,
    n_samples: int = 384,
    chunk: int = 32768,
) -> torch.Tensor:
    """Attenuation image (rows, cols) in nepers."""
    dev = vol.dens.device
    rows, cols = shape
    v, u = torch.meshgrid(torch.arange(rows, device=dev), torch.arange(cols, device=dev), indexing="ij")
    c = torch.as_tensor(np.asarray(principal_mm), dtype=torch.float32, device=dev)
    dirs = torch.stack([(u * pixel_mm - c[0]) / sid, (v * pixel_mm - c[1]) / sid, torch.ones_like(u, dtype=torch.float32)], -1)
    dirs = dirs.reshape(-1, 3).float()
    M = torch.as_tensor(vox_from_cam, dtype=torch.float32, device=dev)
    origin = M[:3, 3]  # the source, in voxel index
    n = torch.tensor(vol.shape, dtype=torch.float32, device=dev)
    lo, hi = torch.zeros(3, device=dev), n - 1

    k, t, widen = vol.extend_axis, None, None
    if k is not None and extend_mm > 0:
        t = torch.as_tensor(vol.extend_dir, dtype=torch.float32, device=dev)
        t = t / t[k].abs()  # one voxel along the axis per unit
        high = bool(t[k] > 0)  # the leg leaves through the last slice (else the first)
        mm_per_unit = float(np.linalg.norm(np.linalg.inv(vox_from_cam)[:3, :3] @ t.cpu().numpy()))
        ext = extend_mm / mm_per_unit
        lo, hi = lo.clone(), hi.clone()
        if high:
            hi[k] += ext
        else:
            lo[k] -= ext
        widen = vol.extend_widen
        widest = max(1.0, float(stretch(ext, widen))) if widen is not None else 1.0
        for i in range(3):  # the continued part widens and leans with the leg direction
            if i != k:
                if widen is not None:  # nothing ends up farther from the centre than this
                    ci = float(widen.centre[i])
                    lo[i], hi[i] = ci + (lo[i] - ci) * widest, ci + (hi[i] - ci) * widest
                lo[i] += min(0.0, float(t[i]) * ext)
                hi[i] += max(0.0, float(t[i]) * ext)

    out = torch.zeros(dirs.shape[0], device=dev)
    frac = (torch.arange(n_samples, device=dev) + 0.5) / n_samples
    for s in range(0, dirs.shape[0], chunk):
        d_cam = dirs[s : s + chunk]
        d = d_cam @ M[:3, :3].T  # voxel index per unit of camera z
        d = torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
        t0, t1 = (lo - origin) / d, (hi - origin) / d
        near = torch.minimum(t0, t1).amax(1).clamp(min=0)
        far = torch.maximum(t0, t1).amin(1)
        hit = far > near
        if not hit.any():
            continue
        near, far, d, d_cam = near[hit], far[hit], d[hit], d_cam[hit]
        z = near[:, None] + frac[None, :] * (far - near)[:, None]
        idx = origin + z[..., None] * d[:, None, :]
        if t is not None:
            idx = slide_back(idx, n, k, t, widen)  # onto the face slice
        grid = (2 * idx / (n - 1) - 1).flip(-1)[None, :, :, None, :]
        dens = F.grid_sample(vol.dens[None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        mu = hu_to_mu(dens.reshape(idx.shape[0], n_samples), mu_water, bone_gain)
        step = (far - near) / n_samples * torch.linalg.norm(d_cam, dim=1)
        ray = mu.sum(1) * step
        sel = torch.arange(s, s + hit.shape[0], device=dev)[hit]
        out[sel] = ray
    return out.reshape(rows, cols)
