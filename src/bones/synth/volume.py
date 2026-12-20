"""One foot cut out of a CT scan, ready for simulated X-rays.

Each scan holds both feet plus the table, sheets and supports. A simulated film needs one foot
with its own soft tissue and nothing else, so everything is set to air except tissue that is
(a) nearer to this foot's bones than to the other foot's, (b) within reach of them, and
(c) joined to them once thin sheets and shells are removed. The cradle the legs lie in is as
dense as bone and presses flat against the skin, so it is found and removed first.

Left feet are mirrored, as everywhere else in the project, so every foot is a right foot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from bones.atlas import feet
from bones.synth.pose import Widening, blend_weights

TISSUE_HU = -500.0  # above this is skin, fat, muscle or bone
REACH_MM = 60.0  # soft tissue farther than this from the foot's bones isn't the foot
OPEN_MM = 3.5  # anything thinner than twice this is cut away from the foot
SUPPORT_HU = 250.0  # the scanner's cradle is about 400; skin, fat and muscle stay below 150
MARGIN_VOX = 3
SEAM_MM = (
    12.0  # the top of the scan fades into its own average over this length, so the continued leg starts without a seam
)
TAPER_MM = 20.0  # the leg's widening is measured over this much of the top of the scan
SETTLE_MM = 100.0  # ... and levels off over this length of continued leg
MAX_STRETCH = 2.0  # most the continued leg's outer soft tissue is ever stretched
# Left out by default: 025 is a dried specimen with almost no soft tissue (median -576 HU beside the bones).
EXCLUDED_CASES = ("025",)


@dataclass
class FootVolume:
    foot: feet.Foot  # frames (bone surfaces included)
    landmarks: dict[str, Any]  # as bones.atlas.feet.landmarks
    dens: np.ndarray  # float32 crop, Hounsfield units + 1000 (0 = air)
    blend: np.ndarray  # float32 crop: 0 = moves with the leg .. 1 = moves with the foot
    world_from_vox: np.ndarray  # 4x4, crop voxel index -> world mm (mirrored for left feet)
    extend_axis: int
    extend_dir: np.ndarray  # shin direction in voxel units, pointing out of the volume
    extend_widen: Widening | None = None  # how the continued leg's soft tissue widens

    @property
    def key(self) -> str:
        return self.foot.key

    def body_frame(self, body: str) -> tuple[np.ndarray, np.ndarray]:
        """Origin and rotation (rows = axes in world) of the "leg" or "foot" frame."""
        return (self.foot.origin_leg, self.foot.r_leg) if body == "leg" else (self.foot.origin_foot, self.foot.r_foot)

    def to_world(self, p: np.ndarray, body: str) -> np.ndarray:
        o, r = self.body_frame(body)
        return np.asarray(p, float) @ r + o

    def landmark_world(self, groups: dict[str, str]) -> dict[str, np.ndarray]:
        """Every landmark point in world mm. ``groups`` maps landmark id -> rigid group."""
        return {
            k: self.to_world(v, "leg" if groups.get(k) == "leg" else "foot")
            for k, v in self.landmarks["points"].items()
        }


def isolate(ct: np.ndarray, own: np.ndarray, other: np.ndarray, zooms: np.ndarray) -> np.ndarray:
    """Mask of one foot's bones and soft tissue."""
    step = 2  # distances on a half-resolution grid: plenty for a 60 mm reach
    sl = (slice(None, None, step),) * 3
    d_own = ndi.distance_transform_edt(~own[sl], sampling=zooms * step)
    near = d_own < REACH_MM
    if other.any():
        near &= d_own < ndi.distance_transform_edt(~other[sl], sampling=zooms * step)
    for ax in range(3):
        near = np.repeat(near, step, axis=ax)
    near = near[: ct.shape[0], : ct.shape[1], : ct.shape[2]]
    body = (ct > TISSUE_HU) & near
    box = ndi.find_objects(near.astype(np.uint8))[0]
    b = body[box] & ~support(ct[box], (own | other)[box], near[box])
    # Opening by OPEN_MM: sheets, bags, cradles and foot rests are thinner than any part of a foot.
    core = ndi.distance_transform_edt(b, sampling=zooms) > OPEN_MM
    lab, n = ndi.label(core)
    if n == 0:
        return own.copy()
    counts = np.bincount(lab[own[box]], minlength=n + 1)
    counts[0] = 0
    core = lab == int(np.argmax(counts))
    keep = np.zeros_like(own)
    keep[box] = (ndi.distance_transform_edt(~core, sampling=zooms) < OPEN_MM + 0.7) & b
    return keep | own


def _leg_up(vol: np.ndarray, axis: int, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A view of ``vol`` as slices ordered up the leg (the last is the face it leaves through), and the sideways shift per slice."""
    v = np.moveaxis(vol, axis, 0)
    return (v if direction[axis] > 0 else v[::-1]), np.delete(direction / abs(direction[axis]), axis)


def measure_widening(
    dens: np.ndarray, leg_bone: np.ndarray, axis: int, direction: np.ndarray, mm_per_slice: float
) -> Widening | None:
    """How fast the leg's soft tissue is widening at the top of the scan.

    The shin bones do not widen there but the tissue around them does, so the continued leg
    keeps everything inside an ellipse around the bones and stretches what lies outside it. The
    stretch per slice is whatever makes the cross-section's area grow as it does over the top
    ``TAPER_MM`` of the scan. A leg that narrows toward the top is continued unchanged.
    """
    d, _ = _leg_up(dens, axis, direction)
    b, _ = _leg_up(leg_bone, axis, direction)
    n = min(d.shape[0], max(int(round(TAPER_MM / mm_per_slice)), 3))
    bone = np.argwhere(b[-1])
    tissue = np.argwhere(d[-1] > 0)
    if len(bone) == 0 or len(tissue) == 0:
        return None
    c = bone.mean(0)
    m = np.linalg.inv(np.cov((bone - c).T) + 1e-6 * np.eye(2))
    m /= np.einsum("ni,ij,nj->n", bone - c, m, bone - c).max() * 1.1**2  # the ellipse clears the bones by a tenth
    area = np.array([(d[d.shape[0] - n + i] > 0).sum() for i in range(n)], float)
    per_slice = float(np.polyfit(np.arange(n), area, 1)[0])  # voxels of area gained per slice going up
    r = np.sqrt(np.einsum("ni,ij,nj->n", tissue - c, m, tissue - c))
    per_stretch = float((2.0 - 1.0 / r[r > 1]).sum())  # area gained per unit of stretch
    if per_slice <= 0 or per_stretch <= 0:
        return None
    settle = SETTLE_MM / mm_per_slice
    growth = min(per_slice / per_stretch, (MAX_STRETCH - 1.0) / settle)
    center = np.insert(c, axis, dens.shape[axis] - 1 if direction[axis] > 0 else 0)
    lateral = [i for i in range(3) if i != axis]
    metric = np.zeros((3, 3))
    metric[np.ix_(lateral, lateral)] = m
    return Widening(center=center, metric=metric, growth=growth, settle=settle)


def fade_top_to_mean(dens: np.ndarray, axis: int, direction: np.ndarray, n: int) -> None:
    """Fade the last ``n`` slices into their own average along the leg, in place.

    The continuation repeats the face slice, so that slice's grain (marrow, muscle, scanner
    noise) would become streaks running the length of the leg, starting at a visible line.
    Averaged along the leg the grain goes and the anatomy stays, and fading into the average
    over ``n`` slices spreads the change from real to repeated tissue.
    """
    d, lean = _leg_up(dens, axis, direction)
    n = min(n, d.shape[0])
    if n < 2:
        return
    # Slice j below the face, slid along the leg up to the face.
    mean = np.mean([ndi.shift(d[-1 - j], j * lean, order=1) for j in range(n)], axis=0)
    for j in range(n):
        w = j / n  # 0 at the face: all average
        d[-1 - j] = w * d[-1 - j] + (1 - w) * ndi.shift(mean, -j * lean, order=1)


def support(ct: np.ndarray, bone: np.ndarray, near: np.ndarray) -> np.ndarray:
    """Mask of the cradle: bone-dense material that isn't labeled bone and carries on beyond the foot's reach.

    Where a leg or heel rests on the cradle the two form one thick body, which the removal of
    thin shells in ``isolate`` can't separate. Unlabeled dense pieces that stay within reach of
    the bones (sesamoids, calcified vessels) are anatomy and are kept.
    """
    dense = (ct > SUPPORT_HU) & ~ndi.binary_dilation(bone)
    lab, n = ndi.label(dense)
    leaves = np.zeros(n + 1, bool)
    leaves[np.unique(lab[~near])] = True
    leaves[0] = False
    return ndi.binary_dilation(leaves[lab], iterations=2)  # with its blurred rim


def load_feet(case: str) -> list[FootVolume]:
    ids = feet.label_ids()
    lab_img = nib.load(feet.DATASET / "labelsTr" / f"{case}.nii.gz")
    lab = np.asarray(lab_img.dataobj).astype(np.uint8)
    ct = np.asarray(nib.load(feet.DATASET / "imagesTr" / f"{case}_0000.nii.gz").dataobj).astype(np.float32)
    zooms = np.asarray(lab_img.header.get_zooms()[:3], float)
    side_of = np.zeros(256, np.uint8)
    for name, lid in ids.items():
        side_of[lid] = 1 if name.endswith("_L") else 2 if name.endswith("_R") else 0
    side_map = side_of[lab]

    out = []
    for foot in feet.load_case(case, ids):
        code = 1 if foot.side == "left" else 2
        own, other = side_map == code, side_map == 3 - code
        if not own.any():
            continue
        keep = isolate(ct, own, other, zooms)
        box = ndi.find_objects(keep.astype(np.uint8))[0]
        box = tuple(slice(max(s.start - MARGIN_VOX, 0), min(s.stop + MARGIN_VOX, n)) for s, n in zip(box, ct.shape))
        dens = np.where(keep[box], np.clip(ct[box] + 1000.0, 0, None), 0).astype(np.float32)
        leg = np.isin(lab[box], [ids[f"{feet.BONES[b]}_{foot.side[0].upper()}"] for b in feet.LEG_BONES])
        blend = blend_weights(leg, own[box] & ~leg, zooms)
        shift = np.eye(4)
        shift[:3, 3] = [s.start for s in box]
        mirror = np.diag([-1.0, 1, 1, 1]) if foot.side == "left" else np.eye(4)
        world_from_vox = mirror @ lab_img.affine @ shift
        lm = feet.landmarks(foot)
        # Which way the shin leaves the scan, in voxel units.
        axis = lm["lines"].get("tibia_axis", {}).get("direction")
        up_world = foot.r_leg.T @ np.asarray(axis, float) if axis is not None else foot.r_leg[2]
        up_vox = np.linalg.inv(world_from_vox[:3, :3]) @ up_world
        up_axis = int(np.argmax(np.abs(up_vox)))
        mm_per_slice = float(np.linalg.norm(world_from_vox[:3, :3] @ (up_vox / abs(up_vox[up_axis]))))
        widen = measure_widening(dens, leg, up_axis, up_vox, mm_per_slice)
        fade_top_to_mean(dens, up_axis, up_vox, int(round(SEAM_MM / mm_per_slice)))
        out.append(
            FootVolume(
                foot=foot,
                landmarks=lm,
                dens=dens,
                blend=blend,
                world_from_vox=world_from_vox,
                extend_axis=up_axis,
                extend_dir=up_vox,
                extend_widen=widen,
            )
        )
    return out
