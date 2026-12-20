"""Everything the image fit needs for one body side: cameras, X-ray images and atlas bones.

Cameras and the foot's pose in each shot come from re-solving stage 3 with the CT landmark
template, so the body frames are the atlas's frames (x lateral, y anterior, z up; left sides
mirrored as right feet, like the canonical images).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage as ndi

from bones.atlas.feet import BONES
from bones.stage2.ingest import ingest
from bones.stage3.model import Problem

# Catalog landmark -> atlas bone it sits on (sesamoids aren't atlas bones).
LANDMARK_BONE = {
    "med_malleolus_tip": "tibia",
    "tibia_plafond_mid": "tibia",
    "tibia_plafond_front": "tibia",
    "tibia_plafond_back": "tibia",
    "lat_malleolus_tip": "fibula",
    "talus_dome_top": "talus",
    "talus_lateral_process": "talus",
    "talus_head_front": "talus",
    "talus_posterior_process": "talus",
    "calc_back": "calcaneus",
    "calc_bottom": "calcaneus",
    "calc_front_tip": "calcaneus",
    "sustentaculum_tip": "calcaneus",
    "navicular_tuberosity": "navicular",
    "cuboid_outer": "cuboid",
    **{f"mt{i}_{e}": f"mt{i}" for i in range(1, 6) for e in ("base", "head")},
    "mt5_tuberosity": "mt5",
    "hallux_tip": "phalanx_1_2",
}
TOES = tuple(b for b in BONES if b.startswith("phalanx"))


@dataclass
class View:
    name: str
    key: str
    sid: float
    principal: np.ndarray  # detector mm
    r_cam_leg: np.ndarray
    t_cam: np.ndarray
    phi: np.ndarray  # foot rotation vector about the ankle center, leg frame
    tau: np.ndarray
    image: np.ndarray  # attenuation, nepers, at fit resolution (NaN = unusable)
    anatomy: np.ndarray  # bool
    skin_band: np.ndarray  # bool: near the skin outline (soft-tissue edge, not modeled)
    u: np.ndarray  # detector mm of pixel centers, columns
    v: np.ndarray  # rows
    pixel_mm: float
    film_pixel_mm: float  # the original film's, which marks are placed in


@dataclass
class Side:
    side: str
    ankle_center: np.ndarray
    scale: float
    views: list[View]
    landmarks: dict[str, np.ndarray]  # stage 3 estimates, body frame
    template: dict[str, np.ndarray]


def solve_geometry(
    side: str, stage1: Path, stage2_annotations: Path, catalog: dict, template: dict
) -> tuple[Problem, np.ndarray]:
    manifest = json.loads((stage1 / "manifest.json").read_text())
    ann = json.loads(stage2_annotations.read_text())
    lm, _ = ingest(catalog, manifest, ann)
    prob = Problem(side, lm["observations"], manifest["images"], catalog, template)
    best = prob.solve(starts=4)
    return prob, best["res"].x


def _downsample(arr: np.ndarray, k: int) -> np.ndarray:
    h, w = (arr.shape[0] // k) * k, (arr.shape[1] // k) * k
    a = arr[:h, :w].reshape(h // k, k, w // k, k)
    return a


def load_side(side: str, pixel_mm: float, root: Path = Path(".")) -> Side:
    catalog = json.loads((root / "catalog/landmarks.json").read_text())
    template = json.loads((root / "catalog/foot_template_ct.json").read_text())
    stage1 = root / "data/stage1"
    manifest = {r["name"]: r for r in json.loads((stage1 / "manifest.json").read_text())["images"]}
    prob, theta = solve_geometry(side, stage1, root / "data/stage2/annotations.json", catalog, template)
    p = prob.unpack(theta)
    r_cam, _ = prob.rotations(p)
    views = []
    for v, pv in enumerate(prob.views):
        rec = manifest[pv.name]
        spacing = rec["geometry"]["imager_pixel_spacing_mm"][0]
        k = max(1, int(round(pixel_mm / spacing)))
        attn = tifffile.imread(stage1 / rec["outputs"]["attenuation"])
        labels = np.asarray(Image.open(stage1 / rec["outputs"]["labels"]))
        blocks = _downsample(attn, k)
        valid_frac = np.isfinite(blocks).mean(axis=(1, 3))
        with np.errstate(invalid="ignore"):
            img = np.nanmean(blocks, axis=(1, 3))
        img[valid_frac < 0.9] = np.nan
        anat = _downsample(labels == 2, k).mean(axis=(1, 3)) > 0.5
        r = max(1, int(round(4.0 / (k * spacing))))
        band = ndi.binary_dilation(anat, iterations=r) & ~ndi.binary_erosion(anat, iterations=r)
        H, W = img.shape
        u = (np.arange(W) * k + (k - 1) / 2) * spacing
        vv = (np.arange(H) * k + (k - 1) / 2) * spacing
        views.append(
            View(
                name=pv.name,
                key=pv.key,
                sid=pv.sid,
                principal=pv.c0 + p["C"][v],
                r_cam_leg=r_cam[v],
                t_cam=p["T"][v].copy(),
                phi=p["PHI"][v].copy(),
                tau=p["TAU"][v].copy(),
                image=img.astype(np.float32),
                anatomy=anat,
                skin_band=band,
                u=u,
                v=vv,
                pixel_mm=k * spacing,
                film_pixel_mm=spacing,
            )
        )
    lms = {pid: p["X"][i].copy() for i, pid in enumerate(prob.point_ids)}
    tmpl = {k: np.array(v, float) for k, v in template["points"].items()}
    return Side(side, prob.a.copy(), float(np.exp(p["S"][0, 0])), views, lms, tmpl)
