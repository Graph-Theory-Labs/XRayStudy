"""Find the burned-in "R"/"L" side marker.

On these Fujifilm images the marker is a digital annotation drawn with value 0, the only
pixels that reach exactly 0. "R" encloses a hole and "L" doesn't, so the Euler number
(objects minus holes) tells them apart: 0 for R, 1 for L.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops


@dataclass
class Marker:
    letter: str  # "R", "L" or "?"
    bbox_px: tuple[int, int, int, int]  # x0, y0, x1, y1 (x1, y1 exclusive)
    centroid_px: tuple[float, float]
    area_px: int
    euler_number: int


def classify_letter(component: np.ndarray) -> tuple[str, int]:
    euler = int(regionprops(component.astype(np.uint8))[0].euler_number)
    return {0: "R", 1: "L"}.get(euler, "?"), euler


def detect_markers(a: np.ndarray, min_area: int = 200, max_area: int = 20000) -> tuple[list[Marker], np.ndarray]:
    zero = a == 0
    lab, n = ndi.label(zero, structure=np.ones((3, 3)))
    markers: list[Marker] = []
    mask = np.zeros(a.shape, bool)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        comp = lab[sl] == i
        area = int(comp.sum())
        hgt, wid = comp.shape
        if not (min_area <= area <= max_area) or max(hgt, wid) > 400 or min(hgt, wid) < 10:
            continue
        letter, euler = classify_letter(comp)
        cy, cx = ndi.center_of_mass(comp)
        markers.append(
            Marker(
                letter=letter,
                bbox_px=(sl[1].start, sl[0].start, sl[1].stop, sl[0].stop),
                centroid_px=(float(cx + sl[1].start), float(cy + sl[0].start)),
                area_px=area,
                euler_number=euler,
            )
        )
        mask[sl] |= comp
    if mask.any():
        mask = ndi.binary_dilation(mask, iterations=8)
    return markers, mask
