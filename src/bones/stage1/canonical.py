"""Put every image in one orientation: left-side images are mirrored to look like right ones.

The scans already follow standard display orientation (toes up for foot front views, and
so on), so a left-right mirror is the only change. Mirroring is exact: no resampling.
"""

from __future__ import annotations

import numpy as np


def matrix(mirrored: bool, width: int) -> np.ndarray:
    """3x3 matrix mapping original pixel (x, y, 1) to canonical (x', y', 1). It is its own inverse."""
    if not mirrored:
        return np.eye(3)
    return np.array([[-1.0, 0.0, width - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def points(pts: np.ndarray, mirrored: bool, width: int) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    if not mirrored:
        return pts.copy()
    out = pts.copy()
    out[..., 0] = (width - 1.0) - out[..., 0]
    return out


def bbox(box: tuple[int, int, int, int], mirrored: bool, width: int) -> tuple[int, int, int, int]:
    """Half-open box (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    if not mirrored:
        return box
    return (width - x1, y0, width - x0, y1)


def array(a: np.ndarray, mirrored: bool) -> np.ndarray:
    return np.ascontiguousarray(a[:, ::-1]) if mirrored else a
