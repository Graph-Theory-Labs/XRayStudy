"""Overlay pictures for checking stage 1 results by eye."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from bones.sheets import grid

COLORS = {
    "field": (60, 220, 60),
    "valid": (40, 140, 255),
    "body": (0, 220, 220),
    "marker": (255, 220, 0),
    "center": (255, 60, 255),
}


def display_image(a: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """MONOCHROME1 to 8-bit with bone white, stretched over the valid area."""
    ref = a[valid] if valid is not None and valid.any() else a[a < 4095]
    lo, hi = np.percentile(ref, [0.5, 99.5])
    g = 1.0 - np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1.0), 0, 1)
    return (g * 255).astype(np.uint8)


def overlay(
    a: np.ndarray,
    corners: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    body: np.ndarray | None = None,
    marker_boxes: list[tuple[int, int, int, int]] | None = None,
    center: tuple[float, float] | None = None,
    max_side: int = 1400,
) -> Image.Image:
    g = display_image(a, valid)
    rgb = np.dstack([g, g, g])
    thick = max(2, int(round(max(a.shape) / 700)))

    def contour(mask: np.ndarray, color: tuple[int, int, int]) -> None:
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, cs, -1, color, thick)

    if body is not None:
        contour(body, COLORS["body"])
    if valid is not None:
        contour(valid, COLORS["valid"])
    if corners is not None:
        cv2.polylines(rgb, [np.rint(corners).astype(np.int32)], True, COLORS["field"], thick)
    for x0, y0, x1, y1 in marker_boxes or []:
        cv2.rectangle(rgb, (x0 - 6, y0 - 6), (x1 + 6, y1 + 6), COLORS["marker"], thick)
    if center is not None:
        cx, cy = int(round(center[0])), int(round(center[1]))
        r = 12 * thick
        cv2.line(rgb, (cx - r, cy), (cx + r, cy), COLORS["center"], thick)
        cv2.line(rgb, (cx, cy - r), (cx, cy + r), COLORS["center"], thick)

    im = Image.fromarray(rgb)
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return im


def contact_sheet(images: list[Image.Image], labels: list[str], cols: int = 6, tile: int = 420) -> Image.Image:
    thumbs = []
    for im in images:
        thumb = im.copy()
        thumb.thumbnail((tile - 8, tile - 8))
        thumbs.append(thumb)
    return grid(thumbs, labels, cols, (tile, tile), header=24, background=(30, 30, 30))
