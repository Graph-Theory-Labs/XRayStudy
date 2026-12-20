"""Find the exposed (collimated) field in a Fujifilm X-ray.

Fujifilm fills everything outside the field it detected with the maximum value (4095).
Its mask is close to, but not exactly on, the real field edge: thin unexposed wedges can
remain just inside it. This module fits a rotated rectangle to the mask edge, measures
how far each side's unexposed wedge reaches, and returns a mask of pixels that are safe
to use.

Coordinates: x is the column, y is the row, origin at the center of the top-left pixel.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi

FUJI_MASK_VALUE = 4095
SIDES = ("top", "bottom", "left", "right")


@dataclass
class FieldResult:
    angle_deg: float
    corners_px: np.ndarray  # (4, 2) x, y: top-left, top-right, bottom-right, bottom-left
    center_px: tuple[float, float]
    size_px: tuple[float, float]  # width, height along the field's own axes
    clipped: dict[str, bool]
    wedge_px: dict[str, float]
    valid: np.ndarray
    notes: list[str] = field(default_factory=list)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    lab, n = ndi.label(mask)
    if n == 0:
        raise ValueError("no exposed field found")
    sizes = ndi.sum(mask, lab, index=np.arange(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def _dominant_angle(angles_deg: np.ndarray) -> float:
    """Most common edge direction, folded into [-45, 45)."""
    folded = ((angles_deg + 45.0) % 90.0) - 45.0
    hist, edges = np.histogram(folded, bins=900, range=(-45.0, 45.0))
    hist = ndi.gaussian_filter1d(hist.astype(float), 3, mode="wrap")
    mode = edges[int(np.argmax(hist))] + 0.05
    near = folded[np.abs(folded - mode) < 1.0]
    return float(np.median(near)) if near.size else float(mode)


def detect_field(a: np.ndarray, margin_px: int = 12, wedge_threshold: int = 2000) -> FieldResult:
    h, w = a.shape
    notes: list[str] = []
    fuji = ndi.binary_fill_holes(_largest_component(a != FUJI_MASK_VALUE))

    contours, _ = cv2.findContours(fuji.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float64)  # (N, 2) x, y
    on_border = (pts[:, 0] <= 0) | (pts[:, 0] >= w - 1) | (pts[:, 1] <= 0) | (pts[:, 1] >= h - 1)

    k = 40
    d = np.roll(pts, -k, axis=0) - np.roll(pts, k, axis=0)
    tangent = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    near_border = ndi.binary_dilation(on_border, iterations=k)
    usable = ~near_border
    if usable.sum() < 100:
        raise ValueError("field edge not visible: it may lie entirely outside the image")
    theta = _dominant_angle(tangent[usable])

    ys, xs = np.nonzero(fuji)
    sub = slice(None, None, 37)
    xs_s, ys_s = xs[sub].astype(np.float64), ys[sub].astype(np.float64)

    def split_sides(theta_deg: float):
        t = np.radians(theta_deg)
        c, s = np.cos(t), np.sin(t)
        # Rotate into the field's own axes: u runs along its width, v along its height.
        u = pts[:, 0] * c + pts[:, 1] * s
        v = -pts[:, 0] * s + pts[:, 1] * c
        rel = np.radians(tangent - theta_deg)
        horizontal = usable & (np.abs(np.sin(rel)) < np.sin(np.radians(20)))
        vertical = usable & (np.abs(np.cos(rel)) < np.sin(np.radians(20)))
        mu = xs_s * c + ys_s * s
        mv = -xs_s * s + ys_s * c
        v_mid, u_mid = float(np.median(mv)), float(np.median(mu))
        return (
            c,
            s,
            u,
            v,
            mu,
            mv,
            {
                "top": (horizontal & (v < v_mid), v, float(mv.min())),
                "bottom": (horizontal & (v >= v_mid), v, float(mv.max())),
                "left": (vertical & (u < u_mid), u, float(mu.min())),
                "right": (vertical & (u >= u_mid), u, float(mu.max())),
            },
        )

    # Refine the angle with a straight-line fit to each visible side, weighted by its length.
    *_, groups = split_sides(theta)
    fits, weights = [], []
    for name, (sel, _, _) in groups.items():
        if sel.sum() < 60:
            continue
        vx, vy, _, _ = cv2.fitLine(pts[sel].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        ang = np.degrees(np.arctan2(vy, vx))
        fits.append(((ang - theta + 45.0) % 90.0) - 45.0 + theta)
        weights.append(sel.sum())
    if fits:
        theta = float(np.average(fits, weights=weights))
    c, s, u, v, mu, mv, groups = split_sides(theta)

    side_pos: dict[str, float] = {}
    clipped: dict[str, bool] = {}
    for name, (sel, coord, extreme) in groups.items():
        if sel.sum() >= 60:
            side_pos[name] = float(np.median(coord[sel]))
            clipped[name] = False
        else:
            side_pos[name] = extreme
            clipped[name] = True
            notes.append(f"{name} edge lies outside the image; field is cut off there")

    # Measure the unexposed wedge just inside each visible side.
    inward = {"top": (0.0, 1.0), "bottom": (0.0, -1.0), "left": (1.0, 0.0), "right": (-1.0, 0.0)}
    wedge: dict[str, float] = {}
    for name in SIDES:
        if clipped[name]:
            wedge[name] = 0.0
            continue
        du, dv = inward[name]
        if name in ("top", "bottom"):
            along = np.arange(side_pos["left"] + 30, side_pos["right"] - 30, 4.0)
            su, sv = along, np.full_like(along, side_pos[name])
        else:
            along = np.arange(side_pos["top"] + 30, side_pos["bottom"] - 30, 4.0)
            su, sv = np.full_like(along, side_pos[name]), along
        steps = np.arange(48.0)
        uu = su[:, None] + du * steps[None, :]
        vv = sv[:, None] + dv * steps[None, :]
        xx = np.rint(uu * c - vv * s).astype(int)
        yy = np.rint(uu * s + vv * c).astype(int)
        inside = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        vals = np.where(inside, a[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)], 0)
        exposed = (vals >= wedge_threshold) & (vals != FUJI_MASK_VALUE)
        found = exposed.any(axis=1)
        first = np.argmax(exposed, axis=1)[found]
        if found.sum() >= max(10, 0.2 * len(found)):
            wedge[name] = float(np.percentile(first, 90))
        else:
            wedge[name] = 0.0
            notes.append(f"{name} edge: anatomy covers most of it, wedge not measured")

    u0, u1 = side_pos["left"] + wedge["left"], side_pos["right"] - wedge["right"]
    v0, v1 = side_pos["top"] + wedge["top"], side_pos["bottom"] - wedge["bottom"]
    corners_uv = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])
    corners = np.stack(
        [corners_uv[:, 0] * c - corners_uv[:, 1] * s, corners_uv[:, 0] * s + corners_uv[:, 1] * c], axis=1
    )

    rect = np.zeros((h, w), np.uint8)
    cv2.fillPoly(rect, [np.rint(corners).astype(np.int32)], 1)
    usable_mask = fuji & rect.astype(bool)
    valid = ndi.distance_transform_edt(usable_mask) > margin_px

    cu, cv_ = (u0 + u1) / 2, (v0 + v1) / 2
    center = (float(cu * c - cv_ * s), float(cu * s + cv_ * c))
    return FieldResult(
        angle_deg=theta,
        corners_px=corners,
        center_px=center,
        size_px=(float(u1 - u0), float(v1 - v0)),
        clipped=clipped,
        wedge_px=wedge,
        valid=valid,
        notes=notes,
    )
