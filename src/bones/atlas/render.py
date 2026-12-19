"""Tiny software renderer for checking meshes by eye (no OpenGL needed).

Orthographic projection, painter's algorithm, Lambert shading. Good enough for previews of a
few hundred thousand triangles.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

# Camera rotations: rows are screen-right, screen-down and the viewing direction, in body axes
# (x lateral, y anterior, z superior).
VIEWS = {
    "from_inside": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float),  # toes left
    "from_outside": np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], float),
    "from_above": np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float),  # toes up, big toe left
    "from_front": np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float),
}


def render(
    meshes: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int]]],
    view: np.ndarray,
    size: int = 900,
    points: list[tuple[np.ndarray, tuple[int, int, int], str]] | None = None,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    margin: float = 0.06,
) -> Image.Image:
    tris, cols, depth = [], [], []
    light = np.array([0.3, -0.5, -0.8])
    light /= np.linalg.norm(light)
    allv = np.concatenate([v for v, _, _ in meshes]) @ view.T
    lo, hi = (allv.min(0), allv.max(0)) if bounds is None else bounds
    span = max(hi[0] - lo[0], hi[1] - lo[1]) * (1 + 2 * margin)
    scale = size / span
    off = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2])
    for verts, faces, color in meshes:
        v = verts @ view.T
        t = v[faces]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        shade = 0.25 + 0.75 * np.abs(n @ light)
        xy = (t[:, :, :2] - off) * scale + size / 2
        tris.append(xy)
        cols.append(np.clip(np.outer(shade, color), 0, 255).astype(np.uint8))
        depth.append(t[:, :, 2].mean(1))
    xy = np.concatenate(tris)
    col = np.concatenate(cols)
    order = np.argsort(-np.concatenate(depth))  # far first (viewing direction is +z)
    im = Image.new("RGB", (size, size), (18, 20, 24))
    d = ImageDraw.Draw(im)
    for i in order:
        d.polygon([tuple(p) for p in xy[i]], fill=tuple(int(c) for c in col[i]))
    for p, color, label in points or []:
        q = (np.asarray(p) @ view.T)[:2]
        sx, sy = (q - off) * scale + size / 2
        d.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], outline=color, width=2)
        if label:
            d.text((sx + 6, sy - 6), label, fill=color)
    return im


def sheet(images: list[Image.Image], labels: list[str], cols: int = 2) -> Image.Image:
    w = max(i.width for i in images)
    h = max(i.height for i in images)
    rows = (len(images) + cols - 1) // cols
    out = Image.new("RGB", (cols * w, rows * (h + 20)), (10, 10, 12))
    d = ImageDraw.Draw(out)
    for k, (im, lab) in enumerate(zip(images, labels)):
        x, y = (k % cols) * w, (k // cols) * (h + 20)
        out.paste(im, (x, y + 20))
        d.text((x + 6, y + 4), lab, fill=(230, 230, 230))
    return out
