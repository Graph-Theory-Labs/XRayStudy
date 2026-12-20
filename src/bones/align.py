"""Align point sets: least-squares fits between matched points, and ICP between surfaces."""

from __future__ import annotations

import itertools
from collections.abc import Iterator

import numpy as np
from scipy.spatial import cKDTree

ICP_KEEP = 0.9  # each ICP step fits the closest 90% of the pairs


def rigid(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t minimizing |R src + t - dst|² over matched points (Kabsch)."""
    cs, cd = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    flip = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
    r = vt.T @ flip @ u.T
    return r, cd - r @ cs


def similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """s, R, t minimizing |s R src + t - dst|² over matched points (Umeyama)."""
    cs, cd = src.mean(0), dst.mean(0)
    a, b = src - cs, dst - cd
    u, sv, vt = np.linalg.svd(b.T @ a / len(a))
    flip = np.eye(3)
    flip[2, 2] = np.sign(np.linalg.det(u @ vt))
    r = u @ flip @ vt
    s = float((sv * np.diag(flip)).sum() / (a**2).sum(1).mean())
    return s, r, cd - s * r @ cs


def icp(
    src: np.ndarray, dst: np.ndarray, tree: cKDTree, r: np.ndarray, t: np.ndarray, iters: int, scale: bool = False
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Trimmed point-to-point ICP from the start ``r, t``; ``tree`` is built on ``dst``.

    Returns s, R, t with s R src + t ~ dst (s = 1 unless ``scale``), and each source point's distance to ``dst``.
    """
    s = 1.0
    for _ in range(iters):
        d, j = tree.query(s * src @ r.T + t)
        keep = d <= np.quantile(d, ICP_KEEP)
        if scale:
            s, r, t = similarity(src[keep], dst[j[keep]])
        else:
            r, t = rigid(src[keep], dst[j[keep]])
    d, _ = tree.query(s * src @ r.T + t)
    return s, r, t, d


def pca_starts(src: np.ndarray, dst: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """The four rigid R, t that line up the principal axes of two point sets."""

    def axes(x: np.ndarray) -> np.ndarray:
        return np.linalg.eigh(np.cov((x - x.mean(0)).T))[1][:, ::-1]

    va, vb = axes(src), axes(dst)
    for signs in itertools.product([1, -1], repeat=3):
        r = vb @ np.diag(signs) @ va.T
        if np.linalg.det(r) > 0:
            yield r, dst.mean(0) - r @ src.mean(0)
