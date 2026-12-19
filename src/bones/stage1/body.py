"""Separate anatomy from open air inside the field, and map the air level across it.

Air (no anatomy in the beam) should be one value, but Fujifilm's processing and the
X-ray tube's uneven output make it drift by a few hundred units across the image. A
smooth surface fitted to the air pixels gives the local "zero attenuation" level that
the brightness conversion measures against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks


@dataclass
class AirBody:
    air_map: np.ndarray  # float32, same shape as the image
    body: np.ndarray  # bool
    air: np.ndarray  # bool: pixels used as air
    air_peak: float
    air_noise: float  # robust standard deviation of air pixels about the fitted surface
    air_range: tuple[float, float]  # 2nd-98th percentile of the fitted surface over the field
    poly_degree: int


def _design(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    cols = [x**i * y**j for i in range(degree + 1) for j in range(degree + 1 - i)]
    return np.stack(cols, axis=-1)


def _air_peak(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=512, range=(0, 4096))
    smooth = ndi.gaussian_filter1d(hist.astype(float), 2)
    peaks, _ = find_peaks(smooth, prominence=0.05 * smooth.max())
    if len(peaks) == 0:
        return float(np.percentile(values, 95))
    return float(edges[peaks.max()] + 4.0)


def separate(a: np.ndarray, valid: np.ndarray, degree: int = 3, iterations: int = 3) -> AirBody:
    h, w = a.shape
    af = a.astype(np.float32)
    vals = af[valid]
    peak = _air_peak(vals)
    near = vals[np.abs(vals - peak) < 150]
    noise = float(1.4826 * np.median(np.abs(near - np.median(near)))) if near.size else 30.0

    yy, xx = np.mgrid[0:h, 0:w]
    xn = (xx / (w - 1) * 2 - 1).astype(np.float32)
    yn = (yy / (h - 1) * 2 - 1).astype(np.float32)

    air_map = np.full((h, w), peak, np.float32)
    inner = ndi.distance_transform_edt(valid) > 25
    body = valid & (af < peak - max(6 * noise, 150))
    for _ in range(iterations):
        away = ~ndi.binary_dilation(body, iterations=25)
        air = inner & away
        sel = air[::6, ::6]
        x_s, y_s, z_s = xn[::6, ::6][sel], yn[::6, ::6][sel], af[::6, ::6][sel]
        keep = np.ones(z_s.shape, bool)
        for _ in range(3):
            coef, *_ = np.linalg.lstsq(_design(x_s[keep], y_s[keep], degree), z_s[keep], rcond=None)
            resid = z_s - _design(x_s, y_s, degree) @ coef
            sigma = 1.4826 * np.median(np.abs(resid[keep]))
            keep = np.abs(resid) < 3 * max(sigma, 1.0)
        air_map = (_design(xn, yn, degree) @ coef).astype(np.float32)
        noise = float(max(sigma, 1.0))
        body = valid & (af < air_map - max(6 * noise, 120))
        body = ndi.binary_opening(body, iterations=2)
        lab, n = ndi.label(body)
        if n:
            sizes = ndi.sum(body, lab, index=np.arange(1, n + 1))
            big = np.nonzero(sizes >= 0.005 * valid.sum())[0] + 1
            body = np.isin(lab, big)
        body = ndi.binary_fill_holes(body) & valid

    air = inner & ~ndi.binary_dilation(body, iterations=25)
    lo, hi = np.percentile(air_map[valid], [2, 98])
    return AirBody(
        air_map=air_map,
        body=body,
        air=air,
        air_peak=peak,
        air_noise=noise,
        air_range=(float(lo), float(hi)),
        poly_degree=degree,
    )
