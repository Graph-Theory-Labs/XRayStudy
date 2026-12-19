"""Camera model, anatomical frames and standard view directions.

Camera frame (one per X-ray): origin at the X-ray source, z pointing from the source toward
the detector, x and y along the image's columns and rows. The detector plane is z = SID.
A point at camera coordinates X lands on the detector at

    uv = SID * X[:2] / X[2] + c      (millimetres on the detector)

where c is where the central ray hits the detector. The point's magnification is SID / X[2],
and its height above the detector is SID - X[2]. Images are displayed as seen from the source,
which matches the canonical images from stage 1 (left sides mirrored to look like right ones).

Body frames (a right foot; left feet are reconstructed mirrored): x lateral, y anterior,
z superior, origin at the top of the talar dome. The leg (tibia and fibula) and the foot are
separate rigid bodies; with the ankle at 90 degrees their frames coincide.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

DEG = np.pi / 180.0


def rot(rotvec: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(rotvec).as_matrix()


def rotvec(matrix: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(matrix).as_rotvec()


def rot_z(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def camera_from_direction(direction: np.ndarray, down: np.ndarray) -> np.ndarray:
    """Rotation whose rows are the camera axes in body coordinates.

    ``direction`` is the beam direction (source to detector); ``down`` is the body direction
    that should point down the image.
    """
    z = direction / np.linalg.norm(direction)
    y = down - (down @ z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z])


def project(xc: np.ndarray, sid: float, c: np.ndarray) -> np.ndarray:
    return sid * xc[..., :2] / xc[..., 2:3] + c


# Beam directions in body coordinates, by angle.
def foot_direction(obliquity_deg: float, heel_tilt_deg: float) -> np.ndarray:
    """Foot views. Obliquity turns the beam about the foot's long axis away from straight
    down onto the top of the foot (0 = front view, about +35 = angled view with the outer
    border raised, -90 = side view from the inner side). Heel tilt angles the beam toward
    the heel."""
    o, t = obliquity_deg * DEG, heel_tilt_deg * DEG
    return np.array([-np.sin(o) * np.cos(t), -np.sin(t), -np.cos(o) * np.cos(t)])


def foot_angles(d: np.ndarray) -> tuple[float, float]:
    d = d / np.linalg.norm(d)
    return float(np.arctan2(-d[0], -d[2]) / DEG), float(np.arcsin(np.clip(-d[1], -1, 1)) / DEG)


def leg_direction(rotation_deg: float, tilt_deg: float) -> np.ndarray:
    """Ankle views. Rotation turns the leg inward about its long axis (0 = front view,
    15-20 = mortise view, 45 = oblique, -90 = side view from the inner side). Tilt angles
    the beam toward the head."""
    r, t = rotation_deg * DEG, tilt_deg * DEG
    return np.array([-np.sin(r) * np.cos(t), -np.cos(r) * np.cos(t), np.sin(t)])


def leg_angles(d: np.ndarray) -> tuple[float, float]:
    d = d / np.linalg.norm(d)
    return float(np.arctan2(-d[0], -d[1]) / DEG), float(np.arcsin(np.clip(d[2], -1, 1)) / DEG)


# Standard positioning for each view, used as the prior and the starting point.
# (body, angle, tilt, down-the-image direction, prior sigma of the beam direction, prior sigma of in-plane roll)
NOMINAL_VIEWS: dict[str, dict] = {
    "foot-ap": {"body": "foot", "angle": 0.0, "tilt": 5.0, "down": (0, -1, 0), "sigma_dir": 8.0},
    "foot-oblique": {"body": "foot", "angle": 35.0, "tilt": 5.0, "down": (0, -1, 0), "sigma_dir": 12.0},
    "foot-lateral": {"body": "foot", "angle": -90.0, "tilt": 0.0, "down": (0, 0, -1), "sigma_dir": 10.0},
    "ankle-ap": {"body": "leg", "angle": 0.0, "tilt": 0.0, "down": (0, 0, -1), "sigma_dir": 8.0},
    "ankle-oblique": {"body": "leg", "angle": 30.0, "tilt": 0.0, "down": (0, 0, -1), "sigma_dir": 15.0},
    "ankle-lateral": {"body": "leg", "angle": -90.0, "tilt": 0.0, "down": (0, 0, -1), "sigma_dir": 10.0},
}
SIGMA_ROLL_DEG = 40.0


def view_direction(view_key: str, angle: float, tilt: float) -> np.ndarray:
    body = NOMINAL_VIEWS[view_key]["body"]
    return foot_direction(angle, tilt) if body == "foot" else leg_direction(angle, tilt)


def view_angles(view_key: str, d: np.ndarray) -> tuple[float, float]:
    body = NOMINAL_VIEWS[view_key]["body"]
    return foot_angles(d) if body == "foot" else leg_angles(d)


def nominal_rotation(view_key: str) -> np.ndarray:
    nv = NOMINAL_VIEWS[view_key]
    return camera_from_direction(view_direction(view_key, nv["angle"], nv["tilt"]), np.array(nv["down"], float))


def mirror_x(points: np.ndarray) -> np.ndarray:
    """Undo the left-side mirror for export: flip the lateral axis."""
    out = np.array(points, dtype=float, copy=True)
    out[..., 0] *= -1
    return out
