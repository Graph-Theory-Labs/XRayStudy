import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from bones.align import icp
from bones.atlas.export import TO_GLTF
from bones.atlas.feet import DATASET, _plane_normal
from bones.atlas.template import build_template

ROOT = Path(__file__).resolve().parents[1]
HAND = json.loads((ROOT / "catalog" / "foot_template.json").read_text())


def test_icp_recovers_rigid_motion():
    rng = np.random.default_rng(1)
    dst = rng.normal(size=(800, 3)) * [30, 10, 5]
    a = 0.15
    r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    src = (dst - [2, -1, 3]) @ r  # dst = r @ src + t
    s, r_est, t_est, d = icp(src, dst, cKDTree(dst), np.eye(3), dst.mean(0) - src.mean(0), iters=40)
    assert s == 1.0 and d.max() < 1e-6
    assert np.allclose(src @ r_est.T + t_est, dst, atol=1e-6)


def test_plane_normal_ignores_outliers():
    rng = np.random.default_rng(2)
    p = np.c_[rng.uniform(-20, 20, (400, 2)), rng.normal(0, 0.2, 400)]
    p[:40, 2] += rng.uniform(5, 15, 40)  # a wall of off-plane points
    n = _plane_normal(p)
    assert abs(abs(n[2]) - 1) < 1e-2


def test_template_averages_and_derives_sesamoids(tmp_path):
    for i, dx in enumerate((-1.0, 1.0)):
        pts = {
            k: (np.array(v) + [dx, 0, 0]).tolist() for k, v in HAND["points"].items() if not k.startswith("sesamoid")
        }
        doc = {
            "points": pts,
            "lines": {k: {"point": v["point"], "direction": v["direction"]} for k, v in HAND["lines"].items()},
            "ankle_center": HAND["ankle_center"],
            "foot_in_leg_rotation": np.eye(3).tolist(),
        }
        (tmp_path / f"{i}.json").write_text(json.dumps(doc))
    t = build_template(tmp_path, HAND)
    assert t["source_feet"] == 2
    assert np.allclose(t["points"]["mt1_head"], HAND["points"]["mt1_head"])
    assert np.isclose(t["spread_mm"]["mt1_head"][0], np.std([-1.0, 1.0], ddof=1), atol=0.01)
    assert np.allclose(t["points"]["sesamoid_inner"], HAND["points"]["sesamoid_inner"])
    assert t["count"]["sesamoid_inner"] == 0


def test_gltf_axes_are_a_proper_rotation():
    assert np.isclose(np.linalg.det(TO_GLTF / 0.001), 1.0)
    # toes (+y) end up along -z, up (+z) along +y
    assert np.allclose((TO_GLTF / 0.001) @ [0, 1, 0], [0, 0, -1])
    assert np.allclose((TO_GLTF / 0.001) @ [0, 0, 1], [0, 1, 0])


@pytest.mark.skipif(not (ROOT / DATASET / "labelsTr" / "001.nii.gz").exists(), reason="needs the CT dataset")
def test_real_case_frames_and_anatomy(monkeypatch):
    monkeypatch.chdir(ROOT)
    from bones.atlas.feet import landmarks, load_case

    for foot in load_case("001"):
        assert len(foot.bones) == 28
        for r in (foot.r_foot, foot.r_leg):
            assert np.allclose(r @ r.T, np.eye(3), atol=1e-6) and np.isclose(np.linalg.det(r), 1.0)
        lm = landmarks(foot)["points"]
        assert lm["lat_malleolus_tip"][2] < lm["med_malleolus_tip"][2]  # outer ankle tip sits lower
        assert lm["lat_malleolus_tip"][0] > 0 > lm["med_malleolus_tip"][0]  # lateral is +x
        assert lm["hallux_tip"][1] > lm["mt1_head"][1] > lm["talus_head_front"][1] > lm["calc_back"][1]


def test_neck_is_the_deepest_dip_in_the_upper_edge():
    from bones.atlas.feet import _neck

    fwd = np.linspace(-30, 40, 400)
    dome = 10 - (fwd / 12) ** 2  # a rounded dome around 0 ...
    head = 9 - ((fwd - 30) / 6) ** 2  # ... and a head almost as high, in front of it
    up = np.maximum(dome, head)
    assert 15 < _neck(fwd, up) < 22
    assert _neck(fwd, dome) is None  # a dome alone has no neck


def _rolled(foot, axis, center, deg):
    """The foot with everything below the talus turned about `axis` through `center`; frames redone."""
    import copy

    from bones.atlas.feet import compute_frames

    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.radians(deg)
    r = np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k
    out = copy.copy(foot)
    out.bones = {}
    for name, b in foot.bones.items():
        nb = copy.copy(b)
        if name not in ("tibia", "fibula", "talus"):
            nb.verts = (b.verts - center) @ r.T + center
        out.bones[name] = nb
    compute_frames(out)
    return out


@pytest.mark.skipif(not (ROOT / DATASET / "labelsTr" / "003.nii.gz").exists(), reason="needs the CT dataset")
def test_dome_top_stays_put_when_the_foot_rolls_under_the_talus(monkeypatch):
    """Turning the heel and forefoot under a fixed shin and talus must not move talus_dome_top.

    Case 003's left foot is a hard one: a 15 degree roll moves its highest point above the sole
    by 22 mm, from one edge of the dome to the other.
    """
    monkeypatch.chdir(ROOT)
    from bones.atlas.feet import ankle_hinge, dome_top, load_case

    foot = next(f for f in load_case("003") if f.side == "left")
    p0 = dome_top(foot)
    x, y, z = foot.r_foot
    center = foot.origin_foot - 30 * z  # under the talus
    el, az = np.radians(41), np.radians(23)  # Inman's average subtalar axis
    subtalar = np.cos(el) * (np.cos(az) * y - np.sin(az) * x) + np.sin(el) * z
    for axis, angles, tol in ((y, (-15, 15, 30), 2.5), (subtalar, (-15, -5, 5, 15), 4.0)):
        for deg in angles:
            assert np.linalg.norm(dome_top(_rolled(foot, axis, center, deg)) - p0) < tol, (deg, axis)
    # and it sits in the middle of the dome, across
    ta = foot.bones["talus"].verts
    a = ankle_hinge(foot)
    top = ta[ta @ z >= (ta @ z).max() - 8]
    lo, hi = np.quantile(top @ a, [0.02, 0.98])
    assert abs(p0 @ a - (lo + hi) / 2) < 0.15 * (hi - lo)
