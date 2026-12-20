import json
from pathlib import Path

import numpy as np
import pytest

from bones.align import rigid
from bones.stage2.ingest import ingest
from bones.stage3 import geometry as g
from bones.stage3.evaluate import compare
from bones.stage3.model import Problem
from bones.stage3.simulate import _clip_segment, simulate, standard_manifest

ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((ROOT / "catalog" / "landmarks.json").read_text())
TEMPLATE = json.loads((ROOT / "catalog" / "foot_template.json").read_text())
T = {k: np.array(v, float) for k, v in TEMPLATE["points"].items()}


def _image_xy(view_key: str, x: np.ndarray) -> np.ndarray:
    return (g.nominal_rotation(view_key) @ x)[:2]


def test_views_match_how_the_images_are_displayed():
    # Front view of a right foot: big toe on the left, toes at the top.
    assert _image_xy("foot-ap", T["mt1_head"])[0] < _image_xy("foot-ap", T["mt5_head"])[0]
    assert _image_xy("foot-ap", T["hallux_tip"])[1] < _image_xy("foot-ap", T["calc_back"])[1]
    # Side views from the inner side: toes on the left, heel on the right.
    for key in ("foot-lateral", "ankle-lateral"):
        assert _image_xy(key, T["hallux_tip"])[0] < _image_xy(key, T["calc_back"])[0]
    # Ankle front view: fibula (outer ankle) on the left.
    assert _image_xy("ankle-ap", T["lat_malleolus_tip"])[0] < _image_xy("ankle-ap", T["med_malleolus_tip"])[0]
    for key in g.NOMINAL_VIEWS:
        r = g.nominal_rotation(key)
        assert np.allclose(r @ r.T, np.eye(3)) and np.isclose(np.linalg.det(r), 1.0)


@pytest.mark.parametrize("angle,tilt", [(0, 0), (35, 5), (-90, 0), (20, -7)])
def test_angle_round_trip(angle, tilt):
    assert np.allclose(g.foot_angles(g.foot_direction(angle, tilt)), (angle, tilt))
    assert np.allclose(g.leg_angles(g.leg_direction(angle, tilt)), (angle, tilt))


def test_projection_magnification():
    sid, h = 1000.0, 50.0
    c = np.array([100.0, 200.0])
    x = np.array([[10.0, -5.0, sid - h]])
    uv = g.project(x, sid, c)[0]
    assert np.allclose(uv - c, x[0, :2] * sid / (sid - h))


def test_clip_segment():
    out = _clip_segment(np.array([-10.0, 5.0]), np.array([30.0, 5.0]), np.zeros(2), np.full(2, 20.0))
    assert out is not None and np.allclose(out[0], [0, 5]) and np.allclose(out[1], [20, 5])
    assert _clip_segment(np.array([-5.0, -5.0]), np.array([-1.0, -1.0]), np.zeros(2), np.ones(2)) is None


def test_rigid_recovers_rotation_and_shift():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(6, 3))
    r_true = g.rot(np.array([0.2, -0.1, 0.4]))
    r, t = rigid(src, src @ r_true.T + [1, 2, 3])
    assert np.allclose(r, r_true) and np.allclose(t, [1, 2, 3])


def test_solver_recovers_simulated_geometry():
    manifest = standard_manifest()
    ann, truth = simulate(manifest, CATALOG, TEMPLATE, seed=7)
    lm, report = ingest(CATALOG, manifest, ann)
    assert not report.errors
    prob = Problem("right", lm["observations"], manifest["images"], CATALOG, TEMPLATE)
    best = prob.solve(starts=2)
    theta = best["res"].x
    names, _, sigma = prob.laplace(theta, best["res"].jac)
    res = compare(prob, theta, names, sigma, truth["sides"]["right"])
    assert len(res["view_angle"]) == 6
    assert max(abs(e) for e, _ in res["view_angle"]) < 15
    assert np.median([e for e, _ in res["point_mm"]]) < 8
    assert max(abs(e) for e, _ in res["magnification_pct"]) < 5
