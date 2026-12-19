import numpy as np
import pytest

from bones.stage1 import canonical
from bones.stage1.header import parse_processing
from bones.stage1.intensity import consistency_check, scale_nepers_per_unit
from bones.stage1.marker import classify_letter


def test_parse_processing_foot_and_ankle():
    foot = parse_processing("G0.8o#0.60+0.10,MDT2.5AM0.4")
    assert foot["gradation"] == {"GA": 0.8, "GT": "o", "GC": 0.6, "GS": 0.1}
    assert foot["enhancement"] == {"MDT": 2.5, "AM": 0.4}
    ankle = parse_processing("G0.8o#0.60+0.25,MDT2.5AM0.3")
    assert ankle["gradation"]["GS"] == 0.25
    assert parse_processing("") == {"raw": ""}


def test_canonical_mirror_is_its_own_inverse():
    w = 100
    m = canonical.matrix(True, w)
    assert np.allclose(m @ m, np.eye(3))
    pts = np.array([[0.0, 5.0], [99.0, 7.0], [30.5, 1.0]])
    once = canonical.points(pts, True, w)
    assert np.allclose(once[:, 0], [99.0, 0.0, 68.5])
    assert np.allclose(canonical.points(once, True, w), pts)
    assert canonical.bbox((10, 2, 20, 8), True, w) == (80, 2, 90, 8)
    img = np.arange(12).reshape(3, 4)
    assert np.array_equal(canonical.array(canonical.array(img, True), True), img)


def _letter_l() -> np.ndarray:
    g = np.zeros((40, 30), bool)
    g[2:38, 2:9] = True
    g[31:38, 2:28] = True
    return g


def _letter_r() -> np.ndarray:
    g = np.zeros((40, 30), bool)
    g[2:38, 2:9] = True  # stem
    g[2:20, 2:26] = True  # bowl
    g[8:14, 9:20] = False  # the hole inside the bowl
    for i in range(18):  # diagonal leg
        g[20 + i, 10 + i // 2 : 16 + i // 2] = True
    return g


def test_marker_letters_by_holes():
    assert classify_letter(_letter_l())[0] == "L"
    assert classify_letter(_letter_r())[0] == "R"


def test_attenuation_scale_and_consistency_summary():
    assert scale_nepers_per_unit(0.8) == pytest.approx(np.log(10) * 2 / (4095 * 0.8))
    rows = [
        {"exam": "a", "integral_shared": 100.0, "integral_latitude": 150.0},
        {"exam": "a", "integral_shared": 102.0, "integral_latitude": 90.0},
    ]
    out = consistency_check(rows)
    assert out["a"]["spread_shared_scale_percent"] < out["a"]["spread_latitude_candidate_percent"]
    assert "isn't used" in out["summary"]
