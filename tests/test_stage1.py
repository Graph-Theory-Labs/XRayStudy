import numpy as np
import pytest

from bones.stage1 import canonical
from bones.stage1.body import separate
from bones.stage1.field import FUJI_MASK_VALUE, detect_field
from bones.stage1.header import parse_processing
from bones.stage1.intensity import to_attenuation
from bones.stage1.marker import classify_letter, detect_markers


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
    assert classify_letter(_letter_l()) == "L"
    assert classify_letter(_letter_r()) == "R"


def _film(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A made-up film: a masked border, a field turned 4 degrees with an uneven air level, and a leg. Returns it and the leg."""
    h, w = 900, 700
    y, x = np.mgrid[0:h, 0:w].astype(float)
    t = np.radians(4)
    u = (x - 350) * np.cos(t) + (y - 450) * np.sin(t)
    v = -(x - 350) * np.sin(t) + (y - 450) * np.cos(t)
    air = 3400 + 0.2 * (x - 350) - 0.1 * (y - 450)
    leg = np.abs(x - 350) < 70
    a = air - 1500 * leg + np.random.default_rng(seed).normal(0, 8, (h, w))
    a[(np.abs(u) > 250) | (np.abs(v) > 350)] = FUJI_MASK_VALUE
    return np.rint(a).astype(np.int32), leg


def test_detect_field_finds_a_turned_field():
    a, _ = _film()
    f = detect_field(a)
    assert f.angle_deg == pytest.approx(4, abs=0.1)
    assert f.center_px == pytest.approx((350, 450), abs=2)
    assert f.size_px == pytest.approx((500, 700), abs=4)
    assert not any(f.clipped.values())
    assert not (f.valid & (a == FUJI_MASK_VALUE)).any()
    assert f.valid.mean() > 0.9 * 500 * 700 / a.size


def test_detect_field_reports_an_edge_that_runs_off_the_image():
    a, _ = _film()
    f = detect_field(a[:, :520])  # the right edge of the field is near x = 600
    assert f.clipped == {"top": False, "bottom": False, "left": False, "right": True}
    assert f.angle_deg == pytest.approx(4, abs=0.2)


def test_separate_finds_the_leg_and_the_uneven_air_level():
    a, leg = _film()
    valid = detect_field(a).valid
    out = separate(a, valid)
    assert (out.body & leg & valid).sum() > 0.98 * (leg & valid).sum()
    assert (out.body & ~leg).sum() < 0.02 * (leg & valid).sum()
    y, x = np.mgrid[0 : a.shape[0], 0 : a.shape[1]]
    off = out.air_map - (3400 + 0.2 * (x - 350) - 0.1 * (y - 450))
    assert np.abs(off[valid]).max() < 20  # also under the leg, where no air is visible


def test_detect_markers_reads_letters_and_skips_specks():
    a = np.full((300, 400), 3000)
    a[50:90, 40:70][_letter_r()] = 0
    a[200:240, 300:330][_letter_l()] = 0
    a[10:22, 10:22] = 0  # too small an area for a marker
    a[10:15, 100:200] = 0  # too thin
    markers, mask = detect_markers(a)
    assert [m.letter for m in markers] == ["R", "L"]
    assert markers[1].bbox_px == (302, 202, 328, 238)
    assert mask[(a == 0) & (np.arange(300)[:, None] > 22)].all() and not mask[:22].any()


def test_attenuation_is_zero_in_air_and_undefined_outside_the_field():
    air = np.array([[3400.0, 3400.0, 3600.0, 3400.0]], np.float32)
    a = np.array([[3400, 2581, 2781, 0]])  # air, then a fifth of the 4095 range below two different air levels
    valid = np.array([[True, True, True, False]])
    attn, _ = to_attenuation(a, air, valid, valid, gradation_amount=1.0)
    assert attn[0, 0] == 0 and np.isnan(attn[0, 3])
    assert np.exp(-attn[0, 1:3]) == pytest.approx(10**-0.4, abs=1e-3)  # a fifth of two decades of exposure
    steep, _ = to_attenuation(a, air, valid, valid, gradation_amount=2.0)
    assert steep[0, 1] == pytest.approx(attn[0, 1] / 2)  # twice the contrast means half the attenuation per step
