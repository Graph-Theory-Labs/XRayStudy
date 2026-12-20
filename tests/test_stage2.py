import json
from pathlib import Path

import pytest

from bones.stage2.ingest import ingest

ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((ROOT / "catalog" / "landmarks.json").read_text())


def _record(name: str, side: str, part: str, view: str, mirrored: bool, width: int = 1000) -> dict:
    m = [[-1.0, 0.0, width - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] if mirrored else [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    return {
        "name": name,
        "exam": {"key": f"{side}-{part}", "side": side, "part": part},
        "view": {"code": view},
        "geometry": {"cols": width, "rows": 800, "imager_pixel_spacing_mm": [0.15, 0.15]},
        "canonical": {"mirrored": mirrored, "matrix_canonical_from_original": m},
        "outputs": {"labels": f"masks/{name}.labels.png"},
    }


MANIFEST = {
    "images": [
        _record("right-ankle-1-ap_A", "right", "ankle", "ap", False),
        _record("right-ankle-3-lateral_B", "right", "ankle", "lateral", False),
        _record("left-ankle-1-ap_C", "left", "ankle", "ap", True),
    ]
}


def _point(x, y, c="sure"):
    return {"x": x, "y": y, "confidence": c, "updated": "t"}


def test_catalog_is_consistent():
    ids = [p["id"] for p in CATALOG["points"]] + [l["id"] for l in CATALOG["lines"]]
    assert len(ids) == len(set(ids))
    groups = set(CATALOG["rigid_groups"])
    views = set(CATALOG["views"])
    for item in CATALOG["points"] + CATALOG["lines"]:
        assert item["group"] in groups, item["id"]
        assert set(item["views"]) <= views, item["id"]


def test_observations_sigma_mirror_and_coverage():
    ann = {
        "version": 1,
        "images": {
            "right-ankle-1-ap_A": {
                "points": {"lat_malleolus_tip": _point(100, 200), "talus_dome_top": _point(300, 300, "approx")},
                "lines": {"tibia_axis": {"p0": [500, 10], "p1": [520, 600], "confidence": "sure", "updated": "t"}},
                "notVisible": ["calc_back"],
            },
            "right-ankle-3-lateral_B": {
                "points": {"lat_malleolus_tip": _point(110, 210, "guess")},
                "lines": {},
                "notVisible": [],
            },
            "left-ankle-1-ap_C": {"points": {"lat_malleolus_tip": _point(10, 20)}, "lines": {}, "notVisible": []},
        },
    }
    out, report = ingest(CATALOG, MANIFEST, ann)
    assert report.errors == []
    obs = {(o["image"], o["landmark"]): o for o in out["observations"]}

    approx = obs[("right-ankle-1-ap_A", "talus_dome_top")]
    assert approx["sigma_mm"] == 2.0
    assert approx["sigma_px"] == pytest.approx(2.0 / 0.15)
    assert approx["xy_mm"] == pytest.approx([45.0, 45.0])

    left = obs[("left-ankle-1-ap_C", "lat_malleolus_tip")]
    assert left["xy_px_original"] == pytest.approx([989.0, 20.0])  # mirror undone

    line = obs[("right-ankle-1-ap_A", "tibia_axis")]
    a, b, c = line["line_px"]
    assert a * 500 + b * 10 + c == pytest.approx(0.0, abs=1e-9)
    assert a * 520 + b * 600 + c == pytest.approx(0.0, abs=1e-9)

    right = out["coverage"]["right"]
    assert "lat_malleolus_tip" in right["landmarks_in_2_or_more_views"]
    assert "talus_dome_top" in right["landmarks_in_1_view"]
    assert right["groups"]["leg"]["views_with_3_or_more"] == 1  # 1 point + a line (2 handles) in the AP view
    assert out["coverage"]["left"]["views_per_landmark"]["lat_malleolus_tip"] == 1


def test_errors_and_warnings():
    ann = {
        "version": 1,
        "images": {
            "right-ankle-1-ap_A": {
                "points": {
                    "lat_malleolus_tip": _point(5000, 10),  # outside the image
                    "hallux_tip": _point(50, 50),  # unusual for an ankle front view
                    "no_such_landmark": _point(1, 1),
                },
                "lines": {"tibia_axis": {"p0": [10, 10], "p1": [12, 12], "confidence": "sure", "updated": "t"}},
                "notVisible": [],
            },
            "unknown-image": {"points": {}, "lines": {}, "notVisible": []},
        },
    }
    out, report = ingest(CATALOG, MANIFEST, ann)
    text = " ".join(report.errors)
    assert "outside the image" in text
    assert "only 3 px long" in text
    assert "not in the stage 1 manifest" in text
    warn = " ".join(report.warnings)
    assert "not usually visible" in warn and "not in the catalog" in warn
    assert [o["landmark"] for o in out["observations"]] == ["hallux_tip"]
