"""Stage 1: read, clean up and normalize the X-rays, and write the scan manifest.

Usage: ``uv run bones-stage1 [--scans scans] [--out data/stage1]``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
import tifffile
from PIL import Image

from bones.stage1 import canonical
from bones.stage1.body import separate
from bones.stage1.field import detect_field
from bones.stage1.header import read_header
from bones.stage1.intensity import (
    ASSUMED_LATITUDE_DECADES,
    LN10,
    BITS_RANGE,
    consistency_check,
    to_attenuation,
)
from bones.stage1.marker import detect_markers
from bones.stage1.preview import contact_sheet, overlay

PIPELINE_VERSION = "0.1.0"
VIEW_ORDER = {"ap": 1, "oblique": 2, "lateral": 3}
CENTRAL_RAY_SIGMA_MM = 10.0  # radiographers centre by eye; about a centimetre either way
CENTRAL_RAY_SIGMA_CLIPPED_MM = 30.0  # field runs off the image along this axis


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return float(f"{float(obj):.6g}")
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _label_image(valid: np.ndarray, body: np.ndarray, marker: np.ndarray) -> np.ndarray:
    labels = np.zeros(valid.shape, np.uint8)
    labels[valid] = 1
    labels[valid & body] = 2
    labels[marker] = 3
    return labels


def process(scans: Path, out: Path) -> dict[str, Any]:
    files = sorted(scans.glob("*.dcm"))
    if not files:
        raise SystemExit(f"no .dcm files in {scans}")
    headers = [read_header(p) for p in files]

    # Name images by standard view order (matching png/); record the order they were taken in too.
    exams: dict[str, list[dict[str, Any]]] = {}
    for h in headers:
        exams.setdefault(h["exam"]["key"], []).append(h)
    for items in exams.values():
        for i, h in enumerate(sorted(items, key=lambda h: h["view"]["acquired"] or ""), start=1):
            h["view"]["shot_order_in_exam"] = i
        items.sort(key=lambda h: VIEW_ORDER[h["view"]["code"]])
        for h in items:
            n = VIEW_ORDER[h["view"]["code"]]
            h["name"] = f"{h['exam']['key']}-{n}-{h['view']['code']}_{h['id']}"

    for sub in ("images", "masks", "previews"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    previews: list[Image.Image] = []
    consistency_inputs: list[dict[str, Any]] = []
    for h in sorted(headers, key=lambda h: h["name"]):
        t0 = time.time()
        name = h["name"]
        a = pydicom.dcmread(h["source"]).pixel_array.astype(np.int32)
        hgt, wid = a.shape
        spacing = h["geometry"]["imager_pixel_spacing_mm"][0]
        mirrored = h["exam"]["side"] == "left"

        fld = detect_field(a)
        markers, marker_mask = detect_markers(a)
        valid = fld.valid & ~marker_mask
        ab = separate(a, valid)
        ga = (h["processing"].get("gradation") or {}).get("GA")
        attn, attn_info = to_attenuation(a, ab.air_map, valid, ab.body, ga)

        # Laterality: the exam name is authoritative; the marker confirms it.
        letters = sorted({m.letter for m in markers})
        expected = "R" if h["exam"]["side"] == "right" else "L"
        tag = h.pop("header_laterality")
        laterality = {
            "exam_side": h["exam"]["side"],
            "marker": letters[0] if len(letters) == 1 else letters,
            "marker_matches_exam": letters == [expected],
            "header_tag": tag,
            "header_tag_matches_exam": tag in ("", "U") or tag == expected,
        }
        if not laterality["header_tag_matches_exam"]:
            laterality["note"] = "The header's side tag contradicts the exam name and marker, so it's ignored."

        # Everything below is in canonical (mirrored-if-left) coordinates.
        corners = canonical.points(fld.corners_px, mirrored, wid)
        center = canonical.points(np.array(fld.center_px), mirrored, wid)
        angle = -fld.angle_deg if mirrored else fld.angle_deg
        clip = dict(fld.clipped)
        wedge = dict(fld.wedge_px)
        if mirrored:
            clip["left"], clip["right"] = fld.clipped["right"], fld.clipped["left"]
            wedge["left"], wedge["right"] = fld.wedge_px["right"], fld.wedge_px["left"]
        sig_w = CENTRAL_RAY_SIGMA_CLIPPED_MM if (clip["left"] or clip["right"]) else CENTRAL_RAY_SIGMA_MM
        sig_h = CENTRAL_RAY_SIGMA_CLIPPED_MM if (clip["top"] or clip["bottom"]) else CENTRAL_RAY_SIGMA_MM

        raw_c = canonical.array(a.astype(np.uint16), mirrored)
        attn_c = canonical.array(attn, mirrored)
        labels_c = canonical.array(_label_image(valid, ab.body, marker_mask), mirrored)
        tifffile.imwrite(out / "images" / f"{name}.raw.tif", raw_c, compression="zlib")
        tifffile.imwrite(out / "images" / f"{name}.attn.tif", attn_c, compression="zlib")
        Image.fromarray(labels_c).save(out / "masks" / f"{name}.labels.png")

        boxes = [canonical.bbox(m.bbox_px, mirrored, wid) for m in markers]
        prev = overlay(
            raw_c,
            corners,
            labels_c > 0,
            labels_c == 2,
            boxes,
            (float(center[0]), float(center[1])),
        )
        prev.save(out / "previews" / f"{name}.png")
        previews.append(prev)

        latitude_scale = LN10 * (h["exposure"].get("l_value_candidate") or ASSUMED_LATITUDE_DECADES) / (
            BITS_RANGE * (ga or 1.0)
        )
        p_rel_sum = float(np.nansum(attn[ab.body])) / attn_info["scale_nepers_per_unit"]
        consistency_inputs.append(
            {
                "exam": h["exam"]["key"],
                "integral_shared": p_rel_sum * attn_info["scale_nepers_per_unit"] * spacing**2,
                "integral_latitude": p_rel_sum * latitude_scale * spacing**2,
            }
        )

        record = {
            "name": name,
            **h,
            "laterality": laterality,
            "canonical": {
                "mirrored": mirrored,
                "matrix_canonical_from_original": canonical.matrix(mirrored, wid),
                "note": "Pixel coordinates in this record are canonical. The matrix is its own inverse.",
            },
            "field": {
                "angle_deg": angle,
                "corners_px": corners,
                "center_px": center,
                "size_mm": [fld.size_px[0] * spacing, fld.size_px[1] * spacing],
                "cut_off_by_image_edge": clip,
                "unexposed_wedge_px": wedge,
                "valid_fraction_of_image": float(valid.mean()),
                "notes": fld.notes,
            },
            "central_ray": {
                "value_px": center,
                "sigma_px": [sig_w / spacing, sig_h / spacing],
                "method": "centre of the exposed field; assumes the beam was centred on the collimator",
            },
            "markers": [
                {
                    "letter": m.letter,
                    "bbox_px": b,
                    "centroid_px": canonical.points(np.array(m.centroid_px), mirrored, wid),
                    "area_px": m.area_px,
                }
                for m, b in zip(markers, boxes)
            ],
            "air": {
                "peak_value": ab.air_peak,
                "noise_sigma_value": ab.air_noise,
                "surface_range_value": ab.air_range,
                "surface_poly_degree": ab.poly_degree,
            },
            "anatomy": {"area_mm2_at_detector": float(ab.body.sum()) * spacing**2},
            "attenuation": attn_info,
            "outputs": {
                "raw": f"images/{name}.raw.tif",
                "attenuation": f"images/{name}.attn.tif",
                "labels": f"masks/{name}.labels.png",
                "labels_key": {"0": "unusable", "1": "air", "2": "anatomy", "3": "side marker"},
                "preview": f"previews/{name}.png",
            },
        }
        records.append(record)
        print(f"  {name}: done in {time.time() - t0:.1f}s", file=sys.stderr)

    contact_sheet(previews, [r["name"] for r in records]).save(out / "contact_sheet.png")

    lat_problems = [r["name"] for r in records if not r["laterality"]["marker_matches_exam"]]
    tag_problems = [r["name"] for r in records if not r["laterality"]["header_tag_matches_exam"]]
    manifest = {
        "stage": 1,
        "pipeline_version": PIPELINE_VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "privacy": "No names or ID numbers are stored here, but the date and time of each exposure are, and every file is "
        "derived from personal health data: keep it local and out of version control.",
        "conventions": {
            "pixel_coordinates": "x = column, y = row, origin at the centre of the top-left pixel of the "
            "canonical image",
            "canonical_orientation": "left-side images are mirrored left-to-right so all look like a right "
            "foot or ankle; no rotation or resampling",
            "attenuation": "nepers: line integral of the attenuation coefficient, 0 = open air",
            "uncertainty": "sigma values are one standard deviation",
        },
        "exams": {
            key: {
                "side": items[0]["exam"]["side"],
                "part": items[0]["exam"]["part"],
                "cpt": items[0]["exam"]["cpt"],
                "images_in_order": [h["name"] for h in items],
            }
            for key, items in sorted(exams.items())
        },
        "checks": {
            "markers_match_exams": not lat_problems,
            "marker_mismatches": lat_problems,
            "header_side_tag_mismatches": tag_problems,
            "attenuation_consistency": consistency_check(consistency_inputs),
        },
        "images": records,
    }
    (out / "manifest.json").write_text(json.dumps(_jsonable(manifest), indent=2))
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scans", type=Path, default=Path("scans"))
    ap.add_argument("--out", type=Path, default=Path("data/stage1"))
    args = ap.parse_args(argv)
    m = process(args.scans, args.out)
    c = m["checks"]
    print(f"Wrote {len(m['images'])} images to {args.out}")
    print(f"Markers match exams: {c['markers_match_exams']}; side-tag mismatches: {c['header_side_tag_mismatches']}")
    print(c["attenuation_consistency"]["summary"])


if __name__ == "__main__":
    main()
