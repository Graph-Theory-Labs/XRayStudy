"""Turn hand-placed landmarks into checked observations for stage 3.

Input: the catalog (``catalog/landmarks.json``), the stage 1 manifest and the annotation
file the app saves (``data/stage2/annotations.json``). Output: one observation per placed
point or line, with its uncertainty in pixels and millimetres at the detector, plus a
coverage report saying which landmarks appear in enough views to triangulate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

LABEL_UNUSABLE = 0


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _catalog_index(catalog: dict[str, Any]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for kind, key in (("point", "points"), ("line", "lines")):
        for item in catalog[key]:
            index[item["id"]] = {**item, "kind": kind}
    return index


def _to_original(x: float, y: float, record: dict[str, Any]) -> list[float]:
    m = np.asarray(record["canonical"]["matrix_canonical_from_original"], dtype=float)
    ox, oy, _ = m @ np.array([x, y, 1.0])  # the matrix is its own inverse
    return [float(ox), float(oy)]


def _label_at(labels: np.ndarray | None, x: float, y: float) -> int | None:
    if labels is None:
        return None
    xi, yi = int(round(x)), int(round(y))
    if 0 <= yi < labels.shape[0] and 0 <= xi < labels.shape[1]:
        return int(labels[yi, xi])
    return None


def ingest(
    catalog: dict[str, Any],
    manifest: dict[str, Any],
    annotations: dict[str, Any],
    stage1_dir: Path | None = None,
) -> tuple[dict[str, Any], Report]:
    report = Report()
    index = _catalog_index(catalog)
    levels = catalog["confidence_levels"]
    records = {r["name"]: r for r in manifest["images"]}

    observations: list[dict[str, Any]] = []
    for name, marks in sorted(annotations.get("images", {}).items()):
        rec = records.get(name)
        if rec is None:
            report.errors.append(f"{name}: not in the stage 1 manifest")
            continue
        w, h = rec["geometry"]["cols"], rec["geometry"]["rows"]
        spacing = rec["geometry"]["imager_pixel_spacing_mm"][0]
        view_key = f"{rec['exam']['part']}-{rec['view']['code']}"
        labels = None
        if stage1_dir is not None:
            lp = stage1_dir / rec["outputs"]["labels"]
            if lp.exists():
                labels = np.asarray(Image.open(lp))

        def common(lid: str, conf: str) -> dict[str, Any] | None:
            d = index.get(lid)
            if d is None:
                report.warnings.append(f"{name}/{lid}: not in the catalog, skipped")
                return None
            if conf not in levels:
                report.errors.append(f"{name}/{lid}: unknown confidence {conf!r}")
                return None
            if view_key not in d["views"]:
                report.warnings.append(f"{name}/{lid}: placed in a view where it's not usually visible ({view_key})")
            sigma_mm = float(levels[conf]["sigma_mm"])
            return {
                "landmark": lid,
                "kind": d["kind"],
                "group": d["group"],
                "image": name,
                "exam": rec["exam"]["key"],
                "side": rec["exam"]["side"],
                "view": view_key,
                "confidence": conf,
                "sigma_mm": sigma_mm,
                "sigma_px": sigma_mm / spacing,
            }

        def check_point(lid: str, x: float, y: float) -> bool:
            if not (-0.5 <= x <= w - 0.5 and -0.5 <= y <= h - 0.5):
                report.errors.append(f"{name}/{lid}: ({x:.1f}, {y:.1f}) is outside the image")
                return False
            if _label_at(labels, x, y) == LABEL_UNUSABLE:
                report.warnings.append(f"{name}/{lid}: placed in the unusable area")
            return True

        for lid, p in sorted(marks.get("points", {}).items()):
            base = common(lid, p.get("confidence"))
            if base is None or base["kind"] != "point":
                if base is not None:
                    report.errors.append(f"{name}/{lid}: catalog says it's a line, but a point was placed")
                continue
            x, y = float(p["x"]), float(p["y"])
            if not check_point(lid, x, y):
                continue
            observations.append(
                {
                    **base,
                    "xy_px": [x, y],
                    "xy_mm": [x * spacing, y * spacing],
                    "xy_px_original": _to_original(x, y, rec),
                }
            )

        for lid, ln in sorted(marks.get("lines", {}).items()):
            base = common(lid, ln.get("confidence"))
            if base is None or base["kind"] != "line":
                if base is not None:
                    report.errors.append(f"{name}/{lid}: catalog says it's a point, but a line was placed")
                continue
            p0 = np.array(ln["p0"], dtype=float)
            p1 = np.array(ln["p1"], dtype=float)
            if not (check_point(lid, *p0) and check_point(lid, *p1)):
                continue
            length = float(np.linalg.norm(p1 - p0))
            if length < 20:
                report.errors.append(f"{name}/{lid}: line is only {length:.0f} px long")
                continue
            direction = (p1 - p0) / length
            normal = np.array([-direction[1], direction[0]])
            observations.append(
                {
                    **base,
                    "p0_px": p0.tolist(),
                    "p1_px": p1.tolist(),
                    "length_mm": length * spacing,
                    # Homogeneous line a*x + b*y + c = 0 in canonical pixels, with (a, b) a unit normal.
                    "line_px": [float(normal[0]), float(normal[1]), float(-normal @ p0)],
                }
            )

        for lid in marks.get("notVisible", []):
            if lid not in index:
                report.warnings.append(f"{name}/{lid}: not in the catalog")

    coverage = _coverage(observations, index, manifest)
    return {
        "stage": 2,
        "catalog_version": catalog["version"],
        "conventions": {
            "coordinates": "canonical pixels from stage 1 (left-side images mirrored); xy_px_original undoes the mirror",
            "uncertainty": "sigma is one standard deviation, isotropic, at the detector",
        },
        "observations": observations,
        "coverage": coverage,
        "checks": {"errors": report.errors, "warnings": report.warnings},
    }, report


def _coverage(
    observations: list[dict[str, Any]], index: dict[str, dict[str, Any]], manifest: dict[str, Any]
) -> dict[str, Any]:
    """Per body side: how many views each landmark and each rigid group was seen in."""
    out: dict[str, Any] = {}
    sides = sorted({r["exam"]["side"] for r in manifest["images"]})
    for side in sides:
        obs = [o for o in observations if o["side"] == side]
        views_per_landmark = {lid: sorted({o["image"] for o in obs if o["landmark"] == lid}) for lid in index}
        groups: dict[str, dict[str, Any]] = {}
        for g in sorted({d["group"] for d in index.values()}):
            per_image: dict[str, int] = {}
            for o in obs:
                if o["group"] == g:
                    per_image[o["image"]] = per_image.get(o["image"], 0) + (2 if o["kind"] == "line" else 1)
            groups[g] = {
                "views_with_any": len(per_image),
                "views_with_3_or_more": sum(1 for n in per_image.values() if n >= 3),
            }
        out[side] = {
            "views_available": sum(1 for r in manifest["images"] if r["exam"]["side"] == side),
            "landmarks_in_2_or_more_views": sorted(k for k, v in views_per_landmark.items() if len(v) >= 2),
            "landmarks_in_1_view": sorted(k for k, v in views_per_landmark.items() if len(v) == 1),
            "landmarks_not_placed": sorted(k for k, v in views_per_landmark.items() if not v),
            "views_per_landmark": {k: len(v) for k, v in views_per_landmark.items()},
            "groups": groups,
        }
    return out
