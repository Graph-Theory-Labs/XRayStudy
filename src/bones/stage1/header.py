"""Read the parts of a DICOM header that later stages need, leaving out personal details.

Patient name, birth date, IDs, accession numbers, UIDs and staff names are never copied
into the output. Everything here comes straight from the header; nothing is estimated.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pydicom

VIEW_CODES = {"AP": "ap", "OBL": "oblique", "LAT": "lateral"}

# Fujifilm private fields. Their meaning isn't documented; these labels are working guesses.
PRIVATE_LOG_S = (0x0025, 0x1010)  # observed: equals 480 - 100*log10(S) to within 0.5
PRIVATE_L_CANDIDATE = (0x0025, 0x1012)  # hypothesis: latitude (L value) x 100


def _get(ds: pydicom.Dataset, tag: tuple[int, int], default: Any = None) -> Any:
    el = ds.get(tag)
    return default if el is None or el.value in (None, "") else el.value


def _floats(value: Any) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple, pydicom.multival.MultiValue)):
        return [float(v) for v in value]
    return [float(value)]


def parse_processing(text: str) -> dict[str, Any]:
    """Parse Fujifilm's processing summary, e.g. ``G0.8o#0.60+0.10,MDT2.5AM0.4``.

    The first part is the contrast (gradation) curve. The letters GA/GT/GC/GS follow
    Fujifilm's usual names (amount, curve type, centre, shift), which is an interpretation.
    The second part is kept as letter/number pairs because its meaning is unknown.
    """
    out: dict[str, Any] = {"raw": text}
    parts = text.split(",") if text else []
    if parts:
        m = re.fullmatch(
            r"G(?P<ga>\d+(?:\.\d+)?)(?P<gt>[A-Za-z])#(?P<gc>\d+(?:\.\d+)?)(?P<gs>[+-]\d+(?:\.\d+)?)",
            parts[0].strip(),
        )
        if m:
            out["gradation"] = {
                "GA": float(m["ga"]),
                "GT": m["gt"],
                "GC": float(m["gc"]),
                "GS": float(m["gs"]),
            }
    if len(parts) > 1:
        out["enhancement"] = {k: float(v) for k, v in re.findall(r"([A-Z]+)(\d+(?:\.\d+)?)", parts[1])}
    return out


def _find_cpt(ds: pydicom.Dataset) -> str | None:
    """Search every sequence for a code item whose scheme is CPT."""
    stack = [ds]
    while stack:
        cur = stack.pop()
        for el in cur:
            if el.VR == "SQ":
                for item in el.value:
                    if item.get("CodingSchemeDesignator") == "CPT" and item.get("CodeValue"):
                        return str(item.CodeValue)
                    stack.append(item)
    return None


def _acquired(ds: pydicom.Dataset) -> str | None:
    date = _get(ds, (0x0008, 0x0022)) or _get(ds, (0x0008, 0x0020))
    time = _get(ds, (0x0008, 0x0032)) or _get(ds, (0x0008, 0x0030))
    if not date or not time:
        return None
    t = str(time)
    frac = ""
    if "." in t:
        t, frac = t.split(".", 1)
    dt = datetime.strptime(f"{date}{t[:6]}", "%Y%m%d%H%M%S")
    iso = dt.isoformat()
    return f"{iso}.{frac[:3]}" if frac else iso


def read_header(path: Path) -> dict[str, Any]:
    ds = pydicom.dcmread(path, stop_before_pixels=True)

    desc = str(_get(ds, (0x0040, 0x0254), "") or _get(ds, (0x0040, 0x0007), ""))
    m = re.match(r"\s*(Right|Left)\s*-\s*([A-Za-z]+)", desc)
    if not m:
        raise ValueError(f"{path.name}: can't read side and body part from exam name {desc!r}")
    side, part = m[1].lower(), m[2].lower()

    view_label = str(_get(ds, (0x0018, 0x1400), ""))
    view_code = VIEW_CODES.get(view_label.split()[-1].upper()) if view_label else None
    if view_code is None:
        raise ValueError(f"{path.name}: unknown view {view_label!r}")

    spacing = _floats(_get(ds, (0x0028, 0x0030)))
    imager_spacing = _floats(_get(ds, (0x0018, 0x1164))) or spacing
    sid = _get(ds, (0x0018, 0x1110))
    sid_mm = float(sid) if sid is not None else None
    detector_mm = _floats(_get(ds, (0x0018, 0x1149)))

    s_value = _get(ds, (0x0018, 0x6000))
    s_value = float(s_value) if s_value is not None else None
    log_s_private = _get(ds, PRIVATE_LOG_S)
    l_private = _get(ds, PRIVATE_L_CANDIDATE)

    exposure: dict[str, Any] = {
        "s_value": s_value,
        "note": "Fujifilm S value: higher means less exposure reached the detector.",
        "private_0025_1010": log_s_private,
        "private_0025_1012": l_private,
    }
    if s_value and log_s_private is not None:
        exposure["private_0025_1010_matches_log_s"] = abs(
            (480.0 - 100.0 * math.log10(s_value)) - float(log_s_private)
        ) < 1.0
    if l_private is not None:
        exposure["l_value_candidate"] = float(l_private) / 100.0

    rows, cols = int(ds.Rows), int(ds.Columns)
    out: dict[str, Any] = {
        "id": path.stem,
        "source": str(path),
        "exam": {
            "key": f"{side}-{part}",
            "side": side,
            "part": part,
            "description": desc,
            "cpt": _find_cpt(ds),
        },
        "view": {"code": view_code, "label": view_label, "acquired": _acquired(ds)},
        "geometry": {
            "rows": rows,
            "cols": cols,
            "pixel_spacing_mm": spacing,
            "imager_pixel_spacing_mm": imager_spacing,
            "source_to_detector_mm": sid_mm,
            "detector_size_mm": detector_mm,
            "focal_length_px": (sid_mm / imager_spacing[0]) if sid_mm and imager_spacing else None,
            "note": "Spacing is measured at the detector; anatomy is magnified by an unknown factor.",
        },
        "header_laterality": str(_get(ds, (0x0020, 0x0062), "") or ""),
        "exposure": exposure,
        "processing": parse_processing(str(_get(ds, (0x0008, 0x2111), "") or "")),
        "encoding": {
            "modality": str(_get(ds, (0x0008, 0x0060), "")),
            "presentation_intent": str(_get(ds, (0x0008, 0x0068), "")),
            "photometric": str(_get(ds, (0x0028, 0x0004), "")),
            "bits_stored": int(_get(ds, (0x0028, 0x0101), 0)),
            "intensity_relationship": str(_get(ds, (0x0028, 0x1040), "")),
            "intensity_sign": int(_get(ds, (0x0028, 0x1041), 0)),
            "window_center": _floats(_get(ds, (0x0028, 0x1050))),
            "window_width": _floats(_get(ds, (0x0028, 0x1051))),
        },
    }
    return out
