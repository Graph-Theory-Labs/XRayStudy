"""Check a set of landmark marks against a CT of the right ankle: solve and fit the right foot from
the marks, then compare the fitted talus with the CT talus (size and shape; the films and the
CT share no coordinate frame, so landmark positions can't be compared directly).

Each set of marks lives in its own folder laid out like the project root:

    <dir>/catalog          -> symlink to catalog/
    <dir>/data/stage1      -> symlink to data/stage1/
    <dir>/data/stage2/annotations.json   (the marks: stage 2's, or `bones-detect annotate`'s)

Usage (from the project root):

    uv run python scripts/detect_ct_check.py data/detect/v2/ct_check/detector [--mode conservative]

Writes <dir>.json next to the folder and prints one table row.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from bones.fit import ct_talus
from bones.fit import fit as F
from bones.fit.render import load_bones
from bones.fit.scene import load_side


def talus_vs_ct(st) -> dict:
    verts, _ = F.bone_meshes(st, step=1)["talus"]
    z = np.load(ct_talus.OUT)
    a = ct_talus.align(z["verts"], z["faces"], z["red"], verts)
    s = a["stats"]
    return {
        "correlation": [round(c, 3) for c in F.scores(st)],
        "scale_fitted_over_ct": round(a["s"], 3),  # the CT talus scaled onto the fitted one
        "shape_median_mm": s["fitted_vs_real_shape_mm"]["median"],
        "shape_p95_mm": s["fitted_vs_real_shape_mm"]["p95"],
        "true_size_median_mm": s["true_size"]["median_mm"],
        "true_size_p95_mm": s["true_size"]["p95_mm"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--mode", choices=sorted(F.MODES), default="conservative")
    args = ap.parse_args()
    t0 = time.time()
    side, _, _ = load_side("right", 2.0, args.dir)
    st = F.build_state(side, load_bones(Path("data/atlas")))
    size = float(torch.exp(st.params["log_scale"]).detach())
    before = talus_vs_ct(st)
    F.fit_side(st, log=lambda s: None, mode=args.mode)
    after = talus_vs_ct(st)
    report = {
        "views": [v.view.name for v in st.views],
        "mode": args.mode,
        "size_from_landmarks": size,
        "landmarks_only": before,
        "after_image_fit": after,
        "seconds": round(time.time() - t0),
    }
    out = args.dir.parent / f"{args.dir.name}.json"
    out.write_text(json.dumps(report, indent=1))
    a = after
    print(f"{args.dir}: talus {100 * (a['scale_fitted_over_ct'] - 1):+.1f}% vs CT; at true size "
          f"{a['true_size_median_mm']:.2f} / {a['true_size_p95_mm']:.2f} mm; shape {a['shape_median_mm']:.2f} mm; "
          f"image match {np.mean(a['correlation']):.2f} ({report['seconds']} s) -> {out}")


if __name__ == "__main__":
    main()
