"""Score detector models on the held-out simulated films (cases 026-028) of one or more film sets,
overall, without talus_dome_top, and for talus_dome_top alone.

    uv run python scripts/detect_compare_sim.py --models data/detect/v1/model.pt data/detect/v2/model.pt \
        --sets data/synth/t1 data/synth/t2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bones.detect.model import PIXEL_MM
from bones.detect.train import load_model, load_synth, predict, read_labels


def errors(model, data: dict, device: str) -> np.ndarray:
    """(films, landmarks) error in mm, NaN where the landmark isn't in the picture."""
    va = data["val"].nonzero()[:, 0]
    out = []
    for b in range(0, len(va), 32):
        idx = va[b : b + 32]
        img = data["img"][idx].to(device).float()[:, None]
        p = predict(model, img, data["view"][idx].to(device))
        e = (torch.linalg.norm(p["xy"].float().cpu() - data["xy"][idx], dim=-1) * PIXEL_MM).numpy()
        e[~data["ok"][idx].numpy()] = np.nan
        out.append(e)
    return np.concatenate(out)


def summary(e: np.ndarray) -> dict:
    e = e[np.isfinite(e)]
    return {
        "n": int(e.size),
        "median_mm": round(float(np.median(e)), 2),
        "within_5mm": round(float((e <= 5).mean()), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = []
    for s in args.sets:
        recs = read_labels(s)
        for m in args.models:
            model, ids = load_model(m, device)
            data = load_synth(recs, ids)
            e = errors(model, data, device)
            dome = ids.index("talus_dome_top")
            rest = np.delete(e, dome, axis=1)
            row = {
                "model": str(m),
                "films": str(s),
                "all": summary(e),
                "without_talus_dome_top": summary(rest),
                "talus_dome_top": summary(e[:, dome]),
            }
            report.append(row)
            print(
                f"{str(m):28s} on {str(s):16s} all {row['all']['median_mm']:.2f} mm ({row['all']['within_5mm']:.0%} within 5)   "
                f"without dome {row['without_talus_dome_top']['median_mm']:.2f} mm ({row['without_talus_dome_top']['within_5mm']:.0%})   "
                f"talus_dome_top {row['talus_dome_top']['median_mm']:.2f} mm ({row['talus_dome_top']['within_5mm']:.0%})",
                flush=True,
            )
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
