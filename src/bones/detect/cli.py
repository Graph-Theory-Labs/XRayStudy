"""Landmark detector trained on simulated films.

Usage:
  uv run bones-synth generate --per-foot 96 --pixel-mm 0.9 --previews 0 --seed 1 --out data/synth/t1
  uv run bones-detect train                 # data/synth/t1 -> data/detect/v1/model.pt
  uv run bones-detect eval                  # score on the real films against the stage 2 marks
  uv run bones-detect annotate              # the detector's marks as a stage 2 annotations file
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from bones.detect import train as T
from bones.detect.model import PIXEL_MM

CATALOG = Path("catalog/landmarks.json")


def cmd_train(args) -> None:
    T.train(Path(args.data), Path(args.out), args.epochs, args.batch, args.lr, args.seed, json.loads(CATALOG.read_text()))


def cmd_eval(args) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.model).parent
    model, ids = T.load_model(Path(args.model), device)
    catalog = json.loads(CATALOG.read_text())
    levels = catalog["confidence_levels"]
    real = T.load_real(Path("data/stage1"), Path("data/stage2/annotations.json"))
    rows = T.score_real(model, real, ids, device)
    scored = [r for r in rows if "error_mm" in r]
    not_covered = sum(1 for r in real for k in r["marks"] if k not in ids)

    def line(label: str, sel: list[dict]) -> None:
        s = T.summarize(sel)
        if s["n"]:
            print(f"  {label:26s} n={s['n']:3d}  median {s['median_mm']:5.1f} mm  mean {s['mean_mm']:5.1f}  within 2 mm {s['within_2mm']:4.0%}  5 mm {s['within_5mm']:4.0%}  10 mm {s['within_10mm']:4.0%}")

    print(f"Detector against the stage 2 marks (placed by eye, not verified) on {len(real)} real films ({not_covered} marks are on landmarks it doesn't have)")
    line("all", scored)
    print("By view")
    for v in sorted({r["view"] for r in scored}):
        line(v, [r for r in scored if r["view"] == v])
    print("By the confidence grade recorded with the stage 2 mark (its sigma in brackets)")
    for c in levels:
        line(f"{c} ({levels[c]['sigma_mm']} mm)", [r for r in scored if r["confidence"] == c])
    print("By side")
    for sd in ("left", "right"):
        line(sd, [r for r in scored if r["side"] == sd])
    print("By landmark")
    for pid in ids:
        line(pid, [r for r in scored if r["landmark"] == pid])
    # Does the detector's own spread say when it's wrong?
    e, sg = np.array([r["error_mm"] for r in scored]), np.array([r["sigma_mm"] for r in scored])
    if len(e) > 4:
        tight = sg <= np.median(sg)
        print(f"Its own spread: median error {np.median(e[tight]):.1f} mm for the tighter half of predictions, {np.median(e[~tight]):.1f} mm for the looser half")
        hit = np.array([r["present"] > 0.5 for r in scored])
        print(f"Says 'in the picture' for {hit.mean():.0%} of the marked landmarks")
    (out / "real_scores.json").write_text(json.dumps({"summary": T.summarize(scored), "rows": rows}, indent=1))

    # Picture: stage 2 marks (green) joined to the detector's (red).
    tiles = []
    for r in real:
        from bones.synth.generate import display

        im = Image.fromarray(display(r["attn"])).convert("RGB").resize((960, 960), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(im)
        for row in scored:
            if row["image"] != r["name"]:
                continue
            a, b = (row["hand_x"] * 2 + 0.5, row["hand_y"] * 2 + 0.5), (row["x"] * 2 + 0.5, row["y"] * 2 + 0.5)
            d.line([a, b], fill=(255, 220, 0), width=1)
            d.ellipse([a[0] - 4, a[1] - 4, a[0] + 4, a[1] + 4], outline=(60, 255, 60), width=2)
            d.ellipse([b[0] - 3, b[1] - 3, b[0] + 3, b[1] + 3], fill=(255, 50, 50))
        d.text((6, 6), r["name"], fill=(255, 255, 255))
        ox, oy = r["offset"]
        tiles.append(im.crop((ox * 2, oy * 2, 960 - ox * 2, 960 - oy * 2)))
    h = 700
    tiles = [t.resize((int(t.width * h / t.height), h)) for t in tiles]
    rows_ = [tiles[:6], tiles[6:]]
    sheet = Image.new("RGB", (max(sum(t.width + 4 for t in rw) for rw in rows_), h * 2), (25, 25, 25))
    for j, rw in enumerate(rows_):
        x = 0
        for t in rw:
            sheet.paste(t, (x, j * h))
            x += t.width + 4
    sheet.save(out / "real_overlay.jpg", quality=88)
    print(f"Wrote {out / 'real_scores.json'} and {out / 'real_overlay.jpg'} (green ring = stage 2 mark, red dot = detector; {PIXEL_MM} mm per pixel)")


def to_annotations(rows: list[dict], real: list[dict], catalog: dict, skip: set[str], max_sigma_mm: float) -> dict:
    """The detector's marks in the stage 2 annotation format, so stage 3 and the fit can use them as they are.

    A mark is kept when the detector says the landmark is in the picture, the catalog lists it for
    that view, and its spread is below ``max_sigma_mm``. Stage 3 knows three confidence grades;
    the spread picks one (its floor is about 2.5 mm, set by the blur of the training targets).
    """
    usual = {p["id"]: set(p["views"]) for p in catalog["points"]}
    by_name = {r["name"]: r for r in real}
    images: dict[str, dict] = {r["name"]: {"points": {}, "lines": {}, "notVisible": []} for r in real}
    for row in rows:
        r = by_name[row["image"]]
        pid = row["landmark"]
        if pid in skip or row["view"] not in usual[pid] or row["present"] < 0.5 or row["sigma_mm"] > max_sigma_mm:
            continue
        f, (ox, oy) = r["factor"], r["offset"]
        grade = "approx" if row["sigma_mm"] <= 3.5 else "guess"
        images[row["image"]]["points"][pid] = {
            "x": round((row["x"] - ox) * f + (f - 1) / 2, 1), "y": round((row["y"] - oy) * f + (f - 1) / 2, 1),
            "confidence": grade, "updated": "detector", "sigma_mm": round(row["sigma_mm"], 2),
        }
    return {"version": 1, "catalogVersion": catalog["version"], "updated": "detector", "source": "bones-detect annotate", "images": images}


def cmd_annotate(args) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ids = T.load_model(Path(args.model), device)
    catalog = json.loads(CATALOG.read_text())
    real = T.load_real(Path(args.stage1), Path("/nonexistent"))
    ann = to_annotations(T.score_real(model, real, ids, device), real, catalog, set(args.skip), args.max_sigma_mm)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(ann, indent=1))
    n = sum(len(v["points"]) for v in ann["images"].values())
    print(f"Wrote {n} marks on {len(ann['images'])} films to {args.out} (points only: no shaft lines, no sesamoids)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--data", default="data/synth/t1")
    p.add_argument("--out", default="data/detect/v1")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("eval")
    p.add_argument("--model", default="data/detect/v1/model.pt")
    p.set_defaults(func=cmd_eval)
    p = sub.add_parser("annotate", help="write the detector's marks in the stage 2 annotation format")
    p.add_argument("--model", default="data/detect/v1/model.pt")
    p.add_argument("--stage1", default="data/stage1")
    p.add_argument("--out", default="data/detect/v1/annotations_auto.json")
    p.add_argument("--skip", nargs="*", default=[], help="landmark ids to leave out")
    p.add_argument("--max-sigma-mm", type=float, default=6.0)
    p.set_defaults(func=cmd_annotate)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
