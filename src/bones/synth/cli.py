"""Simulated X-rays with known landmark positions, for training a landmark detector.

Usage:
  uv run bones-synth generate --per-foot 12            # data/synth/v0/: images + labels.json
  uv run bones-synth generate --cases 001 002 --per-foot 6 --out data/synth/try
  uv run bones-synth compare                           # real films next to simulated ones

Everything written is derived from BoneHub/vsd-feet-seg (CC BY-NC-SA 4.0: non-commercial use,
credit the authors, share alike).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image, ImageDraw

from bones.atlas import feet
from bones.sheets import stack, strip
from bones.stage3.geometry import NOMINAL_VIEWS
from bones.synth import generate as G
from bones.synth import pose as P
from bones.synth.volume import EXCLUDED_CASES, load_feet

CATALOG = Path("catalog/landmarks.json")
COMPARE_PIXEL_MM = 0.45
LICENSE = (
    "Derived from BoneHub/vsd-feet-seg (doi:10.57967/hf/10470; Fischer 2023, Scientific Data 10:763). CC BY-NC-SA 4.0."
)


def cmd_generate(args) -> None:
    catalog = json.loads(CATALOG.read_text())
    groups = {i["id"]: i["group"] for i in catalog["points"] + catalog["lines"]}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "previews").mkdir(exist_ok=True)
    records = []
    t_start = time.time()
    for case in args.cases or [c for c in feet.cases() if c not in EXCLUDED_CASES]:
        t0 = time.time()
        volumes = load_feet(case)
        print(f"{case}: {len(volumes)} feet isolated in {time.time() - t0:.0f} s")
        for fv in volumes:
            rng = np.random.default_rng([args.seed, int(case), fv.foot.side == "left"])
            src = G.to_source(fv, device)
            for i in range(args.per_foot):
                key = G.VIEW_KEYS[i % len(G.VIEW_KEYS)]
                if args.scan_posture:
                    (vol, pfv), turn = G.scan_posture(src), 0.0
                else:
                    vol, pfv, turn = G.posed(src, rng.normal(*G.FLEXION_DEG[NOMINAL_VIEWS[key]["body"]]))
                view = G.sample_view(pfv, key, groups, rng, args.pixel_mm)
                attn, beam = G.render_view(vol, pfv, view, rng)
                attn = attn.cpu().numpy()
                name = f"{fv.key}_{key}_{i:03d}"
                tifffile.imwrite(out / "images" / f"{name}.attn.tif", attn.astype(np.float16), compression="zlib")
                lab = G.labels(pfv, view, catalog)
                if i < args.previews:
                    draw_marks(G.display(attn), lab).save(out / "previews" / f"{name}.jpg", quality=88)
                records.append(
                    {
                        "name": name,
                        "case": fv.foot.case,
                        "side": fv.foot.side,
                        "mirrored": fv.foot.side == "left",
                        "missing_bones": [b for b in feet.BONES if b not in fv.foot.bones],
                        "view_key": key,
                        "image": f"images/{name}.attn.tif",
                        "rows": view.shape[0],
                        "cols": view.shape[1],
                        "pixel_mm": view.pixel_mm,
                        "sid_mm": G.SID_MM,
                        "principal_point_mm": view.principal_mm.round(3).tolist(),
                        "cam_from_world": view.cam_from_world.round(6).tolist(),
                        "flexion_deg": round(P.flexion_deg(pfv.foot.r_leg, pfv.foot.r_foot), 2),
                        "ankle_turned_deg": round(turn, 2),
                        **view.params,
                        **beam,
                        **lab,
                    }
                )
            del src
    meta = {
        "about": "Simulated X-rays (attenuation in nepers, 0 = open air) of CT feet, with true landmark pixel positions "
        "(x = column, y = row, origin at the center of the top-left pixel). Left feet are mirrored to right.",
        "license": LICENSE,
        "catalog_version": catalog["version"],
        "seed": args.seed,
        "images": records,
    }
    (out / "labels.json").write_text(json.dumps(meta))
    dt = time.time() - t_start
    print(f"{len(records)} images in {out} ({dt:.0f} s, {dt / max(len(records), 1):.2f} s per image including loading)")


def draw_marks(gray: np.ndarray, lab: dict, only_usual: bool = True, radius: int = 4) -> Image.Image:
    im = Image.fromarray(gray).convert("RGB")
    d = ImageDraw.Draw(im)
    for p in lab["points"].values():
        if p.get("in_field", True) and (p.get("usual", True) or not only_usual):
            d.ellipse(
                [p["x"] - radius, p["y"] - radius, p["x"] + radius, p["y"] + radius], outline=(255, 60, 60), width=2
            )
    for ln in lab.get("lines", {}).values():
        if ln.get("usual", True) or not only_usual:
            d.line([*ln["p0"], *ln["p1"]], fill=(60, 200, 255), width=2)
    return im


def cmd_compare(args) -> None:
    """One row per view: the real right-side film with the stage 2 marks, then simulated films."""
    synth = Path(args.synth)
    meta = json.loads((synth / "labels.json").read_text())
    manifest = json.loads(Path("data/stage1/manifest.json").read_text())
    ann = json.loads(Path("data/stage2/annotations.json").read_text())["images"]
    strips, stats = [], []
    for key in G.VIEW_KEYS:
        tiles = []
        for rec in manifest["images"]:
            if rec["exam"]["side"] != args.side or f"{rec['exam']['part']}-{rec['view']['code']}" != key:
                continue
            attn = tifffile.imread(Path("data/stage1") / rec["outputs"]["attenuation"])
            f = max(1, round(COMPARE_PIXEL_MM / rec["geometry"]["imager_pixel_spacing_mm"][0]))
            small = (
                np.nan_to_num(attn)[: attn.shape[0] // f * f, : attn.shape[1] // f * f]
                .reshape(attn.shape[0] // f, f, attn.shape[1] // f, f)
                .mean((1, 3))
            )
            marks = ann.get(rec["name"], {"points": {}, "lines": {}})
            lab = {
                "points": {k: {"x": v["x"] / f, "y": v["y"] / f} for k, v in marks["points"].items()},
                "lines": {
                    k: {"p0": [c / f for c in v["p0"]], "p1": [c / f for c in v["p1"]]}
                    for k, v in marks.get("lines", {}).items()
                },
            }
            tiles.append(("real " + key, draw_marks(G.display(small), lab)))
            stats.append((key, "real", small))
        picks = [r for r in meta["images"] if r["view_key"] == key][: args.n]
        for r in picks:
            a = tifffile.imread(synth / r["image"]).astype(np.float32)
            tiles.append(
                (
                    f"{r['case']} {r['side'][0]} gain {r['bone_gain']:.1f}",
                    draw_marks(G.display(a, sharpen=args.sharpen), r),
                )
            )
            stats.append((key, "synth", a))
        strips.append(
            strip(
                [t for _, t in tiles],
                520,
                [label for label, _ in tiles],
                header=22,
                gap=6,
                resample=Image.Resampling.LANCZOS,
            )
        )
    dest = Path(args.out or synth / "compare.jpg")
    stack(strips).save(dest, quality=88)
    print(f"Wrote {dest}")
    print("Attenuation through the anatomy (nepers): median / 99th percentile")
    for key in G.VIEW_KEYS:
        for kind in ("real", "synth"):
            vals = [
                np.percentile(a[a > 0.05], [50, 99])
                for k, s, a in stats
                if k == key and s == kind and (a > 0.05).sum() > 100
            ]
            if vals:
                m = np.mean(vals, axis=0)
                print(f"  {key:14s} {kind:5s} {m[0]:.2f} / {m[1]:.2f}   ({len(vals)} images)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("generate", help="render simulated films with landmark labels")
    p.add_argument("--out", default="data/synth/v0")
    p.add_argument("--cases", nargs="*", help="case numbers such as 001 (default: all but the excluded 025)")
    p.add_argument("--per-foot", type=int, default=12, help="images per foot, cycling through the six views")
    p.add_argument("--pixel-mm", type=float, default=0.45, help="pixel size in mm")
    p.add_argument("--previews", type=int, default=6, help="marked preview pictures to save per foot")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--scan-posture",
        action="store_true",
        help="leave each foot as it was scanned (pointed) instead of bending the ankle",
    )
    p.set_defaults(func=cmd_generate)
    p = sub.add_parser("compare", help="contact sheet of real and simulated films")
    p.add_argument("--synth", default="data/synth/v0")
    p.add_argument("--side", default="right", choices=("left", "right"))
    p.add_argument("-n", type=int, default=3, help="simulated films per view")
    p.add_argument("--sharpen", type=float, default=0.0, help="edge boost for the simulated pictures")
    p.add_argument("--out")
    p.set_defaults(func=cmd_compare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
