"""Run the landmark detector and the 3D fit on the Utah ankle arthrodesis set and score against CT.

Data: https://hive.utah.edu/records/fmfxm-02c03 (CC BY), unpacked in data/ct/utah-arthrodesis/.
Only the untreated limbs are used: three standing films each (AP, mortise, lateral) and CT
surface models of the tibia, talus and calcaneus.

  uv run python scripts/utah_eval.py prep      # films -> attenuation images and a stage 1 style manifest per subject
  uv run python scripts/utah_eval.py detect    # detector -> annotations.json and an overlay per subject
  uv run python scripts/utah_eval.py fit       # stage 3 geometry, atlas fit, surface distance to the CT bones
  uv run python scripts/utah_eval.py report    # table over all subjects

No hand marks are used anywhere: the films go in, bone surfaces come out, and the CT is only
used for scoring. Films have no source distance in their headers; 1000 mm is assumed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

SRC = Path("data/ct/utah-arthrodesis/Hive_Tibiotalar_Arthrodesis_Biomechanics")
WORK = Path("data/ct/utah-arthrodesis/work")
VIEW_FILES = (("ap", "AP"), ("oblique", "Mortise"), ("lateral", "Lateral"))
ASSUMED_SID_MM = 1000.0
BONES3 = ("tibia", "talus", "calcaneus")
TIBIA_DISTAL_MM = 40.0  # compare the tibia only this far above its lower end (the atlas tibia is a stump)


def subjects() -> list[tuple[str, str]]:
    """(subject number, side of the untreated limb)."""
    out = []
    for d in sorted(SRC.glob("AD_*")):
        n = d.name.split("_")[1]
        ct = next(d.glob("NonAD_*Ankle.nii.gz"))
        out.append((n, "left" if "Left" in ct.name else "right"))
    return out


# ----- prep ---------------------------------------------------------------------------------
def to_attenuation(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Processed film values (bone bright) -> rough attenuation (0 = air) and pixel labels.

    The contrast curve is unknown, so this is a straight line from the background level to the
    bright end, scaled to the range the project's own films have (about 4.5 at the densest part).
    The detector and the fit both normalise brightness, so only the shape matters.
    """
    v = v.astype(np.float32)
    valid = v > 0  # zero = padding outside the film
    hist, edges = np.histogram(v[valid], bins=512)
    cum = np.cumsum(hist) / hist.sum()
    lower = cum <= 0.6  # the background is the big flat dark area
    air = edges[np.argmax(np.where(lower, hist, 0))] + (edges[1] - edges[0]) / 2
    top = np.percentile(v[valid], 99.5)
    attn = np.clip((v - air) / max(top - air, 1.0), 0, None) * 4.5
    body = ndi.binary_opening(attn > 0.35, iterations=3)
    lab, n = ndi.label(body)
    if n:
        sizes = ndi.sum(body, lab, range(1, n + 1))
        body = ndi.binary_fill_holes(lab == 1 + int(np.argmax(sizes)))
    labels = np.where(~valid, 0, np.where(body, 2, 1)).astype(np.uint8)
    attn[~valid] = np.nan
    return attn, labels


def cmd_prep(args) -> None:
    for n, side in subjects():
        root = WORK / n
        s1 = root / "data/stage1"
        (s1 / "images").mkdir(parents=True, exist_ok=True)
        (s1 / "masks").mkdir(exist_ok=True)
        if not (root / "catalog").exists():
            (root / "catalog").symlink_to(Path("catalog").resolve())
        recs = []
        for i, (code, fname) in enumerate(VIEW_FILES, 1):
            f = SRC / f"AD_{n}" / f"NonAD_{n}_{side.capitalize()}_{fname}.tif"
            if not f.exists():
                continue
            with tifffile.TiffFile(f) as tf:
                page = tf.pages[0]
                num, den = page.tags["XResolution"].value
                spacing = den / num  # mm per pixel (ImageJ unit=mm)
                v = page.asarray()
            if side == "left":
                v = v[:, ::-1]  # canonical: every limb looks like a right one
            attn, labels = to_attenuation(v)
            name = f"{side}-ankle-{i}-{code}_U{n}"
            tifffile.imwrite(s1 / "images" / f"{name}.attn.tif", attn.astype(np.float32), compression="zlib")
            Image.fromarray(labels).save(s1 / "masks" / f"{name}.labels.png")
            h, w = v.shape
            recs.append({
                "name": name, "id": f"U{n}", "source": str(f),
                "exam": {"key": f"{side}-ankle", "side": side, "part": "ankle"},
                "view": {"code": code, "label": fname},
                "geometry": {"rows": h, "cols": w, "pixel_spacing_mm": [spacing, spacing], "imager_pixel_spacing_mm": [spacing, spacing],
                             "source_to_detector_mm": ASSUMED_SID_MM, "note": "source distance assumed; not in the file"},
                "central_ray": {"value_px": [(w - 1) / 2, (h - 1) / 2], "sigma_px": [15 / spacing, 15 / spacing], "method": "image centre"},
                "canonical": {"mirrored": side == "left", "matrix_canonical_from_original": [[-1.0, 0, w - 1.0], [0, 1.0, 0], [0, 0, 1.0]] if side == "left" else np.eye(3).tolist()},
                "outputs": {"attenuation": f"images/{name}.attn.tif", "labels": f"masks/{name}.labels.png"},
            })
        (s1 / "manifest.json").write_text(json.dumps({"stage": 1, "images": recs}, indent=1))
        print(f"subject {n} ({side}): {len(recs)} films, {recs[0]['geometry']['pixel_spacing_mm'][0]:.3f} mm per pixel")


# ----- detect -------------------------------------------------------------------------------
def confidence(sigma_mm: float) -> str | None:
    """The detector's spread -> the hand-marking confidence level stage 3 understands."""
    if sigma_mm <= 1.5:
        return "sure"
    if sigma_mm <= 4.0:
        return "approx"
    if sigma_mm <= 10.0:
        return "guess"
    return None


def cmd_detect(args) -> None:
    import torch

    from bones.detect import train as T
    from bones.synth.generate import display

    device = args.device
    model, ids = T.load_model(Path(args.model), device)
    epoch = torch.load(args.model, map_location="cpu", weights_only=True)["epoch"]
    catalog = json.loads(Path("catalog/landmarks.json").read_text())
    usual = {p["id"]: set(p["views"]) for p in catalog["points"]}
    tiles = []
    for n, side in subjects():
        root = WORK / n
        real = T.load_real(root / "data/stage1", root / "none.json")
        rows = T.score_real(model, real, ids, device)
        ann: dict = {"version": 1, "detector_epoch": epoch, "images": {}}
        kept = dropped = 0
        for r in real:
            f, (ox, oy) = r["factor"], r["offset"]
            pts = {}
            for row in rows:
                if row["image"] != r["name"]:
                    continue
                conf = confidence(row["sigma_mm"])
                if row["present"] < 0.5 or conf is None or r["view"] not in usual[row["landmark"]]:
                    dropped += 1
                    continue
                pts[row["landmark"]] = {"x": (row["x"] - ox) * f + (f - 1) / 2, "y": (row["y"] - oy) * f + (f - 1) / 2,
                                        "confidence": conf, "sigma_mm": row["sigma_mm"], "present": row["present"]}
                kept += 1
            ann["images"][r["name"]] = {"points": pts, "lines": {}}
            im = Image.fromarray(display(r["attn"])).convert("RGB").resize((960, 960), Image.Resampling.LANCZOS)
            d = ImageDraw.Draw(im)
            colour = {"sure": (60, 255, 60), "approx": (255, 220, 0), "guess": (255, 80, 80)}
            for pid, p in pts.items():
                x, y = ((p["x"] - (f - 1) / 2) / f + ox) * 2 + 0.5, ((p["y"] - (f - 1) / 2) / f + oy) * 2 + 0.5
                d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=colour[p["confidence"]], width=2)
                d.text((x + 6, y - 5), pid.replace("tibia_", "tib_").replace("talus_", "tal_"), fill=(255, 255, 255))
            d.text((ox * 2 + 6, oy * 2 + 6), r["name"], fill=(255, 255, 255))
            tiles.append(im.crop((ox * 2, oy * 2, 960 - ox * 2, 960 - oy * 2)))
        (root / "data/stage2").mkdir(parents=True, exist_ok=True)
        (root / "data/stage2/annotations.json").write_text(json.dumps(ann, indent=1))
        print(f"subject {n}: kept {kept} detections, dropped {dropped}")
    h = 760
    tiles = [t.resize((int(t.width * h / t.height), h)) for t in tiles]
    for k in range(0, len(tiles), 6):
        row = tiles[k : k + 6]
        sheet = Image.new("RGB", (sum(t.width + 4 for t in row), h), (25, 25, 25))
        x = 0
        for t in row:
            sheet.paste(t, (x, 0))
            x += t.width + 4
        sheet.save(WORK / f"detect_overlay_{k // 6}.jpg", quality=88)
    print(f"detector checkpoint: epoch {epoch}; overlays in {WORK} (green = tight, yellow = approximate, red = loose)")


# ----- fit and score ------------------------------------------------------------------------
def _icp_rigid(src: np.ndarray, tree: cKDTree, dst: np.ndarray, R: np.ndarray, t: np.ndarray, scale: bool, iters: int = 80):
    from bones.fit.ct_talus import similarity

    s = 1.0
    for _ in range(iters):
        d, j = tree.query(s * src @ R.T + t)
        keep = d <= np.quantile(d, 0.9)
        s, R, t = similarity(src[keep], dst[j[keep]], scale)
    return s, R, t


def _pca_starts(a: np.ndarray, b: np.ndarray):
    axes = lambda x: np.linalg.eigh(np.cov((x - x.mean(0)).T))[1][:, ::-1]
    Va, Vb = axes(a), axes(b)
    for signs in itertools.product([1, -1], repeat=3):
        R0 = Vb @ np.diag(signs) @ Va.T
        if np.linalg.det(R0) > 0:
            yield R0, b.mean(0) - R0 @ a.mean(0)


def surface_distance(model_v: np.ndarray, ct_pts: np.ndarray, scale: bool, start=None, one_way: bool = False) -> dict:
    """Align a model bone to the CT bone (ICP, with or without a size change) and measure the gap."""
    tree = cKDTree(ct_pts)
    rng = np.random.default_rng(0)
    src = model_v[rng.choice(len(model_v), min(6000, len(model_v)), replace=False)]
    best = None
    for R0, t0 in ([start] if start is not None else _pca_starts(model_v, ct_pts)):
        s, R, t = _icp_rigid(src, tree, ct_pts, R0, t0, scale)
        d, _ = tree.query(s * model_v @ R.T + t)
        if best is None or np.median(d) < best[0]:
            best = (float(np.median(d)), s, R, t, d)
    _, s, R, t, d = best
    if not one_way:
        back, _ = cKDTree(s * model_v @ R.T + t).query(ct_pts[:: max(1, len(ct_pts) // 20000)])
        d = np.r_[d, back]
    return {"median_mm": float(np.median(d)), "mean_mm": float(d.mean()), "p95_mm": float(np.percentile(d, 95)), "scale": float(s), "R": R, "t": t}


def ct_bones(n: str, side: str) -> dict[str, np.ndarray]:
    """Dense surface samples of the CT bones, mirrored to look like a right limb."""
    import trimesh

    out = {}
    for b in BONES3:
        m = trimesh.load(SRC / f"AD_{n}" / f"NonAD_{n}_{side.capitalize()}_{b.capitalize()}.stl")
        pts = np.asarray(m.sample(120000, seed=0)) if hasattr(m, "sample") else np.asarray(m.vertices)
        if side == "left":
            pts = pts * np.array([-1.0, 1.0, 1.0])
        out[b] = pts
    return out


def score_meshes(meshes: dict, ct: dict[str, np.ndarray]) -> dict:
    res = {}
    for scale in (False, True):
        key = "shape_only" if scale else "true_size"
        tal = surface_distance(meshes["talus"][0], ct["talus"], scale)
        cal = surface_distance(meshes["calcaneus"][0], ct["calcaneus"], scale)
        tv = meshes["tibia"][0]
        low = tv[tv[:, 2] <= tv[:, 2].min() + TIBIA_DISTAL_MM]
        # The CT tibia is much longer than the atlas stump: start from where the talus landed, compare one way.
        tib = surface_distance(low, ct["tibia"], scale, start=(tal["R"], tal["t"] + (tal["scale"] - 1) * 0), one_way=True)
        res[key] = {b: {k: round(v, 3) for k, v in r.items() if k not in ("R", "t")} for b, r in (("tibia", tib), ("talus", tal), ("calcaneus", cal))}
    return res


def cmd_fit(args) -> None:
    import torch

    from bones.fit import fit as F
    from bones.fit.render import load_bones
    from bones.fit.scene import load_side

    todo = [s for s in subjects() if not args.only or s[0] in args.only]
    for n, side in todo:
        root = WORK / n
        out = root / f"result_{args.mode}.json"
        if out.exists() and not args.force:
            print(f"subject {n}: already done")
            continue
        t0 = time.time()
        ct = ct_bones(n, side)
        s, prob, theta = load_side(side, 2.0, root)
        st = F.build_state(s, load_bones(Path("data/atlas")))
        names = [v.view.name for v in st.views]
        stage3_scale = float(torch.exp(st.params["log_scale"]))
        # Baselines: the atlas mean at its own size, and at the size stage 3 worked out from the landmarks.
        with torch.no_grad():
            st.params["log_scale"].fill_(0.0)
            mean = score_meshes(F.bone_meshes(st, step=1), ct)
            st.params["log_scale"].fill_(math.log(stage3_scale))
        landmark = score_meshes(F.bone_meshes(st, step=1), ct)
        before = F.scores(st)
        (root / "overlays").mkdir(exist_ok=True)
        F.fit_side(st, log=lambda m: None, mode=args.mode)
        after = F.scores(st)
        for i, nm in enumerate(names):
            F.overlay_png(st, i, root / "overlays" / f"{nm}_{args.mode}.png")
        fitted = score_meshes(F.bone_meshes(st, step=1), ct)
        ann = json.loads((root / "data/stage2/annotations.json").read_text())
        rec = {
            "subject": n, "side": side, "mode": args.mode, "views": names, "detector_epoch": ann.get("detector_epoch"),
            "landmarks_used": {k: len(v["points"]) for k, v in ann["images"].items()},
            "scale_stage3": round(stage3_scale, 4), "scale_fitted": round(float(torch.exp(st.params["log_scale"])), 4),
            "correlation_before": [round(x, 3) for x in before], "correlation_after": [round(x, 3) for x in after],
            "atlas_mean": mean, "landmarks_only": landmark, "fitted": fitted, "seconds": round(time.time() - t0),
        }
        out.write_text(json.dumps(rec, indent=1))
        f, m = fitted["true_size"], mean["true_size"]
        print(f"subject {n} ({side}): scale {stage3_scale:.3f} -> {rec['scale_fitted']:.3f}; correlation {np.mean(before):.3f} -> {np.mean(after):.3f}; "
              + "; ".join(f"{b} {f[b]['median_mm']:.2f} mm (mean atlas {m[b]['median_mm']:.2f})" for b in BONES3) + f"  [{rec['seconds']} s]", flush=True)


def cmd_report(args) -> None:
    recs = [json.loads(p.read_text()) for p in sorted(WORK.glob(f"*/result_{args.mode}.json"))]
    if not recs:
        raise SystemExit("no results yet")
    print(f"{len(recs)} ankles, mode {args.mode}, detector epoch {sorted({r['detector_epoch'] for r in recs})}")
    for metric in ("true_size", "shape_only"):
        print(f"\nMedian surface distance to the CT bone, mm ({metric.replace('_', ' ')}); mean over ankles [min to max]")
        for stage in ("atlas_mean", "landmarks_only", "fitted"):
            cells = []
            for b in BONES3:
                x = np.array([r[stage][metric][b]["median_mm"] for r in recs])
                cells.append(f"{b} {x.mean():.2f} [{x.min():.2f} to {x.max():.2f}]")
            print(f"  {stage:15s} " + "   ".join(cells))
    print("\nPer ankle (fitted, true size): median mm, and whether it beat the atlas mean")
    for r in recs:
        f, m = r["fitted"]["true_size"], r["atlas_mean"]["true_size"]
        print(f"  {r['subject']} {r['side']:5s} scale {r['scale_fitted']:.3f}  " + "  ".join(
            f"{b} {f[b]['median_mm']:.2f} ({'better' if f[b]['median_mm'] < m[b]['median_mm'] else 'worse'} than {m[b]['median_mm']:.2f})" for b in BONES3)
            + f"  corr {np.mean(r['correlation_before']):.2f}->{np.mean(r['correlation_after']):.2f}")
    wins = sum(r["fitted"]["true_size"][b]["median_mm"] < r["atlas_mean"]["true_size"][b]["median_mm"] for r in recs for b in BONES3)
    print(f"\nFitted bone closer to the CT than the atlas mean in {wins} of {len(recs) * 3} bone comparisons (true size)")
    (WORK / f"summary_{args.mode}.json").write_text(json.dumps(recs, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep").set_defaults(func=cmd_prep)
    p = sub.add_parser("detect")
    p.add_argument("--model", default="data/detect/v1/model.pt")
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=cmd_detect)
    p = sub.add_parser("fit")
    p.add_argument("--mode", default="conservative", choices=["conservative", "full", "conservative-free-size"])
    p.add_argument("--only", nargs="*")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_fit)
    p = sub.add_parser("report")
    p.add_argument("--mode", default="conservative")
    p.set_defaults(func=cmd_report)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
