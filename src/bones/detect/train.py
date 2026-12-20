"""Train the landmark detector on simulated films and score it on the real ones.

Training sees only simulated films (``bones-synth generate``). Because those are softer and
cleaner than real films, every batch is roughed up on the GPU: turned, scaled and shifted,
cropped by a tilted collimator, pushed through a random contrast curve with a clipped bright
end, edge-enhanced, blurred and given noise.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
import torch.nn.functional as F

from bones.detect.model import CANVAS, PIXEL_MM, VIEWS, Detector, _blur, decode, prepare

TARGET_SIGMA_PX = 2.0
VAL_CASES = ("026", "027", "028")


def landmark_ids(catalog: dict[str, Any], recs: list[dict[str, Any]]) -> list[str]:
    """Catalog points the simulated films have labels for (the scans don't label the sesamoids)."""
    seen = set().union(*(r["points"].keys() for r in recs))
    return [p["id"] for p in catalog["points"] if p["id"] in seen]


def read_labels(root: Path) -> list[dict[str, Any]]:
    """Film records from ``root/labels.json``, or from every ``root/*/labels.json`` (a set rendered in parts)."""
    files = [root / "labels.json"] if (root / "labels.json").exists() else sorted(root.glob("*/labels.json"))
    if not files:
        raise SystemExit(f"no labels.json under {root}")
    return [{**r, "image": str(f.parent / r["image"])} for f in files for r in json.loads(f.read_text())["images"]]


def load_synth(recs: list[dict[str, Any]], ids: list[str]) -> dict[str, Any]:
    n = len(recs)
    img = torch.zeros(n, CANVAS, CANVAS, dtype=torch.float16)
    xy = torch.zeros(n, len(ids), 2)
    ok = torch.zeros(n, len(ids), dtype=torch.bool)
    for i, r in enumerate(recs):
        if abs(r["pixel_mm"] - PIXEL_MM) > 1e-6:
            raise SystemExit(
                f"{r['image']} is at {r['pixel_mm']} mm per pixel; the detector needs --pixel-mm {PIXEL_MM}"
            )
        a = tifffile.imread(r["image"])
        oy, ox = (CANVAS - a.shape[0]) // 2, (CANVAS - a.shape[1]) // 2  # centered on the canvas
        img[i, oy : oy + a.shape[0], ox : ox + a.shape[1]] = torch.from_numpy(a)
        for j, pid in enumerate(ids):
            p = r["points"].get(pid)
            if p is not None:
                xy[i, j] = torch.tensor([p["x"] + ox, p["y"] + oy])
                ok[i, j] = p["in_field"]
    return {
        "img": img,
        "xy": xy,
        "ok": ok,
        "view": torch.tensor([VIEWS.index(r["view_key"]) for r in recs]),
        "val": torch.tensor([r["case"] in VAL_CASES for r in recs]),
    }


def augment(
    img: torch.Tensor, xy: torch.Tensor, ok: torch.Tensor, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """img (B, 1, C, C) attenuation with the film centered, xy (B, L, 2) canvas pixels, ok (B, L)."""
    B, dev = img.shape[0], img.device
    u = lambda lo, hi, *shape: torch.rand(*(shape or (B,)), device=dev, generator=gen) * (hi - lo) + lo
    # Geometry: output = c_out + s R (input - c_in).
    th, s = u(-25, 25) * math.pi / 180, u(0.85, 1.2)
    c_in, c_out = torch.full((B, 2), (CANVAS - 1) / 2, device=dev), (CANVAS - 1) / 2 + u(-45, 45, B, 2)
    cos, sin = torch.cos(th) * s, torch.sin(th) * s
    R = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)  # (B, 2, 2)
    grid_out = torch.stack(
        torch.meshgrid(torch.arange(CANVAS, device=dev), torch.arange(CANVAS, device=dev), indexing="xy"), -1
    ).float()
    src = (
        torch.einsum("bij,bhwj->bhwi", torch.linalg.inv(R), grid_out[None] - c_out[:, None, None]) + c_in[:, None, None]
    )
    out = F.grid_sample(img, (2 * src + 1) / CANVAS - 1, mode="bilinear", padding_mode="zeros", align_corners=False)
    xy = torch.einsum("bij,blj->bli", R, xy - c_in[:, None]) + c_out[:, None]

    # Collimator: keep a tilted rectangle around the canvas center (half the films).
    phi = u(-12, 12) * math.pi / 180
    half = u(120, 235, B, 2)
    half[u(0, 1) < 0.5] = 1e4
    d = grid_out[None] - (CANVAS / 2 + u(-25, 25, B, 2))[:, None, None]
    a_, b_ = torch.cos(phi)[:, None, None], torch.sin(phi)[:, None, None]
    inside = ((d[..., 0] * a_ + d[..., 1] * b_).abs() < half[:, 0, None, None]) & (
        (-d[..., 0] * b_ + d[..., 1] * a_).abs() < half[:, 1, None, None]
    )
    out = out * inside[:, None]
    xi, yi = xy[..., 0].round().long().clamp(0, CANVAS - 1), xy[..., 1].round().long().clamp(0, CANVAS - 1)
    in_canvas = (xy[..., 0] > 3) & (xy[..., 0] < CANVAS - 4) & (xy[..., 1] > 3) & (xy[..., 1] < CANVAS - 4)
    ok = ok & in_canvas & inside[torch.arange(B, device=dev)[:, None], yi, xi]

    # Film look.
    top = out.flatten(1).amax(1).clamp(min=1e-3)[:, None, None, None]
    cap = torch.where(u(0, 1) < 0.5, u(0.4, 1.0), torch.ones(B, device=dev))[:, None, None, None]
    out = torch.minimum(out, cap * top)  # the real films' bright end is clipped
    out = top * cap * (out / (top * cap)) ** u(0.35, 1.5)[:, None, None, None]
    amount = u(0, 2.5)[:, None, None, None]
    out = torch.where((u(0, 1) < 0.3)[:, None, None, None], _blur(out, 1.0), out)  # some films are softer still
    edge = torch.where((u(0, 1) < 0.5)[:, None, None, None], _blur(out, 1.5), _blur(out, 3.5))
    out = (out + amount * (out - edge)).clamp(min=0)  # edge enhancement
    noise = torch.randn(out.shape, device=dev, generator=gen) * (u(0, 0.03)[:, None, None, None] * top)
    out = (out + noise * (out > 0.02)).clamp(min=0)  # open air stays flat, as in the real films
    return out, xy, ok


def targets(xy: torch.Tensor) -> torch.Tensor:
    """Normalized Gaussian maps (B, L, C*C)."""
    ax = torch.arange(CANVAS, device=xy.device, dtype=torch.float32)
    gx = torch.exp(-0.5 * ((ax[None, None] - xy[..., 0:1]) / TARGET_SIGMA_PX) ** 2)
    gy = torch.exp(-0.5 * ((ax[None, None] - xy[..., 1:2]) / TARGET_SIGMA_PX) ** 2)
    t = (gy[..., :, None] * gx[..., None, :]).flatten(2)
    return t / t.sum(-1, keepdim=True).clamp(min=1e-9)


def loss_fn(
    maps: torch.Tensor, present: torch.Tensor, xy: torch.Tensor, ok: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    logp = maps.flatten(2).float().log_softmax(-1)
    ce = -(targets(xy) * logp).sum(-1)
    where = (ce * ok).sum() / ok.sum().clamp(min=1)
    there = F.binary_cross_entropy_with_logits(present.float(), ok.float())
    return where, there


@torch.no_grad()
def predict(model: Detector, attn: torch.Tensor, view: torch.Tensor) -> dict[str, torch.Tensor]:
    with torch.autocast("cuda", enabled=attn.is_cuda):
        maps, present = model(prepare(attn), view)
    xy, spread, peak = decode(maps)
    return {"xy": xy, "spread_px": spread, "peak": peak, "present": present.float().sigmoid()}


def load_real(stage1: Path, annotations: Path | None = None) -> list[dict[str, Any]]:
    """The real films shrunk to the detector's pixel size, with any stage 2 marks in the same pixels."""
    manifest = json.loads((stage1 / "manifest.json").read_text())
    ann = json.loads(annotations.read_text())["images"] if annotations else {}
    out = []
    for rec in manifest["images"]:
        attn = np.nan_to_num(tifffile.imread(stage1 / rec["outputs"]["attenuation"]))
        f = int(round(PIXEL_MM / rec["geometry"]["pixel_spacing_mm"][0]))
        h, w = attn.shape[0] // f, attn.shape[1] // f
        small = attn[: h * f, : w * f].reshape(h, f, w, f).mean((1, 3))
        canvas = np.zeros((CANVAS, CANVAS), np.float32)
        oy, ox = (CANVAS - h) // 2, (CANVAS - w) // 2
        canvas[oy : oy + h, ox : ox + w] = small
        marks = ann.get(rec["name"], {}).get("points", {})
        out.append(
            {
                "name": rec["name"],
                "side": rec["exam"]["side"],
                "view": f"{rec['exam']['part']}-{rec['view']['code']}",
                "attn": canvas,
                "factor": f,
                "offset": (ox, oy),
                # Pixel centers: big pixel x covers small pixel (x - (f - 1) / 2) / f.
                "marks": {
                    k: {
                        "xy": ((v["x"] - (f - 1) / 2) / f + ox, (v["y"] - (f - 1) / 2) / f + oy),
                        "confidence": v["confidence"],
                    }
                    for k, v in marks.items()
                },
            }
        )
    return out


@torch.no_grad()
def score_real(model: Detector, real: list[dict[str, Any]], ids: list[str], device: str) -> list[dict[str, Any]]:
    """One row per film and landmark: the prediction and, where there is a stage 2 mark, its distance from it."""
    model.eval()
    attn = torch.tensor(np.stack([r["attn"] for r in real]), device=device)[:, None]
    view = torch.tensor([VIEWS.index(r["view"]) for r in real], device=device)
    pred = predict(model, attn, view)
    rows = []
    for i, r in enumerate(real):
        for j, pid in enumerate(ids):
            x, y = pred["xy"][i, j].tolist()
            row = {
                "image": r["name"],
                "view": r["view"],
                "side": r["side"],
                "landmark": pid,
                "x": x,
                "y": y,
                "sigma_mm": float(pred["spread_px"][i, j]) * PIXEL_MM,
                "present": float(pred["present"][i, j]),
            }
            if pid in r["marks"]:
                mx, my = r["marks"][pid]["xy"]
                row |= {
                    "hand_x": mx,
                    "hand_y": my,
                    "confidence": r["marks"][pid]["confidence"],
                    "error_mm": math.hypot(x - mx, y - my) * PIXEL_MM,
                }
            rows.append(row)
    return rows


def grade(sigma_mm: float, approx_mm: float, guess_mm: float) -> str | None:
    """The stage 2 confidence grade for a spread, or None if it is too wide to use.

    There is no "sure": the blur of the training targets alone gives a spread of about 2.5 mm.
    """
    if sigma_mm > guess_mm:
        return None
    return "approx" if sigma_mm <= approx_mm else "guess"


def usable_marks(
    rows: list[dict[str, Any]], real: list[dict[str, Any]], catalog: dict[str, Any], approx_mm: float, guess_mm: float
) -> list[dict[str, Any]]:
    """Predictions good enough to use as stage 2 marks, with ``x`` and ``y`` in the film's own pixels.

    A prediction is kept when the detector says the landmark is in the picture, the catalog lists it
    for that view, and its spread earns a grade.
    """
    usual = {p["id"]: set(p["views"]) for p in catalog["points"]}
    films = {r["name"]: r for r in real}
    out = []
    for row in rows:
        conf = grade(row["sigma_mm"], approx_mm, guess_mm)
        if row["present"] < 0.5 or conf is None or row["view"] not in usual[row["landmark"]]:
            continue
        f, (ox, oy) = films[row["image"]]["factor"], films[row["image"]]["offset"]
        out.append(
            {**row, "x": (row["x"] - ox) * f + (f - 1) / 2, "y": (row["y"] - oy) * f + (f - 1) / 2, "confidence": conf}
        )
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    e = np.array([r["error_mm"] for r in rows if "error_mm" in r])
    if not len(e):
        return {"n": 0}
    return {
        "n": int(len(e)),
        "median_mm": float(np.median(e)),
        "mean_mm": float(e.mean()),
        "within_2mm": float((e <= 2).mean()),
        "within_5mm": float((e <= 5).mean()),
        "within_10mm": float((e <= 10).mean()),
    }


def train(data: Path, out: Path, epochs: int, batch: int, lr: float, seed: int, catalog: dict[str, Any]) -> None:
    device = "cuda"
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    recs = read_labels(data)
    ids = landmark_ids(catalog, recs)
    t0 = time.time()
    d = load_synth(recs, ids)
    tr, va = (~d["val"]).nonzero()[:, 0], d["val"].nonzero()[:, 0]
    print(
        f"{len(tr)} training and {len(va)} held-out simulated films, {len(ids)} landmarks (loaded in {time.time() - t0:.0f} s)"
    )
    # Any real films with marks are scored after each epoch, as a progress check only.
    stage1, marks = Path("data/stage1"), Path("data/stage2/annotations.json")
    real = load_real(stage1, marks) if (stage1 / "manifest.json").exists() and marks.exists() else []
    model = Detector(len(ids)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(tr) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def batch_of(idx: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (
            d["img"][idx].to(device).float()[:, None],
            d["xy"][idx].to(device),
            d["ok"][idx].to(device),
            d["view"][idx].to(device),
        )

    for epoch in range(epochs):
        model.train()
        perm = tr[torch.randperm(len(tr))]
        run = [0.0, 0.0, 0]
        for b in range(0, len(perm) - batch + 1, batch):
            img, xy, ok, view = batch_of(perm[b : b + batch])
            img, xy, ok = augment(img, xy, ok, gen)
            with torch.autocast("cuda"):
                maps, present = model(prepare(img), view)
            where, there = loss_fn(maps, present, xy, ok)
            opt.zero_grad(set_to_none=True)
            scaler.scale(where + there).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run = [run[0] + float(where), run[1] + float(there), run[2] + 1]
        # Held-out simulated films, unaugmented.
        model.eval()
        errs = []
        for b in range(0, len(va), 32):
            img, xy, ok, view = batch_of(va[b : b + 32])
            p = predict(model, img, view)
            errs.append((torch.linalg.norm(p["xy"] - xy, dim=-1) * PIXEL_MM)[ok].cpu())
        e = torch.cat(errs)
        rs = summarize(score_real(model, real, ids, device)) if real else {}
        entry = {
            "epoch": epoch + 1,
            "loss_where": run[0] / run[2],
            "loss_there": run[1] / run[2],
            "sim_median_mm": float(e.median()),
            "sim_within_5mm": float((e <= 5).float().mean()),
            "real_median_mm": rs.get("median_mm"),
            "real_within_5mm": rs.get("within_5mm"),
            "minutes": (time.time() - t0) / 60,
        }
        log.append(entry)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in entry.items()}), flush=True)
        torch.save(
            {
                "model": model.state_dict(),
                "landmarks": ids,
                "views": VIEWS,
                "pixel_mm": PIXEL_MM,
                "canvas": CANVAS,
                "epoch": epoch + 1,
            },
            out / "model.pt",
        )
        (out / "log.json").write_text(json.dumps(log, indent=1))


def load_model(path: Path, device: str) -> tuple[Detector, list[str]]:
    ck = torch.load(path, map_location=device, weights_only=True)
    model = Detector(len(ck["landmarks"])).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck["landmarks"]
