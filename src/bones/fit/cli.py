"""Fit the CT bone atlas to the X-rays, one body side at a time.

Usage:
  uv run bones-fit run [--side right|left|both]       # fit, export data/fit/<side>_foot.glb, overlays
  uv run bones-fit validate [--side right|left|both]  # leave-one-view-out check (~10 min per side)
  uv run bones-fit fractures                          # re-export with the data/findings fractures carved in
  uv run bones-fit ct-talus [--rebuild]               # right talus and its breaks from a CT, then re-export
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from bones.atlas.export import TO_GLTF, export_glb
from bones.fit import ct_talus, fit
from bones.fit.breaks import BONE_WHITE, BREAK_RED, find_break, mesh_with_break
from bones.fit.fractures import bone_of, findings, load_fit, marked_views, record

OUT = Path("data/fit")


def _sides(args) -> list[str]:
    return ["right", "left"] if args.side == "both" else [args.side]


def cmd_run(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "overlays").mkdir(exist_ok=True)
    for side in _sides(args):
        t0 = time.time()
        print(f"{side} side")
        st = fit.load_state(side)
        names = [v.view.name for v in st.views]
        before = fit.scores(st)
        for i, n in enumerate(names):
            fit.overlay_png(st, i, OUT / "overlays" / f"{n}_before.png")
        fit.fit_side(st, args.mode, log=lambda s: print(s, flush=True))
        after = fit.scores(st)
        for i, n in enumerate(names):
            fit.overlay_png(st, i, OUT / "overlays" / f"{n}_after.png")
        report = {
            "side": side,
            "mode": args.mode,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "scale_vs_atlas": float(torch.exp(st.params["log_scale"])),
            "views": [
                {"name": n, "correlation_before": round(b, 3), "correlation_after": round(a, 3)}
                for n, b, a in zip(names, before, after)
            ],
            "shape_sd": {
                k.split(":")[1]: [round(x, 2) for x in v.detach().cpu().tolist()]
                for k, v in st.params.items()
                if k.startswith("shape:")
            },
            "fitted_bones": list(fit.FIT_BONES),
            "notes": "Correlation is between high-pass filtered real and simulated X-rays (bone edges) near the "
            "modeled bones; toes are placed from landmarks only.",
            "params": {k: v.detach().cpu().tolist() for k, v in st.params.items()},
        }
        (OUT / f"{side}.json").write_text(json.dumps(report, indent=1))
        _export(st)
        print(
            f"  correlation {np.mean(before):.3f} -> {np.mean(after):.3f}; wrote {OUT / f'{side}_foot.glb'} ({time.time() - t0:.0f}s)"
        )


def _export(st: fit.FitState) -> None:
    """Write the side's GLB, with any fractures carved into their bones, and the app's fracture records."""
    side = st.side.side
    meshes = fit.bone_meshes(st)
    colors: dict[str, np.ndarray] = {}
    records = []
    mirror = np.array([-1.0, 1.0, 1.0]) if side == "left" else np.ones(3)

    def point(p: np.ndarray) -> list[float]:
        return ((p * mirror) @ TO_GLTF.T).tolist()

    def direction(d: np.ndarray) -> list[float]:
        return ((d * mirror) @ (TO_GLTF / 0.001).T).tolist()

    found = findings(side)
    use_ct = side == "right" and ct_talus.OUT.exists()
    for finding in found:
        if use_ct and bone_of(finding) == "talus":  # the CT shows the real break
            continue
        brk = find_break(st, finding)
        v, f, c = mesh_with_break(st, brk)
        meshes[brk.bone], colors[brk.bone] = (v, f), c
        red = v[c[:, 1] < 200]
        rec = record(st, finding)
        rec["center_gltf"] = point(brk.center)
        rec["axis_gltf"] = direction(brk.normal)
        rec["radius_m"] = float(np.percentile(np.linalg.norm(red - brk.center, axis=1), 90)) * 0.001 + 0.001
        if brk.look_from is not None:
            rec["view_dir_gltf"] = direction(brk.look_from)
        if brk.wedge_width_mm is not None:
            rec["wedge_width_mm"] = brk.wedge_width_mm
        records.append(rec)
        print(f"  carved the break into the {brk.bone}")
    if use_ct:
        v, f, red_v, info = ct_talus.placed_talus(fit.bone_meshes(st, step=1)["talus"][0])
        meshes["talus"] = (v, f)
        colors["talus"] = np.where(red_v[:, None], BREAK_RED, BONE_WHITE).astype(np.uint8)
        rec = ct_talus.record(v, red_v, info)
        rec["views_used"] += [n for finding in found if bone_of(finding) == "talus" for n in marked_views(finding)]
        rec["center_gltf"] = point(rec.pop("center_mm"))
        rec["view_dir_gltf"] = direction(rec.pop("view_dir_mm"))
        rec["radius_m"] = rec.pop("radius_mm") * 0.001
        rec["zoom_distance_m"] = rec.pop("zoom_distance_mm") * 0.001
        records.append(rec)
        print(
            f"  right talus from the CT: scaled {info['scale_to_fitted_foot']:.3f} to the fitted foot, "
            f"ICP rms {info['rms_mm']:.2f} mm, fitted vs real shape median {info['fitted_vs_real_shape_mm']['median']:.2f} mm"
        )
    if side == "left":  # undo the mirror: a true left foot
        meshes = {k: (v * mirror, f[:, ::-1]) for k, (v, f) in meshes.items()}
    source = "CT atlas (BoneHub/vsd-feet-seg, CC BY-NC-SA 4.0) fitted to the X-rays"
    if use_ct:
        source += "; the talus is the real one, from a CT"
    export_glb(
        meshes,
        OUT / f"{side}_foot.glb",
        {
            "side": side,
            "frame": "glTF: x lateral (right foot) / medial (left foot), y up, -z toward the toes, meters",
            "source": source,
        },
        colors,
    )
    (OUT / f"{side}_fractures.json").write_text(json.dumps({"side": side, "fractures": records}, indent=1))


def cmd_fractures(args) -> None:
    """Re-export the fitted models with the fractures carved in, without refitting."""
    for side in _sides(args):
        _export(load_fit(side))
        print(f"  wrote {OUT / f'{side}_foot.glb'}")


def cmd_ct_talus(args) -> None:
    """Segment the right talus and its breaks from the CT, then re-export the right foot with it."""
    t0 = time.time()
    info = ct_talus.build(rebuild_fused=args.rebuild)
    print(
        f"  talus {info['talus_volume_ml']} mL, {info['pieces']} pieces, {info['cut_lines']} cut lines, "
        f"{info['red_fraction']:.1%} of the surface red ({time.time() - t0:.0f}s); wrote {ct_talus.OUT}"
    )
    _export(load_fit("right"))
    print(f"  wrote {OUT / 'right_foot.glb'}")


def cmd_validate(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for side in _sides(args):
        rows = []
        n_views = len(fit.load_state(side).views)
        for held in range(n_views):
            t0 = time.time()
            base = fit.load_state(side)  # landmark placement only
            base_score = fit.register_view(base, held)
            st = fit.load_state(side)
            fit.fit_side(st, args.mode, views=[i for i in range(n_views) if i != held], log=lambda s: None)
            fitted_score = fit.register_view(st, held)
            rows.append(
                {
                    "held_out": st.views[held].view.name,
                    "landmark_model": round(base_score, 3),
                    "image_fitted_model": round(fitted_score, 3),
                }
            )
            print(
                f"  {side} {st.views[held].view.name:30s} landmark-placed {base_score:.3f} -> fitted on other views {fitted_score:.3f} ({time.time() - t0:.0f}s)",
                flush=True,
            )
        better = sum(r["image_fitted_model"] > r["landmark_model"] for r in rows)
        summary = {
            "side": side,
            "mode": args.mode,
            "folds": rows,
            "improved": better,
            "mean_landmark_model": round(float(np.mean([r["landmark_model"] for r in rows])), 3),
            "mean_image_fitted_model": round(float(np.mean([r["image_fitted_model"] for r in rows])), 3),
        }
        (OUT / f"{side}_validation_{args.mode}.json").write_text(json.dumps(summary, indent=1))
        print(f"  {side}: the fitted model explained the unseen view better in {better} of {len(rows)} cases")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("run", cmd_run), ("validate", cmd_validate), ("fractures", cmd_fractures)):
        p = sub.add_parser(name)
        p.add_argument("--side", choices=["right", "left", "both"], default="both")
        if name != "fractures":
            p.add_argument("--mode", choices=sorted(fit.MODES), default="conservative")
        p.set_defaults(func=fn)
    p = sub.add_parser("ct-talus")
    p.add_argument("--rebuild", action="store_true", help="re-fuse the CT series even if the fused volume exists")
    p.set_defaults(func=cmd_ct_talus)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
