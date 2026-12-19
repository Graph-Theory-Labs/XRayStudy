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

from bones.atlas.export import export_glb
from bones.fit import fit as F
from bones.fit.render import load_bones
from bones.fit.scene import load_side

OUT = Path("data/fit")


def _setup(side: str):
    s, _, _ = load_side(side, 2.0)
    st = F.build_state(s, load_bones(Path("data/atlas")))
    return st


def cmd_run(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "overlays").mkdir(exist_ok=True)
    for side in (["right", "left"] if args.side == "both" else [args.side]):
        t0 = time.time()
        print(f"{side} side")
        st = _setup(side)
        names = [v.view.name for v in st.views]
        before = F.scores(st)
        for i, n in enumerate(names):
            F.overlay_png(st, i, OUT / "overlays" / f"{n}_before.png")
        F.fit_side(st, log=lambda s: print(s, flush=True), mode=args.mode)
        after = F.scores(st)
        for i, n in enumerate(names):
            F.overlay_png(st, i, OUT / "overlays" / f"{n}_after.png")
        _export(st)
        report = {
            "side": side,
            "mode": args.mode,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "scale_vs_atlas": float(torch.exp(st.params["log_scale"])),
            "views": [{"name": n, "correlation_before": round(b, 3), "correlation_after": round(a, 3)}
                      for n, b, a in zip(names, before, after)],
            "shape_sd": {k.split(":")[1]: [round(x, 2) for x in v.detach().cpu().tolist()]
                         for k, v in st.params.items() if k.startswith("shape:")},
            "fitted_bones": list(F.FIT_BONES),
            "shape_keeps_volume": True,
            "notes": "Correlation is between high-pass filtered real and simulated X-rays (bone edges) near the "
                     "modelled bones; toes are placed from landmarks only.",
            "params": {k: v.detach().cpu().tolist() for k, v in st.params.items()},
        }
        (OUT / f"{side}.json").write_text(json.dumps(report, indent=1))
        print(f"  correlation {np.mean(before):.3f} -> {np.mean(after):.3f}; wrote {OUT / f'{side}_foot.glb'} ({time.time() - t0:.0f}s)")


def _export(st) -> None:
    """Write the side's GLB, with any fractures carved into their bones, and the fracture records."""
    from bones.atlas.export import TO_GLTF
    from bones.fit import ct_talus
    from bones.fit.breaks import BONE_WHITE, BREAK_RED, breaks_for, mesh_with_break
    from bones.fit.fractures import FINDINGS, place

    side = st.side.side
    meshes = F.bone_meshes(st)
    colours: dict[str, np.ndarray] = {}
    records = []
    use_ct = side == "right" and ct_talus.OUT.exists()  # the real talus from the CT replaces the drawn crack
    by_bone: dict[str, dict] = {}
    if FINDINGS.exists():
        by_bone = {r["bone"]: r for r in place(st)}
        for brk in breaks_for(st, skip={"talus"} if use_ct else set()):
            v, f, c = mesh_with_break(st, brk)
            meshes[brk.bone] = (v, f)
            colours[brk.bone] = c
            rec = by_bone.get(brk.bone, {"bone": brk.bone})
            red = v[c[:, 1] < 200]
            mirror = np.array([-1.0, 1.0, 1.0]) if side == "left" else np.ones(3)
            normal = np.array(brk.info["plane_normal"])
            rec.update(
                kind="break",
                centre_gltf=((brk.centre * mirror) @ TO_GLTF.T).tolist(),
                axis_gltf=((normal * mirror) @ (TO_GLTF / 0.001).T).tolist(),
                radius_m=float(np.percentile(np.linalg.norm(red - brk.centre, axis=1), 90)) * 0.001 + 0.001,
                carved=brk.info,
            )
            if "surface_normal" in brk.info:  # a surface crack: view it from straight above the surface
                sn = np.array(brk.info["surface_normal"])
                rec["view_dir_gltf"] = ((sn * mirror) @ (TO_GLTF / 0.001).T).tolist()
            elif "second_break" in brk.info:  # two breaks meeting at the outer edge: view from above, as the front X-ray does
                up = np.array([0.35, 0.0, 1.0])  # foot frame: x lateral, z up; a little to the outside, off the pole
                rec["view_dir_gltf"] = ((up / np.linalg.norm(up) * mirror) @ (TO_GLTF / 0.001).T).tolist()
            rec.pop("point_mm", None)
            records.append(rec)
            print(f"  carved the break into the {brk.bone}")
    if use_ct:
        fit_v, _ = F.bone_meshes(st, step=1)["talus"]
        v, f, red_v, info = ct_talus.placed_talus(fit_v)
        meshes["talus"] = (v, f)
        colours["talus"] = np.where(red_v[:, None], BREAK_RED, BONE_WHITE).astype(np.uint8)
        rec = ct_talus.record(v, f, red_v, info)
        xray = by_bone.get("talus", {}).get("views_used", [])
        if xray:  # the X-ray views where it was first suspected
            rec["views_used"] += xray
            rec["confidence"] += "; faint on the X-rays"
        rec["centre_gltf"] = (rec.pop("centre_mm") @ TO_GLTF.T).tolist()
        rec["view_dir_gltf"] = (rec.pop("view_dir_mm") @ (TO_GLTF / 0.001).T).tolist()
        rec["radius_m"] = rec.pop("radius_mm") * 0.001
        rec["zoom_distance_m"] = rec.pop("zoom_distance_mm") * 0.001
        records.append(rec)
        print(f"  right talus from the CT: scaled {info['scale_to_fitted_foot']:.3f} to the fitted foot, "
              f"ICP rms {info['rms_mm']:.2f} mm, fitted vs real shape median {info['fitted_vs_real_shape_mm']['median']:.2f} mm")
    if side == "left":  # undo the mirror: a true left foot
        meshes = {k: (v * np.array([-1.0, 1.0, 1.0]), f[:, ::-1]) for k, (v, f) in meshes.items()}
    source = "CT atlas (BoneHub/vsd-feet-seg, CC BY-NC-SA 4.0) fitted to the X-rays"
    if use_ct:
        source += "; the talus is the real one, from a CT"
    export_glb(meshes, OUT / f"{side}_foot.glb", {
        "side": side, "frame": "glTF: x lateral (right foot) / medial (left foot), y up, -z toward the toes, metres",
        "source": source,
    }, colours)
    (OUT / f"{side}_fractures.json").write_text(json.dumps({"side": side, "fractures": records}, indent=1))


def cmd_fractures(args) -> None:
    """Re-export the fitted models with the fractures carved in, without refitting."""
    from bones.fit.fractures import load_fit

    for side in (["right", "left"] if args.side == "both" else [args.side]):
        _export(load_fit(side))
        print(f"  wrote {OUT / f'{side}_foot.glb'}")


def cmd_ct_talus(args) -> None:
    """Segment the right talus and its breaks from the CT, then re-export the right foot with it."""
    from bones.fit import ct_talus
    from bones.fit.fractures import load_fit

    t0 = time.time()
    info = ct_talus.build(rebuild_fused=args.rebuild)
    print(f"  talus {info['talus_volume_ml']} mL, {info['pieces']} pieces, {info['cut_lines']} cut lines, "
          f"{info['red_fraction']:.1%} of the surface red ({time.time() - t0:.0f}s); wrote {ct_talus.OUT}")
    _export(load_fit("right"))
    print(f"  wrote {OUT / 'right_foot.glb'}")


def cmd_validate(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for side in (["right", "left"] if args.side == "both" else [args.side]):
        rows = []
        n_views = len(_setup(side).views)
        for held in range(n_views):
            t0 = time.time()
            base = _setup(side)  # landmark placement only
            base_score = F.register_view(base, held)
            st = _setup(side)
            F.fit_side(st, views=[i for i in range(n_views) if i != held], log=lambda s: None, mode=args.mode)
            fitted_score = F.register_view(st, held)
            rows.append({"held_out": st.views[held].view.name, "landmark_model": round(base_score, 3),
                         "image_fitted_model": round(fitted_score, 3)})
            print(f"  {side} {st.views[held].view.name:30s} landmark-placed {base_score:.3f} -> fitted on other views {fitted_score:.3f} ({time.time() - t0:.0f}s)", flush=True)
        better = sum(r["image_fitted_model"] > r["landmark_model"] for r in rows)
        summary = {"side": side, "mode": args.mode, "folds": rows, "improved": better,
                   "mean_landmark_model": round(float(np.mean([r["landmark_model"] for r in rows])), 3),
                   "mean_image_fitted_model": round(float(np.mean([r["image_fitted_model"] for r in rows])), 3)}
        (OUT / f"{side}_validation_{args.mode}.json").write_text(json.dumps(summary, indent=1))
        print(f"  {side}: the fitted model explained the unseen view better in {better} of {len(rows)} cases")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("run", cmd_run), ("validate", cmd_validate), ("fractures", cmd_fractures)):
        p = sub.add_parser(name)
        p.add_argument("--side", choices=["right", "left", "both"], default="both")
        p.add_argument("--mode", choices=sorted(F.MODES), default="conservative")
        p.set_defaults(func=fn)
    p = sub.add_parser("ct-talus")
    p.add_argument("--rebuild", action="store_true", help="re-fuse the CT series even if the fused volume exists")
    p.set_defaults(func=cmd_ct_talus)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
