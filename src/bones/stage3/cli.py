"""Stage 3: estimate view angles, magnification, foot motion and 3D landmark positions.

Usage:
  uv run bones-stage3 solve     [--landmarks data/stage2/landmarks.json] [--out data/stage3/geometry.json] [--mc 100]
  uv run bones-stage3 simulate  [--seed 0] [--out data/sim/seed-0]
  uv run bones-stage3 evaluate  [--trials 20] [--mc 0] [--out data/sim/evaluation.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from bones.stage2.ingest import ingest
from bones.stage3 import geometry as g
from bones.stage3.evaluate import run_trials
from bones.stage3.model import TEMPLATE_SIGMA_MM, Problem
from bones.stage3.simulate import simulate, standard_manifest

ANGLE_MEANING = {
    "foot": "angle_deg: beam turned about the foot's long axis from straight down onto the top of the foot "
    "(0 = front view, positive = outer border raised, -90 = side view from the inner side); "
    "tilt_deg: beam angled toward the heel",
    "leg": "angle_deg: leg turned inward about its long axis (0 = front view, 15-20 = mortise view, "
    "-90 = side view from the inner side); tilt_deg: beam angled toward the head",
}


def _f(x: float) -> float:
    return float(f"{x:.6g}")


def _value(key: str, vals: dict, sig: dict, mc: dict | None) -> dict[str, Any]:
    out = {"value": _f(vals[key]), "sigma": _f(sig[key])}
    if mc is not None:
        col = mc[key]
        out["sigma_mc"] = _f(np.std(col))
        out["p05"], out["p95"] = _f(np.percentile(col, 5)), _f(np.percentile(col, 95))
    return out


def solve_side(prob: Problem, mc_n: int, starts: int) -> dict[str, Any]:
    best = prob.solve(starts=starts)
    theta = best["res"].x
    names, base, sigma = prob.laplace(theta, best["res"].jac)
    vals = dict(zip(names, base))
    sig = dict(zip(names, sigma))
    mc = None
    if mc_n:
        samples = prob.monte_carlo(theta, mc_n)
        mc = {k: samples[:, i] for i, k in enumerate(names)}
    diag = prob.diagnostics(theta)
    p = prob.unpack(theta)
    r_cam, _ = prob.rotations(p)

    views = {}
    for v, view in enumerate(prob.views):
        n = view.name
        nv = g.NOMINAL_VIEWS[view.key]
        views[n] = {
            "view_key": view.key,
            "body": view.body,
            "beam": {
                "angle_deg": {
                    **_value(f"{n}|angle_deg", vals, sig, mc),
                    "standard": nv["angle"],
                    "standard_sigma": nv["sigma_dir"],
                },
                "tilt_deg": {
                    **_value(f"{n}|tilt_deg", vals, sig, mc),
                    "standard": nv["tilt"],
                    "standard_sigma": nv["sigma_dir"],
                },
                "roll_deg": _value(f"{n}|roll_deg", vals, sig, mc),
                "meaning": ANGLE_MEANING[view.body],
            },
            "magnification": _value(f"{n}|magnification", vals, sig, mc),
            "height_above_detector_mm": _value(f"{n}|height_mm", vals, sig, mc),
            "central_ray_px": {
                "x": _value(f"{n}|central_ray_x_px", vals, sig, mc),
                "y": _value(f"{n}|central_ray_y_px", vals, sig, mc),
            },
            "foot_relative_to_leg_deg": {
                "flexion": _value(f"{n}|foot_flexion_deg", vals, sig, mc),
                "eversion": _value(f"{n}|foot_eversion_deg", vals, sig, mc),
                "adduction": _value(f"{n}|foot_adduction_deg", vals, sig, mc),
            },
            "camera": {
                "sid_mm": view.sid,
                "R_cam_from_leg": np.round(r_cam[v], 8).tolist(),
                "t_mm": np.round(p["T"][v], 5).tolist(),
                "principal_point_mm": np.round(view.c0 + p["C"][v], 5).tolist(),
            },
            "fit": diag["views"][n],
        }

    pairs = [
        {"views": k.split("|")[1:3], "angle_deg": _value(k, vals, sig, mc)} for k in names if k.startswith("pair|")
    ]
    motion = [
        {"views": k.split("|")[1:3], "foot_rotation_change_deg": _value(k, vals, sig, mc)}
        for k in names
        if k.startswith("motion|")
    ]
    obs_count = {pid: int(np.sum(prob.op_p == i)) for i, pid in enumerate(prob.point_ids)}
    points = {}
    for i, pid in enumerate(prob.point_ids):
        keys = [f"point|{pid}|{ax}" for ax in "xyz"]
        s = [sig[k] for k in keys]
        points[pid] = {
            "body": "leg" if prob.groups[pid] == "leg" else "foot",
            "group": prob.groups[pid],
            "xyz_mm": [_f(vals[k]) for k in keys],
            "sigma_mm": [_f(x) for x in s],
            "views_observed": obs_count[pid],
            "mostly_from_template": bool(max(s) > 0.7 * TEMPLATE_SIGMA_MM),
        }
        if mc is not None:
            points[pid]["sigma_mc_mm"] = [_f(np.std(mc[k])) for k in keys]
    lines = {}
    for lid in prob.line_ids:
        lines[lid] = {
            "point_mm": [_f(vals[f"line|{lid}|point_{ax}"]) for ax in "xyz"],
            "direction": [_f(vals[f"line|{lid}|dir_{ax}"]) for ax in "xyz"],
        }
    return {
        "mirrored": prob.side == "left",
        "foot_size_vs_template": _value("scale", vals, sig, mc),
        "views": views,
        "view_pairs": pairs,
        "foot_motion_between_views": motion,
        "points": points,
        "lines": lines,
        "fit": {
            "converged": bool(best["res"].status > 0),
            "best_start": best["start"],
            "observations": diag["observations"],
            "data_chi2_per_residual": _f(diag["data_chi2_per_residual"]),
            "prior_chi2_per_residual": _f(diag["prior_chi2_per_residual"]),
            "outliers": diag["outliers"],
        },
    }


def cmd_solve(args) -> None:
    if not args.landmarks.exists():
        sys.exit(f"No landmarks at {args.landmarks}. Run bones-stage2 first.")
    lm = json.loads(args.landmarks.read_text())
    manifest = json.loads((args.stage1 / "manifest.json").read_text())
    catalog = json.loads(args.catalog.read_text())
    template = json.loads(args.template.read_text())
    sides = sorted({o["side"] for o in lm["observations"]})
    result: dict[str, Any] = {
        "stage": 3,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "landmarks": str(args.landmarks),
        "uncertainty": f"laplace + monte carlo ({args.mc} samples)" if args.mc else "laplace",
        "conventions": {
            "camera": "origin at the X-ray source, z toward the detector, x and y along image columns and rows; "
            "detector point = sid * X[:2] / X[2] + principal point (mm)",
            "bodies": "x lateral, y anterior, z superior, origin at the top of the talar dome, as in "
            "catalog/foot_template.json. Left sides are solved mirrored (as right feet); flip x to undo.",
            "R_cam_from_leg": "camera coordinates = R @ leg coordinates + t. Foot points first move by the view's "
            "foot rotation about the ankle center.",
            "sigma": "one standard deviation",
        },
        "sides": {},
    }
    for side in sides:
        t0 = time.time()
        prob = Problem(side, lm["observations"], manifest["images"], catalog, template)
        if len(prob.views) < 2:
            print(f"{side}: fewer than 2 views with landmarks, skipped")
            continue
        result["sides"][side] = solve_side(prob, args.mc, args.starts)
        print(f"{side}: solved {len(prob.views)} views, {len(prob.point_ids)} landmarks in {time.time() - t0:.1f}s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(f"Wrote {args.out}")
    for side, res in result["sides"].items():
        print(f"\n{side.capitalize()} side (foot size {res['foot_size_vs_template']['value']:.2f} x template)")
        print(f"  {'view':32s} {'angle':>14s} {'tilt':>12s} {'magnification':>16s} {'reproj mm':>9s}")
        for n, v in res["views"].items():
            a, t, m = v["beam"]["angle_deg"], v["beam"]["tilt_deg"], v["magnification"]
            rms = v["fit"]["reprojection_rms_mm"]
            print(
                f"  {n:32s} {a['value']:6.1f} ± {a['sigma']:4.1f}° {t['value']:5.1f} ± {t['sigma']:3.1f}° "
                f"{m['value']:7.3f} ± {m['sigma']:.3f} {'' if rms is None else f'{rms:9.2f}'}"
            )
        if res["fit"]["outliers"]:
            print(
                f"  Check these marks (more than 3 sigma off): {[(o['image'], o['landmark']) for o in res['fit']['outliers']]}"
            )


def _films(stage1: Path) -> dict[str, Any]:
    """The stage 1 manifest, or a standard set of films where there are no real ones."""
    path = stage1 / "manifest.json"
    if path.exists():
        return json.loads(path.read_text())
    print(f"No {path}: simulating a standard set of 12 films")
    return standard_manifest()


def cmd_simulate(args) -> None:
    manifest = _films(args.stage1)
    catalog = json.loads(args.catalog.read_text())
    template = json.loads(args.template.read_text())
    ann, truth = simulate(manifest, catalog, template, args.seed)
    lm, report = ingest(catalog, manifest, ann)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "annotations.json").write_text(json.dumps(ann, indent=1))
    (args.out / "landmarks.json").write_text(json.dumps(lm, indent=1))
    (args.out / "truth.json").write_text(json.dumps(truth, indent=1))
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))  # so that solve can read it with --stage1
    print(f"Wrote simulated annotations, landmarks ({len(lm['observations'])} observations) and truth to {args.out}")
    if report.errors:
        print("  errors:", report.errors)


def cmd_evaluate(args) -> None:
    manifest = _films(args.stage1)
    catalog = json.loads(args.catalog.read_text())
    template = json.loads(args.template.read_text())
    t0 = time.time()
    res = run_trials(manifest, catalog, template, trials=args.trials, seed=args.seed, mc=args.mc, starts=args.starts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(f"{args.trials} simulated subjects x 2 sides, uncertainty: {res['uncertainty']}, {time.time() - t0:.0f}s")
    print(
        f"{'quantity':20s} {'n':>5s} {'median |err|':>13s} {'90% |err|':>10s} {'median σ':>9s} {'≤1σ':>5s} {'≤2σ':>5s}"
    )
    for k, v in res["summary"].items():
        cov1 = f"{v['within_1_sigma']:.0%}" if "within_1_sigma" in v else "-"
        cov2 = f"{v['within_2_sigma']:.0%}" if "within_2_sigma" in v else "-"
        ms = f"{v['median_sigma']:.2f}" if "median_sigma" in v else "-"
        print(
            f"{k:20s} {v['n']:5d} {v['median_abs_error']:13.2f} {v['p90_abs_error']:10.2f} {ms:>9s} {cov1:>5s} {cov2:>5s}"
        )
    print(f"Wrote {args.out}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage1", type=Path, default=Path("data/stage1"))
    ap.add_argument("--catalog", type=Path, default=Path("catalog/landmarks.json"))
    ap.add_argument("--template", type=Path, default=Path("catalog/foot_template.json"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("solve", help="solve the real (or any) landmark set")
    s.add_argument("--landmarks", type=Path, default=Path("data/stage2/landmarks.json"))
    s.add_argument("--out", type=Path, default=Path("data/stage3/geometry.json"))
    s.add_argument("--mc", type=int, default=100, help="Monte Carlo samples (0 = Laplace only)")
    s.add_argument("--starts", type=int, default=4)
    s.set_defaults(func=cmd_solve)
    m = sub.add_parser("simulate", help="write a simulated annotation set with known truth")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", type=Path, default=None)
    m.set_defaults(func=cmd_simulate)
    e = sub.add_parser("evaluate", help="measure accuracy and error-bar coverage on simulated subjects")
    e.add_argument("--trials", type=int, default=20)
    e.add_argument("--seed", type=int, default=100)
    e.add_argument("--mc", type=int, default=0)
    e.add_argument("--starts", type=int, default=4)
    e.add_argument("--out", type=Path, default=Path("data/sim/evaluation.json"))
    e.set_defaults(func=cmd_evaluate)
    args = ap.parse_args(argv)
    if args.cmd == "simulate" and args.out is None:
        args.out = Path(f"data/sim/seed-{args.seed}")
    args.func(args)


if __name__ == "__main__":
    main()
