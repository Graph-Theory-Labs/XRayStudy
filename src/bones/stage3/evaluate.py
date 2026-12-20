"""Check stage 3 against simulated truth: accuracy, and whether the error bars are the right size.

The solver's body frames are only defined up to the priors, so each estimated body (leg,
foot) is first rigidly aligned to the true one using its landmarks. Errors are then measured
in the true frames. "Coverage" is the share of errors that fall within 1 and 2 of the
reported standard deviations; error bars of the right size give about 68% and 95%.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bones.stage2.ingest import ingest
from bones.stage3 import geometry as g
from bones.stage3.model import Problem
from bones.stage3.simulate import simulate, true_point_in_view


def kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R and translation t minimizing |R src + t - dst|."""
    cs, cd = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    dfix = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
    r = vt.T @ dfix @ u.T
    return r, cd - r @ cs


def compare(prob: Problem, theta: np.ndarray, names: list[str], sigma: np.ndarray, side_truth: dict[str, Any]) -> dict[str, list]:
    """Per-quantity (error, sigma) pairs for one solved side."""
    p = prob.unpack(theta)
    d = dict(zip(names, prob.derived(theta).values()))
    s = dict(zip(names, sigma))
    out: dict[str, list] = {k: [] for k in ("view_angle", "beam_direction", "magnification_pct", "height_mm", "pair_angle", "motion", "point_mm", "point_axis")}

    align = {}
    for body in ("leg", "foot"):
        idx = [i for i, k in enumerate(prob.point_ids) if (prob.groups[k] == "leg") == (body == "leg")]
        if len(idx) >= 3:
            est = p["X"][idx]
            true = np.array([side_truth["points"][prob.point_ids[i]] for i in idx])
            align[body] = kabsch(est, true)
            r, t = align[body]
            for i, e, tr in zip(idx, est, true):
                err = r @ e + t - tr
                out["point_mm"].append((float(np.linalg.norm(err)), None))
                for j, ax in enumerate("xyz"):
                    sg = s.get(f"point|{prob.point_ids[i]}|{ax}")
                    out["point_axis"].append((float(err[j]), sg))

    r_cam, r_phi = prob.rotations(p)
    true_dirs = {}
    est_dirs = {}
    for v, view in enumerate(prob.views):
        tv = side_truth["views"][view.name]
        if view.body not in align:
            continue
        r_al, t_al = align[view.body]
        r_rel = r_cam[v] @ r_phi[v] if view.body == "foot" else r_cam[v]
        d_est = r_al @ r_rel[2]
        d_true = np.array(tv["direction_body"])
        true_dirs[view.name], est_dirs[view.name] = d_true, d_est
        angle_est, _ = g.view_angles(view.key, d_est)
        out["view_angle"].append((angle_est - tv["angle_deg"], s.get(f"{view.name}|angle_deg")))
        out["beam_direction"].append((float(np.degrees(np.arccos(np.clip(d_est @ d_true, -1, 1)))), None))

        ref_true = r_al @ prob.ref_body[view.body] + t_al
        xc_true = true_point_in_view(side_truth, view.name, ref_true, view.body)
        m_true = tv["sid_mm"] / xc_true[2]
        m_est = d[f"{view.name}|magnification"]
        out["magnification_pct"].append(((m_est - m_true) / m_true * 100, s[f"{view.name}|magnification"] / m_true * 100))
        out["height_mm"].append((d[f"{view.name}|height_mm"] - (tv["sid_mm"] - xc_true[2]), s[f"{view.name}|height_mm"]))

    for key, val in d.items():
        parts = key.split("|")
        if parts[0] == "pair" and parts[1] in true_dirs and parts[2] in true_dirs:
            true_angle = np.degrees(np.arccos(np.clip(true_dirs[parts[1]] @ true_dirs[parts[2]], -1, 1)))
            out["pair_angle"].append((val - true_angle, s[key]))
        if parts[0] == "motion":
            t1 = side_truth["views"][parts[1]]["foot_rotvec_leg"]
            t2 = side_truth["views"][parts[2]]["foot_rotvec_leg"]
            true_motion = np.degrees(np.linalg.norm(g.rotvec(g.rot(np.array(t1)).T @ g.rot(np.array(t2)))))
            out["motion"].append((val - true_motion, s[key]))
    return out


def run_trials(manifest, catalog, template, trials: int, seed: int, mc: int = 0, starts: int = 4) -> dict[str, Any]:
    pooled: dict[str, list] = {}
    per_trial = []
    for k in range(trials):
        ann, truth = simulate(manifest, catalog, template, seed + k)
        lm, _ = ingest(catalog, manifest, ann)
        for side, side_truth in truth["sides"].items():
            prob = Problem(side, lm["observations"], manifest["images"], catalog, template)
            best = prob.solve(starts=starts, seed=seed + k)
            theta = best["res"].x
            names, _, sigma = prob.laplace(theta, best["res"].jac)
            if mc:
                sigma = prob.monte_carlo(theta, mc, seed=seed + k).std(axis=0)
            res = compare(prob, theta, names, sigma, side_truth)
            for key, vals in res.items():
                pooled.setdefault(key, []).extend(vals)
            per_trial.append({"seed": seed + k, "side": side, "cost": float(best["res"].cost)})
    return {"summary": summarize(pooled), "trials": per_trial, "uncertainty": f"monte carlo ({mc})" if mc else "laplace"}


def summarize(pooled: dict[str, list]) -> dict[str, Any]:
    out = {}
    for key, vals in pooled.items():
        if not vals:
            continue
        err = np.array([v[0] for v in vals], float)
        sig = np.array([np.nan if v[1] is None else v[1] for v in vals], float)
        row: dict[str, Any] = {
            "n": len(err),
            "median_abs_error": float(np.median(np.abs(err))),
            "p90_abs_error": float(np.percentile(np.abs(err), 90)),
        }
        ok = np.isfinite(sig) & (sig > 0)
        if ok.any():
            z = np.abs(err[ok]) / sig[ok]
            row["median_sigma"] = float(np.median(sig[ok]))
            row["within_1_sigma"] = float(np.mean(z <= 1))
            row["within_2_sigma"] = float(np.mean(z <= 2))
        out[key] = row
    return out
