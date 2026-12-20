"""Build the bone atlas from the CT feet: per-foot landmarks, mean bone shapes and shape modes.

For each of the 28 bones:
  1. Every foot's copy of the bone is put in its body frame (foot frame for foot bones, leg
     frame for the tibia and fibula, which are cut 100 mm above the ankle so all copies match).
  2. Each copy is rigidly aligned (ICP) to a reference copy, the one closest to the median size.
  3. Each aligned copy is resampled onto a shared 0.6 mm grid as a truncated signed distance
     field (negative inside, +-10 mm cap), together with its CT density in Hounsfield units.
  4. The mean distance field gives the mean shape, principal components give the main ways the
     shape varies between people, and the mean density gives a typical density map.
  5. The mean shape is placed at the bone's average position across all feet, so the bones fit
     together into one mean foot with the ankle at 90 degrees.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

from bones.atlas.feet import BONES, LEG_BONES, Foot, cases, label_ids, landmarks, load_case

GRID_MM = 0.6
MARGIN_MM = 8.0
TRUNC_MM = 10.0
LEG_CUT_MM = 100.0
N_MODES = 10
ICP_POINTS = 3000
# Toe bones are placed relative to the bone behind them, so the joints stay together even though
# toe curl varies a lot between the cadavers.
PARENT = {
    "phalanx_1_1": "mt1", "phalanx_1_2": "phalanx_1_1",
    **{f"phalanx_{t}_1": f"mt{t}" for t in range(2, 6)},
    **{f"phalanx_{t}_{s}": f"phalanx_{t}_{s - 1}" for t in range(2, 6) for s in (2, 3)},
}


def _subsample(p: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    return p if len(p) <= n else p[rng.choice(len(p), n, replace=False)]


def body_points(foot: Foot, bone: str) -> np.ndarray:
    p = foot.frame_points(bone)
    if bone in LEG_BONES:
        p = p[p[:, 2] < LEG_CUT_MM]
    return p


def icp(src: np.ndarray, dst_tree: cKDTree, dst: np.ndarray, iters: int = 40) -> tuple[np.ndarray, np.ndarray, float]:
    """Rigid R, t with R @ src + t ~ dst (trimmed point-to-point ICP)."""
    r, t = np.eye(3), dst.mean(0) - src.mean(0)
    for _ in range(iters):
        moved = src @ r.T + t
        d, idx = dst_tree.query(moved)
        keep = d <= np.quantile(d, 0.9)
        a, b = src[keep], dst[idx[keep]]
        ca, cb = a.mean(0), b.mean(0)
        u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
        s = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
        r = vt.T @ s @ u.T
        t = cb - r @ ca
    d, _ = dst_tree.query(src @ r.T + t)
    return r, t, float(np.sqrt(np.mean(d**2)))


def _sample(foot: Foot, bone: str, body_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mask (0-1) and CT values at body-frame points."""
    b = foot.bones[bone]
    rot, origin = (foot.r_leg, foot.origin_leg) if bone in LEG_BONES else (foot.r_foot, foot.origin_foot)
    world = body_pts @ rot + origin
    vox = np.c_[world, np.ones(len(world))] @ np.linalg.inv(b.affine).T
    coords = vox[:, :3].T
    m = ndi.map_coordinates(b.mask.astype(np.float32), coords, order=1, mode="constant", cval=0.0)
    ct = ndi.map_coordinates(b.ct.astype(np.float32), coords, order=1, mode="nearest")
    return m, ct


def build(out: Path, log=print) -> dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(0)
    ids = label_ids()
    out.mkdir(parents=True, exist_ok=True)
    (out / "feet").mkdir(exist_ok=True)
    (out / "bones").mkdir(exist_ok=True)

    # Pass 1: landmarks and body-frame surface points for every foot.
    surf: dict[str, dict[str, np.ndarray]] = {b: {} for b in BONES}
    volumes: dict[str, dict[str, float]] = {b: {} for b in BONES}
    feet_lm: dict[str, Any] = {}
    for case in cases():
        for foot in load_case(case, ids):
            lm = landmarks(foot)
            feet_lm[foot.key] = lm
            (out / "feet" / f"{foot.key}.json").write_text(
                json.dumps({"key": foot.key, "case": foot.case, "side": foot.side, "mirrored": foot.side == "left",
                            "bones": sorted(foot.bones), "volumes_ml": {k: round(b.volume_ml, 2) for k, b in foot.bones.items()},
                            **lm}, indent=1))
            for bone in foot.bones:
                surf[bone][foot.key] = _subsample(body_points(foot, bone), ICP_POINTS, rng)
                volumes[bone][foot.key] = foot.bones[bone].volume_ml
        log(f"  pass 1: case {case} done ({time.time() - t0:.0f}s)")

    # Alignment: each copy to the reference copy of that bone.
    align: dict[str, dict[str, tuple[np.ndarray, np.ndarray, float]]] = {}
    refs: dict[str, str] = {}
    for bone, by_foot in surf.items():
        vols = volumes[bone]
        med = np.median(list(vols.values()))
        ref = min(vols, key=lambda k: abs(vols[k] - med))
        refs[bone] = ref
        tree = cKDTree(by_foot[ref])
        align[bone] = {k: icp(p, tree, by_foot[ref]) for k, p in by_foot.items()}
    log(f"  aligned all bones ({time.time() - t0:.0f}s)")

    # Grids from the reference copies.
    grids = {}
    for bone, ref in refs.items():
        p = surf[bone][ref]
        lo = p.min(0) - MARGIN_MM
        hi = p.max(0) + MARGIN_MM
        shape = np.ceil((hi - lo) / GRID_MM).astype(int) + 1
        grids[bone] = (lo, shape)

    # Pass 2: resample every copy onto its bone's grid.
    sdfs: dict[str, dict[str, np.ndarray]] = {b: {} for b in BONES}
    hu_sum = {b: np.zeros(int(np.prod(grids[b][1])), np.float64) for b in BONES}
    hu_cnt = {b: np.zeros(int(np.prod(grids[b][1])), np.float64) for b in BONES}
    for case in cases():
        for foot in load_case(case, ids):
            for bone in foot.bones:
                if foot.key not in align[bone]:
                    continue
                lo, shape = grids[bone]
                idx = np.indices(shape).reshape(3, -1).T
                q = lo + idx * GRID_MM
                r, t, _ = align[bone][foot.key]
                pts = (q - t) @ r  # = r.T @ (q - t)
                if bone in LEG_BONES:
                    cut = pts[:, 2] >= LEG_CUT_MM
                m, ct = _sample(foot, bone, pts)
                if bone in LEG_BONES:
                    m[cut] = 0.0
                inside = (m >= 0.5).reshape(shape)
                d_out = ndi.distance_transform_edt(~inside, sampling=GRID_MM)
                d_in = ndi.distance_transform_edt(inside, sampling=GRID_MM)
                sdf = np.clip(d_out - d_in, -TRUNC_MM, TRUNC_MM).astype(np.float16)
                sdfs[bone][foot.key] = sdf.ravel()
                sel = inside.ravel()
                hu_sum[bone][sel] += ct[sel]
                hu_cnt[bone][sel] += 1
        log(f"  pass 2: case {case} done ({time.time() - t0:.0f}s)")

    summary: dict[str, Any] = {"bones": {}}
    # Instance poses: reference-grid coordinates q -> that foot's body frame, x = A q + b.
    def pose(bone: str, k: str) -> tuple[np.ndarray, np.ndarray]:
        r, t, _ = align[bone][k]
        return r.T, -r.T @ t

    for bone in BONES:
        keys = sorted(sdfs[bone])
        X = np.stack([sdfs[bone][k].astype(np.float32) for k in keys])
        mean = X.mean(0)
        Xc = X - mean
        gram = Xc @ Xc.T
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1][: min(N_MODES, len(keys) - 1)]
        evals, evecs = np.maximum(evals[order], 1e-9), evecs[:, order]
        modes = (Xc.T @ evecs / np.sqrt(evals)).T  # unit-norm modes
        coeffs = Xc @ modes.T  # per-instance coefficients
        std = np.sqrt(evals / max(len(keys) - 1, 1))
        lo, shape = grids[bone]

        parent = PARENT.get(bone)
        r_mean, t_mean = np.eye(3), np.zeros(3)  # set by repose() below
        hu = np.where(hu_cnt[bone] > 0, hu_sum[bone] / np.maximum(hu_cnt[bone], 1), np.nan).astype(np.float32)
        np.savez_compressed(
            out / "bones" / f"{bone}.npz",
            grid_origin=lo, grid_spacing=GRID_MM, grid_shape=shape,
            mean_sdf=mean.reshape(shape).astype(np.float32),
            modes=modes.reshape(-1, *shape).astype(np.float16),
            mode_std=std.astype(np.float32), coeffs=coeffs.astype(np.float32),
            mean_hu=hu.reshape(shape), pose_rotation=r_mean, pose_translation=t_mean,
            instances=np.array(keys), reference=refs[bone], parent=parent or "",
            instance_rotations=np.stack([pose(bone, k)[0] for k in keys]),
            instance_translations=np.stack([pose(bone, k)[1] for k in keys]),
        )
        explained = (evals / np.sum(np.maximum(np.linalg.eigvalsh(gram), 0))).tolist()
        summary["bones"][bone] = {
            "instances": len(keys),
            "reference": refs[bone],
            "body": "leg" if bone in LEG_BONES else "foot",
            "mean_volume_ml": round(float(np.mean([volumes[bone][k] for k in keys])), 2),
            "icp_rms_mm_median": round(float(np.median([align[bone][k][2] for k in keys])), 2),
            "variance_explained_by_mode": [round(e, 3) for e in explained],
            "mode_std_sdf_norm": [round(float(s), 1) for s in std],
        }
        log(f"  {bone}: {len(keys)} copies, first 3 modes explain {sum(explained[:3]):.0%}")
    repose(out / "bones")
    summary["feet"] = sorted(feet_lm)
    summary["seconds"] = round(time.time() - t0)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def mean_mesh(npz_path: Path, coeffs: np.ndarray | None = None, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Mean (or mode-adjusted) surface of one bone, placed at its average position in the body frame."""
    z = np.load(npz_path)
    sdf = z["mean_sdf"].astype(np.float32)
    if coeffs is not None:
        modes = z["modes"].astype(np.float32)
        sdf = sdf + np.tensordot(np.asarray(coeffs, np.float32) * z["mode_std"][: len(coeffs)], modes[: len(coeffs)], axes=1)
    verts, faces, _, _ = marching_cubes(sdf, 0.0, spacing=(float(z["grid_spacing"]),) * 3, step_size=step)
    q = verts + z["grid_origin"]
    return q @ z["pose_rotation"].T + z["pose_translation"], faces


def repose(bones_dir: Path) -> None:
    """Place each mean bone at its average position across the feet.

    Poses are averaged about the bone's own center (averaging about the far-away frame origin
    would turn rotation differences into large position errors). Toe bones are averaged relative
    to the bone behind them and chained onto it, so their joints stay together.
    """
    final: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    data = {b: dict(np.load(bones_dir / f"{b}.npz")) for b in BONES if (bones_dir / f"{b}.npz").exists()}
    for bone, z in data.items():
        inside = np.argwhere(z["mean_sdf"] < 0)
        c = z["grid_origin"] + inside.mean(0) * float(z["grid_spacing"])
        A = {k: (r, t) for k, r, t in zip(z["instances"].tolist(), z["instance_rotations"], z["instance_translations"])}
        parent = PARENT.get(bone)
        if parent in final:
            zp = data[parent]
            P = {k: (r, t) for k, r, t in zip(zp["instances"].tolist(), zp["instance_rotations"], zp["instance_translations"])}
            both = [k for k in A if k in P]
            rr = Rotation.from_matrix(np.stack([P[k][0].T @ A[k][0] for k in both])).mean().as_matrix()
            pp = np.mean([P[k][0].T @ (A[k][0] @ c + A[k][1] - P[k][1]) for k in both], axis=0)
            ap, bp = final[parent]
            r_mean, t_mean = ap @ rr, ap @ (pp - rr @ c) + bp
        else:
            r_mean = Rotation.from_matrix(np.stack([r for r, _ in A.values()])).mean().as_matrix()
            p = np.mean([r @ c + t for r, t in A.values()], axis=0)
            t_mean = p - r_mean @ c
        final[bone] = (r_mean, t_mean)
        z["pose_rotation"], z["pose_translation"] = r_mean, t_mean
        np.savez_compressed(bones_dir / f"{bone}.npz", **z)
