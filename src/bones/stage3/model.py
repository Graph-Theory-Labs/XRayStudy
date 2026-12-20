"""Multi-view geometry for one body side: camera poses, magnification, joint motion and 3D landmarks.

Unknowns (all six views of a side are solved together):
  * each landmark's 3D position in its body's frame (leg or foot), and each shaft line;
  * each view's camera pose relative to the leg, and where its central ray hits the detector;
  * each view's foot pose relative to the leg (the ankle moves between shots), plus a small
    shift per bone group within the foot.

Fitted to the landmarks marked on the films, weighted by their stated uncertainty, with weak priors from
standard positioning (beam direction for each named view), a typical foot shape (the
template, +-15 mm), a typical height above the detector, the stage 1 central-ray estimate and
limits on joint motion. The priors also fix the body frames, so angles are reported relative
to standard anatomical axes as the template defines them.

Uncertainty: a Laplace approximation (inverse of the weighted Gauss-Newton Hessian) and,
optionally, randomize-then-optimize Monte Carlo: re-solve with marks and prior means redrawn
from their distributions, which samples the posterior when the problem is close to linear.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from bones.stage3 import geometry as g

TEMPLATE_SIGMA_MM = 15.0
SCALE_SIGMA_LOG = 0.1  # foot size: about +-10%
LINE_POINT_SIGMA_MM = 30.0
LINE_DIR_SIGMA_RAD = 0.2
LINE_LEN_MM = 100.0
HEIGHT_PRIOR_MM = (45.0, 20.0)
PHI_SIGMA_DEG = np.array([20.0, 10.0, 10.0])  # flexion, eversion, adduction of the foot at the ankle
TAU_SIGMA_MM = 3.0
GROUP_SIGMA_MM = {"talus": 1.0, "sesamoids": 3.0, "hallux": 4.0}
GROUP_SIGMA_DEFAULT_MM = 1.5


@dataclass
class View:
    name: str
    key: str
    body: str  # "leg" or "foot"
    exam: str  # "foot" or "ankle"
    sid: float
    spacing: float
    c0: np.ndarray  # stage 1 central ray, mm
    c_sigma: np.ndarray  # mm
    r_nom: np.ndarray  # nominal camera-from-body rotation
    sigma_dir: float  # rad


class Problem:
    def __init__(
        self,
        side: str,
        observations: list[dict[str, Any]],
        records: list[dict[str, Any]],
        catalog: dict[str, Any],
        template: dict[str, Any],
    ):
        self.side = side
        obs = [o for o in observations if o["side"] == side]
        groups = {item["id"]: item["group"] for item in catalog["points"] + catalog["lines"]}
        self.groups = groups
        self.a = np.array(template["ankle_center"], float)

        # Views with at least one observation, in manifest order.
        seen = {o["image"] for o in obs}
        self.views: list[View] = []
        for r in records:
            if r["exam"]["side"] != side or r["name"] not in seen:
                continue
            key = f"{r['exam']['part']}-{r['view']['code']}"
            nv = g.NOMINAL_VIEWS[key]
            sp = r["geometry"]["imager_pixel_spacing_mm"][0]
            self.views.append(
                View(
                    name=r["name"],
                    key=key,
                    body=nv["body"],
                    exam=r["exam"]["part"],
                    sid=float(r["geometry"]["source_to_detector_mm"]),
                    spacing=sp,
                    c0=np.array(r["central_ray"]["value_px"], float) * sp,
                    c_sigma=np.array(r["central_ray"]["sigma_px"], float) * sp,
                    r_nom=g.nominal_rotation(key),
                    sigma_dir=nv["sigma_dir"] * g.DEG,
                )
            )
        vindex = {v.name: i for i, v in enumerate(self.views)}

        pts = [o for o in obs if o["kind"] == "point"]
        lns = [o for o in obs if o["kind"] == "line"]
        self.point_ids = sorted({o["landmark"] for o in pts})
        self.line_ids = sorted({o["landmark"] for o in lns})
        pindex = {k: i for i, k in enumerate(self.point_ids)}
        lindex = {k: i for i, k in enumerate(self.line_ids)}
        self.point_is_foot = np.array([groups[k] != "leg" for k in self.point_ids])
        self.x_template = np.array([template["points"][k] for k in self.point_ids], float).reshape(-1, 3)
        self.l_template_p = np.array([template["lines"][k]["point"] for k in self.line_ids], float).reshape(-1, 3)
        dirs = np.array([template["lines"][k]["direction"] for k in self.line_ids], float).reshape(-1, 3)
        self.l_template_d = dirs / np.linalg.norm(dirs, axis=1, keepdims=True) if len(dirs) else dirs
        self.l_basis = np.array([self._perp_basis(d) for d in self.l_template_d]).reshape(-1, 2, 3)

        # Per-(view, foot group) shifts, only where that group is observed in that view.
        vg_keys = sorted({(vindex[o["image"]], groups[o["landmark"]]) for o in pts if groups[o["landmark"]] != "leg"})
        self.vg_keys = vg_keys
        vg_index = {k: i for i, k in enumerate(vg_keys)}
        self.vg_sigma = np.array([GROUP_SIGMA_MM.get(grp, GROUP_SIGMA_DEFAULT_MM) for _, grp in vg_keys])

        self.op_v = np.array([vindex[o["image"]] for o in pts], int)
        self.op_p = np.array([pindex[o["landmark"]] for o in pts], int)
        self.op_uv = np.array([o["xy_mm"] for o in pts], float).reshape(-1, 2)
        self.op_sigma = np.array([o["sigma_mm"] for o in pts], float)
        self.op_foot = self.point_is_foot[self.op_p] if len(pts) else np.zeros(0, bool)
        self.op_vg = np.array([vg_index.get((vindex[o["image"]], groups[o["landmark"]]), -1) for o in pts], int)
        self.op_ref = [(o["image"], o["landmark"]) for o in pts]

        self.ol_v = np.array([vindex[o["image"]] for o in lns], int)
        self.ol_l = np.array([lindex[o["landmark"]] for o in lns], int)
        abc = []
        for o in lns:
            sp = self.views[vindex[o["image"]]].spacing
            a_, b_, c_ = o["line_px"]
            abc.append([a_, b_, c_ * sp])
        self.ol_abc = np.array(abc, float).reshape(-1, 3)
        self.ol_sigma = np.array([o["sigma_mm"] for o in lns], float)
        self.ol_ref = [(o["image"], o["landmark"]) for o in lns]

        self.sid = np.array([v.sid for v in self.views])
        self.c0 = np.array([v.c0 for v in self.views]).reshape(-1, 2)
        self.c_sigma = np.array([v.c_sigma for v in self.views]).reshape(-1, 2)
        self.view_is_foot = np.array([v.body == "foot" for v in self.views])
        all_pts = template["points"]
        self.ref_body = {
            body: np.mean(
                [np.array(p, float) for k, p in all_pts.items() if (groups[k] == "leg") == (body == "leg")], axis=0
            )
            for body in ("leg", "foot")
        }

        nP, nL, nV, nVG = len(self.point_ids), len(self.line_ids), len(self.views), len(vg_keys)
        sizes = [
            ("S", 1),
            ("X", nP * 3),
            ("L", nL * 5),
            ("W", nV * 3),
            ("T", nV * 3),
            ("C", nV * 2),
            ("PHI", nV * 3),
            ("TAU", nV * 3),
            ("D", nVG * 3),
        ]
        self.offsets: dict[str, tuple[int, int]] = {}
        o = 0
        for name, n in sizes:
            self.offsets[name] = (o, n)
            o += n
        self.n_params = o
        self.r_nom_all = np.array([v.r_nom for v in self.views]).reshape(-1, 3, 3)
        self.sig_dir = np.array([[v.sigma_dir, v.sigma_dir, g.SIGMA_ROLL_DEG * g.DEG] for v in self.views]).reshape(
            -1, 3
        )
        self.r_init = self.r_nom_all.copy()
        self._sparsity = None

    @staticmethod
    def _perp_basis(d: np.ndarray) -> np.ndarray:
        helper = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = np.cross(d, helper)
        e1 /= np.linalg.norm(e1)
        return np.stack([e1, np.cross(d, e1)])

    # ----- parameters -------------------------------------------------------------------
    def block(self, theta: np.ndarray, name: str, width: int) -> np.ndarray:
        o, n = self.offsets[name]
        return theta[o : o + n].reshape(-1, width)

    def col(self, name: str, row: int, width: int) -> list[int]:
        o, _ = self.offsets[name]
        return list(range(o + row * width, o + (row + 1) * width))

    def unpack(self, theta: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "S": self.block(theta, "S", 1),
            "X": self.block(theta, "X", 3),
            "L": self.block(theta, "L", 5),
            "W": self.block(theta, "W", 3),
            "T": self.block(theta, "T", 3),
            "C": self.block(theta, "C", 2),
            "PHI": self.block(theta, "PHI", 3),
            "TAU": self.block(theta, "TAU", 3),
            "D": self.block(theta, "D", 3),
        }

    def rotations(self, p: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        r_cam = g.rot(p["W"]) @ self.r_init if len(self.views) else np.zeros((0, 3, 3))
        r_phi = g.rot(p["PHI"]) if len(self.views) else np.zeros((0, 3, 3))
        return r_cam, r_phi

    def line_dirs(self, L: np.ndarray) -> np.ndarray:
        d = self.l_template_d + L[:, 3:4] * self.l_basis[:, 0] + L[:, 4:5] * self.l_basis[:, 1]
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def to_camera(self, p, r_cam, r_phi, v_idx, x_body, is_foot) -> np.ndarray:
        x = x_body
        if np.any(is_foot):
            moved = np.einsum("nij,nj->ni", r_phi[v_idx], x - self.a) + self.a + p["TAU"][v_idx]
            x = np.where(is_foot[:, None], moved, x)
        return np.einsum("nij,nj->ni", r_cam[v_idx], x) + p["T"][v_idx]

    # ----- residuals --------------------------------------------------------------------
    def default_targets(self) -> dict[str, np.ndarray]:
        nV = len(self.views)
        return {
            "s_prior": np.zeros(1),
            "uv": self.op_uv.copy(),
            "line": np.zeros((len(self.ol_v), 2)),
            "x_prior": self.x_template.copy(),
            "lp_prior": self.l_template_p.copy(),
            "ld_prior": np.zeros((len(self.line_ids), 2)),
            "dir_prior": np.zeros((nV, 3)),
            "h_prior": np.full(nV, HEIGHT_PRIOR_MM[0]),
            "c_prior": np.zeros((nV, 2)),
            "phi_prior": np.zeros((nV, 3)),
            "tau_prior": np.zeros((nV, 3)),
            "d_prior": np.zeros((len(self.vg_keys), 3)),
        }

    def residuals(self, theta: np.ndarray, tg: dict[str, np.ndarray]) -> np.ndarray:
        p = self.unpack(theta)
        r_cam, r_phi = self.rotations(p)
        out = []

        # Landmark points.
        if len(self.op_v):
            xb = p["X"][self.op_p].copy()
            has = self.op_vg >= 0
            xb[has] += p["D"][self.op_vg[has]]
            xc = self.to_camera(p, r_cam, r_phi, self.op_v, xb, self.op_foot)
            uv = self.sid[self.op_v, None] * xc[:, :2] / xc[:, 2:3] + self.c0[self.op_v] + p["C"][self.op_v]
            out.append(((uv - tg["uv"]) / self.op_sigma[:, None]).ravel())

        # Shaft lines: both ends of the 3D segment should project onto the marked 2D line.
        if len(self.ol_v):
            P = p["L"][self.ol_l, :3]
            d = self.line_dirs(p["L"])[self.ol_l]
            no_foot = np.zeros(len(self.ol_v), bool)
            ends = []
            for pt in (P, P + LINE_LEN_MM * d):
                xc = self.to_camera(p, r_cam, r_phi, self.ol_v, pt, no_foot)
                uv = self.sid[self.ol_v, None] * xc[:, :2] / xc[:, 2:3] + self.c0[self.ol_v] + p["C"][self.ol_v]
                ends.append(np.sum(self.ol_abc[:, :2] * uv, axis=1) + self.ol_abc[:, 2])
            dist = np.stack(ends, axis=1)
            out.append(((dist - tg["line"]) / self.ol_sigma[:, None]).ravel())

        # Typical foot shape, scaled to this foot's size.
        scale = np.exp(p["S"][0, 0])
        out.append((p["S"].ravel() - tg["s_prior"]) / SCALE_SIGMA_LOG)
        out.append(((p["X"] - scale * tg["x_prior"]) / TEMPLATE_SIGMA_MM).ravel())
        if len(self.line_ids):
            out.append(((p["L"][:, :3] - scale * tg["lp_prior"]) / LINE_POINT_SIGMA_MM).ravel())
            out.append(((p["L"][:, 3:] - tg["ld_prior"]) / LINE_DIR_SIGMA_RAD).ravel())

        # Standard positioning: beam direction and in-plane roll relative to the body.
        r_rel = np.where(self.view_is_foot[:, None, None], r_cam @ r_phi, r_cam)
        err = Rotation.from_matrix(r_rel @ np.transpose(self.r_nom_all, (0, 2, 1))).as_rotvec()
        out.append(((err - tg["dir_prior"]) / self.sig_dir).ravel())

        # Height of the body above the detector.
        ref = np.array([self.ref_body[v.body] for v in self.views])
        xc = self.to_camera(p, r_cam, r_phi, np.arange(len(self.views)), ref, self.view_is_foot)
        height = self.sid - xc[:, 2]
        out.append((height - tg["h_prior"]) / HEIGHT_PRIOR_MM[1])

        # Central ray, joint motion, shifts within the foot.
        out.append(((p["C"] - tg["c_prior"]) / self.c_sigma).ravel())
        out.append(((p["PHI"] - tg["phi_prior"]) / (PHI_SIGMA_DEG * g.DEG)).ravel())
        out.append(((p["TAU"] - tg["tau_prior"]) / TAU_SIGMA_MM).ravel())
        if len(self.vg_keys):
            out.append(((p["D"] - tg["d_prior"]) / self.vg_sigma[:, None]).ravel())
        return np.concatenate(out)

    def sparsity(self):
        if self._sparsity is not None:
            return self._sparsity
        rows: list[list[int]] = []
        for k in range(len(self.op_v)):
            v, pi = self.op_v[k], self.op_p[k]
            cols = self.col("X", pi, 3) + self.col("W", v, 3) + self.col("T", v, 3) + self.col("C", v, 2)
            if self.op_foot[k]:
                cols += self.col("PHI", v, 3) + self.col("TAU", v, 3)
            if self.op_vg[k] >= 0:
                cols += self.col("D", self.op_vg[k], 3)
            rows += [cols, cols]
        for k in range(len(self.ol_v)):
            v = self.ol_v[k]
            cols = self.col("L", self.ol_l[k], 5) + self.col("W", v, 3) + self.col("T", v, 3) + self.col("C", v, 2)
            rows += [cols, cols]
        rows.append(self.col("S", 0, 1))
        for i in range(len(self.point_ids)):
            rows += [self.col("X", i, 3) + self.col("S", 0, 1)] * 3
        for i in range(len(self.line_ids)):
            rows += [self.col("L", i, 5) + self.col("S", 0, 1)] * 3
        for i in range(len(self.line_ids)):
            rows += [self.col("L", i, 5)] * 2
        for v, view in enumerate(self.views):
            cols = self.col("W", v, 3) + (self.col("PHI", v, 3) if view.body == "foot" else [])
            rows += [cols] * 3
        for v, view in enumerate(self.views):
            cols = self.col("W", v, 3) + self.col("T", v, 3)
            if view.body == "foot":
                cols += self.col("PHI", v, 3) + self.col("TAU", v, 3)
            rows.append(cols)
        for v in range(len(self.views)):
            rows += [self.col("C", v, 2)] * 2
        for v in range(len(self.views)):
            rows += [self.col("PHI", v, 3)] * 3
        for v in range(len(self.views)):
            rows += [self.col("TAU", v, 3)] * 3
        for i in range(len(self.vg_keys)):
            rows += [self.col("D", i, 3)] * 3
        s = lil_matrix((len(rows), self.n_params), dtype=np.int8)
        for r, cols in enumerate(rows):
            s[r, cols] = 1
        self._sparsity = s.tocsr()
        return self._sparsity

    # ----- solving ----------------------------------------------------------------------
    def initial(self, rng: np.random.Generator | None = None) -> np.ndarray:
        theta = np.zeros(self.n_params)
        p = self.unpack(theta)
        p["X"][:] = self.x_template
        if len(self.line_ids):
            p["L"][:, :3] = self.l_template_p
        r_init = []
        for v, view in enumerate(self.views):
            sel = self.op_v == v
            xt = self.x_template[self.op_p[sel]]
            uv = self.op_uv[sel]
            r0 = view.r_nom
            if rng is not None:
                r0 = g.rot(rng.normal(0, 8 * g.DEG, 3)) @ r0
            psi = 0.0
            if sel.sum() >= 2:
                q = (xt @ r0.T)[:, :2]
                q = q - q.mean(0)
                u = uv - uv.mean(0)
                psi = float(np.arctan2(np.sum(q[:, 0] * u[:, 1] - q[:, 1] * u[:, 0]), np.sum(q * u)))
            r = g.rot_z(psi) @ r0
            r_init.append(r)
            z = view.sid - HEIGHT_PRIOR_MM[0]
            if sel.any():
                xy = (uv.mean(0) - view.c0) * z / view.sid
                center = xt.mean(0)
            else:
                xy = np.zeros(2)
                center = self.ref_body[view.body]
            p["T"][v] = np.array([*xy, z]) - r @ center
            if rng is not None:
                p["PHI"][v] = rng.normal(0, 5 * g.DEG, 3)
        self.r_init = np.array(r_init).reshape(-1, 3, 3)
        return theta

    def solve(self, starts: int = 4, seed: int = 0) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        best = None
        tg = self.default_targets()
        for s in range(max(1, starts)):
            x0 = self.initial(None if s == 0 else rng)
            r_init = self.r_init.copy()
            res = least_squares(
                self.residuals,
                x0,
                args=(tg,),
                jac_sparsity=self.sparsity(),
                method="trf",
                x_scale="jac",
                ftol=1e-8,
                xtol=1e-8,
                gtol=1e-8,
                max_nfev=300,
            )
            if best is None or res.cost < best["res"].cost:
                best = {"res": res, "r_init": r_init, "start": s}
        self.r_init = best["r_init"]
        return best

    def refit(self, theta0: np.ndarray, tg: dict[str, np.ndarray]) -> np.ndarray:
        res = least_squares(
            self.residuals,
            theta0,
            args=(tg,),
            jac_sparsity=self.sparsity(),
            method="trf",
            x_scale="jac",
            ftol=1e-7,
            xtol=1e-7,
            gtol=1e-7,
            max_nfev=150,
        )
        return res.x

    # ----- derived quantities -----------------------------------------------------------
    def derived(self, theta: np.ndarray) -> dict[str, float]:
        p = self.unpack(theta)
        r_cam, r_phi = self.rotations(p)
        out: dict[str, float] = {"scale": float(np.exp(p["S"][0, 0]))}
        dirs: dict[str, np.ndarray] = {}
        for v, view in enumerate(self.views):
            r_rel = r_cam[v] @ r_phi[v] if view.body == "foot" else r_cam[v]
            d = r_rel[2]  # beam direction in body coordinates
            dirs[view.name] = d
            angle, tilt = g.view_angles(view.key, d)
            roll = g.rotvec(r_rel @ view.r_nom.T)[2] / g.DEG
            xc = self.to_camera(
                p, r_cam, r_phi, np.array([v]), self.ref_body[view.body][None], np.array([view.body == "foot"])
            )[0]
            n = view.name
            out[f"{n}|angle_deg"] = angle
            out[f"{n}|tilt_deg"] = tilt
            out[f"{n}|roll_deg"] = roll
            out[f"{n}|magnification"] = view.sid / xc[2]
            out[f"{n}|height_mm"] = view.sid - xc[2]
            c = (view.c0 + p["C"][v]) / view.spacing
            out[f"{n}|central_ray_x_px"] = c[0]
            out[f"{n}|central_ray_y_px"] = c[1]
            flex, ever, add = p["PHI"][v] / g.DEG
            out[f"{n}|foot_flexion_deg"] = flex
            out[f"{n}|foot_eversion_deg"] = ever
            out[f"{n}|foot_adduction_deg"] = add
        for i, v1 in enumerate(self.views):
            for v2 in self.views[i + 1 :]:
                if v1.exam == v2.exam:
                    cosang = np.clip(dirs[v1.name] @ dirs[v2.name], -1, 1)
                    out[f"pair|{v1.name}|{v2.name}|angle_deg"] = float(np.arccos(cosang) / g.DEG)
                rel = r_phi[self.views.index(v1)].T @ r_phi[self.views.index(v2)]
                out[f"motion|{v1.name}|{v2.name}|deg"] = float(np.linalg.norm(g.rotvec(rel)) / g.DEG)
        for i, pid in enumerate(self.point_ids):
            for j, ax in enumerate("xyz"):
                out[f"point|{pid}|{ax}"] = float(p["X"][i, j])
        if len(self.line_ids):
            dl = self.line_dirs(p["L"])
            for i, lid in enumerate(self.line_ids):
                for j, ax in enumerate("xyz"):
                    out[f"line|{lid}|point_{ax}"] = float(p["L"][i, j])
                    out[f"line|{lid}|dir_{ax}"] = float(dl[i, j])
        return out

    def laplace(self, theta: np.ndarray, jac) -> tuple[list[str], np.ndarray, np.ndarray]:
        J = jac.toarray() if hasattr(jac, "toarray") else np.asarray(jac)
        H = J.T @ J
        cov = np.linalg.pinv(H, rcond=1e-12)
        names = list(self.derived(theta).keys())
        base = np.array(list(self.derived(theta).values()))
        G = np.zeros((len(base), len(theta)))
        h = 1e-6
        for j in range(len(theta)):
            tp = theta.copy()
            tm = theta.copy()
            tp[j] += h
            tm[j] -= h
            G[:, j] = (np.array(list(self.derived(tp).values())) - np.array(list(self.derived(tm).values()))) / (2 * h)
        var = np.einsum("ij,jk,ik->i", G, cov, G)
        return names, base, np.sqrt(np.maximum(var, 0))

    def monte_carlo(self, theta: np.ndarray, n: int, seed: int = 1) -> np.ndarray:
        """Randomize-then-optimize samples of the derived quantities, shape (n, n_derived)."""
        rng = np.random.default_rng(seed)
        base_tg = self.default_targets()
        nV = len(self.views)
        samples = []
        sig_dir = self.sig_dir
        for _ in range(n):
            tg = {k: v.copy() for k, v in base_tg.items()}
            tg["uv"] += rng.normal(size=tg["uv"].shape) * self.op_sigma[:, None]
            tg["line"] += rng.normal(size=tg["line"].shape) * self.ol_sigma[:, None]
            tg["s_prior"] += rng.normal(0, SCALE_SIGMA_LOG, 1)
            tg["x_prior"] += rng.normal(0, TEMPLATE_SIGMA_MM, tg["x_prior"].shape)
            tg["lp_prior"] += rng.normal(0, LINE_POINT_SIGMA_MM, tg["lp_prior"].shape)
            tg["ld_prior"] += rng.normal(0, LINE_DIR_SIGMA_RAD, tg["ld_prior"].shape)
            tg["dir_prior"] += rng.normal(size=(nV, 3)) * sig_dir
            tg["h_prior"] += rng.normal(0, HEIGHT_PRIOR_MM[1], nV)
            tg["c_prior"] += rng.normal(size=(nV, 2)) * self.c_sigma
            tg["phi_prior"] += rng.normal(size=(nV, 3)) * PHI_SIGMA_DEG * g.DEG
            tg["tau_prior"] += rng.normal(0, TAU_SIGMA_MM, (nV, 3))
            tg["d_prior"] += rng.normal(size=tg["d_prior"].shape) * self.vg_sigma[:, None]
            x = self.refit(theta, tg)
            samples.append(list(self.derived(x).values()))
        return np.array(samples)

    def diagnostics(self, theta: np.ndarray) -> dict[str, Any]:
        tg = self.default_targets()
        r = self.residuals(theta, tg)
        n_pt = 2 * len(self.op_v)
        n_ln = 2 * len(self.ol_v)
        rp = r[:n_pt].reshape(-1, 2)
        rl = r[n_pt : n_pt + n_ln].reshape(-1, 2)
        per_view: dict[str, Any] = {}
        for v, view in enumerate(self.views):
            sel = self.op_v == v
            mm = rp[sel] * self.op_sigma[sel, None]
            per_view[view.name] = {
                "points": int(sel.sum()),
                "lines": int((self.ol_v == v).sum()),
                "reprojection_rms_mm": float(np.sqrt(np.mean(np.sum(mm**2, axis=1)))) if sel.any() else None,
            }
        outliers = [
            {
                "image": self.op_ref[k][0],
                "landmark": self.op_ref[k][1],
                "normalized_error": float(np.linalg.norm(rp[k])),
            }
            for k in range(len(rp))
            if np.linalg.norm(rp[k]) > 3.0
        ] + [
            {"image": self.ol_ref[k][0], "landmark": self.ol_ref[k][1], "normalized_error": float(np.abs(rl[k]).max())}
            for k in range(len(rl))
            if np.abs(rl[k]).max() > 3.0
        ]
        n_obs = n_pt + n_ln
        return {
            "observations": int(n_obs),
            "data_chi2_per_residual": float(np.sum(r[:n_obs] ** 2) / max(n_obs, 1)),
            "prior_chi2_per_residual": float(np.sum(r[n_obs:] ** 2) / max(len(r) - n_obs, 1)),
            "views": per_view,
            "outliers": outliers,
        }
