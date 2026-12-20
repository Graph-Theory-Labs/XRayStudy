from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from bones.align import similarity
from bones.fit.fit import DEVICE, blur, highpass, ncc, _gauss_kernel
from bones.fit.render import AtlasBone, axis_angle, bone_to_grid, grid_to_body

ROOT = Path(__file__).resolve().parents[1]


def test_axis_angle_matches_scipy():
    for v in ([0.0, 0.0, 0.0], [0.3, -0.2, 0.5], [1e-7, 0, 0]):
        r = axis_angle(torch.tensor(v, dtype=torch.float64)).numpy()
        assert np.allclose(r, Rotation.from_rotvec(v).as_matrix(), atol=1e-6)


def _toy_bone() -> AtlasBone:
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    A = Rotation.from_rotvec([0.1, 0.2, -0.3]).as_matrix()
    return AtlasBone(
        name="toy",
        is_leg=False,
        sdf_mean=torch.zeros(4, 4, 4),
        modes=torch.zeros(1, 4, 4, 4),
        mode_std=t([1.0]),
        hu=torch.zeros(1, 1, 4, 4, 4),
        origin=t([0, 0, 0]),
        spacing=1.0,
        shape=(4, 4, 4),
        A=t(A),
        b=t([5, -3, 2]),
        center=t([6, -2, 3]),
        corners=torch.zeros(8, 3),
    )


def test_bone_grid_round_trip():
    bone = _toy_bone()
    q = torch.rand(50, 3) * 3
    s = torch.tensor(1.07)
    r = axis_angle(torch.tensor([0.05, -0.02, 0.1]))
    t = torch.tensor([1.0, -2.0, 0.5])
    body = grid_to_body(q, bone, s, r, t)
    assert torch.allclose(bone_to_grid(body, bone, s, r, t), q, atol=1e-4)


def test_highpass_removes_smooth_background_and_ncc():
    torch.manual_seed(0)
    yy, xx = torch.meshgrid(torch.arange(64.0, device=DEVICE), torch.arange(64.0, device=DEVICE), indexing="ij")
    edges = (torch.rand(64, 64, device=DEVICE) > 0.97).float()
    img = 0.02 * xx + 0.01 * yy + edges
    mask = torch.ones(64, 64, dtype=torch.bool, device=DEVICE)
    k = _gauss_kernel(3.0)
    hp = highpass(img, mask, k)
    hp_edges = highpass(edges, mask, k)
    w = torch.ones(64, 64, device=DEVICE)
    assert float(ncc(hp, hp_edges, w)) > 0.95  # the ramp is gone
    assert abs(float(ncc(hp, 2.5 * hp_edges + 7, w)) - float(ncc(hp, hp_edges, w))) < 1e-5  # gain/offset invariant
    one = torch.ones(10, 10, device=DEVICE)
    assert torch.allclose(blur(one, k), one, atol=1e-6)


@pytest.mark.skipif(
    not (ROOT / "data/atlas/bones/talus.npz").exists() or not torch.cuda.is_available(),
    reason="needs the atlas and a GPU",
)
def test_rendering_a_bone_gives_plausible_attenuation():
    from bones.fit.render import load_bones, render_view

    bones = load_bones(ROOT / "data/atlas", device="cuda", names=("talus",))
    b = bones["talus"]
    # Camera 900 mm above the talus, looking straight down its z axis.
    r_cam = torch.tensor([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]], device="cuda")
    t_cam = torch.tensor([0.0, 0.0, 900.0], device="cuda") - r_cam @ b.center
    rays = torch.tensor([[0.0, 0.0, 1.0], [0.2, 0.2, 1.0]], device="cuda")
    eye = torch.eye(3, device="cuda")
    zero = torch.zeros(3, device="cuda")
    val, _ = render_view(
        rays,
        (800.0, 1000.0),
        0.5,
        r_cam,
        t_cam,
        eye,
        zero,
        zero,
        bones,
        torch.tensor(1.0, device="cuda"),
        {"talus": eye},
        {"talus": zero},
        {},
        0.3,
        45.0,
    )
    # Through the middle of the talus: roughly 30-50 mm of bone at a few hundred HU -> a few tenths of a neper.
    assert 0.05 < float(val[0]) < 2.0
    assert float(val[1]) < 1e-3  # a ray far off to the side misses it


def test_glb_export_keeps_vertex_colors(tmp_path):
    import trimesh

    from bones.atlas.export import export_glb

    box = trimesh.creation.box(extents=(10, 10, 10))
    colors = np.tile(np.array([[255, 70, 60]], np.uint8), (len(box.vertices), 1))
    export_glb({"talus": (box.vertices, box.faces)}, tmp_path / "t.glb", {}, {"talus": colors})
    loaded = trimesh.load(tmp_path / "t.glb")
    mesh = next(iter(loaded.geometry.values()))
    assert mesh.visual.kind == "vertex"
    assert tuple(mesh.visual.vertex_colors[0][:3]) == (255, 70, 60)


def test_similarity_recovers_scale_rotation_shift():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(500, 3)) * [20, 12, 8]
    R = Rotation.from_euler("xyz", [30, -50, 80], degrees=True).as_matrix()
    b = 1.07 * a @ R.T + [5.0, -3.0, 40.0]
    s, R2, t = similarity(a, b)
    assert s == pytest.approx(1.07, abs=1e-9)
    assert np.allclose(R2, R, atol=1e-9) and np.allclose(t, [5.0, -3.0, 40.0], atol=1e-9)


def test_ct_talus_align_finds_the_pose_from_a_bad_start():
    import trimesh

    from bones.fit.ct_talus import align

    # an asymmetric "bone": a long box with a knob, so the PCA starts have one right answer
    m = trimesh.util.concatenate(
        [trimesh.creation.box(extents=(40, 20, 12)), trimesh.creation.icosphere(radius=6).apply_translation([14, 8, 6])]
    )
    m = m.subdivide().subdivide()
    R = Rotation.from_euler("xyz", [120, 35, -70], degrees=True).as_matrix()
    target = 1.03 * m.vertices @ R.T + [100, -20, 7]
    red = np.zeros(len(m.faces), bool)
    out = align(m.vertices, m.faces, red, target)
    assert out["s"] == pytest.approx(1.03, abs=0.01)
    assert np.abs(out["s"] * m.vertices @ out["R"].T + out["t"] - target).max() < 0.5


def test_ct_talus_majority_removes_lone_red_faces():
    import trimesh

    from bones.fit.ct_talus import _majority

    m = trimesh.creation.icosphere(subdivisions=3)
    red = np.zeros(len(m.faces), bool)
    red[0] = True  # a lone red face goes
    patch = np.unique(m.face_adjacency[np.isin(m.face_adjacency, [100]).any(1)])
    red[patch] = True  # a face and its neighbors stay
    out = _majority(m, red)
    assert not out[0] and out[100]


def test_shape_modes_do_not_change_bone_volume():
    n = 32
    g = torch.stack(torch.meshgrid(*[torch.arange(n, dtype=torch.float32)] * 3, indexing="ij"), -1) - (n - 1) / 2
    r = torch.linalg.norm(g, dim=-1)
    bone = _toy_bone()
    bone.sdf_mean, bone.shape = r - 9.0, (n, n, n)  # a ball, radius 9 cells
    # One mode that grows the ball and one that squashes it along x.
    bone.modes, bone.mode_std = (
        torch.stack([-torch.ones_like(r), (g[..., 0] / r.clamp_min(1)) ** 2 - 1 / 3]),
        torch.tensor([1.5, 2.0]),
    )
    vol = lambda s: float((s < 0).sum())
    base = vol(bone.sdf(None))
    c = torch.tensor([1.0, 1.0], requires_grad=True)
    out = bone.sdf(c)
    assert (
        vol(bone.sdf_mean + torch.tensordot(c.detach() * bone.mode_std, bone.modes, dims=1)) > 1.2 * base
    )  # the modes alone would grow it
    assert abs(vol(out) - base) / base < 0.04  # about 1% in length
    span = lambda s: [float((s < 0).any(dim=tuple(d for d in range(3) if d != ax)).sum()) for ax in range(3)]
    assert span(out)[0] < span(out)[1]  # still squashed: shape is kept
    out.sum().backward()
    assert torch.isfinite(c.grad).all()


def test_triangulate_finds_where_rays_meet_and_trusts_the_heavier_ones():
    from bones.fit.fractures import triangulate

    p = np.array([12.0, -30.0, 5.0])
    sources = np.array([[0.0, 0.0, 900.0], [900.0, 0.0, 100.0], [-600.0, 0.0, 700.0]])
    rays = [(o, (p - o) / np.linalg.norm(p - o), 1.0) for o in sources]
    found, miss = triangulate(rays)
    assert np.allclose(found, p) and np.allclose(miss, 0, atol=1e-9)
    # Two parallel-plane rays 4 mm apart along y: the point sits nearer the heavier one.
    apart = [
        (np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 3.0),
        (np.array([0.0, 4.0, 0.0]), np.array([0.0, 0.0, 1.0]), 1.0),
    ]
    found, miss = triangulate(apart)
    assert np.allclose(found, [0, 1, 0]) and np.allclose(miss, [1, 3])


def test_marks_are_read_at_the_films_own_pixel_size():
    from types import SimpleNamespace

    from bones.fit.fractures import ray_in_foot

    def state(film_pixel_mm: float) -> SimpleNamespace:
        view = SimpleNamespace(
            name="film",
            sid=1000.0,
            principal=np.array([100.0, 120.0]),
            film_pixel_mm=film_pixel_mm,
            r_cam_leg=np.diag([1.0, -1.0, -1.0]),
            t_cam=np.array([0.0, 0.0, 950.0]),
        )
        zero = torch.zeros(3, device=DEVICE)
        params = {
            "cam_rot:0": zero,
            "cam_trans:0": zero,
            "cam_depth:0": zero[:1],
            "foot_rot:0": zero,
            "foot_trans:0": zero,
        }
        return SimpleNamespace(
            views=[SimpleNamespace(view=view)], params=params, side=SimpleNamespace(ankle_center=np.zeros(3))
        )

    target = np.array([10.0, 20.0, 5.0])  # foot frame
    cam = np.diag([1.0, -1.0, -1.0]) @ target + [0, 0, 950.0]
    mm = 1000.0 * cam[:2] / cam[2] + [100.0, 120.0]  # where it lands on the detector
    for spacing in (0.15, 0.2):
        o, d = ray_in_foot(state(spacing), "film", mm / spacing)
        assert np.linalg.norm(np.cross(d, target - o)) < 1e-2
