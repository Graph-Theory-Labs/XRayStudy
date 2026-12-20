import numpy as np
import torch

from bones.synth import drr
from bones.synth.generate import SID_MM, View, project
from bones.synth.volume import isolate


def _camera(spacing: float, shape: tuple[int, int, int], depth: float = 900.0) -> np.ndarray:
    """Camera looking along world +z at the middle of a volume whose voxel i sits at world i * spacing."""
    m = np.eye(4)
    center = (np.array(shape) - 1) * spacing / 2
    m[:3, 3] = [-center[0], -center[1], depth - center[2]]
    return m


def _view(cam: np.ndarray, rows: int = 81, cols: int = 81, pixel_mm: float = 0.5) -> View:
    c = np.array([(cols - 1) * pixel_mm / 2, (rows - 1) * pixel_mm / 2])
    return View("foot-ap", (rows, cols), pixel_mm, c, cam, {})


def _render(dens: np.ndarray, spacing: float, view: View, **kw) -> np.ndarray:
    world_from_vox = np.diag([spacing, spacing, spacing, 1.0])
    vol = drr.Volume(torch.as_tensor(dens), kw.pop("extend_axis", None), kw.pop("extend_dir", None))
    vox_from_cam = np.linalg.inv(world_from_vox) @ np.linalg.inv(view.cam_from_world)
    return drr.render(vol, vox_from_cam, SID_MM, view.principal_mm, view.shape, view.pixel_mm, **kw).numpy()


def test_water_cube_attenuates_by_its_thickness():
    dens = np.full((30, 30, 30), 1000.0, np.float32)  # water
    view = _view(_camera(1.0, dens.shape))
    img = _render(dens, 1.0, view, mu_water=0.02, bone_gain=1.0, n_samples=256)
    assert abs(img[40, 40] - 0.02 * 29) < 0.02  # 29 mm between the first and last voxel centers
    assert img[0, 0] == 0  # outside the cube's shadow


def test_bright_spot_lands_where_the_landmark_projects():
    dens = np.zeros((40, 40, 40), np.float32)
    spot = np.array([27, 12, 20])
    dens[tuple(spot)] = 3000.0
    spacing = 0.8
    view = _view(_camera(spacing, dens.shape))
    img = _render(dens, spacing, view, n_samples=512)
    row, col = np.unravel_index(np.argmax(img), img.shape)
    x, y = project(view, (spot * spacing)[None])[0]
    assert abs(col - x) <= 1 and abs(row - y) <= 1
    assert x > 40 and y < 40  # +x is to the right, +y is down the image


def test_leg_continues_past_the_scan_edge_along_its_axis():
    dens = np.zeros((40, 40, 40), np.float32)
    dens[18:22, 10:, 18:22] = 1000.0  # a rod leaving through the +y face
    cam = _camera(1.0, dens.shape)
    view = _view(cam, rows=161, cols=81)
    kw = dict(mu_water=0.02, bone_gain=1.0)
    cut = _render(dens, 1.0, view, **kw)
    lean = np.array([0.5, 1.0, 0.0])  # the rod carries on, leaning toward +x
    ext = _render(dens, 1.0, view, extend_axis=1, extend_dir=lean, extend_mm=30.0, **kw)
    beyond = project(view, np.array([[19.5 + 5.0, 39.0 + 10.0, 19.5]]))[0].round().astype(int)
    assert cut[beyond[1], beyond[0]] == 0
    assert ext[beyond[1], beyond[0]] > 0.05
    straight = project(view, np.array([[19.5, 39.0 + 10.0, 19.5]]))[0].round().astype(int)
    assert ext[straight[1], straight[0]] == 0  # it leans; it doesn't go straight on
    inside = project(view, np.array([[19.5, 25.0, 19.5]]))[0].round().astype(int)
    assert np.isclose(cut[inside[1], inside[0]], ext[inside[1], inside[0]])


def test_bone_gain_only_changes_bone():
    d = torch.tensor([0.0, 500.0, 1000.0, 1500.0])
    lo, hi = drr.hu_to_mu(d, 0.02, 1.0), drr.hu_to_mu(d, 0.02, 2.0)
    assert torch.allclose(lo[:3], hi[:3]) and hi[3] > lo[3]
    assert torch.allclose(lo, torch.tensor([0.0, 0.01, 0.02, 0.03]))


def test_isolate_keeps_one_foot_and_drops_the_sheet_and_the_other_foot():
    ct = np.full((60, 40, 40), -1000.0, np.float32)
    ct[8:24, 10:30, 10:30] = 0.0  # this foot's soft tissue
    ct[36:52, 10:30, 10:30] = 0.0  # the other foot's
    ct[:, 30:31, :] = 0.0  # a sheet touching both
    own, other = np.zeros(ct.shape, bool), np.zeros(ct.shape, bool)
    own[12:20, 16:24, 16:24] = True
    other[40:48, 16:24, 16:24] = True
    ct[own | other] = 800.0
    keep = isolate(ct, own, other, np.ones(3))
    assert keep[own].all() and not keep[other].any()
    assert keep[8:24, 10:30, 10:30].mean() > 0.9
    assert not keep[36:52].any()
    assert keep[:, 30:31, :].mean() < 0.2


def test_isolate_drops_the_cradle_the_leg_rests_on_but_keeps_dense_spots_inside_the_foot():
    ct = np.full((60, 140, 40), -1000.0, np.float32)
    ct[20:40, 10:30, 8:32] = 0.0  # soft tissue
    own = np.zeros(ct.shape, bool)
    own[26:34, 16:24, 12:28] = True
    ct[own] = 800.0
    ct[24:27, 12:15, 18:21] = 600.0  # an unlabeled dense spot inside the foot (a sesamoid)
    ct[40:43, 5:135, :] = 400.0  # a 3 mm cradle wall, flat against the skin and running on far past the foot
    keep = isolate(ct, own, np.zeros(ct.shape, bool), np.ones(3))
    assert not keep[40:43].any()
    assert keep[24:27, 12:15, 18:21].all()
    assert keep[20:38, 10:30, 8:32].mean() > 0.9


def test_bending_moves_the_foot_rigidly_and_leaves_the_leg():
    from bones.stage3 import geometry as g
    from bones.synth.pose import blend_weights, warp

    dens = np.zeros((30, 60, 50), np.float32)
    leg = np.zeros(dens.shape, bool)
    foot = np.zeros(dens.shape, bool)
    leg[12:18, 8:14, 28:48] = True  # a shin, running up z
    foot[12:18, 8:40, 12:18] = True  # a foot, running forward along y
    dens[8:22, 4:44, 8:50] = 1000.0  # soft tissue around both
    dens[leg | foot] = 2000.0
    weight = blend_weights(leg, foot, np.ones(3))
    assert weight[leg].max() == 0 and weight[foot].min() == 1

    center, axis, angle = np.array([15.0, 11.0, 23.0]), np.array([1.0, 0.0, 0.0]), 30 * g.DEG
    out, world_from_vox = warp(torch.as_tensor(dens), torch.as_tensor(weight), np.eye(4), center, axis, angle)
    out = out.numpy()
    inv = np.linalg.inv(world_from_vox)

    def at(p):
        return out[tuple(np.rint(inv[:3, :3] @ p + inv[:3, 3]).astype(int))]

    r = g.rot(axis * angle)
    toe, shin = np.array([15.0, 36.0, 15.0]), np.array([15.0, 11.0, 40.0])
    assert at(center + r @ (toe - center)) > 1900  # the toe end of the foot bone arrived, turned upward
    assert (center + r @ (toe - center))[2] > toe[2] + 5
    assert at(shin) > 1900  # the shin hasn't moved
    assert at(toe) < 1500  # and the foot bone has left its old place
    # Bone volume is kept to within the resampling blur.
    assert abs((out > 1500).sum() - (dens > 1500).sum()) / (dens > 1500).sum() < 0.15


def test_flexion_is_zero_when_the_frames_coincide():
    from bones.stage3 import geometry as g
    from bones.synth.pose import flexion_deg

    eye = np.eye(3)
    assert abs(flexion_deg(eye, eye)) < 1e-9
    pointed = eye @ g.rot(np.array([1.0, 0, 0]) * -30 * g.DEG).T  # foot axes turned toes-down about the lateral axis
    assert abs(flexion_deg(eye, pointed) + 30) < 1e-6


def _disc(shape: tuple[int, int], center: tuple[float, float], radius: float) -> np.ndarray:
    i, j = np.indices(shape)
    return (i - center[0]) ** 2 + (j - center[1]) ** 2 <= radius**2


def test_continued_leg_stretches_only_what_lies_outside_the_bone_ellipse():
    from bones.synth.pose import Widening, slide_back, stretch

    shape, lean = torch.tensor([40.0, 40.0, 40.0]), torch.tensor([0.0, 1.0, 0.0])
    metric = np.diag([1 / 5.0**2, 0.0, 1 / 5.0**2])  # a circle of radius 5 in the face
    widen = Widening(center=np.array([20.0, 39.0, 20.0]), metric=metric, growth=0.01, settle=50.0)
    pts = torch.tensor(
        [[23.0, 59.0, 20.0], [32.0, 59.0, 20.0], [32.0, 30.0, 20.0]]
    )  # inside, outside, not past the face
    out = slide_back(pts, shape, 1, lean, widen)
    s = float(stretch(torch.tensor(20.0), widen))
    assert 1.15 < s < 1.2  # 20 voxels at 1% each, already leveling off
    assert torch.allclose(out[0], torch.tensor([23.0, 39.0, 20.0]))
    assert torch.allclose(out[1], torch.tensor([20.0 + 5.0 + 7.0 / s, 39.0, 20.0]), atol=1e-4)
    assert torch.equal(out[2], pts[2])
    assert torch.allclose(
        slide_back(pts, shape, 1, lean), torch.tensor([[23.0, 39.0, 20.0], [32.0, 39.0, 20.0], [32.0, 30.0, 20.0]])
    )


def test_widened_leg_casts_a_wider_shadow_with_the_same_bone():
    from bones.synth.pose import Widening

    dens = np.zeros((60, 40, 60), np.float32)
    dens[_disc((60, 60), (29.5, 29.5), 12)[:, None, :].repeat(40, 1)] = 1000.0  # a leg leaving through the +y face
    dens[_disc((60, 60), (29.5, 29.5), 4)[:, None, :].repeat(40, 1)] = 2000.0  # with a bone down the middle
    view = _view(_camera(1.0, dens.shape), rows=301, cols=161)
    metric = np.diag([1 / 6.0**2, 0.0, 1 / 6.0**2])
    widen = Widening(center=np.array([29.5, 39.0, 29.5]), metric=metric, growth=0.02, settle=30.0)
    vox_from_cam = np.linalg.inv(view.cam_from_world)

    def shoot(w, bone_gain=1.0):
        vol = drr.Volume(torch.as_tensor(dens), 1, np.array([0.0, 1.0, 0.0]), w)
        return drr.render(
            vol,
            vox_from_cam,
            SID_MM,
            view.principal_mm,
            view.shape,
            view.pixel_mm,
            mu_water=0.02,
            bone_gain=bone_gain,
            extend_mm=40.0,
            n_samples=768,
        ).numpy()

    plain, wide = shoot(None), shoot(widen)
    inside = int(round(project(view, np.array([[29.5, 20.0, 29.5]]))[0][1]))
    beyond = int(round(project(view, np.array([[29.5, 39.0 + 30.0, 29.5]]))[0][1]))
    width = lambda img, row, level: int((img[row] > level).sum())
    assert np.allclose(
        plain[inside], wide[inside], atol=0.02
    )  # the scan itself is untouched (the rays' sample points shift a little)
    assert (
        width(wide, beyond, 0.02) > width(plain, beyond, 0.02) + 6
    )  # 12 voxels of tissue each side, stretched by about a third
    # Raising the bone gain adds the bone's shadow alone, and that is the same either way.
    bone_plain, bone_wide = shoot(None, 2.0) - plain, shoot(widen, 2.0) - wide
    assert bone_plain[beyond].max() > 0.1 and np.allclose(bone_plain[beyond], bone_wide[beyond], atol=0.01)


def test_widening_is_measured_from_the_top_of_the_scan():
    from bones.synth.volume import measure_widening

    up = np.array([0.0, 0.0, 1.0])
    dens, bone = np.zeros((80, 80, 40), np.float32), np.zeros((80, 80, 40), bool)
    for z in range(40):
        dens[:, :, z][_disc((80, 80), (40, 40), 20 + 0.2 * z)] = 1000.0  # soft tissue widening by 1% a slice at the top
        bone[:, :, z] = _disc((80, 80), (40, 40), 6)
    w = measure_widening(dens, bone, 2, up, mm_per_slice=1.0)
    assert np.allclose(w.center, [40, 40, 39], atol=0.2)
    edge = np.array([6.6, 0.0, 0.0])
    assert abs(edge @ w.metric @ edge - 1) < 0.15  # the ellipse clears the bone by a tenth
    # One slice on, the skin (27.8 voxels out) should be 0.2 voxels farther out.
    r_bone = 1 / np.sqrt(w.metric[0, 0])
    assert abs((27.8 - r_bone) * w.growth - 0.2) < 0.04
    assert (
        measure_widening(dens[:, :, ::-1].copy(), bone, 2, up, mm_per_slice=1.0) is None
    )  # a leg narrowing upward is left alone


def test_top_of_the_scan_fades_into_its_average_along_the_leg():
    from bones.synth.volume import fade_top_to_mean

    rng = np.random.default_rng(0)
    lean = np.array([0.5, 0.0, 1.0])  # the leg leaves through +z, leaning toward +x
    clean = np.zeros((60, 30, 40), np.float32)
    for z in range(40):
        clean[int(10 + 0.5 * z) : int(10 + 0.5 * z) + 10, 10:20, z] = 1000.0
    noisy = clean + rng.normal(0, 100, clean.shape).astype(np.float32)
    out = noisy.copy()
    fade_top_to_mean(out, 2, lean, 16)
    assert np.array_equal(out[:, :, :24], noisy[:, :, :24])  # below the fade nothing changes
    rod = clean[:, :, -1] > 0
    rod &= np.roll(rod, 1, 0) & np.roll(rod, -1, 0)  # away from the rod's edges
    assert abs(out[:, :, -1][rod].mean() - 1000) < 30  # the rod is still where it was: the average follows the lean
    assert out[:, :, -1][rod].std() < 45 < noisy[:, :, -1][rod].std()  # and the grain has gone
    assert out[:, :, -9][rod].std() < noisy[:, :, -9][rod].std()  # halfway, partly
    flipped = noisy[:, :, ::-1].copy()  # the same leg leaving through the first slice
    fade_top_to_mean(flipped, 2, lean * [1, 1, -1], 16)
    assert np.allclose(flipped[:, :, ::-1], out, atol=1e-3)
