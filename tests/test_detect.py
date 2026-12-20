import torch

from bones.detect import train as T
from bones.detect.model import CANVAS, Detector, decode, prepare


def test_decode_finds_the_target_and_reports_its_spread():
    xy = torch.tensor([[[100.3, 200.7], [401.0, 37.5]]])
    maps = T.targets(xy).reshape(1, 2, CANVAS, CANVAS).clamp(min=1e-30).log()
    pos, spread, peak = decode(maps)
    assert (pos - xy).abs().max() < 0.2
    assert torch.allclose(spread, torch.full((1, 2), T.TARGET_SIGMA_PX * 2**0.5), atol=0.1)  # sigma on each axis
    # Two equally likely spots far apart: the spread says so.
    both = T.targets(torch.tensor([[[100.0, 100.0]]])) + T.targets(torch.tensor([[[300.0, 100.0]]]))
    _, wide, _ = decode(both.reshape(1, 1, CANVAS, CANVAS).clamp(min=1e-30).log())
    assert wide.item() > 100


def test_augment_moves_marks_with_the_picture():
    img = torch.zeros(4, 1, CANVAS, CANVAS)
    xy = torch.tensor([[[200.0, 260.0]]]).repeat(4, 1, 1)
    img[:, 0, 258:263, 198:203] = 1.0  # a bright square under the mark
    out, xy2, ok = T.augment(img, xy, torch.ones(4, 1, dtype=torch.bool), torch.Generator().manual_seed(3))
    for b in range(4):
        if not ok[b, 0]:
            continue
        ys, xs = torch.nonzero(out[b, 0] > 0.5 * out[b, 0].max(), as_tuple=True)
        assert abs(xs.float().mean() - xy2[b, 0, 0]) < 1.5 and abs(ys.float().mean() - xy2[b, 0, 1]) < 1.5
    assert ok.any()


def test_model_shapes_and_prepare_range():
    x = prepare(torch.rand(2, 1, 64, 64) * 3)
    assert x.shape == (2, 2, 64, 64) and x[:, 0].max() <= 1.3 and x[:, 1].abs().max() <= 1.0
    maps, present = Detector(5, width=(8, 16, 16, 16, 16))(x, torch.tensor([0, 4]))
    assert maps.shape == (2, 5, 64, 64) and present.shape == (2, 5)


def test_usable_marks_are_graded_and_moved_to_film_pixels():
    real = [{"name": "film", "factor": 6, "offset": (40, 10)}]
    catalog = {"points": [{"id": "calc_back", "views": ["foot-lateral"]}, {"id": "mt1_head", "views": ["foot-ap"]}]}
    row = {
        "image": "film",
        "view": "foot-lateral",
        "landmark": "calc_back",
        "x": 50.0,
        "y": 30.0,
        "present": 0.9,
        "sigma_mm": 3.0,
    }
    rows = [
        row,
        {**row, "sigma_mm": 5.0},
        {**row, "sigma_mm": 7.0},
        {**row, "present": 0.2},
        {**row, "landmark": "mt1_head"},
    ]
    marks = T.usable_marks(rows, real, catalog, approx_mm=3.5, guess_mm=6.0)
    assert [m["confidence"] for m in marks] == [
        "approx",
        "guess",
    ]  # too wide, not in the picture and the wrong view are dropped
    assert (marks[0]["x"], marks[0]["y"]) == (62.5, 122.5)  # the middle of a block of 6 film pixels
