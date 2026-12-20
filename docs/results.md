# Results

Tests of Bones, run in late 2026. [pipeline.md](pipeline.md) describes the method, and
[KNOWN_ISSUES.md](../KNOWN_ISSUES.md) lists what the results don't cover.

- [Landmark detector](#landmark-detector)
- [Geometry on simulated landmarks](#geometry-on-simulated-landmarks)
- [Fit on held-out views](#fit-on-held-out-views)
- [Fit compared with CT: one ankle](#fit-compared-with-ct-one-ankle)
- [Fit compared with CT: ten other people](#fit-compared-with-ct-ten-other-people)

The real films are twelve X-rays of one person's feet and ankles. They aren't included in this repository.

## Landmark detector

The detector was trained on 4,992 simulated films from 26 CT scans, for 30 passes. Three more scans were held out, for 576
films. It saw no real film during training, although design choices were made while watching its score on them.

Two versions were trained. The second followed two changes: a new rule for the `talus_dome_top` landmark, and fixes to how the
leg is continued above the scan.

| Test | First: median | Within 5 mm | Within 10 mm | Second: median | Within 5 mm | Within 10 mm |
|---|---|---|---|---|---|---|
| Held-out simulated films, each version on its own set | 1.8 mm | 89% | | 1.8 mm | 90% | |
| 12 real films, 107 marks | 3.1 mm | 66% | 87% | 3.1 mm | 71% | 90% |
| Real films without `talus_dome_top`, 101 marks | 3.0 mm | 70% | | 3.0 mm | 73% | |
| `talus_dome_top`, 6 marks | 12.5 mm | 0% | 0% | 6.8 mm | 33% | 67% |

Apart from `talus_dome_top`, retraining changed nothing measurable.

The marks on the real films [aren't ground truth](../KNOWN_ISSUES.md#the-real-film-marks-arent-ground-truth), so those rows measure
agreement, not accuracy.

The detector's own uncertainty is informative. On the real films, the second version's median error is 2.0 mm for the tighter
half of its predictions and 4.4 mm for the looser half.

| View | Marks | Median | Within 5 mm |
|---|---|---|---|
| Foot, front | 30 | 3.0 mm | 77% |
| Foot, oblique | 30 | 2.7 mm | 80% |
| Foot, side | 12 | 5.0 mm | 50% |
| Ankle, front | 8 | 4.4 mm | 50% |
| Ankle, oblique | 11 | 2.8 mm | 91% |
| Ankle, side | 16 | 3.2 mm | 56% |

## Geometry on simulated landmarks

Stage 3 was tested on 20 simulated people, 40 sides, using the sizes and field centers of the real films. Foot size varied by
10%, landmarks were given noise to match a random confidence grade, and 15% were dropped.

| Quantity | Median error | 90th percentile | Within 1σ | Within 2σ |
|---|---|---|---|---|
| View angle | 2.4° | 7.7° | 80% | 98% |
| Angle between two views of an exam | 3.7° | 8.7° | 80% | 100% |
| Magnification | 0.8% | 1.9% | 87% | 100% |
| Height above the detector | 7.7 mm | 17.8 mm | 88% | 100% |
| Foot rotation between shots | 4.2° | 10.8° | 87% | 98% |
| Landmark position in 3D | 3.2 mm | 6.8 mm | 98% | 100% |

The error bars are cautious: exact ones would cover 68% of errors within 1σ. The test makes the same assumptions as the
solver, so real landmarks will do worse.

## Fit on held-out views

The atlas was fitted to five of a side's six X-rays. The sixth camera was then aligned, and the simulated film compared with the
real one. The score is the correlation of bone edges, where 1 is a perfect match.

| Mode | Side | Landmarks only | Fitted | Better in |
|---|---|---|---|---|
| `full`: every bone can move | Right | 0.46 | 0.44 | 3 of 6 |
| | Left | 0.51 | 0.56 | 4 of 6 |
| `conservative`: bones stay where the landmarks put them | Right | 0.46 | 0.47 | 3 of 6 |
| | Left | 0.51 | 0.51 | 3 of 6 |

**Neither mode reliably predicts an unseen view better than the landmarks alone.** The full mode changes a view's score by up to
0.13, in either direction. The conservative mode changes it by less than 0.03, so it is the default.

On the views it was fitted to, the conservative mode raises the correlation from 0.24 to 0.49 on the right and from 0.26 to 0.55 on
the left.

## Fit compared with CT: one ankle

A CT of the same person's right ankle gives the true shape of one bone, the talus. The right foot was solved and fitted from
several sets of landmarks, and the fitted talus compared with the CT.

| Landmarks | Size, compared with CT | Distance at true size, median | 95th percentile | Distance after matching size |
|---|---|---|---|---|
| By eye | 5.6% too large | 1.12 mm | 3.58 mm | 0.61 mm |
| First detector | 3.7% too large | 0.93 mm | 3.53 mm | 0.59 mm |
| Second detector | 3.2% too large | 0.84 mm | 3.59 mm | 0.61 mm |

The detector's landmarks give a slightly better size than the marks placed by eye. Shape barely changes, because it comes mostly
from the atlas. This is one bone from one person.

## Fit compared with CT: ten other people

The [Utah ankle arthrodesis set](https://hive.utah.edu/records/fmfxm-02c03) (doi:10.7278/S5d-1nqg-0fqd, CC BY) has standing
X-rays and CT bone surfaces for ten people. The untreated ankle of each was run through the detector and the fit, with no marks
placed by hand. The score is the median distance from the model's surface to the CT surface, averaged over the ten ankles.

| Model, at true size | Tibia | Talus | Calcaneus |
|---|---|---|---|
| Atlas average, not scaled | 1.17 mm | 1.10 mm | 1.20 mm |
| Placed and sized by landmarks | 1.46 mm | 1.32 mm | 1.47 mm |
| Fitted | 1.55 mm | 1.30 mm | 1.41 mm |

**The fit does not beat the unscaled average.** It was closer in 8 of 30 comparisons.

| Model, with size matched | Tibia | Talus | Calcaneus |
|---|---|---|---|
| Atlas average | 0.53 mm | 0.57 mm | 0.79 mm |
| Fitted | 0.52 mm | 0.56 mm | 0.70 mm |

Most of the gap is size. These films record no source or detector distance, and 1,000 mm was assumed. The landmark stage returned
a size of 1.00 to 1.05 for everyone, while the true sizes ran from 0.87 to 1.07 of the atlas average. With size matched, only the
calcaneus improved, in 7 of 10 ankles.

The test used the first detector. Each bone was aligned to its CT bone before scoring, so the score covers size and shape, not
position or the angles between bones. The set has no forefoot or midfoot surfaces, so most of the model is untested.

To repeat it, unpack the set in `data/ct/utah-arthrodesis/`, then run:

```bash
uv run python scripts/utah_eval.py prep
uv run python scripts/utah_eval.py detect
uv run python scripts/utah_eval.py fit
uv run python scripts/utah_eval.py report
```
