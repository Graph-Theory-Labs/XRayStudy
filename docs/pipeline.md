# Pipeline

How each stage of Bones works, and the files it reads and writes. [results.md](results.md) has the tests.

- [Conventions](#conventions)
- [Stage 1: normalize](#stage-1-normalize)
- [Stage 2: landmarks](#stage-2-landmarks)
- [Stage 3: geometry](#stage-3-geometry)
- [Stage 4: atlas](#stage-4-atlas)
- [Stage 5: fit](#stage-5-fit)
- [Simulated films](#simulated-films)
- [Landmark detector](#landmark-detector)

## Conventions

- **Orientation:** left-side images are mirrored, so every image looks like a right foot or ankle. Nothing is rotated or
  resampled. Each record in the manifest has the matrix that maps original pixels to these.
- **Pixels:** x is the column and y is the row, measured from the center of the top-left pixel.
- **Body frames:** x is lateral, y is anterior and z is up. There is one frame for the leg and one for the foot, and they
  coincide when the ankle is at 90°.
- **Uncertainty:** `sigma` values are one standard deviation.
- **Attenuation:** in nepers, where 0 is open air.

## Stage 1: normalize

`bones-stage1` reads DICOM files from `scans/` and writes `data/stage1/`:

| File | Contents |
|---|---|
| `manifest.json` | One record per image: geometry, exposed field, side marker, central ray and checks |
| `images/<name>.raw.tif` | Original 12-bit pixels |
| `images/<name>.attn.tif` | Approximate attenuation. Unusable pixels are NaN |
| `masks/<name>.labels.png` | 0 unusable, 1 air, 2 anatomy, 3 side marker |
| `previews/<name>.png` | Overlay for checking by eye |

Image names are `<side>-<part>-<n>-<view>_<file name>`.

Patient names, birth dates, ID numbers and staff names are never copied. The date and time of each exposure are, because they give
the order of the shots.

The contrast curve of the Fujifilm processing isn't documented. Attenuation assumes a straight line with one scale for every film,
uncertain by about 30%.

## Stage 2: landmarks

`catalog/landmarks.json` defines 29 points and 2 shaft lines, with a description and the views each is usually visible in. Marks go
in `data/stage2/annotations.json`:

```json
{
  "version": 1,
  "catalogVersion": 1,
  "images": {
    "right-foot-1-ap_0001": {
      "points": { "mt1_head": { "x": 812.0, "y": 640.5, "confidence": "approx" } },
      "lines": { "tibia_axis": { "p0": [900, 40], "p1": [880, 700], "confidence": "sure" } },
      "notVisible": []
    }
  }
}
```

Confidence is `sure` (0.75 mm), `approx` (2 mm) or `guess` (5 mm). `bones-detect annotate` writes the same format.

`bones-stage2` checks the marks and writes `data/stage2/landmarks.json`, with each mark in pixels and millimeters. It reports marks
outside the image or in the unusable area, and how many views each landmark was marked in.

## Stage 3: geometry

`bones-stage3 solve` solves the six views of each side together and writes `data/stage3/geometry.json`. It estimates:

- Each camera's angle, magnification, height above the detector and central ray
- How the foot moved against the leg between shots
- The 3D position of every landmark

It fits the marks, weighted by confidence, with weak priors on standard positioning, a typical foot shape and joint movement. Error
bars come from a Laplace approximation and, by default, also from 100 re-solves with redrawn marks (`--mc 0` skips them).

`bones-stage3 simulate` and `evaluate` test the solver on simulated landmarks. Without stage 1 output, they use a standard set of
twelve films.

## Stage 4: atlas

`bones-atlas download` fetches [BoneHub/vsd-feet-seg](https://huggingface.co/datasets/BoneHub/vsd-feet-seg), 30 cadaver CT scans with
28 bones labeled in each foot. `bones-atlas build` writes:

| File | Contents |
|---|---|
| `data/atlas/bones/<bone>.npz` | Average shape as a signed distance field, 10 shape modes, average density, and position |
| `data/atlas/feet/<case>_<side>.json` | Landmarks, bone volumes and pose of each foot |
| `data/atlas/mean_foot.glb` | The average right foot |
| `catalog/foot_template_ct.json` | Average landmark positions, with the spread between people |

Each bone is aligned to a reference copy with ICP, converted to a distance field and averaged. Principal components give the shape
modes: the first three explain 63 to 85% of the variation, and the first is mostly size.

The rules that locate landmarks on a bone are in `src/bones/atlas/feet.py`. The sesamoids aren't labeled in the scans, so they keep
hand-made offsets from the 1st metatarsal.

## Stage 5: fit

`bones-fit run` works on one side at a time:

1. Stage 3 is solved again with the CT template, so that its frames match the atlas.
2. The atlas is scaled to the foot, and each bone is moved toward its landmarks.
3. Simulated X-rays of the atlas are compared with the real ones, and Adam adjusts shape, camera and pose to bring them together.

The simulator is differentiable. It traces a ray to every 2 mm detector pixel and sums each bone's extra attenuation over soft tissue.
Both images are high-pass filtered first, so that bone edges count and soft tissue doesn't, and compared by normalized
cross-correlation. This runs at three scales, from coarse to fine.

| Mode | What can change |
|---|---|
| `conservative` (default) | Shape modes, cameras and pose. Bones stay where the landmarks put them |
| `full` | The same, plus every bone's position |
| `conservative-free-size` | As `conservative`, plus overall size |

Size is held by default, because a larger foot closer to the detector casts the same shadow.

`data/fit/` holds `<side>_foot.glb`, a report in `<side>.json`, and overlays of real and simulated edges. `bones-fit validate` runs the
held-out test.

### Fractures

Fractures traced on the X-rays can be cut into the fitted bones and shown in red. List them in `data/findings/fractures.json`:

| Field | Meaning |
|---|---|
| `id` | Any name that contains `mt5` or `talus`, the two bones supported |
| `side`, `bone`, `label`, `part_of_bone` | Shown in the app |
| `confidence`, `views.<image>.confidence` | `clear`, `probable`, `uncertain` or `not visible`, for the fracture and for one view |
| `note` | Optional. A sentence shown with the fracture in the app |
| `views.<image>.visible` | `true`, `false` or `"uncertain"` |
| `views.<image>.center_px`, `uncertainty_mm` | The break's position, needed on two or more views |
| `views.<image>.polyline_px` | The break's line, needed on two views for the 5th metatarsal. At least two of those views also need `mt5_tuberosity` marked in stage 2 |
| `views.<image>.second_polyline_px`, `lines_meet_px` | A second break that meets the first. Optional |
| `views.<image>.extent_px` | The size of a small break, as `{ "rx": 10, "ry": 6 }`. Optional |
| `views.<image>.predicted_center_px`, `prediction_uncertainty_px` | Where the break should be on a view that doesn't show it, drawn as a dashed ring. Optional |
| `location_3d.uncertainty_mm` | The radius of the dashed ring on views that don't give one. Optional |

Run `bones-fit fractures` to export the models again without refitting. Breaks are drawn wider than they are, so that they can be seen.

### A talus from CT

If there is also a CT of the right ankle, `bones-fit ct-talus` replaces the fitted talus with the real one. Put the scan in
`data/ct/ankle/` as NIfTI files, with a `talus.json`:

```json
{
  "scan": "CT scan",
  "series": ["coronal.nii.gz", "sagittal.nii.gz", "axial.nii.gz"],
  "talus_ras": [0.0, 0.0, 0.0],
  "label": "Name shown in the app",
  "where": "Part of the bone",
  "confidence": "clear on the CT",
  "sites": [{ "key": "a", "ras": [0.0, 0.0, 0.0], "radius_mm": 5.0, "text": "what is broken here" }]
}
```

`talus_ras` is a point inside the talus, and each site is an area read as broken, both in scanner RAS millimeters. `confidence` is
optional. The series are averaged on a 0.3 mm grid, the talus is separated with a watershed, and its open gaps inside the sites are
colored red.

## Simulated films

`bones-synth generate` renders X-rays from the CT scans:

1. **Cut out one foot.** The table, cradle and other foot are removed.
2. **Continue the leg.** The scans stop about 60 mm above the ankle, so the last slice is repeated along the shin, with the soft tissue
   widening at the rate measured on that foot.
3. **Bend the ankle.** The cadaver feet are pointed, 34° on average. Each film draws a posture around standing.
4. **Pick a view.** Angle, roll, height and centering vary around the six standard views, and foot size from 0.92 to 1.14.
5. **Render.** A ray is traced through the CT to each detector pixel. The bone contrast and overall attenuation are randomized.
6. **Write labels.** `labels.json` has each film's camera, posture and landmark positions.

Case 025, a dried specimen with almost no soft tissue, is left out.

## Landmark detector

A U-Net with 6 million weights takes a film at 0.9 mm per pixel, as brightness and local contrast, and the name of the view. For each of
27 landmarks it returns a map of the position and whether it is in the picture. The spread of the map is the detector's own
uncertainty.

Simulated films are cleaner than real ones, so each training batch is turned, scaled, cropped by a tilted collimator, put through a random
contrast curve, sharpened, blurred and given noise. Cases 026 to 028 are held out.

| Command | What it does |
|---|---|
| `bones-detect train` | Trains on `data/synth/t1`, and writes `data/detect/v1/` |
| `bones-detect eval` | Compares the detector with the marks in `data/stage2/annotations.json` |
| `bones-detect annotate` | Writes the detector's marks in the stage 2 format |
