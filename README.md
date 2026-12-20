# Bones

Bones turns plain foot and ankle X-rays into a 3D model of the bones. It fits a bone atlas, built from public CT scans, to
twelve X-rays by drawing simulated X-rays of it on the GPU and comparing them with the real ones. The same simulator makes
the training films for a detector that finds bone landmarks on a real film.

This repository contains the Python pipeline and the React and WebGPU app that shows its results.

[Live demo](https://graphtheorylabs.com/bones/) |
[Write-up](https://graphtheorylabs.com/lab/bones/synthetic-x-rays/) |
[Pipeline](docs/pipeline.md) |
[Results](docs/results.md) |
[Known issues](KNOWN_ISSUES.md)

> [!WARNING]
> Bones is research code, not a medical device. Don't use it for diagnosis, treatment or measurement of a patient.

## Results

| Test | Result |
|---|---|
| Landmark detector on 576 held-out simulated films | 1.8 mm median error, 90% within 5 mm |
| Landmark detector on 12 real films, 107 landmarks | 3.1 mm median from marks placed by eye, 71% within 5 mm |
| Fit on five X-rays, tested on the sixth | No better than landmarks alone: closer in 6 of 12 cases |
| Fit on ten other people's ankles, compared with CT | No better than the average bone: closer in 8 of 30 comparisons |

The twelve real films are of one person. The marks they are scored against were placed by an AI assistant and not checked
by a clinician, so that row measures agreement, not accuracy. See [docs/results.md](docs/results.md) for the method and full
tables.

## Requirements

- Linux
- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- An NVIDIA GPU for training the detector and fitting the atlas. Development used an RTX 3090
- Node.js 22.18 or newer, for the app
- About 6 GB of disk for the Python environment, and 1.3 GB for the CT scans

## Installation

```bash
git clone https://github.com/Graph-Theory-Labs/XRayStudy.git
cd XRayStudy
uv sync --locked
```

## Usage

No X-rays are included. The first three sections need only public data. Run every command from the repository root; results
go to `data/`, which git ignores.

### Build the bone atlas

```bash
uv run bones-atlas download    # 1.3 GB of CT scans
uv run bones-atlas build       # about 8 minutes
```

This measures landmarks on 60 feet from 30 CT scans and writes the average shape of 28 bones, and the main ways each one
varies, to `data/atlas/`.

### Make simulated X-rays and train the detector

```bash
uv run bones-synth generate --per-foot 96 --pixel-mm 0.9 --previews 0 --seed 1 --out data/synth/t1
uv run bones-detect train
```

The first command renders 5,568 films with the position of every landmark known. On an RTX 3090 it takes
about 25 minutes when split into six runs with `--cases`, each writing to its own folder inside `data/synth/t1`, and longer as
one run. Training takes about 50 minutes and writes `data/detect/v1/model.pt`. Trained weights aren't included.

To look at a few films first:

```bash
uv run bones-synth generate --cases 001 --per-foot 6 --out data/synth/try
```

### Test the geometry solver

```bash
uv run bones-stage3 evaluate --trials 20
```

This simulates landmarks on 20 people's films, solves for each camera and each landmark's 3D position, and compares the
answers with the truth.

### Fit your own X-rays

The pipeline expects twelve DICOM files in `scans/`: front, oblique and side views of each foot and each ankle. It was
written for one Fujifilm system, and other systems will need changes to `src/bones/stage1/`.

```bash
uv run bones-stage1                                             # read and normalize the films
uv run bones-detect annotate --out data/stage2/annotations.json # place the landmarks
uv run bones-stage2                                             # check them
uv run bones-stage3 solve                                       # solve the cameras
uv run bones-fit run                                            # fit the atlas, about 80 seconds per side
```

The fitted feet are written to `data/fit/left_foot.glb` and `data/fit/right_foot.glb`.

> [!IMPORTANT]
> X-rays are personal health data. Stage 1 leaves names and ID numbers out of its output, but keeps the date and time of each
> exposure and the file names. Check `data/` before sharing anything in it.

### View the results

```bash
cd app
npm ci
npm run dev    # http://127.0.0.1:5202
```

The app shows the landmarks on each X-ray, the fitted 3D model, and the fit drawn over each film. It needs the output of the
steps above. `npm run build:static` writes a copy to `app/dist/` that any web server can host, with the X-rays in it.

## How it works

| Stage | Command | What it does |
|---|---|---|
| 1. Normalize | `bones-stage1` | Converts brightness to attenuation and separates anatomy, air and side markers |
| 2. Landmarks | `bones-stage2` | Checks up to 29 points and 2 shaft lines per film |
| 3. Geometry | `bones-stage3` | Solves for each camera, the foot's movement between shots and each landmark in 3D |
| 4. Atlas | `bones-atlas` | Builds average bones and shape modes from CT |
| 5. Fit | `bones-fit` | Adjusts the atlas until its simulated X-rays match the real ones |
| Simulated films | `bones-synth` | Renders X-rays from CT, with landmark positions |
| Detector | `bones-detect` | Trains a U-Net on simulated films and places landmarks on real ones |

[docs/pipeline.md](docs/pipeline.md) describes each stage, its files and its assumptions.

## Limitations

- On films with no recorded distances, the pipeline can't measure true size, and the average bone is as good as the fit.
- Fitted shapes stay within the range of the 60 feet in the atlas, so individual detail is smoothed out.
- The atlas covers the tibia and fibula only up to about 60 mm above the ankle.
- Toes are placed from landmarks and aren't fitted to the images.
- The real-film results come from one person.

[KNOWN_ISSUES.md](KNOWN_ISSUES.md) has the full list.

## Repository layout

| Path | Contents |
|---|---|
| `src/bones/` | Python pipeline, one package per stage |
| `catalog/` | Landmark definitions and the two landmark templates |
| `app/` | React and three.js viewer, with a development server that reads `data/` |
| `scripts/` | Evaluation scripts, including the test against CT on ten other people |
| `tests/` | Test suite |
| `docs/` | Pipeline description and results |

## Development

```bash
uv run pytest
```

Tests that need the CT scans, the atlas or a GPU are skipped if those aren't available. `npm run build` in `app/` type-checks
and builds the viewer.

Bones was developed with an AI coding assistant, Claude, which wrote much of the code and documentation and placed the
landmarks on the real films.

## Contributing

Bug reports and corrections are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) first, and don't attach X-rays or scans to
an issue.

## Citation

Citation metadata is in [CITATION.cff](CITATION.cff). If you use the atlas, the simulated films or anything made from them,
cite the CT scans too: [BoneHub/vsd-feet-seg](https://huggingface.co/datasets/BoneHub/vsd-feet-seg)
([10.57967/hf/10470](https://doi.org/10.57967/hf/10470)) and Fischer, *Scientific Data* 10:763, 2023
([10.1038/s41597-023-02669-z](https://doi.org/10.1038/s41597-023-02669-z)).

## License

- Code: [MIT](LICENSE)
- `catalog/foot_template_ct.json`: [CC BY-NC-SA 4.0](catalog/LICENSE.md), because it is measured from the CT scans
- Documents in `docs/`: [CC BY 4.0](docs/LICENSE.md)

The CT scans are licensed CC BY-NC-SA 4.0, for non-commercial use only. Everything the pipeline makes from them carries the
same license: the atlas, the simulated films, detector weights trained on those films, and fitted models.
