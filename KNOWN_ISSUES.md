# Known issues

Known defects, limitations and unverified parts of Bones 0.1.0. The numbers come from [docs/results.md](docs/results.md).

## Accuracy

### The fit doesn't beat the average bone on other people's films

On ten ankles with both X-rays and CT, the plain atlas average was usually closer to the CT than the fitted bone. The
remaining error is size. Those films record no source or detector distance, so a larger foot close to the detector and a
smaller foot further away cast the same shadow.

### The fit doesn't predict an unseen X-ray better than the landmarks

Fitted to five of a side's six films and tested on the sixth, the default mode matched the unseen film better than landmark
placement alone in 6 of 12 cases, with almost the same average score. The match improves on the films used for fitting, so that
improvement alone says little.

### A better image match doesn't mean a closer bone

The correlation between real and simulated films rose on every one of those ankles, including the ones where the bones moved
further from the CT. Don't judge a fit by its image score alone.

### The real-film marks aren't ground truth

The landmarks on the twelve real films were placed by eye by an AI assistant, and no clinician has checked them. A consistent
offset between the detector and a mark can mean that either one is wrong.

### Some landmarks are consistently off

- `talus_dome_top` is 14 mm off, front to back, on the two real ankle side views. On simulated side views the detector finds
  it, so the landmark rule isn't the cause. The reason isn't known.
- `mt1_head` is 5 to 8 mm toward the toe on the front and oblique foot views.
- `calc_front_tip` is 9 to 15 mm off, measured on two low-confidence marks.

## Simulated films

- They are softer than real films. The CT voxels are about 1 mm, so fine bone texture is missing.
- The feet stay turned inward. Only the ankle joint is bent to a standing posture, and the cadaver feet are also rolled at the
  joint below it, by 15° (median).
- The leg above the scan is made up. From about 60 mm above the ankle, the last slice is repeated along the shin.
- The feet aren't bearing weight, so the arch and toes keep their unloaded shape.
- The sesamoids have no labels, because the CT scans don't label them.

## Pipeline

- **Stage 1 reads one Fujifilm system's files.** It takes the body part and side from the exam name and the view from the
  processing description. One private header field is interpreted by observation, and the contrast curve is an estimate, uncertain by
  about 30%.
- **There is no tool for placing landmarks by hand.** The app shows marks but can't edit them. Use `bones-detect annotate`, or
  write `data/stage2/annotations.json` in the [documented format](docs/pipeline.md#stage-2-landmarks).
- **The detector works at 0.9 mm per pixel and shrinks films by a whole number.** If a film's pixel size doesn't divide into that
  evenly, the detector sees the foot slightly off size: 5% too small on the ten other people's films. Positions are mapped back
  correctly.
- **The detector doesn't place shaft lines or sesamoids.** Stage 3 runs without them.
- **Only two kinds of fracture can be carved into the model:** a break at the base of the 5th metatarsal and a small break in
  the neck of the talus. Both have to be traced by hand.
- **`bones-fit ct-talus` handles right ankles only.**
- **Two runs of `bones-fit run` differ slightly on a GPU.** On the same films, surfaces moved by about 0.01 mm (median) and by up to
  0.6 mm at a few points.

## Not yet verified

- The test on ten other people used the first detector, not the current one.
- The app has been tested in Chromium. Safari on iOS has workarounds in the code but no recent test.
