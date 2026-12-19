# Contributing

Bug reports, corrections and pull requests are welcome. Bones is a research project with known problems, so check
[KNOWN_ISSUES.md](KNOWN_ISSUES.md) before starting.

## Never share patient data

Don't attach X-rays, CT scans, DICOM files or anything from `data/` to an issue or pull request, even your own. They can carry
names, dates and ID numbers, and GitHub keeps copies after you delete them. Describe the problem, or reproduce it on simulated
films.

## Reporting issues

[Open an issue](https://github.com/Graph-Theory-Labs/XRayStudy/issues) and include:

- The command you ran, and the version or commit
- Your GPU and driver version, or your browser for the app
- What you expected, what happened, and the full output, with names and dates removed

For errors in the method or documentation, give the file and line, and a paper or other source that shows the correct value.

## Development setup

Follow the [installation steps](README.md#installation), then run the tests:

```bash
uv run pytest
cd app && npm ci && npm run build
```

Tests that need the CT scans, the atlas or a GPU are skipped if those aren't available. CI skips them too, so run the full
suite on a machine that has them if you change the atlas, the simulator or the fit.

## Pull requests

- **Accuracy changes** must include before and after scores from the same films, with the command that made them.
  `scripts/utah_eval.py` scores the fit against CT on public data.
- **Landmark rules** are in `src/bones/atlas/feet.py`. Changing one means rebuilding the atlas, regenerating the films and
  retraining the detector.
- **Third-party code** must be compatible with the MIT License. State its source and license.
- **Data files** don't belong in the repository.

## License

By contributing, you agree to license code under the [MIT License](LICENSE) and changes to `docs/` under
[CC BY 4.0](docs/LICENSE.md).
