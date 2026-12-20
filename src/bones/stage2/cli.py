"""Stage 2: check the marked landmarks and write the observations for stage 3.

Usage: ``uv run bones-stage2 [--annotations data/stage2/annotations.json] [--out data/stage2/landmarks.json]``

``bones-detect annotate`` writes the marks. docs/pipeline.md gives the format, for marks from elsewhere.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from bones.stage2.ingest import ingest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--catalog", type=Path, default=Path("catalog/landmarks.json"))
    ap.add_argument("--stage1", type=Path, default=Path("data/stage1"))
    ap.add_argument("--annotations", type=Path, default=Path("data/stage2/annotations.json"))
    ap.add_argument("--out", type=Path, default=Path("data/stage2/landmarks.json"))
    args = ap.parse_args(argv)

    if not args.annotations.exists():
        sys.exit(
            f"No annotations at {args.annotations}. Run `bones-detect annotate --out {args.annotations}` to place the landmarks."
        )
    catalog = json.loads(args.catalog.read_text())
    manifest = json.loads((args.stage1 / "manifest.json").read_text())
    annotations = json.loads(args.annotations.read_text())

    result, report = ingest(catalog, manifest, annotations, args.stage1)
    result["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))

    print(f"Wrote {len(result['observations'])} observations to {args.out}")
    for side, cov in result["coverage"].items():
        multi = cov["landmarks_in_2_or_more_views"]
        print(
            f"{side.capitalize()} side: {len(multi)} landmarks in 2+ views, "
            f"{len(cov['landmarks_in_1_view'])} in 1 view, {len(cov['landmarks_not_placed'])} not placed"
        )
    for w in report.warnings:
        print(f"  warning: {w}")
    for e in report.errors:
        print(f"  ERROR: {e}")
    if report.errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
