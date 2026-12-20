"""Bone atlas from the foot CT dataset: mean bones, shape modes and a measured landmark template.

Usage:
  uv run bones-atlas download     # fetch BoneHub/vsd-feet-seg (1.3 GB) into data/ct/
  uv run bones-atlas build        # landmarks, alignment, mean shapes and modes -> data/atlas/
  uv run bones-atlas template     # catalog/foot_template_ct.json from data/atlas/feet
  uv run bones-atlas export       # data/atlas/mean_foot.glb and previews
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from bones.atlas.feet import DATASET

REPO = "https://huggingface.co/datasets/BoneHub/vsd-feet-seg/resolve/main"


def cmd_download(args) -> None:
    (DATASET / "imagesTr").mkdir(parents=True, exist_ok=True)
    (DATASET / "labelsTr").mkdir(parents=True, exist_ok=True)
    files = ["feet_ct/dataset.json", "README.md"]
    for i in range(1, 31):
        files += [f"feet_ct/imagesTr/{i:03d}_0000.nii.gz", f"feet_ct/labelsTr/{i:03d}.nii.gz"]
    root = DATASET.parent
    for f in files:
        dest = root / f
        if dest.exists() and dest.stat().st_size > 0:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  {f}")
        subprocess.run(["curl", "-sfL", "--retry", "3", "-o", str(dest), f"{REPO}/{f}"], check=True)
    print(f"Dataset in {root} (CC BY-NC-SA 4.0: non-commercial use, attribute, share alike)")


def cmd_build(args) -> None:
    from bones.atlas.build import build

    s = build(args.out)
    print(f"Built {len(s['bones'])} bones from {len(s['feet'])} feet in {s['seconds']}s -> {args.out}")
    cmd_template(args)
    cmd_export(args)


def cmd_template(args) -> None:
    from bones.atlas.template import build_template, compare

    hand = json.loads(Path("catalog/foot_template.json").read_text())
    ct = build_template(args.out / "feet", hand)
    Path("catalog/foot_template_ct.json").write_text(json.dumps(ct, indent=1))
    d = compare(ct, hand)
    print(
        f"Wrote catalog/foot_template_ct.json from {ct['source_feet']} feet; "
        f"median distance from the hand-made template {sorted(d.values())[len(d) // 2]} mm"
    )


def cmd_export(args) -> None:
    from bones.atlas.export import write_all

    r = write_all(args.out, Path("catalog/foot_template_ct.json"))
    print(f"Wrote {args.out / 'mean_foot.glb'} ({r['bones']} bones, {r['faces']} triangles) and previews")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/atlas"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (
        ("download", cmd_download),
        ("build", cmd_build),
        ("template", cmd_template),
        ("export", cmd_export),
    ):
        sub.add_parser(name).set_defaults(func=fn)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
