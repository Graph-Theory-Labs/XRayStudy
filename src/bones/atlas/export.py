"""Export the mean foot for the web app (GLB) and preview pictures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from bones.atlas.build import mean_mesh
from bones.atlas.feet import BONES, LEG_BONES
from bones.atlas.render import VIEWS, render
from bones.sheets import grid

# Body frame (x lateral, y anterior, z up, mm) -> glTF (y up, toes toward -z, meters).
TO_GLTF = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float) * 0.001
BONE_COLOR = (226, 219, 200)
LEG_COLOR = (214, 186, 150)
SHEET = {"cols": 2, "header": 20, "background": (10, 10, 12)}


def mean_foot_meshes(bones_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    # Step 2 on the 0.6 mm grid: about 1.2 mm detail, a quarter of the triangles.
    return {b: mean_mesh(bones_dir / f"{b}.npz", step=2) for b in BONES}


def export_glb(
    meshes: dict[str, tuple[np.ndarray, np.ndarray]],
    path: Path,
    extras: dict | None = None,
    colors: dict[str, np.ndarray] | None = None,
) -> None:
    """Write bones as named meshes. Bones in ``colors`` get per-vertex colors (RGB, uint8)."""
    scene = trimesh.Scene()
    colors = colors or {}
    for bone, (v, f) in meshes.items():
        color = LEG_COLOR if bone in LEG_BONES else BONE_COLOR
        if bone in colors:
            rgba = np.c_[colors[bone], np.full(len(v), 255, np.uint8)]
            m = trimesh.Trimesh(vertices=v @ TO_GLTF.T, faces=f[:, ::-1], vertex_colors=rgba, process=True)
        else:
            m = trimesh.Trimesh(vertices=v @ TO_GLTF.T, faces=f[:, ::-1], process=True)
            m.visual = trimesh.visual.TextureVisuals(
                material=trimesh.visual.material.PBRMaterial(
                    name=f"{bone}_material",
                    baseColorFactor=[c / 255 for c in color] + [1.0],
                    metallicFactor=0.0,
                    roughnessFactor=0.7,
                )
            )
        scene.add_geometry(m, node_name=bone, geom_name=bone)
    if extras:
        scene.metadata.update(extras)
    path.write_bytes(scene.export(file_type="glb"))


def preview(meshes: dict[str, tuple[np.ndarray, np.ndarray]], template: dict | None, path: Path) -> None:
    items = [(v, f, LEG_COLOR if b in LEG_BONES else BONE_COLOR) for b, (v, f) in meshes.items()]
    pts = []
    if template:
        pts = [(np.array(p), (255, 90, 80)) for p in template["points"].values()]
    ims = [render(items, VIEWS[v], 760, pts) for v in ("from_inside", "from_above", "from_outside", "from_front")]
    grid(
        ims, ["from the inner side", "from above", "from the outer side", "from the front"], cell=ims[0].size, **SHEET
    ).save(path)


def modes_preview(bones_dir: Path, bone: str, path: Path, n_modes: int = 3) -> None:
    ims, labels = [], []
    view = VIEWS["from_inside"] if bone not in ("mt1", "mt2", "mt3", "mt4", "mt5") else VIEWS["from_above"]
    base_v, _ = mean_mesh(bones_dir / f"{bone}.npz")
    bounds = ((base_v @ view.T).min(0) - 12, (base_v @ view.T).max(0) + 12)
    for m in range(n_modes):
        for s in (-2.0, 2.0):
            c = np.zeros(m + 1)
            c[m] = s
            v, f = mean_mesh(bones_dir / f"{bone}.npz", c)
            ims.append(render([(v, f, BONE_COLOR)], view, 420, bounds=bounds))
            labels.append(f"{bone} mode {m + 1}: {s:+.0f} sd")
    grid(ims, labels, cell=ims[0].size, **SHEET).save(path)


def write_all(atlas: Path, template_path: Path | None = None) -> dict:
    meshes = mean_foot_meshes(atlas / "bones")
    template = json.loads(template_path.read_text()) if template_path and template_path.exists() else None
    (atlas / "previews").mkdir(exist_ok=True)
    export_glb(
        meshes,
        atlas / "mean_foot.glb",
        {
            "bones_frame": "glTF: x lateral, y up, -z toward the toes, meters; right foot, ankle at 90 degrees",
            "source": "mean of 60 feet from BoneHub/vsd-feet-seg (CC BY-NC-SA 4.0)",
        },
    )
    preview(meshes, template, atlas / "previews" / "mean_foot.png")
    for bone in ("calcaneus", "talus", "mt5"):
        modes_preview(atlas / "bones", bone, atlas / "previews" / f"modes_{bone}.png")
    return {"bones": len(meshes), "faces": int(sum(len(f) for _, f in meshes.values()))}
