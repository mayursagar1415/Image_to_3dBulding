"""Multi-format 3D Exporter (.glb, .obj, .stl) and Isometric Preview Renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import trimesh

from dxf_to_3d.reconstructor import ReconstructedScene


PART_PALETTE: dict[str, tuple[int, int, int, int]] = {
    "floor_slab":      (215, 208, 196, 255),
    "floor_1_floor_slab": (215, 208, 196, 255),
    "walls":           (246, 243, 236, 255),
    "floor_1_walls":   (246, 243, 236, 255),
    "lintels":         (236, 232, 224, 255),
    "columns":         (226, 220, 210, 255),
    "roof":            (236, 233, 226, 255),  # Modern flat concrete + parapet
    "ground_lawn":     (118, 162, 92, 255),   # Lush architectural lawn
    "foliage":         (68, 122, 58, 255),    # Rich garden trees & shrubs
    "emissive_warm":   (255, 234, 178, 255),  # Warm interior ceiling lights
    "compound_wall":   (222, 217, 208, 255),  # Villa boundary wall
    "door_wood":       (136, 84, 52, 255),    # Warm teak door & wood louvers
    "window_frame":    (58, 62, 68, 255),     # Charcoal anodized aluminum
    "window_glass":    (145, 205, 235, 135),  # Translucent sky glass
    "stone_sill":      (185, 180, 172, 255),
    "stair_wood":      (165, 112, 68, 255),   # Oak stair treads
    "railing_metal":   (75, 82, 92, 255),     # Brushed steel railing
    "wood_furniture":  (148, 102, 64, 255),   # Furniture timber
    "granite_counter": (54, 58, 64, 255),     # Dark granite kitchen top
    "metal_chrome":    (195, 202, 210, 255),  # Stainless appliances/faucets
    "fabric_sofa":     (78, 104, 128, 255),   # Slate blue sofa
    "fabric_accent":   (194, 116, 86, 255),   # Warm terracotta throw/rug
    "mattress_white":  (248, 248, 250, 255),  # Crisp white bedding
    "ceramic_white":   (245, 248, 252, 255),  # Porcelain bath/WC
    "fixtures":        (176, 140, 104, 255),
    "cad_solid":       (120, 165, 210, 255),
    "native_3d":       (180, 185, 195, 255),
}


def _part_rgba(name: str) -> tuple[int, int, int, int]:
    base = name
    for pfx in ("floor_1_", "floor_2_", "floor_3_"):
        if base.startswith(pfx):
            base = base[len(pfx):]
            break
    return PART_PALETTE.get(base, (200, 200, 200, 255))


def to_trimesh_scene(recon: ReconstructedScene, y_up: bool = True) -> trimesh.Scene:
    """Assemble colored PBR trimesh.Scene from ReconstructedScene (glTF 2.0 Y-up by default)."""
    import math
    rot_x = trimesh.transformations.rotation_matrix(-math.pi / 2.0, [1, 0, 0]) if y_up else None
    scene = trimesh.Scene()
    for name, mesh in recon.parts.items():
        m = mesh.copy()
        if rot_x is not None:
            m.apply_transform(rot_x)
        rgba = _part_rgba(name)
        base_name = name.split("_", 2)[-1] if name.startswith("floor_") and len(name.split("_")) > 2 else name
        is_metal = base_name in {"metal_chrome", "railing_metal", "window_frame"}
        mat = trimesh.visual.material.PBRMaterial(
            name=name,
            baseColorFactor=[c / 255.0 for c in rgba],
            metallicFactor=0.75 if is_metal else (0.25 if base_name == "cad_solid" else 0.04),
            roughnessFactor=0.25 if is_metal else (0.12 if base_name == "window_glass" else 0.72),
            alphaMode="BLEND" if rgba[3] < 255 else "OPAQUE",
        )
        m.visual = trimesh.visual.TextureVisuals(material=mat)
        scene.add_geometry(m, node_name=name, geom_name=name)
    return scene


def render_isometric_preview(
    recon: ReconstructedScene,
    png_path: str | Path,
    exclude_parts: set[str] | None = None,
    title: str = "DXF → 3D Home Reconstruction",
    max_faces_per_part: int = 35000,
) -> Path:
    """Render a shaded isometric 3D preview image using matplotlib."""
    fig = plt.figure(figsize=(12, 9), dpi=160, facecolor="#eef3f7")
    ax = fig.add_subplot(111, projection="3d", facecolor="#eef3f7")

    all_verts = []
    all_tris = []
    all_rgba = []
    light_dir = np.array([0.45, -0.55, 0.70])
    light_dir /= np.linalg.norm(light_dir)

    for name, mesh in recon.parts.items():
        if exclude_parts and name in exclude_parts:
            continue
        if len(mesh.faces) == 0:
            continue
        all_verts.append(mesh.vertices)
        faces = mesh.faces
        normals = mesh.face_normals
        if len(faces) > max_faces_per_part:
            step = max(1, len(faces) // max_faces_per_part)
            faces = faces[::step]
            normals = normals[::step]

        tris = mesh.vertices[faces]
        base_rgba = _part_rgba(name)
        base = np.array(base_rgba[:3]) / 255.0
        alpha = base_rgba[3] / 255.0

        shade = 0.55 + 0.45 * np.clip(normals @ light_dir, -0.2, 1.0)
        colors = np.clip(base[None, :] * shade[:, None], 0.0, 1.0)
        rgba = np.column_stack([colors, np.full(len(colors), alpha)])
        all_tris.append(tris)
        all_rgba.append(rgba)

    if all_tris:
        # Combine all triangles into ONE Poly3DCollection so matplotlib Z-sorts lawn below walls accurately!
        merged_tris = np.vstack(all_tris)
        merged_rgba = np.vstack(all_rgba)
        coll = Poly3DCollection(merged_tris, facecolors=merged_rgba, edgecolors=(0.15, 0.15, 0.15, 0.05), linewidths=0.12)
        ax.add_collection3d(coll)

    if all_verts:
        pts = np.vstack(all_verts)
        mins = pts.min(axis=0)
        maxs = pts.max(axis=0)
        center = 0.5 * (mins + maxs)
        span = float(max(maxs[:2] - mins[:2])) * 0.46
        ax.set_xlim(center[0] - span, center[0] + span)
        ax.set_ylim(center[1] - span, center[1] + span)
        ax.set_zlim(mins[2] - 0.3, maxs[2] + span * 0.45)

    ax.view_init(elev=30, azim=-52)
    ax.set_axis_off()
    ax.set_title(title, fontsize=13, fontweight="bold", color="#1a1a1a", pad=10)
    plt.tight_layout()

    out = Path(png_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=160, bbox_inches="tight", facecolor="#eef3f7")
    plt.close(fig)
    return out


def export_3d_outputs(
    recon: ReconstructedScene,
    output_dir: str | Path,
    stem: str = "model",
) -> dict[str, Any]:
    """Export .glb, .obj, .stl, full isometric PNG, and interior cutaway PNG."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = to_trimesh_scene(recon)
    glb_path = out_dir / f"{stem}.glb"
    obj_path = out_dir / f"{stem}.obj"
    stl_path = out_dir / f"{stem}.stl"
    png_path = out_dir / f"{stem}_3d_preview.png"
    cutaway_path = out_dir / f"{stem}_3d_cutaway.png"

    glb_path.write_bytes(scene.export(file_type="glb"))

    merged = trimesh.util.concatenate(list(recon.parts.values())) if recon.parts else trimesh.Trimesh()
    obj_path.write_text(merged.export(file_type="obj"), encoding="utf-8")
    stl_path.write_bytes(merged.export(file_type="stl"))

    render_isometric_preview(recon, png_path, title="3D Bungalow Home (Exterior + Roof)")
    if "roof" in recon.parts:
        gf_exclude = {n for n in recon.parts if n == "roof" or n.startswith("floor_1_") or n.startswith("floor_2_")}
        render_isometric_preview(
            recon,
            cutaway_path,
            exclude_parts=gf_exclude,
            title="3D Bungalow Home (Ground Floor Furnished Cutaway)",
        )

    part_stats = {
        name: {
            "vertices": int(len(m.vertices)),
            "faces": int(len(m.faces)),
            "watertight": bool(m.is_watertight),
        }
        for name, m in recon.parts.items()
    }

    if "python_code" in recon.metadata:
        py_path = out_dir / f"{stem}_build_3d.py"
        py_path.write_text(str(recon.metadata["python_code"]), encoding="utf-8")

    tour_path = None
    if "tour_360" in recon.metadata:
        import json
        tour_path = out_dir / f"{stem}_tour360.json"
        tour_path.write_text(json.dumps(recon.metadata["tour_360"], indent=2), encoding="utf-8")

    return {
        "glb": str(glb_path),
        "obj": str(obj_path),
        "stl": str(stl_path),
        "python_script": str(out_dir / f"{stem}_build_3d.py") if "python_code" in recon.metadata else None,
        "tour_360_json": str(tour_path) if tour_path else None,
        "preview_png": str(png_path),
        "cutaway_png": str(cutaway_path) if cutaway_path.exists() else None,
        "total_vertices": int(len(merged.vertices)),
        "total_faces": int(len(merged.faces)),
        "bounds_min": [round(float(x), 3) for x in merged.bounds[0]] if len(merged.vertices) else [],
        "bounds_max": [round(float(x), 3) for x in merged.bounds[1]] if len(merged.vertices) else [],
        "parts": part_stats,
        "metadata": {k: v for k, v in recon.metadata.items() if k not in {"python_code", "spec"}},
    }
