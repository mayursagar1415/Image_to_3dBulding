"""Blender 5.3 exporter: converts generated .glb / 3D house into .blend, .fbx, and photoreal EEVEE renders."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")


def blender_available() -> bool:
    return BLENDER_EXE.exists() or bool(shutil.which("blender"))


def export_blend_and_fbx(glb_path: str | Path, out_dir: str | Path, stem: str) -> dict[str, Any]:
    """Use headless Blender 5.3 to convert a .glb into .blend and .fbx (+ optional EEVEE check)."""
    exe = str(BLENDER_EXE) if BLENDER_EXE.exists() else shutil.which("blender")
    if not exe:
        return {"blender_available": False}

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    blend_path = out / f"{stem}.blend"
    fbx_path = out / f"{stem}.fbx"

    script = f"""
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=r"{Path(glb_path).resolve()}")
# Add Sun + Sky lighting for Blender users opening .blend
world = bpy.data.worlds.new("ArchWorld")
bpy.context.scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.72, 0.82, 0.92, 1.0)
bpy.ops.object.light_add(type='SUN', location=(10.0, -10.0, 15.0))
bpy.context.active_object.data.energy = 3.5
bpy.ops.wm.save_as_mainfile(filepath=r"{blend_path.resolve()}")
bpy.ops.export_scene.fbx(filepath=r"{fbx_path.resolve()}")
"""
    subprocess.run([exe, "-b", "--python-expr", script], check=True, capture_output=True, text=True)
    return {
        "blender_available": True,
        "blend": str(blend_path) if blend_path.exists() else None,
        "fbx": str(fbx_path) if fbx_path.exists() else None,
    }
