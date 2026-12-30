"""CLI for converting DXF files into 3D models (.glb, .obj, .stl, preview PNG, interactive HTML)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dxf_to_3d.dxf_reader import read_dxf_for_3d
from dxf_to_3d.exporter import export_3d_outputs
from dxf_to_3d.reconstructor import ReconstructionConfig, build_3d_scene
from dxf_to_3d.viewer import generate_html_viewer


def main() -> int:
    parser = argparse.ArgumentParser(description="DXF to 3D Model Reconstruction CLI")
    parser.add_argument("-i", "--input", required=True, help="Input .dxf file")
    parser.add_argument("-o", "--outdir", default="output_3d", help="Output directory")
    parser.add_argument("--mode", choices=["auto", "arch", "extrude", "native3d"], default="auto")
    parser.add_argument("--wall-height", type=float, default=2.8)
    parser.add_argument("--wall-thickness", type=float, default=0.16)
    parser.add_argument("--extrude-height", type=float, default=2.0)
    args = parser.parse_args()

    in_path = Path(args.input)
    scene_data = read_dxf_for_3d(in_path)
    cfg = ReconstructionConfig(
        mode=args.mode,
        wall_height=args.wall_height,
        wall_thickness=args.wall_thickness,
        extrude_height=args.extrude_height,
    )
    recon = build_3d_scene(scene_data, cfg)
    res = export_3d_outputs(recon, args.outdir, stem=in_path.stem)
    viewer_path = generate_html_viewer(res["glb"], Path(args.outdir) / f"{in_path.stem}_viewer.html", res)
    res["viewer_html"] = str(viewer_path)
    res["dxf_stats"] = scene_data.stats
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
