"""Auto-generated Polygon-Faithful CAD-to-3D Home Builder Script."""
from pathlib import Path
from dxf_to_3d.dxf_reader import read_dxf_for_3d
from dxf_to_3d.reconstructor import ReconstructionConfig, build_3d_scene
from dxf_to_3d.exporter import export_3d_outputs
from dxf_to_3d.viewer import generate_html_viewer

DXF_PATH = 'output_3d\\unit3_test\\unit3.dxf'

def build_model(out_dir: str = 'output_3d', stem: str = 'generated_home') -> dict:
    data = read_dxf_for_3d(DXF_PATH)
    cfg = ReconstructionConfig(mode='arch', wall_height=3.0, wall_thickness=0.23)
    scene = build_3d_scene(data, cfg)
    res = export_3d_outputs(scene, out_dir, stem=stem)
    res['viewer_html'] = str(generate_html_viewer(res['glb'], Path(out_dir) / f'{stem}_viewer.html', res))
    return res

if __name__ == '__main__':
    build_model()
