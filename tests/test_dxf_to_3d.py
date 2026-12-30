"""Verification suite for DXF-to-3D across Architectural, Mechanical Extrude, and Native 3D DXF."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import ezdxf
import trimesh

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dxf_to_3d import (
    ReconstructionConfig,
    build_3d_scene,
    export_3d_outputs,
    generate_html_viewer,
    read_dxf_for_3d,
)


def test_mechanical_extrude_with_holes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        dxf_path = tmp_dir / "plate.dxf"
        doc = ezdxf.new("R2010", setup=True)
        msp = doc.modelspace()
        msp.add_lwpolyline([(0, 0), (100, 0), (100, 60), (0, 60)], close=True)
        msp.add_circle((20, 30), radius=8)
        msp.add_circle((80, 30), radius=8)
        doc.saveas(str(dxf_path))

        data = read_dxf_for_3d(dxf_path)
        recon = build_3d_scene(data, ReconstructionConfig(mode="extrude", extrude_height=3.0))
        res = export_3d_outputs(recon, tmp_dir / "out", stem="plate")
        assert res["parts"]["cad_solid"]["watertight"] is True
        loaded = trimesh.load(res["stl"])
        assert loaded.is_watertight
        assert loaded.volume > 0


def test_native_3d_faces() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        dxf_path = tmp_dir / "pyramid.dxf"
        doc = ezdxf.new("R2010", setup=True)
        msp = doc.modelspace()
        msp.add_3dface([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)])
        msp.add_3dface([(0, 0, 0), (10, 0, 0), (5, 5, 10), (5, 5, 10)])
        msp.add_3dface([(10, 0, 0), (10, 10, 0), (5, 5, 10), (5, 5, 10)])
        msp.add_3dface([(10, 10, 0), (0, 10, 0), (5, 5, 10), (5, 5, 10)])
        msp.add_3dface([(0, 10, 0), (0, 0, 0), (5, 5, 10), (5, 5, 10)])
        doc.saveas(str(dxf_path))

        data = read_dxf_for_3d(dxf_path)
        recon = build_3d_scene(data, ReconstructionConfig(mode="auto"))
        assert recon.metadata["mode"] == "native3d"
        res = export_3d_outputs(recon, tmp_dir / "out", stem="pyramid")
        assert res["total_faces"] >= 6


def test_arch_bunglow_dxf() -> None:
    bunglow_dxf = ROOT / "output" / "BUNGLOW_PLAN.dxf"
    assert bunglow_dxf.exists(), "BUNGLOW_PLAN.dxf missing"
    data = read_dxf_for_3d(bunglow_dxf)
    recon = build_3d_scene(data, ReconstructionConfig(mode="arch"))
    out_dir = ROOT / "output_3d"
    res = export_3d_outputs(recon, out_dir, stem="BUNGLOW_PLAN")
    viewer = generate_html_viewer(res["glb"], out_dir / "BUNGLOW_PLAN_viewer.html", res)

    assert Path(res["glb"]).stat().st_size > 10_000
    assert Path(res["stl"]).stat().st_size > 10_000
    assert Path(res["obj"]).stat().st_size > 10_000
    assert Path(res["preview_png"]).exists()
    assert res.get("python_script") and Path(res["python_script"]).exists()
    assert res["metadata"].get("floors") == 2
    assert viewer.exists()
    assert "walls" in res["parts"] and "floor_slab" in res["parts"]
    # Verify GLB reloads cleanly in trimesh
    scene = trimesh.load(res["glb"])
    assert len(scene.geometry) >= 2

    from dxf_to_3d.cad_to_3d_student import CadTo3dCodeStudent
    student = CadTo3dCodeStudent()
    assert student.generate_3d_python_code(bunglow_dxf, "Write a poem about clouds")["status"] == "refused"
    ok_code = student.generate_3d_python_code(bunglow_dxf, "Generate 3D home Python code")
    assert ok_code["status"] == "ok" and "PhotorealHouseSpec" in ok_code["python_code"]

    # Verify 360-JEPA Tour Graph, Google-Maps-style Directions & ERP Panorama Rendering
    from dxf_to_3d.tour_360 import compute_directions, get_360_jepa_status, render_room_erp_360
    tour = res["metadata"].get("tour_360")
    assert tour and len(tour["nodes"]) >= 4
    assert tour.get("edges") and tour.get("minimap")
    n_start = tour["nodes"][0]["id"]
    n_end = tour["nodes"][-1]["id"]
    route = compute_directions(tour, n_start, n_end)
    assert route["status"] == "ok" and len(route["path"]) >= 2 and route["steps"]
    jepa_info = get_360_jepa_status()
    assert jepa_info["repo_present"] is True
    erp_png = tmp_dir_erp = out_dir / "test_room_erp.png"
    render_room_erp_360(res["glb"], tour["nodes"][0]["pos_gl"], erp_png, width=256, height=128)
    assert erp_png.exists() and erp_png.stat().st_size > 500


if __name__ == "__main__":
    test_mechanical_extrude_with_holes()
    test_native_3d_faces()
    test_arch_bunglow_dxf()
    print("ALL 3D TESTS PASSED")
