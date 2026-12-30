"""FastAPI local studio for uploading DXF/PDF/Image/Word files -> Photoreal 3D Home + Multi-Format Export + CAD Chat-Fix."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from cad_pipeline import (
    apply_chat_fix,
    build_dxf_from_ir,
    compare_image_and_dxf,
    extract_to_cad_ir,
)
from dxf_to_3d import (
    ReconstructionConfig,
    build_3d_scene,
    export_3d_outputs,
    generate_html_viewer,
    read_dxf_for_3d,
)
from dxf_to_3d.blender_exporter import blender_available, export_blend_and_fbx
from dxf_to_3d.tour_360 import compute_directions, render_room_erp_360

ROOT = Path(__file__).resolve().parent
JOBS_DIR = ROOT / "web_jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = ROOT / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="CAD / DXF to Photoreal 3D Home Studio")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/jobs", StaticFiles(directory=str(JOBS_DIR)), name="jobs")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


class ChatFixRequest(BaseModel):
    job_id: str
    message: str
    mode: str = "auto"
    wall_height: float = 3.0
    wall_thickness: float = 0.23
    extrude_height: float = 2.0


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.post("/api/upload")
async def upload_and_build(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
    wall_height: float = Form(3.0),
    wall_thickness: float = Form(0.23),
    extrude_height: float = Form(2.0),
) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    filename = Path(file.filename or "upload.dxf").name
    stem = Path(filename).stem
    in_path = job_dir / filename
    in_path.write_bytes(await file.read())

    suffix = in_path.suffix.lower()
    diff_info: dict[str, Any] | None = None

    if suffix == ".dxf":
        dxf_path = in_path
    elif suffix in {".pdf", ".docx", ".doc", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
        ir = extract_to_cad_ir(in_path)
        snap = 0.0 if ir.source_type == "vector_pdf" else 1.5
        dxf_path = job_dir / f"{stem}.dxf"
        build_dxf_from_ir(ir, dxf_path, snap_tolerance=snap)
        if suffix in {".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
            rep = compare_image_and_dxf(in_path, dxf_path, overlay_out=job_dir / f"{stem}_diff.png")
            diff_info = rep.to_dict()
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    scene_data = read_dxf_for_3d(dxf_path)
    cfg = ReconstructionConfig(
        mode=mode,  # type: ignore[arg-type]
        wall_height=wall_height,
        wall_thickness=wall_thickness,
        extrude_height=extrude_height,
    )
    recon = build_3d_scene(scene_data, cfg)
    out_3d = export_3d_outputs(recon, job_dir, stem=stem)
    viewer_path = generate_html_viewer(out_3d["glb"], job_dir / f"{stem}_viewer.html", out_3d)

    py_url = f"/jobs/{job_id}/{stem}_build_3d.py" if out_3d.get("python_script") else None
    tour_url = f"/jobs/{job_id}/{stem}_tour360.json" if out_3d.get("tour_360_json") else None

    return {
        "job_id": job_id,
        "stem": stem,
        "dxf_url": f"/jobs/{job_id}/{dxf_path.name}",
        "glb_url": f"/jobs/{job_id}/{stem}.glb",
        "obj_url": f"/jobs/{job_id}/{stem}.obj",
        "stl_url": f"/jobs/{job_id}/{stem}.stl",
        "py_url": py_url,
        "tour_360_url": tour_url,
        "viewer_url": f"/jobs/{job_id}/{viewer_path.name}",
        "preview_url": f"/jobs/{job_id}/{stem}_3d_preview.png",
        "blender_available": blender_available(),
        "diff": diff_info,
        "stats": out_3d,
    }


@app.post("/api/export-blender/{job_id}")
def export_blender_formats(job_id: str) -> dict[str, Any]:
    job_dir = JOBS_DIR / job_id
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    glbs = sorted(job_dir.glob("*.glb"))
    if not glbs:
        raise HTTPException(status_code=404, detail="No GLB found in job")
    glb_path = glbs[0]
    stem = glb_path.stem
    res = export_blend_and_fbx(glb_path, job_dir, stem=stem)
    if not res.get("blender_available"):
        raise HTTPException(status_code=501, detail="Blender 5.3 is not available on this host")
    return {
        "status": "ok",
        "blend_url": f"/jobs/{job_id}/{stem}.blend" if res.get("blend") else None,
        "fbx_url": f"/jobs/{job_id}/{stem}.fbx" if res.get("fbx") else None,
    }


@app.post("/api/chat-fix")
def chat_fix(req: ChatFixRequest) -> dict[str, Any]:
    job_dir = JOBS_DIR / req.job_id
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")

    dxfs = sorted(job_dir.glob("*.dxf"))
    if not dxfs:
        raise HTTPException(status_code=404, detail="No DXF file in job")
    dxf_path = dxfs[0]
    stem = dxf_path.stem

    res = apply_chat_fix(dxf_path, req.message, output_dxf_path=dxf_path)
    if res.get("status") != "ok":
        return res

    scene_data = read_dxf_for_3d(dxf_path)
    cfg = ReconstructionConfig(
        mode=req.mode,  # type: ignore[arg-type]
        wall_height=req.wall_height,
        wall_thickness=req.wall_thickness,
        extrude_height=req.extrude_height,
    )
    recon = build_3d_scene(scene_data, cfg)
    out_3d = export_3d_outputs(recon, job_dir, stem=stem)
    generate_html_viewer(out_3d["glb"], job_dir / f"{stem}_viewer.html", out_3d)
    py_url = f"/jobs/{req.job_id}/{stem}_build_3d.py" if out_3d.get("python_script") else None
    tour_url = f"/jobs/{req.job_id}/{stem}_tour360.json" if out_3d.get("tour_360_json") else None

    return {
        "status": "ok",
        "applied_patches": res["applied_patches"],
        "glb_url": f"/jobs/{req.job_id}/{stem}.glb",
        "stl_url": f"/jobs/{req.job_id}/{stem}.stl",
        "obj_url": f"/jobs/{req.job_id}/{stem}.obj",
        "py_url": py_url,
        "tour_360_url": tour_url,
        "stats": out_3d,
    }


@app.get("/api/tour360/{job_id}/directions")
def get_tour_directions(job_id: str, start: str, end: str) -> dict[str, Any]:
    job_dir = JOBS_DIR / job_id
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    tours = sorted(job_dir.glob("*_tour360.json"))
    if not tours:
        raise HTTPException(status_code=404, detail="No 360 tour graph in job")
    tour = json.loads(tours[0].read_text(encoding="utf-8"))
    res = compute_directions(tour, start, end)
    if res.get("status") != "ok":
        raise HTTPException(status_code=400, detail=res.get("detail", "Directions failed"))
    return res


@app.get("/api/tour360/{job_id}/erp/{node_id}")
def get_room_erp_panorama(job_id: str, node_id: str) -> dict[str, Any]:
    job_dir = JOBS_DIR / job_id
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    tours = sorted(job_dir.glob("*_tour360.json"))
    glbs = sorted(job_dir.glob("*.glb"))
    if not tours or not glbs:
        raise HTTPException(status_code=404, detail="Tour or GLB not found")
    tour = json.loads(tours[0].read_text(encoding="utf-8"))
    node = next((n for n in tour.get("nodes", []) if n["id"] == node_id), None)
    if not node:
        raise HTTPException(status_code=404, detail=f"Room node not found: {node_id}")

    erp_name = f"erp_{node_id}.png"
    erp_path = job_dir / erp_name
    if not erp_path.exists():
        render_room_erp_360(glbs[0], node["pos_gl"], erp_path, width=384, height=192)
    return {
        "status": "ok",
        "node": node,
        "erp_url": f"/jobs/{job_id}/{erp_name}",
        "jepa_360": tour.get("jepa_360", {}),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000)
