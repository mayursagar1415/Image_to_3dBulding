# CAD / PDF / Image → Photoreal 3D Home & 360° Street-View Studio

Convert architectural floorplans & engineering drawings (**`.pdf`**, **`.png` / `.jpg`**, **`.docx`**, or **`.dxf`**) into clean audited **R2010 DXF**, reconstruct a finished **3D Villa / Apartment / Home** (**`.glb`**, **`.stl`**, **`.obj`**, **`.py`**, and optional **`.blend` / `.fbx`**), and explore every room interactively in **360° Street View with Google-Maps-style turn-by-turn directions**.

---

## Features

- **Multi-Format Input → Audited DXF (`cad_pipeline/`):**
  - Exact vector path + text extraction from vector PDFs (`PyMuPDF`), Word documents via LibreOffice headless (`soffice`), and raster blueprints (`OpenCV` directional H/V wall masks + `RapidOCR` offline room/dimension OCR).
  - Visual PNG/PDF vs DXF diff engine (`compare_image_and_dxf`) with IoU scoring & overlay output.
  - Natural-language **CAD Chat-Fix** (`apply_chat_fix`) to snap gaps, scale, translate, or add/remove DXF entities.
- **Polygon-Faithful 3D Villa / Flat / Home Reconstruction (`dxf_to_3d/`):**
  - Automatically preserves each upload's real building footprint (single-story L-shaped/stepped apartments, multi-story twin bungalows, balconies, terraces, staircases) and filters out brochure sidebars (`KEY PLAN`, `AREA STATEMENT`).
  - Calibrates scale from explicit CAD dimensions or printed `W × H` room dimensions (`3.05 X 3.65`, etc.).
  - Carves real exterior & interior **doors** (main foyer entrance canopy + room doors swung open `52°`) and **windows / ventilators** (solid sill walls, dark anodized frames, glass panes, rain chajja sunshades).
  - Furnishes each room with compact architectural sets (`kitchen`, `bedroom`, `dining`, `living`, `bath`/`wc`, `balcony`), **ceiling fans / warm pendant lights / downlights**, flat parapet roof with charcoal coping trim, perimeter garden compound wall, paved walkway, and cypress shrubs.
  - Exports **`.glb`**, **`.stl`**, **`.obj`**, standalone **`.py`** reconstruction code, standalone offline **HTML 3D viewer**, and optional **`.blend` / `.fbx`** (via Blender).
- **360° Room Street View & Google-Maps-Style Directions (`dxf_to_3d/tour_360.py`, `static/index.html`):**
  - Built-in **360° Street View mode** (`88°` wide interior lens, drag-to-look, clickable ground directional arrows, room pills, **Auto Walk**, and live interactive 2D floorplan minimap with rotating FOV cone).
  - Shortest-path Dijkstra routing (`From → To`) generating turn-by-turn indoor walking instructions in meters + compass bearings.
  - Server-side `2:1` **Equirectangular (ERP) 360° Panorama `.png`** renderer aligned with `360°-JEPA` spherical ray geometry.
- **Task-Specific Distilled Student Models (`models/`, `training/`):**
  - Local LoRA/QLoRA adapters (`models/PDF_TO_DXF_Student`, `models/CAD_TO_3D_Code_Student`) trained in Google Colab (`colab_train_cad_student.ipynb`, `colab_train_cad_to_3d_code.ipynb`) with strict CAD-only domain guards.

---

## Quick Start

### 1. Run the Web Studio (Recommended)
From `c:\Users\Mayur\OneDrive\Desktop\PDF_TO_DXF`:

```powershell
.\start_studio.bat
```

Or run directly with the local virtual environment:

```powershell
.\.venv\Scripts\python.exe app.py
```

Then open **`http://127.0.0.1:8000`** in your browser.

### 2. CLI Usage
- **PDF / Image / Word → DXF, Diff, or Chat-Fix:**
  ```powershell
  .\.venv\Scripts\python.exe cli.py --help
  ```
- **DXF → 3D Models (`.glb`, `.obj`, `.stl`, `_build_3d.py`, `_viewer.html`):**
  ```powershell
  .\.venv\Scripts\python.exe dxf_to_3d_cli.py -i "path\to\plan.dxf" --mode auto
  ```

### 3. Run Verification Tests
```powershell
.\.venv\Scripts\python.exe tests\test_pipeline.py
.\.venv\Scripts\python.exe tests\test_dxf_to_3d.py
```

---

## Project Structure

```text
PDF_TO_DXF/
├── app.py                        # FastAPI backend (/api/upload, /api/chat-fix, /api/tour360/*, /api/export-blender/*)
├── cli.py                        # CLI for convert / diff / chat-fix
├── dxf_to_3d_cli.py              # CLI for DXF -> 3D export
├── start_studio.bat              # One-click local Web Studio launcher
├── requirements.txt              # Project Python dependencies
├── static/index.html             # Three.js 3D Studio + 360° Street View + Google-Maps-style Minimap & Directions UI
├── cad_pipeline/                 # PDF/Image/Word extraction, DXF compiler, diff engine, chat fixer, student wrapper
├── dxf_to_3d/                    # DXF reader, semantic floorplan analyzer, 3D assets, reconstructor, 360 tour, exporters
├── training/                     # Dataset distillation & QLoRA training scripts + Colab notebooks
├── models/                       # Local LoRA adapters (PDF_TO_DXF_Student, CAD_TO_3D_Code_Student)
├── external_repos/               # Cloned reference floorplan-to-3D repositories
└── tests/                        # Pipeline & 3D reconstruction verification suites
```

---

## Credits & Acknowledgments

This project builds on and credits the following open-source repositories, models, research papers, and libraries:

### Open-Source Repositories & 360° Panorama Engine
- **[DeepCybo-PhysAI / 360-JEPA](https://deepcybo-physai.github.io/360-JEPA/)** ([Hugging Face](https://huggingface.co/Sydelora/360-JEPA), `arXiv:2612.22573`, MIT License) — Yao Zhang, Shijie Lian, et al. (Wuhan University, Zhongguancun Academy, DeepCybo). Used for spherical equirectangular projection geometry (`pano_jepa/geometry.py`, `2:1` ERP panorama ray mapping).
- **[Yytsi/floorplan-to-3d](https://github.com/Yytsi/floorplan-to-3d)** (`external_repos/floorplan-to-3d`) — Inspiration for Shapely + Trimesh 2D wall extrusion + FastAPI + Three.js web workflow.
- **[grebtsew/FloorplanToBlender3d](https://github.com/grebtsew/FloorplanToBlender3d)** (`external_repos/FloorplanToBlender3d`) — Inspiration for raster contour/wall extraction and room-to-3D lifting heuristics.
- **[23f2005639/planTo3D](https://github.com/23f2005639/planTo3D)** (`external_repos/planTo3D`) — Reference floorplan-to-3D project evaluated during architecture design.

### AI / Vision-Language Models & OCR
- **[Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)** (Alibaba Qwen Team) & **[Hugging Face PEFT / Transformers](https://github.com/huggingface/peft)** — Base vision-language model and LoRA/QLoRA fine-tuning framework used for `PDF_TO_DXF_Student` and `CAD_TO_3D_Code_Student`.
- **[RapidOCR (`rapidocr-onnxruntime`)](https://github.com/RapidAI/RapidOCR)** + **ONNX Runtime** — Fast offline OCR for architectural room labels and metric dimensions.

### Research Papers Referenced ([RESEARCH_AND_ARCHITECTURE.md](RESEARCH_AND_ARCHITECTURE.md))
- **Plan2Scene** (Vidanapathirana et al., CVPR) — Structural floor/wall lifting & semantic PBR materials.
- **FloorplanCAD** (ICCV 2021) — Vector symbol separation between walls, door swings, fixtures, and dimensions.
- **3DPlanNet** — Hybrid data-driven + geometric heuristic 2D blueprint to 3D reconstruction.
- **CAD2Program** (AAAI 2025), **DeepCAD** (ICCV 2021), & **Text2CAD** — Parametric program generation for 3D CAD reconstruction.

### Core Libraries & Tools
- **Web & 3D Viewport:** [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/), [Pydantic](https://docs.pydantic.dev/), [Three.js](https://threejs.org/) (`OrbitControls`, `GLTFLoader`).
- **CAD, Geometry & 3D Mesh Kernel:** [ezdxf](https://github.com/mozman/ezdxf) (by Manfred Moitzi), [PyMuPDF](https://pymupdf.readthedocs.io/), [OpenCV](https://opencv.org/), [Shapely](https://shapely.readthedocs.io/), [Trimesh](https://github.com/mikedh/trimesh) (by Michael Dawson-Haggerty), [Manifold3D](https://github.com/elalish/manifold) (by Emmett Lalish), `mapbox-earcut`, `pygltflib`, [NetworkX](https://networkx.org/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [Matplotlib](https://matplotlib.org/), and [Pillow](https://python-pillow.org/).
- **Optional Exporters / Converters:** [Blender](https://www.blender.org/) (`bpy` for `.blend`/`.fbx` export) and [LibreOffice](https://www.libreoffice.org/) (`soffice` for `.docx`/`.doc` conversion).
