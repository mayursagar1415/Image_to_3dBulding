# DXF-to-3D Reconstruction: Research Survey & System Architecture

## 1. Research Survey (Papers & Core Methods)

| Paper / Method | Key Contribution | Relevance to DXF → 3D |
|---|---|---|
| **Plan2Scene** (Vidanapathirana et al., CVPR) | Lifts 2D vector floorplans to 3D structural meshes and synthesizes room/wall textures with GNNs. | Defines clean 2.5D structural lifting (floor slab + wall extrusion + per-category PBR materials). |
| **FloorplanCAD** (ICCV 2021) | 15,000+ real-world vector CAD drawings with line-grained panoptic symbol spotting (walls, doors, windows, fixtures). | Shows why vector-level semantic grouping (separating walls, door arcs, furniture, and text/dimensions) is essential before 3D extrusion. |
| **3DPlanNet** | Hybrid data-driven wall segmentation + rule-based geometric heuristics to lift 2D blueprints into 3D bounding boxes / meshes. | Motivates pairing geometric rules (parallel-line wall thickness, arc swing detection, outer-loop floor slab) with layer semantics. |
| **CAD2Program** (AAAI 2025) | Translates 2D CAD drawings into parametric 3D programs using Vision Transformers. | Highlights structured CAD IR → programmatic 3D construction rather than raw point-cloud guessing. |
| **DeepCAD** (ICCV 2021) & **Text2CAD** | Represents 3D CAD as sequential sketch + extrusion operations (CadQuery / B-rep). | Validates the sketch-and-extrude paradigm for mechanical & architectural 2D-to-3D lifting. |

---

## 2. Evaluated Open-Source GitHub Repositories

1. **`mozman/ezdxf`** (`ezdxf`, `meshex`, `pycsg`) — Best-in-class Python DXF parser supporting `LINE`, `LWPOLYLINE`, `CIRCLE`, `ARC`, `SPLINE`, `3DFACE`, `MESH`, `POLYFACE`, `SOLID`, and `INSERT` (blocks).
2. **`mikedh/trimesh`** — Pure-Python 3D mesh & scene engine with `extrude_polygon`, `Scene`, PBR materials, and exports to `.glb`/`.gltf`, `.obj`, `.stl`, `.ply`.
3. **`elalish/manifold` (`manifold3d`)** — High-speed, guaranteed-watertight C++/Python 3D boolean & extrusion engine (prevents self-intersecting / non-manifold 3D meshes).
4. **`Yytsi/floorplan-to-3d`** *(cloned in `external_repos/floorplan-to-3d`)* — Combines `Shapely` + `Trimesh` for 2D polygon extraction → 3D wall extrusion → FastAPI + Three.js web viewer.
5. **`grebtsew/FloorplanToBlender3d`** *(cloned in `external_repos/FloorplanToBlender3d`)* — Contour/wall extraction and room/wall/door 3D lifting heuristics.
6. **`CadQuery/cadquery`** — OpenCASCADE B-rep CAD kernel for STEP/BREP parametric parts (heavy native dependency; optional for mechanical STEP workflows).

---

## 3. Selected Production Architecture (`dxf_to_3d/`)

Instead of requiring a heavy Blender GUI install or failing on unclosed lines, our pipeline integrates **`ezdxf` + `shapely` + `manifold3d` + `trimesh`**:

1. **DXF Normalization & Entity Expansion (`dxf_parser.py`):**
   - Reads any `.dxf` (`R12`–`R2018`), flattens `INSERT` block references, converts `ARC`/`CIRCLE`/`SPLINE`/`ELLIPSE` into sampled 2D segments/loops, and also extracts native 3D DXF entities (`3DFACE`, `MESH`, `POLYFACE`) directly.
   - Filters out non-structural annotation layers (`A-TEXT`, `A-DIM`, `TEXT`, `DIMENSION`, outer sheet border frames, and educational watermarks).
2. **2D-to-3D Semantic & Geometric Lifting (`reconstructor.py`):**
   - **Architectural Mode (`arch`):**
     - Detects structural segments (`LINE` / `LWPOLYLINE` on `A-WALL` / `WALL` / primary geometry) vs door swings (`ARC` / `A-DOOR`) vs columns (`CIRCLE` / small closed squares).
     - Uses `Shapely` (`buffer(wall_thickness / 2, cap_style=2, join_style=2)` + `unary_union`) to fuse connected wall segments into clean, watertight 2D wall footprints!
     - Cuts/models door openings where door swing arcs intersect walls, extrudes walls (`wall_height`), builds floor slab (`z = -slab_thickness .. 0`), extrudes columns/pillars, and optionally extrudes furniture/fixture blocks at lower height (`0.75m`).
     - In `BUNGLOW_PLAN.dxf`-style dual-plan sheets (side-by-side Ground Floor + First Floor), supports either full sheet extrusion or automatic floor-cluster separation!
   - **Mechanical / General Extrude Mode (`extrude`):**
     - Polygonizes closed loops (`shapely.ops.polygonize`) and extrudes nested outer/hole profiles (`trimesh.creation.extrude_polygon`) with per-layer heights.
   - **Native 3D Passthrough Mode (`native3d`):**
     - Preserves existing `3DFACE` / `MESH` / `SOLID` entities or DXF `thickness`/`elevation` attributes.
3. **Multi-Format Export & Verification (`exporter.py` + `viewer.py`):**
   - Exports **`.glb`** (glTF 2.0 binary with PBR materials per semantic category), **`.obj`**, and **`.stl`** (watertight/merged via `trimesh`).
   - Generates a **self-contained interactive Three.js HTML viewer (`*_viewer.html`)** with orbit controls, wireframe toggle, layer visibility, and measurement stats, plus an **isometric 3D preview PNG** rendered via `matplotlib` `Poly3DCollection` for instant visual QA.
