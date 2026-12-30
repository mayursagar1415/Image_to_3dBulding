"""2D/3D DXF to 3D Mesh & Architectural Home Reconstruction Engine."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import trimesh
from shapely.geometry import MultiLineString, MultiPolygon, Point, Polygon, box
from shapely.ops import polygonize, unary_union

from dxf_to_3d.dxf_reader import DxfSceneData
from dxf_to_3d.home_assets import (
    build_balcony_set,
    build_bath_or_wc_set,
    build_bedroom_set,
    build_ceiling_fixture,
    build_dining_set,
    build_door_assembly,
    build_kitchen_set,
    build_living_set,
    build_porch_columns,
    build_staircase,
    build_villa_shrub,
    build_window_assembly,
)
from dxf_to_3d.photoreal_home import build_photoreal_house, extract_photoreal_spec_from_dxf
from dxf_to_3d.semantic_home import FloorPlan, analyze_dxf_for_home
from dxf_to_3d.tour_360 import build_360_tour_from_photoreal_spec, build_360_tour_graph


ReconMode = Literal["auto", "arch", "extrude", "native3d"]


@dataclass
class ReconstructionConfig:
    mode: ReconMode = "auto"
    target_size: float = 24.0
    wall_height: float = 2.85
    wall_thickness: float = 0.20
    slab_thickness: float = 0.25
    door_height: float = 2.10
    window_sill: float = 0.90
    window_top: float = 2.10
    fixture_height: float = 0.55
    extrude_height: float = 2.0
    source_dxf: str = ""


@dataclass
class ReconstructedScene:
    parts: dict[str, trimesh.Trimesh] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _extrude_shapely_geom(geom: Any, z_min: float, z_max: float) -> list[trimesh.Trimesh]:
    """Extrude any Shapely Polygon/MultiPolygon/GeometryCollection cleanly using earcut."""
    if geom is None or geom.is_empty or z_max <= z_min:
        return []
    height = float(z_max - z_min)
    polys: list[Polygon] = []

    if isinstance(geom, Polygon):
        polys = [geom]
    elif isinstance(geom, MultiPolygon):
        polys = list(geom.geoms)
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            if isinstance(g, Polygon):
                polys.append(g)
            elif isinstance(g, MultiPolygon):
                polys.extend(list(g.geoms))

    meshes: list[trimesh.Trimesh] = []
    for poly in polys:
        if poly.is_empty or poly.area < 1e-5:
            continue
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.area < 1e-5:
            continue
        try:
            m = trimesh.creation.extrude_polygon(poly, height=height, engine="earcut")
            if z_min != 0.0:
                m.apply_translation([0.0, 0.0, float(z_min)])
            m.fix_normals()
            meshes.append(m)
        except Exception:
            continue
    return meshes


def _concat_meshes(meshes: list[trimesh.Trimesh]) -> trimesh.Trimesh | None:
    valid = [m for m in meshes if m is not None and len(m.faces) > 0]
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0]
    return trimesh.util.concatenate(valid)


def _add_asset_dict(buckets: dict[str, list[trimesh.Trimesh]], asset_dict: dict[str, list[trimesh.Trimesh]], prefix: str = "") -> None:
    for k, ms in asset_dict.items():
        buckets[f"{prefix}{k}"].extend(ms)


def _build_architectural_home(floors: list[FloorPlan], cfg: ReconstructionConfig) -> ReconstructedScene:
    """Build a complete multi-story 3D Home with walls, cutouts, doors, windows, stairs, furniture, roof & lawn."""
    buckets: dict[str, list[trimesh.Trimesh]] = defaultdict(list)
    story_h = cfg.wall_height + cfg.slab_thickness

    # Track overall ground footprint for lawn/driveway
    all_floor_polys = []

    for floor in floors:
        idx = floor.floor_index
        z_base = idx * story_h
        z_top = z_base + cfg.wall_height
        prefix = f"floor_{idx}_" if idx > 0 else ""

        if floor.floor_poly is not None and not floor.floor_poly.is_empty:
            all_floor_polys.append(floor.floor_poly)
            # Slab below this floor (for upper floors, subtract stairwell cutout so stairs pass through cleanly)
            slab_poly = floor.floor_poly
            if idx > 0 and floor.stairs:
                st_cuts = [box(*st.bounds) for st in floor.stairs]
                slab_poly = slab_poly.difference(unary_union(st_cuts))
            buckets[f"{prefix}floor_slab"].extend(
                _extrude_shapely_geom(slab_poly, z_base - cfg.slab_thickness, z_base)
            )

        # Build walls with real door & window cutouts
        wall_poly = floor.wall_poly
        if wall_poly is not None and not wall_poly.is_empty:
            door_cuts = []
            win_cuts = []
            for op in floor.openings:
                hw = op.width * 0.5
                hd = cfg.wall_thickness * 1.4
                if op.orientation == "h":
                    cbox = box(op.cx - hw, op.cy - hd, op.cx + hw, op.cy + hd)
                else:
                    cbox = box(op.cx - hd, op.cy - hw, op.cx + hd, op.cy + hw)

                if op.kind == "door":
                    door_cuts.append(cbox)
                    _add_asset_dict(
                        buckets,
                        build_door_assembly(op.cx, op.cy, z_base, op.orientation, width=op.width, height=cfg.door_height, wall_t=cfg.wall_thickness),
                        prefix=prefix,
                    )
                    # Modern villa entry canopy, fascia beam & threshold step at exterior entrance door
                    if idx == 0 and floor.floor_poly is not None and floor.floor_poly.boundary.distance(Point(op.cx, op.cy)) < 0.45 and op.width >= 1.04:
                        bcx, bcy = float(floor.floor_poly.centroid.x), float(floor.floor_poly.centroid.y)
                        out_x = (1.0 if op.cx >= bcx else -1.0) if op.orientation == "v" else 0.0
                        out_y = (1.0 if op.cy >= bcy else -1.0) if op.orientation == "h" else 0.0
                        can_w, can_d = (op.width + 0.70, 0.95) if op.orientation == "h" else (0.95, op.width + 0.70)
                        canopy = trimesh.creation.box(extents=[can_w, can_d, 0.08])
                        canopy.apply_translation([op.cx + out_x * 0.48, op.cy + out_y * 0.48, z_base + cfg.door_height + 0.10])
                        buckets[f"{prefix}railing_metal"].append(canopy)
                        soffit = trimesh.creation.box(extents=[can_w - 0.10, can_d - 0.10, 0.03])
                        soffit.apply_translation([op.cx + out_x * 0.48, op.cy + out_y * 0.48, z_base + cfg.door_height + 0.04])
                        buckets[f"{prefix}door_wood"].append(soffit)
                        step = trimesh.creation.box(extents=[can_w, can_d + 0.25, 0.14])
                        step.apply_translation([op.cx + out_x * 0.55, op.cy + out_y * 0.55, z_base - 0.08])
                        buckets[f"{prefix}stone_sill"].append(step)
                else:
                    win_cuts.append(cbox)
                    is_vent = op.width <= 0.80
                    sill_h = 1.45 if is_vent else cfg.window_sill
                    _add_asset_dict(
                        buckets,
                        build_window_assembly(op.cx, op.cy, z_base, op.orientation, width=op.width, sill=sill_h, top=cfg.window_top, wall_t=cfg.wall_thickness),
                        prefix=prefix,
                    )
                    # Add exterior aluminum sunshade chajja above exterior windows
                    if floor.floor_poly is not None and floor.floor_poly.boundary.distance(Point(op.cx, op.cy)) < 0.45:
                        ch_w, ch_d = (op.width + 0.24, 0.36) if op.orientation == "h" else (0.36, op.width + 0.24)
                        ch = trimesh.creation.box(extents=[ch_w, ch_d, 0.06])
                        ch.apply_translation([op.cx, op.cy, z_base + cfg.window_top + 0.05])
                        buckets[f"{prefix}railing_metal"].append(ch)

            all_cuts = door_cuts + win_cuts
            solid_wall = wall_poly.difference(unary_union(all_cuts)) if all_cuts else wall_poly
            buckets[f"{prefix}walls"].extend(_extrude_shapely_geom(solid_wall, z_base, z_top))

            # Build explicit wall-filler lintels above ALL doors and solid sill/header walls for ALL windows
            for op in floor.openings:
                hw = op.width * 0.5 + 0.04
                hd = cfg.wall_thickness * 0.52
                wbox = (
                    box(op.cx - hw, op.cy - hd, op.cx + hw, op.cy + hd)
                    if op.orientation == "h"
                    else box(op.cx - hd, op.cy - hw, op.cx + hd, op.cy + hw)
                )
                if op.kind == "door":
                    buckets[f"{prefix}walls"].extend(_extrude_shapely_geom(wbox, z_base + cfg.door_height, z_top))
                else:
                    sill_h = 1.45 if op.width <= 0.80 else cfg.window_sill
                    buckets[f"{prefix}walls"].extend(_extrude_shapely_geom(wbox, z_base, z_base + sill_h))
                    buckets[f"{prefix}walls"].extend(_extrude_shapely_geom(wbox, z_base + cfg.window_top, z_top))

        # Terrace glass/metal balustrade + wood deck + outdoor balcony furniture & plants
        if floor.terrace_poly is not None and not floor.terrace_poly.is_empty:
            t_ring = floor.terrace_poly.boundary.buffer(0.04)
            # Only keep outer terrace railing where there isn't already a full-height wall
            if wall_poly is not None:
                t_ring = t_ring.difference(wall_poly.buffer(0.15))
            buckets[f"{prefix}window_glass"].extend(_extrude_shapely_geom(t_ring, z_base + 0.08, z_base + 0.98))
            buckets[f"{prefix}railing_metal"].extend(_extrude_shapely_geom(t_ring, z_base + 0.98, z_base + 1.05))
            buckets[f"{prefix}stair_wood"].extend(_extrude_shapely_geom(floor.terrace_poly.buffer(-0.04), z_base, z_base + 0.03))
            tbx, tby = float(floor.terrace_poly.centroid.x), float(floor.terrace_poly.centroid.y)
            _add_asset_dict(buckets, build_balcony_set(tbx, tby, z_base + 0.03), prefix=prefix)

        # Build 3D Staircases ascending from Ground Floor
        if idx == 0:
            for st in floor.stairs:
                _add_asset_dict(
                    buckets,
                    build_staircase(st.cx, st.cy, z_base, z_base + story_h, length=2.6, width=1.05, rot_deg=0.0),
                )

        # Furnish every detected room with wall-safe & wall-aligned procedural 3D home furniture!
        from shapely.geometry import LineString as _LS
        from shapely.ops import nearest_points as _np
        safe_large = floor.floor_poly.buffer(-0.92) if floor.floor_poly is not None else None
        safe_tight = floor.floor_poly.buffer(-0.42) if floor.floor_poly is not None else None
        free_space = floor.floor_poly.difference(wall_poly.buffer(0.40)) if (floor.floor_poly is not None and wall_poly is not None) else None

        def _best_back_wall_rot(px: float, py: float) -> float:
            """Rotate bed headboard / sofa back against the closest solid wall (0=N, 90=W, 180=S, -90=E)."""
            if wall_poly is None or wall_poly.is_empty:
                return 0.0
            best_d, best_r = 99.0, 0.0
            for dx_d, dy_d, rot_r in ((0.0, 1.0, 0.0), (-1.0, 0.0, 90.0), (0.0, -1.0, 180.0), (1.0, 0.0, -90.0)):
                hit = _LS([(px, py), (px + dx_d * 2.4, py + dy_d * 2.4)]).intersection(wall_poly)
                if not hit.is_empty:
                    d_w = Point(px, py).distance(hit)
                    if 0.3 <= d_w < best_d:
                        best_d, best_r = d_w, rot_r
            return best_r

        placed_centers: list[tuple[float, float]] = []
        for rm in floor.rooms:
            if any(np.hypot(rm.cx - px, rm.cy - py) < 1.25 for px, py in placed_centers):
                continue
            placed_centers.append((rm.cx, rm.cy))
            fx, fy = rm.cx, rm.cy
            rt = rm.room_type
            safe_zone = safe_tight if rt in {"wc", "bath"} else safe_large
            if safe_zone is not None and not safe_zone.is_empty and not safe_zone.contains(Point(fx, fy)):
                _, p_clr = _np(Point(fx, fy), safe_zone)
                if np.hypot(p_clr.x - fx, p_clr.y - fy) < 1.4:
                    fx, fy = float(p_clr.x), float(p_clr.y)
            elif free_space is not None and not free_space.is_empty and not free_space.contains(Point(fx, fy)):
                _, p_clr = _np(Point(fx, fy), free_space)
                if np.hypot(p_clr.x - fx, p_clr.y - fy) < 1.2:
                    fx, fy = float(p_clr.x), float(p_clr.y)

            rot = _best_back_wall_rot(fx, fy) if rt in {"bedroom", "living"} else 0.0
            if rt == "kitchen":
                _add_asset_dict(buckets, build_kitchen_set(fx, fy, z_base, rot_deg=0.0), prefix=prefix)
                _add_asset_dict(buckets, build_ceiling_fixture(fx, fy, z_top, style="downlight"), prefix=prefix)
            elif rt == "bedroom":
                _add_asset_dict(buckets, build_bedroom_set(fx, fy, z_base, rot_deg=rot), prefix=prefix)
                _add_asset_dict(buckets, build_ceiling_fixture(fx, fy, z_top, style="fan"), prefix=prefix)
            elif rt == "dining":
                _add_asset_dict(buckets, build_dining_set(fx, fy, z_base, rot_deg=0.0), prefix=prefix)
                _add_asset_dict(buckets, build_ceiling_fixture(fx, fy, z_top, style="pendant"), prefix=prefix)
            elif rt in {"living", "study"}:
                _add_asset_dict(buckets, build_living_set(fx, fy, z_base, rot_deg=rot), prefix=prefix)
                _add_asset_dict(buckets, build_ceiling_fixture(fx, fy, z_top, style="pendant"), prefix=prefix)
            elif rt in {"bath", "wc"}:
                _add_asset_dict(buckets, build_bath_or_wc_set(fx, fy, z_base, is_bath=(rt == "bath"), rot_deg=0.0), prefix=prefix)
            elif rt == "foyer":
                _add_asset_dict(buckets, build_ceiling_fixture(fx, fy, z_top, style="downlight"), prefix=prefix)
            elif rt == "porch" and idx == 0:
                _add_asset_dict(buckets, build_porch_columns(fx, fy, z_base, wall_h=cfg.wall_height), prefix=prefix)

    # Build clean polygon-shaped modern flat architectural roof + parapet + dark architectural coping cap
    top_floor = floors[-1]
    z_roof = (top_floor.floor_index + 1) * story_h - cfg.slab_thickness
    cov = top_floor.covered_poly if top_floor.covered_poly is not None else top_floor.floor_poly
    if cov is not None and not cov.is_empty:
        roof_slab = cov.buffer(0.16, join_style=2).simplify(0.025)
        buckets["roof"].extend(_extrude_shapely_geom(roof_slab, z_roof, z_roof + 0.16))
        fascia = roof_slab.boundary.buffer(0.035, cap_style=2, join_style=2).simplify(0.02)
        buckets["railing_metal"].extend(_extrude_shapely_geom(fascia, z_roof - 0.02, z_roof + 0.17))
        parapet = cov.boundary.buffer(min(cfg.wall_thickness * 0.45, 0.10), cap_style=2, join_style=2).simplify(0.02)
        if parapet is not None and not parapet.is_empty:
            buckets["roof"].extend(_extrude_shapely_geom(parapet, z_roof + 0.165, z_roof + 0.52))
            buckets["railing_metal"].extend(_extrude_shapely_geom(parapet, z_roof + 0.52, z_roof + 0.57))

    # Villa plot landscaping: stone plinth, entrance walkway, low boundary compound wall, & garden shrubs
    if all_floor_polys:
        footprint = unary_union(all_floor_polys)
        plinth = footprint.buffer(0.24, join_style=2).simplify(0.02)
        buckets["stone_sill"].extend(_extrude_shapely_geom(plinth, -cfg.slab_thickness - 0.14, -cfg.slab_thickness))
        bx0, by0, bx1, by1 = footprint.bounds
        pad = 2.8
        lawn_poly = box(bx0 - pad, by0 - pad, bx1 + pad, by1 + pad)
        z_g = -cfg.slab_thickness - 0.14
        buckets["ground_lawn"].extend(_extrude_shapely_geom(lawn_poly, z_g - 0.08, z_g))

        # Subtle modern low boundary compound wall around the villa plot (gate gap near entrance door)
        comp_ring = lawn_poly.boundary.buffer(0.09, cap_style=2, join_style=2)
        f0_ops = [op for op in floors[0].openings if op.kind == "door" and op.width >= 1.04]
        gate_x, gate_y = (f0_ops[0].cx, f0_ops[0].cy) if f0_ops else (bx0 + 1.5, by1)
        gate_cut = box(gate_x - 1.3, gate_y - 3.6, gate_x + 1.3, gate_y + 3.6)
        comp_wall = comp_ring.difference(gate_cut)
        buckets["compound_wall"].extend(_extrude_shapely_geom(comp_wall, z_g, z_g + 0.85))
        buckets["railing_metal"].extend(_extrude_shapely_geom(comp_wall, z_g + 0.85, z_g + 0.91))

        # Paved walkway connecting compound edge toward entrance & corner garden shrubs
        walk_path = box(gate_x - 0.75, min(gate_y, by1) - 0.2, gate_x + 0.75, by1 + pad) if abs(gate_y - by1) < abs(gate_y - by0) else box(gate_x - 0.75, by0 - pad, gate_x + 0.75, max(gate_y, by0) + 0.2)
        buckets["stone_sill"].extend(_extrude_shapely_geom(walk_path.difference(footprint), z_g, z_g + 0.04))
        for sx, sy, sc in (
            (bx0 - 1.5, by0 - 1.5, 1.15),
            (bx1 + 1.5, by0 - 1.5, 1.15),
            (bx0 - 1.5, by1 + 1.5, 1.15),
            (bx1 + 1.5, by1 + 1.5, 1.15),
        ):
            _add_asset_dict(buckets, build_villa_shrub(sx, sy, z_g, scale=sc))

    parts: dict[str, trimesh.Trimesh] = {}
    for name, ms in buckets.items():
        merged = _concat_meshes(ms)
        if merged is not None and len(merged.faces) > 0:
            parts[name] = merged

    src_path = floors[0].name if floors else "unknown"
    py_code = (
        '"""Auto-generated Polygon-Faithful CAD-to-3D Home Builder Script."""\n'
        "from pathlib import Path\n"
        "from dxf_to_3d.dxf_reader import read_dxf_for_3d\n"
        "from dxf_to_3d.reconstructor import ReconstructionConfig, build_3d_scene\n"
        "from dxf_to_3d.exporter import export_3d_outputs\n"
        "from dxf_to_3d.viewer import generate_html_viewer\n\n"
        f"DXF_PATH = {str(cfg.source_dxf or src_path)!r}\n\n"
        "def build_model(out_dir: str = 'output_3d', stem: str = 'generated_home') -> dict:\n"
        "    data = read_dxf_for_3d(DXF_PATH)\n"
        f"    cfg = ReconstructionConfig(mode='arch', wall_height={cfg.wall_height}, wall_thickness={cfg.wall_thickness})\n"
        "    scene = build_3d_scene(data, cfg)\n"
        "    res = export_3d_outputs(scene, out_dir, stem=stem)\n"
        "    res['viewer_html'] = str(generate_html_viewer(res['glb'], Path(out_dir) / f'{stem}_viewer.html', res))\n"
        "    return res\n\n"
        "if __name__ == '__main__':\n"
        "    build_model()\n"
    )

    return ReconstructedScene(
        parts=parts,
        metadata={
            "mode": "arch_home",
            "floors": len(floors),
            "rooms": sum(len(f.rooms) for f in floors),
            "openings": sum(len(f.openings) for f in floors),
            "stairs": sum(len(f.stairs) for f in floors),
            "source": src_path,
            "python_code": py_code,
            "tour_360": build_360_tour_graph(floors, wall_height=cfg.wall_height, slab_thickness=cfg.slab_thickness),
        },
    )


def _build_native_3d(data: DxfSceneData) -> ReconstructedScene:
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for poly in data.native_3d_faces:
        if len(poly) < 3:
            continue
        base_idx = len(vertices)
        vertices.extend(poly)
        for i in range(1, len(poly) - 1):
            faces.append((base_idx, base_idx + i, base_idx + i + 1))

    mesh = trimesh.Trimesh(vertices=np.array(vertices), faces=np.array(faces), process=True)
    mesh.fix_normals()
    return ReconstructedScene(
        parts={"native_3d": mesh},
        metadata={"mode": "native3d", "source": data.source_path},
    )


def _build_extrude_mode(data: DxfSceneData, cfg: ReconstructionConfig, scale: float, cx: float, cy: float) -> ReconstructedScene:
    """Extrude closed 2D CAD profiles with nested hole subtraction."""
    def _xform(pt: tuple[float, float]) -> tuple[float, float]:
        return ((pt[0] - cx) * scale, (pt[1] - cy) * scale)

    polys: list[Polygon] = []
    for _, pts in data.closed_loops:
        xpts = [_xform(p) for p in pts]
        p = Polygon(xpts)
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty and p.area > 1e-4:
            polys.append(p)

    all_segs = [(_xform(a), _xform(b)) for a, b in (data.wall_segments + data.fixture_segments)]
    if all_segs:
        for p in polygonize(MultiLineString(all_segs)):
            if not p.is_empty and p.area > 1e-4:
                polys.append(p)

    if polys:
        polys.sort(key=lambda g: g.area, reverse=True)
        solid_2d = polys[0]
        for p in polys[1:]:
            if solid_2d.contains(p.representative_point()):
                solid_2d = solid_2d.difference(p)
            else:
                solid_2d = solid_2d.union(p)
    else:
        solid_2d = MultiLineString(all_segs).buffer(cfg.wall_thickness * 0.5) if all_segs else None

    for _, ccx, ccy, cr in data.circles:
        tx, ty = _xform((ccx, ccy))
        cpoly = Point(tx, ty).buffer(cr * scale, resolution=24)
        if solid_2d is not None and solid_2d.contains(Point(tx, ty)):
            solid_2d = solid_2d.difference(cpoly)
        elif solid_2d is None:
            solid_2d = cpoly
        else:
            solid_2d = solid_2d.union(cpoly)

    meshes = _extrude_shapely_geom(solid_2d, 0.0, cfg.extrude_height)
    combined = _concat_meshes(meshes)
    parts = {"cad_solid": combined} if combined is not None else {}
    return ReconstructedScene(
        parts=parts,
        metadata={"mode": "extrude", "scale": scale, "source": data.source_path},
    )


def _build_arch_mode(data: DxfSceneData, cfg: ReconstructionConfig, scale: float, cx: float, cy: float) -> ReconstructedScene:
    """Fallback 2.5D architectural extrusion when no room/floor text annotations exist."""
    def _xform(pt: tuple[float, float]) -> tuple[float, float]:
        return ((pt[0] - cx) * scale, (pt[1] - cy) * scale)

    wall_lines = [(_xform(a), _xform(b)) for a, b in data.wall_segments]
    win_lines = [(_xform(a), _xform(b)) for a, b in data.window_segments]
    fix_lines = [(_xform(a), _xform(b)) for a, b in data.fixture_segments]

    parts: dict[str, trimesh.Trimesh] = {}
    wall_geom = None
    if wall_lines:
        mls = MultiLineString(wall_lines)
        wall_geom = mls.buffer(cfg.wall_thickness * 0.5, cap_style=2, join_style=2).simplify(0.004)
        if isinstance(wall_geom, MultiPolygon) and len(wall_geom.geoms) > 1:
            max_area = max(g.area for g in wall_geom.geoms)
            kept = [g for g in wall_geom.geoms if g.area >= max_area * 0.03]
            if kept:
                wall_geom = unary_union(kept)

    if wall_geom is not None:
        m_walls = _concat_meshes(_extrude_shapely_geom(wall_geom, 0.0, cfg.wall_height))
        if m_walls is not None:
            parts["walls"] = m_walls

        slab_raw = wall_geom.buffer(0.45, join_style=2).buffer(-0.25, join_style=2)
        if isinstance(slab_raw, Polygon):
            slab_2d = Polygon(slab_raw.exterior)
        elif isinstance(slab_raw, MultiPolygon):
            slab_2d = unary_union([Polygon(g.exterior) for g in slab_raw.geoms if g.area > 0.5])
        else:
            slab_2d = slab_raw
        m_slab = _concat_meshes(_extrude_shapely_geom(slab_2d, -cfg.slab_thickness, 0.0))
        if m_slab is not None:
            parts["floor_slab"] = m_slab

    if win_lines:
        win_geom = MultiLineString(win_lines).buffer(cfg.wall_thickness * 0.3, cap_style=2, join_style=2)
        m_win = _concat_meshes(_extrude_shapely_geom(win_geom, cfg.window_sill, cfg.window_top))
        if m_win is not None:
            parts["window_glass"] = m_win

    if fix_lines:
        fix_geom = MultiLineString(fix_lines).buffer(cfg.wall_thickness * 0.25, cap_style=1, join_style=2).simplify(0.004)
        if wall_geom is not None:
            fix_geom = fix_geom.intersection(wall_geom.buffer(0.5))
        m_fix = _concat_meshes(_extrude_shapely_geom(fix_geom, 0.0, cfg.fixture_height))
        if m_fix is not None:
            parts["fixtures"] = m_fix

    return ReconstructedScene(
        parts=parts,
        metadata={"mode": "arch", "scale": scale, "source": data.source_path},
    )


def build_3d_scene(data: DxfSceneData, cfg: ReconstructionConfig | None = None) -> ReconstructedScene:
    """Reconstruct a 3D scene (full architectural home if rooms/floors detected, else CAD extrusion)."""
    cfg = cfg or ReconstructionConfig()
    mode = cfg.mode
    if mode == "auto":
        if data.native_3d_faces and not data.wall_segments:
            mode = "native3d"
        elif len(data.wall_segments) >= 8 or data.door_arcs:
            mode = "arch"
        else:
            mode = "extrude"

    if mode == "native3d":
        return _build_native_3d(data)

    if mode == "arch":
        floors = analyze_dxf_for_home(data.source_path)
        has_porch_bungalow = len(floors) >= 2 and any(r.room_type == "porch" for f in floors for r in f.rooms)
        if has_porch_bungalow:
            spec = extract_photoreal_spec_from_dxf(data.source_path)
            if spec.floors:
                spec.wall_height = cfg.wall_height
                spec.wall_thickness = cfg.wall_thickness
                recon = build_photoreal_house(spec)
                recon.metadata["python_code"] = spec.to_python_code()
                recon.metadata["spec"] = spec.to_dict()
                recon.metadata["tour_360"] = build_360_tour_from_photoreal_spec(spec)
                return recon
        if floors and (sum(len(f.rooms) for f in floors) >= 2 or any(f.has_explicit_wall_polys for f in floors)):
            cfg.source_dxf = str(data.source_path)
            return _build_architectural_home(floors, cfg)

    min_x, min_y = data.bounds_min
    max_x, max_y = data.bounds_max
    span = max(max_x - min_x, max_y - min_y, 1e-3)
    scale = cfg.target_size / span
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)

    if mode == "extrude":
        return _build_extrude_mode(data, cfg, scale, cx, cy)
    return _build_arch_mode(data, cfg, scale, cx, cy)
