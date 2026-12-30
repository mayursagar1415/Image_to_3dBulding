"""Photorealistic Architectural 3D Home Python DSL & Mesh Compiler (inspired by My_House_Photoreal.blend)."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

from dxf_to_3d.home_assets import (
    build_bath_or_wc_set,
    build_bedroom_set,
    build_door_assembly,
    build_kitchen_set,
    build_living_set,
    build_staircase,
)
from dxf_to_3d.semantic_home import FloorPlan, analyze_dxf_for_home


@dataclass
class OpeningSpec:
    kind: str          # "door" | "window"
    x: float
    y: float
    orientation: str   # "h" | "v"
    width: float


@dataclass
class RoomSpec:
    room_type: str
    label: str
    x: float
    y: float


@dataclass
class FloorSpec:
    floor_index: int
    name: str
    bbox: tuple[float, float, float, float]          # xmin, ymin, xmax, ymax (meters)
    covered_bbox: tuple[float, float, float, float]  # enclosed portion (without open terrace)
    terrace_bbox: tuple[float, float, float, float] | None = None
    porch_bbox: tuple[float, float, float, float] | None = None
    interior_walls: list[tuple[float, float, float, float]] = field(default_factory=list)  # x1, y1, x2, y2
    openings: list[OpeningSpec] = field(default_factory=list)
    stairs: list[tuple[float, float]] = field(default_factory=list)
    rooms: list[RoomSpec] = field(default_factory=list)


@dataclass
class PhotorealHouseSpec:
    """Clean, parametric Python-serializable specification of a photorealistic 3D Home."""

    width: float
    depth: float
    wall_height: float = 3.0
    wall_thickness: float = 0.23
    slab_thickness: float = 0.16
    plinth_height: float = 0.45
    floors: list[FloorSpec] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_python_code(self) -> str:
        """Emit clean, standalone executable Python code that builds this exact 3D Home."""
        spec_json = json.dumps(self.to_dict(), indent=2)
        return (
            '"""Auto-generated CAD-to-3D Photoreal Home Builder Script."""\n'
            "import json\n"
            "from pathlib import Path\n"
            "from dxf_to_3d.photoreal_home import PhotorealHouseSpec, build_photoreal_house\n"
            "from dxf_to_3d.exporter import export_3d_outputs\n"
            "from dxf_to_3d.viewer import generate_html_viewer\n\n"
            f"HOUSE_SPEC_JSON = {spec_json!r}\n\n"
            "def build_model(out_dir: str = 'output_3d', stem: str = 'generated_home') -> dict:\n"
            "    spec = PhotorealHouseSpec.from_dict(json.loads(HOUSE_SPEC_JSON))\n"
            "    scene = build_photoreal_house(spec)\n"
            "    res = export_3d_outputs(scene, out_dir, stem=stem)\n"
            "    res['viewer_html'] = str(generate_html_viewer(res['glb'], Path(out_dir) / f'{stem}_viewer.html', res))\n"
            "    return res\n\n"
            "if __name__ == '__main__':\n"
            "    print(json.dumps(build_model(), indent=2))\n"
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PhotorealHouseSpec":
        floors = []
        for f in data.get("floors", []):
            floors.append(
                FloorSpec(
                    floor_index=int(f["floor_index"]),
                    name=str(f["name"]),
                    bbox=tuple(f["bbox"]),
                    covered_bbox=tuple(f["covered_bbox"]),
                    terrace_bbox=tuple(f["terrace_bbox"]) if f.get("terrace_bbox") else None,
                    porch_bbox=tuple(f["porch_bbox"]) if f.get("porch_bbox") else None,
                    interior_walls=[tuple(w) for w in f.get("interior_walls", [])],
                    openings=[OpeningSpec(**o) for o in f.get("openings", [])],
                    stairs=[tuple(s) for s in f.get("stairs", [])],
                    rooms=[RoomSpec(**r) for r in f.get("rooms", [])],
                )
            )
        return cls(
            width=float(data["width"]),
            depth=float(data["depth"]),
            wall_height=float(data.get("wall_height", 3.0)),
            wall_thickness=float(data.get("wall_thickness", 0.23)),
            slab_thickness=float(data.get("slab_thickness", 0.16)),
            plinth_height=float(data.get("plinth_height", 0.45)),
            floors=floors,
        )


def _box(w: float, d: float, h: float, cx: float, cy: float, z0: float) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=[max(w, 1e-3), max(d, 1e-3), max(h, 1e-3)])
    m.apply_translation([cx, cy, z0 + h * 0.5])
    return m


def _cyl(r: float, h: float, cx: float, cy: float, z0: float, sections: int = 16) -> trimesh.Trimesh:
    m = trimesh.creation.cylinder(radius=max(r, 1e-3), height=max(h, 1e-3), sections=sections)
    m.apply_translation([cx, cy, z0 + h * 0.5])
    return m


def _extrude_poly(poly: Any, z0: float, z1: float) -> list[trimesh.Trimesh]:
    if poly is None or poly.is_empty or z1 <= z0:
        return []
    polys = list(poly.geoms) if isinstance(poly, MultiPolygon) else ([poly] if isinstance(poly, Polygon) else [])
    out: list[trimesh.Trimesh] = []
    for p in polys:
        if p.is_empty or p.area < 1e-5:
            continue
        if not p.is_valid:
            p = p.buffer(0)
        if p.is_empty or p.area < 1e-5:
            continue
        try:
            m = trimesh.creation.extrude_polygon(p, height=float(z1 - z0), engine="earcut")
            if z0 != 0.0:
                m.apply_translation([0.0, 0.0, float(z0)])
            m.fix_normals()
            out.append(m)
        except Exception:
            continue
    return out


def _rotate_floor_to_front_south(floors: list[FloorPlan]) -> tuple[list[FloorPlan], bool]:
    """Ensure the front porch faces -Y (south) so Front/Back cameras and landscaping match My_House_Photoreal.blend."""
    if not floors:
        return floors, False
    f0 = floors[0]
    porches = [r for r in f0.rooms if r.room_type == "porch"]
    if not porches:
        return floors, False
    avg_px = sum(p.cx for p in porches) / len(porches)
    avg_py = sum(p.cy for p in porches) / len(porches)
    bx0, by0, bx1, by1 = f0.bounds_m
    cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    dx, dy = avg_px - cx, avg_py - cy

    # Pick exact rotation so porch moves to -Y (south / front)
    if abs(dx) >= abs(dy):
        # Porch on -X (left) -> rotate 90 deg CCW: (x, y) -> (-y, x)
        # Porch on +X (right) -> rotate 90 deg CW: (x, y) -> (y, -x)
        rot_fn = (lambda pt: (-pt[1], pt[0])) if dx < 0 else (lambda pt: (pt[1], -pt[0]))
        swap_axes = True
    elif dy > 0:
        # Porch on +Y (top) -> rotate 180 deg: (x, y) -> (-x, -y)
        rot_fn = lambda pt: (-pt[0], -pt[1])
        swap_axes = False
    else:
        return floors, False

    rotated: list[FloorPlan] = []
    for f in floors:
        new_lines = [(rot_fn(a), rot_fn(b)) for a, b in f.wall_lines]
        new_rooms = []
        for r in f.rooms:
            rx, ry = rot_fn((r.cx, r.cy))
            new_rooms.append(type(r)(room_type=r.room_type, label=r.label, cx=rx, cy=ry, bounds=(rx - 1.5, ry - 1.5, rx + 1.5, ry + 1.5)))
        new_ops = []
        for o in f.openings:
            ox, oy = rot_fn((o.cx, o.cy))
            ori = ("v" if o.orientation == "h" else "h") if swap_axes else o.orientation
            new_ops.append(type(o)(kind=o.kind, cx=ox, cy=oy, orientation=ori, width=o.width))
        new_stairs = []
        for s in f.stairs:
            sx, sy = rot_fn((s.cx, s.cy))
            s_ax = ("y" if s.axis == "x" else "x") if swap_axes else s.axis
            new_stairs.append(type(s)(cx=sx, cy=sy, bounds=(sx - 0.55, sy - 1.3, sx + 0.55, sy + 1.3), axis=s_ax, direction=s.direction))

        all_x = [p[0] for a, b in new_lines for p in (a, b)]
        all_y = [p[1] for a, b in new_lines for p in (a, b)]
        nb = (min(all_x), min(all_y), max(all_x), max(all_y)) if all_x else f.bounds_m
        rotated.append(
            FloorPlan(
                floor_index=f.floor_index,
                name=f.name,
                origin_raw=f.origin_raw,
                bounds_m=nb,
                wall_lines=new_lines,
                rooms=new_rooms,
                openings=new_ops,
                stairs=new_stairs,
            )
        )
    return rotated, True


def _extract_clean_interior_wall_pairs(
    lines_m: list[tuple[tuple[float, float], tuple[float, float]]],
    covered_bbox: tuple[float, float, float, float],
    outer_bbox: tuple[float, float, float, float],
    stair_pts: list[tuple[float, float]],
    room_pts: list[tuple[str, float, float]],
    gmin: float = 0.11,
    gmax: float = 0.25,
    min_len: float = 0.90,
) -> list[tuple[float, float, float, float]]:
    """Detect ONLY structural double-line partitions (0.11..0.25m), excluding sofa/table/counter lines."""
    cx0, cy0, cx1, cy1 = covered_bbox
    hx0, hy0, hx1, hy1 = outer_bbox
    stair_boxes = [box(sx - 1.25, sy - 1.25, sx + 1.25, sy + 1.25) for sx, sy in stair_pts]
    # Generous keepout around living/hall centers so L-sofas & coffee tables NEVER become walls
    living_zones = [Point(rx, ry).buffer(1.45) for rt, rx, ry in room_pts if rt in {"living", "dining", "bedroom"}]
    kitchen_zones = [Point(rx, ry).buffer(1.10) for rt, rx, ry in room_pts if rt == "kitchen"]

    h_raw: list[tuple[float, float, float]] = []
    v_raw: list[tuple[float, float, float]] = []
    for (ax, ay), (bx, by) in lines_m:
        if math.hypot(bx - ax, by - ay) < 0.6:
            continue
        if abs(ay - by) < 0.05:
            h_raw.append((0.5 * (ay + by), min(ax, bx), max(ax, bx)))
        elif abs(ax - bx) < 0.05:
            v_raw.append((0.5 * (ax + bx), min(ay, by), max(ay, by)))

    def _pair_axis(raw: list[tuple[float, float, float]], is_h: bool) -> list[tuple[float, float, float, float]]:
        raw.sort()
        segs: list[tuple[float, float, float]] = []
        used: set[int] = set()
        for i, (c1, a0, a1) in enumerate(raw):
            if i in used:
                continue
            for j in range(i + 1, len(raw)):
                c2, b0, b1 = raw[j]
                gap = c2 - c1
                if gap > gmax:
                    break
                if gap >= gmin:
                    ov0, ov1 = max(a0, b0), min(a1, b1)
                    if ov1 - ov0 >= min_len:
                        segs.append((0.5 * (c1 + c2), ov0, ov1))
                        used.add(j)
                        break

        dedup: list[tuple[float, float, float]] = []
        for c, u0, u1 in sorted(segs):
            if dedup and abs(c - dedup[-1][0]) < 0.14 and u0 <= dedup[-1][2] + 0.35:
                dedup[-1] = (dedup[-1][0], min(u0, dedup[-1][1]), max(u1, dedup[-1][2]))
            else:
                dedup.append((c, u0, u1))

        out: list[tuple[float, float, float, float]] = []
        for c, u0, u1 in dedup:
            if is_h and (abs(c - hy0) < 0.45 or abs(c - hy1) < 0.45 or abs(c - cy0) < 0.35 or abs(c - cy1) < 0.35):
                continue
            if not is_h and (abs(c - hx0) < 0.45 or abs(c - hx1) < 0.45 or abs(c - cx0) < 0.35 or abs(c - cx1) < 0.35):
                continue
            if is_h:
                u0, u1 = max(u0, cx0), min(u1, cx1)
                if u1 - u0 < min_len or not (cy0 + 0.25 <= c <= cy1 - 0.25):
                    continue
                ls = LineString([(u0, c), (u1, c)])
                if any(sb.contains(ls.centroid) for sb in stair_boxes):
                    continue
                if any(lz.intersects(ls) for lz in living_zones):
                    continue
                if any(kz.contains(ls.centroid) for kz in kitchen_zones):
                    continue
                out.append((round(u0, 3), round(c, 3), round(u1, 3), round(c, 3)))
            else:
                u0, u1 = max(u0, cy0), min(u1, cy1)
                if u1 - u0 < min_len or not (cx0 + 0.25 <= c <= cx1 - 0.25):
                    continue
                ls = LineString([(c, u0), (c, u1)])
                if any(sb.contains(ls.centroid) for sb in stair_boxes):
                    continue
                if any(lz.intersects(ls) for lz in living_zones):
                    continue
                if any(kz.contains(ls.centroid) for kz in kitchen_zones):
                    continue
                out.append((round(c, 3), round(u0, 3), round(c, 3), round(u1, 3)))
        return out

    candidates = _pair_axis(h_raw, is_h=True) + _pair_axis(v_raw, is_h=False)

    # Add clean central party wall (x=0) if twin symmetrical rooms exist on -X and +X
    left_rooms = [rt for rt, rx, _ in room_pts if rx < -0.5 and rt not in {"porch", "terrace"}]
    right_rooms = [rt for rt, rx, _ in room_pts if rx > 0.5 and rt not in {"porch", "terrace"}]
    if left_rooms and right_rooms and not any(abs(x1) < 0.35 and abs(x2) < 0.35 for x1, _, x2, _ in candidates):
        candidates.append((0.0, round(cy0, 3), 0.0, round(cy1, 3)))

    perim = [
        LineString([(cx0, cy0), (cx1, cy0)]),
        LineString([(cx0, cy1), (cx1, cy1)]),
        LineString([(cx0, cy0), (cx0, cy1)]),
        LineString([(cx1, cy0), (cx1, cy1)]),
    ]
    kept = list(candidates)
    for _ in range(3):
        next_kept = []
        lines_all = perim + [LineString([(x1, y1), (x2, y2)]) for x1, y1, x2, y2 in kept]
        for idx_w, (x1, y1, x2, y2) in enumerate(kept):
            p1, p2 = Point(x1, y1), Point(x2, y2)
            others = [l for k, l in enumerate(lines_all) if k != (idx_w + 4)]
            c1 = any(l.distance(p1) < 0.55 for l in others)
            c2 = any(l.distance(p2) < 0.55 for l in others)
            if c1 and c2:
                next_kept.append((x1, y1, x2, y2))
            elif (c1 or c2) and math.hypot(x2 - x1, y2 - y1) >= 1.15:
                next_kept.append((x1, y1, x2, y2))
        if len(next_kept) == len(kept):
            break
        kept = next_kept
    return kept


def extract_photoreal_spec_from_dxf(dxf_path: str | Path) -> PhotorealHouseSpec:
    """Convert any architectural DXF into a clean, aligned PhotorealHouseSpec."""
    raw_floors = analyze_dxf_for_home(dxf_path)
    floors, _ = _rotate_floor_to_front_south(raw_floors)
    if not floors:
        return PhotorealHouseSpec(width=8.0, depth=12.0, floors=[])

    # Normalize overall house footprint centered at (0, 0) using Ground Floor bounds
    gx0, gy0, gx1, gy1 = floors[0].bounds_m
    house_w = round(max(gx1 - gx0, 4.0), 3)
    house_d = round(max(gy1 - gy0, 4.0), 3)
    off_x = 0.5 * (gx0 + gx1)
    off_y = 0.5 * (gy0 + gy1)

    hx0, hy0, hx1, hy1 = -house_w * 0.5, -house_d * 0.5, house_w * 0.5, house_d * 0.5
    specs: list[FloorSpec] = []

    for f in floors:
        idx = f.floor_index
        # Align Ground & First floors to the exact shared structural envelope (hx0..hx1, hy0..hy1)
        fx0, fy0, fx1, fy1 = f.bounds_m
        # Snap Floor 1 back edge (y1) to Ground Floor back edge (hy1) when Floor 1 is a partial upper story with front terrace!
        if idx > 0:
            shift_x = -0.5 * (fx0 + fx1)
            shift_y = hy1 - fy1
        else:
            shift_x = -off_x
            shift_y = -off_y

        def _tx(x: float, y: float) -> tuple[float, float]:
            return (round(x + shift_x, 3), round(y + shift_y, 3))

        # Determine porch (front) on Ground Floor and terrace (front) on Upper Floor
        porch_bbox = None
        terrace_bbox = None
        covered_bbox = (hx0, hy0, hx1, hy1)

        porch_rooms = [r for r in f.rooms if r.room_type == "porch"]
        if idx == 0 and porch_rooms:
            py_avg = sum(_tx(r.cx, r.cy)[1] for r in porch_rooms) / len(porch_rooms)
            porch_depth = max(1.8, min(3.0, (py_avg - hy0) + 1.1))
            porch_bbox = (hx0, hy0, hx1, round(hy0 + porch_depth, 3))
            covered_bbox = (hx0, round(hy0 + porch_depth, 3), hx1, hy1)

        terrace_rooms = [r for r in f.rooms if r.room_type == "terrace"]
        if idx > 0:
            # Upper story enclosed block sits on the back portion, front becomes open terrace
            enc_y0 = round(max(hy0 + 2.4, fy0 + shift_y), 3)
            if terrace_rooms:
                ty_max = max(_tx(r.cx, r.cy)[1] + 1.5 for r in terrace_rooms)
                enc_y0 = round(max(enc_y0, min(hy0 + house_d * 0.55, ty_max)), 3)
            if enc_y0 - hy0 >= 1.8:
                terrace_bbox = (hx0, hy0, hx1, enc_y0)
                covered_bbox = (hx0, enc_y0, hx1, hy1)

        cx0, cy0, cx1, cy1 = covered_bbox
        stairs = []
        for s in f.stairs:
            sx, sy = _tx(s.cx, s.cy)
            sx = max(cx0 + 1.0, min(cx1 - 1.0, sx))
            sy = max(cy0 + 1.4, min(cy1 - 1.4, sy))
            if not any(math.hypot(sx - ux, sy - uy) < 2.2 for ux, uy in stairs):
                stairs.append((round(sx, 3), round(sy, 3)))

        rooms = []
        for r in f.rooms:
            rx, ry = _tx(r.cx, r.cy)
            if r.room_type not in {"porch", "terrace"}:
                rx = max(cx0 + 1.15, min(cx1 - 1.15, rx))
                ry = max(cy0 + 1.15, min(cy1 - 1.15, ry))
            if r.room_type in {"living", "dining"} and stairs:
                for sx, sy in stairs:
                    if abs(rx - sx) < 1.8 and abs(ry - sy) < 2.35:
                        ry = max(cy0 + 1.35, min(ry, sy - 2.35))
            rooms.append(RoomSpec(room_type=r.room_type, label=r.label, x=round(rx, 3), y=round(ry, 3)))

        # Extract ONLY true wall-connected double-line interior walls (no sofa/table/counter walls!)
        transformed_lines = [(_tx(a[0], a[1]), _tx(b[0], b[1])) for a, b in f.wall_lines]
        int_walls = _extract_clean_interior_wall_pairs(
            transformed_lines,
            covered_bbox=covered_bbox,
            outer_bbox=(hx0, hy0, hx1, hy1),
            stair_pts=stairs,
            room_pts=[(r.room_type, r.x, r.y) for r in rooms],
        )

        # Snap exterior openings strictly onto front/back facades or real interior walls (never blank side walls!)
        wall_line_objs = [
            LineString([(cx0, cy0), (cx1, cy0)]),
            LineString([(cx0, cy1), (cx1, cy1)]),
        ] + [LineString([(x1, y1), (x2, y2)]) for x1, y1, x2, y2 in int_walls]

        ops: list[OpeningSpec] = []
        for o in f.openings:
            ox, oy = _tx(o.cx, o.cy)
            if abs(oy - cy0) < 0.85:
                ox, oy, ori = ox, cy0, "h"
            elif abs(oy - cy1) < 0.85:
                ox, oy, ori = ox, cy1, "h"
            else:
                # Snap to nearest actual interior wall segment within 0.45m; drop floating doors
                p_o = Point(ox, oy)
                best_l = min(wall_line_objs, key=lambda l: l.distance(p_o), default=None)
                if best_l is None or best_l.distance(p_o) > 0.45:
                    continue
                proj = best_l.interpolate(best_l.project(p_o))
                ox, oy = float(proj.x), float(proj.y)
                b = best_l.bounds
                ori = "h" if (b[2] - b[0]) >= (b[3] - b[1]) else "v"
            # Clamp along wall so opening & swung door leaf never poke through side corners
            if ori == "h":
                ox = max(cx0 + 1.05, min(cx1 - 1.05, ox))
            else:
                oy = max(cy0 + 1.05, min(cy1 - 1.05, oy))
            if not any(math.hypot(ox - u.x, oy - u.y) < 0.95 for u in ops):
                ops.append(OpeningSpec(kind=o.kind, x=round(ox, 3), y=round(oy, 3), orientation=ori, width=o.width))

        # Ensure back facade & front facade always have balanced windows/doors if CAD text labels were sparse
        if not any(abs(o.y - cy1) < 0.3 and o.kind == "window" for o in ops):
            ops.append(OpeningSpec(kind="window", x=round(cx0 + house_w * 0.28, 3), y=cy1, orientation="h", width=1.4))
            ops.append(OpeningSpec(kind="window", x=round(cx0 + house_w * 0.72, 3), y=cy1, orientation="h", width=1.4))
        if not any(abs(o.y - cy0) < 0.3 and o.kind == "door" for o in ops):
            ops.append(OpeningSpec(kind="door", x=round(cx0 + house_w * 0.25, 3), y=cy0, orientation="h", width=1.05))
            ops.append(OpeningSpec(kind="door", x=round(cx0 + house_w * 0.75, 3), y=cy0, orientation="h", width=1.05))
        if idx == 0 and not any(abs(o.y - cy0) < 0.3 and o.kind == "window" for o in ops):
            ops.append(OpeningSpec(kind="window", x=round(cx0 + house_w * 0.42, 3), y=cy0, orientation="h", width=1.35))
            ops.append(OpeningSpec(kind="window", x=round(cx0 + house_w * 0.58, 3), y=cy0, orientation="h", width=1.35))

        # Clamp rooms list (already populated above)

        # Ensure rooms list and stairs are populated (and deduplicated) before building FloorSpec
        specs.append(
            FloorSpec(
                floor_index=idx,
                name=f.name,
                bbox=(hx0, hy0, hx1, hy1),
                covered_bbox=covered_bbox,
                terrace_bbox=terrace_bbox,
                porch_bbox=porch_bbox,
                interior_walls=int_walls,
                openings=ops,
                stairs=stairs,
                rooms=rooms,
            )
        )

    return PhotorealHouseSpec(width=house_w, depth=house_d, floors=specs)


def build_photoreal_house(spec: PhotorealHouseSpec):
    """Compile PhotorealHouseSpec into a multi-part watertight trimesh ReconstructedScene."""
    from dxf_to_3d.reconstructor import ReconstructedScene

    buckets: dict[str, list[trimesh.Trimesh]] = defaultdict(list)
    wt = spec.wall_thickness
    wh = spec.wall_height
    sh = spec.slab_thickness
    ph = spec.plinth_height

    hx0, hy0, hx1, hy1 = -spec.width * 0.5, -spec.depth * 0.5, spec.width * 0.5, spec.depth * 0.5

    # 1. Foundation Plinth & Exterior Landscaping (matching My_House_Photoreal.blend)
    buckets["ground_lawn"].append(_box(spec.width + 4.4, spec.depth + 4.8, 0.08, 0.0, 0.2, -0.08))
    buckets["stone_sill"].append(_box(spec.width + 0.30, spec.depth + 0.30, 0.15, 0.0, 0.0, -0.05))
    buckets["columns"].append(_box(spec.width, spec.depth, ph, 0.0, 0.0, 0.0))

    # Front steps, twin paved walkways, raised planter bed with shrubs & path bollards
    buckets["stone_sill"].append(_box(spec.width - 0.5, 0.60, 0.28, 0.0, hy0 - 0.30, 0.0))
    for sx in (-spec.width * 0.26, spec.width * 0.26):
        buckets["floor_slab"].append(_box(1.9, 2.5, 0.04, sx, hy0 - 1.85, 0.0))
        for by in (hy0 - 0.95, hy0 - 2.3):
            buckets["railing_metal"].append(_cyl(0.05, 0.58, sx - 1.05, by, 0.0))
            buckets["fabric_accent"].append(_cyl(0.055, 0.08, sx - 1.05, by, 0.58))
    # Central planter box + 3 greenery shrubs
    buckets["door_wood"].append(_box(2.8, 1.4, 0.20, 0.0, hy0 - 1.65, 0.0))
    for px in (-0.85, 0.0, 0.85):
        buckets["ground_lawn"].append(_cyl(0.32, 0.45, px, hy0 - 1.65, 0.20))

    # 2. Construct Each Story Cleanly (360-degree solid exterior walls, slab bands, cutouts, furniture)
    for f in spec.floors:
        idx = f.floor_index
        z_base = ph + idx * (wh + sh)
        z_top = z_base + wh
        pfx = f"floor_{idx}_" if idx > 0 else ""

        cx0, cy0, cx1, cy1 = f.covered_bbox
        cw, cd = cx1 - cx0, cy1 - cy0
        ccx, ccy = 0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1)

        # Floor slab + raised finish tile + sleek dark architectural fascia band around perimeter
        buckets[f"{pfx}floor_slab"].append(_box(spec.width, spec.depth, sh + 0.02, 0.0, 0.0, z_base - sh))
        band_ring = box(hx0 - 0.02, hy0 - 0.02, hx1 + 0.02, hy1 + 0.02).difference(box(hx0 + 0.04, hy0 + 0.04, hx1 - 0.04, hy1 - 0.04))
        buckets[f"{pfx}railing_metal"].extend(_extrude_poly(band_ring, z_base - sh, z_base))

        # Ground Floor Front Porch (columns, fascia beam, low parapet walls)
        if f.porch_bbox:
            px0, py0, px1, py1 = f.porch_bbox
            pw, pd = px1 - px0, py1 - py0
            # Left, center, and right porch columns
            for col_x in (px0 + wt * 0.5, 0.0, px1 - wt * 0.5):
                buckets["columns"].append(_box(wt, wt, wh, col_x, py0 + wt * 0.5, z_base))
            # Top porch beam + low side/divider parapet walls
            buckets["columns"].append(_box(pw, wt, 0.35, 0.5 * (px0 + px1), py0 + wt * 0.5, z_top - 0.35))
            buckets["walls"].append(_box(wt, pd, 0.95, px0 + wt * 0.5, 0.5 * (py0 + py1), z_base))
            buckets["walls"].append(_box(wt, pd, 0.95, px1 - wt * 0.5, 0.5 * (py0 + py1), z_base))
            buckets["columns"].append(_box(wt, pd * 0.85, 1.05, 0.0, py0 + pd * 0.45, z_base))

        # Covered Story Perimeter Walls + Interior Partition Walls (as 2D Shapely footprint with true cutouts!)
        outer_ring = box(cx0, cy0, cx1, cy1).difference(box(cx0 + wt, cy0 + wt, cx1 - wt, cy1 - wt))
        int_geoms = []
        for wx1, wy1, wx2, wy2 in f.interior_walls:
            int_geoms.append(box(min(wx1, wx2) - wt * 0.35, min(wy1, wy2) - wt * 0.35, max(wx1, wx2) + wt * 0.35, max(wy1, wy2) + wt * 0.35))
        wall_2d = unary_union([outer_ring] + int_geoms) if int_geoms else outer_ring

        door_cuts, win_cuts = [], []
        for op in f.openings:
            hw, hd = op.width * 0.5, wt * 1.3
            cbox = box(op.x - hw, op.y - hd, op.x + hw, op.y + hd) if op.orientation == "h" else box(op.x - hd, op.y - hw, op.x + hd, op.y + hw)
            if op.kind == "door":
                door_cuts.append(cbox)
                for k, ms in build_door_assembly(op.x, op.y, z_base, op.orientation, width=op.width, height=2.15, wall_t=wt).items():
                    buckets[f"{pfx}{k}"].extend(ms)
                # Modern door chajja / rain canopy on exterior walls
                if abs(op.y - cy0) < 0.2 or abs(op.y - cy1) < 0.2:
                    dir_y = -0.22 if abs(op.y - cy0) < 0.2 else 0.22
                    buckets[f"{pfx}railing_metal"].append(_box(op.width + 0.25, 0.36, 0.06, op.x, op.y + dir_y, z_base + 2.20))
            else:
                win_cuts.append(cbox)
                # Build sleek 3-pane aluminum + glass window + exterior chajja sunshade
                win_w = op.width
                if op.orientation == "h":
                    buckets[f"{pfx}window_frame"].append(_box(win_w, wt + 0.03, 1.25, op.x, op.y, z_base + 0.90))
                    buckets[f"{pfx}window_glass"].append(_box(win_w - 0.12, wt + 0.06, 1.13, op.x, op.y, z_base + 0.96))
                    dir_y = -0.24 if abs(op.y - cy0) < 0.2 else (0.24 if abs(op.y - cy1) < 0.2 else 0.0)
                    if dir_y != 0.0:
                        buckets[f"{pfx}railing_metal"].append(_box(win_w + 0.28, 0.42, 0.06, op.x, op.y + dir_y, z_base + 2.18))
                else:
                    buckets[f"{pfx}window_frame"].append(_box(wt + 0.03, win_w, 1.25, op.x, op.y, z_base + 0.90))
                    buckets[f"{pfx}window_glass"].append(_box(wt + 0.06, win_w - 0.12, 1.13, op.x, op.y, z_base + 0.96))

        cuts_u = unary_union(door_cuts + win_cuts) if (door_cuts or win_cuts) else None
        solid_w = wall_2d.difference(cuts_u) if cuts_u is not None else wall_2d
        # Keep staircase flights clear of crossing interior walls
        if f.stairs:
            st_clear = unary_union([box(sx - 0.60, sy - 1.25, sx + 0.60, sy + 1.25) for sx, sy in f.stairs])
            solid_w = solid_w.difference(st_clear)
        buckets[f"{pfx}walls"].extend(_extrude_poly(solid_w, z_base, z_top))
        if door_cuts:
            buckets[f"{pfx}walls"].extend(_extrude_poly(wall_2d.intersection(unary_union(door_cuts)), z_base + 2.15, z_top))
        if win_cuts:
            wu = wall_2d.intersection(unary_union(win_cuts))
            buckets[f"{pfx}walls"].extend(_extrude_poly(wu, z_base, z_base + 0.90))
            buckets[f"{pfx}walls"].extend(_extrude_poly(wu, z_base + 2.15, z_top))

        # Modern vertical facade wood slats between front upper doors (matching My_House_Photoreal.blend!)
        if idx > 0:
            for sx_off in (-1.2, -1.0, -0.8, 0.8, 1.0, 1.2):
                buckets[f"{pfx}door_wood"].append(_box(0.06, 0.06, 1.65, ccx + sx_off, cy0 - 0.03, z_base + 0.70))

        # Upper Story Open Front Terrace + Glass & Metal Balustrade Railing
        if f.terrace_bbox:
            tx0, ty0, tx1, ty1 = f.terrace_bbox
            # Side terrace low parapet walls + front glass balustrade
            buckets[f"{pfx}walls"].append(_box(wt, ty1 - ty0, 0.95, tx0 + wt * 0.5, 0.5 * (ty0 + ty1), z_base))
            buckets[f"{pfx}walls"].append(_box(wt, ty1 - ty0, 0.95, tx1 - wt * 0.5, 0.5 * (ty0 + ty1), z_base))
            buckets[f"{pfx}walls"].append(_box(tx1 - tx0, wt, 0.30, 0.5 * (tx0 + tx1), ty0 + wt * 0.5, z_base))
            buckets[f"{pfx}window_glass"].append(_box(tx1 - tx0 - 2 * wt, 0.04, 0.65, 0.5 * (tx0 + tx1), ty0 + wt * 0.5, z_base + 0.30))
            buckets[f"{pfx}railing_metal"].append(_box(tx1 - tx0 - 2 * wt, 0.07, 0.06, 0.5 * (tx0 + tx1), ty0 + wt * 0.5, z_base + 0.95))

        # Keep Hall sofas cleanly clear of stairs (shift living room center away from stairs if within 2.4m)
        for rm in f.rooms:
            if rm.room_type == "living":
                for sx, sy in f.stairs:
                    if abs(rm.x - sx) < 1.8 and abs(rm.y - sy) < 2.4:
                        rm.y = round(sy - 2.4 if rm.y <= sy else sy + 2.4, 3)
                        rm.y = max(cy0 + 1.4, min(cy1 - 1.4, rm.y))

        # 3D Staircases ascending from Ground Floor (compact 2.0m run so walkways stay clear)
        if idx == 0:
            for sx, sy in f.stairs:
                for k, ms in build_staircase(sx, sy, z_base, z_base + wh + sh, length=2.0, width=0.95, rot_deg=90.0).items():
                    buckets[k].extend(ms)

        # Furnish interior rooms cleanly
        placed: list[tuple[float, float]] = []
        for rm in f.rooms:
            if any(math.hypot(rm.x - px, rm.y - py) < 1.5 for px, py in placed):
                continue
            placed.append((rm.x, rm.y))
            rt = rm.room_type
            asset = None
            if rt == "kitchen":
                asset = build_kitchen_set(rm.x, rm.y, z_base)
            elif rt == "bedroom":
                asset = build_bedroom_set(rm.x, rm.y, z_base)
            elif rt in {"living", "dining", "study"}:
                asset = build_living_set(rm.x, rm.y, z_base)
            elif rt in {"bath", "wc"}:
                asset = build_bath_or_wc_set(rm.x, rm.y, z_base, is_bath=(rt == "bath"))
            if asset:
                for k, ms in asset.items():
                    buckets[f"{pfx}{k}"].extend(ms)

    # 3. Clean Modern Flat Roof Slab + Parapet over Top Covered Story (matching My_House_Photoreal.blend!)
    top = spec.floors[-1]
    z_roof = ph + (top.floor_index + 1) * (wh + sh) - sh
    tx0, ty0, tx1, ty1 = top.covered_bbox
    rw, rd = tx1 - tx0, ty1 - ty0
    rcx, rcy = 0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)
    buckets["roof"].append(_box(rw + 0.16, rd + 0.16, 0.18, rcx, rcy, z_roof))
    # Sleek roof parapet ring
    parapet = box(tx0, ty0, tx1, ty1).difference(box(tx0 + wt, ty0 + wt, tx1 - wt, ty1 - wt))
    buckets["roof"].extend(_extrude_poly(parapet, z_roof + 0.18, z_roof + 0.58))

    parts: dict[str, trimesh.Trimesh] = {}
    for name, ms in buckets.items():
        valid = [m for m in ms if m is not None and len(m.faces) > 0]
        if valid:
            parts[name] = valid[0] if len(valid) == 1 else trimesh.util.concatenate(valid)

    return ReconstructedScene(
        parts=parts,
        metadata={
            "mode": "photoreal_home",
            "floors": len(spec.floors),
            "rooms": sum(len(f.rooms) for f in spec.floors),
            "openings": sum(len(f.openings) for f in spec.floors),
            "stairs": sum(len(f.stairs) for f in spec.floors),
            "dimensions_m": [spec.width, spec.depth],
        },
    )
