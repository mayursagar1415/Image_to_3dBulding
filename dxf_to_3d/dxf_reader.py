"""DXF parser and 2D/3D entity normalizer built on ezdxf."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ezdxf
from ezdxf.entities import DXFGraphic


ANNOTATION_LAYER_HINTS = ("TEXT", "DIM", "ANNO", "LABEL", "TITLE", "BORDER", "FRAME", "DEFPOINTS")
DOOR_LAYER_HINTS = ("DOOR",)
WINDOW_LAYER_HINTS = ("WIN", "WINDOW", "GLASS", "GLAZ")
WALL_LAYER_HINTS = ("WALL", "STRUCT", "MASN")


@dataclass
class DxfSceneData:
    """Normalized geometry extracted from a DXF file for 3D reconstruction."""

    source_path: str
    units: str
    bounds_min: tuple[float, float]
    bounds_max: tuple[float, float]
    wall_segments: list[tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=list)
    window_segments: list[tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=list)
    fixture_segments: list[tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=list)
    closed_loops: list[tuple[str, list[tuple[float, float]]]] = field(default_factory=list)
    circles: list[tuple[str, float, float, float]] = field(default_factory=list)  # layer, cx, cy, r
    door_arcs: list[tuple[float, float, float, float, float]] = field(default_factory=list)  # cx, cy, r, a0, a1
    native_3d_faces: list[list[tuple[float, float, float]]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def _insunits_name(doc: ezdxf.document.Drawing) -> str:
    code = int(doc.header.get("$INSUNITS", 0))
    mapping = {0: "unitless", 1: "in", 2: "ft", 4: "mm", 5: "cm", 6: "m"}
    return mapping.get(code, f"code_{code}")


def _sample_arc(cx: float, cy: float, r: float, a0_deg: float, a1_deg: float, steps: int = 16) -> list[tuple[float, float]]:
    if a1_deg < a0_deg:
        a1_deg += 360.0
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        ang = math.radians(a0_deg + (a1_deg - a0_deg) * (i / steps))
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def _is_annotation_layer(layer: str) -> bool:
    u = layer.upper()
    return any(h in u for h in ANNOTATION_LAYER_HINTS)


def _expand_entities(msp: Any) -> list[DXFGraphic]:
    """Flatten INSERT block references recursively while preserving layer info."""
    flat: list[DXFGraphic] = []

    def _walk(entity: DXFGraphic) -> None:
        if entity.dxftype() == "INSERT":
            try:
                for sub in entity.virtual_entities():
                    _walk(sub)
            except Exception:
                pass
        else:
            flat.append(entity)

    for e in msp:
        _walk(e)
    return flat


def _is_sheet_border_polygon(pts: list[tuple[float, float]], min_x: float, min_y: float, max_x: float, max_y: float) -> bool:
    """Detect outer drawing sheet border frames spanning >92% of overall DXF bounds."""
    if len(pts) < 4:
        return False
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    span_x = max_x - min_x
    span_y = max_y - min_y
    if span_x <= 0 or span_y <= 0:
        return False
    pw = max(xs) - min(xs)
    ph = max(ys) - min(ys)
    return (pw / span_x > 0.92) and (ph / span_y > 0.92) and len(pts) <= 6


def read_dxf_for_3d(dxf_path: str | Path, ignore_sheet_border: bool = True) -> DxfSceneData:
    """Parse a DXF file into normalized 2D/3D primitives ready for 3D reconstruction."""
    path = Path(dxf_path)
    if not path.exists():
        raise FileNotFoundError(f"DXF file not found: {path}")

    doc = ezdxf.readfile(str(path))
    msp = doc.modelspace()
    entities = _expand_entities(msp)

    raw_segments: list[tuple[str, tuple[float, float], tuple[float, float], bool]] = []
    raw_loops: list[tuple[str, list[tuple[float, float]]]] = []
    circles: list[tuple[str, float, float, float]] = []
    door_arcs: list[tuple[float, float, float, float, float]] = []
    native_3d_faces: list[list[tuple[float, float, float]]] = []

    all_x: list[float] = []
    all_y: list[float] = []
    entity_counts: dict[str, int] = {}

    for e in entities:
        dt = e.dxftype()
        entity_counts[dt] = entity_counts.get(dt, 0) + 1
        layer = str(getattr(e.dxf, "layer", "0") or "0")

        if dt in {"TEXT", "MTEXT", "DIMENSION", "ATTDEF", "ATTRIB", "LEADER"}:
            continue
        if _is_annotation_layer(layer):
            continue

        if dt == "3DFACE":
            pts = [(float(v.x), float(v.y), float(v.z)) for v in e.wcs_vertices(close=False)]
            native_3d_faces.append(pts)
            for px, py, _ in pts:
                all_x.append(px)
                all_y.append(py)
            continue

        if dt == "MESH":
            verts = [tuple(float(v) for v in p[:3]) for p in e.vertices]
            for face in e.faces:
                face_pts = [verts[int(idx)] for idx in face]
                if len(face_pts) >= 3:
                    native_3d_faces.append(face_pts)
            for px, py, _ in verts:
                all_x.append(px)
                all_y.append(py)
            continue

        if dt == "LINE":
            s, t = e.dxf.start, e.dxf.end
            p1 = (float(s.x), float(s.y))
            p2 = (float(t.x), float(t.y))
            if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) > 1e-5:
                raw_segments.append((layer, p1, p2, False))
                all_x.extend([p1[0], p2[0]])
                all_y.extend([p1[1], p2[1]])

        elif dt in {"LWPOLYLINE", "POLYLINE"}:
            if dt == "LWPOLYLINE":
                pts = [(float(p[0]), float(p[1])) for p in e.get_points("xy")]
                closed = bool(e.closed)
            else:
                pts = [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in e.vertices]
                closed = bool(e.is_closed)

            if len(pts) < 2:
                continue
            for px, py in pts:
                all_x.append(px)
                all_y.append(py)

            is_closed = closed or (len(pts) >= 3 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-3)
            # Treat curves/many-vertex open polylines (e.g. Bezier door swings) separately from straight walls
            is_curved = len(pts) >= 7 and not is_closed
            if is_closed:
                raw_loops.append((layer, pts))
            for i in range(len(pts) - 1):
                raw_segments.append((layer, pts[i], pts[i + 1], is_curved))
            if closed and len(pts) >= 3:
                raw_segments.append((layer, pts[-1], pts[0], is_curved))

        elif dt == "CIRCLE":
            c = e.dxf.center
            r = float(e.dxf.radius)
            if r > 1e-4:
                circles.append((layer, float(c.x), float(c.y), r))
                all_x.extend([float(c.x) - r, float(c.x) + r])
                all_y.extend([float(c.y) - r, float(c.y) + r])

        elif dt == "ARC":
            c = e.dxf.center
            r = float(e.dxf.radius)
            a0 = float(e.dxf.start_angle)
            a1 = float(e.dxf.end_angle)
            span = (a1 - a0) % 360.0
            if 70.0 <= span <= 110.0:
                door_arcs.append((float(c.x), float(c.y), r, a0, a1))
            pts = _sample_arc(float(c.x), float(c.y), r, a0, a1, steps=12)
            for i in range(len(pts) - 1):
                raw_segments.append((layer, pts[i], pts[i + 1], True))
            for px, py in pts:
                all_x.append(px)
                all_y.append(py)

        elif dt == "SPLINE":
            try:
                pts = [(float(p[0]), float(p[1])) for p in e.flattening(0.5)]
                for i in range(len(pts) - 1):
                    raw_segments.append((layer, pts[i], pts[i + 1], True))
                for px, py in pts:
                    all_x.append(px)
                    all_y.append(py)
            except Exception:
                pass

    if not all_x or not all_y:
        min_x = min_y = 0.0
        max_x = max_y = 100.0
    else:
        min_x, max_x = min(all_x), max(all_x)
        min_y, max_y = min(all_y), max(all_y)

    # Filter out giant outer sheet border frames
    closed_loops: list[tuple[str, list[tuple[float, float]]]] = []
    border_segments: set[tuple[tuple[float, float], tuple[float, float]]] = set()
    for layer, pts in raw_loops:
        if ignore_sheet_border and _is_sheet_border_polygon(pts, min_x, min_y, max_x, max_y):
            for i in range(len(pts)):
                p_a = pts[i]
                p_b = pts[(i + 1) % len(pts)]
                border_segments.add((p_a, p_b))
                border_segments.add((p_b, p_a))
            continue
        closed_loops.append((layer, pts))

    # Classify segments into walls, windows, and curved/fixture details
    span = max(max_x - min_x, max_y - min_y, 1.0)
    min_wall_len = span * 0.008  # Tiny segments (< 0.8% of plan) are fixtures/hatch/noise, not main walls

    wall_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    window_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    fixture_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []

    for layer, p1, p2, is_curved in raw_segments:
        if (p1, p2) in border_segments:
            continue
        # Also skip isolated outer border lines sitting right on the extreme sheet edge
        if ignore_sheet_border:
            length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            if length > span * 0.90:
                continue

        u = layer.upper()
        length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if any(h in u for h in WINDOW_LAYER_HINTS):
            window_segments.append((p1, p2))
        elif any(h in u for h in DOOR_LAYER_HINTS) or is_curved:
            fixture_segments.append((p1, p2))
        elif any(h in u for h in WALL_LAYER_HINTS) or length >= min_wall_len:
            wall_segments.append((p1, p2))
        else:
            fixture_segments.append((p1, p2))

    # Recompute content bounds excluding skipped sheet border
    content_pts = [p for seg in (wall_segments + window_segments + fixture_segments) for p in seg]
    if content_pts:
        min_x = min(p[0] for p in content_pts)
        min_y = min(p[1] for p in content_pts)
        max_x = max(p[0] for p in content_pts)
        max_y = max(p[1] for p in content_pts)

    return DxfSceneData(
        source_path=str(path),
        units=_insunits_name(doc),
        bounds_min=(round(min_x, 4), round(min_y, 4)),
        bounds_max=(round(max_x, 4), round(max_y, 4)),
        wall_segments=wall_segments,
        window_segments=window_segments,
        fixture_segments=fixture_segments,
        closed_loops=closed_loops,
        circles=circles,
        door_arcs=door_arcs,
        native_3d_faces=native_3d_faces,
        stats={
            "entity_counts": entity_counts,
            "wall_segments": len(wall_segments),
            "window_segments": len(window_segments),
            "fixture_segments": len(fixture_segments),
            "closed_loops": len(closed_loops),
            "circles": len(circles),
            "door_arcs": len(door_arcs),
            "native_3d_faces": len(native_3d_faces),
        },
    )
