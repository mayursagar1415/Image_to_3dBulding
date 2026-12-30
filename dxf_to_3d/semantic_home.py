"""CAD Semantic Detector: multi-floor clustering, wall/dimension separation, rooms, doors, windows, stairs."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ezdxf
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union


ROOM_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("kitchen", ("KITCHEN", "KIT", "PANTRY")),
    ("bedroom", ("BEDROOM", "BEDRM", "BED", "MASTER", "GUEST")),
    ("living", ("HALL", "LIVING", "LOUNGE", "DRAWING", "FAMILY", "SITTING")),
    ("dining", ("DINING", "DIN")),
    ("bath", ("BATH", "SHOWER", "BATHROOM")),
    ("wc", ("WC", "W.C", "TOILET", "TOI", "LAV", "POWDER", "WASHROOM")),
    ("porch", ("PORCH", "VERANDA", "VERANDAH", "SITOUT")),
    ("foyer", ("FOYER", "PASSAGE", "CORRIDOR", "LOBBY", "ENTRANCE")),
    ("terrace", ("TERRACE", "BALCONY", "BALCON", "DECK", "ROOFTOP")),
    ("study", ("STUDY", "OFFICE", "LIBRARY")),
    ("puja", ("PUJA", "POOJA", "MANDIR")),
]

SIDEBAR_HINTS = (
    "KEY PLAN", "AREA STATEMENT", "RERA", "MLP", "CARPET",
    "SQ.FT", "SQ.M", "SQ.MTS", "SQ.MT", "TYPICAL", "LEGEND",
    "TOWER", "UNIT ", "ELITE",
)
IGNORE_TEXT_HINTS = (
    "PRODUCED BY", "AUTODESK", "AREA =", "GROUND FLOOR PLAN",
    "FIRST FLOOR PLAN", "SECOND FLOOR PLAN", *SIDEBAR_HINTS,
)
DIM_TEXT_RE = re.compile(r"""(\d+(?:\.\d+)?\s*\[|'|"\s*[xX×]|\d+'\s*-)""")
METRIC_WH_RE = re.compile(r"""(\d+\.\d+)\s*[xX×]\s*(\d+\.\d+)""")
FLOOR_TITLE_RE = re.compile(r"(GROUND|FIRST|SECOND|THIRD|1ST|2ND|3RD)\s+FLOOR", re.IGNORECASE)


@dataclass
class CadText:
    text: str
    x: float
    y: float


@dataclass
class RoomZone:
    room_type: str
    label: str
    cx: float
    cy: float
    bounds: tuple[float, float, float, float]  # xmin, ymin, xmax, ymax in floor-local meters


@dataclass
class OpeningFeature:
    kind: str  # "door" | "window"
    cx: float
    cy: float
    orientation: str  # "h" | "v"
    width: float


@dataclass
class StairFeature:
    cx: float
    cy: float
    bounds: tuple[float, float, float, float]  # xmin, ymin, xmax, ymax
    axis: str  # "x" | "y" (direction of ascent)
    direction: int  # +1 or -1


@dataclass
class FloorPlan:
    floor_index: int
    name: str
    origin_raw: tuple[float, float]
    bounds_m: tuple[float, float, float, float]  # xmin, ymin, xmax, ymax in local meters
    wall_lines: list[tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=list)
    wall_poly: Any = None
    floor_poly: Any = None
    terrace_poly: Any = None
    covered_poly: Any = None
    rooms: list[RoomZone] = field(default_factory=list)
    openings: list[OpeningFeature] = field(default_factory=list)
    stairs: list[StairFeature] = field(default_factory=list)
    fixture_lines: list[tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=list)
    has_explicit_wall_polys: bool = False


def _classify_room_text(txt: str) -> str | None:
    u = txt.upper().strip()
    if any(h in u for h in IGNORE_TEXT_HINTS):
        return None
    if DIM_TEXT_RE.search(u) or METRIC_WH_RE.search(u):
        return None
    # Strip trailing digits/punctuation from OCR labels like M.BEDROOM1 or M.TOILET.L
    cleaned = re.sub(r"[0-9]+", " ", u)
    tokens = [t.strip(".,:()-/") for t in re.split(r"[\s/._-]+", cleaned) if t.strip(".,:()-/")]
    for rtype, keys in ROOM_KEYWORDS:
        for k in keys:
            if any(t == k or (len(k) >= 4 and k in t) for t in tokens):
                return rtype
    return None


def _is_dimension_or_watermark_text(txt: str) -> bool:
    u = txt.upper().strip()
    if any(h in u for h in IGNORE_TEXT_HINTS):
        return True
    if DIM_TEXT_RE.search(u):
        return True
    return False


def _expand_dxf(dxf_path: Path) -> tuple[list[tuple[str, tuple[float, float], tuple[float, float], bool]], list[tuple[float, float, float, float, float]], list[CadText], list[list[tuple[float, float]]]]:
    doc = ezdxf.readfile(str(dxf_path))
    msp = doc.modelspace()

    segs: list[tuple[str, tuple[float, float], tuple[float, float], bool]] = []
    arcs: list[tuple[float, float, float, float, float]] = []
    texts: list[CadText] = []
    a_wall_polys: list[list[tuple[float, float]]] = []

    def _walk(e: Any) -> None:
        dt = e.dxftype()
        if dt == "INSERT":
            try:
                for sub in e.virtual_entities():
                    _walk(sub)
            except Exception:
                pass
            return
        layer = str(getattr(e.dxf, "layer", "0") or "0")
        if dt in {"TEXT", "MTEXT"}:
            t = e.dxf.text if dt == "TEXT" else e.text
            ins = e.dxf.insert
            if t and t.strip():
                texts.append(CadText(text=t.strip(), x=float(ins.x), y=float(ins.y)))
            return
        if dt == "LINE":
            s, t = e.dxf.start, e.dxf.end
            p1, p2 = (float(s.x), float(s.y)), (float(t.x), float(t.y))
            if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) > 1e-4:
                segs.append((layer, p1, p2, False))
        elif dt in {"LWPOLYLINE", "POLYLINE"}:
            pts = (
                [(float(p[0]), float(p[1])) for p in e.get_points("xy")]
                if dt == "LWPOLYLINE"
                else [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in e.vertices]
            )
            closed = bool(e.closed if dt == "LWPOLYLINE" else e.is_closed)
            if len(pts) < 2:
                return
            if layer.upper() == "A-WALL" and closed and len(pts) >= 3:
                a_wall_polys.append(pts)
            is_curved = len(pts) >= 7 and not closed
            for i in range(len(pts) - 1):
                segs.append((layer, pts[i], pts[i + 1], is_curved))
            if closed and len(pts) >= 3:
                segs.append((layer, pts[-1], pts[0], is_curved))
        elif dt == "ARC":
            c = e.dxf.center
            r = float(e.dxf.radius)
            a0, a1 = float(e.dxf.start_angle), float(e.dxf.end_angle)
            if 65.0 <= ((a1 - a0) % 360.0) <= 115.0:
                arcs.append((float(c.x), float(c.y), r, a0, a1))

    for e in msp:
        _walk(e)
    return segs, arcs, texts, a_wall_polys


def _paired_wall_envelope(segs: list[tuple[tuple[float, float], tuple[float, float]]]) -> tuple[float, float, float, float] | None:
    """Compute exact outer bounds from paired double-line walls ONLY (excludes single-line dimension bars)."""
    if not segs:
        return None
    xs = [p[0] for a, b in segs for p in (a, b)]
    ys = [p[1] for a, b in segs for p in (a, b)]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    gmin, gmax = span * 0.007, span * 0.017
    min_seg = span * 0.035

    h_ls = sorted([(0.5 * (a[1] + b[1]), min(a[0], b[0]), max(a[0], b[0])) for a, b in segs if abs(a[1] - b[1]) < 1.5 and abs(a[0] - b[0]) > min_seg])
    v_ls = sorted([(0.5 * (a[0] + b[0]), min(a[1], b[1]), max(a[1], b[1])) for a, b in segs if abs(a[0] - b[0]) < 1.5 and abs(a[1] - b[1]) > min_seg])

    def _pair_coords(ls: list[tuple[float, float, float]]) -> tuple[list[float], list[float]]:
        cs, spans = [], []
        used: set[int] = set()
        for i, (c1, a0, a1) in enumerate(ls):
            if i in used:
                continue
            for j in range(i + 1, len(ls)):
                c2, b0, b1 = ls[j]
                g = c2 - c1
                if g > gmax:
                    break
                if g >= gmin:
                    o0, o1 = max(a0, b0), min(a1, b1)
                    if o1 - o0 > min_seg:
                        cs.append(0.5 * (c1 + c2))
                        spans.extend([o0, o1])
                        used.add(j)
                        break
        return cs, spans

    h_cs, h_xs = _pair_coords(h_ls)
    v_cs, v_ys = _pair_coords(v_ls)
    all_x = v_cs + h_xs
    all_y = h_cs + v_ys
    if not all_x or not all_y:
        return None
    return (min(all_x), min(all_y), max(all_x), max(all_y))


def _extract_building_clusters(
    segs: list[tuple[str, tuple[float, float], tuple[float, float], bool]],
    texts: list[CadText],
    a_wall_polys: list[list[tuple[float, float]]] | None = None,
) -> list[tuple[int, str, Polygon, list[tuple[tuple[float, float], tuple[float, float]]], list[tuple[tuple[float, float], tuple[float, float]]]]]:
    """Identify building floor clusters and remove outer sheet frames / detached dimension lines."""
    if not segs:
        return []

    xs = [p[0] for _, a, b, _ in segs for p in (a, b)]
    ys = [p[1] for _, a, b, _ in segs for p in (a, b)]
    all_span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)

    # Filter out giant sheet border lines (>85% of total span) and tiny text/watermark strokes
    dim_pts = [(t.x, t.y) for t in texts if _is_dimension_or_watermark_text(t.text)]
    wall_cands: list[tuple[tuple[float, float], tuple[float, float]]] = []
    fix_cands: list[tuple[tuple[float, float], tuple[float, float]]] = []

    for layer, p1, p2, is_curved in segs:
        length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if length > all_span * 0.85:
            continue
        # Skip segments right next to outer watermark / dimension / title text if isolated
        mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
        if any(math.hypot(mx - tx, my - ty) < all_span * 0.025 for tx, ty in dim_pts):
            # Keep if it's clearly part of interior room geometry? Let connected-component filter decide below,
            # only drop long outer dimension bars (> 8% span) near dim labels
            if length > all_span * 0.08:
                continue
        if is_curved or length < all_span * 0.008:
            fix_cands.append((p1, p2))
        else:
            wall_cands.append((p1, p2))

    if not wall_cands:
        return []

    floor_titles = [
        (t.text.upper(), t.x, t.y)
        for t in texts
        if FLOOR_TITLE_RE.search(t.text)
        and not any(k in t.text.upper() for k in ("AREA", "SQ.FT", "SQ.M", "="))
    ]

    # If explicit floor plan titles exist (e.g. GROUND FLOOR PLAN, FIRST FLOOR PLAN),
    # partition wall/fixture segments by nearest floor title first so separate floors NEVER merge or split!
    if len(floor_titles) >= 2:
        def _floor_slot(title: str) -> tuple[int, str]:
            if "THIRD" in title or "3RD" in title:
                return 3, title
            if "SECOND" in title or "2ND" in title:
                return 2, title
            if "FIRST" in title or "1ST" in title:
                return 1, title
            return 0, title

        by_floor: dict[tuple[int, str], dict[str, list[Any]]] = {}
        for title, tx, ty in floor_titles:
            by_floor.setdefault(_floor_slot(title), {"walls": [], "fixes": []})

        for p1, p2 in wall_cands:
            mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
            nearest = min(floor_titles, key=lambda ft: math.hypot(ft[1] - mx, ft[2] - my))
            by_floor[_floor_slot(nearest[0])]["walls"].append((p1, p2))
        for p1, p2 in fix_cands:
            mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
            nearest = min(floor_titles, key=lambda ft: math.hypot(ft[1] - mx, ft[2] - my))
            by_floor[_floor_slot(nearest[0])]["fixes"].append((p1, p2))

        clusters = []
        buf_r = all_span * 0.006
        for (f_idx, f_name), bucket in sorted(by_floor.items()):
            if not bucket["walls"]:
                continue
            comp = MultiLineString(bucket["walls"]).buffer(buf_r, cap_style=2, join_style=2)
            if isinstance(comp, MultiPolygon) and len(comp.geoms) > 1:
                comp = max(comp.geoms, key=lambda g: g.area)
            # Clip to main building cluster first (drops detached outer dimension bars 20+ pt away!)
            cb0, cb1, cb2, cb3 = comp.bounds
            c_pad = all_span * 0.004
            main_box = box(cb0 - c_pad, cb1 - c_pad, cb2 + c_pad, cb3 + c_pad)
            core_walls = [s for s in bucket["walls"] if main_box.contains(Point(0.5 * (s[0][0] + s[1][0]), 0.5 * (s[0][1] + s[1][1])))]
            env = _paired_wall_envelope(core_walls)
            if env is not None:
                bx0, by0, bx1, by1 = env
                comp = box(bx0, by0, bx1, by1)
            else:
                bx0, by0, bx1, by1 = comp.bounds
            pad = all_span * 0.005
            c_box = box(bx0 - pad, by0 - pad, bx1 + pad, by1 + pad)
            cw = [s for s in core_walls if c_box.contains(Point(0.5 * (s[0][0] + s[1][0]), 0.5 * (s[0][1] + s[1][1])))]
            cf = [s for s in bucket["fixes"] if c_box.contains(Point(0.5 * (s[0][0] + s[1][0]), 0.5 * (s[0][1] + s[1][1])))]
            clusters.append((f_idx, f_name, comp, cw, cf))
        return [(idx, fname, comp, cw, cf) for idx, (_, fname, comp, cw, cf) in enumerate(clusters)]

    # Fallback: spatial clustering when no explicit floor titles exist
    room_texts = [(t.x, t.y) for t in texts if _classify_room_text(t.text) is not None]
    sidebar_pts = [
        (t.x, t.y)
        for t in texts
        if any(h in t.text.upper() for h in ("KEY PLAN", "AREA STATEMENT", "RERA", "MLP"))
    ]

    # When explicit A-WALL polygons exist (from raster architectural extraction), cluster ONLY on A-WALL
    # so thin sidebar tables (Area Statement, Key Plan, page pills) NEVER merge into the building bounds!
    a_wall_shapes = []
    if a_wall_polys:
        for pts in a_wall_polys:
            p = Polygon(pts)
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty and p.area > 0:
                a_wall_shapes.append(p)

    if a_wall_shapes:
        buf_r = all_span * 0.032
        buffered = unary_union([p.buffer(buf_r, cap_style=2, join_style=2) for p in a_wall_shapes])
    else:
        buf_r = all_span * 0.008
        buffered = MultiLineString(wall_cands).buffer(buf_r, cap_style=2, join_style=2)
    comps = list(buffered.geoms) if isinstance(buffered, MultiPolygon) else [buffered]
    comps = [c for c in comps if c.area > 0]
    if not comps:
        return []

    max_area = max(c.area for c in comps)
    building_comps = []
    for c in comps:
        n_rooms_in = sum(1 for rx, ry in room_texts if c.buffer(all_span * 0.02).contains(Point(rx, ry)))
        near_sidebar = any(c.buffer(all_span * 0.04).contains(Point(sx, sy)) for sx, sy in sidebar_pts) and n_rooms_in < 2
        if near_sidebar and c.area < max_area * 0.65:
            continue
        if c.area >= max_area * 0.45 or (n_rooms_in >= 2 and c.area >= max_area * 0.12):
            building_comps.append(c)

    if not building_comps:
        building_comps = [max(comps, key=lambda g: g.area)]

    clusters = []
    for idx, c in enumerate(sorted(building_comps, key=lambda g: (-g.bounds[1], g.bounds[0]))):
        bx0, by0, bx1, by1 = c.bounds
        pad = all_span * 0.012
        c_box = box(bx0 - pad, by0 - pad, bx1 + pad, by1 + pad)
        c_walls = [s for s in wall_cands if c_box.contains(Point(0.5 * (s[0][0] + s[1][0]), 0.5 * (s[0][1] + s[1][1])))]
        c_fixes = [s for s in fix_cands if c_box.contains(Point(0.5 * (s[0][0] + s[1][0]), 0.5 * (s[0][1] + s[1][1])))]
        # Tighten cluster bounds from A-WALL polygons (if present) or wall segments
        matched_walls = [p for p in a_wall_shapes if c_box.intersects(p)] if a_wall_shapes else []
        if matched_walls:
            mb = unary_union(matched_walls).bounds
            tight_box = box(*mb)
        elif c_walls:
            wx = [p[0] for a, b in c_walls for p in (a, b)]
            wy = [p[1] for a, b in c_walls for p in (a, b)]
            tight_box = box(min(wx), min(wy), max(wx), max(wy))
        else:
            tight_box = c
        clusters.append((idx, f"Floor {idx}", tight_box, c_walls, c_fixes))
    return clusters


def _calibrate_scale_to_meters(clusters: list[Any], texts: list[CadText]) -> float:
    """Calibrate raw DXF units -> real architectural meters using CAD dimension labels or room areas."""
    if not clusters:
        return 1.0
    comp = clusters[0][2]
    bx0, by0, bx1, by1 = comp.bounds
    raw_h = max(by1 - by0, 1e-3)
    raw_w = max(bx1 - bx0, 1e-3)

    # 1. Explicit overall bracketed meter dimensions like '15.05 [49'-5"]'
    metric_vals = []
    for t in texts:
        m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*\[", t.text)
        if m:
            metric_vals.append(float(m.group(1)))
    if metric_vals:
        max_m = max(metric_vals)
        max_raw = max(raw_w, raw_h)
        if 4.0 <= max_m <= 60.0:
            return max_m / max_raw

    # 2. Room-by-room 'W X H' metric labels inside the building cluster (e.g. '3.05 X 3.65')
    room_areas_m2 = []
    pad = max(raw_w, raw_h) * 0.05
    c_box = box(bx0 - pad, by0 - pad, bx1 + pad, by1 + pad)
    for t in texts:
        if not c_box.contains(Point(t.x, t.y)):
            continue
        m = METRIC_WH_RE.search(t.text)
        if m:
            w_m, h_m = float(m.group(1)), float(m.group(2))
            if 0.8 <= w_m <= 16.0 and 0.8 <= h_m <= 16.0:
                room_areas_m2.append(w_m * h_m)
    if len(room_areas_m2) >= 2:
        total_m2 = sum(room_areas_m2) * 1.24
        est_area_raw = float(comp.area) * 0.56
        est_scale = math.sqrt(total_m2 / max(est_area_raw, 1.0))
        est_max_m = max(raw_w, raw_h) * est_scale
        if 5.0 <= est_max_m <= 45.0:
            return est_scale

    # 3. Fallback: normalize longest building side to ~13.0m
    return 13.0 / max(raw_w, raw_h)


def analyze_dxf_for_home(dxf_path: str | Path) -> list[FloorPlan]:
    """Parse a DXF floorplan into structured multi-story FloorPlan objects (in meters)."""
    segs, arcs, texts, a_wall_polys = _expand_dxf(Path(dxf_path))
    clusters = _extract_building_clusters(segs, texts, a_wall_polys=a_wall_polys)
    if not clusters:
        return []

    scale = _calibrate_scale_to_meters(clusters, texts)
    # Anchor all floors to Floor 0's lower-left corner so upper floors stack directly on top
    g_bx0, g_by0, g_bx1, g_by1 = clusters[0][2].bounds
    g_w = g_bx1 - g_bx0
    g_h = g_by1 - g_by0

    floors: list[FloorPlan] = []
    wall_thick = 0.20  # 200mm real architectural wall

    for f_idx, f_name, comp, raw_walls, raw_fixes in clusters:
        bx0, by0, bx1, by1 = comp.bounds
        dx_raw = g_bx0 if f_idx == 0 else bx0
        dy_raw = g_by0 if f_idx == 0 else by0
        x_shift_m = 0.0
        y_shift_m = 0.0
        if f_idx > 0:
            fw, fh = (bx1 - bx0) * scale, (by1 - by0) * scale
            gw, gh = g_w * scale, g_h * scale
            x_shift_m = 0.5 * (gw - fw)
            y_shift_m = 0.5 * (gh - fh)
            f0_ups = [(t.x - g_bx0, t.y - g_by0) for t in texts if t.text.upper() == "UP" and g_bx0 - 10 <= t.x <= g_bx1 + 10 and g_by0 - 10 <= t.y <= g_by1 + 10]
            f1_ups = [(t.x - bx0, t.y - by0) for t in texts if t.text.upper() == "UP" and bx0 - 10 <= t.x <= bx1 + 10 and by0 - 10 <= t.y <= by1 + 10]
            if f0_ups and f1_ups:
                avg0_x = sum(p[0] for p in f0_ups) / len(f0_ups)
                avg0_y = sum(p[1] for p in f0_ups) / len(f0_ups)
                avg1_x = sum(p[0] for p in f1_ups) / len(f1_ups)
                avg1_y = sum(p[1] for p in f1_ups) / len(f1_ups)
                x_shift_m = (avg0_x - avg1_x) * scale
                y_shift_m = (avg0_y - avg1_y) * scale

        def _to_m(pt: tuple[float, float]) -> tuple[float, float]:
            return (
                (pt[0] - dx_raw) * scale + x_shift_m - 0.5 * (g_w * scale),
                (pt[1] - dy_raw) * scale + y_shift_m - 0.5 * (g_h * scale),
            )

        w_lines_m = [(_to_m(a), _to_m(b)) for a, b in raw_walls]
        f_lines_m = [(_to_m(a), _to_m(b)) for a, b in raw_fixes]

        # Build wall_poly & floor_poly from explicit A-WALL polygons if present (raster plans),
        # otherwise fall back to line buffering (CAD/vector DXFs).
        cluster_poly_m = None
        wpolys_m: list[Polygon] = []
        if a_wall_polys:
            c_raw_box = box(bx0 - 15.0, by0 - 15.0, bx1 + 15.0, by1 + 15.0)
            for pts in a_wall_polys:
                if not any(c_raw_box.contains(Point(p)) for p in pts):
                    continue
                pm = Polygon([_to_m(p) for p in pts])
                if not pm.is_valid:
                    pm = pm.buffer(0)
                if not pm.is_empty and pm.area > 0.05:
                    wpolys_m.append(pm)

        has_explicit = len(wpolys_m) >= 3
        if has_explicit:
            wall_poly = unary_union(wpolys_m).simplify(0.03, preserve_topology=True)
            # Bridge door & window/bay gaps cleanly (~1.45m -> up to 2.9m wide) without filling large exterior L-notches
            bridged = wall_poly.buffer(1.45, join_style=2).buffer(-1.45, join_style=2)
            if isinstance(bridged, Polygon):
                floor_poly = Polygon(bridged.exterior)
            elif isinstance(bridged, MultiPolygon):
                kept = [Polygon(g.exterior) for g in bridged.geoms if g.area > 1.0]
                floor_poly = unary_union(kept) if kept else bridged
            else:
                floor_poly = bridged
            # Tighten floor_poly bounds from real wall_poly
            wbx0, wby0, wbx1, wby1 = wall_poly.bounds
            cluster_poly_m = (wbx0, wby0, wbx1, wby1)
        else:
            wall_poly = MultiLineString(w_lines_m).buffer(wall_thick * 0.5, cap_style=2, join_style=2).simplify(0.01)
            slab_raw = wall_poly.buffer(0.35, join_style=2).buffer(-0.20, join_style=2)
            if isinstance(slab_raw, Polygon):
                floor_poly = Polygon(slab_raw.exterior)
            elif isinstance(slab_raw, MultiPolygon):
                floor_poly = unary_union([Polygon(g.exterior) for g in slab_raw.geoms if g.area > 0.5])
            else:
                floor_poly = slab_raw

        # Collect texts belonging to this floor cluster
        pad = 25.0
        f_texts = [
            CadText(text=t.text, x=_to_m((t.x, t.y))[0], y=_to_m((t.x, t.y))[1])
            for t in texts
            if (bx0 - pad <= t.x <= bx1 + pad and by0 - pad <= t.y <= by1 + pad)
        ]

        if has_explicit and floor_poly is not None and not floor_poly.is_empty:
            f_rect_poly = floor_poly
        elif w_lines_m:
            f_rect_poly = box(
                min(p[0] for s in w_lines_m for p in s),
                min(p[1] for s in w_lines_m for p in s),
                max(p[0] for s in w_lines_m for p in s),
                max(p[1] for s in w_lines_m for p in s),
            )
        else:
            f_rect_poly = floor_poly

        # Extract rooms via text labels (keep only rooms inside building footprint)
        rooms: list[RoomZone] = []
        terrace_polys: list[Polygon] = []
        for t in f_texts:
            rtype = _classify_room_text(t.text)
            if not rtype:
                continue
            if not f_rect_poly.buffer(1.4).contains(Point(t.x, t.y)):
                continue
            pt_in = Point(t.x, t.y)
            if not floor_poly.contains(pt_in) and rtype not in {"porch", "terrace"}:
                inner = floor_poly.buffer(-0.55)
                if not inner.is_empty:
                    from shapely.ops import nearest_points
                    _, p_near = nearest_points(pt_in, inner)
                    rx, ry = float(p_near.x), float(p_near.y)
                else:
                    rx, ry = t.x, t.y
            else:
                rx, ry = t.x, t.y

            if rtype in {"wc"}:
                rw, rd = 1.2, 1.2
            elif rtype in {"bath"}:
                rw, rd = 1.8, 1.3
            elif rtype in {"porch", "terrace"}:
                rw, rd = 2.8, 1.3
            else:
                rw, rd = 2.8, 2.6
            rbox = (rx - rw * 0.5, ry - rd * 0.5, rx + rw * 0.5, ry + rd * 0.5)
            rooms.append(RoomZone(room_type=rtype, label=t.text, cx=rx, cy=ry, bounds=rbox))
            if rtype == "terrace":
                terrace_polys.append(box(rx - 1.55, ry - 0.75, rx + 1.55, ry + 0.75))

        # Openings: detect D / D1 / D2 (doors) and W / V (windows) snapped strictly onto real walls
        openings: list[OpeningFeature] = []
        for t in f_texts:
            u = t.text.upper().strip()
            if u in {"D", "D1", "D2", "D3", "MD"}:
                kind, width = "door", (1.00 if u in {"D", "MD"} else 0.82)
            elif u in {"W", "W1", "W2", "W3", "V"}:
                kind, width = "window", (0.72 if u == "V" else 1.25)
            else:
                continue
            best_d = 1e9
            best_ori = "h"
            best_pt = (t.x, t.y)
            p_t = Point(t.x, t.y)
            for a, b in w_lines_m:
                ls = LineString([a, b])
                if ls.length < 0.75:
                    continue
                d = ls.distance(p_t)
                if d < best_d and d < 0.9:
                    best_d = d
                    proj = ls.interpolate(ls.project(p_t))
                    best_pt = (float(proj.x), float(proj.y))
                    best_ori = "h" if abs(b[0] - a[0]) >= abs(b[1] - a[1]) else "v"
            if best_d < 0.9 and floor_poly.buffer(0.25).contains(Point(best_pt)):
                if not any(math.hypot(best_pt[0] - o.cx, best_pt[1] - o.cy) < 0.75 for o in openings):
                    openings.append(OpeningFeature(kind=kind, cx=best_pt[0], cy=best_pt[1], orientation=best_ori, width=width))

        # For raster/architectural plans, infer perimeter windows/doors + ensure every room has an interior door!
        if (has_explicit or len(rooms) >= 2) and floor_poly is not None and not floor_poly.is_empty:
            if has_explicit:
                gap_geom = floor_poly.boundary.difference(wall_poly.buffer(0.26))
                gap_lines = []
                if gap_geom.geom_type == "LineString":
                    gap_lines = [gap_geom]
                elif hasattr(gap_geom, "geoms"):
                    gap_lines = [g for g in gap_geom.geoms if g.geom_type == "LineString"]
                foyer_pts = [Point(r.cx, r.cy) for r in rooms if r.room_type in {"porch"} or ("FOYER" in r.label.upper())]
                terrace_pts = [Point(r.cx, r.cy) for r in rooms if r.room_type == "terrace"]
                for gl in gap_lines:
                    coords = list(gl.coords)
                    if len(coords) < 2:
                        continue
                    p0, p1 = coords[0], coords[-1]
                    glen = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                    if not (0.60 <= glen <= 2.40):
                        continue
                    mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
                    mp = Point(mx, my)
                    ori = "h" if abs(p1[0] - p0[0]) >= abs(p1[1] - p0[1]) else "v"
                    is_door = any(mp.distance(fp) < 1.9 for fp in foyer_pts) or any(mp.distance(tp) < 1.9 for tp in terrace_pts)
                    kind = "door" if is_door else "window"
                    if not any(math.hypot(mx - o.cx, my - o.cy) < 0.90 for o in openings):
                        openings.append(OpeningFeature(kind=kind, cx=mx, cy=my, orientation=ori, width=round(min(max(glen, 0.95), 1.45), 2)))

            # Add an explicit Dining Area zone when a combined 'LIVING/DINING' room has open dining space toward Kitchen
            living_dining = [r for r in rooms if r.room_type == "living" and "DINING" in r.label.upper()]
            kitchens = [r for r in rooms if r.room_type == "kitchen"]
            if living_dining and kitchens and not any(r.room_type == "dining" for r in rooms):
                liv = living_dining[0]
                kit = min(kitchens, key=lambda r: math.hypot(r.cx - liv.cx, r.cy - liv.cy))
                dx_d = liv.cx - 0.15
                dy_d = 0.50 * (liv.cy + kit.cy)
                dp = Point(dx_d, dy_d)
                # Ensure dp is inside floor_poly (or nudge inside if touching balcony/kitchen gap)
                if not floor_poly.buffer(-0.35).contains(dp):
                    from shapely.ops import nearest_points as _np_d
                    inner_d = floor_poly.buffer(-0.45)
                    if not inner_d.is_empty:
                        _, dp = _np_d(dp, inner_d)
                if floor_poly.contains(dp) and not any(math.hypot(dp.x - r.cx, dp.y - r.cy) < 1.0 for r in rooms):
                    rooms.append(
                        RoomZone(
                            room_type="dining",
                            label="DINING TABLE",
                            cx=float(dp.x),
                            cy=float(dp.y),
                            bounds=(dp.x - 1.0, dp.y - 0.9, dp.x + 1.0, dp.y + 0.9),
                        )
                    )

            # Find real interior doorway gaps between facing wall ends (0.55..1.35m) inside the apartment
            interior_gaps: list[tuple[float, float, str, float]] = []
            if wpolys_m:
                wall_rects = []
                for wp in wpolys_m:
                    for g in (list(wp.geoms) if hasattr(wp, "geoms") else [wp]):
                        bx0, by0, bx1, by1 = g.bounds
                        if max(bx1 - bx0, by1 - by0) >= 0.45:
                            wall_rects.append((bx0, by0, bx1, by1))
                for i in range(len(wall_rects)):
                    ax0, ay0, ax1, ay1 = wall_rects[i]
                    for j in range(i + 1, len(wall_rects)):
                        bx0, by0, bx1, by1 = wall_rects[j]
                        # Horizontal collinear facing gap
                        ov_y = min(ay1, by1) - max(ay0, by0)
                        gap_x = max(bx0 - ax1, ax0 - bx1)
                        if ov_y >= 0.12 and 0.55 <= gap_x <= 1.35:
                            gx = 0.5 * (ax1 + bx0) if bx0 > ax1 else 0.5 * (bx1 + ax0)
                            gy = 0.5 * (max(ay0, by0) + min(ay1, by1))
                            if floor_poly.buffer(-0.28).contains(Point(gx, gy)):
                                interior_gaps.append((gx, gy, "h", round(gap_x, 2)))
                        # Vertical collinear facing gap
                        ov_x = min(ax1, bx1) - max(ax0, bx0)
                        gap_y = max(by0 - ay1, ay0 - by1)
                        if ov_x >= 0.12 and 0.55 <= gap_y <= 1.35:
                            gx = 0.5 * (max(ax0, bx0) + min(ax1, bx1))
                            gy = 0.5 * (ay1 + by0) if by0 > ay1 else 0.5 * (by1 + ay0)
                            if floor_poly.buffer(-0.28).contains(Point(gx, gy)):
                                interior_gaps.append((gx, gy, "v", round(gap_y, 2)))

            # Place doors inside real interior wall gaps first, then ensure doorway cutouts for separated rooms
            for gx, gy, gori, gw in interior_gaps:
                if not any(math.hypot(gx - o.cx, gy - o.cy) < 0.85 for o in openings):
                    openings.append(OpeningFeature(kind="door", cx=round(gx, 3), cy=round(gy, 3), orientation=gori, width=round(min(max(gw, 0.78), 1.05), 2)))

            hubs = [r for r in rooms if r.room_type in {"foyer", "living", "dining", "porch"}]
            if hubs and wall_poly is not None and not wall_poly.is_empty:
                from shapely.ops import nearest_points as _np
                for rm in rooms:
                    if rm.room_type in {"porch", "dining"}:
                        continue
                    cand_hubs = [h for h in hubs if h is not rm]
                    if not cand_hubs:
                        continue
                    hub = min(cand_hubs, key=lambda h: math.hypot(rm.cx - h.cx, rm.cy - h.cy))
                    seg = LineString([(rm.cx, rm.cy), (hub.cx, hub.cy)])
                    # Skip carving a duplicate door if an interior door already sits along this room-to-hub route
                    if any(o.kind == "door" and seg.distance(Point(o.cx, o.cy)) < 0.95 for o in openings):
                        continue
                    inter = seg.intersection(wall_poly)
                    if not inter.is_empty:
                        segs_hit = list(inter.geoms) if hasattr(inter, "geoms") else [inter]
                        valid_hits = [g for g in segs_hit if 0.08 <= g.length <= 0.75]
                        for g_hit in valid_hits:
                            ipt = g_hit.centroid
                            ox, oy = float(ipt.x), float(ipt.y)
                            if not any(math.hypot(ox - o.cx, oy - o.cy) < 0.95 for o in openings):
                                patch = wall_poly.intersection(Point(ox, oy).buffer(0.55))
                                pb = patch.bounds if not patch.is_empty else (ox - 0.3, oy - 0.1, ox + 0.3, oy + 0.1)
                                ori = "h" if (pb[2] - pb[0]) >= (pb[3] - pb[1]) else "v"
                                d_w = 0.82 if rm.room_type in {"wc", "bath"} else 0.98
                                openings.append(OpeningFeature(kind="door", cx=ox, cy=oy, orientation=ori, width=d_w))

                # Ensure Main Entrance Door ONLY on actual FOYER/ENTRANCE/PORCH outer boundary (never PASSAGE)
                entry_rooms = [
                    r for r in rooms
                    if r.room_type == "porch" or any(k in r.label.upper() for k in ("FOYER", "ENTRANCE", "ENTRY"))
                ]
                for foy in entry_rooms:
                    if any(o.kind == "door" and math.hypot(o.cx - foy.cx, o.cy - foy.cy) < 2.8 and floor_poly.boundary.distance(Point(o.cx, o.cy)) < 0.55 for o in openings):
                        continue
                    cand_pts = []
                    for dx_r, dy_r, ori_r in ((0.0, 1.0, "h"), (0.0, -1.0, "h"), (1.0, 0.0, "v"), (-1.0, 0.0, "v")):
                        ray = LineString([(foy.cx, foy.cy), (foy.cx + dx_r * 4.0, foy.cy + dy_r * 4.0)])
                        hit_b = ray.intersection(floor_poly.boundary)
                        if hit_b.is_empty:
                            continue
                        bpt = hit_b.geoms[0] if hasattr(hit_b, "geoms") else hit_b
                        if not isinstance(bpt, Point):
                            bpt = bpt.centroid
                        d_b = math.hypot(bpt.x - foy.cx, bpt.y - foy.cy)
                        if d_b > 2.8:
                            continue
                        seg_to_b = LineString([(foy.cx, foy.cy), (bpt.x, bpt.y)])
                        walls_in_way = float(seg_to_b.intersection(wall_poly).length)
                        gap_bonus = -1.6 if wall_poly.buffer(0.22).distance(bpt) > 0.05 else 0.0
                        cand_pts.append((walls_in_way * 3.0 + d_b + gap_bonus, bpt.x, bpt.y, ori_r))
                    if cand_pts:
                        _, bx, by, ori = min(cand_pts, key=lambda x: x[0])
                        openings.append(OpeningFeature(kind="door", cx=round(bx, 3), cy=round(by, 3), orientation=ori, width=1.10))

                # Ensure exterior windows for perimeter bedrooms, kitchens, living & toilets
                for rm in rooms:
                    if rm.room_type not in {"bedroom", "kitchen", "living", "wc", "bath"}:
                        continue
                    _, bp = _np(Point(rm.cx, rm.cy), floor_poly.boundary)
                    wx, wy = float(bp.x), float(bp.y)
                    if math.hypot(wx - rm.cx, wy - rm.cy) > 2.45:
                        continue
                    if any(math.hypot(wx - o.cx, wy - o.cy) < 1.15 for o in openings):
                        continue
                    patch = wall_poly.intersection(Point(wx, wy).buffer(0.55))
                    pb = patch.bounds if not patch.is_empty else (wx - 0.3, wy - 0.1, wx + 0.3, wy + 0.1)
                    ori = "h" if (pb[2] - pb[0]) >= (pb[3] - pb[1]) else "v"
                    w_w = 0.68 if rm.room_type in {"wc", "bath"} else 1.32
                    openings.append(OpeningFeature(kind="window", cx=wx, cy=wy, orientation=ori, width=w_w))

        # Stairs: detect UP / DN text labels
        stairs: list[StairFeature] = []
        for t in f_texts:
            u = t.text.upper().strip(".")
            if u in {"UP", "DN", "DOWN", "STAIR"}:
                stairs.append(
                    StairFeature(
                        cx=t.x,
                        cy=t.y,
                        bounds=(t.x - 1.3, t.y - 0.55, t.x + 1.3, t.y + 0.55),
                        axis="x",
                        direction=1 if u == "UP" else -1,
                    )
                )

        uniq_stairs: list[StairFeature] = []
        for st in stairs:
            if not any(math.hypot(st.cx - u.cx, st.cy - u.cy) < 1.2 for u in uniq_stairs):
                uniq_stairs.append(st)

        if cluster_poly_m is not None:
            fb = cluster_poly_m
        else:
            w_m = (bx1 - bx0) * scale
            d_m = (by1 - by0) * scale
            fb = (
                x_shift_m - 0.5 * (g_w * scale),
                y_shift_m - 0.5 * (g_h * scale),
                w_m + x_shift_m - 0.5 * (g_w * scale),
                d_m + y_shift_m - 0.5 * (g_h * scale),
            )
        terrace_poly = unary_union(terrace_polys).intersection(floor_poly) if terrace_polys else None
        covered_poly = floor_poly.difference(terrace_poly) if (terrace_poly is not None and not terrace_poly.is_empty) else floor_poly
        if covered_poly is not None and not covered_poly.is_empty and wall_poly is not None:
            # Keep perimeter walls around covered rooms intact
            covered_poly = covered_poly.union(wall_poly.intersection(covered_poly.buffer(0.25)))

        floors.append(
            FloorPlan(
                floor_index=f_idx,
                name=f_name,
                origin_raw=(dx_raw, dy_raw),
                bounds_m=(float(fb[0]), float(fb[1]), float(fb[2]), float(fb[3])),
                wall_lines=w_lines_m,
                wall_poly=wall_poly,
                floor_poly=floor_poly,
                terrace_poly=terrace_poly,
                covered_poly=covered_poly,
                rooms=rooms,
                openings=openings,
                stairs=uniq_stairs,
                fixture_lines=f_lines_m,
                has_explicit_wall_polys=has_explicit,
            )
        )

    return floors
