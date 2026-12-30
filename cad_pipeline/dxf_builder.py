"""Precision DXF compiler and reader built on ezdxf."""

from __future__ import annotations

import math
from pathlib import Path

import ezdxf
from ezdxf.enums import TextEntityAlignment

from cad_pipeline.schema import STANDARD_LAYERS, CadDocument, CadEntity


def snap_endpoints(doc: CadDocument, tolerance: float = 2.0) -> int:
    """Snap nearby line/polyline endpoints within tolerance to eliminate micro-gaps."""
    anchors: list[list[float]] = []

    def _snap_pt(x: float, y: float) -> tuple[float, float]:
        for ax, ay in anchors:
            if math.hypot(x - ax, y - ay) <= tolerance:
                return ax, ay
        anchors.append([x, y])
        return x, y

    snapped = 0
    for ent in doc.entities:
        if ent.layer == "A-WALL" and ent.closed:
            continue
        if ent.type == "line" and None not in (ent.x1, ent.y1, ent.x2, ent.y2):
            nx1, ny1 = _snap_pt(ent.x1, ent.y1)
            nx2, ny2 = _snap_pt(ent.x2, ent.y2)
            if (nx1, ny1, nx2, ny2) != (ent.x1, ent.y1, ent.x2, ent.y2):
                snapped += 1
            ent.x1, ent.y1, ent.x2, ent.y2 = nx1, ny1, nx2, ny2
        elif ent.type == "polyline" and ent.points:
            new_pts: list[list[float]] = []
            for px, py in ent.points:
                nx, ny = _snap_pt(px, py)
                if (nx, ny) != (px, py):
                    snapped += 1
                new_pts.append([nx, ny])
            ent.points = new_pts
    return snapped


def build_dxf_from_ir(
    cad_doc: CadDocument,
    output_path: str | Path,
    snap_tolerance: float = 1.5,
) -> Path:
    """Compile CadDocument IR into an audited R2010 DXF file."""
    if snap_tolerance > 0:
        snap_endpoints(cad_doc, tolerance=snap_tolerance)

    dxf = ezdxf.new("R2010", setup=True)
    msp = dxf.modelspace()

    # Ensure standard CAD layers exist
    for layer_name, color in STANDARD_LAYERS.items():
        if layer_name not in dxf.layers:
            dxf.layers.add(layer_name, color=color)

    for ent in cad_doc.entities:
        layer = ent.layer or "A-GEOM"
        if layer not in dxf.layers:
            dxf.layers.add(layer, color=7)

        if ent.type == "line" and None not in (ent.x1, ent.y1, ent.x2, ent.y2):
            msp.add_line((ent.x1, ent.y1), (ent.x2, ent.y2), dxfattribs={"layer": layer})
        elif ent.type == "polyline" and ent.points and len(ent.points) >= 2:
            pts = [(p[0], p[1]) for p in ent.points]
            msp.add_lwpolyline(pts, close=bool(ent.closed), dxfattribs={"layer": layer})
        elif ent.type == "circle" and None not in (ent.cx, ent.cy, ent.r) and ent.r > 0:
            msp.add_circle((ent.cx, ent.cy), radius=ent.r, dxfattribs={"layer": layer})
        elif (
            ent.type == "arc"
            and None not in (ent.cx, ent.cy, ent.r, ent.start_angle, ent.end_angle)
            and ent.r > 0
        ):
            msp.add_arc(
                (ent.cx, ent.cy),
                radius=ent.r,
                start_angle=ent.start_angle,
                end_angle=ent.end_angle,
                dxfattribs={"layer": layer},
            )
        elif ent.type == "text" and ent.text and ent.x is not None and ent.y is not None:
            h = ent.height if ent.height and ent.height > 0 else 8.0
            msp.add_text(
                ent.text,
                height=h,
                dxfattribs={"layer": layer},
            ).set_placement((ent.x, ent.y), align=TextEntityAlignment.LEFT)

    auditor = dxf.audit()
    if auditor.has_errors:
        raise ValueError(f"DXF audit failed with {len(auditor.errors)} errors")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dxf.saveas(str(out))
    return out


def load_dxf_to_ir(dxf_path: str | Path) -> CadDocument:
    """Load an existing .dxf file back into CadDocument IR for diffing or chat-fixing."""
    path = Path(dxf_path)
    dxf = ezdxf.readfile(str(path))
    msp = dxf.modelspace()

    entities: list[CadEntity] = []
    max_x, max_y = 100.0, 100.0

    for e in msp:
        dxftype = e.dxftype()
        layer = e.dxf.layer
        if dxftype == "LINE":
            s, t = e.dxf.start, e.dxf.end
            entities.append(
                CadEntity(
                    type="line",
                    layer=layer,
                    x1=float(s.x),
                    y1=float(s.y),
                    x2=float(t.x),
                    y2=float(t.y),
                )
            )
            max_x = max(max_x, float(s.x), float(t.x))
            max_y = max(max_y, float(s.y), float(t.y))
        elif dxftype == "LWPOLYLINE":
            pts = [[float(p[0]), float(p[1])] for p in e.get_points("xy")]
            entities.append(
                CadEntity(type="polyline", layer=layer, points=pts, closed=bool(e.closed))
            )
            for px, py in pts:
                max_x = max(max_x, px)
                max_y = max(max_y, py)
        elif dxftype == "CIRCLE":
            c = e.dxf.center
            r = float(e.dxf.radius)
            entities.append(
                CadEntity(type="circle", layer=layer, cx=float(c.x), cy=float(c.y), r=r)
            )
            max_x = max(max_x, float(c.x) + r)
            max_y = max(max_y, float(c.y) + r)
        elif dxftype == "ARC":
            c = e.dxf.center
            r = float(e.dxf.radius)
            entities.append(
                CadEntity(
                    type="arc",
                    layer=layer,
                    cx=float(c.x),
                    cy=float(c.y),
                    r=r,
                    start_angle=float(e.dxf.start_angle),
                    end_angle=float(e.dxf.end_angle),
                )
            )
            max_x = max(max_x, float(c.x) + r)
            max_y = max(max_y, float(c.y) + r)
        elif dxftype in {"TEXT", "MTEXT"}:
            txt = e.dxf.text if dxftype == "TEXT" else e.text
            ins = e.dxf.insert
            h = float(getattr(e.dxf, "height", getattr(e.dxf, "char_height", 8.0)))
            entities.append(
                CadEntity(
                    type="text",
                    layer=layer,
                    text=str(txt),
                    x=float(ins.x),
                    y=float(ins.y),
                    height=h,
                )
            )
            max_x = max(max_x, float(ins.x))
            max_y = max(max_y, float(ins.y))

    return CadDocument(
        units="mm",
        width=round(max_x, 2),
        height=round(max_y, 2),
        source_type="dxf",
        entities=entities,
    )
