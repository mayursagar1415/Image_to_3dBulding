"""Task-specific CAD/DXF-only Chat-Fix engine ('Nothing Extra and Nothing Less')."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from cad_pipeline.dxf_builder import build_dxf_from_ir, load_dxf_to_ir, snap_endpoints
from cad_pipeline.schema import CadDocument, CadEntity, CadPatch

CAD_KEYWORDS = {
    "cad", "dxf", "dwg", "line", "lines", "polyline", "circle", "arc", "wall",
    "door", "window", "layer", "layers", "scale", "move", "shift", "translate",
    "snap", "gap", "gaps", "delete", "remove", "add", "fix", "diff", "missing",
    "extra", "text", "dimension", "dim", "coord", "coordinates", "box", "region",
    "png", "pdf", "vector", "units", "mm", "cm", "inch", "pt", "a-wall", "a-door",
    "a-geom", "a-text", "a-dim", "a-window",
}

REFUSAL_MESSAGE = (
    "Refused: This model is strictly scoped to CAD and DXF analysis, conversion, "
    "diffing, and editing. Non-CAD requests are not supported."
)


def is_cad_related(prompt: str) -> bool:
    """Enforce strict CAD/DXF-only domain boundary."""
    tokens = set(re.findall(r"[a-z0-9_-]+", prompt.lower()))
    return bool(tokens & CAD_KEYWORDS)


def parse_chat_fix_command(prompt: str, diff_report: dict[str, Any] | None = None) -> list[CadPatch]:
    """Parse a natural-language CAD/DXF edit request into deterministic CadPatch ops."""
    if not is_cad_related(prompt):
        raise ValueError(REFUSAL_MESSAGE)

    text = prompt.strip()
    lower = text.lower()
    patches: list[CadPatch] = []

    # 1. Snap gaps: "snap gaps under 5" or "snap endpoints 3"
    m_snap = re.search(r"snap\s+(?:all\s+)?(?:gaps?|endpoints?)(?:\s+(?:under|within|<=?))?\s*([0-9]+(?:\.[0-9]+)?)", lower)
    if m_snap:
        patches.append(CadPatch(op="snap_gaps", params={"tolerance": float(m_snap.group(1))}, reason="Snap micro-gaps"))

    # 2. Scale: "scale by 2.5"
    m_scale = re.search(r"scale\s+(?:all\s+)?(?:by\s+)?([0-9]+(?:\.[0-9]+)?)", lower)
    if m_scale:
        patches.append(CadPatch(op="scale_all", params={"factor": float(m_scale.group(1))}, reason="Scale geometry"))

    # 3. Translate/Move: "move layer A-DOOR by dx=10 dy=-5" or "shift x=10 y=20"
    m_move = re.search(
        r"(?:move|shift|translate)(?:\s+layer\s+([a-zA-Z0-9_-]+))?\s+(?:by\s+)?(?:dx|x)\s*=?\s*(-?[0-9]+(?:\.[0-9]+)?)\s*(?:,\s*)?(?:dy|y)\s*=?\s*(-?[0-9]+(?:\.[0-9]+)?)",
        text,
        re.IGNORECASE,
    )
    if m_move:
        layer = m_move.group(1)
        dx, dy = float(m_move.group(2)), float(m_move.group(3))
        if layer:
            patches.append(CadPatch(op="move_layer", params={"layer": layer.upper(), "dx": dx, "dy": dy}, reason=f"Move layer {layer.upper()}"))
        else:
            patches.append(CadPatch(op="translate_all", params={"dx": dx, "dy": dy}, reason="Translate all entities"))

    # 4. Add line: "add line from 10,20 to 100,20 on A-WALL"
    m_line = re.search(
        r"add\s+line\s+(?:from\s+)?\(?(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\)?\s+to\s+\(?(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\)?(?:\s+(?:on|layer)\s+([a-zA-Z0-9_-]+))?",
        text,
        re.IGNORECASE,
    )
    if m_line:
        layer = (m_line.group(5) or "A-GEOM").upper()
        patches.append(
            CadPatch(
                op="add_line",
                params={
                    "x1": float(m_line.group(1)),
                    "y1": float(m_line.group(2)),
                    "x2": float(m_line.group(3)),
                    "y2": float(m_line.group(4)),
                    "layer": layer,
                },
                reason="Add requested line",
            )
        )

    # 5. Add circle: "add circle at 50,50 radius 15 on A-DOOR"
    m_circle = re.search(
        r"add\s+circle\s+(?:at\s+)?\(?(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\)?\s+(?:radius|r)\s*=?\s*([0-9]+(?:\.[0-9]+)?)(?:\s+(?:on|layer)\s+([a-zA-Z0-9_-]+))?",
        text,
        re.IGNORECASE,
    )
    if m_circle:
        layer = (m_circle.group(4) or "A-GEOM").upper()
        patches.append(
            CadPatch(
                op="add_circle",
                params={
                    "cx": float(m_circle.group(1)),
                    "cy": float(m_circle.group(2)),
                    "r": float(m_circle.group(3)),
                    "layer": layer,
                },
                reason="Add requested circle",
            )
        )

    # 6. Delete in box: "delete in box 0,0 to 50,50"
    m_del = re.search(
        r"(?:delete|remove)\s+(?:entities\s+)?in\s+box\s+\(?(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\)?\s+to\s+\(?(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\)?",
        lower,
    )
    if m_del:
        patches.append(
            CadPatch(
                op="delete_in_box",
                params={
                    "xmin": float(m_del.group(1)),
                    "ymin": float(m_del.group(2)),
                    "xmax": float(m_del.group(3)),
                    "ymax": float(m_del.group(4)),
                },
                reason="Delete entities inside bounding box",
            )
        )

    # 7. Rename layer: "rename layer A-GEOM to A-WALL"
    m_ren = re.search(r"rename\s+layer\s+([a-zA-Z0-9_-]+)\s+to\s+([a-zA-Z0-9_-]+)", text, re.IGNORECASE)
    if m_ren:
        patches.append(
            CadPatch(
                op="rename_layer",
                params={"old": m_ren.group(1).upper(), "new": m_ren.group(2).upper()},
                reason="Rename CAD layer",
            )
        )

    # 8. Auto-fix extra regions from diff report: "remove extra" / "clean extra"
    if ("remove extra" in lower or "clean extra" in lower) and diff_report:
        img_h = float(diff_report.get("image_height", 0.0))
        for reg in diff_report.get("regions", []):
            if reg.get("kind") == "extra_in_dxf" and img_h > 0:
                x, y, w, h = reg["x"], reg["y"], reg["w"], reg["h"]
                patches.append(
                    CadPatch(
                        op="delete_in_box",
                        params={
                            "xmin": float(x - 2),
                            "ymin": float(img_h - (y + h) - 2),
                            "xmax": float(x + w + 2),
                            "ymax": float(img_h - y + 2),
                        },
                        reason="Remove extra region detected in PNG-DXF diff",
                    )
                )

    if not patches:
        raise ValueError(
            "Could not parse a valid CAD/DXF edit operation from prompt. "
            "Examples: 'add line from 10,20 to 100,20 on A-WALL', 'snap gaps under 5', 'scale by 2'."
        )
    return patches


def _entity_in_box(ent: CadEntity, xmin: float, ymin: float, xmax: float, ymax: float) -> bool:
    if ent.type == "line" and None not in (ent.x1, ent.y1, ent.x2, ent.y2):
        return (xmin <= ent.x1 <= xmax and ymin <= ent.y1 <= ymax) or (
            xmin <= ent.x2 <= xmax and ymin <= ent.y2 <= ymax
        )
    if ent.type == "circle" and None not in (ent.cx, ent.cy):
        return xmin <= ent.cx <= xmax and ymin <= ent.cy <= ymax
    if ent.type == "polyline" and ent.points:
        return any(xmin <= p[0] <= xmax and ymin <= p[1] <= ymax for p in ent.points)
    if ent.type == "text" and None not in (ent.x, ent.y):
        return xmin <= ent.x <= xmax and ymin <= ent.y <= ymax
    return False


def _transform_entity(ent: CadEntity, scale: float = 1.0, dx: float = 0.0, dy: float = 0.0) -> None:
    if ent.type == "line" and None not in (ent.x1, ent.y1, ent.x2, ent.y2):
        ent.x1 = ent.x1 * scale + dx
        ent.y1 = ent.y1 * scale + dy
        ent.x2 = ent.x2 * scale + dx
        ent.y2 = ent.y2 * scale + dy
    elif ent.type == "polyline" and ent.points:
        ent.points = [[p[0] * scale + dx, p[1] * scale + dy] for p in ent.points]
    elif ent.type in {"circle", "arc"} and None not in (ent.cx, ent.cy, ent.r):
        ent.cx = ent.cx * scale + dx
        ent.cy = ent.cy * scale + dy
        ent.r = ent.r * scale
    elif ent.type == "text" and None not in (ent.x, ent.y):
        ent.x = ent.x * scale + dx
        ent.y = ent.y * scale + dy
        if ent.height:
            ent.height *= scale


def apply_patches(doc: CadDocument, patches: list[CadPatch]) -> CadDocument:
    """Apply a list of CadPatch operations to a CadDocument in-place."""
    for p in patches:
        op, params = p.op, p.params
        if op == "add_line":
            doc.entities.append(
                CadEntity(
                    type="line",
                    layer=str(params.get("layer", "A-GEOM")),
                    x1=float(params["x1"]),
                    y1=float(params["y1"]),
                    x2=float(params["x2"]),
                    y2=float(params["y2"]),
                )
            )
        elif op == "add_circle":
            doc.entities.append(
                CadEntity(
                    type="circle",
                    layer=str(params.get("layer", "A-GEOM")),
                    cx=float(params["cx"]),
                    cy=float(params["cy"]),
                    r=float(params["r"]),
                )
            )
        elif op == "add_text":
            doc.entities.append(
                CadEntity(
                    type="text",
                    layer=str(params.get("layer", "A-TEXT")),
                    text=str(params["text"]),
                    x=float(params["x"]),
                    y=float(params["y"]),
                    height=float(params.get("height", 8.0)),
                )
            )
        elif op == "delete_in_box":
            xmin, ymin = float(params["xmin"]), float(params["ymin"])
            xmax, ymax = float(params["xmax"]), float(params["ymax"])
            doc.entities = [e for e in doc.entities if not _entity_in_box(e, xmin, ymin, xmax, ymax)]
        elif op == "move_layer":
            layer = str(params["layer"]).upper()
            dx, dy = float(params["dx"]), float(params["dy"])
            for e in doc.entities:
                if e.layer.upper() == layer:
                    _transform_entity(e, scale=1.0, dx=dx, dy=dy)
        elif op == "translate_all":
            dx, dy = float(params["dx"]), float(params["dy"])
            for e in doc.entities:
                _transform_entity(e, scale=1.0, dx=dx, dy=dy)
        elif op == "scale_all":
            factor = float(params["factor"])
            for e in doc.entities:
                _transform_entity(e, scale=factor, dx=0.0, dy=0.0)
            doc.width *= factor
            doc.height *= factor
        elif op == "snap_gaps":
            snap_endpoints(doc, tolerance=float(params.get("tolerance", 2.0)))
        elif op == "rename_layer":
            old_l, new_l = str(params["old"]).upper(), str(params["new"]).upper()
            for e in doc.entities:
                if e.layer.upper() == old_l:
                    e.layer = new_l
    return doc


def apply_chat_fix(
    dxf_path: str | Path,
    chat_prompt: str,
    output_dxf_path: str | Path | None = None,
    diff_report: dict[str, Any] | None = None,
    patches_json: str | None = None,
) -> dict[str, Any]:
    """End-to-end chat-fix: parse prompt (or Student JSON patches), apply to DXF, save audited DXF."""
    if not is_cad_related(chat_prompt):
        return {"status": "refused", "message": REFUSAL_MESSAGE}

    if patches_json:
        raw = json.loads(patches_json)
        items = raw if isinstance(raw, list) else raw.get("patches", [])
        patches = [CadPatch(op=it["op"], params=it.get("params", {}), reason=it.get("reason", "")) for it in items]
    else:
        patches = parse_chat_fix_command(chat_prompt, diff_report=diff_report)

    doc = load_dxf_to_ir(dxf_path)
    apply_patches(doc, patches)
    out = Path(output_dxf_path) if output_dxf_path else Path(dxf_path)
    build_dxf_from_ir(doc, out, snap_tolerance=0.0)
    return {
        "status": "ok",
        "output_dxf": str(out),
        "applied_patches": [p.to_dict() for p in patches],
        "entity_count": len(doc.entities),
    }
