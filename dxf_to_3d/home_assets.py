"""Procedural 3D Home Asset Library (Doors, Windows, Stairs, Kitchen, Bedroom, Living, Bath, Roof)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import trimesh


def _box(w: float, d: float, h: float, cx: float = 0.0, cy: float = 0.0, z0: float = 0.0) -> trimesh.Trimesh:
    """Create an axis-aligned box centered at (cx, cy) with base at z0."""
    m = trimesh.creation.box(extents=[w, d, h])
    m.apply_translation([cx, cy, z0 + h * 0.5])
    return m


def _cyl(r: float, h: float, cx: float = 0.0, cy: float = 0.0, z0: float = 0.0, sections: int = 16) -> trimesh.Trimesh:
    m = trimesh.creation.cylinder(radius=r, height=h, sections=sections)
    m.apply_translation([cx, cy, z0 + h * 0.5])
    return m


def _merge(parts: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    valid = [p for p in parts if p is not None and len(p.faces) > 0]
    if not valid:
        return trimesh.Trimesh()
    return valid[0] if len(valid) == 1 else trimesh.util.concatenate(valid)


def _place(mesh: trimesh.Trimesh, x: float, y: float, z: float, rot_deg: float = 0.0) -> trimesh.Trimesh:
    m = mesh.copy()
    if rot_deg != 0.0:
        T = trimesh.transformations.rotation_matrix(math.radians(rot_deg), [0, 0, 1])
        m.apply_transform(T)
    m.apply_translation([x, y, z])
    return m


# ------------------------------------------------------------------ Architectural Openings & Stairs
def build_door_assembly(x: float, y: float, z: float, orientation: str, width: float = 0.95, height: float = 2.1, wall_t: float = 0.22) -> dict[str, list[trimesh.Trimesh]]:
    """Wood doorframe + hinged door leaf (ajar 25 deg) + brass handle."""
    ft = 0.06
    fw = wall_t + 0.04
    frame_parts = [
        _box(ft, fw, height, -width * 0.5 + ft * 0.5, 0.0, 0.0),
        _box(ft, fw, height, width * 0.5 - ft * 0.5, 0.0, 0.0),
        _box(width, fw, ft, 0.0, 0.0, height - ft),
    ]
    # Door panel hinged on left jamb, swung 52 degrees open so 360 Street View sees cleanly into adjacent rooms
    leaf_w = width - 2 * ft
    leaf = _box(leaf_w, 0.045, height - ft, leaf_w * 0.5, 0.0, 0.0)
    handle = _box(0.11, 0.09, 0.04, leaf_w - 0.12, 0.0, 0.95)
    R = trimesh.transformations.rotation_matrix(math.radians(52.0), [0, 0, 1])
    leaf.apply_transform(R)
    handle.apply_transform(R)
    leaf.apply_translation([-width * 0.5 + ft, 0.0, 0.0])
    handle.apply_translation([-width * 0.5 + ft, 0.0, 0.0])

    rot = 0.0 if orientation == "h" else 90.0
    return {
        "door_wood": [_place(_merge(frame_parts + [leaf]), x, y, z, rot)],
        "metal_chrome": [_place(handle, x, y, z, rot)],
    }


def build_window_assembly(x: float, y: float, z: float, orientation: str, width: float = 1.35, sill: float = 0.9, top: float = 2.1, wall_t: float = 0.22) -> dict[str, list[trimesh.Trimesh]]:
    """Window outer frame, center mullion, stone sill, and translucent glass pane."""
    h = top - sill
    ft = 0.055
    fw = wall_t + 0.03
    frame_parts = [
        _box(ft, fw, h, -width * 0.5 + ft * 0.5, 0.0, sill),
        _box(ft, fw, h, width * 0.5 - ft * 0.5, 0.0, sill),
        _box(ft * 0.8, fw * 0.8, h, 0.0, 0.0, sill),  # center mullion
        _box(width, fw, ft, 0.0, 0.0, sill),
        _box(width, fw, ft, 0.0, 0.0, top - ft),
    ]
    sill_ledge = _box(width + 0.12, fw + 0.08, 0.05, 0.0, 0.0, sill - 0.03)
    glass = _box(width - 2 * ft, 0.025, h - 2 * ft, 0.0, 0.0, sill + ft)

    rot = 0.0 if orientation == "h" else 90.0
    return {
        "window_frame": [_place(_merge(frame_parts), x, y, z, rot)],
        "stone_sill": [_place(sill_ledge, x, y, z, rot)],
        "window_glass": [_place(glass, x, y, z, rot)],
    }


def build_staircase(x: float, y: float, z_base: float, z_top: float, length: float = 2.6, width: float = 1.05, rot_deg: float = 0.0) -> dict[str, list[trimesh.Trimesh]]:
    """Multi-step 3D staircase with wooden treads, solid risers, and steel/wood handrails."""
    rise_total = z_top - z_base
    n_steps = 14
    step_h = rise_total / n_steps
    step_d = length / n_steps

    wood_parts = []
    rail_parts = []
    for i in range(n_steps):
        sx = -length * 0.5 + (i + 0.5) * step_d
        sz = (i + 1) * step_h
        # Riser block + overhanging tread
        wood_parts.append(_box(step_d + 0.02, width, sz, sx, 0.0, 0.0))
        wood_parts.append(_box(step_d + 0.04, width + 0.04, 0.04, sx, 0.0, sz - 0.02))
        if i % 3 == 0 or i == n_steps - 1:
            for sy in (-width * 0.48, width * 0.48):
                rail_parts.append(_cyl(0.022, 0.90, sx, sy, sz))

    # Sloped top handrails on both sides
    slope_len = math.hypot(length, rise_total)
    angle = -math.degrees(math.atan2(rise_total, length))
    for sy in (-width * 0.48, width * 0.48):
        rail = trimesh.creation.box(extents=[slope_len, 0.045, 0.045])
        rail.apply_transform(trimesh.transformations.rotation_matrix(math.radians(angle), [0, 1, 0]))
        rail.apply_translation([0.0, sy, rise_total * 0.5 + 0.92])
        rail_parts.append(rail)

    return {
        "stair_wood": [_place(_merge(wood_parts), x, y, z_base, rot_deg)],
        "railing_metal": [_place(_merge(rail_parts), x, y, z_base, rot_deg)],
    }


# ------------------------------------------------------------------ Room Furniture Sets
def build_kitchen_set(x: float, y: float, z: float, rot_deg: float = 0.0) -> dict[str, list[trimesh.Trimesh]]:
    """Compact L-shaped kitchen counter, granite top, sink, stove, upper cabinets, slim fridge."""
    wood = [
        _box(1.85, 0.55, 0.85, 0.0, 0.62, 0.0),      # main base cabinet
        _box(0.55, 1.05, 0.85, -0.65, -0.10, 0.0),   # L-return cabinet
        _box(1.50, 0.34, 0.65, 0.10, 0.72, 1.52),    # upper wall cabinets
    ]
    granite = [
        _box(1.89, 0.59, 0.05, 0.0, 0.62, 0.85),
        _box(0.59, 1.07, 0.05, -0.65, -0.10, 0.85),
    ]
    steel = [
        _box(0.56, 0.40, 0.04, -0.22, 0.62, 0.90),  # sink basin rim
        _cyl(0.016, 0.22, -0.22, 0.78, 0.91),       # faucet stem
        _box(0.54, 0.42, 0.03, 0.46, 0.62, 0.90),   # cooktop glass/steel
        _cyl(0.07, 0.02, 0.32, 0.62, 0.93),         # burner 1
        _cyl(0.07, 0.02, 0.60, 0.62, 0.93),         # burner 2
        _box(0.58, 0.58, 1.72, -0.65, -0.95, 0.0),  # compact refrigerator
    ]
    return {
        "wood_furniture": [_place(_merge(wood), x, y, z, rot_deg)],
        "granite_counter": [_place(_merge(granite), x, y, z, rot_deg)],
        "metal_chrome": [_place(_merge(steel), x, y, z, rot_deg)],
    }


def build_bedroom_set(x: float, y: float, z: float, rot_deg: float = 0.0) -> dict[str, list[trimesh.Trimesh]]:
    """Sleek modern bedroom set tucked toward side/corner so center & 360 views stay open."""
    wood = [
        _box(1.38, 1.82, 0.26, -0.25, -0.08, 0.0),   # compact double bed base
        _box(1.42, 0.08, 0.95, -0.25, 0.82, 0.0),    # headboard
        _box(0.38, 0.36, 0.48, -1.16, 0.66, 0.0),    # left nightstand
        _box(1.10, 0.45, 2.00, 0.85, 0.58, 0.0),     # corner wardrobe
    ]
    mattress = [
        _box(1.30, 1.70, 0.20, -0.25, -0.10, 0.26),
        _box(0.48, 0.30, 0.09, -0.56, 0.58, 0.46),   # pillow L
        _box(0.48, 0.30, 0.09, 0.06, 0.58, 0.46),    # pillow R
    ]
    duvet = [_box(1.32, 1.15, 0.07, -0.25, -0.35, 0.44)]
    return {
        "wood_furniture": [_place(_merge(wood), x, y, z, rot_deg)],
        "mattress_white": [_place(_merge(mattress), x, y, z, rot_deg)],
        "fabric_accent": [_place(_merge(duvet), x, y, z, rot_deg)],
    }


def build_dining_set(x: float, y: float, z: float, rot_deg: float = 0.0) -> dict[str, list[trimesh.Trimesh]]:
    """Architectural dining table + 4 sleek chairs tucked neatly around it."""
    wood = [
        _box(1.28, 0.78, 0.05, 0.0, 0.0, 0.72),      # dining tabletop
        _box(0.06, 0.06, 0.72, -0.56, -0.32, 0.0),   # legs
        _box(0.06, 0.06, 0.72, 0.56, -0.32, 0.0),
        _box(0.06, 0.06, 0.72, -0.56, 0.32, 0.0),
        _box(0.06, 0.06, 0.72, 0.56, 0.32, 0.0),
    ]
    chairs = []
    for cx, cy, back_dx, back_dy in (
        (-0.34, 0.56, 0.0, 0.17),
        (0.34, 0.56, 0.0, 0.17),
        (-0.34, -0.56, 0.0, -0.17),
        (0.34, -0.56, 0.0, -0.17),
    ):
        chairs.append(_box(0.38, 0.38, 0.05, cx, cy, 0.43))
        chairs.append(_box(0.34, 0.05, 0.42, cx + back_dx, cy + back_dy, 0.45))
        wood.append(_box(0.34, 0.34, 0.43, cx, cy, 0.0))
    return {
        "wood_furniture": [_place(_merge(wood), x, y, z, rot_deg)],
        "fabric_sofa": [_place(_merge(chairs), x, y, z, rot_deg)],
    }


def build_living_set(x: float, y: float, z: float, rot_deg: float = 0.0) -> dict[str, list[trimesh.Trimesh]]:
    """Compact modern sofa, low coffee table, rug, and slim TV unit with open center walkway."""
    sofa = [
        _box(1.80, 0.74, 0.36, 0.0, 0.62, 0.0),      # seat base
        _box(1.80, 0.18, 0.74, 0.0, 0.90, 0.0),      # backrest
        _box(0.15, 0.74, 0.54, -0.82, 0.62, 0.0),    # armrest L
        _box(0.15, 0.74, 0.54, 0.82, 0.62, 0.0),     # armrest R
    ]
    wood = [
        _box(0.90, 0.50, 0.05, 0.0, -0.18, 0.32),    # coffee table top
        _box(0.05, 0.05, 0.32, -0.38, -0.38, 0.0),
        _box(0.05, 0.05, 0.32, 0.38, -0.38, 0.0),
        _box(0.05, 0.05, 0.32, -0.38, 0.02, 0.0),
        _box(0.05, 0.05, 0.32, 0.38, 0.02, 0.0),
        _box(1.25, 0.34, 0.40, 0.0, -0.98, 0.0),     # slim TV console
    ]
    tv = [_box(0.98, 0.04, 0.58, 0.0, -1.00, 0.42)]
    rug = [_box(1.85, 1.25, 0.02, 0.0, -0.15, 0.0)]
    return {
        "fabric_sofa": [_place(_merge(sofa), x, y, z, rot_deg)],
        "wood_furniture": [_place(_merge(wood), x, y, z, rot_deg)],
        "metal_chrome": [_place(_merge(tv), x, y, z, rot_deg)],
        "fabric_accent": [_place(_merge(rug), x, y, z, rot_deg)],
    }


def build_bath_or_wc_set(x: float, y: float, z: float, is_bath: bool = True, rot_deg: float = 0.0) -> dict[str, list[trimesh.Trimesh]]:
    """Ceramic toilet bowl + tank + vanity washbasin + mirror; adds shower tray & glass screen for BATH."""
    ceramic = [
        _box(0.40, 0.22, 0.78, -0.30, 0.35, 0.0),    # toilet tank
        _cyl(0.19, 0.40, -0.30, 0.10, 0.0),          # toilet bowl
        _box(0.55, 0.42, 0.16, 0.35, 0.30, 0.68),    # washbasin
    ]
    wood = [_box(0.52, 0.40, 0.68, 0.35, 0.30, 0.0)]  # vanity cabinet
    chrome = [_box(0.46, 0.03, 0.56, 0.35, 0.48, 1.05)]  # vanity mirror
    parts: dict[str, list[trimesh.Trimesh]] = {
        "ceramic_white": [_place(_merge(ceramic), x, y, z, rot_deg)],
        "wood_furniture": [_place(_merge(wood), x, y, z, rot_deg)],
        "metal_chrome": [_place(_merge(chrome), x, y, z, rot_deg)],
    }
    if is_bath:
        parts["ceramic_white"].append(_place(_box(0.85, 0.85, 0.06, -0.25, -0.38, 0.0), x, y, z, rot_deg))
        parts["window_glass"] = [_place(_box(0.03, 0.85, 1.95, 0.18, -0.38, 0.06), x, y, z, rot_deg)]
    return parts


def build_ceiling_fixture(x: float, y: float, z_ceil: float, style: str = "downlight") -> dict[str, list[trimesh.Trimesh]]:
    """Modern ceiling pendant, fan, or recessed LED downlight attached cleanly to room ceiling."""
    if style == "pendant":
        chrome = [
            _cyl(0.08, 0.04, 0.0, 0.0, -0.04),
            _cyl(0.015, 0.38, 0.0, 0.0, -0.42),
            _cyl(0.24, 0.08, 0.0, 0.0, -0.46),
        ]
        glow = [_cyl(0.21, 0.06, 0.0, 0.0, -0.49)]
    elif style == "fan":
        chrome = [
            _cyl(0.07, 0.05, 0.0, 0.0, -0.05),
            _cyl(0.02, 0.24, 0.0, 0.0, -0.28),
            _cyl(0.11, 0.07, 0.0, 0.0, -0.33),
            _box(1.10, 0.10, 0.02, 0.0, 0.0, -0.31),
            _box(0.10, 1.10, 0.02, 0.0, 0.0, -0.31),
        ]
        glow = [_cyl(0.09, 0.04, 0.0, 0.0, -0.36)]
    else:
        chrome = [_cyl(0.11, 0.03, 0.0, 0.0, -0.03)]
        glow = [_cyl(0.08, 0.035, 0.0, 0.0, -0.035)]
    return {
        "metal_chrome": [_place(_merge(chrome), x, y, z_ceil)],
        "emissive_warm": [_place(_merge(glow), x, y, z_ceil)],
    }


def build_balcony_set(x: float, y: float, z: float) -> dict[str, list[trimesh.Trimesh]]:
    """Outdoor balcony bistro table, two cafe chairs, and terracotta planter pots."""
    wood = [
        _cyl(0.28, 0.04, 0.0, 0.0, 0.54),
        _cyl(0.03, 0.54, 0.0, 0.0, 0.0),
        _box(0.40, 0.40, 0.42, -0.58, 0.0, 0.0),
        _box(0.40, 0.40, 0.42, 0.58, 0.0, 0.0),
        _cyl(0.16, 0.28, -1.05, 0.0, 0.0),
        _cyl(0.16, 0.28, 1.05, 0.0, 0.0),
    ]
    foliage = [
        _cyl(0.20, 0.42, -1.05, 0.0, 0.28),
        _cyl(0.20, 0.42, 1.05, 0.0, 0.28),
    ]
    return {
        "wood_furniture": [_place(_merge(wood), x, y, z)],
        "foliage": [_place(_merge(foliage), x, y, z)],
    }


def build_villa_shrub(x: float, y: float, z: float, scale: float = 1.0) -> dict[str, list[trimesh.Trimesh]]:
    """Tiered architectural garden shrub / ornamental cypress."""
    trunk = _cyl(0.05 * scale, 0.25 * scale, 0.0, 0.0, 0.0)
    crown1 = _cyl(0.28 * scale, 0.45 * scale, 0.0, 0.0, 0.22 * scale)
    crown2 = _cyl(0.18 * scale, 0.35 * scale, 0.0, 0.0, 0.62 * scale)
    return {
        "door_wood": [_place(trunk, x, y, z)],
        "foliage": [_place(_merge([crown1, crown2]), x, y, z)],
    }


def build_porch_columns(x: float, y: float, z: float, wall_h: float = 2.8) -> dict[str, list[trimesh.Trimesh]]:
    """Pair of architectural front porch columns + entry steps."""
    cols = [
        _box(0.32, 0.32, wall_h, -1.2, -0.9, 0.0),
        _box(0.32, 0.32, wall_h, 1.2, -0.9, 0.0),
    ]
    steps = [
        _box(2.6, 0.55, 0.12, 0.0, -1.35, -0.25),
        _box(2.2, 0.35, 0.12, 0.0, -1.55, -0.25),
    ]
    return {
        "columns": [_place(_merge(cols), x, y, z)],
        "stone_sill": [_place(_merge(steps), x, y, z)],
    }
