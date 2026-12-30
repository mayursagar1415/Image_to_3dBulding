"""360-JEPA Spherical Panorama Renderer & Google-Street-View Room Navigation Graph."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from PIL import Image
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
import trimesh

REPO_360_JEPA = Path(r"E:\antigravity-cache\models\360-JEPA")
WEIGHTS_360_JEPA = REPO_360_JEPA / "weights"

COMPASS_NAMES = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def get_360_jepa_status() -> dict[str, Any]:
    """Inspect local 360-JEPA repository and optional checkpoint availability in E:\\antigravity-cache."""
    weights = sorted(p.name for p in WEIGHTS_360_JEPA.glob("*.pth")) if WEIGHTS_360_JEPA.exists() else []
    return {
        "repo_path": str(REPO_360_JEPA),
        "repo_present": REPO_360_JEPA.exists(),
        "geometry_module": (REPO_360_JEPA / "pano_jepa" / "geometry.py").exists(),
        "weights_available": weights,
    }


def jepa_erp_directions(height: int, width: int) -> np.ndarray:
    """Return unit ray directions matching 360-JEPA's equirectangular convention (H, W, 3).

    In glTF Y-up coordinates:
      lon = 0   -> North (-Z)
      lon = +pi/2 -> East (+X)
      colat = 0 -> Up (+Y), colat = pi -> Down (-Y)
    """
    colat = (np.arange(height, dtype=np.float32) + 0.5) * (math.pi / height)
    lon = (np.arange(width, dtype=np.float32) + 0.5) * (2.0 * math.pi / width) - math.pi
    c_grid, l_grid = np.meshgrid(colat, lon, indexing="ij")
    sin_c = np.sin(c_grid)
    dx = sin_c * np.sin(l_grid)
    dy = np.cos(c_grid)
    dz = -sin_c * np.cos(l_grid)
    return np.stack([dx, dy, dz], axis=-1)


def _bearing_and_compass(dx: float, dy: float) -> tuple[float, str]:
    """Return azimuth degrees (0=North/+Y_dxf, 90=East/+X) and 8-point compass name."""
    deg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
    idx = int((deg + 22.5) // 45.0) % 8
    return round(deg, 1), COMPASS_NAMES[idx]


def _poly_rings_xy(geom: Any) -> list[list[list[float]]]:
    if geom is None or geom.is_empty:
        return []
    polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else ([geom] if isinstance(geom, Polygon) else [])
    rings: list[list[list[float]]] = []
    for p in polys:
        if p.area < 0.04:
            continue
        simp = p.simplify(0.03, preserve_topology=True)
        if simp.is_empty:
            continue
        if isinstance(simp, Polygon):
            rings.append([[round(float(x), 2), round(float(y), 2)] for x, y in simp.exterior.coords])
    return rings


def _turn_phrase(prev_bearing: float | None, curr_bearing: float) -> str:
    if prev_bearing is None:
        return "Head"
    delta = ((curr_bearing - prev_bearing + 180.0) % 360.0) - 180.0
    ad = abs(delta)
    if ad < 28.0:
        return "Continue straight"
    if ad < 72.0:
        return "Bear right" if delta > 0 else "Bear left"
    if ad <= 135.0:
        return "Turn right" if delta > 0 else "Turn left"
    return "Turn around"


def build_360_tour_graph(
    floors: list[Any],
    wall_height: float = 3.0,
    slab_thickness: float = 0.25,
    plinth_height: float = 0.0,
) -> dict[str, Any]:
    """Build navigable 360-degree room viewpoints, doorway connections, and minimap geometry."""
    nodes: list[dict[str, Any]] = []
    floor_nodes: dict[int, list[dict[str, Any]]] = {}
    label_counts: dict[str, int] = {}

    all_xs: list[float] = []
    all_ys: list[float] = []
    minimap_floors: list[dict[str, Any]] = []

    for f in floors:
        idx = int(f.floor_index)
        z_floor = plinth_height + idx * (wall_height + slab_thickness)
        z_eye = z_floor + 1.55

        minimap_floors.append(
            {
                "floor": idx,
                "name": f.name,
                "floor_rings": _poly_rings_xy(f.floor_poly),
                "wall_rings": _poly_rings_xy(f.wall_poly),
                "terrace_rings": _poly_rings_xy(f.terrace_poly),
            }
        )
        if f.floor_poly is not None and not f.floor_poly.is_empty:
            bx0, by0, bx1, by1 = f.floor_poly.bounds
            all_xs.extend([bx0, bx1])
            all_ys.extend([by0, by1])

        free_poly = None
        if f.floor_poly is not None and f.wall_poly is not None:
            try:
                free_poly = f.floor_poly.difference(f.wall_poly.buffer(0.32))
            except Exception:
                free_poly = None

        f_list: list[dict[str, Any]] = []
        for r in f.rooms:
            vx, vy = float(r.cx), float(r.cy)
            # Step 360 camera slightly into open floor space for bedrooms/living so furniture isn't underfoot
            if r.room_type in {"bedroom", "living"} and f.openings:
                near_d = min(f.openings, key=lambda o: math.hypot(o.cx - vx, o.cy - vy))
                dd = math.hypot(near_d.cx - vx, near_d.cy - vy)
                if 0.8 <= dd <= 3.5:
                    cand_x = vx + 0.42 * (near_d.cx - vx) / dd
                    cand_y = vy + 0.42 * (near_d.cy - vy) / dd
                    if free_poly is None or free_poly.is_empty or free_poly.contains(Point(cand_x, cand_y)):
                        vx, vy = cand_x, cand_y
            if any(math.hypot(vx - n["x"], vy - n["y"]) < (1.05 if n["room_type"] == r.room_type else 0.55) for n in f_list):
                continue
            base_lbl = r.label.strip() or r.room_type.title()
            key = f"{idx}_{base_lbl.upper()}"
            label_counts[key] = label_counts.get(key, 0) + 1
            disp = base_lbl if label_counts[key] == 1 else f"{base_lbl} #{label_counts[key]}"
            slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in f"f{idx}_{r.room_type}_{len(f_list)}")
            node = {
                "id": slug.strip("_"),
                "label": disp,
                "room_type": r.room_type,
                "floor": idx,
                "x": round(vx, 3),
                "y": round(vy, 3),
                "z_floor": round(float(z_floor), 3),
                "z_eye": round(float(z_eye), 3),
                "pos_dxf": [round(vx, 3), round(vy, 3), round(float(z_eye), 3)],
                "pos_gl": [round(vx, 3), round(float(z_eye), 3), round(-vy, 3)],
            }
            nodes.append(node)
            f_list.append(node)

        # Fallback viewpoint inside floor polygon if no rooms were labeled
        if not f_list and f.floor_poly is not None and not f.floor_poly.is_empty:
            pt = f.floor_poly.representative_point()
            node = {
                "id": f"f{idx}_center",
                "label": f"Floor {idx + 1} Center",
                "room_type": "living",
                "floor": idx,
                "x": round(float(pt.x), 3),
                "y": round(float(pt.y), 3),
                "z_floor": round(float(z_floor), 3),
                "z_eye": round(float(z_eye), 3),
                "pos_dxf": [round(float(pt.x), 3), round(float(pt.y), 3), round(float(z_eye), 3)],
                "pos_gl": [round(float(pt.x), 3), round(float(z_eye), 3), round(-float(pt.y), 3)],
            }
            nodes.append(node)
            f_list.append(node)

        floor_nodes[idx] = f_list

    # Build weighted navigable graph per floor
    directed_edges: list[dict[str, Any]] = []
    added_pairs: set[tuple[str, str]] = set()

    def _add_undirected(u: dict[str, Any], v: dict[str, Any], is_stairs: bool = False) -> None:
        if u["id"] == v["id"]:
            return
        dist = math.hypot(v["x"] - u["x"], v["y"] - u["y"])
        if is_stairs:
            dist = max(dist, wall_height + slab_thickness)
        for a, b in ((u, v), (v, u)):
            pair = (a["id"], b["id"])
            if pair in added_pairs:
                continue
            added_pairs.add(pair)
            brg, comp = _bearing_and_compass(b["x"] - a["x"], b["y"] - a["y"])
            directed_edges.append(
                {
                    "from": a["id"],
                    "to": b["id"],
                    "to_label": b["label"],
                    "distance_m": round(float(dist), 2),
                    "bearing_deg": brg,
                    "compass": comp,
                    "is_stairs": is_stairs,
                }
            )

    for f in floors:
        idx = int(f.floor_index)
        f_list = floor_nodes.get(idx, [])
        if len(f_list) < 2:
            continue

        door_pts = [Point(op.cx, op.cy) for op in f.openings if op.kind == "door"]
        hub_types = {"foyer", "living", "dining", "porch"}
        g_floor = nx.Graph()
        for n in f_list:
            g_floor.add_node(n["id"])

        for i in range(len(f_list)):
            for j in range(i + 1, len(f_list)):
                u, v = f_list[i], f_list[j]
                dist = math.hypot(v["x"] - u["x"], v["y"] - u["y"])
                ls = LineString([(u["x"], u["y"]), (v["x"], v["y"])])
                wall_cross = float(ls.intersection(f.wall_poly).length) if f.wall_poly is not None else 0.0
                near_door = any(ls.distance(dp) < 1.15 for dp in door_pts)
                is_hub = (u["room_type"] in hub_types) or (v["room_type"] in hub_types)
                # Prefer direct open sightlines and passage/foyer hubs
                penalty = 1.0 if wall_cross < 0.35 else (1.35 if near_door or is_hub else 2.6)
                g_floor.add_edge(u["id"], v["id"], weight=dist * penalty, dist=dist, wall_cross=wall_cross)

        node_map = {n["id"]: n for n in f_list}
        mst = nx.minimum_spanning_tree(g_floor, weight="weight")
        for uid, vid in mst.edges():
            _add_undirected(node_map[uid], node_map[vid], is_stairs=False)

        # Also add crisp direct sightline connections so open rooms & hallways have multi-way Street View arrows
        for uid, vid, d in g_floor.edges(data=True):
            if (d["wall_cross"] < 0.35 and d["dist"] <= 5.5) or d["dist"] <= 3.1:
                _add_undirected(node_map[uid], node_map[vid], is_stairs=False)

    # Connect multi-story floors via stairs (or closest central rooms)
    sorted_f_idxs = sorted(floor_nodes.keys())
    for k in range(len(sorted_f_idxs) - 1):
        f_a, f_b = sorted_f_idxs[k], sorted_f_idxs[k + 1]
        na, nb = floor_nodes[f_a], floor_nodes[f_b]
        if not na or not nb:
            continue
        stair_pts = [(st.cx, st.cy) for st in floors[k].stairs] if k < len(floors) else []
        if stair_pts:
            sx, sy = stair_pts[0]
            u = min(na, key=lambda n: math.hypot(n["x"] - sx, n["y"] - sy))
            v = min(nb, key=lambda n: math.hypot(n["x"] - sx, n["y"] - sy))
        else:
            u, v = min(
                ((a, b) for a in na for b in nb),
                key=lambda pair: math.hypot(pair[0]["x"] - pair[1]["x"], pair[0]["y"] - pair[1]["y"]),
            )
        _add_undirected(u, v, is_stairs=True)

    # Pick natural starting node (Foyer > Porch > Living > first node)
    start_id = nodes[0]["id"] if nodes else ""
    for pref in ("foyer", "porch", "living", "dining"):
        hit = next((n for n in nodes if n["floor"] == 0 and n["room_type"] == pref), None)
        if hit:
            start_id = hit["id"]
            break

    # Default yaw for each node toward its primary neighbor
    out_edges: dict[str, list[dict[str, Any]]] = {}
    for e in directed_edges:
        out_edges.setdefault(e["from"], []).append(e)
    for n in nodes:
        outs = out_edges.get(n["id"], [])
        n["default_yaw_deg"] = outs[0]["bearing_deg"] if outs else 0.0

    bounds = (
        [round(min(all_xs), 2), round(min(all_ys), 2), round(max(all_xs), 2), round(max(all_ys), 2)]
        if all_xs and all_ys
        else [-6.0, -6.0, 6.0, 6.0]
    )

    return {
        "start_node_id": start_id,
        "nodes": nodes,
        "edges": directed_edges,
        "minimap": {"bounds": bounds, "floors": minimap_floors},
        "jepa_360": get_360_jepa_status(),
    }


def build_360_tour_from_photoreal_spec(spec: Any) -> dict[str, Any]:
    """Build aligned 360 tour graph from a PhotorealHouseSpec (twin/rotational bungalow coordinates)."""
    from types import SimpleNamespace
    from shapely.geometry import box as sbox
    from shapely.ops import unary_union

    wt = float(getattr(spec, "wall_thickness", 0.23))
    proxy_floors = []
    for f in spec.floors:
        cx0, cy0, cx1, cy1 = f.covered_bbox
        outer_ring = sbox(cx0, cy0, cx1, cy1).difference(sbox(cx0 + wt, cy0 + wt, cx1 - wt, cy1 - wt))
        int_geoms = [
            sbox(min(wx1, wx2) - wt * 0.35, min(wy1, wy2) - wt * 0.35, max(wx1, wx2) + wt * 0.35, max(wy1, wy2) + wt * 0.35)
            for wx1, wy1, wx2, wy2 in f.interior_walls
        ]
        wall_poly = unary_union([outer_ring] + int_geoms) if int_geoms else outer_ring
        bx0, by0, bx1, by1 = f.bbox
        floor_poly = sbox(bx0, by0, bx1, by1)
        terrace_poly = sbox(*f.terrace_bbox) if f.terrace_bbox else None
        rooms = [SimpleNamespace(room_type=r.room_type, label=r.label, cx=r.x, cy=r.y) for r in f.rooms]
        openings = [SimpleNamespace(kind=o.kind, cx=o.x, cy=o.y) for o in f.openings]
        stairs = [SimpleNamespace(cx=sx, cy=sy) for sx, sy in f.stairs]
        proxy_floors.append(
            SimpleNamespace(
                floor_index=f.floor_index,
                name=f.name,
                wall_poly=wall_poly,
                floor_poly=floor_poly,
                terrace_poly=terrace_poly,
                rooms=rooms,
                openings=openings,
                stairs=stairs,
            )
        )
    return build_360_tour_graph(
        proxy_floors,
        wall_height=float(spec.wall_height),
        slab_thickness=float(spec.slab_thickness),
        plinth_height=float(spec.plinth_height),
    )


def compute_directions(tour: dict[str, Any], start_id: str, end_id: str) -> dict[str, Any]:
    """Compute shortest-path Google-Maps-style turn-by-turn directions between two rooms."""
    nodes = {n["id"]: n for n in tour.get("nodes", [])}
    if start_id not in nodes or end_id not in nodes:
        return {"status": "error", "detail": "Invalid start or destination room ID"}

    if start_id == end_id:
        return {
            "status": "ok",
            "start": nodes[start_id]["label"],
            "end": nodes[end_id]["label"],
            "path": [start_id],
            "total_distance_m": 0.0,
            "steps": [{"step": 1, "from_id": start_id, "to_id": end_id, "instruction": f"You are already in {nodes[start_id]['label']}.", "distance_m": 0.0, "bearing_deg": 0.0, "compass": "N"}],
        }

    G = nx.DiGraph()
    edge_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for e in tour.get("edges", []):
        G.add_edge(e["from"], e["to"], weight=max(float(e["distance_m"]), 0.1))
        edge_lookup[(e["from"], e["to"])] = e

    try:
        path = nx.shortest_path(G, start_id, end_id, weight="weight")
    except nx.NetworkXNoPath:
        return {"status": "error", "detail": "No navigable path found between selected rooms"}

    steps: list[dict[str, Any]] = []
    total_dist = 0.0
    prev_bearing: float | None = None

    for idx in range(len(path) - 1):
        u_id, v_id = path[idx], path[idx + 1]
        e = edge_lookup[(u_id, v_id)]
        dist = float(e["distance_m"])
        total_dist += dist
        brg = float(e["bearing_deg"])
        comp = str(e["compass"])
        to_lbl = nodes[v_id]["label"]

        if e.get("is_stairs"):
            fl_to = nodes[v_id]["floor"] + 1
            instr = f"Take stairs {dist:.1f} m to Floor {fl_to} ({to_lbl})"
        else:
            turn = _turn_phrase(prev_bearing, brg)
            instr = f"{turn} and walk {dist:.1f} m {comp} to {to_lbl}"

        steps.append(
            {
                "step": idx + 1,
                "from_id": u_id,
                "to_id": v_id,
                "to_label": to_lbl,
                "distance_m": round(dist, 2),
                "bearing_deg": brg,
                "compass": comp,
                "is_stairs": bool(e.get("is_stairs")),
                "instruction": instr,
            }
        )
        prev_bearing = brg

    return {
        "status": "ok",
        "start": nodes[start_id]["label"],
        "end": nodes[end_id]["label"],
        "path": path,
        "total_distance_m": round(total_dist, 2),
        "steps": steps,
    }


def render_room_erp_360(
    glb_path: str | Path,
    pos_gl: list[float],
    out_png: str | Path,
    width: int = 384,
    height: int = 192,
) -> Path:
    """Render a 2:1 equirectangular 360 panorama from eye-level inside a 3D GLB using 360-JEPA ray geometry."""
    from dxf_to_3d.exporter import _part_rgba

    scene = trimesh.load(str(glb_path))
    geom_items = list(scene.geometry.items()) if isinstance(scene, trimesh.Scene) else [("model", scene)]

    tris_list = []
    cols_list = []
    norms_list = []
    for geom_name, g in geom_items:
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
            continue
        t = g.vertices[g.faces]  # (F, 3, 3)
        tris_list.append(t)
        norms_list.append(g.face_normals)
        rgba = getattr(getattr(g.visual, "material", None), "baseColorFactor", None)
        if rgba is not None and len(rgba) >= 3:
            arr_c = np.asarray(rgba[:3], dtype=np.float32)
            rgb = (arr_c * 255.0 if float(arr_c.max()) <= 1.05 else arr_c).clip(0, 255)
        else:
            pal = _part_rgba(str(geom_name))
            rgb = np.asarray(pal[:3], dtype=np.float32)
        cols_list.append(np.tile(rgb, (len(g.faces), 1)))

    if not tris_list:
        img = Image.new("RGB", (width, height), (217, 232, 245))
        out = Path(out_png)
        img.save(out)
        return out

    tris = np.concatenate(tris_list, axis=0).astype(np.float32)      # (F, 3, 3)
    cols = np.concatenate(cols_list, axis=0).astype(np.float32)      # (F, 3)
    norms = np.concatenate(norms_list, axis=0).astype(np.float32)    # (F, 3)

    v0 = tris[:, 0, :]
    e1 = tris[:, 1, :] - v0
    e2 = tris[:, 2, :] - v0

    rays = jepa_erp_directions(height, width).reshape(-1, 3).astype(np.float32)
    origin = np.asarray(pos_gl, dtype=np.float32)
    tvec = origin[None, :] - v0  # (F, 3)

    # Sky/floor fallback color per ray
    sky = np.where(rays[:, 1:2] >= 0, np.array([[205.0, 224.0, 242.0]], dtype=np.float32), np.array([[160.0, 175.0, 150.0]], dtype=np.float32))
    out_rgb = sky.copy()

    # Batched vectorized Moller-Trumbore intersection over rays
    n_rays = len(rays)
    batch = 512
    eps = 1e-5
    light_dir = np.array([0.42, 0.78, 0.45], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    for s_idx in range(0, n_rays, batch):
        r_b = rays[s_idx:s_idx + batch]  # (B, 3)
        # h_vec = r_b x e2 -> (B, F, 3)
        h_vec = np.cross(r_b[:, None, :], e2[None, :, :])
        det = np.einsum("bfi,fi->bf", h_vec, e1)
        valid = np.abs(det) > eps
        inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
        u = np.einsum("bfi,fi->bf", h_vec, tvec) * inv_det
        valid &= (u >= 0.0) & (u <= 1.0)

        q_vec = np.cross(tvec, e1)  # (F, 3)
        v = np.einsum("bi,fi->bf", r_b, q_vec) * inv_det
        valid &= (v >= 0.0) & ((u + v) <= 1.0)

        t_dist = np.sum(e2 * q_vec, axis=1)[None, :] * inv_det
        valid &= (t_dist > 0.08)

        t_clean = np.where(valid, t_dist, 1e9)
        best_f = np.argmin(t_clean, axis=1)
        best_t = t_clean[np.arange(len(r_b)), best_f]
        hit_mask = best_t < 1e8
        if np.any(hit_mask):
            hi = best_f[hit_mask]
            n_hit = norms[hi]
            # Two-sided shading so interior faces always illuminate cleanly
            ndotl = np.abs(np.sum(n_hit * light_dir[None, :], axis=1))
            shade = (0.48 + 0.52 * ndotl)[:, None]
            fog = np.clip(best_t[hit_mask] / 26.0, 0.0, 0.25)[:, None]
            c_hit = cols[hi] * shade * (1.0 - fog) + np.array([[220.0, 232.0, 242.0]], dtype=np.float32) * fog
            out_rgb[s_idx:s_idx + batch][hit_mask] = np.clip(c_hit, 0, 255)

    arr = out_rgb.reshape(height, width, 3).astype(np.uint8)
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(str(out))
    return out
