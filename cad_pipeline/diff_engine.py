"""Visual and geometric diff engine between a reference PNG/PDF and a DXF file."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import cv2
import pymupdf as fitz
import numpy as np

from cad_pipeline.dxf_builder import load_dxf_to_ir
from cad_pipeline.schema import CadDocument


@dataclass
class DiffRegion:
    kind: str  # "missing_in_dxf" | "extra_in_dxf"
    x: int
    y: int
    w: int
    h: int
    area: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DiffReport:
    iou: float
    precision: float
    recall: float
    missing_count: int
    extra_count: int
    regions: list[DiffRegion]
    overlay_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "iou": self.iou,
            "precision": self.precision,
            "recall": self.recall,
            "missing_count": self.missing_count,
            "extra_count": self.extra_count,
            "regions": [r.to_dict() for r in self.regions],
            "overlay_path": self.overlay_path,
        }


def render_ir_to_mask(cad_doc: CadDocument, width: int, height: int, thickness: int = 2) -> np.ndarray:
    """Rasterize CadDocument entities onto a binary mask matching (height, width)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    sx = width / cad_doc.width if cad_doc.width > 0 else 1.0
    sy = height / cad_doc.height if cad_doc.height > 0 else 1.0

    def _pt(x: float, y: float) -> tuple[int, int]:
        px = int(round(x * sx))
        py = int(round(height - y * sy))
        return px, py

    for ent in cad_doc.entities:
        if ent.type == "line" and None not in (ent.x1, ent.y1, ent.x2, ent.y2):
            cv2.line(mask, _pt(ent.x1, ent.y1), _pt(ent.x2, ent.y2), 255, thickness)
        elif ent.type == "polyline" and ent.points and len(ent.points) >= 2:
            pts = np.array([_pt(p[0], p[1]) for p in ent.points], dtype=np.int32)
            cv2.polylines(mask, [pts], bool(ent.closed), 255, thickness)
        elif ent.type == "circle" and None not in (ent.cx, ent.cy, ent.r) and ent.r > 0:
            center = _pt(ent.cx, ent.cy)
            rad = max(1, int(round(ent.r * (sx + sy) * 0.5)))
            cv2.circle(mask, center, rad, 255, thickness)
        elif (
            ent.type == "arc"
            and None not in (ent.cx, ent.cy, ent.r, ent.start_angle, ent.end_angle)
            and ent.r > 0
        ):
            center = _pt(ent.cx, ent.cy)
            rad = max(1, int(round(ent.r * (sx + sy) * 0.5)))
            cv2.ellipse(
                mask,
                center,
                (rad, rad),
                0.0,
                -ent.end_angle,
                -ent.start_angle,
                255,
                thickness,
            )
    return mask


def _load_reference_mask(ref_path: Path) -> tuple[np.ndarray, int, int, float, float]:
    """Load PNG/JPG/PDF as (binary mask, px_w, px_h, cad_w, cad_h)."""
    if ref_path.suffix.lower() == ".pdf":
        doc = fitz.open(str(ref_path))
        page = doc[0]
        cad_w, cad_h = float(page.rect.width), float(page.rect.height)
        pix = page.get_pixmap(dpi=150)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        gray = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY if pix.n == 4 else cv2.COLOR_RGB2GRAY)
    else:
        gray = cv2.imread(str(ref_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Could not read reference image: {ref_path}")
        cad_h, cad_w = float(gray.shape[0]), float(gray.shape[1])

    h, w = gray.shape[:2]
    if float(np.mean(gray)) > 127.0:
        mask = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8
        )
    else:
        mask = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, -8
        )
    return mask, w, h, cad_w, cad_h


def _extract_diff_regions(diff_mask: np.ndarray, kind: str, min_area: int = 25) -> list[DiffRegion]:
    """Group connected diff pixels into bounding boxes."""
    kernel = np.ones((5, 5), np.uint8)
    grouped = cv2.dilate(diff_mask, kernel, iterations=1)
    contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions: list[DiffRegion] = []
    for cnt in contours:
        area = int(cv2.contourArea(cnt))
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        regions.append(DiffRegion(kind=kind, x=int(x), y=int(y), w=int(w), h=int(h), area=area))
    regions.sort(key=lambda r: r.area, reverse=True)
    return regions


def compare_image_and_dxf(
    ref_image_or_pdf: str | Path,
    dxf_path: str | Path,
    overlay_out: str | Path | None = None,
    tolerance_px: int = 2,
) -> DiffReport:
    """Compare a reference PNG/PDF against a DXF file and report exact differences."""
    ref_mask, w, h, cad_w, cad_h = _load_reference_mask(Path(ref_image_or_pdf))
    cad_doc = load_dxf_to_ir(dxf_path)
    cad_doc.width = cad_w
    cad_doc.height = cad_h

    dxf_mask = render_ir_to_mask(cad_doc, width=w, height=h, thickness=2)

    kernel = np.ones((tolerance_px * 2 + 1, tolerance_px * 2 + 1), np.uint8)
    ref_dil = cv2.dilate(ref_mask, kernel, iterations=1)
    dxf_dil = cv2.dilate(dxf_mask, kernel, iterations=1)

    ref_fg = ref_mask > 0
    dxf_fg = dxf_mask > 0

    matched_ref = ref_fg & (dxf_dil > 0)
    matched_dxf = dxf_fg & (ref_dil > 0)

    tp_ref = int(np.sum(matched_ref))
    tp_dxf = int(np.sum(matched_dxf))
    total_ref = max(1, int(np.sum(ref_fg)))
    total_dxf = max(1, int(np.sum(dxf_fg)))

    recall = round(tp_ref / total_ref, 4)
    precision = round(tp_dxf / total_dxf, 4)
    union = int(np.sum(ref_fg | dxf_fg))
    iou = round(int(np.sum(matched_ref | matched_dxf)) / max(1, union), 4)

    missing_mask = ((ref_fg & ~(dxf_dil > 0)).astype(np.uint8)) * 255
    extra_mask = ((dxf_fg & ~(ref_dil > 0)).astype(np.uint8)) * 255

    missing_regions = _extract_diff_regions(missing_mask, "missing_in_dxf")
    extra_regions = _extract_diff_regions(extra_mask, "extra_in_dxf")

    overlay_str: str | None = None
    if overlay_out is not None:
        canvas = np.full((h, w, 3), 255, dtype=np.uint8)
        canvas[matched_ref | matched_dxf] = (0, 160, 0)   # Green = matched
        canvas[missing_mask > 0] = (0, 0, 220)            # Red = missing in DXF
        canvas[extra_mask > 0] = (220, 0, 0)              # Blue = extra in DXF
        out_p = Path(overlay_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), canvas)
        overlay_str = str(out_p)

    return DiffReport(
        iou=iou,
        precision=precision,
        recall=recall,
        missing_count=len(missing_regions),
        extra_count=len(extra_regions),
        regions=missing_regions + extra_regions,
        overlay_path=overlay_str,
    )
