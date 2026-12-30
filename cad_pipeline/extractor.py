"""Exact geometry & text extractor for PDF, Word (.docx), and Raster Images."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import pymupdf as fitz
import numpy as np

from cad_pipeline.schema import CadDocument, CadEntity


def _convert_docx_to_pdf(docx_path: Path, out_dir: Path) -> Path:
    """Convert .docx to PDF via LibreOffice headless."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        raise RuntimeError(
            "LibreOffice (soffice) is required to convert .docx files to vector PDF."
        )
    subprocess.run(
        [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(out_dir), str(docx_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    pdf_path = out_dir / f"{docx_path.stem}.pdf"
    if not pdf_path.exists():
        raise RuntimeError(f"LibreOffice failed to produce {pdf_path}")
    return pdf_path


def _extract_from_pdf(pdf_path: Path, page_index: int = 0) -> CadDocument:
    """Extract exact vector paths and text blocks from a PDF page."""
    doc = fitz.open(str(pdf_path))
    if page_index >= len(doc):
        raise IndexError(f"Page {page_index} out of range (total {len(doc)})")
    page = doc[page_index]
    rect = page.rect
    page_h = float(rect.height)
    page_w = float(rect.width)
    rot_mat = page.rotation_matrix if page.rotation else None

    def _pt(p: fitz.Point) -> tuple[float, float]:
        if rot_mat is not None:
            p = p * rot_mat
        return round(float(p.x), 4), round(page_h - float(p.y), 4)

    entities: list[CadEntity] = []

    # 1. Exact vector drawings (flip Y so CAD origin is bottom-left)
    for drawing in page.get_drawings():
        for item in drawing.get("items", []):
            kind = item[0]
            if kind == "l":  # line: ('l', p1, p2)
                x1, y1 = _pt(item[1])
                x2, y2 = _pt(item[2])
                entities.append(
                    CadEntity(type="line", layer="A-GEOM", x1=x1, y1=y1, x2=x2, y2=y2)
                )
            elif kind == "re":  # rect: ('re', rect, ...)
                r = item[1]
                p0 = _pt(fitz.Point(r.x0, r.y0))
                p1 = _pt(fitz.Point(r.x1, r.y0))
                p2 = _pt(fitz.Point(r.x1, r.y1))
                p3 = _pt(fitz.Point(r.x0, r.y1))
                entities.append(
                    CadEntity(
                        type="polyline",
                        layer="A-GEOM",
                        points=[[p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]], [p3[0], p3[1]]],
                        closed=True,
                    )
                )
            elif kind == "qu":  # quad: ('qu', quad)
                q = item[1]
                pts = [list(_pt(q.ul)), list(_pt(q.ur)), list(_pt(q.lr)), list(_pt(q.ll))]
                entities.append(
                    CadEntity(type="polyline", layer="A-GEOM", points=pts, closed=True)
                )
            elif kind == "c":  # cubic bezier -> approximate with 8-segment polyline
                p0, p1, p2, p3 = item[1], item[2], item[3], item[4]
                if rot_mat is not None:
                    p0, p1, p2, p3 = p0 * rot_mat, p1 * rot_mat, p2 * rot_mat, p3 * rot_mat
                pts: list[list[float]] = []
                for step in range(9):
                    t = step / 8.0
                    mt = 1.0 - t
                    bx = (mt**3) * p0.x + 3 * (mt**2) * t * p1.x + 3 * mt * (t**2) * p2.x + (t**3) * p3.x
                    by = (mt**3) * p0.y + 3 * (mt**2) * t * p1.y + 3 * mt * (t**2) * p2.y + (t**3) * p3.y
                    pts.append([round(float(bx), 4), round(page_h - float(by), 4)])
                entities.append(CadEntity(type="polyline", layer="A-GEOM", points=pts, closed=False))

    # 2. Exact text spans
    text_dict = page.get_text("dict")
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                txt = span.get("text", "").strip()
                if not txt:
                    continue
                x, y = span["origin"]
                tx, ty = _pt(fitz.Point(float(x), float(y)))
                size = float(span.get("size", 8.0))
                entities.append(
                    CadEntity(
                        type="text",
                        layer="A-TEXT",
                        text=txt,
                        x=tx,
                        y=ty,
                        height=round(max(size * 0.8, 1.0), 3),
                    )
                )

    # If PDF has no vector paths (scanned PDF), render to image and vectorize
    has_vectors = any(e.type != "text" for e in entities)
    if not has_vectors:
        pix = page.get_pixmap(dpi=200)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        elif pix.n == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        raster_doc = _vectorize_bgr_image(img, source_type="scanned_pdf", include_ocr=(len(entities) == 0))
        raster_doc.entities.extend(entities)
        return raster_doc

    return CadDocument(
        units="pt",
        width=round(page_w, 4),
        height=round(page_h, 4),
        source_type="vector_pdf",
        entities=entities,
    )


def _merge_collinear_and_dedup(lines: list[tuple[float, float, float, float]], tol: float = 3.0) -> list[tuple[float, float, float, float]]:
    """Filter tiny noise segments and deduplicate near-identical lines."""
    cleaned: list[tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in lines:
        if math.hypot(x2 - x1, y2 - y1) < 5.0:
            continue
        # Canonical endpoint order
        if (x1, y1) > (x2, y2):
            x1, y1, x2, y2 = x2, y2, x1, y1
        duplicate = False
        for cx1, cy1, cx2, cy2 in cleaned:
            if (
                math.hypot(x1 - cx1, y1 - cy1) < tol
                and math.hypot(x2 - cx2, y2 - cy2) < tol
            ):
                duplicate = True
                break
        if not duplicate:
            cleaned.append((x1, y1, x2, y2))
    return cleaned


_OCR_ENGINE = None


def _get_ocr_engine():
    """Lazy-load RapidOCR engine for extracting text from raster blueprints/PDFs."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _OCR_ENGINE = RapidOCR()
        except Exception:
            _OCR_ENGINE = False
    return _OCR_ENGINE if _OCR_ENGINE is not False else None


def _extract_ocr_entities(img: np.ndarray, img_h: int) -> list[CadEntity]:
    """Run offline OCR on a blueprint image and emit A-TEXT CadEntities in CAD coords."""
    ocr = _get_ocr_engine()
    if ocr is None:
        return []
    try:
        res, _ = ocr(img)
    except Exception:
        return []
    if not res:
        return []

    out: list[CadEntity] = []
    for box, text, score in res:
        if not text or float(score) < 0.45:
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        x_left = min(xs)
        cy_img = 0.5 * (min(ys) + max(ys))
        box_h = max(max(ys) - min(ys), 6.0)
        out.append(
            CadEntity(
                type="text",
                layer="A-TEXT",
                text=str(text).strip(),
                x=round(x_left, 2),
                y=round(float(img_h) - cy_img, 2),
                height=round(max(box_h * 0.75, 4.0), 2),
            )
        )
    return out


def _extract_thick_wall_entities(gray: np.ndarray, h: int, w: int) -> list[CadEntity]:
    """Extract crisp rectilinear structural walls from raster floorplans into closed A-WALL polylines."""
    dark = (gray < 208).astype(np.uint8) * 255
    # Directional morphological opening preserves straight H/V walls (>=4px thick) and erases short furniture/louver hatches
    min_len = max(14, int(min(h, w) * 0.022))
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 4))
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (4, min_len))
    opened = cv2.bitwise_or(cv2.morphologyEx(dark, cv2.MORPH_OPEN, kh), cv2.morphologyEx(dark, cv2.MORPH_OPEN, kv))

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
    clean = np.zeros_like(opened)
    kept_px = 0
    kept_comps = 0
    for i in range(1, n_labels):
        x, y, cw, ch, area = stats[i]
        if area < 100:
            continue
        # Drop brochure margin stripes spanning image borders
        if (y <= 3 or y + ch >= h - 3) and ch > h * 0.45 and cw < max(45, int(w * 0.05)):
            continue
        if (x <= 3 or x + cw >= w - 3) and cw > w * 0.45 and ch < max(45, int(h * 0.05)):
            continue
        clean[labels == i] = 255
        kept_px += int(area)
        kept_comps += 1

    ratio = kept_px / max(float(h * w), 1.0)
    if kept_comps < 3 or ratio < 0.004 or ratio > 0.35:
        return []

    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    eps = max(3.0, min(h, w) * 0.0045)
    walls: list[CadEntity] = []
    for cnt in contours:
        if abs(cv2.contourArea(cnt)) < 110.0:
            continue
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) < 3:
            continue
        pts = [[round(float(p[0][0]), 2), round(float(h - p[0][1]), 2)] for p in approx]
        for i in range(len(pts)):
            p_prev = pts[i - 1]
            p_curr = pts[i]
            if abs(p_curr[0] - p_prev[0]) <= 4.0:
                p_curr[0] = p_prev[0]
            if abs(p_curr[1] - p_prev[1]) <= 4.0:
                p_curr[1] = p_prev[1]
        walls.append(CadEntity(type="polyline", layer="A-WALL", points=pts, closed=True))
    return walls


def _vectorize_bgr_image(img: np.ndarray, source_type: str = "raster_image", include_ocr: bool = True) -> CadDocument:
    """Vectorize a raster CAD/blueprint image into clean walls, lines, circles, and OCR text."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()

    # Invert if light background (most CAD prints/PDFs are dark lines on white)
    if float(np.mean(gray)) > 127.0:
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8
        )
    else:
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, -8
        )

    entities: list[CadEntity] = []

    # 0. Structural filled wall polygons (A-WALL) for architectural raster floorplans
    entities.extend(_extract_thick_wall_entities(gray, h, w))

    # 1. Line Segment Detector (LSD) for crisp straight lines
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    detected = lsd.detect(gray)[0]
    raw_lines: list[tuple[float, float, float, float]] = []
    if detected is not None:
        for x1, y1, x2, y2 in np.asarray(detected, dtype=float).reshape(-1, 4):
            # Flip Y so CAD origin is bottom-left
            raw_lines.append((float(x1), float(h - y1), float(x2), float(h - y2)))

    for x1, y1, x2, y2 in _merge_collinear_and_dedup(raw_lines):
        entities.append(
            CadEntity(
                type="line",
                layer="A-GEOM",
                x1=round(x1, 2),
                y1=round(y1, 2),
                x2=round(x2, 2),
                y2=round(y2, 2),
            )
        )

    # 2. Circle detection via HoughCircles + strict 4-quadrant circumference verification
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, min(h, w) // 12),
        param1=100,
        param2=55,
        minRadius=8,
        maxRadius=max(12, min(h, w) // 5),
    )
    if circles is not None:
        dil_bin = cv2.dilate(binary, np.ones((5, 5), np.uint8), iterations=1)
        angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        for cx, cy, r in np.round(circles[0, :]).astype(float):
            xs = np.clip(np.round(cx + r * np.cos(angles)).astype(int), 0, w - 1)
            ys = np.clip(np.round(cy + r * np.sin(angles)).astype(int), 0, h - 1)
            hits = (dil_bin[ys, xs] > 0).astype(float)
            support = float(np.mean(hits))
            quad_min = min(float(np.mean(hits[q * 9:(q + 1) * 9])) for q in range(4))
            if support >= 0.78 and quad_min >= 0.60:
                entities.append(
                    CadEntity(
                        type="circle",
                        layer="A-GEOM",
                        cx=round(float(cx), 2),
                        cy=round(float(h - cy), 2),
                        r=round(float(r), 2),
                    )
                )

    # 3. Fallback contour polylines if LSD found very few lines
    if len(entities) < 3:
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.arcLength(cnt, False) < 20.0:
                continue
            approx = cv2.approxPolyDP(cnt, 2.0, True)
            if len(approx) >= 2:
                pts = [[round(float(p[0][0]), 2), round(float(h - p[0][1]), 2)] for p in approx]
                entities.append(CadEntity(type="polyline", layer="A-GEOM", points=pts, closed=True))

    # 4. OCR room/dimension labels (A-TEXT)
    if include_ocr:
        entities.extend(_extract_ocr_entities(img, h))

    return CadDocument(
        units="px",
        width=float(w),
        height=float(h),
        source_type=source_type,
        entities=entities,
    )


def extract_to_cad_ir(input_path: str | Path, page_index: int = 0) -> CadDocument:
    """Convert PDF, Word (.docx), or Image (PNG/JPG/BMP/TIFF) into CadDocument IR."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_from_pdf(path, page_index=page_index)
    if suffix in {".docx", ".doc"}:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = _convert_docx_to_pdf(path, Path(tmp))
            return _extract_from_pdf(pdf_path, page_index=page_index)
    if suffix in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Failed to decode image: {path}")
        return _vectorize_bgr_image(img, source_type="raster_image")

    raise ValueError(f"Unsupported input format: {suffix}")
