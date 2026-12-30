"""End-to-end verification tests for PDF_TO_DXF pipeline, Diff Engine, and CAD Chat-Fix."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import ezdxf
import pymupdf as fitz
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cad_pipeline import (
    apply_chat_fix,
    build_dxf_from_ir,
    compare_image_and_dxf,
    extract_to_cad_ir,
)
from cad_pipeline.student_inference import CadStudentAssistant
from training.distill_and_train import build_training_dataset


def test_png_to_dxf_and_chat_fix() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        w, h = 400, 400
        img = np.full((h, w, 3), 255, dtype=np.uint8)
        cv2.rectangle(img, (60, 60), (340, 340), (0, 0, 0), 2)
        cv2.circle(img, (200, 200), 45, (0, 0, 0), 2)
        png_path = tmp_dir / "drawing.png"
        cv2.imwrite(str(png_path), img)

        # 1. Convert PNG -> DXF
        ir = extract_to_cad_ir(png_path)
        assert len(ir.entities) >= 4, f"Expected >= 4 entities, got {len(ir.entities)}"
        dxf_path = build_dxf_from_ir(ir, tmp_dir / "drawing.dxf")
        dxf_doc = ezdxf.readfile(str(dxf_path))
        assert not dxf_doc.audit().has_errors

        rep = compare_image_and_dxf(png_path, dxf_path, overlay_out=tmp_dir / "overlay.png")
        assert rep.iou > 0.70, f"Expected high IoU on PNG->DXF, got {rep.iou}"

        # 2. Create broken DXF (missing top wall: y = 400 - 60 = 340) and fix via chat
        broken_dxf = tmp_dir / "broken.dxf"
        d = ezdxf.new("R2010", setup=True)
        msp = d.modelspace()
        d.layers.add("A-WALL", color=7)
        msp.add_line((60, 60), (340, 60), dxfattribs={"layer": "A-WALL"})
        msp.add_line((60, 60), (60, 340), dxfattribs={"layer": "A-WALL"})
        msp.add_line((340, 60), (340, 340), dxfattribs={"layer": "A-WALL"})
        msp.add_circle((200, 200), radius=45, dxfattribs={"layer": "A-WALL"})
        d.saveas(str(broken_dxf))

        rep_broken = compare_image_and_dxf(png_path, broken_dxf)
        assert rep_broken.missing_count >= 1

        fixed_dxf = tmp_dir / "fixed.dxf"
        res = apply_chat_fix(
            broken_dxf,
            "add line from 60,340 to 340,340 on A-WALL",
            output_dxf_path=fixed_dxf,
        )
        assert res["status"] == "ok"
        rep_fixed = compare_image_and_dxf(png_path, fixed_dxf)
        assert rep_fixed.iou > rep_broken.iou, f"IoU did not improve: {rep_broken.iou} -> {rep_fixed.iou}"


def test_vector_pdf_to_dxf() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        pdf_path = tmp_dir / "vec.pdf"
        doc = fitz.open()
        page = doc.new_page(width=300, height=300)
        page.draw_rect(fitz.Rect(40, 40, 260, 260), color=(0, 0, 0), width=1.5)
        page.draw_line((40, 40), (260, 260), color=(0, 0, 0), width=1.5)
        page.insert_text((50, 30), "3000 mm", fontsize=10)
        doc.save(str(pdf_path))
        doc.close()

        ir = extract_to_cad_ir(pdf_path)
        assert ir.source_type == "vector_pdf"
        assert any(e.type == "text" and "3000" in (e.text or "") for e in ir.entities)
        dxf_path = build_dxf_from_ir(ir, tmp_dir / "vec.dxf")
        rep = compare_image_and_dxf(pdf_path, dxf_path)
        assert rep.iou > 0.85, f"Expected vector PDF->DXF IoU > 0.85, got {rep.iou}"


def test_strict_cad_only_guard_and_dataset() -> None:
    assistant = CadStudentAssistant()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        dxf_path = tmp_dir / "dummy.dxf"
        ezdxf.new("R2010", setup=True).saveas(str(dxf_path))

        refused = assistant.chat_fix(dxf_path, "Write a poem about cats and dogs")
        assert refused["status"] == "refused"

        ds_path = build_training_dataset(tmp_dir / "train.jsonl", num_samples=10)
        lines = ds_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) >= 10
        first = json.loads(lines[0])
        assert "system" in first and "user" in first and "assistant" in first


if __name__ == "__main__":
    test_png_to_dxf_and_chat_fix()
    test_vector_pdf_to_dxf()
    test_strict_cad_only_guard_and_dataset()
    print("ALL TESTS PASSED")
