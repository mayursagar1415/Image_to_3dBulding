"""Multi-Teacher Distillation & Task-Specific Student CAD/DXF Trainer (Colab GPU)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import cv2
import ezdxf
import numpy as np


SYSTEM_PROMPT = (
    "You are a strictly task-specific CAD and DXF engineering model. "
    "You ONLY perform CAD/DXF analysis, vector layer classification, PNG-vs-DXF diff diagnosis, "
    "and DXF JSON patch generation. Refuse any non-CAD/DXF request."
)

NON_CAD_REFUSAL = (
    "Refused: This model is strictly scoped to CAD and DXF analysis, conversion, "
    "diffing, and editing. Non-CAD requests are not supported."
)


def generate_synthetic_cad_pair(out_dir: Path, idx: int) -> dict[str, Any]:
    """Generate a synthetic CAD drawing (PNG + DXF + deliberate diff + ground-truth fix)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = 512, 512
    img = np.full((h, w, 3), 255, dtype=np.uint8)

    # Random rectangle room + door/circle
    x0, y0 = random.randint(50, 120), random.randint(50, 120)
    x1, y1 = random.randint(320, 440), random.randint(320, 440)
    cx, cy, r = (x0 + x1) // 2, (y0 + y1) // 2, random.randint(25, 55)

    # Draw complete reference PNG (black lines on white)
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 0), 2)
    cv2.circle(img, (cx, cy), r, (0, 0, 0), 2)

    png_path = out_dir / f"sample_{idx:04d}.png"
    cv2.imwrite(str(png_path), img)

    # Create DXF with a deliberate missing top wall (to simulate PNG vs DXF diff)
    # Note: CAD Y is flipped relative to image Y (cad_y = h - img_y)
    cad_y_top = h - y0
    cad_y_bot = h - y1
    cad_cy = h - cy

    dxf = ezdxf.new("R2010", setup=True)
    msp = dxf.modelspace()
    dxf.layers.add("A-WALL", color=7)
    dxf.layers.add("A-GEOM", color=5)

    # Bottom, Left, Right walls present; Top wall MISSING
    msp.add_line((x0, cad_y_bot), (x1, cad_y_bot), dxfattribs={"layer": "A-WALL"})
    msp.add_line((x0, cad_y_bot), (x0, cad_y_top), dxfattribs={"layer": "A-WALL"})
    msp.add_line((x1, cad_y_bot), (x1, cad_y_top), dxfattribs={"layer": "A-WALL"})
    msp.add_circle((cx, cad_cy), radius=r, dxfattribs={"layer": "A-GEOM"})

    dxf_path = out_dir / f"sample_{idx:04d}.dxf"
    dxf.saveas(str(dxf_path))

    diff_summary = {
        "missing_in_dxf": [{"x": x0, "y": y0 - 2, "w": x1 - x0, "h": 4}],
        "extra_in_dxf": [],
    }
    target_patch = {
        "patches": [
            {
                "op": "add_line",
                "params": {
                    "x1": float(x0),
                    "y1": float(cad_y_top),
                    "x2": float(x1),
                    "y2": float(cad_y_top),
                    "layer": "A-WALL",
                },
                "reason": "Restore missing top wall detected in PNG-DXF diff",
            }
        ]
    }

    return {
        "image_path": str(png_path),
        "dxf_path": str(dxf_path),
        "prompt": (
            f"Diff report: {json.dumps(diff_summary)}. "
            "User request: Fix the missing top wall in the DXF to match the PNG."
        ),
        "target_json": json.dumps(target_patch),
    }


def build_refusal_examples() -> list[dict[str, str]]:
    """Build strict domain-boundary refusal examples ('Nothing Extra and Nothing Less')."""
    off_topic = [
        "Write a poem about the ocean.",
        "What is the capital of France?",
        "Write a Python web scraper for news.",
        "Summarize the history of Rome.",
        "Give me a recipe for pasta.",
        "How do I invest in stocks?",
    ]
    return [{"prompt": q, "target_json": NON_CAD_REFUSAL} for q in off_topic]


def build_training_dataset(output_jsonl: str | Path, num_samples: int = 200) -> Path:
    """Create a JSONL dataset of CAD/DXF fix pairs + strict non-CAD refusals."""
    out = Path(output_jsonl)
    data_dir = out.parent / "synthetic_cad"
    records: list[dict[str, Any]] = []

    for i in range(num_samples):
        rec = generate_synthetic_cad_pair(data_dir, i)
        records.append(
            {
                "system": SYSTEM_PROMPT,
                "image_path": rec["image_path"],
                "user": rec["prompt"],
                "assistant": rec["target_json"],
                "task": "cad_diff_fix",
            }
        )

    for ref in build_refusal_examples() * max(1, num_samples // 20):
        records.append(
            {
                "system": SYSTEM_PROMPT,
                "image_path": None,
                "user": ref["prompt"],
                "assistant": ref["target_json"],
                "task": "domain_refusal",
            }
        )

    random.shuffle(records)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return out
