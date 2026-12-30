"""CLI for PDF/Image/Word -> DXF conversion, PNG-DXF diffing, and CAD Chat-Fix."""

from __future__ import annotations

import argparse
import json
import sys

from cad_pipeline.chat_fixer import apply_chat_fix
from cad_pipeline.diff_engine import compare_image_and_dxf
from cad_pipeline.dxf_builder import build_dxf_from_ir
from cad_pipeline.extractor import extract_to_cad_ir


def main() -> int:
    parser = argparse.ArgumentParser(description="Task-Specific CAD/DXF CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert", help="Convert PDF, Word (.docx), or Image to DXF")
    p_conv.add_argument("-i", "--input", required=True, help="Input file (.pdf, .docx, .png, .jpg)")
    p_conv.add_argument("-o", "--output", required=True, help="Output .dxf path")
    p_conv.add_argument("--page", type=int, default=0, help="PDF page index (0-based)")

    p_diff = sub.add_parser("diff", help="Compare reference PNG/PDF against DXF")
    p_diff.add_argument("-r", "--ref", required=True, help="Reference PNG or PDF")
    p_diff.add_argument("-d", "--dxf", required=True, help="DXF file to check")
    p_diff.add_argument("--overlay", default=None, help="Optional overlay PNG output path")

    p_fix = sub.add_parser("fix", help="Fix DXF via natural-language CAD chat command")
    p_fix.add_argument("-d", "--dxf", required=True, help="Input DXF file")
    p_fix.add_argument("-m", "--message", required=True, help="Chat instruction (CAD/DXF only)")
    p_fix.add_argument("-o", "--output", default=None, help="Output DXF path (defaults to in-place)")

    args = parser.parse_args()

    if args.cmd == "convert":
        ir = extract_to_cad_ir(args.input, page_index=args.page)
        snap = 0.0 if ir.source_type == "vector_pdf" else 1.5
        out = build_dxf_from_ir(ir, args.output, snap_tolerance=snap)
        print(json.dumps({"status": "ok", "output_dxf": str(out), "entities": len(ir.entities)}, indent=2))
        return 0

    if args.cmd == "diff":
        rep = compare_image_and_dxf(args.ref, args.dxf, overlay_out=args.overlay)
        print(json.dumps(rep.to_dict(), indent=2))
        return 0

    if args.cmd == "fix":
        res = apply_chat_fix(args.dxf, args.message, output_dxf_path=args.output)
        print(json.dumps(res, indent=2))
        return 0 if res.get("status") == "ok" else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
