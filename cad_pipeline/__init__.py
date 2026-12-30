"""Task-specific PDF/Image/Word to DXF & CAD Chat-Fix pipeline."""

from cad_pipeline.schema import CadDocument, CadEntity, CadPatch, PatchOp
from cad_pipeline.extractor import extract_to_cad_ir
from cad_pipeline.dxf_builder import build_dxf_from_ir, load_dxf_to_ir
from cad_pipeline.diff_engine import compare_image_and_dxf
from cad_pipeline.chat_fixer import apply_chat_fix, parse_chat_fix_command

__all__ = [
    "CadDocument",
    "CadEntity",
    "CadPatch",
    "PatchOp",
    "extract_to_cad_ir",
    "build_dxf_from_ir",
    "load_dxf_to_ir",
    "compare_image_and_dxf",
    "apply_chat_fix",
    "parse_chat_fix_command",
]
