"""Task-Specific CAD-to-3D Python Code Student Model wrapper ('Nothing Extra and Nothing Less')."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from cad_pipeline.chat_fixer import is_cad_related
from dxf_to_3d.photoreal_home import extract_photoreal_spec_from_dxf


CAD_3D_REFUSAL = (
    "Refused: This model is strictly scoped to CAD/DXF-to-3D Python code generation "
    "and architectural 3D modeling. Non-CAD/3D requests are not supported."
)


class CadTo3dCodeStudent:
    """Generates executable Python 3D Home Builder scripts from DXF/CAD plans."""

    def __init__(self, adapter_dir: str | Path | None = None) -> None:
        self.adapter_dir = Path(adapter_dir) if adapter_dir else None
        self.model = None
        self.processor = None

    def load(self) -> bool:
        if not self.adapter_dir or not self.adapter_dir.exists():
            return False
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            base_id = "Qwen/Qwen2.5-VL-3B-Instruct"
            self.processor = AutoProcessor.from_pretrained(str(self.adapter_dir))
            base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                base_id,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
            )
            self.model = PeftModel.from_pretrained(base, str(self.adapter_dir))
            self.model.eval()
            return True
        except Exception:
            self.model = None
            return False

    def generate_3d_python_code(
        self,
        dxf_path: str | Path,
        user_request: str = "Generate Python 3D Home builder code for this CAD floorplan.",
        preview_image_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Generate syntax-verified Python 3D Home code (or refuse non-CAD/3D requests)."""
        if not is_cad_related(user_request) and "3d" not in user_request.lower() and "home" not in user_request.lower():
            return {"status": "refused", "message": CAD_3D_REFUSAL}

        if self.model is not None and self.processor is not None and preview_image_path:
            from PIL import Image
            spec = extract_photoreal_spec_from_dxf(dxf_path)
            img = Image.open(preview_image_path).convert("RGB")
            prompt_text = (
                f"DXF summary: width={spec.width}m, depth={spec.depth}m, floors={len(spec.floors)}. "
                f"{user_request}"
            )
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a strictly task-specific CAD-to-3D Python Code Generation model. "
                        "Output ONLY valid executable Python code using PhotorealHouseSpec and build_photoreal_house."
                    ),
                },
                {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt_text}]},
            ]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=[img], return_tensors="pt").to(self.model.device)
            gen_ids = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
            code = self.processor.batch_decode(gen_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
            code = code.removeprefix("```python").removeprefix("```").removesuffix("```").strip()
            try:
                ast.parse(code)
                return {"status": "ok", "source": "student_lora", "python_code": code}
            except SyntaxError:
                pass

        # Deterministic precision fallback via PhotorealHouseSpec
        spec = extract_photoreal_spec_from_dxf(dxf_path)
        code = spec.to_python_code()
        ast.parse(code)
        return {"status": "ok", "source": "photoreal_dsl", "python_code": code, "spec": spec.to_dict()}
