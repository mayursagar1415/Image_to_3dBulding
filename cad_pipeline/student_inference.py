"""Student CAD/DXF Model inference wrapper with strict domain guard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cad_pipeline.chat_fixer import apply_chat_fix, is_cad_related, REFUSAL_MESSAGE


class CadStudentAssistant:
    """Loads a distilled Student LoRA model (if available) or falls back to deterministic parser."""

    def __init__(self, adapter_dir: str | Path | None = None) -> None:
        self.adapter_dir = Path(adapter_dir) if adapter_dir else None
        self.model = None
        self.processor = None

    def load(self) -> bool:
        """Lazy-load the fine-tuned Student model from disk/Drive."""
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

    def chat_fix(
        self,
        dxf_path: str | Path,
        user_message: str,
        ref_image_path: str | Path | None = None,
        diff_report: dict[str, Any] | None = None,
        output_dxf_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Execute a strictly CAD/DXF-only chat fix."""
        if not is_cad_related(user_message):
            return {"status": "refused", "message": REFUSAL_MESSAGE}

        if self.model is not None and self.processor is not None and ref_image_path:
            import json
            from PIL import Image

            img = Image.open(ref_image_path).convert("RGB")
            prompt_text = (
                f"Diff report: {json.dumps(diff_report or {})}. "
                f"User request: {user_message}"
            )
            messages = [
                {
                    "role": "system",
                    "content": "You are a strictly task-specific CAD/DXF model. Output valid CadPatch JSON only.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": prompt_text},
                    ],
                },
            ]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=[img], return_tensors="pt").to(self.model.device)
            gen_ids = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
            trimmed = gen_ids[:, inputs.input_ids.shape[1]:]
            out_text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
            return apply_chat_fix(
                dxf_path=dxf_path,
                chat_prompt=user_message,
                output_dxf_path=output_dxf_path,
                diff_report=diff_report,
                patches_json=out_text,
            )

        return apply_chat_fix(
            dxf_path=dxf_path,
            chat_prompt=user_message,
            output_dxf_path=output_dxf_path,
            diff_report=diff_report,
        )
