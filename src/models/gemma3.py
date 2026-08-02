from __future__ import annotations

from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image

from .base import BaseVLMWrapper


class Gemma3Wrapper(BaseVLMWrapper):
    model_type = "gemma3"

    def __init__(self, model_path, device, dtype, quantization="none"):
        if quantization not in {"none", None}:
            raise ValueError("Gemma quantization is not configured in this reproducibility package")
        model = AutoModelForImageTextToText.from_pretrained(
            model_path, torch_dtype=dtype, device_map={"": device.index or 0}
        )
        processor = AutoProcessor.from_pretrained(model_path)
        super().__init__(model, processor, device)

    def prepare_batch(self, images, texts, text_only=False):
        messages = []
        for image, text in zip(images, texts):
            content = []
            if not text_only:
                resized = image.convert("RGB").resize((896, 896), Image.Resampling.BILINEAR)
                content.append({"type": "image", "image": resized})
            content.append({"type": "text", "text": text})
            messages.append([{"role": "user", "content": content}])
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            padding=True,
            return_tensors="pt",
        )
        return {key: value.to(self.device) if hasattr(value, "to") else value for key, value in inputs.items()}

    def image_token_positions(self, input_ids, hidden_seq_len=None):
        candidate_ids = {
            self.tokenizer.convert_tokens_to_ids("<image>"),
            self.tokenizer.convert_tokens_to_ids("<image_soft_token>"),
            262144,
        }
        candidate_ids.discard(None)
        unknown_id = getattr(self.tokenizer, "unk_token_id", None)
        candidate_ids.discard(unknown_id)
        return [
            sorted({position for token_id in candidate_ids for position in (row == token_id).nonzero(as_tuple=True)[0].tolist()})
            for row in input_ids
        ]

    def logit_lens_components(self):
        language_model = self.model.language_model
        core = language_model.model if hasattr(language_model, "model") else language_model
        return core.norm, language_model.lm_head

    def visual_grid(self, inputs, span_length):
        if span_length != 256:
            raise ValueError(f"Gemma3 single-crop analysis expects 256 visual tokens, got {span_length}")
        return 16, 16
