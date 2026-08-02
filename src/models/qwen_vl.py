from __future__ import annotations

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from .base import BaseVLMWrapper


class QwenVLWrapper(BaseVLMWrapper):
    model_type = "qwen3vl"

    def __init__(self, model_path, device, dtype, quantization="none"):
        if quantization not in {"none", None}:
            raise ValueError("Qwen quantization is not configured in this reproducibility package")
        model = AutoModelForImageTextToText.from_pretrained(
            model_path, torch_dtype=dtype, device_map={"": device.index or 0}
        )
        processor = AutoProcessor.from_pretrained(model_path)
        processor.tokenizer.padding_side = "left"
        super().__init__(model, processor, device)

    def prepare_batch(self, images, texts, text_only=False):
        messages = []
        for image, text in zip(images, texts):
            content = []
            if not text_only:
                content.append({"type": "image", "image": image})
            content.append({"type": "text", "text": text})
            messages.append([{"role": "user", "content": content}])
        rendered = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in messages]
        if text_only:
            image_inputs = None
        else:
            from qwen_vl_utils import process_vision_info
            image_inputs, _ = process_vision_info(messages)
        inputs = self.processor(text=rendered, images=image_inputs, padding=True, return_tensors="pt")
        return inputs.to(self.device)

    def image_token_positions(self, input_ids, hidden_seq_len=None):
        image_pad_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        return [(row == image_pad_id).nonzero(as_tuple=True)[0].tolist() for row in input_ids]

    def logit_lens_components(self):
        language_model = getattr(self.model, "language_model", getattr(self.model, "model", None))
        norm = getattr(language_model, "norm", None)
        if norm is None and hasattr(language_model, "model"):
            norm = language_model.model.norm
        head = getattr(self.model, "lm_head", getattr(language_model, "lm_head", None))
        if norm is None or head is None:
            raise AttributeError("Cannot find Qwen language-model norm/head")
        return norm, head

    def visual_grid(self, inputs, span_length):
        grid = inputs.get("image_grid_thw")
        if grid is None:
            raise ValueError("Qwen inputs do not contain image_grid_thw")
        _, height, width = grid[0].tolist()
        vision_config = self.model.config.vision_config
        merge = getattr(vision_config, "spatial_merge_size", 2)
        shape = height // merge, width // merge
        if shape[0] * shape[1] != span_length:
            raise ValueError(f"Qwen visual grid {shape} does not match token span {span_length}")
        return shape

