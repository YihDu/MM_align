from __future__ import annotations

import torch
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration

from .base import BaseVLMWrapper


class LlavaWrapper(BaseVLMWrapper):
    model_type = "llava"

    def __init__(self, model_path, device, dtype, quantization="none", device_setting=None):
        load_kwargs = {"torch_dtype": dtype, "low_cpu_mem_usage": True}
        if quantization in {"4bit", "int8"}:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=quantization == "4bit", load_in_8bit=quantization == "int8"
            )
            load_kwargs["device_map"] = "auto" if device_setting == "auto" else {"": device.index or 0}
        else:
            load_kwargs["device_map"] = "auto" if device_setting == "auto" else {"": str(device)}
        model = LlavaForConditionalGeneration.from_pretrained(model_path, **load_kwargs)
        processor = AutoProcessor.from_pretrained(model_path)
        processor.tokenizer.padding_side = "left"
        super().__init__(model, processor, device)

    def prepare_batch(self, images, texts, text_only=False):
        prompts = []
        for text in texts:
            clean = text.replace("<image>", "").strip()
            prefix = "USER: <image>\n" if not text_only else "USER: "
            prompts.append(f"{prefix}{clean} ASSISTANT:")
        inputs = self.processor(
            text=prompts,
            images=None if text_only else images,
            padding=True,
            truncation=True,
            max_length=2048,
            return_tensors="pt",
        )
        return inputs.to(self.model.device)

    def image_token_positions(self, input_ids, hidden_seq_len=None):
        image_id = self.tokenizer.convert_tokens_to_ids("<image>")
        result = []
        for row in input_ids:
            placeholders = (row == image_id).nonzero(as_tuple=True)[0].tolist()
            if not placeholders:
                result.append([])
                continue
            start = placeholders[0]
            expanded = 576
            if hidden_seq_len is not None:
                expanded = hidden_seq_len - row.shape[0] + len(placeholders)
            result.append(list(range(start, start + expanded)))
        return result

    def logit_lens_components(self):
        language_model = self.model.language_model
        core = language_model.model if hasattr(language_model, "model") else language_model
        norm = core.norm
        head = getattr(language_model, "lm_head", getattr(self.model, "lm_head", None))
        if head is None:
            raise AttributeError("Cannot find LLaVA language-model head")
        return norm, head

    def visual_grid(self, inputs, span_length):
        if span_length != 576:
            raise ValueError(f"LLaVA-1.5 expects 576 visual tokens, got {span_length}")
        return 24, 24
