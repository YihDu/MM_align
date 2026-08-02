from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch


class BaseVLMWrapper(ABC):
    model_type: str

    def __init__(self, model: torch.nn.Module, processor: Any, device: torch.device):
        self.model = model
        self.processor = processor
        self.device = device
        self.model.eval()

    @property
    def tokenizer(self):
        return self.processor.tokenizer

    @abstractmethod
    def prepare_batch(self, images, texts, text_only: bool = False):
        raise NotImplementedError

    def prepare_single(self, image, text: str):
        return self.prepare_batch([image], [text], text_only=False)

    @abstractmethod
    def image_token_positions(self, input_ids: torch.Tensor, hidden_seq_len: int | None = None):
        raise NotImplementedError

    @abstractmethod
    def logit_lens_components(self):
        raise NotImplementedError

    @abstractmethod
    def visual_grid(self, inputs: dict[str, Any], span_length: int) -> tuple[int, int]:
        raise NotImplementedError

    def forward_hidden(self, inputs):
        return self.model(**inputs, output_hidden_states=True, return_dict=True)

