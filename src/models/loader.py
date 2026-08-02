from __future__ import annotations

import torch


def resolve_dtype(name: str):
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    try:
        return mapping[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype: {name}") from exc


def load_model(config: dict, device_id: int = 0):
    model_type = config["type"].lower()
    model_path = config["path"]
    dtype = resolve_dtype(config.get("dtype", "float16"))
    quantization = config.get("quantization", "none")
    device_setting = config.get("device")
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")

    kwargs = dict(model_path=model_path, device=device, dtype=dtype, quantization=quantization)
    if model_type == "llava":
        from .llava import LlavaWrapper
        return LlavaWrapper(**kwargs, device_setting=device_setting)
    if model_type in {"qwen", "qwen3vl", "qwen2.5vl"}:
        from .qwen_vl import QwenVLWrapper
        return QwenVLWrapper(**kwargs)
    if model_type in {"gemma", "gemma3"}:
        from .gemma3 import Gemma3Wrapper
        return Gemma3Wrapper(**kwargs)
    raise ValueError(f"Unsupported model type: {model_type}")
