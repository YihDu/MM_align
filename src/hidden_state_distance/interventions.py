from __future__ import annotations

import torch


MODES = ("normal", "pure_text", "noise")


def prepare_intervened_inputs(wrapper, batch, mode: str, noise_scale: float = 5.0):
    if mode not in MODES:
        raise ValueError(f"Unknown intervention mode: {mode}")
    text_only = mode == "pure_text"
    inputs = wrapper.prepare_batch(batch["images"], batch["texts"], text_only=text_only)
    if mode == "noise":
        if "pixel_values" not in inputs or inputs["pixel_values"] is None:
            raise KeyError("Noise intervention requires a pixel_values input")
        pixels = inputs["pixel_values"]
        if isinstance(pixels, torch.Tensor):
            inputs["pixel_values"] = pixels + torch.randn_like(pixels) * noise_scale
        elif isinstance(pixels, list):
            inputs["pixel_values"] = [
                item + torch.randn_like(item) * noise_scale if isinstance(item, torch.Tensor) else item
                for item in pixels
            ]
        else:
            raise TypeError(f"Unsupported pixel_values type: {type(pixels)!r}")
    if text_only and any(key in inputs for key in ("pixel_values", "image_grid_thw")):
        raise RuntimeError("Pure-text preparation unexpectedly retained visual inputs")
    return inputs

