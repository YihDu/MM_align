from __future__ import annotations

from copy import deepcopy

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


def transform_for_model(image: Image.Image, annotations: list[dict], model_type: str):
    width, height = image.size
    annotations = deepcopy(annotations)
    if model_type == "qwen3vl":
        return image, annotations
    if model_type == "llava":
        target = 336
        scale = target / max(width, height)
        resized_width, resized_height = int(width * scale), int(height * scale)
        left, top = (target - resized_width) // 2, (target - resized_height) // 2
        resized = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
        processed = Image.new("RGB", (target, target), "black")
        processed.paste(resized, (left, top))
        _scale_annotations(annotations, scale, scale, left, top, target, target)
        return processed, annotations
    if model_type == "gemma3":
        target = 896
        _scale_annotations(annotations, target / width, target / height, 0, 0, target, target)
        return image.resize((target, target), Image.Resampling.BILINEAR), annotations
    raise ValueError(f"Unsupported model type for patch mapping: {model_type}")


def _scale_annotations(annotations, scale_x, scale_y, offset_x, offset_y, max_width, max_height):
    for annotation in annotations:
        x, y, width, height = annotation["bbox"]
        x = x * scale_x + offset_x
        y = y * scale_y + offset_y
        width, height = width * scale_x, height * scale_y
        x2, y2 = min(max_width, x + width), min(max_height, y + height)
        annotation["bbox"] = [max(0, x), max(0, y), max(0, x2 - x), max(0, y2 - y)]
        transformed = []
        for polygon in annotation.get("segmentation", []):
            if not isinstance(polygon, list):
                continue
            points = []
            for index in range(0, len(polygon), 2):
                points.extend([
                    min(max_width, max(0, polygon[index] * scale_x + offset_x)),
                    min(max_height, max(0, polygon[index + 1] * scale_y + offset_y)),
                ])
            transformed.append(points)
        annotation["segmentation"] = transformed


def map_patches_to_categories(image, annotations, grid_height, grid_width):
    width, height = image.size
    patch_width, patch_height = width / grid_width, height / grid_height
    mapping: dict[int, str] = {}
    for annotation in annotations:
        category = annotation.get("category_name", str(annotation.get("category_id", "")))
        segmentation = annotation.get("segmentation")
        if not segmentation or not isinstance(segmentation, list) or not isinstance(segmentation[0], list):
            x, y, box_width, box_height = annotation["bbox"]
            segmentation = [[x, y, x + box_width, y, x + box_width, y + box_height, x, y + box_height]]
        try:
            object_rle = mask_utils.frPyObjects(segmentation, height, width)
        except Exception:
            x, y, box_width, box_height = annotation["bbox"]
            object_rle = mask_utils.frPyObjects(
                [[x, y, x + box_width, y, x + box_width, y + box_height, x, y + box_height]], height, width
            )
        for row in range(grid_height):
            for column in range(grid_width):
                patch_index = row * grid_width + column
                if patch_index in mapping:
                    continue
                x, y = column * patch_width, row * patch_height
                polygon = [[x, y, x + patch_width, y, x + patch_width, y + patch_height, x, y + patch_height]]
                patch_rle = mask_utils.frPyObjects(polygon, height, width)
                crowd = np.zeros(len(object_rle), dtype=np.uint8)
                if mask_utils.iou(patch_rle, object_rle, crowd)[0].any():
                    mapping[patch_index] = category
    return mapping

