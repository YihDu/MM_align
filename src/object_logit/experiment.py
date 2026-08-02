from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.datasets.coco_object import COCOObjectCaptionDataset, create_object_filter
from .label_matching import load_bilingual_labels, token_matches_class, topk_matches_class
from .logit_lens import decode_positions
from .patch_mapping import map_patches_to_categories, transform_for_model
from .visualization import save_patch_debug


PROMPT_TEMPLATES = {
    "original": "Describe the image.",
    "caption_check_en": "Please determine if the following description accurately describes the content of the image. Description: {caption}",
    "caption_check_th": "Please determine if the following Thai description accurately describes the content of the image. Description: {caption}",
    "caption_check_multi": "Please evaluate the following description against the image content.\nDescription: {caption}\nDoes this description accurately describe the image? Answer Yes or No.",
}


def build_prompt(captions, template, use_all, caption_index):
    if not captions:
        raise ValueError("Image has no captions")
    caption = ". ".join(captions) if use_all else captions[caption_index]
    return PROMPT_TEMPLATES[template].format(caption=caption), caption


class ObjectLogitExperiment:
    def __init__(self, wrapper, config, output_dir, logger):
        self.wrapper = wrapper
        self.config = config
        self.output_dir = Path(output_dir)
        self.logger = logger
        root = Path(__file__).resolve().parents[2]
        self.en_to_cn = load_bilingual_labels(root / "assets" / "label_bilingual.json")
        self.norm, self.lm_head = wrapper.logit_lens_components()

    def run(self):
        data_cfg = self.config["dataset"]
        exp_cfg = self.config["experiment"]
        filter_fn = create_object_filter(
            data_cfg["max_annotations"], data_cfg["area_min"], data_cfg["area_max"],
            data_cfg.get("require_unique_category", True),
        )
        dataset = COCOObjectCaptionDataset(
            data_cfg["data_dir"], data_cfg["split"], data_cfg["instances"], data_cfg["captions"],
            filter_fn=filter_fn, limit=exp_cfg["num_images"],
        )
        (self.output_dir / "filtered_image_ids.txt").write_text(
            "".join(f"{image_id}\n" for image_id in dataset.image_ids), encoding="utf-8"
        )
        per_image = {}
        rate_rows = []
        results_path = self.output_dir / "results.jsonl"
        with results_path.open("w", encoding="utf-8") as output:
            for index in tqdm(range(len(dataset)), desc="Object logit lens"):
                row = self._analyze_image(dataset[index], index)
                if row is None:
                    continue
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                per_image[str(row["image_id"])] = row["summary"]
                rate_rows.append(row["summary"]["consistency_rates"])
        if not rate_rows:
            raise RuntimeError("No image produced a valid object-patch analysis")
        rates = np.asarray(rate_rows)
        summary = {
            "num_images": len(rate_rows),
            "num_layers": rates.shape[1],
            "mean_consistency_per_layer": rates.mean(axis=0).tolist(),
            "std_consistency_per_layer": rates.std(axis=0).tolist(),
            "overall_mean": float(rates.mean()),
            "image_summaries": per_image,
        }
        with (self.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
        return summary

    @torch.inference_mode()
    def _analyze_image(self, sample, sample_index):
        exp_cfg = self.config["experiment"]
        prompt, caption = build_prompt(
            sample["captions"], exp_cfg["prompt_template"], exp_cfg["use_all_captions"], exp_cfg["caption_index"]
        )
        inputs = self.wrapper.prepare_single(sample["image"], prompt)
        outputs = self.wrapper.forward_hidden(inputs)
        hidden_states = outputs.hidden_states
        spans = self.wrapper.image_token_positions(inputs["input_ids"], hidden_states[0].shape[1])
        if not spans or not spans[0]:
            self.logger.warning("No visual tokens for image %s", sample["image_id"])
            return None
        visual_positions = spans[0]
        grid_height, grid_width = self.wrapper.visual_grid(inputs, len(visual_positions))
        processed_image, annotations = transform_for_model(
            sample["image"], sample["annotations"], self.wrapper.model_type
        )
        patch_mapping = map_patches_to_categories(processed_image, annotations, grid_height, grid_width)
        valid_mapping = {index: category for index, category in patch_mapping.items() if index < len(visual_positions)}
        if not valid_mapping:
            self.logger.warning("No mapped object patches for image %s", sample["image_id"])
            return None
        if exp_cfg.get("debug_bbox") and sample_index < 3:
            save_patch_debug(
                processed_image, annotations, valid_mapping, grid_height, grid_width,
                self.output_dir / "debug" / f"{sample['image_id']}.png",
            )
        selected_positions = [visual_positions[index] for index in valid_mapping]
        layers = {}
        consistency_rates = []
        category_counts: dict[str, dict[str, int]] = {}
        for layer_index, hidden_state in enumerate(hidden_states):
            decoded = decode_positions(
                hidden_state, self.norm, self.lm_head, self.wrapper.tokenizer,
                selected_positions, exp_cfg["top_k"],
            )
            matches = 0
            for patch_index, category in valid_mapping.items():
                position = visual_positions[patch_index]
                token_info = decoded[position]
                token_info["patch_index"] = patch_index
                token_info["target_category"] = category
                token_info["matches_class"] = topk_matches_class(token_info["topk_tokens"], category, self.en_to_cn)
                token_info["top1_match"] = token_matches_class(token_info["top_token"], category, self.en_to_cn)
                matches += int(token_info["matches_class"])
                stats = category_counts.setdefault(category, {"matches": 0, "total": 0})
                stats["total"] += 1
                stats["matches"] += int(token_info["matches_class"])
            consistency_rates.append(matches / len(decoded))
            layers[str(layer_index)] = decoded
        category_rates = {name: values["matches"] / values["total"] for name, values in category_counts.items()}
        return {
            "image_id": sample["image_id"], "class_names": sample["class_names"], "caption": caption,
            "prompt": prompt, "grid": [grid_height, grid_width], "layers": layers,
            "summary": {"consistency_rates": consistency_rates, "category_consistency": category_rates},
        }

