from __future__ import annotations

import argparse
from pathlib import Path

from src.common.config import apply_overrides, load_config, save_config
from src.common.logging_utils import create_logger
from src.common.seed import seed_everything
from src.models import load_model
from .experiment import ObjectLogitExperiment


def parse_args():
    parser = argparse.ArgumentParser(description="Object-region logit-lens consistency")
    parser.add_argument("--config", default="configs/object_logit_consistency.yaml")
    parser.add_argument("--model-path")
    parser.add_argument("--data-path")
    parser.add_argument("--output-dir")
    parser.add_argument("--num-images", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--debug-bbox", action=argparse.BooleanOptionalAction, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    config = apply_overrides(load_config(args.config), {
        "model.path": args.model_path, "dataset.data_dir": args.data_path,
        "output.directory": args.output_dir, "experiment.num_images": args.num_images,
        "experiment.top_k": args.top_k, "experiment.debug_bbox": args.debug_bbox,
    })
    output_dir = Path(config["output"]["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "config.yaml")
    seed_everything(config.get("seed", 42))
    logger = create_logger("object_logit", output_dir)
    wrapper = load_model(config["model"])
    summary = ObjectLogitExperiment(wrapper, config, output_dir, logger).run()
    logger.info("Finished: %s images, overall consistency %.6f", summary["num_images"], summary["overall_mean"])


if __name__ == "__main__":
    main()

