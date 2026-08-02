from __future__ import annotations

import argparse
from pathlib import Path

from src.common.config import apply_overrides, load_config, save_config
from .distributed import run_distributed
from .plotting import plot_results


def parse_args():
    parser = argparse.ArgumentParser(description="Layer-wise multilingual hidden-state distance")
    parser.add_argument("--config", default="configs/hidden_state_distance.yaml")
    parser.add_argument("--model-path")
    parser.add_argument("--data-path")
    parser.add_argument("--output-dir")
    parser.add_argument("--dataset")
    parser.add_argument("--languages", help="Comma-separated language codes")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--noise-scale", type=float)
    parser.add_argument("--distributed", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--skip-experiment", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    languages = args.languages.split(",") if args.languages else None
    config = apply_overrides(load_config(args.config), {
        "model.path": args.model_path, "dataset.data_path": args.data_path,
        "dataset.name": args.dataset, "dataset.languages": languages,
        "output.directory": args.output_dir, "experiment.max_samples": args.max_samples,
        "experiment.batch_size": args.batch_size, "experiment.noise_scale": args.noise_scale,
        "experiment.distributed": args.distributed, "output.plot": args.plot,
    })
    output_dir = Path(config["output"]["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "config.yaml")
    if not args.skip_experiment:
        count = run_distributed(config)
        print(f"Merged {count} records into {output_dir / 'merged_results.jsonl'}")
    results = output_dir / "merged_results.jsonl"
    if config["output"].get("plot", True):
        if not results.exists():
            raise FileNotFoundError(f"Cannot plot missing results: {results}")
        plot_results(results, output_dir / "figures")


if __name__ == "__main__":
    main()

