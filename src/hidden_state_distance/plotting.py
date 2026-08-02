from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


METRICS = [
    "dist_semantic", "dist_modality_impact", "dist_cross_align_normal",
    "dist_cross_align_pure_text", "dist_cross_align_noise",
]


def plot_results(results_path, output_dir):
    frame = pd.read_json(results_path, lines=True)
    missing = [metric for metric in METRICS if metric not in frame]
    if frame.empty or missing:
        raise ValueError(f"Cannot plot empty/incomplete results; missing={missing}")
    output_dir = Path(output_dir)
    individual = output_dir / "individual"
    comparison = output_dir / "comparison"
    individual.mkdir(parents=True, exist_ok=True)
    comparison.mkdir(parents=True, exist_ok=True)
    aggregated = frame.groupby(["lang", "layer_idx"])[METRICS].mean().reset_index()
    for metric in METRICS:
        aggregated[metric.replace("dist_", "sim_")] = 1 - aggregated[metric]
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    for metric in METRICS:
        similarity = metric.replace("dist_", "sim_")
        figure, axis = plt.subplots(figsize=(10, 6))
        sns.lineplot(data=aggregated, x="layer_idx", y=similarity, hue="lang", marker="o", ax=axis)
        axis.set(xlabel="Layer Index", ylabel="Cosine Similarity")
        figure.tight_layout()
        figure.savefig(individual / f"{similarity}.png", dpi=300, bbox_inches="tight")
        plt.close(figure)
    for suffix, label in (("pure_text", "Pure Text"), ("noise", "Noise")):
        columns = ["sim_cross_align_normal", f"sim_cross_align_{suffix}"]
        melted = aggregated.melt(id_vars=["lang", "layer_idx"], value_vars=columns, var_name="condition", value_name="similarity")
        melted["condition"] = melted["condition"].map({columns[0]: "Normal", columns[1]: label})
        figure, axis = plt.subplots(figsize=(10, 6))
        sns.lineplot(data=melted, x="layer_idx", y="similarity", hue="lang", style="condition", ax=axis)
        axis.set(xlabel="Layer Index", ylabel="Cosine Similarity")
        figure.tight_layout()
        figure.savefig(comparison / f"normal_vs_{suffix}.png", dpi=300, bbox_inches="tight")
        plt.close(figure)

