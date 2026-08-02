from __future__ import annotations

import torch.nn.functional as functional


def cosine_distance(first, second) -> float:
    return 1.0 - functional.cosine_similarity(first, second, dim=0).item()


def compute_metrics(anchor_results, target_results, qids, language):
    rows = []
    modes = ("normal", "pure_text", "noise")
    for qid in qids:
        if any(qid not in anchor_results[mode] or qid not in target_results[mode] for mode in modes):
            continue
        common_layers = set.intersection(*[
            set(anchor_results[mode][qid]) for mode in modes
        ], *[
            set(target_results[mode][qid]) for mode in modes
        ])
        for layer_index in sorted(common_layers):
            target = {mode: target_results[mode][qid][layer_index] for mode in modes}
            anchor = {mode: anchor_results[mode][qid][layer_index] for mode in modes}
            rows.append({
                "qid": qid,
                "lang": language,
                "layer_idx": layer_index,
                "dist_semantic": cosine_distance(target["normal"], target["noise"]),
                "dist_modality_impact": cosine_distance(target["normal"], target["pure_text"]),
                "dist_cross_align_normal": cosine_distance(target["normal"], anchor["normal"]),
                "dist_cross_align_pure_text": cosine_distance(target["pure_text"], anchor["pure_text"]),
                "dist_cross_align_noise": cosine_distance(target["noise"], anchor["noise"]),
            })
    return rows

