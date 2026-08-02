from __future__ import annotations

import torch


@torch.inference_mode()
def decode_positions(hidden_state, norm, lm_head, tokenizer, positions, top_k=5):
    if not positions:
        return {}
    selected = hidden_state[0, positions]
    logits = lm_head(norm(selected))
    probabilities = torch.softmax(logits.float(), dim=-1)
    values, indices = torch.topk(probabilities, k=top_k, dim=-1)
    results = {}
    for row, position in enumerate(positions):
        token_ids = indices[row].tolist()
        tokens = [tokenizer.decode([token_id]) for token_id in token_ids]
        results[position] = {
            "top_token": tokens[0],
            "top_prob": values[row, 0].item(),
            "topk_tokens": tokens,
            "topk_probs": values[row].tolist(),
        }
    return results

