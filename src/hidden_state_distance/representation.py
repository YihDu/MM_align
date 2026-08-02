from __future__ import annotations

import torch


def expanded_padding_positions(input_ids, hidden_length, visual_positions, pad_token_id):
    if pad_token_id is None:
        return []
    raw_padding = (input_ids == pad_token_id).nonzero(as_tuple=True)[0].tolist()
    raw_length = input_ids.shape[0]
    if hidden_length == raw_length or not visual_positions:
        return [position for position in raw_padding if position < hidden_length]
    visual_start = min(visual_positions)
    expansion_delta = hidden_length - raw_length
    return [position if position <= visual_start else position + expansion_delta for position in raw_padding]


def mean_pool_text(hidden_state, input_ids, visual_positions, pad_token_id):
    hidden_length = hidden_state.shape[0]
    mask = torch.ones(hidden_length, dtype=hidden_state.dtype, device=hidden_state.device)
    valid_visual = [position for position in visual_positions if 0 <= position < hidden_length]
    if valid_visual:
        mask[valid_visual] = 0
    padding = expanded_padding_positions(input_ids, hidden_length, visual_positions, pad_token_id)
    if padding:
        mask[padding] = 0
    denominator = mask.sum()
    if denominator.item() == 0:
        return hidden_state[-1]
    return (hidden_state * mask.unsqueeze(-1)).sum(dim=0) / denominator


def extract_layer_vectors(wrapper, outputs, inputs, qids):
    hidden_states = outputs.hidden_states
    hidden_length = hidden_states[0].shape[1]
    visual_by_sample = wrapper.image_token_positions(inputs["input_ids"], hidden_length)
    pad_id = wrapper.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = wrapper.tokenizer.eos_token_id
    vectors = {}
    for sample_index, qid in enumerate(qids):
        vectors[qid] = {}
        visual_positions = visual_by_sample[sample_index]
        for layer_index, layer_hidden in enumerate(hidden_states):
            vectors[qid][layer_index] = mean_pool_text(
                layer_hidden[sample_index], inputs["input_ids"][sample_index], visual_positions, pad_id
            )
    return vectors

