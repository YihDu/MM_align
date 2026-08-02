from __future__ import annotations

from collections import defaultdict

import torch

from .interventions import MODES, prepare_intervened_inputs
from .metrics import compute_metrics
from .representation import extract_layer_vectors


class HiddenStateDistanceExperiment:
    def __init__(self, wrapper, anchor_language="en", noise_scale=5.0, logger=None):
        self.wrapper = wrapper
        self.anchor_language = anchor_language
        self.noise_scale = noise_scale
        self.logger = logger

    def run_batch(self, batch):
        language_batches = defaultdict(lambda: {"images": [], "texts": [], "qids": []})
        for qid, image, tasks in zip(batch["qids"], batch["images"], batch["tasks"]):
            for language, details in tasks.items():
                text = details.get("prompt_text")
                if text:
                    language_batches[language]["images"].append(image)
                    language_batches[language]["texts"].append(text)
                    language_batches[language]["qids"].append(qid)
        if self.anchor_language not in language_batches:
            raise ValueError(f"Batch has no anchor language '{self.anchor_language}'")

        anchor_results = self._run_modes(language_batches[self.anchor_language])
        rows = []
        for language, target_batch in language_batches.items():
            if language == self.anchor_language:
                continue
            target_results = self._run_modes(target_batch)
            rows.extend(compute_metrics(anchor_results, target_results, target_batch["qids"], language))
            del target_results
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return rows

    def _run_modes(self, language_batch):
        return {mode: self._single_pass(language_batch, mode) for mode in MODES}

    @torch.inference_mode()
    def _single_pass(self, batch, mode):
        if self.logger:
            self.logger.info("Running %s mode for %d aligned samples", mode, len(batch["qids"]))
        inputs = prepare_intervened_inputs(self.wrapper, batch, mode, self.noise_scale)
        outputs = self.wrapper.forward_hidden(inputs)
        vectors = extract_layer_vectors(self.wrapper, outputs, inputs, batch["qids"])
        del outputs, inputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return vectors

