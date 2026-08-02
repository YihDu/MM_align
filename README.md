<div align="center">

# ANCHOR

### Why Vision Fails as a Universal Bridge

**Rectifying Modality Asynchrony in Multilingual MLLMs**

[![COLM 2026](https://img.shields.io/badge/COLM-2026-6C5CE7?style=flat-square)](#citation)
[![Status](https://img.shields.io/badge/status-under%20construction-F4A261?style=flat-square)](#project-status)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)

Research code for the COLM 2026 paper
_“Why Vision Fails as a Universal Bridge: Rectifying Modality Asynchrony in Multilingual MLLMs.”_

</div>

> [!IMPORTANT]
> **This repository is under construction.** The mechanistic analysis pipelines
> are available, while the training pipeline is still being consolidated into a
> portable and reproducible release.

## The problem: vision is present, but arrives too late

Multimodal large language models are substantially weaker at non-English visual
reasoning than their text-only backbones suggest they should be. Vision is often
assumed to provide a universal, language-agnostic bridge—but our analysis shows
that current MLLMs do not use it at the moment when it matters most.

We identify a temporal mismatch between the two modalities:

- **linguistic representations translate early**, rapidly converging toward an
  English-centric semantic manifold;
- **visual representations become semantic late**, remaining difficult to decode
  throughout the early alignment window;
- as a result, early linguistic translation proceeds largely without causal
  guidance from the image.

We call this failure mode the **Ghost Anchor phenomenon**: visual tokens are
physically present in the sequence but functionally invisible during early
cross-modal alignment.

```mermaid
flowchart LR
    subgraph Early[Early layers]
        T1[Non-English text] -->|fast translation| E[English-centric manifold]
        V1[Visual tokens] -->|slow semanticization| G[Immature visual semantics]
    end
    G -. arrives too late .-> E
    E --> R[Visual-agnostic reasoning path]
```

## Mechanistic analysis

The paper studies the layer-wise evolution of language and vision using three
complementary measurements.

| Stream | Measurement | What it reveals |
| --- | --- | --- |
| Text | **English Similarity** (`Sim_en`) | Geometric convergence of source-language states toward their English references |
| Text | **English Translation Ratio** (`R_ET`) | The layer at which source-language tokens begin decoding into English vocabulary |
| Vision | **Visual Grounding Score** (`S_VG`) | The layer at which object-region visual tokens decode into concrete object labels |

The analysis reveals **early linguistic translation**—strongly detectable in
the first few layers—alongside **delayed visual semanticization**, which emerges
much deeper in the network.

### Causal validation

Decodability alone does not establish that the model uses visual information.
We therefore compare three controlled input conditions:

- `normal`: image and multilingual text;
- `pure_text`: text without visual input;
- `noise`: Gaussian-perturbed visual input while retaining the multimodal token
  structure.

The near-zero early-layer difference between normal and noise conditions shows
that linguistic alignment is initially driven primarily by textual priors. This
provides causal evidence for the Ghost Anchor phenomenon.

## What this repository contains

The current release focuses on the analysis used to diagnose modality
asynchrony.

> [!NOTE]
> The exact paper pipeline for `R_ET`, including automatic language
> classification of decoded tokens, is not included in the current release.

### 1. Visual semanticization probe

The `object_logit` pipeline maps COCO object annotations onto visual patches,
projects the corresponding layer-wise hidden states through the model's
unembedding head, and measures whether top-k decoded tokens match ground-truth
object categories. This operationalizes the visual grounding trajectory behind
`S_VG`.

```bash
bash scripts/run_object_logit_consistency.sh
```

Typical outputs include per-image JSONL records, per-layer grounding statistics,
and optional patch-mapping visualizations.

### 2. Cross-lingual geometry and visual intervention

The `hidden_state_distance` pipeline extracts multilingual representations under
normal, pure-text, and noise conditions. It measures layer-wise cross-lingual
alignment, semantic sensitivity, and modality impact relative to an English
anchor.

```bash
bash scripts/run_hidden_state_distance.sh
```

The pipeline supports distributed execution and produces merged JSONL results
and layer-wise comparison figures.

## Repository layout

```text
MMalign-experiments/
├── assets/                     # Bilingual object labels and resources
├── configs/                    # YAML experiment configurations
├── scripts/                    # Analysis entry points
├── src/
│   ├── common/                 # Configuration, I/O, logging, and seeding
│   ├── datasets/               # COCO and multilingual VQA datasets
│   ├── models/                 # Shared MLLM wrapper interface
│   ├── object_logit/           # Visual grounding / logit-lens analysis
│   └── hidden_state_distance/  # Geometry and causal intervention analysis
└── outputs/                    # Local experiment artifacts
```

The shared model interface currently includes adapters for **LLaVA**,
**Qwen-VL**, and **Gemma 3**. Model-specific compatibility may depend on the
checkpoint and Transformers version.

## Quick start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

A CUDA-capable GPU is strongly recommended. Model weights and datasets are not
distributed with this repository.

### 2. Configure paths

Update the local model and dataset paths in:

- `configs/object_logit_consistency.yaml`
- `configs/hidden_state_distance.yaml`

### 3. Run

```bash
# Visual Grounding Score / visual semanticization
bash scripts/run_object_logit_consistency.sh

# Cross-lingual geometry and visual causal intervention
bash scripts/run_hidden_state_distance.sh
```

Selected configuration values can also be overridden from the command line:

```bash
bash scripts/run_hidden_state_distance.sh \
  --model-path /path/to/model \
  --data-path /path/to/data \
  --languages en,zh,ar,es,ru,th \
  --max-samples 100
```

Resolved configurations and generated artifacts are written under `outputs/`.

## Training

> [!WARNING]
> **Under Construction.** Training instructions will be included in a future release.


## Citation

```bibtex
@inproceedings{du2026anchor,
  title     = {Why Vision Fails as a Universal Bridge: Rectifying Modality Asynchrony in Multilingual MLLMs},
  author    = {Du, Yihang and Liang, Juhao and Lai, Zhengzhao and Li, Siyu and Hu, Yan},
  booktitle = {Conference on Language Modeling},
  year      = {2026}
}
```

## Acknowledgements

Our experiments build on LLaVA and the broader open-source multimodal research
ecosystem. Please follow the licenses and usage terms of the respective models,
datasets, and benchmarks.
