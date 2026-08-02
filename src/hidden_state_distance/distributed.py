from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, DistributedSampler, Subset

from src.common.io_utils import merge_jsonl, write_jsonl
from src.common.logging_utils import create_logger
from src.common.seed import seed_everything
from src.datasets import build_hidden_state_dataset, parallel_collate
from src.models import load_model
from .experiment import HiddenStateDistanceExperiment


def _setup_process_group(rank, world_size):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "12359")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def _worker(rank, world_size, config):
    distributed = world_size > 1
    if distributed:
        _setup_process_group(rank, world_size)
        torch.cuda.set_device(rank)
    seed_everything(config.get("seed", 42), rank)
    output_dir = Path(config["output"]["directory"])
    logger = create_logger("hidden_state_distance", output_dir, rank)
    dataset = build_hidden_state_dataset(config["dataset"])
    maximum = config["experiment"].get("max_samples")
    if maximum is not None:
        dataset = Subset(dataset, range(min(len(dataset), maximum)))
    sampler = DistributedSampler(dataset, world_size, rank, shuffle=False) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=config["experiment"].get("batch_size", 1),
        sampler=sampler,
        shuffle=False,
        num_workers=config["experiment"].get("num_workers", 0),
        collate_fn=parallel_collate,
    )
    wrapper = load_model(config["model"], device_id=rank)
    experiment = HiddenStateDistanceExperiment(
        wrapper,
        anchor_language=config["experiment"].get("anchor_language", "en"),
        noise_scale=config["experiment"].get("noise_scale", 5.0),
        logger=logger,
    )
    rank_file = output_dir / f"hidden_state_distance_results_rank_{rank}.jsonl"
    rank_file.unlink(missing_ok=True)
    for batch_index, batch in enumerate(loader):
        rows = experiment.run_batch(batch)
        write_jsonl(rows, rank_file, mode="a")
        logger.info("Batch %d produced %d metric records", batch_index, len(rows))
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def run_distributed(config):
    requested = config["experiment"].get("distributed", True)
    gpu_count = torch.cuda.device_count()
    if gpu_count == 0:
        raise RuntimeError("Hidden-state extraction requires at least one CUDA device")
    world_size = gpu_count if requested else 1
    if world_size > 1:
        mp.spawn(_worker, args=(world_size, config), nprocs=world_size, join=True)
    else:
        _worker(0, 1, config)
    output_dir = Path(config["output"]["directory"])
    rank_files = list(output_dir.glob("hidden_state_distance_results_rank_*.jsonl"))
    count = merge_jsonl(
        rank_files,
        output_dir / "merged_results.jsonl",
        delete_sources=config["experiment"].get("delete_rank_files_after_merge", False),
    )
    return count

