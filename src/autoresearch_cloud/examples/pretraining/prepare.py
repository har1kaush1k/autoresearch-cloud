"""Data preparation and evaluation for language model pretraining.

Downloads text data shards to the Modal volume and provides:
- BPE tokenizer training
- Best-fit packing dataloader
- val_bpb evaluation function (the ground truth metric)

This file is IMMUTABLE during the experiment loop.
"""

import os

DATA_DIR = "/data/pretraining"
TIME_BUDGET = 300  # seconds
METRIC_NAME = "val_bpb"


def prepare_data() -> None:
    """One-time: download and preprocess training data to Modal volume."""
    # TODO: download climbmix parquet shards, train BPE tokenizer
    raise NotImplementedError


def make_dataloader(split: str, batch_size: int = 64, seq_len: int = 1024):
    """Returns a dataloader for the given split with best-fit packing."""
    # TODO: implement packed sequence dataloader
    raise NotImplementedError


def evaluate_bpb(model, tokenizer, device: str = "cuda") -> float:
    """THE GROUND TRUTH METRIC. DO NOT MODIFY.

    Returns validation bits-per-byte (lower is better).
    """
    # TODO: implement val_bpb evaluation on held-out shard
    raise NotImplementedError


if __name__ == "__main__":
    prepare_data()
