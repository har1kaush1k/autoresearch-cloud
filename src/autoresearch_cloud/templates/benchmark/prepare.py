"""Data preparation and evaluation for benchmark-style tasks.

Downloads training data AND a separate evaluation suite to Modal volumes.
Provides:
- Training dataloader
- Multi-dataset evaluation function that averages metrics across datasets
  (the ground truth metric)

This file is IMMUTABLE during the experiment loop.
The LLM interview customizes this for the specific benchmark suite.
"""

import os

DATA_DIR = "/data/benchmark"
TIME_BUDGET = 900  # seconds
METRIC_NAME = "average_metric"


def prepare_data() -> None:
    """One-time: download training data and eval suite to Modal volume."""
    # TODO: customized by LLM interview during `autoresearch init`
    raise NotImplementedError


def make_dataloader(split: str, batch_size: int = 32, tokenizer=None):
    """Returns a DataLoader for the training data."""
    # TODO: customized by LLM interview
    raise NotImplementedError


def evaluate(model, tokenizer, device: str = "cuda") -> float:
    """THE GROUND TRUTH METRIC. DO NOT MODIFY.

    Evaluates the model on each dataset in the eval suite, computes
    per-dataset metrics, and returns the average.
    """
    # TODO: customized by LLM interview
    raise NotImplementedError


if __name__ == "__main__":
    prepare_data()
