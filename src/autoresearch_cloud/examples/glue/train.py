"""Baseline benchmark training script — the agent modifies this file.

Trains a model on training data and evaluates against a separate benchmark suite.
Prints a structured output block with the averaged metric and metadata.
"""

import time

import torch
import torch.nn as nn

from prepare import TIME_BUDGET, METRIC_NAME, make_dataloader, evaluate


def train() -> None:
    device = "cuda"

    # TODO: load model, tokenizer, optimizer
    # TODO: training loop with time budget enforcement
    # TODO: evaluate on benchmark suite and print structured output block

    raise NotImplementedError("Baseline benchmark training not yet implemented")


if __name__ == "__main__":
    train()
