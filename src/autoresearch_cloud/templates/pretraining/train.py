"""Baseline pretraining script — the agent modifies this file.

Trains a small GPT model on text data within a fixed time budget.
Prints a structured output block with val_bpb and metadata.
"""

import time

import torch
import torch.nn as nn

from prepare import TIME_BUDGET, make_dataloader, evaluate_bpb


def train() -> None:
    device = "cuda"

    # TODO: define model (GPT with RMSNorm, RoPE, sliding window attention)
    # TODO: define optimizer (MuonAdamW or AdamW)
    # TODO: training loop with time budget enforcement

    raise NotImplementedError("Baseline pretraining not yet implemented")


if __name__ == "__main__":
    train()
