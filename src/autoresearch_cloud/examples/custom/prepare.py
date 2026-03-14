"""Data preparation and evaluation — custom example.

Uses synthetic dummy data so the scaffold is immediately runnable.
Replace with your own dataset, dataloader, and evaluation function.

This file is IMMUTABLE during the experiment loop.
"""

import os

import torch
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = "/data/custom"
TIME_BUDGET = 600  # seconds — override in experiment.toml
METRIC_NAME = "metric"  # override in experiment.toml

# Dummy data dimensions — replace with your own
NUM_TRAIN = 1000
NUM_TEST = 200
INPUT_DIM = 32
NUM_CLASSES = 4


def prepare_data() -> None:
    """One-time: generate dummy data on the Modal volume.

    Replace this with real data download/preprocessing.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    # Generate reproducible dummy data
    gen = torch.Generator().manual_seed(42)
    for split, n in [("train", NUM_TRAIN), ("test", NUM_TEST)]:
        X = torch.randn(n, INPUT_DIM, generator=gen)
        y = torch.randint(0, NUM_CLASSES, (n,), generator=gen)
        torch.save({"X": X, "y": y}, os.path.join(DATA_DIR, f"{split}.pt"))

    print(f"Dummy data saved to {DATA_DIR}: {NUM_TRAIN} train, {NUM_TEST} test")


def make_dataloader(split: str, batch_size: int = 32, **kwargs) -> DataLoader:
    """Returns a DataLoader for the given split."""
    data = torch.load(os.path.join(DATA_DIR, f"{split}.pt"), weights_only=True)
    dataset = TensorDataset(data["X"], data["y"])
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
    )


@torch.no_grad()
def evaluate(model, device: str = "cuda", **kwargs) -> float:
    """THE GROUND TRUTH METRIC. DO NOT MODIFY DURING THE EXPERIMENT LOOP.

    Returns accuracy as a float in [0, 1].
    Replace with your own metric computation.
    """
    model.eval()
    loader = make_dataloader("test", batch_size=256)
    correct = 0
    total = 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        outputs = model(X)
        _, predicted = outputs.max(1)
        total += y.size(0)
        correct += predicted.eq(y).sum().item()
    return correct / total


if __name__ == "__main__":
    prepare_data()
