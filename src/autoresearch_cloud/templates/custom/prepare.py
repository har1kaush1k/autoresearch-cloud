"""Data preparation and evaluation — custom template.

Fill in the functions below for your specific task.
This file is IMMUTABLE during the experiment loop.
"""

import os

DATA_DIR = "/data/custom"
TIME_BUDGET = 600  # seconds — override in experiment.toml
METRIC_NAME = "metric"  # override in experiment.toml


def prepare_data() -> None:
    """One-time: download and preprocess your data to the Modal volume."""
    raise NotImplementedError("Implement prepare_data() for your task")


def make_dataloader(split: str, batch_size: int = 32, **kwargs):
    """Returns a DataLoader for the given split."""
    raise NotImplementedError("Implement make_dataloader() for your task")


def evaluate(model, device: str = "cuda", **kwargs) -> float:
    """THE GROUND TRUTH METRIC. DO NOT MODIFY DURING THE EXPERIMENT LOOP.

    Returns a single float metric value.
    Set the direction (maximize/minimize) in experiment.toml.
    """
    raise NotImplementedError("Implement evaluate() for your task")


if __name__ == "__main__":
    prepare_data()
