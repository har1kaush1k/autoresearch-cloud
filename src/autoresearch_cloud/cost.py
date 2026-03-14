"""Cost tracking and reporting for Modal sandbox runs."""

from __future__ import annotations

import csv
import time
from pathlib import Path

COSTS_TSV = "costs.tsv"
COSTS_HEADER = ["timestamp", "gpu_seconds", "gpu_type", "cost_usd"]

# Estimated USD per GPU-second (Modal pricing as of March 2026).
# These are approximate — actual billing may differ. Used for budget
# tracking and cost summaries, not invoicing.
GPU_COSTS: dict[str, float] = {
    "T4": 0.000164,
    "L4": 0.000222,
    "A10": 0.000306,
    "A100-40GB": 0.000583,
    "A100-80GB": 0.000694,
    "H100": 0.001097,
}


def compute_cost(gpu_type: str, gpu_seconds: float) -> float:
    """Compute USD cost for a run given GPU type and duration."""
    return gpu_seconds * GPU_COSTS.get(gpu_type, 0.0)


def record_cost(
    experiment_dir: Path,
    gpu_type: str,
    gpu_seconds: float,
    cost_usd: float,
) -> None:
    """Append a cost record to costs.tsv in *experiment_dir*."""
    costs_path = experiment_dir / COSTS_TSV
    write_header = not costs_path.exists()

    with open(costs_path, "a", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        if write_header:
            writer.writerow(COSTS_HEADER)
        writer.writerow([
            time.strftime("%Y-%m-%d %H:%M:%S"),
            f"{gpu_seconds:.1f}",
            gpu_type,
            f"{cost_usd:.4f}",
        ])


def summarize_costs(experiment_dir: Path) -> str:
    """Return a human-readable cost summary from costs.tsv."""
    costs_path = experiment_dir / COSTS_TSV
    if not costs_path.exists():
        return "No cost data found."

    total_seconds = 0.0
    total_cost = 0.0
    num_experiments = 0

    with open(costs_path, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            total_seconds += float(row["gpu_seconds"])
            total_cost += float(row["cost_usd"])
            num_experiments += 1

    if num_experiments == 0:
        return "No cost data found."

    hours = total_seconds / 3600
    avg_cost = total_cost / num_experiments

    lines = [
        f"Total experiments: {num_experiments}",
        f"Total GPU time: {hours:.1f} hours",
        f"Total cost: ${total_cost:.2f}",
        f"Cost per experiment: ${avg_cost:.2f} (avg)",
    ]
    return "\n".join(lines)
