"""Custom training script — the agent modifies this file.

Implement your training loop below. Must:
1. Import from prepare.py (dataloader, evaluation function, constants)
2. Train within TIME_BUDGET seconds
3. Call the evaluation function
4. Print a structured output block (see bottom of file)
"""

import time

from prepare import TIME_BUDGET, METRIC_NAME, make_dataloader, evaluate


def train() -> None:
    device = "cuda"
    start = time.time()

    # TODO: define your model
    # TODO: define your optimizer
    # TODO: training loop — check `time.time() - start < TIME_BUDGET`

    # result = evaluate(model, device)
    # elapsed = time.time() - start

    # print("---")
    # print(f"{METRIC_NAME}: {result:.6f}")
    # print(f"training_seconds: {elapsed:.1f}")

    raise NotImplementedError("Implement your training loop")


if __name__ == "__main__":
    train()
