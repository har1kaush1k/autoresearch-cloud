# Contributing to autoresearch-cloud

## Adding a new example

An example is a directory with 3 files that defines a task for the agent to optimize. To add one:

### 1. Create the example directory

```
src/autoresearch_cloud/examples/my_task/
├── __init__.py      # empty
├── defaults.toml    # default configuration
├── prepare.py       # data pipeline + evaluation function
└── train.py         # baseline training script
```

### 2. Write `defaults.toml`

```toml
[experiment]
example = "my_task"
metric = "accuracy"          # must match what train.py prints
direction = "maximize"       # "maximize" or "minimize"
time_budget = 600            # seconds per experiment
plateau_threshold = 20       # consecutive discards before stopping

[modal]
gpu = "A10"                  # T4, L4, A10, A100-40GB, A100-80GB, H100
python_version = "3.12"
pip_packages = ["torch>=2.4", "your-other-deps"]
timeout = 1500               # hard sandbox timeout (~2x time_budget)
```

### 3. Write `prepare.py`

This file is **immutable during the experiment loop**. The agent cannot modify it. It must export:

```python
DATA_DIR = "/data/my_task"       # path on Modal volume
TIME_BUDGET = 600                 # seconds (matches defaults.toml)
METRIC_NAME = "accuracy"          # matches defaults.toml

def prepare_data() -> None:
    """One-time: download and preprocess data to the Modal volume."""
    ...

def make_dataloader(split: str, batch_size: int = 32, **kwargs):
    """Returns a DataLoader for 'train' or 'test' split."""
    ...

def evaluate(model, device: str = "cuda") -> float:
    """THE GROUND TRUTH METRIC. Returns a single float.
    This function is the trust boundary — the agent cannot change how it's evaluated.
    """
    ...

if __name__ == "__main__":
    prepare_data()
```

Key rules:
- `evaluate()` must be deterministic (or at least low-variance)
- `evaluate()` must work with any model the agent might create (don't assume architecture)
- `make_dataloader()` should handle standard augmentation for the train split
- `prepare_data()` downloads to `DATA_DIR` on the Modal volume — this persists across experiments

### 4. Write `train.py`

This is the agent's canvas — it will be rewritten extensively. Provide a working baseline:

```python
import time
import torch
from prepare import TIME_BUDGET, METRIC_NAME, make_dataloader, evaluate

def train() -> None:
    device = "cuda"
    model = YourBaselineModel().to(device)
    # ... optimizer, training loop ...

    # Enforce time budget
    start = time.time()
    while time.time() - start < TIME_BUDGET:
        # train one epoch
        ...

    # Evaluate
    result = evaluate(model, device)

    # Structured output block (required format)
    print("---")
    print(f"{METRIC_NAME}: {result:.6f}")
    print(f"training_seconds: {time.time() - start:.1f}")
    print(f"peak_vram_gb: {torch.cuda.max_memory_allocated() / 1e9:.2f}")
    print(f"num_params_M: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}")

if __name__ == "__main__":
    train()
```

The structured output block (`---` followed by key-value pairs) is required. The agent and harness parse `METRIC_NAME:` from stdout.

### 5. Register the example (optional)

If you want user-friendly aliases, add them to `EXAMPLE_ALIASES` in `src/autoresearch_cloud/examples/__init__.py`:

```python
EXAMPLE_ALIASES["my-task"] = "my_task"
EXAMPLE_ALIASES["some-alias"] = "my_task"
```

### 6. Test your example

```bash
autoresearch init "test" --task my_task
cd experiments/test
autoresearch prepare          # should download data without errors
autoresearch run              # should print the metric
autoresearch status            # should show the baseline result
```

## Development setup

```bash
uv sync
uv run pytest tests/ -v
uv run ruff check src/ tests/
```

## Code style

- Python 3.12, line length 120
- Ruff rules: E, F, I, UP
- Template `prepare.py`/`train.py` are excluded from linting (they're scaffolding examples, not runtime code)
