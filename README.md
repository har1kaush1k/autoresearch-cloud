# autoresearch-cloud

Run [autoresearch](https://github.com/karpathy/autoresearch) experiment loops on cloud GPUs via [Modal](https://modal.com). No local GPU required.

Give an AI agent a training script and a metric. It modifies the code, trains on a cloud GPU, checks if the result improved, keeps or discards, and repeats. You set a budget and walk away.

## Quick start

```bash
# 1. Install
git clone https://github.com/har1kaush1k/autoresearch-cloud.git
cd autoresearch-cloud
uv sync
uv tool install -e .

# 2. Authenticate
uv run modal setup                  # Modal (one-time)
claude                               # Claude Code (one-time, uses subscription)

# 3. Run the CIFAR-10 demo
autoresearch init "cifar10" --task cifar10
cd experiments/cifar10
autoresearch prepare                 # downloads CIFAR-10 to Modal volume (~30s)
autoresearch loop --budget 1         # agent iterates autonomously ($1 cap)
```

The agent starts with a simple CNN at ~89% accuracy and pushes toward 93%+. Each experiment takes ~2 minutes on an A10 GPU and costs ~$0.04.

## How it works

```
You:    autoresearch init → autoresearch prepare → autoresearch loop
Agent:  edit train.py → commit → run on Modal GPU → read metric → keep/discard → repeat
Loop:   monitors cost + plateau → stops agent when done → prints summary
```

The agent only modifies `train.py`. Everything else is immutable:
- `prepare.py` — data loading + evaluation function (the ground truth metric)
- `launch.py` — Modal dispatch (cloud GPU, volume mounts, cost logging)
- `experiment.toml` — configuration (GPU type, time budget, metric, packages)
- `program.md` — agent instructions (what to do, what not to touch, tips)

## CLI

```bash
autoresearch init <name> --task <type> [--gpu GPU] [--time-budget SECS]
autoresearch prepare                       # download data to Modal volume
autoresearch run                           # run train.py on Modal (single experiment)
autoresearch loop [--budget $] [--plateau N] [--gpu GPU] [--time-budget SECS]
autoresearch status                        # print best metric, experiments, cost
autoresearch cost                          # print cost summary
autoresearch results                       # print results.tsv + keeps.tsv
autoresearch dashboard                     # launch Streamlit dashboard
```

## Creating your own task

autoresearch-cloud works for any ML task that produces a single metric. The shipped CIFAR-10 template is just an example. To run your own task:

1. **Scaffold** from the `custom` template:
   ```bash
   autoresearch init "my-task" --task custom
   cd experiments/my-task
   ```

2. **Write `prepare.py`** — implement three functions:
   - `prepare_data()` — download/preprocess your dataset to the Modal volume
   - `make_dataloader(split, ...)` — return a DataLoader for train/test
   - `evaluate(model, device)` — compute and return your metric (the ground truth)

3. **Write `train.py`** — a working baseline:
   - Import from `prepare.py` (dataloader, evaluate, TIME_BUDGET)
   - Define model + optimizer + training loop
   - Enforce the time budget: `while time.time() - start < TIME_BUDGET`
   - Print the structured output block at the end

4. **Edit `experiment.toml`** — set your metric name, direction, GPU, pip packages, time budget

5. **Write `tips.md`** — domain knowledge for the agent (what to try first, common pitfalls)

6. **Test and run**:
   ```bash
   autoresearch prepare         # populate data volume
   uv run launch.py             # verify baseline works
   autoresearch loop --budget 10
   ```

See [docs/tutorial/](docs/tutorial/) for a complete worked example and [CONTRIBUTING.md](CONTRIBUTING.md) for how to add templates to the package.

## Examples

Each example is a concrete, working task — not a generic "template." The name tells you exactly what you get.

| Example | Task | Default GPU | Status |
|---------|------|-------------|--------|
| `cifar10` | Image classification (CIFAR-10) | T4 | Working |
| `sentiment` | Text classification (IMDB) | T4 | Working |
| `pretraining` | LLM pretraining (Karpathy port) | H100 | Stub |
| `glue` | Multi-dataset eval (GLUE benchmark) | A10 | Stub |
| `custom` | Bare scaffold (bring your own task) | A10 | Working |

Aliases: `classification`, `fine-tuning` → `cifar10`; `nlp`, `text-classification` → `sentiment`; `benchmark` → `glue`

## Architecture

```
autoresearch-cloud/
├── src/autoresearch_cloud/
│   ├── cli.py          # CLI dispatcher
│   ├── config.py       # experiment.toml parsing
│   ├── cost.py         # GPU pricing + cost tracking
│   ├── loop.py         # agent subprocess + budget/plateau monitor
│   ├── dashboard.py    # Streamlit app
│   └── examples/       # scaffold system
│       ├── base/       # launch.py, program.md, .gitignore (shared)
│       ├── cifar10/    # CIFAR-10 image classification
│       ├── sentiment/  # IMDB sentiment classification
│       ├── custom/     # runnable bare scaffold (dummy data)
│       ├── pretraining/ # stub
│       └── glue/       # stub
├── experiments/        # scaffolded experiment dirs (gitignored)
├── docs/               # plan, tutorial
└── tests/              # pytest
```

Each scaffolded experiment directory is self-contained — it has its own git repo, pyproject.toml, and can be zipped and shared with anyone who has Modal configured.

## Development

```bash
uv sync
uv run pytest tests/ -v      # 25 tests
uv run ruff check src/ tests/ # lint
```

## License

MIT
