# autoresearch-cloud Work Log

A session-by-session record of progress, decisions, and next steps.

---

## Session 1 — 2026-03-13

### Goal
Project scaffolding: initialize the repo with uv, Python 3.12, Modal, and a src-layout package structure.

### What we did
- Initialized uv project with Python 3.12 (`uv init --python 3.12`)
- Set up src layout: `src/autoresearch_cloud/` with `__init__.py` and `cli.py`
- Configured `pyproject.toml`:
  - `modal>=0.73` as the core dependency
  - `autoresearch` CLI entrypoint pointing to `autoresearch_cloud.cli:main`
  - Hatchling build backend with src layout
- Created CLI skeleton with argparse: subcommands for `init`, `prepare`, `baseline`, `loop`, `dashboard`, `cost`, `results` (all stubbed)
- Added `.gitignore` for Python, venv, logs, and TSV files
- Created this work log

### Decisions
- **src layout** over flat layout — keeps the package cleanly separated from project root files (templates, docs, configs)
- **Hatchling** as build backend — lightweight, works well with src layout
- **modal>=0.73** — no upper pin for now; we'll pin tighter before release if needed
- **`uv_pip_install`** — Modal images support `.uv_pip_install()` natively; we should use that in `launch.py` instead of `.pip_install()` (faster installs)

### Next steps
- Implement `experiment.toml` config parsing
- Build `launch.py` (Modal sandbox dispatch)
- Create the `templates/` directory with base + fine-tuning templates
- Start with the CIFAR-10 validation experiment (Phase 1 MVP)

---

## Session 2 — 2026-03-13

### Goal
Complete repo scaffolding: package modules, template directory structure, tests, and build config.

### What we did

**Package modules** (`src/autoresearch_cloud/`):
- `config.py` — `ExperimentConfig`, `ModalConfig`, `AgentConfig` dataclasses + `load_config()` for parsing `experiment.toml` via `tomllib`
- `launch.py` — `run_sandbox()` stub (the Modal abstraction boundary; agent calls this, never touches Modal directly)
- `cost.py` — `GPU_COSTS` pricing table, `compute_cost()`, `record_cost()`, `summarize_costs()` — fully implemented, reads/writes `costs.tsv`
- `templates/__init__.py` — `list_templates()` (discovers templates via `importlib.resources`), `resolve_template_name()` (maps `fine-tuning` → `fine_tuning`), `scaffold()` stub
- `py.typed` — PEP 561 typed package marker

**Templates** (`src/autoresearch_cloud/templates/`):
- `base/` — `launch.py` (thin shim importing from package), `program.md` (agent instructions with `{{placeholders}}`), `gitignore`
- `pretraining/` — `prepare.py`, `train.py`, `defaults.toml`, `tips.md`
- `fine_tuning/` — `prepare.py`, `train.py`, `defaults.toml`, `tips.md`
- `benchmark/` — `prepare.py`, `train.py`, `defaults.toml`, `tips.md`
- `custom/` — `prepare.py`, `train.py`, `defaults.toml`, `tips.md`

**Tests** (`tests/`):
- `test_smoke.py` — 6 tests: version, CLI no-args, CLI unknown command, CLI help, default config, template discovery

**CLI update**:
- Added `export-model` subcommand to `cli.py`

**pyproject.toml updates**:
- Added `tomli-w>=1.0` dependency (for writing `experiment.toml` during `init`)
- Added optional extras: `dashboard` (streamlit), `llm` (anthropic), `dev` (pytest, ruff)
- Added ruff config: `py312`, line-length 120, rules `E/F/I/UP`
- Added pytest config: `testpaths = ["tests"]`
- Template `prepare.py`/`train.py` excluded from ruff (they're copied-out scaffolding, not runtime code)

### Decisions
- **Templates inside the package** (`src/autoresearch_cloud/templates/`) — accessed via `importlib.resources`, included in wheel by hatchling automatically
- **Underscore dirs** (`fine_tuning` not `fine-tuning`) — required for `__init__.py` packages; user-facing name mapped via `TEMPLATE_ALIASES`
- **`launch.py` as a thin shim** — the generated experiment `launch.py` imports from the installed package. Bug fixes to dispatch logic don't require regenerating experiment directories
- **Template train.py/prepare.py excluded from linting** — they have intentional unused imports (showing what will be used once implemented) and aren't runtime package code
- **Renamed `templates.py` → moved into `templates/__init__.py`** — the standalone module name conflicted with the package directory; putting discovery logic in the package init is the natural home

### Next steps
- Implement `launch.py` (Modal sandbox dispatch — the core of the system)
- Implement `scaffold()` in `templates/__init__.py` (copy files, render `program.md`, write `experiment.toml`)
- Wire up CLI subcommands to the package modules (`init`, `prepare`, `baseline`, `cost`, `results`)
- Build out the CIFAR-10 fine-tuning template with working `prepare.py` and `train.py`
- Start the CIFAR-10 validation experiment (Phase 1 MVP)

---

## Session 3 — 2026-03-13

### Goal
CIFAR-10 end-to-end implementation: get a real experiment scaffolded and runnable.

### What we did

**CIFAR-10 fine_tuning template** (fully implemented, no longer stubs):
- `defaults.toml` — metric=`test_accuracy`, direction=maximize, time_budget=120s, pip_packages=[torch>=2.4, torchvision], timeout=300 (dropped NLP deps)
- `prepare.py` — downloads CIFAR-10 via torchvision, `make_dataloader(split, batch_size, augment)` with standard augmentation (RandomCrop, HorizontalFlip, Normalize), `evaluate_accuracy(model, device)` returns test accuracy as float 0-1
- `train.py` — SimpleCNN baseline (3 conv blocks, 64→128→256 channels, BatchNorm, MaxPool, AdaptiveAvgPool, ~1M params), SGD lr=0.1 momentum=0.9 weight_decay=5e-4, CosineAnnealingLR, time-budgeted training loop, structured output block
- `tips.md` — image classification tips (Cutout/MixUp/CutMix, skip connections, label smoothing, torch.compile, accuracy-per-second focus)

**`launch.py` updated** (base template):
- Accepts `sys.argv[1]` as script name (default: `train.py`)
- Uses `prepare_gpu` config when running `prepare.py`, main `gpu` for everything else

**`scaffold()` implemented** (`templates/__init__.py`):
- Resolves template aliases, validates template exists
- Copies base files (`launch.py`, `.gitignore`) and template files (`prepare.py`, `train.py`)
- Reads `defaults.toml`, sets experiment name/description, writes `experiment.toml` via `tomli_w`
- Reads `tips.md`, renders all `program.md` placeholders (`{{metric}}`, `{{gpu}}`, `{{experiment_name}}`, etc.)
- Writes experiment-level `pyproject.toml` (just `modal>=0.73` so `uv run launch.py` works)
- `git init` + initial commit with explicit `GIT_AUTHOR_NAME=autoresearch` env vars (avoids CI failures)

**CLI commands wired up** (`cli.py`):
- `init` — positional `name`, `--task` (default: custom), `--dir`, `--description` → calls `scaffold()`, prints next steps
- `prepare` — checks `experiment.toml` exists, runs `uv run launch.py prepare.py`
- `cost` — calls `summarize_costs(Path.cwd())`
- `status` — reads `experiment.toml` + `results.tsv` + `costs.tsv`, prints combined summary (best metric, total experiments, keep count)
- `results` — reads and prints `results.tsv` + `keeps.tsv`
- Fallback "not yet implemented" for `loop`, `dashboard`, `export-model`, `clean`
- Detects if `autoresearch` isn't installed globally and suggests `uv tool install -e .`

**Tests** (`tests/test_scaffold.py` — 7 new tests, 14 total):
- `test_scaffold_creates_directory` — all expected files exist
- `test_scaffold_experiment_toml_values` — correct metric, name, direction, time_budget
- `test_scaffold_program_md_rendered` — no unresolved `{{` placeholders
- `test_scaffold_git_repo` — `.git/` exists with initial commit
- `test_scaffold_alias` — `fine-tuning` and `classification` both resolve correctly
- `test_scaffold_unknown_template` — raises ValueError
- `test_cli_init` — integration test via `main(["init", ...])`

### Decisions
- **Self-contained experiment dirs** — each scaffolded dir gets its own `pyproject.toml` with `modal>=0.73` so `uv run launch.py` works independently, no dependency on `autoresearch-cloud` package
- **`launch.py` is self-contained** — doesn't import from the package; experiment dirs can be zipped and shared with anyone who has Modal
- **`uv tool install -e .`** for global CLI — makes `autoresearch` available on PATH from any experiment directory; init command detects and suggests this when not installed
- **2-minute time budget for CIFAR-10** — cheap baseline (~$0.04/run on A10), SimpleCNN should hit ~88-90%, agent should push toward 93%+

### Verification
- `uv run ruff check src/ tests/` — passes clean
- `uv run pytest tests/ -v` — 14/14 pass
- `autoresearch init "cifar10-test" --task fine-tuning` — creates working experiment dir with correct `experiment.toml`, fully rendered `program.md` (0 unresolved placeholders)
- `autoresearch cost` / `autoresearch status` — print graceful "no data" messages

### Next steps
- Run CIFAR-10 end-to-end on Modal: `autoresearch prepare` then `autoresearch loop` (or manual `uv run launch.py`)
- Implement `loop` command (the autonomous agent experiment loop)
- Implement `dashboard` command (streamlit live view)
- Test with a real agent (Claude Code or Codex) running the experiment loop

---

## Session 4 — 2026-03-13

### Goal
First real Modal run: fix issues discovered during end-to-end testing, fix baseline accuracy, add checkpoint saving.

### What we did

**Modal SDK compatibility fixes** (3 breaking changes discovered during first real run):
- `modal.Mount.from_local_dir()` → removed in Modal 1.0; replaced with `image.add_local_dir(".", remote_path="/experiment")` on the Image
- `modal.App("autoresearch")` → must use `modal.App.lookup("autoresearch", create_if_missing=True)` for lazy initialization
- `vol.commit()` → only valid inside a container; removed (volumes auto-persist writes from within the sandbox)
- Verified all remaining Modal API calls against the installed SDK: `Sandbox.create`, `Volume.from_name`, `Volume.reload`, `Volume.read_file`, `Secret.from_name`, `Image.debian_slim`, `pip_install`, `add_local_dir` — all confirmed valid
- Updated the plan doc (`docs/autoresearch-cloud-plan.md`) to reflect the correct Modal API

**First successful Modal run** (`autoresearch prepare` + `uv run launch.py`):
- `autoresearch prepare` — downloaded CIFAR-10 to Modal volume successfully
- `uv run launch.py` — trained baseline SimpleCNN for 120s on A10, got 74% accuracy (expected 88-90%)

**Fixed baseline accuracy** (74% → expected ~88-90%):
- Root cause: `CosineAnnealingLR(T_max=200)` designed for 200 epochs, but only ~15 epochs fit in 120s — LR barely decayed from 0.1
- Fix: `T_max=200` → `T_max=20` — LR now properly decays to ~0.024 over 15 epochs

**Added checkpoint saving + local backup**:
- `train.py`: saves `model.state_dict()` to `/models/best.pt` on the Modal volume after evaluation
- `launch.py`: after sandbox finishes (non-prepare runs), downloads `best.pt` from the `/models` volume to local `checkpoints/best.pt` via `vol.reload()` + `vol.read_file()`, wrapped in try/except for best-effort
- `.gitignore`: added `checkpoints/` to both template and scaffolded copies

### Decisions
- **`vol.commit()` removed entirely** — Modal volumes auto-persist writes from within sandboxes; `commit()` is only valid inside containers and was causing a RuntimeError
- **`image.add_local_dir()` over `modal.Mount`** — Mount was removed in Modal 1.0; `add_local_dir` on the Image is the replacement, mounting experiment files at image build time
- **`App.lookup()` over `App()`** — `App()` creates an uninitialized app that can't be used with `Sandbox.create`; `App.lookup(create_if_missing=True)` is the correct pattern for script-based usage
- **`T_max=20` (static)** — simple and good enough; the agent modifies train.py anyway, so perfect precision isn't needed
- **Best-effort checkpoint download** — wrapped in try/except so a failed download (e.g., training crashed before saving) doesn't prevent cost logging
- **Always verified Modal SDK calls against installed version** — lesson learned from the first three failures; `hasattr()` checks on every API before trusting docs

**Second Modal run** (after T_max fix):
- `uv run launch.py` — baseline accuracy **89.17%** (in expected 88-90% range, T_max fix confirmed)
- Checkpoint download failed: `vol.reload()` also only works inside containers (same issue as `vol.commit()`)
- Fixed: switched to `modal volume get` CLI command for checkpoint download (reliable from client side)

### Decisions
- **`vol.commit()` removed entirely** — Modal volumes auto-persist writes from within sandboxes; `commit()` is only valid inside containers and was causing a RuntimeError
- **`image.add_local_dir()` over `modal.Mount`** — Mount was removed in Modal 1.0; `add_local_dir` on the Image is the replacement, mounting experiment files at image build time
- **`App.lookup()` over `App()`** — `App()` creates an uninitialized app that can't be used with `Sandbox.create`; `App.lookup(create_if_missing=True)` is the correct pattern for script-based usage
- **`T_max=20` (static)** — simple and good enough; the agent modifies train.py anyway, so perfect precision isn't needed
- **Best-effort checkpoint download via `modal volume get` CLI** — `vol.reload()` and `vol.read_file()` only work inside containers; the `modal` CLI is the reliable way to download from the client side
- **Always verified Modal SDK calls against installed version** — lesson learned from the first three failures; `hasattr()` checks on every API before trusting docs

### Modal SDK lessons learned
Client-side (launch.py on user's machine) vs. container-side (inside Modal sandbox) is the key distinction:
- **Client-side only**: `App.lookup()`, `Image.*`, `Volume.from_name()`, `Sandbox.create()`, `modal volume get` CLI
- **Container-side only**: `vol.commit()`, `vol.reload()`, `vol.read_file()`, direct filesystem access to mounted volumes
- **Both**: `Secret.from_name()`, `Sandbox.wait()`, `sandbox.stdout/stderr`

### Verification
- `uv run ruff check src/ tests/` — passes clean
- `uv run pytest tests/ -v` — 14/14 pass
- Baseline accuracy: **89.17%** on A10 with 120s time budget (confirmed)
- Checkpoint download: awaiting re-run to confirm `modal volume get` works

### Next steps
- Implement `loop` command (the autonomous agent experiment loop)
- Implement `dashboard` command (streamlit live view)
- Test with a real agent (Claude Code or Codex) running the CIFAR-10 experiment loop

---

## Session 5 — 2026-03-13

### Goal
Implement `loop` and `dashboard` commands, run first real autonomous experiment loop.

### What we did

**`loop` command** (`src/autoresearch_cloud/loop.py` + CLI wiring):
- Spawns agent as interactive subprocess (inherits stdin/stdout/stderr)
- Background monitor thread polls `results.tsv` / `costs.tsv` every 5s
- Stops agent on plateau (N consecutive discards) or budget cap
- Prints `[loop]` status line each time a new experiment completes
- CLI args: `--budget DOLLARS`, `--plateau N` (override experiment.toml)
- Ctrl+C goes to the agent naturally (no signal interception)

**`dashboard` command** (`src/autoresearch_cloud/dashboard.py` + CLI wiring):
- Streamlit app: KPI cards (best metric, experiments, keeps, cost), metric scatter plot (color-coded by status), cumulative cost chart, experiment table
- Auto-refreshes every 10s
- Requires `streamlit` optional dep: `uv tool install -e ".[dashboard]" --force`

**First loop run — lessons learned**:
- `-p` flag on Claude Code runs once and exits — agent did one experiment and stopped. Fixed by removing `-p` and passing program.md as the positional prompt argument (interactive mode)
- First attempt used stale scaffolded `launch.py` (missing Modal API fixes) — agent spent experiments debugging launch.py instead of iterating on train.py
- After clean re-scaffold, loop runs correctly: agent follows program.md, creates branch, initializes TSVs, runs baseline, starts iterating
- Agent correctly reverted a worse experiment (ResNet 79.2% < baseline 82.5%) and tried a new approach

**Tests** (`tests/test_loop.py` — 11 new tests, 25 total):
- `_count_consecutive_discards`, `_cumulative_cost`, `_best_metric`, `_experiment_count`, `_keep_count` — all tested with mock TSV data

### Issues discovered / future work
- **CIFAR-10 should use T4 instead of A10** — 32x32 images with <1M param models don't need A10. T4 is ~half the cost ($0.59/hr vs $1.10/hr). The fine_tuning template defaults to A10 which makes sense for real fine-tuning (transformers, large models), but CIFAR-10 is overkill. Consider: either change the template default to T4, or add `--gpu` CLI override to `loop`/`init`.
- **No CLI override for GPU or time budget** — currently must edit `experiment.toml` directly. Could add `--gpu` and `--time-budget` to `autoresearch loop` or `autoresearch init`.
- **Dashboard requires separate install step** — `uv tool install -e ".[dashboard]" --force` is not obvious. Should document or auto-detect.
- **Agent sometimes gets stuck debugging infra** — if launch.py or Modal has issues, the agent wastes experiments trying to fix it instead of iterating on train.py. The "do not modify launch.py" rule in program.md helps but isn't foolproof. Consider: pre-validate that `uv run launch.py` works before starting the loop.
- **Stale scaffolded copies** — when template files change, already-scaffolded experiment dirs have old versions. No upgrade mechanism exists. Consider: `autoresearch upgrade` command or just re-scaffold.

### Verification
- `uv run ruff check src/ tests/` — passes clean
- `uv run pytest tests/ -v` — 25/25 pass
- Loop runs end-to-end: agent creates branch, runs baseline, iterates autonomously
- Dashboard launches with `autoresearch dashboard` (after streamlit installed)

### Next steps
- Complete a full CIFAR-10 loop run ($1 budget) and document results
- Switch CIFAR-10 to T4 to reduce cost
- Pre-validate baseline before starting loop (catch launch.py issues early)
- Implement `autoresearch clean` command
- Consider `--gpu` CLI override

---

## Session 6 — 2026-03-13

### Goal
First CIFAR-10 loop run results, experiment directory convention, documentation, release prep.

### What we did

**CIFAR-10 loop results** (6 experiments, $0.28):
- Baseline: 85.69% (SimpleCNN, 3 blocks)
- Agent discovered T_max=200 bug independently (experiment #3 failed same way we did)
- Keep #1: 86.92% — added AMP for faster training
- Keep #2: 89.79% — ResNet-style skip connections
- Keep #3: 90.00% — Cutout augmentation 8x8
- Final: **85.69% → 90.00%** over 6 experiments, 3 keeps, 2 reverts

**Experiment directory convention**:
- Changed default scaffold path from `cwd/<name>` to `cwd/experiments/<name>`
- Single `experiments/` entry in `.gitignore` covers all scaffolded experiment dirs
- `--dir` override still works for custom paths
- Moved existing `cifar10-test/` to `experiments/cifar10-test/`

**Documentation**:
- **README.md** — complete rewrite: quick start (3 commands), how it works, CLI reference, "Creating Your Own Task" guide (6 steps), template table, architecture overview
- **CONTRIBUTING.md** — new: how to add a template (7 steps with code examples), prepare.py contract, train.py contract, tips.md format, defaults.toml format

**Plan doc updated** (`docs/autoresearch-cloud-plan.md`):
- Added "Current Status" section with what's done, what we learned, Modal SDK lessons
- Revised implementation phases (Phase 1 done, Phase 2 = docs + graceful termination)
- Added release strategy (squash to one commit, required artifacts before push)
- Added `--gpu` and `--time-budget` CLI overrides to Phase 2

**Initial commit**: `518abb7` — 42 files, 4220 insertions. Single clean commit.

### Decisions
- **`experiments/` directory convention** — all scaffolded experiments go in one gitignored directory. Prevents repo root pollution and per-experiment gitignore entries
- **Release strategy** — develop with multiple commits locally, squash to one "Initial commit" before pushing to GitHub. Clean first impression.
- **README structure** — lead with quick start (3 commands to run CIFAR-10), then explain how it works, then document how to create your own task

### Verification
- `uv run ruff check src/ tests/` — passes clean
- `uv run pytest tests/ -v` — 25/25 pass
- `autoresearch init "test" --task fine-tuning` → creates `experiments/test/`
- `experiments/` gitignored correctly (doesn't appear in `git status`)

### Next steps
- Implement `--llm` onboarding for `autoresearch init` (LLM generates prepare.py + train.py for user's task)
- Graceful budget termination (wait for current experiment to finish)
- `--gpu` and `--time-budget` CLI overrides
- Tutorial template with worked example
- Squash and push to GitHub
