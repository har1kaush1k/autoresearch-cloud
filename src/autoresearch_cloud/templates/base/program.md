# Autoresearch: {{experiment_name}}

## Context
{{context}}

## Config
- **Backend**: Modal ({{gpu}})
- **Time budget**: {{time_budget_min}} min per experiment
- **Metric**: {{metric}} ({{direction}})
- **Plateau threshold**: {{plateau_threshold}} consecutive discards

## Setup (do this once at the start)

1. Create branch: `git checkout -b autoresearch/{{tag}}`
2. Read all files: `experiment.toml`, `prepare.py`, `train.py`, `launch.py`
3. Initialize results.tsv:
   ```
   echo "commit\t{{metric}}\tstatus\tdescription" > results.tsv
   ```
4. Initialize keeps.tsv:
   ```
   echo "commit\t{{metric}}\tstatus\tdescription" > keeps.tsv
   ```
5. Run baseline: proceed to the experiment loop with the unmodified train.py.

## Rules

### What you CAN modify
- `train.py` — this is your canvas. Change anything: model architecture,
  loss function, hyperparameters, data sampling, training schedule.

### What you CANNOT modify
- `prepare.py` — contains the evaluation function and data pipeline.
  This is the ground truth. Do not touch it.
- `launch.py` — handles Modal dispatch. Do not touch it.
- `experiment.toml` — experiment configuration. Do not touch it.
- You cannot add new pip packages. Work with what's installed.

### Simplicity criterion
Simpler is better. If two approaches achieve the same metric, prefer the
one with less code. Removing code for equal or better performance is a win.
Do not add complexity unless it demonstrably improves the metric.

## The Experiment Loop

Repeat forever:

1. **Think** about what to try next. Consider:
   - What has worked so far (review results.tsv)
   - What the current train.py looks like
   - What experiments haven't been tried yet
   - Start with high-leverage changes (loss function, learning rate, model)
     before low-leverage ones (minor hyperparameter tuning)

2. **Edit** `train.py` with your experimental change.

3. **Commit**: `git add train.py && git commit -m "description of change"`

4. **Run**: `uv run launch.py > run.log 2>&1`

5. **Read the result**: `grep "^{{metric}}:" run.log`
   - If empty, the run crashed. Read `tail -n 50 run.log` for the error.
   - If it's a simple bug (typo, import error, shape mismatch), fix and retry.
   - If it's a fundamental problem, log as crash and move on.

6. **Log** to results.tsv:
   ```
   echo "$(git rev-parse --short HEAD)\t$METRIC\t$STATUS\t$DESCRIPTION" >> results.tsv
   ```
   STATUS is one of: baseline, keep, revert, crash

7. **Keep or discard**:
   - If {{metric}} **{{improved}}** vs the previous best: KEEP.
     Also append to keeps.tsv.
   - If {{metric}} did not improve: DISCARD.
     `git reset --hard HEAD~1` to revert train.py.

8. **Never stop.** Do not ask for permission. Do not pause. Loop continuously.
   The system will stop you when the plateau threshold or budget cap is reached.

## Output format

train.py must print a structured block at the end of training:
```
---
{{metric}}: <value>
training_seconds: <value>
peak_vram_gb: <value>
num_params_M: <value>
```

## Logging format

results.tsv columns (tab-separated):
- commit: short git hash
- {{metric}}: the metric value (0.000000 for crashes)
- status: baseline | keep | revert | crash
- description: one-line summary of what was tried

## Tips for this task
{{task_specific_tips}}
