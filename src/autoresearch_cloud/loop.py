"""Autonomous experiment loop controller.

Spawns the agent, monitors results.tsv and costs.tsv for stopping
conditions (plateau, budget), and prints status updates.

The agent runs interactively (same as `claude` in a terminal).
Ctrl+C goes to the agent naturally. Budget/plateau enforcement
runs in a background thread that terminates the agent when triggered.
"""

from __future__ import annotations

import csv
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

from autoresearch_cloud.config import ExperimentConfig, load_config


def _count_consecutive_discards(results_path: Path) -> int:
    """Count consecutive discards (revert/crash) from the end of results.tsv."""
    if not results_path.exists():
        return 0
    lines = results_path.read_text().strip().splitlines()
    if len(lines) <= 1:  # header only or empty
        return 0
    count = 0
    for line in reversed(lines[1:]):
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        status = parts[2]
        if status in ("revert", "crash"):
            count += 1
        else:
            break
    return count


def _cumulative_cost(costs_path: Path) -> float:
    """Sum total cost from costs.tsv."""
    if not costs_path.exists():
        return 0.0
    total = 0.0
    with open(costs_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            try:
                total += float(row["cost_usd"])
            except (KeyError, ValueError):
                continue
    return total


def _experiment_count(results_path: Path) -> int:
    """Count total experiments (non-header rows) in results.tsv."""
    if not results_path.exists():
        return 0
    lines = results_path.read_text().strip().splitlines()
    return max(0, len(lines) - 1)


def _best_metric(results_path: Path, direction: str) -> float | None:
    """Find the best kept/baseline metric value."""
    if not results_path.exists():
        return None
    lines = results_path.read_text().strip().splitlines()
    if len(lines) <= 1:
        return None
    values = []
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        status = parts[2]
        if status in ("keep", "baseline"):
            try:
                values.append(float(parts[1]))
            except (ValueError, IndexError):
                continue
    if not values:
        return None
    return max(values) if direction == "maximize" else min(values)


def _keep_count(results_path: Path) -> int:
    """Count kept experiments (keep + baseline)."""
    if not results_path.exists():
        return 0
    lines = results_path.read_text().strip().splitlines()
    count = 0
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) >= 3 and parts[2] in ("keep", "baseline"):
            count += 1
    return count


def _print_summary(
    results_path: Path,
    costs_path: Path,
    config: ExperimentConfig,
    stop_reason: str,
) -> None:
    """Print a summary of the experiment loop."""
    print()
    print("=" * 50)
    print(f"Experiment loop stopped: {stop_reason}")
    print("=" * 50)

    total = _experiment_count(results_path)
    keeps = _keep_count(results_path)
    best = _best_metric(results_path, config.direction)
    cost = _cumulative_cost(costs_path)

    print(f"Experiment: {config.name}")
    print(f"Total experiments: {total}")
    print(f"Keeps: {keeps}")
    if best is not None:
        print(f"Best {config.metric}: {best:.6f}")
    print(f"Estimated cost: ${cost:.2f}")
    print("=" * 50)


def _monitor(
    pid: int,
    results_path: Path,
    costs_path: Path,
    config: ExperimentConfig,
    stop_event: threading.Event,
) -> str | None:
    """Background monitor thread. Returns stop reason or None if agent exits on its own."""
    last_count = _experiment_count(results_path)

    while not stop_event.is_set():
        stop_event.wait(5)
        if stop_event.is_set():
            return None

        # Check if process is still alive
        try:
            os.kill(pid, 0)
        except OSError:
            return None  # agent exited on its own

        # Log status when a new experiment completes
        current_count = _experiment_count(results_path)
        cost = _cumulative_cost(costs_path)
        discards = _count_consecutive_discards(results_path)

        if current_count > last_count:
            last_count = current_count
            best = _best_metric(results_path, config.direction)
            best_str = f"{best:.4f}" if best is not None else "—"
            budget_str = f"/${config.budget_cap:.2f}" if config.budget_cap else ""
            print(
                f"\n[loop] Experiment #{current_count} | "
                f"best {config.metric}: {best_str} | "
                f"cost: ${cost:.2f}{budget_str} | "
                f"discards: {discards}/{config.plateau_threshold}",
                flush=True,
            )

        # Check stopping conditions — set flag but wait for current experiment
        if discards >= config.plateau_threshold:
            return f"plateau ({discards} consecutive discards)"

        if config.budget_cap is not None and cost >= config.budget_cap:
            return f"budget cap reached (${cost:.2f} >= ${config.budget_cap:.2f})"

    return None


def _wait_for_current_experiment(results_path: Path, timeout: float = 600) -> None:
    """Wait for the current in-flight experiment to finish (new row in results.tsv).

    If the experiment count hasn't changed after *timeout* seconds, give up.
    """
    baseline_count = _experiment_count(results_path)
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(5)
        if _experiment_count(results_path) > baseline_count:
            return
    # Timed out — caller will force-kill


def run_loop(
    experiment_dir: Path,
    budget_cap: float | None = None,
    plateau_threshold: int | None = None,
    gpu: str | None = None,
    time_budget: int | None = None,
) -> int:
    """Run the autonomous experiment loop.

    Spawns the agent interactively and monitors for stopping conditions
    in a background thread. Ctrl+C goes to the agent naturally.
    """
    config = load_config(experiment_dir / "experiment.toml")

    # Apply overrides
    if budget_cap is not None:
        config.budget_cap = budget_cap
    if plateau_threshold is not None:
        config.plateau_threshold = plateau_threshold
    if gpu is not None:
        config.modal.gpu = gpu
    if time_budget is not None:
        config.time_budget = time_budget

    # Read agent instructions
    program_path = experiment_dir / "program.md"
    if not program_path.exists():
        print("Error: program.md not found.", file=sys.stderr)
        return 1
    program_md = program_path.read_text()

    # Build agent command — run interactively so the agent loops and Ctrl+C works
    agent_args = shlex.split(config.agent.command)
    agent_args.append(program_md)

    print(f"Starting experiment loop: {config.name}")
    print(f"Metric: {config.metric} ({config.direction})")
    print(f"Plateau threshold: {config.plateau_threshold}")
    if config.budget_cap is not None:
        print(f"Budget cap: ${config.budget_cap:.2f}")
    print(f"Agent: {config.agent.command}")
    print()

    results_path = experiment_dir / "results.tsv"
    costs_path = experiment_dir / "costs.tsv"

    # Start agent — inherits stdin/stdout/stderr for interactive use
    proc = subprocess.Popen(agent_args, cwd=experiment_dir)

    # Start background monitor
    stop_event = threading.Event()
    stop_reason_holder: list[str | None] = [None]

    def monitor_wrapper():
        reason = _monitor(proc.pid, results_path, costs_path, config, stop_event)
        stop_reason_holder[0] = reason
        if reason is not None:
            # Budget or plateau hit — wait for current experiment to finish, then terminate
            print(f"\n[loop] {reason} — waiting for current experiment to finish...", flush=True)
            _wait_for_current_experiment(results_path, timeout=config.modal.timeout)
            print("[loop] Terminating agent.", flush=True)
            proc.terminate()

    monitor_thread = threading.Thread(target=monitor_wrapper, daemon=True)
    monitor_thread.start()

    try:
        proc.wait()
    except KeyboardInterrupt:
        # Ctrl+C: let the agent handle it, then wait
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    # Stop the monitor
    stop_event.set()
    monitor_thread.join(timeout=5)

    stop_reason = stop_reason_holder[0] or "agent exited"
    _print_summary(results_path, costs_path, config, stop_reason)
    return 0
