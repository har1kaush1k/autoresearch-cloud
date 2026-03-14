"""Example discovery and experiment scaffolding for 'autoresearch init'."""

from __future__ import annotations

import importlib.resources
import os
import subprocess
import tomllib
from pathlib import Path

import tomli_w

# Map user-facing names to example directory names.
# Each example is a concrete, working task — the name tells you what you get.
EXAMPLE_ALIASES: dict[str, str] = {
    "fine-tuning": "cifar10",
    "finetuning": "cifar10",
    "classification": "cifar10",
    "image-classification": "cifar10",
    "sentiment": "sentiment",
    "nlp": "sentiment",
    "text-classification": "sentiment",
    "imdb": "sentiment",
    "pretrain": "pretraining",
    "lm": "pretraining",
    "gpt": "pretraining",
    "benchmark": "glue",
    "multi-task": "glue",
    "reranking": "glue",
    "embedding": "glue",
    "retrieval": "glue",
}


def list_examples() -> list[str]:
    """Return names of available experiment examples."""
    pkg = importlib.resources.files(__package__)
    names = []
    for entry in pkg.iterdir():
        if entry.is_dir() and entry.name != "base" and not entry.name.startswith("_"):
            names.append(entry.name)
    return sorted(names)


def resolve_example_name(name: str) -> str:
    """Resolve a user-facing name (or alias) to its example directory name."""
    return EXAMPLE_ALIASES.get(name, name)


def scaffold(
    example_name: str,
    target_dir: Path,
    experiment_name: str,
    description: str = "",
    overrides: dict[str, object] | None = None,
) -> Path:
    """Copy example files into *target_dir* and generate experiment.toml.

    Returns the path to the created experiment directory.
    """
    resolved = resolve_example_name(example_name)
    available = list_examples()
    if resolved not in available:
        raise ValueError(f"Unknown example {example_name!r}. Available: {', '.join(available)}")

    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    pkg_files = importlib.resources.files(__package__)
    base_files = pkg_files / "base"
    example_files = pkg_files / resolved

    # Copy base files
    _copy_resource(base_files / "launch.py", target_dir / "launch.py")
    _copy_resource(base_files / "gitignore", target_dir / ".gitignore")

    # Hold program.md for rendering later
    program_md = (base_files / "program.md").read_text(encoding="utf-8")

    # Copy example files
    _copy_resource(example_files / "prepare.py", target_dir / "prepare.py")
    _copy_resource(example_files / "train.py", target_dir / "train.py")

    # Read defaults.toml and build experiment.toml
    defaults = tomllib.loads((example_files / "defaults.toml").read_text(encoding="utf-8"))
    defaults.setdefault("experiment", {})
    defaults["experiment"]["name"] = experiment_name
    defaults["experiment"]["description"] = description or f"{experiment_name} experiment"

    # Add default volumes if not present
    defaults.setdefault("modal", {})
    defaults["modal"].setdefault("volumes", {"/data": "autoresearch-data", "/models": "autoresearch-models"})

    # Apply CLI overrides
    if overrides:
        if "gpu" in overrides:
            defaults["modal"]["gpu"] = overrides["gpu"]
        if "time_budget" in overrides:
            defaults["experiment"]["time_budget"] = overrides["time_budget"]

    with open(target_dir / "experiment.toml", "wb") as f:
        tomli_w.dump(defaults, f)

    # Render program.md placeholders
    exp = defaults["experiment"]
    modal = defaults["modal"]

    direction = exp.get("direction", "maximize")
    improved = "improved (higher)" if direction == "maximize" else "improved (lower)"
    tag = experiment_name.lower().replace(" ", "-")

    rendered = program_md
    rendered = rendered.replace("{{experiment_name}}", experiment_name)
    rendered = rendered.replace("{{context}}", exp.get("description", ""))
    rendered = rendered.replace("{{gpu}}", modal.get("gpu", "A10"))
    rendered = rendered.replace("{{time_budget_min}}", str(exp.get("time_budget", 600) // 60))
    rendered = rendered.replace("{{metric}}", exp.get("metric", "metric"))
    rendered = rendered.replace("{{direction}}", direction)
    rendered = rendered.replace("{{plateau_threshold}}", str(exp.get("plateau_threshold", 20)))
    rendered = rendered.replace("{{tag}}", tag)
    rendered = rendered.replace("{{improved}}", improved)

    (target_dir / "program.md").write_text(rendered, encoding="utf-8")

    # Write experiment-level pyproject.toml so `uv run launch.py` works
    pyproject = {
        "project": {
            "name": tag,
            "version": "0.1.0",
            "requires-python": ">=3.12",
            "dependencies": ["modal>=0.73"],
        },
    }
    with open(target_dir / "pyproject.toml", "wb") as f:
        tomli_w.dump(pyproject, f)

    # git init + initial commit
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "autoresearch",
        "GIT_AUTHOR_EMAIL": "autoresearch@localhost",
        "GIT_COMMITTER_NAME": "autoresearch",
        "GIT_COMMITTER_EMAIL": "autoresearch@localhost",
    }
    subprocess.run(["git", "init"], cwd=target_dir, capture_output=True, check=True, env=env)
    subprocess.run(["git", "add", "."], cwd=target_dir, capture_output=True, check=True, env=env)
    subprocess.run(
        ["git", "commit", "-m", "Initial experiment scaffold"],
        cwd=target_dir, capture_output=True, check=True, env=env,
    )

    return target_dir


def _copy_resource(resource, target: Path) -> None:
    """Copy a single importlib.resources resource to a file path."""
    target.write_bytes(resource.read_bytes())
