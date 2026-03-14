"""Template discovery and experiment scaffolding for 'autoresearch init'."""

from __future__ import annotations

import importlib.resources
import os
import subprocess
import tomllib
from pathlib import Path

import tomli_w

# Map user-facing template names to package directory names.
# Common task names (classification, sentiment, etc.) map to the template
# that matches their evaluation pattern, not their domain.
TEMPLATE_ALIASES: dict[str, str] = {
    "fine-tuning": "fine_tuning",
    "finetuning": "fine_tuning",
    "classification": "fine_tuning",
    "sentiment": "fine_tuning",
    "regression": "fine_tuning",
    "ner": "fine_tuning",
    "reranking": "benchmark",
    "embedding": "benchmark",
    "retrieval": "benchmark",
}


def list_templates() -> list[str]:
    """Return names of available experiment templates."""
    templates = importlib.resources.files(__package__)
    names = []
    for entry in templates.iterdir():
        if entry.is_dir() and entry.name != "base" and not entry.name.startswith("_"):
            names.append(entry.name)
    return sorted(names)


def resolve_template_name(name: str) -> str:
    """Resolve a user-facing template name to its package directory name."""
    return TEMPLATE_ALIASES.get(name, name)


def scaffold(
    template_name: str,
    target_dir: Path,
    experiment_name: str,
    description: str = "",
) -> Path:
    """Copy template files into *target_dir* and generate experiment.toml.

    Returns the path to the created experiment directory.
    """
    # Resolve alias and validate
    resolved = resolve_template_name(template_name)
    available = list_templates()
    if resolved not in available:
        raise ValueError(f"Unknown template {template_name!r}. Available: {', '.join(available)}")

    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    pkg_files = importlib.resources.files(__package__)
    base_files = pkg_files / "base"
    template_files = pkg_files / resolved

    # Copy base files
    _copy_resource(base_files / "launch.py", target_dir / "launch.py")
    _copy_resource(base_files / "gitignore", target_dir / ".gitignore")

    # Hold program.md for rendering later
    program_template = (base_files / "program.md").read_text(encoding="utf-8")

    # Copy template files
    _copy_resource(template_files / "prepare.py", target_dir / "prepare.py")
    _copy_resource(template_files / "train.py", target_dir / "train.py")

    # Read defaults.toml and build experiment.toml
    defaults = tomllib.loads((template_files / "defaults.toml").read_text(encoding="utf-8"))
    defaults.setdefault("experiment", {})
    defaults["experiment"]["name"] = experiment_name
    defaults["experiment"]["description"] = description or f"{experiment_name} experiment"

    # Add default volumes if not present
    defaults.setdefault("modal", {})
    defaults["modal"].setdefault("volumes", {"/data": "autoresearch-data", "/models": "autoresearch-models"})

    with open(target_dir / "experiment.toml", "wb") as f:
        tomli_w.dump(defaults, f)

    # Read tips and render program.md
    tips = (template_files / "tips.md").read_text(encoding="utf-8")
    exp = defaults["experiment"]
    modal = defaults["modal"]

    direction = exp.get("direction", "maximize")
    improved = "improved (higher)" if direction == "maximize" else "improved (lower)"
    tag = experiment_name.lower().replace(" ", "-")

    rendered = program_template
    rendered = rendered.replace("{{experiment_name}}", experiment_name)
    rendered = rendered.replace("{{context}}", exp.get("description", ""))
    rendered = rendered.replace("{{gpu}}", modal.get("gpu", "A10"))
    rendered = rendered.replace("{{time_budget_min}}", str(exp.get("time_budget", 600) // 60))
    rendered = rendered.replace("{{metric}}", exp.get("metric", "metric"))
    rendered = rendered.replace("{{direction}}", direction)
    rendered = rendered.replace("{{plateau_threshold}}", str(exp.get("plateau_threshold", 20)))
    rendered = rendered.replace("{{tag}}", tag)
    rendered = rendered.replace("{{improved}}", improved)
    rendered = rendered.replace("{{task_specific_tips}}", tips)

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
