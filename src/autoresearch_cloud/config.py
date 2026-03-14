"""Experiment configuration (experiment.toml) parsing and defaults."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

EXPERIMENT_TOML = "experiment.toml"


@dataclass
class ModalConfig:
    """Modal-specific configuration."""

    gpu: str = "A10"
    gpu_count: int = 1
    prepare_gpu: str = "A10"
    python_version: str = "3.12"
    pip_packages: list[str] = field(default_factory=list)
    volumes: dict[str, str] = field(default_factory=lambda: {
        "/data": "autoresearch-data",
        "/models": "autoresearch-models",
    })
    secrets: list[str] = field(default_factory=list)
    timeout: int = 1500


@dataclass
class AgentConfig:
    """Agent configuration.

    The agent CLI must be installed and authenticated separately
    (e.g., `claude` login or `codex` login — uses your subscription).
    """

    command: str = "claude --dangerously-skip-permissions"


@dataclass
class ExperimentConfig:
    """Parsed experiment.toml representation."""

    name: str = ""
    description: str = ""
    example: str = "custom"
    metric: str = "metric"
    direction: str = "maximize"
    time_budget: int = 600
    plateau_threshold: int = 20
    budget_cap: float | None = None
    modal: ModalConfig = field(default_factory=ModalConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    extra_fields: list[str] = field(default_factory=list)


def load_config(path: Path | None = None) -> ExperimentConfig:
    """Load experiment.toml from *path* (or cwd) and return an ExperimentConfig."""
    if path is None:
        path = Path.cwd() / EXPERIMENT_TOML
    path = Path(path)
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    exp = raw.get("experiment", {})
    modal_raw = raw.get("modal", {})
    agent_raw = raw.get("agent", {})
    logging_raw = raw.get("logging", {})

    modal = ModalConfig(
        gpu=modal_raw.get("gpu", "A10"),
        gpu_count=modal_raw.get("gpu_count", 1),
        prepare_gpu=modal_raw.get("prepare_gpu", modal_raw.get("gpu", "A10")),
        python_version=modal_raw.get("python_version", "3.11"),
        pip_packages=modal_raw.get("pip_packages", []),
        volumes=modal_raw.get("volumes", {"/data": "autoresearch-data", "/models": "autoresearch-models"}),
        secrets=modal_raw.get("secrets", []),
        timeout=modal_raw.get("timeout", 1500),
    )

    agent = AgentConfig(
        command=agent_raw.get("command", "claude --dangerously-skip-permissions"),
    )

    return ExperimentConfig(
        name=exp.get("name", ""),
        description=exp.get("description", ""),
        example=exp.get("example", exp.get("template", "custom")),
        metric=exp.get("metric", "metric"),
        direction=exp.get("direction", "maximize"),
        time_budget=exp.get("time_budget", 600),
        plateau_threshold=exp.get("plateau_threshold", 20),
        budget_cap=exp.get("budget_cap"),
        modal=modal,
        agent=agent,
        extra_fields=logging_raw.get("extra_fields", []),
    )
