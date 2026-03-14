"""Tests for experiment scaffolding."""

import subprocess

import pytest

from autoresearch_cloud.cli import main
from autoresearch_cloud.templates import scaffold


def test_scaffold_creates_directory(tmp_path):
    target = tmp_path / "my-experiment"
    scaffold("fine_tuning", target, "my-experiment")

    assert (target / "experiment.toml").exists()
    assert (target / "program.md").exists()
    assert (target / "launch.py").exists()
    assert (target / "prepare.py").exists()
    assert (target / "train.py").exists()
    assert (target / ".gitignore").exists()
    assert (target / "pyproject.toml").exists()


def test_scaffold_experiment_toml_values(tmp_path):
    import tomllib

    target = tmp_path / "cifar-test"
    scaffold("fine_tuning", target, "cifar-test")

    config = tomllib.loads((target / "experiment.toml").read_text())
    assert config["experiment"]["name"] == "cifar-test"
    assert config["experiment"]["metric"] == "test_accuracy"
    assert config["experiment"]["direction"] == "maximize"
    assert config["experiment"]["time_budget"] == 120


def test_scaffold_program_md_rendered(tmp_path):
    target = tmp_path / "render-test"
    scaffold("fine_tuning", target, "render-test")

    content = (target / "program.md").read_text()
    assert "{{" not in content
    assert "render-test" in content
    assert "test_accuracy" in content


def test_scaffold_git_repo(tmp_path):
    target = tmp_path / "git-test"
    scaffold("fine_tuning", target, "git-test")

    assert (target / ".git").exists()
    result = subprocess.run(
        ["git", "log", "--oneline"],
        cwd=target, capture_output=True, text=True,
    )
    assert "Initial experiment scaffold" in result.stdout


def test_scaffold_alias(tmp_path):
    target1 = tmp_path / "alias1"
    scaffold("fine-tuning", target1, "alias1")
    assert (target1 / "experiment.toml").exists()

    target2 = tmp_path / "alias2"
    scaffold("classification", target2, "alias2")
    assert (target2 / "experiment.toml").exists()


def test_scaffold_unknown_template(tmp_path):
    with pytest.raises(ValueError, match="Unknown template"):
        scaffold("nonexistent-template", tmp_path / "bad", "bad")


def test_cli_init(tmp_path):
    target = tmp_path / "cli-test"
    result = main(["init", "cli-test", "--task", "fine_tuning", "--dir", str(target)])
    assert result == 0
    assert (target / "experiment.toml").exists()
    assert (target / "program.md").exists()
