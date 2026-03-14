"""Tests for experiment scaffolding."""

import subprocess

import pytest

from autoresearch_cloud.cli import main
from autoresearch_cloud.examples import scaffold


def test_scaffold_creates_directory(tmp_path):
    target = tmp_path / "my-experiment"
    scaffold("cifar10", target, "my-experiment")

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
    scaffold("cifar10", target, "cifar-test")

    config = tomllib.loads((target / "experiment.toml").read_text())
    assert config["experiment"]["name"] == "cifar-test"
    assert config["experiment"]["metric"] == "test_accuracy"
    assert config["experiment"]["direction"] == "maximize"
    assert config["experiment"]["time_budget"] == 120


def test_scaffold_program_md_rendered(tmp_path):
    target = tmp_path / "render-test"
    scaffold("cifar10", target, "render-test")

    content = (target / "program.md").read_text()
    assert "{{" not in content
    assert "render-test" in content
    assert "test_accuracy" in content


def test_scaffold_git_repo(tmp_path):
    target = tmp_path / "git-test"
    scaffold("cifar10", target, "git-test")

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


def test_scaffold_unknown_example(tmp_path):
    with pytest.raises(ValueError, match="Unknown example"):
        scaffold("nonexistent-example", tmp_path / "bad", "bad")


def test_cli_init(tmp_path):
    target = tmp_path / "cli-test"
    result = main(["init", "cli-test", "--task", "cifar10", "--dir", str(target)])
    assert result == 0
    assert (target / "experiment.toml").exists()
    assert (target / "program.md").exists()


def test_scaffold_sentiment(tmp_path):
    import tomllib

    target = tmp_path / "sentiment-test"
    scaffold("sentiment", target, "sentiment-test")

    assert (target / "prepare.py").exists()
    assert (target / "train.py").exists()

    config = tomllib.loads((target / "experiment.toml").read_text())
    assert config["experiment"]["metric"] == "test_accuracy"
    assert config["modal"]["gpu"] == "T4"
    assert "datasets>=3.0" in config["modal"]["pip_packages"]

    content = (target / "program.md").read_text()
    assert "{{" not in content
    assert "test_accuracy" in content


def test_scaffold_sentiment_alias(tmp_path):
    target = tmp_path / "nlp-test"
    scaffold("nlp", target, "nlp-test")
    assert (target / "experiment.toml").exists()


def test_scaffold_custom_runnable(tmp_path):
    """Custom scaffold should have no NotImplementedError stubs."""
    target = tmp_path / "custom-test"
    scaffold("custom", target, "custom-test")

    prepare_src = (target / "prepare.py").read_text()
    train_src = (target / "train.py").read_text()
    assert "NotImplementedError" not in prepare_src
    assert "NotImplementedError" not in train_src


def test_scaffold_gpu_override(tmp_path):
    import tomllib

    target = tmp_path / "gpu-override"
    scaffold("cifar10", target, "gpu-override", overrides={"gpu": "A100-40GB"})

    config = tomllib.loads((target / "experiment.toml").read_text())
    assert config["modal"]["gpu"] == "A100-40GB"


def test_scaffold_time_budget_override(tmp_path):
    import tomllib

    target = tmp_path / "tb-override"
    scaffold("cifar10", target, "tb-override", overrides={"time_budget": 300})

    config = tomllib.loads((target / "experiment.toml").read_text())
    assert config["experiment"]["time_budget"] == 300


def test_cli_init_gpu_override(tmp_path):
    import tomllib

    target = tmp_path / "cli-gpu"
    result = main(["init", "cli-gpu", "--task", "cifar10", "--dir", str(target), "--gpu", "H100"])
    assert result == 0

    config = tomllib.loads((target / "experiment.toml").read_text())
    assert config["modal"]["gpu"] == "H100"
