"""Smoke tests for autoresearch-cloud."""

import pytest

from autoresearch_cloud import __version__
from autoresearch_cloud.cli import main
from autoresearch_cloud.config import ExperimentConfig
from autoresearch_cloud.examples import list_examples, resolve_example_name


def test_version():
    assert __version__ == "0.1.0"


def test_cli_no_args():
    assert main([]) == 0


def test_cli_unknown_command():
    with pytest.raises(SystemExit) as exc_info:
        main(["nonexistent-command"])
    assert exc_info.value.code == 2


def test_cli_help(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0


def test_default_config():
    config = ExperimentConfig()
    assert config.metric == "metric"
    assert config.direction == "maximize"
    assert config.modal.gpu == "A10"


def test_list_examples():
    examples = list_examples()
    assert "pretraining" in examples
    assert "cifar10" in examples
    assert "glue" in examples
    assert "custom" in examples
    assert "base" not in examples


def test_example_aliases():
    assert resolve_example_name("fine-tuning") == "cifar10"
    assert resolve_example_name("classification") == "cifar10"
    assert resolve_example_name("sentiment") == "sentiment"
    assert resolve_example_name("reranking") == "glue"
    assert resolve_example_name("pretraining") == "pretraining"
