"""Smoke tests for autoresearch-cloud."""

import pytest

from autoresearch_cloud import __version__
from autoresearch_cloud.cli import main
from autoresearch_cloud.config import ExperimentConfig
from autoresearch_cloud.templates import list_templates, resolve_template_name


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


def test_list_templates():
    templates = list_templates()
    assert "pretraining" in templates
    assert "fine_tuning" in templates
    assert "benchmark" in templates
    assert "custom" in templates
    assert "base" not in templates


def test_template_aliases():
    assert resolve_template_name("fine-tuning") == "fine_tuning"
    assert resolve_template_name("classification") == "fine_tuning"
    assert resolve_template_name("reranking") == "benchmark"
    assert resolve_template_name("pretraining") == "pretraining"
