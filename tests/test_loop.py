"""Tests for loop controller helpers."""

from pathlib import Path

from autoresearch_cloud.loop import (
    _best_metric,
    _count_consecutive_discards,
    _cumulative_cost,
    _experiment_count,
    _keep_count,
)

RESULTS_HEADER = "commit\ttest_accuracy\tstatus\tdescription"


def _write_results(tmp_path: Path, rows: list[str]) -> Path:
    p = tmp_path / "results.tsv"
    p.write_text(RESULTS_HEADER + "\n" + "\n".join(rows) + "\n")
    return p


def _write_costs(tmp_path: Path, rows: list[str]) -> Path:
    p = tmp_path / "costs.tsv"
    header = "timestamp\tgpu_seconds\tgpu_type\tcost_usd"
    p.write_text(header + "\n" + "\n".join(rows) + "\n")
    return p


def test_count_consecutive_discards_all_keeps(tmp_path):
    p = _write_results(tmp_path, [
        "abc1234\t0.89\tbaseline\tinitial",
        "def5678\t0.91\tkeep\tbigger model",
    ])
    assert _count_consecutive_discards(p) == 0


def test_count_consecutive_discards_trailing(tmp_path):
    p = _write_results(tmp_path, [
        "abc1234\t0.89\tbaseline\tinitial",
        "def5678\t0.91\tkeep\tbigger model",
        "ghi9012\t0.88\trevert\tsmaller lr",
        "jkl3456\t0.00\tcrash\tbad import",
        "mno7890\t0.87\trevert\tworse aug",
    ])
    assert _count_consecutive_discards(p) == 3


def test_count_consecutive_discards_empty(tmp_path):
    p = tmp_path / "results.tsv"
    assert _count_consecutive_discards(p) == 0


def test_count_consecutive_discards_header_only(tmp_path):
    p = tmp_path / "results.tsv"
    p.write_text(RESULTS_HEADER + "\n")
    assert _count_consecutive_discards(p) == 0


def test_cumulative_cost(tmp_path):
    p = _write_costs(tmp_path, [
        "2026-03-13 14:00:00\t120.0\tA10\t0.0367",
        "2026-03-13 14:03:00\t125.0\tA10\t0.0383",
    ])
    assert abs(_cumulative_cost(p) - 0.075) < 0.001


def test_cumulative_cost_empty(tmp_path):
    p = tmp_path / "costs.tsv"
    assert _cumulative_cost(p) == 0.0


def test_best_metric_maximize(tmp_path):
    p = _write_results(tmp_path, [
        "abc1234\t0.89\tbaseline\tinitial",
        "def5678\t0.91\tkeep\tbigger model",
        "ghi9012\t0.88\trevert\tsmaller lr",
    ])
    assert _best_metric(p, "maximize") == 0.91


def test_best_metric_minimize(tmp_path):
    p = _write_results(tmp_path, [
        "abc1234\t2.10\tbaseline\tinitial",
        "def5678\t1.95\tkeep\tbetter arch",
        "ghi9012\t2.05\trevert\tworse",
    ])
    assert _best_metric(p, "minimize") == 1.95


def test_best_metric_empty(tmp_path):
    p = tmp_path / "results.tsv"
    assert _best_metric(p, "maximize") is None


def test_experiment_count(tmp_path):
    p = _write_results(tmp_path, [
        "abc1234\t0.89\tbaseline\tinitial",
        "def5678\t0.91\tkeep\tbigger model",
    ])
    assert _experiment_count(p) == 2


def test_keep_count(tmp_path):
    p = _write_results(tmp_path, [
        "abc1234\t0.89\tbaseline\tinitial",
        "def5678\t0.91\tkeep\tbigger model",
        "ghi9012\t0.88\trevert\tsmaller lr",
    ])
    assert _keep_count(p) == 2
