"""CLI entrypoint for autoresearch-cloud."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def _is_tool_installed() -> bool:
    """Check if autoresearch is available as a global command (not just via uv run)."""
    return shutil.which("autoresearch") is not None


def _cmd_init(args: argparse.Namespace) -> int:
    from autoresearch_cloud.examples import scaffold

    overrides: dict[str, object] = {}
    if args.gpu:
        overrides["gpu"] = args.gpu
    if args.time_budget:
        overrides["time_budget"] = args.time_budget

    target = Path(args.dir) if args.dir else Path.cwd() / "experiments" / args.name
    path = scaffold(
        example_name=args.task,
        target_dir=target,
        experiment_name=args.name,
        description=args.description or "",
        overrides=overrides,
    )
    print(f"Created experiment: {path}")
    print()
    relative = path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path
    print("Next steps:")
    print(f"  cd {relative}")
    print("  autoresearch prepare    # download data to Modal volume")
    print("  autoresearch run        # run baseline on Modal GPU")
    print("  autoresearch loop       # start the experiment loop")
    print()
    if not _is_tool_installed():
        print("Tip: install autoresearch globally so it works from any experiment dir:")
        print("  uv tool install -e .")
    return 0


def _cmd_loop(args: argparse.Namespace) -> int:
    if not Path("experiment.toml").exists():
        print("Error: experiment.toml not found. Run this from an experiment directory.", file=sys.stderr)
        return 1

    from autoresearch_cloud.config import load_config

    config = load_config()
    agent_cmd = config.agent.command.split()[0]
    if not shutil.which(agent_cmd):
        print(f"Error: agent command '{agent_cmd}' not found on PATH.", file=sys.stderr)
        print("Install it or update [agent].command in experiment.toml.", file=sys.stderr)
        return 1

    from autoresearch_cloud.loop import run_loop

    return run_loop(
        experiment_dir=Path.cwd(),
        budget_cap=args.budget,
        plateau_threshold=args.plateau,
        gpu=args.gpu,
        time_budget=args.time_budget,
    )


def _cmd_dashboard(args: argparse.Namespace) -> int:
    if not Path("experiment.toml").exists():
        print("Error: experiment.toml not found. Run this from an experiment directory.", file=sys.stderr)
        return 1

    try:
        import streamlit  # noqa: F401
    except ImportError:
        print("Error: streamlit not installed.", file=sys.stderr)
        print("Install with: uv pip install autoresearch-cloud[dashboard]", file=sys.stderr)
        return 1

    import importlib.resources

    dashboard_path = importlib.resources.files("autoresearch_cloud") / "dashboard.py"
    result = subprocess.run([sys.executable, "-m", "streamlit", "run", str(dashboard_path)])
    return result.returncode


def _cmd_prepare(args: argparse.Namespace) -> int:
    if not Path("experiment.toml").exists():
        print("Error: experiment.toml not found. Run this from an experiment directory.", file=sys.stderr)
        return 1
    result = subprocess.run(["uv", "run", "launch.py", "prepare.py"])
    return result.returncode


def _cmd_run(args: argparse.Namespace) -> int:
    if not Path("experiment.toml").exists():
        print("Error: experiment.toml not found. Run this from an experiment directory.", file=sys.stderr)
        return 1
    result = subprocess.run(["uv", "run", "launch.py"])
    return result.returncode


def _cmd_cost(args: argparse.Namespace) -> int:
    from autoresearch_cloud.cost import summarize_costs

    print(summarize_costs(Path.cwd()))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    import tomllib

    cwd = Path.cwd()
    toml_path = cwd / "experiment.toml"
    if not toml_path.exists():
        print("Error: experiment.toml not found. Run this from an experiment directory.", file=sys.stderr)
        return 1

    config = tomllib.loads(toml_path.read_text())
    exp = config.get("experiment", {})
    metric = exp.get("metric", "metric")
    direction = exp.get("direction", "maximize")

    print(f"Experiment: {exp.get('name', '(unnamed)')}")
    print(f"Metric: {metric} ({direction})")

    # Results summary
    results_path = cwd / "results.tsv"
    if results_path.exists():
        lines = results_path.read_text().strip().splitlines()
        data = [row for row in lines[1:] if row.strip()]  # skip header
        keeps = [row for row in data if "\tkeep\t" in row or "\tbaseline\t" in row]

        if keeps:
            values = []
            for line in keeps:
                parts = line.split("\t")
                if len(parts) >= 2:
                    try:
                        values.append(float(parts[1]))
                    except ValueError:
                        pass
            if values:
                best = max(values) if direction == "maximize" else min(values)
                print(f"Best {metric}: {best:.6f}")

        print(f"Total experiments: {len(data)}")
        print(f"Keeps: {len(keeps)}")
    else:
        print("No experiments run yet.")

    # Cost summary
    costs_path = cwd / "costs.tsv"
    if costs_path.exists():
        from autoresearch_cloud.cost import summarize_costs
        print()
        print(summarize_costs(cwd))

    return 0


def _cmd_results(args: argparse.Namespace) -> int:
    cwd = Path.cwd()
    results_path = cwd / "results.tsv"
    if not results_path.exists():
        print("No results yet. Run experiments first.")
        return 0

    print("=== Results ===")
    print(results_path.read_text().strip())

    keeps_path = cwd / "keeps.tsv"
    if keeps_path.exists():
        print()
        print("=== Kept experiments ===")
        print(keeps_path.read_text().strip())

    return 0


_HANDLERS = {
    "init": _cmd_init,
    "loop": _cmd_loop,
    "dashboard": _cmd_dashboard,
    "prepare": _cmd_prepare,
    "run": _cmd_run,
    "cost": _cmd_cost,
    "status": _cmd_status,
    "results": _cmd_results,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="autoresearch",
        description="Run autoresearch experiment loops on cloud GPUs via Modal.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 0.1.0",
    )

    subparsers = parser.add_subparsers(dest="command")

    # init
    init_parser = subparsers.add_parser("init", help="Scaffold a new experiment directory")
    init_parser.add_argument("name", help="Experiment name")
    init_parser.add_argument("--task", default="custom", help="Example to scaffold from (default: custom)")
    init_parser.add_argument("--dir", default=None, help="Target directory (default: ./<name>)")
    init_parser.add_argument("--description", default=None, help="Experiment description")
    init_parser.add_argument("--gpu", default=None, help="GPU type override (T4, A10, A100-40GB, H100)")
    init_parser.add_argument("--time-budget", type=int, default=None, help="Time budget in seconds")

    # prepare
    subparsers.add_parser("prepare", help="Run prepare.py on Modal to set up data volumes")

    # run
    subparsers.add_parser("run", help="Run train.py on Modal (single experiment)")

    # loop
    loop_parser = subparsers.add_parser("loop", help="Start the autonomous experiment loop")
    loop_parser.add_argument("--budget", type=float, default=None, help="Budget cap in USD (overrides experiment.toml)")
    loop_parser.add_argument("--plateau", type=int, default=None, help="Plateau threshold (overrides experiment.toml)")
    loop_parser.add_argument("--gpu", default=None, help="GPU type override")
    loop_parser.add_argument("--time-budget", type=int, default=None, help="Time budget in seconds")

    # status
    subparsers.add_parser("status", help="Print experiment status (metric, cost, progress)")

    # dashboard
    subparsers.add_parser("dashboard", help="Launch experiment dashboard")

    # cost
    subparsers.add_parser("cost", help="Print cost summary")

    # results
    subparsers.add_parser("results", help="Print results summary")

    # export-model
    subparsers.add_parser("export-model", help="Export best model checkpoint from Modal volume")

    # clean
    subparsers.add_parser("clean", help="Clean up experiment artifacts")

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    handler = _HANDLERS.get(args.command)
    if handler:
        return handler(args)

    print(f"autoresearch {args.command}: not yet implemented")
    return 1


if __name__ == "__main__":
    sys.exit(main())
