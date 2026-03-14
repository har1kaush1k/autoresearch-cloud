#!/usr/bin/env python3
"""Modal dispatch script for autoresearch-cloud.

The agent runs: uv run launch.py > run.log 2>&1

This script is SELF-CONTAINED — it does not import from the autoresearch-cloud
package. This lets experiment directories work independently: you can zip one
and send it to someone who has Modal configured, and it will run.

This script:
  1. Reads experiment.toml for config
  2. Creates a Modal sandbox with the right GPU and image
  3. Mounts train.py, prepare.py, and supporting files
  4. Attaches persistent data/model volumes
  5. Runs train.py inside the sandbox
  6. Streams stdout/stderr to the caller
  7. Logs GPU-seconds and estimated cost to costs.tsv
"""

import csv
import sys
import time
import tomllib
from pathlib import Path

# Estimated USD per GPU-second (Modal pricing as of March 2026).
# These are approximate — actual billing may differ slightly.
GPU_COSTS = {
    "T4": 0.000164,
    "L4": 0.000222,
    "A10": 0.000306,
    "A100-40GB": 0.000583,
    "A100-80GB": 0.000694,
    "H100": 0.001097,
}


def main() -> int:
    import modal

    script = sys.argv[1] if len(sys.argv) > 1 else "train.py"

    config = tomllib.loads(Path("experiment.toml").read_text())
    mod = config["modal"]

    # Build or reuse cached Modal image — add_local_dir mounts experiment files
    image = (
        modal.Image.debian_slim(python_version=mod.get("python_version", "3.12"))
        .pip_install(mod.get("pip_packages", []))
        .add_local_dir(".", remote_path="/experiment")
    )

    # Set up persistent volumes
    volumes = {
        mount_path: modal.Volume.from_name(vol_name, create_if_missing=True)
        for mount_path, vol_name in mod.get("volumes", {}).items()
    }

    # Set up secrets
    secrets = [modal.Secret.from_name(s) for s in mod.get("secrets", [])]

    app = modal.App.lookup("autoresearch", create_if_missing=True)

    # Use prepare_gpu for prepare.py, main gpu for everything else
    gpu = mod.get("prepare_gpu", mod.get("gpu", "A10")) if script == "prepare.py" else mod.get("gpu", "A10")

    start = time.time()

    sandbox = modal.Sandbox.create(
        "python", script,
        image=image,
        gpu=gpu,
        timeout=mod.get("timeout", 1500),
        volumes=volumes,
        secrets=secrets,
        workdir="/experiment",
        app=app,
    )

    # Stream stdout/stderr to caller (which redirects to run.log)
    for line in sandbox.stdout:
        print(line, end="")
    for line in sandbox.stderr:
        print(line, end="", file=sys.stderr)

    sandbox.wait()
    elapsed = time.time() - start

    # Download best model checkpoint from Modal volume (best-effort)
    if script != "prepare.py":
        try:
            vol_name = mod.get("volumes", {}).get("/models")
            if vol_name:
                import subprocess as sp
                ckpt_dir = Path("checkpoints")
                ckpt_dir.mkdir(exist_ok=True)
                sp.run(
                    ["modal", "volume", "get", vol_name, "best.pt", str(ckpt_dir / "best.pt")],
                    check=True, capture_output=True,
                )
                size = (ckpt_dir / "best.pt").stat().st_size
                print(f"Checkpoint saved to {ckpt_dir / 'best.pt'} ({size} bytes)")
        except Exception as e:
            print(f"Note: could not download checkpoint: {e}", file=sys.stderr)

    # Log estimated cost (skip prepare runs — they're data setup, not experiments)
    if script != "prepare.py":
        gpu_type = mod.get("gpu", "A10")
        cost = elapsed * GPU_COSTS.get(gpu_type, 0)

        costs_path = Path("costs.tsv")
        write_header = not costs_path.exists()
        with open(costs_path, "a", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            if write_header:
                writer.writerow(["timestamp", "gpu_seconds", "gpu_type", "cost_usd"])
            writer.writerow([
                time.strftime("%Y-%m-%d %H:%M:%S"),
                f"{elapsed:.1f}",
                gpu_type,
                f"{cost:.4f}",
            ])

    return sandbox.returncode


if __name__ == "__main__":
    sys.exit(main())
