"""Snapshot code, model, data, Docker, and run-order fingerprints for validation."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ROOT)
DEFAULT_OUTPUT = os.path.join(ROOT, "experiments", "results", "research_validation")


def digest(path):
    if not path or not os.path.isfile(path):
        return None
    result = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def command(exe, *args, timeout=30):
    try:
        result = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout)
        return {"exit_code": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"exit_code": None, "stdout": None, "stderr": f"{type(exc).__name__}: {exc}"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--docker", default=os.getenv(
        "DOCKER_EXE", shutil.which("docker") or "docker.exe"
    ))
    parser.add_argument("--docker-build-status", choices=("PASS", "FAIL", "PARTIAL", "NOT RUN"), default="NOT RUN")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    tracked_files = {
        "dockerfile": os.path.join(ROOT, "Dockerfile"),
        "compose": os.path.join(ROOT, "docker-compose.yml"),
        "python_requirements": os.path.join(ROOT, "requirements.txt"),
        "model_registry": os.path.join(ROOT, "config", "models_registry.json"),
        "dataset_manifest": os.path.join(ROOT, "experiments", "results", "dataset_evaluation", "dataset_manifest.json"),
        "spss_syntax": os.path.join(REPO, "analysis", "SPSS", "final_600", "edge_ai_analysis.sps"),
        "npm_package": os.path.join(REPO, "package.json"),
        "npm_lock": os.path.join(REPO, "package-lock.json"),
    }
    checkpoint_dir = os.path.join(ROOT, "experiments", "results", "dataset_evaluation", "checkpoints")
    checkpoints = {
        name: digest(os.path.join(checkpoint_dir, name))
        for name in (
            "mobilenet_v3_small_oxford_iiit_pet_37.pth",
            "resnet18_oxford_iiit_pet_37.pth",
        )
    }

    runs = []
    scheduler_root = os.path.join(args.output_dir, "scheduler_restored_state")
    if os.path.isdir(scheduler_root):
        for seed_dir in sorted(os.listdir(scheduler_root)):
            run_path = os.path.join(scheduler_root, seed_dir, "run_metrics_long.csv")
            if not os.path.isfile(run_path):
                continue
            with open(run_path, newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    runs.append({
                        "run_id": row["run_id"],
                        "paired_block_id": row["paired_block_id"],
                        "seed": int(row["seed"]),
                        "algorithm": row["algorithm"],
                        "run_order": int(row["run_order"]),
                        "scenario_id": row["scenario_id"],
                        "initial_state_reset": row["initial_state_reset"].lower() == "true",
                        "initial_state_snapshot_sha256": hashlib.sha256(
                            row["initial_state_snapshot_json"].encode()
                        ).hexdigest() if row.get("initial_state_snapshot_json") else None,
                    })

    python_distributions = sorted(
        f"{dist.metadata['Name']}=={dist.version}"
        for dist in importlib.metadata.distributions()
        if dist.metadata.get("Name")
    )
    npm_version = command(os.getenv("COMSPEC", "cmd.exe"), "/c", "npm.cmd", "--version")
    node_version = command("node.exe", "--version")
    docker_version = command(args.docker, "version", "--format", "{{json .}}")
    compose_config = command(args.docker, "compose", "-f", os.path.join(ROOT, "docker-compose.yml"), "config", "--quiet")
    container_inspect = command(
        args.docker, "inspect", "--format",
        "{{.Name}}|{{.Config.Image}}|{{.Image}}|{{.State.Status}}",
        "edge-ai-orchestrator", "edge-node-1-low", "edge-node-2-medium",
        "edge-node-3-high", "cloud-worker-1", "edge-ai-dashboard",
    )
    container_python = command(
        args.docker, "exec", "edge-ai-orchestrator", "python", "-m", "pip", "freeze"
    )

    try:
        import torch
        torch_info = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except ImportError:
        torch_info = None

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "platform": platform.platform(),
            "python": sys.version,
            "node": node_version,
            "npm": npm_version,
            "torch": torch_info,
        },
        "docker": {
            "version": docker_version,
            "compose_config_validation": compose_config,
            "containers": container_inspect,
            "container_python_packages": container_python,
            "image_build_validation": args.docker_build_status,
        },
        "file_sha256": {key: digest(path) for key, path in tracked_files.items()},
        "checkpoint_sha256": checkpoints,
        "python_environment": python_distributions,
        "scheduler_experiment_runs": sorted(runs, key=lambda row: (row["seed"], row["run_order"])),
        "execution_order_seeded": True,
        "missing_measurements": "CSV empty cells remain missing; no missing field is coerced to zero.",
        "spss_executable": next((shutil.which(name) for name in ("Statistics.exe", "spss.exe", "spss") if shutil.which(name)), None),
    }
    output = os.path.join(args.output_dir, "experiment_reproducibility_manifest.json")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps({
        "output": output,
        "tracked_hashes": sum(value is not None for value in manifest["file_sha256"].values()),
        "checkpoint_hashes": sum(value is not None for value in checkpoints.values()),
        "scheduler_runs": len(runs),
        "spss_executable": manifest["spss_executable"],
        "compose_config_exit_code": compose_config["exit_code"],
    }, indent=2))


if __name__ == "__main__":
    main()
