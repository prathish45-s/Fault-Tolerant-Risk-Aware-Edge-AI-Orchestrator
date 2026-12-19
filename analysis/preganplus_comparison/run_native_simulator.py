"""Run the upstream simulator in a fresh copy using the official Bitbrains Rnd trace."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import runpy
import shutil
import statistics
import subprocess
import sys
import zipfile


def git_read(source, *args):
    return subprocess.check_output(["git", "-c", f"safe.directory={source.as_posix()}", "-C", str(source), *args])


def copy_source(source, target):
    tracked = git_read(source, "ls-files", "-z")
    for name in tracked.decode().split("\0"):
        if name:
            destination = target / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, destination)


def apply_compatibility_fixes(workspace):
    # NumPy removed the alias for the builtin float after the upstream pins.
    utils = workspace / "scheduler/BaGTI/src/utils.py"
    original = utils.read_bytes()
    updated = original.replace(b"astype(np.float)", b"astype(float)")
    if original != updated:
        utils.write_bytes(updated)
    main_file = workspace / "main.py"
    original = main_file.read_bytes()
    # The standalone call never wraps a model or a function.
    updated = original.replace(b"\ttorch.compile()", b"\t# Eager execution, as in the original simulation steps.")
    if original != updated:
        main_file.write_bytes(updated)
    return [
        "Replaced astype(np.float) with astype(float) in GOBI dataset loading",
        "Removed unused torch.compile() call for PyTorch 2.3 on Python 3.12",
    ]


def prepare_trace(archive, destination):
    # BWGD2 uses only the September files with names 1.csv through 499.csv.
    with zipfile.ZipFile(archive) as trace:
        members = {}
        for name in trace.namelist():
            path = PurePosixPath(name)
            if "2013-9" in path.parts and path.suffix == ".csv":
                if path.name in members:
                    raise ValueError(f"Duplicate September trace: {path.name}")
                members[path.name] = name
        expected = [f"{index}.csv" for index in range(1, 500)]
        missing = set(expected) - members.keys()
        if missing:
            raise ValueError(f"Archive lacks {len(missing)} required September trace files")
        destination.mkdir(parents=True)
        for name in expected:
            with trace.open(members[name]) as src, (destination / name).open("wb") as dst:
                shutil.copyfileobj(src, dst)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(result):
    env = result["env"]
    stats = result["stats"]
    completed = env.inactiveContainers
    simulation_seconds = env.interval * env.intervaltime
    migrations = 0
    previous = {}
    for row in stats.activecontainerinfo:
        current = {creation_id: host for creation_id, host in zip(row["creationids"], row["hostalloc"])
                   if creation_id >= 0 and host >= 0}
        migrations += sum(creation_id in previous and previous[creation_id] != host
                          for creation_id, host in current.items())
        previous = current
    return {
        "simulated_intervals": env.interval,
        "simulated_seconds": simulation_seconds,
        "completed_containers": len(completed),
        "mean_simulated_response_ms": (
            1000 * statistics.fmean(c.totalExecTime + c.totalMigrationTime for c in completed)
            if completed else None
        ),
        "completed_container_sla_violation_rate_pct": (
            100 * sum(c.destroyAt > c.sla for c in completed) / len(completed)
            if completed else None
        ),
        "upstream_allocation_events_including_initial_placements": sum(
            row["nummigrations"] for row in stats.metrics
        ),
        "host_to_host_migrations": migrations,
        "throughput_containers_per_simulated_second": len(completed) / simulation_seconds,
        "total_simulated_energy_joules": float(sum(row["energytotalinterval"] for row in stats.metrics)),
        "fault_recovery_time_ms": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    source, trace, output = (path.resolve() for path in (args.source, args.trace, args.output))
    if not trace.is_file():
        parser.error(f"Official Bitbrains Rnd archive is missing: {trace}")
    if output.is_relative_to(source) or output.exists():
        parser.error("Output must be a new directory outside the PreGAN+ checkout")

    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("DGLBACKEND", "pytorch")
    import numpy as np
    import scienceplots  # Registers the styles requested by the upstream modules.
    import torch

    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output.mkdir(parents=True)
    workspace = output / "upstream"
    copy_source(source, workspace)
    prepare_trace(trace, workspace / "simulator/workload/datasets/bitbrain/rnd")
    compatibility_changes = apply_compatibility_fixes(workspace)
    checkpoints = [workspace / f"recovery/PreGANSrc/checkpointsplus/simulator_{name}_16.ckpt"
                   for name in ("Transformer", "Gen", "Disc")]
    checkpoints.append(workspace / "scheduler/BaGTI/checkpoints/energy_latency_16_Trained.ckpt")
    metadata = {
        "commit": git_read(source, "rev-parse", "HEAD").decode().strip(),
        "trace_sha256": sha256(trace),
        "seed": args.seed,
        "python": sys.version,
        "torch": torch.__version__,
        "compatibility_changes": compatibility_changes,
        "checkpoint_sha256": {p.relative_to(workspace).as_posix(): sha256(p) for p in checkpoints},
    }
    (output / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    os.chdir(workspace)
    sys.path.insert(0, str(workspace))
    sys.argv = ["main.py"]
    result = runpy.run_path("main.py", run_name="__main__")
    values = summarize(result)
    (output / "native_metrics.json").write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
