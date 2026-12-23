"""Keep one validated result per launcher, with rollback and legacy cleanup."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import stat

PAPER = "preganplus_vs_ddqn"
PILOT = "pilot_200"
CACHE = ".benchmark-cache"
LEGACY = re.compile(r"(preganplus_vs_ddqn|ddqn|pilot_200)_([0-9]{8}_[0-9]{6})")
CHARTS = ("1_inference", "2_response", "3_sla", "4_migrations", "5_throughput", "6_recovery")
# Only retire trees consisting entirely of known launcher outputs. Never follow
# links or Windows junctions, even on Python versions before Path.is_junction.
RAW = {
    "run_metrics_long.csv", "task_events.csv", "recovery_events.csv",
    "experiment_metadata.json", "integrity_validation.json",
    "checkpoints/completed_runs.jsonl", "checkpoints/run_snapshots.jsonl",
}
OUTPUTS = {
    PAPER: {f"{mode}/{file}" for mode in ("ddqn_train", "ddqn200") for file in RAW}
           | {"policy/ddqn.pt"}
           | {f"ddqn200/comparison/{file}" for file in (
               "paired.csv", "paired.sps", "seed_response.csv", "baseline_activity.json",
               *(name + ".png" for name in CHARTS))},
    PILOT: RAW | {"edge_ai_spss_wide.csv", "variable_dictionary.csv", "edge_ai_analysis.sps",
                  "comparison/measured.csv", "comparison/measured.sav",
                  "comparison/measured.sps", "comparison/six_graphs.spv"},
}


def linked(path):
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def generated(folder, kind):
    if linked(folder) or not folder.is_dir():
        return False
    allowed = OUTPUTS[kind]
    for item in folder.rglob("*"):
        if linked(item):
            return False
        name = item.relative_to(folder).as_posix()
        if item.is_dir():
            if not any(f.startswith(name + "/") for f in allowed):
                return False
        elif not item.is_file() or name.removesuffix(".tmp") not in allowed:
            return False
    return True


def complete(folder, kind):
    run = folder / "ddqn200" if kind == PAPER else folder
    try:
        report = json.loads((run / "integrity_validation.json").read_text(encoding="utf8"))
    except (OSError, ValueError):
        return False
    if not isinstance(report, dict) or report.get("status") != "PASS" or report.get("run_count") != 200:
        return False
    required = ["run_metrics_long.csv", "task_events.csv", "experiment_metadata.json",
                "recovery_events.csv", "checkpoints/completed_runs.jsonl"]
    if kind == PAPER:
        required += ["comparison/paired.sps", "comparison/paired.csv", "comparison/seed_response.csv",
                     *(f"comparison/{name}.png" for name in CHARTS)]
        policy = folder / "policy/ddqn.pt"
        if not policy.is_file() or not policy.stat().st_size:
            return False
    else:
        required.append("comparison/six_graphs.spv")
    return all(path.is_file() and path.stat().st_size for path in (run / name for name in required))


@contextmanager
def exclusive(root):
    cache = root / CACHE
    results = root / "local_runs"
    for path in (cache, results):
        path.mkdir(exist_ok=True)
        if linked(path):
            raise RuntimeError(f"Refusing to replace results through a link: {path}")
    # OS locks are released on interruption, unlike a sentinel directory.
    with (cache / "benchmark.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another local benchmark or cleanup is running.") from exc
        yield cache, results


def recover(cache, results, kind):
    previous, current = cache / ("previous_" + kind), results / kind
    if previous.exists():
        if not current.exists():
            previous.rename(current)
        elif generated(current, kind) and complete(current, kind) and generated(previous, kind):
            shutil.rmtree(previous)
        else:
            raise RuntimeError(f"Review the previous results in {previous} before replacing them.")
    return previous, current


def cleanup(results, kind):
    current = results / kind
    candidates = []
    for folder in results.iterdir():
        match = LEGACY.fullmatch(folder.name)
        if not match or (match[1] == PILOT) != (kind == PILOT):
            continue
        if generated(folder, kind):
            candidates.append((match[2], folder))
        else:
            print("Kept folder with custom files or links:", folder)
    if not current.exists():
        # Never present the older DDQN-only experiment as a PreGAN+ benchmark.
        for _, folder in sorted(candidates, reverse=True):
            if folder.name.startswith(kind + "_") and complete(folder, kind):
                folder.rename(current)
                print("Kept latest validated results in", current)
                break
    keep = current
    if not current.exists() and kind == PAPER:
        # A pre-transfer DDQN run can still supply the next run's checkpoint.
        # Leave the newest complete one under its original name until replaced.
        keep = next((folder for _, folder in sorted(candidates, reverse=True)
                     if folder.name.startswith("ddqn_") and complete(folder, kind)), current)
    if keep.exists() and generated(keep, kind) and complete(keep, kind):
        for _, folder in candidates:
            if folder != keep and folder.exists() and generated(folder, kind):
                shutil.rmtree(folder)
                print("Removed superseded results:", folder.name)

    old_cache = results / "matplotlib-cache"
    if old_cache.is_dir() and not linked(old_cache):
        for path in old_cache.glob("fontlist-v*.json"):
            if not linked(path) and path.is_file() and re.fullmatch(r"fontlist-v[0-9]+\.json", path.name):
                path.unlink()
        if not any(old_cache.iterdir()):
            old_cache.rmdir()


@contextmanager
def new_run(root, kind):
    """Stage on the same filesystem. Only publish after the export has succeeded."""
    with exclusive(root) as (cache, results):
        previous, current = recover(cache, results, kind)
        if current.exists() and not generated(current, kind):
            raise RuntimeError(f"Move custom files out of {current} before running the benchmark.")
        staging = cache / kind
        if staging.exists():
            if not generated(staging, kind):
                raise RuntimeError(f"Unexpected files in {staging}")
            shutil.rmtree(staging)
        staging.mkdir()
        try:
            yield staging
            if not complete(staging, kind):
                raise RuntimeError("Incomplete benchmark export. Previous results retained.")
            if current.exists():
                if not generated(current, kind):
                    raise RuntimeError(f"Unexpected files in {current}")
                current.rename(previous)
            try:
                staging.rename(current)
            except BaseException:
                if previous.exists() and not current.exists():
                    previous.rename(current)
                raise
        finally:
            if staging.exists() and generated(staging, kind):
                shutil.rmtree(staging)
        try:
            if previous.exists():
                shutil.rmtree(previous)
            cleanup(results, kind)
        except OSError as exc:
            print("Results saved. Close open files and retry cleanup:", exc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Keep the latest complete benchmark per launcher.")
    parser.add_argument("--cleanup", action="store_true", required=True)
    parser.parse_args()
    with exclusive(Path(__file__).resolve().parents[1]) as (cache, results):
        for kind in (PAPER, PILOT):
            recover(cache, results, kind)
            cleanup(results, kind)
        print("Checked", results)
