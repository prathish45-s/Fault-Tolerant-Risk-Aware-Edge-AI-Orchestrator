"""Run 200 optimized Proposed experiments and export the seven-metric SPSS package."""

import argparse
from datetime import datetime
import json
import os
import shutil
from pathlib import Path
import subprocess

import run_proposed as runner
from validate_optimization import configure
from overall_performance import export


SEEDS = list(range(60, 100))
PORT = 18082
FOLDER = runner.BASE / "optimized_comparison_runs"


def run_full(output):
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "compose.json"
    if not config_path.exists():
        config = configure()
        tag = "perfcomp" + datetime.now().strftime("%Y%m%d%H%M%S")
        config["name"] = tag
        for key, settings in config["services"].items():
            settings["container_name"] = settings["container_name"].replace("perfvalidation-", tag + "-", 1)
            if key == "orchestrator":
                settings["ports"][0]["published"] = str(PORT)
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    runner.PREFIX = config["name"] + "-"
    compose = runner.DOCKER + ["compose", "-f", str(config_path)]
    runs_path = output / "runs"
    audit = runs_path / "integrity_validation.json"
    if not audit.is_file() or json.loads(audit.read_text()).get("status") != "PASS":
        os.environ["DOCKER_CONTEXT"] = "desktop-linux"
        # The benchmark creates its own containers and never mounts the previous
        # results as writable storage. Stop this stack even if a run fails.
        try:
            subprocess.run(compose + ["up", "-d", "--no-build", "--pull", "never", "--wait"], check=True)
            runner.load_harness().run_experiment(
                seeds=SEEDS, mode="pilot200", tasks_per_run=12, resume=True, record_telemetry=True,
                base_url=f"http://127.0.0.1:{PORT}", docker_exe="docker", output_dir=str(runs_path),
            )
        finally:
            subprocess.run(compose + ["stop"], check=True)
    integrity = json.loads(audit.read_text())
    if integrity.get("status") != "PASS" or integrity.get("run_count") != 200:
        raise ValueError("Expected 200 integrity-validated optimized measurements")
    metadata = json.loads((runs_path / "experiment_metadata.json").read_text())
    if metadata["experiment_design"]["seeds"] != SEEDS:
        raise ValueError("The measurement seed range does not match this optimized benchmark")
    target = output / "comparison"
    if target.exists():
        # A previous export may have been interrupted, so preserve it and create
        # a fresh export of the verified data without repeating the experiments.
        target = output / datetime.now().strftime("comparison_%Y%m%d_%H%M%S")
    return export(runs_path / "run_metrics_long.csv", target)


def publish_spss(result):
    """Publish the latest comparison SPSS files to the project results folder."""
    target = runner.PROJECT_ROOT / "comparison_200_samples" / "spss"
    target.mkdir(parents=True, exist_ok=True)
    source = result / "spss"
    for name in ("comparison.csv", "comparison.sav", "proposed_analysis.spv"):
        if (source / name).is_file():
            shutil.copy2(source / name, target / name)
        elif (target / name).exists():
            (target / name).unlink()
    syntax = (source / "proposed_analysis.sps").read_text(encoding="utf-8")
    sav_path = (target / "comparison.sav").resolve().as_posix().replace("'", "''")
    syntax = "\n".join(
        f"GET FILE='{sav_path}'." if line.startswith("GET FILE=") else line
        for line in syntax.splitlines()
    ) + "\n"
    (target / "proposed_analysis.sps").write_text(syntax, encoding="utf-8")
    readme = (result / "README.md").read_text(encoding="utf-8")
    evidence = result.relative_to(runner.PROJECT_ROOT).as_posix()
    readme += (
        "\n\nOpen `spss/comparison.sav` for the data or "
        "`spss/proposed_analysis.spv` for the statistical output. "
        "`spss/proposed_analysis.sps` contains the analysis commands.\n"
        f"\n[Benchmark evidence and normalization](../{evidence}/README.md)\n"
        "\nRun `run_project_performance_comparison.bat` from the project root "
        "to generate a fresh comparison and update this SPSS folder.\n"
    )
    (target.parent / "README.md").write_text(readme, encoding="utf-8")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, help="Existing benchmark directory to resume without discarding its checkpoints")
    parser.add_argument("--export-existing", type=Path, help="Export an already validated measured run CSV without rerunning Docker")
    parser.add_argument("--output", type=Path, help="New export path when using --export-existing")
    args = parser.parse_args()
    if args.export_existing:
        if not args.output or args.resume:
            parser.error("--export-existing requires --output and cannot be combined with --resume")
        result = export(args.export_existing.resolve(), args.output.resolve())
    else:
        if args.output:
            parser.error("--output is only used with --export-existing")
        output = args.resume.resolve() if args.resume else FOLDER / datetime.now().strftime("run_%Y%m%d_%H%M%S")
        if not output.is_relative_to(FOLDER.resolve()):
            parser.error("Resume a directory inside optimized_comparison_runs")
        if args.resume and not (output / "compose.json").is_file():
            parser.error("The requested resume directory does not contain a saved benchmark configuration")
        print(f"Saving new optimized measurements to {output}", flush=True)
        result = run_full(output)
        published = publish_spss(result)
        print(f"Latest SPSS files: {published}", flush=True)
    print(f"Completed comparison: {result}", flush=True)
    spv = result / "spss/proposed_analysis.spv"
    print(f"SPSS analysis: {spv if spv.is_file() else result / 'spss/proposed_analysis.sps'}", flush=True)


if __name__ == "__main__":
    main()
