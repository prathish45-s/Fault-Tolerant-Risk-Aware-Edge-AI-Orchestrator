"""Collect per-model CPU and latency measurements on the Docker node profiles."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time


MODELS = ("mobilenet_v3_small", "resnet18")
SERVICES = ("edge-node-1", "edge-node-2", "edge-node-3", "cloud-worker")


def measure_inside_container():
    import torch

    sys.path.insert(0, "/app")
    from edge_agents.inference.engine import EdgeInferenceEngine
    from orchestrator.model_manager.registry import ModelRegistry
    from orchestrator.task_manager.models import InferenceTask

    node = os.environ["NODE_ID"]
    device = os.environ["BENCHMARK_DEVICE"]
    torch.set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))
    registry = ModelRegistry()
    engine = EdgeInferenceEngine(node_tier=os.environ["NODE_TIER"], model_registry=registry)
    samples = json.loads(Path("/inputs/samples.json").read_text())
    measurements = []
    for model in MODELS:
        profile = registry.get_model(model)
        for index, sample in enumerate(samples):
            payload = (Path("/inputs") / sample["file"]).read_bytes()
            task = InferenceTask(model_id=model, input_data_meta={"ground_truth_label": sample["label"]})
            if index == 0:
                for _ in range(3):
                    engine.execute_inference(task, profile, image_bytes=payload, device_override=device)
            cpu_start = time.process_time_ns()
            wall_start = time.perf_counter_ns()
            result = engine.execute_inference(task, profile, image_bytes=payload, device_override=device)
            elapsed_ns = time.perf_counter_ns() - wall_start
            cpu_ns = time.process_time_ns() - cpu_start
            if result["inference_source"] != "actual_neural_network" or result["device_type"] != device:
                raise RuntimeError(f"Wrong inference source or device for {node}/{model}")
            measurements.append({
                "node": node,
                "model": model,
                "device": device,
                "checkpoint_sha256": profile.checkpoint_sha256,
                "sample_id": sample["id"],
                "image_sha256": hashlib.sha256(payload).hexdigest(),
                "process_cpu_time_ms": cpu_ns / 1e6,
                "inference_ms": result["execution_time_ms"],
                "local_end_to_end_ms": elapsed_ns / 1e6,
            })
    print(json.dumps(measurements))


def stage_validation_samples(project, directory, sample_count):
    manifest = project / "experiments/results/dataset_evaluation/validation_manifest.csv"
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(row["split"] != "validation" for row in rows):
        raise ValueError("Calibration requires the held-out validation manifest")
    samples = []
    for index, row in enumerate(random.Random(20261218).sample(rows, sample_count)):
        source = (manifest.parent / row["image_path"].replace("\\", "/")).resolve()
        images = (project / "datasets/oxford-iiit-pet/images").resolve()
        if not source.is_relative_to(images):
            raise ValueError(f"Unexpected image path in validation manifest: {source}")
        filename = f"sample-{index:02d}.jpg"
        (directory / filename).write_bytes(source.read_bytes())
        samples.append({"id": row["sample_id"], "file": filename, "label": row["ground_truth_label"]})
    (directory / "samples.json").write_text(json.dumps(samples), encoding="utf-8")


def profile(project, output, sample_count, context):
    docker = ["docker", "--context", context]
    compose = json.loads(subprocess.check_output(
        docker + ["compose", "config", "--format", "json"], cwd=project, text=True, timeout=30
    ))
    rows = []
    with tempfile.TemporaryDirectory(prefix="pregan-calibration-", dir=output.parent) as temporary:
        inputs = Path(temporary)
        stage_validation_samples(project, inputs, sample_count)
        for service in SERVICES:
            config = compose["services"][service]
            image = f"{compose['name']}-{service}:latest"
            env = config["environment"]
            command = docker + ["run", "--rm", "--network", "none", "--entrypoint", "python",
                                "--cpus", str(config["cpus"]), "--memory", str(config["mem_limit"])]
            device = "cuda" if config.get("gpus") else "cpu"
            if device == "cuda":
                command.extend(["--gpus", "all"])
            for key in ("NODE_ID", "NODE_TIER", "TORCH_NUM_THREADS"):
                command.extend(["--env", f"{key}={env[key]}"])
            command.extend(["--env", f"BENCHMARK_DEVICE={device}"])
            mounts = (
                (Path(__file__).resolve(), "/calibrate.py"),
                (inputs, "/inputs"),
                (project / "config/models_registry.json", "/app/config/models_registry.json"),
                (project / "experiments/results/dataset_evaluation/checkpoints",
                 "/app/experiments/results/dataset_evaluation/checkpoints"),
            )
            for source, target in mounts:
                command.extend(["--mount", f"type=bind,src={source},dst={target},readonly"])
            image_id = subprocess.check_output(docker + ["image", "inspect", "--format", "{{.Id}}", image],
                                               text=True, timeout=30).strip()
            result = subprocess.check_output(command + [image_id, "/calibrate.py", "--container"], text=True, timeout=180)
            measured = json.loads(result.strip().splitlines()[-1])
            if len(measured) != len(MODELS) * sample_count:
                raise RuntimeError(f"Wrong calibration row count from {service}")
            for row in measured:
                row.update(container_image_id=image_id, cpu_limit=config["cpus"], memory_limit=config["mem_limit"])
            rows.extend(measured)
            print(f"{service} measured {len(measured)} inferences on {device}", flush=True)
    with output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["--container"]:
        measure_inside_container()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--samples", type=int, default=12)
        parser.add_argument("--context", default="desktop-linux")
        args = parser.parse_args()
        if args.output.exists() or args.samples < 1:
            parser.error("Use a new output file and a positive sample count")
        project = Path(__file__).resolve().parents[2] / "edge-ai-orchestrator"
        profile(project, args.output.resolve(), args.samples, args.context)
