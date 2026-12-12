"""Reproducible labelled-image benchmark for host and Docker inference."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone

import psutil


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not os.path.isdir(os.path.join(ROOT, "edge_agents")) and os.path.isdir("/app/edge_agents"):
    ROOT = "/app"
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from edge_agents.inference.engine import EdgeInferenceEngine
from orchestrator.model_manager.registry import ModelRegistry
from orchestrator.task_manager.models import InferenceTask


DOCKER = os.getenv(
    "DOCKER_EXE",
    r"C:\Users\prathish\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe",
)
DEFAULT_IMAGE = os.path.join(
    ROOT, "experiments", "test_images", "samoyed.jpg"
)
MODELS = ("mobilenet_v3_small", "resnet18")


def percentile(values, percentile_value):
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile_value / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def run_one(model_id, device, image_bytes, image_hash, ground_truth, warmup, runs, configuration):
    import torch

    registry = ModelRegistry()
    profile = registry.get_model(model_id)
    if profile is None:
        raise RuntimeError(f"No executable model profile found for {model_id}")
    engine = EdgeInferenceEngine(node_tier="benchmark", model_registry=registry)
    task = InferenceTask(
        task_id=f"benchmark-{configuration}-{model_id}",
        deadline_ms=600000.0,
        min_accuracy_pct=0.0,
        model_id=model_id,
        input_data_meta={"ground_truth_label": ground_truth},
    )
    cold_start = time.perf_counter()
    cold_result = engine.execute_inference(
        task, profile, image_bytes=image_bytes, device_override=device
    )
    cold_start_ms = (time.perf_counter() - cold_start) * 1000.0
    if cold_result["device_type"] != device:
        raise RuntimeError(
            f"Requested {device} but inference used {cold_result['device_type']}"
        )

    for _ in range(warmup):
        engine.execute_inference(
            task, profile, image_bytes=image_bytes, device_override=device
        )

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        gpu_allocated_before = torch.cuda.memory_allocated()
    else:
        gpu_allocated_before = None

    process = psutil.Process()
    rss_before = process.memory_info().rss
    latencies = []
    predictions = []
    correct = 0
    for _ in range(runs):
        result = engine.execute_inference(
            task, profile, image_bytes=image_bytes, device_override=device
        )
        latencies.append(float(result["execution_time_ms"]))
        predictions.append(result["predicted_label"])
        if result["accuracy_outcome"] is not None:
            correct += int(result["accuracy_outcome"])

    if device == "cuda":
        torch.cuda.synchronize()
        gpu_allocated_after = torch.cuda.memory_allocated()
        gpu_peak_allocated = torch.cuda.max_memory_allocated()
    else:
        gpu_allocated_after = None
        gpu_peak_allocated = None
    rss_after = process.memory_info().rss

    return {
        "configuration": configuration,
        "model_id": model_id,
        "device": device,
        "cold_start_wall_ms": cold_start_ms,
        "cold_model_load_ms": cold_result["model_loading_time_ms"],
        "warmup_count": warmup,
        "measured_inference_count": len(latencies),
        "latencies_ms": latencies,
        "mean_latency_ms": statistics.mean(latencies),
        "median_latency_ms": statistics.median(latencies),
        "standard_deviation_latency_ms": statistics.stdev(latencies),
        "p95_latency_ms": percentile(latencies, 95),
        "p99_latency_ms": percentile(latencies, 99),
        "ground_truth_label": ground_truth,
        "correct_predictions": correct,
        "accuracy_pct": 100.0 * correct / len(predictions),
        "prediction_labels": predictions,
        "image_sha256": image_hash,
        "gpu_memory_allocated_before_warm_runs_bytes": gpu_allocated_before,
        "gpu_memory_allocated_after_warm_runs_bytes": gpu_allocated_after,
        "gpu_memory_peak_during_warm_runs_bytes": gpu_peak_allocated,
        "process_rss_before_warm_runs_bytes": rss_before,
        "process_rss_after_warm_runs_bytes": rss_after,
    }


def docker_stats_sample(container):
    result = subprocess.run(
        [
            DOCKER, "stats", "--no-stream",
            "--format", "{{.CPUPerc}},{{.MemUsage}}",
            container,
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    fields = result.stdout.strip().split(",", 1)
    if len(fields) != 2:
        raise RuntimeError(f"Unexpected docker stats output: {result.stdout!r}")
    return {"cpu": fields[0], "memory": fields[1], "sampled_at": time.time()}


def run_docker_benchmarks(container, image_path, ground_truth, warmup, runs, output_dir):
    image_remote = "/tmp/edge-ai-benchmark-input.jpg"
    script_remote = "/tmp/edge-ai-inference-benchmark.py"
    subprocess.run([DOCKER, "cp", image_path, f"{container}:{image_remote}"], check=True)
    subprocess.run([DOCKER, "cp", __file__, f"{container}:{script_remote}"], check=True)
    docker_results = []
    docker_resource_samples = {}
    docker_cuda_check = subprocess.run(
        [
            DOCKER, "exec", container, "python", "-c",
            "import torch; print(torch.cuda.is_available())",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cuda_available = docker_cuda_check.stdout.strip().splitlines()[-1].lower() == "true"
    configurations = [("cpu", "docker_cpu")]
    if cuda_available:
        configurations.append(("cuda", "docker_cuda"))
    cuda_evidence = {
        "torch_cuda_available": cuda_available,
        "actual_inference_validated": False,
        "error": None,
    }

    try:
        for model_id in MODELS:
            for device, configuration in configurations:
                remote_output = f"/tmp/edge-ai-benchmark-{uuid.uuid4().hex}.json"
                command = [
                    DOCKER, "exec", container, "python", script_remote,
                    "--single-model", model_id,
                    "--input", image_remote,
                    "--ground-truth", ground_truth,
                    "--warmup", str(warmup),
                    "--runs", str(runs),
                    "--configuration", configuration,
                    "--device", device,
                    "--output", remote_output,
                ]
                process = subprocess.Popen(
                    command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
                )
                samples = []
                started = time.time()
                try:
                    while process.poll() is None:
                        samples.append(docker_stats_sample(container))
                        if time.time() - started > 1800:
                            raise TimeoutError(
                                f"Docker benchmark timed out for {configuration}/{model_id}"
                            )
                        time.sleep(0.5)
                    stdout, stderr = process.communicate()
                    if process.returncode:
                        raise RuntimeError(stderr.strip() or stdout.strip())
                    local_output = os.path.join(
                        output_dir, f".docker-{configuration}-{model_id}.json"
                    )
                    subprocess.run(
                        [DOCKER, "cp", f"{container}:{remote_output}", local_output],
                        check=True,
                    )
                    with open(local_output, "r", encoding="utf-8") as handle:
                        docker_results.append(json.load(handle))
                    os.remove(local_output)
                    docker_resource_samples[f"{configuration}/{model_id}"] = samples
                    if device == "cuda":
                        cuda_evidence["actual_inference_validated"] = True
                except Exception as exc:
                    if device != "cuda":
                        raise
                    cuda_evidence["error"] = (
                        f"{configuration}/{model_id}: {type(exc).__name__}: {exc}"
                    )
                finally:
                    subprocess.run(
                        [DOCKER, "exec", container, "rm", "-f", remote_output],
                        capture_output=True,
                    )
    finally:
        subprocess.run(
            [DOCKER, "exec", container, "rm", "-f", image_remote, script_remote],
            capture_output=True,
        )
    return docker_results, docker_resource_samples, cuda_evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_IMAGE)
    parser.add_argument("--ground-truth", default="Samoyed")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--models", nargs="*", choices=MODELS, default=list(MODELS))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--configuration", default=None)
    parser.add_argument("--single-model", choices=MODELS)
    parser.add_argument("--output", default=None)
    parser.add_argument("--docker-container", default=None)
    args = parser.parse_args()
    if args.runs < 100:
        parser.error("Benchmark requires at least 100 measured inferences")
    if args.warmup < 1:
        parser.error("At least one warm-up inference is required")
    if not os.path.isfile(args.input):
        parser.error(f"Image does not exist: {args.input}")

    with open(args.input, "rb") as handle:
        image_bytes = handle.read()
    image_hash = hashlib.sha256(image_bytes).hexdigest()

    if args.single_model:
        import torch

        requested_device = args.device
        if requested_device == "auto":
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        result = run_one(
            args.single_model, requested_device, image_bytes, image_hash,
            args.ground_truth, args.warmup, args.runs,
            args.configuration or "direct",
        )
        if args.output:
            temporary = args.output + ".tmp"
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(result, handle, indent=2)
            os.replace(temporary, args.output)
        else:
            print(json.dumps(result, indent=2))
        return

    import torch

    devices = ["cpu"]
    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        devices.append("cuda")
    configurations = []
    for device in devices:
        configuration = f"host_{device}"
        for model_id in args.models:
            configurations.append(run_one(
                model_id, device, image_bytes, image_hash,
                args.ground_truth, args.warmup, args.runs, configuration,
            ))

    docker_results = []
    docker_resource_samples = {}
    docker_cuda_evidence = None
    if args.docker_container:
        docker_results, docker_resource_samples, docker_cuda_evidence = run_docker_benchmarks(
            args.docker_container, args.input, args.ground_truth,
            args.warmup, args.runs, os.path.dirname(args.output or __file__),
        )

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_id": "single-labelled-image-repeatability-check",
        "dataset_limitation": (
            "The same labelled Samoyed image is repeated to measure inference "
            "latency; accuracy is single-image ground-truth agreement, not a "
            "representative dataset-level accuracy estimate."
        ),
        "image_path": os.path.relpath(args.input, ROOT) if args.input.startswith(ROOT) else args.input,
        "image_sha256": image_hash,
        "ground_truth_label": args.ground_truth,
        "host": {
            "python": sys.version,
            "platform": sys.platform,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "results": configurations + docker_results,
        "docker_container": args.docker_container,
        "docker_resource_samples": docker_resource_samples,
        "docker_cuda_evidence": docker_cuda_evidence,
    }
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    print(json.dumps({
        "output": args.output,
        "results": [
            {
                "configuration": row["configuration"],
                "model_id": row["model_id"],
                "device": row["device"],
                "measured_inference_count": row["measured_inference_count"],
                "accuracy_pct": row["accuracy_pct"],
            }
            for row in report["results"]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
