import argparse
import csv
import json
import os
import random
import time
import platform
import requests
import psutil
import sys
from datetime import datetime, timezone

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from orchestrator.api.app import OrchestratorService
from orchestrator.task_manager.models import SchedulingAlgorithm


SCENARIOS = ("S1", "S2", "S3", "S4", "S5")
ALGORITHMS = tuple(item.value for item in SchedulingAlgorithm)

RUN_COLUMNS = [
    "run_id", "paired_block_id", "seed", "scenario_id", "algorithm", "run_order",
    "host_cpu_model", "host_logical_cores", "host_ram_gb", "node_count",
    "dataset_id", "model_policy", "tasks_submitted", "tasks_completed",
    "tasks_failed", "mean_e2e_latency_ms", "median_e2e_latency_ms",
    "p95_e2e_latency_ms", "mean_inference_latency_ms", "completion_rate_pct",
    "task_failure_rate_pct", "sla_success_rate_pct", "deadline_violation_rate_pct",
    "mean_accuracy_pct", "throughput_tasks_per_s", "mean_cpu_util_pct",
    "mean_ram_util_pct", "mean_gpu_util_pct", "recovery_attempt_count",
    "recovery_success_count", "recovery_success_rate_pct",
    "mean_recovery_time_ms", "service_interruption_ms", "migration_count",
    "model_switch_count", "replication_count", "cloud_fallback_count",
    "unnecessary_migration_count", "energy_joules", "energy_measurement_method",
    "cpu_ram_measurement_source", "temperature_measurement_mode"
]

TASK_COLUMNS = [
    "run_id", "task_id", "seed", "scenario_id", "algorithm", "assigned_node",
    "selected_model", "decision_action", "queue_wait_ms", "network_ms",
    "inference_ms", "end_to_end_latency_ms", "ground_truth_label",
    "predicted_label", "accuracy_result", "deadline_result", "completion_status",
    "recovery_attempt", "recovery_success"
]

RECOVERY_COLUMNS = [
    "run_id", "task_id", "fault_time", "detection_time", "decision_time",
    "restoration_time", "recovery_action", "success", "recovery_time_ms"
]


def _write_csv(path, columns, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(mode="smoke", seeds=None, tasks_per_run=50):
    if mode == "full":
        seed_values = list(range(30)) if seeds is None else seeds
    else:
        seed_values = list(range(3)) if seeds is None else seeds

    results_dir = os.path.join(current_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    run_rows = []
    task_rows = []
    recovery_rows = []

    for seed in seed_values:
        algorithm_order = list(ALGORITHMS)
        random.Random(seed).shuffle(algorithm_order)
        for scenario_id in SCENARIOS:
            for run_order, algorithm_name in enumerate(algorithm_order, start=1):
                run_id = f"{scenario_id}-seed-{seed:02d}-{algorithm_name}"
                orchestrator_url = os.getenv(
                    "ORCHESTRATOR_URL",
                    "http://127.0.0.1:8000",
                ).rstrip("/")
                try:
                    health = requests.get(f"{orchestrator_url}/health", timeout=2.0)
                    health.raise_for_status()
                except requests.RequestException as exc:
                    raise RuntimeError(
                        "The real experiment harness requires a running FastAPI "
                        "orchestrator and registered Docker agents"
                    ) from exc

                rng = random.Random(seed)
                submitted_tasks = []
                if scenario_id == "S2":
                    requests.post(
                        f"{orchestrator_url}/fault",
                        json={
                            "node_id": "edge-node-1",
                            "fault_type": "cpu_overload",
                            "params": {"cpu_percent": 96.0},
                        },
                        timeout=3.0,
                    )
                elif scenario_id == "S3":
                    requests.post(
                        f"{orchestrator_url}/fault",
                        json={
                            "node_id": "edge-node-1",
                            "fault_type": "ram_overload",
                            "params": {"ram_percent": 92.0},
                        },
                        timeout=3.0,
                    )
                elif scenario_id == "S4":
                    requests.post(
                        f"{orchestrator_url}/fault",
                        json={
                            "node_id": "edge-node-1",
                            "fault_type": "network_failure",
                            "params": {"latency_ms": 450.0},
                        },
                        timeout=3.0,
                    )
                elif scenario_id == "S5":
                    requests.post(
                        f"{orchestrator_url}/fault",
                        json={
                            "node_id": "edge-node-1",
                            "fault_type": "stop_node",
                        },
                        timeout=3.0,
                    )

                for task_index in range(tasks_per_run):
                    deadline_ms = rng.choice((250.0, 500.0, 1000.0))
                    response = requests.post(
                        f"{orchestrator_url}/tasks/submit",
                        json={
                            "task_id": f"{run_id}-task-{task_index}",
                            "deadline_ms": deadline_ms,
                            "min_accuracy_pct": 60.0,
                            "model_id": "mobilenet_v3_small",
                            "algorithm": algorithm_name,
                            "image_path": "/tmp/dog.jpg",
                            "ground_truth_label": "Samoyed",
                        },
                        timeout=5.0,
                    )
                    response.raise_for_status()
                    submitted = response.json()
                    submitted_tasks.append(submitted["task"]["task_id"])

                completed_tasks = []
                for task_id in submitted_tasks:
                    for _ in range(100):
                        state = requests.get(f"{orchestrator_url}/state", timeout=3.0).json()
                        task = next(
                            (
                                item for item in state["tasks"]
                                if item["taskId"] == task_id
                            ),
                            None,
                        )
                        if task and task["status"] in ("COMPLETED", "FAILED"):
                            completed_tasks.append(task)
                            break
                        time.sleep(0.1)

                e2e_latencies = []
                inference_latencies = []
                task_completed = 0
                task_failed = 0
                sla_success = 0
                accurate = 0
                for task in completed_tasks:
                    if task["status"] == "COMPLETED":
                        task_completed += 1
                        end_to_end = (
                            (task["completedAt"] - task["createdAt"]) * 1000.0
                            if task.get("completedAt") is not None
                            else None
                        )
                        inference_latency = task.get("executionTimeMs")
                        if end_to_end is not None:
                            e2e_latencies.append(end_to_end)
                        if inference_latency is not None:
                            inference_latencies.append(inference_latency)
                        if not task["slaViolated"]:
                            sla_success += 1
                        if task.get("measuredAccuracyPct") is not None:
                            accurate += int(task["measuredAccuracyPct"] >= 60.0)
                    else:
                        task_failed += 1

                    task_rows.append({
                        "run_id": run_id,
                        "task_id": task["taskId"],
                        "seed": seed,
                        "scenario_id": scenario_id,
                        "algorithm": algorithm_name,
                        "assigned_node": task.get("assignedNodeId"),
                        "selected_model": task.get("modelId"),
                        "decision_action": "KEEP",
                        "queue_wait_ms": None,
                        "network_ms": None,
                        "inference_ms": task.get("executionTimeMs"),
                        "end_to_end_latency_ms": (
                            (task["completedAt"] - task["createdAt"]) * 1000.0
                            if task.get("completedAt") is not None
                            else None
                        ),
                        "ground_truth_label": task.get("inputDataMeta", {}).get("groundTruthLabel"),
                        "predicted_label": task.get("predictedLabel"),
                        "accuracy_result": task.get("measuredAccuracyPct"),
                        "deadline_result": (
                            "SLA_MET" if not task["slaViolated"]
                            else "DEADLINE_VIOLATED"
                        ),
                        "completion_status": task["status"],
                        "recovery_attempt": task.get("retryCount", 0) > 0,
                        "recovery_success": task["status"] == "COMPLETED" and task.get("retryCount", 0) > 0,
                    })

                if scenario_id in ("S2", "S3", "S4", "S5"):
                    requests.post(
                        f"{orchestrator_url}/fault",
                        json={
                            "node_id": "edge-node-1",
                            "fault_type": "clear",
                        },
                        timeout=3.0,
                    )

                mean_e2e = (
                    sum(e2e_latencies) / len(e2e_latencies)
                    if e2e_latencies else None
                )
                median_e2e = (
                    sorted(e2e_latencies)[len(e2e_latencies) // 2]
                    if e2e_latencies else None
                )
                sorted_e2e = sorted(e2e_latencies)
                p95_e2e = (
                    sorted_e2e[min(len(sorted_e2e) - 1, int(0.95 * len(sorted_e2e)))]
                    if sorted_e2e else None
                )
                mean_inference = (
                    sum(inference_latencies) / len(inference_latencies)
                    if inference_latencies else None
                )
                completion_rate = 100.0 * task_completed / tasks_per_run
                failure_rate = 100.0 * task_failed / tasks_per_run
                sla_success_rate = 100.0 * sla_success / tasks_per_run
                mean_accuracy = (
                    sum(
                        float(task.get("measuredAccuracyPct") or 0.0)
                        for task in completed_tasks
                        if task["status"] == "COMPLETED"
                    ) / max(1, task_completed)
                )
                recovery_attempt_count = sum(
                    task.get("retryCount", 0) for task in completed_tasks
                )
                recovery_success_count = sum(
                    1 for task in completed_tasks
                    if task["status"] == "COMPLETED" and task.get("retryCount", 0) > 0
                )
                recovery_success_rate = (
                    100.0 * recovery_success_count / recovery_attempt_count
                    if recovery_attempt_count else None
                )
                migration_count = sum(
                    task.get("migrationCount", 0) for task in completed_tasks
                )

                run_rows.append({
                    "run_id": run_id,
                    "paired_block_id": f"{scenario_id}-seed-{seed:02d}",
                    "seed": seed,
                    "scenario_id": scenario_id,
                    "algorithm": algorithm_name,
                    "run_order": run_order,
                    "host_cpu_model": platform.processor() or None,
                    "host_logical_cores": psutil.cpu_count(logical=True),
                    "host_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
                    "node_count": 3,
                    "dataset_id": "pytorch-hub-dog-smoke",
                    "model_policy": "measured-pretrained-imagenet",
                    "tasks_submitted": tasks_per_run,
                    "tasks_completed": task_completed,
                    "tasks_failed": task_failed,
                    "mean_e2e_latency_ms": mean_e2e,
                    "median_e2e_latency_ms": median_e2e,
                    "p95_e2e_latency_ms": p95_e2e,
                    "mean_inference_latency_ms": mean_inference,
                    "completion_rate_pct": completion_rate,
                    "task_failure_rate_pct": failure_rate,
                    "sla_success_rate_pct": sla_success_rate,
                    "deadline_violation_rate_pct": round(100.0 - sla_success_rate, 1),
                    "mean_accuracy_pct": mean_accuracy,
                    "throughput_tasks_per_s": (
                        task_completed / (sum(e2e_latencies) / 1000.0)
                        if sum(e2e_latencies) > 0 else None
                    ),
                    "mean_cpu_util_pct": None,
                    "mean_ram_util_pct": None,
                    "mean_gpu_util_pct": None,
                    "recovery_attempt_count": recovery_attempt_count,
                    "recovery_success_count": recovery_success_count,
                    "recovery_success_rate_pct": recovery_success_rate,
                    "mean_recovery_time_ms": None,
                    "service_interruption_ms": None,
                    "migration_count": migration_count,
                    "model_switch_count": 0,
                    "replication_count": 0,
                    "cloud_fallback_count": 0,
                    "unnecessary_migration_count": None,
                    "energy_joules": None,
                    "energy_measurement_method": "not_measured",
                    "cpu_ram_measurement_source": "container_cgroup_or_psutil",
                    "temperature_measurement_mode": "actual_sensor_or_simulated"
                })

    _write_csv(os.path.join(results_dir, "run_metrics_long.csv"), RUN_COLUMNS, run_rows)
    _write_csv(os.path.join(results_dir, "task_events.csv"), TASK_COLUMNS, task_rows)
    _write_csv(os.path.join(results_dir, "recovery_events.csv"), RECOVERY_COLUMNS, recovery_rows)

    config_path = os.path.join(results_dir, "experiment_config.json")
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump({
            "mode": mode,
            "seed_count": len(seed_values),
            "seeds": seed_values,
            "scenarios": list(SCENARIOS),
            "algorithms": list(ALGORITHMS),
            "tasks_per_run": tasks_per_run,
            "created_at": datetime.now(timezone.utc).isoformat()
        }, handle, indent=2)
    return run_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--tasks", type=int, default=50)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    args = parser.parse_args()
    rows = run_experiment(args.mode, args.seeds, args.tasks)
    print(json.dumps({"completed_runs": len(rows)}, indent=2))
